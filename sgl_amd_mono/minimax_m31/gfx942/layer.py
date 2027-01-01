# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3.1-Flash's layer launch on gfx942 (MI300X): one persistent kernel per
layer and rank.

``key.grid`` x ``THREADS`` (a CTA on each of an MI300X's 304 compute units), S rows.
Every CTA walks the launch's stages in order and takes the tasks ``layout.
stage_bases`` places on it; a task waits on what earlier stages publish (tagged pairs,
``sync``), on this GPU or, at the two seams, on every rank. There is no grid-wide
barrier: a wait only points to an earlier stage and all CTAs are resident
(``assert_resident``), so every wait makes progress, and each is bounded by the guard.

The stages so far (``layout.LayerBuild`` selects them), from the attention output to
the reduced MoE output:

    push     (192 x 32 columns): this rank's o_proj partial (``fp8.linear_cols``,
             SGLang's bits) to every rank
    reduce   (192): the ranks' partials in rank order, + residual -> the residual
             out, its f32 sum and the sum of squares' parts (``stages/seam.py``)
    norm     (S): Gemma RMSNorm of the f32 sum -> X (``stages/norm.py``)
    router   (8 x 16 experts x 4 K segments, x the rows' 16-row groups): the bf16
             router weight x X on bf16 MFMAs, in hipBLASLt's order -> the logits'
             segments
    route    (S): the segments summed, sigmoid, + bias to rank, top-4, weights
             renormalized x 2.0 (``stages/router.py``)
    table    (every CTA): the picked experts' slots in LDS
    up       (48 x slots, a task a wave): 16 gate and 16 up rows of a slot's
             expert from its MXFP4 weights x the slot's rows of X, SwiGLU -> MID
    sdown    (192): the shared expert's down linear of 32 columns, kept in the CTA's
             LDS for its combine task (``stages/final.py``)
    down     (192 x slots, a task a wave): 32 output rows of a slot's expert x
             MID, x the route weights -> Y (``stages/experts.py``)
    combine  (192): a row's four picks' Y summed, + the shared expert -> this
             rank's MoE partial to every rank
    final    (192): the ranks' partials in rank order -> ``out``
             (``stages/final.py``)

A dense layer's launch (``LayerBuild.dense``, the model's layers 0 to 2) has no
router and no routed experts: its MLP runs in the shared expert's stages, a gate_up
task on each of the seam's CTAs.

Each stage states its numerics in its module: the order of every sum is written in
the code, a row's result depends on that row alone, and every rank's output of the
two all-reduces is the same bits.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.arch import ARCH, GFX942
from sgl_amd_mono.common.epoch import EPOCH_MARKS
from sgl_amd_mono.common.ops import peer_bases, sload64
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    kernel_sources,
    key_tuple,
)

from .layout import (
    DENSE_INTER,
    GRID,
    HIDDEN,
    RED_WORDS,
    SEAM_TASKS,
    SHARED_INTER,
    SHARED_UP_TASKS,
    X_LDS_WORDS,
    LayerBuild,
    check_descriptor,
    first_task,
    flags_offset,
    kernel_name,
    lds_plan,
    peer_half_bytes,
    router_tasks,
    scratch_layout,
    stage_bases,
    table_layout,
)
from .stages.experts import load_table, run_down, run_up
from .stages.final import (
    shared_early,
    shared_words,
    stage_combine,
    stage_final,
    stage_shared_down,
)
from .stages.linear import stage_quant
from .stages.mlp import DENSE, SHARED, stage_up_q
from .stages.norm import stage_norm
from .stages.router import stage_route, stage_router
from .stages.seam import OPROJ, stage_push, stage_push_in, stage_sum, valid_mask
from .sync import (
    Mailbox,
    cta_sync,
    epoch_end,
    load32,
    preg,
    sreg,
    store32,
    sync_release,
)

SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)
EPOCH_WORDS = EPOCH_MARKS + GRID  # the guard block, then a mark a CTA

# The step's tensors, kernel parameters in this order; the scratch, the peer buffers,
# the rank, the epoch buffer and the mode follow them.
STEP_ARGS = ("attn", "res_in", "res_out", "out", "slots", "shared_in")
# A layer's weights: entries of its int64 table (``wtab``), an address each.
WEIGHTS = (
    "norm_w",  # post_attention_layernorm.weight, bf16 [HIDDEN]
    "wo",  # o_proj.weight, e4m3fnuz [HIDDEN, ATTN_K], (16, 16) preshuffled
    "wos",  # o_proj.weight_scale_inv, f32 [HIDDEN / 128, ATTN_K / 128]
    "router_w",  # mlp.gate.weight, bf16 [EXPERTS, HIDDEN]
    "router_b",  # mlp.e_score_correction_bias as f32 [EXPERTS]
    # the routed experts where SGLang's W4A16 path keeps them: row-major bytes
    "w13",  # fp4x2 [EXPERTS, 2 INTER, HIDDEN / 2]: gate rows, then up rows
    "s13",  # E8M0 [EXPERTS, 2 INTER, HIDDEN / 32]
    "w2",  # fp4x2 [EXPERTS, HIDDEN, INTER / 2]
    "s2",  # E8M0 [EXPERTS, HIDDEN, INTER / 32]
    "sig",  # f32 [65536]: torch.sigmoid of every bf16, by its bit pattern
)
# With the shared expert a stage of the launch, the table goes on with its weights;
# a dense layer's table holds its MLP's there.
SHARED_WEIGHTS = (
    "wsu",  # shared gate_up weight, e4m3fnuz [2 SHARED_INTER, HIDDEN], preshuffled
    "wsus",  # its weight_scale_inv, f32 [2 SHARED_INTER / 128, HIDDEN / 128]
    "wsd",  # shared down weight, e4m3fnuz [HIDDEN, SHARED_INTER], preshuffled
    "wsds",  # its weight_scale_inv, f32 [HIDDEN / 128, SHARED_INTER / 128]
    "swt",  # f32 [65536]: ``mlp.swiglu_table``
)
assert SHARED.inter == SHARED_INTER and SHARED.up_tasks == SHARED_UP_TASKS
assert DENSE.inter == DENSE_INTER


def mlp_of(key: LayerBuild):
    """The MLP the shared expert's stages run: the shared expert, or a dense layer's."""
    return DENSE if key.dense else SHARED


def stage_lds(key: LayerBuild) -> dict[str, int]:
    """The LDS words each stage of the launch needs while it runs (``layout.
    lds_plan``)."""
    need = {"norm": WAVES}
    if key.oproj == "stage":
        need["push"] = OPROJ.lds_words
    if key.router:
        need["router"] = RED_WORDS
        need["route"] = THREADS
    if key.routed:
        # a slot's rows of the activations, bf16, and a round's up chains' sums
        need["up"] = X_LDS_WORDS + (WAVES // 2) * 256
    if key.shared == "stage":
        need["sup"] = mlp_of(key).up_q.lds_words
        # with the routed experts the down linear is its own stage, its columns
        # kept in the pool for the combine
        down = shared_words(key) if shared_early(key) else mlp_of(key).down.lds_words
        need["combine"] = down
    return need


class Args:
    """The launch's arguments by name: a step tensor is a kernel parameter, a weight
    an entry of the layer's table, loaded where a stage asks for it."""

    def __init__(self, params: dict, wtab):
        self._params, self._wtab = params, wtab

    def __getitem__(self, name):
        if name in self._params:
            return self._params[name]
        at = (WEIGHTS + SHARED_WEIGHTS).index(name)
        return sload64(fx.Int64(self._wtab) + fx.Int64(8 * at))


@flyc.jit
def run_layer(c, bid):
    s, base, grid = c["S"], c["bases"], c["grid"]
    for task in range(first_task(bid, base["push"], grid), SEAM_TASKS, grid):
        if const_expr(c["key"].oproj == "stage"):
            stage_push(c, task)
        else:
            stage_push_in(c, task)
    gpu.barrier()
    for task in range(first_task(bid, base["reduce"], grid), SEAM_TASKS, grid):
        stage_sum(c, task)
    gpu.barrier()
    for t in range(first_task(bid, base["norm"], grid), s, grid):
        stage_norm(c, t)
    run_mlp(c, bid)
    for task in range(first_task(bid, base["final"], grid), SEAM_TASKS, grid):
        stage_final(c, task)


@flyc.jit
def run_mlp(c, bid):
    """The stages between the norm and the final all-reduce, on this CTA: the rows'
    XN (``xrdy``) to this rank's MoE partial at every rank. Another launch's builder
    that runs the layer's MLP between stages of its own calls this.

    The CTA's LDS pool is free on entry: ``stage_router``, ``stage_route`` and
    ``experts.fill_x`` store to it before any barrier of their own, so the caller
    leaves a workgroup barrier between its last load of the pool and this call. Here
    a stage that loads the pool is followed by a barrier before the next one stores
    to it, and the function returns past one."""
    s, base, grid = c["S"], c["bases"], c["grid"]
    if const_expr(c["key"].shared == "stage"):
        a = c["args"]
        if const_expr(not c["key"].dense):
            for t in range(first_task(bid, base["quant"], grid), s, grid):
                stage_quant(
                    c,
                    t,
                    HIDDEN,
                    c["xn"].value,
                    c["xrdy"],
                    c["xq"],
                    c["xs"],
                    c["xqf"],
                    by_step=SHARED.by_step,
                )
        mlp = mlp_of(c["key"])
        for task in range(first_task(bid, base["sup"], grid), mlp.up_tasks, grid):
            stage_up_q(
                c,
                task,
                mlp,
                c["xq"],
                c["xs"],
                c["xqf"],
                a["wsu"],
                a["wsus"],
                a["swt"],
                c["smid"],
                c["smidf"],
            )
    if const_expr(c["key"].router):
        for task in range(first_task(bid, base["router"], grid), router_tasks(s), grid):
            stage_router(c, task)
        for t in range(first_task(bid, base["route"], grid), s, grid):
            stage_route(c, t)
    if const_expr(c["key"].routed):
        load_table(c, bid)
        run_up(c, bid)
        if const_expr(shared_early(c["key"])):
            # while the slot's other CTAs finish their up tasks
            first = first_task(bid, base["combine"], grid)
            for task in range(first, SEAM_TASKS, grid):
                stage_shared_down(c, task)
            gpu.barrier()
        run_down(c, bid)
    for task in range(first_task(bid, base["combine"], grid), SEAM_TASKS, grid):
        stage_combine(c, task)
    gpu.barrier()


@flyc.jit
def finish(c, epoch, ep, tag):
    """Every CTA marks the launch done after its work; CTA 0 waits for the marks
    and moves the epoch on. ``c["grid"]``: the launch's CTAs, ``common.plan.BLOCKS``
    without it."""
    tid, bid = c["tid"], fx.block_idx.x
    cta_sync(drain=True)
    if (tid == 0) & (bid != c["key"].drop_mark):
        sync_release("agent")
        store32(epoch, EPOCH_MARKS + bid, tag, "agent")
    epoch_end({"bid": bid, "tid": tid}, epoch, ep, c.get("grid", BLOCKS))


def build_layer(key: LayerBuild):
    """The ``@flyc.jit`` launcher of one rank's launch ``key``.

    launch(attn, res_in, res_out, out, slots, shared_in, wtab, scratch, sym, peers,
    rank, epoch, mode, stream): addresses, but for the rank and the mode (0: return
    at once, the build's compile). ``wtab``: the layer's weights (``WEIGHTS``);
    ``scratch``: ``layout.scratch_bytes`` of this width; ``sym`` / ``peers``: this
    rank's peer buffer and every rank's; ``epoch``: ``EPOCH_WORDS`` int32, the guard
    block first.
    """
    # the shared helpers (``common.ops``) emit the instructions of the process's target
    assert GFX942, f"minimax_m31/gfx942 builds for gfx942 (MI300X), not for {ARCH}"
    s, tp = key.rows, key.tp
    assert tp <= guard.FLAG_WORDS
    layout = scratch_layout(key)
    plan = lds_plan(key, stage_lds(key))
    half = peer_half_bytes(tp)
    bases = stage_bases(key)
    keyed = key_tuple(key, SOURCES)
    fault_site = key.fault_site if key.fault_site else None
    keep_words, pool_words = plan["keep"], plan["pool"]

    @fx.struct
    class Lds:
        keep: fx.Array[fx.Int32, keep_words, 16]
        pool: fx.Array[fx.Float32, pool_words, 16]

    @flyc.kernel(name=kernel_name(key), known_block_size=[THREADS, 1, 1])
    def klayer(
        attn: Int64,
        res_in: Int64,
        res_out: Int64,
        out: Int64,
        slots: Int64,
        shared_in: Int64,
        wtab: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        mode: Int32,
    ):
        _ = keyed
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=tp,
                flags_offset=flags_offset(tp),
                fault_site=fault_site,
                fault_after=key.fault_after,
                stop=key.stop,
            )
        ):
            if mode != 0:
                bid = fx.block_idx.x
                tid = fx.thread_idx.x
                lds = fx.SharedAllocator().allocate(Lds).peek()
                ep = load32(epoch, 0, "agent")
                tag = ep + 1
                raw = peer_bases(peers, tp)
                # a launch's pairs go to its parity's half: a rank's next launch
                # does not write what a slower rank still reads
                par = fx.Int64(ep & 1) * fx.Int64(half)
                params = {
                    "attn": attn,
                    "res_in": res_in,
                    "res_out": res_out,
                    "out": out,
                    "slots": slots,
                    "shared_in": shared_in,
                }
                assert tuple(params) == STEP_ARGS
                c = {
                    "key": key,
                    "S": s,
                    "tp": tp,
                    "grid": key.grid,
                    "bases": bases,
                    "tid": tid,
                    "lane": tid % 64,
                    "wave": tid // 64,
                    "rank": rank,
                    "mb": Mailbox(tag),
                    # the stage's own LDS (``stage_lds``), and what the launch keeps
                    "pool": lds.pool.ptr,
                    "red": lds.pool.ptr,
                    "tab": lds.keep.ptr,
                    "own": preg(sym + par, 0, "peer"),
                    "peer": [preg(b + par, 0, "peer") for b in raw],
                    "args": Args(params, wtab),
                    "T": table_layout(key),
                }
                for region, (off, _) in layout.items():
                    c[region] = sreg(scratch, off, region)
                c["vmask"] = valid_mask(c)
                run_layer(c, bid)
                finish(c, epoch, ep, tag)

    @flyc.jit
    def launch(
        attn: Int64,
        res_in: Int64,
        res_out: Int64,
        out: Int64,
        slots: Int64,
        shared_in: Int64,
        wtab: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        mode: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        klayer(
            attn,
            res_in,
            res_out,
            out,
            slots,
            shared_in,
            wtab,
            scratch,
            sym,
            peers,
            rank,
            epoch,
            mode,
        ).launch(grid=(key.grid,), block=(THREADS,), stream=stream)

    return launch


def launch_descriptor(launch) -> bytes:
    """The 64-byte AMDHSA kernel descriptor of a compiled launch (``launch``: the
    launcher ``build_layer`` returned, after its first call or its compile): the
    ``<kernel>.kd`` symbol of the code object FlyDSL holds."""
    import struct

    from flydsl._mlir import ir
    from flydsl._mlir.dialects import gpu as gpu_dialect
    from flydsl.compiler.jit_function import _create_mlir_context

    compiled = getattr(launch, "_last_compiled", None)
    if compiled is None:
        raise RuntimeError("the launch is not compiled yet")
    objects = []

    def visit(op):
        if op.name == "gpu.binary":
            objs = ir.ArrayAttr(op.attributes["objects"])
            objects.append(gpu_dialect.ObjectAttr(objs[0]).object)
        return ir.WalkResult.ADVANCE

    with _create_mlir_context():
        ir.Module.parse(compiled[1].ir).operation.walk(visit)
    if len(objects) != 1:
        raise RuntimeError(f"expected one code object, found {len(objects)}")
    elf = bytes(objects[0])
    # ELF64 little-endian: the section headers, then the symbol table
    shoff, shentsize, shnum = (
        struct.unpack_from("<Q", elf, 0x28)[0],
        *struct.unpack_from("<HH", elf, 0x3A),
    )
    sections = [
        struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize)
        for i in range(shnum)
    ]
    for _, sh_type, _, _, sh_off, sh_size, sh_link, _, _, sh_entsize in sections:
        if sh_type not in (2, 11):  # SHT_SYMTAB, SHT_DYNSYM
            continue
        str_off = sections[sh_link][4]
        for off in range(sh_off, sh_off + sh_size, sh_entsize or 24):
            st_name, _, _, st_shndx, st_value, st_size = struct.unpack_from(
                "<IBBHQQ", elf, off
            )
            end = elf.index(b"\0", str_off + st_name)
            if elf[str_off + st_name : end].endswith(b".kd") and st_size == 64:
                sec = sections[st_shndx]
                at = sec[4] + st_value - sec[3]
                return elf[at : at + 64]
    raise RuntimeError("the code object has no kernel descriptor")


def assert_resident(launch, what: str = "") -> dict:
    """The build-time budget of a compiled launch on gfx942 (``layout.
    check_descriptor``): its LDS within a workgroup's 64 KB, at most 256 vector
    registers and accumulators, no stack. LLVM only prints when the LDS is past the
    limit, and a launch past the registers is not resident on 256 compute units, so
    its waits would never end. Raises ``AssertionError``; returns the numbers."""
    return check_descriptor(launch_descriptor(launch), what or "this launch")


__all__ = [
    "EPOCH_WORDS",
    "SHARED_WEIGHTS",
    "STEP_ARGS",
    "WEIGHTS",
    "assert_resident",
    "build_layer",
    "launch_descriptor",
]
