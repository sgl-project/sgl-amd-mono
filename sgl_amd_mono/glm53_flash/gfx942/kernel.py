# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm-project/vllm at ca328e297b (Apache-2.0):
# vllm/models/glm5next/amd/ops/mono/ffn/kernel.py, itself adapted from
# ROCm/aiter#6173 at c39b56c36 (Apache-2.0 License),
# Copyright (c) 2025 FlyDSL Project Contributors:
# aiter/ops/flydsl/kernels/glm5_mono/glm/kernel.py
# Adapted from sgl-project/sgl-amd-mono#268 at 53ef802e1f (Apache-2.0):
# sgl_amd_mono/glm53_flash/gfx950/kernel.py (the block-FP8 experts: their f32
# 128 x 128 block scales and weight tiles, the MoE inputs polled in parts)
# ruff: noqa: B008, B023, E501, SIM102

"""GLM-5.3-Flash decoder-layer monokernel on gfx942 (MI300X): one persistent launch
per TP rank.

``grid = 256 CTAs x 512 threads`` (256 of an MI300X's 304 CUs, one CTA each) runs one
MoE layer for this rank's TP shard: with ``kda`` its attention first
(``build_flash_kernel``), then its FFN::

    seam: TP sum of the attention partials -> mHC post -> R' + mix partials
      -> gate: mixes -> pre / post / comb (Sinkhorn) -> RMSNorm'd FFN input row
         and its FP8 activation blocks
      -> router GEMV (bf16) -> sigmoid scores
      -> top-8 of 288 (sigmoid + bias) -> 1 shared + 8 routed expert up/gate,
         clamped SiLU -> mid (bf16) -> mid FP8 quant -> expert down + route
         weighting -> MoE TP peer reduce -> x_out

The experts' weights are block FP8 (FNUZ E4M3 bytes with f32 128 x 128 scales, as
SGLang loads the checkpoint on gfx942).

What differs from the gfx950 launch's arithmetic (``gfx950/kernel.py``), each a
quantization point of the result:

- FP8 is FNUZ, and an activation the experts read as FP8 (the FFN input row, a
  (row, slot)'s mid) is quantized as SGLang quantizes it on gfx942 (AITER's
  ``per_1x128``): one f32 scale a 128-wide K block (``config.ACT_BLOCK``), the block's
  largest magnitude (at least ``config.ACT_FLOOR``) times f32(1 / 240), 240 being
  FNUZ's largest value; a value is stored as value x (1 / scale), rounded to nearest
  even. gfx950's launch takes a power of two a 32-wide block, which its scaled MFMA
  applies; here four K 32 FP8 MFMAs sum a block before its scale applies.
- The RMSNorm before the attention and before the FFN is SGLang's on gfx942 (fused
  into AITER's mHC pre): rstd from the mean square of the layer input before its
  rounding to bf16; the rounded input times the norm weight, then times rstd.
- A routed slot's mid is rounded to bf16 before its FP8 quantization (the hand-off
  between the up/gate tasks and the ``midq`` task that quantizes a whole slot), as
  SGLang's routed experts' is. The shared expert's is made as SGLang's two kernels
  make it on gfx942 (a block-scale GEMM, then AITER's fused clamp + SiLU +
  multiply): gate and up rounded to bf16, SiLU as gate / (1 + exp2(-gate x
  log2 e)) with a rounded division, the product left in f32 and quantized with
  the scale largest magnitude / 240 (a division, where ``per_1x128`` multiplies by
  f32(1 / 240)). Its FP8 bytes are then that kernel's but for the order of the
  gate and up sums.
- A K 32 bf16 product is two K 16 MFMAs: the same products, summed in another order.
- The seam adds a tile's mix partial over the ``HC_MULT`` streams in stream order
  from zero, at every width (``MIX_SPLIT = 1``). gfx950 groups the streams by how
  many threads the width leaves free ((0 + 1) + (2 + 3) at 8 rows, in order from 12
  rows up), so there a row's ``post`` and ``comb`` depend on how many rows share the
  step; here the same rows give the same bytes in a 6-row and in a 12-row launch.

Six more places take SGLang's arithmetic on gfx942 where the gfx950 launch has
another; each says why where it is done:

- The FFN side of the seam projects the streams before their rounding to bf16 and
  takes their sum of squares there, as SGLang's fused FFN boundary does at up to 16
  rows; the attention side reads the rounded streams (``run_seam``). The gfx950
  launch reads the rounded streams on both sides.
- Every division is ``div``: for an infinite divisor the quotient SGLang's operation
  gives, for a finite one above 2^126 (its reciprocal is below the smallest normal
  f32) the rounded quotient, and in the two mHC gates 0 there, as AITER's mHC
  kernels flush it (``flushed``). gfx950's is ``div_rn`` on the reciprocal as the
  instruction gives it.
- A router score is the reciprocal of 1 + exp2(t), t the logit times -log2(e) as
  AITER's router rounds that product (the ``router`` stage); gfx950's is the
  reciprocal of 1 + exp(-logit).
- The router adds its bias as the f32 the host holds (``load_bias``); the gfx950
  launch rounds it to bf16 first.
- A route weight is the score times the rounded quotient of the scale by the sum of
  the picked scores, added in pick order from zero, and 0 where that sum is 0
  (``route_top8``); gfx950 multiplies by the reciprocal of a tree's sum.
- The KDA short conv adds its products from zero, the state's taps oldest first and
  the new input's last (``conv_sum``); gfx950 starts from the new input's.

A stage whose bf16 input rows do not fit the 64 KB of LDS next to the launch's other
regions stages them ``layout.staged_rows`` at a time and keeps its weights in
registers between the groups; a row's sums do not depend on its group, nor on the
order a task takes the groups in (a CTA's next task on the same rows starts with the
group the last one left staged).

With ``FlashBuild.experts`` the MoE runs under expert parallel, as SGLang serves the
model on MI300X (``--ep-size`` = ``--tp-size``): a rank holds ``experts`` whole routed
experts (global ids ``rank * experts ..``, intermediate width ``inter``) and its TP
slice of the shared expert (width ``shared_inter``). Every rank routes every row; a
routed slot runs on the one rank that holds its expert, the shared expert on every
rank's slice, and the ranks' partial rows meet in the MoE reduce (``run_moe_rows``).
A (row, slot)'s sums are its own, so a row's result does not depend on the step's
other rows or on its place among them. The order of its sums, which a later version
keeps to give the same bits:

- up/gate, a (row, slot, intermediate value): a 128-wide K block's product is four
  K 32 FP8 MFMAs chained from zero, times the input block's scale, times the weight
  block's scale; the 32 blocks add in four groups of 8, each in block order from
  zero, then the groups in order from zero.
- mid: the clamped SwiGLU of the gate and up sums, rounded to bf16, then FP8 with one
  scale a 128-value block (SGLang's rule, above); the shared expert's as above,
  from the bf16 rounding of its sums and without a rounding of the product.
- down, a (row, hidden value): a slot's term is its mid's K blocks in 8 groups (of 2
  for a routed slot; the shared slice's 4 blocks one a group, and 4 empty groups),
  added as up/gate's, times the slot's route weight; the row adds, from zero, its
  routed slots on this rank in slot order, then the shared expert's slice.
- the reduce: each rank's partial rounded to bf16, the ranks added in rank order.

With ``FlashBuild.grouped`` the expert-parallel MoE runs expert-major
(``run_moe_units``): the rows that pick one of the rank's experts are the columns of
its MFMA tiles, so the expert's weights are read once for all of them (row-major
reads them once a row), and the shared expert's slice once for every row. No sum of a
row changes: a column of a tile holds the sums above of its (row, slot), in the same
order, the input block's scale applied a column; a row's terms are kept apart and
added as above (its slots on this rank in slot order, then the shared expert's
slice). Every row comes out the bytes the row-major stages give it, whatever the
other rows pick.

Every stage is a list of tasks; task ``t`` of a stage runs on CTA
``(stage_base + t) % 256`` and every CTA walks the stages in order. There is
no grid-wide barrier: dependencies only point to earlier stages and all CTAs
are co-resident, so every wait makes progress. One wait points into its own stage:
where a verify step's (request, head) is shared out over ``kda_parts`` CTAs, its
part 0 waits for the read-outs of its other parts. Those wait for nothing of that
stage, and a CTA then holds at most one kda task (the builder shares a head out
only where the stage has no more tasks than CTAs), so they run on CTAs of their
own and the wait makes progress as well. Each wait runs under the guard
(``common/guard.py``): past its deadline it flags every peer and stops the
launch, so no rank runs on with words that never arrived.

Mailboxes are tagged pairs ``(value, tag)`` with this launch's epoch as the tag;
a consumer polls the payload until the tags match. Each rank pushes its MoE
partial rows into every peer's symmetric buffer and sums the TP partials in
rank order, so every rank produces bit-identical outputs.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T, as_ir_value

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.arch import ARCH, GFX942
from sgl_amd_mono.common.epoch import kernel_symbol, spin_until
from sgl_amd_mono.common.ops import (
    FNUZ_MAX,
    KernArgs,
    ballot,
    bpermute_i32,
    div_rn,
    fp8_pack4,
)
from sgl_amd_mono.common.ops import fp8_to_bf16x8 as _fp8_to_bf16x8
from sgl_amd_mono.common.ops import fresh as fresh_i32
from sgl_amd_mono.common.ops import hw_exp as _exp
from sgl_amd_mono.common.ops import hw_exp2 as _exp2
from sgl_amd_mono.common.ops import hw_rcp as _rcp
from sgl_amd_mono.common.ops import hw_rsq as _rsq
from sgl_amd_mono.common.ops import (
    lanes_below,
    mfma_bf16,
    mfma_fp8_k128,
    popcount,
    read_lane_i32,
)
from sgl_amd_mono.common.ops import rsrc as _rsrc
from sgl_amd_mono.common.ops import uniform as _uniform
from sgl_amd_mono.common.ops import uniform_f32 as _uniform_f32
from sgl_amd_mono.common.ops import (
    wave_umax,
    write_lane_i32,
)
from sgl_amd_mono.common.ops import xred as _xred
from sgl_amd_mono.common.plan import kernel_sources, key_tuple
from sgl_amd_mono.common.stamps import TL_POINTS, stamp, stamp_begin, stamp_flush

from .config import (
    ACT_BLOCK,
    ACT_FLOOR,
    DIV_BIG,
    DIV_DOWN,
    EPS,
    FP8_BLOCK,
    GLOBAL_INTER,
    HC_EPS,
    HC_MULT,
    HC_POST_MULT,
    HIDDEN,
    KDA_DIM,
    KDA_LOWER_BOUND,
    KPOOL,
    L2_EPS,
    MOE_SLOTS,
    N_EXPERTS,
    O_NORM_EPS,
    ROUTE_NEG_LOG2E_HI,
    ROUTE_NEG_LOG2E_LO,
    ROUTE_SCALE,
    ROUTER_CANDIDATES,
    SHARED_EXPERT,
    SINKHORN_ITERS,
    SWIGLU_LIMIT,
    TOP_K,
    VOCAB,
    FlashShard,
)
from .layout import (
    BOX_LINE,
    BOX_WORDS,
    DUG_TILE,
    FGB_TILE,
    HEAD_TILE,
    IN_TILE,
    N_MIX,
    N_ROUTER,
    N_ROW_TILES,
    NO_DSA,
    NO_GROUPED,
    NO_TP_MOE,
    O_TILE,
    PMIX,
    ROW_BT,
    ROW_POOL_SLOT,
    ROW_POS,
    ROW_SLOT,
    ROW_TAIL_SLOT,
    ROW_WORDS,
    STEP_COUNTS,
    STEP_TAB,
    TL_MARKS,
    XQ_BLOCKS,
    box_lines,
    check_descriptor,
    ep_mid_chunks,
    ep_ug_split,
    ep_unit_rows,
    ep_units_max,
    ep_xq_chunks,
    layout,
    lds_plan,
    mid_row,
    row_groups,
    sample_wave_batches,
    stage_tasks,
    staged_rows,
)
from .tiles import (
    BLOCKS,
    CM_DEV,
    CM_SYS,
    LAYER_SLOTS,
    POLL_MAX,
    ROUTER_TILE,
    ROW_TILE,
    THREADS,
    UG_TILE,
    WAVES,
)

SOURCES = kernel_sources(__name__)
# each built launch's LDS plan (``layout.lds_plan``), by kernel symbol
LDS_REPORT: dict = {}


def dpp_f32(old, src, ctrl, bank_mask=0xF):
    """``src`` moved across lanes by the DPP control ``ctrl`` into the 4-lane banks
    of ``bank_mask``; the other lanes keep ``old``."""
    return fx.Int32(
        update_dpp_i32(
            fx.Float32(old).bitcast(fx.Int32),
            fx.Float32(src).bitcast(fx.Int32),
            ctrl,
            0xF,
            bank_mask,
            False,
        )
    ).bitcast(fx.Float32)


def dpp_quad_bcast(k):
    """DPP control: lane ``k`` of each quad to the whole quad."""
    return 0x55 * k


def dpp_row_shl(n):
    """DPP control: lane l of each 16-lane row reads lane l + n."""
    return 0x100 + n


def dpp_row_shr(n):
    """DPP control: lane l of each 16-lane row reads lane l - n."""
    return 0x110 + n


# 5-key descending sorting network (lane's router candidates)
SORT5 = ((0, 1), (3, 4), (2, 4), (2, 3), (0, 3), (0, 2), (1, 4), (1, 3), (1, 2))
# equal keys go to the lower tie rank (AITER's grouped top-k order); a pick's wave
# maximum is (RANK_BASE - rank) << ID_BITS | id
RANK_BASE = 2047
ID_BITS = 9
assert N_EXPERTS < 1 << ID_BITS and ROUTER_CANDIDATES == 5


def tie_rank(expert):
    """AITER's ``legacy_topk_tie_rank``: the lane order in which its one-wave grouped
    top-k (vec4 per lane, lane + 64 r) keeps one of two equal scores."""
    vec4 = expert >> 2
    lane = vec4 & 63
    lane_rank = (
        ((~lane) & 0x38)
        | ((((lane >> 2) ^ (lane >> 3)) & 1) << 2)
        | ((lane & 3) ^ (((lane >> 2) & 1) * 3))
    )
    return (lane_rank << 5) | (((vec4 >> 6) << 2) | (expert & 3))


class _Guard(guard.Guard):
    """The launch's guard, with the deadline and the stop words read wave-uniform, so
    the waits' stop decisions stay scalar."""

    def deadline(self):
        d = super().deadline()
        lo = _uniform(fx.Int32(d & fx.Int64(0xFFFFFFFF)))
        hi = _uniform(fx.Int32(d >> 32))
        return (fx.Int64(hi) << 32) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))

    def stopped(self):
        """``Guard.stopped`` over ``guard.ERROR_WORDS``, read wave-uniform."""
        words = [self._word(i) for i in guard.ERROR_WORDS]
        own = words[0]
        for w in words[1:]:
            own = own | w
        return _uniform(own | self.flags()) != 0


def launch_descriptor(launch) -> bytes:
    """The 64-byte AMDHSA kernel descriptor of a compiled launch (``launch``: the
    ``@flyc.jit`` launcher ``build_flash_kernel`` returned, after its first call or
    its compile): the ``<kernel>.kd`` symbol of the code object FlyDSL holds. It is
    read through names FlyDSL does not promise to keep (the launcher's
    ``_last_compiled``, ``jit_function._create_mlir_context``); a FlyDSL that changes
    them fails here, when a launch is built, and in
    ``test/kernels/test_glm53_flash_gfx942_compile.py``, which reads the descriptor
    of every launch it compiles."""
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


def assert_resident(launch) -> dict:
    """The build-time budget of a compiled launch on gfx942 (``layout.
    check_descriptor``): its LDS within a workgroup's 64 KB, at most 256 vector
    registers and accumulators, no stack. LLVM only prints when the LDS is past the
    limit, and a launch past the registers is not resident on 256 compute units, so
    its waits would never end. Raises ``AssertionError``; returns the numbers."""
    return check_descriptor(launch_descriptor(launch), getattr(launch, "__name__", ""))


class FlashBuild(msgspec.Struct, frozen=True):
    """One launch kind at one width; every field is a scalar of the JIT cache key
    (``plan.key_tuple``)."""

    rows: int
    tp: int
    launches_per_step: int  # this kind's launches a step: the epoch's layer stride
    inter: int  # this rank's expert intermediate width
    kda: bool = False
    conv_dim_first: bool = False  # KDA conv state [slots, 3P, 3], else [slots, 3, 3P]
    # with kda: the recurrent state and its verify scratch in bf16 (SGLang's
    # --mamba-ssm-dtype bfloat16), else f32; the math stays f32 either way
    state_bf16: bool = False
    # The sparse-attention launch and its fields (max_pools, the q / kv / o
    # projections' formats, select_ctas, kv_fp8): the spec fills one key type for
    # every ISA. gfx942 builds no such launch (SGLang's own layer runs those layers
    # between the launches): ``dsa`` is refused, the other fields only name the kernel.
    dsa: bool = False
    max_pools: int = 0  # kpool pools a sparse-attention row scores at most
    # which of q_a | kv_a, q_b and o_proj are FP8 with 128 x 128 block scales
    qkv_fp8: bool = True
    qb_fp8: bool = True
    o_fp8: bool = True
    # FP8 weights in AITER's (16, 16) preshuffled layout, as SGLang's gfx950
    # block-FP8 linear method leaves them
    qkv_shuffled: bool = False
    qb_shuffled: bool = False
    o_shuffled: bool = False
    # SGLANG_AMD_MONO_FAULT_INJECT: the wait this rank stalls at (0: none), once
    # fault_after steps have run
    fault_site: int = 0
    fault_after: int = 0
    # with kda: the dense MLP of layers 0-2 instead of the MoE; its FP8 gate | up and
    # down in AITER's (16, 16) preshuffled layout with dense_shuffled
    dense: bool = False
    dense_shuffled: bool = False
    # the model's tail instead of a layer
    head: bool = False
    # with kda: the step's first launch, from the step's tokens
    tokens: bool = False
    # an MTP verify step's rows a request (its draft chain; 1: decode): request r
    # holds rows r * verify .., and rows past the width's whole requests are pads
    verify: int = 1
    # False: a failed wait keeps the launch running and leaves its error words (tests)
    stop: bool = True
    # the expert-major MoE (with ``experts``; not with dense or head): an expert's
    # weights are read once for every row that picks it (``run_moe_units``), every
    # row's sums those of the row-major stages (``run_moe_rows``): the same bytes
    grouped: bool = False
    # with dsa: a row's pool select on a CTA a slice of its pools (``isel_slices``)
    # past ISEL_ONE_POOLS pools, else on one CTA; both select the same pools in the
    # same order
    select_ctas: bool = True
    # the routed and shared experts as FP8 (FNUZ) in AITER's (16, 16) preshuffled
    # layout with f32 128 x 128 block scales: the only experts this ISA serves (the
    # MXFP4 ones need gfx950's scaled MFMA), so every MoE launch sets it
    expert_fp8: bool = False
    # with dsa: MLA latent cache as raw per-tensor FP8 (FNUZ; HIP TileLang / AITER /
    # Triton layout, 512 values a slot, no block scales), else bf16
    kv_fp8: bool = False
    # expert parallel (SGLang's ep_size == tp_size): the routed experts this rank
    # holds whole (``inter`` is then a whole expert's width), global ids
    # rank * experts ..; N_EXPERTS: a slice of every expert (``inter`` wide) on every
    # rank. 0, gfx950's stages for experts sliced by TP, is refused for a MoE launch
    # (``NO_TP_MOE``)
    experts: int = 0
    # the shared expert's intermediate width on this rank (always a TP slice);
    # 0: ``inter``
    shared_inter: int = 0
    # a test-only build: the layer check's ``--timeline`` and the compile test ask
    # for it, no environment variable reads it and a server never builds it. Thread 0
    # of each CTA stores the 100 MHz clock at its stage marks (``layout.TL_MARKS``)
    # in a row of the CTA's LDS; at the launch's end the row goes to the scratch
    # region ``timeline``, int64 [launches a step, CTAs, ``stamps.TL_POINTS``]. A
    # launch that a failed wait stops does not reach its end: its marks are lost
    timeline: bool = False
    # a verify step's KDA state update: the CTAs a (request, head)'s 128 state rows
    # are shared out over (1, 2 or 4; ``run_kda_verify``). A state row runs the same
    # instructions whichever CTA holds it, so the launch's bytes are those of 1
    kda_parts: int = 1


def build_flash_kernel(key: FlashBuild):
    """Return the ``@flyc.jit`` launcher of one rank's decoder layer for
    ``key.rows`` rows; with ``kda`` the whole KDA decoder layer (attention-side
    mHC, projections, short conv, gated delta rule, gated RMSNorm, o_proj and its
    TP reduce) runs first. A sparse-attention layer (``dsa``) has no launch on
    gfx942: the key is refused, and the step runs SGLang's own layer for it.
    The shared expert is read from ``w_sh_*`` (one expert each), not the routed
    tensors, so it may be fused into them or stored apart.

    With ``dense`` (and ``kda``) the FFN is the dense FP8 SwiGLU MLP of layers 0-2.
    With ``head`` the launch is the model's tail: the owed mHC post, the stream mean,
    the final RMSNorm (``g_norm``), this rank's LM-head rows (``w_r``) and the logits'
    all-gather into ``x_out`` (f32 [S, VOCAB]). With ``tokens`` (and ``kda``) the
    launch takes the step's tokens (``dsa_tab``: ``STEP_TAB``; ``state_idx``: SGLang's
    KDA slots of the step's rows) instead of x, sums the ranks' embedding rows, and
    writes the step's KDA slot and row tables; the width's rows past the step's are
    pads.
    """
    # the shared helpers (``common.ops``) emit the instructions of the process's target
    assert GFX942, (
        f"glm53_flash/gfx942 builds for gfx942 (MI300X) only; this process builds for {ARCH}"
    )
    S, W, launches_per_step = key.rows, key.tp, key.launches_per_step
    kda, dsa, max_pools = key.kda, key.dsa, key.max_pools
    conv_dim_first = key.conv_dim_first
    STATE_BF16 = kda and key.state_bf16
    STATE_BYTES = 2 if STATE_BF16 else 4
    fault_site, fault_after = key.fault_site, key.fault_after
    dense, head, tokens = key.dense, key.head, key.tokens
    # a verify step: VL rows a request, NREQ whole requests in the width
    VL = key.verify
    VERIFY = VL > 1
    NREQ = S // VL
    assert 1 <= VL <= S
    assert 2 <= S <= 16 and 1 <= launches_per_step <= LAYER_SLOTS
    assert key.inter % 128 == 0
    assert not kda or S <= 16
    assert not dsa, NO_DSA
    assert not dense or kda
    assert not head or not kda
    assert not tokens or kda
    SH = FlashShard(W)
    P, H, IN_ROWS = SH.kda_proj, SH.kda_heads, SH.kda_in_rows
    # the CTAs a (request, head) of a verify step is shared out over. A part takes the
    # task number of one of the request's VL rows; a head's part 0 waits on its other
    # parts, tasks of its own stage, so no CTA may hold two kda tasks (S * H tasks on
    # BLOCKS CTAs); and a thread of part 0 takes one pair of the other parts' read-outs
    # (VL rows of KDA_DIM - KDA_DIM / parts of them). A key that asks for a split where
    # one of these does not hold is built unsplit
    assert key.kda_parts in (1, 2, 4)
    KDA_PARTS = (
        key.kda_parts
        if kda
        and VERIFY
        and VL >= key.kda_parts
        and S * H <= BLOCKS
        and VL * (KDA_DIM - KDA_DIM // key.kda_parts) // 2 <= THREADS
        else 1
    )
    DENSE_SH = key.dense_shuffled
    EXPERT_FP8 = key.expert_fp8
    TIMELINE = key.timeline
    assert len(TL_MARKS) <= TL_POINTS
    assert not EXPERT_FP8 or not (dense or head)
    assert EXPERT_FP8 or dense or head, (
        "gfx942: the MoE launch reads block-FP8 experts only (MXFP4 experts need "
        "gfx950's scaled MFMA)"
    )
    # expert parallel: this rank's routed experts (global ids rank * N_LOCAL .., whole:
    # width key.inter) and its slice of the shared expert (width SHARED_INTER); the
    # MoE then runs a (row, slot) at a time (``run_moe_rows``). Without it every
    # expert is a 1/TP slice of one width (gfx950's stages).
    EP_MOE = key.experts > 0 and not (dense or head)
    N_LOCAL = key.experts
    SHARED_INTER = key.shared_inter or key.inter
    assert not EP_MOE or (N_EXPERTS % N_LOCAL == 0 and SHARED_INTER % 128 == 0), (
        "expert parallel: whole experts a rank"
    )
    # the ranks' experts are the model's: N_LOCAL whole ones a rank from rank *
    # N_LOCAL, or (N_LOCAL = N_EXPERTS) every rank's 1 / tp slice of each of them,
    # ``inter`` wide. Whole experts on every rank would be added once a rank
    sliced = N_LOCAL == N_EXPERTS and key.inter * W == GLOBAL_INTER
    assert not EP_MOE or N_LOCAL * W == N_EXPERTS or sliced, (
        "expert parallel: a rank holds N_EXPERTS / tp whole experts or a slice of all"
    )
    # the down stage takes a mid's K blocks max(1, blocks // WAVES) a wave, on WAVES
    # waves: every block where a mid has at most WAVES of them or a whole number a
    # wave. The mid quant gives a thread 4 values of the shared expert's mid
    mid_blocks = [k // ACT_BLOCK for k in (key.inter, SHARED_INTER)]
    assert not EP_MOE or all(n <= WAVES or n % WAVES == 0 for n in mid_blocks), (
        "expert parallel: the down stage would leave K blocks of a mid out"
    )
    assert not EP_MOE or SHARED_INTER <= 4 * THREADS, (
        "expert parallel: the shared expert's mid is wider than a CTA quantizes"
    )
    assert EP_MOE or dense or head, NO_TP_MOE
    GROUPED = key.grouped
    assert not GROUPED or EP_MOE, NO_GROUPED
    assert W <= guard.FLAG_WORDS
    if head:
        name = kernel_symbol(
            "glm53_flash_tail", s=S, tp=W, **({"t": 1} if TIMELINE else {})
        )
    else:
        extra = {
            k: 1
            for k, on in (
                ("n", dense),
                ("e", tokens),
                ("g", GROUPED),
                ("b", kda and key.state_bf16),
                ("f", EXPERT_FP8),
            )
            if on
        }
        if VERIFY:
            extra["v"] = VL
        if EP_MOE:
            extra["x"] = N_LOCAL
        if TIMELINE:
            extra["t"] = 1
        if KDA_PARTS > 1:
            extra["p"] = KDA_PARTS
        name = kernel_symbol(
            "glm53_flash_layer",
            s=S,
            tp=W,
            k=int(kda),
            d=int(dsa),
            q=int(key.qkv_fp8),
            h=int(key.qkv_shuffled or key.qb_shuffled or key.o_shuffled or DENSE_SH),
            **extra,
        )
    keyed = key_tuple(key, SOURCES)
    # the KDA layer reads its prologue's loads only before the first stage (the dense,
    # the token and the tail launches keep theirs)
    PRO = kda and not dense and not tokens
    # at 4 rows or fewer; kept from the gfx950 launch. No width a server builds on
    # gfx942 (6 and 12 rows) takes it, and no gfx942 test builds one that does
    EARLY = PRO and S <= 4
    expert_inter = key.inter
    SHARED = SHARED_EXPERT
    G = BLOCKS
    EP_ARGS = (N_LOCAL, SHARED_INTER) if EP_MOE else (0, 0)
    SC, SY = layout(
        S, W, expert_inter, kda, dsa, max_pools, dense, head, tokens, GROUPED, *EP_ARGS
    )
    if KDA_PARTS > 1:
        # past the launch's own mailboxes, whose offsets stay the unsplit launch's: the
        # read-outs a head's other parts hand its part 0, packed as ``o_in`` is
        SC["kda_o"] = SC["_bytes"]
        SC["_bytes"] += S * P // 2 * 8
    if TIMELINE:
        # past the mailboxes: a row of marks a (launch of the step, CTA)
        SC["timeline"] = SC["_bytes"]
        SC["_bytes"] += launches_per_step * G * TL_POINTS * 8
    # producers of each box: the gates' rows and the kda heads
    BOXES = {"box_a_in": S, "box_a": S, "box_o_in": S * H}
    assert not kda or S * H % BOX_WORDS == 0
    # a down task of the dense MLP and of the MoE: one MFMA tile of output rows
    DN_TILE = HIDDEN // BLOCKS
    # a routed up/gate task's MFMA row groups (two gate, two up)
    UG_RG = 4
    # The LDS (``layout.lds_plan``, which refuses a launch past gfx942's 64 KB): the
    # X region is every stage's staging area in turn. Its users: one router row (bf16)
    # and its mix sums, a row's FP8 FFN input (ug), the seam
    # tile (x_attn + R', R after the layer's own attention, the tile's mix weights),
    # a (row, slot)'s FP8 mid (down); with KDA a group of rows' bf16 attention input
    # (inproj) and o (oproj); a group of rows' dense mid; the tail's normed rows. A
    # timeline build's row of marks is an array of its own past it, in the same budget
    TL_ROW = TL_POINTS if TIMELINE else 0
    PLAN = lds_plan(
        S, W, expert_inter, kda, dsa, dense, head, GROUPED, VL, *EP_ARGS, marks=TL_ROW
    )
    LDS_REPORT[name] = PLAN
    X_WORDS = PLAN["X_WORDS"]
    LDS_KEYS = PLAN["LDS_KEYS"]
    RED_WORDS = PLAN["RED_WORDS"]
    MISC_OFF = X_WORDS
    MISC_WORDS = PLAN["MISC_WORDS"]
    KEYS_OFF = MISC_OFF + MISC_WORDS
    DNW_OFF = KEYS_OFF + LDS_KEYS
    RED_OFF = DNW_OFF + S * MOE_SLOTS
    OUT_OFF = RED_OFF + RED_WORDS
    OUT_WORDS = PLAN["OUT_WORDS"]
    assert OUT_WORDS >= max(S * ROW_TILE, S * 2 * UG_TILE, S * DN_TILE)
    RT_WORDS = 0
    if GROUPED:
        # the expert-major MoE's route table, past OUT: the row mask (a word: bit s
        # is row s) and the first pick of each of the rank's experts, the units
        # (index among the rank's experts | rows - 1 << 9 | first pick << 13) in
        # expert order, the routed picks (row * MOE_SLOTS + slot) by expert then
        # row, scan sums, units
        EP_CAP = ep_unit_rows(S)
        U_MAX = ep_units_max(S, N_LOCAL)
        RT_MASK = OUT_OFF + OUT_WORDS
        RT_POFF = RT_MASK + N_LOCAL
        RT_UNIT = RT_POFF + N_LOCAL
        RT_PICK = RT_UNIT + U_MAX
        RT_WSUM = RT_PICK + S * TOP_K
        RT_N = RT_WSUM + WAVES
        RT_WORDS = RT_N + 1 - RT_MASK
        assert N_LOCAL <= min(THREADS, 1 << 9) and S * MOE_SLOTS <= THREADS
        assert EP_CAP <= 16 and S * TOP_K < 1 << 16
    assert RT_WORDS == PLAN["RT_WORDS"]
    WORK_WORDS = OUT_OFF + OUT_WORDS + RT_WORDS
    assert WORK_WORDS == PLAN["WORK_WORDS"]

    order = stage_tasks(S, expert_inter, W, kda, dsa, dense, head, GROUPED, *EP_ARGS)
    base, acc = {}, 0
    for stage, n in order:
        base[stage] = acc % G
        acc += n

    # The launch's arguments in order (their bytes in the kernarg segment). A stage
    # may re-read its own from the segment (``ka``) instead of the kernel's
    # parameters: a parameter is held in scalar registers from the launch's start
    # to its last use, and the launch has few to spare.
    ARGS = tuple(
        (n, 4 if n in ("pt_stride", "rank", "layer") else 8)
        for n in (
            "attn_part res_in post_in comb_in hc_fn hc_scale hc_base g_norm res_out "
            "post_out comb_out x_out w_r bias w_ug s_ug w_dn s_dn w_sh_ug s_sh_ug "
            "w_sh_dn s_sh_dn hc_a_fn hc_a_scale hc_a_base g_in w_in w_fb w_gb conv_w "
            "a_log dt_bias w_on w_o conv_state rec_state state_idx conv_stride "
            "rec_stride inter_rec inter_conv inter_rec_stride inter_conv_stride "
            "dsa_tab dsa_rows page_table pt_stride scratch sym peers step rank layer"
        ).split()
    )
    ka = KernArgs(ARGS)

    @fx.struct
    class Smem:
        work: fx.Array[fx.Float32, WORK_WORDS, 16]

    # a timeline build's row of stage marks (only such a build allocates it)
    @fx.struct
    class Tmem:
        marks: fx.Array[fx.Int64, TL_POINTS, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def flash_ffn_kernel(
        attn_part: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        g_norm: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        x_out: Int64,
        w_r: Int64,
        bias: Int64,
        w_ug: Int64,
        s_ug: Int64,
        w_dn: Int64,
        s_dn: Int64,
        w_sh_ug: Int64,
        s_sh_ug: Int64,
        w_sh_dn: Int64,
        s_sh_dn: Int64,
        hc_a_fn: Int64,
        hc_a_scale: Int64,
        hc_a_base: Int64,
        g_in: Int64,
        w_in: Int64,
        w_fb: Int64,
        w_gb: Int64,
        conv_w: Int64,
        a_log: Int64,
        dt_bias: Int64,
        w_on: Int64,
        w_o: Int64,
        conv_state: Int64,
        rec_state: Int64,
        state_idx: Int64,
        conv_stride: Int64,
        rec_stride: Int64,
        inter_rec: Int64,
        inter_conv: Int64,
        inter_rec_stride: Int64,
        inter_conv_stride: Int64,
        dsa_tab: Int64,
        dsa_rows: Int64,
        page_table: Int64,
        pt_stride: Int32,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        step: Int64,
        rank: Int32,
        layer: Int32,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tid % 64
        wave = tid // 64
        allocator = fx.SharedAllocator()
        lds = allocator.allocate(Smem).peek()
        # a timeline build: this CTA's row of marks, in LDS until the launch ends
        tls = allocator.allocate(Tmem).peek().marks.ptr if TIMELINE else None
        xs = lds.work.ptr
        misc = xs + MISC_OFF
        keys = fx.recast_iter(fx.Int32, xs + KEYS_OFF)
        dnw = xs + DNW_OFF
        red = xs + RED_OFF
        outs = xs + OUT_OFF
        v4f = fx.Vector.make_type(4, fx.Float32)

        def mark(point):
            """A timeline build: thread 0 stores the clock at mark ``point``
            (``layout.TL_MARKS``) in this CTA's row in LDS (``stamps.stamp``): a mark
            is no global store, and no register holds an address between the stages.
            The last mark is a launch's end: behind it the row goes to this CTA's row
            of this launch in scratch, a word a thread (``stamps.stamp_flush``), its
            address rebuilt from the kernarg segment. A launch that a failed wait
            stops does not come to its last mark and leaves its row as it was."""
            if const_expr(TIMELINE):
                stamp(True, tls, tid, TL_MARKS.index(point))
                if const_expr(point == TL_MARKS[-1]):
                    a = ka("scratch", "layer")
                    row0 = fx.Int64(a.layer) * fx.Int64(G * TL_POINTS * 8)
                    at = a.scratch + fx.Int64(SC["timeline"]) + row0
                    stamp_flush(True, tls, at, tid, bid, TL_POINTS)

        if const_expr(TIMELINE):
            stamp_begin(True, tls, tid, TL_POINTS, mark0=False)
        mark("entry")

        # this launch's epoch: every mailbox tag must equal it. ``step`` is the
        # guard block, whose word 0 the host bumps once a decode step; ``layer``
        # makes the tag unique per layer within the step.
        def read_epoch(step_word):
            step_value = _uniform(step_word)
            tag = step_value * launches_per_step + layer + 1
            peer_slot = (step_value * launches_per_step + layer) & 1
            return tag, peer_slot

        def read_peer(pv):
            return (fx.Int64(_uniform(pv[1])) << 32) | fx.Int64(
                fx.Uint32(_uniform(pv[0]))
            )

        def peer_load():
            # One wave sends to one peer, so retain only that wave's destination.
            return fx.Vector(
                bo.buffer_load(
                    _rsrc(peers), fx.min(wave, W - 1) * 2, vec_width=2, dtype=T.i32
                )
            )

        step_word = bo.buffer_load(_rsrc(step), 0, vec_width=1, dtype=T.i32)
        if const_expr(PRO):
            # The prologue's loads go out together, before anything waits for one: the
            # step counter and this wave's peer. They are read just before the first
            # stage (the epoch below).
            pv = peer_load()
        else:
            tag, peer_slot = read_epoch(step_word)
            if const_expr(not tokens):
                peer_dst = read_peer(peer_load())
        _ = keyed

        def peer_base():
            """This wave's peer's symmetric buffer. The launch from the tokens loads
            it where it pushes: held from the launch's start it takes a scalar pair
            that launch does not have (its code would reserve stack for it)."""
            if const_expr(tokens):
                return read_peer(peer_load())
            return peer_dst

        # ------------------------------------------------------------ helpers
        def ld_f32(r, i):
            return fx.Float32(bo.buffer_load(r, i, vec_width=1, dtype=T.f32))

        def ld_bf16(r, i):
            return fx.Float32(
                fx.BFloat16(bo.buffer_load(r, i, vec_width=1, dtype=T.bf16))
            )

        def ld_bf16s(r, elem, n):
            """bf16 elements elem .. elem + n - 1 (n of 4 or 8, elem a multiple of n)
            of a plain tensor -> n f32, in one load."""
            w = fx.Vector(bo.buffer_load(r, elem // 2, vec_width=n // 2, dtype=T.i32))
            return [v for e in range(n // 2) for v in bf2_f32(w[e])]

        def ld_pair(r, elem):
            """bf16 elements elem, elem + 1 (elem even) of a plain tensor -> 2 f32."""
            return bf2_f32(
                fx.Int32(bo.buffer_load(r, elem // 2, vec_width=1, dtype=T.i32))
            )

        def ld_state(r, elem):
            """Recurrent-state elements elem .. elem + 31 (elem a multiple of 32) ->
            32 f32."""
            if const_expr(STATE_BF16):
                return [v for q in range(4) for v in ld_bf16s(r, elem + 8 * q, 8)]
            out = []
            for q in range_constexpr(8):
                w4 = fx.Vector(
                    bo.buffer_load(r, elem + 4 * q, vec_width=4, dtype=T.f32)
                )
                out += [w4[e] for e in range(4)]
            return out

        def st_state(r, elem, hv):
            """32 f32 -> recurrent-state elements elem .. elem + 31 (with STATE_BF16
            rounded to nearest even, as torch's .to(bfloat16))."""
            if const_expr(STATE_BF16):
                for q in range_constexpr(4):
                    w = (
                        fx.Vector.from_elements(hv[8 * q : 8 * q + 8], fx.Float32)
                        .to(fx.BFloat16)
                        .bitcast(fx.Int32)
                    )
                    bo.buffer_store(w, r, (elem + 8 * q) // 2)
            else:
                for q in range_constexpr(8):
                    bo.buffer_store(
                        fx.Vector.from_elements(hv[4 * q : 4 * q + 4], fx.Float32),
                        r,
                        elem + 4 * q,
                    )

        def bf16_round(a):
            return fx.Float32(fx.Float32(a).to(fx.BFloat16))

        def div(a, b, flushed=False):
            # a / b rounded to nearest. ``div_rn`` is IEEE's quotient where the
            # reciprocal it is given is a normal f32. The reciprocal instruction
            # returns 0 for a divisor above 2^126 (the true reciprocal is below the
            # smallest normal f32) as for +-inf: a finite divisor above 2^126 and its
            # dividend are scaled by 2^-32 first, which keeps the quotient and makes
            # the reciprocal normal (1 + exp(-x) exceeds 2^126 for x < -87.34; its
            # dividends, 1, x and the KDA lower bound, stay normal times 2^-32).
            # Where b is +-inf the reciprocal is still 0 and ``div_rn``'s correction
            # is 0 x inf, a NaN, where the quotient is +-0: there a x 0 is the
            # quotient. 1 + exp(-x) is +inf for x < -88.72, where SGLang's sigmoid is
            # 0, its SiLU -0 and its KDA decay exp(lower_bound x 0) = 1. No divisor
            # here is so small that its reciprocal overflows (a sum of at least 1 or
            # HC_EPS, a scale with a floor), and the one that can be 0, the sum of a
            # row's picked scores, has its quotient replaced there (``route_top8``):
            # the cases where ``div_rn`` is a NaN as well.
            # ``flushed``, for a dividend of 1: the quotient as the next operation
            # of a kernel that runs with f32 denormals flushed reads it, 0 where it
            # is below the smallest normal f32. That is every divisor above 2^126
            # (the quotient of the next f32 above 2^126 is already the largest
            # subnormal), and a x 0 is selected on the divisor, not left to what
            # the reciprocal instruction makes of it. SGLang's mHC gates are such
            # quotients (AITER's mHC kernels flush f32 denormals on gfx942: their
            # sigmoid is 0 where 1 + exp(-x) exceeds 2^126); its KDA gates are
            # Triton kernels, which keep IEEE's quotient there.
            big = fmath.absf(b) > DIV_BIG
            if const_expr(flushed):
                r = big.select(fx.Float32(0.0), _rcp(b))
            else:
                a = big.select(a * DIV_DOWN, a)
                b = big.select(b * DIV_DOWN, b)
                r = _rcp(b)
            return (r == 0.0).select(a * r, div_rn(a, b, r))

        def sigmoid(a, flushed=False):
            return div(fx.Float32(1.0), 1.0 + _exp(-a), flushed)

        def lds_ld(ptr, i):
            return fx.ptr_load(ptr + i)

        def lds_st(ptr, i, v):
            # a store on the X pointer: the rows a task left staged there are no
            # longer what the area holds (``x_held``, kept while the kernel is built)
            if const_expr(ptr is xs):
                x_staged()
            fx.ptr_store(v, ptr + i)

        def bf16_pair(a, b):
            """Two f32 -> one f32-typed word holding (bf16(a), bf16(b))."""
            return (
                fx.Vector.from_elements([a, b], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Float32)[0]
            )

        # ---- tagged-pair mailboxes
        def mb(name):
            return scratch + fx.Int64(SC[name])

        def put(base_addr, i, v, cm=CM_DEV):
            """Pair i := (v, tag); ``v`` f32 (or int32 bits)."""
            bits = v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)
            bo.buffer_store(
                fx.Vector.from_elements([bits, tag], fx.Int32),
                _rsrc(base_addr),
                i * 2,
                cache_modifier=cm,
            )

        def put_f2(base_addr, i, vs, cm=CM_DEV):
            """Pairs i, i + 1 := (vs[0], tag), (vs[1], tag); ``vs`` two f32."""
            words = []
            for v in vs:
                words += [v.bitcast(fx.Int32), tag]
            bo.buffer_store(
                fx.Vector.from_elements(words, fx.Int32),
                _rsrc(base_addr),
                i * 2,
                cache_modifier=cm,
            )

        def put_bf(base_addr, i, vs, cm=CM_DEV):
            """Elements i .. i + len(vs) (2 or 4, i aligned) as packed bf16 pairs."""
            words = []
            for j in range_constexpr(len(vs) // 2):
                words += [bf16_pair(vs[2 * j], vs[2 * j + 1]).bitcast(fx.Int32), tag]
            bo.buffer_store(
                fx.Vector.from_elements(words, fx.Int32),
                _rsrc(base_addr),
                i,
                cache_modifier=cm,
            )

        def bf2_f32(w):
            """Packed bf16 pair word -> (f32 low, f32 high)."""
            return (w << 16).bitcast(fx.Float32), (w & fx.Int32(-65536)).bitcast(
                fx.Float32
            )

        def new_guard():
            # every wait of this launch runs under the guard (deadline, error words)
            return _Guard(
                step,
                own=sym,
                peers=peers,
                rank=rank,
                npes=W,
                flags_offset=SY["flags"],
                fault_site=fault_site or None,
                fault_after=fault_after,
                stop=key.stop,
            )

        if const_expr(not PRO):
            launch_guard = new_guard()

        def poll(specs, scope="agent", batch=POLL_MAX):
            """Batched guarded poll of mailbox pairs: ``specs`` = [(base_addr, pair
            index, npairs in {1, 2})]; re-load the batch while any tag is stale."""
            if const_expr(len(specs) == 0):
                return []
            if const_expr(len(specs) > batch):  # bound live registers
                return poll(specs[:batch], scope, batch) + poll(
                    specs[batch:], scope, batch
                )
            cm = CM_DEV if const_expr(scope == "agent") else CM_SYS

            def load_all():
                words = []
                for b, i, n in specs:
                    w = fx.Vector(
                        bo.buffer_load(
                            _rsrc(b),
                            fx.Int32(i) * 2,
                            vec_width=2 * n,
                            dtype=T.i32,
                            cache_modifier=cm,
                        )
                    )
                    words += [w[e] for e in range(2 * n)]
                return fx.Vector.from_elements(words, fx.Int32)

            nw = sum(2 * n for _, _, n in specs)

            def pending(v):
                bad = v[1] != tag
                for e in range_constexpr(3, nw, 2):
                    bad = bad | (v[e] != tag)
                return bad

            with guard.scope(launch_guard):
                v = spin_until(load_all, pending)
            outs_, e = [], 0
            for _, _, n in specs:
                outs_.append([v[e + 2 * q] for q in range(n)])
                e += 2 * n
            return outs_

        def get(base_addr, i):
            return poll([(base_addr, i, 1)])[0][0]

        # ---- boxes: a consumer CTA polls its own lines, a word a producer
        def sloads(loads):
            """Scalar glc loads of [(wave-uniform address, n words)], n of 1, 2, 4, 8
            or 16, issued together. They count in lgkmcnt, so they do not wait
            behind the CU's vector loads."""
            types = [T.i32 if n == 1 else T.vec(n, T.i32) for _, n in loads]
            k = len(loads)
            asm = "\n".join(
                ["s_nop 4"]
                + [
                    f"s_load_dword{'' if n == 1 else f'x{n}'} ${i}, ${k + i}, 0x0 glc"
                    for i, (_, n) in enumerate(loads)
                ]
                + ["s_waitcnt lgkmcnt(0)"]
            )
            res = llvm.inline_asm(
                types[0] if k == 1 else llvm.StructType.get_literal(types),
                [as_ir_value(fx.Int64(a)) for a, _ in loads],
                asm,
                ",".join(["=&s"] * k + ["s"] * k),
                has_side_effects=True,
            )
            words = []
            for i, (_, n) in enumerate(loads):
                v = res if k == 1 else llvm.extractvalue(types[i], res, [i])
                words += (
                    [fx.Int32(v)] if n == 1 else [fx.Vector(v)[e] for e in range(n)]
                )
            return words

        def box_line(box, slot, line):
            return mb(box) + fx.Int64((slot * box_lines(BOXES[box]) + line) * BOX_LINE)

        def signal(box, p):
            """Producer ``p``'s tag into its word of every CTA's line of ``box``; the
            calling wave stores them, a lane a CTA."""
            r = _rsrc(mb(box))
            for i in range_constexpr(G // 64):
                c = lane + 64 * i
                line = c * box_lines(BOXES[box]) + p // BOX_WORDS
                bo.buffer_store(
                    tag,
                    r,
                    line * (BOX_LINE // 4) + p % BOX_WORDS,
                    cache_modifier=CM_DEV,
                )

        def await_box(box, words):
            """Wait (guarded) until this CTA's ``words`` = [(line, first word, count)]
            of ``box`` all hold the launch's tag: one scalar load a line."""
            loads = []
            for line, w0, cnt in words:
                n = 1 << (cnt - 1).bit_length()
                assert n <= BOX_WORDS
                loads.append((box_line(box, bid, line) + fx.Int64(w0 * 4), n, cnt))

            def load_all():
                return fx.Vector.from_elements(
                    sloads([(a, n) for a, n, _ in loads]), fx.Int32
                )

            def pending(v):
                acc, e = fx.Int32(0), 0
                for _, n, cnt in loads:
                    for q in range_constexpr(cnt):
                        acc = acc | (v[e + q] ^ tag)
                    e += n
                return acc != 0

            with guard.scope(launch_guard):
                spin_until(load_all, pending)

        def getf_many(specs):
            """[(base, i)] single pairs -> list of f32."""
            return [
                v[0].bitcast(fx.Float32) for v in poll([(b, i, 1) for b, i in specs])
            ]

        def get2_many(specs):
            """[(base, i)] double pairs (i even) -> list of (f32, f32)."""
            return [
                (v[0].bitcast(fx.Float32), v[1].bitcast(fx.Float32))
                for v in poll([(b, i, 2) for b, i in specs])
            ]

        def wave_sum(v):
            for sh in range_constexpr(6):
                v = _xred(v, 32 >> sh, lambda a, b: a + b)
            return v

        def block_sum(v):
            w = wave_sum(v)
            if lane == 0:
                lds_st(red, wave, w)
            gpu.barrier()
            t = lds_ld(red, 0)
            for i in range_constexpr(1, WAVES):
                t = t + lds_ld(red, i)
            gpu.barrier()
            return t

        # ------------------------------------------------ MFMA GEMV machinery
        def scaled_coef(coef, s):
            """``coef`` (None, a factor, a (mask, factor) or a callable giving one)
            times the f32 ``s``."""
            if const_expr(coef is None):
                return s
            if const_expr(callable(coef)):
                return lambda: scaled_coef(coef(), s)
            if const_expr(isinstance(coef, tuple)):
                mask, factor = coef
                return (mask, s if factor is None else factor * s)
            return coef * s

        def fp8_block_scale(s_rsrc, s_rg, kc, K):
            """The f32 128 x 128 block scale of row group ``s_rg``, K block ``kc``."""
            return ld_f32(s_rsrc, (s_rg // 8) * (K // 128) + kc)

        def unit_expert(
            w_rsrc,
            s_rsrc,
            rg,
            kc,
            K,
            b_word,
            b_scale_word,
            coef=None,
            ln=None,
            scale=None,
            s_rg=None,
        ):
            """128-K block ``kc`` of row group ``rg`` of an expert's FP8 [rows, K]
            weight in AITER's (16, 16) layout ([rows / 16, K / 32, 2, 16 rows, 16
            bytes]) against the rows' FP8 activation: lane group g holds the block's
            16-byte K chunks g and 4 + g, as ``lds_fp8`` reads the B row. The product
            takes the weight's f32 128 x 128 block scale of row group ``s_rg`` (that
            of the lane's output rows, if not ``rg``; or the already loaded
            ``scale``) and the activation block's scale, misc word ``b_scale_word``
            of the lane's column."""
            ln = lane if ln is None else ln
            g, r = ln // 16, ln % 16
            byte = (rg * (K // 32) + kc * 4 + g // 2) * 512 + (g % 2) * 256 + r * 16
            raw = [
                fx.Vector(
                    bo.buffer_load(
                        w_rsrc, (byte + h * 1024) // 4, vec_width=4, dtype=T.i32
                    )
                )
                for h in range(2)
            ]
            if const_expr(scale is None):
                scale = fp8_block_scale(s_rsrc, rg if s_rg is None else s_rg, kc, K)
            return ("fp8", (raw, b_scale_word), scaled_coef(coef, scale), b_word)

        def lds_fp8(chunk_word):
            """One 128-K B operand (8 dwords) from a row-major 128-value FP8 tile."""
            words = [
                fx.Vector(
                    fx.ptr_load(
                        xs + chunk_word + 16 * half + 4 * (lane // 16),
                        result_type=v4f,
                    )
                ).bitcast(fx.Int32)
                for half in range(2)
            ]
            return fx.Vector.from_elements(
                [words[half][e] for half in range(2) for e in range(4)],
                fx.Int32,
            )

        def unit_bf16(w_rsrc, rg, kc, NKC, b_word, ln=None):
            ln = lane if ln is None else ln
            wv = [
                fx.Vector(
                    bo.buffer_load(
                        w_rsrc,
                        (((rg * NKC + kc) * 2 + sp) * 64 + ln) * 4,
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
                for sp in range(2)
            ]
            return ("bf16", wv, None, b_word + (lane // 16) * 4)

        def mma_unit(fmt, wv, bw):
            """One issued unit's product tile W_chunk @ X_chunk: 4 f32 a lane. An
            ``fp8`` unit's is already times its activation block's scale."""
            c = fx.Vector.filled(4, 0.0, fx.Float32)
            if const_expr(fmt == "fp8"):
                # FP8 x FP8: four K 32 MFMAs sum the 128-K block, then the
                # activation block's scale (one f32 rounding)
                raw, activation_scale_word = wv
                a = fx.Vector.from_elements(
                    [raw[h][e] for h in range(2) for e in range(4)], fx.Int32
                )
                c = mfma_fp8_k128(a, lds_fp8(bw), c)
                act = lds_ld(misc, activation_scale_word)
                return [c[e] * act for e in range(4)]
            if const_expr(fmt == "bf16"):
                for sp in range_constexpr(2):
                    a = wv[sp].bitcast(fx.BFloat16)
                    b = fx.ptr_load(xs + (bw + sp * 16), result_type=v4f).bitcast(
                        fx.BFloat16
                    )
                    c = mfma_bf16(a, b, c)
            if const_expr(fmt == "fp8rm"):
                # lane group g holds K 32 g .. 32 g + 31 of the block; MFMA pair i
                # takes its values 8 i .. 8 i + 7 (exactly widened to bf16)
                for i in range_constexpr(4):
                    a = _fp8_to_bf16x8(
                        wv[i // 2][(i % 2) * 2], wv[i // 2][(i % 2) * 2 + 1]
                    )
                    b = fx.ptr_load(xs + (bw + i * 4), result_type=v4f).bitcast(
                        fx.BFloat16
                    )
                    c = mfma_bf16(a, b, c)
            return [c[e] for e in range(4)]

        def mma_units(acc, units):
            """acc[4] += coef * (W_chunk @ X_chunk) for every issued unit."""
            for fmt, wv, coef, bw in units:
                if const_expr(callable(coef)):
                    coef = coef()
                c = mma_unit(fmt, wv, bw)
                if const_expr(coef is None):
                    acc = [acc[e] + c[e] for e in range(4)]
                elif const_expr(isinstance(coef, tuple)):
                    # (column mask, factor or None): a select, so a non-finite row
                    # stays in its own column
                    mask, factor = coef
                    if const_expr(factor is not None):
                        c = [c[e] * factor for e in range(4)]
                    acc = [
                        acc[e] + mask.select(c[e], fx.Float32(0.0)) for e in range(4)
                    ]
                else:
                    acc = [acc[e] + c[e] * coef for e in range(4)]
            return acc

        def run_units(make_unit, cpw, batch, pre=None, keep=None):
            """Software pipelined: issue batch b+1's loads before computing batch b.
            ``pre`` = the already-issued first batch (prefetched before a wait).
            ``keep``: a list that takes every issued unit, in order."""
            acc = [fx.Float32(0.0) for _ in range(4)]
            starts = list(range(0, cpw, batch))
            cur = (
                pre
                if pre is not None
                else [make_unit(c) for c in range(0, min(batch, cpw))]
            )
            for bi in range_constexpr(len(starts)):
                nxt = None
                if const_expr(bi + 1 < len(starts)):
                    n0 = starts[bi + 1]
                    nxt = [make_unit(c) for c in range(n0, min(n0 + batch, cpw))]
                acc = mma_units(acc, cur)
                if const_expr(keep is not None):
                    keep += cur
                cur = nxt
            return acc

        def units_again(units):
            """The issued units for another group of rows. An FP8 projection's weight
            words go behind opaque moves: LLVM otherwise shares one FP8 -> bf16
            widening between the groups and keeps the widened weights (twice the
            registers of the FP8 words) across the staging between them."""
            again = []
            for fmt, wv, coef, bw in units:
                if const_expr(fmt == "fp8rm"):
                    wv = [
                        fx.Vector.from_elements(
                            [fresh_i32(w[e]) for e in range(4)], fx.Int32
                        )
                        for w in wv
                    ]
                again.append((fmt, wv, coef, bw))
            return again

        # What the X staging area holds while the kernel is built: the rows a
        # ``run_row_groups`` task staged last, (its ``stage``, ``per``, (first, count));
        # None once anything else stored there: a helper that stages rows, or
        # ``lds_st`` on the X pointer. A task that reuses the staged rows instead of
        # staging them (k > 0 below) rests on this, and checks it.
        x_held = [None]

        def x_staged():
            """Every helper that stages rows into the X area calls this first, and so
            does ``lds_st`` for a store on the X pointer."""
            x_held[0] = None

        def run_row_groups(per, stage, make_unit, cpw, batch, pre, emit, R=1, k=0):
            """One projection task on every row, ``per`` rows at a time (what the LDS
            holds of their bf16 input: ``layout.staged_rows``). ``stage(first,
            count)`` puts rows first .. first + count - 1 at the B columns 0 .. of
            the task's units (built for ``per`` columns: ``n_sel(per)``), then the
            units' MFMAs and the row reduction, ``emit(row_local, row, value)``.

            The units are issued once (``pre``: those issued ahead; the rest in the
            first group, software pipelined) and stay in registers for the later
            groups. A group's rows overwrite the previous group's once every wave has
            stored its sums (``reduce_rows``' barrier); a later group of fewer rows
            leaves the previous group's in its last columns, whose sums are dropped.
            A row's sums are the same MFMAs on the same words whatever its group.

            ``k``: the task's ordinal among the tasks its CTA runs back to back on
            the same rows (a projection's second task, the tail's tiles). An odd one
            takes the groups from the last to the first, so every task after the
            CTA's first starts with the group the task before it left staged, and
            does not stage it again: nothing else writes these LDS words between the
            two, and a row's sums do not depend on the order of the groups.

            That premise is checked when the kernel is built, as far as the record
            (``x_held``) goes: a task with k > 0 must find that the task before it, of
            the same stage, staged exactly the group it starts with, and that since
            then no helper staged anything and nothing was stored with ``lds_st`` on
            the X pointer. A store through a pointer derived from it, or with
            ``fx.ptr_store`` itself, is not seen by this check: do not add one between
            two tasks."""
            units = []
            groups = row_groups(S, per)
            if const_expr(k % 2):
                groups = groups[::-1]
            if const_expr(k > 0):
                assert x_held[0] == (stage.__code__, per, groups[0]), (
                    "run_row_groups: task %d reuses rows %s, the X area holds %s"
                    % (k, groups[0], x_held[0] and x_held[0][1:])
                )
            for gi in range_constexpr(len(groups)):
                first, count = groups[gi]
                if const_expr(k == 0 or gi > 0):
                    stage(first, count)
                    x_held[0] = (stage.__code__, per, (first, count))
                gpu.barrier()
                if const_expr(gi == 0):
                    acc = run_units(make_unit, cpw, batch, pre, units)
                else:
                    acc = mma_units(
                        [fx.Float32(0.0) for _ in range(4)], units_again(units)
                    )
                reduce_rows(
                    R, acc, lambda rl, n, v, first=first: emit(rl, first + n, v), count
                )

        def reduce_rows(R, acc, emit, count=S):
            """Sum per-wave MFMA tiles; emit(row_local, local sample column, value)."""
            wpr = WAVES // R
            fx.ptr_store(
                fx.Vector.from_elements(acc, fx.Float32), red + (wave * 64 + lane) * 4
            )
            gpu.barrier()
            n_out = R * 16 * count
            for i in range_constexpr((n_out + THREADS - 1) // THREADS):
                t = tid + i * THREADS
                if t < n_out:
                    rl = t % (R * 16)
                    n = t // (R * 16)
                    r = rl % 16
                    tot = fx.Float32(0.0)
                    for j in range_constexpr(wpr):
                        ww = (rl // 16) * wpr + j
                        tot = tot + lds_ld(
                            red, (ww * 64 + n + 16 * (r // 4)) * 4 + r % 4
                        )
                    emit(rl, n, tot)

        def emit_out(stride):
            def f(rl, n, v):
                lds_st(outs, n * stride + rl, v)

            return f

        def act_scale(amax):
            """SGLang's scale of an FP8 activation block of absolute maximum ``amax``
            (AITER's ``per_1x128`` quantization on gfx942): max(amax, ACT_FLOOR) x
            f32(1 / FNUZ_MAX); and 1 / scale, rounded as IEEE's division."""
            scale = fx.max(amax, fx.Float32(ACT_FLOOR)) * fx.Float32(1.0 / FNUZ_MAX)
            return scale, div(fx.Float32(1.0), scale)

        def act_quant(vals, inverse):
            """``vals`` times their block's inverse scale, what ``fp8_pack4`` rounds to
            FNUZ bytes: the block's maximum lands on FNUZ_MAX (within an f32 rounding
            of it, well short of the next value's half-way point)."""
            return [v * inverse for v in vals]

        def stage_xq(samples, chunk=None):
            """Poll the gate's packed FP8 activation + block scales of ``samples``
            into LDS, ``chunk`` samples a poll (all at once by default): a chunk's
            values are stored before the next is loaded, so few stay live."""
            x_staged()
            nxw = HIDDEN // 4 // THREADS
            nscale = XQ_BLOCKS
            step = len(samples) if chunk is None else chunk
            for j0 in range_constexpr(0, len(samples), step):
                part = samples[j0 : j0 + step]
                got = poll(
                    [
                        (mb("xq"), sx * (HIDDEN // 4) + tid + i * THREADS, 1)
                        for sx in part
                        for i in range(nxw)
                    ]
                    + [
                        (mb("xqs"), sx * nscale + fx.min(tid, nscale - 1), 1)
                        for sx in part
                    ]
                )
                for jj in range_constexpr(len(part)):
                    j = j0 + jj
                    for i in range_constexpr(nxw):
                        wd = tid + i * THREADS
                        lds_st(
                            xs,
                            j * (HIDDEN // 4) + wd,
                            got[jj * nxw + i][0].bitcast(fx.Float32),
                        )
                    if tid < nscale:
                        lds_st(
                            misc,
                            8 + j * nscale + tid,
                            got[len(part) * nxw + jj][0].bitcast(fx.Float32),
                        )

        def candidate(i):
            """This lane's router candidate i: expert lane + 64 i, or None past N_EXPERTS."""
            return lane + 64 * i

        def load_bias():
            """This lane's candidate biases, the f32 values the host hands over,
            unrounded (issue before the scores wait). SGLang holds GLM-5.3-Flash's
            bias in f32 (since sglang#44415), and its router on AITER
            (``biased_grouped_topk_gpu``, sglang#44797) adds an f32 bias in f32 to the
            sigmoid of the bf16 logits, widened to f32; a bf16 bias it adds as bf16,
            the same number once the host has widened it."""
            return [
                ld_f32(_rsrc(bias), fx.min(candidate(i), N_EXPERTS - 1))
                for i in range(ROUTER_CANDIDATES)
            ]

        def route_top8(s, bs):
            """Top-8 of sample s over 288 experts (one whole wave, after the scores).

            Every FP32 bit of (sigmoid + bias) is kept; equal keys go to the lower
            ``tie_rank``. Returns (expert id, route weight) of pick ``lane``, valid in
            lanes < TOP_K. The weight is the one AITER's router makes of the same
            scores: the raw score x (ROUTE_SCALE / the 8 raw scores added in pick
            order, from pick 0), a rounded division; 0 when no score is above 0."""
            raws = getf_many(
                [
                    (mb("scores"), s * N_EXPERTS + fx.min(candidate(i), N_EXPERTS - 1))
                    for i in range(ROUTER_CANDIDATES)
                ]
            )
            ks, ids, rks = [], [], []
            for i in range_constexpr(ROUTER_CANDIDATES):
                kb = (raws[i] + bs[i]).bitcast(fx.Int32)
                ok = (kb >= 0).select(kb ^ fx.Int32(-(2**31)), ~kb)
                valid = candidate(i) < N_EXPERTS
                ks.append(valid.select(fx.Uint32(ok), fx.Uint32(0)))
                ids.append(valid.select(candidate(i), fx.Int32(N_EXPERTS)))
                rks.append(valid.select(tie_rank(candidate(i)), fx.Int32(RANK_BASE)))
            for a, b in SORT5:
                first = (ks[a] > ks[b]) | ((ks[a] == ks[b]) & (rks[a] < rks[b]))
                ka, kb, ia, ib, ra, rb = ks[a], ks[b], ids[a], ids[b], rks[a], rks[b]
                ks[a], ks[b] = first.select(ka, kb), first.select(kb, ka)
                ids[a], ids[b] = first.select(ia, ib), first.select(ib, ia)
                rks[a], rks[b] = first.select(ra, rb), first.select(rb, ra)
            ks = [fx.Int32(k) for k in ks] + [fx.Int32(0)]
            ids = ids + [fx.Int32(N_EXPERTS)]
            rks = rks + [fx.Int32(RANK_BASE)]
            mv = fx.Int32(0)  # lane k: the expert ID of pick k
            for k in range_constexpr(TOP_K):
                m = wave_umax(ks[0])
                winner = wave_umax(
                    (ks[0] == m).select(
                        ((RANK_BASE - rks[0]) << ID_BITS) | ids[0], fx.Int32(0)
                    )
                )
                expert = winner & fx.Int32((1 << ID_BITS) - 1)
                hit = (ks[0] == m) & (ids[0] == expert)
                n = ROUTER_CANDIDATES
                ks = [hit.select(ks[i + 1], ks[i]) for i in range(n)] + [ks[n]]
                ids = [hit.select(ids[i + 1], ids[i]) for i in range(n)] + [ids[n]]
                rks = [hit.select(rks[i + 1], rks[i]) for i in range(n)] + [rks[n]]
                mv = write_lane_i32(expert, k, mv)
            e = mv
            src = (e % 64) * 4
            got = [bpermute_i32(src, r.bitcast(fx.Int32)) for r in raws]
            raw = got[0]
            for i in range_constexpr(1, ROUTER_CANDIDATES):
                raw = (e // 64 == i).select(got[i], raw)
            raw = (lane < TOP_K).select(raw.bitcast(fx.Float32), fx.Float32(0.0))
            picked = raw.bitcast(fx.Int32)
            tot = read_lane_i32(picked, 0).bitcast(fx.Float32)
            for k in range_constexpr(1, TOP_K):
                tot = tot + read_lane_i32(picked, k).bitcast(fx.Float32)
            # a row whose eight scores are all 0 (logits below -87.34, where the
            # sigmoid's reciprocal is 0): SGLang's router gives it weights of 0, and
            # the quotient by a sum of 0 is not a number
            weight = raw * div(fx.Float32(ROUTE_SCALE), tot)
            return e, (tot > 0.0).select(weight, fx.Float32(0.0))

        def peer_reduce(region, t, out_fn, tile):
            """Push BF16 partials to every peer, then sum them in rank order. The
            thread's indices are its own (``fresh_i32``): at the launch's end, none is
            kept live from the attention push's."""
            mark("down")
            tid_ = fresh_i32(tid)
            region_base = fx.Int64(SY[region]) + fx.Int64(peer_slot) * fx.Int64(
                SY["_part_stride"]
            )
            if wave < W:
                pair_count = S * tile // 2
                for batch in range_constexpr((pair_count + 63) // 64):
                    pair = tid_ % 64 + batch * 64
                    if pair < pair_count:
                        si = pair // (tile // 2)
                        ri = (pair % (tile // 2)) * 2
                        put_bf(
                            peer_base() + region_base,
                            (rank * S + si) * HIDDEN + t * tile + ri,
                            [
                                lds_ld(outs, si * tile + ri),
                                lds_ld(outs, si * tile + ri + 1),
                            ],
                            CM_SYS,
                        )
            gpu.barrier()
            if tid_ < S * tile // 2:
                s = tid_ // (tile // 2)
                r = (tid_ % (tile // 2)) * 2
                row = t * tile + r
                own = sym + region_base
                specs = [
                    (own, ((src * S + s) * HIDDEN + row) // 2, 1) for src in range(W)
                ]
                got = poll(specs, "one-as")
                mark("reduce_in")
                parts = [bf2_f32(v[0]) for v in got]
                t0 = fx.Float32(0.0)
                t1 = fx.Float32(0.0)
                for src in range_constexpr(W):
                    t0 = t0 + parts[src][0]
                    t1 = t1 + parts[src][1]
                out_fn(s, row, t0, t1)
            mark("reduce")

        def start(name):
            return (bid + (G - base[name])) & (G - 1)

        def n_sel(count=S):
            """This lane's local MFMA B column; inactive columns duplicate the last one."""
            return fx.min(lane % 16, count - 1)

        # ========= 1. seam: attention TP reduce + mHC post -> R', partial mixes
        # One task a 32-column tile, every row: x = the TP sum of the attention
        # partials (bf16) or, on the attention side, the previous layer's output;
        # R'[j] = bf16(sum_i comb[i][j] R[i] + post[j] x) -> res_out and mailbox
        # ``rnew``, and the tile's share of the mix projection (fn . R') and of
        # sum(R'^2) -> mailbox ``pmix``; on the FFN side both are of R' before its
        # rounding (``seam_post``).
        XA = 0
        RN = S * ROW_TILE
        RA = RN + S * HC_MULT * ROW_TILE
        NPAIR = S * ROW_TILE // 2
        MIX_A = HC_MULT * (1 + HC_MULT)
        # the tile's mix weights fn[k][j][col0 ..] at LDS row j * N_MIX + k; rows
        # 16-byte aligned, consecutive k on distinct banks
        HF = RA + S * HC_MULT * ROW_TILE
        HF_STRIDE = ROW_TILE + 4
        N_HF = N_MIX * HC_MULT * ROW_TILE // 4
        MIX_CHUNK = 16
        # a tile's mix partial per (row, output) is summed over its HC_MULT streams in
        # stream order, at every width: gfx950 splits the streams over as many
        # threads as the width leaves free, which makes a row's post and comb depend
        # on the width in their last bits (and has no split for 6 rows)
        MIX_PAIRS = S * PMIX
        MIX_SPLIT = 1
        MIX_J = HC_MULT // MIX_SPLIT
        assert MIX_J * MIX_SPLIT == HC_MULT and MIX_SPLIT * MIX_PAIRS <= RED_WORDS

        def seam_mix_loads(r_fn, col0):
            """A seam tile's mix weights: (their LDS quads, the loads)."""
            hf_q = [
                fx.min(tid + i * THREADS, N_HF - 1)
                for i in range((N_HF + THREADS - 1) // THREADS)
            ]
            hf_v = [
                fx.Vector(
                    bo.buffer_load(
                        r_fn,
                        (q // (ROW_TILE // 4)) * HIDDEN
                        + col0
                        + (q % (ROW_TILE // 4)) * 4,
                        vec_width=4,
                        dtype=T.f32,
                    )
                )
                for q in hf_q
            ]
            return hf_q, hf_v

        RN_ITEMS = S * HC_MULT * (ROW_TILE // 2)

        def seam_early():
            """Every load of this CTA's attention seam tile, none of which waits for
            anything: the tile's mix weights, this thread's x pair and its R' items' post,
            comb and R (a CTA without a tile loads the last tile's, unused)."""
            assert N_ROW_TILES <= G
            col0 = fx.min(start("aseam"), N_ROW_TILES - 1) * ROW_TILE
            q = fx.min(tid, NPAIR - 1)
            x = ld_pair(
                _rsrc(attn_part),
                (q // (ROW_TILE // 2)) * HIDDEN + col0 + (q % (ROW_TILE // 2)) * 2,
            )
            post = [
                seam_item_loads(fx.min(tid + rn_i * THREADS, RN_ITEMS - 1), col0)
                for rn_i in range((RN_ITEMS + THREADS - 1) // THREADS)
            ]
            return dict(hf=seam_mix_loads(_rsrc(hc_a_fn), col0), x=x, post=post)

        def seam_item_loads(item, col0):
            """post[j], comb[i][j] and R[i]'s column pair of one (row, stream j, column pair)
            item of a seam tile, from the previous layer's outputs."""
            s = item // (HC_MULT * (ROW_TILE // 2))
            j = (item // (ROW_TILE // 2)) % HC_MULT
            c = (item % (ROW_TILE // 2)) * 2
            r_res, r_comb = _rsrc(res_in), _rsrc(comb_in)
            pj = ld_f32(_rsrc(post_in), s * HC_MULT + j)
            cr = [
                (
                    ld_f32(r_comb, (s * HC_MULT + i) * HC_MULT + j),
                    ld_pair(r_res, (s * HC_MULT + i) * HIDDEN + col0 + c),
                )
                for i in range(HC_MULT)
            ]
            return pj, cr

        def run_seam(stage, mode, early=None):
            """``mode``: "ffn" (the caller's attention partials), "attn" (the previous
            layer's output, attention-side mHC) or "ffn_own" (this launch's o_proj
            partials, R / post / comb from its attention-side mHC). ``early``: the
            attention seam's loads, issued at launch start (``seam_early``)."""
            r_attn = _rsrc(attn_part)
            r_res = _rsrc(res_in)
            r_fn = _rsrc(hc_a_fn if mode == "attn" else hc_fn)
            r_post = _rsrc(post_in)
            r_comb = _rsrc(comb_in)
            rnew = mb("rnew_a" if mode == "attn" else "rnew")
            pmix = mb("pmix_a" if mode == "attn" else "pmix")
            # x arrives as the ranks' partials in a symmetric region: the attention
            # partials ("ffn": the caller's, pushed here; "ffn_own": this launch's), or
            # the layer input's partials (pushed here, their own region: a peer's FFN
            # reduce of the same launch and tag must not read them)
            x_region = "xin" if mode == "attn" and tokens else "attn"
            x_tok = mode == "attn" and tokens
            x_push = mode == "ffn" or x_tok
            x_plain = mode == "attn" and not tokens
            # the launch-start loads read x where a plain attention seam does
            assert early is None or (mode == "attn" and x_plain)
            if const_expr(x_tok):
                st = step_tab()
                r_ids, r_emb = _rsrc(st["ids"]), _rsrc(st["emb"])

            def x_word(si, c):
                """Bits of x's bf16 pair (row si, columns c, c + 1) as this rank holds
                them: its attention partial, or its embedding row of the row's token
                (zero for a token outside its shard, and for the width's rows past the
                step's)."""
                if const_expr(not x_tok):
                    return fx.Int32(
                        bo.buffer_load(
                            r_attn, (si * HIDDEN + c) // 2, vec_width=1, dtype=T.i32
                        )
                    )
                live = si < st["n_rows"]
                tok = ld_i32(r_ids, fx.min(si, st["n_rows"] - 1) * st["ids_words"])
                own = live & (tok >= st["vocab_lo"]) & (tok < st["vocab_hi"])
                erow = own.select(tok - st["vocab_lo"], fx.Int32(0))
                word = fx.Int32(
                    bo.buffer_load(
                        r_emb, (erow * HIDDEN + c) // 2, vec_width=1, dtype=T.i32
                    )
                )
                return own.select(word, fx.Int32(0))

            def seam_post(item, col0, pre=None):
                """R'[j] for one (row, stream, column pair) item of a seam tile."""
                s = item // (HC_MULT * (ROW_TILE // 2))
                j = (item // (ROW_TILE // 2)) % HC_MULT
                c = (item % (ROW_TILE // 2)) * 2
                if const_expr(mode == "ffn_own"):
                    pj = lds_ld(misc, s * MIX_A + j)
                elif const_expr(pre is not None):
                    pj = pre[0]
                else:
                    pj = ld_f32(r_post, s * HC_MULT + j)
                acc0 = fx.Float32(0.0)
                acc1 = fx.Float32(0.0)
                for i in range_constexpr(HC_MULT):
                    if const_expr(mode == "ffn_own"):
                        cij = lds_ld(misc, s * MIX_A + HC_MULT + i * HC_MULT + j)
                        ra = RA + (s * HC_MULT + i) * ROW_TILE + c
                        r0, r1 = lds_ld(xs, ra), lds_ld(xs, ra + 1)
                    elif const_expr(pre is not None):
                        cij, (r0, r1) = pre[1][i]
                    else:
                        cij = ld_f32(r_comb, (s * HC_MULT + i) * HC_MULT + j)
                        r0, r1 = ld_pair(r_res, (s * HC_MULT + i) * HIDDEN + col0 + c)
                    acc0 = acc0 + cij * r0
                    acc1 = acc1 + cij * r1
                u0 = acc0 + pj * lds_ld(xs, XA + s * ROW_TILE + c)
                u1 = acc1 + pj * lds_ld(xs, XA + s * ROW_TILE + c + 1)
                n0, n1 = bf16_round(u0), bf16_round(u1)
                elem = (s * HC_MULT + j) * HIDDEN + col0 + c
                if const_expr(mode != "attn"):
                    bo.buffer_store(
                        fx.Vector.from_elements([n0, n1], fx.Float32).to(fx.BFloat16),
                        _rsrc(res_out),
                        elem,
                    )
                put(rnew, elem // 2, bf16_pair(n0, n1))
                # what the tile's mix projection and sum of squares read. The streams
                # are R' (bf16) for every reader; SGLang's FFN boundary at these widths
                # (a step of at most 16 rows: AITER's mhc_fused_post_pre, FP32 fn)
                # projects the post's f32 values before their rounding and takes
                # their sum of squares, and its attention side (mhc_pre on the
                # streams the layer received) the bf16 values
                if const_expr(mode == "attn"):
                    m0, m1 = n0, n1
                else:
                    m0, m1 = u0, u1
                lds_st(xs, RN + (s * HC_MULT + j) * ROW_TILE + c, m0)
                lds_st(xs, RN + (s * HC_MULT + j) * ROW_TILE + c + 1, m1)

            for t in range(start(stage), N_ROW_TILES, G):
                t = fx.Int32(t)
                col0 = t * ROW_TILE
                attn_base = fx.Int64(SY[x_region]) + fx.Int64(peer_slot) * fx.Int64(
                    SY["_part_stride"]
                )
                # the tile's mix weights, issued before the wait
                hf_q, hf_v = (
                    early["hf"] if early is not None else seam_mix_loads(r_fn, col0)
                )
                if const_expr(x_push):
                    if wave < W:
                        for batch in range_constexpr((NPAIR + 63) // 64):
                            pair = lane + batch * 64
                            if pair < NPAIR:
                                si = pair // (ROW_TILE // 2)
                                ci = (pair % (ROW_TILE // 2)) * 2
                                word = x_word(si, col0 + ci)
                                bo.buffer_store(
                                    fx.Vector.from_elements([word, tag], fx.Int32),
                                    _rsrc(peer_base() + attn_base),
                                    (rank * S + si) * HIDDEN + col0 + ci,
                                    cache_modifier=CM_SYS,
                                )
                    gpu.barrier()
                if const_expr(mode == "ffn_own"):
                    NRA = S * HC_MULT * ROW_TILE // 2
                    for ra_i in range_constexpr((NRA + THREADS - 1) // THREADS):
                        q = tid + ra_i * THREADS
                        if q < NRA:
                            sj = q // (ROW_TILE // 2)
                            c = (q % (ROW_TILE // 2)) * 2
                            a0, a1 = bf2_f32(
                                get(mb("rnew_a"), (sj * HIDDEN + col0 + c) // 2)
                            )
                            lds_st(xs, RA + sj * ROW_TILE + c, a0)
                            lds_st(xs, RA + sj * ROW_TILE + c + 1, a1)
                    if tid < S * MIX_A:
                        lds_st(misc, tid, getf_many([(mb("mix_a"), tid)])[0])
                # one x pair a thread, in passes past THREADS pairs (rows > 32)
                for xi in range_constexpr((NPAIR + THREADS - 1) // THREADS):
                    q = tid + xi * THREADS
                    if q < NPAIR:
                        s = q // (ROW_TILE // 2)
                        c = (q % (ROW_TILE // 2)) * 2
                        if const_expr(early is not None):
                            v0, v1 = early["x"]
                        elif const_expr(x_plain):
                            v0, v1 = ld_pair(r_attn, s * HIDDEN + col0 + c)
                        else:
                            own = sym + attn_base
                            got = poll(
                                [
                                    (own, ((src * S + s) * HIDDEN + col0 + c) // 2, 1)
                                    for src in range(W)
                                ],
                                "one-as",
                            )
                            v0 = fx.Float32(0.0)
                            v1 = fx.Float32(0.0)
                            for src in range_constexpr(W):
                                a0, a1 = bf2_f32(got[src][0])
                                v0 = v0 + a0
                                v1 = v1 + a1
                            v0, v1 = bf16_round(v0), bf16_round(v1)
                        lds_st(xs, XA + s * ROW_TILE + c, v0)
                        lds_st(xs, XA + s * ROW_TILE + c + 1, v1)
                mark("aseam_in" if mode == "attn" else "seam_in")
                for i in range_constexpr(len(hf_q)):
                    hrow = hf_q[i] // (ROW_TILE // 4)
                    fx.ptr_store(
                        hf_v[i],
                        xs
                        + HF
                        + ((hrow % HC_MULT) * N_MIX + hrow // HC_MULT) * HF_STRIDE
                        + (hf_q[i] % (ROW_TILE // 4)) * 4,
                    )
                gpu.barrier()
                for rn_i in range_constexpr((RN_ITEMS + THREADS - 1) // THREADS):
                    item = tid + rn_i * THREADS
                    if item < RN_ITEMS:
                        seam_post(
                            item, col0, None if early is None else early["post"][rn_i]
                        )
                gpu.barrier()
                for mi in range_constexpr(
                    (MIX_SPLIT * MIX_PAIRS + THREADS - 1) // THREADS
                ):
                    mt = tid + mi * THREADS
                    if mt < MIX_SPLIT * MIX_PAIRS:
                        pair = mt % MIX_PAIRS
                        split = mt // MIX_PAIRS
                        s = pair // PMIX
                        k = pair % PMIX
                        is_mix = k < N_MIX
                        krow = HF + fx.min(k, N_MIX - 1) * HF_STRIDE
                        acc = fx.Float32(0.0)
                        for mch in range(
                            fx.Int32(0),
                            fx.Int32(MIX_J * ROW_TILE // MIX_CHUNK),
                            fx.Int32(1),
                            unroll=1,
                        ):
                            mj = split * MIX_J + mch // (ROW_TILE // MIX_CHUNK)
                            mc0 = (mch % (ROW_TILE // MIX_CHUNK)) * MIX_CHUNK
                            mv = xs + RN + (s * HC_MULT + mj) * ROW_TILE + mc0
                            mw = xs + krow + mj * (N_MIX * HF_STRIDE) + mc0
                            for mq in range_constexpr(MIX_CHUNK // 4):
                                v4 = fx.Vector(
                                    fx.ptr_load(mv + 4 * mq, result_type=v4f)
                                )
                                w4 = fx.Vector(
                                    fx.ptr_load(mw + 4 * mq, result_type=v4f)
                                )
                                for me in range_constexpr(4):
                                    acc = acc + v4[me] * is_mix.select(w4[me], v4[me])
                        lds_st(red, split * MIX_PAIRS + pair, acc)
                gpu.barrier()
                for mi in range_constexpr((MIX_PAIRS + THREADS - 1) // THREADS):
                    mt = tid + mi * THREADS
                    if mt < MIX_PAIRS:
                        tot = lds_ld(red, mt)
                        for p_ in range_constexpr(1, MIX_SPLIT):
                            tot = tot + lds_ld(red, p_ * MIX_PAIRS + mt)
                        put(
                            pmix,
                            ((mt // PMIX) * N_ROW_TILES + t) * PMIX + mt % PMIX,
                            tot,
                        )
                gpu.barrier()

        # ========= 2. gate: mixes -> pre / post / comb (Sinkhorn), layer input row
        # One CTA a row. The tile partials are summed in a fixed order, so every
        # rank computes bit-identical mixes. The layer input row needs only pre, so
        # it is published first; post and comb (Sinkhorn) follow.
        NP = 16
        TPP = N_ROW_TILES // NP
        CPT = HIDDEN // THREADS
        # threads of one FP8 block of the FFN input row: a 16-lane row
        XQ_TPB = ACT_BLOCK // CPT
        assert XQ_TPB == 16
        # misc words of the mix scales (3) and biases (N_MIX), past the mix sums
        SCW = 32
        HBW = SCW + 4
        # a row's mix partials (every tile's), staged in LDS words 0 .. PM_WORDS
        PM_WORDS = N_ROW_TILES * PMIX
        PM_LOADS = PM_WORDS // 2
        assert PM_WORDS % 2 == 0 and PM_WORDS + HBW + N_MIX <= X_WORDS

        def gate_early():
            """The attention gate's constants, loaded at launch start: this thread's norm
            weights, a mix scale and a mix bias (clamped thread indices)."""
            gam = ld_bf16s(_rsrc(g_in), tid * CPT, CPT)
            sc = ld_f32(_rsrc(hc_a_scale), fx.min(tid, 2))
            bs = ld_f32(_rsrc(hc_a_base), fx.min(tid, N_MIX - 1))
            return gam, sc, bs

        def gate_row(stage, dep, s, attn, sums, early=None):
            """Row ``s``'s mixes and its RMSNorm input (``stage`` waits on the seam
            ``dep``): (bf16 pre-norm values of this thread's CPT columns, rstd, norm
            weights, the mix rinv); the normed value is value x weight x rstd. The mix
            sums, scales and biases go to LDS ``sums``.
            ``early``: the constants ``gate_early`` loaded."""
            r_scale = _rsrc(hc_a_scale if attn else hc_scale)
            r_base = _rsrc(hc_a_base if attn else hc_base)
            r_g = _rsrc(g_in if attn else g_norm)
            pmix = mb("pmix_a" if attn else "pmix")
            rnew = mb("rnew_a" if attn else "rnew")
            if const_expr(early is not None):
                gam, sc, bs = early
                if tid < 3:
                    lds_st(sums, SCW + tid, sc)
                if tid < N_MIX:
                    lds_st(sums, HBW + tid, bs)
            else:
                gam = ld_bf16s(r_g, tid * CPT, CPT)
                if tid < 3:
                    lds_st(sums, SCW + tid, ld_f32(r_scale, tid))
                if tid < N_MIX:
                    lds_st(sums, HBW + tid, ld_f32(r_base, tid))
            # each thread's streams come from one seam tile, ahead of the
            # partials: wait for them first, as the tiles finish
            got = poll(
                [
                    (
                        rnew,
                        ((s * HC_MULT + i) * HIDDEN + tid * CPT + 4 * q) // 2,
                        2,
                    )
                    for i in range(HC_MULT)
                    for q in range(CPT // 4)
                ]
            )
            # every tile's mix partials of the row -> LDS words 0 .., two pairs a load
            pm = [
                fx.min(tid + i * THREADS, PM_LOADS - 1)
                for i in range(-(-PM_LOADS // THREADS))
            ]
            got_pm = poll([(pmix, s * N_ROW_TILES * PMIX + 2 * q, 2) for q in pm])
            for i, q in enumerate(pm):
                for e in range_constexpr(2):
                    lds_st(xs, 2 * q + e, got_pm[i][e].bitcast(fx.Float32))
            gpu.barrier()
            if tid < PMIX * NP:
                k = tid // NP
                part = tid % NP
                tot = lds_ld(xs, part * TPP * PMIX + k)
                for q in range_constexpr(1, TPP):
                    tot = tot + lds_ld(xs, (part * TPP + q) * PMIX + k)
                lds_st(red, k * NP + part, tot)
            gpu.barrier()
            if tid < PMIX:
                tot = lds_ld(red, tid * NP)
                for p_ in range_constexpr(1, NP):
                    tot = tot + lds_ld(red, tid * NP + p_)
                lds_st(sums, tid, tot)
            gpu.barrier()
            rinv = _rsq(lds_ld(sums, N_MIX) * (1.0 / (HC_MULT * HIDDEN)) + EPS)
            pre = [
                sigmoid(
                    lds_ld(sums, i) * rinv * lds_ld(sums, SCW) + lds_ld(sums, HBW + i),
                    flushed=True,
                )
                + HC_EPS
                for i in range(HC_MULT)
            ]
            # SGLang's norm on gfx942 is fused into AITER's mHC pre: the mean square is
            # of the layer input before its rounding to bf16; the rounded input is what
            # the norm weight, then the rstd, multiply (the callers)
            li = []
            ss = fx.Float32(0.0)
            for q in range_constexpr(CPT // 4):
                for h in range_constexpr(2):
                    for e in range_constexpr(2):
                        v = fx.Float32(0.0)
                        for i in range_constexpr(HC_MULT):
                            word = got[i * (CPT // 4) + q][h]
                            v = v + pre[i] * bf2_f32(word)[e]
                        ss = ss + v * v
                        li.append(bf16_round(v))
            rstd = _rsq(block_sum(ss) * (1.0 / HIDDEN) + EPS)
            return li, rstd, gam, rinv

        def run_gate(stage, mode, early=None):
            """``mode`` "attn" writes post / comb to mailbox ``mix_a`` and the
            attention input to ``a_in``; "ffn" writes them out and the FFN input
            to ``a``. ``early``: the attention gate's constants (``gate_early``)."""
            attn = mode == "attn"
            a_out = mb("a_in" if attn else "a")
            for t in range(start(stage), S, G):
                s = fx.Int32(t)
                li, rstd, gam, rinv = gate_row(
                    stage, "aseam" if attn else "seam", s, attn, misc, early
                )
                pairs = [
                    bf16_pair(
                        li[2 * q] * gam[2 * q] * rstd,
                        li[2 * q + 1] * gam[2 * q + 1] * rstd,
                    )
                    for q in range(CPT // 2)
                ]
                if const_expr(attn):
                    # plain words, released by their drain before the box word
                    bo.buffer_store(
                        fx.Vector.from_elements(
                            [p.bitcast(fx.Int32) for p in pairs], fx.Int32
                        ),
                        _rsrc(a_out),
                        (s * HIDDEN + tid * CPT) // 2,
                        cache_modifier=CM_DEV,
                    )
                else:
                    for q in range_constexpr(CPT // 2):
                        put(a_out, (s * HIDDEN + tid * CPT + 2 * q) // 2, pairs[q])
                if const_expr(not attn and not dense):
                    # the row's FP8 blocks for the experts: a 128-value block is 16
                    # threads' values (as rounded to bf16 in the row)
                    av = [bf16_round(li[q] * gam[q] * rstd) for q in range(CPT)]
                    amax = fmath.absf(av[0])
                    for q in range_constexpr(1, CPT):
                        amax = fx.max(amax, fmath.absf(av[q]))
                    for offset in (1, 2, 4, 8):
                        amax = _xred(amax, offset, fx.max)
                    scale, inverse = act_scale(amax)
                    qv = act_quant(av, inverse)
                    for h in range_constexpr(CPT // 4):
                        put(
                            mb("xq"),
                            (s * HIDDEN + tid * CPT + 4 * h) // 4,
                            fp8_pack4(*qv[4 * h : 4 * h + 4]),
                        )
                    if tid % XQ_TPB == 0:
                        put(mb("xqs"), s * XQ_BLOCKS + tid // XQ_TPB, scale)
                # the row's word in every CTA's box, after every thread's stores of it
                if const_expr(attn):
                    rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                if _uniform(wave) == 0:
                    signal("box_a_in" if attn else "box_a", s)
                if wave == 0:
                    # lane l of each 16-lane row holds comb[l // 4][l % 4]: a row is a
                    # quad, a column one lane of each quad; sums keep the serial order
                    el = lane % (HC_MULT * HC_MULT)

                    def quad_sum(v):
                        tot = dpp_f32(v, v, dpp_quad_bcast(0))
                        for j in range_constexpr(1, HC_MULT):
                            tot = tot + dpp_f32(v, v, dpp_quad_bcast(j))
                        return tot

                    def col_sum(v):
                        # the last quad sums its column, then the other quads copy it
                        tot = dpp_f32(v, v, dpp_row_shr(12), 0x8)
                        for i in range_constexpr(1, HC_MULT - 1):
                            tot = tot + dpp_f32(v, v, dpp_row_shr(12 - 4 * i), 0x8)
                        tot = tot + v + HC_EPS
                        out = tot
                        for i in range_constexpr(HC_MULT - 1):
                            out = dpp_f32(out, tot, dpp_row_shl(12 - 4 * i), 1 << i)
                        return out

                    sc1 = lds_ld(misc, SCW + 1)
                    sc2 = lds_ld(misc, SCW + 2)
                    pi = lane % HC_MULT
                    post_v = (
                        sigmoid(
                            lds_ld(misc, HC_MULT + pi) * rinv * sc1
                            + lds_ld(misc, HBW + HC_MULT + pi),
                            flushed=True,
                        )
                        * HC_POST_MULT
                    )
                    if lane < HC_MULT:
                        if const_expr(attn):
                            put(mb("mix_a"), s * MIX_A + lane, post_v)
                        else:
                            bo.buffer_store(post_v, _rsrc(post_out), s * HC_MULT + lane)
                    o = 2 * HC_MULT
                    x = lds_ld(misc, o + el) * rinv * sc2 + lds_ld(misc, HBW + o + el)
                    mx = dpp_f32(x, x, dpp_quad_bcast(0))
                    for j in range_constexpr(1, HC_MULT):
                        mx = fx.max(mx, dpp_f32(x, x, dpp_quad_bcast(j)))
                    ex = _exp(x - mx)
                    x = div(ex, quad_sum(ex)) + HC_EPS
                    x = div(x, col_sum(x))
                    for _ in range_constexpr(SINKHORN_ITERS - 1):
                        x = div(x, quad_sum(x) + HC_EPS)
                        x = div(x, col_sum(x))
                    if lane < HC_MULT * HC_MULT:
                        if const_expr(attn):
                            put(mb("mix_a"), s * MIX_A + HC_MULT + lane, x)
                        else:
                            bo.buffer_store(
                                x, _rsrc(comb_out), s * HC_MULT * HC_MULT + lane
                            )
                gpu.barrier()

        # ================================================= KDA attention stages
        KD = KDA_DIM
        # a staged row of the KDA stages in LDS: a bf16 pair a word
        KXW = HIDDEN // 2
        CONV_TAPS = 4
        # 16-byte polls a thread holds at once when staging a projection's rows
        STAGE_GROUP = 8

        def unit_rm(w_rsrc, row0, kc, K, rows, b_word):
            """One 64-K bf16 MFMA unit of a row-major [rows, K] weight; rows past the
            end load the last row and are dropped by the caller."""
            r = fx.min(row0 + lane % 16, rows - 1)
            wv = [
                fx.Vector(
                    bo.buffer_load(
                        w_rsrc,
                        (r * K + kc * 64 + sp * 32 + (lane // 16) * 8) // 2,
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
                for sp in range(2)
            ]
            return ("bf16", wv, None, b_word + (lane // 16) * 4)

        def stage_rows(box, K, first=0, count=S):
            """Poll rows ``first`` .. ``first + count - 1``'s bf16 [K] vectors of
            mailbox ``box`` into LDS words ``(n - first) * K / 2 ..``, the B operand
            layout of ``unit_rm``; at most ``STAGE_GROUP`` loads a thread are held at
            once."""
            x_staged()
            nq = count * K // 4
            q0 = first * K // 4
            full = nq // THREADS
            for g0 in range_constexpr(0, full, STAGE_GROUP):
                group = range(g0, min(g0 + STAGE_GROUP, full))
                got = poll([(box, (q0 + tid + i * THREADS) * 2, 2) for i in group])
                for k, i in enumerate(group):
                    for j in range_constexpr(2):
                        lds_st(
                            xs,
                            (tid + i * THREADS) * 2 + j,
                            got[k][j].bitcast(fx.Float32),
                        )
            if const_expr(nq % THREADS):
                q = tid + full * THREADS
                if q < nq:
                    v = poll([(box, (q0 + q) * 2, 2)])[0]
                    for j in range_constexpr(2):
                        lds_st(xs, q * 2 + j, v[j].bitcast(fx.Float32))

        def stage_plain(base, K, first=0, count=S):
            """``stage_rows`` for a mailbox of plain words (packed bf16 pairs) its box
            releases: one read, 16 bytes a load."""
            x_staged()
            nl = count * K // 8 // THREADS
            assert nl * THREADS * 8 == count * K
            r = _rsrc(base)
            w0 = first * K // 2
            for g0 in range_constexpr(0, nl, STAGE_GROUP):
                group = range(g0, min(g0 + STAGE_GROUP, nl))
                got = [
                    fx.Vector(
                        bo.buffer_load(
                            r,
                            w0 + (tid + i * THREADS) * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                    for i in group
                ]
                for k, i in enumerate(group):
                    fx.ptr_store(
                        got[k].bitcast(fx.Float32), xs + (tid + i * THREADS) * 4
                    )

        def wait_ready(box, row=None):
            """Wave 0 waits for every row's word (or row ``row``'s) in this CTA's
            line of ``box`` (a broadcast row's word is set after its stores), so the
            payload's own poll is read once; the barrier holds the other waves."""
            if _uniform(wave) == 0:
                if const_expr(row is None):
                    words = [
                        (ln, 0, min(BOX_WORDS, S - ln * BOX_WORDS))
                        for ln in range(box_lines(S))
                    ]
                else:
                    words = [(row // BOX_WORDS, row % BOX_WORDS, 1)]
                await_box(box, words)
            gpu.barrier()

        # ===================== 3. merged q | k | v | beta | f_a | g_a projection
        # One task a 16-row tile of this rank's row-major bf16 weight, every row;
        # outputs rounded to bf16 as vLLM's GEMM stores them.
        IN_CPW = HIDDEN // 64 // WAVES

        N_IN = (IN_ROWS + IN_TILE - 1) // IN_TILE
        # the beta, f_a and g_a tiles (rows 3P ..) run first, in the first round
        IN_FIRST = 3 * P // IN_TILE

        # the tasks run on every CTA but the attention gate's S, the S slots before
        # the stage's first: those finish the gate's post / comb meanwhile
        IN_G = G - S
        # tasks a CTA runs at most. A task's first IN_AHEAD units a wave are issued
        # ahead: the first task's before the wait, a later task's before the previous
        # one reduces; all of them up to 4 rows, half at 8 (registers)
        IN_ROUNDS = (N_IN + IN_G - 1) // IN_G
        IN_AHEAD = IN_CPW if S <= 4 else IN_CPW // 2
        # units of a CTA's second task issued with its first task's, before the wait
        # (registers: all of them at 2 rows, 6 of 8 at 4, none at 8)
        IN_EARLY = IN_AHEAD if S <= 2 else (IN_AHEAD * 3 // 4 if S <= 4 else 0)

        # rows of the attention input a projection task stages at once
        IN_PER = staged_rows(S, HIDDEN)

        def run_inproj():
            r_w = _rsrc(w_in)
            t0 = start("inproj")

            def row0_of(t):
                tile = t + IN_FIRST
                return (tile >= N_IN).select(tile - N_IN, tile) * IN_TILE

            def unit_of(row0, c):
                kc = wave * IN_CPW + c
                return unit_rm(
                    r_w, row0, kc, HIDDEN, IN_ROWS, n_sel(IN_PER) * KXW + kc * 32
                )

            def ahead_of(t, lo=0, hi=IN_AHEAD):
                # past the last task: the last row only (dropped)
                row0 = (t < N_IN).select(row0_of(t), fx.Int32(IN_ROWS))
                return [unit_of(row0, c) for c in range(lo, hi)]

            def task(k, t, pre, early=()):
                row0 = row0_of(t)
                if const_expr(k == 0):
                    wait_ready("box_a_in")
                    mark("inproj_in")

                def stage(first, count):
                    # the CTA's first task stages every group; a later task finds
                    # the group it starts with staged (``run_row_groups``): between
                    # this task's last group and the next task nothing may store
                    # into the X area (now: a barrier, a mark, the next units' loads)
                    stage_plain(mb("a_in"), HIDDEN, first, count)

                def emit(rl, n, v):
                    row = row0 + rl
                    if row < IN_ROWS:
                        put(mb("proj"), n * IN_ROWS + row, bf16_round(v))

                run_row_groups(
                    IN_PER,
                    stage,
                    lambda c: unit_of(row0, c),
                    IN_CPW,
                    IN_AHEAD,
                    pre,
                    emit,
                    k=k,
                )
                gpu.barrier()
                if const_expr(k == 0):
                    mark("inproj_mid")
                if const_expr(k + 1 < IN_ROUNDS):
                    if t + IN_G < N_IN:
                        nxt = list(early) + ahead_of(t + IN_G, len(early))
                        task(k + 1, t + IN_G, nxt)

            if t0 < min(N_IN, IN_G):
                pre = ahead_of(t0)
                early = []
                if const_expr(IN_ROUNDS > 1 and IN_EARLY > 0):
                    early = ahead_of(t0 + IN_G, 0, IN_EARLY)
                task(0, t0, pre, early)

        # ===================== 4. f_b / g_b: the per-channel decay and output gates
        # One task 128 rows (a 16-row tile a wave, K = 128) of f_b or of g_b.
        FA = 3 * P + H

        def run_fgb():
            for t in range(start("fgb"), 2 * P // FGB_TILE, G):
                t = fx.Int32(t)
                half = t >= P // FGB_TILE
                src = FA + half.select(fx.Int32(KD), fx.Int32(0))
                # the task's weights load before its wait
                row0 = t * FGB_TILE + wave * 16
                r_w = _rsrc(half.select(w_gb, w_fb))
                lr = row0 - half.select(fx.Int32(P), fx.Int32(0))
                units = [
                    unit_rm(r_w, lr, kc, KD, P, n_sel() * (KD // 2) + kc * 32)
                    for kc in range(KD // 64)
                ]
                for pi in range_constexpr((S * KD // 2 + THREADS - 1) // THREADS):
                    q = tid + pi * THREADS
                    if q < S * KD // 2:
                        n = q // (KD // 2)
                        w = q % (KD // 2)
                        v0, v1 = get2_many([(mb("proj"), n * IN_ROWS + src + 2 * w)])[0]
                        lds_st(xs, n * (KD // 2) + w, bf16_pair(v0, v1))
                gpu.barrier()
                mark("fgb_in")
                acc = mma_units([fx.Float32(0.0) for _ in range(4)], units)
                # C[r][n] sits in lane n + 16 (r // 4), element r % 4
                if lane % 16 < S:
                    for e in range_constexpr(4):
                        put(
                            mb("gates"),
                            (lane % 16) * 2 * P + row0 + 4 * (lane // 16) + e,
                            bf16_round(acc[e]),
                        )
                gpu.barrier()

        # ===================== 5. short conv + gated delta rule + gated RMSNorm
        # One task a (row, head). A row whose state index is not positive (padding)
        # writes no state and outputs zeros.
        QO, KO, VO, G1O, G2O, OO, DO = 0, KD, 2 * KD, 3 * KD, 4 * KD, 5 * KD, 6 * KD
        # at 2 rows (and a TP size above 2) a decode launch's kda CTA runs its o_proj
        # task right after the head's output, then stores the new states; above 4 rows
        # the states also follow the output. The conv inputs wait in LDS words XO ..
        # (with o_proj, past its staged rows). The 2-row form is kept from the gfx950
        # launch: no width a server builds on gfx942 (6 and 12 rows) takes it, and no
        # gfx942 test builds one that does
        OPROJ_IN_KDA = S <= 2 and W > 2 and not VERIFY
        STATES_LAST = OPROJ_IN_KDA or S > 4
        XO = X_WORDS - 3 * KD if OPROJ_IN_KDA else 7 * KD
        # a verify task's LDS rows: row j's at words j * VB ..
        VB = 7 * KD
        assert not (kda and VERIFY) or (VL * VB <= X_WORDS and 3 * VL <= MISC_WORDS)
        assert not OPROJ_IN_KDA or XO >= max(7 * KD, S * P // 2)

        def conv_at(ch, j):
            """Element of channel ``ch``, tap ``j`` in a conv state slot, laid out
            [3P, taps] (dim first) or [taps, 3P]."""
            if const_expr(conv_dim_first):
                return ch * (CONV_TAPS - 1) + j
            return j * (3 * P) + ch

        def conv_sum(cw, st, x):
            """The short conv's sum of one channel: its weights ``cw`` over the state
            taps ``st`` (oldest first) and the new input ``x``. The terms are added
            as SGLang's conv kernels add them (``causal_conv1d_update`` and its fused
            chain-verify kernel): from 0, the state taps in turn, then x, every
            product rounded by itself. An f32 sum of four products is not exact, so
            the order is part of the value the SiLU is taken of."""
            a = fx.Float32(0.0)
            for k in range_constexpr(CONV_TAPS - 1):
                a = a + cw[k] * st[k]
            return a + cw[CONV_TAPS - 1] * x

        def kda_slot(r_idx, s):
            """SGLang's KDA state index of row ``s`` (a token launch's rows past the
            step's are pads: 0)."""
            if const_expr(tokens):
                n_rows = step_rows()
                idx = _uniform(
                    fx.Int32(
                        bo.buffer_load(
                            r_idx, fx.min(s, n_rows - 1), vec_width=1, dtype=T.i32
                        )
                    )
                )
                idx = (s < n_rows).select(idx, fx.Int32(0))
            else:
                idx = _uniform(
                    fx.Int32(bo.buffer_load(r_idx, s, vec_width=1, dtype=T.i32))
                )
            return idx

        def kda_verify_rows(hv, vr, k0, h, valid, r_irs):
            """A verify task's VL rows of the gated delta rule on this thread's 32
            state elements ``hv``: row ``vr`` of head ``h``'s state, columns ``k0``
            ... After row j the elements go to step j of the request's scratch row
            (``r_irs``; a valid request's) and the row's read-out of state row ``vr``
            to LDS word j * VB + OO + vr. A state row is four adjacent lanes (the two
            ``_xred`` steps pair lane ^ 1, lane ^ 2) and reads no other state row: it
            is the same instructions on whichever wave, and CTA, holds it."""

            def lds_v32(at):
                out = []
                for q in range_constexpr(8):
                    w = fx.Vector(fx.ptr_load(xs + (at + 4 * q), result_type=v4f))
                    out += [w[e] for e in range(4)]
                return out

            for j in range_constexpr(VL):
                beta = sigmoid(lds_ld(misc, 3 * j))
                kk = lds_v32(j * VB + KO + k0)
                dk = lds_v32(j * VB + DO + k0)
                dot = fx.Float32(0.0)
                for i in range_constexpr(32):
                    hv[i] = hv[i] * dk[i]
                    dot = dot + hv[i] * kk[i]
                for off in (1, 2):
                    dot = _xred(dot, off, lambda a, b: a + b)
                vn = beta * (lds_ld(xs, j * VB + VO + vr) - dot)
                qq = lds_v32(j * VB + QO + k0)
                o = fx.Float32(0.0)
                for i in range_constexpr(32):
                    hv[i] = hv[i] + vn * kk[i]
                    o = o + hv[i] * qq[i]
                for off in (1, 2):
                    o = _xred(o, off, lambda a, b: a + b)
                if valid:
                    st_state(r_irs, (j * H + h) * KD * KD + vr * KD + k0, hv)
                if tid % 4 == 0:
                    lds_st(
                        xs,
                        j * VB + OO + vr,
                        valid.select(bf16_round(o), fx.Float32(0.0)),
                    )

        def kda_verify_out(s0, h, won):
            """A verify task's outputs, a wave a row: row s0 + j's gated RMSNorm over
            its 128 read-outs (LDS words j * VB + OO ..) -> mailbox ``o_in`` and the
            head's signal."""
            for i in range_constexpr(0, VL, WAVES):
                # wave w: row i + w's output
                if wave + i < VL:
                    j = fx.min(wave + i, VL - 1)
                    row = s0 + j
                    e0 = 2 * lane
                    o0 = lds_ld(xs, j * VB + OO + e0)
                    o1 = lds_ld(xs, j * VB + OO + e0 + 1)
                    rstd = _rsq(wave_sum(o0 * o0 + o1 * o1) * (1.0 / KD) + O_NORM_EPS)
                    y0 = o0 * rstd * won[0] * sigmoid(lds_ld(xs, j * VB + G2O + e0))
                    y1 = o1 * rstd * won[1] * sigmoid(lds_ld(xs, j * VB + G2O + e0 + 1))
                    put(mb("o_in"), (row * P + h * KD + e0) // 2, bf16_pair(y0, y1))
                    signal("box_o_in", row * H + h)
            gpu.barrier()

        def run_kda_verify():
            """A verify step: one task a (request, head) runs the request's VL rows
            in order from its committed state, which it leaves as is; after row j it
            writes the state and the conv window to step j of the request's verify
            scratch row (its batch position), as SGLang's verify does. A pad request
            (state index not positive) writes nothing and outputs zeros, as do the
            width's rows past its whole requests.

            With ``KDA_PARTS`` > 1 a (request, head) is shared out over that many
            CTAs: part p is the task of the request's row p (task numbers the unsplit
            launch leaves idle) and holds state rows p * KD / KDA_PARTS .. on its
            first WAVES / KDA_PARTS waves, a thread the 32 elements it holds unsplit.
            Every part prepares the head's rows itself (the same instructions on the
            same inputs); the rows' chain stays inside a part, state row by state row.
            A part other than 0 hands its read-outs to part 0 through mailbox
            ``kda_o`` (packed as ``o_in``: they are bf16 values); part 0 puts them
            where its own are and makes the outputs as the unsplit task does: the RMS
            is one wave's sum over the same 128 values. Only part 0 writes the conv
            window; a state element is written by the part that holds it."""
            # a part's waves, state rows and read-out pairs; the pairs part 0 takes
            # (a thread a pair, either way)
            WPP = WAVES // KDA_PARTS
            VPP = KD // KDA_PARTS
            NPUT = VL * VPP // 2
            NGET = VL * (KD - VPP) // 2
            assert NPUT <= THREADS and NGET <= THREADS
            r_cw = _rsrc(conv_w)
            r_alog = _rsrc(a_log)
            r_dtb = _rsrc(dt_bias)
            r_won = _rsrc(w_on)
            r_idx = _rsrc(state_idx)
            for t in range(start("kda"), S * H, G):
                t = fx.Int32(t)
                s = t // H
                h = t % H
                if const_expr(KDA_PARTS == 1):
                    s0 = s
                    todo = (s % VL == 0) & (s < NREQ * VL)
                else:
                    part = s % VL
                    s0 = s - part
                    todo = (part < KDA_PARTS) & (s < NREQ * VL)
                if todo:
                    idx = kda_slot(r_idx, s0)
                    valid = idx > 0
                    slot = fx.Int64(fx.max(idx, fx.Int32(0)))
                    req = fx.Int64(s0 // VL)
                    r_cs = _rsrc(conv_state + slot * conv_stride * fx.Int64(2))
                    # the request's verify scratch rows: one resource each, a row's
                    # step in the index (a resource a step takes the launch's scalar
                    # registers)
                    r_icw = _rsrc(inter_conv + req * inter_conv_stride * fx.Int64(2))
                    r_irs = _rsrc(
                        inter_rec + req * inter_rec_stride * fx.Int64(STATE_BYTES)
                    )
                    ch = (fx.min(tid, 3 * KD - 1) // KD) * P + h * KD + tid % KD
                    gi = fx.min(tid, 2 * KD - 1)
                    st = [ld_bf16(r_cs, conv_at(ch, j)) for j in range(CONV_TAPS - 1)]
                    cw = [ld_f32(r_cw, ch * CONV_TAPS + j) for j in range(CONV_TAPS)]
                    kch = tid % KD
                    dtb = ld_f32(r_dtb, h * KD + kch)
                    amp = _exp(ld_f32(r_alog, h))
                    won = [ld_f32(r_won, 2 * lane + e) for e in range(2)]
                    vr = tid // 4
                    k0 = (tid % 4) * 32
                    r_rs = _rsrc(
                        rec_state
                        + (slot * rec_stride + fx.Int64(h * KD * KD))
                        * fx.Int64(STATE_BYTES)
                    )
                    if const_expr(KDA_PARTS == 1):
                        hv = ld_state(r_rs, vr * KD + k0)
                        wconv = valid
                    else:
                        # this part's state rows (its first WPP waves hold them),
                        # read before the wait as the unsplit task reads them: the
                        # other waves read a resource of no length (zeros, nothing
                        # is fetched; their ``vr`` is past the part's rows)
                        vr = part * VPP + vr
                        wconv = valid & (part == 0)
                        hv = ld_state(
                            bo.create_buffer_resource_from_addr(
                                rec_state
                                + (slot * rec_stride + fx.Int64(h * KD * KD))
                                * fx.Int64(STATE_BYTES),
                                num_records_bytes=(wave < WPP).select(
                                    fx.Int32(KD * KD * STATE_BYTES), fx.Int32(0)
                                ),
                            ),
                            vr * KD + k0,
                        )
                    # every thread polls (channel and gate clamped) every row
                    specs = []
                    for j in range_constexpr(VL):
                        row = s0 + j
                        specs += [
                            (mb("proj"), row * IN_ROWS + ch),
                            (
                                mb("gates"),
                                row * 2 * P + (gi // KD) * P + h * KD + gi % KD,
                            ),
                            (mb("proj"), row * IN_ROWS + 3 * P + h),
                        ]
                    got = getf_many(specs)
                    mark("kda_in")
                    # row j's q, k, v, gates, o, decay at LDS words j * VB ..,
                    # its beta and q, k sums of squares at misc 3 j ..
                    for j in range_constexpr(VL):
                        x, g, b_raw = got[3 * j], got[3 * j + 1], got[3 * j + 2]
                        a = conv_sum(cw, st, x)
                        st = st[1:] + [x]
                        if tid < 3 * KD:
                            lds_st(xs, j * VB + tid, bf16_round(div(a, 1.0 + _exp(-a))))
                            if tid < 2 * KD:
                                lds_st(xs, j * VB + G1O + tid, g)
                            if tid == 0:
                                lds_st(misc, 3 * j, b_raw)
                            if wconv:
                                for k in range_constexpr(CONV_TAPS - 1):
                                    bo.buffer_store(
                                        fx.Float32(st[k]).to(fx.BFloat16),
                                        r_icw,
                                        j * (CONV_TAPS - 1) * 3 * P + conv_at(ch, k),
                                    )
                    gpu.barrier()
                    for i in range_constexpr(0, 2 * VL, WAVES):
                        # wave w: row (i + w) // 2's q (even) or k sum of squares
                        jq = fx.min(wave + i, 2 * VL - 1)
                        j, qk = jq // 2, jq % 2
                        a0 = lds_ld(xs, j * VB + qk * KD + lane)
                        a1 = lds_ld(xs, j * VB + qk * KD + lane + 64)
                        ss = wave_sum(a0 * a0 + a1 * a1)
                        if (lane == 0) & (wave + i < 2 * VL):
                            lds_st(misc, 3 * j + 1 + qk, ss)
                    for i in range_constexpr(0, VL * KD, THREADS):
                        # channel kch of row (tid + i) // KD
                        j = (tid + i) // KD
                        if tid + i < VL * KD:
                            gk = lds_ld(xs, j * VB + G1O + kch) + dtb
                            lds_st(
                                xs,
                                j * VB + DO + kch,
                                _exp(div(KDA_LOWER_BOUND, 1.0 + _exp(-(amp * gk)))),
                            )
                    gpu.barrier()
                    # q and k scaled in place by their norms (as the rows' updates
                    # scale them)
                    for i in range_constexpr(0, 2 * VL * KD, THREADS):
                        j, c = (tid + i) // (2 * KD), (tid + i) % (2 * KD)
                        if tid + i < 2 * VL * KD:
                            sq = lds_ld(misc, 3 * j + 1 + c // KD)
                            scale = (c < KD).select(
                                _rsq(sq + L2_EPS) * (KD**-0.5), _rsq(sq + L2_EPS)
                            )
                            lds_st(xs, j * VB + c, lds_ld(xs, j * VB + c) * scale)
                    gpu.barrier()
                    if const_expr(KDA_PARTS == 1):
                        kda_verify_rows(hv, vr, k0, h, valid, r_irs)
                    else:
                        if wave < WPP:
                            kda_verify_rows(list(hv), vr, k0, h, valid, r_irs)
                    gpu.barrier()
                    mark("kda_upd")
                    if const_expr(KDA_PARTS == 1):
                        kda_verify_out(s, h, won)
                    else:
                        if part != 0:
                            # this part's read-outs (a pad request's zeros too) to
                            # part 0, a thread a pair of state rows
                            if tid < NPUT:
                                kp_j = tid // (VPP // 2)
                                kp_v = part * VPP + 2 * (tid % (VPP // 2))
                                put(
                                    mb("kda_o"),
                                    ((s0 + kp_j) * P + h * KD + kp_v) // 2,
                                    bf16_pair(
                                        lds_ld(xs, kp_j * VB + OO + kp_v),
                                        lds_ld(xs, kp_j * VB + OO + kp_v + 1),
                                    ),
                                )
                            # the task ends as the others do: no wave of the CTA
                            # goes on to the next stage before the puts are issued
                            gpu.barrier()
                        if part == 0:
                            # the other parts' read-outs to where the unsplit task
                            # has them (a thread a pair, the last one's repeated)
                            kg_t = fx.min(tid, NGET - 1)
                            kg_j = kg_t // ((KD - VPP) // 2)
                            kg_v = VPP + 2 * (kg_t % ((KD - VPP) // 2))
                            kg_o = bf2_f32(
                                poll(
                                    [
                                        (
                                            mb("kda_o"),
                                            ((s0 + kg_j) * P + h * KD + kg_v) // 2,
                                            1,
                                        )
                                    ]
                                )[0][0]
                            )
                            lds_st(xs, kg_j * VB + OO + kg_v, kg_o[0])
                            lds_st(xs, kg_j * VB + OO + kg_v + 1, kg_o[1])
                            gpu.barrier()
                            kda_verify_out(s0, h, won)
                # a width that is not whole requests: the rows past the last request
                # get zeros. Kept from the gfx950 launch: a server's widths on gfx942
                # are whole requests (6 and 12 rows of 6 a request), and no gfx942
                # test builds another
                if const_expr(NREQ * VL < S):
                    if s >= NREQ * VL:
                        if wave == 0:
                            put(
                                mb("o_in"),
                                (s * P + h * KD + 2 * lane) // 2,
                                bf16_pair(fx.Float32(0.0), fx.Float32(0.0)),
                            )
                            signal("box_o_in", t)

        def run_kda(then):
            """``then``: the CTA's o_proj task, run between the head's output and its
            state write-back with ``OPROJ_IN_KDA``."""
            r_cw = _rsrc(conv_w)
            r_alog = _rsrc(a_log)
            r_dtb = _rsrc(dt_bias)
            r_won = _rsrc(w_on)
            r_idx = _rsrc(state_idx)
            for t in range(start("kda"), S * H, G):
                t = fx.Int32(t)
                s = t // H
                h = t % H
                idx = kda_slot(r_idx, s)
                valid = idx > 0
                slot = fx.Int64(fx.max(idx, fx.Int32(0)))
                r_cs = _rsrc(conv_state + slot * conv_stride * fx.Int64(2))
                # every load that does not depend on the projections, before the wait
                ch = (fx.min(tid, 3 * KD - 1) // KD) * P + h * KD + tid % KD
                st = [ld_bf16(r_cs, conv_at(ch, j)) for j in range(CONV_TAPS - 1)]
                cw = [ld_f32(r_cw, ch * CONV_TAPS + j) for j in range(CONV_TAPS)]
                kch = tid % KD
                dtb = ld_f32(r_dtb, h * KD + kch)
                amp = _exp(ld_f32(r_alog, h))
                won = [ld_f32(r_won, 2 * lane + e) for e in range(2)]
                vr = tid // 4
                k0 = (tid % 4) * 32
                r_rs = _rsrc(
                    rec_state
                    + (slot * rec_stride + fx.Int64(h * KD * KD))
                    * fx.Int64(STATE_BYTES)
                )
                hv = ld_state(r_rs, vr * KD + k0)
                # one poll a thread: its conv channel, its gate and the row's beta
                if tid < 3 * KD:
                    gi = fx.min(tid, 2 * KD - 1)
                    x, g, b_raw = getf_many(
                        [
                            (mb("proj"), s * IN_ROWS + ch),
                            (
                                mb("gates"),
                                s * 2 * P + (gi // KD) * P + h * KD + gi % KD,
                            ),
                            (mb("proj"), s * IN_ROWS + 3 * P + h),
                        ]
                    )
                    a = conv_sum(cw, st, x)
                    lds_st(xs, tid, bf16_round(div(a, 1.0 + _exp(-a))))
                    if const_expr(STATES_LAST):
                        lds_st(xs, XO + tid, x)
                    if const_expr(not STATES_LAST):
                        if valid:
                            for j in range_constexpr(CONV_TAPS - 1):
                                nxt = st[j + 1] if j + 1 < CONV_TAPS - 1 else x
                                bo.buffer_store(
                                    fx.Float32(nxt).to(fx.BFloat16),
                                    r_cs,
                                    conv_at(ch, j),
                                )
                    if tid < 2 * KD:
                        lds_st(xs, G1O + tid, g)
                    if tid == 0:
                        lds_st(misc, 0, b_raw)
                gpu.barrier()
                mark("kda_in")
                if wave < 2:
                    a0 = lds_ld(xs, wave * KD + lane)
                    a1 = lds_ld(xs, wave * KD + lane + 64)
                    ss = wave_sum(a0 * a0 + a1 * a1)
                    if lane == 0:
                        lds_st(misc, 1 + wave, ss)
                if (wave >= 2) & (wave < 4):
                    # the channel decay, once a channel
                    gk = lds_ld(xs, G1O + kch) + dtb
                    lds_st(
                        xs,
                        DO + kch,
                        _exp(div(KDA_LOWER_BOUND, 1.0 + _exp(-(amp * gk)))),
                    )
                gpu.barrier()
                rq = _rsq(lds_ld(misc, 1) + L2_EPS) * (KD**-0.5)
                rk = _rsq(lds_ld(misc, 2) + L2_EPS)
                beta = sigmoid(lds_ld(misc, 0))
                kk = [lds_ld(xs, KO + k0 + i) * rk for i in range(32)]
                dot = fx.Float32(0.0)
                for i in range_constexpr(32):
                    hv[i] = hv[i] * lds_ld(xs, DO + k0 + i)
                    dot = dot + hv[i] * kk[i]
                for off in (1, 2):
                    dot = _xred(dot, off, lambda a, b: a + b)
                vn = beta * (lds_ld(xs, VO + vr) - dot)
                o = fx.Float32(0.0)
                for i in range_constexpr(32):
                    hv[i] = hv[i] + vn * kk[i]
                    o = o + hv[i] * (lds_ld(xs, QO + k0 + i) * rq)
                for off in (1, 2):
                    o = _xred(o, off, lambda a, b: a + b)

                def store_rec():
                    st_state(r_rs, vr * KD + k0, hv)

                if const_expr(not STATES_LAST):
                    if valid:
                        store_rec()
                if tid % 4 == 0:
                    lds_st(xs, OO + vr, valid.select(bf16_round(o), fx.Float32(0.0)))
                gpu.barrier()
                mark("kda_upd")
                if wave == 0:
                    e0 = 2 * lane
                    o0 = lds_ld(xs, OO + e0)
                    o1 = lds_ld(xs, OO + e0 + 1)
                    rstd = _rsq(wave_sum(o0 * o0 + o1 * o1) * (1.0 / KD) + O_NORM_EPS)
                    y0 = o0 * rstd * won[0] * sigmoid(lds_ld(xs, G2O + e0))
                    y1 = o1 * rstd * won[1] * sigmoid(lds_ld(xs, G2O + e0 + 1))
                    put(mb("o_in"), (s * P + h * KD + e0) // 2, bf16_pair(y0, y1))
                    # the head's word in every o_proj CTA's box, after its stores
                    signal("box_o_in", t)
                gpu.barrier()
                if const_expr(OPROJ_IN_KDA):
                    then()
                if const_expr(STATES_LAST):
                    if valid:
                        store_rec()
                        if tid < 3 * KD:
                            xn = lds_ld(xs, XO + tid)
                            for j in range_constexpr(CONV_TAPS - 1):
                                nxt = st[j + 1] if j + 1 < CONV_TAPS - 1 else xn
                                bo.buffer_store(
                                    fx.Float32(nxt).to(fx.BFloat16),
                                    r_cs,
                                    conv_at(ch, j),
                                )

        # ===================== 6. o_proj partial -> every peer's attention region
        # One task a 16-row tile of the row-major [HIDDEN, K] weight; the FFN seam
        # sums the TP partials as it does vLLM's. ``unit_of(row0, chunk, column)``
        # issues one K chunk (``cpw`` a wave, prefetched ``ahead`` at a time) of the
        # weight against the staged rows' B columns.
        def run_oproj(unit_of, K, cpw, ahead, done=None):
            """``done``: the CTA ran its task already (inside its kda task)."""
            O_PER = staged_rows(S, K)
            attn_base = fx.Int64(SY["attn"]) + fx.Int64(peer_slot) * fx.Int64(
                SY["_part_stride"]
            )
            t0 = start("oproj")
            if const_expr(done is not None):
                t0 = done.select(fx.Int32(HIDDEN // O_TILE), t0)
            for t in range(t0, HIDDEN // O_TILE, G):
                t = fx.Int32(t)
                row0 = t * O_TILE

                def u_o(c):
                    return unit_of(row0, wave * cpw + c, n_sel(O_PER))

                pre = [u_o(c) for c in range(ahead)]
                if const_expr(kda):
                    # wave w waits for lines w, w + WAVES, .. of the CTA's box (16
                    # kda heads' words a line), then every thread reads the payload
                    O_LINES = box_lines(BOXES["box_o_in"])
                    for li in range_constexpr((O_LINES + WAVES - 1) // WAVES):
                        if _uniform(wave) + li * WAVES < O_LINES:
                            await_box(
                                "box_o_in",
                                [(_uniform(wave) + li * WAVES, 0, BOX_WORDS)],
                            )
                    gpu.barrier()
                    mark("oproj_in")
                run_row_groups(
                    O_PER,
                    lambda first, count: stage_rows(mb("o_in"), K, first, count),
                    u_o,
                    cpw,
                    ahead,
                    pre,
                    emit_out(O_TILE),
                )
                gpu.barrier()
                if wave < W:
                    pair_count = S * O_TILE // 2
                    for batch in range_constexpr((pair_count + 63) // 64):
                        pair = lane + batch * 64
                        if pair < pair_count:
                            si = pair // (O_TILE // 2)
                            ri = (pair % (O_TILE // 2)) * 2
                            put_bf(
                                peer_base() + attn_base,
                                (rank * S + si) * HIDDEN + row0 + ri,
                                [
                                    lds_ld(outs, si * O_TILE + ri),
                                    lds_ld(outs, si * O_TILE + ri + 1),
                                ],
                                CM_SYS,
                            )
                gpu.barrier()

        # ======================================================= the step's tables
        # The step table ``dsa_rows`` holds, a row, (position, MLA cache slot, slot of
        # the index-cache pool the row completes, kpool tail slot, block-table row);
        # a padding row has position -1 or MLA slot 0. The token launch writes it for
        # the step's sparse-attention launches, which gfx942 does not build.
        def ld_i32(r, i):
            return fx.Int32(bo.buffer_load(r, i, vec_width=1, dtype=T.i32))

        def step_tab():
            """The step-input table (``STEP_TAB``): pointers as int64, counts as int32."""
            r_tab = _rsrc(dsa_tab)
            out = {}
            for i, n in enumerate(STEP_TAB):
                w = fx.Vector(bo.buffer_load(r_tab, i * 2, vec_width=2, dtype=T.i32))
                lo = _uniform(w[0])
                if const_expr(n in STEP_COUNTS):
                    out[n] = lo
                else:
                    out[n] = (fx.Int64(_uniform(w[1])) << 32) | fx.Int64(fx.Uint32(lo))
            return out

        def step_rows():
            """The step's rows (``n_rows`` of a token launch's step table)."""
            w = bo.buffer_load(
                _rsrc(dsa_tab), STEP_TAB.index("n_rows") * 2, vec_width=1, dtype=T.i32
            )
            return _uniform(fx.Int32(w))

        def write_step_tables():
            """CTA G - 1 writes the step's KDA slot table and row table for the
            step's later launches, as the spec's own tables hold them: a row with MLA
            slot 0 (SGLang's padding) has -1 words; the width's rows past the step's
            have KDA slot 0, -1 words and page-table row 0."""
            if bid == G - 1:
                if tid < S:
                    st = step_tab()
                    live = tid < st["n_rows"]
                    i = fx.min(tid, st["n_rows"] - 1)

                    def entry(name, words):
                        return ld_i32(_rsrc(st[name]), i * st[words])

                    pos = entry("positions", "positions_words")
                    loc = entry("out_cache_loc", "loc_words")
                    rpi = entry("req_pool_indices", "rpi_words")
                    slot = ld_i32(_rsrc(state_idx), i)
                    bo.buffer_store(
                        live.select(slot, fx.Int32(0)), _rsrc(st["slots"]), tid
                    )
                    valid = live & (loc != 0)
                    r_rows = _rsrc(st["rows"])
                    for k, v in (
                        (ROW_POS, pos),
                        (ROW_SLOT, loc),
                        (ROW_POOL_SLOT, loc // KPOOL),
                        (ROW_TAIL_SLOT, rpi * KPOOL),
                    ):
                        bo.buffer_store(
                            valid.select(fx.Int32(v), fx.Int32(-1)),
                            r_rows,
                            tid * ROW_WORDS + k,
                        )
                    bo.buffer_store(
                        live.select(fx.Int32(tid), fx.Int32(0)),
                        r_rows,
                        tid * ROW_WORDS + ROW_BT,
                    )

        def unit_fp8_rm(
            w_rsrc, s_rsrc, row0, kb, K, rows, b_word, scale_cols, shuffled
        ):
            """One 128-K block ``kb`` of a 16-row tile of an FP8 [rows, K] weight
            with f32 [rows / 128, K / 128] block scales (``row0 % 16 == 0``), row-major
            or AITER-shuffled ([rows / 16, K / 32, 2, 16 rows, 16 bytes])."""
            r = fx.min(row0 + lane % 16, rows - 1)
            if const_expr(shuffled):
                blk = (r // 16) * (K // 32) + kb * 4 + lane // 16
                word, half = (blk * 512 + (r % 16) * 16) // 4, 64
            else:
                word, half = (r * K + kb * 128 + (lane // 16) * 32) // 4, 4
            wv = [
                fx.Vector(
                    bo.buffer_load(w_rsrc, word + half * h, vec_width=4, dtype=T.i32)
                )
                for h in range(2)
            ]
            sc = ld_f32(s_rsrc, (row0 // 128) * scale_cols + kb)
            return ("fp8rm", wv, sc, b_word + (lane // 16) * 16)

        # ===================== the model's tail: mHC post, stream mean, final norm, LM head
        # hpost: one task a 32-column tile, every row: the four streams as the terminal
        # layer's hc_post rounds them, their mean (hc_contract) to mailbox ``hc``, and the
        # tile's sum of squares of it to ``hss``. lmhead: every CTA normalizes the rows
        # (rstd from the tiles' sums in a fixed order; bf16 as SGLang's RMSNorm stores
        # them), then runs 16-row tiles of this rank's vocabulary and pushes the bf16
        # logits to every rank. gather: each CTA turns its slice of the gathered logits
        # into f32.
        VR = SH.vocab
        N_VT = VR // HEAD_TILE
        HD_CPW = HIDDEN // 64 // WAVES
        HD_AHEAD = HD_CPW if S <= 4 else HD_CPW // 2
        HD_ROUNDS = (N_VT + G - 1) // G
        G_PAIRS = S * VOCAB // 2
        G_PER = (G_PAIRS + G - 1) // G
        assert VR % HEAD_TILE == 0 and N_ROW_TILES <= 2 * 64
        # every CTA runs its first tile before it asks whether there is another
        assert N_VT >= G, "the tail: fewer tiles of vocabulary rows a rank than CTAs"

        def run_head():
            r_x, r_res = _rsrc(attn_part), _rsrc(res_in)
            r_post, r_comb = _rsrc(post_in), _rsrc(comb_in)
            for t in range(start("hpost"), N_ROW_TILES, G):
                t = fx.Int32(t)
                col0 = t * ROW_TILE
                if tid < S * (ROW_TILE // 2):
                    s = tid // (ROW_TILE // 2)
                    c = (tid % (ROW_TILE // 2)) * 2
                    x0, x1 = ld_pair(r_x, s * HIDDEN + col0 + c)
                    rs = [
                        ld_pair(r_res, (s * HC_MULT + i) * HIDDEN + col0 + c)
                        for i in range(HC_MULT)
                    ]
                    h = []
                    for e in range_constexpr(2):
                        xe = x0 if e == 0 else x1
                        tot = fx.Float32(0.0)
                        for j in range_constexpr(HC_MULT):
                            acc = fx.Float32(0.0)
                            for i in range_constexpr(HC_MULT):
                                acc = (
                                    acc
                                    + ld_f32(r_comb, (s * HC_MULT + i) * HC_MULT + j)
                                    * rs[i][e]
                                )
                            tot = tot + bf16_round(
                                acc + ld_f32(r_post, s * HC_MULT + j) * xe
                            )
                        h.append(bf16_round(tot * (1.0 / HC_MULT)))
                    put(mb("hc"), (s * HIDDEN + col0 + c) // 2, bf16_pair(h[0], h[1]))
                    ss = h[0] * h[0] + h[1] * h[1]
                    for off in (1, 2, 4, 8):
                        ss = _xred(ss, off, lambda a, b: a + b)
                    if c == 0:
                        put(mb("hss"), s * N_ROW_TILES + t, ss)
                gpu.barrier()
            mark("hpost")
            r_wh, r_g = _rsrc(w_r), _rsrc(g_norm)
            logits_base = fx.Int64(SY["logits"]) + fx.Int64(peer_slot) * fx.Int64(
                SY["_logits_stride"]
            )
            t0 = start("lmhead")

            HD_PER = staged_rows(S, HIDDEN)

            def u_h(row0, c):
                kc = wave * HD_CPW + c
                return unit_rm(
                    r_wh, row0, kc, HIDDEN, VR, n_sel(HD_PER) * (HIDDEN // 2) + kc * 32
                )

            def stage_normed(first, count):
                """Rows first .. of the contracted streams, normalized in place:
                thread tid holds columns tid * CPT .. of every row."""
                stage_rows(mb("hc"), HIDDEN, first, count)
                gpu.barrier()
                for j in range_constexpr(count):
                    rstd = lds_ld(misc, first + j)
                    for q in range_constexpr(CPT // 2):
                        wd = j * (HIDDEN // 2) + tid * (CPT // 2) + q
                        v0, v1 = bf2_f32(lds_ld(xs, wd).bitcast(fx.Int32))
                        lds_st(
                            xs,
                            wd,
                            bf16_pair(
                                (v0 * rstd) * gam[2 * q], (v1 * rstd) * gam[2 * q + 1]
                            ),
                        )

            def ahead(tile):
                # past the last tile: the last row only (dropped)
                row0 = (tile < N_VT).select(tile * HEAD_TILE, fx.Int32(VR))
                return [u_h(row0, c) for c in range(HD_AHEAD)]

            def tile_task(k, tile, pre):
                # every row at once: staged before the CTA's first tile and reused;
                # in groups: a tile after the first reuses the group it starts with.
                # Either way nothing may store into the X area between two tiles of
                # a CTA (now: the tile's logits to the peers, the next units' loads)
                def stage(first, count):
                    if const_expr(HD_PER < S):
                        stage_normed(first, count)

                run_row_groups(
                    HD_PER,
                    stage,
                    lambda c: u_h(tile * HEAD_TILE, c),
                    HD_CPW,
                    HD_AHEAD,
                    pre,
                    emit_out(HEAD_TILE),
                    k=k,
                )
                gpu.barrier()
                if wave < W:
                    for li in range_constexpr((S * HEAD_TILE // 2 + 63) // 64):
                        pq = lane + li * 64
                        if pq < S * HEAD_TILE // 2:
                            si = pq // (HEAD_TILE // 2)
                            ri = (pq % (HEAD_TILE // 2)) * 2
                            put_bf(
                                peer_base() + logits_base,
                                si * VOCAB + rank * VR + tile * HEAD_TILE + ri,
                                [
                                    bf16_round(lds_ld(outs, si * HEAD_TILE + ri)),
                                    bf16_round(lds_ld(outs, si * HEAD_TILE + ri + 1)),
                                ],
                                CM_SYS,
                            )
                gpu.barrier()
                if const_expr(k + 1 < HD_ROUNDS):
                    if tile + G < N_VT:
                        tile_task(k + 1, tile + G, ahead(tile + G))

            pre = ahead(t0)
            gam = ld_bf16s(r_g, tid * CPT, CPT)
            # the rows' rstd: wave w sums rows w, w + WAVES, ..'s tile sums (lanes l,
            # l + 64), then the wave in a fixed order
            for wi in range_constexpr((S + WAVES - 1) // WAVES):
                sw = wave + wi * WAVES
                if sw < S:
                    parts = getf_many(
                        [
                            (
                                mb("hss"),
                                sw * N_ROW_TILES
                                + fx.min(lane + 64 * i, N_ROW_TILES - 1),
                            )
                            for i in range(2)
                        ]
                    )
                    tot = parts[0] + (lane + 64 < N_ROW_TILES).select(
                        parts[1], fx.Float32(0.0)
                    )
                    tot = wave_sum(tot)
                    if lane == 0:
                        lds_st(misc, sw, _rsq(tot * (1.0 / HIDDEN) + EPS))
            gpu.barrier()
            mark("lmhead_in")
            if const_expr(HD_PER >= S):
                stage_normed(0, S)
                gpu.barrier()
            tile_task(0, t0, pre)
            mark("lmhead")
            own = sym + logits_base
            r_out = _rsrc(x_out)
            n_g = (G_PER + THREADS - 1) // THREADS
            qs = [
                fx.min(bid * G_PER + fx.min(tid + i * THREADS, G_PER - 1), G_PAIRS - 1)
                for i in range(n_g)
            ]
            got = poll([(own, q, 1) for q in qs], "one-as")
            mark("gather_in")
            for i in range_constexpr(n_g):
                if tid + i * THREADS < G_PER:
                    v0, v1 = bf2_f32(got[i][0])
                    bo.buffer_store(
                        fx.Vector.from_elements([v0, v1], fx.Float32), r_out, qs[i] * 2
                    )

        # ------------------------------------------------------------ the epoch
        # The first stage's loads that wait for nothing go out with the prologue's, then
        # the prologue's are read.
        early_seam = early_gate = None
        if const_expr(EARLY):
            early_seam = seam_early()
            early_gate = gate_early()
        if const_expr(PRO):
            tag, peer_slot = read_epoch(step_word)
            peer_dst = read_peer(pv)
            launch_guard = new_guard()

        mark("epoch")
        if const_expr(head):
            run_head()
            mark("end")
            return
        if const_expr(kda):
            r_wo_kda = _rsrc(w_o)
            O_CPW = P // 64 // WAVES
            if const_expr(tokens):
                write_step_tables()
            run_seam("aseam", "attn", early_seam)
            mark("aseam")
            run_gate("agate", "attn", early_gate)
            mark("agate")
            run_inproj()
            mark("inproj")
            run_fgb()
            mark("fgb")

            def kda_oproj(done=None):
                run_oproj(
                    lambda row0, kc, col: unit_rm(
                        r_wo_kda, row0, kc, P, HIDDEN, col * (P // 2) + kc * 32
                    ),
                    P,
                    O_CPW,
                    min(4, O_CPW),
                    done,
                )

            # a CTA has at most one kda task; with ``OPROJ_IN_KDA`` it runs its o_proj
            # task inside it
            assert S * H <= G
            if const_expr(VERIFY):
                run_kda_verify()
            else:
                run_kda(kda_oproj)
            mark("kda")
            kda_oproj(start("kda") < S * H if OPROJ_IN_KDA else None)
            mark("oproj")
            run_seam("seam", "ffn_own")
        else:
            run_seam("seam", "ffn")
        mark("seam")
        run_gate("gate", "ffn")
        mark("gate")
        # ======== dense MLP (layers 0-2): FP8 gate | up + clamped SiLU, FP8 down + TP reduce
        # bf16 activations; gate and up rounded to bf16 as SGLang's GEMM stores them, mid
        # rounded to bf16 as its activation stores it
        DI = SH.dense_inter
        DXW = HIDDEN // 2
        DUG_CPW = HIDDEN // FP8_BLOCK // (WAVES // 2)
        DUG_AHEAD = DUG_CPW if S <= 4 else DUG_CPW // 2
        DDN_KB = DI // FP8_BLOCK
        DDN_CPW = -(-DDN_KB // WAVES)
        # rows of the FFN input, and of the mid, a dense task stages at once
        DUG_PER = staged_rows(S, HIDDEN)
        DDN_PER = staged_rows(S, DI)

        def store_x(s, row, v0, v1):
            bo.buffer_store(
                fx.Vector.from_elements([v0, v1], fx.Float32).to(fx.BFloat16),
                _rsrc(x_out),
                s * HIDDEN + row,
            )

        def run_dense():
            r_gu, r_gus = _rsrc(w_ug), _rsrc(s_ug)
            r_dn, r_dns = _rsrc(w_dn), _rsrc(s_dn)
            # one task 16 gate rows (waves 0-3) and the same 16 up rows (waves 4-7)
            for t in range(start("dug"), DI // DUG_TILE, G):
                t = fx.Int32(t)
                row0 = (wave // (WAVES // 2)) * DI + t * DUG_TILE

                def u_gu(c):
                    kb = (wave % (WAVES // 2)) * DUG_CPW + c
                    return unit_fp8_rm(
                        r_gu,
                        r_gus,
                        row0,
                        kb,
                        HIDDEN,
                        2 * DI,
                        n_sel(DUG_PER) * DXW + kb * 64,
                        HIDDEN // FP8_BLOCK,
                        DENSE_SH,
                    )

                pre = [u_gu(c) for c in range(DUG_AHEAD)]
                wait_ready("box_a")
                mark("dug_in")
                run_row_groups(
                    DUG_PER,
                    lambda first, count: stage_rows(mb("a"), HIDDEN, first, count),
                    u_gu,
                    DUG_CPW,
                    DUG_AHEAD,
                    pre,
                    emit_out(2 * DUG_TILE),
                    2,
                )
                gpu.barrier()
                if tid < S * DUG_TILE // 2:
                    n = tid // (DUG_TILE // 2)
                    r = (tid % (DUG_TILE // 2)) * 2
                    mids = []
                    for j in range_constexpr(2):
                        g = fx.min(
                            bf16_round(lds_ld(outs, n * 2 * DUG_TILE + r + j)),
                            SWIGLU_LIMIT,
                        )
                        v = fx.min(
                            fx.max(
                                bf16_round(
                                    lds_ld(outs, n * 2 * DUG_TILE + DUG_TILE + r + j)
                                ),
                                -SWIGLU_LIMIT,
                            ),
                            SWIGLU_LIMIT,
                        )
                        mids.append(g * _rcp(1.0 + _exp(-g)) * v)
                    put(
                        mb("dmid"),
                        (n * DI + t * DUG_TILE + r) // 2,
                        bf16_pair(mids[0], mids[1]),
                    )
                gpu.barrier()
            mark("dug")
            # one task 16 output rows of the whole K, then the TP reduce of the tile
            for t in range(start("down"), HIDDEN // DN_TILE, G):
                t = fx.Int32(t)
                gpu.barrier()
                row0 = t * DN_TILE

                def u_dn(c):
                    kb = wave * DDN_CPW + c
                    if const_expr(DDN_KB % WAVES):
                        kb = fx.min(kb, DDN_KB - 1)
                    unit = unit_fp8_rm(
                        r_dn,
                        r_dns,
                        row0,
                        kb,
                        DI,
                        HIDDEN,
                        n_sel(DDN_PER) * (DI // 2) + kb * 64,
                        DDN_KB,
                        DENSE_SH,
                    )
                    if const_expr(DDN_KB % WAVES):
                        fmt, wv, sc, bw = unit
                        live = wave * DDN_CPW + c < DDN_KB
                        unit = (fmt, wv, live.select(sc, fx.Float32(0.0)), bw)
                    return unit

                pre = [u_dn(c) for c in range(DDN_CPW)]
                run_row_groups(
                    DDN_PER,
                    lambda first, count: stage_rows(mb("dmid"), DI, first, count),
                    u_dn,
                    DDN_CPW,
                    DDN_CPW,
                    pre,
                    emit_out(DN_TILE),
                )
                gpu.barrier()
                peer_reduce("ffn", t, store_x, DN_TILE)
                gpu.barrier()

        if const_expr(dense):
            run_dense()
            mark("end")
            return
        # ====== 2. router scores: one task a (sample, tile of ROUTER_TILE experts)
        r_wr = _rsrc(w_r)
        R_NKC = HIDDEN // 64
        R_CPW = R_NKC // WAVES // 2
        ROUTER_OWN_ROW = S * N_ROUTER <= G
        for tt in range(start("router"), S * N_ROUTER, G):
            tt = fx.Int32(tt)
            t = tt % N_ROUTER
            router_sample = tt // N_ROUTER
            # K-fold: MFMA rows / B columns 0..7 take this wave's first K half, rows /
            # columns 8..15 the second; logit = C[r][n] + C[8 + r][8 + n]
            r_sub = t * ROUTER_TILE % 16
            r_ln = (lane & -16) | (r_sub + lane % ROUTER_TILE)
            r_fold = (lane % 16) // ROUTER_TILE

            def u_r(c):
                kc = wave * (R_NKC // WAVES) + r_fold * R_CPW + c
                return unit_bf16(r_wr, t * ROUTER_TILE // 16, kc, R_NKC, kc * 32, r_ln)

            pre = [u_r(c) for c in range(R_CPW)]
            # the row, bf16, into LDS words 0 .. HIDDEN / 2: computed from the seam's
            # streams as its gate computes it when no CTA runs two router tasks, else
            # the gate's
            if const_expr(ROUTER_OWN_ROW):
                li, rstd, gam, _ = gate_row(
                    "router", "seam", router_sample, False, xs + PM_WORDS
                )
                for q in range_constexpr(CPT // 2):
                    lds_st(
                        xs,
                        tid * (CPT // 2) + q,
                        bf16_pair(
                            li[2 * q] * gam[2 * q] * rstd,
                            li[2 * q + 1] * gam[2 * q + 1] * rstd,
                        ),
                    )
            else:
                wait_ready("box_a", router_sample)
                nq = HIDDEN // 4
                vals = poll(
                    [
                        (
                            mb("a"),
                            (router_sample * HIDDEN + (tid + i * THREADS) * 4) // 2,
                            2,
                        )
                        for i in range(nq // THREADS)
                    ]
                )
                for i in range_constexpr(nq // THREADS):
                    for j in range_constexpr(2):
                        lds_st(
                            xs,
                            (tid + i * THREADS) * 2 + j,
                            vals[i][j].bitcast(fx.Float32),
                        )
            gpu.barrier()
            mark("router_in")
            acc = run_units(u_r, R_CPW, R_CPW, pre)
            fx.ptr_store(
                fx.Vector.from_elements(acc, fx.Float32),
                red + (wave * 64 + lane) * 4,
            )
            gpu.barrier()
            if tid < ROUTER_TILE:
                r = tid % ROUTER_TILE
                logit = fx.Float32(0.0)
                for w in range_constexpr(WAVES):
                    for f in range_constexpr(2):
                        m = f * ROUTER_TILE + r
                        logit = logit + lds_ld(
                            red,
                            (w * 64 + f * ROUTER_TILE + 16 * (m // 4)) * 4 + m % 4,
                        )
                # SGLang rounds the router GEMM's logits to bf16
                logit = bf16_round(logit)
                # the score as AITER's router makes it of that logit: the reciprocal
                # instruction's value of 1 + exp2(t), t = -log2(e) x logit as its f64
                # product rounded to f32 (the split fma: config.py). The plain f32
                # product is another f32 for one bf16 logit in six
                t_exp = fmath.fma(
                    fx.Float32(ROUTE_NEG_LOG2E_HI),
                    logit,
                    fx.Float32(ROUTE_NEG_LOG2E_LO) * logit,
                )
                put(
                    mb("scores"),
                    router_sample * N_EXPERTS + t * ROUTER_TILE + r,
                    _rcp(1.0 + _exp2(t_exp)),
                )
            gpu.barrier()
        mark("router")

        def dn_route(bs):
            """Expert routing: one whole wave per sample, in wave-sized batches.
            Slot 0 is the shared expert (weight 1), slot k + 1 pick k."""
            for sample_batch in range_constexpr(sample_wave_batches(S)):
                route_sample = wave + sample_batch * WAVES
                if route_sample < S:
                    e, w = route_top8(route_sample, bs)
                    if lane < MOE_SLOTS:
                        q = route_sample * MOE_SLOTS + (lane + 1) % MOE_SLOTS
                        lds_st(keys, q, (lane == TOP_K).select(fx.Int32(SHARED), e))
                        lds_st(dnw, q, (lane == TOP_K).select(fx.Float32(1.0), w))

        # ===================== 3. expert up/gate + clamped SiLU
        # one expert's bytes of a [rows, K] weight and of its scales: FP8 with f32
        # 128 x 128 block scales
        def expert_bytes(rows, k):
            return rows * k, (rows // 128) * (k // 128) * 4

        def ug_mid(sums, shared=None):
            """The clamped SwiGLU of a thread's two (gate, up) sums, in f32.
            ``shared`` (a runtime flag: the shared expert's slot): as SGLang makes the
            shared expert's mid on gfx942, from the sums rounded to bf16 (its GEMM
            writes gate | up in bf16) and with SiLU's quotient a rounded division
            (AITER's fused clamp + SiLU + multiply: gate / (1 + exp2(-gate x
            log2 e)) x up); a routed slot's takes the sums as they are and the
            reciprocal."""
            mids = []
            for j in range_constexpr(2):
                gs, us = sums[0][j], sums[1][j]
                if const_expr(shared is not None):
                    gs = shared.select(bf16_round(gs), gs)
                    us = shared.select(bf16_round(us), us)
                g = fx.min(gs, SWIGLU_LIMIT)
                v = fx.min(fx.max(us, -SWIGLU_LIMIT), SWIGLU_LIMIT)
                d = 1.0 + _exp(-g)
                r = _rcp(d)
                silu = g * r
                if const_expr(shared is not None):
                    # (``div``: the gate has no lower limit, and below -88.72 the
                    # divisor is +inf)
                    silu = shared.select(div(g, d), silu)
                mids.append(silu * v)
            return mids

        # ===================== 3b. mid FP8 quant, one task a (row, slot)
        # The slot's mid (bf16, as its up/gate tasks published it; the shared
        # expert's in f32) -> FP8 words and the f32 scale of each 128-value block,
        # which down's B operand holds. A thread takes 4 values; a block is 32
        # threads.
        MQ_T = expert_inter // 4
        MQ_TPB = ACT_BLOCK // 4
        assert MQ_T % 64 == 0 and MQ_T <= THREADS and MQ_TPB == 32

        def block_amax(xv):
            """The largest magnitude of a 128-value block: of a thread's 4 values,
            then of the block's 32 threads'."""
            amax = fmath.absf(xv[0])
            for q in range_constexpr(1, 4):
                amax = fx.max(amax, fmath.absf(xv[q]))
            for offset in (1, 2, 4, 8, 16):
                amax = _xred(amax, offset, fx.max)
            return amax

        def mid_fp8(w):
            """A thread's 4 mid values (two bf16 pair words) over the scale of their
            128-value block (32 threads' values): (the 4 quantized values, the
            scale)."""
            xv = [v for e in range(2) for v in bf2_f32(w[e])]
            scale, inverse = act_scale(block_amax(xv))
            return act_quant(xv, inverse), scale

        def shared_fp8(xv):
            """A thread's 4 f32 mid values of the shared expert over the scale of
            their 128-value block, as SGLang's fused clamp + SiLU + multiply
            quantizes its f32 product (AITER's ``_fp8_quant_op``): the scale is
            max(amax, ACT_FLOOR) / FNUZ_MAX, a rounded division where ``act_scale``
            multiplies by f32(1 / FNUZ_MAX); a value x (1 / scale)."""
            amax = fx.max(block_amax(xv), fx.Float32(ACT_FLOOR))
            scale = div(amax, fx.Float32(FNUZ_MAX))
            return act_quant(xv, div(fx.Float32(1.0), scale)), scale

        def mid_sh_pair(i):
            """Pair ``i`` of ``mid_sh`` as (base, pair) from ``mid``'s base, a mailbox
            before it in the scratch. A base of its own is one more buffer descriptor
            (four scalar registers) held across the MoE stages, and a kda launch has
            none to spare: with it LLVM leaves spill slots in the frame."""
            apart = SC["mid_sh"] - SC["mid"]
            assert apart > 0 and apart % 8 == 0  # a pair is 8 bytes
            return mb("mid"), apart // 8 + i

        UG_KU = (HIDDEN // 128) // WAVES
        assert UG_KU == 4 and UG_RG == 4
        # a row's FP8 input in LDS: 4 values a word
        QXW = HIDDEN // 4

        def run_moe_rows():
            """The MoE under expert parallel (SGLang's ep_size == tp_size): this rank
            holds N_LOCAL whole routed experts (global ids rank * N_LOCAL .., width
            ``inter``) and its TP slice of the shared expert (width SHARED_INTER).
            Every CTA routes every row; a slot whose expert another rank holds does
            nothing here (its tasks return at once), and the ranks' partials meet in
            the FFN reduce, as SGLang sums them.

            - up/gate: one task a (row, slot, 16 intermediate values): their gate
              rows (waves 0-3) and up rows (waves 4-7) of the slot's expert against
              the row's FP8 input, 8 K blocks a wave summed in order, then the waves
              in order; the clamped SwiGLU -> ``mid`` (bf16).
            - mid quant: one task a (row, slot).
            - down: one task a 16-row tile of the output, every row: a row's slots on
              this rank in slot order, then the shared expert's slice; a slot's FP8
              mid against the tile's rows of its down weight (K blocks in order
              inside a wave, then the waves in order), times its route weight, added
              to the row's sums; then the TP reduce of the tile.

            The task counts do not depend on the routing; a row's sums depend only on
            the row."""
            R_INTER, S_INTER = expert_inter, SHARED_INTER
            R_TILES, SH_TILES = R_INTER // UG_TILE, S_INTER // UG_TILE
            ROW_TASKS = SH_TILES + TOP_K * R_TILES
            MID_ROW = mid_row(R_INTER, S_INTER)
            RUG_W, RUG_S = expert_bytes(2 * R_INTER, HIDDEN)
            RDN_W, RDN_S = expert_bytes(HIDDEN, R_INTER)
            SDN_W, SDN_S = expert_bytes(HIDDEN, S_INTER)
            # the rank's first expert: rank * N_LOCAL where a rank holds whole experts
            # (below N_EXPERTS, by the builder's assertion), 0 where every rank holds
            # a slice of each expert (N_LOCAL = N_EXPERTS)
            first = _uniform(rank * N_LOCAL % N_EXPERTS)

            def slot_expert(s, slot, is_sh):
                """(index among this rank's experts, whether this rank runs the
                slot) of row ``s``'s slot (0: the shared expert)."""
                e = _uniform(lds_ld(keys, s * MOE_SLOTS + slot))
                return e - first, is_sh | ((e >= first) & (e < first + N_LOCAL))

            def mid_at(s, slot, is_sh):
                """First value of a (row, slot)'s mid: the routed slots, then the
                shared expert's."""
                return s * MID_ROW + is_sh.select(
                    fx.Int32(TOP_K * R_INTER), (slot - 1) * R_INTER
                )

            dn_route(load_bias())
            gpu.barrier()
            if start("ug") == 0:
                # the routing, for the checks; and each row's slots on this rank
                # (their count, then the slots): wave w a row, lane l slot l + 1
                if tid < S * MOE_SLOTS:
                    put(mb("sel"), tid, lds_ld(keys, tid))
                    put(mb("prob"), tid, lds_ld(dnw, tid))
                for batch in range_constexpr(sample_wave_batches(S)):
                    s = wave + batch * WAVES
                    if s < S:
                        slot = fx.min(lane, TOP_K - 1) + 1
                        e = lds_ld(keys, s * MOE_SLOTS + slot)
                        mine = (lane < TOP_K) & (e >= first) & (e < first + N_LOCAL)
                        bal = ballot(mine)
                        if mine:
                            put(
                                mb("local"),
                                s * MOE_SLOTS + 1 + lanes_below(bal, lane),
                                slot,
                            )
                        if lane == 0:
                            put(mb("local"), s * MOE_SLOTS, popcount(bal))
            mark("route")

            # ---- up/gate
            UG_CPW = HIDDEN // ACT_BLOCK // (WAVES // 2)
            for t in range(start("ug"), S * ROW_TASKS, G):
                t = fx.Int32(t)
                s = t // ROW_TASKS
                q = t % ROW_TASKS
                is_sh = q < SH_TILES
                rq = fx.max(q - SH_TILES, fx.Int32(0))
                slot = is_sh.select(fx.Int32(0), 1 + rq // R_TILES)
                tile = is_sh.select(q, rq % R_TILES)
                le, local = slot_expert(s, slot, is_sh)
                if local:
                    a = ka("w_ug", "s_ug", "w_sh_ug", "s_sh_ug")
                    rw = _rsrc(
                        is_sh.select(a.w_sh_ug, a.w_ug + fx.Int64(le) * fx.Int64(RUG_W))
                    )
                    rs = _rsrc(
                        is_sh.select(a.s_sh_ug, a.s_ug + fx.Int64(le) * fx.Int64(RUG_S))
                    )
                    # gate rows, then the same up rows a half of the row groups on
                    half = is_sh.select(fx.Int32(SH_TILES), fx.Int32(R_TILES))
                    rg = (wave // (WAVES // 2)) * half + tile

                    def u_g(c):
                        kc = (wave % (WAVES // 2)) * UG_CPW + c
                        return unit_expert(rw, rs, rg, kc, HIDDEN, kc * 32, 8 + kc)

                    pre = [u_g(c) for c in range(UG_CPW // 2)]
                    stage_xq([s])
                    gpu.barrier()
                    acc = run_units(u_g, UG_CPW, UG_CPW // 2, pre)
                    reduce_rows(2, acc, emit_out(2 * UG_TILE), 1)
                    gpu.barrier()
                    if tid < UG_TILE // 2:
                        r = tid * 2
                        mids = ug_mid(
                            [
                                [lds_ld(outs, r + j) for j in range(2)],
                                [lds_ld(outs, UG_TILE + r + j) for j in range(2)],
                            ],
                            is_sh,
                        )
                        # the shared expert's in f32 (``mid_sh``: a pair a value),
                        # a routed slot's rounded to bf16 (``mid``: a pair two values)
                        if is_sh:
                            put_f2(*mid_sh_pair(s * S_INTER + tile * UG_TILE + r), mids)
                        if q >= SH_TILES:
                            put_bf(
                                mb("mid"),
                                mid_at(s, slot, is_sh) + tile * UG_TILE + r,
                                mids,
                            )
            mark("ug")

            # ---- mid quant
            for t in range(start("midq"), S * MOE_SLOTS, G):
                t = fx.Int32(t)
                s = t // MOE_SLOTS
                slot = t % MOE_SLOTS
                is_sh = slot == 0
                _, local = slot_expert(s, slot, is_sh)
                at = mid_at(s, slot, is_sh)
                if is_sh:
                    # the shared expert's slice (every rank has one): 4 f32 values
                    e0 = s * S_INTER + fx.min(tid, S_INTER // 4 - 1) * 4
                    got = poll([(*mid_sh_pair(e0), 2), (*mid_sh_pair(e0 + 2), 2)])
                    qv, scale = shared_fp8(
                        [
                            got[i][j].bitcast(fx.Float32)
                            for i in range(2)
                            for j in range(2)
                        ]
                    )
                    if tid < S_INTER // 4:
                        put(mb("midq"), at // 4 + tid, fp8_pack4(*qv))
                        if tid % MQ_TPB == 0:
                            put(mb("midqs"), at // ACT_BLOCK + tid // MQ_TPB, scale)
                if slot > 0:
                    if local:
                        e0 = fx.min(tid, R_INTER // 4 - 1) * 4
                        qv, scale = mid_fp8(poll([(mb("mid"), (at + e0) // 2, 2)])[0])
                        if tid < R_INTER // 4:
                            put(mb("midq"), at // 4 + tid, fp8_pack4(*qv))
                            if tid % MQ_TPB == 0:
                                put(
                                    mb("midqs"),
                                    at // ACT_BLOCK + tid // MQ_TPB,
                                    scale,
                                )
            mark("midq")

            # ---- down
            DN_T = HIDDEN // BLOCKS
            assert DN_TILE == DN_T == 16 and S_INTER // 8 <= THREADS

            def store_x(s, row, v0, v1):
                bo.buffer_store(
                    fx.Vector.from_elements([v0, v1], fx.Float32).to(fx.BFloat16),
                    _rsrc(x_out),
                    s * HIDDEN + row,
                )

            for t in range(start("down"), HIDDEN // DN_T, G):
                t = fx.Int32(t)
                gpu.barrier()
                a = ka("w_dn", "s_dn", "w_sh_dn", "s_sh_dn")
                if tid < S * DN_T:
                    lds_st(outs, tid, fx.Float32(0.0))

                def slot_term(K, w_addr, s_addr, w_bytes, s_bytes, at, wk, s):
                    """Row ``s``'s sums of the tile += ``wk`` x (the slot's FP8 mid,
                    first value ``at``, K wide) @ (the tile's 16 rows of the slot's
                    down weight)."""
                    NK = K // ACT_BLOCK
                    UPW = max(1, NK // WAVES)
                    NW2 = K // 8  # threads that stage two words each
                    wi = fx.min(tid, NW2 - 1)
                    got = poll(
                        [
                            (mb("midq"), at // 4 + wi * 2, 2),
                            (mb("midqs"), at // ACT_BLOCK + fx.min(tid, NK - 1), 1),
                        ]
                    )
                    if tid < NW2:
                        for j in range_constexpr(2):
                            lds_st(xs, wi * 2 + j, got[0][j].bitcast(fx.Float32))
                    if tid < NK:
                        lds_st(misc, 8 + tid, got[1][0].bitcast(fx.Float32))
                    gpu.barrier()
                    units = []
                    for c in range_constexpr(UPW):
                        kc = wave * UPW + c
                        # a wave past the K blocks reads nothing and adds zeros
                        live = kc < NK
                        kc = fx.min(kc, NK - 1)
                        wb = bo.create_buffer_resource_from_addr(
                            w_addr,
                            num_records_bytes=(
                                None
                                if NK >= WAVES * UPW
                                else live.select(fx.Int32(w_bytes), fx.Int32(0))
                            ),
                        )
                        sb = bo.create_buffer_resource_from_addr(
                            s_addr,
                            num_records_bytes=(
                                None
                                if NK >= WAVES * UPW
                                else live.select(fx.Int32(s_bytes), fx.Int32(0))
                            ),
                        )
                        units.append(unit_expert(wb, sb, t, kc, K, kc * 32, 8 + kc))
                    acc = mma_units([fx.Float32(0.0) for _ in range(4)], units)

                    def emit(rl, n, v):
                        lds_st(
                            outs, s * DN_T + rl, lds_ld(outs, s * DN_T + rl) + wk * v
                        )

                    reduce_rows(1, acc, emit, 1)

                # a row's routed slots in slot order, then the shared expert
                for it in range(fx.Int32(0), fx.Int32(S * MOE_SLOTS), fx.Int32(1)):
                    it = fx.Int32(it)
                    s = it // MOE_SLOTS
                    slot = (it % MOE_SLOTS + 1) % MOE_SLOTS
                    is_sh = slot == 0
                    le, local = slot_expert(s, slot, is_sh)
                    wk = _uniform_f32(lds_ld(dnw, s * MOE_SLOTS + slot))
                    at = mid_at(s, slot, is_sh)
                    if is_sh:
                        slot_term(
                            S_INTER, a.w_sh_dn, a.s_sh_dn, SDN_W, SDN_S, at, wk, s
                        )
                    if local & (slot != 0):
                        slot_term(
                            R_INTER,
                            a.w_dn + fx.Int64(le) * fx.Int64(RDN_W),
                            a.s_dn + fx.Int64(le) * fx.Int64(RDN_S),
                            RDN_W,
                            RDN_S,
                            at,
                            wk,
                            s,
                        )
                gpu.barrier()
                peer_reduce("ffn", t, store_x, DN_T)
                gpu.barrier()

        def run_moe_units():
            """``run_moe_rows``' MoE, expert-major: one of this rank's experts' weights
            are read once for every row that picks it, the shared expert's slice once
            for every row. A unit is an expert's picks (at most ``EP_CAP`` rows, in
            row order; the shared expert's: the rows in order), the B columns of its
            MFMA tiles: a column's sums are the row-major stage's sums of that
            (row, slot), in the same order, so every row comes out the same bytes.

            Every CTA builds the same route table from the routing it computed: each
            of the rank's experts' row mask, and from a scan in expert order the
            units and their picks.

            - up/gate: one task a (unit, 16 intermediate values): ``run_moe_rows``'
              task with the unit's rows' FP8 input as the B columns, the input
              block's scale applied a column. The tasks (the shared units', then the
              routed units' in expert order) are counted at run time and every CTA
              takes an equal share of them in order, so it stages a unit's rows once
              for its tiles of the unit.
            - mid quant: one task a (row, slot), as ``run_moe_rows``'.
            - down: one task a 16-row tile of the output, every unit: the unit's
              rows' FP8 mid as the B columns against the tile's rows of the expert's
              down weight, a column's sum (the (row, slot)'s term) kept in LDS; then
              every row adds, from zero, its routed slots' terms on this rank in slot
              order, each times its route weight, then the shared expert's; then the
              TP reduce of the tile."""
            R_INTER, S_INTER = expert_inter, SHARED_INTER
            R_TILES, SH_TILES = R_INTER // UG_TILE, S_INTER // UG_TILE
            MID_ROW = mid_row(R_INTER, S_INTER)
            RUG_W, RUG_S = expert_bytes(2 * R_INTER, HIDDEN)
            RDN_W, RDN_S = expert_bytes(HIDDEN, R_INTER)
            SDN_W, SDN_S = expert_bytes(HIDDEN, S_INTER)
            CAP = EP_CAP
            # the shared expert's units: the rows in order, CAP a unit
            SH_UNITS = (S + CAP - 1) // CAP
            SH_TASKS = SH_UNITS * SH_TILES
            # as in ``run_moe_rows``: 0 where every rank holds a slice of each expert
            first = _uniform(rank * N_LOCAL % N_EXPERTS)
            rti = fx.recast_iter(fx.Int32, xs)

            def row_mask(i):
                return lds_ld(rti, RT_MASK + i)

            # ---- the route table. Each of the rank's experts' row mask: cleared
            # before the routing barrier, OR-ed by its picks after it
            if tid < N_LOCAL:
                lds_st(rti, RT_MASK + tid, fx.Int32(0))
            dn_route(load_bias())
            gpu.barrier()
            pk = fx.min(tid, S * MOE_SLOTS - 1)
            pe = lds_ld(keys, pk) - first
            mine = (
                (tid < S * MOE_SLOTS)
                & (pk % MOE_SLOTS != 0)
                & (pe >= 0)
                & (pe < N_LOCAL)
            )
            pe = fx.min(fx.max(pe, fx.Int32(0)), fx.Int32(N_LOCAL - 1))
            if mine:
                fx.llvm.atomic_or(
                    rti + (RT_MASK + pe),
                    fx.Int32(1) << (pk // MOE_SLOTS),
                    syncscope="workgroup",
                )
            gpu.barrier()
            # an exclusive scan of (picks | units << 16) in expert order -> each
            # expert's first pick and its units
            cnt = popcount(row_mask(fx.min(tid, N_LOCAL - 1)))
            v = (tid < N_LOCAL).select(
                cnt | (((cnt + CAP - 1) // CAP) << 16), fx.Int32(0)
            )
            inc = v
            for d in range_constexpr(6):
                o = bpermute_i32(fx.max(lane - (1 << d), fx.Int32(0)) * 4, inc)
                inc = inc + (lane >= (1 << d)).select(o, fx.Int32(0))
            if lane == 63:
                lds_st(rti, RT_WSUM + wave, inc)
            gpu.barrier()
            exc = inc - v
            for w in range_constexpr(WAVES - 1):
                exc = exc + (wave > w).select(lds_ld(rti, RT_WSUM + w), fx.Int32(0))
            if tid < N_LOCAL:
                poff = exc & 0xFFFF
                uoff = exc >> 16
                lds_st(rti, RT_POFF + tid, poff)
                for j in range_constexpr((S + CAP - 1) // CAP):
                    if cnt > j * CAP:
                        n = fx.min(cnt - j * CAP, CAP)
                        lds_st(
                            rti,
                            RT_UNIT + uoff + j,
                            tid | ((n - 1) << 9) | ((poff + j * CAP) << 13),
                        )
            if tid == N_LOCAL - 1:
                lds_st(rti, RT_N, (exc + v) >> 16)
            gpu.barrier()
            # pick (row s, slot) at its expert's first pick + the expert's rows below s
            if mine:
                below = popcount(
                    row_mask(pe) & ((fx.Int32(1) << (pk // MOE_SLOTS)) - 1)
                )
                lds_st(rti, RT_PICK + lds_ld(rti, RT_POFF + pe) + below, pk)
            gpu.barrier()
            n_units = _uniform(lds_ld(rti, RT_N))

            if start("ug") == 0:
                # the routing, for the checks; and each row's slots on this rank
                # (their count, then the slots): wave w a row, lane l slot l + 1
                if tid < S * MOE_SLOTS:
                    put(mb("sel"), tid, lds_ld(keys, tid))
                    put(mb("prob"), tid, lds_ld(dnw, tid))
                for batch in range_constexpr(sample_wave_batches(S)):
                    s = wave + batch * WAVES
                    if s < S:
                        slot = fx.min(lane, TOP_K - 1) + 1
                        e = lds_ld(keys, s * MOE_SLOTS + slot)
                        held = (lane < TOP_K) & (e >= first) & (e < first + N_LOCAL)
                        bal = ballot(held)
                        if held:
                            put(
                                mb("local"),
                                s * MOE_SLOTS + 1 + lanes_below(bal, lane),
                                slot,
                            )
                        if lane == 0:
                            put(mb("local"), s * MOE_SLOTS, popcount(bal))
            mark("route")

            # ---- up/gate: this CTA's share of the step's tasks, in order
            UG_CPW = HIDDEN // ACT_BLOCK // (WAVES // 2)
            n_ug = SH_TASKS + n_units * R_TILES
            ug_lo, ug_hi = ep_ug_split(start("ug"), n_ug, G)
            # the columns staged together: the first alone (a unit of one row polls
            # what ``run_moe_rows`` polls), then as many as one poll holds
            UG_CHUNKS = ep_xq_chunks(CAP)

            def stage_cols(j0, j1, row_of):
                """Rows ``row_of(j)``, j = j0 .. j1 - 1: their FP8 input into LDS
                words j * QXW .., its block scales into misc words 8 + j *
                XQ_BLOCKS .. (``stage_xq`` at a column)."""
                x_staged()
                nxw = QXW // THREADS
                cols = list(range(j0, j1))
                rows_ = [row_of(j) for j in cols]
                got = poll(
                    [
                        (mb("xq"), sx * QXW + tid + i * THREADS, 1)
                        for sx in rows_
                        for i in range(nxw)
                    ]
                    + [
                        (mb("xqs"), sx * XQ_BLOCKS + fx.min(tid, XQ_BLOCKS - 1), 1)
                        for sx in rows_
                    ]
                )
                for jj in range_constexpr(len(cols)):
                    j = cols[jj]
                    for i in range_constexpr(nxw):
                        lds_st(
                            xs,
                            j * QXW + tid + i * THREADS,
                            got[jj * nxw + i][0].bitcast(fx.Float32),
                        )
                    if tid < XQ_BLOCKS:
                        lds_st(
                            misc,
                            8 + j * XQ_BLOCKS + tid,
                            got[len(cols) * nxw + jj][0].bitcast(fx.Float32),
                        )

            for ti in range(ug_lo, ug_hi, 1):
                ti = fx.Int32(ti)
                is_sh = ti < SH_TASKS
                rq = fx.max(ti - SH_TASKS, fx.Int32(0))
                u = is_sh.select(ti // SH_TILES, rq // R_TILES)
                tile = is_sh.select(ti % SH_TILES, rq % R_TILES)
                # the unit: a routed one's (index among the rank's experts, rows,
                # first pick); a shared one's rows u * CAP ..
                uw = _uniform(lds_ld(rti, RT_UNIT + is_sh.select(fx.Int32(0), u)))
                le = uw & 511
                n = is_sh.select(
                    fx.min(fx.Int32(CAP), S - u * CAP), ((uw >> 9) & 15) + 1
                )
                fp = is_sh.select(fx.Int32(0), uw >> 13)

                def row_slot(j, n=n, fp=fp, is_sh=is_sh, u=u):
                    """(row, slot) of the unit's column j (past its rows: its last)."""
                    jc = fx.min(j, n - 1)
                    pick = lds_ld(rti, RT_PICK + fp + jc)
                    return (
                        is_sh.select(u * CAP + jc, pick // MOE_SLOTS),
                        is_sh.select(fx.Int32(0), pick % MOE_SLOTS),
                    )

                a = ka("w_ug", "s_ug", "w_sh_ug", "s_sh_ug")
                rw = _rsrc(
                    is_sh.select(a.w_sh_ug, a.w_ug + fx.Int64(le) * fx.Int64(RUG_W))
                )
                rs = _rsrc(
                    is_sh.select(a.s_sh_ug, a.s_ug + fx.Int64(le) * fx.Int64(RUG_S))
                )
                # gate rows, then the same up rows a half of the row groups on
                half = is_sh.select(fx.Int32(SH_TILES), fx.Int32(R_TILES))
                rg = (wave // (WAVES // 2)) * half + tile
                col = fx.min(lane % 16, n - 1)

                def u_g(c):
                    kc = (wave % (WAVES // 2)) * UG_CPW + c
                    return unit_expert(
                        rw,
                        rs,
                        rg,
                        kc,
                        HIDDEN,
                        col * QXW + kc * 32,
                        8 + col * XQ_BLOCKS + kc,
                    )

                pre = [u_g(c) for c in range(UG_CPW // 2)]
                if (ti == ug_lo) | (tile == 0):
                    # this CTA's first task of the unit: its rows' FP8 input
                    for j0, j1 in UG_CHUNKS:
                        if const_expr(j0 == 0):
                            stage_cols(j0, j1, lambda j: _uniform(row_slot(j)[0]))
                        else:
                            if n > j0:
                                stage_cols(j0, j1, lambda j: _uniform(row_slot(j)[0]))
                gpu.barrier()
                acc = run_units(u_g, UG_CPW, UG_CPW // 2, pre)
                reduce_rows(2, acc, emit_out(2 * UG_TILE), CAP)
                gpu.barrier()
                if tid < n * (UG_TILE // 2):
                    j = tid // (UG_TILE // 2)
                    r = (tid % (UG_TILE // 2)) * 2
                    o = j * 2 * UG_TILE
                    mids = ug_mid(
                        [
                            [lds_ld(outs, o + r + jj) for jj in range(2)],
                            [lds_ld(outs, o + UG_TILE + r + jj) for jj in range(2)],
                        ],
                        is_sh,
                    )
                    s, slot = row_slot(j)
                    # as ``run_moe_rows``: the shared expert's in f32 (``mid_sh``), a
                    # routed slot's rounded to bf16 (``mid``)
                    if is_sh:
                        put_f2(*mid_sh_pair(s * S_INTER + tile * UG_TILE + r), mids)
                    if ti >= SH_TASKS:
                        at = s * MID_ROW + (slot - 1) * R_INTER
                        put_bf(mb("mid"), at + tile * UG_TILE + r, mids)
            mark("ug")

            # ---- mid quant
            for t in range(start("midq"), S * MOE_SLOTS, G):
                t = fx.Int32(t)
                s = t // MOE_SLOTS
                slot = t % MOE_SLOTS
                is_sh = slot == 0
                e = _uniform(lds_ld(keys, s * MOE_SLOTS + slot))
                at = s * MID_ROW + is_sh.select(
                    fx.Int32(TOP_K * R_INTER), (slot - 1) * R_INTER
                )
                if is_sh:
                    # the shared expert's slice (every rank has one): 4 f32 values
                    e0 = s * S_INTER + fx.min(tid, S_INTER // 4 - 1) * 4
                    got = poll([(*mid_sh_pair(e0), 2), (*mid_sh_pair(e0 + 2), 2)])
                    qv, scale = shared_fp8(
                        [
                            got[i][j].bitcast(fx.Float32)
                            for i in range(2)
                            for j in range(2)
                        ]
                    )
                    if tid < S_INTER // 4:
                        put(mb("midq"), at // 4 + tid, fp8_pack4(*qv))
                        if tid % MQ_TPB == 0:
                            put(mb("midqs"), at // ACT_BLOCK + tid // MQ_TPB, scale)
                if slot > 0:
                    if (e >= first) & (e < first + N_LOCAL):
                        e0 = fx.min(tid, R_INTER // 4 - 1) * 4
                        qv, scale = mid_fp8(poll([(mb("mid"), (at + e0) // 2, 2)])[0])
                        if tid < R_INTER // 4:
                            put(mb("midq"), at // 4 + tid, fp8_pack4(*qv))
                            if tid % MQ_TPB == 0:
                                put(
                                    mb("midqs"),
                                    at // ACT_BLOCK + tid // MQ_TPB,
                                    scale,
                                )
            mark("midq")

            # ---- down
            DN_T = HIDDEN // BLOCKS
            assert DN_TILE == DN_T == 16
            # the tile's term of (row, slot) p: LDS words TERM + p * DN_T .., past
            # the staged mid
            TERM = CAP * (max(R_INTER, S_INTER) // 4)
            assert TERM + S * MOE_SLOTS * DN_T <= X_WORDS

            def store_x(s, row, v0, v1):
                bo.buffer_store(
                    fx.Vector.from_elements([v0, v1], fx.Float32).to(fx.BFloat16),
                    _rsrc(x_out),
                    s * HIDDEN + row,
                )

            for t in range(start("down"), HIDDEN // DN_T, G):
                t = fx.Int32(t)
                gpu.barrier()
                a = ka("w_dn", "s_dn", "w_sh_dn", "s_sh_dn")

                def unit_terms(K, w_addr, s_addr, w_bytes, s_bytes, n, pick_of, mid_of):
                    """The terms of a unit's rows: column j's FP8 mid (its (row,
                    slot) ``pick_of(j)``, first value ``mid_of(pick)``, K wide) @
                    (the tile's 16 rows of the expert's down weight) -> LDS."""
                    NK = K // ACT_BLOCK
                    UPW = max(1, NK // WAVES)
                    MW = K // 4
                    NW2 = K // 8  # two-word loads a column
                    static = isinstance(n, int)

                    def stage_mids(j0, j1, q):
                        """Columns j0 .. j1 - 1, ``q`` two-word loads a thread."""
                        x_staged()
                        nc = j1 - j0
                        assert nc * NW2 <= q * THREADS and nc * NK <= THREADS
                        specs = []
                        for i in range_constexpr(q):
                            f = fx.min(tid + i * THREADS, nc * NW2 - 1)
                            at = mid_of(pick_of(j0 + f // NW2))
                            specs.append((mb("midq"), at // 4 + (f % NW2) * 2, 2))
                        fs = fx.min(tid, nc * NK - 1)
                        at = mid_of(pick_of(j0 + fs // NK))
                        specs.append((mb("midqs"), at // ACT_BLOCK + fs % NK, 1))
                        got = poll(specs)
                        for i in range_constexpr(q):
                            f = tid + i * THREADS
                            if f < nc * NW2:
                                w0 = (j0 + f // NW2) * MW + (f % NW2) * 2
                                for jj in range_constexpr(2):
                                    lds_st(xs, w0 + jj, got[i][jj].bitcast(fx.Float32))
                        if tid < nc * NK:
                            lds_st(
                                misc,
                                8 + (j0 + tid // NK) * NK + tid % NK,
                                got[q][0].bitcast(fx.Float32),
                            )

                    # the columns staged together: as many as one two-word load a
                    # thread holds (a routed unit of one or two rows polls what
                    # ``run_moe_rows`` polls a slot), then two loads a thread
                    for j0, j1, q in ep_mid_chunks(CAP, K):
                        if const_expr(j0 == 0):
                            stage_mids(j0, j1, q)
                        elif const_expr(static):
                            if const_expr(n > j0):
                                stage_mids(j0, j1, q)
                        else:
                            if n > j0:
                                stage_mids(j0, j1, q)
                    gpu.barrier()
                    col = fx.min(lane % 16, n - 1)
                    units = []
                    for c in range_constexpr(UPW):
                        kc = wave * UPW + c
                        # a wave past the K blocks reads nothing and adds zeros
                        live = kc < NK
                        kc = fx.min(kc, NK - 1)
                        wb = bo.create_buffer_resource_from_addr(
                            w_addr,
                            num_records_bytes=(
                                None
                                if NK >= WAVES * UPW
                                else live.select(fx.Int32(w_bytes), fx.Int32(0))
                            ),
                        )
                        sb = bo.create_buffer_resource_from_addr(
                            s_addr,
                            num_records_bytes=(
                                None
                                if NK >= WAVES * UPW
                                else live.select(fx.Int32(s_bytes), fx.Int32(0))
                            ),
                        )
                        units.append(
                            unit_expert(
                                wb, sb, t, kc, K, col * MW + kc * 32, 8 + col * NK + kc
                            )
                        )
                    acc = mma_units([fx.Float32(0.0) for _ in range(4)], units)

                    def emit(rl, j, v):
                        if j < n:
                            lds_st(xs, TERM + pick_of(j) * DN_T + rl, v)

                    reduce_rows(1, acc, emit, CAP)

                # the routed units, in expert order
                for u in range(fx.Int32(0), n_units, fx.Int32(1)):
                    u = fx.Int32(u)
                    uw = _uniform(lds_ld(rti, RT_UNIT + u))
                    le = uw & 511
                    n = ((uw >> 9) & 15) + 1
                    fp = uw >> 13
                    unit_terms(
                        R_INTER,
                        a.w_dn + fx.Int64(le) * fx.Int64(RDN_W),
                        a.s_dn + fx.Int64(le) * fx.Int64(RDN_S),
                        RDN_W,
                        RDN_S,
                        n,
                        lambda j, n=n, fp=fp: lds_ld(
                            rti, RT_PICK + fp + fx.min(j, n - 1)
                        ),
                        lambda pick: (
                            (pick // MOE_SLOTS) * MID_ROW
                            + (pick % MOE_SLOTS - 1) * R_INTER
                        ),
                    )
                # the shared expert's slice: the rows in order
                for su in range_constexpr(SH_UNITS):
                    rows_su = min(CAP, S - su * CAP)
                    unit_terms(
                        S_INTER,
                        a.w_sh_dn,
                        a.s_sh_dn,
                        SDN_W,
                        SDN_S,
                        rows_su,
                        lambda j, su=su, rows_su=rows_su: (
                            (su * CAP + fx.min(j, rows_su - 1)) * MOE_SLOTS
                        ),
                        lambda pick: (pick // MOE_SLOTS) * MID_ROW + TOP_K * R_INTER,
                    )
                gpu.barrier()
                # a row: from zero, its routed slots on this rank in slot order,
                # then the shared expert's slice
                if tid < S * DN_T:
                    s = tid // DN_T
                    rl = tid % DN_T
                    y = fx.Float32(0.0)
                    for k in range_constexpr(1, MOE_SLOTS + 1):
                        pick = s * MOE_SLOTS + k % MOE_SLOTS
                        term = lds_ld(dnw, pick) * lds_ld(xs, TERM + pick * DN_T + rl)
                        if const_expr(k == MOE_SLOTS):
                            y = y + term
                        else:
                            e = lds_ld(keys, pick)
                            y = ((e >= first) & (e < first + N_LOCAL)).select(
                                y + term, y
                            )
                    lds_st(outs, tid, y)
                gpu.barrier()
                peer_reduce("ffn", t, store_x, DN_T)
                gpu.barrier()

        # the MoE runs under expert parallel only: the builder refuses experts sliced
        # by TP. Row-major, or expert-major (``grouped``): the same bytes
        if const_expr(GROUPED):
            run_moe_units()
        else:
            run_moe_rows()
        mark("end")

    @flyc.jit
    def launch(
        attn_part: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        g_norm: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        x_out: Int64,
        w_r: Int64,
        bias: Int64,
        w_ug: Int64,
        s_ug: Int64,
        w_dn: Int64,
        s_dn: Int64,
        w_sh_ug: Int64,
        s_sh_ug: Int64,
        w_sh_dn: Int64,
        s_sh_dn: Int64,
        hc_a_fn: Int64,
        hc_a_scale: Int64,
        hc_a_base: Int64,
        g_in: Int64,
        w_in: Int64,
        w_fb: Int64,
        w_gb: Int64,
        conv_w: Int64,
        a_log: Int64,
        dt_bias: Int64,
        w_on: Int64,
        w_o: Int64,
        conv_state: Int64,
        rec_state: Int64,
        state_idx: Int64,
        conv_stride: Int64,
        rec_stride: Int64,
        inter_rec: Int64,
        inter_conv: Int64,
        inter_rec_stride: Int64,
        inter_conv_stride: Int64,
        dsa_tab: Int64,
        dsa_rows: Int64,
        page_table: Int64,
        pt_stride: Int32,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        step: Int64,
        rank: Int32,
        layer: Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        flash_ffn_kernel(
            attn_part,
            res_in,
            post_in,
            comb_in,
            hc_fn,
            hc_scale,
            hc_base,
            g_norm,
            res_out,
            post_out,
            comb_out,
            x_out,
            w_r,
            bias,
            w_ug,
            s_ug,
            w_dn,
            s_dn,
            w_sh_ug,
            s_sh_ug,
            w_sh_dn,
            s_sh_dn,
            hc_a_fn,
            hc_a_scale,
            hc_a_base,
            g_in,
            w_in,
            w_fb,
            w_gb,
            conv_w,
            a_log,
            dt_bias,
            w_on,
            w_o,
            conv_state,
            rec_state,
            state_idx,
            conv_stride,
            rec_stride,
            inter_rec,
            inter_conv,
            inter_rec_stride,
            inter_conv_stride,
            dsa_tab,
            dsa_rows,
            page_table,
            pt_stride,
            scratch,
            sym,
            peers,
            step,
            rank,
            layer,
        ).launch(grid=(G,), block=(THREADS,), stream=stream)

    import inspect

    assert [n for n in inspect.signature(launch.func).parameters if n != "stream"] == [
        n for n, _ in ARGS
    ]
    return launch, SC, SY
