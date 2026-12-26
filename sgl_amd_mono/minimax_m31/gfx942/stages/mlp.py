# SPDX-License-Identifier: Apache-2.0
"""The block-FP8 MLP of one TP rank on gfx942: MiniMax-M3.1-Flash's shared expert
(gate_up ``[1536, 6144]``, down ``[6144, 768]``) and the dense layers' MLP (gate_up
``[6144, 6144]``, down ``[6144, 3072]``): ``down(swiglu(gate_up(x)))``, each step with
SGLang's bits on gfx942.

gate_up and down are ``fp8``'s linear (AITER's 1x128 quant + CK's block-scale GEMM).
SwiGLU-OAI is SGLang's ``swiglu_no_interleaved_with_alpha_and_limit``, which inductor
compiles to one Triton kernel that keeps every intermediate in f32::

    mid = bf16(min(gate, 7) * sigmoid(min(gate, 7) * f32(1.702)) * (clamp(up, -7, 7) + 1))

Its sigmoid is Triton's, not an IEEE operation, so the gate factor is read from a
table of all 65,536 bf16 gates (``swiglu_table``, made by SGLang's own function);
the up factor and the product are f32 operations. A NaN result is the bits 0x7fff.

A gate_up task is gate tile ``j`` and up tile ``j + inter / 16`` of the gate_up weight
on one workgroup, in one of two ways. ``gate_up_cols_q`` (``stage_up_q``) takes rows
quantized once in the GPU's scratch (``linear.stage_quant``, or the norm that wrote
them): the two tiles' MFMAs side by side, the K blocks in two rounds, the first four
waves folding the gate tile and the last four the up tile, then SwiGLU in the gate
threads. ``gate_up_cols`` (``stage_up``) quantizes its rows itself, a tile after the
other: slower, for a caller without the quantized rows. The down linear is
``fp8.linear_cols`` on the mid rows.

In a layer launch the MLP is the stages ``stage_up_q`` (or ``stage_up``) and
``stage_down``: the up tasks leave the mid rows in the GPU's scratch and a flag each,
and a down task waits for all of them.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int64, T

from sgl_amd_mono.common import arch
from sgl_amd_mono.common.arch import BLOCKS
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    fresh,
    mfma_fp8_k128,
    rsrc,
    xshfl,
)
from sgl_amd_mono.common.plan import (
    THREADS,
    WAVES,
    kernel_sources,
    key_tuple,
)
from sgl_amd_mono.common.sync import Space

from ..fp8 import (
    BLOCK,
    TILE,
    X_AHEAD,
    Fp8Shape,
    GemmPlan,
    bf16_bits,
    fold,
    gemm_rounds,
    gemm_weights,
    global_rows,
    held,
    linear_cols,
    linear_weights,
    quant_block,
    weight_bytes,
    x_loads,
)
from ..sync import cta_sync, flag_after_stores, store_dev
from .linear import (
    stage_tid,
    wait_rows,
)

SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

ALPHA = 1.702  # config.swiglu_alpha
LIMIT = 7.0  # config.swiglu_limit
NAN_BITS = 0x7FFF  # what SGLang's kernel stores for a NaN
TABLE_WORDS = 1 << 16

SGLANG_READS = {
    "srt/layers/moe/moe_runner/triton_utils/fused_moe.py": (
        "swiglu_no_interleaved_with_alpha_and_limit",
    ),
}


def swiglu_table(device):
    """f32 ``[65536]`` on ``device``: entry ``g`` is the gate factor ``min(g, 7) *
    sigmoid(min(g, 7) * 1.702)`` of the bf16 with bits ``g``, as SGLang's SwiGLU-OAI
    computes it (its compiled function on f32 rows whose up is 0, so the up factor
    is 1). Host code: call it once at build, outside any capture."""
    import torch
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        swiglu_no_interleaved_with_alpha_and_limit,
    )

    bits = torch.arange(TABLE_WORDS, dtype=torch.int32, device=device)
    gate = bits.to(torch.int16).view(torch.bfloat16).float()
    x = torch.cat([gate, torch.zeros_like(gate)]).view(1, 2 * TABLE_WORDS)
    out = swiglu_no_interleaved_with_alpha_and_limit(x, ALPHA, LIMIT)
    assert out.dtype == torch.float32 and out.shape == (1, TABLE_WORDS)
    return out.view(TABLE_WORDS).contiguous()


def swiglu_bits(g, u, r_sig):
    """SwiGLU-OAI of one (gate, up) pair, each the bits of a bf16 in the low half of an
    Int32, as bf16 bits. ``r_sig``: the buffer resource of ``swiglu_table``."""
    g, u = fx.Int32(g), fx.Int32(u)
    a = fx.Float32(bo.buffer_load(r_sig, g, vec_width=1, dtype=T.f32))
    uf = (u << 16).bitcast(fx.Float32)
    b = fx.min(fx.max(uf, fx.Float32(-LIMIT)), fx.Float32(LIMIT)) + fx.Float32(1.0)
    y = bf16_bits(a * b, NAN_BITS)
    # the clamps drop a NaN up; SGLang's propagate it
    u_nan = (u & 0x7FFF) > 0x7F80
    return fx.Int32(u_nan.select(fx.Int32(NAN_BITS), y))


@flyc.jit
def gate_up_cols(tid, sh, rows, xrow, w, ws, j, lds, sig, emit):
    """Mid columns ``16 j .. 16 j + 16`` of token rows ``0 .. rows - 1``: SwiGLU of gate
    tile ``j`` and up tile ``j + sh.n / 32`` of the gate_up linear ``sh`` (``sh.nt`` 1),
    on one workgroup (every thread calls it).

    ``xrow``, ``w``, ``ws``, ``lds``: as ``fp8.linear_cols``. ``sig``: the address of
    ``swiglu_table``. ``emit(row, col, word)``: called under the mask of the threads
    that hold a result, ``word`` = bf16 of mid columns ``col`` (even) and ``col + 1``
    of token row ``row``."""
    lane, wave = tid % 64, tid // 64
    row, kc = lane % TILE, lane // TILE
    per = sh.per_wave
    kb0 = wave * per
    r_w, r_ws, r_sig = rsrc(w), rsrc(ws), rsrc(sig)
    m, n = (tid // TILE) % TILE, tid % TILE
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    for tm in range_constexpr((rows + TILE - 1) // TILE):
        cnt = min(TILE, rows - tm * TILE)
        xr = fx.min(tm * TILE + row, rows - 1)
        # the wave's K blocks of the batch's rows, quantized once for both tiles
        qs, scales = [], []
        xw = [x_loads(xrow, xr, kb0 + i, kc) for i in range(min(X_AHEAD, per))]
        for i in range_constexpr(per):
            if const_expr(i + X_AHEAD < per):
                xw.append(x_loads(xrow, xr, kb0 + i + X_AHEAD, kc))
                rocdl.sched_barrier(0)
            q, scale = quant_block(xw[i])
            # opaque moves: the FP8 is used after every block's quant, and left to
            # itself LLVM sinks each block's multiplies and packs down to that use,
            # keeping the raw x of all the wave's blocks in registers until then
            qs.append([fresh(d) for d in q])
            scales.append(fresh(scale.bitcast(fx.Int32)).bitcast(fx.Float32))
        hs = []
        for half in range_constexpr(2):
            nb = j + half * (sh.n // (2 * TILE))
            # the tile's weight loads stay below the quant: issued ahead of it, the
            # six blocks' weights and the quant's temporaries do not fit the registers
            rocdl.sched_barrier(0)
            wv = [
                [
                    fx.Vector(
                        bo.buffer_load(
                            r_w,
                            nb * (4 * sh.k) + ((kb0 + i) * 2 + s) * 256 + lane * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_NT,
                        )
                    )
                    for s in range(2)
                ]
                for i in range(per)
            ]
            wsv = [
                fx.Float32(
                    bo.buffer_load(
                        r_ws, (nb >> 3) * sh.blocks + kb0 + i, vec_width=1, dtype=T.f32
                    )
                )
                for i in range(per)
            ]
            for i in range_constexpr(per):
                kb = kb0 + i
                b = [wv[i][s][d] for s in range(2) for d in range(4)]
                p = mfma_fp8_k128(qs[i], b, zero)
                for r in range_constexpr(4):
                    fx.ptr_store(p[r], lds + (kb * 256 + r * 64 + lane))
                if lane < TILE:
                    fx.ptr_store(
                        scales[i] * wsv[i], lds + (sh.p_words + kb * TILE + row)
                    )
            gpu.barrier()
            # an opaque move, as for the FP8: the fold must end here, not at SwiGLU
            hs.append(fresh(fold(tid, sh, lds)[3]))
            gpu.barrier()
        mid = swiglu_bits(hs[0], hs[1], r_sig)
        word = mid | (xshfl(mid, 1) << 16)
        if (tid < 256) & (m < cnt) & (n % 2 == 0):
            emit(tm * TILE + m, j * TILE + n, word)


@flyc.jit
def gate_up_cols_q(tid, g, inter, rows, xq, xs, w, ws, j, lds, sig, emit, pre=None):
    """``gate_up_cols`` from rows quantized once (``fp8.quant_row``: ``xq``, ``xs``):
    the gate tile ``j`` and its up tile in one pass (``g``: 2 tiles a task). The
    threads of the first four waves fold the gate tile, those of the last four the up
    tile; an up thread hands its bf16 through LDS to the gate thread of the same
    element, which applies SwiGLU. The same mid bits. ``pre``: as ``fp8.gemm_rounds``,
    for the two tiles. ``lds`` is free again after the workgroup's next barrier."""
    tiles = [j, j + inter // TILE]
    acc = gemm_rounds(tid, g, rows, xq, xs, w, ws, tiles, lds, pre)
    r_sig = rsrc(sig)
    m, n = (tid // TILE) % TILE, tid % TILE
    ntm = len(acc)
    hs = [bf16_bits(acc[tm]) for tm in range(ntm)]
    if tid >= 256:
        for tm in range_constexpr(ntm):
            fx.ptr_store(hs[tm].bitcast(fx.Float32), lds + (tm * 256 + tid - 256))
    gpu.barrier()
    if tid < 256:
        for tm in range_constexpr(ntm):
            cnt = min(TILE, rows - tm * TILE)
            up = fx.ptr_load(lds + (tm * 256 + tid)).bitcast(fx.Int32)
            mid = swiglu_bits(hs[tm], up, r_sig)
            word = mid | (xshfl(mid, 1) << 16)
            if (m < cnt) & (n % 2 == 0):
                emit(tm * TILE + m, j * TILE + n, word)


# ---------------------------------------------------------------- stages of a layer launch
class MlpShape(msgspec.Struct, frozen=True):
    """One block-FP8 MLP of a TP rank: gate_up ``[2 inter, hidden]``, down ``[hidden,
    inter]``."""

    hidden: int
    inter: int

    @property
    def up(self) -> Fp8Shape:
        return gate_up_shape(self.inter, self.hidden)

    @property
    def down(self) -> Fp8Shape:
        return Fp8Shape(n=self.hidden, k=self.inter, nt=2)

    @property
    def up_tasks(self) -> int:
        """Tasks of ``stage_up``: 16 mid columns each."""
        return self.inter // TILE

    @property
    def up_q(self) -> GemmPlan:
        """gate_up from rows quantized once: a gate tile and its up tile a task, the
        K blocks in two rounds (their product tiles do not fit LDS at once)."""
        return GemmPlan(k=self.hidden, nt=2, rounds=2)

    @property
    def lds_words(self) -> int:
        """f32 words of LDS the stages need (each alone)."""
        return max(self.up.lds_words, self.up_q.lds_words, self.down.lds_words)


SHARED = MlpShape(hidden=6144, inter=768)  # a TP4 rank's shared expert
DENSE = MlpShape(hidden=6144, inter=3072)  # a TP4 rank's dense MLP (layers 0-2, draft)


def gate_up_shape(inter: int, k: int) -> Fp8Shape:
    sh = Fp8Shape(n=2 * inter, k=k, nt=1)
    # every wave has K blocks, and a 16-row tile is whole gate or whole up
    assert sh.waves == WAVES and inter % TILE == 0, (inter, k)
    return sh


def _mid_store(mid, inter):
    """``emit`` of ``gate_up_cols`` that writes the mid rows, bf16 ``[S, inter]`` in
    this GPU's scratch, for the other workgroups of the launch."""

    def emit(row, col, word):
        store_dev(mid.value, row * (inter // 2) + col // 2, [word])

    return emit


@flyc.jit
def stage_up(c, task, mlp, xrow, xf, w, ws, sig, mid, midf):
    """Mid columns ``16 task ..`` of every row (``gate_up_cols``) -> MID, then
    MIDF[task].

    ``xrow``: the MLP's input rows (``fp8.global_rows``; ``cm=CM_DEV`` for rows this
    launch wrote). ``xf``: the mailbox region whose pair ``row`` announces input row
    ``row``, or None for rows that were there before the launch. ``w``, ``ws``,
    ``sig``: addresses of the gate_up weight, its block scales and ``swiglu_table``.
    ``mid``: bf16 ``[S, inter]`` in the scratch; ``midf``: ``mlp.up_tasks`` pairs."""
    s, tid = c["S"], c["tid"]
    if const_expr(xf is not None):
        if tid < s:
            c["mb"].poll([(xf, tid, 1)])
            c["mb"].acquire(Space.SCRATCH)
        cta_sync()
    emit = _mid_store(mid, mlp.inter)
    gate_up_cols(tid, mlp.up, s, xrow, w, ws, task, c["pool"], sig, emit)
    flag_after_stores(c, midf, task, tid == 0)


@flyc.jit
def stage_up_q(c, task, mlp, xq, xs, xqf, w, ws, sig, mid, midf):
    """``stage_up`` from rows quantized once (``linear.stage_quant``: XQ, XS, the rows'
    flags XQF): the same bytes to MID, then MIDF[task]."""
    tid = stage_tid(c)
    # the weights do not wait for the rows
    tiles = [task, task + mlp.inter // TILE]
    plan = mlp.up_q
    pre = [gemm_weights(tid, plan, w, ws, tiles, r) for r in range(plan.rounds)]
    wait_rows(c, xqf)
    emit = _mid_store(mid, mlp.inter)
    gate_up_cols_q(
        tid,
        mlp.up_q,
        mlp.inter,
        c["S"],
        xq.value,
        xs.value,
        w,
        ws,
        task,
        c["pool"],
        sig,
        emit,
        pre,
    )
    flag_after_stores(c, midf, task, c["tid"] == 0)


@flyc.jit
def stage_down(c, task, mlp, w, ws, mid, midf, emit):
    """Output columns ``32 task ..`` of every row: the down linear of MID once every
    up task has announced its columns. ``w``, ``ws``: addresses of the down weight
    and its block scales; ``emit``: as ``fp8.linear_cols``."""
    tid = stage_tid(c)
    assert mlp.up_tasks <= THREADS
    # the weights do not wait for the mid rows
    pre = linear_weights(tid, mlp.down, w, ws, task * mlp.down.nt)
    if tid < mlp.up_tasks:
        c["mb"].poll([(midf, tid, 1)])
        c["mb"].acquire(Space.SCRATCH)
    cta_sync()
    xrow = global_rows(mid.value, mlp.inter, CM_DEV)
    linear_cols(
        tid, mlp.down, c["S"], xrow, w, ws, task * mlp.down.nt, c["pool"], emit, pre
    )


# ---------------------------------------------------------------- launches of their own
class GateUpBuild(msgspec.Struct, frozen=True):
    """gate_up and SwiGLU as a launch of their own: bf16 ``[rows, k]`` -> the bf16 mid
    ``[rows, inter]``; the weight is ``[2 inter, k]``, gate rows first."""

    inter: int
    k: int
    rows: int
    blocks: int = BLOCKS


def gate_up_name(key: GateUpBuild) -> str:
    return (
        f"minimax_m31_gfx942_gate_up_swiglu_i{key.inter}_k{key.k}_s{key.rows}"
        f"_g{key.blocks}"
    )


GATE_UP_ARGS = ("x", "w", "ws", "sig", "mid")


def gate_up_bytes(key: GateUpBuild) -> dict[str, int]:
    """The bytes ``build_gate_up``'s launch reads or writes of each of its tensors."""
    w, ws = weight_bytes(2 * key.inter, key.k)
    return {
        "x": key.rows * key.k * 2,
        "w": w,
        "ws": ws,
        "sig": TABLE_WORDS * 4,
        "mid": key.rows * key.inter * 2,
    }


def gate_up_args(key: GateUpBuild, t) -> tuple:
    """``build_gate_up``'s launch arguments but the stream, from the host's tensors
    (by the names of ``GATE_UP_ARGS``), each held to ``gate_up_bytes``."""
    held(gate_up_name(key), gate_up_bytes(key), t)
    return tuple(t[n].data_ptr() for n in GATE_UP_ARGS)


def _store_mid(out, inter):
    r_out = rsrc(out)

    def emit(row, col, word):
        bo.buffer_store(word, r_out, row * (inter // 2) + col // 2)

    return emit


@flyc.jit
def _run_gate_up(tid, bid, sh, key, x, w, ws, sig, mid, lds):
    xrow = global_rows(x, key.k)
    emit = _store_mid(mid, key.inter)
    for task in range(bid, key.inter // TILE, key.blocks):
        gate_up_cols(tid, sh, key.rows, xrow, w, ws, task, lds, sig, emit)


def build_gate_up(key: GateUpBuild):
    """``launch(x, w, ws, sig, mid, stream)``: addresses of the bf16 ``[rows, k]``
    input, the preshuffled e4m3fnuz ``[2 inter, k]`` gate_up weight, its f32 block
    scales, ``swiglu_table`` and the bf16 ``[rows, inter]`` output. Task ``t`` (16 mid
    columns) runs on workgroup ``t % blocks``."""
    assert arch.GFX942, arch.ARCH
    assert key.rows >= 1 and key.k % BLOCK == 0
    sh = gate_up_shape(key.inter, key.k)
    keyed = key_tuple(key, SOURCES)

    @fx.struct
    class Lds:
        pool: fx.Array[fx.Float32, sh.lds_words, 16]

    @flyc.kernel(name=gate_up_name(key), known_block_size=[THREADS, 1, 1])
    def kgate_up(x: Int64, w: Int64, ws: Int64, sig: Int64, mid: Int64):
        _ = keyed
        lds = fx.SharedAllocator().allocate(Lds).peek()
        _run_gate_up(
            fx.thread_idx.x, fx.block_idx.x, sh, key, x, w, ws, sig, mid, lds.pool.ptr
        )

    @flyc.jit
    def launch(
        x: Int64,
        w: Int64,
        ws: Int64,
        sig: Int64,
        mid: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kgate_up(x, w, ws, sig, mid).launch(
            grid=(key.blocks,), block=(THREADS,), stream=stream
        )

    return launch


class SwigluBuild(msgspec.Struct, frozen=True):
    """SwiGLU alone as a launch, for the kernel tests: bf16 ``[rows, 2 inter]`` (gate,
    then up) -> bf16 ``[rows, inter]``."""

    inter: int
    rows: int
    blocks: int = BLOCKS


SWIGLU_ARGS = ("gu", "sig", "mid")


def swiglu_bytes(key: SwigluBuild) -> dict[str, int]:
    """The bytes ``build_swiglu``'s launch reads or writes of each of its tensors."""
    return {
        "gu": key.rows * 2 * key.inter * 2,
        "sig": TABLE_WORDS * 4,
        "mid": key.rows * key.inter * 2,
    }


def swiglu_args(key: SwigluBuild, t) -> tuple:
    """``build_swiglu``'s launch arguments but the stream, from the host's tensors."""
    held(f"the SwiGLU launch {key}", swiglu_bytes(key), t)
    return tuple(t[n].data_ptr() for n in SWIGLU_ARGS)


@flyc.jit
def _run_swiglu(tid, bid, key, gu, sig, mid):
    r_gu, r_sig, r_mid = rsrc(gu), rsrc(sig), rsrc(mid)
    half = key.inter // 2
    # a thread takes two mid columns of a row at a time
    for v in range(bid * THREADS + tid, key.rows * half, key.blocks * THREADS):
        at = (v // half) * key.inter + v % half
        gw = fx.Int32(bo.buffer_load(r_gu, at, vec_width=1, dtype=T.i32))
        uw = fx.Int32(bo.buffer_load(r_gu, at + half, vec_width=1, dtype=T.i32))
        lo = swiglu_bits(gw & 0xFFFF, uw & 0xFFFF, r_sig)
        hi = swiglu_bits((gw >> 16) & 0xFFFF, (uw >> 16) & 0xFFFF, r_sig)
        bo.buffer_store(lo | (hi << 16), r_mid, v)


def build_swiglu(key: SwigluBuild):
    """``launch(gu, sig, mid, stream)``: addresses of the bf16 ``[rows, 2 inter]`` gate
    and up, ``swiglu_table`` and the bf16 ``[rows, inter]`` output."""
    assert arch.GFX942, arch.ARCH
    assert key.rows >= 1 and key.inter % 2 == 0
    keyed = key_tuple(key, SOURCES)

    @flyc.kernel(
        name=f"minimax_m31_gfx942_swiglu_i{key.inter}_s{key.rows}_g{key.blocks}",
        known_block_size=[THREADS, 1, 1],
    )
    def kswiglu(gu: Int64, sig: Int64, mid: Int64):
        _ = keyed
        _run_swiglu(fx.thread_idx.x, fx.block_idx.x, key, gu, sig, mid)

    @flyc.jit
    def launch(gu: Int64, sig: Int64, mid: Int64, stream: fx.Stream = _STREAM):
        _ = keyed
        kswiglu(gu, sig, mid).launch(
            grid=(key.blocks,), block=(THREADS,), stream=stream
        )

    return launch
