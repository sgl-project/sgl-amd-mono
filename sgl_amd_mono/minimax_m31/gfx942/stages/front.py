# SPDX-License-Identifier: Apache-2.0
"""The front of a sparse layer's attention on gfx942: the input norm, the fused q / k / v
+ index projection, the per-head norm and RoPE of q, k, index q and index k, and the
write of the rows' K, V and index K into SGLang's caches. Every step has SGLang's bits
on gfx942, so the cache bytes are its own.

The input norm (``norm_row``) is SGLang's Triton kernel (``_gemma_fused_add_rmsnorm_
kernel``, or ``_gemma_rmsnorm_kernel`` for layer 0) as Triton compiles it for 6144
columns, read from its assembly:

- ``s = x + residual`` in f32; the residual out is ``bf16(s)``;
- the sum of squares: a Triton thread's 8 consecutive columns as ``(fma(s0, s0, s2^2)
  + fma(s4, s4, s6^2)) + (fma(s1, s1, s3^2) + fma(s5, s5, s7^2))``; a wave's 64
  threads by a butterfly over the xor offsets 8, 4, 2, 1, 16, 32; the 16 waves by one
  over 8, 4, 2, 1;
- ``rstd = 1 / v_sqrt_f32(eps + sum / 6144)``, both divisions IEEE's;
- a column: ``(s * rstd) * (w + 1)``, rounded to bf16 (nearest even, a NaN 0x7fff).

The projection is ``fp8``'s linear (AITER's 1x128 quant + CK's block-scale GEMM). The
norm quantizes its row itself, once for the projection's 160 tasks.

The per-head norm, RoPE and cache write (``qk_rows``) are AITER's ``fused_qknorm_
idxrqknorm`` (bf16 caches, page layout) as it is compiled for gfx942, read from its
source and its disassembly. A head row is 128 bf16 ``e``, its norm weight ``w`` and,
for the 64 rotated dims, the cos / sin row of the token's position:

- the sum of squares: four dims at a time ``((e0^2 + e1^2) + e2^2) + e3^2``, the 32
  groups by a butterfly over the xor offsets 16, 8, 4, 2, 1;
- ``rstd = v_rsq_f32(fma(sum, 1 / 128, eps))``;
- ``n = (e * rstd) * (1 + w)``;
- RoPE, dim ``d`` < 32 with partner ``d + 32``: ``fma(n[d], cos[d], -(sin[d] *
  n[d + 32]))`` and ``fma(n[d + 32], cos[d], sin[d] * n[d])``; the dims from 64 on
  keep ``n``;
- bf16 as ``hip_bfloat16`` rounds: nearest even; an Inf or NaN keeps its top 16 bits,
  a NaN with any of the low 16 bits set gets bit 16 set.

V is the projection's row, copied. A wave takes one (row, head) pair; lane ``l`` holds
the head's dims ``2 l`` and ``2 l + 1``.

Two of the launch's accesses are placed by the step's data: a token's position names
its row of the RoPE table, its slot the row of the caches it writes. The launch takes
the table's rows and the caches' slots: a position the table does not hold reads zeros
and a slot the caches do not hold (a padded row's is negative) writes no cache, with
no access to memory either way. Everything else is placed by the build's shapes, and
``front_args`` holds the host's tensors to them before a launch.

In a launch the front is three stages (``stage_norm``, ``stage_proj``, ``stage_qk``),
each handing its rows to the next through the GPU's scratch and a flag a task; a
task loads what does not come from the stage before it (its weights, a token's
position) before it waits for that stage. ``build_front`` is the three as a launch
of their own.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import rocdl
from flydsl.expr.typing import Int32, Int64, T, as_ir_value

from sgl_amd_mono.common import arch, guard
from sgl_amd_mono.common.arch import BLOCKS
from sgl_amd_mono.common.ops import (
    CM_DEV,
    bf2_f32,
    butterfly,
    hw_rsq,
    ld_i32,
    rsrc,
    uniform,
    xshfl,
)
from sgl_amd_mono.common.plan import (
    THREADS,
    WAVES,
    kernel_sources,
    key_tuple,
)
from sgl_amd_mono.common.stamps import TL_POINTS, stamp, timeline_row
from sgl_amd_mono.common.sync import Space

from ..fp8 import (
    BLOCK,
    TILE,
    GemmPlan,
    bf16_bits,
    gemm_cols,
    gemm_weights,
    held,
    quant_block,
)
from ..sync import Mailbox, cta_sync, flag_after_stores, store_dev
from .linear import (
    scratch_bytes,
    scratch_layout,
    scratch_regions,
    stage_tid,
    wait_rows,
)

SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

HEAD = 128  # dims of a head
NQ = 16  # a TP4 rank's query heads; it has one K / V head and one index head
SLOTS = NQ + 4  # a token's head rows of the projection: q, k, v, index q, index k
K_SLOT, V_SLOT, IQ_SLOT, IK_SLOT = NQ, NQ + 1, NQ + 2, NQ + 3
FUSED = SLOTS * HEAD  # 2560
Q_SIZE = NQ * HEAD
ROT = 64  # rotary dims: dim d < 32 rotates with d + 32
EPS = 1e-6  # q_norm.variance_epsilon
ROW_BYTES = HEAD * 2
ROPE_ROW_BYTES = ROT * 2  # a position's row of the RoPE table: its cos, then its sin
HIDDEN = 6144
QKV = GemmPlan(k=HIDDEN)  # the fused projection: a 16-column tile a task
PROJ_TASKS = FUSED // TILE
NAN_TRITON = 0x7FFF  # what Triton's kernels store for a NaN
FOLD = (8, 4, 2, 1, 16, 32)  # Triton's reduction over a wave's 64 threads
assert HIDDEN // 8 <= 2 * THREADS and WAVES == 8


def _sqrt(x):
    """v_sqrt_f32, what Triton's ``tl.sqrt`` is on this target."""
    return fx.Float32(rocdl.sqrt(T.f32, as_ir_value(fx.Float32(x))))


def _ld4(addr, i, mask=None, cm=0):
    """4 dwords at dword ``i`` of a row of ``HIDDEN`` bf16 at the wave-uniform address
    ``addr``; a lane whose ``mask`` is false, or past the row, reads zeros."""
    return fx.Vector(
        bo.buffer_load(
            rsrc(addr, HIDDEN * 2),
            i,
            vec_width=4,
            dtype=T.i32,
            cache_modifier=cm,
            mask=mask,
        )
    )


def _st4(addr, i, words, mask=None, cm=0):
    bo.buffer_store(
        fx.Vector(words).ir_value(),
        rsrc(addr, HIDDEN * 2),
        i,
        cache_modifier=cm,
        mask=mask,
    )


def _cols8(xw, rw):
    """4 dwords of a row (and of the residual's, or None): the 8 columns in f32."""
    out = []
    for i in range(4):
        lo, hi = bf2_f32(fx.Int32(xw[i]))
        if rw is not None:
            rl, rh = bf2_f32(fx.Int32(rw[i]))
            lo, hi = lo + rl, hi + rh
        out += [lo, hi]
    return out


def _thread_ssq(s):
    """The sum of squares of a Triton thread's 8 columns, as its code adds them."""
    even = fmath.fma(s[0], s[0], s[2] * s[2]) + fmath.fma(s[4], s[4], s[6] * s[6])
    odd = fmath.fma(s[1], s[1], s[3] * s[3]) + fmath.fma(s[5], s[5], s[7] * s[7])
    return even + odd


def _words8(vals):
    """8 f32 -> their 4 dwords of bf16 as Triton rounds them."""
    return fx.Vector.from_elements(
        [
            bf16_bits(vals[2 * i], NAN_TRITON)
            | (bf16_bits(vals[2 * i + 1], NAN_TRITON) << 16)
            for i in range(4)
        ],
        fx.Int32,
    )


@flyc.jit
def norm_row(
    tid,
    x,
    res,
    w,
    red,
    out,
    res_out,
    out_cm=0,
    quant=None,
    x_cm=0,
    res_cm=0,
    sums=None,
    res_out_cm=0,
):
    """One token row's input norm on a workgroup (every thread calls it): a thread is
    the Triton kernel's threads ``tid`` and ``tid + 512`` (16 waves of 64 there, 8
    columns a thread, the columns past ``HIDDEN`` zeros).

    ``x``, ``res``, ``out``, ``res_out``: the addresses of the row in the layer input,
    the residual, the normed rows and the residual out, each ``HIDDEN`` bf16; ``res``
    and ``res_out`` None for the norm without the add, ``out`` None when nothing
    reads the normed row as bf16. ``w``: the norm weight. ``red``: ``WAVES`` f32 of
    LDS. ``out_cm``, ``res_out_cm``: the cache policy of the stores to ``out`` and
    ``res_out`` (``CM_DEV`` for a row a later stage of the launch reads); ``x_cm``,
    ``res_cm``: of the loads of ``x`` and ``res`` (``CM_DEV`` for a row this launch
    wrote).

    ``quant``: (address of the row's FP8 bytes ``[HIDDEN]``, of its f32 block scales
    ``[HIDDEN / 128]``, the cache policy of their stores): the normed row quantized
    as ``fp8.quant_row`` quantizes it from ``out``, without the trip through memory
    (a K block is 16 consecutive threads of a wave).

    ``sums``: for a caller that already holds the row's ``x + residual`` in f32 (a
    seam that added them for its own residual out): ``sums(group)`` -> the 8 f32 of
    the columns ``8 group ..``, ``group`` in ``0 .. HIDDEN / 8 - 1``. ``x``, ``res``
    and ``res_out`` are then None: the norm starts from the sums and stores no
    residual."""
    lane, wave = tid % 64, tid // 64
    groups = HIDDEN // 8
    upper = tid < groups - THREADS
    lo_at, hi_at = 4 * tid, 4 * (tid + THREADS)
    if const_expr(sums is None):
        x0, x1 = _ld4(x, lo_at, None, x_cm), _ld4(x, hi_at, upper, x_cm)
        r0, r1 = None, None
        if const_expr(res is not None):
            r0, r1 = _ld4(res, lo_at, None, res_cm), _ld4(res, hi_at, upper, res_cm)
        w0, w1 = _cols8(_ld4(w, lo_at), None), _cols8(_ld4(w, hi_at, upper), None)
        s0, s1 = _cols8(x0, r0), _cols8(x1, r1)
    else:
        assert x is None and res is None and res_out is None
        zero = fx.Float32(0.0)
        s0 = [fx.Float32(v) for v in sums(tid)]
        # a thread without a second group reads the row's last one and drops it
        last = sums(fx.min(tid + THREADS, groups - 1))
        s1 = [fx.Float32(upper.select(fx.Float32(v), zero)) for v in last]
        w0, w1 = _cols8(_ld4(w, lo_at), None), _cols8(_ld4(w, hi_at, upper), None)
    # Triton's waves ``wave`` and ``wave + 8``, then the xor 8 step of its 16 waves
    part = butterfly(_thread_ssq(s0), FOLD) + butterfly(_thread_ssq(s1), FOLD)
    if lane == 0:
        fx.ptr_store(part, red + wave)
    gpu.barrier()
    p = [fx.ptr_load(red + v) for v in range(WAVES)]
    ssq = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]))
    rstd = fx.Float32(1.0) / _sqrt(fx.Float32(EPS) + ssq / fx.Float32(float(HIDDEN)))
    one = fx.Float32(1.0)
    n0 = [(s0[i] * rstd) * (w0[i] + one) for i in range(8)]
    n1 = [(s1[i] * rstd) * (w1[i] + one) for i in range(8)]
    b0, b1 = _words8(n0), _words8(n1)
    if const_expr(out is not None):
        _st4(out, lo_at, b0, None, out_cm)
        _st4(out, hi_at, b1, upper, out_cm)
    if const_expr(quant is not None):
        xq, xs, q_cm = quant
        first = lane % TILE == 0  # a block's scale is stored by its first thread
        for bits, at, live in ((b0, tid, None), (b1, tid + THREADS, upper)):
            q, scale = quant_block([bits[i] for i in range(4)], (8, 4, 2, 1))
            bo.buffer_store(
                fx.Vector.from_elements(q, fx.Int32).ir_value(),
                rsrc(xq, HIDDEN),
                2 * at,
                cache_modifier=q_cm,
                mask=live,
            )
            bo.buffer_store(
                scale.bitcast(fx.Int32),
                rsrc(xs, 4 * (HIDDEN // BLOCK)),
                at // TILE,
                cache_modifier=q_cm,
                mask=first if live is None else first & live,
            )
    if const_expr(res is not None):
        _st4(res_out, lo_at, _words8(s0), None, res_out_cm)
        _st4(res_out, hi_at, _words8(s1), upper, res_out_cm)


def hip_bf16_bits(v):
    """The bf16 of an f32 in the low half of an Int32, as ``hip_bfloat16``'s
    conversion makes it."""
    u = fx.Float32(v).bitcast(fx.Int32)
    finite = (u & 0x7F800000) != 0x7F800000
    near = u + ((u >> 16) & 1) + 0x7FFF
    special = fx.Int32(((u & 0xFFFF) == 0).select(u, u | 0x10000))
    return (fx.Int32(finite.select(near, special)) >> 16) & 0xFFFF


def qk_tasks(rows: int) -> int:
    """Tasks of ``qk_rows``: a workgroup's waves take ``WAVES`` (row, head) pairs."""
    return -(-rows * SLOTS // WAVES)


def qk_pair(tid, rows, task):
    """This wave's (row, head) pair of task ``task``: (whether it is one of the step's,
    the pair, clamped into them)."""
    pair = uniform(task * WAVES + tid // 64)
    return pair < rows * SLOTS, fx.min(pair, fx.Int32(rows * SLOTS - 1))


def qk_inputs(tid, rows, task, a):
    """What the wave's pair of task ``task`` reads besides its row of the projection:
    (the token's cache slot, low and high word; the lane's dword of the head's norm
    weight, of the position's cos and of its sin). A stage loads them ahead of its
    wait for the projection."""
    lane = tid % 64
    _, pair = qk_pair(tid, rows, task)
    row, slot = pair // SLOTS, pair % SLOTS
    is_q, is_k, is_iq = slot < NQ, slot == K_SLOT, slot == IQ_SLOT
    pos = uniform(ld_i32(a["positions"], row * 2))
    pos_hi = uniform(ld_i32(a["positions"], row * 2 + 1))
    # a position the table does not hold: zeros, and no access (the lane's load is
    # masked, on a resource bounded to the row)
    pos_ok = (pos_hi == 0) & (pos >= 0) & (pos < a["rope_rows"])
    loc = uniform(ld_i32(a["locs"], row * 2))
    loc_hi = uniform(ld_i32(a["locs"], row * 2 + 1))
    w_addr = fx.Int64(
        is_q.select(
            a["q_w"],
            fx.Int64(
                is_k.select(a["k_w"], fx.Int64(is_iq.select(a["iq_w"], a["ik_w"])))
            ),
        )
    )
    ww = ld_i32(w_addr, lane)
    r_cs = rsrc(a["rope"] + fx.Int64(pos) * fx.Int64(ROPE_ROW_BYTES), ROPE_ROW_BYTES)
    cosw = fx.Int32(
        bo.buffer_load(r_cs, lane % 16, vec_width=1, dtype=T.i32, mask=pos_ok)
    )
    sinw = fx.Int32(
        bo.buffer_load(
            r_cs, ROT // 4 + lane % 16, vec_width=1, dtype=T.i32, mask=pos_ok
        )
    )
    return loc, loc_hi, ww, cosw, sinw


@flyc.jit
def qk_rows(tid, rows, task, a, cm=0, ahead=None, out_cm=0, ik_new=None):
    """Wave ``w`` of task ``task``: the (row, head) pair ``task * WAVES + w`` = ``row *
    SLOTS + head`` (heads: the ``NQ`` q heads, k, v, index q, index k).

    ``a``: addresses. ``fused``: the projection's bf16 ``[rows, FUSED]`` (loaded with
    cache policy ``cm``: ``CM_DEV`` for rows this launch wrote); ``q_w``, ``k_w``,
    ``iq_w``, ``ik_w``: the four bf16 ``[HEAD]`` norm weights; ``rope``: SGLang's
    cos / sin cache in bf16, ``[positions, ROT]``, the table of the model's own
    ``RotaryEmbedding`` (it is computed where torch's default device is: one rebuilt
    on the CPU differs from the server's in bf16, and so do the rows); ``positions``,
    ``locs``: int64 ``[rows]``, the tokens' positions and cache slots; ``q_out`` bf16
    ``[rows, Q_SIZE]`` and ``iq_out`` bf16 ``[rows, HEAD]``; ``k_pool``, ``v_pool``,
    ``ik_pool``: the layer's caches, bf16 ``[slots, 1, HEAD]``; ``rope_rows``,
    ``slots``: the table's positions and the caches' slots (a position or a slot
    outside them: the module's docstring). ``ahead``: ``qk_inputs`` of the task,
    loaded before. ``out_cm``: the cache policy of the stores (``CM_DEV`` when a later
    stage of the launch reads what this one writes). ``ik_new``: an address: the
    step's index keys once more, bf16 ``[rows, HEAD]`` in the rows' order, stored
    with ``CM_DEV`` for a later stage of the launch that reads this step's keys (the
    cache is written as ever; a row whose slot the caches do not hold is stored here
    too)."""
    lane = tid % 64
    live, pair = qk_pair(tid, rows, task)
    row, slot = pair // SLOTS, pair % SLOTS
    is_q, is_k, is_v = slot < NQ, slot == K_SLOT, slot == V_SLOT
    is_iq = slot == IQ_SLOT
    if const_expr(ahead is None):
        ahead = qk_inputs(tid, rows, task, a)
    loc, loc_hi, ww, cosw, sinw = ahead

    # the head's row of the projection is its pair's: FUSED = SLOTS heads a token
    raw = fx.Int32(
        bo.buffer_load(
            rsrc(a["fused"] + fx.Int64(pair) * fx.Int64(ROW_BYTES), ROW_BYTES),
            lane,
            vec_width=1,
            dtype=T.i32,
            cache_modifier=cm,
        )
    )

    lo, hi = bf2_f32(raw)
    a2, b2 = lo * lo, hi * hi
    # a group of four dims is the lanes 2 g and 2 g + 1: the odd one ends its sum
    quad = (xshfl(a2 + b2, 1) + a2) + b2
    quad = fx.Float32((lane % 2 == 1).select(quad, xshfl(quad, 1)))
    ssq = butterfly(quad, (32, 16, 8, 4, 2))
    rstd = hw_rsq(fmath.fma(ssq, fx.Float32(1.0 / HEAD), fx.Float32(EPS)))
    wl, wh = bf2_f32(ww)
    n_lo = (lo * rstd) * (fx.Float32(1.0) + wl)
    n_hi = (hi * rstd) * (fx.Float32(1.0) + wh)

    # RoPE: lanes 0 .. 15 are dims 0 .. 31, their partners the lanes 16 .. 31
    first = lane < ROT // 4
    c_lo, c_hi = bf2_f32(cosw)
    s_lo, s_hi = bf2_f32(sinw)
    ps_lo = s_lo * xshfl(n_lo, 16)
    ps_hi = s_hi * xshfl(n_hi, 16)
    r_lo = fmath.fma(n_lo, c_lo, fx.Float32(first.select(-ps_lo, ps_lo)))
    r_hi = fmath.fma(n_hi, c_hi, fx.Float32(first.select(-ps_hi, ps_hi)))
    rotated = lane < ROT // 2
    o_lo = fx.Float32(rotated.select(r_lo, n_lo))
    o_hi = fx.Float32(rotated.select(r_hi, n_hi))
    word = hip_bf16_bits(o_lo) | (hip_bf16_bits(o_hi) << 16)
    word = fx.Int32(is_v.select(raw, word))

    cache = fx.Int64(loc) * fx.Int64(ROW_BYTES)
    out = fx.Int64(row) * fx.Int64(Q_SIZE * 2) + fx.Int64(slot) * fx.Int64(ROW_BYTES)
    dst = fx.Int64(
        is_q.select(
            a["q_out"] + out,
            fx.Int64(
                is_k.select(
                    a["k_pool"] + cache,
                    fx.Int64(
                        is_v.select(
                            a["v_pool"] + cache,
                            fx.Int64(
                                is_iq.select(
                                    a["iq_out"] + fx.Int64(row) * fx.Int64(ROW_BYTES),
                                    a["ik_pool"] + cache,
                                )
                            ),
                        )
                    ),
                )
            ),
        )
    )
    # a slot the caches do not hold (a padded row's is negative) writes no cache
    slot_ok = (loc_hi == 0) & (loc >= 0) & (loc < a["slots"])
    write = live & (is_q | is_iq | slot_ok)
    bo.buffer_store(word, rsrc(dst, ROW_BYTES), lane, mask=write, cache_modifier=out_cm)
    if const_expr(ik_new is not None):
        again = fx.Int64(ik_new) + fx.Int64(row) * fx.Int64(ROW_BYTES)
        bo.buffer_store(
            word,
            rsrc(again, ROW_BYTES),
            lane,
            mask=live & (slot == IK_SLOT),
            cache_modifier=CM_DEV,
        )


# ---------------------------------------------------------------- stages of a launch
def _fused_store(fused):
    """``emit`` of ``fp8.gemm_cols`` that writes the projection's rows, bf16 ``[S,
    FUSED]`` in this GPU's scratch."""

    def emit(row, col, word):
        store_dev(fused.value, row * (FUSED // 2) + col // 2, [word])

    return emit


@flyc.jit
def stage_norm(
    c,
    r,
    a,
    add,
    xn,
    xrdy,
    xq=None,
    xs=None,
    xqf=None,
    x_cm=0,
    res_cm=0,
    res_out_cm=0,
):
    """Row ``r``: its input norm (``norm_row``) -> XN, then XRDY[r]; with ``xq``, ``xs``
    and ``xqf`` also (or, ``xn`` and ``xrdy`` None, only) the row quantized for the
    FP8 linears that read it -> XQ, XS, then XQF[r] (the regions of ``linear.stage_
    quant``). ``a``: the addresses ``x``, ``res``, ``res_out`` (bf16 ``[S, HIDDEN]``;
    the last two only with ``add``) and ``norm_w``. ``xn``: bf16 ``[S, HIDDEN]`` in the
    scratch; ``xrdy``: S pairs. ``c["pool"]``: ``WAVES`` f32 of LDS. ``x_cm``,
    ``res_cm``: the cache policy of the loads of ``x`` and ``res`` (``CM_DEV`` for
    rows another stage of the launch wrote; the caller waits for them first);
    ``res_out_cm``: of the store to ``res_out`` (``CM_DEV`` when a later stage of the
    launch reads the residual out: the row's flag announces it too)."""
    at = fx.Int64(r) * fx.Int64(HIDDEN * 2)
    res, res_out, out, quant = None, None, None, None
    if const_expr(add):
        res, res_out = a["res"] + at, a["res_out"] + at
    if const_expr(xn is not None):
        out = xn.value + at
    if const_expr(xq is not None):
        quant = (
            xq.value + fx.Int64(r) * fx.Int64(HIDDEN),
            xs.value + fx.Int64(r) * fx.Int64(4 * (HIDDEN // BLOCK)),
            CM_DEV,
        )
    norm_row(
        stage_tid(c),
        a["x"] + at,
        res,
        a["norm_w"],
        c["pool"],
        out,
        res_out,
        CM_DEV,
        quant,
        x_cm,
        res_cm,
        None,
        res_out_cm,
    )
    cta_sync(drain=True)
    if c["tid"] == 0:
        if const_expr(xrdy is not None):
            c["mb"].publish(xrdy, r, fx.Int32(1))
        if const_expr(xqf is not None):
            c["mb"].publish(xqf, r, fx.Int32(1))


@flyc.jit
def stage_proj(c, task, a, xq, xs, xqf, fused, pflag, mark=None):
    """Columns ``16 task ..`` of the fused projection of every row (``fp8.gemm_cols``
    on the rows the norm quantized: XQ, XS, once every row's XQF is there) -> FUSED,
    then PFLAG[task]. ``a``: the addresses ``w`` and ``ws`` of the projection's weight
    and block scales. ``fused``: bf16 ``[S, FUSED]`` in the scratch; ``pflag``:
    ``PROJ_TASKS`` pairs. ``c["pool"]``: ``QKV.lds_words`` f32 of LDS. ``mark``: the
    point of ``common.stamps`` to mark once the rows are there (the front launch's
    timeline build; a launch with a timeline of its own leaves it None)."""
    tid = stage_tid(c)
    # the weights do not wait for the rows
    pre = [gemm_weights(tid, QKV, a["w"], a["ws"], [task])]
    wait_rows(c, xqf)
    if const_expr(mark is not None):
        stamp(c, mark)
    gemm_cols(
        tid,
        QKV,
        c["S"],
        xq.value,
        xs.value,
        a["w"],
        a["ws"],
        task,
        c["pool"],
        _fused_store(fused),
        pre,
    )
    flag_after_stores(c, pflag, task, c["tid"] == 0)


def _with_fused(a, fused):
    return {**a, "fused": fused.value}


@flyc.jit
def stage_qk(c, task, a, fused, pflag, out_cm=0, ik_new=None):
    """The wave's (row, head) pair of task ``task`` (``qk_rows``) once the projection
    tasks of the head's 128 columns have announced them. ``a``: ``qk_rows``' addresses
    but ``fused``, and its two bounds; ``out_cm``, ``ik_new``: ``qk_rows``' (for a
    launch whose later stages read this one's q, index q or index keys: it announces
    them after this stage's stores)."""
    tid = stage_tid(c)
    _, pair = qk_pair(tid, c["S"], task)
    tile0 = (pair % SLOTS) * (HEAD // TILE)
    # what does not come from the projection does not wait for it
    ahead = qk_inputs(tid, c["S"], task, a)
    c["mb"].poll([(pflag, tile0 + t, 1) for t in range(HEAD // TILE)])
    c["mb"].acquire(Space.SCRATCH)
    qk_rows(tid, c["S"], task, _with_fused(a, fused), CM_DEV, ahead, out_cm, ik_new)


ARGS = (
    "fused",
    "q_w",
    "k_w",
    "iq_w",
    "ik_w",
    "rope",
    "positions",
    "locs",
    "q_out",
    "iq_out",
    "k_pool",
    "v_pool",
    "ik_pool",
    "rope_rows",
    "slots",
)
BOUNDS = ("rope_rows", "slots")  # scalars: the others are addresses


def qk_bytes(rows: int, rope_rows: int, slots: int) -> dict[str, int]:
    """The bytes ``qk_rows`` reads or writes of each of its tensors: ``rows`` tokens, a
    RoPE table of ``rope_rows`` positions, caches of ``slots`` slots."""
    return {
        "fused": rows * FUSED * 2,
        "q_w": ROW_BYTES,
        "k_w": ROW_BYTES,
        "iq_w": ROW_BYTES,
        "ik_w": ROW_BYTES,
        "rope": rope_rows * ROPE_ROW_BYTES,
        "positions": rows * 8,
        "locs": rows * 8,
        "q_out": rows * Q_SIZE * 2,
        "iq_out": rows * ROW_BYTES,
        "k_pool": slots * ROW_BYTES,
        "v_pool": slots * ROW_BYTES,
        "ik_pool": slots * ROW_BYTES,
    }


def _bounds(t) -> tuple[int, int]:
    """(the RoPE table's positions, the caches' slots) of the host's tensors: what
    they hold in whole rows; the three caches' slots are the fewest of them."""
    rope_rows = t["rope"].numel() * t["rope"].element_size() // ROPE_ROW_BYTES
    slots = min(
        t[n].numel() * t[n].element_size() // ROW_BYTES
        for n in ("k_pool", "v_pool", "ik_pool")
    )
    if not (0 < rope_rows < 1 << 31 and 0 < slots < 1 << 31):
        raise ValueError(
            f"the front launch takes a RoPE table and caches of 1 to 2^31 - 1 rows: "
            f"{rope_rows} positions, {slots} slots"
        )
    return rope_rows, slots


def _launch_args(names, t, bounds, tail=()):
    return (
        *(t[n].data_ptr() for n in names if n not in BOUNDS),
        *bounds,
        *(t[n].data_ptr() for n in tail),
    )


class FrontBuild(msgspec.Struct, frozen=True):
    """The whole front of ``rows`` tokens as one persistent launch: ``stage_norm``,
    ``stage_proj``, ``stage_qk``."""

    rows: int
    add: bool = True
    blocks: int = BLOCKS
    # debug: thread 0 of every workgroup marks (``common.stamps``) 0 its start, 1 its
    # rows normed, 2 its projection task has the rows, 3 that task done, 4 its q / k
    # tasks done
    timeline: bool = False
    # False: a failed wait leaves its error words and the launch runs on (tests)
    stop: bool = True
    # SGLANG_AMD_MONO_FAULT_INJECT (``guard.fault_injection``): the wait that stalls
    # (1 a projection task's for its rows, 2 a q / k task's for its projection)
    fault_site: int = 0
    fault_after: int = 0


FRONT_ARGS = (
    "x",
    "res",
    "res_out",
    "norm_w",
    "w",
    "ws",
    *ARGS[1:],
)


def front_name(key: FrontBuild) -> str:
    name = f"minimax_m31_gfx942_front_s{key.rows}_a{int(key.add)}_g{key.blocks}"
    if key.timeline:
        name += "_tl"
    if not key.stop:
        name += "_nostop"
    if key.fault_site:
        name += f"_fault{key.fault_site}_{key.fault_after}"
    return name


def _front_flags(key: FrontBuild):
    return [("xqf", key.rows), ("pflag", PROJ_TASKS)]


def front_bytes(key: FrontBuild, rope_rows: int, slots: int) -> dict[str, int]:
    """The bytes the launch ``key`` reads or writes of each of its tensors, with a
    RoPE table of ``rope_rows`` positions and caches of ``slots`` slots: the names of
    ``FRONT_ARGS`` (the residual and the residual out only with ``add``), ``scratch``
    and ``epoch`` (the guard block)."""
    row = key.rows * HIDDEN * 2
    need = {"x": row, "norm_w": HIDDEN * 2}
    if key.add:
        need.update(res=row, res_out=row)
    need["w"] = FUSED * HIDDEN
    need["ws"] = -(-FUSED // BLOCK) * (HIDDEN // BLOCK) * 4
    qk = qk_bytes(key.rows, rope_rows, slots)
    del qk["fused"]  # in the scratch
    need.update(qk)
    need["scratch"] = front_scratch_bytes(key)
    need["epoch"] = guard.GUARD_WORDS * 4
    return need


def front_args(key: FrontBuild, t) -> tuple:
    """The launch's arguments but the stream and the salt, from the host's tensors
    ``t`` (by the names of ``FRONT_ARGS``, ``scratch`` and ``epoch``; the two bounds
    are read off the RoPE table and the caches): every tensor held to the bytes the
    launch reads or writes of it (``front_bytes``, ``linear.held``). Without ``add``
    the launch touches neither ``res`` nor ``res_out``: any tensors."""
    bounds = _bounds(t)
    held(front_name(key), front_bytes(key, *bounds), t)
    return _launch_args(FRONT_ARGS, t, bounds, ("scratch", "epoch"))


def front_scratch(key: FrontBuild) -> dict[str, tuple[int, int]]:
    """The launch's scratch regions: name -> (byte offset, bytes)."""
    data = [
        ("fused", key.rows * FUSED * 2),
        ("xq", key.rows * HIDDEN),
        ("xs", key.rows * (HIDDEN // BLOCK) * 4),
    ]
    if key.timeline:
        data += [("tl", key.blocks * TL_POINTS * 8)]
    return scratch_layout(_front_flags(key), data)


def front_scratch_bytes(key: FrontBuild) -> int:
    return scratch_bytes(front_scratch(key))


@flyc.jit
def _run_front(c, bid, key, a, sc):
    stamp(c, 0)
    for r in range(bid, key.rows, key.blocks):
        stage_norm(c, r, a, key.add, None, None, sc["xq"], sc["xs"], sc["xqf"])
    stamp(c, 1)
    for task in range(bid, PROJ_TASKS, key.blocks):
        stage_proj(
            c, task, a, sc["xq"], sc["xs"], sc["xqf"], sc["fused"], sc["pflag"], 2
        )
    stamp(c, 3)
    for task in range(bid, qk_tasks(key.rows), key.blocks):
        stage_qk(c, task, a, sc["fused"], sc["pflag"])
    stamp(c, 4)


def build_front(key: FrontBuild):
    """``launch(x, res, res_out, norm_w, w, ws, q_w, k_w, iq_w, ik_w, rope, positions,
    locs, q_out, iq_out, k_pool, v_pool, ik_pool, rope_rows, slots, scratch, epoch,
    stream, salt)``: the addresses ``stage_norm``, ``stage_proj`` and ``qk_rows``
    name and ``qk_rows``' two bounds, ``front_scratch_bytes`` of scratch, the guard
    block (``common.guard``), and the launch's salt: the host raises the guard's word
    0 once a step and gives the step's launches on one scratch different salts in
    ``0 .. linear.SALTS - 1`` (``stages.linear``). ``front_args`` gives the arguments
    before the stream from the host's tensors, each held to what the launch reads or
    writes of it."""
    assert arch.GFX942, arch.ARCH
    assert key.rows >= 1
    layout = front_scratch(key)
    keyed = key_tuple(key, SOURCES)
    fault_site = key.fault_site if key.fault_site else None

    @fx.struct
    class Lds:
        pool: fx.Array[fx.Float32, QKV.lds_words, 16]

    @flyc.kernel(name=front_name(key), known_block_size=[THREADS, 1, 1])
    def kfront(
        x: Int64,
        res: Int64,
        res_out: Int64,
        norm_w: Int64,
        w: Int64,
        ws: Int64,
        q_w: Int64,
        k_w: Int64,
        iq_w: Int64,
        ik_w: Int64,
        rope: Int64,
        positions: Int64,
        locs: Int64,
        q_out: Int64,
        iq_out: Int64,
        k_pool: Int64,
        v_pool: Int64,
        ik_pool: Int64,
        rope_rows: Int32,
        slots: Int32,
        scratch: Int64,
        epoch: Int64,
        salt: Int64,
    ):
        _ = keyed
        with guard.scope(
            guard.Guard(
                epoch,
                fault_site=fault_site,
                fault_after=key.fault_after,
                stop=key.stop,
            )
        ):
            tid = fx.thread_idx.x
            lds = fx.SharedAllocator().allocate(Lds).peek()
            tag = uniform(ld_i32(epoch, 0, CM_DEV)) + 1
            c = {
                "S": key.rows,
                "tid": tid,
                "lane": tid % 64,
                "wave": tid // 64,
                "mb": Mailbox(tag),
                "pool": lds.pool.ptr,
            }
            if const_expr(key.timeline):
                c["tl"] = timeline_row(scratch, layout["tl"][0], fx.block_idx.x)
            vals = (
                x,
                res,
                res_out,
                norm_w,
                w,
                ws,
                q_w,
                k_w,
                iq_w,
                ik_w,
                rope,
                positions,
                locs,
                q_out,
                iq_out,
                k_pool,
                v_pool,
                ik_pool,
                rope_rows,
                slots,
            )
            a = dict(zip(FRONT_ARGS, vals))
            sc = scratch_regions(scratch, salt, layout, _front_flags(key))
            _run_front(c, fx.block_idx.x, key, a, sc)

    @flyc.jit
    def launch(
        x: Int64,
        res: Int64,
        res_out: Int64,
        norm_w: Int64,
        w: Int64,
        ws: Int64,
        q_w: Int64,
        k_w: Int64,
        iq_w: Int64,
        ik_w: Int64,
        rope: Int64,
        positions: Int64,
        locs: Int64,
        q_out: Int64,
        iq_out: Int64,
        k_pool: Int64,
        v_pool: Int64,
        ik_pool: Int64,
        rope_rows: Int32,
        slots: Int32,
        scratch: Int64,
        epoch: Int64,
        stream: fx.Stream = _STREAM,
        salt: Int64 = 0,
    ):
        _ = keyed
        kfront(
            x,
            res,
            res_out,
            norm_w,
            w,
            ws,
            q_w,
            k_w,
            iq_w,
            ik_w,
            rope,
            positions,
            locs,
            q_out,
            iq_out,
            k_pool,
            v_pool,
            ik_pool,
            rope_rows,
            slots,
            scratch,
            epoch,
            salt,
        ).launch(grid=(key.blocks,), block=(THREADS,), stream=stream)

    return launch
