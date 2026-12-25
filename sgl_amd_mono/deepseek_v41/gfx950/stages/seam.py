# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/attn_pre.py (slice, gate, norm) and
# atom/models/deepseek_v41/mono/kernels/attn_post.py (the attention's TP reduce).
"""The mHC seam stages (slice, gate, norm, reduce, push), handing off through the tagged mailbox."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.math import fma
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_SYS,
    batched_rounds,
    bf2_f32,
    bf16_pair,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    first_rounds,
    hw_exp2,
    hw_rcp,
    hw_rsq,
    rsrc,
    sum_partials,
)
from sgl_amd_mono.common.plan import (
    THREADS,
    WAVES,
    pair_layout,
)
from sgl_amd_mono.common.sync import (
    SENT,
    _spin,
    preg,
    rearm_sent,
    sent_ix,
)
from sgl_amd_mono.deepseek_v41.gfx950.stages.gemv import (
    ld_bf,
    ld_f32,
    plus,
    token_tiles,
)

HC = 4
HIDDEN = 5120
K_MIX = HC * HIDDEN
MIX = HC * (HC + 2)  # 24 projections: pre 4 | post 4 | comb 16
EPS = 1e-20
HC_EPS = 1e-6
SINKHORN = 20
POST_MULT = 2.0
LOG2E = 1.0 / math.log(2.0)

COLS = 32  # hidden columns a slice task
SLICES = HIDDEN // COLS
KT = HC * COLS  # projection columns a slice task
# rl / fl row stride: KT is a multiple of 32 LDS banks (128 floats), so all 16
# tokens a slice_mix lane quad loads at one column land in one bank (16-way
# conflict); +4 spreads them over 8 banks (2-way) and keeps 16 B vector alignment.
RL_ROW = KT + 4
PART = MIX + 1  # a slice's partials a token: the mixes, then the sum of squares
GATE_BLOCK = 8  # slices a gate thread sums


def lds_barrier():
    """A workgroup-scope barrier for a hand-off whose data is LDS only: a device-scope
    release fence (``gpu.barrier()``) also waits on the res_out/lin/pmix global stores
    the CTA has in flight."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="workgroup")
    rocdl.s_barrier()
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="workgroup")


def scratch_layout(tokens: int) -> dict[str, tuple[int, int]]:
    """Mailbox region -> (byte offset, bytes) of a seam; 8 B a pair."""
    pairs = {
        "lin": tokens * HIDDEN // 2,  # bf16 pairs
        "pmix": SLICES * tokens * PART,
    }
    return pair_layout(pairs.items())


def k1_lds(tokens: int):
    """K1's seam LDS: the reductions, a slice's rows and its projections."""

    @fx.struct
    class SeamLds:
        red: fx.Array[fx.Float32, WAVES * 2 * 64 * 4, 16]
        rl: fx.Array[fx.Float32, tokens * RL_ROW, 16]
        fl: fx.Array[fx.Float32, MIX * RL_ROW, 16]

    return SeamLds


def ffn_lds(tokens: int):
    """The FFN seam's LDS: K1's and the owed post-mix rows a slice folds in (``pend_lds``)."""

    @fx.struct
    class SeamLds:
        red: fx.Array[fx.Float32, WAVES * 2 * 64 * 4, 16]
        rl: fx.Array[fx.Float32, tokens * RL_ROW, 16]
        fl: fx.Array[fx.Float32, MIX * RL_ROW, 16]
        pl: fx.Array[fx.Float32, tokens * COLS, 16]

    return SeamLds


def attn_peer_bytes(tokens: int, tp: int) -> int:
    """ATTN: ``[source rank][token][hidden / 2]`` bf16 pairs."""
    return tp * tokens * HIDDEN // 2 * 8


def attn_region_pair(src, t, s, col):
    return (src * s + t) * (HIDDEN // 2) + col // 2


def attn_self_pair(t, col):
    """A row's bf16 pair in this rank's own ATTN partials (local scratch, L2)."""
    return t * (HIDDEN // 2) + col // 2


def sigmoid(z):
    """Triton's ``tl.sigmoid``: 1 / (1 + exp2(-z log2(e)))."""
    return fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(z * fx.Float32(-LOG2E)))


def pend_value(c, t, col, cc):
    """Return the owed post's sublayer output at (token t, column col)."""
    if const_expr(c.get("pend_lds") is None):
        return ld_bf(c["args"]["pend"], t * HIDDEN + col)
    return fx.ptr_load(c["pend_lds"] + (t * COLS + cc))


# ---------------------------------------------------------------- slice
@flyc.jit
def slice_input(c, task, idx):
    """Write thread ``idx``'s pair of the layer input to LIN; with ``aux_on``, also store
    the pair's mean over the R_new streams, as DSpark captures a target layer."""
    s, rl = c["S"], c["rl"]
    a = c["args"]
    # read before the dynamic branch: a method call on c inside one carries c
    aux_on = c.get("aux_on")
    c0 = task * COLS
    if idx < s * COLS // 2:
        t = idx // (COLS // 2)
        cc = 2 * (idx % (COLS // 2))
        outs, means = [], []
        for d in range_constexpr(2):
            acc = fx.Float32(0.0)
            total = fx.Float32(0.0)
            for h in range_constexpr(HC):
                rb = fx.ptr_load(rl + (t * RL_ROW + h * COLS + cc + d))
                acc = acc + ld_f32(a["pre_in"], t * HC + h) * rb
                # torch's mean over the streams: summed in order, then times 1/HC
                total = rb if h == 0 else total + rb
            outs.append(acc)
            means.append(total * fx.Float32(1.0 / HC))
        c["put_bf"](c["lin"], t * HIDDEN + c0 + cc, outs)
        if const_expr(aux_on is not None):
            if aux_on:
                for k in range_constexpr(2):
                    bo.buffer_store(
                        means[k].to(fx.BFloat16),
                        rsrc(a["aux_out"]),
                        t * a["aux_stride"] + c0 + cc + k,
                    )


def slice_vec(s):
    """Columns an item of ``stage_slice`` loads: 8 (16 B of bf16) at s >= 32, 4 (8 B)
    at s >= 16, else 1 (the scalar per-column path: at s=6 the 192 items of vec 4 leave
    two thirds of the CTA's threads idle, measured 1.5% slower on h1/h5/h6)."""
    return 8 if s >= 32 else (4 if s >= 16 else 1)


def slice_at(c0, v, vec):
    """Item v of a slice task at column c0: (token, stream, first hidden column)."""
    g = COLS // vec
    return v // (HC * g), (v % (HC * g)) // g, c0 + (v % g) * vec


def _bf_unpack(w, vec):
    """``vec`` bf16 of the ``vec // 2`` packed i32 words ``w`` -> ``vec`` f32."""
    out = []
    for i in range_constexpr(vec // 2):
        out.append(bf_lo(w[i]))
        out.append(bf_hi(w[i]))
    return out


def _ld_words(base, at, nwords):
    """``nwords`` i32 words of ``base`` from bf16 element ``at`` (a multiple of 2)."""
    if const_expr(nwords == 1):
        return [fx.Int32(bo.buffer_load(rsrc(base), at // 2, vec_width=1, dtype=T.i32))]
    w = fx.Vector(bo.buffer_load(rsrc(base), at // 2, vec_width=nwords, dtype=T.i32))
    return [w[i] for i in range_constexpr(nwords)]


def _st_words(words, base, at):
    """Store ``words`` (1, 2 or 4 i32) to ``base`` at bf16 element ``at`` (a multiple of 2)."""
    v = words[0] if len(words) == 1 else fx.Vector.from_elements(words, fx.Int32)
    bo.buffer_store(v, rsrc(base), at // 2)


def _ld_bf_vec(base, at, vec):
    """``vec`` bf16 of ``base`` at element ``at`` (a multiple of ``vec``) -> f32 list."""
    return _bf_unpack(_ld_words(base, at, vec // 2), vec)


def _st_f32(vs, dst, vec):
    """Store ``vec`` f32 values to LDS ``dst`` (16 B vectors)."""
    for i in range_constexpr(vec // 4):
        fx.ptr_store(
            fx.Vector.from_elements(vs[4 * i : 4 * i + 4], fx.Float32), dst + 4 * i
        )


def slice_pend(c, t, col0, cc0, vec):
    """The item's ``vec`` owed-post values: bf16 ``pend`` (K1) or the FFN seam's f32
    ``pend_lds`` rows at token t, columns cc0 .."""
    if const_expr(c.get("pend_lds") is None):
        return _ld_bf_vec(c["args"]["pend"], t * HIDDEN + col0, vec)
    pl = c["pend_lds"] + (t * COLS + cc0)
    out = []
    for i in range_constexpr(vec // 4):
        p = fx.ptr_load(pl + 4 * i, result_type=fx.Vector.make_type(4, fx.Float32))
        out += [p[0], p[1], p[2], p[3]]
    for i in range_constexpr(vec % 4):
        out.append(fx.ptr_load(pl + (vec // 4) * 4 + i))
    return out


def slice_loads(c, c0, v, vec, pend=True):
    """Item v's loads of ``stage_slice`` (v clamped into the step's): ``vec`` columns of
    one (token, stream) a thread, 16 B a stream row at vec 8. With ``pend`` the owed post
    rides in the same batch as the rest; a prefetch ahead of the wait that fills
    ``pend_lds`` passes ``pend=False``."""
    a = c["args"]
    t, o, col0 = slice_at(c0, v, vec)
    if const_expr(vec == 1):
        # scalar per-column path (the owed post stays in slice_row)
        if const_expr(not c.get("fold", True)):
            return (ld_bf(a["res_in"], (t * HC + o) * HIDDEN + col0),)
        r = [ld_bf(a["res_in"], (t * HC + h) * HIDDEN + col0) for h in range(HC)]
        cm = [ld_f32(a["comb_in"], (t * HC + h) * HC + o) for h in range(HC)]
        return r, cm, ld_f32(a["post_in"], t * HC + o)
    if const_expr(not c.get("fold", True)):
        return (_ld_words(a["res_in"], (t * HC + o) * HIDDEN + col0, vec // 2),)
    r = [
        _ld_words(a["res_in"], (t * HC + h) * HIDDEN + col0, vec // 2)
        for h in range(HC)
    ]
    cm = [ld_f32(a["comb_in"], (t * HC + h) * HC + o) for h in range(HC)]
    post = ld_f32(a["post_in"], t * HC + o)
    if pend:
        return r, cm, post, slice_pend(c, t, col0, col0 - c0, vec)
    return r, cm, post


def slice_row(c, c0, v, got, vec):
    """Item v of ``stage_slice``'s R_new from ``slice_loads``' values."""
    a = c["args"]
    t, o, col0 = slice_at(c0, v, vec)
    if const_expr(vec == 1):
        # scalar per-column path
        if const_expr(not c.get("fold", True)):
            vv = got[0]
        else:
            r, cm, post = got
            vv = post * pend_value(c, t, col0, col0 - c0) + (r[0] * cm[0])
            for h in range_constexpr(1, HC - 1):
                vv = vv + cm[h] * r[h]
            if const_expr(c.get("sgl", False)):
                vv = bf16_round(vv + cm[HC - 1] * r[HC - 1])
            else:
                vv = bf16_round(fma(cm[HC - 1], r[HC - 1], vv))
        bo.buffer_store(
            vv.to(fx.BFloat16),
            rsrc(a["res_out"]),
            (t * HC + o) * HIDDEN + col0,
        )
        fx.ptr_store(vv, c["rl"] + (t * RL_ROW + o * COLS + col0 - c0))
        return
    if const_expr(not c.get("fold", True)):
        words = got[0]
        vs = _bf_unpack(words, vec)
        _st_words(words, a["res_out"], (t * HC + o) * HIDDEN + col0)
        _st_f32(vs, c["rl"] + (t * RL_ROW + o * COLS + col0 - c0), vec)
        return
    rw, cm, post = got[0], got[1], got[2]
    # a prefetched batch (``pend=False``) loads the owed post here, after the wait
    pend = got[3] if len(got) > 3 else slice_pend(c, t, col0, col0 - c0, vec)
    r = [_bf_unpack(rw[h], vec) for h in range(HC)]
    vs = []
    for j in range_constexpr(vec):
        # aiter's mhc_fused_post_pre_delayed_rmsnorm order: ((post x + c0 r0) + c1 r1) + c2 r2, then fma(c3, r3, ..)
        v = post * pend[j] + (r[0][j] * cm[0])
        for h in range_constexpr(1, HC - 1):
            v = v + cm[h] * r[h][j]
        # bf16 R_new feeds the collapse, the sums of squares and the mix projection (no fma, as Triton)
        if const_expr(c.get("sgl", False)):
            v = bf16_round(v + cm[HC - 1] * r[HC - 1][j])
        else:
            v = bf16_round(fma(cm[HC - 1], r[HC - 1][j], v))
        vs.append(v)
    words = [
        bf16_pair(vs[2 * i], vs[2 * i + 1]).bitcast(fx.Int32)
        for i in range_constexpr(vec // 2)
    ]
    _st_words(words, a["res_out"], (t * HC + o) * HIDDEN + col0)
    _st_f32(vs, c["rl"] + (t * RL_ROW + o * COLS + col0 - c0), vec)


def slice_fn_loads(c, task):
    """Slice ``task``'s f32 mix weights (they wait on nothing), fn in full fp32 as
    SGLang's boundary kernel (an IEEE fp32 dot) applies it."""
    tid, a, c0 = c["tid"], c["args"], task * COLS
    out = []
    for i in range_constexpr((MIX * KT + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, MIX * KT - 1)
        j = e // KT
        o = (e % KT) // COLS
        out.append(ld_f32(a["hc_fn"], j * K_MIX + o * HIDDEN + c0 + e % COLS))
    return out


def slice_items(s):
    """Items a slice task's ``batched_rounds`` covers with ``slice_vec(s)`` columns each."""
    vec = slice_vec(s)
    return (s * KT if vec == 1 else s * HC * (COLS // vec)), vec


def slice_prefetch(c, task):
    """Issue slice ``task``'s first loads, its rows' first batch and its mix weights,
    ahead of a wait they do not depend on (the FFN seam's attention partials)."""
    c0 = task * COLS
    nitem, vec = slice_items(c["S"])
    first = first_rounds(
        c["tid"], nitem, lambda v: slice_loads(c, c0, v, vec, pend=False)
    )
    return first, slice_fn_loads(c, task)


@flyc.jit
def stage_slice(c, task, pre=None):
    """Compute R_new, the layer input and the partial projections of columns 32 task ..
    +32 (``pre``: ``slice_prefetch``'s loads)."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rl, fl = c["rl"], c["fl"]
    c0 = task * COLS
    nitem, vec = slice_items(s)
    first, fn = (None, slice_fn_loads(c, task)) if pre is None else pre
    batched_rounds(
        tid,
        nitem,
        lambda v: slice_loads(c, c0, v, vec),
        lambda v, got: slice_row(c, c0, v, got, vec),
        first=first,
    )
    for i in range_constexpr(len(fn)):
        e = tid + THREADS * i
        if e < MIX * KT:
            j = e // KT
            o = (e % KT) // COLS
            fx.ptr_store(fn[i], fl + (j * RL_ROW + o * COLS + e % COLS))
    lds_barrier()
    # layer input: bf16 R_new times pre, products rounded, summed in order (as the Triton collapse)
    for pas in range_constexpr(0, s * COLS // 2, THREADS):
        slice_input(c, task, plus(pas, tid))
    # sum of squares: token t on wave t % WAVES, two columns a lane
    for t in range_constexpr(s):
        if wave == t % WAVES:
            x0 = fx.ptr_load(rl + (t * RL_ROW + 2 * lane))
            x1 = fx.ptr_load(rl + (t * RL_ROW + 2 * lane + 1))
            sq = butterfly(x0 * x0 + x1 * x1, (32, 16, 8, 4, 2, 1))
            if lane == 0:
                c["put"](c["pmix"], (task * s + t) * PART + MIX, sq)
    # mixes: fp32 MFMA 16x16x4, A = fn rows, B = R_new^T, a token tile at a time
    for t0, n in token_tiles(s):
        slice_mix(c, task, t0, n)


@flyc.jit
def slice_mix(c, task, t0, n):
    """The mix projection partials of tokens t0 .. t0 + n (``stage_slice``)."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rl, fl, red = c["rl"], c["fl"], c["red"]
    tok = plus(t0, fx.min(lane % 16, n - 1))
    kw = KT // WAVES
    cs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    for kk in range_constexpr(kw // 4):
        colk = wave * kw + lane // 16 + 4 * kk
        b = fx.ptr_load(rl + (tok * RL_ROW + colk))
        for h in range_constexpr(2):
            row = h * 16 + lane % 16
            av = fx.ptr_load(fl + (fx.min(row, MIX - 1) * RL_ROW + colk))
            av = (row < MIX).select(av, fx.Float32(0.0))
            ops = rocdl._split_mfma_operands([av, b, cs[h], 0, 0, 0])
            cs[h] = fx.Vector(rocdl.mfma_f32_16x16x4f32(T.vec(4, T.f32), *ops).result)
    for h in range_constexpr(2):
        fx.ptr_store(cs[h], red + ((wave * 2 + h) * 64 + lane) * 4)
    lds_barrier()
    if tid < MIX * n:
        tl = tid // MIX
        t = plus(t0, tl)
        j = tid % MIX
        h = j // 16
        ln = 16 * ((j % 16) // 4) + tl
        tot = fx.Float32(0.0)
        for w in range_constexpr(WAVES):
            tot = tot + fx.ptr_load(red + (((w * 2 + h) * 64 + ln) * 4 + j % 4))
        c["put"](c["pmix"], (task * s + t) * PART + j, tot)
    lds_barrier()


# ---------------------------------------------------------------- gate
# comb[r][c] on lane COMB0 + 4 r + c, one DPP row: xor-butterfly sums, (e0 + e1) + (e2 + e3)
COMB0 = 16


def _row_sum(v):
    return butterfly(v, (1, 2))


def _col_sum(v):
    return butterfly(v, (4, 8))


def _row_max(v):
    return butterfly(v, (1, 2), fx.max)


@flyc.jit
def stage_gate(c, t):
    """Token t's slices, in slice order, -> post / comb / next pre."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    red = c["red"]
    a = c["args"]
    groups = SLICES // GATE_BLOCK
    if tid < groups * PART:
        g = tid // PART
        j = tid % PART
        vals = c["poll"](
            [
                (c["pmix"], ((g * GATE_BLOCK + k) * s + t) * PART + j, 1)
                for k in range(GATE_BLOCK)
            ]
        )
        acc = vals[0][0].bitcast(fx.Float32)
        for k in range_constexpr(1, GATE_BLOCK):
            acc = acc + vals[k][0].bitcast(fx.Float32)
        fx.ptr_store(acc, red + (g * PART + j))
    lds_barrier()
    if wave == 0:
        # lanes 0..7 pre and post, COMB0.. comb (the lanes between repeat 0..7)
        j = (lane < COMB0).select(
            lane % (2 * HC), fx.min(lane - (COMB0 - 2 * HC), MIX - 1)
        )
        mix = fx.ptr_load(red + j)
        sq = fx.ptr_load(red + MIX)
        for g in range_constexpr(1, groups):
            mix = mix + fx.ptr_load(red + (g * PART + j))
            sq = sq + fx.ptr_load(red + (g * PART + MIX))
        sc = [ld_f32(a["hc_scale"], i) for i in range(3)]
        base = ld_f32(a["hc_base"], j)
        # aiter's reduce: rstd = rsq(fma(sum, 1/K, eps)), then each gate fma(mix rstd, scale, base)
        v = mix * hw_rsq(fma(sq, fx.Float32(1.0 / K_MIX), fx.Float32(EPS)))
        if lane < HC:
            pre = sigmoid(fma(v, sc[0], base))
            bo.buffer_store(pre + fx.Float32(HC_EPS), rsrc(a["pre_out"]), t * HC + lane)
        if (lane >= HC) & (lane < 2 * HC):
            post = sigmoid(fma(v, sc[1], base))
            bo.buffer_store(
                post * fx.Float32(POST_MULT), rsrc(a["post_out"]), t * HC + lane - HC
            )
        cv = fma(v, sc[2], base)
        # Triton's exp: exp2 of (x - max) log2(e)
        cv = hw_exp2((cv - _row_max(cv)) * fx.Float32(LOG2E))
        # fast_dividef is x rcp(y); its first "+ eps" contracts into the fma
        cv = fma(cv, hw_rcp(_row_sum(cv)), fx.Float32(HC_EPS))
        cv = cv * hw_rcp(_col_sum(cv) + fx.Float32(HC_EPS))
        # The 19 Sinkhorn rounds are a serial dependency chain: a runtime loop keeps
        # ~300 instructions out of the cold K1/K2 code with no extra registers.
        it = fx.Int32(0)
        while it < fx.Int32(SINKHORN - 1):
            cv = cv * hw_rcp(_row_sum(cv) + fx.Float32(HC_EPS))
            cv = cv * hw_rcp(_col_sum(cv) + fx.Float32(HC_EPS))
            it = it + fx.Int32(1)
        if (lane >= COMB0) & (lane < COMB0 + HC * HC):
            bo.buffer_store(cv, rsrc(a["comb_out"]), t * HC * HC + lane - COMB0)
    lds_barrier()


# ---------------------------------------------------------------- norm
@flyc.jit
def stage_norm(c, t, store):
    """Token t's RMSNorm: bf16((x rstd) w), handed to ``store``. ``sgl``: SGLang's
    rmsnorm_fake_quant_row bit for bit, its 256-thread reduction tree (three 8-column
    chunks a thread, 2048 apart) and rstd = 1 / sqrt_rn(sum / H + eps); else rstd =
    rsq(fma(sum, 1/H, eps)). Threads 256 .. mirror thread 255, their stores masked."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a = c["args"]
    tt = fx.min(tid, 255)
    mine = tid < 256
    cols = [tt * 8 + 2048 * ch for ch in range(3)]
    at = [fx.min(cols[ch], HIDDEN - 8) for ch in range(3)]
    # the norm weights first: they do not wait on the LIN rows.  One 16 B vec4i32 load
    # a chunk (8 bf16), not 8 scalar ushort loads.
    wts = [_ld_bf_vec(a["norm_w"], at[ch], 8) for ch in range(3)]
    # chunk 2 (4096 .. 5119) belongs to tt < 128: the other threads re-poll their own
    # chunk-0 pairs (a cache hit) instead of all piling onto the clamped 5112..5119 line
    pat = [at[0], at[1], (cols[2] < HIDDEN).select(at[2], at[0])]
    # two pairs (16 B) a spec: half a chunk's 8 values
    words = c["poll"](
        [
            (c["lin"], (t * HIDDEN + pat[ch]) // 2 + 2 * k, 2)
            for ch in range_constexpr(3)
            for k in range_constexpr(2)
        ]
    )
    vals = [
        words[2 * ch + k][j]
        for ch in range_constexpr(3)
        for k in range_constexpr(2)
        for j in range_constexpr(2)
    ]
    xs = []
    for ch in range_constexpr(3):
        v = []
        for k in range_constexpr(4):
            v += [bf_lo(vals[4 * ch + k]), bf_hi(vals[4 * ch + k])]
        xs.append([(cols[ch] < HIDDEN).select(x, fx.Float32(0.0)) for x in v])
    sgl = c.get("sgl", False)
    if const_expr(sgl):
        # SGLang's rmsnorm_fake_quant_row reduction tree, step for step
        e = [
            fma(xs[2][j], xs[2][j], fma(xs[0][j], xs[0][j], xs[1][j] * xs[1][j]))
            for j in range(8)
        ]
        acc = ((e[0] + e[2]) + (e[4] + e[6])) + ((e[1] + e[3]) + (e[5] + e[7]))
        acc = butterfly(acc, (8, 4, 2, 1, 16, 32))
    else:
        acc = fx.Float32(0.0)
        for ch in range_constexpr(3):
            for x in xs[ch]:
                acc = acc + x * x
        acc = butterfly(acc, (1, 2, 4, 8, 16, 32))
    if (lane == 0) & mine:
        fx.ptr_store(acc, red + wave)
    lds_barrier()
    if const_expr(sgl):
        # rstd = 1 / sqrt_rn(sum / K + eps), IEEE division and sqrt
        tot = butterfly(fx.ptr_load(red + lane % 4), (2, 1))
        var = tot / fx.Float32(float(HIDDEN)) + fx.Float32(EPS)
        r = fx.Float32(1.0) / fmath.sqrt(var)
    else:
        tot = butterfly(fx.ptr_load(red + lane % 4), (1, 2))
        r = hw_rsq(fma(tot, fx.Float32(1.0 / HIDDEN), fx.Float32(EPS)))
    for ch in range_constexpr(3):
        ys = [bf16_round((xs[ch][j] * r) * wts[ch][j]) for j in range(8)]
        store(t, at[ch], ys, mine & (cols[ch] < HIDDEN))
    # no trailing barrier: every caller opens the next stage (publish_x8 / run_ffn's
    # norm publish / the next token's own red store) with a workgroup lds_barrier


# ---------------------------------------------------------------- reduce
@flyc.jit
def stage_reduce(c, task):
    """Sum the TP ranks' attention partials at this slice's 32 columns in rank order into ``pend_lds``."""
    s, tid = c["S"], c["tid"]
    for pas in range_constexpr(0, s * COLS // 2, THREADS):
        reduce_attn_pair(c, task, plus(pas, tid))
    lds_barrier()


@flyc.jit
def reduce_attn_pair(c, task, idx):
    """Thread ``idx``'s column pair of token idx / 16 (``stage_reduce``)."""
    s = c["S"]
    c0 = task * COLS
    # read before the dynamic branch: a method call on c inside one carries c
    sent = c.get("sent_attn", False)
    self_region = c.get("attn_self")
    atts = c.get("atts")
    attn_off = c.get("attn_off", 0)
    dump = c.get("attn_dump", False)
    rank = c["rank"]
    if idx < s * COLS // 2:
        t = idx // (COLS // 2)
        col = c0 + 2 * (idx % (COLS // 2))
        if const_expr(sent):
            # TP2 K2: plain 4 B sentinel words (half the peer bytes, no tags); the peer
            # partial (source 1 - rank) is in this rank's ``atts`` peer region, this
            # rank's own in local ``attn_self``; poll both off SENT, then re-arm.
            pi = fx.Int32(sent_ix(1 - rank, col, t, s, HIDDEN))
            li = fx.Int32(attn_self_pair(t, col))

            def load_all():
                pw = fx.Int32(
                    bo.buffer_load(
                        rsrc(atts.value),
                        pi,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CM_SYS,
                    )
                )
                sw = fx.Int32(
                    bo.buffer_load(
                        rsrc(self_region.value),
                        li,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                return fx.Vector.from_elements([pw, sw], fx.Int32)

            v = _spin(
                load_all,
                lambda w: (w[0] == fx.Int32(SENT)) | (w[1] == fx.Int32(SENT)),
            )
            rearm_sent(atts, [pi])
            rearm_sent(self_region, [li])
            lo_w = (rank == 0).select(v[1], v[0])
            hi_w = (rank == 0).select(v[0], v[1])
            acc0, acc1 = bf2_f32(lo_w)
            p0, p1 = bf2_f32(hi_w)
            acc0 = acc0 + p0
            acc1 = acc1 + p1
            if const_expr(dump):
                # the consumed words, [source rank][token][pair] as a TP4 K2 leaves its
                # pushes; read back by the kernel checks after the launch
                dst = preg(c["sym"], attn_off, "attn")
                c["put_words"](dst, attn_region_pair(0, t, s, col), [lo_w])
                c["put_words"](dst, attn_region_pair(1, t, s, col), [hi_w])
        else:
            own = preg(c["sym"], attn_off, "attn")
            acc0, acc1 = sum_partials(
                c["poll"],
                own,
                lambda src: attn_region_pair(src, t, s, col),
                c["d"].tp,
            )
        lds = c["pend_lds"] + (t * COLS + col - c0)
        fx.ptr_store(bf16_round(acc0), lds)
        fx.ptr_store(bf16_round(acc1), lds + 1)


@flyc.jit
def stage_push(c, task, part):
    """Push this rank's attention partial at this slice's 32 columns to every rank's ATTN region."""
    s, tid, tp = c["S"], c["tid"], c["d"].tp
    for pas in range_constexpr(0, s * COLS // 2, THREADS):
        idx = plus(pas, tid)
        if idx < s * COLS // 2:
            t = idx // (COLS // 2)
            col = task * COLS + 2 * (idx % (COLS // 2))
            w = bo.buffer_load(
                rsrc(part), (t * HIDDEN + col) // 2, vec_width=1, dtype=T.i32
            )
            pair = attn_region_pair(c["rank"], t, s, col)
            for p in range_constexpr(tp):
                c["put_words"](
                    preg(c["peer_addr"](p), c["attn_off"], "attn"), pair, [w]
                )
