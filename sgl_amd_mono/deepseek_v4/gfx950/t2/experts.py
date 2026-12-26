# SPDX-License-Identifier: Apache-2.0
"""The experts of the two-request template: the FFN of 14 rows (``t2/post_ffn.py``: the router, these
experts and the TP8 sum in one launch) and the draft's at 12 rows (``t2/draft_ffn.py``).

- the picks come from LDS (``ids`` / ``wts`` filled from the router's table before ``build_route``) and
  the launch tag from the launch's epoch (``c["tag0"]``);
- every wait is ``common.sync._spin`` under the launch's guard;
- ``DOWN_CTAS``: the down phase on CTAs < 224 only, 32 hidden rows each (``h0 = 32 b``): the two-shot sum works
  on 32-column blocks; ``combine_ow`` puts each row's 32 words in LDS for it.

Given x [S, 7168] bf16 and the top-k (ids, weights) stock hands aiter.fused_moe
(7 picks a row, the shared expert fused as expert 384, MXFP4 weights), write
this rank's partial sum [S, 7168] bf16, with stock's numerics (A8W4: x and the
SwiGLU output quantized to MXFP8 by ceil_pow2(amax / 448), the intermediate
rounded to bf16 first; route = bf16(down x weight), summed per row).

One launch, 256 CTAs x 512 threads (one a CU):

1. route + xq: every CTA builds the route table in LDS (the union U of the
   picked experts, ascending, each expert's picks sorted by row); CTAs 0 .. S-1
   quantize one row of x to MXFP8; one grid barrier (a monotonic counter).
2. gate_up: tasks (expert of U, group of 32 intermediate columns) = 64 w13
   rows, round-robin over the CTAs; a wave takes 7 of the 56 K steps of all four
   16-row tiles, the expert's picks ride the MFMA's 16 columns; the CTA sums the
   waves in LDS, applies the clamped SiLU-mul, rounds to bf16, requantizes the
   group to MXFP8 and stores it (MID). The next task's weights are prefetched
   while this one computes, step by step as the MFMAs free their registers,
   with x in LDS so the B operands do not queue behind the weight loads.
3. down: CTA b owns a range of hidden rows (28) for every expert of U. There
   is no second barrier: MID is stored as (word, launch tag) pairs and read
   speculatively, the w2 operands one expert ahead; each pick's rows land in
   LDS and every row's 7 picks are combined in top-k order into ``out``.

A build chooses the rows ``S`` and the picks ``P`` (``post_ffn.options``,
``draft_ffn.options``); nothing else of the experts varies.
"""

# no ``from __future__ import annotations``: FlyDSL reads the LDS struct's annotations as types

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.mx import (
    FP4,
    FP8,
    clamp_fp8,
    code_ceil,
    mfma_scaled,
    rcp_pow2,
)
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    ballot,
    bf16_pair,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    fp8_pack4,
    hw_exp2,
    hw_rcp,
    lane_gather,
    popcount,
    rsrc,
)
from sgl_amd_mono.common.plan import kernel_sources
from sgl_amd_mono.common.sync import _spin

try:  # newer sgl_amd_mono keeps ``traced`` in each model's own ops module
    from sgl_amd_mono.common.ops import traced
except ImportError:  # pragma: no cover
    from flydsl.compiler.ast_rewriter import ASTRewriter

    def traced(fn):
        return ASTRewriter.transform(fn)


# ---------------------------------------------------------------- shapes (TP8 rank)
HIDDEN = 7168
INTER = 384  # a routed expert's intermediate width on a rank
EXPERTS = 385  # 384 routed + the shared expert (384), fused by stock
PICKS = 7  # a row's picks: top-6 + shared
LIMIT = 10.0  # swiglu_limit
LOG2E = 1.4426950408889634
K1 = HIDDEN // 128  # gate_up K steps (56)
K2 = INTER // 128  # down K steps (3)
GROUPS = INTER // 32  # MXFP8 groups of the intermediate (12)
GX = HIDDEN // 32  # MXFP8 groups of x (224)
W13_ROWS = 2 * INTER  # gate / up interleaved by 16 rows
W13_EDW = W13_ROWS * HIDDEN // 8  # an expert's w13 dwords
W2_EDW = HIDDEN * INTER // 8  # an expert's w2 dwords
W13S_BLK = GX * 32 // 4  # dwords of a 32-row block of w13 scales
W2S_COLS = 16  # 12 real scale columns padded to 8 (e8m0_shuffle)
W2S_BLK = W2S_COLS * 32 // 4
X8_DW = HIDDEN // 4
MID_DW = INTER // 4
MID_LDS = MID_DW + 4  # a pick's MID row in LDS, padded 16 B against bank conflicts

BLOCKS = 256
THREADS = 512
WAVES = THREADS // 64
KS = K1 // WAVES  # gate_up K steps a wave (7)
ROWS_D = HIDDEN // BLOCKS  # hidden rows a CTA in the down phase (28)
ROWS_MAX = 48  # ... at most (default), once balanced against the CTA's gate_up tasks (bal; opt rmax)
assert K1 % WAVES == 0 and HIDDEN % BLOCKS == 0 and 16 < ROWS_D <= 32

SOURCES = kernel_sources(__name__)


def cdiv(a, b):
    return -(-a // b)


# ---------------------------------------------------------------- memory helpers
def gld(addr, off, n=4, cm=0):
    """``n`` i32 words at word offset ``off`` of the buffer at ``addr``."""
    v = bo.buffer_load(rsrc(addr), off, vec_width=n, dtype=T.i32, cache_modifier=cm)
    return fx.Vector(v) if n > 1 else fx.Int32(v)


def gst(addr, off, v, cm=0):
    bo.buffer_store(v, rsrc(addr), off, cache_modifier=cm)


def lw(ptr):
    """An LDS word."""
    return fx.ptr_load(ptr)


def lf(ptr):
    """An LDS word as f32."""
    return fx.ptr_load(ptr).bitcast(fx.Float32)


def lv4(ptr):
    return fx.Vector(fx.ptr_load(ptr, result_type=fx.Vector.make_type(4, fx.Int32)))


def b_offs(c, j):
    """Word offsets in a K step (32 words = 128 FP8) of a lane's two 16-byte operand halves:
    V4.1's split halves (bytes 16 j and 64 + 16 j: the f8f6f4 MFMA's 8-VGPR K order)."""
    return 4 * j, 16 + 4 * j


def b_operand(lo, hi):
    """A lane's MXFP8 MFMA operand of a K step: bytes 16 j .. and 64 + 16 j .. of the step."""
    return fx.Vector.from_elements(
        [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
    )


def lane_prefix(v, lane):
    """The wave's inclusive prefix sum of v, lanes ascending."""
    incl = v
    for d in (1, 2, 4, 8, 16, 32):
        moved = lane_gather(incl, fx.max(lane - d, 0))
        incl = incl + (lane >= d).select(moved, fx.Int32(0))
    return incl


def mx8_code(amax):
    """Stock's MXFP8 scale code: aiter fused_dynamic_mx_quant RoundUp, ceil_pow2(amax / 448)."""
    return code_ceil(fx.max(amax, fx.Float32(1e-10)) * fx.Float32(1.0 / 448.0))


def silu_mul(g, u):
    """aiter's clamped silu(gate) * up (act = silu, swiglu_limit), f32."""
    gc = fx.min(g, fx.Float32(LIMIT))
    uc = fx.max(fx.min(u, fx.Float32(LIMIT)), fx.Float32(-LIMIT))
    sig = hw_rcp(fx.Float32(1.0) + hw_exp2(gc * fx.Float32(-LOG2E)))
    return gc * sig * uc


# ---------------------------------------------------------------- LDS layout
RED_WORDS = WAVES * 4 * 64 * 4  # ug: four tiles' partial C a wave, a column tile


XL_ROW = X8_DW + 4  # an MXFP8 x row in LDS (xlds), padded 16 B


def lds_layout(S):
    P = S * PICKS
    maxu = min(P, EXPERTS)
    off = 0
    out = {}

    def put(name, n, align=4):
        nonlocal off
        off = cdiv(off, align) * align
        out[name] = off
        off += n

    put("mask", EXPERTS)
    put("slot", EXPERTS)
    put("uexp", maxu)
    put("ufirst", maxu + 1)
    put("order", P)
    put("ids", P)
    put("wts", P)
    put("wsum", 2 * WAVES)
    put("misc", 4)
    put("pbad", P)  # dl: the launch tag where a pick's MID was not complete when staged
    # no launch reads or writes vmap and vinfo: they stay so that the blocks after them keep the offsets of the
    # build that was measured
    put("vmap", 2 * maxu)
    put("vinfo", 4)
    red = RED_WORDS * cdiv(S, 16)
    red += (
        S * XL_ROW + S * GX
    )  # the MXFP8 x of every row next to RED for the gate_up phase
    midl = P * MID_LDS
    midsl = P * GROUPS
    contrib = P * ROWS_MAX
    stage = max(red, midl + midsl + contrib)
    # at least 81 KB, so a CU never holds two CTAs (the grid is one CTA a CU)
    stage = max(stage, (81 * 1024) // 4 - off - 64)
    put("stage", stage, align=64)
    out["red"] = out["stage"]
    out["xl"] = out["stage"] + RED_WORDS * cdiv(S, 16)
    out["xsl"] = out["xl"] + S * XL_ROW
    out["midl"] = out["stage"]
    out["midsl"] = out["stage"] + midl
    out["contrib"] = out["stage"] + midl + midsl
    return out, cdiv(off, 64) * 64


def scratch_layout(S):
    """Byte offsets of the launch's global scratch. A launch reads and writes two blocks of it: ``midp``, MID as
    (word, launch tag) pairs, so that the down phase needs no grid barrier, and ``midsp``, its scales' pairs. No
    launch reads or writes the other seven: they stay so that these two, and what a launch lays out after this
    scratch, keep the offsets of the build that was measured."""
    P = S * PICKS
    out, off = {}, 0
    for name, n in (
        ("ctr", 256),
        ("x8", S * HIDDEN),
        ("x8s", S * GX * 4),
        ("mid", P * INTER),
        ("mids", P * GROUPS * 4),
        ("midp", P * MID_DW * 8),
        ("midsp", P * GROUPS * 8),
        ("prof", BLOCKS * 8 * 8),
        ("gflag", min(P, EXPERTS) * GROUPS * 4),
    ):
        out[name] = off
        off += cdiv(n, 256) * 256
    return out, off


# ---------------------------------------------------------------- phase 1: route, xq
@traced
def build_route(c):
    """The union U of the picked experts in LDS: uexp[slot], ufirst[slot] (its picks
    order[ufirst .. ufirst + count], rows ascending), n_u at misc[0]."""
    tid, lane, wave, L = c["tid"], c["lane"], c["wave"], c["L"]
    P = c["P"]
    # the picks are in LDS already (the router's table); the tag is the launch's
    for i in range_constexpr(cdiv(EXPERTS, THREADS)):
        idx = tid + THREADS * i
        if idx < EXPERTS:
            fx.ptr_store(fx.Int32(0), L["mask"] + idx)
    gpu.barrier()
    if tid < P:
        e = lw(L["ids"] + tid)
        fx.llvm.atomic_or(
            L["mask"] + e, fx.Int32(1) << (tid // PICKS), syncscope="workgroup"
        )
    gpu.barrier()
    ec = fx.min(tid, EXPERTS - 1)
    m = (tid < EXPERTS).select(lw(L["mask"] + ec), fx.Int32(0))
    cnt = popcount(m)
    nz = (cnt != 0).select(fx.Int32(1), fx.Int32(0))
    inz = lane_prefix(nz, lane)
    icnt = lane_prefix(cnt, lane)
    if lane == 63:
        fx.ptr_store(inz, L["wsum"] + wave * 2)
        fx.ptr_store(icnt, L["wsum"] + wave * 2 + 1)
    gpu.barrier()
    bnz = fx.Int32(0)
    bcnt = fx.Int32(0)
    tnz = fx.Int32(0)
    for w in range_constexpr(WAVES):
        vnz = lw(L["wsum"] + 2 * w)
        vc = lw(L["wsum"] + 2 * w + 1)
        below = wave > w
        bnz = bnz + below.select(vnz, fx.Int32(0))
        bcnt = bcnt + below.select(vc, fx.Int32(0))
        tnz = tnz + vnz
    slot = bnz + inz - nz
    first = bcnt + icnt - cnt
    if (tid < EXPERTS) & (cnt != 0):
        fx.ptr_store(slot, L["slot"] + ec)
        fx.ptr_store(ec, L["uexp"] + slot)
        fx.ptr_store(first, L["ufirst"] + slot)
    if tid == 0:
        fx.ptr_store(fx.Int32(P), L["ufirst"] + tnz)
        fx.ptr_store(tnz, L["misc"])
    gpu.barrier()
    if tid < P:
        e = lw(L["ids"] + tid)
        t = tid // PICKS
        mm = lw(L["mask"] + e)
        rank = popcount(mm & ((fx.Int32(1) << t) - 1))
        pos = lw(L["ufirst"] + lw(L["slot"] + e)) + rank
        fx.ptr_store(tid, L["order"] + pos)
    if tid == 0:
        fx.ptr_store(
            c["tag0"], L["misc"] + 1
        )  # the launch's tag ((ep << 1) | 1, never 0)
    if tid == 0:
        fx.ptr_store(fx.Int32(0), L["misc"] + 3)  # dl: no stale pick staged yet
    gpu.barrier()


@traced
def grid_release(c):
    """This CTA's stores (device scope, CM_DEV) done: before arriving at a grid barrier.
    A wave's vmcnt counts its loads too, so call it before issuing a prefetch."""
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()


# ---------------------------------------------------------------- phase 2: gate_up
def ug_loads(c, e, g, live=None):
    """This wave's w13 operands of task (e, g): 4 tiles x 7 K steps, and their scale words.
    ``live`` false: every lane loads word 0 instead (one line, no control flow)."""
    lane, wave, a = c["lane"], c["wave"], c["args"]
    st0 = wave * KS

    def at(o):
        return o if live is None else live.select(o, fx.Int32(0))

    # scales first, then the tiles step by step: the order the MFMAs consume them
    sbase = (e * (W13_ROWS // 32) + 2 * g) * W13S_BLK + (st0 // 2) * 64 + lane
    sw = [
        [gld(a["w13s"], at(sbase + b * W13S_BLK + p * 64), 1, CM_NT) for p in range(4)]
        for b in range(2)
    ]
    base = e * W13_EDW + st0 * 256 + lane * 4
    av = [[None] * KS for _ in range(4)]
    for s in range(KS):
        for i in range(4):
            av[i][s] = gld(
                a["w13"], at(base + (4 * g + i) * (2 * HIDDEN) + s * 256), 4, CM_NT
            )
    return av, sw


@traced
def ug_epilogue(c, g, first, count):
    """Thread (pick p, column cc of the group): sum the waves, silu-mul, MXFP8 into MID."""
    tid, lane, L = c["tid"], c["lane"], c["L"]
    p = tid // 32
    cc = tid % 32
    hp = cc // 16
    r = cc % 16
    src = 16 * (r // 4) + p
    q = r % 4
    red = c["red"]
    gv = fx.Float32(0.0)
    uv = fx.Float32(0.0)
    for w in range_constexpr(WAVES):
        gv = gv + lf(red + ((w * 4 + 2 * hp) * 64 + src) * 4 + q)
        uv = uv + lf(red + ((w * 4 + 2 * hp + 1) * 64 + src) * 4 + q)
    v = bf16_round(silu_mul(gv, uv))
    amax = butterfly(abs(v), (1, 2, 4, 8, 16), fx.max)
    code = mx8_code(amax)
    q8 = clamp_fp8(v * rcp_pow2(code))
    nb = [
        lane_gather(q8.bitcast(fx.Int32), fx.min(lane + k, 63)).bitcast(fx.Float32)
        for k in (1, 2, 3)
    ]
    word = fp8_pack4(q8, *nb)
    col = p
    pick = lw(L["order"] + first + fx.min(col, count - 1))
    live = col < count
    tag = c["tag"]
    if live & (cc % 4 == 0):
        gst(
            c["midp"],
            (pick * MID_DW + g * 8 + cc // 4) * 2,
            fx.Vector.from_elements([word, tag], fx.Int32),
            CM_DEV,
        )
    if live & (cc == 0):
        gst(
            c["midsp"],
            (pick * GROUPS + g) * 2,
            fx.Vector.from_elements([code, tag], fx.Int32),
            CM_DEV,
        )
    return word, code, pick, live


# ---------------------------------------------------------------- phase 3: down


def down_lane_rows(c):
    """This lane's w2 rows of the CTA's TD tiles: (A word offset, scale word offset, scale shift);
    a lane past the CTA's rows repeats its last row (no extra HBM traffic)."""
    lane = c["lane"]
    j, r = lane // 16, lane % 16
    h0, nrows = c["h0"], c["nrows"]
    out = []
    for t in range(c["TD"]):
        # a lane past the CTA's rows (or a tile past them) repeats its last row, never past 7167
        h = fx.min(h0 + fx.min(r + 16 * t, fx.max(nrows - 1, 0)), fx.Int32(HIDDEN - 1))
        aoff = (h // 16) * (16 * INTER // 8) + (j * 16 + h % 16) * 4
        soff = (h // 32) * W2S_BLK + j * 16 + h % 16
        out.append((aoff, soff, ((h // 16) % 2) * 8))
    return out


def down_loads(c, e, rows, live=None):
    a = c["args"]
    td = len(rows)

    def at(o):
        return o if live is None else live.select(o, fx.Int32(0))

    sw = [
        [
            gld(
                a["w2s"],
                at(e * (HIDDEN // 32) * W2S_BLK + rows[t][1] + c8 * 64),
                1,
                CM_NT,
            )
            for c8 in range(2)
        ]
        for t in range(td)
    ]
    av = [
        [
            gld(a["w2"], at(e * W2_EDW + rows[t][0] + st * 256), 4, CM_NT)
            for st in range(K2)
        ]
        for t in range(td)
    ]
    return av, sw


@traced
def down_expert(c, u, av, sw, rows):
    lane, L = c["lane"], c["L"]
    j = lane // 16
    first = lw(L["ufirst"] + u)
    count = lw(L["ufirst"] + u + 1) - first
    for ct in range_constexpr(1):
        if count > ct * 16:
            col = lane % 16 + ct * 16
            pick = lw(L["order"] + first + fx.min(col, count - 1))
            mb = c["midl"] + pick * MID_LDS
            o0, o1 = b_offs(c, j)
            bv = [
                b_operand(lv4(mb + st * 32 + o0), lv4(mb + st * 32 + o1))
                for st in range(K2)
            ]
            bs = [lw(c["midsl"] + pick * GROUPS + st * 4 + j) for st in range(K2)]
            for t in range_constexpr(c["TD"]):
                down_tile(c, t, av, sw, bv, bs, rows, col, count, pick)


@traced
def down_tile(c, t, av, sw, bv, bs, rows, col, count, pick):
    """Down tile t (16 rows) of one expert's column tile: 3 K steps, results into CONTRIB."""
    j = c["lane"] // 16
    nrows = c["nrows"]
    if 16 * t < nrows:
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for st in range_constexpr(K2):
            sa = sw[t][st // 2] >> (rows[t][2] + 16 * (st % 2))
            acc = mfma_scaled(av[t][st], bv[st], acc, sa, bs[st], FP4, FP8)
        for q in range_constexpr(4):
            lr = 16 * t + 4 * j + q
            if (col < count) & (lr < nrows):
                fx.ptr_store(
                    acc[q].bitcast(fx.Int32), c["contrib"] + pick * c["CS"] + lr
                )


@traced
def combine_ow(c, ow):
    """``combine`` for the TP8 sum: each row's 32 columns (the CTA's block) as 16 bf16-pair words in LDS
    ``ow[t * 16 + i]`` (the same accumulation: each row's 7 picks in top-k order, stock's bf16 accumulate)."""
    tid, L, S = c["tid"], c["L"], c["S"]
    cs = c["CS"]
    half = cs // 2
    for i in range_constexpr(cdiv(S * half, THREADS)):
        idx = tid + THREADS * i
        t = idx // half
        pp = idx % half
        if idx < S * half:
            accs = []
            for d in range_constexpr(2):
                lr = 2 * pp + d
                acc = fx.Float32(0.0)
                for k in range_constexpr(PICKS):
                    v = lf(c["contrib"] + (t * PICKS + k) * cs + lr)
                    w = lf(L["wts"] + t * PICKS + k)
                    acc = bf16_round(acc + bf16_round(v * w))
                accs.append(acc)
            fx.ptr_store(
                bf16_pair(accs[0], accs[1]).bitcast(fx.Int32), ow + (t * 16 + pp)
            )


# ---------------------------------------------------------------- gate_up: a task's column tile


def ug_zero():
    z4 = fx.Vector.filled(4, 0, fx.Int32)
    return [[z4 for _ in range(KS)] for _ in range(4)], [
        [fx.Int32(0) for _ in range(4)] for _ in range(2)
    ]


def x_b_operands(c, tok, j, st0):
    """The picks' MXFP8 x of this wave's K slice, from LDS."""
    o0, o1 = b_offs(c, j)
    xb = c["L"]["xl"] + tok * XL_ROW + st0 * 32
    bv = [b_operand(lv4(xb + s * 32 + o0), lv4(xb + s * 32 + o1)) for s in range(KS)]
    bs = [lw(c["L"]["xsl"] + tok * GX + (st0 + s) * 4 + j) for s in range(KS)]
    return bv, bs


def ug_mfma(c, av, sw, tok):
    """One column tile of a task: this wave's 7 K steps x 4 tiles against the picks' x."""
    lane, wave = c["lane"], c["wave"]
    j = lane // 16
    st0 = wave * KS
    odd = (wave % 2) == 1
    bv, bs = x_b_operands(c, tok, j, st0)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
    for s in range_constexpr(KS):
        par = (wave + s) % 2
        for i in range_constexpr(4):
            word = odd.select(sw[i // 2][(s + 1) // 2], sw[i // 2][s // 2])
            sa = word >> (par * 16 + (i % 2) * 8)
            accs[i] = mfma_scaled(av[i][s], bv[s], accs[i], sa, bs[s], FP4, FP8)
    return accs


def red_store(c, accs):
    lane, wave = c["lane"], c["wave"]
    for i in range_constexpr(4):
        fx.ptr_store(
            accs[i].bitcast(fx.Int32),
            c["red"] + ((wave * 4 + i) * 64 + lane) * 4,
        )


# ---------------------------------------------------------------- v3: no barrier before the down phase
def mid_b_loads(c, pick, j):
    """A down B operand's tagged words: 3 K steps x (lo, hi) x 2 loads of 2 (word, tag) pairs, and the codes."""
    base = pick * MID_DW * 2
    oo = b_offs(c, j)

    def at(o):
        return o

    vs = []
    for st in range(K2):
        for h in range(2):
            w0 = base + (st * 32 + oo[h]) * 2
            vs.append(gld(c["midp"], at(w0), 4, CM_DEV))
            vs.append(gld(c["midp"], at(w0 + 4), 4, CM_DEV))
    cs = [
        gld(c["midsp"], at((pick * GROUPS + st * 4 + j) * 2), 2, CM_DEV)
        for st in range(K2)
    ]
    return vs, cs


def mid_b_pending(b, tag):
    vs, cs = b
    bad = vs[0][1] != tag
    for v in vs:
        bad = bad | (v[1] != tag) | (v[3] != tag)
    for cw in cs:
        bad = bad | (cw[1] != tag)
    return ballot(bad) != fx.Int64(0)


def mid_b_flat(b):
    """(vs, cs) of ``mid_b_loads`` as one Vector (a spin's state): 12 x 4 words, then 3 x 2."""
    vs, cs = b
    return fx.Vector.from_elements(
        [v[e] for v in vs for e in range(4)] + [w[e] for w in cs for e in range(2)],
        fx.Int32,
    )


def mid_b_unflat(f):
    vs = [
        fx.Vector.from_elements([f[4 * k + e] for e in range(4)], fx.Int32)
        for k in range(4 * K2)
    ]
    cs = [
        fx.Vector.from_elements([f[16 * K2 + 2 * k + e] for e in range(2)], fx.Int32)
        for k in range(K2)
    ]
    return vs, cs


def mid_b_spin(c, pick, j):
    """A pick's tagged MID words until every tag is this launch's: the guarded spin."""
    tag = c["tag"]
    f = _spin(
        lambda: mid_b_flat(mid_b_loads(c, pick, j)),
        lambda f: mid_b_pending(mid_b_unflat(f), tag),
        first=None,
    )
    return mid_b_unflat(f)


@traced
def mid_b_wait(c, pick, j):
    b = mid_b_spin(c, pick, j)
    vs, cs = b
    bv = [
        b_operand(
            fx.Vector.from_elements(
                [vs[st * 4][0], vs[st * 4][2], vs[st * 4 + 1][0], vs[st * 4 + 1][2]],
                fx.Int32,
            ),
            fx.Vector.from_elements(
                [
                    vs[st * 4 + 2][0],
                    vs[st * 4 + 2][2],
                    vs[st * 4 + 3][0],
                    vs[st * 4 + 3][2],
                ],
                fx.Int32,
            ),
        )
        for st in range(K2)
    ]
    bs = [cs[st][0] for st in range(K2)]
    return bv, bs


@traced
def down_expert_v3(c, u, av, sw, rows):
    lane, L = c["lane"], c["L"]
    j = lane // 16
    first = lw(L["ufirst"] + u)
    count = lw(L["ufirst"] + u + 1) - first
    for ct in range_constexpr(1):
        if count > ct * 16:
            col = lane % 16 + ct * 16
            pick = lw(L["order"] + first + fx.min(col, count - 1))
            bv, bs = mid_b_wait(c, pick, j)
            for t in range_constexpr(c["TD"]):
                down_tile(c, t, av, sw, bv, bs, rows, col, count, pick)


# ---------------------------------------------------------------- rolling prefetch (one column tile)
def ug_step_loads(c, e, g, s, live=None):
    """Step s of this wave's K slice of task (e, g): the four tiles' operands. ``live``
    false: every lane loads word 0 instead (one line, no control flow)."""
    lane, wave, a = c["lane"], c["wave"], c["args"]
    base = e * W13_EDW + wave * KS * 256 + lane * 4 + s * 256
    offs = [base + (4 * g + i) * (2 * HIDDEN) for i in range(4)]
    if live is not None:
        offs = [live.select(o, fx.Int32(0)) for o in offs]
    return [gld(a["w13"], o, 4, CM_NT) for o in offs]


def ug_scale_loads(c, e, g, live=None):
    lane, wave, a = c["lane"], c["wave"], c["args"]
    sbase = (e * (W13_ROWS // 32) + 2 * g) * W13S_BLK + (wave * KS // 2) * 64 + lane
    offs = [[sbase + b * W13S_BLK + p * 64 for p in range(4)] for b in range(2)]
    if live is not None:
        offs = [[live.select(o, fx.Int32(0)) for o in r] for r in offs]
    return [[gld(a["w13s"], o, 1, CM_NT) for o in r] for r in offs]


@traced
def ug_task_roll(c, task, cur, nt):
    """A gate_up task for one column tile, with the next task's loads issued step by
    step as this task's MFMAs free their registers (the CU never drains its queue)."""
    lane, wave, L = c["lane"], c["wave"], c["L"]
    u = task // GROUPS
    g = task % GROUPS
    first = lw(L["ufirst"] + u)
    count = lw(L["ufirst"] + u + 1) - first
    av, sw = cur
    has_next = task + BLOCKS < nt
    nt_ = fx.min(task + BLOCKS, nt - 1)
    ne = lw(L["uexp"] + nt_ // GROUPS)
    ng = nt_ % GROUPS
    j = lane // 16
    st0 = wave * KS
    odd = (wave % 2) == 1
    tok = lw(L["order"] + first + fx.min(lane % 16, count - 1)) // PICKS
    bv, bs = x_b_operands(c, tok, j, st0)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
    nsw = ug_scale_loads(c, ne, ng, has_next)
    nav = [[None] * KS for _ in range(4)]
    for s in range_constexpr(KS):
        par = (wave + s) % 2
        for i in range_constexpr(4):
            word = odd.select(sw[i // 2][(s + 1) // 2], sw[i // 2][s // 2])
            sa = word >> (par * 16 + (i % 2) * 8)
            accs[i] = mfma_scaled(av[i][s], bv[s], accs[i], sa, bs[s], FP4, FP8)
        step = ug_step_loads(c, ne, ng, s, has_next)
        for i in range_constexpr(4):
            nav[i][s] = step[i]
    red_store(c, accs)
    gpu.barrier()
    ug_epilogue(c, g, first, count)
    gpu.barrier()
    return nav, nsw


# ---------------------------------------------------------------- v5: v3 + an unblocked x barrier + B prefetch


@traced
def run_ffn_v5(c):
    bid, wave, L = c["bid"], c["wave"], c["L"]
    # x quantized into LDS by every CTA (x_start_local): no global MXFP8 x
    build_route(c)
    n_u = lw(L["misc"])
    nt = n_u * GROUPS
    grid_release(c)
    # waves 1..7 prefetch their part of the first task now; wave 0 polls the x barrier
    # first (its poll would otherwise queue behind its own prefetch: vmcnt returns in order)
    pre = ug_zero()
    need = x_rows_needed(c, nt)
    pre = x_start_local(c, nt, need, popcount(need) * GX <= XLOC_SLOTS * THREADS)
    c["tag"] = lw(L["misc"] + 1)
    # the last gate_up task peeled: the down phase's first loads go out between its
    # MFMAs and its epilogue (no gap in this CU's queue at the hand-over)
    ntask = (nt - bid + (BLOCKS - 1)) // BLOCKS
    last = bid + BLOCKS * (ntask - 1)
    for task in range(bid, last, BLOCKS):
        pre = ug_task_roll(c, task, pre, nt)
    rows = down_lane_rows(c)
    n_u = (bid < c["DOWN_CTAS"]).select(
        n_u, fx.Int32(0)
    )  # CTAs past the blocks do no down
    nb = (n_u - wave + (WAVES - 1)) // WAVES
    down_dl(c, n_u, nb, rows, peel=(ntask > 0, last, pre))
    gpu.barrier()
    combine_ow(c, c["OW"])  # the block's words to LDS for the TP8 sum


def down_a_loads(c, i, n_u, rows):
    """This wave's i-th expert's w2 operands (past the last one: every lane reloads one line)."""
    L, wave = c["L"], c["wave"]
    u = wave + WAVES * i
    return down_loads(c, lw(L["uexp"] + fx.min(u, n_u - 1)), rows, u < n_u)


# ---------------------------------------------------------------- xloc: x quantized into LDS by each CTA
# The x barrier + MXFP8 x copy (CM_DEV, from the memory side) took the first ~15 µs to land
# in LDS (queued behind the first task's prefetch in the CU's memory pipeline), and the
# CU's queue ran dry in between. xloc: no global MXFP8 x and no barrier wait; each CTA loads
# the bf16 x of the rows its gate_up tasks read (read-only input, L2-cached) and quantizes
# them into LDS itself (stock's rule). At most 6 rows: the loads go out
# ahead of the first task's prefetch and are quantized while it streams in; more rows (the
# CTAs with a shared-expert task): quantized first, then the prefetch (register room).
XLOC_SLOTS = (
    3  # groups of 32 x a thread on the overlapped path: 3 x 512 groups = 6 rows
)


def row_of(need, r, S):
    """The r-th set bit of ``need`` (rows ascending)."""
    t = fx.Int32(0)
    cnt = fx.Int32(0)
    for i in range(S):
        bit = (need >> i) & 1
        t = ((bit != 0) & (cnt == r)).select(fx.Int32(i), t)
        cnt = cnt + bit
    return t


def xloc_loads(c, need, slots):
    """This thread's (up to ``slots``) groups of the needed rows' bf16 x (dummy line past them)."""
    tid, a, S = c["tid"], c["args"], c["S"]
    nr = popcount(need)
    out = []
    for k in range(slots):
        gi = tid + THREADS * k
        live = gi < nr * GX
        t = row_of(need, fx.min(gi // GX, fx.max(nr - 1, fx.Int32(0))), S)
        g = gi % GX
        base = (t * HIDDEN + g * 32) // 2
        # c["x_cm"] (post@2): x written earlier in the same launch (boundary B's B.x): device-coherent loads
        words = [
            gld(a["x"], live.select(base + 4 * q, fx.Int32(0)), 4, c.get("x_cm", 0))
            for q in range(4)
        ]
        out.append((live, t, g, words))
    return out


@traced
def xloc_store(c, xq):
    """Quantize the loaded groups (stock's rule) into LDS (xl / xsl)."""
    L = c["L"]
    for k in range_constexpr(len(xq)):
        live, t, g, words = xq[k]
        v = [
            (bf_lo if i % 2 == 0 else bf_hi)(words[i // 8][i % 8 // 2])
            for i in range(32)
        ]
        amax = abs(v[0])
        for y in v[1:]:
            amax = fx.max(amax, abs(y))
        code = mx8_code(amax)
        inv = rcp_pow2(code)
        ws = [
            fp8_pack4(*[clamp_fp8(v[4 * m + i] * inv) for i in range(4)])
            for m in range(8)
        ]
        if live:
            fx.ptr_store(
                fx.Vector.from_elements(ws[0:4], fx.Int32), L["xl"] + t * XL_ROW + g * 8
            )
            fx.ptr_store(
                fx.Vector.from_elements(ws[4:8], fx.Int32),
                L["xl"] + t * XL_ROW + g * 8 + 4,
            )
            fx.ptr_store(code, L["xsl"] + t * GX + g)


@traced
def x_start_local(c, nt, need, small):
    """XLOC: x into LDS and the first task's prefetch (see above); returns the prefetch."""
    bid, L = c["bid"], c["L"]
    # the first task's prefetch straight-line (a CTA without a task reloads one line): under
    # an ``if`` the waitcnt pass merges the paths and waits on the x loads with vmcnt(0),
    # i.e. behind the whole prefetch (r15: x reached LDS at ~12.7 µs instead of ~4)
    t0 = fx.min(bid, nt - 1)
    pre = ug_zero()
    if small:
        xq = xloc_loads(c, need, XLOC_SLOTS)
        # keep the x loads ahead of the prefetch in the queue (issued in the other order, the
        # scheduler hoists the prefetch above them and x waits behind it)
        pre = ug_loads(c, lw(L["uexp"] + t0 // GROUPS), t0 % GROUPS, bid < nt)
        xloc_store(c, xq)
    else:
        xq = xloc_loads(c, need, cdiv(c["S"] * GX, THREADS))
        xloc_store(c, xq)
        pre = ug_loads(c, lw(L["uexp"] + t0 // GROUPS), t0 % GROUPS, bid < nt)
    gpu.barrier()
    return pre


# ---------------------------------------------------------------- dl: the MID staged in LDS, w2 DA deep
# v5 reads each expert's B (tagged MID) from global one expert ahead: since vmcnt returns in
# order, a wave can never wait on a B without also waiting on every w2 load issued before it,
# and the tagged B costs 54 VGPRs an expert, so the w2 prefetch cannot go deeper than one
# expert without spilling. dl: once the CTA's gate_up tasks are done, the whole CTA stages
# every pick's tagged MID into LDS in one pass (a stale pick is marked, its expert takes the
# old tag-polling path); the down loop then has only w2 loads in its vmcnt queue (DA deep)
# and reads B from LDS.
MQ = (
    MID_DW // 2 + GROUPS // 2
)  # a pick's tagged MID in 16-byte loads: 48 of words, 6 of codes


def stage_issue(c):
    """The staging pass's loads: every pick's tagged MID, 16 bytes (two pairs) a load."""
    tid, P, lay = c["tid"], c["P"], c["lay"]
    total = P * MQ
    nq = MID_DW // 2
    sdiff = (c["slay"]["midsp"] - c["slay"]["midp"]) // 4
    loads = []
    meta = []
    for k in range(cdiv(total, THREADS)):
        qd = fx.min(tid + THREADS * k, fx.Int32(total - 1))
        p = qd // MQ
        q = qd % MQ
        isw = q < nq
        goff = isw.select(
            (p * MID_DW + 2 * q) * 2, sdiff + (p * GROUPS + 2 * (q - nq)) * 2
        )
        loff = isw.select(
            lay["midl"] + p * MID_LDS + 2 * q, lay["midsl"] + p * GROUPS + 2 * (q - nq)
        )
        live = tid + THREADS * k < total
        loads.append(gld(c["midp"], goff, 4, CM_DEV))
        meta.append((live, p, loff))
    return loads, meta


@traced
def stage_store(c, loads, meta):
    """The staged words into LDS; a stale pair marks its pick (pbad = tag)."""
    L, tag = c["L"], c["tag"]
    for k in range_constexpr(len(loads)):
        live, p, loff = meta[k]
        v = loads[k]
        if live:
            fx.ptr_store(
                fx.Vector.from_elements([v[0], v[2]], fx.Int32), L["mask"] + loff
            )
            if (v[1] != tag) | (v[3] != tag):
                fx.ptr_store(tag, L["pbad"] + p)
                fx.ptr_store(tag, L["misc"] + 3)


@traced
def load_mid_tagged(c, issue_a):
    """Every pick's tagged MID into LDS (midl / midsl); a pick with a stale load gets
    pbad = tag. ``issue_a()`` runs right after this pass's loads are issued (the down
    phase's first w2 loads stay in flight while the pass waits on its own); its result is
    returned."""
    loads, meta = stage_issue(c)
    a = issue_a()
    stage_store(c, loads, meta)
    gpu.barrier()
    return a


@traced
def down_expert_dl(c, u, av, sw, rows):
    """Slot u on staged B (LDS), or on tag-polled global B if a pick was stale when staged."""
    lane, L = c["lane"], c["L"]
    first = lw(L["ufirst"] + u)
    count = lw(L["ufirst"] + u + 1) - first
    pick = lw(L["order"] + first + fx.min(lane % 16, count - 1))
    bad = lw(L["pbad"] + pick) == c["tag"]
    if ballot(bad) != fx.Int64(0):
        down_expert_v3(c, u, av, sw, rows)
    else:
        down_expert(c, u, av, sw, rows)


@traced
def dl_peel(c, n_u, rows, peel):
    """PEEL: the CTA's last gate_up task's MFMAs, the first DA experts' w2 loads, its epilogue."""
    lane, L = c["lane"], c["L"]
    live, task, cur = peel
    tsafe = fx.max(task, fx.Int32(0))
    u = tsafe // GROUPS
    g = tsafe % GROUPS
    first = lw(L["ufirst"] + u)
    count = lw(L["ufirst"] + u + 1) - first
    tok = lw(L["order"] + first + fx.min(lane % 16, count - 1)) // PICKS
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
    if live:
        accs = ug_mfma(c, cur[0], cur[1], tok)
    aq = [down_a_loads(c, k, n_u, rows) for k in range(1)]
    if live:
        red_store(c, accs)
        gpu.barrier()
        ug_epilogue(c, g, first, count)
        # every wave has read red (the epilogue above) before the staging pass stores midl over it:
        # midl / midsl / contrib are laid over red / xl / xsl (lds_layout). This is the only barrier
        # between those reads and those stores: the staging pass's own comes after its stores.
        gpu.barrier()
    return aq


@traced
def down_dl_loop(c, n_u, nb, rows, aq):
    wave = c["wave"]
    for i in range(0, nb):
        cur = aq[0]
        aq = aq[1:] + [down_a_loads(c, i + 1, n_u, rows)]
        down_expert_dl(c, wave + WAVES * i, cur[0], cur[1], rows)


def down_dl(c, n_u, nb, rows, peel):
    """The dl down phase (static choices only here; the parts are traced)."""
    aq = dl_peel(c, n_u, rows, peel)
    load_mid_tagged(c, lambda: None)
    down_dl_loop(c, n_u, nb, rows, aq)


def x_rows_needed(c, nt):
    """XNEED: a bit a row of x, set for the rows the CTA's gate_up tasks read (the picks of
    their experts; the routing's row masks). Every other row stays out of LDS (never read)."""
    L, bid, S = c["L"], c["bid"], c["S"]
    need = fx.Int32(0)
    for k in range_constexpr(cdiv(GROUPS * min(PICKS * S, EXPERTS), BLOCKS)):
        task = bid + BLOCKS * k
        tc = fx.min(task, nt - 1)
        m = lw(L["mask"] + lw(L["uexp"] + tc // GROUPS))
        need = need | (task < nt).select(m, fx.Int32(0))
    return need
