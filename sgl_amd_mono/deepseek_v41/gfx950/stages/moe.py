# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/moe.py
"""Run routing, the shared and routed experts, and the TP reduction of one V4.1 layer."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common.mx import (
    FP4,
    FP8,
    FP8_MAX,
    UNIT_SCALE,
    clamp_fp8,
    code_ceil,
    fp4_tile_load,
    mfma_scaled,
    rcp_pow2,
    scale_index,
)
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    ballot,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    div_rn,
    fp8_pack4,
    fresh,
    hw_exp2,
    hw_rcp,
    lane_gather,
    lanes_below,
    popcount,
    row_sum,
    rsrc,
    sum_partials,
    uniform,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    first_task,
    pair_layout,
)
from sgl_amd_mono.common.stamps import stamp
from sgl_amd_mono.common.sync import (
    preg,
    publish,
    sreg,
)
from sgl_amd_mono.deepseek_v41.gfx950.stages import moe_plan as mplan
from sgl_amd_mono.deepseek_v41.gfx950.stages.dims import UG_PART

# FlyDSL keys a build by the source of same-directory functions it names: import helpers by name
from sgl_amd_mono.deepseek_v41.gfx950.stages.gemv import (
    ROWS,
    TILE,
    gemv_fp8_loads,
    gemv_fp8_mfmas,
    ld_f32,
    lds_row,
    lds_tail,
    plus,
    poll_copy,
    tile_rows,
    token_tiles,
)
from sgl_amd_mono.deepseek_v41.gfx950.stages.moe_shape import (
    EXPERTS,
    MoeBuild,
    route_shape,
)
from sgl_amd_mono.deepseek_v41.gfx950.stages.router import PARTS as ROUTER_PARTS
from sgl_amd_mono.deepseek_v41.gfx950.stages.router import (
    router_tile_mfma,
    router_weight_loads,
    router_x_loads,
)
from sgl_amd_mono.deepseek_v41.gfx950.stages.seam import HIDDEN
from sgl_amd_mono.deepseek_v41.gfx950.token_par import peer_offsets

# a pick tile is a token tile's MFMA N: ``gather_x8r`` fills one from the other
assert mplan.TILE == TILE
SCALE = 1.5
LIMIT = 10.0  # swiglu_limit
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
DOWN_TASKS = HIDDEN // ROWS
# a down round's extra tiles: the first DOWN_EXTRA CTAs to arrive take two
DOWN_EXTRA = DOWN_TASKS - BLOCKS
# the shared rows a two-task CTA hands to the next one-task CTAs (``dsh_offload``)
DSH_UNITS = 2 * DOWN_EXTRA
# the token widths where the hand-off pays: past one tile, before the shared
# expert's down is long enough to spread over every CTA anyway
DSH_FROM_TILE = TILE
DSH_MAX_TOKENS = 24
# (task, slot) scale blocks a down wave holds a round: at 4 the wave spills
DOWN_R_MAX = 2
# past this many picks a two-task CTA's down rounds are pipelined
DOWN_PIPE_PICKS = 72

# CTAs that warm the memory-side cache with the shared expert's weights while they wait
# for the route (0: off)
SHARED_PREFETCH_N = 48
DOWN_PIPE_N = (2,)
# a down slot's K steps on this many independent MFMA accumulators
DOWN_CHAINS = 2
# a reduce task's columns: 32 keeps each thread's poll to 1-2 passes
RED_COLS = 32
RED_TASKS = HIDDEN // RED_COLS
# CTA b polls route copy b % ROUTE_COPIES, so CTAs do not serialize on one region
ROUTE_COPIES = 8
X8_WORDS = HIDDEN // 4
TAGS = 256  # the ug queue's / down count's slots, a word each: ``c["tag"]`` picks one

XQ0 = 0
DOWN0 = 0
RED0 = 0


# the MoE stages' kernel arguments, in launch order
ARGS = (
    "x",
    "gate_w",
    "bias",
    "w13",
    "w13_s",
    "w2",
    "w2_s",
    "sgu",
    "sgu_s",
    "sw2",
    "sw2_s",
    "out",
)


def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, int]]:
    rs = route_shape(key)
    tokens, experts, topk = key.tokens, rs.experts, rs.topk
    d = rs.dims
    pairs = {
        # the routed experts' and the shared expert's MXFP8 x: their amax floors differ
        "x8r": tokens * X8_WORDS // 2,
        "x8rs": tokens * HIDDEN // 32 // 2,
        "x8": tokens * X8_WORDS // 2,
        "x8s": tokens * HIDDEN // 32 // 2,
        # a token's four MXFP8 regions written (plain words): ``stage_xq``
        "x8rdy": tokens,
        "logit": tokens * experts * ROUTER_PARTS,
        "route": ROUTE_COPIES * tokens * 2 * topk,
        "smid": tokens * d.sh_inter,
        # SMID quantize_fp8'd (``smid_quant``): the down stage's MXFP8 rows
        "smq": tokens * d.sh_inter // 4,
        "smc": tokens * d.sh_inter // 32,
        # a pick a row, in the slot order (``RouteShape.order0``)
        "mid": rs.picks * d.mid_words,
        "mids": rs.picks * d.inter // 32,
        # an ug task's done flag (``stage_ug``)
        "ugf": (rs.max_tiles if rs.multi else rs.max_u) * rs.ug_parts,
        # the ug task queue: tagged words, counting up from the step's clear
        "ugq": TAGS // 2,
        # the down stage's arrival count, a word a tag (``take_down_rank``)
        "dq": TAGS // 2,
    }
    if DSH_FROM_TILE < tokens <= DSH_MAX_TOKENS:
        # an offloaded shared down unit's rows [unit][token][16 rows], and each
        # two-task CTA's own tile by its arrival rank (``dsh_offload``); a
        # single token tile or the widest keeps the stock scratch layout
        pairs["sdx"] = DSH_UNITS * tokens * ROWS
        pairs["dpb"] = DOWN_EXTRA
    return pair_layout(pairs.items())


def region_pair(src, t, s, col):
    return (src * s + t) * (HIDDEN // 2) + col // 2


# ---------------------------------------------------------------- xq
@flyc.jit
def stage_xq(c, t):
    """Quantize token t's x into X8R and X8, a group of 32 a thread."""
    tid = c["tid"]
    a = c["args"]
    # thread g < 160 owns the 32 values of group g; the rest mirror thread 159
    g = fx.min(tid, HIDDEN // 32 - 1)
    mine = tid < HIDDEN // 32
    # 32 bf16 as four 16-byte loads: a load an element leaves the stage issue bound
    words = [
        fx.Vector(
            bo.buffer_load(
                rsrc(a["x"]),
                (t * HIDDEN + g * 32) // 2 + 4 * q,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        for q in range(4)
    ]
    v = [(bf_lo if i % 2 == 0 else bf_hi)(words[i // 8][i % 8 // 2]) for i in range(32)]
    amax0 = abs(v[0])
    for y in v[1:]:
        amax0 = fx.max(amax0, abs(y))
    # routed experts: amax floored 1e-10; shared expert: vLLM's mxfp8_e4m3_quantize
    if mine:
        put_mxfp8_group(c, "x8r", "x8rs", t, g, v, fx.max(amax0, fx.Float32(1e-10)))
        put_mxfp8_group_vllm(c, "x8", "x8s", t, g, v, amax0)


def put_mxfp8_group(c, words_mb, codes_mb, t, g, v, amax):
    """Store token t's group g of 32 values as MXFP8 into ``words_mb`` / ``codes_mb``."""
    code = code_ceil(amax * fx.Float32(1.0 / FP8_MAX))
    inv = rcp_pow2(code)
    words = []
    for w4 in range_constexpr(4):
        ws = [
            fp8_pack4(*[clamp_fp8(v[8 * w4 + 4 * h + i] * inv) for i in range(4)])
            for h in range(2)
        ]
        words.append(ws)
    for h in range_constexpr(2):
        st_dev(
            fx.Vector.from_elements(words[2 * h] + words[2 * h + 1], fx.Int32),
            c[words_mb],
            t * X8_WORDS + g * 8 + 4 * h,
        )
    st_dev(code, c[codes_mb], t * (HIDDEN // 32) + g)


FLT_MIN = 1.1754943508222875e-38


def vllm_mx_code(amax):
    """vLLM's ``mxfp8_e4m3_quantize`` scale code: ceil power of two of RN(max(amax, FLT_MIN) / 448)."""
    a = fx.max(amax, fx.Float32(FLT_MIN))
    q = div_rn(a, fx.Float32(FP8_MAX), fx.Float32(1.0 / FP8_MAX))
    bits = q.bitcast(fx.Int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(
        fx.Int32(1), fx.Int32(0)
    )
    return fx.min(fx.max(e, fx.Int32(0)), fx.Int32(254))


def put_mxfp8_group_vllm(c, words_mb, codes_mb, t, g, v, amax):
    """``put_mxfp8_group`` with vLLM's scale rule (``vllm_mx_code``)."""
    code = vllm_mx_code(amax)
    inv = ((254 - code) << 23).bitcast(fx.Float32)
    words = []
    for w4 in range_constexpr(4):
        ws = [
            fp8_pack4(*[clamp_fp8(v[8 * w4 + 4 * h + i] * inv) for i in range(4)])
            for h in range(2)
        ]
        words.append(ws)
    for h in range_constexpr(2):
        st_dev(
            fx.Vector.from_elements(words[2 * h] + words[2 * h + 1], fx.Int32),
            c[words_mb],
            t * X8_WORDS + g * 8 + 4 * h,
        )
    st_dev(code, c[codes_mb], t * (HIDDEN // 32) + g)


# ---------------------------------------------------------------- router
ROUTER_EARLY_FROM = 0  # rows from which the router loads its gate rows early


def router_rows(c, task):
    """Return (tile, K part, row-half base, live rows, lane's row offset) of router task ``task``.

    The six-row build's first 176 tasks split the 22 low expert tiles over two CTAs of
    eight rows each (the MFMA still runs 16 rows, the upper eight duplicates); its last
    eight tasks take tiles 22 and 23 whole, on the CTAs that start before the slice.
    """
    if const_expr(c["rs"].router_split):
        # rotate the 184 logical tasks so the two whole 16-row tiles land on tasks
        # 28..35, i.e. CTAs 212..219 (the two-wo_b, no-wo_a CTAs) instead of
        # 184..191 (wo_a plus wo_b); +156 keeps the modulo operand non-negative
        task = (task + 156) % 184
        unsplit = task < 8
        u = task - 8
        tile = unsplit.select(22 + task // 4, u // 8)
        part = unsplit.select(task % 4, (u % 8) // 2)
        hbase = unsplit.select(fx.Int32(0), (u % 2) * 8)
        rows = unsplit.select(fx.Int32(16), fx.Int32(8))
        lrow = unsplit.select(c["lane"] % 16, c["lane"] % 8)
        return tile, part, hbase, rows, lrow
    per_group = c["rs"].experts // ROWS * ROUTER_PARTS
    tile, part = task % per_group // ROUTER_PARTS, task % ROUTER_PARTS
    return tile, part, 0, ROWS, c["lane"] % 16


def router_weights(c, task):
    """The router task's gate rows, loaded (``stage_router`` takes them early)."""
    tile, part, hbase, _, lrow = router_rows(c, task)
    return router_weight_loads(
        c["args"]["gate_w"],
        tile * ROWS + hbase + lrow,
        part,
        c["lane"],
        c["wave"],
        CM_NT,
    )


@flyc.jit
def stage_router(c, task, wvs=None):
    """Router task: K part ``part`` of gate rows 16 ``tile`` .. times the group's tokens -> f32 sum."""
    s, tid, red, lane, wave = c["S"], c["tid"], c["red"], c["lane"], c["wave"]
    a = c["args"]
    experts = c["rs"].experts
    groups, per = c["rs"].router_groups
    tile, part, hbase, rows, _ = router_rows(c, task)
    g0 = 0
    if const_expr(not c["rs"].router_split):
        per_group = experts // ROWS * ROUTER_PARTS
        g0 = 0 if groups == 1 else task // per_group * per
    # the group's token tiles: (first token, tokens), tokens traced past one group
    tiles = [
        (
            plus(g0, j0),
            min(TILE, s - j0)
            if groups == 1
            else fx.min(fx.Int32(min(TILE, per - j0)), s - plus(g0, j0)),
        )
        for j0 in range(0, per, TILE)
    ]
    if const_expr(wvs is None):
        wvs = router_weights(c, task)
    xs = [router_x_loads(a["x"], part, n, lane, wave, CM_DEV, t0) for t0, n in tiles]
    for (t0, n), xvs in zip(tiles, xs):
        router_tile_mfma(wvs, xvs, lane, wave, red)
        gpu.barrier()
        if tid < ROWS * n:
            r = tid % ROWS
            tl = tid // ROWS
            if const_expr(c["rs"].router_split):
                if r < rows:
                    c["put"](
                        c["logit"],
                        (plus(t0, tl) * experts + tile * ROWS + hbase + r)
                        * ROUTER_PARTS
                        + part,
                        row_sum(red, r, tl),
                    )
            else:
                c["put"](
                    c["logit"],
                    (plus(t0, tl) * experts + tile * ROWS + r) * ROUTER_PARTS + part,
                    row_sum(red, r, tl),
                )
        gpu.barrier()


# ---------------------------------------------------------------- route
def _score(x):
    """sqrt(log2(1 + exp2(x log2e)) ln2), x itself past 20 (topk_gating)."""
    sp = (x > fx.Float32(20.0)).select(
        x,
        fx.Float32(
            rocdl.log(
                T.f32, (fx.Float32(1.0) + hw_exp2(x * fx.Float32(LOG2E))).ir_value()
            )
        )
        * fx.Float32(LN2),
    )
    return fmath.sqrt(sp)


@flyc.jit
def stage_route(c, t):
    """vLLM's topk_hash_softplus_sqrt for token t on wave 0 (f32 logits)."""
    lane, wave = c["lane"], c["wave"]
    experts, topk = c["rs"].experts, c["rs"].topk
    a = c["args"]
    if wave == 0:
        ept = experts // 64
        # the bias in flight before the logits' wait
        bias = [ld_f32(a["bias"], lane + 64 * i) for i in range(ept)]
        # each logit's router part sums, added in part order (vLLM's gate: f32 out)
        assert ROUTER_PARTS == 4
        got = c["poll"](
            [
                (c["logit"], (t * experts + lane + 64 * i) * ROUTER_PARTS + h, 2)
                for i in range(ept)
                for h in (0, 2)
            ]
        )
        logits = []
        for i in range_constexpr(ept):
            parts = got[2 * i] + got[2 * i + 1]
            tot = fx.Float32(0.0)
            for p in range_constexpr(ROUTER_PARTS):
                tot = tot + parts[p].bitcast(fx.Float32)
            logits.append(tot)
        vals, orig, idxs = [], [], []
        for i in range_constexpr(ept):
            e = lane + 64 * i
            sc = _score(logits[i])
            # aiter's NaN guards: a NaN score weighs 0 and never wins
            orig.append(fx.isnan(sc).select(fx.Float32(0.0), sc))
            vals.append(fx.max(sc + bias[i], fx.Float32(float("-inf"))))
            idxs.append(e)
        for p, q in c["rs"].sort_net:
            sw = vals[p] < vals[q]
            vals[p], vals[q] = sw.select(vals[q], vals[p]), sw.select(vals[p], vals[q])
            orig[p], orig[q] = sw.select(orig[q], orig[p]), sw.select(orig[p], orig[q])
            idxs[p], idxs[q] = sw.select(idxs[q], idxs[p]), sw.select(idxs[p], idxs[q])
        cursor = fx.Int32(0)
        total = fx.Float32(0.0)
        my_w, my_id = fx.Float32(0.0), fx.Int32(0)
        for k in range_constexpr(topk):
            cv, ci, co = fx.Float32(float("-inf")), fx.Int32(0), fx.Float32(0.0)
            for i in range_constexpr(ept):
                at = cursor == i
                cv, ci, co = (
                    at.select(vals[i], cv),
                    at.select(idxs[i], ci),
                    at.select(orig[i], co),
                )
            best = butterfly(cv, (32, 16, 8, 4, 2, 1), fx.max)
            ball = ballot(cv == best)
            win = (ball == fx.Int64(0)).select(fx.Int32(0), fx.Int32(fmath.cttz(ball)))
            win_id = fx.Int32(rocdl.readlane(T.i32, ci, win))
            won = (cursor < ept) & (ci == win_id)
            mine_o = won.select(co, fx.Float32(0.0))
            w = fx.Int32(
                rocdl.readlane(T.i32, mine_o.bitcast(fx.Int32), win_id & 63)
            ).bitcast(fx.Float32)
            cursor = cursor + won.select(1, 0)
            total = total + w
            my_w = (lane == k).select(w, my_w)
            my_id = (lane == k).select(win_id, my_id)
        scale = fx.Float32(SCALE) / fx.max(total, fx.Float32(1e-20))
        if lane < topk:
            for r in range_constexpr(ROUTE_COPIES):
                at = (r * c["S"] + t) * 2 * topk + lane
                c["put"](c["route"], at, my_id)
                c["put"](c["route"], at + topk, my_w * scale)
    gpu.barrier()


@flyc.jit
def load_route(c, tab):
    """Load every token's (ids, weights) into LDS ``tab`` and build the union U and its pick order."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rs = c["rs"]
    topk, max_u, experts = rs.topk, rs.max_u, rs.experts
    n = s * topk
    mw = rs.mask_words
    assert s <= 32 * mw
    # a thread a route word: one poll call each (a spec a thread made every thread
    # poll every word, 43 sequential batches on the S6 table)
    copy_at = umod_m(c, c["bid"], ROUTE_COPIES) * (2 * n)
    for pas in range_constexpr(0, 2 * n, THREADS):
        idx = plus(pas, tid)
        if idx < 2 * n:
            (got,) = c["poll"]([(c["route"], copy_at + idx, 1)])
            fx.ptr_store(got[0], tab + idx)
    for pas in range_constexpr(0, mw * experts, THREADS):
        idx = plus(pas, tid)
        if idx < mw * experts:
            fx.ptr_store(fx.Int32(0), tab + (rs.mask0 + idx))
    gpu.barrier()
    if tid < n:
        t = udiv_m(c, tid, topk)
        eid = fx.ptr_load(tab + (t * 2 * topk + umod_m(c, tid, topk)))
        fx.llvm.atomic_or(
            tab + (rs.mask0 + eid * mw + udiv_m(c, t, 32)),
            fx.Int32(1) << umod_m(c, t, 32),
            syncscope="workgroup",
        )
    gpu.barrier()
    base = 2 * n
    # 64 experts a wave: each chunk's counts and prefixes, then the totals of the chunks below
    chunks = experts // 64
    assert chunks <= WAVES
    sums = c["red"]
    e = lane + 64 * fx.min(wave, chunks - 1)
    count = fx.Int32(0)
    for w in range_constexpr(mw):
        word = fx.ptr_load(tab + (rs.mask0 + e * mw + w))
        count = count + popcount(word)
    ball = ballot(count != 0)
    # this chunk's inclusive prefixes, lanes ascending: picks, and pick tiles
    incl = lane_prefix(count, lane)
    tiles = mplan.pick_tiles(count)
    tincl = lane_prefix(tiles, lane) if rs.multi else tiles
    totals = [popcount(ball), lane_gather(incl, 63), lane_gather(tincl, 63)]
    if (wave < chunks) & (lane == 0):
        for k in range_constexpr(3):
            fx.ptr_store(totals[k].bitcast(fx.Float32), sums + (wave * 3 + k))
    gpu.barrier()
    below_c = [fx.Int32(0), fx.Int32(0), fx.Int32(0)]
    for j in range_constexpr(chunks - 1):
        for k in range_constexpr(3):
            v = fx.ptr_load(sums + (j * 3 + k)).bitcast(fx.Int32)
            below_c[k] = below_c[k] + (j < wave).select(v, fx.Int32(0))
    n_u, first, tile0 = below_c
    slot = n_u + lanes_below(ball, lane)
    # e afresh: hoisted, its address would hold a VGPR across the prefix sums and spill
    e_at = fresh(e)
    if wave < chunks:
        fx.ptr_store(slot, tab + (rs.expert_slot0 + e_at))
        if count != 0:
            fx.ptr_store(e, tab + (base + 1 + slot))
            fx.ptr_store(first + incl - count, tab + (rs.first0 + slot))
        if const_expr(rs.multi):
            # the slot's pick tiles: their first index, and each one's slot
            tf = tile0 + tincl - tiles
            if count != 0:
                fx.ptr_store(tf, tab + (rs.tile_first0 + slot))
            for j in range_constexpr(rs.slot_tiles):
                if j < tiles:
                    fx.ptr_store(slot, tab + (rs.tile_slot0 + tf + j))
    if (wave == chunks - 1) & (lane == 0):
        n_all = n_u + totals[0]
        fx.ptr_store(n_all, tab + base)
        fx.ptr_store(fx.Int32(n), tab + (rs.first0 + n_all))
        if const_expr(rs.multi):
            fx.ptr_store(tile0 + totals[2], tab + (rs.tile_first0 + n_all))
    gpu.barrier()
    if tid < n:
        t = udiv_m(c, tid, topk)
        eid = fx.ptr_load(tab + (t * 2 * topk + umod_m(c, tid, topk)))
        slot = fx.ptr_load(tab + (rs.expert_slot0 + eid))
        fx.ptr_store(slot, tab + (base + 1 + max_u + tid))
        # the tokens below t that picked this expert: the picks before tid in it
        rank = fx.Int32(0)
        for w in range_constexpr(mw):
            word = fx.ptr_load(tab + (rs.mask0 + eid * mw + w))
            lo = t - 32 * w
            keep = (lo >= 32).select(
                fx.Int32(-1),
                (lo > 0).select((fx.Int32(1) << fx.max(lo, 0)) - 1, fx.Int32(0)),
            )
            rank = rank + popcount(word & keep)
        pos = fx.ptr_load(tab + (rs.first0 + slot)) + rank
        fx.ptr_store(tid, tab + (rs.order0 + pos))
    gpu.barrier()


def lane_prefix(v, lane):
    """The wave's inclusive prefix sum of v, lanes ascending."""
    incl = v
    for d in (1, 2, 4, 8, 16, 32):
        moved = lane_gather(incl, fx.max(lane - d, 0))
        incl = incl + (lane >= d).select(moved, fx.Int32(0))
    return incl


# ---------------------------------------------------------------- shared ug
def _silu_mul(g, u):
    """vLLM's silu_and_mul_with_clamp: gate min limit, up clamped, silu rounded to bf16."""
    g = bf16_round(fx.min(g, fx.Float32(LIMIT)))
    u = fx.max(fx.min(u, fx.Float32(LIMIT)), fx.Float32(-LIMIT))
    act = bf16_round(g / (fx.Float32(1.0) + fmath.exp(-g)))
    return act * u


@flyc.jit
def stage_shared(c, task, gops, t0, n, uops=None):
    """Shared expert gate / up rows 16 task .. for tokens t0 .. t0 + n -> silu x up -> SMID."""
    tid, red, d = c["tid"], c["red"], c["d"]
    a = c["args"]
    rows = None if isinstance(n, int) else n
    gemv_fp8_mfmas(c, HIDDEN, c["xl"], c["xsl"], red, gops, rows=rows)
    gpu.barrier()
    gate = fx.Float32(0.0)
    if tid < ROWS * n:
        gate = row_sum(red, tid % ROWS, tid // ROWS)
    gpu.barrier()
    if const_expr(uops is None):
        uops = gemv_fp8_loads(
            c, a["sgu"], a["sgu_s"], HIDDEN, d.shared_tasks + task, row_major=True
        )
    gemv_fp8_mfmas(c, HIDDEN, c["xl"], c["xsl"], red, uops, rows=rows)
    gpu.barrier()
    if tid < ROWS * n:
        r = tid % ROWS
        t = plus(t0, tid // ROWS)
        up = row_sum(red, r, tid // ROWS)
        v = fx.Float32(_silu_mul(bf16_round(gate), bf16_round(up)).to(fx.BFloat16))
        c["put"](c["smid"], t * d.sh_inter + task * ROWS + r, v)
        fx.ptr_store(v, c["pair"] + tid)
    # an even task only publishes its rows; the odd task that quantizes this
    # group polls them by tag, and the next stage's LDS table is another region
    if task % 2 == 1:
        gpu.barrier()
        smid_quant(c, task, t0, n)


@flyc.jit
def smid_quant(c, task, t0, n):
    """Quantize odd shared task ``task``'s group of 32 columns (quantize_fp8) into SMQ / SMC."""
    tid, sh = c["tid"], c["d"].sh_inter
    assert c["d"].shared_tasks % 2 == 0  # tasks pair into groups
    if tid < n:
        t = plus(t0, tid)
        got = c["poll_masked"](
            [(c["smid"], t * sh + (task - 1) * ROWS + r, 1) for r in range(ROWS)],
            limit=ROWS,
        )
        vals = [got[r][0].bitcast(fx.Float32) for r in range(ROWS)] + [
            fx.ptr_load(c["pair"] + (tid * ROWS + r)) for r in range(ROWS)
        ]
        amax = abs(vals[0])
        for y in vals[1:]:
            amax = fx.max(amax, abs(y))
        # vLLM's down_proj input quant (mxfp8_e4m3_quantize)
        code = vllm_mx_code(amax)
        inv = ((254 - code) << 23).bitcast(fx.Float32)
        g = task // 2
        for w in range_constexpr(8):
            word = fp8_pack4(*[clamp_fp8(vals[4 * w + i] * inv) for i in range(4)])
            c["put_words"](c["smq"], t * (sh // 4) + g * 8 + w, [word])
        c["put_words"](c["smc"], t * (sh // 32) + g, [code])


# ---------------------------------------------------------------- routed ug
@flyc.jit
def gemv_fp4_pair(c, w, ws, e, n_rows, k, rg0, ks, xl, xsl, scale_cols, col):
    """Run tiles rg0 and rg0 + 1 of expert e's MXFP4 weight against 16 MXFP8 rows over K slice ``ks``."""
    lane, wave = c["lane"], c["wave"]
    sl = c["wsl"] + wave * wsl_words(c["d"])
    slices = c["rs"].ug_k_slices
    rounds = ug_rounds(k, ks, slices)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    # rounds whose loads are in flight past the one computing
    ahead = slices // 2
    ops = [
        fp4_pair_loads(c, w, ws, e, n_rows, k, rg0, scale_cols, *rounds[q])
        for q in range(min(ahead, len(rounds)))
    ]
    for r in range_constexpr(len(rounds)):
        sc0, st0, n, sc_steps = rounds[r]
        sv, avs = ops[r]
        fx.ptr_store(sv, sl + lane * (sc_steps // 2))
        sas = [
            [
                lds_u8_build(
                    c,
                    sl,
                    scale_index_build(
                        c,
                        t * 16 + (lane & 15),
                        (st0 + i) * 4 + (lane >> 4),
                        scale_cols,
                    )
                    - 128 * sc0,
                )
                for i in range(n)
            ]
            for t in range(2)
        ]
        accs = fp4_pair_mfma(c, k, xl, xsl, st0, n, avs, sas, accs, col)
        if const_expr(r + ahead < len(rounds)):
            ops.append(
                fp4_pair_loads(
                    c, w, ws, e, n_rows, k, rg0, scale_cols, *rounds[r + ahead]
                )
            )
    return fx.Vector.from_elements(
        [accs[t][q] for t in range(2) for q in range(4)], fx.Float32
    )


def ug_rounds(k, ks, slices):
    """Return K slice ``ks``'s rounds (first scale step loaded, first step, steps, scale steps loaded).

    Halves: the 8-step scale blocks 2 r + ks, an odd last block split 4 + 4. Quarters: steps
    8 i + 2 ks and + 1 of each block i, a round loading only their scales (the shuffled
    layout keeps 2 steps' together).
    """
    blocks = k // 128 // 8
    if slices == 4:
        return [(fx.Int32(8 * i) + ks * 2,) * 2 + (2, 2) for i in range(blocks)]
    assert slices == 2
    rounds = [
        (fx.Int32(16 * r) + ks * 8, fx.Int32(16 * r) + ks * 8, 8, 8)
        for r in range(blocks // 2)
    ]
    if blocks % 2:
        last = (blocks - 1) * 8
        rounds.append((fx.Int32(last), fx.Int32(last) + ks * 4, 4, 8))
    return rounds


def fp4_pair_loads(c, w, ws, e, n_rows, k, rg0, scale_cols, sc0, st0, n, sc_steps):
    """Issue a round's loads for ``gemv_fp4_pair``: scales and both tiles' weight operands."""
    lane = c["lane"]
    block = (
        (e * n_rows + rg0 * 16) >> 5 if sm_route(c) else (e * n_rows + rg0 * 16) // 32
    ) * (scale_cols * 8)
    words = sc_steps // 2
    sv = bo.buffer_load(
        rsrc(ws),
        block + 32 * sc0 + lane * words,
        vec_width=words,
        dtype=T.i32,
        cache_modifier=CM_DEV,
    )
    sv = fx.Vector(sv) if words > 1 else fx.Int32(sv)
    return sv, [fp4_tile_weights(c, w, e, n_rows, k, rg0 + t, st0, n) for t in range(2)]


def scale_block_loads(c, ws, first_row, scale_cols):
    """Issue the 16-byte loads of the 32-row E8M0 block holding ``first_row``."""
    lane = c["lane"]
    words = scale_cols * 8
    block = (first_row >> 5 if sm_route(c) else first_row // 32) * words
    return [
        fx.Vector(
            bo.buffer_load(
                rsrc(ws),
                block + fx.min(256 * i + lane * 4, words - 4),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        for i in range((words + 255) // 256)
    ]


def down_scale_words(d) -> int:
    """Return a down tile's scale block words in LDS."""
    return down_lds_words(d.down_scale_cols * 8)


def wsl_words(d) -> int:
    """Return a wave's LDS scale words."""
    return max(256, DOWN_R_MAX * down_scale_words(d))


def scale_block_store(c, svs, sl):
    """Store ``scale_block_loads``' words into this wave's LDS block ``sl``."""
    lane = c["lane"]
    for i in range_constexpr(len(svs)):
        fx.ptr_store(svs[i], sl + (256 * i + lane * 4))


def lds_scales(c, sl, local_row, lane, st0, blk, scale_cols):
    """Read K steps st0 .. st0 + blk's scale bytes of this lane's row from LDS."""
    out, word = [], None
    for i in range(blk):
        idx = scale_index_build(c, local_row, (st0 + i) * 4 + (lane >> 4), scale_cols)
        if (st0 + i) % 2 == 0 or word is None:
            word = fx.ptr_load(sl + (idx // 4 if not sm_route(c) else idx >> 2))
        out.append((word >> ((idx % 4 if not sm_route(c) else idx & 3) * 8)) & 0xFF)
    return out


def lds_scales_half(sl, half, lane, blk):
    """``lds_scales(sl, half * 16 + lane % 16, lane, 0, blk, cols)`` bit for bit:
    step i's byte is byte (i % 2) * 2 + half of word 64 (i // 2) + 16 (lane >>
    4) + (lane & 15), an immediate offset from one lane address."""
    at = sl + ((lane >> 4) * 16 + (lane & 15))
    sh = half * 8
    out, word = [], None
    for i in range(blk):
        if i % 2 == 0:
            word = fx.ptr_load(at + (i // 2) * 64)
        out.append((word >> ((i % 2) * 16 + sh)) & 0xFF)
    return out


def lds_u8(ptr, i):
    return (fx.ptr_load(ptr + i // 4) >> (i % 4 * 8)) & 0xFF


def scale_index_sm(row, col, cols):
    """``scale_index`` of a non-negative traced row/col in shifts and masks."""
    r32, a, b = row >> 5, (row >> 4) & 1, row & 15
    c8, d, e = col >> 3, (col >> 2) & 1, col & 3
    return ((((r32 * (cols // 8) + c8) * 4 + e) * 16 + b) * 2 + d) * 2 + a


def lds_u8_sm(ptr, i):
    """``lds_u8`` of a non-negative traced byte index in shifts and masks."""
    return (fx.ptr_load(ptr + (i >> 2)) >> ((i & 3) * 8)) & 0xFF


def sm_route(c):
    """The target's route: the shift/mask index math; the draft keeps the
    generic signed form (its narrower rounds cost more than the shifts save)."""
    return c["rs"].experts == EXPERTS


def scale_index_build(c, row, col, cols):
    return (
        scale_index_sm(row, col, cols) if sm_route(c) else scale_index(row, col, cols)
    )


def lds_u8_build(c, ptr, i):
    return lds_u8_sm(ptr, i) if sm_route(c) else lds_u8(ptr, i)


def udiv(x, d):
    if isinstance(x, int):
        return x // d
    if d & (d - 1) == 0:
        return x >> (d.bit_length() - 1)
    return fx.Int32(fx.Uint32(x) // d)


def umod(x, d):
    if isinstance(x, int):
        return x % d
    if d & (d - 1) == 0:
        return x & (d - 1)
    return fx.Int32(fx.Uint32(x) % d)


def ug_div_route(c):
    """The target's multi-token routes: unsigned index math on the wider ug
    rounds; the single-tile/e2e and draft builds keep the generic form."""
    return c["rs"].multi and sm_route(c)


def udiv_u(c, x, d):
    return udiv(x, d) if ug_div_route(c) else x // d


def umod_u(c, x, d):
    return umod(x, d) if ug_div_route(c) else x % d


def udiv_m(c, x, d):
    return udiv(x, d) if c["rs"].multi else x // d


def umod_m(c, x, d):
    return umod(x, d) if c["rs"].multi else x % d


def fp4_tile_weights(c, w, e, n_rows, k, rg, st0, blk, k_real=None):
    """Issue the weight loads of expert e's tile rg, K steps st0 .. st0 + blk."""
    lane = c["lane"]
    base = e * n_rows * (k // 2) // 4 if not sm_route(c) else e * n_rows * (k // 2) >> 2
    out = []
    for i in range_constexpr(blk):
        past = k_real is not None and ((st0 + i) * 128 + 96) >= k_real
        if const_expr(past):
            if sm_route(c):
                real = (st0 + i) * 128 + (lane >> 4) * 32 < k_real
                at = real.select(lane * 4, (lane & 15) * 4)
            else:
                real = (st0 + i) * 128 + lane // 16 * 32 < k_real
                at = real.select(lane * 4, lane % 16 * 4)
        else:
            at = lane * 4
        v = fp4_tile_load(rsrc(w), base, rg, k, st0 + i, at)
        if const_expr(past):
            v = real.select(v, fx.Vector.filled(4, 0, fx.Int32))
        out.append(v)
    return out


def fp4_pair_mfma(c, k, xl, xsl, st0, n, avs, sas, accs, col):
    """Chain ``accs`` (two tiles) through ``n`` K steps against the MXFP8 rows in LDS."""
    lane = c["lane"]
    x_row = lds_row(k // 4)
    s_row = lds_row(k // 32)
    j = lane >> 4 if sm_route(c) else lane // 16
    accs = list(accs)
    for i in range_constexpr(n):
        bv = fp8_operand(
            [
                fx.ptr_load(
                    xl + (col * x_row + (st0 + i) * 32 + 16 * h + j * 4),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
                for h in range(2)
            ]
        )
        sb = fx.ptr_load(xsl + (col * s_row + (st0 + i) * 4 + j))
        for t in range_constexpr(2):
            accs[t] = mfma_scaled(avs[t][i], bv, accs[t], sas[t][i], sb, FP4, FP8)
    return accs


def fp8_operand(halves):
    """Pack a lane's MXFP8 MFMA operand of a K step from its two 16-byte halves."""
    return fx.Vector.from_elements(
        [h[d] for h in halves for d in range(4)],
        fx.Int32,
    )


def shared_weight_words(d, name):
    """Words of the shared expert's ``name`` tensor (``sgu`` gate+up, ``sw2`` down, ``sw2_s`` its scales)."""
    if name == "sw2_s":
        return (HIDDEN // 32) * (d.sh_inter // 32) // 4
    rows = 2 * d.sh_inter if name == "sgu" else d.sh_inter
    return rows * HIDDEN // 4


def prefetch_shared_issue(a, d, tid, idx, n):
    """Issue CTA ``idx``'s 1/``n`` of the shared expert's weights as plain loads (timing only).

    The bytes' only purpose is to cross the memory-side cache while HBM is idle, so
    ``stage_shared`` and ``down_shared`` later read them at a lower latency; the words are
    folded into an empty asm so the loads are not dropped.
    """
    acc = fx.Int32(0)
    for name in ("sw2", "sw2_s"):
        words = shared_weight_words(d, name)
        per = -(-words // n)
        lo = idx * per
        for i in range_constexpr(0, -(-per // (THREADS * 4)), 1):
            w = fx.min(lo + tid * 4 + THREADS * 4 * i, words - 4)
            v = fx.Vector(
                bo.buffer_load(rsrc(a[name].value), w, vec_width=4, dtype=T.i32)
            )
            for e in range_constexpr(4):
                acc = acc | v[e]
    return acc


def prefetch_shared_sink(acc):
    """Keep the prefetch's loads alive (an empty asm takes their fold)."""
    llvm.inline_asm(None, [as_ir_value(acc)], "", "v", has_side_effects=True)


def ld_vec(ptr, i, n, cm=0):
    """``n`` 32-bit elements of ``ptr`` from element ``i``."""
    v = bo.buffer_load(rsrc(ptr), i, vec_width=n, dtype=T.i32, cache_modifier=cm)
    return fx.Vector(v) if n > 1 else v


def down_lds_words(n):
    """Return a down wave's LDS block of n words."""
    return -(-n // 256) * 256


def st_dev(v, region, i):
    """Store v at word i of scratch ``region`` at device scope."""
    bo.buffer_store(v, rsrc(region.value), i, cache_modifier=CM_DEV)


@flyc.jit
def take_ug_task(c):
    """Take this CTA's next ug task from the launch queue."""
    if c["tid"] == 0:
        at = c["ugq"].value + fx.Int64(c["tag"] * 4)
        ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
        task = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
        fx.ptr_store(task, c["tab"] + c["rs"].queue0)
    gpu.barrier()
    return fx.ptr_load(c["tab"] + c["rs"].queue0)


@flyc.jit
def stage_ug(c, task):
    """Run one ug task for a single token tile: GEMV, silu x up, MXFP8 requant into MID."""
    s, tid, lane, tab = c["S"], c["tid"], c["lane"], c["tab"]
    rs = c["rs"]
    ug_parts = rs.ug_parts
    u = task // ug_parts
    if u < c["rs"].n_union(tab, s):
        e = c["rs"].union_expert(tab, s, u)
        # the slot's picks, a column each (a column past them repeats the last)
        first = c["rs"].slot_first(tab, u)
        count = c["rs"].slot_first(tab, u + 1) - first
        pick = c["rs"].pick_at(tab, first + fx.min(lane % 16, count - 1))
        ug_pass(c, e, task % ug_parts * rs.ug_groups, first, count, pick // rs.topk)
        publish(c["put"], c["ugf"], task, 1, tid == 0)
    gpu.barrier()


def ug_wave_pair(c, part0):
    """Return this wave's share of an ug task: (group, gate tile, K slice, in real width)."""
    wave, slices = c["wave"], c["rs"].ug_k_slices
    p = wave // (2 * slices)
    b = (part0 + p) * 2 + wave % 2
    return p, 2 * b, wave // 2 % slices, part0 + p < c["d"].inter_real // UG_PART


def ug_red_slot(rs, p, bb, ks, t):
    """Return RED's 64-lane slot of an ug task's partial."""
    return ((p * 2 + bb) * rs.ug_k_slices + ks) * 2 + t


def pairwise_sum(vs):
    """Sum ``vs`` as a balanced tree, neighbours first: (v0 + v1) + (v2 + v3)."""
    while len(vs) > 1:
        vs = [vs[i] + vs[i + 1] for i in range(0, len(vs), 2)]
    return vs[0]


def ug_tile_task(c, task):
    """Return ug task ``task``'s expert, first group, first pick and pick count."""
    tab, rs, s = c["tab"], c["rs"], c["S"]
    ug_parts = rs.ug_parts
    tile = udiv_u(c, task, ug_parts)
    u = rs.tile_slot(tab, tile)
    first = mplan.tile_pick0(rs.slot_first(tab, u), tile, rs.tile_first(tab, u))
    count = rs.slot_first(tab, u + 1) - first
    return (
        rs.union_expert(tab, s, u),
        umod_u(c, task, ug_parts) * rs.ug_groups,
        first,
        count,
    )


@flyc.jit
def stage_ug_tile(c, task, total):
    """Run ug task ``task`` of ``total`` for one pick tile, then the next queued task."""
    tid, lane = c["tid"], c["lane"]
    e, part0, first, count = ug_tile_task(c, task)
    gather_x8r(c, first, count)
    ug_pass(c, e, part0, first, count, fx.min(umod_u(c, lane, 16), count - 1))
    nxt = (total > BLOCKS).select(take_ug_task(c) + BLOCKS, total)
    # the epilogue's MID stores done before the flag
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if tid == 0:
        c["put"](c["ugf"], task, 1)
    return nxt


@flyc.jit
def stage_ug_queued(c, task, total, base=BLOCKS):
    """Run ug task ``task`` of ``total`` for one token tile, then the next queued task."""
    stage_ug(c, task)
    return (total > base).select(take_ug_task(c) + base, total)


@flyc.jit
def stage_ug_static(c, task, gather=True):
    """Run ug task ``task`` of a statically placed multi-token round (``gather``:
    load the pick tile's rows; a CTA that takes a tile's parts in turn keeps them)."""
    tid, lane = c["tid"], c["lane"]
    e, part0, first, count = ug_tile_task(c, task)
    if gather:
        gather_x8r(c, first, count)
    ug_pass(c, e, part0, first, count, fx.min(umod_u(c, lane, 16), count - 1))
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if tid == 0:
        c["put"](c["ugf"], task, 1)


@flyc.jit
def ug_pass(c, e, part0, first, count, col):
    """Run an ug task's GEMV and epilogue for the slot's picks first .. first + min(count, 16)."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a, d, rs = c["args"], c["d"], c["rs"]
    p, rg0, ks, real = ug_wave_pair(c, part0)
    # a group in the padding has zero weights: skip its GEMV, still write its zero MID
    acc = fx.Vector.filled(8, 0.0, fx.Float32)
    if real:
        acc = gemv_fp4_pair(
            c,
            a["w13"],
            a["w13_s"],
            e,
            2 * d.inter,
            HIDDEN,
            rg0,
            ks,
            c["xl"],
            c["xsl"],
            HIDDEN // 32,
            col,
        )
    for t in range_constexpr(2):
        slot = ug_red_slot(rs, p, wave % 2, ks, t)
        fx.ptr_store(
            fx.Vector.from_elements([acc[4 * t + q] for q in range(4)], fx.Float32),
            red + (slot * 64 + lane) * 4,
        )
    gpu.barrier()
    # thread (p, j, i): group p, pick j, intermediate column 32 part + i
    cols = rs.tile_picks
    for pas in range_constexpr(0, rs.ug_groups * cols * UG_PART, THREADS):
        ug_epilogue(c, part0, pas + tid, first, count)


@flyc.jit
def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_of, live):
    """Wait on each token's X8RDY, then load its MXFP8 row into LDS."""
    tid = c["tid"]
    if const_expr(isinstance(live, int)):
        # one thread polls every row's flag: a thread a row on the same words floods
        # the fabric the rows arrive through (a wide wait's re-polls)
        if tid == 0:
            c["poll"]([(c["x8rdy"], token_of(j), 1) for j in range(live)])
    else:
        if tid < TILE:
            c["poll"]([(c["x8rdy"], token_of(fx.min(tid, live - 1)), 1)])
    gpu.barrier()
    if const_expr(
        isinstance(live, int) and c["rs"].tp == 4 and c["rs"].experts == EXPERTS
    ):
        load_x8_rows_all(c, words_mb, codes_mb, xl, xsl, token_of, live)
        gpu.barrier()
        return
    for mb, width, dst in ((words_mb, X8_WORDS, xl), (codes_mb, HIDDEN // 32, xsl)):
        quads = width // 4
        for i in range_constexpr(-(-TILE * quads // THREADS)):
            q = tid + THREADS * i
            row = udiv_u(c, q, quads)
            if (q < TILE * quads) & (row < live):
                v = fx.Vector(
                    bo.buffer_load(
                        rsrc(c[mb].value),
                        token_of(row) * width + umod_u(c, q, quads) * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                fx.ptr_store(v, dst + (row * lds_row(width) + umod_u(c, q, quads) * 4))
    gpu.barrier()


@flyc.jit
def load_x8_rows_all(c, words_mb, codes_mb, xl, xsl, token_of, live):
    """``load_x8_rows`` of every token: every load issued before the first store."""
    tid = c["tid"]
    got = []
    for mb, width, dst in ((words_mb, X8_WORDS, xl), (codes_mb, HIDDEN // 32, xsl)):
        quads = width // 4
        for i in range_constexpr(-(-live * quads // THREADS)):
            q = fx.min(tid + THREADS * i, live * quads - 1)
            row = q // quads
            at = token_of(row) * width + q % quads * 4
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(c[mb].value),
                    at,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            got.append((tid + THREADS * i, row, v, dst, width, quads))
    for gi in range_constexpr(len(got)):
        q, row, v, dst, width, quads = got[gi]
        if q < live * quads:
            fx.ptr_store(v, dst + (row * lds_row(width) + q % quads * 4))


def gather_x8r(c, first, count):
    """Load the X8R rows of the slot's picks first .. first + min(count, 16) into LDS."""
    tab, topk = c["tab"], c["rs"].topk

    def token(j):
        return udiv_u(c, c["rs"].pick_at(tab, first + fx.min(j, count - 1)), topk)

    load_x8_rows(c, "x8r", "x8rs", c["x8rl"], c["x8rsl"], token, fx.min(count, TILE))


@flyc.jit
def ug_epilogue(c, part0, idx, first, count):
    """Quantize thread ``idx``'s silu x up value into MID, its group's scale code into MIDS."""
    lane, red, d, rs = c["lane"], c["red"], c["d"], c["rs"]
    cols = rs.tile_picks
    if idx < rs.ug_groups * cols * UG_PART:
        p = udiv_u(c, idx, cols * UG_PART)
        part = part0 + p
        t = udiv_u(c, umod_u(c, idx, cols * UG_PART), UG_PART)
        i = umod_u(c, idx, UG_PART)
        tile = udiv_u(c, i, 16)
        r = umod_u(c, i, 16)
        at = (16 * udiv_u(c, r, 4) + t) * 4 + umod_u(c, r, 4)
        g, up = [
            pairwise_sum(
                [
                    fx.ptr_load(red + ug_red_slot(rs, p, tile, ks, t) * 64 * 4 + at)
                    for ks in range(rs.ug_k_slices)
                ]
            )
            for t in range(2)
        ]
        gc = fx.min(g, fx.Float32(LIMIT))
        uc = fx.max(fx.min(up, fx.Float32(LIMIT)), fx.Float32(-LIMIT))
        sig = hw_rcp(fx.Float32(1.0) + hw_exp2(gc * fx.Float32(-LOG2E)))
        # stage-2 input quant (fused_mx_quant_moe_sort): amax floored 1e-10, ceil code, RNE
        v = bf16_round(gc * sig * uc)
        amax = fx.max(butterfly(abs(v), (1, 2, 4, 8, 16), fx.max), fx.Float32(1e-10))
        code = code_ceil(amax * fx.Float32(1.0 / FP8_MAX))
        q8 = clamp_fp8(v * rcp_pow2(code))
        nb = [
            lane_gather(q8.bitcast(fx.Int32), fx.min(lane + q, 63)).bitcast(fx.Float32)
            for q in range(1, 4)
        ]
        # 4 threads' bytes -> one word
        word = fp8_pack4(q8, *nb)
        row = first + t
        if (umod_u(c, i, 4) == 0) & (t < count):
            st_dev(word, c["mid"], row * d.mid_words + part * 8 + udiv_u(c, i, 4))
        if (i == 0) & (t < count):
            st_dev(code, c["mids"], mid_code_index(d, row, part))


# ---------------------------------------------------------------- down
@flyc.jit
def stage_down(c, tasks, dsh_rank=None, adjacent=False):
    """Run the CTA's down tasks: routed experts of U, the shared expert, their sum pushed to every rank.

    ``dsh_rank``: the shared rows were offloaded (``dsh_offload`` ran them; ``dsh_fill`` takes them).
    ``adjacent``: the two tasks are an even/odd row-tile pair, which share one E8M0 block.
    """
    s, wave, tab, d = c["S"], c["wave"], c["tab"], c["d"]
    n = len(tasks)
    nu = c["rs"].n_union(tab, s)
    sl = c["wsl"] + wave * wsl_words(d)
    sw = down_scale_words(d)
    # slots of U a round: the loads of a round stay the same
    slots = DOWN_R_MAX // n
    per_round = WAVES * slots
    rounds = (nu + per_round - 1) // per_round
    # the shared expert's down projection first: its input is ready long before the routed results
    if const_expr(dsh_rank is None):
        down_shared(c, tasks)
    if const_expr(down_pipe(c["rs"]) and n in DOWN_PIPE_N):
        down_rounds_pipe(c, tasks, nu, sl, sw, slots, per_round)
        down_sums(c, tasks, dsh_rank)
        return
    for rnd in range(0, rounds, 1):
        for i in range_constexpr(slots):
            # a slot past U (the round's tail) computes nothing: its stores are
            # masked, so skip its flag wait and weight loads too rather than run
            # the last slot's work again
            u = wave + WAVES * (slots * rnd + i)
            if u < nu:
                first = c["rs"].slot_first(tab, u)
                # the slot's flag loads go out ahead of its weights (loads return in
                # issue order: behind them, a flag set long before would wait for
                # every weight)
                flags = [(c["ugf"], f, 1) for f in down_ug_flags(c, [u])]
                early = c["poll_issue"](flags)
                svs, avs = down_slot_weights(
                    c, tasks, c["rs"].union_expert(tab, s, u), adjacent
                )
                c["poll_wait"](flags, early)
                count = c["rs"].slot_first(tab, u + 1) - first
                mids = mid_operands(c, first, count)
                for j in range_constexpr(n):
                    slj = sl + ((0 if adjacent else j) * slots + i) * sw
                    if const_expr(not adjacent or j == 0):
                        scale_block_store(c, svs[0 if adjacent else j], slj)
                    down_mfma(
                        c,
                        j,
                        tasks[j],
                        slj,
                        mids,
                        first,
                        count,
                        avs[j],
                        True,
                    )
                # a slot of more than 16 picks: its next pick tile's rows
                if const_expr(s > TILE):
                    for j0 in range_constexpr(TILE, s, TILE):
                        if j0 < count:
                            more = mid_operands(c, first + j0, count - j0)
                            for j in range_constexpr(n):
                                down_mfma(
                                    c,
                                    j,
                                    tasks[j],
                                    sl + ((0 if adjacent else j) * slots + i) * sw,
                                    more,
                                    first + j0,
                                    count - j0,
                                    avs[j],
                                    True,
                                )
    down_sums(c, tasks, dsh_rank)


def down_sums(c, tasks, dsh_rank):
    """``stage_down``'s end: each task's routed and shared rows summed."""
    gpu.barrier()
    if const_expr(dsh_rank is not None):
        dsh_fill(c, dsh_rank)
    for t0, nn in token_tiles(c["S"]):
        for j in range_constexpr(len(tasks)):
            down_combine(c, tasks[j], j, t0, nn)


def down_pipe(rs) -> bool:
    """Whether a two-task CTA's down rounds run ``down_rounds_pipe``.

    TP2 only: its narrower K is where the pipelined rounds were tuned; TP4
    keeps the generic rounds the stock builds."""
    return rs.tp == 2 and rs.picks > DOWN_PIPE_PICKS


def pipe_mids_words(rs, p):
    """``down_rounds_pipe``'s MIDS block of ``p`` picks: a word a code."""
    d = rs.dims
    return -(-p * (d.inter // 32) // 4) * 4


@flyc.jit
def mid_rows_to_lds(c, row0, rows, r0, live):
    """MID and MIDS rows row0 .. row0 + rows -> LDS ``dmid`` / ``dmids`` at row - ``r0``."""
    d = c["d"]
    rows_to_lds(c, c["mid"], c["dmid"], d.mid_words * 4, row0, rows, r0, live)
    rows_to_lds(c, c["mids"], c["dmids"], d.inter // 32 * 4, row0, rows, r0, live)


@flyc.jit
def rows_to_lds(c, region, lds, rb, row0, rows, r0, live):
    """Copy ``rows`` rows of ``rb`` bytes from ``region`` into LDS, a lane 16 B a pass."""
    lane = c["lane"]
    base = uniform(fx.Int32(fx.ptrtoint(lds)) + (row0 - r0) * rb)
    nbytes = rows * rb
    for k in range(0, (nbytes + 1023) // 1024, 1):
        off = k * 1024 + lane * 16
        if live & (off < nbytes):
            ptr = fx.inttoptr(
                fx.PointerType.get(T.i8, fx.AddressSpace.Shared),
                fx.Int64(base + uniform(k * 1024)),
            )
            at, z = row0 * rb + off, fx.Int32(0)
            rocdl.raw_ptr_buffer_load_lds(
                rsrc(region.value), fx.to_llvm_ptr(ptr), fx.Int32(16), at, z, z, CM_DEV
            )


@flyc.jit
def down_rounds_pipe(c, tasks, nu, sl, sw, slots, per_round):
    """``stage_down``'s rounds of a two-task CTA, pipelined: round r + 1's
    weights and the first load of its ug flags go out past round r's MFMA, the
    picks' MID rows straight into LDS for the round's ``down_slot``."""
    nr = (nu + per_round - 1) // per_round
    w = down_weight_loads(c, tasks, down_experts(c, 0, slots, nu))
    pk = ug_flags_peek(c, down_round_ucs(c, 0, slots, nu))
    for rp in range(0, (nr + 1) // 2, 1):
        wb, pkb = down_round_pipe(c, tasks, nu, sl, sw, slots, per_round, 2 * rp, w, pk)
        w, pk = down_round_pipe(
            c, tasks, nu, sl, sw, slots, per_round, 2 * rp + 1, wb, pkb
        )


@flyc.jit
def down_round_pipe(c, tasks, nu, sl, sw, slots, per_round, rnd, w, pk):
    """Round ``rnd`` on weights ``w`` and the flags' early load ``pk``; returns
    the next round's (weights, flags' load)."""
    s, wave, tab = c["S"], c["wave"], c["tab"]
    n = len(tasks)
    cap = c["pipe_picks"]
    svs, avs = w
    us = [wave + WAVES * (slots * rnd + i) for i in range(slots)]
    ucs = [fx.min(u, nu - 1) for u in us]
    firsts = [c["rs"].slot_first(tab, u) for u in ucs]
    gpu.barrier()
    ug_flags_settle(c, ucs, pk)
    counts = [c["rs"].slot_first(tab, u + 1) - f for u, f in zip(ucs, firsts)]
    r0 = uniform(c["rs"].slot_first(tab, fx.min(per_round * rnd, nu)))
    r1 = uniform(c["rs"].slot_first(tab, fx.min(per_round * (rnd + 1), nu)))
    es = down_experts(c, rnd + 1, slots, nu)
    npk = ug_flags_peek(c, down_round_ucs(c, rnd + 1, slots, nu))
    for q in range_constexpr(len(svs)):
        scale_block_store(c, svs[q], sl + q * sw)
    fits = r1 - r0 <= cap
    if fits:
        for i in range_constexpr(slots):
            mid_rows_to_lds(c, uniform(firsts[i]), uniform(counts[i]), r0, us[i] < nu)
    nw = down_weight_loads(c, tasks, es)
    rocdl.sched_barrier(0)
    for i in range_constexpr(slots):
        # a wave past U has nothing to write: skip its MID copy and MFMAs
        if us[i] < nu:
            sls = [sl + (j * slots + i) * sw for j in range(n)]
            ais = [avs[j * slots + i] for j in range(n)]
            for j0 in range_constexpr(0, s, TILE):
                tile = (c, tasks, sls, ais, plus(j0, firsts[i]), counts[i] - j0, r0)
                if const_expr(j0 == 0) or j0 < counts[i]:
                    down_slot_pick_tile(*tile, True, fits)
    return nw, npk


def down_round_ucs(c, rnd, slots, nu):
    wave = c["wave"]
    return [fx.min(wave + WAVES * (slots * rnd + i), nu - 1) for i in range(slots)]


def ug_flag_specs(c, ucs):
    return [(c["ugf"], f, 1) for f in down_ug_flags(c, ucs)]


def ug_flags_peek(c, ucs):
    """The first load of a down round's ug flags (``poll_issue``), issued a round early."""
    return c["poll_issue"](ug_flag_specs(c, ucs))


@flyc.jit
def ug_flags_settle(c, ucs, first):
    """Wait, under the guard, for the round's ug flags from their early load ``first``."""
    c["poll_wait"](ug_flag_specs(c, ucs), first)


@flyc.jit
def down_slot_pick_tile(c, tasks, sls, avs, first, count, r0, live, fits):
    """One pick tile of a round's slot: the LDS block when it fit, else MID."""
    if fits:
        down_slot(c, tasks, sls, avs, first, count, live, r0)
    else:
        down_slot(c, tasks, sls, avs, first, count, live)


DOWN_REG_CHUNK = 2  # K steps of MID operands a chunk


@flyc.jit
def down_slot(c, tasks, sls, avs, first, count, live, r0=None):
    """``down_mfma`` of each of ``tasks`` on one slot, the same MFMAs on the same
    words in the same order, the picks' B operands from the round's LDS block
    (row - ``r0``) or from MID ``DOWN_REG_CHUNK`` K steps at a time."""
    lane, tab, d = c["lane"], c["tab"], c["d"]
    n, steps, lds = len(tasks), d.inter // 128, r0 is not None
    sas = [lds_scales_half(sls[j], task_half(tasks[j]), lane, steps) for j in range(n)]
    jj, g = lane & 15, lane >> 4
    col = fx.min(jj, count - 1)
    row = first + col - r0 if lds else first + col
    lane_word = row * d.mid_words + g * 4
    lane_word = lane_word if lds else fresh(lane_word)
    cbase = mid_code_index(d, row, g)
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    accs = [[zero for _ in range(DOWN_CHAINS)] for _ in range(n)]

    def operand(st):
        halves = []
        for h in range_constexpr(2):
            at = lane_word + (st * 32 + 16 * h)
            if const_expr(lds):
                v4 = fx.Vector.make_type(4, fx.Int32)
                v = fx.Vector(fx.ptr_load(c["dmid"] + at, result_type=v4))
            else:
                v = ld_vec(c["mid"].value, at, 4, cm=CM_DEV)
            if const_expr(st * 128 + 64 * h + 48 >= d.inter_real):
                past = st * 128 + 64 * h + 16 * g >= d.inter_real
                v = fx.Vector.from_elements(
                    [past.select(fx.Int32(0), v[q]) for q in range(4)], fx.Int32
                )
            halves.append(v)
        bv = fp8_operand(halves)
        if const_expr(lds):
            sb = fx.ptr_load(c["dmids"] + (cbase + st))
        else:
            sb = fx.Int32(ld_vec(c["mids"].value, cbase + st, 1, cm=CM_DEV))
        if const_expr((st + 1) * 128 > d.inter_real):
            past = (4 * st + g) * 32 >= d.inter_real
            sb = past.select(fx.Int32(UNIT_SCALE), sb)
        return bv, sb

    chunk = 1 if lds else DOWN_REG_CHUNK
    for c0 in range_constexpr(0, steps, chunk):
        sts = list(range(c0, min(steps, c0 + chunk)))
        ops = [operand(st) for st in sts]
        for (bv, sb), st in zip(ops, sts):
            for j in range_constexpr(n):
                h = st % DOWN_CHAINS
                accs[j][h] = mfma_scaled(
                    avs[j][st], bv, accs[j][h], sas[j][st], sb, FP4, FP8
                )
    pick = c["rs"].pick_at(tab, first + col)
    for j in range_constexpr(n):
        acc = accs[j][0]
        for h in range_constexpr(1, DOWN_CHAINS):
            acc = acc + accs[j][h]
        for q in range_constexpr(4):
            r = 4 * (lane >> 4) + q
            if live & (jj < count):
                contrib_store(c, j, pick * 16 + r, acc[q])


def task_half(task):
    """``task % 2`` of a task id >= 0 (traced: a mask, not a signed remainder)."""
    return task % 2 if isinstance(task, int) else task & 1


def down_experts(c, rnd, slots, nu):
    """Round ``rnd``'s (expert, live) of this wave's slots of U."""
    s, wave, tab = c["S"], c["wave"], c["tab"]
    us = [wave + WAVES * (slots * rnd + i) for i in range(slots)]
    return [(c["rs"].union_expert(tab, s, fx.min(u, nu - 1)), u < nu) for u in us]


def down_weight_loads(c, tasks, es):
    """``down_weights``' loads for (expert, live) ``es`` (a slot past U loads the last again)."""
    a, d = c["args"], c["d"]
    svs = [
        scale_block_loads(c, a["w2_s"], e * HIDDEN + t * 16, d.down_scale_cols)
        for t in tasks
        for e, _ in es
    ]
    k, ss = d.inter, d.inter // 128
    avs = [
        fp4_tile_weights(c, a["w2"], e, HIDDEN, k, t, 0, ss, d.inter_real)
        for t in tasks
        for e, _ in es
    ]
    return svs, avs


@flyc.jit
def take_down_rank(c):
    """Return this CTA's arrival rank at the down stage."""
    if c["tid"] == 0:
        at = c["dq"].value + fx.Int64(c["tag"] * 4)
        ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
        rank = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
        fx.ptr_store(rank, c["tab"] + c["rs"].queue0)
    gpu.barrier()
    return fx.ptr_load(c["tab"] + c["rs"].queue0)


def down_slot_weights(c, tasks, e, adjacent=False):
    """Issue one slot's scale and weight loads: a task's tile of expert ``e``.

    ``adjacent``: the two even/odd tasks share one 32-row E8M0 block, loaded once.
    """
    a, d = c["args"], c["d"]
    scale_tasks = tasks[:1] if adjacent else tasks
    svs = [
        scale_block_loads(c, a["w2_s"], e * HIDDEN + task * 16, d.down_scale_cols)
        for task in scale_tasks
    ]
    avs = [
        fp4_tile_weights(
            c, a["w2"], e, HIDDEN, d.inter, task, 0, d.inter // 128, d.inter_real
        )
        for task in tasks
    ]
    return svs, avs


def down_weights(c, tasks, rnd, slots, nu):
    """Issue ``stage_down`` round ``rnd``'s scale and weight loads; a slot past U reloads the last."""
    s, wave, tab, a, d = c["S"], c["wave"], c["tab"], c["args"], c["d"]
    us = [wave + WAVES * (slots * rnd + i) for i in range(slots)]
    es = [c["rs"].union_expert(tab, s, fx.min(u, nu - 1)) for u in us]
    svs = [
        scale_block_loads(c, a["w2_s"], e * HIDDEN + task * 16, d.down_scale_cols)
        for task in tasks
        for e in es
    ]
    avs = [
        fp4_tile_weights(
            c, a["w2"], e, HIDDEN, d.inter, task, 0, d.inter // 128, d.inter_real
        )
        for task in tasks
        for e in es
    ]
    return svs, avs


def mid_operands(c, first, count):
    """Load the MFMA B operands of picks first .. first + min(count, 16) from MID into registers."""
    lane, d = c["lane"], c["d"]
    j = lane // 16
    row = first + fx.min(lane % 16, count - 1)
    steps = d.inter // 128
    # a constant offset after an opaque lane word folds into the immediate (no extra VGPR)
    lane_word = fresh(row * d.mid_words + j * 4)
    bvs = []
    for st in range_constexpr(steps):
        halves = []
        for h in range_constexpr(2):
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(c["mid"].value),
                    lane_word + (st * 32 + 16 * h),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            if const_expr(st * 128 + 64 * h + 48 >= d.inter_real):
                # MID past the real intermediate is stale: zero it, as NaN * a zero weight is NaN
                past = st * 128 + 64 * h + 16 * j >= d.inter_real
                v = past.select(fx.Vector.filled(4, 0, fx.Int32), v)
            halves.append(v)
        bvs.append(fp8_operand(halves))
    # this lane's codes, one a K step, contiguous in MIDS: 4 a load
    base = mid_code_index(d, row, j)
    sbs = []
    for w0 in range_constexpr(0, steps, 4):
        n = min(4, steps - w0)
        v = bo.buffer_load(
            rsrc(c["mids"].value),
            base + w0,
            vec_width=n,
            dtype=T.i32,
            cache_modifier=CM_DEV,
        )
        if const_expr(n == 1):
            sbs.append(fx.Int32(v))
        else:
            v = fx.Vector(v)
            sbs += [v[k] for k in range(n)]
    for st in range_constexpr(steps):
        if const_expr((st + 1) * 128 > d.inter_real):
            # a group past the real intermediate has no code written either
            past = (4 * st + j) * 32 >= d.inter_real
            sbs[st] = past.select(fx.Int32(UNIT_SCALE), sbs[st])
    return bvs, sbs


def mid_code_index(d, row, group):
    """Return the MIDS word of pick row ``row``'s MXFP8 group ``group``."""
    steps = d.inter // 128
    return row * (d.inter // 32) + (group & 3) * steps + (group >> 2)


def down_ug_flags(c, ucs):
    """Return this lane's ug flags of a down round's slots."""
    rs = c["rs"]
    ug_parts = rs.ug_parts
    per_slot = rs.slot_tiles * ug_parts if rs.multi else ug_parts
    n = len(ucs) * per_slot
    return [
        _down_ug_flag(c, ucs, fx.min(c["lane"] + 64 * j, n - 1), per_slot)
        for j in range(-(-n // 64))
    ]


def _down_ug_flag(c, ucs, f, per_slot):
    rs, tab = c["rs"], c["tab"]
    ug_parts = rs.ug_parts
    mine = ucs[0]
    for i in range_constexpr(1, len(ucs)):
        mine = (f // per_slot == i).select(ucs[i], mine)
    if const_expr(not rs.multi):
        return mplan.ug_flag(mine, f % ug_parts, ug_parts)
    tile0 = rs.tile_first(tab, mine)
    tiles = rs.tile_first(tab, mine + 1) - tile0
    return mplan.ug_flag(
        mplan.polled_tile(tile0, tiles, f % per_slot // ug_parts),
        f % ug_parts,
        ug_parts,
    )


@flyc.jit
def down_shared(c, tasks, put_unit=None):
    """Run the shared expert's down projection of ``tasks``' rows for every token into LDS.

    ``put_unit``: the last task's rows also to SDX unit ``put_unit`` (``dsh_offload``).
    """
    s, tid, red, d = c["S"], c["tid"], c["red"], c["d"]
    a = c["args"]
    shops = [
        gemv_fp8_loads(c, a["sw2"], a["sw2_s"], d.sh_inter, task, row_major=True)
        for task in tasks
    ]
    for t0, nn in token_tiles(s):
        load_smid_tile(c, t0, nn, d.sh_inter // 32)
        for j in range_constexpr(len(tasks)):
            gemv_fp8_mfmas(
                c, d.sh_inter, c["shared_xl"], c["shared_xsl"], red, shops[j], rows=nn
            )
            gpu.barrier()
            if tid < ROWS * nn:
                r, tl = tid % ROWS, tid // ROWS
                v = row_sum(red, r, tl)
                at = (j * s + plus(t0, tl)) * ROWS + r
                fx.ptr_store(bf16_round(v).bitcast(fx.Int32), c["sdl"] + at)
                if const_expr(put_unit is not None and j == len(tasks) - 1):
                    c["put"](
                        c["sdx"],
                        (put_unit * s + plus(t0, tl)) * ROWS + r,
                        bf16_round(v),
                    )
            gpu.barrier()


@flyc.jit
def down_combine(c, task, j, t0, n):
    """Down task ``task`` for tokens t0 .. t0 + n: routed sum in top-k order plus shared, pushed to every rank."""
    s, tid, d, tab = c["S"], c["tid"], c["d"], c["tab"]
    topk = c["rs"].topk
    multi = c["rs"].multi
    if tid < ROWS * n:
        r = tid & 15 if multi else tid % ROWS
        tl = tid >> 4 if multi else tid // ROWS
        t = plus(t0, tl)
        shared = fx.ptr_load(c["sdl"] + ((j * s + t) * ROWS + r)).bitcast(fx.Float32)
        # aiter's stage 2 rounds to bf16 at every add; here in top-k order
        routed = fx.Float32(0.0)
        for k in range_constexpr(topk):
            w = c["rs"].route_w(tab, s, t, k)
            v = contrib_load(c, j, (t * topk + k) * 16 + r)
            routed = bf16_round(routed + bf16_round(v * w))
        fx.ptr_store(bf16_round(routed + shared), c["pair"] + tid)
    gpu.barrier()
    if tid < ROWS * n // 2:
        rp = tid & 7 if multi else tid % (ROWS // 2)
        tl = tid >> 3 if multi else tid // (ROWS // 2)
        t = plus(t0, tl)
        v0 = fx.ptr_load(c["pair"] + (tl * ROWS + 2 * rp))
        v1 = fx.ptr_load(c["pair"] + (tl * ROWS + 2 * rp + 1))
        col = task * ROWS + 2 * rp
        own = c["own"]
        for p in range_constexpr(d.tp):
            dst = preg(c["peer_addr"](p), c["ffn_off"], "ffn")
            if const_expr(own is None):
                c["put_bf"](dst, 2 * region_pair(c["rank"], t, s, col), [v0, v1])
            else:
                # token parallel: to the row's owner alone, at its row there
                if t // own == p:
                    pair = region_pair(c["rank"], t - p * own, own, col)
                    c["put_bf"](dst, 2 * pair, [v0, v1])
    gpu.barrier()


@flyc.jit
def down_mfma(c, j, task, sl, mid, first, count, av, live):
    """Run down task ``task``'s routed MFMA on one slot of U."""
    lane, tab, d = c["lane"], c["tab"], c["d"]
    multi = c["rs"].multi
    sas = lds_scales(
        c,
        sl,
        task % 2 * 16 + (lane & 15 if multi else lane % 16),
        lane,
        0,
        d.inter // 128,
        d.down_scale_cols,
    )
    jj = lane & 15 if multi else lane % 16
    col = fx.min(jj, count - 1)
    bvs, sbs = mid
    # the K steps on DOWN_CHAINS accumulators in turn, summed in order
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(DOWN_CHAINS)]
    for i in range_constexpr(len(av)):
        h = i % DOWN_CHAINS
        accs[h] = mfma_scaled(av[i], bvs[i], accs[h], sas[i], sbs[i], FP4, FP8)
    acc = accs[0]
    for h in range_constexpr(1, DOWN_CHAINS):
        acc = acc + accs[h]
    pick = c["rs"].pick_at(tab, first + col)
    for q in range_constexpr(4):
        r = 4 * ((lane >> 4) if multi else (lane // 16)) + q
        if live & (jj < count):
            contrib_store(c, j, pick * 16 + r, acc[q])


@flyc.jit
def dsh_fill(c, rank):
    """A two-task CTA (arrival ``rank`` < ``DOWN_EXTRA``) polls both its tiles'
    shared rows from SDX into LDS ``sdl`` [j][token][16 rows], one batch."""
    s, tid = c["S"], c["tid"]
    per = s * ROWS
    if rank < DOWN_EXTRA:
        idxs = [plus(pas, tid) for pas in range(0, 2 * per, THREADS)]
        specs = []
        for idx in idxs:
            ic = fx.min(idx, 2 * per - 1)
            unit = (ic < per).select(rank + DOWN_EXTRA, rank)
            specs.append((c["sdx"], unit * per + ic % per, 1))
        got = c["poll"](specs)
        for i in range_constexpr(len(idxs)):
            if idxs[i] < 2 * per:
                fx.ptr_store(got[i][0], c["sdl"] + idxs[i])
    gpu.barrier()


@flyc.jit
def dsh_offload(c, own, rank):
    """The shared down offload by arrival rank: a two-task CTA publishes its own
    tile (DPB); a one-task CTA of rank ``DOWN_EXTRA`` .. ``3 * DOWN_EXTRA`` runs
    its own tile's shared rows and offloaded unit ``rank - DOWN_EXTRA`` (-> SDX);
    the rest their own."""
    tid = c["tid"]
    u = rank - DOWN_EXTRA
    if rank < DOWN_EXTRA:
        if tid == 0:
            c["put"](c["dpb"], rank, own)
    elif u < DSH_UNITS:
        if tid == 0:
            fx.ptr_store((fx.Int32(BLOCKS) + u).bitcast(fx.Float32), c["pair"])
        if u >= DOWN_EXTRA:
            got = c["poll"]([(c["dpb"], fx.max(u - DOWN_EXTRA, 0), 1)])
            if tid == 0:
                fx.ptr_store(got[0][0].bitcast(fx.Float32), c["pair"])
        gpu.barrier()
        off = fx.ptr_load(c["pair"]).bitcast(fx.Int32)
        gpu.barrier()
        down_shared(c, [own, off], put_unit=u)
    else:
        down_shared(c, [own])


def contrib_store(c, j, i, v):
    """Task j's routed contribution word i (``[pick (t, k)][16 rows]`` f32 bits)."""
    fx.ptr_store(v.bitcast(fx.Int32), c["contrib"] + (j * c["rs"].picks * 16 + i))


def contrib_load(c, j, i):
    return fx.ptr_load(c["contrib"] + (j * c["rs"].picks * 16 + i)).bitcast(fx.Float32)


# ---------------------------------------------------------------- loaders


@flyc.jit
def load_smid_tile(c, t0, n, groups):
    """Load the shared expert's MXFP8 intermediate of tokens t0 .. t0 + n into LDS."""
    tid, words = c["tid"], c["d"].sh_inter // 4
    poll_copy(
        c,
        tid,
        THREADS,
        [
            (c["smq"], lambda u: plus(t0 * words, u), n * words, c["shared_xl"], words),
            (
                c["smc"],
                lambda u: plus(t0 * groups, u),
                n * groups,
                c["shared_xsl"],
                groups,
            ),
        ],
    )
    gpu.barrier()


# ---------------------------------------------------------------- reduce
@flyc.jit
def stage_reduce(c, task):
    """Sum columns ``RED_COLS`` task .. of the TP partials in rank order, fp32 -> bf16 -> ``out``."""
    s, tid = c["S"], c["tid"]
    for pas in range_constexpr(0, s * RED_COLS // 2, THREADS):
        reduce_pair(c, task, pas + tid)


@flyc.jit
def reduce_pair(c, task, idx):
    """Thread ``idx``'s column pair of token ``idx // (RED_COLS // 2)``."""
    s, tp = c["S"], c["d"].tp
    a = c["args"]
    if idx < s * RED_COLS // 2:
        t = idx // (RED_COLS // 2)
        col = task * RED_COLS + 2 * (idx % (RED_COLS // 2))
        own = preg(c["sym"], c["ffn_off"], "ffn")
        # a masked re-poll: only the ranks still to land are read again
        acc0, acc1 = sum_partials(
            c["poll_masked"], own, lambda src: region_pair(src, t, s, col), tp
        )
        bo.buffer_store(acc0.to(fx.BFloat16), rsrc(a["out"]), t * HIDDEN + col)
        bo.buffer_store(acc1.to(fx.BFloat16), rsrc(a["out"]), t * HIDDEN + col + 1)


def moe_smem(s, rs):
    """The MoE stages' LDS."""

    @fx.struct
    class Smem:
        # an ug task's partial C: 2 tiles a wave (``ug_red_slot``)
        red: fx.Array[fx.Float32, 2 * WAVES * 64 * 4, 16]
        tab: fx.Array[fx.Int32, rs.tab_words, 16]
        pair: fx.Array[fx.Float32, ROWS * s, 16]
        # one stage's buffers at a time (``stage_lds``)
        stage: fx.Array[fx.Int32, sum(stage_lds(s, rs)["words"].values()), 16]

    return Smem


def stage_lds(s, rs):
    """Word offsets into ``Smem.stage`` of the buffers that only one stage reads."""
    d = rs.dims
    # the x tile the shared / ug stages hold (every token's up to one tile)
    rows = tile_rows(s)
    x8 = rows * lds_row(X8_WORDS)
    groups = rows * lds_row(HIDDEN // 32)
    wsl = WAVES * wsl_words(d)
    shared_xl = rows * lds_row(d.sh_inter // 4) + lds_tail(d.sh_inter)
    shared_xsl = rows * lds_row(d.sh_inter // 32)
    contrib = 2 * rs.picks * 16  # two down tasks' at most
    offsets = {
        "x8l": 0,
        "x8sl": x8,
        "wsl": 0,
        "x8rl": wsl,
        "x8rsl": wsl + x8,
        "shared_xl": wsl,
        "shared_xsl": wsl + shared_xl,
        "contrib": wsl + shared_xl + shared_xsl,
        "sdl": wsl + shared_xl + shared_xsl + contrib,
    }
    words = {
        "shared": x8 + groups,
        "ug": wsl + x8 + groups,
        "down": wsl + shared_xl + shared_xsl + contrib + 2 * s * ROWS,
    }
    if not down_pipe(rs):
        return {"offsets": offsets, "words": {"all": max(words.values())}}
    # a pipelined down round: contributions and shared rows, then the shared
    # intermediate tile, whose words the round's MID block takes over
    sdl = wsl + contrib
    sh0 = -(-(sdl + 2 * s * ROWS) // 32) * 32
    picks = 0
    while (picks + 1) * d.mid_words + pipe_mids_words(
        rs, picks + 1
    ) <= wsl + x8 + groups - sh0:
        picks += 1
    mid = picks * d.mid_words
    offsets.update(contrib=wsl, sdl=sdl, shared_xl=sh0, shared_xsl=sh0 + shared_xl)
    offsets.update(dmid=sh0, dmids=sh0 + mid)
    words["down"] = sh0 + max(shared_xl + shared_xsl, mid + pipe_mids_words(rs, picks))
    return {
        "offsets": offsets,
        "words": {"all": max(words.values())},
        "pipe_picks": picks,
    }


def moe_context(s, rs, lds, mb, bases, layout, scratch, args, rank, sym):
    """Return the MoE stages' context: LDS, mailbox, scratch regions and arguments."""
    tid = fresh(fx.thread_idx.x)
    c = {
        "S": s,
        "tid": tid,
        "bid": fx.block_idx.x,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": lds.red.ptr,
        "tab": lds.tab.ptr,
        "pair": lds.pair.ptr,
        "put": mb.put,
        "put_bf": mb.put_bf,
        "put_words": mb.put_words,
        "poll": mb.poll,
        "poll_masked": mb.poll_masked,
        "poll_issue": mb.poll_issue,
        "poll_wait": mb.poll_wait,
        "tag": mb.tag,
        "peer_addr": lambda p: bases[p],
        "rank": rank,
        "sym": sym,
        "ffn_off": peer_offsets(s, rs.tp)["ffn"],
        # token parallel: the down sums to each row's owner, ``own`` rows a rank
        "own": None,
        "rs": rs,
        "d": rs.dims,
        "args": args,
    }
    for name, off in stage_lds(s, rs)["offsets"].items():
        c[name] = lds.stage.ptr + off
    c["pipe_picks"] = stage_lds(s, rs).get("pipe_picks", 0)
    for region, (off, _) in layout.items():
        c[region] = sreg(scratch, off, region)
    return c


@flyc.jit
def run_moe(c, key, bid, before_ug=None):
    """The MoE stages, in order (``before_ug``: work for this CTA once its shared
    expert's unit is done, off the routing's path)."""
    s, tid = key.tokens, c["tid"]
    router_tasks = c["rs"].router_tasks
    route0, shared0 = c["rs"].route0, c["rs"].shared0
    shared_tasks = c["d"].shared_tasks
    if const_expr(not c.get("xq_fused", False)):
        for t in range(first_task(bid, XQ0), s, BLOCKS):
            await_x(c, [t])
            stage_xq(c, t)
            publish(c["put"], c["x8rdy"], t, 1, tid == 0)
    stamp(c, 19)
    multi = len(token_tiles(s)) > 1
    for task in range(
        first_task(bid, c["rs"].router_place), c["rs"].router_work, BLOCKS
    ):
        # wide, the gate rows go out before x's wait (narrower it is slower: ROCm/ATOM)
        wvs = router_weights(c, task) if const_expr(s >= ROUTER_EARLY_FROM) else None
        await_x(c, list(range(s)))
        stage_router(c, task, wvs)
    stamp(c, 20)
    for t in range(first_task(bid, route0), s, BLOCKS):
        stage_route(c, t)
    stamp(c, 21)
    c["xl"], c["xsl"] = c["x8l"], c["x8sl"]
    # one shared unit a CTA at most: straight-line code, so LLVM does not hoist its loads
    assert c["rs"].shared_units <= BLOCKS
    unit = first_task(bid, shared0)
    if unit < c["rs"].shared_units:
        # the gate and up rows' weights in flight before x's wait: at one tile too, where
        # up's loads issued after the gate's barrier left its GEMV waiting on HBM
        a = c["args"]
        gops = gemv_fp8_loads(
            c, a["sgu"], a["sgu_s"], HIDDEN, unit % shared_tasks, row_major=True
        )
        uops = gemv_fp8_loads(
            c,
            a["sgu"],
            a["sgu_s"],
            HIDDEN,
            shared_tasks + unit % shared_tasks,
            row_major=True,
        )
        if const_expr(not multi):
            load_x8_rows(c, "x8", "x8s", c["x8l"], c["x8sl"], lambda j: j, s)
            stage_shared(c, unit, gops, 0, s, uops)
        else:
            t0 = unit // shared_tasks * TILE
            n = fx.min(fx.Int32(TILE), s - t0)
            load_x8_rows(c, "x8", "x8s", c["x8l"], c["x8sl"], lambda j: t0 + j, n)
            stage_shared(c, unit % shared_tasks, gops, t0, n, uops)
    stamp(c, 22)
    if const_expr(before_ug is not None):
        before_ug()
    c["xl"], c["xsl"] = c["x8rl"], c["x8rsl"]
    if const_expr(multi):
        # past one token tile: the 64 lowest CTAs take floor(total/BLOCKS) tasks
        # apiece and leave for the down stage one task early; the other 192
        # take the rest, so the ug stage's last task count is unchanged while
        # its first 64 CTAs overlap their two down tiles with the ug tail
        load_route(c, c["tab"])
        n_tiles = c["rs"].tile_first(c["tab"], c["rs"].n_union(c["tab"], s))
        ug_total = mplan.ug_tasks(n_tiles, c["rs"].ug_parts)
        per = ug_total // BLOCKS
        # target S <= 24 (the 24-row tile) does not pay: most CTAs hold a
        # shared unit and the per + 1 tail is one of them; keep its queue
        if per >= 1 and (c["rs"].experts != EXPERTS or s > 24):
            # a CTA's tasks are one contiguous run, so the parts of a pick tile
            # (``ug_parts`` of them, each a task) gather its rows once instead of
            # once a part: the gather is ~29-57% of the stage's reads.  CTAs 0..63
            # keep one task fewer and take the two down tiles first.
            na = fx.max(per - 1, 1)
            rest = ug_total - 64 * na
            pb = rest // (BLOCKS - 64)
            rb = rest - pb * (BLOCKS - 64)
            j = bid - 64
            first_cta = bid < 64
            base = first_cta.select(bid * na, 64 * na + j * pb + fx.min(j, rb))
            n = first_cta.select(na, pb + (j < rb).select(fx.Int32(1), fx.Int32(0)))
            for i in range(0, per + 2, 1):
                if i < n:
                    task = base + i
                    stage_ug_static(
                        c, task, (i == 0) | (umod_u(c, task, c["rs"].ug_parts) == 0)
                    )
        else:
            task = first_task(bid, c["rs"].ug0)
            while task < ug_total:
                task = stage_ug_tile(c, task, ug_total)
    else:
        # one token tile: every CTA runs the queue too. The shared units' CTAs
        # reach it late; taking work here (rather than being left out) keeps all
        # 256 CTAs' memory pipelines busy, and the queue gives them fewer tasks.
        # the CTAs that wait here for x and the route have HBM to themselves: carry the
        # shared expert's weights through the memory-side cache under that wait, so the
        # shared stage (their peers) reads them at a lower latency
        pf = fx.Int32(0)
        if const_expr(SHARED_PREFETCH_N > 0):
            if bid >= BLOCKS - SHARED_PREFETCH_N:
                pf = prefetch_shared_issue(
                    c["args"],
                    c["d"],
                    tid,
                    bid - (BLOCKS - SHARED_PREFETCH_N),
                    SHARED_PREFETCH_N,
                )
        load_x8_rows(c, "x8r", "x8rs", c["x8rl"], c["x8rsl"], lambda j: j, s)
        if const_expr(SHARED_PREFETCH_N > 0):
            if bid >= BLOCKS - SHARED_PREFETCH_N:
                prefetch_shared_sink(pf)
        load_route(c, c["tab"])
        total = c["rs"].n_union(c["tab"], s) * c["rs"].ug_parts
        task = first_task(bid, c["rs"].ug0)
        # the shared units' CTAs reach ug ~13 us late (the shared expert's stream):
        # their static first task would run to the tail after the queue drained, so
        # the last tasks are claimable from the start instead (tasks 0 .. BLOCKS -
        # shared_units - 1 stay static; every CTA claims the rest from the queue)
        base_q = BLOCKS - c["rs"].shared_units
        late = (unit < c["rs"].shared_units) & (total > base_q)
        if late:
            task = take_ug_task(c) + base_q
            while task < total:
                task = stage_ug_queued(c, task, total, base_q)
        elif bid < DOWN_EXTRA:
            # the CTAs that take a second down tile run one ug task and leave the
            # queue to the rest: their w2 rounds stream under the ug tail instead
            # of after it (the ug flags they need come from the other CTAs)
            stage_ug(c, task)
        else:
            while task < total:
                task = stage_ug_queued(c, task, total, base_q)
    stamp(c, 24)
    assert BLOCKS < DOWN_TASKS <= 2 * BLOCKS
    # every CTA its tile; the first DOWN_TASKS - BLOCKS CTAs to arrive take the extra tiles
    down_task = first_task(bid, DOWN0)
    if const_expr(multi):
        rank = take_down_rank(c)
    else:
        # one token tile: the ug tasks are uniform, so the static split is as
        # balanced as the arrival order and skips the 256 serialized atomics.
        # A two-tile CTA takes rows 2r and 2r + 1 of one 32-row scale block.
        rank = c["bid"]
        if rank < DOWN_EXTRA:
            down_task = 2 * rank
        else:
            down_task = rank + DOWN_EXTRA
    # the two-task CTAs' shared rows go to the next one-task CTAs to arrive:
    # only at the widths where the shared expert's down is worth the hand-off
    dsh = (
        rank
        if const_expr(multi and DSH_FROM_TILE < key.tokens <= DSH_MAX_TOKENS)
        else None
    )
    if const_expr(multi and DSH_FROM_TILE < key.tokens <= DSH_MAX_TOKENS):
        dsh_offload(c, down_task, rank)
    if rank < DOWN_EXTRA:
        if const_expr(multi):
            stage_down(c, [down_task, BLOCKS + rank], dsh)
        else:
            stage_down(c, [down_task, down_task + 1], dsh, adjacent=True)
    else:
        stage_down(c, [down_task], dsh)
    stamp(c, 25)
    # token parallel: this rank's rows' sums alone, ``out`` from its first row
    cr = c if const_expr(c["own"] is None) else c["own_view"]
    for task in range(first_task(bid, RED0), RED_TASKS, BLOCKS):
        stage_reduce(cr, task)
    stamp(c, 26)


@flyc.jit
def await_x(c, tokens):
    """Wait for the FFN seam's normed rows of ``tokens`` (one thread polls: a
    CTA-wide wait's re-polls otherwise flood the fabric the rows arrive through)."""
    tid = c["tid"]
    if tid == 0:
        c["poll"]([(c["xrdy"], t, 1) for t in tokens])
    gpu.barrier()


def moe_args(*values) -> dict:
    """The MoE stages' arguments by name, in ``ARGS`` order."""
    assert len(values) == len(ARGS)
    return dict(zip(ARGS, values))
