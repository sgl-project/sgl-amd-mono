# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/moe.py
"""Run routing, the shared and routed experts, and the TP reduction of one V4.1 layer."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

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
    CM_SYS,
    ballot,
    bf2_f32,
    bf16_pair,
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
    wave_max,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    pair_layout,
)
from sgl_amd_mono.common.stamps import stamp
from sgl_amd_mono.common.sync import (
    MASK_OOB,
    _spin,
    preg,
    publish,
    sreg,
)
from sgl_amd_mono.deepseek_v41.gfx950.ops import first_task, lds_barrier
from sgl_amd_mono.deepseek_v41.gfx950.stages import moe_plan as mplan
from sgl_amd_mono.deepseek_v41.gfx950.stages.dims import UG_PART

# FlyDSL keys a build by the source of same-directory functions it names: import helpers by name
from sgl_amd_mono.deepseek_v41.gfx950.stages.gemv import (
    ROWS,
    TILE,
    _fp8_step_load,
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
    MASK_WORDS,
    MoeBuild,
    route_shape,
)
from sgl_amd_mono.deepseek_v41.gfx950.stages.router import (
    LDS_ROW,
)
from sgl_amd_mono.deepseek_v41.gfx950.stages.router import PARTS as ROUTER_PARTS
from sgl_amd_mono.deepseek_v41.gfx950.stages.router import (
    router_lds_mfma,
    router_lds_mfma_m2,
    router_stage_loads,
    router_stage_store,
    router_tile_mfma,
    router_weight_loads,
    router_x_loads,
)
from sgl_amd_mono.deepseek_v41.gfx950.stages.seam import (
    HIDDEN,
    SLICES,
)
from sgl_amd_mono.deepseek_v41.gfx950.token_par import peer_offsets

# a pick tile is a token tile's MFMA N: ``gather_x8r`` fills one from the other
assert mplan.TILE == TILE
SCALE = 1.5
LIMIT = 10.0  # swiglu_limit
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
DOWN_TASKS = HIDDEN // ROWS
# multi-tile shared down: the 128 tasks of the n=2 sibling pairs (the down critical path)
# get their shared sums from the n=1 CTAs (which have slack), in a global region
SH_TASKS = 2 * (DOWN_TASKS - BLOCKS)
SH_EXTRA_RANKS = 2 * (DOWN_TASKS - BLOCKS)
assert DOWN_TASKS - BLOCKS + SH_EXTRA_RANKS <= BLOCKS
# (task, slot) scale blocks a down wave holds a round: at 4 the wave spills
DOWN_R_MAX = 2
# a down slot's K steps on this many independent MFMA accumulators
DOWN_CHAINS = 2
# LDS MID buffers a wave (each down round has at most two slots a wave)
MID_LDS_BUFS = 2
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
    if rs.multi and sh_split_fits(tokens, rs):
        # multi-tile shared down: the n=2 pair tasks' shared sums as bf16 pairs
        # ([task][token][8 words], half the region's f32 size), produced by the n=1
        # CTAs, and one mailbox flag a produced task (``shf``)
        pairs["sh_out"] = SH_TASKS * tokens * ROWS // 2
        pairs["shf"] = SH_TASKS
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
    # one MXFP8 x row for the routed experts and the shared expert (same layout): the
    # shared gate/up reads x8r/x8rs, so xq quantizes the row once instead of twice
    if mine:
        put_mxfp8_group(c, "x8r", "x8rs", t, g, v, fx.max(amax0, fx.Float32(1e-10)))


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
ROUTER_EARLY_FROM = 12  # rows from which the router loads its gate rows early
# a router task's gate rows on the LDS-staged path: two 16-row MFMA M tiles
ROUTER_ROWS = 2 * ROWS
# 32-row tasks at least: below it the 16-row grid is faster (more CTAs in flight)
ROUTER_MIN_TASKS = 64


def router_groups(s, rs):
    """The router's token groups and their tokens: one token tile (<= TILE) a group.

    One token tile a group keeps a task's staged x rows at most TILE: with 32 gate
    rows the LDS staging fits the stage arena on every shape."""
    n = len(token_tiles(s))
    return n, -(-s // n)


def router_lds_fits(s, rs, rows):
    """Whether a task's ``rows`` gate rows + a group's x rows fit the stage LDS."""
    per = router_groups(s, rs)[1]
    return stage_lds(s, rs)["words"]["all"] >= (rows + per) * LDS_ROW


def router_plan(s, rs):
    """Return ``(tasks, rows, lds)``: the router's task count, gate rows a task and
    whether the LDS-staged path runs.

    A 32-row task (two 16-row MFMA M tiles, ``router_lds_mfma_m2``) reads its token
    group's x rows once for both tiles; a 16-row task (``router_lds_mfma``) halves the
    gate rows a CTA loads where the 32-row staging does not fit the arena (the S=6
    build).  Without the arena room (a narrow rank) the old direct path runs."""
    groups, _ = router_groups(s, rs)
    wide = groups * (rs.experts // ROUTER_ROWS) * ROUTER_PARTS
    # too few 32-row tasks leave most CTAs idle (48 at S=6, 32 for the draft): the
    # 16-row grid halves the bytes a CTA stages and doubles the memory parallelism
    if wide >= ROUTER_MIN_TASKS and router_lds_fits(s, rs, ROUTER_ROWS):
        return wide, ROUTER_ROWS, True
    if router_lds_fits(s, rs, ROWS):
        return groups * (rs.experts // ROWS) * ROUTER_PARTS, ROWS, True
    if router_lds_fits(s, rs, ROUTER_ROWS):
        return wide, ROUTER_ROWS, True
    return rs.router_tasks, ROWS, False


def row_sum_m2(red, r, tl, halfw):
    """Row ``r`` (0..31) of the two 16-row accumulators, summed over waves.

    All waves' partials go out in one LDS batch, then the sum runs in wave order (the
    old per-wave load-add serialized four ds_read2st64 round trips)."""
    off = (r >= ROWS).select(fx.Int32(halfw), fx.Int32(0))
    rr = r % ROWS
    at = red + off + ((16 * (rr // 4) + tl) * 4 + rr % 4)
    vs = [fx.ptr_load(at + w * 256) for w in range_constexpr(WAVES)]
    tot = vs[0]
    for v in vs[1:]:
        tot = tot + v
    return tot


def router_sum_coords(tid):
    """The (row, token) a thread sums for the router's wave accumulators.

    A warp's 32 lanes hit 32 distinct LDS banks: the accumulator layout's bank is
    ``4 * token + row % 4`` (mod 32), so a mapping with ``l % 8`` a token offset and
    ``l // 8`` the row's ``% 4`` covers every bank once (the row-major tid mapping had
    eight lanes a bank: an 8-way conflict on all eight wave loads)."""
    w = tid // 32
    l = tid % 32
    return l // 8 + 4 * (w // 2), l % 8 + 8 * (w % 2)


def router_row_sum(red, r, tl, half):
    """Row ``r``, token ``tl`` of the router's wave accumulators, summed in wave order."""
    off = (r >= ROWS).select(fx.Int32(half), fx.Int32(0))
    rr = r % ROWS
    at = red + off + ((16 * (rr // 4) + tl) * 4 + rr % 4)
    vs = [fx.ptr_load(at + w * 256) for w in range_constexpr(WAVES)]
    tot = vs[0]
    for v in vs[1:]:
        tot = tot + v
    return tot


def router_weights(c, task):
    """The router task's gate rows, loaded (``stage_router`` takes them early)."""
    per_group = c["rs"].experts // ROWS * ROUTER_PARTS
    tile, part = task % per_group // ROUTER_PARTS, task % ROUTER_PARTS
    return router_weight_loads(c["args"]["gate_w"], tile, part, c["lane"], c["wave"], 0)


def router_stage_weights(c, task):
    """Issue the task's ``rows`` gate-row loads (coalesced 128 B chunks), staged before x's wait."""
    experts = c["rs"].experts
    rows = c["router_rows"]
    per_group = experts // rows * ROUTER_PARTS
    tile, part = task % per_group // ROUTER_PARTS, task % ROUTER_PARTS
    return router_stage_loads(
        c["args"]["gate_w"], tile * rows, rows, experts, part, c["tid"], 0
    )


@flyc.jit
def router_gate_and_ready(c, task, t0, n):
    """Load the task's gate rows, then the group's xrdy flags t0 .. t0 + n - 1, and wait.

    The gate-row loads go out first so their LDS stores (issued after the xrdy flag
    loads) are the oldest in the memory queue and do not wait on the flags; the flag
    loads (a thread a pair of flags, 16 B, only the threads that poll one) therefore
    return under the gate staging, and the wait then releases the CTA (the acquire for
    ``stage_router``'s x rows)."""
    tid = c["tid"]
    rows = c["router_rows"]
    wvs = router_stage_weights(c, task)
    if const_expr(isinstance(n, int)):
        pairs = n // 2
        first = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
        if tid < pairs:
            first = c["poll_issue"]([(c["xrdy"], t0 + 2 * tid, 2)])
        last = fx.Vector.from_elements([fx.Int32(0)] * 2, fx.Int32)
        if const_expr(n % 2 == 1):
            if tid == pairs:
                last = c["poll_issue"]([(c["xrdy"], t0 + n - 1, 1)])
        router_stage_store(wvs, rows, tid, c["x8l"])
        if tid < pairs:
            c["poll_wait"]([(c["xrdy"], t0 + 2 * tid, 2)], first)
        if const_expr(n % 2 == 1):
            if tid == pairs:
                c["poll_wait"]([(c["xrdy"], t0 + n - 1, 1)], last)
    else:
        pairs = n >> 1
        first = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
        if tid < pairs:
            first = c["poll_issue"]([(c["xrdy"], t0 + 2 * tid, 2)])
        last = fx.Vector.from_elements([fx.Int32(0)] * 2, fx.Int32)
        if (n & 1) == 1:
            if tid == pairs:
                last = c["poll_issue"]([(c["xrdy"], t0 + n - 1, 1)])
        router_stage_store(wvs, rows, tid, c["x8l"])
        if tid < pairs:
            c["poll_wait"]([(c["xrdy"], t0 + 2 * tid, 2)], first)
        if (n & 1) == 1:
            if tid == pairs:
                c["poll_wait"]([(c["xrdy"], t0 + n - 1, 1)], last)
    lds_barrier()


@flyc.jit
def stage_router(c, task, wvs=None):
    """Router task: K part ``part`` of gate rows ``rows`` ``tile`` .. times the
    group's tokens -> f32 sum.  On the LDS-staged path the gate rows were already
    stored (``run_moe``, before the xrdy wait) and one token tile is the group."""
    s, tid, red, lane, wave = c["S"], c["tid"], c["red"], c["lane"], c["wave"]
    a = c["args"]
    experts = c["rs"].experts
    rows = c["router_rows"]
    half = WAVES * 64 * 4
    if const_expr(c["router_lds"]):
        groups, per = router_groups(s, c["rs"])
        per_group = experts // rows * ROUTER_PARTS
        tile, part = task % per_group // ROUTER_PARTS, task % ROUTER_PARTS
        g0 = 0 if groups == 1 else task // per_group * per
        n = s if groups == 1 else fx.min(fx.Int32(per), s - g0)
        xb = c["x8l"] + rows * LDS_ROW
        xvs = router_stage_loads(a["x"], g0, per, s, part, tid, CM_DEV)
        router_stage_store(xvs, per, tid, xb)
        lds_barrier()
        if const_expr(rows == ROUTER_ROWS):
            router_lds_mfma_m2(c["x8l"], xb, n, lane, wave, red, red + half)
        else:
            router_lds_mfma(c["x8l"], xb, 0, n, lane, wave, red)
        lds_barrier()
        if tid < rows * 16:
            r, tl = router_sum_coords(tid)
            if tl < n:
                v = router_row_sum(red, r, tl, half)
                c["put"](
                    c["logit"],
                    ((part // 2 * s + plus(g0, tl)) * experts + tile * rows + r) * 2
                    + part % 2,
                    v,
                )
        lds_barrier()
    else:
        groups, per = c["rs"].router_groups
        per_group = experts // ROWS * ROUTER_PARTS
        tile, part = task % per_group // ROUTER_PARTS, task % ROUTER_PARTS
        g0 = 0 if groups == 1 else task // per_group * per
        tiles = [
            (
                plus(g0, j0),
                min(TILE, s - j0)
                if groups == 1
                else fx.min(fx.Int32(min(TILE, per - j0)), s - plus(g0, j0)),
            )
            for j0 in range(0, per, TILE)
        ]
        assert len(tiles) <= 2
        if const_expr(wvs is None):
            wvs = router_weights(c, task)
        xs = [
            router_x_loads(a["x"], part, n, lane, wave, CM_DEV, t0) for t0, n in tiles
        ]
        rocdl.sched_barrier(0)
        for jj in range_constexpr(len(tiles)):
            router_tile_mfma(wvs, xs[jj], lane, wave, red + jj * half)
        lds_barrier()
        for jj in range_constexpr(len(tiles)):
            t0, n = tiles[jj]
            if tid < ROWS * n:
                r = tid % ROWS
                tl = tid // ROWS
                v = row_sum(red + jj * half, r, tl)
                c["put"](
                    c["logit"],
                    ((part // 2 * s + plus(t0, tl)) * experts + tile * ROWS + r) * 2
                    + part % 2,
                    v,
                )
        lds_barrier()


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
    # the routing margin is 0.1 in score space vs ~1e-6 f32 error: hardware v_sqrt_f32
    return fx.Float32(rocdl.sqrt(T.f32, sp.ir_value()))


# the route key is a monotonic signed int (f32 bits with the negative half flipped) whose
# low 9 bits carry the expert id (experts <= 512): one i32 per expert.  The ids make the
# keys unique, so the max of the lanes' heads is exactly one lane's head (no ballot /
# cttz / readlane in the extraction loop); the id only perturbs a key by ~2^-14, far
# below the planted router's k/k+1 margin, and breaks equal keys by lower id first.
ID_BITS = 9
ID_MASK = (1 << ID_BITS) - 1
ROUTE_SENTINEL = -1e30  # finite: its -inf bits would be a NaN float max
KEY_MIN = -2147483648  # below every real key


@flyc.jit
def stage_route(c, t):
    """vLLM's topk_hash_softplus_sqrt for token t: a thread an expert polls its two part
    pairs, sums in part order and stages (packed key, unbiased score) in LDS; wave 0
    picks the top-k by the packed keys and writes the route copies."""
    lane, wave, s, tid = c["lane"], c["wave"], c["S"], c["tid"]
    experts, topk = c["rs"].experts, c["rs"].topk
    assert experts <= 1 << ID_BITS
    assert experts % 64 == 0
    assert topk <= 8  # the 3-step butterfly sums lanes 0..7
    a = c["args"]
    ept = experts // 64
    # two words an expert in the free stage LDS buffer: (packed key, unbiased score)
    sl = c["x8l"]
    if tid < experts:
        # the bias in flight before the logits' wait
        b = ld_f32(a["bias"], tid)
        # an expert's two part pairs (parts 0,1 and 2,3) are expert-minor, 16 B a pair
        got = c["poll_masked"](
            [
                (c["logit"], (t * experts + tid) * 2, 2),
                (c["logit"], ((s + t) * experts + tid) * 2, 2),
            ]
        )
        tot = fx.Float32(0.0)
        for p in range_constexpr(ROUTER_PARTS):
            tot = tot + got[p // 2][p % 2].bitcast(fx.Float32)
        sc = _score(tot)
        # aiter's NaN guards: a NaN score weighs 0 and never wins; a finite sentinel
        # keeps the key orderable
        orig = fx.isnan(sc).select(fx.Float32(0.0), sc)
        val = fx.max(sc + b, fx.Float32(ROUTE_SENTINEL))
        bits = val.bitcast(fx.Int32)
        # f32 -> monotonic signed int: negative floats flip their lower 31 bits
        mono = bits ^ ((bits >> 31) & fx.Int32(0x7FFFFFFF))
        key = (mono & fx.Int32(-1 << ID_BITS)) | (fx.Int32(ID_MASK) - fx.Int32(tid))
        fx.ptr_store(
            fx.Vector.from_elements([key, orig.bitcast(fx.Int32)], fx.Int32),
            sl + tid * 2,
        )
    lds_barrier()
    if wave == 0:
        keys = [fx.ptr_load(sl + (lane + 64 * i) * 2) for i in range_constexpr(ept)]
        for p, q in c["rs"].sort_net:
            sw = keys[p] < keys[q]
            keys[p], keys[q] = (
                sw.select(keys[q], keys[p]),
                sw.select(keys[p], keys[q]),
            )
        my_key = fx.Int32(KEY_MIN)
        for k in range_constexpr(topk):
            # head-pop: each lane offers its sorted head; the keys are unique (the id is
            # in the low bits), so the winning lane is the one whose head is the wave max
            best = wave_max(keys[0])
            at = keys[0] == best
            my_key = (lane == k).select(best, my_key)
            for i in range_constexpr(ept - 1):
                keys[i] = at.select(keys[i + 1], keys[i])
            keys[ept - 1] = at.select(fx.Int32(KEY_MIN), keys[ept - 1])
        my_id = fx.Int32(ID_MASK) - (my_key & fx.Int32(ID_MASK))
        orig = fx.ptr_load(sl + fx.min(fx.max(my_id, 0), experts - 1) * 2 + 1).bitcast(
            fx.Float32
        )
        mine_w = (lane < topk).select(orig, fx.Float32(0.0))
        total = butterfly(mine_w, (1, 2, 4))
        # the routing weights carry ~1e-7 scale error: hardware reciprocal
        scale = fx.Float32(SCALE) * hw_rcp(fx.max(total, fx.Float32(1e-20)))
        if lane < topk:
            w = mine_w * scale
            for r in range_constexpr(ROUTE_COPIES):
                at = (r * s + t) * 2 * topk + lane
                c["put"](c["route"], at, my_id)
                c["put"](c["route"], at + topk, w)
    lds_barrier()


@flyc.jit
def load_route(c, tab):
    """Load every token's (ids, weights) into LDS ``tab`` and build the union U and its pick order."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rs = c["rs"]
    topk, max_u, experts = rs.topk, rs.max_u, rs.experts
    n = s * topk
    assert s <= 32 * MASK_WORDS
    # a thread's route words in one poll batch: only the threads that store a word poll
    # it (the rest clamped onto the copy's last word, putting every idle warp of the grid
    # on that one line while the route copies are being written)
    copy_at = c["bid"] % ROUTE_COPIES * (2 * n)
    if const_expr(2 * n <= THREADS):
        if tid < 2 * n:
            got = c["poll"]([(c["route"], copy_at + tid, 1)])
            fx.ptr_store(got[0][0], tab + tid)
    else:
        idxs = [plus(pas, tid) for pas in range(0, 2 * n, THREADS)]
        got = c["poll"]([(c["route"], copy_at + idx % (2 * n), 1) for idx in idxs])
        for i in range_constexpr(len(idxs)):
            if idxs[i] < 2 * n:
                fx.ptr_store(got[i][0], tab + idxs[i])
    for pas in range_constexpr(0, MASK_WORDS * experts, THREADS):
        idx = plus(pas, tid)
        if idx < MASK_WORDS * experts:
            fx.ptr_store(fx.Int32(0), tab + (rs.mask0 + idx))
    gpu.barrier()
    if tid < n:
        t = tid // topk
        eid = fx.ptr_load(tab + (t * 2 * topk + tid % topk))
        fx.llvm.atomic_or(
            tab + (rs.mask0 + eid * MASK_WORDS + t // 32),
            fx.Int32(1) << (t % 32),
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
    for w in range_constexpr(MASK_WORDS):
        word = fx.ptr_load(tab + (rs.mask0 + e * MASK_WORDS + w))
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
        t = tid // topk
        eid = fx.ptr_load(tab + (t * 2 * topk + tid % topk))
        slot = fx.ptr_load(tab + (rs.expert_slot0 + eid))
        fx.ptr_store(slot, tab + (base + 1 + max_u + tid))
        # the tokens below t that picked this expert: the picks before tid in it
        rank = fx.Int32(0)
        for w in range_constexpr(MASK_WORDS):
            word = fx.ptr_load(tab + (rs.mask0 + eid * MASK_WORDS + w))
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
# the shared expert's sgu weights are cached: one row's 128 B K step is the lo and hi
# halves of one line, and past one token tile a task's tiles share that line in L2
SH_CM = 0
# the up half's accumulators: red's second half (``gemv_fp8_mfmas`` writes the first)
SH_RED = WAVES * 64 * 4


def _silu_mul(g, u):
    """vLLM's silu_and_mul_with_clamp: gate min limit, up clamped, silu rounded to bf16."""
    g = bf16_round(fx.min(g, fx.Float32(LIMIT)))
    u = fx.max(fx.min(u, fx.Float32(LIMIT)), fx.Float32(-LIMIT))
    act = bf16_round(g / (fx.Float32(1.0) + fmath.exp(-g)))
    return act * u


def shared_steps(c, k):
    """Return this wave's K steps [(step, live)] of a shared expert GEMV over ``k``."""
    wave = c["wave"]
    steps = (k + 127) // 128
    per = (steps + WAVES - 1) // WAVES
    ragged = steps % WAVES != 0
    return [
        (wave + WAVES * i, (wave + WAVES * i < steps) if ragged else None)
        for i in range(per)
    ]


def shared_fp8_loads(c, w, ws, k, rg, cm=SH_CM):
    """Issue this wave's weight and scale loads of shared expert rows 16 ``rg`` .. over ``k``.

    Row-major MXFP8: one E8M0 scale a 32-row x 32-column block, 16 rows a task, 4 lanes a
    row. All the wave's K-step loads go out together, ahead of the x wait.
    """
    assert k % 128 == 0
    lane = c["lane"]
    j = lane // 16
    kg = k // 32
    row_w = k // 4
    row = (rg * 16 + lane % 16) * row_w
    r_w, r_ws = rsrc(w), rsrc(ws)
    out = []
    for st, live in shared_steps(c, k):
        # every step inside the row: the scale word is (32-row block, 4-group step), byte j
        lo = fx.Vector(
            bo.buffer_load(
                r_w, row + st * 32 + j * 4, vec_width=4, dtype=T.i32, cache_modifier=cm
            )
        )
        hi = fx.Vector(
            bo.buffer_load(
                r_w,
                row + (2 * st + 1) * 16 + j * 4,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=cm,
            )
        )
        word = fx.Int32(
            bo.buffer_load(
                r_ws,
                (rg // 2) * (kg // 4) + st,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=cm,
            )
        )
        out.append((lo, hi, (word >> (j * 8)) & 0xFF))
    return out


@flyc.jit
def shared_gemv_pair(c, k, xl, xsl, red, gops, uops, rows=None):
    """Shared gate and up tiles over one x: two MFMAs a K step, into red's two halves.

    The x operand (``xl``/``xsl``) is the same for both, so it is read once a K step; the
    K accumulation order of each half is ``gemv_fp8_mfmas``'s, bit for bit.
    """
    lane, wave = c["lane"], c["wave"]
    s = c["S"] if rows is None else rows
    kg = k // 32
    steps = (k + 127) // 128
    x_row, s_row = lds_row(k // 4), lds_row(kg)
    j = lane // 16
    col = fx.min(lane % 16, s - 1)
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    for i, (st0, live) in enumerate(shared_steps(c, k)):
        st = fx.min(st0, steps - 1) if const_expr(live is not None) else st0
        past = (2 * st + 1) * 64 >= k
        if const_expr(live is not None):
            past = past | ~live
        grp = st * 4 + j
        xlo = fx.ptr_load(
            xl + (col * x_row + st * 32 + j * 4),
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
        xhi = fx.ptr_load(
            xl + (col * x_row + st * 32 + 16 + j * 4),
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
        xv = fx.Vector.from_elements(
            [xlo[d] for d in range(4)]
            + [past.select(fx.Int32(0), xhi[d]) for d in range(4)],
            fx.Int32,
        )
        sb = fx.ptr_load(xsl + (col * s_row + fx.min(grp, kg - 1)))
        unit = grp >= kg
        if const_expr(live is not None):
            unit = unit | ~live
        sb = unit.select(fx.Int32(UNIT_SCALE), sb)
        for t in range_constexpr(2):
            lo, hi, sa = (gops, uops)[t][i]
            if const_expr(live is not None):
                lo = [live.select(lo[d], fx.Int32(0)) for d in range(4)]
            av = fx.Vector.from_elements(
                [lo[d] for d in range(4)]
                + [past.select(fx.Int32(0), hi[d]) for d in range(4)],
                fx.Int32,
            )
            accs[t] = mfma_scaled(
                av, xv, accs[t], unit.select(fx.Int32(UNIT_SCALE), sa), sb
            )
    for t in range_constexpr(2):
        fx.ptr_store(accs[t], red + t * SH_RED + (wave * 64 + lane) * 4)


@flyc.jit
def shared_x8_rdy(c, t0, n):
    """The shared rows' X8RDY poll, its first loads issued ahead of the weight batch."""
    return c["poll_issue"](
        [(c["x8rdy"], plus(t0, fx.min(fx.Int32(c["tid"]), n - 1)), 1)]
    )


@flyc.jit
def load_shared_x8(c, words_mb, codes_mb, xl, xsl, t0, n, first=None):
    """Wait on the shared rows' X8RDY, then stage them in LDS (loads batched ahead of stores)."""
    tid = c["tid"]
    specs = [(c["x8rdy"], plus(t0, fx.min(tid, n - 1)), 1)]
    if const_expr(first is None):
        c["poll"](specs)
    else:
        c["poll_wait"](specs, first)
    lds_barrier()
    tokens = c["rs"].tokens
    rows = min(n, TILE) if isinstance(n, int) else TILE
    # x8 and x8s copies: every load of both regions out before the first LDS store
    tiles, vs = [], []
    for mb, width, dst in ((words_mb, X8_WORDS, xl), (codes_mb, HIDDEN // 32, xsl)):
        quads = width // 4
        r_mb = rsrc(c[mb].value, tokens * width * 4)
        for i in range_constexpr(-(-rows * quads // THREADS)):
            q = tid + THREADS * i
            row = q // quads
            vs.append(
                fx.Vector(
                    bo.buffer_load(
                        r_mb,
                        plus(t0, fx.min(row, n - 1)) * width + q % quads * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                        mask=(q < rows * quads) & (row < n),
                    )
                )
            )
            tiles.append((width, quads, i, dst))
    for v, (width, quads, i, dst) in zip(vs, tiles):
        q = tid + THREADS * i
        row = q // quads
        if (q < rows * quads) & (row < n):
            fx.ptr_store(v, dst + (row * lds_row(width) + q % quads * 4))
    lds_barrier()


@flyc.jit
def stage_shared(c, task, gops, uops, t0, n):
    """Shared expert gate / up rows 16 task .. for tokens t0 .. t0 + n -> silu x up -> SMID."""
    tid, red, d = c["tid"], c["red"], c["d"]
    rows = None if isinstance(n, int) else n
    shared_gemv_pair(c, HIDDEN, c["xl"], c["xsl"], red, gops, uops, rows=rows)
    lds_barrier()
    if tid < ROWS * n:
        r = tid % ROWS
        tl = tid // ROWS
        t = plus(t0, tl)
        gate = row_sum(red, r, tl)
        up = row_sum(red + SH_RED, r, tl)
        v = fx.Float32(_silu_mul(bf16_round(gate), bf16_round(up)).to(fx.BFloat16))
        # the even task publishes SMID for its odd partner to quantize; the odd keeps PAIR
        if (task % 2) == 0:
            c["put"](c["smid"], t * d.sh_inter + task * ROWS + r, v)
        else:
            fx.ptr_store(v, c["pair"] + tid)
    lds_barrier()
    if (task % 2) == 1:
        smid_quant(c, task, t0, n)
    lds_barrier()


@flyc.jit
def smid_quant(c, task, t0, n):
    """Quantize odd shared task ``task``'s group of 32 columns (quantize_fp8) into SMQ / SMC."""
    tid, sh = c["tid"], c["d"].sh_inter
    assert c["d"].shared_tasks % 2 == 0  # tasks pair into groups
    if tid < n:
        t = plus(t0, tid)
        # the partner's 16 rows: 2 pairs (16 B) a spec, one poll batch
        got = c["poll"](
            [
                (c["smid"], t * sh + (task - 1) * ROWS + 2 * r, 2)
                for r in range(ROWS // 2)
            ]
        )
        vals = [
            got[r][q].bitcast(fx.Float32) for r in range(ROWS // 2) for q in range(2)
        ] + [fx.ptr_load(c["pair"] + (tid * ROWS + r)) for r in range(ROWS)]
        amax = abs(vals[0])
        for y in vals[1:]:
            amax = fx.max(amax, abs(y))
        # vLLM's down_proj input quant (mxfp8_e4m3_quantize)
        code = vllm_mx_code(amax)
        inv = ((254 - code) << 23).bitcast(fx.Float32)
        g = task // 2
        words = [
            fp8_pack4(*[clamp_fp8(vals[4 * w + i] * inv) for i in range(4)])
            for w in range(8)
        ]
        for w2 in range_constexpr(4):
            c["put_words"](
                c["smq"],
                t * (sh // 4) + g * 8 + 2 * w2,
                [words[2 * w2], words[2 * w2 + 1]],
            )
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
    ahead = max(1, slices // 2)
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
                lds_u8(
                    sl,
                    scale_index(
                        t * 16 + lane % 16, (st0 + i) * 4 + lane // 16, scale_cols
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


def ug_rounds(k, ks, slices, exact=True):
    """Return K slice ``ks``'s rounds (first scale step loaded, first step, steps, scale steps loaded).

    Halves: the 8-step scale blocks 2 r + ks, an odd last block split 4 + 4. Quarters: steps
    8 i + 2 ks and + 1 of each block i, a round loading only their scales (the shuffled
    layout keeps 2 steps' together). ``exact`` loads only the 4 steps of a halves tail
    (512 B rather than 1 KB); the multi dword reader starts at the round's own first
    step, while the single-tile byte index uses the 8-step block base.
    """
    blocks = k // 128 // 8
    if slices == 4:
        return [(fx.Int32(8 * i) + ks * 2,) * 2 + (2, 2) for i in range(blocks)]
    if slices == 1:
        return [(fx.Int32(8 * i),) * 2 + (8, 8) for i in range(blocks)]
    assert slices == 2
    rounds = [
        (fx.Int32(16 * r) + ks * 8, fx.Int32(16 * r) + ks * 8, 8, 8)
        for r in range(blocks // 2)
    ]
    if blocks % 2:
        last = (blocks - 1) * 8
        if exact:
            sc = fx.Int32(last) + ks * 4
            rounds.append((sc, sc, 4, 4))
        else:
            rounds.append((fx.Int32(last), fx.Int32(last) + ks * 4, 4, 8))
    return rounds


def fp4_pair_loads(c, w, ws, e, n_rows, k, rg0, scale_cols, sc0, st0, n, sc_steps):
    """Issue a round's loads for ``gemv_fp4_pair``: scales and both tiles' weight operands."""
    lane = c["lane"]
    block = (e * n_rows + rg0 * 16) // 32 * (scale_cols * 8)
    words = sc_steps // 2
    sv = bo.buffer_load(
        rsrc(ws),
        block + 32 * sc0 + lane * words,
        vec_width=words,
        dtype=T.i32,
        cache_modifier=CM_NT,
    )
    sv = fx.Vector(sv) if words > 1 else fx.Int32(sv)
    return sv, [fp4_tile_weights(c, w, e, n_rows, k, rg0 + t, st0, n) for t in range(2)]


def down_scale_dwords(c, ws, e, block, scale_cols, steps):
    """The E8M0 scale dwords a lane reads for a 32-row block's K steps of ``down_mfma``.

    ``scale_index`` packs steps 2u and 2u + 1 of both 16-row halves into bytes
    ``half`` and ``half + 2`` of dword ``64 u + lane`` of the block, so one 4-byte load a
    step pair (cacheable: a block's two halves are sibling down tasks on two CTAs)."""
    lane = c["lane"]
    words = scale_cols * 8
    base = (e * (HIDDEN // 32) + block) * words
    return [
        fx.Int32(
            bo.buffer_load(
                rsrc(ws),
                base + 64 * u + lane,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=0,
            )
        )
        for u in range((steps + 1) // 2)
    ]


def down_scale_words(d) -> int:
    """Return a down tile's scale block words in LDS."""
    return down_lds_words(d.down_scale_cols * 8)


def wsl_words(d) -> int:
    """Return a wave's LDS scale words."""
    return max(256, DOWN_R_MAX * down_scale_words(d))


def lds_u8(ptr, i):
    return (fx.ptr_load(ptr + i // 4) >> (i % 4 * 8)) & 0xFF


def fp4_tile_weights(c, w, e, n_rows, k, rg, st0, blk, k_real=None):
    """Issue the weight loads of expert e's tile rg, K steps st0 .. st0 + blk."""
    lane = c["lane"]
    base = e * n_rows * (k // 2) // 4  # dwords: expert e
    out = []
    for i in range_constexpr(blk):
        past = k_real is not None and ((st0 + i) * 128 + 96) >= k_real
        if const_expr(past):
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
    """Chain ``accs`` (two tiles) through ``n`` K steps against the MXFP8 rows in LDS.

    A K-step pair's E8M0 dword (both steps and both tiles share it) is loaded once
    from the LDS scale block and ``mfma_scaled``'s opselA selects the byte, instead
    of one dword load plus shift/mask for every scale byte.
    """
    lane = c["lane"]
    x_row = lds_row(k // 4)
    s_row = lds_row(k // 32)
    j = lane // 16
    # past one token tile the 4-group task's waves run 5 full 8-step rounds: the
    # scale-byte extraction is half the GEMV instructions and spills 10 VGPRs on
    # s24/s42/s48; read the raw E8M0 dword (one a K-step pair) and use opselA.
    # Single-tile keeps the byte path (its 2-group task is HBM-latency bound and
    # the dword path measured 3% slower there).
    multi = c["rs"].multi
    if const_expr(multi):
        sl = c["wsl"] + c["wave"] * wsl_words(c["d"])
        # every round loads its scales from its own even first step, so step pair q
        # of the round is the q-th 64-dword slice of the wave's staged block
        sds = [fx.ptr_load(sl + q * 64 + lane) for q in range(n // 2)]
        # keep the caller's weight/scale load burst ahead of the MFMA chain
        rocdl.sched_barrier(0)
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
        if const_expr(multi):
            sa = sds[i // 2]
            for t in range_constexpr(2):
                accs[t] = mfma_scaled(
                    avs[t][i], bv, accs[t], sa, sb, FP4, FP8, sa_byte=2 * (i % 2) + t
                )
        else:
            for t in range_constexpr(2):
                accs[t] = mfma_scaled(avs[t][i], bv, accs[t], sas[t][i], sb, FP4, FP8)
    return accs


def fp8_operand(halves):
    """Pack a lane's MXFP8 MFMA operand of a K step from its two 16-byte halves."""
    return fx.Vector.from_elements(
        [h[d] for h in halves for d in range(4)],
        fx.Int32,
    )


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
    tile = task // ug_parts
    u = rs.tile_slot(tab, tile)
    first = mplan.tile_pick0(rs.slot_first(tab, u), tile, rs.tile_first(tab, u))
    count = rs.slot_first(tab, u + 1) - first
    return rs.union_expert(tab, s, u), task % ug_parts * rs.ug_groups, first, count


@flyc.jit
def stage_ug_tile(c, task, total):
    """Run ug task ``task`` of ``total`` for one pick tile, then the next queued task."""
    tid, lane = c["tid"], c["lane"]
    e, part0, first, count = ug_tile_task(c, task)
    gather_x8r(c, first, count)
    ug_pass(c, e, part0, first, count, fx.min(lane % 16, count - 1))
    nxt = (total > BLOCKS).select(take_ug_task(c) + BLOCKS, total)
    # the epilogue's MID stores done before the flag
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if tid == 0:
        c["put"](c["ugf"], task, 1)
    return nxt


@flyc.jit
def ug_rank(c):
    """Return this CTA's arrival rank at the ug stage (0 the earliest)."""
    if c["tid"] == 0:
        at = c["ugq"].value + fx.Int64(c["tag"] * 4)
        ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), at)
        rank = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
        fx.ptr_store(rank, c["tab"] + c["rs"].queue0)
    gpu.barrier()
    return fx.ptr_load(c["tab"] + c["rs"].queue0)


@flyc.jit
def ug_plan(c, total, own_n):
    """Return this CTA's ``(first task, one past its last)`` for the multi-tile plan.

    A CTA's priority is its static arrival order at ug (``moe_plan.ug_priority``: the
    free CTAs first, then the shared-unit CTAs, then the gate CTAs, whose ``before_ug``
    runs after the shared unit).  The ``total % BLOCKS`` extra tasks go to the earliest
    priorities, so the gate CTAs never take one and the CTAs that reach ug first carry
    the extra task; tasks ``priority + BLOCKS * j`` (``j < n``) cover ``0 .. total - 1``
    once.  No arrival atomic: the class order is fixed by the stage placement.
    """
    p = mplan.ug_priority(
        c["rs"].shared0, c["rs"].shared_units, SLICES, own_n, c["bid"]
    )
    base = total // BLOCKS
    rem = total - base * BLOCKS
    n = base + (p < rem).select(fx.Int32(1), fx.Int32(0))
    return p, p + n * BLOCKS


@flyc.jit
def stage_ug_tile_static(c, task):
    """Run ug task ``task`` for one pick tile (static arrival-rank plan), publish its UGF."""
    tid, lane = c["tid"], c["lane"]
    e, part0, first, count = ug_tile_task(c, task)
    gather_x8r(c, first, count)
    ug_pass(c, e, part0, first, count, fx.min(lane % 16, count - 1))
    # the epilogue's MID stores done before the flag
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if tid == 0:
        c["put"](c["ugf"], task, 1)


def ug_prefetch_round0(c, e, part0):
    """Issue this wave's round-0 weight/scale loads for multi ug task group ``part0``.

    The flat list (the scale dwordx4, then tile 0's and tile 1's 8 weight operands)
    is carried across the previous task's epilogue and handed to the GEMV, so its 17
    VMEM ops stay in flight through the task close and gather.
    """
    a, d, rs = c["args"], c["d"], c["rs"]
    _, rg0, ks, _ = ug_wave_pair(c, part0)
    rounds = ug_rounds(HIDDEN, ks, rs.ug_k_slices)
    sv, avs = fp4_pair_loads(
        c, a["w13"], a["w13_s"], e, 2 * d.inter, HIDDEN, rg0, HIDDEN // 32, *rounds[0]
    )
    return [sv] + avs[0] + avs[1]


@flyc.jit
def ug_gemv_prefetched(c, e, part0, col, op0):
    """One multi ug task's GEMV from prefetched round-0 ``op0`` into RED, then barrier."""
    lane, wave, red = c["lane"], c["wave"], c["red"]
    a, d, rs = c["args"], c["d"], c["rs"]
    p, rg0, ks, real = ug_wave_pair(c, part0)
    acc = fx.Vector.filled(8, 0.0, fx.Float32)
    if real:
        sl = c["wsl"] + wave * wsl_words(d)
        slices = rs.ug_k_slices
        rounds = ug_rounds(HIDDEN, ks, slices)
        ahead = max(1, slices // 2)
        n0 = rounds[0][2]
        ops = [(op0[0], [op0[1 : 1 + n0], op0[1 + n0 :]])]
        for q in range_constexpr(1, min(ahead, len(rounds))):
            ops.append(
                fp4_pair_loads(
                    c,
                    a["w13"],
                    a["w13_s"],
                    e,
                    2 * d.inter,
                    HIDDEN,
                    rg0,
                    HIDDEN // 32,
                    *rounds[q],
                )
            )
        accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
        for r in range_constexpr(len(rounds)):
            sc0, st0, n, sc_steps = rounds[r]
            sv, avs = ops[r]
            fx.ptr_store(sv, sl + lane * (sc_steps // 2))
            accs = fp4_pair_mfma(
                c, HIDDEN, c["xl"], c["xsl"], st0, n, avs, None, accs, col
            )
            if const_expr(r + ahead < len(rounds)):
                ops.append(
                    fp4_pair_loads(
                        c,
                        a["w13"],
                        a["w13_s"],
                        e,
                        2 * d.inter,
                        HIDDEN,
                        rg0,
                        HIDDEN // 32,
                        *rounds[r + ahead],
                    )
                )
        acc = fx.Vector.from_elements(
            [accs[t][q] for t in range(2) for q in range(4)], fx.Float32
        )
    for t in range_constexpr(2):
        slot = ug_red_slot(rs, p, wave % 2, ks, t)
        fx.ptr_store(
            fx.Vector.from_elements([acc[4 * t + q] for q in range(4)], fx.Float32),
            red + (slot * 64 + lane) * 4,
        )
    gpu.barrier()


@flyc.jit
def stage_ug_pipe(c, first_task, end_task):
    """Run this CTA's multi ug tasks with cross-task round-0 prefetch (V2 pipeline).

    Prologue: gather task 0's X8R rows, then prefetch its round-0 weight/scale ops.
    Per task: GEMV from the prefetched ops (RED + barrier); decode and gather the
    next task; run the current epilogue; issue the next task's round-0 prefetch AFTER
    the epilogue's MID/MIDS stores and ``s_waitcnt(vmcnt=17)`` (the 17 newest ops,
    the next weights, stay in flight through the barrier, the UGF store and the next
    decode/gather instead of the old vmcnt(0) draining them every task).
    """
    tid, lane = c["tid"], c["lane"]
    rs = c["rs"]
    task = first_task
    e, part0, first, count = ug_tile_task(c, task)
    gather_x8r_ready(c, first, count)
    op0 = ug_prefetch_round0(c, e, part0)
    while task < end_task:
        nxt = task + BLOCKS
        more = nxt < end_task
        ug_gemv_prefetched(c, e, part0, fx.min(lane % 16, count - 1), op0)
        n_e, n_part0, n_first, n_count = e, part0, first, count
        if more:
            n_e, n_part0, n_first, n_count = ug_tile_task(c, nxt)
            # the publish barrier below orders these LDS stores before the next GEMV
            gather_x8r_ready(c, n_first, n_count, False)
        n_live = rs.ug_groups * count * UG_PART
        for pas in range_constexpr(0, rs.ug_groups * rs.tile_picks * UG_PART, THREADS):
            if pas + tid < n_live:
                ug_epilogue(c, part0, pas + tid, first, count)
        n_op0 = op0
        if more:
            # the epilogue's MID/MIDS stores are the FIFO-oldest ops: wait for them
            # but leave the next task's 17 prefetched loads in flight
            rocdl.sched_barrier(0)
            n_op0 = ug_prefetch_round0(c, n_e, n_part0)
            rocdl.sched_barrier(0)
            rocdl.s_waitcnt(vmcnt=len(n_op0))
        else:
            rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if tid == 0:
            c["put"](c["ugf"], task, 1)
        e, part0, first, count, op0 = n_e, n_part0, n_first, n_count, n_op0
        task = nxt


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
    # thread idx: pick t, group p, FP4-group column i (dead pick columns skipped)
    n_live = rs.ug_groups * count * UG_PART
    for pas in range_constexpr(0, rs.ug_groups * rs.tile_picks * UG_PART, THREADS):
        if pas + tid < n_live:
            ug_epilogue(c, part0, pas + tid, first, count)


@flyc.jit
def load_x8_rows(c, words_mb, codes_mb, xl, xsl, token_of, live):
    """Wait on each token's X8RDY, then load its MXFP8 row into LDS."""
    tid = c["tid"]
    if tid < TILE:
        c["poll"]([(c["x8rdy"], token_of(fx.min(tid, live - 1)), 1)])
    gpu.barrier()
    for mb, width, dst in ((words_mb, X8_WORDS, xl), (codes_mb, HIDDEN // 32, xsl)):
        quads = width // 4
        for i in range_constexpr(-(-TILE * quads // THREADS)):
            q = tid + THREADS * i
            row = q // quads
            if (q < TILE * quads) & (row < live):
                v = fx.Vector(
                    bo.buffer_load(
                        rsrc(c[mb].value),
                        token_of(row) * width + q % quads * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                fx.ptr_store(v, dst + (row * lds_row(width) + q % quads * 4))
    gpu.barrier()


def gather_x8r(c, first, count):
    """Load the X8R rows of the slot's picks first .. first + min(count, 16) into LDS."""
    tab, topk = c["tab"], c["rs"].topk

    def token(j):
        return c["rs"].pick_at(tab, first + fx.min(j, count - 1)) // topk

    load_x8_rows(c, "x8r", "x8rs", c["x8rl"], c["x8rsl"], token, fx.min(count, TILE))


@flyc.jit
def copy_x8_rows(c, token_of, live, barrier=True):
    """Copy ``live`` tokens' X8R rows (words + E8M0 codes) into LDS without polling.

    load_route only completes after every token's route copy is current, and a token's
    route copy is written after its router group polled X8RDY; every token's X8R row is
    therefore published before this CTA enters its ug tasks.  A 32-lane group copies one
    row: all its weight quads and E8M0 code quads are issued before the LDS stores, and
    rows past ``live`` issue nothing.
    """
    tid = c["tid"]
    row, lane = tid // 32, tid % 32
    if row < live:
        tok = token_of(row)
        for mb, width, dst in (
            ("x8r", X8_WORDS, c["x8rl"]),
            ("x8rs", HIDDEN // 32, c["x8rsl"]),
        ):
            quads = width // 4
            vs = [
                fx.Vector(
                    bo.buffer_load(
                        rsrc(c[mb].value),
                        tok * width + (lane + 32 * i) * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                for i in range_constexpr(-(-quads // 32))
            ]
            for i in range_constexpr(len(vs)):
                if lane + 32 * i < quads:
                    fx.ptr_store(
                        vs[i], dst + (row * lds_row(width) + (lane + 32 * i) * 4)
                    )
    if const_expr(barrier):
        gpu.barrier()


@flyc.jit
def gather_x8r_ready(c, first, count, barrier=True):
    """Copy the X8R rows of picks first .. first + min(count, 16) into LDS without polling."""
    tab, topk = c["tab"], c["rs"].topk
    copy_x8_rows(
        c,
        lambda row: c["rs"].pick_at(tab, first + fx.min(row, count - 1)) // topk,
        fx.min(count, TILE),
        barrier,
    )


@flyc.jit
def load_x8_all(c, live):
    """Wait on every token's X8RDY, then copy tokens 0 .. live-1's rows in one batch.

    Same order as ``load_x8_rows`` (the poll, then the copy, then the route table) so
    the copy still overlaps the routing, but all 10 X8R quads and 2 code quads of a
    row are issued before any LDS store instead of one waited round trip a pass."""
    tid = c["tid"]
    if tid < TILE:
        c["poll"]([(c["x8rdy"], fx.min(tid, live - 1), 1)])
    gpu.barrier()
    copy_x8_rows(c, lambda j: j, live)


@flyc.jit
def ug_epilogue(c, part0, idx, first, count):
    """Quantize thread ``idx``'s (pick, group, column) silu x up value into MID and MIDS.

    Live picks only, pick-major: ``idx = (t * ug_groups + p) * 32 + i`` for pick ``t``,
    task group ``p`` and FP4-group column ``i``.  The caller guards ``idx`` against
    ``ug_groups * min(count, tile_picks) * 32``, so dead pick columns branch over the
    whole silu/amax/quantize body instead of computing values no store keeps.
    """
    lane, red, d, rs = c["lane"], c["red"], c["d"], c["rs"]
    g = rs.ug_groups
    p = idx // UG_PART % g
    t = idx // (g * UG_PART)
    i = idx % UG_PART
    part = part0 + p
    tile = i // 16
    r = i % 16
    at = (16 * (r // 4) + t) * 4 + r % 4
    gv, up = [
        pairwise_sum(
            [
                fx.ptr_load(red + ug_red_slot(rs, p, tile, ks, h) * 64 * 4 + at)
                for ks in range(rs.ug_k_slices)
            ]
        )
        for h in range(2)
    ]
    gc = fx.min(gv, fx.Float32(LIMIT))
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
    if i % 4 == 0:
        st_dev(word, c["mid"], row * d.mid_words + part * 8 + i // 4)
    if i == 0:
        st_dev(code, c["mids"], mid_code_index(d, row, part))


# ---------------------------------------------------------------- down
def down_stage_loads(c, slots, firsts, counts, n):
    """Issue each slot's first down pick tile's MID loads into registers."""
    mrows0 = mid_lds_rows(c["S"], c["rs"], n)
    out = []
    if const_expr(mrows0 > 0):
        pool = MID_LDS_BUFS // slots
        # one down_mfma covers 16 pick columns: never stage more than a TILE a pass;
        # a slot cannot hold more picks than a token tile (a token picks an expert once)
        mrows = min(mrows0 * pool, TILE, c["rs"].tile_picks)
        for i in range_constexpr(slots):
            out.append(
                mid_stage_loads(c, firsts[i], fx.min(counts[i], fx.Int32(mrows)), mrows)
            )
    return out


@flyc.jit
def down_stage_stores(c, slots, firsts, counts, vs, n):
    """Store the first down pick tiles' MID loads into each slot's LDS buffer."""
    mrows0 = mid_lds_rows(c["S"], c["rs"], n)
    if const_expr(mrows0 > 0):
        pool = MID_LDS_BUFS // slots
        mrows = min(mrows0 * pool, TILE, c["rs"].tile_picks)
        stride = mid_lds_row_alloc(c["d"])
        for i in range_constexpr(slots):
            buf = c["dmid"] + (c["wave"] * MID_LDS_BUFS + i * pool) * (mrows0 * stride)
            mid_stage_stores(c, buf, fx.min(counts[i], fx.Int32(mrows)), mrows, vs[i])


@flyc.jit
def down_round(c, tasks, n, slots, us, ucs, scs, avs, firsts, counts, nu):
    """Compute one down round's slots ``ucs`` from its issued weight/scale/flag loads.

    The first pick tile of each slot was staged into LDS before the weight loads
    (``down_stage_loads``/``down_stage_stores``); any further tiles stage themselves here.
    """
    s = c["S"]
    mrows0 = mid_lds_rows(s, c["rs"], n)
    if const_expr(mrows0 > 0):
        pool = MID_LDS_BUFS // slots
        # one down_mfma covers 16 pick columns: a pass stages at most a TILE
        mrows = min(mrows0 * pool, TILE, c["rs"].tile_picks)
        stride = mid_lds_row_alloc(c["d"])
        for i in range_constexpr(slots):
            buf = c["dmid"] + (c["wave"] * MID_LDS_BUFS + i * pool) * (mrows0 * stride)
            cnt0 = fx.min(counts[i], fx.Int32(mrows))
            mid = mid_operands_lds(c, buf, firsts[i], cnt0, mrows)
            j0 = fx.Int32(0)
            while j0 < counts[i]:
                if j0 > 0:
                    cnt = fx.min(counts[i] - j0, fx.Int32(mrows))
                    vs = mid_stage_loads(c, firsts[i] + j0, cnt, mrows)
                    mid_stage_stores(c, buf, cnt, mrows, vs)
                    mid = mid_operands_lds(c, buf, firsts[i] + j0, cnt, mrows)
                cnt = fx.min(counts[i] - j0, fx.Int32(mrows))
                # the pick's LDS load is shared by the slot's n tasks: hoist it once
                pick = c["rs"].pick_at(
                    c["tab"], firsts[i] + j0 + fx.min(c["lane"] % 16, cnt - 1)
                )
                for j in range_constexpr(n):
                    down_mfma(
                        c,
                        j,
                        tasks[j],
                        scs[i],
                        mid,
                        firsts[i] + j0,
                        cnt,
                        pick,
                        avs[j * slots + i],
                        us[i] < nu,
                    )
                j0 = j0 + mrows
    else:
        mids = [mid_operands(c, f, k) for f, k in zip(firsts, counts)]
        picks = [
            c["rs"].pick_at(c["tab"], f + fx.min(c["lane"] % 16, k - 1))
            for f, k in zip(firsts, counts)
        ]
        for i in range_constexpr(slots):
            for j in range_constexpr(n):
                down_mfma(
                    c,
                    j,
                    tasks[j],
                    scs[i],
                    mids[i],
                    firsts[i],
                    counts[i],
                    picks[i],
                    avs[j * slots + i],
                    us[i] < nu,
                )
            # a slot of more than 16 picks: its next pick tile's rows
            if const_expr(s > TILE):
                for j0 in range_constexpr(TILE, s, TILE):
                    if j0 < counts[i]:
                        more = mid_operands(c, firsts[i] + j0, counts[i] - j0)
                        pick = c["rs"].pick_at(
                            c["tab"],
                            firsts[i] + j0 + fx.min(c["lane"] % 16, counts[i] - j0 - 1),
                        )
                        for j in range_constexpr(n):
                            down_mfma(
                                c,
                                j,
                                tasks[j],
                                scs[i],
                                more,
                                firsts[i] + j0,
                                counts[i] - j0,
                                pick,
                                avs[j * slots + i],
                                us[i] < nu,
                            )


# ---------------------------------------------------------------- TP2 sum
# The TP2 exchange is self-matched: the CTA that computed a down task sums it, so
# its own partial stays in registers (no self push, no self poll, no cross-CTA wait)
# and only the peer's copy crosses XGMI.  Each rank's ffn region holds the peer's
# partials, task-major with every task span padded to whole 128 B lines:
#   word = task * stride + row * 8 + OCT_WORDS * g          (row < rows)
# where rows is s (or the rank's own rows in token parallel), stride =
# ceil(rows * 8 / 32) * 32 words and an oct (8 rows = 4 bf16-pair words = 16 B) is
# one push store, one poll load and one out store a thread (n <= 2 tasks x s <= 48
# tokens x 2 octs <= 192 active threads, one pass).  Zero is the unwritten sentinel;
# a zero payload word is pushed as (-0, -0) = 0x80008000, an additive identity, so
# the reader sums the encoded words with no decode.  ``_zinit`` zeroes this launch's
# span at the top of ``run_moe``, the whole FFN front before either down push.
OCT = 8  # rows a thread
OCT_WORDS = OCT // 2  # bf16-pair words (i32) an oct: 4
OCT_PER = ROWS // OCT  # octs a 16-row task: 2
ZERO_NEG = -2147450880  # 0x80008000: bf16 (-0, -0)


def tp2_stride(rows):
    """Task stride in words: whole 128 B lines (32 words), so no two CTAs share one."""
    return (rows * 8 + 31) // 32 * 32


def tp2_word(task, row, g, stride):
    """Word index of oct ``g`` (rows 8g .. 8g + 7 of 16-row ``task``) at token ``row``."""
    return task * stride + row * (OCT_PER * OCT_WORDS) + OCT_WORDS * g


def _zenc(w):
    """Zero-sentinel encode: an all-zero bf16 pair becomes (-0, -0) (nonzero, exact)."""
    return (w == fx.Int32(0)).select(fx.Int32(ZERO_NEG), w)


def _zvec4(zs):
    return fx.Vector.from_elements([fx.Int32(z) for z in zs], fx.Int32)


def _zload(addr, i):
    """Issue one 16 B CM_SYS load of an oct (not waited on); ``MASK_OOB`` bounds the
    resource so an inactive or token-parallel non-owner thread's ``MASK_OOB // 4``
    offset makes no memory traffic."""
    return fx.Vector(
        bo.buffer_load(
            rsrc(addr, MASK_OOB),
            fx.Int32(i),
            vec_width=OCT_WORDS,
            dtype=T.i32,
            cache_modifier=CM_SYS,
        )
    )


def _zpending(v):
    """Whether any of an oct's four zero-sentinel words is still unwritten.

    Unsigned min over the four words is 0 iff some word is 0 (the zero sentinel is the
    smallest u32; ``_zenc`` never stores an all-zero word for a real value)."""
    m = fx.Uint32(v[0])
    for e in range_constexpr(1, OCT_WORDS):
        m = fx.min(m, fx.Uint32(v[e]))
    return m == fx.Uint32(0)


@flyc.jit
def _zwait(addr, i, first):
    """Wait for the four words of oct ``i`` of ``addr``; ``first``: a load issued earlier."""
    return _spin(lambda: _zload(addr, i), _zpending, first=first)


@flyc.jit
def _zinit(c):
    """Zero this launch's TP2 exchange span: 16 B a thread over disjoint slices of the
    BLOCKS CTAs (the span is 32 words a task, so the slices cover ``[0, words)`` exactly)."""
    s, bid, tid = c["S"], c["bid"], c["tid"]
    own = c["own"]
    rows = s if const_expr(own is None) else own
    chunks = DOWN_TASKS * tp2_stride(rows) // OCT_WORDS
    per_cta = (chunks + BLOCKS - 1) // BLOCKS
    q = bid * per_cta + tid
    if (tid < per_cta) & (q < chunks):
        bo.buffer_store(
            _zvec4([0] * OCT_WORDS),
            rsrc(c["sym"] + fx.Int64(c["ffn_off"])),
            fx.Int32(q * OCT_WORDS),
            cache_modifier=CM_SYS,
        )


@flyc.jit
def _tp2_map(e, n, per):
    """(j, row, g) of flat oct index ``e``; n <= 2 tasks, ``per = s * OCT_PER`` octs a task."""
    if const_expr(n == 2):
        hi = e >= per
        j = hi.select(fx.Int32(1), fx.Int32(0))
        rem = hi.select(e - per, e)
    else:
        j = fx.Int32(0)
        rem = e
    return j, rem >> 1, rem & 1


def tp2_oct_index(c, task, t, g):
    """The local exchange word index of oct ``g`` of ``task`` at token ``t`` that this
    rank polls for the peer's partial.  Token parallel: only the row's owner reads it;
    a non-owner gets ``MASK_OOB // 4``, which the ``rsrc(addr, MASK_OOB)`` descriptor
    bounds to no memory traffic (zero words, never waited on)."""
    s, own, rank = c["S"], c["own"], c["rank"]
    rows = s if const_expr(own is None) else own
    stride = tp2_stride(rows)
    if const_expr(own is None):
        return tp2_word(task, t, g, stride)
    mine = (t >= own) == (rank == 1)
    return mine.select(
        tp2_word(task, t - rank * own, g, stride), fx.Int32(MASK_OOB // 4)
    )


def _own_oct(c, task, j, t, r0, gsh):
    """This rank's routed + shared partial for ``task``, token ``t``, rows r0 .. r0+7:
    four zero-sentinel-encoded bf16-pair words (f32 accumulation over the top-k, one
    bf16 rounding, exact same rows/order as ``down_combine``), and the peer poll load.

    ``gsh``: the multi-tile shared-down producer split (mode 1) wrote this task's shared
    sums to global ``sh_out`` (L2) as bf16 rows; read them straight from there (no LDS
    copy + barrier), one 16 B load an oct.
    The shared loads go out before the top-k FMA chain so their latency overlaps it.
    The oct's two 4-row halves are loaded in a per-lane order (``(t >> 2) & 1``, a token
    bit independent of ``g``) and swapped back at the end: 8/16 LDS bank spans, not 4.

    The peer poll is issued here, after the ``sh_out`` load: the compiler reuses the
    ``sh_out`` load's registers for the FMA accumulators and waits on it (``vmcnt``)
    ahead of the top-k chain; issued before it, the uncached CM_SYS poll would be the
    oldest outstanding load and that wait would stall on its whole round trip,
    serializing the poll ahead of the combine.  Issued after it the poll is the youngest
    vmem load, so the ``sh_out`` wait leaves it in flight over the LDS reads, the FMA
    chain and the push (``tp2_sum_tail`` then waits on it after the push, as before)."""
    s, tab = c["S"], c["tab"]
    topk = c["rs"].topk
    swap = (t >> 2) & 1
    sw = swap == 1
    ho = 4 * swap
    if const_expr(gsh):
        # sh_out holds the shared sums as bf16 rows (``sdl``'s sums are bf16-rounded
        # already): one 16 B load covers the whole oct, so the compiler's wait for it
        # leaves the peer poll issued after it in flight over the top-k chain.
        wv = fx.Vector(
            bo.buffer_load(
                rsrc(c["sh_out"].value),
                (task * s + t) * (ROWS // 2) + (r0 >> 1),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        rows = [
            bf_lo(wv[q // 2]) if q % 2 == 0 else bf_hi(wv[q // 2])
            for q in range_constexpr(OCT)
        ]
        sv = [
            [sw.select(rows[4 + q], rows[q]) for q in range_constexpr(4)],
            [sw.select(rows[q], rows[4 + q]) for q in range_constexpr(4)],
        ]
    else:
        sv = []
        for h in range_constexpr(2):
            off = ho if h == 0 else 4 - ho
            sv.append(
                fx.Vector(
                    fx.ptr_load(
                        c["sdl"] + ((j * s + t) * ROWS + r0 + off),
                        result_type=fx.Vector.make_type(4, fx.Float32),
                    )
                )
            )
    zp = _zload(
        c["sym"] + fx.Int64(c["ffn_off"]),
        tp2_oct_index(c, task, t, r0 // OCT),
    )
    accs = [fx.Float32(0.0) for _ in range(OCT)]
    base = j * (c["rs"].picks * 16) + t * (topk * 16) + r0
    for k in range_constexpr(topk):
        w = c["rs"].route_w(tab, s, t, k)
        for h in range_constexpr(2):
            off = ho if h == 0 else 4 - ho
            v = fx.Vector(
                fx.ptr_load(
                    c["contrib"] + base + k * 16 + off,
                    result_type=fx.Vector.make_type(4, fx.Float32),
                )
            )
            for q in range_constexpr(4):
                accs[4 * h + q] = fmath.fma(v[q], w, accs[4 * h + q])
    wds = []
    for h in range_constexpr(2):
        wds.append(
            bf16_pair(accs[4 * h] + sv[h][0], accs[4 * h + 1] + sv[h][1]).bitcast(
                fx.Int32
            )
        )
        wds.append(
            bf16_pair(accs[4 * h + 2] + sv[h][2], accs[4 * h + 3] + sv[h][3]).bitcast(
                fx.Int32
            )
        )
    a0, a1, b0, b1 = wds
    out = [sw.select(b0, a0), sw.select(b1, a1), sw.select(a0, b0), sw.select(a1, b1)]
    return [_zenc(w) for w in out], zp


def _sum_oct_store(c, a, t, col, own_w, peer_w):
    """Sum an oct's four TP2 bf16-pair words and store 16 B to ``out``.

    fp32 addition of two finite bf16 operands is commutative (signed zeros included), so
    both ranks compute the same bits without a rank select; every partial is encoded by
    ``_zenc`` as an exact value (a zero payload is (-0,-0), the additive identity)."""
    wds = []
    for e in range_constexpr(OCT_WORDS):
        l0, l1 = bf2_f32(own_w[e])
        h0, h1 = bf2_f32(peer_w[e])
        wds.append(bf16_pair(l0 + h0, l1 + h1))
    bo.buffer_store(
        fx.Vector.from_elements(wds, fx.Float32),
        rsrc(a["out"]),
        fx.Int32((t * HIDDEN + col) >> 1),
    )


@flyc.jit
def tp2_sum_tail(c, tasks, gsh=False):
    """TP2 down tail: this rank's combine + peer push, then the peer wait and the sum
    into ``out``, closing stamps 25 (down) and 26 (sum) at their boundaries.

    The push and the wait live in one block, so no polled word crosses a join/phi
    between them: the peer poll load, issued right after the one 16 B ``sh_out`` load,
    is left in flight by the compiler's ``vmcnt(1)`` wait for ``sh_out`` over the LDS
    top-k chain and the push, and is only waited on in ``_zwait`` after the push (at
    240 VGPRs a returned poll word would be copied through a phi register before the
    push, waiting out its round trip ahead of it).  Token parallel: only the row's owner
    sums it; every rank pushes the peer's rows to their owner's region."""
    s, tid = c["S"], c["tid"]
    n = len(tasks)
    own, rank = c["own"], c["rank"]
    per = s * OCT_PER
    total = n * per
    rows = s if const_expr(own is None) else own
    stride = tp2_stride(rows)
    a = c["args"]
    own_addr = c["sym"] + fx.Int64(c["ffn_off"])
    pdst = (rank == 0).select(c["peer_addr"](1), c["peer_addr"](0)) + fx.Int64(
        c["ffn_off"]
    )
    if tid < total:
        j, t, g = _tp2_map(tid, n, per)
        task = tasks[0] if const_expr(n == 1) else (j == 1).select(tasks[1], tasks[0])
        wds, zp = _own_oct(c, task, j, t, OCT * g, gsh)
        # zero-sentinel push: this rank's partial oct to the peer (token parallel: only
        # the rows the peer owns)
        if const_expr(own is None):
            bo.buffer_store(
                _zvec4(wds),
                rsrc(pdst),
                tp2_word(task, t, g, stride),
                cache_modifier=CM_SYS,
            )
        else:
            if (t >= own) != (rank == 1):
                bo.buffer_store(
                    _zvec4(wds),
                    rsrc(pdst),
                    tp2_word(task, t - (1 - rank) * own, g, stride),
                    cache_modifier=CM_SYS,
                )
        # down closes here, the sum opens: one store a thread, after the push
        stamp(c, 25)
        col = task * ROWS + OCT * g
        own_w = [wds[0], wds[1], wds[2], wds[3]]
        # Opaque moves after the push: the compiler otherwise hoists the polled words'
        # zero-sentinel check (and with it their vmcnt wait) ahead of the push store,
        # holding the peer's partial back for the poll's round trip.  The move forces
        # the wait to land here, after the push has been issued.
        first = _zvec4([fresh(zp[e]) for e in range(OCT_WORDS)])
        if const_expr(own is None):
            zr = _zwait(own_addr, tp2_word(task, t, g, stride), first)
            _sum_oct_store(c, a, t, col, own_w, [zr[e] for e in range(OCT_WORDS)])
        else:
            if (t >= own) == (rank == 1):
                row = t - rank * own
                zm = _zwait(own_addr, tp2_word(task, row, g, stride), first)
                _sum_oct_store(c, a, t, col, own_w, [zm[e] for e in range(OCT_WORDS)])
        stamp(c, 26)


@flyc.jit
def stage_down(c, tasks, mode=0, rank=0):
    """Run the CTA's down tasks: routed experts of U, the shared expert, their sum pushed to every rank.

    Multi-tile ``mode`` (shared-down producer/consumer split so the n=2 pair CTAs, the
    down critical path, do no shared GEMV):
      0: single-tile (or no-fit multi), the CTA computes its own shared sums into LDS
      1: n=2 pair CTA: skips down_shared; polls ``shf[task]`` and copies ``sh_out`` into LDS ``sdl``
      2: n=1 producer: computes its own task's shared sums plus one n=2 task's
         (``rank - (DOWN_TASKS - BLOCKS)``), publishes that task's ``sh_out`` + ``shf``
      3: n=1 CTA: its own shared sums into LDS (as mode 0)"""
    s, wave, tab, d = c["S"], c["wave"], c["tab"], c["d"]
    n = len(tasks)
    # the down stage's own LDS layout depends on the CTA's task count n: the n=1 CTAs
    # (the down critical path) need one task's contrib, so their freed words buy a
    # 4th staged MID row at s42/s48 (s6/h2/h8 keep their rows; n=2 keeps its layout)
    cd = down_context(c, n)
    nu = cd["rs"].n_union(tab, s)
    # slots of U a round: the loads of a round stay the same
    slots = DOWN_R_MAX // n
    per_round = WAVES * slots
    rounds = (nu + per_round - 1) // per_round
    # single-tile: the shared down projection can run on the slack waves (the last
    # waves take fewer slots in the partial last round).  One shared task is 16x1152 B
    # = 18.4 KB = two 16-row routed task units: n=1 needs two slots of slack on wave 7
    # (rem 2..14), n=2 one slot on each of waves 6/7 (rem <= 6).  Otherwise the CTA
    # runs the existing all-wave ``down_shared`` (e.g. U=15 draft, U=32).
    single_owned = not cd["rs"].multi
    if const_expr(single_owned):
        rem_last = nu - (rounds - 1) * per_round
        if const_expr(n == 1):
            owner_ok = (rem_last >= 2) & (rem_last <= 14)
        else:
            owner_ok = rem_last <= 6
    # round 0's loads go out ahead of the shared expert's down so their HBM latency overlaps
    # its GEMV (the barriers inside down_shared keep the loads from sinking past it)
    us0 = [wave * slots + i for i in range(slots)]
    ucs0 = [fx.min(u, nu - 1) for u in us0]
    # wait only on this round's slots' ug tasks; the flags' loads go out ahead of the
    # round's MID staging and weights so their latency overlaps the weights
    flags0 = [(c["ugf"], f, 1) for f in down_ug_flags(cd, ucs0)]
    first0 = cd["poll_issue"](flags0)
    firsts0 = [uniform(cd["rs"].slot_first(tab, u)) for u in ucs0]
    counts0 = [
        uniform(cd["rs"].slot_first(tab, u + 1)) - f for u, f in zip(ucs0, firsts0)
    ]
    if const_expr(single_owned):
        if owner_ok:
            # stage the shared x ahead of the routed w2 batch: the mailbox poll and
            # LDS stores are then older than w2, and the workgroup barrier does not
            # drain w2.  The owner waves consume it after their routed slots.
            load_smid_tile(cd, 0, min(TILE, s), d.sh_inter // 32)
    cd["poll_wait"](flags0, first0)
    # the first pick tiles' MID loads go out before the weights (they are the older
    # requests, so the LDS store waits only on them while the w2 HBM batch stays in
    # flight) and land in LDS once the weights are issued
    svs0 = down_stage_loads(cd, slots, firsts0, counts0, n)
    # keep the MID staging loads ahead of the weight batch: their LDS store then
    # waits only on them while the w2 HBM loads stay in flight
    rocdl.sched_barrier(0)
    scs0, avs0 = down_weights(cd, tasks, ucs0, nu)
    down_stage_stores(cd, slots, firsts0, counts0, svs0, n)
    # the shared expert's down projection: its input is ready long before the routed
    # results. Multi-tile mode 1 (the n=2 pair CTAs) skips it; mode 2 (the n=1 producer
    # CTAs) also computes one n=2 task's shared sums and publishes them to sh_out.
    # Single-tile with slack waves runs it on the owner waves after the routed loop
    # instead (``down_shared_wave``).
    if const_expr(mode == 2):
        task_sh = rank - (DOWN_TASKS - BLOCKS)
        down_shared(cd, [tasks[0], task_sh])
    elif const_expr(mode != 1):
        if const_expr(single_owned):
            if ~owner_ok:
                down_shared(cd, tasks)
        else:
            down_shared(cd, tasks)
    if const_expr(mode == 2):
        store_sdl_sh(cd, task_sh, 1)
        publish(cd["put"], cd["shf"], task_sh, 1, cd["tid"] == 0)
    # one wave's slots are adjacent U slots, so in the last round the valid ones pack at
    # the front: a wave whose first slot is past U skips the whole round (loads and MFMAs
    # included; the old wave-strided mapping clamped every invalid slot to nu - 1 and
    # re-issued its whole weight/scale/MID fetch)
    if us0[0] < nu:
        down_round(cd, tasks, n, slots, us0, ucs0, scs0, avs0, firsts0, counts0, nu)
    for rnd in range(1, rounds, 1):
        base = per_round * rnd
        us = [base + wave * slots + i for i in range(slots)]
        if base + wave * slots < nu:
            ucs = [fx.min(u, nu - 1) for u in us]
            flags = [(c["ugf"], f, 1) for f in down_ug_flags(cd, ucs)]
            first = cd["poll_issue"](flags)
            firsts = [uniform(cd["rs"].slot_first(tab, u)) for u in ucs]
            counts = [
                uniform(cd["rs"].slot_first(tab, u + 1)) - f
                for u, f in zip(ucs, firsts)
            ]
            cd["poll_wait"](flags, first)
            svs = down_stage_loads(cd, slots, firsts, counts, n)
            rocdl.sched_barrier(0)
            scs, avs = down_weights(cd, tasks, ucs, nu)
            down_stage_stores(cd, slots, firsts, counts, svs, n)
            down_round(cd, tasks, n, slots, us, ucs, scs, avs, firsts, counts, nu)
    if const_expr(single_owned):
        if owner_ok:
            # the owner waves finished their routed slots early: run one shared task's
            # full-K FP8 GEMV each in that slack, then join the existing tail barrier
            down_shared_wave(cd, tasks, n, min(TILE, s))
    gpu.barrier()
    if const_expr(d.tp == 2):
        # TP2 fused self-matched exchange: mode 1 reads sh_out (bf16 rows) directly (its
        # two adjacent shf flags are one 16 B tagged poll); the tail pushes this rank's
        # oct, then waits for the peer's and sums into ``out`` (stamps 25 and 26), so no
        # thread waits on a peer value before publishing its own (no LDS pair, no barrier).
        if const_expr(mode == 1):
            cd["poll"]([(cd["shf"], tasks[0], 2)])
        tp2_sum_tail(cd, tasks, gsh=(mode == 1))
        return
    if const_expr(mode == 1):
        cd["poll"]([(cd["shf"], tasks[0], 1), (cd["shf"], tasks[1], 1)])
        load_sdl_sh(cd, tasks[0], 0)
        load_sdl_sh(cd, tasks[1], 1)
        gpu.barrier()
    for t0, nn in token_tiles(s):
        for j in range_constexpr(n):
            down_combine(cd, tasks[j], j, t0, nn)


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


def down_weights(c, tasks, ucs, nu):
    """Issue ``stage_down``'s scale and weight loads for a round's slots ``ucs``.

    The CTA's tasks are the two 16-row halves of one 32-row E8M0 scale block (or one
    task): the 5 scale dwords are loaded once a slot and ``down_mfma`` picks each task's
    byte pair (``task % 2``)."""
    s, tab, a, d = c["S"], c["tab"], c["args"], c["d"]
    es = [uniform(c["rs"].union_expert(tab, s, u)) for u in ucs]
    block = tasks[0] // 2
    scs = [
        down_scale_dwords(c, a["w2_s"], e, block, d.down_scale_cols, d.inter // 128)
        for e in es
    ]
    avs = [
        fp4_tile_weights(
            c, a["w2"], e, HIDDEN, d.inter, task, 0, d.inter // 128, d.inter_real
        )
        for task in tasks
        for e in es
    ]
    return scs, avs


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
    return row * (d.inter // 32) + group % 4 * steps + group // 4


def mid_lds_row_words(d):
    """A MID row's stride in the down LDS staging buffer (dwords)."""
    return d.mid_words


def mid_code_words(d):
    """MIDS code dwords one pick row has: four j-groups of ``steps`` codes."""
    return d.inter // 32


# gfx950's 160 KB workgroup LDS, less a small margin: the MoE member of the LDS
# union (red, tab, pair, stage) may grow into it without raising occupancy
LDS_WORDS = (160 * 1024 - 1024) // 4


def down_context(c, n):
    """The down stage's context: the n-task LDS layout's pointers."""
    lay = down_lds_layout(c["S"], c["rs"], n)
    base = c["dmid"]
    return {
        **c,
        "dmid": base + lay["dmid"],
        "shared_xl": base + lay["shared_xl"],
        "shared_xsl": base + lay["shared_xsl"],
        "contrib": base + lay["contrib"],
        "sdl": base + lay["sdl"],
    }


def mid_lds_budget(s, rs, n):
    """The stage region's word cap and the down stage's other buffer words for n tasks."""
    d = rs.dims
    rows = tile_rows(s)
    x8 = rows * lds_row(X8_WORDS)
    groups = rows * lds_row(HIDDEN // 32)
    wsl = WAVES * wsl_words(d)
    shared_xl = rows * lds_row(d.sh_inter // 4) + lds_tail(d.sh_inter)
    shared_xsl = rows * lds_row(d.sh_inter // 32)
    # a CTA holds only its own n tasks' contrib (n=1 is the down critical path)
    contrib = n * rs.picks * 16
    sdl = n * s * ROWS
    down_rest = shared_xl + shared_xsl + contrib + sdl
    # the MoE LDS member's other arrays: red (2*WAVES*64*4 words), tab and pair
    other = 2 * WAVES * 64 * 4 + rs.tab_words + ROWS * s
    return max(x8 + groups, wsl + x8 + groups, LDS_WORDS - other), down_rest


def mid_lds_rows(s, rs, n):
    """Rows a wave-slot's down LDS buffer holds (MID row and its MIDS code row) in the
    160 KB LDS budget, for a CTA with n down tasks.

    The down stage's own buffers are smaller than the ug stage's x8 tile; the
    MoE LDS member's slack (up to the workgroup limit) holds ``MID_LDS_BUFS``
    per-wave buffers of MID + code rows without changing occupancy (one CTA a CU).
    One row charges both its MID bytes and its codes, so the 16 B/chunk copy loads
    replace the 16x-replicated global code loads as well as the MID loads.
    """
    d = rs.dims
    cap, down_rest = mid_lds_budget(s, rs, n)
    per_wave = WAVES * MID_LDS_BUFS * (mid_lds_row_words(d) + mid_code_words(d))
    return max(0, min(TILE, (cap - down_rest) // per_wave))


def down_lds_layout(s, rs, n):
    """Word offsets and total words of a down CTA's own LDS buffers (n tasks)."""
    d = rs.dims
    rows = tile_rows(s)
    mrows0 = mid_lds_rows(s, rs, n)
    dmid = WAVES * MID_LDS_BUFS * mrows0 * mid_lds_row_alloc(d)
    shared_xl = rows * lds_row(d.sh_inter // 4) + lds_tail(d.sh_inter)
    shared_xsl = rows * lds_row(d.sh_inter // 32)
    contrib = n * rs.picks * 16
    sdl = n * s * ROWS
    return {
        "mrows0": mrows0,
        "dmid": 0,
        "shared_xl": dmid,
        "shared_xsl": dmid + shared_xl,
        "contrib": dmid + shared_xl + shared_xsl,
        "sdl": dmid + shared_xl + shared_xsl + contrib,
        "words": dmid + shared_xl + shared_xsl + contrib + sdl,
    }


def mid_lds_row_alloc(d):
    """Dwords a staged buffer takes per row: the MID row, then its MIDS codes."""
    return mid_lds_row_words(d) + mid_code_words(d)


def mid_stage_chunks(d, count, maxrows):
    """16 B chunks a staged tile has (MID, then its MIDS codes) and their bounds.

    ``count`` is wave-uniform (one slot a wave): the slot picks are already
    readfirstlane'd at the call sites, so the load/store guards are uniform branches."""
    cpr = d.mid_words // 4
    nchunks, nloads = count * cpr, (maxrows * cpr + 63) // 64
    ccpr = mid_code_words(d) // 4
    return nchunks, nloads, count * ccpr, (maxrows * ccpr + 63) // 64


@flyc.jit
def mid_stage_loads(c, first, count, maxrows):
    """Issue a staged MID tile's global loads (16 B chunks a lane) into registers.

    An iteration whose 64-chunk block lies past the slot's ``count`` picks is skipped
    (a wave-uniform branch): a one-pick slot issues 2 MID + 1 code loads instead of
    the ``maxrows`` buffer's 4 + 1, which the round paid as masked OOB loads."""
    lane, d = c["lane"], c["d"]
    nchunks, nloads, cnchunks, cnloads = mid_stage_chunks(d, count, maxrows)
    r_mid = rsrc(c["mid"].value, MASK_OOB)
    base = first * d.mid_words
    vs = []
    for i in range_constexpr(nloads):
        v = fx.Vector.filled(4, 0, fx.Int32)
        if i * 64 < nchunks:
            ci = i * 64 + lane
            off = (ci < nchunks).select(base + ci * 4, fx.Int32(MASK_OOB // 4))
            v = fx.Vector(
                bo.buffer_load(
                    r_mid, off, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
        vs.append(v)
    r_mids = rsrc(c["mids"].value, MASK_OOB)
    cbase = first * mid_code_words(d)
    for i in range_constexpr(cnloads):
        v = fx.Vector.filled(4, 0, fx.Int32)
        if i * 64 < cnchunks:
            ci = i * 64 + lane
            off = (ci < cnchunks).select(cbase + ci * 4, fx.Int32(MASK_OOB // 4))
            v = fx.Vector(
                bo.buffer_load(
                    r_mids, off, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
        vs.append(v)
    return vs


@flyc.jit
def mid_stage_stores(c, buf, count, maxrows, vs):
    """Store a staged tile's loaded chunks into LDS ``buf`` (MID rows, then the code
    rows) and wait for the LDS writes: each wave reads only its own buffer, so no CTA
    barrier."""
    lane, d = c["lane"], c["d"]
    nchunks, nloads, cnchunks, cnloads = mid_stage_chunks(d, count, maxrows)
    for i in range_constexpr(nloads):
        ci = i * 64 + lane
        if ci < nchunks:
            fx.ptr_store(vs[i], buf + ci * 4)
    tail = buf + maxrows * d.mid_words
    for i in range_constexpr(cnloads):
        ci = i * 64 + lane
        if ci < cnchunks:
            fx.ptr_store(vs[nloads + i], tail + ci * 4)
    rocdl.s_waitcnt(lgkmcnt=0)


def mid_operands_lds(c, buf, first, count, maxrows):
    """Load the MFMA B operands of picks first .. first + count - 1 from LDS ``buf``."""
    lane, d = c["lane"], c["d"]
    j = lane // 16
    row = fx.min(lane % 16, count - 1)
    steps = d.inter // 128
    row_word = row * mid_lds_row_words(d) + j * 4
    bvs = []
    for st in range_constexpr(steps):
        halves = []
        for h in range_constexpr(2):
            v = fx.ptr_load(
                buf + row_word + (st * 32 + 16 * h),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
            if const_expr(st * 128 + 64 * h + 48 >= d.inter_real):
                past = st * 128 + 64 * h + 16 * j >= d.inter_real
                v = past.select(fx.Vector.filled(4, 0, fx.Int32), v)
            halves.append(v)
        bvs.append(fp8_operand(halves))
    # this lane's codes, one a K step: staged after the MID rows
    cbase = buf + maxrows * d.mid_words + row * mid_code_words(d) + j * steps
    sbs = []
    for w0 in range_constexpr(0, steps, 4):
        n = min(4, steps - w0)
        if const_expr(n == 1):
            sbs.append(fx.ptr_load(cbase + w0))
        else:
            v = fx.Vector(
                fx.ptr_load(
                    cbase + w0,
                    result_type=fx.Vector.make_type(n, fx.Int32),
                )
            )
            sbs += [v[k] for k in range(n)]
    for st in range_constexpr(steps):
        if const_expr((st + 1) * 128 > d.inter_real):
            past = (4 * st + j) * 32 >= d.inter_real
            sbs[st] = past.select(fx.Int32(UNIT_SCALE), sbs[st])
    return bvs, sbs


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


def down_shared_loads(c, w, ws, k, rg):
    """This wave's shared-expert down weight loads (row-major FP8, K = ``k``).

    ``gemv_fp8_loads`` clamps the ragged last K step of the 8-wave split onto every
    wave, so waves past ``steps`` issued a dead CM_NT load of that step (16.1 KB per
    task at TP2: 5.2 MB a layer per rank, across the 7 dead waves).  Mask the dead
    step's loads past the descriptor instead (``rsrc(..., MASK_OOB)`` with the
    ``MASK_OOB // 4`` dword offset, the ``mid_stage_loads`` idiom): no memory request,
    and ``gemv_fp8_mfmas`` still zeroes the step's MFMA through its own ``live`` mask.
    The live steps' addresses are identical to ``gemv_fp8_loads(row_major=True)``."""
    lane, wave = c["lane"], c["wave"]
    j = lane // 16
    kg = k // 32
    steps = (k + 127) // 128
    per = (steps + WAVES - 1) // WAVES
    ragged = steps % WAVES != 0
    r_w, r_ws = rsrc(w, MASK_OOB), rsrc(ws, MASK_OOB)
    dead = fx.Int32(MASK_OOB // 4)
    row = rg * 16 + lane % 16
    out = []
    for i in range_constexpr(per):
        st = wave + WAVES * i
        live = (st < steps) if ragged else True
        sc = fx.min(st, steps - 1)
        lo_at = row * (k // 4) + sc * 32 + j * 4
        hi_at = row * (k // 4) + fx.min(2 * sc + 1, k // 64 - 1) * 16 + j * 4
        wsi = (rg // 2) * kg + fx.min(sc * 4 + j, kg - 1)
        wd_at = wsi // 4
        if const_expr(ragged):
            lo_at = live.select(lo_at, dead)
            hi_at = live.select(hi_at, dead)
            wd_at = live.select(wd_at, dead)
        lo = fx.Vector(
            bo.buffer_load(r_w, lo_at, vec_width=4, dtype=T.i32, cache_modifier=CM_NT)
        )
        hi = fx.Vector(
            bo.buffer_load(r_w, hi_at, vec_width=4, dtype=T.i32, cache_modifier=CM_NT)
        )
        word = fx.Int32(bo.buffer_load(r_ws, wd_at, vec_width=1, dtype=T.i32))
        out.append((lo, hi, (word >> (wsi % 4 * 8)) & 0xFF))
    return out


@flyc.jit
def _down_shared_step(c, k, xl, xsl, st, ops, acc, rows):
    """One K step of the shared expert's FP8 down GEMV for ``rows`` tokens.

    Single-wave/multi-row form of ``gemv._fp8_step_mfma`` with a trace-time step
    index, so the K-edge mask and group clamp fold (the shared expert's K is a
    multiple of 64)."""
    lane = c["lane"]
    lo, hi, sa = ops
    kg = k // 32
    j = lane // 16
    col = fx.min(lane % 16, rows - 1)
    x_row, s_row = lds_row(k // 4), lds_row(kg)
    past = (2 * st + 1) * 64 >= k
    av = fx.Vector.from_elements(
        [lo[d] for d in range(4)]
        + ([fx.Int32(0)] * 4 if past else [hi[d] for d in range(4)]),
        fx.Int32,
    )
    xlo = fx.ptr_load(
        xl + (col * x_row + st * 32 + j * 4),
        result_type=fx.Vector.make_type(4, fx.Int32),
    )
    xhi = fx.ptr_load(
        xl + (col * x_row + st * 32 + 16 + j * 4),
        result_type=fx.Vector.make_type(4, fx.Int32),
    )
    xv = fx.Vector.from_elements(
        [xlo[d] for d in range(4)]
        + ([fx.Int32(0)] * 4 if past else [xhi[d] for d in range(4)]),
        fx.Int32,
    )
    grp = st * 4 + j
    sb = fx.ptr_load(xsl + (col * s_row + fx.min(grp, kg - 1)))
    unit = grp >= kg
    sa = unit.select(fx.Int32(UNIT_SCALE), sa)
    sb = unit.select(fx.Int32(UNIT_SCALE), sb)
    return mfma_scaled(av, xv, acc, sa, sb)


@flyc.jit
def down_shared_wave(c, tasks, n, rows):
    """Compute the shared expert's down task on this slack wave into LDS ``sdl``.

    The single-tile form of ``down_shared``: owner wave ``WAVES - 1 - j`` computes
    task ``j``'s full K, with no K split across waves, no cross-wave ``row_sum`` and
    no CTA barrier.  Lane L holds token L % 16 and rows 4 * (L // 16) .. +3 of the
    16-row task, so its four rounded values store as one 16 B vector at
    ``sdl[j][token][4 * (L // 16)]`` (the layout ``_own_oct``/``down_combine`` read)."""
    wave = c["wave"]
    if wave >= WAVES - n:
        j = WAVES - 1 - wave
        task = tasks[0] if const_expr(n == 1) else (j == 1).select(tasks[1], tasks[0])
        a, d = c["args"], c["d"]
        k = d.sh_inter
        assert k % 64 == 0
        steps = (k + 127) // 128
        r_w, r_ws = rsrc(a["sw2"]), rsrc(a["sw2_s"])
        ops = [
            _fp8_step_load(c, r_w, r_ws, k, task, st, row_major=True)
            for st in range_constexpr(steps)
        ]
        acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
        acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
        for st in range_constexpr(steps):
            if st % 2 == 0:
                acc0 = _down_shared_step(
                    c, k, c["shared_xl"], c["shared_xsl"], st, ops[st], acc0, rows
                )
            else:
                acc1 = _down_shared_step(
                    c, k, c["shared_xl"], c["shared_xsl"], st, ops[st], acc1, rows
                )
        acc = acc0 + acc1
        lane = c["lane"]
        t, g = lane % 16, lane // 16
        if t < rows:
            v = fx.Vector.from_elements(
                [bf16_round(acc[q]).bitcast(fx.Int32) for q in range(4)], fx.Int32
            )
            fx.ptr_store(v, c["sdl"] + (j * c["S"] + t) * ROWS + 4 * g)


@flyc.jit
def down_shared(c, tasks):
    """Run the shared expert's down projection of ``tasks``' rows for every token into LDS.

    The CTA's tasks (two sibling 16-row tiles or one) run their GEMVs back to back into
    ``red``'s two halves before one barrier, then one row-sum pass and one more barrier."""
    s, tid, red, d = c["S"], c["tid"], c["red"], c["d"]
    a = c["args"]
    n = len(tasks)
    shops = [
        down_shared_loads(c, a["sw2"], a["sw2_s"], d.sh_inter, task) for task in tasks
    ]
    for t0, nn in token_tiles(s):
        load_smid_tile(c, t0, nn, d.sh_inter // 32)
        for j in range_constexpr(n):
            gemv_fp8_mfmas(
                c,
                d.sh_inter,
                c["shared_xl"],
                c["shared_xsl"],
                red + j * (WAVES * 64 * 4),
                shops[j],
                rows=nn,
            )
        lds_barrier()
        if tid < ROWS * nn:
            for j in range_constexpr(n):
                v = row_sum(red + j * (WAVES * 64 * 4), tid % ROWS, tid // ROWS)
                at = (j * s + plus(t0, tid // ROWS)) * ROWS + tid % ROWS
                fx.ptr_store(bf16_round(v).bitcast(fx.Int32), c["sdl"] + at)
        lds_barrier()


@flyc.jit
def store_sdl_sh(c, task_sh, j):
    """Copy task ``j``'s shared sums from LDS ``sdl`` to global ``sh_out[task_sh]`` as
    bf16 pairs (``sdl``'s sums are bf16-rounded: exact), 16 B a thread."""
    s, tid = c["S"], c["tid"]
    n = s * ROWS
    for pas in range_constexpr(0, n, THREADS * 8):
        i = pas + tid * 8
        if i < n:
            v0 = fx.ptr_load(
                c["sdl"] + (j * n + i),
                result_type=fx.Vector.make_type(4, fx.Float32),
            )
            v1 = fx.ptr_load(
                c["sdl"] + (j * n + i + 4),
                result_type=fx.Vector.make_type(4, fx.Float32),
            )
            bo.buffer_store(
                fx.Vector.from_elements(
                    [
                        bf16_pair(v0[0], v0[1]),
                        bf16_pair(v0[2], v0[3]),
                        bf16_pair(v1[0], v1[1]),
                        bf16_pair(v1[2], v1[3]),
                    ],
                    fx.Float32,
                ),
                rsrc(c["sh_out"].value),
                (task_sh * n + i) >> 1,
                cache_modifier=CM_DEV,
            )


@flyc.jit
def load_sdl_sh(c, task_sh, j):
    """Copy global ``sh_out[task_sh]`` (bf16 pairs) into task ``j``'s LDS ``sdl`` rows
    as f32 (the same bf16-precision values ``down_shared`` stored)."""
    s, tid = c["S"], c["tid"]
    n = s * ROWS
    for pas in range_constexpr(0, n, THREADS * 8):
        i = pas + tid * 8
        if i < n:
            w = fx.Vector(
                bo.buffer_load(
                    rsrc(c["sh_out"].value),
                    (task_sh * n + i) >> 1,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            fx.ptr_store(
                fx.Vector.from_elements(
                    [bf_lo(w[0]), bf_hi(w[0]), bf_lo(w[1]), bf_hi(w[1])],
                    fx.Float32,
                ),
                c["sdl"] + (j * n + i),
            )
            fx.ptr_store(
                fx.Vector.from_elements(
                    [bf_lo(w[2]), bf_hi(w[2]), bf_lo(w[3]), bf_hi(w[3])],
                    fx.Float32,
                ),
                c["sdl"] + (j * n + i + 4),
            )


@flyc.jit
def down_combine(c, task, j, t0, n):
    """Down task ``task`` for tokens t0 .. t0 + n: routed sum in top-k order plus shared, pushed to every rank."""
    s, tid, d, tab = c["S"], c["tid"], c["d"], c["tab"]
    topk = c["rs"].topk
    if tid < ROWS * n:
        r = tid % ROWS
        tl = tid // ROWS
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
        rp = tid % (ROWS // 2)
        tl = tid // (ROWS // 2)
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
def down_mfma(c, j, task, sc, mid, first, count, pick, av, live):
    """Run down task ``task``'s routed MFMA on one slot of U.

    The E8M0 scale dword itself is the MFMA operand: its opselA immediate picks the
    step's byte, so no per-byte extraction into VGPRs is needed."""
    lane = c["lane"]
    # the 16-row half a task uses is byte ``task % 2`` of each step pair's dword; the
    # MFMA's opselA immediate then selects step 2u / 2u + 1's byte (0 / 2) of the
    # shifted dword
    half = task % 2
    jj = lane % 16
    bvs, sbs = mid
    # the K steps on DOWN_CHAINS accumulators in turn, summed in order
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(DOWN_CHAINS)]
    for i in range_constexpr(len(av)):
        h = i % DOWN_CHAINS
        accs[h] = mfma_scaled(
            av[i],
            bvs[i],
            accs[h],
            sc[i // 2] >> (8 * half),
            sbs[i],
            FP4,
            FP8,
            sa_byte=2 * (i % 2),
        )
    acc = accs[0]
    for h in range_constexpr(1, DOWN_CHAINS):
        acc = acc + accs[h]
    if live & (jj < count):
        # one 16 B LDS store of the lane's four rows (r = 4 * (lane // 16) + q)
        fx.ptr_store(
            acc,
            c["contrib"] + (j * c["rs"].picks * 16 + pick * 16 + 4 * (lane // 16)),
        )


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
    lds_barrier()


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
        acc0, acc1 = sum_partials(
            c["poll"], own, lambda src: region_pair(src, t, s, col), tp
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


def sh_split_fits(s, rs):
    """Whether the multi-tile shared-down producer split fits the stage LDS.

    The n=1 producer stores its own and one n=2 task's shared sums into an n=1
    CTA's ``sdl`` layout (``2 * s * ROWS`` words from ``lay1["sdl"]``); only a build
    whose stage array can grow to hold that tail (within ``LDS_WORDS``) runs the split,
    any other multi-tile build keeps the mode-0 path."""
    if not rs.multi:
        return False
    lay1, lay2 = down_lds_layout(s, rs, 1), down_lds_layout(s, rs, 2)
    rows = tile_rows(s)
    x8 = rows * lds_row(X8_WORDS)
    groups = rows * lds_row(HIDDEN // 32)
    wsl = WAVES * wsl_words(rs.dims)
    stage = max(
        x8 + groups,
        wsl + x8 + groups,
        lay1["words"],
        lay2["words"],
        lay1["sdl"] + 2 * s * ROWS,
    )
    other = 2 * WAVES * 64 * 4 + rs.tab_words + ROWS * s
    return other + stage <= LDS_WORDS


def sh_split_words(s, rs):
    """The extra stage words the multi-tile shared-down producer split needs (0: no split)."""
    return (
        down_lds_layout(s, rs, 1)["sdl"] + 2 * s * ROWS if sh_split_fits(s, rs) else 0
    )


def stage_lds(s, rs):
    """Word offsets into ``Smem.stage`` of the buffers that only one stage reads."""
    d = rs.dims
    # the x tile the shared / ug stages hold (every token's up to one tile)
    rows = tile_rows(s)
    x8 = rows * lds_row(X8_WORDS)
    groups = rows * lds_row(HIDDEN // 32)
    wsl = WAVES * wsl_words(d)
    # the down stage's MID staging buffers take the stage region's slack; the n=1
    # CTAs (one task's contrib) and the n=2 CTAs have different layouts
    lay1, lay2 = down_lds_layout(s, rs, 1), down_lds_layout(s, rs, 2)
    offsets = {
        "x8l": 0,
        "x8sl": x8,
        "wsl": 0,
        "x8rl": wsl,
        "x8rsl": wsl + x8,
        "dmid": lay2["dmid"],
        "shared_xl": lay2["shared_xl"],
        "shared_xsl": lay2["shared_xsl"],
        "contrib": lay2["contrib"],
        "sdl": lay2["sdl"],
    }
    words = {
        "shared": x8 + groups,
        "ug": wsl + x8 + groups,
        "down": max(lay1["words"], lay2["words"], sh_split_words(s, rs)),
    }
    return {"offsets": offsets, "words": {"all": max(words.values())}}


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
    for region, (off, _) in layout.items():
        c[region] = sreg(scratch, off, region)
    return c


@flyc.jit
def run_moe(c, key, bid, before_ug=None):
    """The MoE stages, in order (``before_ug``: work for this CTA once its shared
    expert's unit is done, off the routing's path)."""
    s, tid = key.tokens, c["tid"]
    if const_expr(c["d"].tp == 2):
        # zero this launch's TP2 exchange span long before either rank's down push
        _zinit(c)
    router_tasks, router_rows, router_lds = router_plan(s, c["rs"])
    c["router_rows"] = router_rows
    c["router_lds"] = router_lds
    router0 = c["rs"].router0
    # the base route placement keeps route off the shared-unit CTAs where the grid has
    # room: a route CTA runs its shared unit after the route, so the shared stage's tail
    # is the latest-starting shared unit
    route0 = c["rs"].route0
    shared0 = c["rs"].shared0
    shared_tasks = c["d"].shared_tasks
    ug_tasks = c["rs"].max_u * c["rs"].ug_parts
    for t in range(first_task(bid, XQ0), s, BLOCKS):
        await_x(c, [t])
        stage_xq(c, t)
        publish(c["put"], c["x8rdy"], t, 1, tid == 0)
    stamp(c, 19)
    multi = len(token_tiles(s)) > 1
    own_n = s if c["own"] is None else c["own"]
    if const_expr(router_lds):
        groups, per = router_groups(s, c["rs"])
        per_group = c["rs"].experts // router_rows * ROUTER_PARTS
        for task in range(first_task(bid, router0), router_tasks, BLOCKS):
            g0 = 0 if groups == 1 else task // per_group * per
            n = s if groups == 1 else fx.min(fx.Int32(per), s - g0)
            # the gate rows go out before x's wait (hostile to the memory queue when
            # late) and are staged before it, freeing their VGPRs for the x rows; the
            # xrdy flag loads are issued between the gate loads and their LDS stores
            router_gate_and_ready(c, task, g0, n)
            stage_router(c, task)
    else:
        groups, per = c["rs"].router_groups
        per_group = c["rs"].experts // ROWS * ROUTER_PARTS
        for task in range(first_task(bid, router0), router_tasks, BLOCKS):
            # wide, the gate rows go out before x's wait (narrower it is slower: ROCm/ATOM)
            wvs = (
                router_weights(c, task) if const_expr(s >= ROUTER_EARLY_FROM) else None
            )
            g0 = 0 if groups == 1 else task // per_group * per
            n = s if groups == 1 else fx.min(fx.Int32(per), s - g0)
            await_x_group(c, g0, n)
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
        # the gate and up weights in flight before x's wait
        a = c["args"]
        if const_expr(not multi):
            rdy = shared_x8_rdy(c, 0, s)
            gops = shared_fp8_loads(c, a["sgu"], a["sgu_s"], HIDDEN, unit)
            uops = shared_fp8_loads(
                c, a["sgu"], a["sgu_s"], HIDDEN, shared_tasks + unit
            )
            load_shared_x8(c, "x8r", "x8rs", c["x8l"], c["x8sl"], 0, s, rdy)
            stage_shared(c, unit, gops, uops, 0, s)
        else:
            # a task's tile units are adjacent CTAs, so they share one L2 weight fill
            nt = c["rs"].shared_units // shared_tasks
            task = unit // nt
            t0 = (unit % nt) * TILE
            n = fx.min(fx.Int32(TILE), s - t0)
            rdy = shared_x8_rdy(c, t0, n)
            gops = shared_fp8_loads(c, a["sgu"], a["sgu_s"], HIDDEN, task)
            uops = shared_fp8_loads(
                c, a["sgu"], a["sgu_s"], HIDDEN, shared_tasks + task
            )
            load_shared_x8(c, "x8r", "x8rs", c["x8l"], c["x8sl"], t0, n, rdy)
            stage_shared(c, task, gops, uops, t0, n)
    stamp(c, 22)
    if const_expr(before_ug is not None):
        before_ug()
    c["xl"], c["xsl"] = c["x8rl"], c["x8rsl"]
    if const_expr(multi):
        # past one token tile: the first round is placed, the rest come from the queue
        load_route(c, c["tab"])
        n_tiles = c["rs"].tile_first(c["tab"], c["rs"].n_union(c["tab"], s))
        ug_total = mplan.ug_tasks(n_tiles, c["rs"].ug_parts)
        task, end = ug_plan(c, ug_total, own_n)
        if task < end:
            stage_ug_pipe(c, task, end)
    else:
        # one token tile: every task placed over every CTA (stride BLOCKS); a shared-unit
        # CTA reaches ug after its shared unit and takes its share then (the 72 shared
        # CTAs were idle for the whole ug stage: 468/486 tasks over 184 CTAs is 3 a CTA,
        # over all 256 is 2)
        loaded = fx.Int32(0)
        at = first_task(bid, c["rs"].ug0)
        for task in range(at, (at < BLOCKS).select(fx.Int32(ug_tasks), at), BLOCKS):
            if loaded == 0:
                # X8R first: it is ready long before the routing
                load_x8_all(c, s)
                load_route(c, c["tab"])
            loaded = fx.Int32(1)
            stage_ug(c, task)
        if loaded == 0:
            # no ug task here: the down stage still reads the route table
            load_route(c, c["tab"])
    stamp(c, 24)
    assert BLOCKS < DOWN_TASKS <= 2 * BLOCKS
    # every CTA its tile; the first DOWN_TASKS - BLOCKS CTAs to arrive take the two
    # sibling 16-row halves of one 32-row scale block (tasks 0..127), the rest one tile
    # of 128..319 in arrival order (sibling tiles on consecutive arrivals share L2)
    rank = take_down_rank(c)
    if const_expr(multi and sh_split_fits(s, c["rs"])):
        # multi-tile shared-down producer/consumer split: the n=2 pair CTAs (mode 1) do
        # no shared GEMV; the first SH_EXTRA_RANKS n=1 CTAs (mode 2) produce the 128 n=2
        # tasks' shared sums, the rest (mode 3) only their own
        if rank < DOWN_TASKS - BLOCKS:
            stage_down(c, [2 * rank, 2 * rank + 1], 1, rank)
        elif rank < DOWN_TASKS - BLOCKS + SH_EXTRA_RANKS:
            stage_down(c, [DOWN_TASKS - BLOCKS + rank], 2, rank)
        else:
            stage_down(c, [DOWN_TASKS - BLOCKS + rank], 3, rank)
    elif rank < DOWN_TASKS - BLOCKS:
        stage_down(c, [2 * rank, 2 * rank + 1])
    else:
        stage_down(c, [DOWN_TASKS - BLOCKS + rank])
    # TP2: stage_down's tail owns the exchange (push -> stamp 25 -> wait -> sum -> stamp
    # 26); TP4/TP8 keep the tagged-pair down_combine and the ``stage_reduce`` below
    if const_expr(c["d"].tp != 2):
        stamp(c, 25)
        # token parallel: this rank's rows' sums alone, ``out`` from its first row
        cr = c if const_expr(c["own"] is None) else c["own_view"]
        for task in range(first_task(bid, RED0), RED_TASKS, BLOCKS):
            stage_reduce(cr, task)
        stamp(c, 26)


def await_x(c, tokens):
    """Wait for the FFN seam's normed rows of ``tokens``."""
    c["poll"]([(c["xrdy"], t, 1) for t in tokens])


@flyc.jit
def await_x_group(c, t0, n):
    """Wait for the FFN seam's normed rows t0 .. t0 + n - 1: a thread a pair of flags
    (16 B), one round trip.  A router task reads only its own token group, so a group
    whose rows this rank normed itself wakes before the peer's rows cross XGMI.  Every
    router CTA of a group polls the same few lines, so two flags a load halves the
    requests a CTA issues (and the serialization on them)."""
    tid = c["tid"]
    if const_expr(isinstance(n, int)):
        pairs = n // 2
        if tid < pairs:
            c["poll"]([(c["xrdy"], t0 + 2 * tid, 2)])
        if const_expr(n % 2 == 1):
            if tid == pairs:
                c["poll"]([(c["xrdy"], t0 + n - 1, 1)])
    else:
        pairs = n >> 1
        if tid < pairs:
            c["poll"]([(c["xrdy"], t0 + 2 * tid, 2)])
        if (n & 1) == 1:
            if tid == pairs:
                c["poll"]([(c["xrdy"], t0 + n - 1, 1)])
    lds_barrier()


def moe_args(*values) -> dict:
    """The MoE stages' arguments by name, in ``ARGS`` order."""
    assert len(values) == len(ARGS)
    return dict(zip(ARGS, values))
