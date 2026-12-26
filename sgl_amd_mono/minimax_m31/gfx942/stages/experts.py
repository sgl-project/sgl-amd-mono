# SPDX-License-Identifier: Apache-2.0
"""The routed experts of one rank: ``y[pick] = weight W2[e] swiglu(W13[e] x[row])``
for every (row, picked expert), read from SGLang's MXFP4 weights in place.

Numerics: SGLang's W4A16 path (triton_kernels' grouped matmuls, then
``_clamped_swiglu_oai`` and ``reduce``) bit for bit.

- a matrix product, an output of a (row, expert): one f32 accumulator from +0.0 over
  K in order, 16 K a 16x16x16 bf16 MFMA, which adds the K of its lane groups 0 and 1
  (the first 8), then those of groups 2 and 3. The weight is the exact bf16 of its
  MXFP4 code under its scale (``mxfp4``), so a product is the exact product, and
  nothing is scaled after the sum. That is the order of triton_kernels' kernel for
  these shapes, the same at every width and however many rows pick the expert; it
  is that library's choice of tile, so the build holds a step's MID and Y of every
  width to SGLang's own before the launch serves.
- gate / up: the sum rounded to bf16; SwiGLU-OAI as ``_clamped_swiglu_oai`` rounds
  it: gate clamped above at 7, up to +-7, ``bf16(gate * sigmoid(bf16(1.702 gate))) *
  bf16(up + 1)`` rounded, the sigmoid read from the table ``torch.sigmoid`` filled
  for every bf16.
- down: the sum times the row's route weight of the expert, in f32.

Expert-major: a slot is an expert and up to ``SLOT_COLS`` of the rows routed to it,
so an expert's weights are read once for all of them (an expert more rows pick takes
another slot). A (row, expert)'s sums are its own: they do not depend on the step's
other rows, on how many of them pick the expert, on the row's place or on the width.

The slots share the grid's CTAs in order and by cost, and a slot's CTAs its tasks
(``load_table``, ``cta_slot``), so a CTA works on one slot. A task is a wave's:

- a tile: 16 of the expert's weight rows times the slot's rows, one chain of MFMAs
  over all K on one accumulator. Lane ``16 g + m`` is weight row m and the row m of
  the slot (past its rows: nothing that is kept). Of an MFMA's 16 K, lane group g
  holds ``8 (g / 2) + g % 2 + {0 2 4 6}``: the even or the odd K of its first or
  second 8, which the MFMA adds as one pass whatever their places in the pass's two
  lane groups. The product of (weight row r, slot row j) is word ``r % 4`` of lane
  ``16 (r / 4) + j``.
- the weights of a 128-K block: one load, lane ``16 g + m`` the row's K ``32 g ..``
  (16 rows x 64 bytes, every cache line once). These are the K of the block's steps
  2 g and 2 g + 1, so each lane hands every lane of its row a dword with that lane's
  4 codes of the first step in its low nibbles and of the second in its high ones
  (three ``ds_bpermute`` a block), which ``mxfp4.dequant`` turns into the two
  steps' operands. The byte tables of a scale code are read from the CTA's LDS.
- an up task: a gate tile, its up tile, SwiGLU -> 16 K of MID. The slot's rows of X
  are in the CTA's LDS, as the lane groups read them: every K of up to
  ``NARROW_COLS`` rows. Of a wider slot's rows it holds half the K, so the CTA
  loads the other half between the two halves of its waves' chains, which keep
  their sums: a chain is the same MFMAs on the same accumulator either way.
- a down task: two tiles (32 output rows) -> Y. The wave keeps the slot's rows of MID
  in registers.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    ballot,
    bf16_pair,
    bf16_round,
    lane_gather,
    lanes_below,
    popcount,
    rsrc,
    uniform,
)
from sgl_amd_mono.common.plan import THREADS, WAVES
from sgl_amd_mono.common.sync import Space

from ..layout import (
    ALPHA,
    CTA_CAPACITY,
    DOWN_BLOCKS,
    DOWN_ROWS,
    DOWN_TASKS,
    EVEN_SHARE,
    EXPERTS,
    HIDDEN,
    INTER,
    LIMIT,
    NARROW_COLS,
    SHARED_UP_BASE,
    SHARED_UP_TASKS,
    SLOT_COLS,
    SLOT_COST,
    SLOT_SPLIT,
    TILE,
    TOPK,
    UP_BLOCKS,
    UP_SHARE,
    UP_TASKS,
    X_LDS_WORDS,
    capacity,
)
from ..mxfp4 import dequant, mfma16, perm, tables
from ..sync import flag_after_stores, stamp, store_dev, wave_sync

SIGMOID_ENTRIES = 1 << 16  # the table: f32 sigmoid of every bf16 bit pattern
# the experts' weights, bytes: a load is held to them (past them it reads zeros)
W13_BYTES = EXPERTS * 2 * INTER * (HIDDEN // 2)
S13_BYTES = EXPERTS * 2 * INTER * (HIDDEN // 32)
W2_BYTES = EXPERTS * HIDDEN * (INTER // 2)
S2_BYTES = EXPERTS * HIDDEN * (INTER // 32)
X_WORDS = HIDDEN // 2  # a row of XN, 4-byte words
MID_WORDS = INTER // 2  # a pick's MID
SLOT_BITS = SLOT_SPLIT.bit_length()  # bits of an expert's slot count
assert EXPERTS <= 256 and SLOT_COLS * SLOT_SPLIT < 256
assert TILE == 16 and SLOT_COLS <= TILE and DOWN_ROWS % TILE == 0


def tab_ld(c, i):
    return fx.ptr_load(c["tab"] + i)


def tab_st(c, v, i):
    fx.ptr_store(fx.Int32(v), c["tab"] + i)


def pool_ld(c, i):
    """Words i .. i + 3 of the stage's LDS (i a multiple of 4), one read."""
    v = fx.ptr_load(c["pool"] + i, result_type=fx.Vector.make_type(4, fx.Float32))
    return fx.Vector(v).bitcast(fx.Int32)


def pool_st(c, v, i):
    fx.ptr_store(v.bitcast(fx.Float32), c["pool"] + i)


# ---------------------------------------------------------------- the route table
@flyc.jit
def load_table(c, bid):
    """Every CTA: the step's picks -> the route table in its LDS (``layout.
    table_layout``): the experts' row masks, the slots in expert order, every pick's
    slot, and the slot of the CTA's tasks. A padded row's picks are -1: in no slot.
    Beside the wait for the picks, threads of their own wait for every row's XN,
    which the CTA's up tasks read (``fill_x``).

    The slots share the grid's CTAs in order, by cost and by the CTAs' capacity:
    with ``cw[u]`` the cost of the slots before slot u and W of all, ``C(b)`` the
    capacity of the CTAs before CTA b and C of all, CTA b works on the slot with
    ``C cw[u] <= C(b) W < C cw[u + 1]``."""
    s, tid, lane, wave, tt = c["S"], c["tid"], c["lane"], c["wave"], c["T"]
    n = s * TOPK
    assert n + s <= THREADS
    if tid < n:
        t = tid // TOPK
        got = c["mb"].poll(
            [
                (c["route"], t * 2 * TOPK + tid % TOPK, 1),
                (c["route"], t * 2 * TOPK + TOPK + tid % TOPK, 1),
            ]
        )
        # the route's experts are 0 .. EXPERTS - 1 (a padded row's: -1); held to
        # that here, every index made of a pick stays in the table and the weights
        e = fx.min(fx.Int32(got[0][0]), fx.Int32(EXPERTS - 1))
        tab_st(c, e, tt["pick_e"] + tid)
        tab_st(c, got[1][0], tt["pick_w"] + tid)
    if (tid >= n) & (tid < n + s):
        # every row's XN is stored, before the CTA reads its slot's rows of it
        # (``fill_x``): not the threads that wait for the picks, whose wait ends
        # long after this one
        c["mb"].poll([(c["xrdy"], tid - n, 1)])
        c["mb"].acquire(Space.SCRATCH)
    if tid < EXPERTS:
        tab_st(c, 0, tt["mask"] + tid)
    if tid < WAVES:
        tab_st(c, 0, tt["wave"] + tid)
    scale_tables(c)
    gpu.barrier()
    if tid < n:
        e = tab_ld(c, tt["pick_e"] + tid)
        if e >= 0:
            fx.llvm.atomic_or(
                c["tab"] + (tt["mask"] + e),
                fx.Int32(1) << (tid // TOPK),
                syncscope="workgroup",
            )
    gpu.barrier()
    m = fx.Int32(0)
    if tid < EXPERTS:
        m = tab_ld(c, tt["mask"] + tid)
    # the expert's slots, and the slots of the wave's experts below it: a ballot a bit
    need = (popcount(m) + (SLOT_COLS - 1)) // SLOT_COLS
    bits = [ballot(((need >> b) & 1) != 0) for b in range(SLOT_BITS)]
    mine = popcount(bits[0])
    slot = lanes_below(bits[0], lane)
    for b in range_constexpr(1, SLOT_BITS):
        mine = mine + (popcount(bits[b]) << b)
        slot = slot + (lanes_below(bits[b], lane) << b)
    if (wave == 0) & (lane == 0):
        tab_st(c, mine, tt["misc"] + 1)
    gpu.barrier()
    below = (wave == 1).select(tab_ld(c, tt["misc"] + 1), fx.Int32(0))
    slot = below + slot
    if tid < EXPERTS:
        tab_st(c, slot, tt["eslot"] + tid)
        for k in range_constexpr(SLOT_SPLIT):
            if k < need:
                tab_st(c, tid | ((k * SLOT_COLS) << 8), tt["slot"] + slot + k)
    if (wave == 1) & (lane == 0):
        tab_st(c, below + mine, tt["misc"])
    gpu.barrier()
    # thread p < picks: the pick's slot, by its row's place among its expert's rows
    if tid < s * TOPK:
        e = fx.max(tab_ld(c, tt["pick_e"] + tid), fx.Int32(0))
        earlier = tab_ld(c, tt["mask"] + e) & ((fx.Int32(1) << (tid // TOPK)) - 1)
        mine = tab_ld(c, tt["eslot"] + e) + popcount(earlier) // SLOT_COLS
        tab_st(c, mine, tt["pslot"] + tid)
    # thread u < slots: slot u's cost, the cost of the slots before it
    n = uniform(tab_ld(c, tt["misc"]))
    sl = fx.Int32(0)
    if tid < n:
        sl = tab_ld(c, tt["slot"] + tid)
    rows = popcount(tab_ld(c, tt["mask"] + (sl & 0xFF))) - (sl >> 8)
    wide = (tid < n) & (rows > NARROW_COLS)
    wides = ballot(wide)
    if (wave < 2) & (lane == 0):
        tab_st(c, popcount(wides), tt["misc"] + 2 + wave)
    gpu.barrier()
    one, two = SLOT_COST
    w0 = tab_ld(c, tt["misc"] + 2)
    total = one * n + (two - one) * (w0 + tab_ld(c, tt["misc"] + 3))
    before = (wave == 1).select(w0, fx.Int32(0)) + lanes_below(wides, lane)
    cw = one * tid + (two - one) * before
    cw_next = cw + wide.select(fx.Int32(two), fx.Int32(one))
    at = cta_capacity(c, bid) * total
    whole = capacity(c["key"], c["grid"])
    if (tid < n) & (whole * cw <= at) & (at < whole * cw_next):
        tab_st(c, tid, tt["misc"] + 4)
        tab_st(c, cw, tt["misc"] + 5)
        tab_st(c, cw_next, tt["misc"] + 6)
    if tid == 0:
        tab_st(c, total, tt["misc"] + 7)
    gpu.barrier()


def n_slots(c):
    return tab_ld(c, c["T"]["misc"])


def nth_bit(mask, n, bits):
    """The position of the ``n``-th set bit of ``mask`` (from 0, below its count),
    a mask of ``bits`` bits (a power of two)."""
    pos = fx.Int32(0)
    w = bits // 2
    while w >= 1:
        low = popcount((mask >> pos) & ((1 << w) - 1))
        go = n >= low
        n = go.select(n - low, n)
        pos = go.select(pos + w, pos)
        w //= 2
    return pos


def slot_row(c, u, t):
    """Row ``t`` of slot ``u``: (the slot's expert, whether it has a row t, that
    row, its pick ``TOPK row + rank``). Past the slot's rows: its last row."""
    tt = c["T"]
    sl = tab_ld(c, tt["slot"] + u)
    e, first = sl & 0xFF, sl >> 8
    mask = tab_ld(c, tt["mask"] + e)
    cnt = fx.min(fx.Int32(SLOT_COLS), popcount(mask) - first)
    t = fx.Int32(t)
    bits = 16 if c["S"] <= 16 else 32
    tok = nth_bit(mask, first + fx.min(t, cnt - 1), bits)
    k = fx.Int32(0)
    for i in range(1, TOPK):
        hit = tab_ld(c, tt["pick_e"] + tok * TOPK + i) == e
        k = hit.select(fx.Int32(i), k)
    return e, t < cnt, tok, tok * TOPK + k


def cta_capacity(c, b, units=CTA_CAPACITY):
    """``layout.capacity`` of a traced CTA index."""
    full, busy = units
    b = fx.Int32(b)
    if c["key"].shared != "stage":
        return full * b
    ran = fx.min(fx.max(b - SHARED_UP_BASE, fx.Int32(0)), fx.Int32(SHARED_UP_TASKS))
    return full * b - (full - busy) * ran


def first_cta(c, cap):
    """The first CTA with a capacity of at least ``cap`` before it."""
    full, busy = CTA_CAPACITY
    b = (cap + (full - 1)) // full
    if c["key"].shared != "stage":
        return b
    c0 = full * SHARED_UP_BASE
    c1 = c0 + busy * SHARED_UP_TASKS
    mid = SHARED_UP_BASE + (cap - c0 + (busy - 1)) // busy
    end = SHARED_UP_BASE + SHARED_UP_TASKS + (cap - c1 + (full - 1)) // full
    return (cap <= c0).select(b, (cap <= c1).select(mid, end))


def cta_slot(c, bid, per_slot, share):
    """This CTA's slot (``load_table``), the slot's CTAs ``c0 .. c0 + cnt`` and the
    CTA's run ``[lo, hi)`` of the slot's ``per_slot`` tasks: a slot's CTAs share its
    tasks in order, by their capacity in the units ``share``. No slot: no task."""
    tt = c["T"]
    u, cw, cw_next, total = (uniform(tab_ld(c, tt["misc"] + i)) for i in range(4, 8))
    total = fx.max(total, fx.Int32(1))
    whole = capacity(c["key"], c["grid"])
    c0 = first_cta(c, (whole * cw + total - 1) // total)
    c1 = first_cta(c, (whole * cw_next + total - 1) // total)
    base = cta_capacity(c, c0, share)
    span = fx.max(cta_capacity(c, c1, share) - base, fx.Int32(1))
    lo = ((cta_capacity(c, bid, share) - base) * per_slot) // span
    hi = ((cta_capacity(c, bid + 1, share) - base) * per_slot) // span
    hi = (uniform(n_slots(c)) > 0).select(hi, lo)
    return u, c0, c1 - c0, lo, hi


@flyc.jit
def wait_ctas(c, flags, first, count):
    """CTAs ``first .. first + count`` published their pairs of ``flags``: what each
    stored before that happens before what this CTA does next."""
    tid = c["tid"]
    if tid < count:
        c["mb"].poll([(flags, first + tid, 1)])
        c["mb"].acquire(Space.SCRATCH)
    gpu.barrier()


# ---------------------------------------------------------------- a chain
@flyc.jit
def scale_tables(c):
    """Every scale code's byte tables (``mxfp4.tables``) -> the CTA's LDS: 4 words a
    code. (A code's tables are 11 instructions of a wave to build and one LDS read
    to fetch; a chain needs one a step pair.)"""
    tid = c["tid"]
    if tid < 256:
        fx.ptr_store(
            fx.Vector.from_elements(list(tables(tid)), fx.Int32),
            c["tab"] + (c["T"]["scale"] + 4 * tid),
        )


def _tables(c, code):
    """The byte tables of scale code ``code``, from the CTA's LDS."""
    v = fx.Vector(
        fx.ptr_load(
            c["tab"] + (c["T"]["scale"] + 4 * code),
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
    )
    return v[0], v[1], v[2], v[3]


def _weave(a, c, sh):
    """A dword of 8 codes, a byte each: the nibble at ``sh`` (0 the even K, 4 the
    odd) of every byte of ``a`` in the low nibbles and of ``c`` in the high ones."""
    return ((a >> sh) & 0x0F0F0F0F) | (((c >> sh) & 0x0F0F0F0F) << 4)


def _block(c, w, codes, xq, acc):
    """A 128-K block of a chain: ``acc`` plus its 8 MFMAs in K order.

    ``w``: the lane's 4 weight dwords, its row's K ``32 g ..`` (g the lane group):
    dwords 0 and 1 are step 2 g's 16 K, dwords 2 and 3 step 2 g + 1's. Lane group j
    multiplies the nibbles ``j % 2`` of dword ``j / 2`` of a step, so each lane
    weaves, for every lane group of its row, that group's codes of its two steps
    into a dword, and takes its own of the row's other lanes. ``codes``: the row's
    scale codes of the block, one a step pair; ``xq(p)``: the lane's activations of
    step pair p (4 dwords: its 4 K of step 2 p, then of step 2 p + 1)."""
    lane = c["lane"]
    g = lane // 16
    v = [fx.Int32(w[i]) for i in range(4)]
    odd, upper = (g & 1) != 0, (g >> 1) != 0
    a_own, c_own = upper.select(v[1], v[0]), upper.select(v[3], v[2])
    a_oth, c_oth = upper.select(v[0], v[1]), upper.select(v[2], v[3])
    same, flip = 4 * (g & 1), 4 * ((g & 1) ^ 1)
    # got[i]: of step pair g ^ i, from the lane of the row that loaded it
    got = [
        _weave(a_own, c_own, same),
        lane_gather(_weave(a_own, c_own, flip), lane ^ 16),
        lane_gather(_weave(a_oth, c_oth, same), lane ^ 32),
        lane_gather(_weave(a_oth, c_oth, flip), lane ^ 48),
    ]
    # in step pair order: got[g ^ p]
    lo, lo_x = odd.select(got[1], got[0]), odd.select(got[0], got[1])
    hi, hi_x = odd.select(got[3], got[2]), odd.select(got[2], got[3])
    words = [
        upper.select(hi, lo),
        upper.select(hi_x, lo_x),
        upper.select(lo, hi),
        upper.select(lo_x, hi_x),
    ]
    tabs = [_tables(c, (codes >> (8 * p)) & 0xFF) for p in range(4)]
    for p in range(4):
        first, second = dequant(words[p], tabs[p])
        x = xq(p)
        acc = mfma16(first, fx.Vector.from_elements([x[0], x[1]], fx.Int32), acc)
        acc = mfma16(second, fx.Vector.from_elements([x[2], x[3]], fx.Int32), acc)
    return acc


def _weights(r_w, row, k, b, g):
    """The lane's 16 weight bytes of block ``b`` of ``row`` (``k`` K a row): K ``128 b
    + 32 g ..``, nontemporal (a weight is read once a step)."""
    return fx.Vector(
        bo.buffer_load(
            r_w,
            row * (k // 8) + 16 * b + 4 * g,
            vec_width=4,
            dtype=T.i32,
            cache_modifier=CM_NT,
        )
    )


def _scales(r_s, row, k, d):
    """Dwords ``d .. d + 3`` of ``row``'s scale codes: a dword a 128-K block. Cached,
    unlike the weights: a cache line of codes is read by more loads than one (a
    chain's next, or the rows' beside it)."""
    return fx.Vector(
        bo.buffer_load(
            r_s,
            row * (k // 128) + d,
            vec_width=4,
            dtype=T.i32,
        )
    )


# ---------------------------------------------------------------- gate / up
X_PAIRS = HIDDEN // 32  # step pairs of a row of X: 16 bytes a lane group each
# the gate / up weights and their scale codes, 4-byte words
W13_DWORDS = W13_BYTES // 4
S13_DWORDS = S13_BYTES // 4


def x_word(t, p, g, cols):
    """LDS word of the slot's row ``t``'s activations of step pair ``p`` for lane
    group ``g``, of the ``cols`` rows the LDS holds (``fill_x``; ``p`` from the
    first step pair it holds): 4 dwords, its 4 K of step 2 p, then of step 2 p + 1.
    A row is its step pairs and a skew after the one before: the rows' reads of a
    step fall on other LDS banks."""
    return t * (X_LDS_WORDS // cols) + 16 * p + 4 * g


def _group_k(v, odd):
    """The even or the odd 4 K of 8 consecutive K ``v`` (4 dwords of bf16 pairs): a
    lane group's, 2 dwords."""
    sel = 0x07060302 if odd else 0x05040100
    return [perm(v[1], v[0], sel), perm(v[3], v[2], sel)]


@flyc.jit
def fill_x(c, u, cols, first):
    """The first ``cols`` rows of slot u, their XN from step pair ``first`` on -> the
    stage's LDS, as the chains' lane groups read them (``x_word``): the step pairs
    it holds of that many rows, ``X_PAIRS NARROW_COLS / cols`` of each. Of every 32
    K, group g takes its 4 K (``_group_k``) of the 8 K at ``8 (g / 2)`` (step 2 p)
    and of those at ``16 + 8 (g / 2)`` (step 2 p + 1). A thread loads the 8 K of
    both steps once, for the two groups that share them. A row the slot does not
    have is zeros."""
    tid, s = c["tid"], c["S"]
    # the rows are stored: ``load_table`` waited for every row's XN;
    # past the buffer: zeros, and no memory traffic
    r_x = rsrc(c["xn"].value, s * HIDDEN * 2)
    # of a row: a step pair's 8 K of each step, low or high
    halves = 2 * X_PAIRS * NARROW_COLS // cols
    assert cols * halves % THREADS == 0
    for i in range_constexpr(cols * halves // THREADS):
        unit = tid + THREADS * i
        t, r = unit // halves, unit % halves
        p, h = r // 2, r % 2
        _, live, tok, _ = slot_row(c, u, t)
        at = live.select(
            tok * X_WORDS + 16 * (first + p) + 4 * h, fx.Int32(s * X_WORDS)
        )
        both = [
            fx.Vector(
                bo.buffer_load(
                    r_x, at + 8 * k, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
            for k in range(2)
        ]
        for odd in range_constexpr(2):
            pool_st(
                c,
                fx.Vector.from_elements(
                    _group_k(both[0], odd) + _group_k(both[1], odd), fx.Int32
                ),
                x_word(t, p, 2 * h + odd, cols),
            )
    gpu.barrier()


UP_TURNS = UP_BLOCKS // 4  # 4 blocks a turn: a load of the row's scale codes


def _turn_loads(r_w, r_s, row, turn, g):
    """A turn's loads of a gate / up chain: the row's scale codes of its 4 blocks,
    then the lane's weights of each. Past the last turn: past the buffers (zeros,
    no memory traffic). The weights are nontemporal, each read once; the scale
    codes are not: a row's codes of four turns are one cache line, which a
    nontemporal load would fetch again every turn."""
    on = turn < UP_TURNS
    codes = fx.Vector(
        bo.buffer_load(
            r_s,
            on.select(row * (HIDDEN // 128) + 4 * turn, fx.Int32(S13_DWORDS)),
            vec_width=4,
            dtype=T.i32,
        )
    )
    at = on.select(row * (HIDDEN // 8) + 64 * turn + 4 * g, fx.Int32(W13_DWORDS))
    return [codes] + [
        fx.Vector(
            bo.buffer_load(
                r_w, at + 16 * b, vec_width=4, dtype=T.i32, cache_modifier=CM_NT
            )
        )
        for b in range(4)
    ]


def _up_start(c, r_w, r_s, row):
    """The state of the chain of the tile of weight rows ``row`` (the lane's: its
    tile's first row + lane % 16) before its first turn: the lane's 4 sums, the
    turn's scale codes and the lane's weights of its 4 blocks."""
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    return (acc, *_turn_loads(r_w, r_s, row, fx.Int32(0), c["lane"] // 16))


@flyc.jit
def up_turns(c, r_w, r_s, row, state, first, turns, cols):
    """``turns`` turns of the chain from turn ``first``, over the slot's rows of X in
    the LDS, which holds ``cols`` rows from that turn's K on: the chain's ``state``
    before them (``_up_start``) -> after them. A turn's weights and scale codes are
    loaded a turn ahead."""
    lane = c["lane"]
    m, g = lane % 16, lane // 16
    acc, codes, w0, w1, w2, w3 = state
    for turn in range(first, first + turns):
        ncodes, n0, n1, n2, n3 = _turn_loads(r_w, r_s, row, turn + 1, g)
        # keeps a load where it is issued: LLVM's scheduler otherwise sinks it to
        # its use
        rocdl.sched_barrier(0)
        ws = [w0, w1, w2, w3]
        for b in range_constexpr(4):
            base = 4 * (4 * (turn - first) + b)
            xs = [pool_ld(c, x_word(m % cols, base + p, g, cols)) for p in range(4)]
            acc = _block(c, ws[b], codes[b], lambda p, xs=xs: xs[p], acc)
        codes = ncodes
        w0 = n0
        w1 = n1
        w2 = n2
        w3 = n3
    return acc, codes, w0, w1, w2, w3


def up_chain(c, r_w, r_s, row):
    """The chain of a slot of up to ``NARROW_COLS`` rows, every K of whose X is in
    the LDS: the lane's 4 sums."""
    state = _up_start(c, r_w, r_s, row)
    return up_turns(c, r_w, r_s, row, state, 0, UP_TURNS, NARROW_COLS)[0]


@flyc.jit
def up_chain_wide(c, u, r_w, r_s, row, on):
    """A round's chains of a slot of more than ``NARROW_COLS`` rows, every thread of
    the CTA: the lane's 4 sums. The LDS holds half the K of the slot's rows: the
    CTA loads the first half, its waves run their chains' turns over it, it loads
    the second half, and they run the rest on the same sums. ``on``: the wave has
    a chain this round."""
    half = UP_TURNS // 2
    fill_x(c, u, SLOT_COLS, 0)
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    codes = fx.Vector.filled(4, 0, fx.Int32)
    w0 = fx.Vector.filled(4, 0, fx.Int32)
    w1 = fx.Vector.filled(4, 0, fx.Int32)
    w2 = fx.Vector.filled(4, 0, fx.Int32)
    w3 = fx.Vector.filled(4, 0, fx.Int32)
    if on:
        st = up_turns(c, r_w, r_s, row, _up_start(c, r_w, r_s, row), 0, half, SLOT_COLS)
        acc = st[0]
        codes = st[1]
        w0 = st[2]
        w1 = st[3]
        w2 = st[4]
        w3 = st[5]
    # every wave is past the first half of X
    gpu.barrier()
    fill_x(c, u, SLOT_COLS, X_PAIRS // 2)
    if on:
        st = up_turns(
            c, r_w, r_s, row, (acc, codes, w0, w1, w2, w3), half, half, SLOT_COLS
        )
        acc = st[0]
    return acc


def _swiglu(sig_table, g, u, on):
    """``_clamped_swiglu_oai`` on a (gate, up) pair of f32 sums: bf16 after each
    tensor op, the sigmoid from the table at ``sig_table`` (read where ``on``)."""
    g = fx.min(bf16_round(g), fx.Float32(LIMIT))
    u = fx.max(fx.min(bf16_round(u), fx.Float32(LIMIT)), fx.Float32(-LIMIT))
    ag = bf16_round(g * fx.Float32(ALPHA))
    at = (ag.bitcast(fx.Int32) >> 16) & (SIGMOID_ENTRIES - 1)
    sig = fx.Int32(
        bo.buffer_load(
            rsrc(sig_table, 4 * SIGMOID_ENTRIES),
            on.select(at, fx.Int32(SIGMOID_ENTRIES)),
            vec_width=1,
            dtype=T.i32,
        )
    )
    return bf16_round(
        bf16_round(g * sig.bitcast(fx.Float32)) * bf16_round(u + fx.Float32(1.0))
    )


def ex_word(i, lane):
    """LDS word of a lane's 4 sums of the round's up chain i (past the slot's rows of
    X): what its wave hands the wave of the tile's gate chain."""
    return X_LDS_WORDS + (i * 64 + lane) * 4


@flyc.jit
def run_up(c, bid):
    """This CTA's up tasks, then its pair of UPF.

    Task j of a slot is intermediate K ``16 j ..``: a gate tile's chain, the up
    tile's, SwiGLU -> MID. A wave runs one chain at a time (``up_chain``, or
    ``up_chain_wide`` of a slot whose rows of X the LDS holds by halves): the
    CTA's chains (a task's gate chain, then its up chain) go round the waves, so
    the two chains of a task run on neighbouring waves (two SIMDs) at once. After
    a round the up chain's wave leaves its sums in the LDS for the gate chain's,
    which stores MID of the lane's pick. MID keeps every 32 K as a down chain's
    lane groups read them (``mid_regs``): a lane's even K of the tile go to group
    ``2 (g / 2)`` and its odd K to the group after it, a dword each."""
    tid, lane, s, a = c["tid"], c["lane"], c["S"], c["args"]
    wave = uniform(tid // 64)
    u, _, _, lo, hi = cta_slot(c, bid, UP_TASKS, UP_SHARE)
    stamp(c, "up_fill")
    stamp(c, "up_tasks")
    if hi > lo:
        tt = c["T"]
        sl = uniform(tab_ld(c, tt["slot"] + u))
        cnt = uniform(popcount(tab_ld(c, tt["mask"] + (sl & 0xFF)))) - (sl >> 8)
        wide, narrow = cnt > NARROW_COLS, cnt <= NARROW_COLS
        if narrow:
            fill_x(c, u, NARROW_COLS, 0)
        e, live, _, pair = slot_row(c, u, lane % 16)
        stamp(c, "up_fill")
        r_w, r_s = rsrc(a["w13"], W13_BYTES), rsrc(a["s13"], S13_BYTES)
        # a lane without a row stores past the buffer: dropped, no memory traffic
        r_m = rsrc(c["mid"].value, TOPK * s * INTER * 2)
        g = lane // 16
        chains = 2 * (hi - lo)
        for rnd in range((chains + (WAVES - 1)) // WAVES):
            ch = WAVES * rnd + wave
            j = lo + ch // 2
            on = ch < chains
            # _process_weights_triton_w4a16 leaves an expert's gate rows first, then
            # its up rows
            row = e * (2 * INTER) + INTER * (wave & 1) + TILE * j + lane % 16
            acc = fx.Vector.filled(4, 0.0, fx.Float32)
            if wide:
                acc = up_chain_wide(c, u, r_w, r_s, row, on)
            if narrow & on:
                acc = up_chain(c, r_w, r_s, row)
            if on & ((wave & 1) != 0):
                fx.ptr_store(acc, c["pool"] + ex_word(wave // 2, lane))
            gpu.barrier()
            if on & ((wave & 1) == 0):
                up = fx.Vector(
                    fx.ptr_load(
                        c["pool"] + ex_word(wave // 2, lane),
                        result_type=fx.Vector.make_type(4, fx.Float32),
                    )
                )
                ys = [_swiglu(a["sig"], acc[i], up[i], live) for i in range(4)]
                at = live.select(
                    pair * MID_WORDS
                    + 16 * (j // 2)
                    + 8 * (g >> 1)
                    + 2 * (j % 2)
                    + (g & 1),
                    fx.Int32(TOPK * s * MID_WORDS),
                )
                for i in range_constexpr(2):
                    bo.buffer_store(
                        bf16_pair(ys[i], ys[i + 2]).bitcast(fx.Int32),
                        r_m,
                        at + 4 * i,
                        cache_modifier=CM_DEV,
                    )
            # the next round's sums come after this round's are read
            gpu.barrier()
        stamp(c, "up_tasks")
    flag_after_stores(c, c["upf"], bid, tid == 0)


# ---------------------------------------------------------------- down
MID_PAIRS = INTER // 32  # step pairs of a down chain


def mid_regs(c, live, pair):
    """The lane's part of its pick's MID: of step pair p, its 4 K of step 2 p and of
    step 2 p + 1 (4 dwords); zeros for a row the slot does not have (past the
    buffer: no memory traffic)."""
    lane, s = c["lane"], c["S"]
    r_m = rsrc(c["mid"].value, TOPK * s * INTER * 2)
    at = live.select(
        pair * MID_WORDS + 4 * (lane // 16), fx.Int32(TOPK * s * MID_WORDS)
    )
    return [
        fx.Vector(
            bo.buffer_load(
                r_m, at + 16 * p, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV
            )
        )
        for p in range(MID_PAIRS)
    ]


def down_chain(c, r_w, r_s, row, xm):
    """The chain of the tile of output rows ``row`` (the lane's) over the slot's rows
    of MID ``xm``: the lane's 4 sums."""
    lane = c["lane"]
    g = lane // 16
    # 6 dwords of scale codes a row: 0 .. 3, and 2 .. 5 (never past the row)
    codes = [_scales(r_s, row, INTER, 0), _scales(r_s, row, INTER, DOWN_BLOCKS - 4)]
    ws = [_weights(r_w, row, INTER, b, g) for b in range(DOWN_BLOCKS)]
    rocdl.sched_barrier(0)
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for b in range(DOWN_BLOCKS):
        code = codes[0][b] if b < 4 else codes[1][b - (DOWN_BLOCKS - 4)]
        acc = _block(c, ws[b], code, lambda p, b=b: xm[4 * b + p], acc)
    return acc


@flyc.jit
def down_task(c, slot, xm, u, j, it):
    """Task j of slot u: output rows ``DOWN_ROWS j ..`` of the expert, a tile at a
    time, times the slot's rows of MID and each row's route weight -> ``Y[pick]``
    (f32), then DNF. ``slot``: (the expert, whether the slot has the lane's row, its
    pick, its route weight); ``it``: the wave's tasks before this one."""
    lane, a = c["lane"], c["args"]
    e, live, pair, gamma = slot
    r_w, r_s = rsrc(a["w2"], W2_BYTES), rsrc(a["s2"], S2_BYTES)
    for t in range_constexpr(DOWN_ROWS // TILE):
        col = DOWN_ROWS * j + TILE * t
        acc = down_chain(c, r_w, r_s, e * HIDDEN + col + lane % 16, xm)
        if live:
            at = pair * HIDDEN + col + 4 * (lane // 16)
            ys = [(acc[i] * gamma).bitcast(fx.Int32) for i in range(4)]
            store_dev(c["y"].value, at, ys[:2])
            store_dev(c["y"].value, at + 2, ys[2:])
    # the wave's stores complete and its lanes in step, then the task's flag
    rocdl.s_waitcnt(vmcnt=0)
    wave_sync(c["tab"] + (c["T"]["wave"] + c["wave"]), 64 * (it + 1))
    if lane == 0:
        c["mb"].publish(c["dnf"], u * DOWN_TASKS + j, fx.Int32(1))


@flyc.jit
def run_down(c, bid):
    """This CTA's down tasks, once the slot's CTAs are done with its up tasks."""
    lane = c["lane"]
    wave = uniform(c["tid"] // 64)
    u, c0, cnt, lo, hi = cta_slot(c, bid, DOWN_TASKS, EVEN_SHARE)
    stamp(c, "down_wait")
    stamp(c, "down_fill")
    if hi > lo:
        wait_ctas(c, c["upf"], c0, cnt)
        stamp(c, "down_wait")
        e, live, _, pair = slot_row(c, u, lane % 16)
        live = live & (lane % 16 < SLOT_COLS)
        gamma = tab_ld(c, c["T"]["pick_w"] + pair).bitcast(fx.Float32)
        xm = mid_regs(c, live, pair)
        stamp(c, "down_fill")
        first = lo + wave
        for task in range(first, hi, WAVES):
            slot = (e, live, pair, gamma)
            down_task(c, slot, xm, u, task, (task - first) // WAVES)
