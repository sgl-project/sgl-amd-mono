# SPDX-License-Identifier: Apache-2.0
"""FULL scoring's own build and dispatch for ratio-1/ratio-2 index sources.

A FULL layer has no REINDEX branch, so its kernel is built with the REINDEX path folded
out.  A piece starts at its request's first row whenever a request fits in one piece
(``per_req <= WALK_ROWS``): its page table row is then ``lead`` and the owner-table load
is gone (``trow_lead``).  A one-request step (``rows <= WALK_ROWS``, ``per_req >= rows``)
splits its visible chunks over all BLOCKS CTAs from the staged bounds, with no walk-plan
load.  The logits layout is unchanged: ``ilog`` [S, lstride] f32 row-major.
"""

import inspect

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common.ops import (
    rsrc,
    sfresh64,
    uniform,
    uniform64,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES

from . import index_plan as ip
from . import score_fp4 as sf

STRIDE = WAVES // 2  # SIMD pairs a wave strides over the chunk range
STRIDE_SHIFT = STRIDE.bit_length() - 1 if STRIDE & (STRIDE - 1) == 0 else None


def _arity(fn):
    """Parameter count of a plain helper or a FlyDSL jit wrapper (its ``.func``)."""
    f = getattr(fn, "func", fn)
    try:
        return len(inspect.signature(f).parameters)
    except (TypeError, ValueError):
        return 0


#: the pages lane's coalesced walk (raw page entry, no 8-row virtual page); selected when
#: its helpers are present so the two lanes stack by file replacement
_PAGES_API = hasattr(sf, "_page_entry")
#: pages w6's row-base-hoisted FULL page entry (only the upper clamp)
_PAGE_ENTRY_ROW = hasattr(sf, "_page_entry_row")
_SCALAR_LOAD = hasattr(sf, "_sload_i32")
#: A one-request FULL build (``bound_max <= 2048 * CHUNK``) splits its chunks over
#: BLOCKS CTAs and STRIDE SIMD pairs, so with BLOCKS >= 256 and WAVES >= 8 every
#: wave has at most two steps: the walk loop's lookahead and carry are unnecessary.
_ONE_REQ_SHORT = BLOCKS >= 256 and WAVES >= 8 and _PAGES_API
#: fp4-logits' builds thread a compile-time ``full`` through ``_first_keys``/``_walk``;
#: the stock and pages APIs keep the shorter forms.  Derived from the helpers' arities so
#: either lane's score_fp4.py stacks under this file without an edit.
_FIRST_FULL = _arity(sf._first_keys) >= 4
_WALK_FULL = _arity(sf._walk) >= 8
#: pages w4's ``_stage_rows(bounds=)``: the caller's already-loaded bounds skip the
#: staging's own global bound load, and ``first_keys`` is called once in common code
#: (between the row loads and their LDS stores) instead of inside the staging branch.
_STAGE_BOUNDS = _arity(sf._stage_rows) >= 5


def _sload_i32(addr):
    """One wave-uniform i32 at device byte address ``addr`` (scalar cache load).

    The address goes through readfirstlane: a scalar load inside a wave-uniform branch
    otherwise lowers as divergent.  Its wait is a scalar one, so it never drains the
    vector key loads in flight."""
    ptr = llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<4>"), as_ir_value(uniform64(fx.Int64(addr)))
    ).result
    return fx.Int32(llvm.LoadOp(T.i32, ptr, alignment=4).result)


def _bound(a, idx):
    """Bound word ``idx`` of ``ibound``, a uniform scalar load."""
    if _SCALAR_LOAD:
        return sf._sload_i32(a["ibound"] + fx.Int64(idx) * 4)
    return _sload_i32(a["ibound"] + fx.Int64(idx) * 4)


def _prefetch_u32(addr):
    """One 4 B global load whose value nobody reads.

    Emitted as a side-effecting inline asm so LLVM neither deletes it nor inserts a wait
    for it: it is issued ahead of a dependent load purely to bring its line into L2."""
    llvm.inline_asm(
        T.i32,
        [as_ir_value(fx.Int64(addr))],
        "global_load_dword $0, $1, off",
        "=v,v",
        has_side_effects=True,
    )


@flyc.jit
def stage_full4(c, lead, span, ch0, ch1, rows, one_req=False):
    """Chunks [ch0, ch1) of the piece of ``span`` rows from ``lead``, a wave holding
    ``rows``; the FULL walk's step count comes from the chunk range alone (the plan
    splits a piece's need = max of its rows' bounds exactly), so no bound is read.

    ``one_req``: a one-request FULL build (``single``), whose bounds cap the split at two
    steps a wave; the first step's keys go out before the rows' LDS staging and barrier
    (which is LDS-only) to overlap the staging waves, and the steps run directly with no
    walk loop or extra lookahead pages."""
    wave = uniform(c["wave"])
    s_lo = ch0 * (ip.CHUNK // ip.STEP)

    # SIMD pair w, w + WAVES / 2 splits its steps, the older taking more as issue goes to it first
    pair, older = wave % STRIDE, wave < STRIDE
    short = const_expr(one_req and _ONE_REQ_SHORT)
    if const_expr(short):
        n_pair = fx.max(ch1 * (ip.CHUNK // ip.STEP) - s_lo - pair, 0)
        if const_expr(STRIDE_SHIFT is not None):
            n_pair = (n_pair + STRIDE - 1) >> STRIDE_SHIFT
        else:
            n_pair = (n_pair + STRIDE - 1) // STRIDE
        split = n_pair * sf.OLDER_SHARE // 100
        first = older.select(fx.Int32(0), split)
        count = older.select(fx.min(split, n_pair), fx.max(n_pair - split, 0))

        def step_of(k):
            return s_lo + pair + (first + k) * STRIDE
    else:
        # plan build: each SIMD pair takes a contiguous quarter of the piece's steps, so
        # a wave's page-table words are one scalar-cache line and its six 256 B logit
        # stores are sequential instead of 1 KB apart; same counts and SIMD-pair sums
        steps = fx.max(ch1 * (ip.CHUNK // ip.STEP) - s_lo, 0)
        if const_expr(STRIDE_SHIFT is not None):
            base = (pair * steps) >> STRIDE_SHIFT
            n_pair = (((pair + 1) * steps) >> STRIDE_SHIFT) - base
        else:
            base = pair * steps // STRIDE
            n_pair = (pair + 1) * steps // STRIDE - base
        split = n_pair * sf.OLDER_SHARE // 100
        first = older.select(fx.Int32(0), split)
        count = older.select(fx.min(split, n_pair), fx.max(n_pair - split, 0))

        def step_of(k):
            return s_lo + base + first + k

    # the table row: a FULL piece's request's first row (``lead`` when the piece starts
    # at its request's first row, i.e. per_req <= WALK_ROWS: no owner-table load)
    if const_expr(c.get("trow_lead", False)):
        trow = lead
    else:
        # a piece starts inside its request: the owner is the request's first row
        pr = fx.max(c["args"]["per_req"], 1)
        trow = lead // pr * pr

    if const_expr(short):
        zero4 = fx.Vector.filled(4, 0, fx.Int32)
        # at most two steps a wave: the waves that do not run the LDS staging
        # (tid >= ROW_WAVES * 64) issue the first step's page and key loads before the
        # barrier, overlapping their global latency with the staging waves; a staging
        # wave loads its keys after the barrier instead (its staging vmcnt waits would
        # otherwise wait on them before its LDS stores).  A second step (rare: only
        # when a CTA holds more than 8 steps) loads its own page and keys.
        k0_0 = k0_1 = k0_2 = k0_3 = zero4
        ks0 = fx.Int32(0)
        if count > 0:
            if c["tid"] >= sf.ROW_WAVES * 64:
                entry0 = sf._page_entry(c, trow, step_of(fx.Int32(0)), True)
                kv0, kvs0 = sf._keys(c, entry0, True)
                k0_0, k0_1, k0_2, k0_3 = kv0
                ks0 = kvs0
        sf._stage_rows(c, lead, span)
        sf._lds_barrier()
        if count > 0:
            ka = c["args"]
            if c["tid"] < sf.ROW_WAVES * 64:
                entry0 = sf._page_entry(c, trow, step_of(fx.Int32(0)), True)
                kv0, kvs0 = sf._keys(c, entry0, True)
                k0_0, k0_1, k0_2, k0_3 = kv0
                ks0 = kvs0
            rws = sf._rows(c, rows)
            ilog = rsrc(ka["ilog"], 1 << 30)
            row_off = [
                fx.Int64(lead + r) * fx.Int64(ka["lstride"]) for r in range(rows)
            ]
            sf._step(
                c,
                rws,
                ilog,
                row_off,
                [k0_0, k0_1, k0_2, k0_3],
                ks0,
                step_of(fx.Int32(0)),
                lambda: None,
            )
            if count > 1:
                entry1 = sf._page_entry(c, trow, step_of(fx.Int32(1)), True)
                kv1, kvs1 = sf._keys(c, entry1, True)
                sf._step(
                    c,
                    rws,
                    ilog,
                    row_off,
                    kv1,
                    kvs1,
                    step_of(fx.Int32(1)),
                    lambda: None,
                )
    else:
        if const_expr(_PAGES_API):
            if const_expr(_PAGE_ENTRY_ROW):
                itab_row = (
                    c["args"]["itab"] + fx.Int64(trow * c["args"]["itab_stride"]) * 4
                )
                entries = [
                    sf._page_entry_row(c, itab_row, step_of(fx.Int32(k)))
                    for k in range(2 * sf.DEPTH)
                ]
            else:
                entries = [
                    sf._page_entry(c, trow, step_of(fx.Int32(k)), True)
                    for k in range(2 * sf.DEPTH)
                ]
        else:
            entries = [
                sf._page(c, trow, step_of(fx.Int32(k))) for k in range(2 * sf.DEPTH)
            ]
        if const_expr(_STAGE_BOUNDS):
            # the first DEPTH steps' keys go out between the staging loads and their LDS
            # stores (the hook `_stage_rows` calls in common code): a store waits only on
            # its own (older) row read, so the key latency overlaps the stores and the
            # barrier; sfresh64 keeps the page-entry address math (and its lgkmcnt wait)
            # at the key issue, not hoisted above the staging
            def walk_keys0():
                fresh = [sfresh64(fx.Int64(e)) for e in entries[: sf.DEPTH]] + list(
                    entries[sf.DEPTH :]
                )
                if const_expr(_FIRST_FULL):
                    return sf._first_keys(c, fresh, True, True)
                return sf._first_keys(c, fresh, True)

            init = sf._stage_rows(c, lead, span, walk_keys0)
        else:
            sf._stage_rows(c, lead, span)
        sf._lds_barrier()
        if count > 0:
            if const_expr(not _STAGE_BOUNDS):
                if const_expr(_FIRST_FULL):
                    init = sf._first_keys(c, entries, True, True)
                else:
                    init = sf._first_keys(c, entries, True)
            if const_expr(_WALK_FULL):
                sf._walk(c, lead, trow, count, step_of, init, rows, True)
            else:
                sf._walk(c, lead, trow, count, step_of, init, rows)


@flyc.jit
def _warm_tables(c, s, bid):
    """Pull the plan-dependent inputs into L2 alongside the plan load.

    The plan path's page-entry loads and row staging both depend on the plan (``lead`` /
    ``trow``), so without this they are a second serial cold HBM round trip
    (plan -> entries+rows -> keys).  Issued right after the plan load and before its
    wait: the request rows of the page table (4 CTAs a row, first 2048 words, bounded by
    ``itab_len`` and ``s``), the ``[s]`` bounds, and the exact checked extents of the
    query / scale / weight tensors.  All of it (and the ``rocdl.s_waitcnt(vmcnt=0)``
    that drains the inline-asm loads' untracked output VGPR) is inside one CTA-uniform
    ``bid`` gate, so a CTA past every extent runs none of it and needs no drain; the
    plan load is scalar and was issued first, so the waits overlap."""
    a, tid = c["args"], c["tid"]
    # the page table is read at every request's first row (0, per_req, 2 per_req, ...)
    # and only WALK_ROWS rows per CTA are staged; 4 CTAs per request row cover its first
    # 2048 words (all of h7's 2050-word row bar the 2-word tail used only at max ctx).
    # A trow_lead build has per_req <= WALK_ROWS and the target T is WALK_ROWS, so the
    # request rows are 0, WALK_ROWS, ...: use that compile-time stride so per_req stays
    # unread (zeroed in k2i) and the arg loads remain one 3 x8 round.
    if const_expr(c.get("trow_lead", False)):
        pr = fx.Int32(ip.WALK_ROWS)
    else:
        pr = fx.max(a["per_req"], 1)
    # Only the CTAs that own a warm extent issue any prefetch: the query rows take `s`
    # CTAs and the page-table rows 4 ceil(s / pr); the bounds (1), scales (ceil(s / 8))
    # and weights (ceil(s / 32)) extents are all inside them.  The drain stays in the
    # same CTA-uniform block as the loads it waits for: a CTA that issues no prefetch
    # has no untracked VGPR in flight and must not pay a vmcnt(0) (which would also
    # wait on whatever K2's stages left in flight).  The plan load (scalar) is issued
    # before this block, so the waits still overlap.
    if (fx.Int32(bid) < fx.Int32(s)) | ((fx.Int32(bid) >> 2) * pr < fx.Int32(s)):
        row = (fx.Int32(bid) >> 2) * pr
        col = ((fx.Int32(bid) & 3) << 9) + tid
        if (row < fx.Int32(s)) & (col < a["itab_len"]):
            _prefetch_u32(a["itab"] + fx.Int64(row * a["itab_stride"] + col) * 4)
        w = bid * fx.Int32(THREADS) + tid
        if w < fx.Int32(s):
            _prefetch_u32(a["ibound"] + fx.Int64(w) * 4)
        # the piece rows' query/scale/weight tensors (iq [s,32,64 B], iqs [s,4,16,4],
        # iw [s,32] bf16): one coalesced 4 B load a thread over each exact checked
        # extent, issued with the plan load so the staging row loads (a second serial
        # RT) hit L2
        qw = fx.Int32(s) * fx.Int32(ip.HEADS * ip.DIM // 8)
        sw = fx.Int32(s) * fx.Int32(4 * 16)  # iqs bytes/row = 256 -> 64 words
        ww = fx.Int32(s) * fx.Int32(ip.HEADS // 2)  # iw bytes/row = 64 -> 16 words
        if w < qw:
            _prefetch_u32(a["iq"] + fx.Int64(w) * 4)
        if w < sw:
            _prefetch_u32(a["iqs"] + fx.Int64(w) * 4)
        if w < ww:
            _prefetch_u32(a["iw"] + fx.Int64(w) * 4)
        # The prefetches are inline-asm loads, so LLVM's waitcnt pass does not track
        # their destination VGPR and could reuse it while a load is still in flight
        # (WAW).  Drain them here, still inside the block that issued them: the plan
        # load (scalar) was issued before them, so this waits max(plan RT, warm RT)
        # instead of adding the two round trips.
        rocdl.s_waitcnt(vmcnt=0)


@flyc.jit
def run_full4(c, s, bid):
    """A ratio-1/ratio-2 FULL layer's task: this CTA's row of the walk plan
    (lead, span, ch0, ch1)."""
    sf._read_all(c["args"].values())
    task = sf._sload4(c["args"]["iplan"] + fx.Int64(bid) * 16)
    if const_expr(_STAGE_BOUNDS):
        _warm_tables(c, s, bid)
    if task[1] > 0:
        stage_full4(c, task[0], task[1], task[2], task[3], ip.WALK_ROWS)


#: The fused K2 tail's one-request step-claim queue.  The fused K2 host runs this FULL
#: phase after ``run_ffn`` in every CTA, so a static step->CTA map makes every CTA pay the
#: whole K2i phase after its own FFN; the K2 CTAs retire over a ~7.6/8.6 us spread (h5/h6),
#: so the last CTA's phase is exposed.  A self-resetting counter in the spare words past
#: the logits (``ilog`` is ``MAX_ROWS * bound_max`` floats plus 64 spare, and a build
#: writes rows ``r * lstride`` for ``r < MAX_ROWS`` with ``key < lstride``, so word
#: ``MAX_ROWS * lstride`` is never written: it is clear of every build, including the
#: 48-row walk that shares this runner) hands one ticket to each CTA in arrival order:
#: the earliest 129 (h5, 8-step ticket: one step a wave) / 65 (h6, 16-step ticket: two
#: steps a wave) arrivals do all the scoring; the rest find the queue empty and skip the
#: rows' staging, page entries, keys and steps.  The ticket size comes from ``itab_len``
#: (already an SGPR, no cold load): a table of at most ``WAVES * BLOCKS`` = 2048 pages
#: needs at most 2048 64-key steps (a one-step-a-wave ticket), and a wider one up to the
#: single build's 4096-step limit (``2 * WAVES``).  Every CTA takes exactly one atomic,
#: so the CTA drawing the last ticket (``add * (BLOCKS - 1)``) resets the counter for the
#: next replay (every graph replay starts at zero, no host reset).
_Q_AT_ROW = 48  # MAX_ROWS: the counter sits past every logits row, at 48 * lstride
_Q_AT = sf.ROWS_LDS_WORDS  # the RowsLds struct's spare 16 B-aligned tail word
_Q_NARROW, _Q_WIDE = WAVES, 2 * WAVES  # steps a claim: 1 or 2 64-key steps a wave
assert _Q_AT + 1 <= -(-sf.ROWS_LDS_WORDS // 4) * 4, "RowsLds has no spare ticket word"


@flyc.jit
def _single_queue4(c, s, wave):
    """One-request FULL scoring on the fused K2's tail: one arrival-order ticket a CTA.

    The ticket width is a launch-uniform scalar (``itab_len``, already an SGPR): a narrow
    table (``<= WAVES * BLOCKS`` pages, h5's 1025) hands out 8 steps, one a wave, so the
    wave's single step is gated only by its own ``s0 < n_valid`` and its five key loads
    go out straight-line with no second step's dead page-0 loads; a wider table (h6's
    2050) hands out 16 steps, two adjacent page-table words a wave, both key buffers
    straight-line (page 0 when dead) so the staging stores' waitcnt stays sized for the
    row loads alone."""
    a, tid, lds = c["args"], c["tid"], c["rows_lds"]
    # the rows' bounds and the ticket claim go out together (both are cold round trips)
    bs = [_bound(a, r) for r in range_constexpr(s)]
    wide = a["itab_len"] > fx.Int32(WAVES * BLOCKS)
    add = wide.select(fx.Int32(_Q_WIDE), fx.Int32(_Q_NARROW))
    qptr = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
        a["ilog"] + fx.Int64(_Q_AT_ROW) * fx.Int64(a["lstride"]) * 4,
    )
    if tid == 0:
        t = fx.llvm.atomic_add(qptr, add, syncscope="agent")
        fx.ptr_store(fx.max(t, fx.Int32(0)), lds + _Q_AT)
        # the CTA whose claim fills the counter resets it for the next replay
        if t == add * fx.Int32(BLOCKS - 1):
            fx.ptr_store(fx.Int32(0), qptr)
    sf._lds_barrier()
    # a wild counter word must never index the page table
    t0 = fx.max(fx.ptr_load(lds + _Q_AT), fx.Int32(0))
    max_bound = bs[0]
    for r in range_constexpr(1, s):
        max_bound = fx.max(max_bound, bs[r])
    n_valid = ip.sel(ip.scored(max_bound), (max_bound + 63) >> 6, fx.Int32(0))
    undef4 = fx.Vector(llvm.mlir_undef(fx.Vector.make_type(4, fx.Int32)))
    # a CTA is live while its ticket's first step is below n_valid (CTA-uniform), so a
    # dead CTA skips the rows' staging, the page entries, the keys and the steps
    if t0 < n_valid:
        ilog = rsrc(a["ilog"], 1 << 30)
        row_off = [fx.Int64(r) * fx.Int64(a["lstride"]) for r in range(ip.WALK_ROWS)]
        if wide:
            # 16-step ticket: wave w takes t0 + 2 w and its successor (two adjacent
            # page-table words, one line)
            s0 = t0 + fx.Int32(2) * wave
            s1 = s0 + fx.Int32(1)
            if const_expr(_PAGE_ENTRY_ROW):
                entry0 = sf._page_entry_row(c, a["itab"], s0)
                entry1 = sf._page_entry_row(c, a["itab"], s1)
            else:
                entry0 = sf._page_entry(c, fx.Int32(0), s0, True)
                entry1 = sf._page_entry(c, fx.Int32(0), s1, True)

            def keys_w():
                l0 = s0 < n_valid
                l1 = (s1 < n_valid) & (s1 < a["itab_len"])
                e0 = l0.select(entry0, fx.Int32(0))
                e1 = l1.select(entry1, fx.Int32(0))
                kv0, kvs0 = sf._keys(c, sfresh64(fx.Int64(e0)), True)
                kv1, kvs1 = sf._keys(c, sfresh64(fx.Int64(e1)), True)
                return list(kv0) + [kvs0] + list(kv1) + [kvs1] + [n_valid, fx.Int32(0)]

            init = sf._stage_rows(c, fx.Int32(0), fx.Int32(s), keys_w, tuple(bs))
            k0, q0, k1, q1 = init[0:4], init[4], init[5:9], init[9]
            live0 = s0 < n_valid
            live1 = (s1 < n_valid) & (s1 < a["itab_len"])
            sf._lds_barrier()
            if live0 | live1:
                rws = sf._rows(c, ip.WALK_ROWS)
                if live0:
                    sf._step(c, rws, ilog, row_off, k0, q0, s0, lambda: None)
                if live1:
                    sf._step(c, rws, ilog, row_off, k1, q1, s1, lambda: None)
        else:
            # 8-step ticket: wave w takes t0 + w (one step a wave)
            s0 = t0 + wave
            if const_expr(_PAGE_ENTRY_ROW):
                entry0 = sf._page_entry_row(c, a["itab"], s0)
            else:
                entry0 = sf._page_entry(c, fx.Int32(0), s0, True)

            def keys_n():
                l0 = s0 < n_valid
                e0 = l0.select(entry0, fx.Int32(0))
                kv0, kvs0 = sf._keys(c, sfresh64(fx.Int64(e0)), True)
                return (
                    list(kv0)
                    + [kvs0]
                    + [undef4] * 4
                    + [fx.Int32(0)]
                    + [n_valid, fx.Int32(0)]
                )

            init = sf._stage_rows(c, fx.Int32(0), fx.Int32(s), keys_n, tuple(bs))
            k0, q0 = init[0:4], init[4]
            sf._lds_barrier()
            if s0 < n_valid:
                rws = sf._rows(c, ip.WALK_ROWS)
                sf._step(c, rws, ilog, row_off, k0, q0, s0, lambda: None)


@flyc.jit
def stage_single4(c, s, bid):
    """A one-request FULL layer's scoring.  The fused K2 build (``k2i.score_stage``,
    whose lean args carry no ``itab_stride``) hands the steps out in arrival order from
    ``_single_queue4``; the standalone (select) build keeps the static ``_single_map4``
    map byte-identically."""
    a = c["args"]
    wave = uniform(c["wave"])
    if const_expr(_STAGE_BOUNDS and "itab_stride" not in a):
        _single_queue4(c, s, wave)
    else:
        _single_map4(c, s, bid, wave)


@flyc.jit
def _single_map4(c, s, bid, wave):
    """A one-request FULL layer's scoring: every 64-key step ``st`` belongs to CTA
    ``st % BLOCKS``, wave ``(st // BLOCKS) % WAVES`` (a second pass at
    ``st + BLOCKS * WAVES``), so this wave's page-table word is known at kernel entry and
    goes out with the rows' staging and the bounds; the bounds only gate the key loads (a
    step is live while its first key, ``64 st``, is below the longest row's bound).  A
    dead wave skips the staged rows' LDS reads and the step; the second pass's page-table
    word is likewise clamped in ``_page_entry``.

    ``two_pass`` (compile-time, ``c["two_pass"]``): whether the shape's ``bound_max``
    can reach past the first pass (``BLOCKS * WAVES`` steps = 131072 columns).  A ratio-2
    one-request source (h5, 65664 columns) cannot: folding the second pass out drops the
    speculative second page-table word, its key buffer, the second ``_step`` copy and
    the second-pass branch."""
    a = c["args"]
    two_pass = const_expr(c.get("two_pass", True))
    s0 = bid + fx.Int32(BLOCKS) * wave
    # the rows' bounds: scalar loads issued at entry, consumed after the staging issues
    bs = [_bound(a, r) for r in range_constexpr(s)]
    # page-table words: clamped by itab_len inside _page_entry, so a speculative index is
    # safe; the words go out at entry with no branch and no immediate sign-extend.
    # Guarding the second pass with `if s1 < itab_len` put `s_load_dword +
    # s_waitcnt lgkmcnt(0)` ahead of CTA 0/1 wave 0's row staging (h6: itab_len 2050,
    # s1 = 2048/2049), a cold RT on the kernel's tail; the raw word goes through
    # sfresh64 at the key use, so its wait stays at the key issue and only happens when
    # the pass is live.
    if const_expr(_PAGE_ENTRY_ROW):
        entry0 = sf._page_entry_row(c, a["itab"], s0)
        if const_expr(two_pass):
            s1 = s0 + fx.Int32(BLOCKS * WAVES)
            entry1 = sf._page_entry_row(c, a["itab"], s1)
    else:
        entry0 = sf._page_entry(c, fx.Int32(0), s0, True)
        if const_expr(two_pass):
            s1 = s0 + fx.Int32(BLOCKS * WAVES)
            entry1 = sf._page_entry(c, fx.Int32(0), s1, True)
    undef4 = fx.Vector(llvm.mlir_undef(fx.Vector.make_type(4, fx.Int32)))
    undef1 = fx.Int32(llvm.mlir_undef(T.i32))

    if const_expr(_STAGE_BOUNDS):
        # the keys go out inside the staging hook, between the row loads and their LDS
        # stores: the bounds are already in SGPRs (so the staging skips its global bound
        # load) and the page entries were issued at entry, so the key round trip overlaps
        # the row stores and the barrier.
        def single_keys0():
            max_bound = bs[0]
            for r in range_constexpr(1, s):
                max_bound = fx.max(max_bound, bs[r])
            n_valid = ip.sel(ip.scored(max_bound), (max_bound + 63) >> 6, fx.Int32(0))
            l0 = s0 < n_valid
            k1 = [undef4] * 4
            q1 = undef1
            # k0's key loads are straight-line (no branch): LLVM's waitcnt pass then sizes
            # the staging LDS stores for the six row loads alone, leaving all five k0 key
            # loads in flight across the stores, the barrier and the _rows LDS reads.  A
            # dead wave reads page 0 (always valid) instead of an unflagged page-table
            # word; live0 guards its step, so the values are unused.
            e0 = l0.select(entry0, fx.Int32(0))
            kv0, kvs0 = sf._keys(c, sfresh64(fx.Int64(e0)), True)
            if const_expr(two_pass):
                l1 = (s1 < n_valid) & (s1 < a["itab_len"])
                if l1:
                    kv1, kvs1 = sf._keys(c, sfresh64(fx.Int64(entry1)), True)
                    k1, q1 = kv1, kvs1
            return list(kv0) + [kvs0] + list(k1) + [q1] + [n_valid, fx.Int32(0)]

        init = sf._stage_rows(c, fx.Int32(0), fx.Int32(s), single_keys0, tuple(bs))
        n_valid = init[10]
        k0, q0, k1, q1 = init[0:4], init[4], init[5:9], init[9]
    else:
        sf._stage_rows(c, fx.Int32(0), fx.Int32(s))
        # the longest row's bound: its 64-key steps are the ones any row needs
        max_bound = bs[0]
        for r in range_constexpr(1, s):
            max_bound = fx.max(max_bound, bs[r])
        n_valid = ip.sel(ip.scored(max_bound), (max_bound + 63) >> 6, fx.Int32(0))
        zero4 = fx.Vector.filled(4, 0, fx.Int32)
        k0 = k1 = [zero4] * 4
        q0 = q1 = fx.Int32(0)
        if s0 < n_valid:
            kv0, kvs0 = sf._keys(c, sfresh64(fx.Int64(entry0)), True)
            k0, q0 = kv0, kvs0
        if const_expr(two_pass):
            if (s1 < n_valid) & (s1 < a["itab_len"]):
                kv1, kvs1 = sf._keys(c, sfresh64(fx.Int64(entry1)), True)
                k1, q1 = kv1, kvs1
    live0 = s0 < n_valid
    live1 = (
        (s1 < n_valid) & (s1 < a["itab_len"])
        if const_expr(two_pass)
        else fx.Int32(0) < 0
    )
    sf._lds_barrier()
    if live0 | live1:
        rws = sf._rows(c, ip.WALK_ROWS)
        ilog = rsrc(a["ilog"], 1 << 30)
        row_off = [fx.Int64(r) * fx.Int64(a["lstride"]) for r in range(ip.WALK_ROWS)]
        if live0:
            sf._step(c, rws, ilog, row_off, k0, q0, s0, lambda: None)
        if const_expr(two_pass):
            if live1:
                sf._step(c, rws, ilog, row_off, k1, q1, s1, lambda: None)


@flyc.jit
def run_full_single4(c, s, bid):
    """A one-request FULL layer (s <= WALK_ROWS): the grid's waves share the visible
    64-key steps by ``st % BLOCKS`` and ``st // BLOCKS % WAVES`` (no plan or owner load),
    so a wave's page-table word is known before its bounds are."""
    sf._read_all(c["args"].values())
    stage_single4(c, s, bid)
