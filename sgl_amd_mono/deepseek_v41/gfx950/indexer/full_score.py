# SPDX-License-Identifier: Apache-2.0
"""FULL scoring's own build and dispatch for ratio-1/ratio-2 index sources.

A FULL layer has no REINDEX branch, so its kernel is built with the REINDEX path folded
out.  A piece starts at its request's first row whenever a request fits in one piece
(``per_req <= WALK_ROWS``): its page table row is then ``lead`` and the owner-table load
is gone (``trow_lead``).  A one-request step (``rows <= WALK_ROWS``, ``per_req >= rows``)
splits its visible chunks over all BLOCKS CTAs from the staged bounds, with no walk-plan
load.  The logits layout is unchanged: ``ilog`` [S, lstride] f32 row-major.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common.ops import (
    rsrc,
    sfresh64,
    uniform,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES
from sgl_amd_mono.deepseek_v41.gfx950.ops import lds_barrier

from . import index_plan as ip
from . import score_fp4 as sf

STRIDE = WAVES // 2  # SIMD pairs a wave strides over the chunk range
STRIDE_SHIFT = STRIDE.bit_length() - 1 if STRIDE & (STRIDE - 1) == 0 else None


def _bound(a, idx):
    """Bound word ``idx`` of ``ibound``, a uniform scalar load."""
    return sf._sload_i32(a["ibound"] + fx.Int64(idx) * 4)


def _warm(base, nbytes, i):
    """Word ``i`` of the ``nbytes``-byte buffer at ``base``, loaded only to bring its
    line into L2 (a lane past ``nbytes`` reads nothing); ``_drain`` waits for it."""
    return fx.Int32(
        bo.buffer_load(rsrc(base, fx.Int64(nbytes)), i, vec_width=1, dtype=T.i32)
    )


def _drain(words):
    """Wait for ``_warm``'s loads.  One side-effecting asm reads their words, so LLVM
    keeps the loads and their registers up to it and puts the ``vmcnt`` wait there."""
    llvm.inline_asm(
        T.i32,
        [as_ir_value(fx.Int32(w)) for w in words],
        "v_mov_b32 $0, 0",
        "=v" + ",v" * len(words),
        has_side_effects=True,
    )


@flyc.jit
def stage_full4(c, lead, span, ch0, ch1, rows):
    """Chunks [ch0, ch1) of the piece of ``span`` rows from ``lead``, a wave holding
    ``rows``; the FULL walk's step count comes from the chunk range alone (the plan
    splits a piece's need = max of its rows' bounds exactly), so no bound is read."""
    wave = uniform(c["wave"])
    s_lo = ch0 * (ip.CHUNK // ip.STEP)

    # SIMD pair w, w + WAVES / 2 splits its steps, the older taking more as issue goes to it first
    pair, older = wave % STRIDE, wave < STRIDE
    # each SIMD pair takes a contiguous quarter of the piece's steps, so a wave's
    # page-table words are one scalar-cache line and its six 256 B logit stores are
    # sequential instead of 1 KB apart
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

    itab_row = c["args"]["itab"] + fx.Int64(trow * c["args"]["itab_stride"]) * 4
    entries = [
        sf._page_entry_row(c, itab_row, step_of(fx.Int32(k)))
        for k in range(2 * sf.DEPTH)
    ]

    # the first DEPTH steps' keys go out between the staging loads and their LDS
    # stores (the hook `_stage_rows` calls in common code): a store waits only on
    # its own (older) row read, so the key latency overlaps the stores and the
    # barrier; sfresh64 keeps the page-entry address math (and its lgkmcnt wait)
    # at the key issue, not hoisted above the staging
    def walk_keys0():
        fresh = [sfresh64(fx.Int64(e)) for e in entries[: sf.DEPTH]] + list(
            entries[sf.DEPTH :]
        )
        return sf._first_keys(c, fresh, True)

    init = sf._stage_rows(c, lead, span, walk_keys0)
    lds_barrier()
    if count > 0:
        sf._walk(c, lead, trow, count, step_of, init, rows)


@flyc.jit
def _warm_tables(c, s, bid):
    """Pull the plan-dependent inputs into L2 alongside the plan load.

    The plan path's page-entry loads and row staging both depend on the plan (``lead`` /
    ``trow``), so without this they are a second serial cold HBM round trip
    (plan -> entries+rows -> keys).  Issued right after the plan load and before its
    wait: the request rows of the page table (4 CTAs a row, first 2048 words, bounded by
    ``itab_len`` and ``s``), the ``[s]`` bounds, and the exact checked extents of the
    query / scale / weight tensors.  The loads and their wait (``_drain``) are inside one
    CTA-uniform ``bid`` gate, so a CTA past every extent runs none of it and waits for
    nothing; the plan load is scalar and was issued first, so the waits overlap."""
    a, tid = c["args"], c["tid"]
    # the page table is read at every request's first row (0, per_req, 2 per_req, ...)
    # and only WALK_ROWS rows per CTA are staged; 4 CTAs per request row cover its first
    # 2048 words (a row's words past 2048 are read only at the longest contexts).
    # A trow_lead build has per_req <= WALK_ROWS and the target T is WALK_ROWS, so the
    # request rows are 0, WALK_ROWS, ...: use that compile-time stride so per_req stays
    # unread (zeroed in k2i) and the arg loads remain one 3 x8 round.
    if const_expr(c.get("trow_lead", False)):
        pr = fx.Int32(ip.WALK_ROWS)
    else:
        pr = fx.max(a["per_req"], 1)
    # Only the CTAs that own a warm extent issue any warm load: the query rows take `s`
    # CTAs and the page-table rows 4 ceil(s / pr); the bounds (1), scales (ceil(s / 8))
    # and weights (ceil(s / 32)) extents are all inside them.  The plan load (scalar) is
    # issued before this block, so its wait overlaps the warm loads'.
    if (fx.Int32(bid) < fx.Int32(s)) | ((fx.Int32(bid) >> 2) * pr < fx.Int32(s)):
        row = (fx.Int32(bid) >> 2) * pr
        col = ((fx.Int32(bid) & 3) << 9) + tid
        w = bid * fx.Int32(THREADS) + tid
        # the piece rows' query/scale/weight tensors (iq [s,32,64 B], iqs [s,4,16,4],
        # iw [s,32] bf16): one coalesced 4 B load a thread over each exact checked
        # extent, issued with the plan load so the staging row loads (a second serial
        # RT) hit L2
        qw = fx.Int32(s) * fx.Int32(ip.HEADS * ip.DIM // 8)
        sw = fx.Int32(s) * fx.Int32(4 * 16)  # iqs bytes/row = 256 -> 64 words
        ww = fx.Int32(s) * fx.Int32(ip.HEADS // 2)  # iw bytes/row = 64 -> 16 words
        # each buffer ends at its extent (a page-table row past the step's rows is
        # empty), so a lane past it reads nothing
        _drain(
            [
                _warm(
                    a["itab"] + fx.Int64(row * a["itab_stride"]) * 4,
                    (row < fx.Int32(s)).select(a["itab_len"] * 4, fx.Int32(0)),
                    col,
                ),
                _warm(a["ibound"], fx.Int32(s) * 4, w),
                _warm(a["iq"], qw * 4, w),
                _warm(a["iqs"], sw * 4, w),
                _warm(a["iw"], ww * 4, w),
            ]
        )


@flyc.jit
def run_full4(c, s, bid):
    """A ratio-1/ratio-2 FULL layer's task: this CTA's row of the walk plan
    (lead, span, ch0, ch1)."""
    sf._read_all(c["args"].values())
    task = sf._sload4(c["args"]["iplan"] + fx.Int64(bid) * 16)
    _warm_tables(c, s, bid)
    if task[1] > 0:
        stage_full4(c, task[0], task[1], task[2], task[3], ip.WALK_ROWS)


@flyc.jit
def stage_single4(c, s, bid):
    """A one-request FULL layer's scoring: every 64-key step ``st`` belongs to CTA
    ``st % BLOCKS``, wave ``(st // BLOCKS) % WAVES`` (a second pass at
    ``st + BLOCKS * WAVES``), so this wave's page-table word is known at kernel entry and
    goes out with the rows' staging and the bounds; the bounds only gate the key loads (a
    step is live while its first key, ``64 st``, is below the longest row's bound).  A
    dead wave skips the staged rows' LDS reads and the step; the second pass's page-table
    word is likewise clamped in ``_page_entry_row``.

    ``two_pass`` (compile-time, ``c["two_pass"]``): whether the shape's ``bound_max``
    can reach past the first pass (``BLOCKS * WAVES`` steps = 131072 columns).  A build
    whose bound fits the first pass folds the second out: no speculative second
    page-table word, key buffer, ``_step`` copy or second-pass branch."""
    wave = uniform(c["wave"])
    a = c["args"]
    two_pass = const_expr(c.get("two_pass", True))
    s0 = bid + fx.Int32(BLOCKS) * wave
    # the rows' bounds: scalar loads issued at entry, consumed after the staging issues
    bs = [_bound(a, r) for r in range_constexpr(s)]
    # page-table words: clamped by itab_len inside _page_entry_row, so a speculative
    # index is safe; the words go out at entry with no branch and no immediate
    # sign-extend.  Guarding the second pass with `if s1 < itab_len` would put
    # `s_load_dword + s_waitcnt lgkmcnt(0)` ahead of CTA 0/1 wave 0's row staging, a
    # cold round trip on the kernel's tail; the raw word goes through sfresh64 at the
    # key use, so its wait stays at the key issue and only happens when the pass is live.
    entry0 = sf._page_entry_row(c, a["itab"], s0)
    if const_expr(two_pass):
        s1 = s0 + fx.Int32(BLOCKS * WAVES)
        entry1 = sf._page_entry_row(c, a["itab"], s1)
    undef4 = fx.Vector(llvm.mlir_undef(fx.Vector.make_type(4, fx.Int32)))
    undef1 = fx.Int32(llvm.mlir_undef(T.i32))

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
    live0 = s0 < n_valid
    live1 = (
        (s1 < n_valid) & (s1 < a["itab_len"])
        if const_expr(two_pass)
        else fx.Int32(0) < 0
    )
    lds_barrier()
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
