# SPDX-License-Identifier: Apache-2.0
# Adapted from sgl-project/sglang#43984 at 134919476c (kernels/ops/mono/gfx950/
# deepseek_v41/indexer/k2i.py), whose scorer comes from ROCm/ATOM at 68506823
# (MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.)
"""K2i: ATOM K2a's FP4 scorer (``score_fp4``) as its own launch between K1 and K2.

Each CTA scores the task the step's walk plan (FULL) or its index (REINDEX) gives it, none waiting
on another, into ``ilog`` [S, lstride] f32 for SGLang's top-k. ``itab`` is a FULL layer's page
table (an entry 2 ** ``ishift`` virtual 8-row pages, read at row ``ibatch[t]``, the request's
first) or a REINDEX layer's candidate table (an entry one virtual page, ``ishift`` 0).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import rsrc, sfresh64, uniform
from sgl_amd_mono.common.plan import BLOCKS, THREADS, kernel_sources

from . import index_plan as ip
from .full_score import run_full4, run_full_single4
from .score_fp4 import ROWS_LDS_WORDS, run_scores4

SOURCES = kernel_sources(__name__)

_STREAM = fx.Stream(None)
MAX_ROWS = 48  # a step's rows at most (8 DSpark requests of 6)


@fx.struct
class RowsLds:
    """The K2i scorer's LDS rows region (14,624 B): a host kernel can union this in."""

    rows: fx.Array[fx.Int32, ROWS_LDS_WORDS, 16]


def score_stage(c, args, bid, rows_lds, s, single, trow_lead):
    """Run one FULL K2i scoring phase inside a host kernel's resident CTAs (no launch).

    Interface for hosting K2i in K2's tail (arch requests 6198/38e8): ``c`` supplies
    ``tid``/``lane``/``wave``, ``args`` the 16 K2i kernel arguments by name (64-bit
    pointers iq, iqs, iw, plane, pscale, iplan, itab, ibatch, ibound, ilog; 32-bit
    itab_stride, itab_len, ishift, lstride, reindex, per_req), ``rows_lds`` the
    ``RowsLds.rows.ptr`` region unioned into the host kernel's LDS.  ``single`` and
    ``trow_lead`` are the K2i build's compile-time flags.  Writes ``args["ilog"]``.
    """
    cc = {
        "tid": c["tid"],
        "lane": c["lane"],
        "wave": c["wave"],
        "args": args,
        "rows_lds": rows_lds,
        "trow_lead": trow_lead,
    }
    if single:
        args["iplan"] = 0  # one piece: the split comes from the bounds
        if trow_lead:
            args["ibatch"] = 0
            args["per_req"] = 0
        run_full_single4(cc, s, bid)
    else:
        args["reindex"] = 0
        run_full4(cc, s, bid)


def build_k2i(
    tokens: int,
    *,
    full: bool = False,
    single: bool = False,
    trow_lead: bool = False,
    two_pass: bool = True,
):
    """K2i for a step of ``tokens`` rows.

    ``full``: a FULL layer's build (the REINDEX branch folded out); ``single``: the
    ``tokens`` rows are one request, so the chunk split comes from the bounds instead of
    the walk plan; ``trow_lead``: a FULL piece starts at its request's first row, so its
    page table row is ``lead``."""
    assert 0 < tokens <= MAX_ROWS, tokens
    assert not single or (full and tokens <= ip.WALK_ROWS), (full, single, tokens)
    # ``two_pass``: a one-request build whose bound (``K2iRunner.bound_max``) fits the
    # first pass (``BLOCKS * WAVES`` 64-key steps = 131072 columns) folds the second
    # pass out: no second page-table word, no second step copy, no second-pass branch.
    # h5 (ratio 2: 65664 columns) always fits; h6 (ratio 1: 131200) keeps both passes.
    name = kernel_symbol(
        "dsv41_mono_k2i",
        s=tokens,
        f=full,
        si=single,
        tl=trow_lead,
        **({} if not single or two_pass else {"p1": 1}),
    )
    keyed = (
        ("tokens", tokens),
        ("full", full),
        ("single", single),
        ("trow_lead", trow_lead),
        ("two_pass", two_pass),
        ("sources", SOURCES),
    )

    @fx.union
    class K2iLds:
        scorer: RowsLds

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k2i(
        # all 64-bit args first, then the 32-bit ones: the backend merges adjacent kernel-arg
        # loads, and an i32 pair packed between i64 args made it emit an x8 that overlapped
        # the separate x2 load of those i32s (a WAW wait between them: two serial arg RTs
        # before the plan load in the h7 build).  i64s first -> 3 x8 loads, one lgkmcnt wait.
        iq: Int64, iqs: Int64, iw: Int64, plane: Int64, pscale: Int64, iplan: Int64, itab: Int64,
        ibatch: Int64, ibound: Int64, ilog: Int64,
        itab_stride: Int32, itab_len: Int32, ishift: Int32, lstride: Int32, reindex: Int32, per_req: Int32,
    ):  # fmt: skip
        _ = keyed
        tid = fx.thread_idx.x
        lds = fx.SharedAllocator().allocate(K2iLds).scorer.peek()
        args = {
            "iq": iq, "iqs": iqs, "iw": iw, "plane": plane, "pscale": pscale, "iplan": iplan,
            "itab": itab, "itab_stride": itab_stride, "itab_len": itab_len, "ibatch": ibatch,
            "ishift": ishift, "ibound": ibound, "ilog": ilog, "lstride": lstride, "reindex": reindex,
            "per_req": per_req,
        }  # fmt: skip
        c = {
            "tid": tid, "lane": tid % 64, "wave": tid // 64, "args": args,
            "rows_lds": lds.rows.ptr, "trow_lead": trow_lead,
            "two_pass": two_pass,
        }  # fmt: skip
        if const_expr(full):
            args["reindex"] = 0  # the FULL build never reads it
            if const_expr(trow_lead):
                # a request fits in one piece: the page-table row is the piece's lead,
                # so neither the owners table nor per_req is read
                args["ibatch"] = 0
                args["per_req"] = 0
            if const_expr(single):
                args["iplan"] = 0  # one piece: the split comes from the bounds
                run_full_single4(c, tokens, fx.block_idx.x)
            else:
                run_full4(c, tokens, fx.block_idx.x)
        else:
            run_scores4(c, tokens, fx.block_idx.x)

    @flyc.jit
    def launch(
        iq: Int64, iqs: Int64, iw: Int64, plane: Int64, pscale: Int64, iplan: Int64, itab: Int64,
        ibatch: Int64, ibound: Int64, ilog: Int64,
        itab_stride: Int32, itab_len: Int32, ishift: Int32, lstride: Int32, reindex: Int32, per_req: Int32,
        stream: fx.Stream = _STREAM,
    ):  # fmt: skip
        _ = keyed
        k2i(
            iq, iqs, iw, plane, pscale, iplan, itab, ibatch, ibound, ilog,
            itab_stride, itab_len, ishift, lstride, reindex, per_req,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch


def score_plan_row(c, args, rows_lds, s, row):
    """Run one walk-plan row (``iplan[row]``) in a host kernel's CTA (no launch)."""
    run_scores4(
        {
            "tid": c["tid"],
            "lane": c["lane"],
            "wave": c["wave"],
            "args": args,
            "rows_lds": rows_lds,
        },
        s,
        row,
    )


def score_hosted_single(c, args, rows_lds, s, cta_idx, n_ctas):
    """Score a one-request piece's steps in a host kernel's CTA (no launch).

    ``args`` is mutated to the single-request codegen (``iplan`` 0, owners table unused
    for one request) before ``ratio2.hosted_single`` traces it."""
    from . import ratio2

    args["iplan"] = 0
    args["ibatch"] = 0
    ratio2.hosted_single(
        {"tid": c["tid"], "lane": c["lane"], "wave": c["wave"]},
        args,
        rows_lds,
        s,
        cta_idx,
        n_ctas,
    )


def score_hosted_tail(c, args, rows_lds, s, bid):
    """One-request FULL scoring in the host K2's CTA tail (after ``run_ffn``).

    The K2 grid's CTAs retire over a spread; each takes one arrival-order ticket
    from ``full_score._single_queue4`` and the rest skip, so the scorer hides in the
    retirement skew instead of delaying the MoE.  The lean argument mapping omits
    ``itab_stride`` (and the unused REINDEX / owners / plan words), which is what
    selects ``_single_queue4`` in ``full_score.stage_single4``; ``score_stage`` sets
    the single-request codegen.

    ``itab_len`` is capped at ``BLOCKS * 8`` = 2048 pages so every ticket is 8 steps
    (one a wave): h6's 2050-page table would take the wide 16-step ticket, which
    doubled a CTA's tail work (measured h6 110.52 vs 113.32 us, receipt
    20261223T021134Z vs 20261223T015958Z).  The 256 narrow tickets cover steps
    0..2047; CTA 255 scores the single tail step 2048 (columns 131072..131135) when
    the bound passes 131072 (h6; h5's 65664-column bound never takes that branch).
    """
    lean = (
        "iq",
        "iqs",
        "iw",
        "plane",
        "pscale",
        "itab",
        "ibound",
        "ilog",
        "itab_len",
        "lstride",
    )
    a = {k: args[k] for k in lean}
    a["itab_len"] = fx.min(a["itab_len"], fx.Int32(BLOCKS * 8))
    score_stage(c, a, bid, rows_lds, s, True, True)
    _tail_if_last(c, args, rows_lds, s, bid)


@flyc.jit
def _tail_if_last(c, args, rows_lds, s, bid):
    """CTA 255 scores the queue's one tail step (the branch is CTA-uniform)."""
    if bid == fx.Int32(BLOCKS - 1):
        _single_tail(c, args, rows_lds, s)


@flyc.jit
def _single_tail(c, args, rows_lds, s):
    """Step ``BLOCKS * 8`` (the first 64-key step past the 8-step ticket queue's range)
    on CTA 255: h6's 131072-column context needs columns 131072..131135, which the 256
    narrow tickets (steps 0..2047) do not cover.  Wave 0 scores the step on the CTA's
    staged rows; a bound at or below 131072 (h5) takes the branch out."""
    from . import full_score as fs
    from . import index_plan as ip
    from . import score_fp4 as sf

    a = dict(args)
    a["iplan"] = 0
    a["ibatch"] = 0
    a["per_req"] = 0
    cc = {
        "tid": c["tid"],
        "lane": c["lane"],
        "wave": c["wave"],
        "args": a,
        "rows_lds": rows_lds,
        "trow_lead": True,
    }
    bs = [fs._bound(a, r) for r in range_constexpr(s)]
    max_bound = bs[0]
    for r in range_constexpr(1, s):
        max_bound = fx.max(max_bound, bs[r])
    n_valid = ip.sel(ip.scored(max_bound), (max_bound + 63) >> 6, fx.Int32(0))
    st = fx.Int32(BLOCKS * 8)
    if st < n_valid:
        entry = sf._page_entry_row(cc, a["itab"], st)
        kv, kvs = sf._keys(cc, sfresh64(fx.Int64(entry)), True)
        # the queue's steps still read the rows region on the other waves
        sf._lds_barrier()
        sf._stage_rows(cc, fx.Int32(0), fx.Int32(s), None, tuple(bs))
        sf._lds_barrier()
        if uniform(c["wave"]) == 0:
            ilog = rsrc(a["ilog"], 1 << 30)
            row_off = [
                fx.Int64(r) * fx.Int64(a["lstride"]) for r in range(ip.WALK_ROWS)
            ]
            rws = sf._rows(cc, ip.WALK_ROWS)
            sf._step(cc, rws, ilog, row_off, kv, kvs, st, lambda: None)
