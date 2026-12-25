# SPDX-License-Identifier: Apache-2.0
"""Ratio-2 / one-request K2i scoring hosted in the fused K2's shared-expert slack.

The fused K2 runs the K2i FULL phase on the CTAs that take a shared-expert unit and no
ug task: they finish the FFN seam early and wait for the routed experts before ``down``.
For a one-request index source (h5 ratio-2 and h6 ratio-1: ``s <= WALK_ROWS``,
``per_req >= s``) the walk plan is not needed: the piece's visible 64-key steps are
split over the hosted CTAs' wave slots directly,

    st = cta + n_ctas * (wave + WAVES * k),

so each CTA stages its ``s`` rows once (one LDS barrier) and each wave runs its
``count`` steps through the shared double-buffered walk, instead of running one plan
row per CTA slot (a staging pass, barrier and serial key round trip each).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr

from sgl_amd_mono.common.ops import uniform
from sgl_amd_mono.common.plan import WAVES

from . import index_plan as ip
from . import score_fp4 as sf


@flyc.jit
def hosted_single(c, args, rows_lds, s, cta_idx, n_ctas):
    """Score this one-request piece's visible steps in the CTA's ``n_ctas`` wave slots.

    ``c`` supplies ``tid``/``lane``/``wave``; ``args`` the K2i kernel arguments by name,
    with ``iplan`` the Python int 0 so the single-request codegen is selected; the
    piece's rows are ``0..s-1`` and its page-table row is 0.  Every load stays inside
    its tensor: the page-table word is clamped by ``itab_len`` inside
    ``_page_entry_row``, a step past the longest row's bound reads page 0 (always
    valid) instead of an unflagged table word, and the logits stores are masked by each
    row's own bound in ``_step``.
    """
    a = args
    c2 = {
        "tid": c["tid"],
        "lane": c["lane"],
        "wave": c["wave"],
        "args": a,
        "rows_lds": rows_lds,
    }
    wave = uniform(fx.Int32(c["wave"]))
    # the longest row's bound -> the piece's visible 64-key steps (capped by the table)
    bs = [sf._sload_i32(a["ibound"] + fx.Int64(r) * 4) for r in range_constexpr(s)]
    max_bound = bs[0]
    for r in range_constexpr(1, s):
        max_bound = fx.max(max_bound, bs[r])
    n_valid = ip.sel(ip.scored(max_bound), (max_bound + 63) >> 6, fx.Int32(0))
    n_valid = fx.min(fx.max(n_valid, 0), fx.max(a["itab_len"], 0))
    stride = fx.Int32(n_ctas * WAVES)
    base = fx.Int32(cta_idx) + fx.Int32(n_ctas) * wave

    def step_of(k):
        return base + stride * k

    # the first 2 * DEPTH steps' page-table words: clamped by itab_len, then gated to
    # page 0 for a step past the visible bound so no stale table word is ever expanded
    entries = [
        (step_of(fx.Int32(k)) < n_valid).select(
            sf._page_entry_row(c2, a["itab"], step_of(fx.Int32(k))), fx.Int32(0)
        )
        for k in range(2 * sf.DEPTH)
    ]

    def keys0():
        # the first DEPTH steps' keys go out between the row loads and their LDS stores;
        # a dead slot reads page 0 (memory-safe, its values are never stored)
        return sf._first_keys(c2, entries, True)

    init = sf._stage_rows(c2, fx.Int32(0), fx.Int32(s), keys0, tuple(bs))
    sf._lds_barrier()
    rem = n_valid - base
    count = (rem > 0).select((rem + stride - 1) // stride, fx.Int32(0))
    if count > 0:
        sf._walk(c2, fx.Int32(0), fx.Int32(0), count, step_of, init, ip.WALK_ROWS)
