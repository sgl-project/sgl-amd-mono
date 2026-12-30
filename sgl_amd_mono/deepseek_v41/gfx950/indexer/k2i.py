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
from flydsl.expr import const_expr
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.plan import BLOCKS, THREADS, kernel_sources

from . import index_plan as ip
from .full_score import run_full4, run_full_single4
from .score_fp4 import ROWS_LDS_WORDS, run_scores4

SOURCES = kernel_sources(__name__)

_STREAM = fx.Stream(None)
MAX_ROWS = 48  # a step's rows at most (8 DSpark requests of 6)


@fx.struct
class RowsLds:
    """The K2i scorer's LDS rows region (14,624 B)."""

    rows: fx.Array[fx.Int32, ROWS_LDS_WORDS, 16]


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
    # A 64k-context server's bound (65664 columns) fits; a 128k one's (131200) keeps
    # both passes.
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
        # loads, and an i32 pair packed between i64 args makes it emit an x8 that overlaps
        # the separate x2 load of those i32s (a WAW wait between them: two serial arg round
        # trips before the plan load).  i64s first -> 3 x8 loads, one lgkmcnt wait.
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
            "two_pass": two_pass, "single": single,
        }  # fmt: skip
        if const_expr(full):
            args["reindex"] = 0  # the FULL build never reads it
            if const_expr(trow_lead):
                # a request fits in one piece: the page-table row is the piece's lead,
                # so neither the owners table nor per_req is read
                args["ibatch"] = 0
                args["per_req"] = 0
            if const_expr(single):
                # one piece: the split comes from the bounds, and the plan is not read
                args["iplan"] = 0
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
