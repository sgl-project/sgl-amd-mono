# SPDX-License-Identifier: Apache-2.0
"""The attention seam: this rank's o_proj partial to every rank, then the ranks'
partials summed.

Numerics, a (row, column):

- o_proj: ``fp8.linear_cols``, SGLang's block-FP8 linear bit for bit;
- the all-reduce: the ranks' bf16 partials added in f32 in rank order from rank 0's,
  rounded to bf16 once (AITER's custom all-reduce of bf16 rows, bit for bit on
  finite values), so every rank holds the same bits.

``stage_sum`` leaves the sum to the norm, which adds the residual (``norm``).
``stage_reduce`` adds the residual itself, for a launch whose norm reads the f32 sum
(the draft layer's): ``res_out`` is the rounding of that bf16 plus the residual's
bf16 in f32, SRES the sum before it, and a task's part of the row's sum of squares
(a thread's two columns as ``fma(lo, lo, hi * hi)``, the 16 threads of a (row, task)
by a butterfly (8, 4, 2, 1)) announces them. Neither depends on the width or on the
row's place in the step.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import (
    ballot,
    bf2_f32,
    bf16_pair,
    bf16_round,
    butterfly,
    rsrc,
)

from ..fp8 import Fp8Shape, global_rows, linear_cols
from ..layout import ATTN_K, COLS, HIDDEN, ROW_LANES, SEAM_TASKS, attn_pair
from ..sync import cta_sync, store_dev

# o_proj, a push task's 32 columns: SGLang's block-FP8 linear, bit for bit (``fp8``)
OPROJ = Fp8Shape(n=HIDDEN, k=ATTN_K, nt=COLS // 16)
assert OPROJ.tasks == SEAM_TASKS


def task_item(c, task):
    """This thread's (live, row, bf16 pair) of a 32-column task: a row's 16 pairs are
    one 16-lane group."""
    tid = c["tid"]
    return (
        tid < c["S"] * ROW_LANES,
        tid // ROW_LANES,
        task * ROW_LANES + tid % ROW_LANES,
    )


def valid_mask(c):
    """The step's real rows (a padded row's slot is negative), a bit a row: every
    wave's lane t < S reads row t's slot (int64)."""
    s, lane = c["S"], c["lane"]
    hi = fx.Int32(
        bo.buffer_load(
            rsrc(c["args"]["slots"], s * 8),
            2 * fx.min(lane, s - 1) + 1,
            vec_width=1,
            dtype=T.i32,
        )
    )
    ball = ballot((lane < s) & (hi >= 0))
    return fx.Int32(ball & fx.Int64((1 << s) - 1))


def row_valid(c, t):
    return ((c["vmask"] >> t) & 1) != 0


def push_word(c, pair_of, row, pair, word):
    """This rank's partial of (row, bf16 pair), ``word``, to every rank's region
    ``pair_of`` (``layout.attn_pair`` or ``ffn_pair``)."""
    for p in range(c["tp"]):
        c["mb"].put_words(c["peer"][p], pair_of(c["key"], c["rank"], row, pair), [word])


def sum_ranks(c, pair_of, t, pair):
    """The ranks' partials of (row t, bf16 pair) in this rank's region ``pair_of``,
    once every rank's is there: added in f32 in rank order from rank 0's, the pair's
    (low, high) column."""
    got = c["mb"].poll(
        [(c["own"], pair_of(c["key"], src, t, pair), 1) for src in range(c["tp"])]
    )
    lo, hi = bf2_f32(got[0][0])
    for src in range(1, c["tp"]):
        l2, h2 = bf2_f32(got[src][0])
        lo, hi = lo + l2, hi + h2
    return lo, hi


def to_ranks(c, pair_of=attn_pair):
    """``emit`` of ``fp8.linear_cols``: a bf16 pair of this rank's partial (o_proj's)
    to every rank's region ``pair_of``."""

    def emit(row, col, word):
        push_word(c, pair_of, row, col // 2, word)

    return emit


@flyc.jit
def stage_push(c, task):
    """Columns 32 task ..: this rank's o_proj partial of every row, from ``attn``
    (bf16 [S, ATTN_K]) as SGLang computes it (``fp8.linear_cols``), its bf16 pairs
    to every rank's ATTN."""
    a = c["args"]
    linear_cols(
        c["tid"],
        OPROJ,
        c["S"],
        global_rows(a["attn"], ATTN_K),
        a["wo"],
        a["wos"],
        task * OPROJ.nt,
        c["pool"],
        to_ranks(c),
    )


@flyc.jit
def stage_push_in(c, task):
    """The inlet of the stage tests: ``attn`` holds this rank's o_proj partial, bf16
    [S, HIDDEN]. Columns 32 task ..: its pairs to every rank's ATTN."""
    live, t, cp = task_item(c, task)
    if live:
        word = fx.Int32(
            bo.buffer_load(
                rsrc(c["args"]["attn"], c["S"] * HIDDEN * 2),
                t * (HIDDEN // 2) + cp,
                vec_width=1,
                dtype=T.i32,
            )
        )
        push_word(c, attn_pair, t, cp, word)


@flyc.jit
def stage_sum(c, task):
    """Columns 32 task ..: the ranks' partials summed in rank order -> AR (bf16),
    then ARF[row][task]."""
    tid = c["tid"]
    live, t, cp = task_item(c, task)
    if live:
        lo, hi = sum_ranks(c, attn_pair, t, cp)
        word = bf16_pair(lo, hi).bitcast(fx.Int32)
        store_dev(c["ar"].value, t * (HIDDEN // 2) + cp, [word])
    cta_sync(drain=True)
    if live & (tid % ROW_LANES == 0):
        c["mb"].publish(c["arf"], t * SEAM_TASKS + task, fx.Int32(1))


@flyc.jit
def stage_reduce(c, task):
    """Columns 32 task ..: the ranks' partials summed in rank order, + residual ->
    ``res_out`` (bf16), SRES (f32) and the task's part of each row's sum of squares
    (SSQ), which announces the task's SRES."""
    tid, a = c["tid"], c["args"]
    live, t, cp = task_item(c, task)
    sq = fx.Float32(0.0)
    if live:
        lo, hi = sum_ranks(c, attn_pair, t, cp)
        res = fx.Int32(
            bo.buffer_load(
                rsrc(a["res_in"]), t * (HIDDEN // 2) + cp, vec_width=1, dtype=T.i32
            )
        )
        rl, rh = bf2_f32(res)
        lo, hi = bf16_round(lo) + rl, bf16_round(hi) + rh
        bo.buffer_store(
            bf16_pair(lo, hi).bitcast(fx.Int32),
            rsrc(a["res_out"]),
            t * (HIDDEN // 2) + cp,
        )
        store_dev(
            c["sres"].value,
            t * HIDDEN + 2 * cp,
            [lo.bitcast(fx.Int32), hi.bitcast(fx.Int32)],
        )
        sq = butterfly(fx.Float32(fmath.fma(lo, lo, hi * hi)), (8, 4, 2, 1))
    cta_sync(drain=True)
    if live & (tid % ROW_LANES == 0):
        c["mb"].publish(c["ssq"], t * SEAM_TASKS + task, sq)
