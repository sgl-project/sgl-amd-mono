# SPDX-License-Identifier: Apache-2.0
"""The MoE seam: this rank's MoE partial to every rank, then the ranks' partials
summed into the layer's MLP output.

Numerics, a (row, column):

- the routed experts' sum: the row's four picks' ``Y`` (``experts``) added in f32 in
  rank order from the first, rounded to bf16 once (triton_kernels' ``reduce``);
- the shared expert's output: ``mlp.stage_down``, SGLang's block-FP8 linear of its
  SwiGLU output bit for bit (or the stage tests' inlet). With the routed experts it
  is a stage of its own, ``stage_shared_down``, between a CTA's up and down tasks,
  where the CTA waits for its slot's other CTAs; its columns stay in the CTA's LDS
  for its combine task;
- the partial: the two bf16 added in f32, rounded to bf16 (SGLang's
  ``final_hidden_states + shared_output``); a padded row's is zero;
- the all-reduce: the ranks' bf16 partials added in f32 in rank order from rank 0's,
  rounded to bf16 once, so every rank holds the same bits.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import bf2_f32, bf16_pair, bf16_round, rsrc
from sgl_amd_mono.common.sync import Space

from ..layout import DOWN_ROWS, DOWN_TASKS, HIDDEN, ROW_LANES, TOPK, ffn_pair
from ..sync import load_dev
from .linear import row_parts
from .mlp import DENSE, SHARED, stage_down
from .seam import push_word, row_valid, sum_ranks, task_item


def _shared_word(c, t, cp):
    """The shared expert's bf16 pair of (row, pair) from the stage tests' inlet."""
    return fx.Int32(
        bo.buffer_load(
            rsrc(c["args"]["shared_in"], c["S"] * HIDDEN * 2),
            t * (HIDDEN // 2) + cp,
            vec_width=1,
            dtype=T.i32,
        )
    )


@flyc.jit
def push_partial(c, t, cp, shared):
    """This thread's (row t, bf16 pair cp) of the rank's MoE partial to every rank's
    FFN: the row's routed sum, once its picks' Y of these columns are stored, plus
    ``shared`` (the shared expert's bf16 pair, or None)."""
    key = c["key"]
    word = fx.Int32(0)
    if const_expr(key.routed):
        lo, hi = fx.Float32(0.0), fx.Float32(0.0)
        if row_valid(c, t):
            j = cp // (DOWN_ROWS // 2)
            pslot = c["tab"] + (c["T"]["pslot"] + t * TOPK)
            slots = [fx.ptr_load(pslot + k) for k in range(TOPK)]
            c["mb"].poll([(c["dnf"], u * DOWN_TASKS + j, 1) for u in slots])
            c["mb"].acquire(Space.SCRATCH)
            ys = [
                load_dev(c["y"].value, (t * TOPK + k) * HIDDEN + 2 * cp, 2)
                for k in range(TOPK)
            ]
            lo = fx.Int32(ys[0][0]).bitcast(fx.Float32)
            hi = fx.Int32(ys[0][1]).bitcast(fx.Float32)
            for k in range_constexpr(1, TOPK):
                lo = lo + fx.Int32(ys[k][0]).bitcast(fx.Float32)
                hi = hi + fx.Int32(ys[k][1]).bitcast(fx.Float32)
            lo, hi = bf16_round(lo), bf16_round(hi)
            if const_expr(shared is not None):
                sl, sh = bf2_f32(fx.Int32(shared))
                lo, hi = lo + sl, hi + sh
        word = bf16_pair(lo, hi).bitcast(fx.Int32)
    elif const_expr(shared is not None):
        word = fx.Int32(shared)
    word = row_valid(c, t).select(word, fx.Int32(0))
    push_word(c, ffn_pair, t, cp, word)


def shared_early(key) -> bool:
    """Whether the shared expert's down is a stage of its own (``stage_shared_down``):
    a launch with the routed experts, whose CTAs wait between their up and down
    tasks."""
    return key.shared == "stage" and key.routed


def shared_words(key) -> int:
    """LDS words of ``stage_shared_down``: the down linear's own, then a task's
    columns of every row, a bf16 pair a word."""
    return SHARED.down.lds_words + key.rows * ROW_LANES


def _shared_at(row, pair):
    """LDS word of the shared expert's bf16 pair of (row, pair of the task's 16)."""
    return SHARED.down.lds_words + row * ROW_LANES + pair % ROW_LANES


@flyc.jit
def stage_shared_down(c, task):
    """Columns 32 task ..: the shared expert's down linear of every row -> the CTA's
    LDS, past the linear's own words, where the CTA's combine task of these columns
    reads it: the stages between (the CTA's down tasks) leave the pool alone."""
    a = c["args"]

    def emit(row, col, word):
        at = _shared_at(row, (col // 2) % ROW_LANES)
        fx.ptr_store(fx.Int32(word).bitcast(fx.Float32), c["pool"] + at)

    stage_down(c, task, SHARED, a["wsd"], a["wsds"], c["smid"], c["smidf"], emit)


@flyc.jit
def stage_combine(c, task):
    """Columns 32 task ..: this rank's MoE partial, as bf16 pairs to every rank's
    FFN. The shared expert's part of these columns is in the CTA's LDS
    (``stage_shared_down``), or its down linear runs here and hands each (row, pair)
    on (a launch without the routed experts), or it is the stage tests' inlet;
    without the linear the task follows the row's norm, as the experts that feed it
    do."""
    key = c["key"]
    if const_expr(shared_early(key)):
        live, t, cp = task_item(c, task)
        if live:
            word = fx.ptr_load(c["pool"] + _shared_at(t, cp)).bitcast(fx.Int32)
            push_partial(c, t, cp, word)
    elif const_expr(key.shared == "stage"):
        a = c["args"]

        def emit(row, col, word):
            push_partial(c, row, col // 2, word)

        mlp = DENSE if key.dense else SHARED
        stage_down(c, task, mlp, a["wsd"], a["wsds"], c["smid"], c["smidf"], emit)
    else:
        # the task waits for one pair of XRDY, its row's: a norm that announced the
        # row in parts (``front.stage_norm``'s ``part``) would have it push a row not
        # yet whole
        assert row_parts(c, c["xrdy"]) == 1, (
            "stage_combine waits for one XRDY pair a row"
        )
        live, t, cp = task_item(c, task)
        if live:
            c["mb"].poll([(c["xrdy"], t, 1)])
            if const_expr(key.shared == "in"):
                push_partial(c, t, cp, _shared_word(c, t, cp))
            else:
                push_partial(c, t, cp, None)


@flyc.jit
def stage_final(c, task):
    """Columns 32 task ..: the ranks' MoE partials in rank order -> ``out``."""
    live, t, cp = task_item(c, task)
    if live:
        lo, hi = sum_ranks(c, ffn_pair, t, cp)
        bo.buffer_store(
            bf16_pair(lo, hi).bitcast(fx.Int32),
            rsrc(c["args"]["out"], c["S"] * HIDDEN * 2),
            t * (HIDDEN // 2) + cp,
        )
