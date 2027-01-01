# SPDX-License-Identifier: Apache-2.0
"""A layer of MiniMax-M3.1-Flash's DSpark draft on gfx942 (MI300X), TP4: one persistent
launch per layer and rank, from the block's attention to the next layer's q / k / v.

``BLOCKS`` x ``THREADS``; S rows, 7 a request. Every CTA walks the stages in order and
takes the tasks ``stage_bases`` places on it; a task waits on what earlier stages
publish (tagged pairs, ``sync``), on this GPU or, at the two all-reduces, on every rank.
A wait only points to an earlier stage and all CTAs are resident (``assert_resident``),
so every wait makes progress, and each is bounded by the guard.

    segment  (64 a request, on a workgroup or two): a slice of the window attention's
             keys (``stages/window.py``): its maximum, then its partial
    fold     (4 a row): a row's attention output from the segments' partials and the
             block's own keys -> CORE, bf16 [S, 2048], and the same rows as o_proj
             quantizes them -> OXQ, OXS; it also stores the row's K / V into the pool
    push     (192 x 32 columns): this rank's o_proj partial of the quantized rows to
             every rank
    reduce   (192): the ranks' partials in rank order, + the residual -> SRES, the
             f32 sum (``stages/seam.py``)
    norm     (S): the post-attention norm of SRES, its rows quantized for gate_up
             as its FP8 linear quantizes them -> XQ, XS
    up       (192 x 16 columns): gate_up and SwiGLU of the quantized rows -> MID
    down     (192 x 32 columns): the down linear of MID, this rank's MLP partial to
             every rank (``stages/mlp.py``)
    final    (192): the ranks' partials in rank order, + the residual after attention
             -> the residual out and SRES2, its f32 sum
    norm2    (S, a row on ``NORM_PARTS`` workgroups): the next layer's input norm of
             SRES2, quantized -> XQ2, XS2; after the last layer the model's final norm
             (a workgroup a row) -> ``out``
    proj     (144 x 16 columns): the next layer's q / k / v projection of the
             quantized rows -> FUSED
    qk       (18 heads a row, 8 a task): the per-head norm and RoPE of q and k ->
             ``out``, the next launch's q and block K / V rows

Numerics. Every stage has SGLang's bits on gfx942 for the same inputs:

- the window attention: SGLang's ``_fwd_kernel`` operation by operation (``stages/
  window.py``);
- down: ``fp8.linear_cols``; o_proj, gate_up and the q / k / v projection: its
  arithmetic on rows quantized once (``fp8.gemm_cols``), by the fold for o_proj and
  by their norm for the other two; SwiGLU: ``mlp``'s table;
- the two all-reduces: the ranks' bf16 partials added in f32 in rank order from rank
  0's, rounded to bf16 once, so every rank holds the same bits;
- the two norms: SGLang's ``_gemma_fused_add_rmsnorm_kernel`` as Triton compiles it
  for 6144 columns (``stages/front.py`` has the reading of its assembly): the f32 sum
  of the reduced bf16 and the residual's bf16, a Triton thread's 8 columns ``(fma(s0,
  s0, s2^2) + fma(s4, s4, s6^2)) + (fma(s1, s1, s3^2) + fma(s5, s5, s7^2))``, a wave
  by a butterfly over the xor offsets 8, 4, 2, 1, 16, 32, the 16 waves by one over
  8, 4, 2, 1, ``rstd = 1 / v_sqrt_f32(eps + sum / 6144)`` with IEEE divisions,
  ``(s * rstd) * (w + 1)`` rounded to bf16; the residual out is ``bf16(s)``;
- the q / k norm and RoPE: SGLang's ``_qk_gemma_rmsnorm_rope_kernel`` as Triton
  compiles it for a head of 128 (read from its assembly): the squares of a head's
  dims 0 .. 63 and 64 .. 127 each by a butterfly over 8, 4, 2, 1, 16, 32, the two
  added; ``rstd = v_rsq_f32(fma(sum, 1 / 128, eps))``; ``n = bf16((rstd * x) * (w +
  1))``; for a rotated dim d < 32 and its partner d + 32, with the f32 cos / sin of
  the position: ``n[d] * cos - sin * n[d + 32]`` and ``n[d + 32] * cos + sin * n[d]``,
  each product rounded on its own; then bf16. V is the projection's row.

A row's sums are its own and a request's slices depend on its own prefix, so a
request's rows are the same bits whatever the step's other requests are.

``build_draft_entry`` is the step's first launch, on one GPU: layer 0's input norm of
the block's embeddings (SGLang's ``_gemma_rmsnorm_kernel``: the same sums without the
add), then ``proj`` and ``qk`` as above.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.arch import ARCH, GFX942
from sgl_amd_mono.common.epoch import EPOCH_MARKS
from sgl_amd_mono.common.ops import (
    CM_DEV,
    bf2_f32,
    bf16_round,
    butterfly,
    fresh,
    hw_rsq,
    ld_i32,
    peer_bases,
    rsrc,
    sload64,
    uniform,
    xshfl,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    PAIR_BYTES,
    THREADS,
    WAVES,
    first_task,
    kernel_sources,
    key_tuple,
    pair_layout,
)
from sgl_amd_mono.common.sync import Space

from .fp8 import (
    BLOCK,
    ROWS_BY_STEP,
    TILE,
    Fp8Shape,
    GemmPlan,
    bf16_bits,
    gemm_cols,
    gemm_weights,
    rows_read,
    rows_written,
)
from .layer import assert_resident, finish
from .layout import (
    ATTN_K,
    HIDDEN,
    LDS_BYTES,
    ROW_LANES,
    SEAM_TASKS,
    STAGE_BYTES,
    attn_pair,
    ffn_pair,
    flags_offset,
    peer_half_bytes,
)
from .stages import window as W
from .stages.front import FOLD, NAN_TRITON, norm_row
from .stages.linear import row_parts_said, stage_tid, wait_rows
from .stages.mlp import DENSE as DENSE_BY_ROW
from .stages.mlp import MlpShape, stage_down, stage_up_q
from .stages.seam import OPROJ, stage_reduce, task_item
from .sync import (
    Mailbox,
    cta_sync,
    flag_after_stores,
    load32,
    load_dev,
    preg,
    sreg,
    store_dev,
)

SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)
EPOCH_WORDS = EPOCH_MARKS + BLOCKS

D, HQ, QPR = W.D, W.HQ, W.QPR
QS = HQ * D  # a rank's q columns of the draft's qkv_proj; K follows, then V
SLOTS = HQ + 2  # a token's head rows of the projection: the q heads, k, v
K_SLOT, V_SLOT = HQ, HQ + 1
QKV_N = SLOTS * D  # 2304
QKV = Fp8Shape(n=QKV_N, k=HIDDEN, nt=1)  # the projection, 16 columns a task
# The quantized rows the launches' three readers take are laid out by K step
# (``fp8``): o_proj's (OXQ, OXS), the q / k / v projection's (XQ2, XS2) and the
# dense gate_up's (XQ, XS). The stage that writes a region is told its reader's.
# o_proj from the rows the fold quantized: a pair of 16-column tiles a task, as
# ``seam.OPROJ``'s
OPROJ_Q = GemmPlan(k=ATTN_K, nt=2, rounds=1, by_step=ROWS_BY_STEP)
assert OPROJ.tasks == HIDDEN // (TILE * OPROJ_Q.nt)
# the projection from rows a norm quantized
QKV_Q = GemmPlan(k=HIDDEN, nt=1, rounds=1, by_step=ROWS_BY_STEP)
# a draft layer's dense MLP: the sizes of the model's dense layers
DENSE = MlpShape(
    hidden=DENSE_BY_ROW.hidden, inter=DENSE_BY_ROW.inter, by_step=ROWS_BY_STEP
)
XS_ROW = HIDDEN // BLOCK  # f32 block scales of a quantized row
# Workgroups the next layer's input norm of a row runs on (``norm_row``'s ``share``),
# by the step's rows: its rows are the last thing the projection's tasks wait for,
# and the BLOCKS - SEAM_TASKS workgroups past the seam's have no task before it.
NORM_PARTS = {7: 3, 14: 3, 21: 3, 28: 2}
ROW_BYTES = D * 2  # a head row
ROT = 64  # rotary dims of a head: cos [32] then sin [32] a position, f32
EPS = 1e-6  # every Gemma norm's epsilon
WIDTHS = tuple(QPR * n for n in (1, 2, 3, 4))
TAILS = ("front", "final")

# The step's tensors and scalars, kernel parameters in this order; the weight table,
# the scratch, the peer buffers, the rank, the epoch buffer and the mode follow.
STEP_ARGS = (
    "qkv",  # bf16 [S, QKV_N]: this layer's q (normed, rotated) | block K | block V
    "res_in",  # bf16 [S, HIDDEN]: the residual before the attention
    "res_out",  # bf16 [S, HIDDEN]: the residual after the MLP
    "out",  # bf16 [S, QKV_N], the next layer's; "final": bf16 [S, HIDDEN]
    "r2t",  # SGLang's req_to_token, int32 [r2t_rows, r2t_cols]
    "r2t_rows",
    "r2t_cols",
    "seq_lens",  # int64 a request: its committed prefix
    "req_pool_indices",  # int64 a request: its row of r2t
    "out_loc",  # int64 a row: the pool row of its K / V
    "positions",  # int64 a row
    "slots",  # the pool's rows
    "max_pos",  # the rotary cache's rows
)
# A layer's addresses: entries of its int64 table (``wtab``).
WEIGHTS = (
    "k_cache",  # this layer's pool, bf16 [slots, 1, D]
    "v_cache",
    "wo",  # o_proj.weight, e4m3fnuz [HIDDEN, ATTN_K], (16, 16) preshuffled
    "wos",  # o_proj.weight_scale_inv, f32 [HIDDEN / 128, ATTN_K / 128]
    "norm_w",  # post_attention_layernorm.weight, bf16 [HIDDEN]
    "w_gu",  # mlp.gate_up_proj: e4m3fnuz [2 x 3072, HIDDEN] and its scales
    "s_gu",
    "w_dn",  # mlp.down_proj: e4m3fnuz [HIDDEN, 3072] and its scales
    "s_dn",
    "sig",  # mlp.swiglu_table, f32 [65536]
    "norm2_w",  # the next layer's input_layernorm.weight; "final": norm.weight
    # the next layer's, not read by a "final" launch
    "w_qkv",  # qkv_proj.weight, e4m3fnuz [QKV_N, HIDDEN], and its scales
    "s_qkv",
    "q_w",  # q_norm.weight, bf16 [D]
    "k_w",  # k_norm.weight, bf16 [D]
    "rope",  # rotary_emb.cos_sin_cache, f32 [max_pos, ROT]
)


class DraftLayerBuild(msgspec.Struct, frozen=True):
    """One launch at one width; every field is a scalar of the JIT cache key
    (``plan.key_tuple``). The seam's stages read ``rows`` and ``tp`` of it, the
    launch's end ``drop_mark`` (``layout.LayerBuild``'s fields)."""

    rows: int  # QPR x the step's requests
    tp: int = 4
    # what follows the MLP: the next layer's "front", or the model's "final" norm
    tail: str = "front"
    # False: a failed wait keeps the launch running and leaves its error words (tests)
    stop: bool = True
    drop_mark: int = -1
    # SGLANG_AMD_MONO_FAULT_INJECT (``guard.fault_injection``): the wait that stalls
    fault_site: int = 0
    fault_after: int = 0

    def __post_init__(self):
        assert self.rows in WIDTHS, f"rows {self.rows}: built for {WIDTHS}"
        assert self.tail in TAILS, self.tail


def kernel_name(key: DraftLayerBuild) -> str:
    name = f"minimax_m31_gfx942_draft_layer_s{key.rows}_tp{key.tp}_{key.tail}"
    if not key.stop:
        name += "_nostop"
    if key.fault_site:
        name += f"_fault{key.fault_site}_{key.fault_after}"
    return name


# ---------------------------------------------------------------- stage placement
def qk_tasks(rows: int) -> int:
    """Tasks of ``stage_qk``: a workgroup's waves take ``WAVES`` (row, head) pairs."""
    return -(-rows * SLOTS // WAVES)


def stage_order(key: DraftLayerBuild) -> list[tuple[str, int]]:
    """``(stage, tasks)`` in execution order. Task ``t`` of a stage runs on CTA
    ``(base + t) % BLOCKS`` (``stage_bases``); every CTA walks the stages in order."""
    s = key.rows
    order = [
        ("segment", W.segment_tasks(s)),
        ("fold", W.fold_tasks(s)),
        ("push", SEAM_TASKS),
        ("reduce", SEAM_TASKS),
        ("norm", s),
        ("up", DENSE.up_tasks),
        ("down", DENSE.down.tasks),
        ("final", SEAM_TASKS),
        ("norm2", s * NORM_PARTS[s] if key.tail == "front" else s),
    ]
    if key.tail == "front":
        order += [("proj", QKV.tasks), ("qk", qk_tasks(s))]
    assert all(n <= BLOCKS for _, n in order), order
    return order


def stage_bases(key: DraftLayerBuild) -> dict[str, int]:
    """Each stage's first CTA. The fold tasks go past the seam's CTAs where they fit
    there (one and two requests): an o_proj task's CTA then has no fold task before
    it, and its weights are on their way while the fold runs. Else they follow the
    segments' CTAs. A seam's two stages share their CTAs, as the MLP's do; the rows'
    norms follow the seam's CTAs and the head rows' tasks the projection's."""
    bases = {name: 0 for name, _ in stage_order(key)}
    past_seam = W.fold_tasks(key.rows) <= BLOCKS - SEAM_TASKS
    bases["fold"] = (SEAM_TASKS if past_seam else W.segment_tasks(key.rows)) % BLOCKS
    bases["norm"] = bases["norm2"] = SEAM_TASKS % BLOCKS
    if key.tail == "front":
        bases["qk"] = QKV.tasks % BLOCKS
    return bases


# ---------------------------------------------------------------- scratch and LDS


def scratch_layout(rows: int) -> dict[str, tuple[int, int]]:
    """Region -> (byte offset, bytes) of a width's scratch, the same for both tails:
    the tagged pairs, then the data they announce. Where the next layer's input norm
    of a row has parts, XRDY2's pairs follow everything else: the regions a launch
    with the final tail reads keep the offsets they have with a pair a row.

    xflag, wflag                  the window attention's (``stages/window.py``): a
                                  segment's maxima are stored, its partial is
    mflag  [fold task]            the task's heads of CORE, OXQ and OXS are stored
    ssq    [row][seam task]       the task's SRES of the row is stored (its value: a
                                  part of the row's sum of squares, not read here)
    xrdy   [row]                  XQ and XS of the row are stored
    midf   [up task]              the task's MID is stored
    ssq2   [row][seam task]       the task's SRES2 of the row is stored
    xrdy2  [part][row]            the part's share of XQ2 and XS2 of the row is
                                  stored (``NORM_PARTS`` parts a row)
    pflag  [projection task]      the task's FUSED columns are stored
    wmax, wrl, wtop, wpv          the segments' maxima and partials (``stages/
                                  window.py``)
    core   bf16 [row][QS]         the attention output
    oxq    fp8 [row][QS]          the same rows as o_proj takes them, quantized (the
                                  same bytes by K step: ``OPROJ_Q.by_step``)
    oxs    f32 [row][QS/128]      their block scales
    resm   bf16 [row][HIDDEN]     the residual after attention
    sres   f32 [row][HIDDEN]      the same before its rounding
    xq     fp8 [row][HIDDEN]      the post-attention norm's rows, quantized (by row
                                  as written here, or the same bytes by K step:
                                  ``DENSE.by_step``)
    xs     f32 [row][HIDDEN/128]  their block scales
    mid    bf16 [row][3072]       SwiGLU's rows
    sres2  f32 [row][HIDDEN]      the residual out before its rounding
    xq2    fp8 [row][HIDDEN]      the next layer's normed input, quantized (by row or
                                  by K step: ``QKV_Q.by_step``)
    xs2    f32 [row][HIDDEN/128]  its block scales
    fused  bf16 [row][QKV_N]      its q / k / v projection
    spare  i64 [CTA][37]          not used: keeps XRDY2 at its offset
    """
    s = rows
    out = pair_layout(
        [
            *W.scratch_pairs(rows),
            ("mflag", W.fold_tasks(rows)),
            ("ssq", s * SEAM_TASKS),
            ("xrdy", s),
            ("midf", DENSE.up_tasks),
            ("ssq2", s * SEAM_TASKS),
            ("xrdy2", s),
            ("pflag", QKV.tasks),
        ],
        align=256,
    )
    off = -(-max(o + b for o, b in out.values()) // 256) * 256
    for name, nbytes in (
        *W.scratch_data(rows),
        ("core", s * QS * 2),
        ("oxq", s * ATTN_K),
        ("oxs", s * (ATTN_K // BLOCK) * 4),
        ("resm", s * HIDDEN * 2),
        ("sres", s * HIDDEN * 4),
        ("xq", s * HIDDEN),
        ("xs", s * XS_ROW * 4),
        ("mid", s * DENSE.inter * 2),
        ("sres2", s * HIDDEN * 4),
        ("xq2", s * HIDDEN),
        ("xs2", s * XS_ROW * 4),
        ("fused", s * QKV_N * 2),
        ("spare", BLOCKS * 37 * 8),
    ):
        out[name] = (off, nbytes)
        off += -(-nbytes // 256) * 256
    if NORM_PARTS[s] > 1:
        out["xrdy2"] = (off, s * NORM_PARTS[s] * PAIR_BYTES)
    return out


def scratch_bytes(rows: int) -> int:
    return max(o + b for o, b in scratch_layout(rows).values())


def stage_lds(key: DraftLayerBuild) -> dict[str, int]:
    """The 4-byte words of LDS each stage needs while it runs; the launch's pool is
    the largest."""
    need = {
        "segment": W.TILE_WORDS,
        "push": OPROJ_Q.lds_words,
        "norm": WAVES,
        "mlp": DENSE.lds_words,
    }
    if key.tail == "front":
        need["proj"] = QKV_Q.lds_words
    for stage, words in need.items():
        assert 4 * words <= STAGE_BYTES, (
            f"gfx942: {kernel_name(key)}'s stage {stage} needs {4 * words} bytes of "
            f"LDS, a stage has {STAGE_BYTES}"
        )
    assert 4 * max(need.values()) <= LDS_BYTES
    return need


class Args:
    """The launch's arguments by name: a step tensor or a scratch address is a traced
    value, a layer's address an entry of its table, loaded where a stage asks."""

    def __init__(self, params: dict, wtab):
        self._params, self._wtab = params, wtab

    def __getitem__(self, name):
        if name in self._params:
            return self._params[name]
        return sload64(fx.Int64(self._wtab) + fx.Int64(8 * WEIGHTS.index(name)))


# ---------------------------------------------------------------- o_proj and the MLP
def _to_ranks(c, pair_of):
    """``emit`` of ``fp8``'s linears: a bf16 pair of this rank's partial to every
    rank's region ``pair_of`` (``layout.attn_pair`` or ``ffn_pair``)."""
    key = c["key"]

    def emit(row, col, word):
        pair = pair_of(key, c["rank"], row, col // 2)
        for p in range(c["tp"]):
            c["mb"].put_words(c["peer"][p], pair, [word])

    return emit


@flyc.jit
def stage_push(c, task):
    """Columns 32 task ..: this rank's o_proj partial of every row from the rows the
    fold quantized (OXQ, OXS), once every fold task announced its heads of them; its
    bf16 pairs to every rank's ATTN."""
    tid, a = c["tid"], c["args"]
    nb = task * OPROJ_Q.nt
    rows_read(c, c["oxq"], OPROJ_Q)
    # the weights do not wait for the fold's rows
    pre = [gemm_weights(tid, OPROJ_Q, a["wo"], a["wos"], [nb, nb + 1])]
    if tid < W.fold_tasks(c["S"]):
        c["mb"].poll([(c["mflag"], tid, 1)])
        c["mb"].acquire(Space.SCRATCH)
    cta_sync()
    gemm_cols(
        tid,
        OPROJ_Q,
        c["S"],
        c["oxq"].value,
        c["oxs"].value,
        a["wo"],
        a["wos"],
        nb,
        c["pool"],
        _to_ranks(c, attn_pair),
        pre,
    )


# ---------------------------------------------------------------- the second seam
@flyc.jit
def stage_final(c, task):
    """Columns 32 task ..: the ranks' MLP partials summed in rank order, + the
    residual after attention (SRES rounded to bf16, as the next norm reads it) ->
    ``res_out`` (bf16), SRES2 (f32), then SSQ2 of each row, which announces them."""
    key, tid, a = c["key"], c["tid"], c["args"]
    live, t, cp = task_item(c, task)
    if live:
        got = c["mb"].poll(
            [(c["own"], ffn_pair(key, src, t, cp), 1) for src in range(c["tp"])]
        )
        lo, hi = bf2_f32(got[0][0])
        for src in range_constexpr(1, c["tp"]):
            l2, h2 = bf2_f32(got[src][0])
            lo, hi = lo + l2, hi + h2
        # the reduce task of these columns announced the row's SRES with its SSQ
        c["mb"].poll([(c["ssq"], t * SEAM_TASKS + task, 1)])
        c["mb"].acquire(Space.SCRATCH)
        sv = load_dev(c["sres"].value, t * HIDDEN + 2 * cp, 2)
        rl = bf16_round(fx.Int32(sv[0]).bitcast(fx.Float32))
        rh = bf16_round(fx.Int32(sv[1]).bitcast(fx.Float32))
        lo, hi = bf16_round(lo) + rl, bf16_round(hi) + rh
        word = bf16_bits(lo, NAN_TRITON) | (bf16_bits(hi, NAN_TRITON) << 16)
        bo.buffer_store(word, rsrc(a["res_new"]), t * (HIDDEN // 2) + cp)
        store_dev(
            c["sres2"].value,
            t * HIDDEN + 2 * cp,
            [lo.bitcast(fx.Int32), hi.bitcast(fx.Int32)],
        )
    cta_sync(drain=True)
    if live & (tid % ROW_LANES == 0):
        c["mb"].publish(c["ssq2"], t * SEAM_TASKS + task, fx.Int32(1))


# ---------------------------------------------------------------- the norms
def _f32x8(sres, at):
    """8 f32 of SRES from dword ``at`` (a multiple of 4)."""
    out = []
    for h in range(2):
        v = load_dev(sres.value, at + 4 * h, 4)
        out += [fx.Int32(v[e]).bitcast(fx.Float32) for e in range(4)]
    return out


def _quant_row(c, xq, xs, t, by_step):
    """``norm_row``'s ``quant`` for row ``t`` of the regions ``xq`` / ``xs``, laid out
    as the plan that reads them takes them (``by_step``: the plan's, said to ``fp8``
    for the launch being traced)."""
    rows_written(c, xq, by_step)
    if by_step:
        return (xq.value, xs.value, CM_DEV, (t, c["S"]))
    at = fx.Int64(t)
    return (
        xq.value + at * fx.Int64(HIDDEN),
        xs.value + at * fx.Int64(4 * XS_ROW),
        CM_DEV,
    )


@flyc.jit
def stage_norm(c, t, sres, ssq, w, out, quant, xrdy, by_step=False, part=None):
    """Row ``t``: its norm from the f32 sums ``sres`` once every seam task announced
    its columns (``ssq``). ``quant`` (XQ, XS): the row quantized for the linear that
    reads it, then XRDY[t]. ``quant`` None: bf16 to the launch's output rows ``out``
    (the final norm). ``by_step``: the layout of the plan that reads the quantized
    rows. ``part``: (p, P): this workgroup is part p of the P the row's norm runs on
    (``norm_row``'s ``share``) and announces its share of the row with XRDY[t + p
    S]."""
    tid = c["tid"]
    if tid < SEAM_TASKS:
        c["mb"].poll([(ssq, t * SEAM_TASKS + tid, 1)])
        c["mb"].acquire(Space.SCRATCH)
    cta_sync()

    def load8(g):
        return _f32x8(sres, t * HIDDEN + 8 * g)

    # the row's Gemma norm from its f32 sums: ``stages/front.py``'s, with no residual
    # to add (the seam's tasks added it, for their own residual out)
    if const_expr(quant is None):
        at = fx.Int64(t) * fx.Int64(HIDDEN * 2)
        # ``norm_row`` ends on an LDS read: a stage after it must start with a barrier
        norm_row(tid, None, None, w, c["red"], out + at, None, sums=load8)
    else:
        q = _quant_row(c, quant[0], quant[1], t, by_step)
        if const_expr(part is not None):
            row_parts_said(c, xrdy, part[1])
        norm_row(
            tid, None, None, w, c["red"], None, None, quant=q, sums=load8, share=part
        )
        flag_after_stores(
            c, xrdy, t if part is None else t + part[0] * c["S"], tid == 0
        )


@flyc.jit
def stage_norm0(c, t, x, w, quant, xrdy):
    """Row ``t`` of the step's first launch: layer 0's input norm of the embeddings
    ``x`` (bf16 [S, HIDDEN], there before the launch; SGLang's ``_gemma_rmsnorm_
    kernel``, the same sums without the add), quantized -> ``quant`` (XQ, XS), then
    XRDY[t]."""
    at = fx.Int64(t) * fx.Int64(HIDDEN * 2)
    q = _quant_row(c, quant[0], quant[1], t, QKV_Q.by_step)
    norm_row(c["tid"], x + at, None, w, c["red"], None, None, quant=q)
    flag_after_stores(c, xrdy, t, c["tid"] == 0)


# ---------------------------------------------------------------- the next q / k / v
def _fused_store(fused):
    """``emit`` of ``fp8.gemm_cols`` that writes the projection's rows, bf16 ``[S,
    QKV_N]`` in this GPU's scratch."""

    def emit(row, col, word):
        store_dev(fused.value, row * (QKV_N // 2) + col // 2, [word])

    return emit


@flyc.jit
def stage_proj(c, task, xq, xs, xrdy):
    """Columns ``16 task ..`` of the q / k / v projection of every row (``fp8.gemm_
    cols`` on the rows their norm quantized, XQ / XS, once every row's XRDY is
    there) -> FUSED, then PFLAG[task]."""
    a = c["args"]
    tid = stage_tid(c)
    rows_read(c, xq, QKV_Q)
    # the weights do not wait for the rows
    pre = [gemm_weights(tid, QKV_Q, a["w_qkv"], a["s_qkv"], [task])]
    wait_rows(c, xrdy)
    gemm_cols(
        tid,
        QKV_Q,
        c["S"],
        xq.value,
        xs.value,
        a["w_qkv"],
        a["s_qkv"],
        task,
        c["pool"],
        _fused_store(c["fused"]),
        pre,
    )
    flag_after_stores(c, c["pflag"], task, c["tid"] == 0)


def _half(word, half):
    """The bf16 ``half`` (0 low, 1 high; a lane value) of a dword, as f32."""
    word = fx.Int32(word)
    bits = fx.Int32((half == 0).select(word & 0xFFFF, (word >> 16) & 0xFFFF))
    return (bits << 16).bitcast(fx.Float32)


def _f32_of(bits):
    """The f32 of a bf16 held in the low half of an Int32."""
    return (fx.Int32(bits) << 16).bitcast(fx.Float32)


def _neg(v):
    """``-v`` by its sign bit, a zero's and a NaN's too."""
    return (fx.Float32(v).bitcast(fx.Int32) ^ fx.Int32(-(1 << 31))).bitcast(fx.Float32)


def masked_store(addr, nbytes):
    """``store(word, i, mask)``: ``word`` to dword ``i`` of the ``nbytes`` bytes (a
    Python int) at the wave-uniform address ``addr``, from the lanes of ``mask``. A
    masked lane's store is not skipped: AITER's ``buffer_store`` sends it to byte
    offset 0x7FFFFFFF, and only a descriptor whose size is at most that drops it.
    Without a size it would be written there, 2 GiB past ``addr``."""
    assert nbytes is not None and 0 < nbytes < 1 << 31, nbytes
    r = rsrc(addr, nbytes)

    def store(word, i, mask):
        bo.buffer_store(word, r, i, mask=mask)

    return store


def qk_pair(tid, rows, task):
    """This wave's (row, head) pair of task ``task``: (whether it is one of the
    step's, the pair, clamped into them)."""
    pair = uniform(task * WAVES + tid // 64)
    return pair < rows * SLOTS, fx.min(pair, fx.Int32(rows * SLOTS - 1))


@flyc.jit
def qk_rows(c, task):
    """Wave ``w`` of task ``task``: the (row, head) pair ``task * WAVES + w`` = ``row
    * SLOTS + head`` (heads: the ``HQ`` q heads, k, v) of FUSED -> the pair's row of
    ``out`` (bf16 ``[S, QKV_N]``): q and k normed and rotated, v as it is. Lane i
    holds the head's dims i and 64 + i, so the rotated dims are the lanes' first."""
    a, tid, lane = c["args"], c["tid"], c["lane"]
    live, pair = qk_pair(tid, c["S"], task)
    row, slot = pair // SLOTS, pair % SLOTS
    is_q, is_v = slot < HQ, slot == V_SLOT
    pos = uniform(ld_i32(a["positions"], row * 2))
    pos = fx.min(fx.max(pos, fx.Int32(0)), a["max_pos"] - 1)
    at = fx.Int64(pair) * fx.Int64(ROW_BYTES)
    r_src = rsrc(c["fused"].value + at, ROW_BYTES)
    half, d2 = lane % 2, lane // 2

    def src(i):
        return fx.Int32(
            bo.buffer_load(r_src, i, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV)
        )

    x_lo, x_hi, raw = _half(src(d2), half), _half(src(D // 4 + d2), half), src(lane)
    w_addr = fx.Int64(is_q.select(a["q_w"], a["k_w"]))
    g_lo = _half(ld_i32(w_addr, d2), half)
    g_hi = _half(ld_i32(w_addr, D // 4 + d2), half)
    cs = a["rope"] + fx.Int64(pos) * fx.Int64(ROT * 4)
    r_cs = rsrc(cs, ROT * 4)
    cosv = fx.Float32(bo.buffer_load(r_cs, lane % 32, vec_width=1, dtype=T.f32))
    sinv = fx.Float32(bo.buffer_load(r_cs, 32 + lane % 32, vec_width=1, dtype=T.f32))

    ssq = butterfly(x_lo * x_lo, FOLD) + butterfly(x_hi * x_hi, FOLD)
    rstd = hw_rsq(fmath.fma(ssq, fx.Float32(1.0 / D), fx.Float32(EPS)))
    one = fx.Float32(1.0)
    n_lo = _f32_of(bf16_bits((rstd * x_lo) * (g_lo + one), NAN_TRITON))
    hi_bits = bf16_bits((rstd * x_hi) * (g_hi + one), NAN_TRITON)
    # RoPE over dims 0 .. 63: lane d < 32 holds dim d, lane d + 32 its partner
    partner = xshfl(n_lo, 32)
    signed = fx.Float32((lane < ROT // 2).select(_neg(partner), partner))
    lo_bits = bf16_bits(n_lo * cosv + sinv * signed, NAN_TRITON)

    word_lo = lo_bits | (xshfl(lo_bits, 1) << 16)
    word_hi = hi_bits | (xshfl(hi_bits, 1) << 16)
    store = masked_store(a["out"] + at, ROW_BYTES)
    even = half == 0
    store(
        fx.Int32(is_v.select(raw, word_lo)),
        fx.Int32(is_v.select(lane, d2)),
        live & (is_v | even),
    )
    store(word_hi, D // 4 + d2, live & even & (slot != V_SLOT))


@flyc.jit
def stage_qk(c, task):
    """The wave's (row, head) pair of task ``task`` (``qk_rows``) once the projection
    tasks of the head's 128 columns have announced them."""
    _, pair = qk_pair(c["tid"], c["S"], task)
    tile0 = (pair % SLOTS) * (D // TILE)
    c["mb"].poll([(c["pflag"], tile0 + t, 1) for t in range(D // TILE)])
    c["mb"].acquire(Space.SCRATCH)
    qk_rows(c, task)


# ---------------------------------------------------------------- the layer launch
def _own(c):
    """``c`` for one stage: its thread index goes through an opaque move, so what a
    stage derives from it (lanes, rows, columns) is not shared with the next stage's
    and kept in registers across the stages between."""
    tid = fresh(fx.thread_idx.x)
    return {**c, "tid": tid, "lane": tid % 64, "wave": tid // 64}


@flyc.jit
def run_layer(c0, ct0, bid):
    """``c0``: the launch's context up to the second seam (its ``out`` is CORE, the
    fold's); ``ct0``: the same for the tail, whose ``out`` is the launch's."""
    c = c0
    s, base, key, a = c["S"], c["bases"], c["key"], c["args"]
    c = _own(c0)
    for task in range(first_task(bid, base["segment"]), W.segment_tasks(s), BLOCKS):
        W.stage_segment(c, task)
    gpu.barrier()
    c = _own(c0)
    for task in range(first_task(bid, base["fold"]), W.fold_tasks(s), BLOCKS):
        W.stage_fold(c, task)
    gpu.barrier()
    c = _own(c0)
    for task in range(first_task(bid, base["push"]), SEAM_TASKS, BLOCKS):
        stage_push(c, task)
    gpu.barrier()
    c = _own(c0)
    for task in range(first_task(bid, base["reduce"]), SEAM_TASKS, BLOCKS):
        stage_reduce(c, task)
    gpu.barrier()
    c = _own(c0)
    for t in range(first_task(bid, base["norm"]), s, BLOCKS):
        stage_norm(
            c,
            t,
            c["sres"],
            c["ssq"],
            a["norm_w"],
            None,
            (c["xq"], c["xs"]),
            c["xrdy"],
            by_step=DENSE.by_step,
        )
    gpu.barrier()
    c = _own(c0)
    for task in range(first_task(bid, base["up"]), DENSE.up_tasks, BLOCKS):
        stage_up_q(
            c,
            task,
            DENSE,
            c["xq"],
            c["xs"],
            c["xrdy"],
            a["w_gu"],
            a["s_gu"],
            a["sig"],
            c["mid"],
            c["midf"],
        )
    gpu.barrier()
    c = _own(c0)
    for task in range(first_task(bid, base["down"]), DENSE.down.tasks, BLOCKS):
        stage_down(
            c,
            task,
            DENSE,
            a["w_dn"],
            a["s_dn"],
            c["mid"],
            c["midf"],
            _to_ranks(c, ffn_pair),
        )
    gpu.barrier()
    c = _own(c0)
    for task in range(first_task(bid, base["final"]), SEAM_TASKS, BLOCKS):
        stage_final(c, task)
    gpu.barrier()
    c = _own(c0)
    if const_expr(key.tail == "final"):
        for t in range(first_task(bid, base["norm2"]), s, BLOCKS):
            stage_norm(
                c,
                t,
                c["sres2"],
                c["ssq2"],
                a["norm2_w"],
                ct0["args"]["out"],
                None,
                None,
            )
    else:
        # part p of row t on workgroup base + p S + t
        parts = NORM_PARTS[s]
        for p in range_constexpr(parts):
            for t in range(first_task(bid, base["norm2"] + p * s), s, BLOCKS):
                stage_norm(
                    c,
                    t,
                    c["sres2"],
                    c["ssq2"],
                    a["norm2_w"],
                    None,
                    (c["xq2"], c["xs2"]),
                    c["xrdy2"],
                    QKV_Q.by_step,
                    (p, parts) if parts > 1 else None,
                )
        gpu.barrier()
        c = _own(c0)
        for task in range(first_task(bid, base["proj"]), QKV.tasks, BLOCKS):
            stage_proj(c, task, c["xq2"], c["xs2"], c["xrdy2"])
        gpu.barrier()
        ct = _own(ct0)
        for task in range(first_task(bid, base["qk"]), qk_tasks(s), BLOCKS):
            stage_qk(ct, task)


def build_draft_layer(key: DraftLayerBuild):
    """The ``@flyc.jit`` launcher of one rank's launch ``key``.

    launch(qkv, res_in, res_out, out, r2t, r2t_rows, r2t_cols, seq_lens,
    req_pool_indices, out_loc, positions, slots, max_pos, wtab, scratch, sym, peers,
    rank, epoch, mode, stream): ``STEP_ARGS``, then ``wtab``: the layer's addresses
    (``WEIGHTS``); ``scratch``: ``scratch_bytes`` of this width, uncached; ``sym`` /
    ``peers``: this rank's peer buffer and every rank's (``layout.peer_bytes``);
    ``epoch``: ``EPOCH_WORDS`` int32, the guard block first; ``mode``: 0 returns at
    once (the build's compile).
    """
    assert GFX942, f"minimax_m31/gfx942 builds for gfx942 (MI300X), not for {ARCH}"
    s, tp = key.rows, key.tp
    assert tp <= guard.FLAG_WORDS
    layout = scratch_layout(s)
    pool_words = max(stage_lds(key).values())
    half = peer_half_bytes(tp)
    bases = stage_bases(key)
    keyed = key_tuple(key, SOURCES)
    fault_site = key.fault_site if key.fault_site else None

    @fx.struct
    class Lds:
        pool: fx.Array[fx.Float32, pool_words, 16]

    @flyc.kernel(name=kernel_name(key), known_block_size=[THREADS, 1, 1])
    def kdraft(
        qkv: Int64,
        res_in: Int64,
        res_out: Int64,
        out: Int64,
        r2t: Int64,
        r2t_rows: Int32,
        r2t_cols: Int32,
        seq_lens: Int64,
        req_pool_indices: Int64,
        out_loc: Int64,
        positions: Int64,
        slots: Int32,
        max_pos: Int32,
        wtab: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        mode: Int32,
    ):
        _ = keyed
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=tp,
                flags_offset=flags_offset(tp),
                fault_site=fault_site,
                fault_after=key.fault_after,
                stop=key.stop,
            )
        ):
            if mode != 0:
                bid = fx.block_idx.x
                tid = fx.thread_idx.x
                lds = fx.SharedAllocator().allocate(Lds).peek()
                ep = load32(epoch, 0, "agent")
                tag = ep + 1
                raw = peer_bases(peers, tp)
                # a launch's pairs go to its parity's half: a rank's next launch
                # does not write what a slower rank still reads
                par = fx.Int64(ep & 1) * fx.Int64(half)
                c = {
                    "key": key,
                    "S": s,
                    "shares": W.segment_shares(s),
                    "tp": tp,
                    "bases": bases,
                    "tid": tid,
                    "lane": tid % 64,
                    "wave": tid // 64,
                    "rank": rank,
                    "mb": Mailbox(tag),
                    "pool": lds.pool.ptr,
                    "red": lds.pool.ptr,
                    "tile": lds.pool.ptr,
                    "own": preg(sym + par, 0, "peer"),
                    "peer": [preg(b + par, 0, "peer") for b in raw],
                    "store_block": True,
                    "out_cm": CM_DEV,
                }
                for region, (off, _) in layout.items():
                    c[region] = sreg(scratch, off, region)
                # the fold also writes its rows as o_proj reads them
                c["oquant"] = (c["oxq"], c["oxs"], s)
                row = QKV_N * 2
                params = {
                    # the window attention's (``stages/window.py``)
                    "q": qkv,
                    "q_stride": row,
                    "k_new": qkv + fx.Int64(QS * 2),
                    "k_stride": row,
                    "v_new": qkv + fx.Int64((QS + D) * 2),
                    "v_stride": row,
                    "out_bytes": s * QS * 2,
                    **W.data_args(layout, scratch),
                    "slots": slots,
                    "r2t": r2t,
                    "r2t_rows": r2t_rows,
                    "r2t_cols": r2t_cols,
                    "seq_lens": seq_lens,
                    "req_pool_indices": req_pool_indices,
                    "out_loc": out_loc,
                    # the first seam's (``stages/seam.py``): its residual out is RESM
                    "res_in": res_in,
                    "res_out": c["resm"].value,
                    "res_new": res_out,
                    "positions": positions,
                    "max_pos": max_pos,
                }
                # the fold writes CORE; the tail writes the launch's ``out``
                c["args"] = Args({**params, "out": c["core"].value}, wtab)
                ct = {**c, "args": Args({**params, "out": out}, wtab)}
                run_layer(c, ct, bid)
                finish(c, epoch, ep, tag)

    @flyc.jit
    def launch(
        qkv: Int64,
        res_in: Int64,
        res_out: Int64,
        out: Int64,
        r2t: Int64,
        r2t_rows: Int32,
        r2t_cols: Int32,
        seq_lens: Int64,
        req_pool_indices: Int64,
        out_loc: Int64,
        positions: Int64,
        slots: Int32,
        max_pos: Int32,
        wtab: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        mode: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kdraft(
            qkv,
            res_in,
            res_out,
            out,
            r2t,
            r2t_rows,
            r2t_cols,
            seq_lens,
            req_pool_indices,
            out_loc,
            positions,
            slots,
            max_pos,
            wtab,
            scratch,
            sym,
            peers,
            rank,
            epoch,
            mode,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


# ---------------------------------------------------------------- the entry launch
class DraftEntryBuild(msgspec.Struct, frozen=True):
    """The step's first launch at one width; every field is a scalar of the JIT cache
    key."""

    rows: int
    stop: bool = True
    drop_mark: int = -1
    fault_site: int = 0
    fault_after: int = 0

    def __post_init__(self):
        assert self.rows in WIDTHS, f"rows {self.rows}: built for {WIDTHS}"


def entry_name(key: DraftEntryBuild) -> str:
    name = f"minimax_m31_gfx942_draft_entry_s{key.rows}"
    if not key.stop:
        name += "_nostop"
    if key.fault_site:
        name += f"_fault{key.fault_site}_{key.fault_after}"
    return name


def entry_bases(rows: int) -> dict[str, int]:
    """Each stage's first CTA: the rows' norms, then the projection's tasks, then the
    head rows'."""
    assert rows + QKV.tasks + qk_tasks(rows) <= BLOCKS
    return {"norm": 0, "proj": rows, "qk": rows + QKV.tasks}


def entry_scratch_layout(rows: int) -> dict[str, tuple[int, int]]:
    """Region -> (byte offset, bytes) of the entry launch's scratch (the regions of
    ``scratch_layout`` it uses)."""
    out = pair_layout([("xrdy2", rows), ("pflag", QKV.tasks)], align=256)
    off = -(-max(o + b for o, b in out.values()) // 256) * 256
    for name, nbytes in (
        ("xq2", rows * HIDDEN),
        ("xs2", rows * XS_ROW * 4),
        ("fused", rows * QKV_N * 2),
    ):
        out[name] = (off, nbytes)
        off += -(-nbytes // 256) * 256
    return out


def entry_scratch_bytes(rows: int) -> int:
    return max(o + b for o, b in entry_scratch_layout(rows).values())


@flyc.jit
def run_entry(c, bid):
    s, base, a = c["S"], c["bases"], c["args"]
    for t in range(first_task(bid, base["norm"]), s, BLOCKS):
        stage_norm0(c, t, a["x"], a["norm2_w"], (c["xq2"], c["xs2"]), c["xrdy2"])
    gpu.barrier()
    for task in range(first_task(bid, base["proj"]), QKV.tasks, BLOCKS):
        stage_proj(c, task, c["xq2"], c["xs2"], c["xrdy2"])
    gpu.barrier()
    for task in range(first_task(bid, base["qk"]), qk_tasks(s), BLOCKS):
        stage_qk(c, task)


def build_draft_entry(key: DraftEntryBuild):
    """The ``@flyc.jit`` launcher of the step's first launch.

    launch(x, out, positions, max_pos, wtab, scratch, epoch, mode, stream): ``x``:
    the block's embeddings, bf16 [S, HIDDEN]; ``out``: layer 0's bf16 [S, QKV_N] (q |
    block K | block V); ``positions``: int64 a row; ``wtab``: layer 0's ``norm2_w``,
    ``w_qkv``, ``s_qkv``, ``q_w``, ``k_w`` and ``rope`` of ``WEIGHTS``; ``scratch``:
    ``entry_scratch_bytes`` of this width, uncached; ``epoch``: ``EPOCH_WORDS``
    int32, the guard block first; ``mode``: 0 returns at once.
    """
    assert GFX942, f"minimax_m31/gfx942 builds for gfx942 (MI300X), not for {ARCH}"
    s = key.rows
    layout = entry_scratch_layout(s)
    pool_words = QKV.lds_words
    assert 4 * pool_words <= STAGE_BYTES
    bases = entry_bases(s)
    keyed = key_tuple(key, SOURCES)
    fault_site = key.fault_site if key.fault_site else None

    @fx.struct
    class Lds:
        pool: fx.Array[fx.Float32, pool_words, 16]

    @flyc.kernel(name=entry_name(key), known_block_size=[THREADS, 1, 1])
    def kentry(
        x: Int64,
        out: Int64,
        positions: Int64,
        max_pos: Int32,
        wtab: Int64,
        scratch: Int64,
        epoch: Int64,
        mode: Int32,
    ):
        _ = keyed
        with guard.scope(
            guard.Guard(
                epoch,
                fault_site=fault_site,
                fault_after=key.fault_after,
                stop=key.stop,
            )
        ):
            if mode != 0:
                bid = fx.block_idx.x
                tid = fx.thread_idx.x
                lds = fx.SharedAllocator().allocate(Lds).peek()
                ep = load32(epoch, 0, "agent")
                tag = ep + 1
                params = {
                    "x": x,
                    "out": out,
                    "positions": positions,
                    "max_pos": max_pos,
                }
                c = {
                    "key": key,
                    "S": s,
                    "bases": bases,
                    "tid": tid,
                    "lane": tid % 64,
                    "wave": tid // 64,
                    "mb": Mailbox(tag),
                    "pool": lds.pool.ptr,
                    "red": lds.pool.ptr,
                    "args": Args(params, wtab),
                }
                for region, (off, _) in layout.items():
                    c[region] = sreg(scratch, off, region)
                run_entry(c, bid)
                finish(c, epoch, ep, tag)

    @flyc.jit
    def launch(
        x: Int64,
        out: Int64,
        positions: Int64,
        max_pos: Int32,
        wtab: Int64,
        scratch: Int64,
        epoch: Int64,
        mode: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kentry(x, out, positions, max_pos, wtab, scratch, epoch, mode).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch


__all__ = [
    "EPOCH_WORDS",
    "STEP_ARGS",
    "WEIGHTS",
    "WIDTHS",
    "DraftEntryBuild",
    "DraftLayerBuild",
    "assert_resident",
    "build_draft_entry",
    "build_draft_layer",
    "entry_name",
    "entry_scratch_bytes",
    "entry_scratch_layout",
    "kernel_name",
    "scratch_bytes",
    "scratch_layout",
    "stage_bases",
    "stage_order",
]
