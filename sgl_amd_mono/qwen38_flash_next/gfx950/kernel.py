# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: B008, B023, E501, SIM102
"""Qwen3.8-Flash-Next (SGLang's Qwen4-Exp) monokernel: the decoder stack of a
speculative verify (and the MTP draft) of R requests x L tokens.

One persistent launch of 256 CTAs x 512 threads runs whole decoder layers (3 GDN +
1 QSA per launch, 13 launches a verify)::

    [prelude: embedding + n-gram history]  [PLE of layer 1]
    per layer: mix a -> GDN (in_proj -> conv + gated delta rule) | QSA (proj -> prep
      -> scores -> select -> merge select -> attention -> merge) -> out_proj
      -> mix m -> router -> gate / up -> down (+ the shared expert)
    [final mix: the model-level hyper-connection mixer]

R requests x L tokens = S rows (compile-time, S <= 32; row t = request t // L,
draft step t % L):

* FP8 attention / GDN projections (W8A8): ``mfma_scale_f32_16x16x128_f8f6f4`` on
  SGLang's AITER-shuffled FP8 weights (per-channel scales) and per-token dynamic FP8
  activations (AITER's quantization), with the S rows as MFMA N-columns in
  NCT = ceil(S / 16) column tiles that share the weight registers;
* the native block-FP8 checkpoint instead has row-major BF16 projections
  and 128x128 block-FP8 experts, with dynamic activation scales per 128 K;
* both expert formats read SGLang's AITER-shuffled FusedMoE weights in place
  (the shared expert fused at index 512);
* bf16 skinny GEMMs (``mfma_f32_16x16x32_bf16``) for the hyper-connection mixers,
  router, PLE and MTP input fusion;
* per-request state: positions / RoPE, KV locations (req_to_token row), mamba slot,
  verify-scratch row (row r of intermediate_ssm / intermediate_conv_window / PLE
  intermediate state / n-gram context);
* GDN: the gated delta rule runs each request's L tokens in order on its own
  register-resident state and writes the state / conv window after every token
  into scratch row r;
* QSA: per-row causal sparse attention inside its request (row t sees its request's
  positions <= pos_t, its own top-512 blocks); index-key ring / compression per
  request; two-level exact top-512 per row;
* MoE: per-row top-10, the union of the routed experts of all rows (+ shared) is
  computed once; only the routed (row, expert) pairs are handed to the down
  projection.

Every stage is a list of tasks; a task runs on CTA (base + t) % 256 and every CTA
walks the stages in order. There is no grid-wide barrier: dependencies only point
to earlier stages and all CTAs are co-resident, so every wait makes progress.
Stages hand values over through tagged-pair mailboxes in a global scratch buffer,
tagged ``epoch * LAUNCH_SLOTS + launch + 1``; each wait runs under the guard
(``common/guard.py``): past its deadline it stops the launch (TP 1: a failure stays
on this GPU), so no step runs on with words that never arrived.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T, as_ir_value

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    ballot,
    bf2_f32,
    bf16_pair,
)
from sgl_amd_mono.common.ops import bf16_round as bf_round
from sgl_amd_mono.common.ops import (
    butterfly,
    fp8_pack4,
)
from sgl_amd_mono.common.ops import fp8_roundtrip as _fp8_roundtrip
from sgl_amd_mono.common.ops import (
    fresh,
    global_load,
)
from sgl_amd_mono.common.ops import hw_exp as _exp
from sgl_amd_mono.common.ops import hw_rcp as _rcp
from sgl_amd_mono.common.ops import hw_rsq as _rsq
from sgl_amd_mono.common.ops import (
    load_ptr64,
)
from sgl_amd_mono.common.ops import mxfp4_to_bf16x8 as _mxfp4_to_bf16x8
from sgl_amd_mono.common.ops import rsrc as _rsrc
from sgl_amd_mono.common.ops import (
    sfresh64,
    sload64,
)
from sgl_amd_mono.common.ops import uniform as _uniform
from sgl_amd_mono.common.ops import wave_umax as _wave_umax
from sgl_amd_mono.common.ops import xred as _xred
from sgl_amd_mono.common.ops import xshfl as _xshfl
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, kernel_sources, key_tuple
from sgl_amd_mono.common.sync import CHECK_POLLS, _spin

from . import layout as LY
from .config import (
    EPS,
    FP8_BLOCK,
    GDN_DK,
    GDN_HV,
    GDN_KEY_DIM,
    GDN_QKVZ,
    GDN_VAL_DIM,
    HC,
    HC_DIM,
    HC_LOWRANK,
    HIDDEN,
    MAX_R,
    MAX_T,
    MOE_INTER,
    N_EXPERTS,
    TOPK,
    MonoBuild,
)
from .layout import scratch_layout

SOURCES = kernel_sources(__name__)

POLL_MAX = 24
NEG_INF = -3.0e38
LDS_WORDS = 40448  # 158 KB arena (gfx950: 160 KB per CU)
RED_OFF = 0  # MFMA accumulator exchange: [tile][column tile][wave][lane][4] f32


def act_stride(n):
    """LDS row stride (words) of a [T][n] bf16 activation: n/2 + 4 keeps (stride / 4) odd, so the 16 MFMA
    B-operand rows (one per token) of a ds_read_b128 land on distinct bank quads."""
    s = n // 2 + 4
    assert (s // 4) % 2 == 1, n
    return s


def act_stride8(n):
    """LDS row stride (words) of a [S][n] FP8 activation: n/4 + 4 keeps (stride / 4) odd (conflict-free B reads)."""
    s = n // 4 + 4
    assert (s // 4) % 2 == 1, n
    return s


def _ordered_i32(v):
    """Side-effecting copy with a memory clobber: memory operations are not reordered across it (bounds how far
    the scheduler hoists independent weight loads)."""
    return fx.Int32(
        llvm.InlineAsmOp(
            T.i32,
            [as_ir_value(fx.Int32(v))],
            "v_mov_b32 $0, $1",
            "=v,v,~{memory}",
            has_side_effects=True,
        ).result
    )


def _fresh_block_id(v):
    """Keep derived workgroup indices local to a stage."""
    return fx.Int32(
        llvm.InlineAsmOp(
            T.i32,
            [as_ir_value(fx.Int32(v))],
            "s_mov_b32 $0, $1",
            "=s,s",
            has_side_effects=True,
        ).result
    )


def _pin(vals, mem=False):
    """Fake use of f32 values by a side-effecting asm: the instructions producing them (MFMAs) stay before the
    next side-effecting operation (barrier) instead of being sunk past it with their operands live. mem: also a
    compiler memory barrier (later LDS / global loads are not hoisted above it)."""
    for i in range(0, len(vals), 8):
        part = vals[i : i + 8]
        llvm.InlineAsmOp(
            None,
            [as_ir_value(fx.Float32(v)) for v in part],
            "",
            ",".join(["v"] * len(part)) + (",~{memory}" if mem else ""),
            has_side_effects=True,
        )


def _log2(v):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32, "llvm.amdgcn.log.f32", [fx.Float32(v).ir_value()], [], []
        )
    )


# Batcher's odd-even merge sort of 8 elements: compare-exchange pairs (a, b), a receives the larger
_MERGE_SORT_8 = (
    (0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (1, 2), (5, 6),
    (0, 4), (1, 5), (2, 6), (3, 7), (2, 4), (3, 5), (1, 2), (3, 4), (5, 6),
)  # fmt: skip


@functools.cache
def _bitonic_pairs(n):
    """Compare-exchange pairs (a, b) of a descending bitonic sort of n = 2^k elements: a receives the larger."""
    out = []
    k = 2
    while k <= n:
        j = k // 2
        while j >= 1:
            for i in range(n):
                partner = i ^ j
                if partner > i:
                    out.append((i, partner) if (i & k) == 0 else (partner, i))
            j //= 2
        k *= 2
    return tuple(out)


@flyc.jit
def wait_pairs(load_all, pending, nw, sleep=True):
    """``common.sync._spin`` of a one-GPU launch with one load site for the first
    poll and the retries: the wave polls until none of its lanes is pending
    (``sleep``: s_sleep between polls, else s_nop)."""
    g = guard.current()
    if const_expr(g is None or g.fault_site is not None or g.has_peers or not g.stop):
        return _spin(load_all, pending)
    site = g.next_site()
    scalar_deadline, fail = g.scalar_deadline, g.fail
    t0 = fx.Int64(0)
    polls = fx.Int32(0)
    late = fx.Int32(0)
    value = fx.Vector.filled(nw, 0, fx.Int32)
    again = fx.Int32(1)
    while (again != 0) & (late == 0):
        value = load_all()
        again = (fx.Int64(rocdl.ballot(T.i64, pending(value))) != 0).select(
            fx.Int32(1), fx.Int32(0)
        )
        if again != 0:
            if const_expr(sleep):
                rocdl.s_sleep(1)
            else:
                rocdl.s_nop(0)
            polls = polls + 1
            if (polls & (CHECK_POLLS - 1)) == 0:
                now = guard.clock()
                t0 = (polls == CHECK_POLLS).select(now, t0)
                over = fx.Int32((now - t0) >> guard.TICK_SHIFT) > scalar_deadline()
                late = over.select(fx.Int32(1), fx.Int32(0))
    if late != 0:
        fail(site)
    return value


def build_qwen38_flash_next_kernel(key: MonoBuild):
    """Return the ``@flyc.jit`` launcher of one launch (``MonoBuild``): the layers
    of ``key.plan`` for R = ``key.nreq`` requests x L = ``key.ntok`` tokens. The
    pointer table has one row per layer plus a global row (and the final mixer's
    row after it in a ``final_mix`` launch)."""
    keyed = key_tuple(key, SOURCES)
    plan, nreq, ntok = key.layers, key.nreq, key.ntok
    rtt_stride, pos_stride, map_i64 = key.rtt_stride, key.pos_stride, key.map_i64
    seq_p0, ring = key.seq_p0, key.ring
    block_fp8 = key.block_fp8
    ple_first, final_mix, prelude = key.ple_first, key.final_mix, key.prelude
    eos_token_id, first_src, ssm_bf16 = key.eos_token_id, key.first_src, key.ssm_bf16
    issm_row, ple_ist_row, ictx_row = key.issm_row, key.ple_ist_row, key.ictx_row
    iconv_strides = (key.iconv.step, key.iconv.channel, key.iconv.window, key.iconv.row)
    fault_site, fault_after = key.fault_site, key.fault_after
    R, L = nreq, ntok
    mtp_index_stride = key.mtp_index_stride
    reuse_mtp_indices = mtp_index_stride != 0 and L == 1
    NT = R * L
    assert 1 <= R <= MAX_R and 1 <= NT <= MAX_T
    # A target verify of 2 MXFP4 requests (8 rows) runs its own schedule; every
    # other launch is built as before.
    # (bf16 SSM states; the conv windows of a request row packed as SGLang allocates
    # them on ROCm: step and window strides 1)
    b2_verify = (
        not block_fp8
        and L == 4
        and R == 2
        and first_src != "mtp"
        and not fault_site
        and key.plan in ("gdn", "gdn,gdn,qsa", "gdn,gdn,gdn,qsa")
        and ssm_bf16
        and key.iconv.step == key.iconv.window == 1
        and key.iconv.channel >= L + 2
        and key.iconv.channel % 2 == 0
        and key.iconv.row % 2 == 0
    )
    if b2_verify:
        assert (
            len(plan) * NT * (HIDDEN + GDN_VAL_DIM)
            <= scratch_layout(1, L, 1)[0]["L0.og"]
        )
        # One attention layer per section. Place its raw partials at the far
        # end of the first GDN layer's unused QSA prefix, clear of all tags.
        attn_partial_off = (
            scratch_layout(1, L, 1)[0]["L0.og"] - NT * 24 * LY.ATT_CHUNKS * 256 * 4
        )
        assert plan.count("qsa") <= 1
        assert len(plan) * NT * (3 * HIDDEN + GDN_VAL_DIM) <= attn_partial_off
    # A target verify of 1 MXFP4 request (4 rows) runs a schedule of its own too
    # (same layout requirements as the 2-request one).
    b1_verify = (
        not block_fp8
        and L == 4
        and R == 1
        and first_src != "mtp"
        and not fault_site
        and key.plan in ("gdn", "gdn,gdn,qsa", "gdn,gdn,gdn,qsa")
        and ssm_bf16
        and key.iconv.step == key.iconv.window == 1
        and key.iconv.channel >= L + 2
        and key.iconv.channel % 2 == 0
        and key.iconv.row % 2 == 0
    )
    n_layers = len(plan)
    regions, _ = scratch_layout(n_layers + 2, NT, R)
    if b1_verify:
        # Normalized BF16 pairs (with tags) for each mixer, including the final
        # mixer. Packed FP8 outputs and their tagged scales use a separate region.
        spare = f"L{n_layers}."
        assert (2 * n_layers + 3) * NT * HC_DIM * 4 <= (
            regions[spare + "sel"] - regions[spare + "ilog"]
        )
        assert n_layers * NT * (GDN_VAL_DIM + 8) <= (
            regions[spare + "ple_h"] - regions[spare + "ple_kv"]
        )
    G = BLOCKS
    NCT = (NT + 15) // 16  # MFMA column tiles of the S rows
    KPH = LY.kphases(NT)  # K phases of the K=2560 activation GEMMs
    KH = HIDDEN // KPH  # K elements staged per phase
    S_ACT = act_stride(KH)  # [S][2560 / KPH] activation rows
    S_A8 = act_stride8(HIDDEN)  # [S][2560] FP8 rows (fit the LDS for every S <= 32)
    # QB (8 <= S <= 16): activations staged in LDS as bf16 (raw mailbox copy, row amax reduced on the fly or from the
    # producers' partials) and quantized to FP8 per token while the MFMA B operands are built (no re-poll, no FP8
    # staging pass). S < 8: FP8 staging (one poll round); S = 32: FP8 staging (two-pass, bf16 rows do not fit the LDS)
    QB = 8 <= NT <= 16
    # GDN gated RMS norm applied in out_proj (S <= 8): the core publishes the un-normalized og with per (row, task)
    # ssq / max |og| partials; no put + poll between core tasks. S >= 16 keeps the norm in the core (neutral there).
    # (the native FP8 path takes BF16 og; the 1- and 2-request MXFP4 verifies have a GDN core and out_proj of
    # their own)
    NORM_IN_OP = NT <= 8 and not block_fp8 and not (b1_verify or b2_verify)
    # the core then writes 2 og_amax words per (row, core task); the scratch holds MAX_CORE_SPLIT per (row, head)
    assert not NORM_IN_OP or 2 * LY.core_split(NT) <= LY.MAX_CORE_SPLIT
    # OP_KS: out_proj K parts staged one after the other (og [S][6144 / OP_KS]; S = 32:
    # three parts keep the weights in registers); OG_BATCH: og polls per round
    if block_fp8:
        OP_KS = 1
        S_OG = act_stride(GDN_VAL_DIM)
        OG_BATCH = 8
    elif QB:
        OP_KS = 1 if NT <= 8 else 2
        S_OG = (
            act_stride8(GDN_VAL_DIM) if b2_verify else act_stride(GDN_VAL_DIM // OP_KS)
        )
        OG_BATCH = 12  # next to the out_proj weight vectors, no spills
    else:
        OP_KS = 1 if NT <= 16 else 3
        S_OG = act_stride8(GDN_VAL_DIM // OP_KS)
        OG_BATCH = 24 if NT <= 4 else (12 if NT <= 16 else 8)
    if b1_verify:
        # Offset consecutive four-token FP8 rows by five LDS bank quads.
        S_A8 += 16
        S_OG += 16
    # in_proj / QSA proj: activation polls per round, and weight tiles in flight
    # (issued before the activation is staged)
    A8_BATCH = 12 if QB or NT > 16 else POLL_MAX
    G8_PD = 3 if b2_verify else (2 if QB else 1)
    # branch-aligned mixer K split: 4 K slices, one 2560-wide slice a residual branch, rstd applied after the GEMV
    # (T in 4, 8, 16: a thread's quads lie in one row). Other T keep the 10 slices of 1024 (T = 32: a [32][2560]
    # Hn tile would need the whole LDS), and so do the 1- and 2-request MXFP4 verifies (their own mixers).
    MIX_BRANCH = not block_fp8 and NT in (4, 8, 16) and not (b1_verify or b2_verify)
    S_HNS = act_stride(2560 if MIX_BRANCH else 1024)  # [S][slice] Hn K-slice of a mix
    S_TACT = act_stride(HC_LOWRANK)  # [S][320]
    SG = LY.dn_sg(NT)  # expert slots per down K-group
    S_MID = act_stride(SG * MOE_INTER)  # [S][SG * 640]
    NS_MAX = LY.max_slots(NT)
    NPAIR = LY.MOE_PAIR  # (row, expert) pairs per row
    CN = LY.cnew_slots(L)
    # QSA index-chain hoist (layout.qsa_hoist; None: the plain qsa_proj order)
    # (not the 1- and 2-request MXFP4 verifies: their own QSA stage orders)
    QH = (
        LY.qsa_hoist(R, L)
        if "qsa" in plan
        and not block_fp8
        and not mtp_index_stride
        and not (b1_verify or b2_verify)
        else None
    )
    IC_STEP, IC_DIM, IC_WIN, IC_ROW = iconv_strides
    CSPLIT = LY.core_split(NT)
    C_ROWS, C_TASKS, C_RPT, C_KPT, C_RED = LY.core_geom(CSPLIT)
    RED_SLOT = WAVES * 64 * 4  # words of one (tile, column tile) accumulator slot
    KPG = LY.gu_kphases(NT)  # K phases (CTA halves) of the MoE gate/up
    S_GU = act_stride(HIDDEN // KPG)  # [S][2560 / KPG] gate/up activation rows
    GU_KT = HIDDEN // KPG // FP8_BLOCK
    DN_KT = MOE_INTER // FP8_BLOCK
    if b1_verify:
        # Pad the four-token BF16 operand rows to spread the K fragments across LDS banks.
        S_HNS += 12
        S_ACT += 12
        S_TACT += 12
    # work area above the accumulator slots of tile 0 (NCT = 1: 4 tiles)
    W0 = (4 if NCT == 1 else NCT) * RED_SLOT

    # These target temporaries share the MTP input mailbox, which verify does
    # not consume. Offsets count tagged pairs per token and each stage has its
    # own location, including the attention and MoE mixers within one layer.
    MIX_ACT_SIZE = HC_LOWRANK // 2
    ROUTE_OFF = 2 * MIX_ACT_SIZE
    RSTD_OFF = ROUTE_OFF + 2 * 16
    GATE_OFF = RSTD_OFF + 2 * HC
    PACKED_IN = ((GATE_OFF + 2 * HC + 255) // 256) * 256
    PACKED_OUT = ((PACKED_IN + HIDDEN // 4 + 1 + 255) // 256) * 256
    assert PACKED_OUT + GDN_VAL_DIM // 4 + 1 <= HC_DIM // 2

    # ---- LDS map (f32 words); stage work areas alias each other above W0
    # tail (every CTA, whole launch): batch tokens, rope positions, per-request tables, work prefix sums
    EMB_TOK = LDS_WORDS - 32  # [S] token ids (prelude / MTP launches)
    POS3 = EMB_TOK - 3 * 32  # [3][S] rope positions of the batch rows
    RQ_REQ = POS3 - 8  # [R] req pool index
    RQ_MS = RQ_REQ - 8  # [R] mamba slot
    RQ_P0 = RQ_MS - 8  # [R] position of the request's first verify token
    SC_PFX = RQ_P0 - 16  # [R + 1] prefix sums of the index-score tiles of the requests
    SL_PFX = SC_PFX - 48  # [S + 1] prefix sums of the rows' top-512 selection tasks
    ASC = SL_PFX - 32  # [S] per-token FP8 activation scale of the current GEMM
    AINV = ASC - 32  # [S] its reciprocal (448 / amax)
    TAIL_OFF = AINV
    # persistent across the MoE stages of a layer: route tables
    PERS_WORDS = NS_MAX + 512 + 2 * NT * 16 + NT + 16 + 2 * SG * NT
    PERS_OFF = TAIL_OFF - PERS_WORDS
    SLOT_E = PERS_OFF  # [NS] expert id of slot
    SLOT_OF = SLOT_E + NS_MAX  # [512] slot of expert (valid where flagged)
    FLAG = SLOT_OF  # aliases SLOT_OF before it is written: [512] flags
    TOPI = SLOT_OF + 512  # [S][16] top-10 ids (int)
    TOPW = TOPI + NT * 16  # [S][16] weights
    SHG = TOPW + NT * 16  # [S] shared gate
    NSV = SHG + NT  # [1] number of slots, [8] wave totals
    WTOT = NSV + 4
    RNK = NSV + 16  # [SG][S] down: pair rank of (group slot, row) (-1: not routed)
    SWG = RNK + SG * NT  # [SG][S] down: route weight of (group slot, row)
    assert SWG + SG * NT <= TAIL_OFF
    # mix
    MIX_RSTD = W0  # [S][4]
    MIX_HNS = MIX_RSTD + 4 * NT  # [S][S_HNS]
    MIX_TACT = MIX_HNS + NT * S_HNS  # [S][S_TACT]
    MIX_OUTS = MIX_TACT + NT * S_TACT  # [S][64]
    assert MIX_OUTS + 128 * NT + THREADS <= TAIL_OFF
    # GEMV activation
    OUTS = W0  # small per-stage outputs ([S][16] words, merge scratch) after the GEMM (ACT dead)
    ACT = W0 + 256
    assert ACT + NT * S_OG <= TAIL_OFF, "out_proj activation does not fit LDS"
    # GDN out_proj: [S][48] per (row, head) gated-RMS rstd x 448 / row amax (the og FP8 quantization factor)
    OPINV = ACT + NT * S_OG
    assert OPINV + NT * GDN_HV <= TAIL_OFF
    assert ACT + NT * S_ACT <= TAIL_OFF
    # MoE (wave-level tasks, no accumulator exchange): small outputs at 0, then the gate/up activation (live with
    # the route tables) / the staged mid of a down group
    MOE_SCALE = PERS_OFF - (NT * max(GU_KT, SG * DN_KT) if block_fp8 else 0)
    MOE_OUTS = 0  # down: routed pair list [SG S], then the group sums [S][16]
    GU_ACT = 512
    assert GU_ACT + NT * S_GU <= MOE_SCALE, (
        "gate/up activation + route tables do not fit LDS"
    )
    # GDN core
    # (the 2-request verify keeps ACT, the FP8 in_proj input, for project_ba)
    C_Q = 0 if b2_verify else W0  # [S][288] f32 conv outputs (q 128, k 128, v 32)
    C_Z = C_Q + NT * 288  # [S][32]
    C_O = C_Z + NT * 32  # [S][32]
    C_SC = C_O + NT * 32  # [S][4] beta, decay, k.q
    C_BA = C_SC + 4 * NT  # [2][2560] bf16 b/a projection rows of the head
    assert C_BA + HIDDEN <= (ACT if b2_verify else TAIL_OFF)
    # MoE down: staged mid of a slot group
    MID = 512
    assert MID + NT * S_MID <= MOE_SCALE and 16 * NT <= MID
    if b2_verify:
        # Four rank bits for each of the eight rows, indexed by expert.
        EXPERT_RANKS = PERS_OFF - N_EXPERTS
        assert NT == 8 and TOPK < 15
        assert (
            max(MID + NT * S_MID + NT * NPAIR, GU_ACT + NT * S_GU + 256 * WAVES)
            <= EXPERT_RANKS
        )
    # QSA attention (per task) / select
    ATT_OFF = W0
    ATT_KS = 132
    ATT_VS = 72
    if b1_verify:
        # V row-major, [64][ATT_V_ROW] words: the four rows of a transposed LDS
        # read lie in distinct banks
        ATT_V_ROW = 136
        ATT_KV_WORDS = max(64 * ATT_KS, 64 * ATT_V_ROW)
    else:
        ATT_KV_WORDS = max(64 * ATT_KS, 256 * ATT_VS // 2)
    # per kv head: K [64][ATT_KS] words, then V^T [256][ATT_VS] bf16
    ATT_Q_OFF = ATT_OFF + 2 * ATT_KV_WORDS
    ATT_S_OFF = ATT_Q_OFF + 2 * 16 * ATT_KS  # Q [2][16][264] bf16 (rows 12..15 zero)
    ATT_P_OFF = ATT_S_OFF + 2 * 16 * 64  # S [2][16][64] f32
    # P [2][16][72] bf16; then m[24], l[24], token flags [64]
    ATT_M_OFF = ATT_P_OFF + 2 * 16 * ATT_VS // 2
    assert ATT_M_OFF + 128 <= TAIL_OFF
    KEYS_OFF = W0
    QI_OFF = W0 + 64  # scores: [4 S][QS] words of index q rows
    PREP_OFF = W0  # prep scratch
    PREP_KEYS = W0 + 1024  # index-key ring of a request's tokens: [L][128] f32
    # inline index prep, only with the index-chain hoist (without it, at 3-8 draft decode rows, it measured slower):
    # scores' own compressed keys [R CN][64] words past the q rows
    QI_INLINE = QH is not None
    CK_OFF = QI_OFF + 4 * NT * 68
    CK_NK1 = (L + 3) // 4  # groups that can complete in L consecutive tokens
    CK_NG = R * CK_NK1
    CK_NPS = (
        CK_NG + 3
    ) // 4  # compression passes of 4 groups (one per 128-thread quarter)
    assert not QI_INLINE or CK_OFF + R * CN * 64 <= TAIL_OFF
    assert QI_OFF + 4 * NT * 68 <= TAIL_OFF and PREP_KEYS + L * 128 <= TAIL_OFF
    # the prep's index path reads its index q [L * 256] at PREP_OFF, then writes PREP_KEYS with no barrier between
    assert PREP_OFF + L * 256 <= PREP_KEYS
    if b1_verify:
        # Residual pairs for this CTA's output tile, retained across the mixer.
        LOCAL_RESID = PERS_OFF - NT * 512 - 32 * NT
        IP_LOCAL = LOCAL_RESID - 32 * NT  # four 16-row BF16 projection tiles
        QSA_MAIN_CTAS = LY.QP_RG_QKV // 4
        QSA_INDEX_CTA0 = QSA_MAIN_CTAS + LY.QP_RG - LY.QP_RG_QKV
        assert QSA_INDEX_CTA0 + R + NT <= G
        assert G % 4 == 0  # the workgroup spread at the launch start is a permutation
        MIX_PREFETCH = 14336
        IP_PREFETCH = MIX_PREFETCH + 6 * THREADS * 4
        KEY_PREFETCH = 17408
        # The cached residual is live through the projections, recurrent or
        # attention work, mixer and routed MLP of the next residual update.
        assert C_BA + HIDDEN <= IP_LOCAL
        assert (
            max(
                ATT_M_OFF + 128,
                C_BA + HIDDEN,
                MIX_OUTS + 128 * NT + THREADS,
                ACT + NT * max(S_OG, S_ACT, S_A8),
                MID + NT * S_MID,
                GU_ACT + NT * (S_GU + N_EXPERTS),
            )
            <= LOCAL_RESID
        )
        assert ACT + NT * S_ACT <= MIX_PREFETCH
        assert MIX_OUTS + 128 * NT + THREADS <= IP_PREFETCH
        assert IP_PREFETCH + 4 * THREADS * 4 <= IP_LOCAL
        assert max(PREP_KEYS + L * 128, ACT + NT * S_A8) <= KEY_PREFETCH
        assert KEY_PREFETCH + 4 * THREADS * 4 <= IP_LOCAL

    # MTP input fusion (first_src "mtp"): B rows = S normalized embedding rows + 4 S (row, branch) hidden rows,
    # staged in MF_KP K phases; E / H column tiles reduced through red slots after the last phase (B dead)
    MF_ROWS = 5 * NT
    MF_KP = 1
    while MF_ROWS * act_stride(HIDDEN // MF_KP) > 27000:
        MF_KP *= 2
    MF_KC = HIDDEN // MF_KP
    S_MF = act_stride(MF_KC)
    MF_B = 256
    MF_RS = MF_B + MF_ROWS * S_MF  # [2][S] rstd of the embedding / hidden rows
    NCTE = (NT + 15) // 16
    NCTH = (4 * NT + 15) // 16
    assert MF_RS + 2 * NT <= TAIL_OFF and (NCTE + NCTH) * RED_SLOT <= TAIL_OFF

    @fx.struct
    class Smem:
        work: fx.Array[fx.Float32, LDS_WORDS, 16]

    kernel_name = kernel_symbol(
        "qwen38_flash_next_layers",
        s=NT,
        r=R,
        p="".join(k[0] for k in plan),
        f=int(final_mix),
        b=int(ssm_bf16),
        **({"fp8": 1} if block_fp8 else {}),
    )

    @flyc.kernel(name=kernel_name, known_block_size=[THREADS, 1, 1])
    def qwen38_flash_next_kernel(
        h_in: Int64,
        h_out: Int64,
        ptab: Int64,
        scratch: Int64,
        epoch: Int64,
        launch_id: Int32,
    ):
        _ = keyed
        # every wait of this launch runs under the guard (deadline, error words);
        # TP 1: no peers, a failure stops this GPU's launch
        with guard.scope(
            guard.Guard(epoch, fault_site=fault_site or None, fault_after=fault_after)
        ):
            tid = fx.thread_idx.x
            bid = fx.block_idx.x
            if const_expr(b1_verify):
                # Spread consecutive logical tasks among physical workgroups.
                bid = ((bid % 4 + 1) % 4) * (G // 4) + bid // 4
            lane = tid % 64
            wave = tid // 64
            lds = fx.SharedAllocator().allocate(Smem).peek()
            xs = lds.work.ptr
            # bf16 view of the arena (element index = 2 * word)
            xb = fx.recast_iter(fx.BFloat16, xs)
            xi = fx.recast_iter(fx.Int32, xs)
            red = xs + RED_OFF
            v4f = fx.Vector.make_type(4, fx.Float32)

            # this launch's tag: word 0 of the guard block is the step epoch, which
            # the host bumps after a step's last launch
            step_value = _uniform(
                bo.buffer_load(_rsrc(epoch), 0, vec_width=1, dtype=T.i32)
            )
            tag = step_value * LY.LAUNCH_SLOTS + launch_id + 1

            # ---- helpers
            def ptr(layer, slot):
                if const_expr(b2_verify or b1_verify):
                    return sload64(ptab + fx.Int64(8 * (layer * LY.N_PTR + slot)))
                return load_ptr64(ptab, layer * LY.N_PTR + slot)

            def rsrc_if(addr, live, nbytes):
                """Buffer descriptor that is empty (loads return 0, no traffic) when ``live`` is false."""
                # aiter's descriptor takes an i64 byte count (every size here is < 2^31)
                return _rsrc(
                    addr, fx.Int64(fx.Int32(live.select(fx.Int32(nbytes), fx.Int32(0))))
                )

            def lds_ld(p, i):
                return fx.ptr_load(p + i)

            def lds_st(p, i, v):
                fx.ptr_store(v, p + i)

            def sigmoid(v):
                return _rcp(fx.Float32(1.0) + _exp(-v))

            def mb(layer, name):
                return scratch + fx.Int64(regions[f"L{layer}.{name}"])

            def verify_buffer(layer, offset):
                return mb(layer, "mtp_h") + fx.Int64(NT * offset * 8)

            def in_scratch(base, idx):
                # every mailbox lies in the launch's scratch: one descriptor, word offsets
                return _rsrc(scratch), fx.Int32((base - scratch) >> 2) + fx.Int32(
                    idx
                ) * 2

            def put(base_addr, i, v):
                bits = v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)
                if const_expr(b2_verify):
                    desc, offset = in_scratch(base_addr, i)
                    bo.buffer_store(
                        fx.Vector.from_elements([bits, tag], fx.Int32),
                        desc,
                        offset,
                        cache_modifier=CM_DEV,
                    )
                    return
                bo.buffer_store(
                    fx.Vector.from_elements([bits, tag], fx.Int32),
                    _rsrc(base_addr),
                    i * 2,
                    cache_modifier=CM_DEV,
                )

            def put_bf(base_addr, i, a, b):
                put(base_addr, i, bf16_pair(a, b))

            def put2(base_addr, i, a, b):
                """Pairs i, i + 1 := (a, tag), (b, tag) in one 16-byte store (polled as one 2-pair spec)."""
                bo.buffer_store(
                    fx.Vector.from_elements(
                        [a.bitcast(fx.Int32), tag, b.bitcast(fx.Int32), tag], fx.Int32
                    ),
                    _rsrc(base_addr),
                    i * 2,
                    cache_modifier=CM_DEV,
                )

            def poll(specs, batch=POLL_MAX):
                """specs = [(base_addr, pair index, npairs in {1, 2}[, ok])] -> [[Int32 bits]]. Entries with a false
                (per-lane) ok are not waited for: they read pair 0 of their mailbox and return 0."""
                if const_expr(len(specs) == 0):
                    return []
                if const_expr(len(specs) > batch):
                    return poll(specs[:batch], batch) + poll(specs[batch:], batch)
                oks = [sp[3] if len(sp) > 3 else None for sp in specs]

                def load_all():
                    words = []
                    for sp, ok in zip(specs, oks):
                        b, i, n = sp[0], sp[1], sp[2]
                        if const_expr(ok is not None):
                            i = ok.select(fx.Int32(i), fx.Int32(0))
                        if const_expr(b2_verify):
                            desc, offset = in_scratch(b, i)
                        else:
                            desc, offset = _rsrc(b), fx.Int32(i) * 2
                        w = fx.Vector(
                            bo.buffer_load(
                                desc,
                                offset,
                                vec_width=2 * n,
                                dtype=T.i32,
                                cache_modifier=CM_DEV,
                            )
                        )
                        words += [w[e] for e in range(2 * n)]
                    return fx.Vector.from_elements(words, fx.Int32)

                nw = sum(2 * sp[2] for sp in specs)
                okw = []
                for sp, ok in zip(specs, oks):
                    okw += [ok] * sp[2]

                def pending(v):
                    if const_expr((b2_verify or b1_verify) and nw > 2):
                        # Including the expected tag makes equal extrema an exact
                        # readiness test for every active pair in this lane.
                        lo = hi = tag
                        for q in range_constexpr(nw // 2):
                            stamp = v[2 * q + 1]
                            if const_expr(okw[q] is not None):
                                stamp = okw[q].select(stamp, tag)
                            lo = fx.min(lo, stamp)
                            hi = fx.max(hi, stamp)
                        return lo != hi
                    bad = None
                    for q in range_constexpr(nw // 2):
                        bq = v[2 * q + 1] != tag
                        if const_expr(okw[q] is not None):
                            bq = bq & okw[q]
                        bad = bq if bad is None else (bad | bq)
                    return bad

                # under the guard: a deadline, checked every CHECK_POLLS polls
                v = (
                    wait_pairs(load_all, pending, nw, sleep=b2_verify)
                    if b2_verify or b1_verify
                    else _spin(load_all, pending)
                )
                res, e = [], 0
                for sp, ok in zip(specs, oks):
                    vals = [v[e + 2 * q] for q in range(sp[2])]
                    if const_expr(ok is not None):
                        vals = [ok.select(x, fx.Int32(0)) for x in vals]
                    res.append(vals)
                    e += 2 * sp[2]
                return res

            def row_add(value, direction, offset):
                """Add a DPP-shifted or rotated lane of a 16-lane row."""
                bits = value.bitcast(fx.Int32)
                control = (0x120 if direction == "row_ror" else 0x100) + offset
                other = fx.Int32(
                    rocdl.update_dpp(
                        T.i32,
                        fx.Int32(0).ir_value(),
                        bits.ir_value(),
                        control,
                        15,
                        15,
                        False,
                    )
                )
                return value + other.bitcast(fx.Float32)

            def wave_sum(v):
                if const_expr(b2_verify):
                    v = butterfly(v, (32, 16))
                    # After each butterfly the two halves hold equal sums.
                    # A cyclic row shift selects the same partial as XOR.
                    for offset in (8, 4, 2, 1):
                        v = row_add(v, "row_ror", offset)
                    return v
                return butterfly(v, (32, 16, 8, 4, 2, 1))

            def block_sums(vs):
                ws = [wave_sum(v) for v in vs]
                if lane == 0:
                    for i in range_constexpr(len(vs)):
                        lds_st(red, i * WAVES + wave, ws[i])
                gpu.barrier()
                tots = []
                for i in range_constexpr(len(vs)):
                    t = lds_ld(red, i * WAVES)
                    for w in range_constexpr(1, WAVES):
                        t = t + lds_ld(red, i * WAVES + w)
                    tots.append(t)
                gpu.barrier()
                return tots

            def block_sums_many(vs, chunk=64):
                """block_sums over long lists, in chunks that fit the reduction area."""
                out = []
                for c0 in range_constexpr(0, len(vs), chunk):
                    out += block_sums(vs[c0 : c0 + chunk])
                return out

            # ---- MFMA skinny-GEMM machinery (tokens = N columns)
            def tcol(ct):
                """Row of this lane's MFMA B / C column in column tile ct (clamped: columns >= S duplicate the last row)."""
                return fx.min(lane % 16 + 16 * ct, NT - 1)

            def bcol(act_off, stride, k_word):
                """-> (ct -> LDS word of this lane's B operand (8 bf16) for the K chunk at k_word of [S][..] rows)."""
                return lambda ct: (
                    act_off + tcol(ct) * stride + k_word + (lane // 16) * 4
                )

            def unit_bf16(
                w_rsrc, rg, kc, NKC, b_word, coef=None, subs=(0, 1), row_major=False
            ):
                """16 rows x 64 K (chunk kc; subs: its 32-K halves to use)."""

                def word(sp):
                    if const_expr(row_major):
                        return (((rg * 16 + lane % 16) * NKC + kc) * 2 + sp) * 16 + (
                            lane // 16
                        ) * 4
                    return (((rg * NKC + kc) * 2 + sp) * 64 + lane) * 4

                wv = [
                    (
                        sp,
                        fx.Vector(
                            bo.buffer_load(
                                w_rsrc,
                                word(sp),
                                vec_width=4,
                                dtype=T.i32,
                                **(
                                    {"cache_modifier": CM_NT}
                                    if b2_verify or b1_verify
                                    else {}
                                ),
                            )
                        ),
                    )
                    for sp in subs
                ]
                return ("bf16", wv, coef, b_word, None)

            def unit_f8(w_rsrc, rg, kc, NKC, b_word, coef=None, q=False, qinv=None):
                """16 rows x 128 K (chunk kc of NKC) of a k128-packed FP8 weight (two 1 KB halves). q: the activation is
                bf16 in LDS (b_word from bcolq), quantized when the B operand is built with AINV of the lane's row, or
                with qinv(ct), the LDS word of a per-unit factor, if given."""
                # SGLang's AITER layout (shuffle_weight (16, 16) of the FP8 [N, K] weight): the (rg, kc) tile is 2 KB at
                # word (rg NKC + kc) 512, lane (r, g) half h holds K 128 kc + 32 g + 16 h .. +16 at word (2 g + h) 64 + 4 r
                wv = [
                    fx.Vector(
                        bo.buffer_load(
                            w_rsrc,
                            (rg * NKC + kc) * 512
                            + ((lane // 16) * 2 + h) * 64
                            + (lane % 16) * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_NT,
                        )
                    )
                    for h in range(2)
                ]
                return ("f8q" if q else "f8", wv, coef, b_word, qinv)

            def bcolq(act_off, stride, k_word):
                """-> (ct -> LDS word of this lane's 32 bf16 activation values for the 128-K chunk at k_word (bf16 words))."""
                return lambda ct: (
                    act_off + tcol(ct) * stride + k_word + (lane // 16) * 16
                )

            def bcol8(act_off, stride, k_word):
                """-> (ct -> LDS word of this lane's 32 FP8 activation bytes for the 128-K chunk at k_word of [S][..] rows)."""
                return lambda ct: (
                    act_off + tcol(ct) * stride + k_word + (lane // 16) * 8
                )

            def mxfp4a_sdw(s_rsrc, rg, d, K):
                """The lane's scale dword of 8-group block d (128-K chunks 2 d, 2 d + 1) of row tile rg: bytes
                (kc % 2) * 2 + rg % 2."""
                D = (K // 32 + 7) // 8
                return fx.Int32(
                    bo.buffer_load(
                        s_rsrc,
                        ((((rg // 2) * D + d) * 4 + lane // 16) * 16 + lane % 16),
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )

            def unit_mxfp4a(
                w_rsrc,
                s_rsrc,
                rg,
                kc,
                K,
                b_word,
                coef=None,
                sdw=None,
                raw=None,
                transposed=False,
            ):
                """16 rows x 128 K (chunk kc) of an expert matrix in SGLang's AITER MXFP4 layout. Weights
                (shuffle_weight (16, 16)): the tile's 1 KB is contiguous, lane l = row l % 16, K [32 (l / 16), +32) as 4
                words of 8 values; the MFMA K32 step s takes word s, so step s / lane group j covers K 32 j + 8 s + e (the
                B operand from bcolq, + 4 words per step). Scales (e8m0_shuffle, 32-row x 8-group blocks, byte
                ((((a D + kc / 2) 4 + j) 16 + c) 2 + kc % 2) 2 + b for expert row 32 a + 16 b + c, group 4 kc + j): one
                scale per lane and chunk (group 4 kc + j)."""
                if const_expr(raw is None):
                    raw = fx.Vector(
                        bo.buffer_load(
                            w_rsrc,
                            ((rg * (K // 128) + kc) * 64 + lane) * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_NT,
                        )
                    )
                D = (K // 32 + 7) // 8
                dw = (((rg // 2) * D + kc // 2) * 4 + lane // 16) * 16 + lane % 16
                # sdw: the dword preloaded by the task (mxfp4a_sdw)
                if const_expr(sdw is None):
                    sdw = fx.Int32(
                        bo.buffer_load(
                            s_rsrc,
                            dw,
                            vec_width=1,
                            dtype=T.i32,
                            cache_modifier=CM_NT,
                        )
                    )
                sw = sdw.shrui(
                    fx.Int32(8) * (fx.Int32(2) * (fx.Int32(kc) % 2) + fx.Int32(rg) % 2)
                )
                return (
                    "transposed_dn" if transposed else "mxfp4a",
                    (raw, sw),
                    coef,
                    b_word,
                    None,
                )

            def mma_units(acc, units, nct=NCT):
                """acc: nct x 4 f32 (column tile major); every unit's weights feed the MFMAs of all column tiles."""
                acc = list(acc)
                invs = None
                if const_expr(any(u[0] == "f8q" for u in units)):
                    invs = [lds_ld(xs, AINV + tcol(ct)) for ct in range(nct)]
                for fmt, wv, coef, bw, qinv in units:
                    # 16 x 128 FP8 weight tile x 128 x 16 FP8 activation (W8A8)
                    if const_expr(fmt in ("f8", "f8q")):
                        a8 = fx.Vector.from_elements(
                            [wv[h][e] for h in range(2) for e in range(4)], fx.Int32
                        )
                        for ct in range_constexpr(nct):
                            cf = coef(ct) if const_expr(callable(coef)) else coef
                            if const_expr(fmt == "f8"):
                                bv = [
                                    fx.Vector(
                                        fx.ptr_load(
                                            xs + (bw(ct) + 4 * h), result_type=v4f
                                        )
                                    ).bitcast(fx.Int32)
                                    for h in range(2)
                                ]
                                b8 = fx.Vector.from_elements(
                                    [bv[h][e] for h in range(2) for e in range(4)],
                                    fx.Int32,
                                )
                            else:  # 32 bf16 (16 words) -> per-token FP8 (AITER: cvt(x * (1 / (amax / 448))))
                                bv = [
                                    fx.Vector(
                                        fx.ptr_load(
                                            xs + (bw(ct) + 4 * h), result_type=v4f
                                        )
                                    ).bitcast(fx.Int32)
                                    for h in range(4)
                                ]
                                inv = invs[ct] if qinv is None else lds_ld(xs, qinv(ct))
                                words = []
                                for j in range_constexpr(8):
                                    l0, h0 = bf2_f32(bv[j // 2][(j % 2) * 2])
                                    l1, h1 = bf2_f32(bv[j // 2][(j % 2) * 2 + 1])
                                    w01 = fx.Int32(
                                        rocdl.cvt_pk_fp8_f32(
                                            T.i32,
                                            l0 * inv,
                                            h0 * inv,
                                            fx.Int32(0),
                                            False,
                                        )
                                    )
                                    words.append(
                                        fx.Int32(
                                            rocdl.cvt_pk_fp8_f32(
                                                T.i32, l1 * inv, h1 * inv, w01, True
                                            )
                                        )
                                    )
                                b8 = fx.Vector.from_elements(words, fx.Int32)
                            # E8M0 1.0: per-channel / per-token scales are applied to the outputs
                            one = fx.Int32(127)
                            c = fx.Vector(
                                rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                                    T.vec(4, T.f32),
                                    [
                                        a8,
                                        b8,
                                        fx.Vector.filled(4, 0.0, fx.Float32),
                                        0,
                                        0,
                                        0,
                                        one,
                                        0,
                                        one,
                                    ],
                                )
                            )
                            for e in range_constexpr(4):
                                if const_expr(cf is None):
                                    acc[ct * 4 + e] = acc[ct * 4 + e] + c[e]
                                else:
                                    acc[ct * 4 + e] = acc[ct * 4 + e] + c[e] * cf
                    else:
                        if const_expr(fmt == "bf16"):
                            av = [(sp, w.bitcast(fx.BFloat16)) for sp, w in wv]
                        else:  # mxfp4a: one scale per lane (group 4 kc + lane / 16)
                            raw, packed = wv
                            av = []
                            sc = ((packed & fx.Int32(0xFF)) << fx.Int32(23)).bitcast(
                                fx.Float32
                            )
                            for sp in range_constexpr(4):
                                av.append((sp, _mxfp4_to_bf16x8(raw[sp], sc)))
                        # words between the B operands of K32 steps
                        BSTEP = 16 if fmt == "bf16" else 4
                        for ct in range_constexpr(nct):
                            # per-lane factor (e.g. per-row rstd)
                            cf = coef(ct) if const_expr(callable(coef)) else coef
                            c = fx.Vector.filled(4, 0.0, fx.Float32)
                            for sp, a in av:
                                b = fx.ptr_load(
                                    xs + (bw(ct) + sp * BSTEP), result_type=v4f
                                ).bitcast(fx.BFloat16)
                                c = fx.Vector(
                                    rocdl.mfma_f32_16x16x32_bf16(
                                        T.vec(4, T.f32),
                                        [b, a, c]
                                        if fmt == "transposed_dn"
                                        else [a, b, c],
                                    )
                                )
                            if const_expr(
                                b2_verify and fmt in ("mxfp4a", "transposed_dn")
                            ):
                                # The MFMA returns four independent FP32 rows. Keep
                                # the vector intact when accumulating consecutive K blocks.
                                accum = fx.Vector.from_elements(
                                    acc[ct * 4 : ct * 4 + 4], fx.Float32
                                )
                                if const_expr(fmt == "transposed_dn"):
                                    accum = accum + c * fx.Vector.from_elements(
                                        cf, fx.Float32
                                    )
                                elif const_expr(cf is None):
                                    accum = accum + c
                                else:
                                    accum = accum + c * fx.Vector.from_elements(
                                        [cf] * 4, fx.Float32
                                    )
                                for e in range_constexpr(4):
                                    acc[ct * 4 + e] = accum[e]
                            else:
                                for e in range_constexpr(4):
                                    if const_expr(fmt == "transposed_dn"):
                                        acc[ct * 4 + e] = acc[ct * 4 + e] + c[e] * cf[e]
                                    elif const_expr(cf is None):
                                        acc[ct * 4 + e] = acc[ct * 4 + e] + c[e]
                                    else:
                                        acc[ct * 4 + e] = acc[ct * 4 + e] + c[e] * cf
                return acc

            def zero_acc():
                return [fx.Float32(0.0)] * (4 * NCT)

            def store_acc(acc, tile=0):
                if const_expr(b1_verify):
                    store_four_rows_b1(acc, tile * WAVES + wave)
                    return
                for ct in range_constexpr(NCT):
                    fx.ptr_store(
                        fx.Vector.from_elements(acc[4 * ct : 4 * ct + 4], fx.Float32),
                        red + (((tile * NCT + ct) * WAVES + wave) * 64 + lane) * 4,
                    )

            def red_rows(w0, nw, r, t, tile=0):
                """Row r (0..15), batch row (column) t of the summed MFMA tiles of waves [w0, w0 + nw)."""
                tot = fx.Float32(0.0)
                if const_expr(b1_verify):
                    base = (tile * WAVES + w0) * 64 + t * 16 + r
                    for j in range_constexpr(nw):
                        tot = tot + lds_ld(red, base + j * 64)
                    return tot
                base = (
                    tile * NCT * RED_SLOT
                    + (t // 16) * RED_SLOT
                    + 16 * (r // 4) * 4
                    + (t % 16) * 4
                    + r % 4
                )
                for j in range_constexpr(nw):
                    tot = tot + lds_ld(red, base + (w0 + j) * 256)
                return tot

            def gemm_tile(units, tile=0):
                store_acc(mma_units(zero_acc(), units), tile)

            # ---- activation staging
            def stage_bf16_mb(
                base_addr,
                n_elems,
                act_off,
                stride,
                batch=POLL_MAX,
                row_elems=None,
                elem0=0,
                synchronize=True,
            ):
                """LDS bf16 [S][n_elems] (row stride words) := elements [elem0, elem0 + n_elems) of the packed bf16
                mailbox [S][row_elems]; poll rounds of `batch` 16-byte polls per thread (4 VGPRs each, live next to
                any prefetched weights), each round stored before the next is issued (synchronize: then a barrier)."""
                row_elems = n_elems if row_elems is None else row_elems
                nq = n_elems // 4  # 16-byte polls per row
                tot = NT * nq
                full = tot // THREADS
                for i0 in range_constexpr(0, full, batch):
                    qs = [tid + i * THREADS for i in range(i0, min(i0 + batch, full))]
                    vals = poll(
                        [
                            (
                                base_addr,
                                (q // nq) * (row_elems // 2)
                                + elem0 // 2
                                + (q % nq) * 2,
                                2,
                            )
                            for q in qs
                        ],
                        batch,
                    )
                    for i in range_constexpr(len(qs)):
                        q = qs[i]
                        w = act_off + (q // nq) * stride + (q % nq) * 2
                        lds_st(xi, w, vals[i][0])
                        lds_st(xi, w + 1, vals[i][1])
                if const_expr(tot % THREADS):
                    q = tid + full * THREADS
                    if q < tot:
                        v = poll(
                            [
                                (
                                    base_addr,
                                    (q // nq) * (row_elems // 2)
                                    + elem0 // 2
                                    + (q % nq) * 2,
                                    2,
                                )
                            ]
                        )[0]
                        w = act_off + (q // nq) * stride + (q % nq) * 2
                        lds_st(xi, w, v[0])
                        lds_st(xi, w + 1, v[1])
                if const_expr(synchronize):
                    gpu.barrier()

            def stage_bf16_global(
                addr, n_elems, act_off, stride, row_elems=None, elem0=0
            ):
                """LDS bf16 [S][n_elems] := elements [elem0, elem0 + n_elems) of plain global bf16 [S][row_elems]."""
                row_elems = n_elems if row_elems is None else row_elems
                nq = n_elems // 4
                tot = NT * nq
                r = _rsrc(addr)
                for i in range_constexpr((tot + THREADS - 1) // THREADS):
                    q = fx.min(tid + i * THREADS, tot - 1)
                    w = fx.Vector(
                        bo.buffer_load(
                            r,
                            (q // nq) * (row_elems // 2) + elem0 // 2 + (q % nq) * 2,
                            vec_width=2,
                            dtype=T.i32,
                        )
                    )
                    o = act_off + (q // nq) * stride + (q % nq) * 2
                    lds_st(xi, o, w[0])
                    lds_st(xi, o + 1, w[1])
                gpu.barrier()

            # ---- residual-stream sources
            # src = (kind, addr, ssq_kind, ssq_addr, nparts): kind "global" (bf16 [T][HC_DIM]), "mb" (pairs),
            # "embed" (token embedding rows, 4 identical branches; tokens in LDS EMB_TOK)

            def h_words(src, t, word_idx):
                """[(t, w) for w in word_idx] -> Int32 bf16 pairs of H (one batched poll for mailboxes)."""
                kind, addr = src[0], src[1]
                if const_expr(kind == "embed"):
                    out = []
                    for w in word_idx:
                        tok = lds_ld(xi, EMB_TOK + t)
                        row = addr + fx.Int64(tok) * (HIDDEN * 2)
                        out.append(
                            fx.Int32(
                                bo.buffer_load(
                                    _rsrc(row),
                                    w % (HIDDEN // 2),
                                    vec_width=1,
                                    dtype=T.i32,
                                )
                            )
                        )
                    return out
                if const_expr(kind == "global"):
                    r = _rsrc(addr)
                    return [
                        fx.Int32(
                            bo.buffer_load(
                                r, t * (HC_DIM // 2) + w, vec_width=1, dtype=T.i32
                            )
                        )
                        for w in word_idx
                    ]
                return [
                    v[0]
                    for v in poll([(addr, t * (HC_DIM // 2) + w, 1) for w in word_idx])
                ]

            def h_quads(src, tq):
                """[(t, q)] -> f32 x4 of H elements 4q..4q+3 of token t."""
                kind, addr = src[0], src[1]
                if const_expr(kind == "embed"):
                    ws = []
                    for t, q in tq:
                        tok = lds_ld(xi, EMB_TOK + t)
                        row = addr + fx.Int64(tok) * (HIDDEN * 2)
                        ws.append(
                            fx.Vector(
                                bo.buffer_load(
                                    _rsrc(row),
                                    (q % (HIDDEN // 4)) * 2,
                                    vec_width=2,
                                    dtype=T.i32,
                                )
                            )
                        )
                elif const_expr(kind == "global"):
                    r = _rsrc(addr)
                    ws = [
                        fx.Vector(
                            bo.buffer_load(
                                r, t * (HC_DIM // 2) + q * 2, vec_width=2, dtype=T.i32
                            )
                        )
                        for t, q in tq
                    ]
                else:
                    ws = [
                        fx.Vector.from_elements(v, fx.Int32)
                        for v in poll(
                            [(addr, t * (HC_DIM // 2) + q * 2, 2) for t, q in tq]
                        )
                    ]
                return [w.bitcast(fx.BFloat16).to(fx.Float32) for w in ws]

            def embed_rstd(src):
                """LDS MIX_RSTD[t][b] = rsqrt(mean(H[t, branch b]^2) + eps) of an "embed" source (every CTA): one
                embedding row per token, identical for the 4 branches."""
                NQ = HIDDEN // 4
                vals = []
                for t in range_constexpr(NT):
                    acc = fx.Float32(0.0)
                    for i in range_constexpr((NQ + THREADS - 1) // THREADS):
                        q = tid + i * THREADS
                        hv = h_quads(src, [(t, fx.min(q, NQ - 1))])[0]
                        s = (
                            hv[0] * hv[0]
                            + hv[1] * hv[1]
                            + hv[2] * hv[2]
                            + hv[3] * hv[3]
                        )
                        acc = acc + (q < NQ).select(s, fx.Float32(0.0))
                    vals.append(acc)
                tots = block_sums_many(vals)
                if tid < 4 * NT:
                    tsel = tots[0]
                    for t in range_constexpr(1, NT):
                        tsel = (tid // 4 == t).select(tots[t], tsel)
                    lds_st(xs, MIX_RSTD + tid, _rsq(tsel * (1.0 / HIDDEN) + EPS))
                gpu.barrier()

            def hn_value(t, k, hv, wn):
                """bf16(Hn[t, k]) from H value hv and norm weight wn."""
                r = lds_ld(xs, MIX_RSTD + t * 4 + k // HIDDEN)
                return bf_round(hv * r * (fx.Float32(1.0) + wn))

            def placed(base):
                """Task index of this CTA in a stage placed at CTA ``base`` (task k on CTA (base + k) % G)."""
                base = base % G
                if const_expr(base == 0):
                    return bid
                return (bid + (G - base)) % G

            def mix_branch(src):
                """The mix of residual source src runs the branch-aligned K split (MIX_BRANCH builds, mailbox / global
                sources; the prelude's embedding sources keep the 10 slices)."""
                return MIX_BRANCH and src[0] in ("mb", "global")

            def mix_ks(src):
                return LY.MIX_BRANCH_KSPLIT if mix_branch(src) else LY.MIX_KSPLIT

            # ---- hyper-connection mix
            def norm_rows(layer, hc):
                mix = 2 * layer + (1 if hc == "m" else 0)
                assert (2 * (n_layers + 1) + 1) * (HC_DIM // 2) <= LY.MAX_BLOCKS
                return mb(n_layers, "ilog") + fx.Int64(mix * NT * (HC_DIM // 2) * 8)

            def publish_hn(layer, hc, src, p_norm):
                # Forty CTAs each normalize 256 features across all tokens.
                # A wave reduces one branch with the original butterfly order.
                stripe = bid - (G - HC_DIM // 256)
                branch = stripe // (HIDDEN // 256)
                word = stripe * 128 + tid % 128
                _, haddr, skind, saddr, npart = src
                weights = fx.Int32(
                    bo.buffer_load(
                        _rsrc(ptr(layer, p_norm)), word, vec_width=1, dtype=T.i32
                    )
                )
                w0, w1 = bf2_f32(weights)
                if const_expr(skind == "mb"):
                    nsum = (npart + 63) // 64
                    parts = []
                    for start in range_constexpr(0, NT, THREADS // 128):
                        row = start + tid // 128
                        parts += [
                            (
                                saddr,
                                (row * HC + branch) * npart
                                + fx.min(lane + i, npart - 1),
                                1,
                            )
                            for i in range(0, npart, 64)
                        ]
                        parts.append((haddr, row * (HC_DIM // 2) + word, 1))
                    values = poll(parts)
                for base in range_constexpr(0, NT, THREADS // 128):
                    t = base + tid // 128
                    si = [
                        (t * HC + branch) * npart + fx.min(lane + i, npart - 1)
                        for i in range(0, npart, 64)
                    ]
                    if const_expr(skind == "mb"):
                        off = base // (THREADS // 128) * (nsum + 1)
                        ready = values[off : off + nsum + 1]
                        terms = [v[0].bitcast(fx.Float32) for v in ready[:-1]]
                        h0, h1 = bf2_f32(ready[-1][0])
                    else:
                        terms = [
                            fx.Float32(
                                bo.buffer_load(
                                    _rsrc(saddr), j, vec_width=1, dtype=T.f32
                                )
                            )
                            for j in si
                        ]
                        h0, h1 = bf2_f32(h_words(src, t, [word])[0])
                    ss = fx.Float32(0.0)
                    for i in range_constexpr(len(terms)):
                        ss = ss + (lane + 64 * i < npart).select(
                            terms[i], fx.Float32(0.0)
                        )
                    inv = _rsq(wave_sum(ss) * (1.0 / HIDDEN) + EPS)
                    put_bf(
                        norm_rows(layer, hc),
                        t * (HC_DIM // 2) + word,
                        h0 * inv * (fx.Float32(1.0) + w0),
                        h1 * inv * (fx.Float32(1.0) + w1),
                    )

            def stage_mix(layer, hc, src, p_norm, p_down, p_up, x_out=None, *, base):
                """x[t] = mean_b sigmoid(W_up silu(W_down Hn[t] / HC))_b * Hn[t]_b -> mailbox mixx [T][2560];
                combine-gate partials (per K-slice; the gate's rows are the last tile of the down weight) -> injp.
                Down tasks start at CTA ``base``, up tasks right after the down tasks (the
                2-request verify: both at CTA 0, the normalized rows on the last CTAs)."""
                shared_hn = b2_verify and src[0] != "embed" and n_layers <= 4
                if const_expr(shared_hn):
                    if bid >= G - HC_DIM // 256:
                        publish_hn(layer, hc, src, p_norm)
                up_src = ("mb", norm_rows(layer, hc)) if shared_hn else src
                NKC_D = HC_DIM // 64
                BR = mix_branch(src)
                MKS = mix_ks(src)
                MDT = LY.mix_down_tasks(BR)
                CPT = NKC_D // MKS  # 16 chunks = 1024 K per slice (BR: 40 = one branch)
                CPW = CPT // WAVES
                SLICE_Q = CPT * 16  # quads of a slice row
                dtask = bid if b2_verify else placed(base)
                is_dn = dtask < MDT
                r_wd = _rsrc(ptr(layer, p_down))
                rg_d = fx.min(dtask, MDT - 1) // MKS
                ks_d = fx.min(dtask, MDT - 1) % MKS
                k0 = ks_d * (CPT * 64)
                dunits = [
                    unit_bf16(
                        r_wd,
                        rg_d,
                        ks_d * CPT + wave * CPW + c,
                        NKC_D,
                        bcol(MIX_HNS, S_HNS, (wave * CPW + c) * 32),
                    )
                    for c in range(CPW)
                ]
                r_wn = _rsrc(ptr(layer, p_norm))
                mixd = mb(layer, hc + ".mixd")
                mixx = mb(layer, hc + ".mixx")

                def br_rstd(t):
                    """BR: rstd of row t's branch ks_d from the down CTA's wave partials (wave order)."""
                    ss = lds_ld(xs, MIX_OUTS + t * WPT)
                    for w_ in range_constexpr(1, WPT):
                        ss = ss + lds_ld(xs, MIX_OUTS + t * WPT + w_)
                    return _rsq(ss * (1.0 / HIDDEN) + EPS)

                # quads of the Hn K-slice [k0, k0 + 64 CPT) of all tokens
                NQ = SLICE_Q * NT
                NIQ = (NQ + THREADS - 1) // THREADS
                hitems = []
                # BR: a thread's quads all lie in row bt (THREADS / T threads a row, whole waves)
                TPT = THREADS // NT
                # wave partials of a row (T = 16: half a wave a row, one partial)
                WPT = max(TPT // 64, 1)
                if const_expr(BR):
                    assert (TPT % 64 == 0 or TPT == 32) and SLICE_Q % TPT == 0
                    NIQ = SLICE_Q // TPT
                    bt = tid // TPT
                    hitems = [(bt, tid % TPT + TPT * i) for i in range(NIQ)]
                for i in range_constexpr(0 if BR else NIQ):
                    # affine in i: the poll addresses share base registers
                    if const_expr(NQ % THREADS == 0):
                        hitems.append(
                            (tid // SLICE_Q + (THREADS // SLICE_Q) * i, tid % SLICE_Q)
                        )
                    else:
                        q = fx.min(tid + i * THREADS, NQ - 1)
                        hitems.append((q // SLICE_Q, q % SLICE_Q))
                # BR at T = 16 (20 quads a thread): rounds of MIX_BR_ROUND quads, the norm weights loaded with their
                # round (one batch of 20 spilled VGPRs)
                MIX_BR_ROUND = 5
                BRQ = MIX_BR_ROUND if NT == 16 else NIQ
                assert not BR or NT == 16 or NIQ <= 2 * MIX_BR_ROUND
                if const_expr(shared_hn):
                    if is_dn:
                        addr = norm_rows(layer, hc)
                        vals = poll(
                            [
                                (addr, t * (HC_DIM // 2) + (k0 // 4 + j) * 2, 2)
                                for t, j in hitems
                            ]
                        )
                        for i in range_constexpr(NIQ):
                            t, j = hitems[i]
                            fx.ptr_store(
                                fx.Vector.from_elements(vals[i], fx.Int32),
                                xi + MIX_HNS + t * S_HNS + j * 2,
                            )
                else:
                    # BR: no rstd before the GEMV. The down CTA holds its whole branch: the sum of squares of each
                    # row's branch, reduced over the CTA (fixed order), scales the GEMV output (rstd is a per-(t,
                    # branch) scalar and the GEMV linear); only down CTAs read H (below)
                    if const_expr(src[0] == "embed"):  # never BR (mix_branch)
                        embed_rstd(src)
                        hvs = h_quads(src, [(t, k0 // 4 + j) for t, j in hitems])
                    elif const_expr(b2_verify):
                        _, haddr, skind, saddr, npart = src
                        # Reduce each residual stream once on a spare CTA. The lane
                        # partials and the butterfly use the same order as the tiles.
                        rs_base = verify_buffer(
                            layer, RSTD_OFF + (HC if hc == "m" else 0)
                        )
                        if bid >= G - NT:
                            token = bid - (G - NT)
                            if wave < HC:
                                stream_idx = token * HC + wave
                                nvec = (npart + 63) // 64
                                idxs = [
                                    stream_idx * npart
                                    + fx.min(lane + i * 64, npart - 1)
                                    for i in range(nvec)
                                ]
                                if const_expr(skind == "mb"):
                                    terms = [
                                        v[0].bitcast(fx.Float32)
                                        for v in poll([(saddr, idx, 1) for idx in idxs])
                                    ]
                                else:
                                    terms = [
                                        fx.Float32(
                                            bo.buffer_load(
                                                _rsrc(saddr),
                                                idx,
                                                vec_width=1,
                                                dtype=T.f32,
                                            )
                                        )
                                        for idx in idxs
                                    ]
                                partial = fx.Float32(0.0)
                                for i in range_constexpr(nvec):
                                    partial = partial + (lane + i * 64 < npart).select(
                                        terms[i], fx.Float32(0.0)
                                    )
                                total_ssq = wave_sum(partial)
                                if lane == 0:
                                    put(
                                        rs_base,
                                        stream_idx,
                                        _rsq(total_ssq * (1.0 / HIDDEN) + EPS),
                                    )
                        if const_expr(src[0] == "mb"):
                            values = poll(
                                [(rs_base, fx.min(tid, NT * HC - 1), 1)]
                                + [
                                    (haddr, t * (HC_DIM // 2) + (k0 // 4 + j) * 2, 2)
                                    for t, j in hitems
                                ]
                            )
                            hvs = [
                                fx.Vector.from_elements(v, fx.Int32) for v in values[1:]
                            ]
                            rsword = values[0][0]
                        else:
                            hvs = h_quads(src, [(t, k0 // 4 + j) for t, j in hitems])
                            rsword = poll([(rs_base, fx.min(tid, NT * HC - 1), 1)])[0][
                                0
                            ]
                        if tid < NT * HC:
                            lds_st(xi, MIX_RSTD + tid, rsword)
                        gpu.barrier()
                    elif const_expr(not BR):
                        # one poll round: this wave's sum-of-squares partials (rstd of its (t, b) combos) + the H quads
                        _, haddr, skind, saddr, npart = src
                        NC = 4 * NT
                        NPL = (npart + 63) // 64
                        combos = [c0 + wave for c0 in range(0, NC, WAVES)]
                        sidx = [
                            (c if c0_ + WAVES <= NC else fx.min(c, NC - 1)) * npart
                            + (
                                lane + 64 * i
                                if 64 * i + 64 <= npart
                                else fx.min(lane + 64 * i, npart - 1)
                            )
                            for c0_, c in zip(range(0, NC, WAVES), combos)
                            for i in range(NPL)
                        ]
                        hspecs = [(t, k0 // 4 + j) for t, j in hitems]
                        if const_expr(skind == "mb" and src[0] == "mb"):
                            got = poll(
                                [(saddr, j_, 1) for j_ in sidx]
                                + [
                                    (haddr, t * (HC_DIM // 2) + q * 2, 2)
                                    for t, q in hspecs
                                ],
                                32,
                            )
                            svals = [
                                g_[0].bitcast(fx.Float32) for g_ in got[: len(sidx)]
                            ]
                            hvs = [
                                fx.Vector.from_elements(g_, fx.Int32)
                                for g_ in got[len(sidx) :]
                            ]  # bf16, widened at use
                        else:
                            if const_expr(skind == "global"):
                                r_ss = _rsrc(saddr)
                                svals = [
                                    fx.Int32(
                                        bo.buffer_load(
                                            r_ss, j_, vec_width=1, dtype=T.i32
                                        )
                                    ).bitcast(fx.Float32)
                                    for j_ in sidx
                                ]
                            else:
                                svals = [
                                    g_[0].bitcast(fx.Float32)
                                    for g_ in poll([(saddr, j_, 1) for j_ in sidx])
                                ]
                            hvs = h_quads(src, hspecs)
                        for ci in range_constexpr(len(combos)):
                            acc = fx.Float32(0.0)
                            for i in range_constexpr(NPL):
                                acc = acc + (lane + 64 * i < npart).select(
                                    svals[ci * NPL + i], fx.Float32(0.0)
                                )
                            tot = wave_sum(acc)
                            if (lane == 0) & (combos[ci] < NC):
                                lds_st(
                                    xs,
                                    MIX_RSTD + combos[ci],
                                    _rsq(tot * (1.0 / HIDDEN) + EPS),
                                )
                        gpu.barrier()
                if is_dn:
                    if const_expr(BR):
                        sst = fx.Float32(0.0)
                        for r0 in range_constexpr(0, NIQ, BRQ):
                            its = hitems[r0 : r0 + BRQ]
                            br_specs = [(t, k0 // 4 + j) for t, j in its]
                            wvr = [
                                bo.buffer_load(
                                    r_wn,
                                    (k0 + 4 * j) // 2,
                                    vec_width=2,
                                    dtype=T.i32,
                                )
                                for _, j in its
                            ]
                            if const_expr(src[0] == "mb"):
                                br_hv = [
                                    fx.Vector.from_elements(g_, fx.Int32)
                                    .bitcast(fx.BFloat16)
                                    .to(fx.Float32)
                                    for g_ in poll(
                                        [
                                            (src[1], t * (HC_DIM // 2) + q * 2, 2)
                                            for t, q in br_specs
                                        ]
                                    )
                                ]
                            else:
                                br_hv = h_quads(src, br_specs)
                            for n_ in range_constexpr(len(its)):
                                t, j = its[n_]
                                hq = br_hv[n_]
                                # sum of squares of row bt's branch (thread order, then the wave / half-wave butterfly)
                                sst = sst + (
                                    hq[0] * hq[0]
                                    + hq[1] * hq[1]
                                    + hq[2] * hq[2]
                                    + hq[3] * hq[3]
                                )
                                wv = (
                                    fx.Vector(wvr[n_])
                                    .bitcast(fx.BFloat16)
                                    .to(fx.Float32)
                                )
                                o = [
                                    bf_round(hq[e] * (fx.Float32(1.0) + wv[e]))
                                    for e in range(4)
                                ]
                                lds_st(
                                    xs,
                                    MIX_HNS + t * S_HNS + j * 2,
                                    bf16_pair(o[0], o[1]),
                                )
                                lds_st(
                                    xs,
                                    MIX_HNS + t * S_HNS + j * 2 + 1,
                                    bf16_pair(o[2], o[3]),
                                )
                        if const_expr(TPT >= 64):
                            ws_ = wave_sum(sst)
                            if lane == 0:
                                lds_st(xs, MIX_OUTS + wave, ws_)
                        else:
                            ws_ = butterfly(sst, (16, 8, 4, 2, 1))
                            if lane % 32 == 0:
                                lds_st(xs, MIX_OUTS + bt, ws_)
                    if const_expr(not shared_hn):
                        for n_ in range_constexpr(0 if BR else NIQ):
                            t, j = hitems[n_]
                            k = k0 + 4 * j
                            wv = (
                                fx.Vector(
                                    bo.buffer_load(
                                        r_wn, k // 2, vec_width=2, dtype=T.i32
                                    )
                                )
                                .bitcast(fx.BFloat16)
                                .to(fx.Float32)
                            )
                            hq = hvs[n_]
                            if const_expr(src[0] == "mb" and skind == "mb"):
                                hq = hq.bitcast(fx.BFloat16).to(fx.Float32)
                            o = [hn_value(t, k, hq[e], wv[e]) for e in range(4)]
                            lds_st(
                                xs, MIX_HNS + t * S_HNS + j * 2, bf16_pair(o[0], o[1])
                            )
                            lds_st(
                                xs,
                                MIX_HNS + t * S_HNS + j * 2 + 1,
                                bf16_pair(o[2], o[3]),
                            )
                    gpu.barrier()
                    gemm_tile(dunits)
                    gpu.barrier()
                    if rg_d < LY.MIX_DOWN_RG - 1:
                        if tid < 16 * NT:
                            r = tid % 16
                            t = tid // 16
                            put(
                                mixd,
                                (ks_d * NT + t) * HC_LOWRANK + rg_d * 16 + r,
                                red_rows(0, WAVES, r, t) * br_rstd(t)
                                if BR
                                else red_rows(0, WAVES, r, t),
                            )
                    else:  # combine-gate tile: rows 0..3 = Hn[t, slice] . Winj_b[slice]
                        if tid < 4 * NT:
                            b = tid % 4
                            t = tid // 4
                            put(
                                mb(layer, hc + ".injp"),
                                (ks_d * NT + t) * 4 + b,
                                red_rows(0, WAVES, b, t) * br_rstd(t)
                                if BR
                                else red_rows(0, WAVES, b, t),
                            )
                        if const_expr(BR):
                            # the gate tile also publishes rstd[t][branch] for the up epilogue (injp slice
                            # MIX_RSTD_SLICE, past the branch split's slices)
                            if tid < NT:
                                put(
                                    mb(layer, hc + ".injp"),
                                    (LY.MIX_RSTD_SLICE * NT + tid) * 4 + ks_d,
                                    br_rstd(tid),
                                )
                if const_expr(b2_verify):
                    # Each spare CTA reduces one 16-channel slice for the up projection.
                    mix_act = verify_buffer(layer, MIX_ACT_SIZE if hc == "m" else 0)
                    if bid >= G - HC_LOWRANK // 16:
                        if tid < NT * 8:
                            t = tid // 8
                            pair = (bid - (G - HC_LOWRANK // 16)) * 8 + tid % 8
                            parts = poll(
                                [
                                    (mixd, (sl * NT + t) * HC_LOWRANK + 2 * pair, 2)
                                    for sl in range(LY.MIX_KSPLIT)
                                ]
                            )
                            vals = []
                            for e in range_constexpr(2):
                                d = fx.Float32(0.0)
                                for sl in range_constexpr(LY.MIX_KSPLIT):
                                    d = d + parts[sl][e].bitcast(fx.Float32)
                                d = d * (1.0 / HC)
                                vals.append(d * sigmoid(d))
                            put_bf(
                                mix_act, t * (HC_LOWRANK // 2) + pair, vals[0], vals[1]
                            )
                if const_expr(b2_verify and x_out is None):
                    if bid == G - HC_LOWRANK // 16 - 1:
                        if tid < NT * HC:
                            partial = poll(
                                [
                                    (mb(layer, hc + ".injp"), sl * NT * HC + tid, 1)
                                    for sl in range(LY.MIX_KSPLIT)
                                ]
                            )
                            gate_sum = partial[0][0].bitcast(fx.Float32)
                            for sl in range_constexpr(1, LY.MIX_KSPLIT):
                                gate_sum = gate_sum + partial[sl][0].bitcast(fx.Float32)
                            gate = fx.Float32(2.0) * sigmoid(gate_sum * (1.0 / HC))
                            put(injection_gates(layer, hc), tid, gate)
                # ---- up + branch mean: task u covers outputs [16u, 16u+16) of all 4 branches, all tokens
                NKC_U = HC_LOWRANK // 64
                utask = bid if b2_verify else placed(base + MDT)
                is_up = utask < LY.MIX_UP_TASKS
                r_wu = rsrc_if(ptr(layer, p_up), is_up, HC_DIM * HC_LOWRANK * 2)
                u = fx.min(utask, LY.MIX_UP_TASKS - 1)
                b = wave // 2
                h = wave % 2
                pre = []
                for c in range_constexpr(3):
                    kk = h + 2 * c
                    kc = fx.min(kk, NKC_U - 1)
                    pre.append(
                        unit_bf16(
                            r_wu,
                            b * (HIDDEN // 16) + u,
                            kc,
                            NKC_U,
                            bcol(MIX_TACT, S_TACT, kc * 32),
                            coef=(kk < NKC_U).select(fx.Float32(1.0), fx.Float32(0.0)),
                        )
                    )
                if is_up:
                    NPP = NT * (HC_LOWRANK // 2)
                    NI = (NPP + THREADS - 1) // THREADS
                    qs = [fx.min(tid + i * THREADS, NPP - 1) for i in range(NI)]
                    # + the residual words of this thread's output elements o = tid + p THREADS < 64 T:
                    #   token o // 64, k = bb * HIDDEN + 16 u + r
                    NOP = (64 * NT + THREADS - 1) // THREADS
                    hspec = []
                    if const_expr(up_src[0] == "mb"):
                        for p_ in range_constexpr(NOP):
                            o_ = fx.min(tid + p_ * THREADS, 64 * NT - 1)
                            ko = ((o_ % 64) // 16) * HIDDEN + u * 16 + o_ % 16
                            hspec.append(
                                (up_src[1], (o_ // 64) * (HC_DIM // 2) + ko // 2, 1)
                            )
                    # BR: + rstd[t][b] (published by the down's gate tile) on threads < 4 T
                    rspec = (
                        [
                            (
                                mb(layer, hc + ".injp"),
                                LY.MIX_RSTD_SLICE * NT * 4 + fx.min(tid, 4 * NT - 1),
                                1,
                                tid < 4 * NT,
                            )
                        ]
                        if BR
                        else []
                    )
                    if const_expr(b2_verify):
                        activated = poll([(mix_act, q, 1) for q in qs] + hspec)
                        for i in range_constexpr(NI):
                            q = qs[i]
                            if tid + i * THREADS < NPP:
                                row = q // (HC_LOWRANK // 2)
                                col = q % (HC_LOWRANK // 2)
                                lds_st(
                                    xi, MIX_TACT + row * S_TACT + col, activated[i][0]
                                )
                        if const_expr(up_src[0] == "mb"):
                            for p_ in range_constexpr(NOP):
                                lds_st(
                                    xi,
                                    MIX_OUTS + 64 * NT + tid + p_ * THREADS,
                                    activated[NI + p_][0],
                                )
                    else:
                        ICH = 5  # output pairs per poll round (their 10 K-slice partials live together)
                        for i0 in range_constexpr(0, NI, ICH):
                            ii = list(range(i0, min(i0 + ICH, NI)))
                            extra = rspec + hspec if i0 == 0 else []
                            # rstd's word: right after this round's K-slice partials
                            r_at = len(ii) * MKS
                            parts = poll(
                                [
                                    (
                                        mixd,
                                        (s_ * NT + qs[i] // (HC_LOWRANK // 2))
                                        * HC_LOWRANK
                                        + (qs[i] % (HC_LOWRANK // 2)) * 2,
                                        2,
                                    )
                                    for i in ii
                                    for s_ in range(MKS)
                                ]
                                + extra,
                                32 if NT <= 8 else 16,
                            )
                            if const_expr(BR and i0 == 0):
                                if tid < 4 * NT:
                                    lds_st(
                                        xi,
                                        MIX_RSTD + tid,
                                        parts[r_at][0],
                                    )
                            if const_expr(up_src[0] == "mb" and i0 == 0):
                                for p_ in range_constexpr(NOP):
                                    lds_st(
                                        xi,
                                        MIX_OUTS + 64 * NT + tid + p_ * THREADS,
                                        parts[len(parts) - NOP + p_][0],
                                    )
                            for k_ in range_constexpr(len(ii)):
                                i = ii[k_]
                                q = qs[i]
                                d0 = fx.Float32(0.0)
                                d1 = fx.Float32(0.0)
                                for s_ in range_constexpr(MKS):
                                    d0 = d0 + parts[k_ * MKS + s_][0].bitcast(
                                        fx.Float32
                                    )
                                    d1 = d1 + parts[k_ * MKS + s_][1].bitcast(
                                        fx.Float32
                                    )
                                d0 = d0 * (1.0 / HC)
                                d1 = d1 * (1.0 / HC)
                                if tid + i * THREADS < NPP:
                                    lds_st(
                                        xs,
                                        MIX_TACT
                                        + (q // (HC_LOWRANK // 2)) * S_TACT
                                        + q % (HC_LOWRANK // 2),
                                        bf16_pair(d0 * sigmoid(d0), d1 * sigmoid(d1)),
                                    )
                gpu.barrier()
                if is_up:
                    gemm_tile(pre)
                    gpu.barrier()
                    for p_ in range_constexpr((64 * NT + THREADS - 1) // THREADS):
                        o_ = tid + p_ * THREADS
                        if o_ < 64 * NT:
                            t = o_ // 64
                            bb = (o_ % 64) // 16
                            r = o_ % 16
                            uval = red_rows(bb * 2, 2, r, t)
                            k = bb * HIDDEN + u * 16 + r
                            if const_expr(up_src[0] == "mb"):
                                w = lds_ld(xi, MIX_OUTS + 64 * NT + o_)
                            else:
                                w = h_words(src, t, [k // 2])[0]
                            lo, hi = bf2_f32(w)
                            hv = (k % 2 == 0).select(lo, hi)
                            if const_expr(b2_verify):
                                if const_expr(shared_hn):
                                    normalized = hv
                                else:
                                    wn = fx.Float32(
                                        fx.BFloat16(
                                            bo.buffer_load(
                                                r_wn, k, vec_width=1, dtype=T.bf16
                                            )
                                        )
                                    )
                                    normalized = hn_value(t, k, hv, wn)
                                product = sigmoid(uval) * normalized
                                # A wave has the four 16-element branches of one token.
                                # Fold the branch values in the same order as the LDS reduction.
                                other = _xshfl(product, 16)
                                value = (
                                    product
                                    + other
                                    + _xshfl(product, 32)
                                    + _xshfl(other, 32)
                                ) * (1.0 / HC)
                                high = _xshfl(value, 1)
                                if (lane < 16) & (lane % 2 == 0):
                                    put_bf(
                                        mixx,
                                        t * (HIDDEN // 2) + u * 8 + lane // 2,
                                        value,
                                        high,
                                    )
                                    if const_expr(x_out is not None):
                                        bo.buffer_store(
                                            bf16_pair(value, high).bitcast(fx.Int32),
                                            _rsrc(x_out),
                                            t * (HIDDEN // 2) + u * 8 + lane // 2,
                                        )
                            else:
                                wn = fx.Float32(
                                    fx.BFloat16(
                                        bo.buffer_load(
                                            r_wn, k, vec_width=1, dtype=T.bf16
                                        )
                                    )
                                )
                                lds_st(
                                    xs,
                                    MIX_OUTS + o_,
                                    sigmoid(uval) * hn_value(t, k, hv, wn),
                                )
                    if const_expr(not b2_verify):
                        gpu.barrier()
                        if tid < 8 * NT:
                            t = tid // 8
                            p = tid % 8
                            xv = []
                            for e in range_constexpr(2):
                                r = p * 2 + e
                                o_ = MIX_OUTS + t * 64 + r
                                s_ = (
                                    lds_ld(xs, o_)
                                    + lds_ld(xs, o_ + 16)
                                    + lds_ld(xs, o_ + 32)
                                    + lds_ld(xs, o_ + 48)
                                )
                                xv.append(s_ * (1.0 / HC))
                            put_bf(mixx, t * (HIDDEN // 2) + u * 8 + p, xv[0], xv[1])
                            if const_expr(x_out is not None):
                                bo.buffer_store(
                                    bf16_pair(xv[0], xv[1]).bitcast(fx.Int32),
                                    _rsrc(x_out),
                                    t * (HIDDEN // 2) + u * 8 + p,
                                )
                    gpu.barrier()

            def injection_gates(layer, hc):
                return verify_buffer(layer, GATE_OFF + (HC if hc == "m" else 0))

            def combine_rows(
                layer,
                hc,
                src,
                rg,
                block_val,
                dst,
                dst_ssq,
                out_global=False,
                gids_base=None,
            ):
                """dst[t, b*HIDDEN + 16 rg + r] = H + block_out[t, 16 rg + r] * gate[t, b], the combine gate
                2 sigmoid(Hn[t] . Winj_b / HC) from the mix's per-slice partials (tid < 32 T); plus the per-(t, b)
                sum-of-squares partial rg of the new stream. block_val(p, t) -> (v0, v1)."""
                NQ = 32 * NT
                for i in range_constexpr((NQ + THREADS - 1) // THREADS):
                    q = tid + i * THREADS
                    if q < NQ:
                        t = q // 32
                        b = (q % 32) // 8
                        p = q % 8
                        row = b * HIDDEN + rg * 16 + p * 2
                        if const_expr(b2_verify):
                            gate_addr = injection_gates(layer, hc)
                            if const_expr(gids_base is not None):
                                dpart = mb(layer, "dpart")
                                groups = [
                                    lds_ld(xi, gids_base + t * NPAIR + gi)
                                    for gi in range(NPAIR)
                                ]
                                specs = [
                                    (
                                        dpart,
                                        (g * NT + t) * HIDDEN + rg * 16 + 2 * p,
                                        2,
                                        g < 32,
                                    )
                                    for g in groups
                                ]
                                ready = poll(
                                    specs
                                    + [
                                        (src[1], t * (HC_DIM // 2) + row // 2, 1),
                                        (gate_addr, t * HC + b, 1),
                                    ]
                                )
                                hw = ready[NPAIR][0]
                                gt = ready[NPAIR + 1][0].bitcast(fx.Float32)
                                v0, v1 = fx.Float32(0.0), fx.Float32(0.0)
                                for gi in range_constexpr(NPAIR):
                                    v0 = v0 + ready[gi][0].bitcast(fx.Float32)
                                    v1 = v1 + ready[gi][1].bitcast(fx.Float32)
                            elif const_expr(src[0] == "mb"):
                                ready = poll(
                                    [
                                        (src[1], t * (HC_DIM // 2) + row // 2, 1),
                                        (gate_addr, t * HC + b, 1),
                                    ]
                                )
                                hw = ready[0][0]
                                gt = ready[1][0].bitcast(fx.Float32)
                            else:
                                hw = h_words(src, t, [row // 2])[0]
                                gt = poll([(gate_addr, t * HC + b, 1)])[0][0].bitcast(
                                    fx.Float32
                                )
                        else:
                            injp = mb(layer, hc + ".injp")
                            gspecs = [
                                (injp, (s_ * NT + t) * 4 + b, 1)
                                for s_ in range(mix_ks(src))
                            ]
                            # one batched poll: residual word + combine-gate partials
                            if const_expr(src[0] == "mb"):
                                got = poll(
                                    [(src[1], t * (HC_DIM // 2) + row // 2, 1)] + gspecs
                                )
                                hw = got[0][0]
                                gp = got[1:]
                            else:
                                hw = h_words(src, t, [row // 2])[0]
                                gp = poll(gspecs)
                            gsum = gp[0][0].bitcast(fx.Float32)
                            for s_ in range_constexpr(1, mix_ks(src)):
                                gsum = gsum + gp[s_][0].bitcast(fx.Float32)
                            gt = fx.Float32(2.0) * sigmoid(gsum * (1.0 / HC))
                        h0, h1 = bf2_f32(hw)
                        if const_expr(gids_base is None):
                            v0, v1 = block_val(p, t)
                        o0 = bf_round(h0 + v0 * gt)
                        o1 = bf_round(h1 + v1 * gt)
                        if const_expr(not (b2_verify and out_global and not final_mix)):
                            put_bf(dst, t * (HC_DIM // 2) + row // 2, o0, o1)
                        if const_expr(out_global):
                            bo.buffer_store(
                                bf16_pair(o0, o1).bitcast(fx.Int32),
                                _rsrc(h_out),
                                t * (HC_DIM // 2) + row // 2,
                            )
                        if const_expr(not MIX_BRANCH):
                            # (MIX_BRANCH: every mixer reduces its own branch's sum of squares)
                            ss = o0 * o0 + o1 * o1
                            for off in (4, 2, 1):
                                ss = (
                                    row_add(ss, "row_shl", off)
                                    if b2_verify
                                    else _xred(ss, off, lambda a, c: a + c)
                                )
                            if p == 0:
                                if const_expr(
                                    not (b2_verify and out_global and not final_mix)
                                ):
                                    put(dst_ssq, (t * 4 + b) * LY.NPART + rg, ss)
                                if const_expr(out_global):
                                    bo.buffer_store(
                                        ss.bitcast(fx.Int32),
                                        _rsrc(ptr(GI, LY.G_HOUT_SSQ)),
                                        (t * 4 + b) * LY.NPART + rg,
                                    )

            # ---- K = 2560 activation GEMMs (+ the GDN input projection)
            def act_gemm(
                stage_phase, r_w, NTI, rg_of, emit, *, row_major=False, split=None
            ):
                """Row tiles rg_of(i) (i < NTI) of a bf16 [*, 2560] weight times the S activation rows.
                stage_phase(h): stage K phase h of the activation into ACT [S][2560 / KPH] (+ barrier); emit(i, rg):
                outputs of tile i from the accumulator slot (tile 0). KPH = 1: tiles one after the other, next weights in
                flight during the MMAs; KPH = 2: per K half all tiles (accumulators kept), then the outputs."""
                NKC = HIDDEN // 64

                def weight_tile(rg):
                    if const_expr(split is not None):
                        first_tiles, w0, w1 = split
                        lo = rg < first_tiles
                        return _rsrc(lo.select(w0, w1)), lo.select(rg, rg - first_tiles)
                    return r_w, rg

                if const_expr(KPH == 1):
                    CPW = NKC // WAVES

                    def units_for(i):
                        rw, rg = weight_tile(rg_of(i))
                        return [
                            unit_bf16(
                                rw,
                                rg,
                                wave * CPW + c,
                                NKC,
                                bcol(ACT, S_ACT, (wave * CPW + c) * 32),
                                row_major=row_major,
                            )
                            for c in range(CPW)
                        ]

                    cur = units_for(0)
                    stage_phase(0)
                    for i in range_constexpr(NTI):
                        nxt = units_for(i + 1) if i + 1 < NTI else None
                        gemm_tile(cur)
                        gpu.barrier()
                        emit(i, rg_of(i))
                        gpu.barrier()
                        cur = nxt
                else:
                    NQ = 2 * NKC // KPH  # 32-K sub-chunks per phase
                    QPW = NQ // WAVES

                    def units_for(i, h):
                        # opaque row group: the loads stay behind the previous tile's MMAs (one tile of weights in flight)
                        rw, rg = weight_tile(_ordered_i32(rg_of(i)))
                        return [
                            unit_bf16(
                                rw,
                                rg,
                                0,
                                NKC,
                                bcol(ACT, S_ACT, -h * (KH // 2)),
                                subs=(h * NQ + wave * QPW + j,),
                                row_major=row_major,
                            )
                            for j in range(QPW)
                        ]

                    accs = [zero_acc() for _ in range(NTI)]
                    for h in range_constexpr(KPH):
                        if const_expr(h > 0):
                            gpu.barrier()  # every wave is done with the previous K phase
                        cur = units_for(0, h)
                        stage_phase(h)
                        for i in range_constexpr(NTI):
                            nxt = units_for(i + 1, h) if i + 1 < NTI else None
                            accs[i] = mma_units(accs[i], cur)
                            cur = nxt
                        if const_expr(h + 1 < KPH):
                            # phase h MMAs complete before the next K phase is staged
                            for i in range_constexpr(NTI):
                                _pin(accs[i])
                    for i in range_constexpr(NTI):
                        store_acc(accs[i])
                        gpu.barrier()
                        emit(i, rg_of(i))
                        gpu.barrier()

            def stage_mb_phase(addr):
                return lambda h: stage_bf16_mb(
                    addr, KH, ACT, S_ACT, row_elems=HIDDEN, elem0=h * KH
                )

            def emit_bf_rows(mbx, row_words, valid=None):
                """emit(i, rg): rows [16 rg, 16 rg + 16) of every batch row -> bf16 pairs of mailbox [S][row_words]."""

                def emit(i, rg):
                    for p0 in range_constexpr(0, 8 * NT, THREADS):
                        q = tid + p0
                        ok = q < 8 * NT
                        if const_expr(valid is not None):
                            ok = ok & valid(i)
                        if ok:
                            t = q // 8
                            p = q % 8
                            put_bf(
                                mbx,
                                t * row_words + rg * 8 + p,
                                red_rows(0, WAVES, p * 2, t),
                                red_rows(0, WAVES, p * 2 + 1, t),
                            )

                return emit

            def stage_f8_mb(
                base_addr,
                n_elems,
                act_off,
                stride,
                row_elems=None,
                elem0=0,
                amax_known=False,
                xform=None,
                batch=POLL_MAX,
                inv_of=None,
                extra=None,
            ):
                """LDS FP8 [S][n_elems] (row stride words, 4 values per word) := per-token dynamic FP8 quantization of
                elements [elem0, elem0 + n_elems) of the packed bf16 mailbox [S][row_elems] (optionally transformed by
                xform(row, element, f32) first). amax_known: ASC / AINV already hold the rows' scales; else the row amax
                is reduced here (a wave's 64 quads lie in one row) and ASC[t] = amax / 448, AINV[t] = 448 / amax."""
                row_elems = n_elems if row_elems is None else row_elems
                nq = n_elems // 4
                assert nq % 64 == 0
                tot = NT * nq
                NI = (tot + THREADS - 1) // THREADS
                qs = [tid + i * THREADS for i in range(NI)]
                words = [None] * NI

                def poll_batch(i0, ex=None):
                    xs_ = [] if ex is None else ex[0]
                    got = poll(
                        xs_
                        + [
                            (
                                base_addr,
                                (fx.min(q, tot - 1) // nq) * (row_elems // 2)
                                + elem0 // 2
                                + (fx.min(q, tot - 1) % nq) * 2,
                                2,
                            )
                            for q in qs[i0 : i0 + batch]
                        ],
                        batch + len(xs_),
                    )
                    if const_expr(ex is not None):
                        ex[1](got[: len(xs_)])
                    got = got[len(xs_) :]
                    for k_ in range_constexpr(len(got)):
                        words[i0 + k_] = got[k_]

                def quant_store(i):
                    q = fx.min(qs[i], tot - 1)
                    v = vals_of(i)
                    inv = lds_ld(
                        xs,
                        AINV + q // nq
                        if inv_of is None
                        else inv_of(q // nq, elem0 + (q % nq) * 4),
                    )
                    w01 = fx.Int32(
                        rocdl.cvt_pk_fp8_f32(
                            T.i32, v[0] * inv, v[1] * inv, fx.Int32(0), False
                        )
                    )
                    w = fx.Int32(
                        rocdl.cvt_pk_fp8_f32(T.i32, v[2] * inv, v[3] * inv, w01, True)
                    )
                    if qs[i] < tot:
                        lds_st(xi, act_off + (q // nq) * stride + q % nq, w)

                def vals_of(i):
                    q = fx.min(qs[i], tot - 1)
                    lo0, hi0 = bf2_f32(words[i][0])
                    lo1, hi1 = bf2_f32(words[i][1])
                    v = [lo0, hi0, lo1, hi1]
                    if const_expr(xform is not None):
                        v = [
                            xform(q // nq, elem0 + (q % nq) * 4 + e, v[e])
                            for e in range(4)
                        ]
                    return v

                # quantize each poll round as it lands (no values held across rounds)
                # extra = (specs, fn(results)): polled with the first round (amax_known only); fn runs before any
                # quantization (e.g. to compute the scales)
                assert extra is None or amax_known
                if const_expr(amax_known):
                    for i0 in range_constexpr(0, NI, batch):
                        poll_batch(i0, extra if i0 == 0 else None)
                        for i in range_constexpr(i0, min(i0 + batch, NI)):
                            quant_store(i)
                    gpu.barrier()
                    return
                # more than one poll round: reduce the amax round by round, re-poll to quantize
                TWO_PASS = NI > batch
                for i0 in range_constexpr(0, NI, batch):
                    poll_batch(i0)
                    if const_expr(TWO_PASS):
                        for i in range_constexpr(i0, min(i0 + batch, NI)):
                            v = vals_of(i)
                            m = fx.max(
                                fx.max(fx.max(v[0], -v[0]), fx.max(v[1], -v[1])),
                                fx.max(fx.max(v[2], -v[2]), fx.max(v[3], -v[3])),
                            )
                            for off in (32, 16, 8, 4, 2, 1):
                                m = _xred(m, off, fx.max)
                            if lane == 0:
                                lds_st(red, i * WAVES + wave, m)
                if const_expr(not TWO_PASS):
                    for i in range_constexpr(NI):
                        v = vals_of(i)
                        m = fx.max(
                            fx.max(fx.max(v[0], -v[0]), fx.max(v[1], -v[1])),
                            fx.max(fx.max(v[2], -v[2]), fx.max(v[3], -v[3])),
                        )
                        for off in (32, 16, 8, 4, 2, 1):
                            m = _xred(m, off, fx.max)
                        if lane == 0:
                            lds_st(red, i * WAVES + wave, m)
                gpu.barrier()
                if tid < NT:
                    NPR = nq // 64  # wave partials per row
                    am = lds_ld(red, tid * NPR)
                    for k_ in range_constexpr(1, NPR):
                        am = fx.max(am, lds_ld(red, tid * NPR + k_))
                    am = fx.max(am, fx.Float32(1e-12))
                    lds_st(xs, ASC + tid, am * (1.0 / 448.0))
                    lds_st(xs, AINV + tid, fx.Float32(1.0) / (am * (1.0 / 448.0)))
                gpu.barrier()
                if const_expr(TWO_PASS):
                    for i0 in range_constexpr(0, NI, batch):
                        poll_batch(i0)  # the data has landed: one L2 round per batch
                        for i in range_constexpr(i0, min(i0 + batch, NI)):
                            quant_store(i)
                else:
                    for i in range_constexpr(NI):
                        quant_store(i)
                gpu.barrier()

            def stage_bf16_amax(base_addr, n_elems, act_off, stride, batch=POLL_MAX):
                """stage_bf16_mb of a whole [S][n_elems] mailbox + per-token FP8 scales: the row amax is reduced from the
                polled words as they land (a wave's 64 quads lie in one row) -> ASC[t] = amax / 448, AINV[t] = 1 / ASC[t]."""
                nq = n_elems // 4
                assert nq % 64 == 0
                tot = NT * nq
                NI = (tot + THREADS - 1) // THREADS
                for i0 in range_constexpr(0, NI, batch):
                    ii = list(range(i0, min(i0 + batch, NI)))
                    qs = [fx.min(tid + i * THREADS, tot - 1) for i in ii]
                    vals = poll(
                        [
                            (base_addr, (q // nq) * (n_elems // 2) + (q % nq) * 2, 2)
                            for q in qs
                        ],
                        batch,
                    )
                    for k_ in range_constexpr(len(ii)):
                        i = ii[k_]
                        q = qs[k_]
                        w = act_off + (q // nq) * stride + (q % nq) * 2
                        if const_expr((i + 1) * THREADS <= tot):
                            lds_st(xi, w, vals[k_][0])
                            lds_st(xi, w + 1, vals[k_][1])
                        else:
                            if tid + i * THREADS < tot:
                                lds_st(xi, w, vals[k_][0])
                                lds_st(xi, w + 1, vals[k_][1])
                        lo0, hi0 = bf2_f32(vals[k_][0])
                        lo1, hi1 = bf2_f32(vals[k_][1])
                        m = fx.max(
                            fx.max(fx.max(lo0, -lo0), fx.max(hi0, -hi0)),
                            fx.max(fx.max(lo1, -lo1), fx.max(hi1, -hi1)),
                        )
                        for off in (32, 16, 8, 4, 2, 1):
                            m = _xred(m, off, fx.max)
                        if lane == 0:
                            lds_st(red, i * WAVES + wave, m)
                gpu.barrier()
                if tid < NT:
                    NPR = nq // 64  # wave partials per row
                    am = lds_ld(red, tid * NPR)
                    for k_ in range_constexpr(1, NPR):
                        am = fx.max(am, lds_ld(red, tid * NPR + k_))
                    am = fx.max(am, fx.Float32(1e-12))
                    lds_st(xs, ASC + tid, am * (1.0 / 448.0))
                    lds_st(xs, AINV + tid, fx.Float32(1.0) / (am * (1.0 / 448.0)))
                gpu.barrier()

            def raw_projection_input(layer, width):
                # VerifyRunner owns its scratch independently of the draft runner. Every
                # target section in this checkpoint begins with GDN, leaving the layer-0
                # QSA prefix unused at every request width. Keep raw data out of all
                # active tagged mailboxes, including those of the singleton fallback.
                data_stride = NT * (HIDDEN + GDN_VAL_DIM)
                return scratch + fx.Int64(
                    layer * data_stride + (0 if width == HIDDEN else NT * HIDDEN)
                )

            def packed_buffer(layer, width):
                return verify_buffer(
                    layer, PACKED_IN if width == HIDDEN else PACKED_OUT
                )

            def quantize_row(layer, src, width):
                # Quantize one token row once and publish the packed words to all consumer tiles.
                t = bid - (G - NT)
                nq = width // 4
                ni = (nq + THREADS - 1) // THREADS
                qidx = [fx.min(tid + i * THREADS, nq - 1) for i in range(ni)]
                vals = poll([(src, t * (width // 2) + q * 2, 2) for q in qidx])
                items = []
                m = fx.Float32(0.0)
                for i in range_constexpr(ni):
                    lo, hi = bf2_f32(vals[i][0])
                    a, b = bf2_f32(vals[i][1])
                    items.append((lo, hi, a, b))
                    for v in items[i]:
                        m = fx.max(m, fx.max(v, -v))
                m = fx.coop.warp_reduce(m, fx.ReductionOp.MAX, width=64)
                if lane == 0:
                    lds_st(red, wave, m)
                gpu.barrier()
                packed = packed_buffer(layer, width)
                amax = fx.Float32(1e-12)
                for w in range_constexpr(WAVES):
                    amax = fx.max(amax, lds_ld(red, w))
                scale = amax * (1.0 / 448.0)
                inv = fx.Float32(1.0) / scale
                if const_expr(not b2_verify):
                    if tid == 0:
                        put(packed, NT * nq + t, scale)
                for i in range_constexpr(ni):
                    if tid + i * THREADS < nq:
                        a, b, c, d = items[i]
                        word = fp8_pack4(a * inv, b * inv, c * inv, d * inv)
                        if const_expr(b2_verify):
                            dense = raw_projection_input(layer, width)
                            bo.buffer_store(
                                word,
                                _rsrc(dense),
                                t * nq + qidx[i],
                                cache_modifier=CM_DEV,
                            )
                        else:
                            put(packed, t * nq + qidx[i], word)
                if const_expr(b2_verify):
                    # Complete the entire packed row before publishing its scale and generation.
                    rocdl.s_waitcnt(vmcnt=0)
                    gpu.barrier()
                    if tid == 0:
                        put(packed, NT * nq + t, scale)

            def receive_packed(layer, width, stride):
                packed = packed_buffer(layer, width)
                if const_expr(b2_verify):
                    # Each of the eight waves can receive its row independently.
                    nq = width // 4
                    row_scale_bits = poll([(packed, NT * nq + wave, 1)])[0][0]
                    if lane == 0:
                        lds_st(xi, ASC + wave, row_scale_bits)
                    # The scale poll completed after the producer's vmcnt drain.
                    # Keep the device-scope payload loads on this side of the poll.
                    data_row = _ordered_i32(wave) * nq
                    for start in range_constexpr(0, nq // 4, 64):
                        quad = start + lane
                        if quad < nq // 4:
                            dst = xi + ACT + wave * stride + 4 * start
                            rocdl.raw_ptr_buffer_load_lds(
                                _rsrc(raw_projection_input(layer, width)),
                                dst.llvm_ptr,
                                16,
                                (data_row + 4 * quad) * 4,
                                fx.Int32(0),
                                0,
                                CM_DEV,
                            )
                    rocdl.s_waitcnt(vmcnt=0)
                    gpu.barrier()
                    return
                if tid < NT:
                    value = poll([(packed, NT * (width // 4) + tid, 1)])[0][0]
                    lds_st(xi, ASC + tid, value)
                # A packed FP8 word occupies the same space as a BF16 pair.
                stage_bf16_mb(packed, width // 2, ACT, stride, batch=16)

            def stage_act8(layer, addr):
                """The [S][2560] activation of an FP8 GEMM: bf16 + scales (QB) or quantized FP8 rows."""
                if const_expr(b2_verify):
                    if bid >= G - NT:
                        quantize_row(layer, addr, HIDDEN)
                    receive_packed(layer, HIDDEN, S_A8)
                elif const_expr(QB):
                    stage_bf16_amax(addr, HIDDEN, ACT, S_ACT, batch=A8_BATCH)
                else:
                    stage_f8_mb(addr, HIDDEN, ACT, S_A8, batch=A8_BATCH)

            def act_gemm8(
                stage_phase,
                r_w,
                r_s,
                NTI,
                rg_of,
                emit,
                split=None,
                live=None,
                restage=None,
            ):
                """Row tiles rg_of(i) (i < NTI) of a k128-packed FP8 [*, 2560] weight (F32 row scales r_s) times the S
                FP8 activation rows staged by stage_phase() into ACT [S][S_A8]; tiles one after the other, next weights in
                flight during the MMAs. emit(i, rg, val(r, t)) with val = dequantized output of row r, batch row t.
                live(i) (uniform, optional): tile i is computed and emitted only where it holds. restage (uniform,
                optional): ACT is staged only where it holds (else it still holds this activation)."""
                NKC = HIDDEN // 128  # 20 chunks of 128 K
                UPW = (NKC + WAVES - 1) // WAVES

                def rs_of(rg):
                    """(weight, scale) descriptors of tile rg; split = (RG0, w, s, w2, s2): tiles >= RG0 come from the
                    second param (base moved back RG0 tiles so tile rg keeps its offset)."""
                    if const_expr(split is None):
                        return r_w, r_s
                    RG0, pw, ps, pw2, ps2 = split
                    lo = rg < RG0
                    return (
                        _rsrc(lo.select(pw, pw2 - fx.Int64(RG0 * NKC * 2048))),
                        _rsrc(lo.select(ps, ps2 - fx.Int64(RG0 * 16 * 4))),
                    )

                def units_for(i):
                    rg = rg_of(i)
                    rw_, _ = rs_of(rg)
                    out = []
                    for j in range_constexpr(UPW):
                        kc = wave + WAVES * j
                        kcc = fx.min(kc, NKC - 1)
                        out.append(
                            unit_f8(
                                rw_,
                                rg,
                                kcc,
                                NKC,
                                bcolq(ACT, S_ACT, kcc * 64)
                                if QB and not b2_verify
                                else bcol8(ACT, S_A8, kcc * 32),
                                coef=None
                                if NKC % WAVES == 0 or j + 1 < UPW
                                else (kc < NKC).select(
                                    fx.Float32(1.0), fx.Float32(0.0)
                                ),
                                q=QB and not b2_verify,
                            )
                        )
                    return out

                PD = min(G8_PD, NTI)  # weight tiles in flight
                q_ = [units_for(i) for i in range(PD)]
                if const_expr(restage is None):
                    stage_phase()
                else:
                    if restage:
                        stage_phase()
                if const_expr(b2_verify):
                    assert live is None and restage is None
                    # The accumulator arena holds all four row tiles. Finish the
                    # MFMAs together and share the two exchange barriers.
                    assert NTI * RED_SLOT <= W0
                    for i in range_constexpr(NTI):
                        if const_expr(i + PD < NTI):
                            q_.append(units_for(i + PD))
                        gemm_tile(q_.pop(0), tile=i)
                    gpu.barrier()
                    for i in range_constexpr(NTI):
                        rg = rg_of(i)
                        _, scales = rs_of(rg)

                        def tile_val(r, t, rg=rg, scales=scales, slot=i):
                            ws = fx.Float32(
                                bo.buffer_load(
                                    scales, rg * 16 + r, vec_width=1, dtype=T.f32
                                )
                            )
                            return (
                                red_rows(0, WAVES, r, t, tile=slot)
                                * ws
                                * lds_ld(xs, ASC + t)
                            )

                        emit(i, rg, tile_val, i * NT * 8)
                    gpu.barrier()
                else:

                    def tile(i, cur):
                        gemm_tile(cur)
                        gpu.barrier()
                        rg = rg_of(i)

                        _, rs_ = rs_of(rg)

                        def val(r, t, rg=rg, rs_=rs_):
                            ws = fx.Float32(
                                bo.buffer_load(
                                    rs_, rg * 16 + r, vec_width=1, dtype=T.f32
                                )
                            )
                            return red_rows(0, WAVES, r, t) * ws * lds_ld(xs, ASC + t)

                        emit(i, rg, val)
                        gpu.barrier()

                    for i in range_constexpr(NTI):
                        if const_expr(i + PD < NTI):
                            q_.append(units_for(i + PD))
                        cur = q_.pop(0)
                        lv = None if live is None else live(i)
                        if const_expr(lv is None):
                            tile(i, cur)
                        else:
                            if lv:
                                tile(i, cur)

            def emit8_bf_rows(mbx, row_words, valid=None):
                """emit(i, rg, val): rows [16 rg, 16 rg + 16) of every batch row -> bf16 pairs of mailbox [S][row_words]."""

                def emit(i, rg, val, thread_offset=0):
                    for p0 in range_constexpr(0, 8 * NT, THREADS):
                        if const_expr(thread_offset):
                            q = tid + p0 - thread_offset
                            ok = (q >= 0) & (q < 8 * NT)
                        else:
                            q = tid + p0
                            ok = q < 8 * NT
                        if const_expr(valid is not None):
                            ok = ok & valid(i)
                        if ok:
                            t = q // 8
                            p = q % 8
                            put_bf(
                                mbx,
                                t * row_words + rg * 8 + p,
                                val(p * 2, t),
                                val(p * 2 + 1, t),
                            )

                return emit

            def wide_projection(layer, qsa):
                # Give each row tile 4 waves. Each wave retains the exact
                # K partials and their reduction order from the eight-wave tile.
                waves_per_tile = 4
                nk = HIDDEN // 128
                pw = wave % waves_per_tile
                tiles_per_cta = 4
                v2f = fx.Vector.make_type(2, fx.Float32)
                dst = mb(layer, "qp" if qsa else "ip")
                row_words = (LY.QP_ROWS if qsa else LY.IP_ROWS) // 2
                limit = LY.QP_RG if qsa else LY.IP_RG_MAIN

                def group_id(tile):
                    return bid * tiles_per_cta + tile

                def table(rg):
                    w = ptr(layer, LY.P_IP)
                    sc = ptr(layer, LY.P_IP_S)
                    if const_expr(qsa):
                        main = rg < LY.QP_RG_QKV
                        w = main.select(
                            w, ptr(layer, LY.P_IP2) - fx.Int64(LY.QP_RG_QKV * nk * 2048)
                        )
                        sc = main.select(
                            sc, ptr(layer, LY.P_IP2_S) - fx.Int64(LY.QP_RG_QKV * 16 * 4)
                        )
                    return _rsrc(w), _rsrc(sc)

                def weights(i):
                    tile = wave // waves_per_tile + (i // (WAVES // waves_per_tile)) * (
                        WAVES // waves_per_tile
                    )
                    g = i % (WAVES // waves_per_tile)
                    rank = pw + g * waves_per_tile
                    rg = fx.min(group_id(tile), limit - 1)
                    weight, _ = table(rg)
                    nstep = (nk - g * waves_per_tile + WAVES - 1) // WAVES
                    return [
                        unit_f8(
                            weight,
                            rg,
                            rank + st * WAVES,
                            nk,
                            bcol8(ACT, S_A8, (rank + st * WAVES) * 32),
                        )
                        for st in range(nstep)
                    ]

                queue = [weights(i) for i in range(3)]
                stage_act8(layer, mb(layer, "a.mixx"))
                for i in range_constexpr(tiles_per_cta):
                    if const_expr(i + 3 < tiles_per_cta):
                        queue.append(weights(i + 3))
                    tile = wave // waves_per_tile + (i // (WAVES // waves_per_tile)) * (
                        WAVES // waves_per_tile
                    )
                    rank = pw + (i % (WAVES // waves_per_tile)) * waves_per_tile
                    acc = mma_units(zero_acc(), queue.pop(0))
                    fx.ptr_store(
                        fx.Vector.from_elements(acc, fx.Float32),
                        red + ((tile * WAVES + rank) * 64 + lane) * 4,
                    )
                gpu.barrier()
                if tid < tiles_per_cta * NT * 8:
                    tile = tid // (NT * 8)
                    t = tid // 8 % NT
                    p = tid % 8
                    rg = group_id(tile)
                    if rg < limit:
                        _, scales = table(rg)
                        row = 2 * p
                        at = tile * RED_SLOT + (row // 4) * 64 + t * 4 + row % 4
                        lo = fx.Float32(0.0)
                        hi = fx.Float32(0.0)
                        for w in range_constexpr(WAVES):
                            part = fx.ptr_load(red + at + w * 256, result_type=v2f)
                            lo = lo + part[0]
                            hi = hi + part[1]
                        scale = fx.Vector(
                            bo.buffer_load(
                                scales, rg * 16 + row, vec_width=2, dtype=T.f32
                            )
                        )
                        row_scale = lds_ld(xs, ASC + t)
                        put_bf(
                            dst,
                            t * row_words + rg * 8 + p,
                            lo * scale[0] * row_scale,
                            hi * scale[1] * row_scale,
                        )
                gpu.barrier()

            def stage_in_proj(layer):
                if const_expr(block_fp8):
                    ip = mb(layer, "ip")
                    stage = stage_mb_phase(mb(layer, "a.mixx"))
                    emit = emit_bf_rows(ip, LY.IP_ROWS // 2)
                    main_tiles = LY.IP_RG_MAIN // G
                    wqkvz, wba = ptr(layer, LY.P_IP), ptr(layer, LY.P_BA)
                    if bid < (2 * GDN_HV) // 16:
                        # The b/a tile uses the staged activation from the qkvz
                        # GEMM, including when SGLang exposes them as two views.
                        act_gemm(
                            stage,
                            _rsrc(wqkvz),
                            main_tiles + 1,
                            lambda i: bid + i * G,
                            emit,
                            row_major=True,
                            split=(LY.IP_RG_MAIN, wqkvz, wba),
                        )
                    else:
                        act_gemm(
                            stage,
                            _rsrc(wqkvz),
                            main_tiles,
                            lambda i: bid + i * G,
                            emit,
                            row_major=True,
                        )
                    return
                if const_expr(b2_verify):
                    wide_projection(layer, False)
                    return
                act_gemm8(
                    lambda: stage_act8(layer, mb(layer, "a.mixx")),
                    _rsrc(ptr(layer, LY.P_IP)),
                    _rsrc(ptr(layer, LY.P_IP_S)),
                    LY.IP_RG_MAIN // G,
                    lambda i: bid + i * G,
                    emit8_bf_rows(mb(layer, "ip"), LY.IP_ROWS // 2),
                )

            # ---- GDN: conv + recurrence over the T tokens
            def project_ba(layer, h):
                # The unused tail of each in-projection row holds the two BF16
                # logits per head. One CTA serves all four value-row splits.
                def unpack_quad(word):
                    values = []
                    for half in range_constexpr(2):
                        pair = fx.Vector(
                            rocdl.cvt_pk_f32_fp8(T.vec(2, T.f32), word, bool(half))
                        )
                        values += [pair[0], pair[1]]
                    return values

                weights = _rsrc(ptr(layer, LY.P_BA))
                scales = _rsrc(ptr(layer, LY.P_BA_S))
                for t0 in range_constexpr(0, NT, WAVES):
                    t = wave + t0
                    if t < NT:
                        dots = [fx.Float32(0.0), fx.Float32(0.0)]
                        for i in range_constexpr(HIDDEN // (4 * 64)):
                            q = lane + 64 * i
                            xw = lds_ld(xi, ACT + t * S_A8 + q)
                            xv = unpack_quad(xw)
                            for j in range_constexpr(2):
                                row = h + j * GDN_HV
                                at = (
                                    ((row // 16) * (HIDDEN // 32) + q // 8) * 128
                                    + ((q % 8) // 4) * 64
                                    + (row % 16) * 4
                                    + q % 4
                                )
                                ww = fx.Int32(
                                    bo.buffer_load(
                                        weights, at, vec_width=1, dtype=T.i32
                                    )
                                )
                                wv = unpack_quad(ww)
                                part = (
                                    xv[0] * wv[0]
                                    + xv[1] * wv[1]
                                    + xv[2] * wv[2]
                                    + xv[3] * wv[3]
                                )
                                dots[j] = dots[j] + part
                        act_scale = lds_ld(xs, ASC + t)
                        vals = []
                        for j in range_constexpr(2):
                            ws = fx.Float32(
                                bo.buffer_load(
                                    scales, h + j * GDN_HV, vec_width=1, dtype=T.f32
                                )
                            )
                            vals.append(wave_sum(dots[j]) * act_scale * ws)
                        if lane == 0:
                            bias = fx.Float32(
                                bo.buffer_load(
                                    _rsrc(ptr(layer, LY.P_DT_BIAS)),
                                    h,
                                    vec_width=1,
                                    dtype=T.f32,
                                )
                            )
                            neg = fx.Float32(
                                bo.buffer_load(
                                    _rsrc(ptr(layer, LY.P_NEG_A)),
                                    h,
                                    vec_width=1,
                                    dtype=T.f32,
                                )
                            )
                            xa = bf_round(vals[1]) + bias
                            sp = (xa > 20.0).select(
                                xa,
                                _log2(fx.Float32(1.0) + _exp(xa)) * 0.6931471805599453,
                            )
                            beta = sigmoid(bf_round(vals[0]))
                            decay = _exp(neg * sp)
                            # (beta, decay) of (t, h) after the core's ssq partials
                            at = NT * C_TASKS + (t * GDN_HV + h) * 2
                            bo.buffer_store(
                                fx.Vector.from_elements(
                                    [
                                        beta.bitcast(fx.Int32),
                                        tag,
                                        decay.bitcast(fx.Int32),
                                        tag,
                                    ],
                                    fx.Int32,
                                ),
                                _rsrc(mb(layer, "ssq")),
                                at * 2,
                                cache_modifier=CM_DEV,
                            )

            def stage_core(layer):
                """Task (value head h, V-row split s), all R requests: conv1d over each request's L tokens (+ per-step
                conv windows), b/a projections, l2norm, gated delta rule token by token on the register-resident state
                of the request (state after every token -> intermediate_ssm[request row][step]); og[t] = o * w *
                sigmoid(z) and per-split sum of squares. NORM_IN_OP: og is published un-normalized with per (row, task)
                (ssq, max |og|) and out_proj applies the gated-RMS rstd; else the head's split ssq partials are exchanged
                here (a put + poll between core tasks) and og is normalized."""
                is_core = bid < C_TASKS
                ip = mb(layer, "ip")
                if const_expr(b2_verify):
                    # task k of head h on CTA h + GDN_HV k: the heads spread over the CUs
                    bc = (bid % GDN_HV) * CSPLIT + bid // GDN_HV
                else:
                    bc = fx.min(bid, C_TASKS - 1)
                h = bc // CSPLIT
                s = bc % CSPLIT
                kh = h // (GDN_HV // (GDN_KEY_DIM // GDN_DK))
                RPT, KPT, ROWS = C_RPT, C_KPT, C_ROWS
                if const_expr(b2_verify):
                    # four waves a request; a lane runs V rows j and j + ROWS / 2 of it
                    j = (tid % (THREADS // 2)) // RPT
                else:
                    j = tid // RPT
                c = tid % RPT
                srow = (h * GDN_DK + s * ROWS + j) * GDN_DK + c * KPT
                msl = [_uniform(lds_ld(xi, RQ_MS + r_)) for r_ in range(R)]
                sts = []
                # bytes per mamba slot
                SSB = LY.SSM_SLOT_BYTES // 2 if ssm_bf16 else LY.SSM_SLOT_BYTES
                for r_ in range_constexpr(R):
                    if const_expr(b2_verify):
                        slot = _uniform(lds_ld(xi, RQ_MS + wave // (WAVES // 2)))
                    else:
                        slot = msl[r_]
                    r_ssm = rsrc_if(
                        ptr(layer, LY.P_SSM_STATE) + fx.Int64(slot) * SSB,
                        is_core,
                        SSB,
                    )
                    if const_expr(b2_verify):
                        # state r_: V row j + r_ ROWS / 2, one load
                        row0 = srow + r_ * (ROWS // 2) * GDN_DK
                        state = (
                            fx.Vector(
                                bo.buffer_load(
                                    r_ssm, row0 // 2, vec_width=KPT // 2, dtype=T.i32
                                )
                            )
                            .bitcast(fx.BFloat16)
                            .to(fx.Float32)
                        )
                        sts.append(
                            [
                                [state[4 * q + e] for e in range(4)]
                                for q in range(KPT // 4)
                            ]
                        )
                    elif const_expr(ssm_bf16):
                        sts.append(
                            [
                                fx.Vector(
                                    bo.buffer_load(
                                        r_ssm,
                                        (srow + 4 * q) // 2,
                                        vec_width=2,
                                        dtype=T.i32,
                                    )
                                )
                                .bitcast(fx.BFloat16)
                                .to(fx.Float32)
                                for q in range(KPT // 4)
                            ]
                        )
                    else:
                        sts.append(
                            [
                                fx.Vector(
                                    bo.buffer_load(
                                        r_ssm, srow + 4 * q, vec_width=4, dtype=T.f32
                                    )
                                )
                                for q in range(KPT // 4)
                            ]
                        )
                r_cw = _rsrc(ptr(layer, LY.P_CONV_W))
                NCH = (
                    256 + ROWS
                )  # conv channels of this task: q, k of head kh + its v rows
                tc = fx.min(tid, NCH - 1)
                ch = (tc < 128).select(
                    kh * GDN_DK + tc,
                    (tc < 256).select(
                        GDN_KEY_DIM + kh * GDN_DK + (tc - 128),
                        2 * GDN_KEY_DIM + h * GDN_DK + s * ROWS + (tc - 256),
                    ),
                )
                cw = (
                    fx.Vector(bo.buffer_load(r_cw, ch * 2, vec_width=2, dtype=T.i32))
                    .bitcast(fx.BFloat16)
                    .to(fx.Float32)
                )
                cst = []  # per request: committed conv window (3) of channel ch
                for r_ in range_constexpr(R):
                    r_cs = _rsrc(
                        ptr(layer, LY.P_CONV_STATE)
                        + fx.Int64(msl[r_]) * LY.CONV_SLOT_BYTES
                    )
                    cst.append(
                        [
                            fx.Float32(
                                fx.BFloat16(
                                    bo.buffer_load(
                                        r_cs, ch * 3 + k_, vec_width=1, dtype=T.bf16
                                    )
                                )
                            )
                            for k_ in range(3)
                        ]
                    )
                if const_expr(not block_fp8 and not b2_verify):
                    # The Quark b/a rows of head h -> LDS C_BA and their scales.
                    r_ba = rsrc_if(ptr(layer, LY.P_BA), is_core, LY.BA_ROWS * HIDDEN)
                    NW_BA = HIDDEN // 4  # words per row
                    bav = []
                    for i in range_constexpr((2 * NW_BA + THREADS - 1) // THREADS):
                        q = fx.min(tid + i * THREADS, 2 * NW_BA - 1)
                        hr = (q < NW_BA).select(h, GDN_HV + h)
                        # K bytes 4 w_ .. of row hr in SGLang's AITER-shuffled in_proj_ba (16 x 32-byte pieces)
                        w_ = q % NW_BA
                        wa = (
                            ((hr // 16) * (HIDDEN // 32) + w_ // 8) * 128
                            + ((w_ % 8) // 4) * 64
                            + (hr % 16) * 4
                            + w_ % 4
                        )
                        bav.append(
                            (
                                q,
                                fx.Int32(
                                    bo.buffer_load(r_ba, wa, vec_width=1, dtype=T.i32)
                                ),
                            )
                        )
                    r_bas = _rsrc(ptr(layer, LY.P_BA_S))
                    sb = fx.Float32(bo.buffer_load(r_bas, h, vec_width=1, dtype=T.f32))
                    sa = fx.Float32(
                        bo.buffer_load(r_bas, GDN_HV + h, vec_width=1, dtype=T.f32)
                    )
                # q/k channels are shared by the 12 tasks of a k head: (h % 3 == 0, s == 0) writes their windows
                own = (tid >= 256) | ((h % 3 == 0) & (s == 0))
                if const_expr(b2_verify):
                    r_ic = _rsrc(ptr(layer, LY.P_ICONV))
                else:
                    r_ic = rsrc_if(
                        ptr(layer, LY.P_ICONV), is_core & (tid < NCH) & own, 0x7FFFFFFF
                    )
                r_is = rsrc_if(
                    ptr(layer, LY.P_ISSM),
                    is_core,
                    R * issm_row * (2 if ssm_bf16 else 4),
                )
                if is_core:
                    if const_expr(not block_fp8 and not b2_verify):
                        mixx = mb(layer, "a.mixx")
                        for q, wba in bav:
                            lds_st(xi, C_BA + q, wba)
                    if tid < NCH:
                        xw = poll(
                            [
                                (ip, t * (LY.IP_ROWS // 2) + ch // 2, 1)
                                for t in range(NT)
                            ]
                        )
                        for r_ in range_constexpr(R):
                            win = list(cst[r_])
                            for j_ in range_constexpr(L):
                                xlo, xhi = bf2_f32(xw[r_ * L + j_][0])
                                win.append((ch % 2 == 0).select(xlo, xhi))
                            for j_ in range_constexpr(L):
                                t = r_ * L + j_
                                acc = (
                                    cw[0] * win[j_]
                                    + cw[1] * win[j_ + 1]
                                    + cw[2] * win[j_ + 2]
                                    + cw[3] * win[j_ + 3]
                                )
                                lds_st(
                                    xs,
                                    C_Q + t * 288 + tid,
                                    bf_round(acc * sigmoid(acc)),
                                )
                                if const_expr(not b2_verify):
                                    for k_ in range_constexpr(3):
                                        bo.buffer_store(
                                            fx.Float32(win[j_ + 1 + k_]).to(
                                                fx.BFloat16
                                            ),
                                            r_ic,
                                            r_ * IC_ROW
                                            + j_ * IC_STEP
                                            + ch * IC_DIM
                                            + k_ * IC_WIN,
                                        )
                            if const_expr(b2_verify):
                                # the L windows of a channel overlap in one packed row (step and
                                # window strides 1): its L + 2 entries, one store per pair
                                if own:
                                    base_ic = (r_ * IC_ROW + ch * IC_DIM) // 2
                                    for q in range_constexpr((L + 2) // 2):
                                        bo.buffer_store(
                                            bf16_pair(
                                                win[2 * q + 1], win[2 * q + 2]
                                            ).bitcast(fx.Int32),
                                            r_ic,
                                            base_ic + q,
                                        )
                    if (tid >= NCH) & (tid < NCH + ROWS):
                        zr = (
                            GDN_KEY_DIM * 2
                            + GDN_VAL_DIM
                            + h * GDN_DK
                            + s * ROWS
                            + (tid - NCH)
                        )
                        zw = poll(
                            [
                                (ip, t * (LY.IP_ROWS // 2) + zr // 2, 1)
                                for t in range(NT)
                            ]
                        )
                        for t in range_constexpr(NT):
                            zlo, zhi = bf2_f32(zw[t][0])
                            lds_st(
                                xs,
                                C_Z + t * 32 + (tid - NCH),
                                (zr % 2 == 0).select(zlo, zhi),
                            )
                    gpu.barrier()
                    # wave t (per token): b/a dot products with x[t], q/k l2 norms and k.q -> LDS scalars
                    dtb = fx.Float32(
                        bo.buffer_load(
                            _rsrc(ptr(layer, LY.P_DT_BIAS)), h, vec_width=1, dtype=T.f32
                        )
                    )
                    nega = fx.Float32(
                        bo.buffer_load(
                            _rsrc(ptr(layer, LY.P_NEG_A)), h, vec_width=1, dtype=T.f32
                        )
                    )
                    NQX = HIDDEN // 4 // 64  # 10 quads of x per lane
                    for t0 in range_constexpr(0, NT, WAVES):
                        if wave + t0 < NT:
                            t = wave + t0
                            if const_expr(b2_verify):
                                # beta and decay of (t, h), from project_ba
                                at = NT * C_TASKS + (t * GDN_HV + h) * 2
                                params = poll([(mb(layer, "ssq"), at, 2)])[0]
                            elif const_expr(block_fp8):
                                bp = t * (LY.IP_ROWS // 2) + (GDN_QKVZ + h) // 2
                                b_, a_ = poll([(ip, bp, 1), (ip, bp + GDN_HV // 2, 1)])
                                blo, bhi = bf2_f32(b_[0])
                                a_lo, a_hi = bf2_f32(a_[0])
                                pb = (h % 2 == 0).select(blo, bhi)
                                pa = (h % 2 == 0).select(a_lo, a_hi)
                            else:
                                xq = poll(
                                    [
                                        (
                                            mixx,
                                            t * (HIDDEN // 2) + (lane + 64 * i) * 2,
                                            2,
                                        )
                                        for i in range(NQX)
                                    ]
                                )
                                # Quark b/a: per-token dynamic FP8 quantization of x[t] and f32 dot products.
                                xvs = [
                                    fx.Vector.from_elements(xq[i], fx.Int32)
                                    .bitcast(fx.BFloat16)
                                    .to(fx.Float32)
                                    for i in range(NQX)
                                ]
                                am = fx.Float32(0.0)
                                for i in range_constexpr(NQX):
                                    for e in range_constexpr(4):
                                        am = fx.max(am, fx.max(xvs[i][e], -xvs[i][e]))
                                for off in (32, 16, 8, 4, 2, 1):
                                    am = _xred(am, off, fx.max)
                                am = fx.max(am, fx.Float32(1e-12))
                                xinv = fx.Float32(1.0) / (am * (1.0 / 448.0))
                                pb = fx.Float32(0.0)
                                pa = fx.Float32(0.0)
                                f2 = fx.Vector.make_type(2, fx.Float32)
                                for i in range_constexpr(NQX):
                                    qd = lane + 64 * i
                                    xq8 = []
                                    for e in range_constexpr(2):
                                        d0, d1 = _fp8_roundtrip(
                                            xvs[i][2 * e] * xinv,
                                            xvs[i][2 * e + 1] * xinv,
                                        )
                                        xq8 += [d0, d1]
                                    for rw, ab in (
                                        (C_BA + qd, 0),
                                        (C_BA + NW_BA + qd, 1),
                                    ):
                                        wd = lds_ld(xi, rw)
                                        wf = []
                                        for half in range_constexpr(2):
                                            pr = fx.Vector(
                                                rocdl.cvt_pk_f32_fp8(
                                                    res=f2, src=wd, word_sel=bool(half)
                                                )
                                            )
                                            wf += [pr[0], pr[1]]
                                        acc_ = (
                                            xq8[0] * wf[0]
                                            + xq8[1] * wf[1]
                                            + xq8[2] * wf[2]
                                            + xq8[3] * wf[3]
                                        )
                                        if const_expr(ab == 0):
                                            pb = pb + acc_
                                        else:
                                            pa = pa + acc_
                            qv = [
                                lds_ld(xs, C_Q + t * 288 + lane + 64 * i)
                                for i in range(2)
                            ]
                            kv = [
                                lds_ld(xs, C_Q + t * 288 + 128 + lane + 64 * i)
                                for i in range(2)
                            ]
                            sqq = qv[0] * qv[0] + qv[1] * qv[1]
                            sqk = kv[0] * kv[0] + kv[1] * kv[1]
                            dqk = qv[0] * kv[0] + qv[1] * kv[1]
                            sqq, sqk, dqk = (wave_sum(v_) for v_ in (sqq, sqk, dqk))
                            if const_expr(not block_fp8 and not b2_verify):
                                pb, pa = (wave_sum(v_) for v_ in (pb, pa))
                            rq = _rsq(sqq + 1e-6) * (GDN_DK**-0.5)
                            rk = _rsq(sqk + 1e-6)
                            for i in range_constexpr(2):
                                lds_st(xs, C_Q + t * 288 + lane + 64 * i, qv[i] * rq)
                                lds_st(
                                    xs, C_Q + t * 288 + 128 + lane + 64 * i, kv[i] * rk
                                )
                            if const_expr(not block_fp8 and not b2_verify):
                                pb = pb * (am * (1.0 / 448.0)) * sb
                                pa = pa * (am * (1.0 / 448.0)) * sa
                            if lane == 0:
                                if const_expr(b2_verify):
                                    lds_st(xi, C_SC + t * 4, params[0])
                                    lds_st(xi, C_SC + t * 4 + 1, params[1])
                                else:
                                    xa = bf_round(pa) + dtb
                                    sp = (xa > 20.0).select(
                                        xa,
                                        _log2(fx.Float32(1.0) + _exp(xa))
                                        * 0.6931471805599453,
                                    )
                                    lds_st(xs, C_SC + t * 4, sigmoid(bf_round(pb)))
                                    lds_st(xs, C_SC + t * 4 + 1, _exp(nega * sp))
                                lds_st(xs, C_SC + t * 4 + 2, dqk * rq * rk)
                    gpu.barrier()
                    NQ4 = KPT // 4
                    if const_expr(not b2_verify):
                        nw = fx.Float32(
                            bo.buffer_load(
                                _rsrc(ptr(layer, LY.P_NORM_W)),
                                s * ROWS + j,
                                vec_width=1,
                                dtype=T.f32,
                            )
                        )

                    def rowsum2(a_, b_):
                        if const_expr(b2_verify):
                            # rotations of the 16-lane row: every lane gets the row sum
                            assert RPT == 16
                            for off in C_RED:
                                a_ = row_add(a_, "row_ror", off)
                                b_ = row_add(b_, "row_ror", off)
                            return a_, b_
                        for off in C_RED:
                            a_ = _xred(a_, off, lambda x_, y_: x_ + y_)
                            b_ = _xred(b_, off, lambda x_, y_: x_ + y_)
                        return a_, b_

                    # gated delta rule, token by token: o_t = decay (S q) + vnew (k . q) needs only S of the previous
                    # step, so the two row reductions of a token run side by side; the R requests' chains are
                    # independent and run interleaved (step j of every request, then step j + 1)
                    svs = [
                        [sts[r_][q][e] for q in range(NQ4) for e in range(4)]
                        for r_ in range(R)
                    ]

                    def store_state(r_, j_, sv):
                        """intermediate_ssm[request r_][step j_] := the state after token j_."""
                        for q in range_constexpr(NQ4):
                            st4 = fx.Vector.from_elements(
                                sv[4 * q : 4 * q + 4], fx.Float32
                            )
                            off = r_ * issm_row + j_ * LY.SSM_STEP_WORDS + srow + 4 * q
                            if const_expr(ssm_bf16):
                                bo.buffer_store(
                                    st4.to(fx.BFloat16).bitcast(fx.Int32),
                                    r_is,
                                    off // 2,
                                )
                            else:
                                bo.buffer_store(st4, r_is, off)

                    # NT <= 4: the per-token state stores are issued after the og / ssq puts (they would otherwise
                    # sit in the memory queue ahead of them); the states stay in registers until then
                    DEFER_ST = NT <= 4
                    pend = []
                    own_o = c == 0
                    # b/a rows are dead: lanes c != 0 store their (unused) o here, no branch
                    o_junk = C_BA + tid
                    if const_expr(b2_verify):

                        def pair(a, b):
                            return fx.Vector.from_elements([a, b], fx.Float32)

                        # the lane's two states run as the two halves of packed f32 operations,
                        # each with the FMA and reduction order of the per-row code
                        req = wave // (WAVES // 2)
                        states2 = [pair(svs[0][e], svs[1][e]) for e in range(KPT)]
                        for step in range_constexpr(L):
                            token = req * L + step
                            kk, qq = [], []
                            for q in range_constexpr(NQ4):
                                off = C_Q + token * 288 + c * KPT + 4 * q
                                qv = fx.ptr_load(xs + off, result_type=v4f)
                                kv = fx.ptr_load(xs + off + 128, result_type=v4f)
                                qq.extend([pair(qv[e], qv[e]) for e in range(4)])
                                kk.extend([pair(kv[e], kv[e]) for e in range(4)])
                            v = pair(
                                lds_ld(xs, C_Q + token * 288 + 256 + j),
                                lds_ld(xs, C_Q + token * 288 + 256 + j + ROWS // 2),
                            )
                            scalars = [
                                lds_ld(xs, C_SC + token * 4 + i) for i in range(3)
                            ]
                            beta, decay, kq = [pair(x, x) for x in scalars]
                            sk2 = states2[0] * kk[0]
                            sq2 = states2[0] * qq[0]
                            for e in range_constexpr(1, KPT):
                                sk2 = sk2 + states2[e] * kk[e]
                                sq2 = sq2 + states2[e] * qq[e]
                            sk0, sq0 = rowsum2(sk2[0], sq2[0])
                            sk1, sq1 = rowsum2(sk2[1], sq2[1])
                            delta = (v - decay * pair(sk0, sk1)) * beta
                            output = decay * pair(sq0, sq1) + delta * kq
                            states2 = [
                                states2[e] * decay + kk[e] * delta for e in range(KPT)
                            ]
                            for side in range_constexpr(2):
                                at = (
                                    req * issm_row
                                    + step * LY.SSM_STEP_WORDS
                                    + srow
                                    + side * (ROWS // 2) * GDN_DK
                                )
                                st = fx.Vector.from_elements(
                                    [x[side] for x in states2], fx.Float32
                                )
                                bo.buffer_store(
                                    st.to(fx.BFloat16).bitcast(fx.Int32),
                                    r_is,
                                    at // 2,
                                    cache_modifier=CM_NT,
                                )
                                lds_st(
                                    xs,
                                    own_o.select(
                                        C_O + token * 32 + j + side * (ROWS // 2),
                                        o_junk,
                                    ),
                                    output[side],
                                )
                    else:
                        for j_ in range_constexpr(L):
                            for r_ in range_constexpr(R):
                                t = r_ * L + j_
                                sv = svs[r_]
                                qq = [
                                    fx.Vector(
                                        fx.ptr_load(
                                            xs + (C_Q + t * 288 + c * KPT + 4 * q),
                                            result_type=v4f,
                                        )
                                    )
                                    for q in range(NQ4)
                                ]
                                kk = [
                                    fx.Vector(
                                        fx.ptr_load(
                                            xs
                                            + (C_Q + t * 288 + 128 + c * KPT + 4 * q),
                                            result_type=v4f,
                                        )
                                    )
                                    for q in range(NQ4)
                                ]
                                vj = lds_ld(xs, C_Q + t * 288 + 256 + j)
                                beta = lds_ld(xs, C_SC + t * 4)
                                decay = lds_ld(xs, C_SC + t * 4 + 1)
                                kq = lds_ld(xs, C_SC + t * 4 + 2)
                                kf = [kk[q][e] for q in range(NQ4) for e in range(4)]
                                qf = [qq[q][e] for q in range(NQ4) for e in range(4)]
                                sk = sv[0] * kf[0]
                                sq_ = sv[0] * qf[0]
                                for e in range_constexpr(1, KPT):
                                    sk = sk + sv[e] * kf[e]
                                    sq_ = sq_ + sv[e] * qf[e]
                                sk, sq_ = rowsum2(sk, sq_)
                                vnew = (vj - decay * sk) * beta
                                o = decay * sq_ + vnew * kq
                                sv = [sv[e] * decay + kf[e] * vnew for e in range(KPT)]
                                svs[r_] = sv
                                if const_expr(DEFER_ST):
                                    pend.append((r_, j_, sv))
                                else:
                                    store_state(r_, j_, sv)
                                lds_st(xs, own_o.select(C_O + t * 32 + j, o_junk), o)
                    gpu.barrier()
                    if const_expr(NORM_IN_OP):
                        # outputs (no core-internal hand-off): og = bf16(o w sigmoid(z)) un-normalized, and per (row, task)
                        # the sum of squares of o and max |og| as one 16-byte put; out_proj reduces the head's CSPLIT ssq
                        # partials to the gated-RMS rstd and applies it while quantizing og to FP8
                        nwl = fx.Float32(
                            bo.buffer_load(
                                _rsrc(ptr(layer, LY.P_NORM_W)),
                                s * ROWS + fx.min(lane, ROWS - 1),
                                vec_width=1,
                                dtype=T.f32,
                            )
                        )
                        for t0 in range_constexpr(0, NT, WAVES):
                            if wave + t0 < NT:
                                t = wave + t0
                                jl = fx.min(lane, ROWS - 1)
                                ov = (lane < ROWS).select(
                                    lds_ld(xs, C_O + t * 32 + jl), fx.Float32(0.0)
                                )
                                og = bf_round(
                                    ov * nwl * sigmoid(lds_ld(xs, C_Z + t * 32 + jl))
                                )
                                nb_ = _xshfl(og, 1)
                                if (lane < ROWS) & (lane % 2 == 0):
                                    put_bf(
                                        mb(layer, "og"),
                                        t * (GDN_VAL_DIM // 2)
                                        + (h * GDN_DK + s * ROWS + lane) // 2,
                                        og,
                                        nb_,
                                    )
                                ss = wave_sum(ov * ov)
                                gm = fx.max(og, -og)
                                for off in (32, 16, 8, 4, 2, 1):
                                    gm = _xred(gm, off, fx.max)
                                if lane == 0:
                                    put2(
                                        mb(layer, "og_amax"),
                                        (t * C_TASKS + bc) * 2,
                                        ss,
                                        gm,
                                    )
                    else:
                        # outputs: per-(row, task) sum of squares of o; then, with the head's 4 split partials, the gated
                        # RMS-normalized og = bf16(o rstd w sigmoid(z)) (one rounding, as SGLang's fused gated norm) and its
                        # per-(row, task) max |og| (the out_proj FP8 activation scale)
                        for t0 in range_constexpr(0, NT, WAVES):
                            if wave + t0 < NT:
                                t = wave + t0
                                ov = (lane < ROWS).select(
                                    lds_ld(xs, C_O + t * 32 + fx.min(lane, ROWS - 1)),
                                    fx.Float32(0.0),
                                )
                                ss = wave_sum(ov * ov)
                                if lane == 0:
                                    put(mb(layer, "ssq"), t * C_TASKS + bc, ss)
                        nwl = fx.Float32(
                            bo.buffer_load(
                                _rsrc(ptr(layer, LY.P_NORM_W)),
                                s * ROWS + fx.min(lane, ROWS - 1),
                                vec_width=1,
                                dtype=T.f32,
                            )
                        )
                        for t0 in range_constexpr(0, NT, WAVES):
                            if wave + t0 < NT:
                                t = wave + t0
                                sq = poll(
                                    [
                                        (
                                            mb(layer, "ssq"),
                                            t * C_TASKS + h * CSPLIT + p,
                                            1,
                                        )
                                        for p in range(CSPLIT)
                                    ]
                                )
                                tot = sq[0][0].bitcast(fx.Float32)
                                for p in range_constexpr(1, CSPLIT):
                                    tot = tot + sq[p][0].bitcast(fx.Float32)
                                rs = _rsq(tot * (1.0 / GDN_DK) + EPS)
                                jl = fx.min(lane, ROWS - 1)
                                on = lds_ld(xs, C_O + t * 32 + jl) * rs * nwl
                                og = bf_round(
                                    on * sigmoid(lds_ld(xs, C_Z + t * 32 + jl))
                                )
                                og = (lane < ROWS).select(og, fx.Float32(0.0))
                                if const_expr(not block_fp8):
                                    gm = fx.max(og, -og)
                                    for off in (32, 16, 8, 4, 2, 1):
                                        gm = _xred(gm, off, fx.max)
                                    if lane == 0:
                                        put(mb(layer, "og_amax"), t * C_TASKS + bc, gm)
                                nb_ = _xshfl(og, 1)
                                if (lane < ROWS) & (lane % 2 == 0):
                                    put_bf(
                                        mb(layer, "og"),
                                        t * (GDN_VAL_DIM // 2)
                                        + (h * GDN_DK + s * ROWS + lane) // 2,
                                        og,
                                        nb_,
                                    )
                    for k_ in range_constexpr(len(pend)):
                        store_state(*pend[k_])
                    gpu.barrier()

            # ---- norm + out_proj + combine
            def out_proj_bf16(layer, src):
                """The native FP8 checkpoint's row-major BF16 out projection."""
                if bid < LY.OUT_RG:
                    rw = _rsrc(ptr(layer, LY.P_OUT))
                    CPW = GDN_VAL_DIM // 64 // WAVES
                    acc = zero_acc()
                    stage_bf16_mb(
                        mb(layer, "og"), GDN_VAL_DIM, ACT, S_OG, batch=OG_BATCH
                    )
                    for j0 in range_constexpr(0, CPW, 3):
                        units = [
                            unit_bf16(
                                rw,
                                bid,
                                wave * CPW + j,
                                GDN_VAL_DIM // 64,
                                bcol(ACT, S_OG, (wave * CPW + j) * 32),
                                row_major=True,
                            )
                            for j in range(j0, min(j0 + 3, CPW))
                        ]
                        acc = mma_units(acc, units)
                        _pin(acc, mem=True)
                    store_acc(acc)
                    gpu.barrier()
                    combine_rows(
                        layer,
                        "a",
                        src,
                        bid,
                        lambda p, t: (
                            bf_round(red_rows(0, WAVES, 2 * p, t)),
                            bf_round(red_rows(0, WAVES, 2 * p + 1, t)),
                        ),
                        mb(layer, "h1"),
                        mb(layer, "h1ssq"),
                    )
                    gpu.barrier()

            def stage_out_proj(layer, src, kind):
                """W8A8 out_proj (GDN) / o_proj (QSA) + combine. The activation (GDN: the gated-RMS-normalized og, QSA: the
                merged attention output) is quantized per row with the scale from the producers' max |og| partials;
                output = acc x weight row scale x activation scale. GDN under NORM_IN_OP: og arrives un-normalized and is
                quantized with the per (row, head) factor OPINV = rstd x 448 / amax(normalized row)."""
                if const_expr(block_fp8):
                    out_proj_bf16(layer, src)
                    return
                # the 2-request verify places both kinds past the GDN core's CTAs
                optask = placed(C_TASKS if b2_verify else LY.op_base(kind, NT))
                is_op = optask < LY.OUT_RG
                rg = fx.min(optask, LY.OUT_RG - 1)
                r_w = rsrc_if(ptr(layer, LY.P_OUT), is_op, HIDDEN * GDN_VAL_DIM)
                r_ws = _rsrc(ptr(layer, LY.P_OUT_S))
                NKC = GDN_VAL_DIM // 128  # 48 chunks of 128 K
                NKH = NKC // OP_KS  # chunks per staged K part
                CPW = NKH // WAVES
                KP = GDN_VAL_DIM // OP_KS

                def part_units(hh):
                    part = []
                    # part hh + 1 loads stay behind part hh's MMAs
                    rg_p = rg if hh == 0 else _ordered_i32(rg)
                    for c in range_constexpr(CPW):
                        kc = hh * NKH + wave * CPW + c
                        if const_expr(b2_verify):
                            # the whole og row is staged as FP8
                            b_word = bcol8(ACT, S_OG, kc * 32)
                        elif const_expr(QB):
                            b_word = bcolq(ACT, S_OG, (kc - hh * NKH) * 64)
                        else:
                            b_word = bcol8(ACT, S_OG, (kc - hh * NKH) * 32)
                        part.append(
                            unit_f8(
                                r_w,
                                rg_p,
                                kc,
                                NKC,
                                b_word,
                                q=QB and not b2_verify,
                                # GDN with the norm in out_proj: the factor of the (row, head) chunk
                                qinv=(lambda ct, kc=kc: OPINV + tcol(ct) * GDN_HV + kc)
                                if QB and kind == "gdn" and NORM_IN_OP
                                else None,
                            )
                        )
                    return part

                gdn_inv = (
                    (lambda row, e: OPINV + row * GDN_HV + e // 128)
                    if kind == "gdn" and NORM_IN_OP
                    else None
                )
                # GDN: per (row, core task) (ssq of o, max |og|) -> the head's CSPLIT ssq partials (adjacent lanes) ->
                # gated-RMS rstd; the row amax of the normalized og = max over the tasks' rstd x max |og| (a wave's 64
                # tasks lie in one row); OPINV[t][head] = rstd x 448 / amax
                NA = C_TASKS * NT
                assert C_TASKS % 64 == 0 and GDN_DK == 128
                NIA = (NA + THREADS - 1) // THREADS
                # 16-byte polls per round (next to the out_proj weights)
                AB = min(NIA, 3)
                # S < 8 (one og part, one FP8 staging round): the scale partials are polled with the og (with the
                # bf16 staging at S = 8 this measured slower: the scale reduction then sits between the og rounds)
                GDN_FUSED = kind == "gdn" and NORM_IN_OP and not QB and OP_KS == 1

                def gdn_scale_specs(ii):
                    return [
                        (mb(layer, "og_amax"), fx.min(tid + i * THREADS, NA - 1) * 2, 2)
                        for i in ii
                    ]

                def gdn_scale_part(ii, got):
                    for k_ in range_constexpr(len(ii)):
                        i = ii[k_]
                        idx = fx.min(tid + i * THREADS, NA - 1)
                        ss = got[k_][0].bitcast(fx.Float32)
                        for off in range_constexpr(0, (CSPLIT - 1).bit_length()):
                            ss = _xred(ss, 1 << off, lambda x_, y_: x_ + y_)
                        rs = _rsq(ss * (1.0 / GDN_DK) + EPS)
                        if (lane % CSPLIT == 0) & (tid + i * THREADS < NA):
                            lds_st(
                                xs,
                                OPINV
                                + (idx // C_TASKS) * GDN_HV
                                + (idx % C_TASKS) // CSPLIT,
                                rs,
                            )
                        v = got[k_][1].bitcast(fx.Float32) * rs
                        for off in (32, 16, 8, 4, 2, 1):
                            v = _xred(v, off, fx.max)
                        if lane == 0:
                            lds_st(red, i * WAVES + wave, v)

                def gdn_scale_finish():
                    gpu.barrier()
                    if tid < NT:
                        NPR = C_TASKS // 64
                        am = lds_ld(red, tid * NPR)
                        for k_ in range_constexpr(1, NPR):
                            am = fx.max(am, lds_ld(red, tid * NPR + k_))
                        am = fx.max(am, fx.Float32(1e-12))
                        lds_st(xs, ASC + tid, am * (1.0 / 448.0))
                        lds_st(xs, AINV + tid, fx.Float32(1.0) / (am * (1.0 / 448.0)))
                    gpu.barrier()
                    for q0 in range_constexpr(0, NT * GDN_HV, THREADS):
                        q = tid + q0
                        if q < NT * GDN_HV:
                            lds_st(
                                xs,
                                OPINV + q,
                                lds_ld(xs, OPINV + q) * lds_ld(xs, AINV + q // GDN_HV),
                            )
                    gpu.barrier()

                def gdn_scale_all(got):
                    gdn_scale_part(list(range(NIA)), got)
                    gdn_scale_finish()

                gdn_extra = (
                    (gdn_scale_specs(list(range(NIA))), gdn_scale_all)
                    if GDN_FUSED
                    else None
                )

                units0 = part_units(0)
                if const_expr(b2_verify):
                    # one CTA a row quantizes og once; the out_proj CTAs receive the FP8 rows
                    assert OP_KS == 1
                    if bid >= G - NT:
                        quantize_row(layer, mb(layer, "og"), GDN_VAL_DIM)
                    if is_op:
                        receive_packed(layer, GDN_VAL_DIM, S_OG)
                        store_acc(mma_units(zero_acc(), units0))
                        gpu.barrier()

                        def out_pair(p, t):
                            row = p * 2
                            at = (row // 4) * 64 + t * 4 + row % 4
                            a, b = fx.Float32(0.0), fx.Float32(0.0)
                            for w in range_constexpr(WAVES):
                                pair = fx.ptr_load(
                                    red + at + w * 256,
                                    result_type=fx.Vector.make_type(2, fx.Float32),
                                )
                                a = a + pair[0]
                                b = b + pair[1]
                            ws = fx.Vector(
                                bo.buffer_load(
                                    r_ws, rg * 16 + row, vec_width=2, dtype=T.f32
                                )
                            )
                            scale = lds_ld(xs, ASC + t)
                            return a * ws[0] * scale, b * ws[1] * scale

                        combine_rows(
                            layer,
                            "a",
                            src,
                            rg,
                            out_pair,
                            mb(layer, "h1"),
                            mb(layer, "h1ssq"),
                        )
                        gpu.barrier()
                else:
                    if is_op:
                        # og part 0 lands while the producers' amax partials are reduced below
                        if const_expr(QB):
                            stage_bf16_mb(
                                mb(layer, "og"),
                                KP,
                                ACT,
                                S_OG,
                                batch=OG_BATCH,
                                row_elems=GDN_VAL_DIM,
                            )
                        og_amax = mb(layer, "og_amax")
                        if const_expr(kind == "gdn"):
                            if const_expr(NORM_IN_OP and not GDN_FUSED):
                                for i0 in range_constexpr(0, NIA, AB):
                                    ii = list(range(i0, min(i0 + AB, NIA)))
                                    gdn_scale_part(ii, poll(gdn_scale_specs(ii)))
                                gdn_scale_finish()
                            if const_expr(not NORM_IN_OP):
                                # row amax = max over the core tasks' max |og| (a wave's 64 tasks lie in one row)
                                NA0 = C_TASKS * NT
                                assert C_TASKS % 64 == 0
                                NIA0 = (NA0 + THREADS - 1) // THREADS
                                # S <= 16: one poll round; S = 32: one partial at a time (next to the out_proj weights)
                                vam = (
                                    poll(
                                        [
                                            (
                                                og_amax,
                                                fx.min(tid + i * THREADS, NA0 - 1),
                                                1,
                                            )
                                            for i in range(NIA0)
                                        ]
                                    )
                                    if NT <= 16
                                    else None
                                )
                                for i in range_constexpr(NIA0):
                                    if const_expr(NT <= 16):
                                        v = vam[i][0].bitcast(fx.Float32)
                                    else:
                                        v = poll(
                                            [
                                                (
                                                    og_amax,
                                                    fx.min(tid + i * THREADS, NA0 - 1),
                                                    1,
                                                )
                                            ]
                                        )[0][0].bitcast(fx.Float32)
                                    for off in (32, 16, 8, 4, 2, 1):
                                        v = _xred(v, off, fx.max)
                                    if lane == 0:
                                        lds_st(red, i * WAVES + wave, v)
                                gpu.barrier()
                                if tid < NT:
                                    NPR = C_TASKS // 64
                                    am = lds_ld(red, tid * NPR)
                                    for k_ in range_constexpr(1, NPR):
                                        am = fx.max(am, lds_ld(red, tid * NPR + k_))
                                    am = fx.max(am, fx.Float32(1e-12))
                                    lds_st(xs, ASC + tid, am * (1.0 / 448.0))
                                    lds_st(
                                        xs,
                                        AINV + tid,
                                        fx.Float32(1.0) / (am * (1.0 / 448.0)),
                                    )
                        else:
                            if (
                                tid < NT
                            ):  # merge tasks published max |og| per (row, head)
                                got = poll(
                                    [(og_amax, tid * 24 + h_, 1) for h_ in range(24)]
                                )
                                am = got[0][0].bitcast(fx.Float32)
                                for h_ in range_constexpr(1, 24):
                                    am = fx.max(am, got[h_][0].bitcast(fx.Float32))
                                am = fx.max(am, fx.Float32(1e-12))
                                lds_st(xs, ASC + tid, am * (1.0 / 448.0))
                                lds_st(
                                    xs,
                                    AINV + tid,
                                    fx.Float32(1.0) / (am * (1.0 / 448.0)),
                                )
                        gpu.barrier()
                    if is_op:
                        if const_expr(not QB):
                            stage_f8_mb(
                                mb(layer, "og"),
                                KP,
                                ACT,
                                S_OG,
                                row_elems=GDN_VAL_DIM,
                                amax_known=True,
                                batch=OG_BATCH,
                                inv_of=gdn_inv,
                                extra=gdn_extra,
                            )
                    if is_op:
                        # K part hh + 1: weights issued before the MMA of part hh (the og polls of part hh are done)
                        nxt = part_units(1) if OP_KS > 1 else None
                        acc = mma_units(zero_acc(), units0)
                        for hh in range_constexpr(1, OP_KS):
                            cur = nxt
                            nxt = part_units(hh + 1) if hh + 1 < OP_KS else None
                            _pin(
                                acc
                            )  # part hh - 1 MMAs complete before part hh is staged
                            gpu.barrier()
                            if const_expr(QB):
                                stage_bf16_mb(
                                    mb(layer, "og"),
                                    KP,
                                    ACT,
                                    S_OG,
                                    batch=OG_BATCH,
                                    row_elems=GDN_VAL_DIM,
                                    elem0=hh * KP,
                                )
                            else:
                                stage_f8_mb(
                                    mb(layer, "og"),
                                    KP,
                                    ACT,
                                    S_OG,
                                    row_elems=GDN_VAL_DIM,
                                    elem0=hh * KP,
                                    amax_known=True,
                                    batch=OG_BATCH,
                                    inv_of=gdn_inv,
                                )
                            acc = mma_units(acc, cur)
                        store_acc(acc)
                        gpu.barrier()
                        for p0 in range_constexpr(0, 16 * NT, THREADS):
                            q = tid + p0
                            if q < 16 * NT:
                                r = q % 16
                                t = q // 16
                                ws = fx.Float32(
                                    bo.buffer_load(
                                        r_ws, rg * 16 + r, vec_width=1, dtype=T.f32
                                    )
                                )
                                ov_ = (
                                    red_rows(0, WAVES, r, t) * ws * lds_ld(xs, ASC + t)
                                )
                                lds_st(xs, OUTS + q, ov_)
                        gpu.barrier()
                        combine_rows(
                            layer,
                            "a",
                            src,
                            rg,
                            lambda p, t: (
                                lds_ld(xs, OUTS + t * 16 + 2 * p),
                                lds_ld(xs, OUTS + t * 16 + 2 * p + 1),
                            ),
                            mb(layer, "h1"),
                            mb(layer, "h1ssq"),
                        )
                        gpu.barrier()

            # ---- MoE
            def stage_router(layer, base):
                rtask = placed(base)
                if rtask < LY.ROUTER_RG:
                    logit = mb(layer, "logit")

                    def emit(i, rg):
                        for p0 in range_constexpr(0, 16 * NT, THREADS):
                            q = tid + p0
                            if q < 16 * NT:
                                put(
                                    logit,
                                    (q // 16) * LY.ROUTER_ROWS + rg * 16 + q % 16,
                                    red_rows(0, WAVES, q % 16, q // 16),
                                )

                    act_gemm(
                        stage_mb_phase(mb(layer, "m.mixx")),
                        _rsrc(ptr(layer, LY.P_ROUTER)),
                        1,
                        lambda i: rtask,
                        emit,
                    )

                if const_expr(b2_verify):
                    if bid >= G - NT:
                        t = bid - (G - NT)
                        if wave == 0:
                            topk_row(mb(layer, "logit"), t, 64)
                        gpu.barrier()
                        if tid <= TOPK:
                            index = t * 16 + tid
                            eid = (tid < TOPK).select(
                                lds_ld(xi, TOPI + index), fx.Int32(LY.SHARED_EXPERT)
                            )
                            weight = (tid < TOPK).select(
                                lds_ld(xs, TOPW + index), lds_ld(xs, SHG + t)
                            )
                            bo.buffer_store(
                                fx.Vector.from_elements(
                                    [eid, tag, weight.bitcast(fx.Int32), tag], fx.Int32
                                ),
                                _rsrc(verify_buffer(layer, ROUTE_OFF)),
                                index * 4,
                                cache_modifier=CM_DEV,
                            )

            def sort_desc(ks, ids, pairs):
                """Compare-exchange (key, id) lists per lane over pairs (a, b), a receiving the larger: keys
                descending (unsigned), ties lower id first."""
                for a_, b_ in pairs:
                    first = (fx.Uint32(ks[a_]) > fx.Uint32(ks[b_])) | (
                        (ks[a_] == ks[b_]) & (ids[a_] < ids[b_])
                    )
                    ka, kb2, ia, ib = ks[a_], ks[b_], ids[a_], ids[b_]
                    ks[a_], ks[b_] = first.select(ka, kb2), first.select(kb2, ka)
                    ids[a_], ids[b_] = first.select(ia, ib), first.select(ib, ia)
                return ks, ids

            def half_umax(v):
                """Unsigned max over the 32 lanes of a half wave."""

                def umax(a, b):
                    return (fx.Uint32(a) > fx.Uint32(b)).select(a, b)

                for off in (16, 8, 4, 2, 1):
                    v = _xred(v, off, umax)
                return v

            def topk_row(logit, t, width, ok=None):
                """Top-10 of row t's router logits (softmax renormalized) + shared gate -> LDS on a wave (width 64)
                or a half wave (width 32, rows with a false ok are skipped): each lane sorts its 512 / width logits,
                then every round takes the lanes' maximum head."""
                NI = N_EXPERTS // width
                ll = lane if width == 64 else lane % 32
                extra = () if ok is None else (ok,)
                got = poll(
                    [
                        (logit, t * LY.ROUTER_ROWS + ll + width * i, 1) + extra
                        for i in range(NI)
                    ]
                    + [(logit, t * LY.ROUTER_ROWS + N_EXPERTS, 1) + extra]
                )
                if const_expr(b2_verify and width == 64):
                    # Use the leading score bits plus the inverted expert ID
                    # for a single unsigned max per rank. If a score bucket
                    # spans two of the first eleven ranks, resolve at full precision.
                    score_buf = GU_ACT + NT * S_GU + t * N_EXPERTS
                    heads = []
                    for i in range_constexpr(NI):
                        bits = got[i][0]
                        key = (bits >= 0).select(bits ^ fx.Int32(-(2**31)), ~bits)
                        eid = lane + 64 * i
                        lds_st(xi, score_buf + eid, bits)
                        heads.append(fx.Uint32((key & fx.Int32(-512)) | (511 - eid)))
                    for i, j in _MERGE_SORT_8:
                        hi = fx.max(heads[i], heads[j])
                        lo = fx.min(heads[i], heads[j])
                        heads[i], heads[j] = hi, lo
                    heads.append(fx.Uint32(0))
                    selected = fx.Int32(0)
                    ambiguous = fx.Int32(0)
                    previous = fx.Int32(0)
                    for rank in range_constexpr(TOPK + 1):
                        best = _wave_umax(fx.Int32(heads[0]))
                        if const_expr(rank > 0):
                            ambiguous = ambiguous | (
                                ((best ^ previous) & fx.Int32(-512)) == 0
                            ).select(fx.Int32(1), fx.Int32(0))
                        selected = (lane == rank).select(511 - (best & 511), selected)
                        previous = best
                        if const_expr(rank < TOPK):
                            pop = fx.Int32(heads[0]) == best
                            heads = [
                                pop.select(heads[i + 1], heads[i]) for i in range(NI)
                            ] + [heads[-1]]
                    if ambiguous == 0:
                        rocdl.s_waitcnt(lgkmcnt=0)
                        value = lds_ld(xs, score_buf + selected)
                        peak = fx.Int32(
                            rocdl.readlane(T.i32, value.bitcast(fx.Int32), fx.Int32(0))
                        ).bitcast(fx.Float32)
                        w = _exp(value - peak)
                        total = fx.Int32(
                            rocdl.readlane(T.i32, w.bitcast(fx.Int32), fx.Int32(0))
                        ).bitcast(fx.Float32)
                        for i in range_constexpr(1, TOPK):
                            total = total + fx.Int32(
                                rocdl.readlane(T.i32, w.bitcast(fx.Int32), fx.Int32(i))
                            ).bitcast(fx.Float32)
                        if lane < TOPK:
                            lds_st(xi, TOPI + t * 16 + lane, selected)
                            lds_st(xs, TOPW + t * 16 + lane, w * _rcp(total))
                            lds_st(xi, FLAG + selected, fx.Int32(1))
                        if lane == 0:
                            lds_st(xs, SHG + t, sigmoid(got[NI][0].bitcast(fx.Float32)))
                    else:
                        emit_full_topk(got, t, width, ok, ll)
                else:
                    emit_full_topk(got, t, width, ok, ll)

            def emit_full_topk(got, t, width, ok, ll):
                NI = N_EXPERTS // width
                ks = []
                for i in range_constexpr(NI):
                    kb = got[i][0]
                    ks.append((kb >= 0).select(kb ^ fx.Int32(-(2**31)), ~kb))
                ids = [ll + width * i for i in range(NI)]
                if const_expr(width == 64):
                    ks, ids = sort_desc(ks, ids, _MERGE_SORT_8)
                    lane_max = _wave_umax
                else:
                    ks, ids = sort_desc(ks, ids, _bitonic_pairs(NI))
                    lane_max = half_umax
                if const_expr(b2_verify and width == 64):
                    order = fx.Int32(0)
                    for i in range_constexpr(NI):
                        order = order | ((ids[i] // width) << (3 * i))
                ks = ks + [fx.Int32(0)]
                ids = ids + [fx.Int32(N_EXPERTS)]
                sel_k, sel_i = [], []
                for r in range_constexpr(TOPK):
                    m = lane_max(ks[0])
                    if const_expr(b2_verify and width == 64):
                        head_id = lane + (order & 7) * width
                        winners = ballot(ks[0] == m)
                        first = fx.Int32(
                            llvm.call_intrinsic(
                                T.i64,
                                "llvm.cttz.i64",
                                [winners.ir_value(), fx.Boolean(False).ir_value()],
                                [],
                                [],
                            )
                        )
                        expert = fx.Int32(rocdl.readlane(T.i32, head_id, first))
                        if (winners & (winners - 1)) != 0:
                            winner = lane_max(
                                (ks[0] == m).select(
                                    (N_EXPERTS - 1) - head_id, fx.Int32(0)
                                )
                            )
                            expert = (N_EXPERTS - 1) - winner
                        hit = (ks[0] == m) & (head_id == expert)
                        order = hit.select(order.shrui(fx.Int32(3)), order)
                        ks = [hit.select(ks[i + 1], ks[i]) for i in range(NI)] + [
                            ks[NI]
                        ]
                    else:
                        winner = lane_max(
                            (ks[0] == m).select((N_EXPERTS - 1) - ids[0], fx.Int32(0))
                        )
                        expert = (N_EXPERTS - 1) - winner
                        hit = (ks[0] == m) & (ids[0] == expert)
                        ks = [hit.select(ks[i + 1], ks[i]) for i in range(NI)] + [
                            ks[NI]
                        ]
                        ids = [hit.select(ids[i + 1], ids[i]) for i in range(NI)] + [
                            ids[NI]
                        ]
                    sel_k.append(m)
                    sel_i.append(expert)
                lg = [
                    (sel_k[r] < 0)
                    .select(sel_k[r] ^ fx.Int32(-(2**31)), ~sel_k[r])
                    .bitcast(fx.Float32)
                    for r in range(TOPK)
                ]
                ws = [_exp(lg[r] - lg[0]) for r in range(TOPK)]
                tot = ws[0]
                for r in range_constexpr(1, TOPK):
                    tot = tot + ws[r]
                inv = _rcp(tot)
                write = ll == 0
                if const_expr(ok is not None):
                    write = ok & write
                if write:
                    for r in range_constexpr(TOPK):
                        lds_st(xi, TOPI + t * 16 + r, fx.Int32(sel_i[r]))
                        lds_st(xs, TOPW + t * 16 + r, ws[r] * inv)
                        lds_st(xi, FLAG + sel_i[r], fx.Int32(1))
                    lds_st(xs, SHG + t, sigmoid(got[NI][0].bitcast(fx.Float32)))

            def route(layer):
                """Every CTA: per-row top-10, union of the selected experts (sorted by id) + shared expert as slots."""
                logit = mb(layer, "logit")
                if const_expr(b2_verify):
                    lds_st(xi, EXPERT_RANKS + tid, fx.Int32(0))
                else:
                    lds_st(xi, FLAG + tid, fx.Int32(0))
                gpu.barrier()
                if const_expr(b2_verify):
                    if (tid < NT * 16) & (tid % 16 <= TOPK):
                        v = poll([(verify_buffer(layer, ROUTE_OFF), 2 * tid, 2)])[0]
                        if tid % 16 < TOPK:
                            lds_st(xi, TOPI + tid, v[0])
                            lds_st(xi, TOPW + tid, v[1])
                            # rank + 1 of the expert in row t, 4 bits a row
                            code = (tid % 16 + 1) << ((tid // 16) * 4)
                            fx.atomic_or(
                                xi + EXPERT_RANKS + v[0], code, syncscope="workgroup"
                            )
                        else:
                            lds_st(xi, SHG + tid // 16, v[1])
                elif const_expr(NT <= WAVES):
                    if wave < NT:
                        topk_row(logit, wave, 64)
                else:  # two rows per wave (half waves), S / 16 rounds
                    for t0 in range_constexpr(0, NT, 2 * WAVES):
                        t = t0 + 2 * wave + lane // 32
                        topk_row(logit, fx.min(t, NT - 1), 32, t < NT)
                gpu.barrier()
                if const_expr(b2_verify):
                    f = (lds_ld(xi, EXPERT_RANKS + tid) != 0).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                else:
                    f = lds_ld(xi, FLAG + tid)
                incl = fx.coop.warp_inclusive_scan(f, fx.ReductionOp.ADD, width=64)
                wtot = fx.Int32(rocdl.readlane(T.i32, fx.Int32(incl), fx.Int32(63)))
                if lane == 63:
                    lds_st(xi, WTOT + wave, wtot)
                gpu.barrier()
                before = fx.Int32(0)
                total = fx.Int32(0)
                for w in range_constexpr(WAVES):
                    wc = lds_ld(xi, WTOT + w)
                    before = before + (wave > w).select(wc, fx.Int32(0))
                    total = total + wc
                slot = before + incl - f
                if const_expr(not b2_verify):
                    gpu.barrier()  # FLAG (aliasing SLOT_OF) fully read
                if f != 0:
                    lds_st(xi, SLOT_E + slot, tid)
                    lds_st(xi, SLOT_OF + tid, slot)
                if tid == 0:
                    lds_st(xi, SLOT_E + total, fx.Int32(LY.SHARED_EXPERT))
                    lds_st(xi, NSV, total + 1)
                gpu.barrier()

            def n_slots():
                return _uniform(lds_ld(xi, NSV))

            def pair_rank(t, sl, e, ns):
                """Rank of expert e (slot sl) in row t's top-10 (10: the shared slot; -1: not routed)."""
                if const_expr(b2_verify):
                    bits = lds_ld(xi, EXPERT_RANKS + fx.min(e, N_EXPERTS - 1))
                    rank = (bits.shrui(4 * t) & fx.Int32(15)) - 1
                    return (sl == ns - 1).select(fx.Int32(TOPK), rank)
                rk = (sl == ns - 1).select(fx.Int32(TOPK), fx.Int32(-1))
                for r in range_constexpr(TOPK):
                    rk = (lds_ld(xi, TOPI + t * 16 + r) == e).select(fx.Int32(r), rk)
                return rk

            def pair_weight(t, rk):
                if const_expr(b2_verify):
                    index = t * 16 + fx.min(fx.max(rk, 0), TOPK - 1)
                    return (rk == TOPK).select(
                        lds_ld(xs, SHG + t), lds_ld(xs, TOPW + index)
                    )
                w = lds_ld(xs, SHG + t)
                for r in range_constexpr(TOPK):
                    w = (rk == r).select(lds_ld(xs, TOPW + t * 16 + r), w)
                return w

            def put4(base_addr, i, vals):
                """Tagged pairs i .. i + 3 := vals (two 16-byte stores)."""
                for h_ in range_constexpr(2):
                    bo.buffer_store(
                        fx.Vector.from_elements(
                            [
                                vals[2 * h_].bitcast(fx.Int32),
                                tag,
                                vals[2 * h_ + 1].bitcast(fx.Int32),
                                tag,
                            ],
                            fx.Int32,
                        ),
                        _rsrc(base_addr),
                        (i + 2 * h_) * 2,
                        cache_modifier=CM_DEV,
                    )

            def wave_mma(unit_fn, n_units, piece, acc_of=None, nacc=1, stage=None):
                """One wave's accumulator(s) over units 0 .. n_units - 1 (unit u -> accumulator acc_of(u)), issued in
                pieces (piece k + 1's weights in flight during piece k's MMAs). stage(): called once the first
                piece's weights are issued."""
                accs = [zero_acc() for _ in range(nacc)]
                starts = list(range(0, n_units, piece))
                cur = [unit_fn(u) for u in range(0, min(piece, n_units))]
                if const_expr(stage is not None):
                    stage()
                for i_, s0 in enumerate(starts):
                    nxt = None
                    if i_ + 1 < len(starts):
                        nxt = [
                            unit_fn(u)
                            for u in range(
                                starts[i_ + 1], min(starts[i_ + 1] + piece, n_units)
                            )
                        ]
                    for a_ in range_constexpr(nacc):
                        mine = [
                            cur[k_]
                            for k_ in range(len(cur))
                            if (acc_of(s0 + k_) if acc_of else 0) == a_
                        ]
                        if const_expr(len(mine) > 0):
                            accs[a_] = mma_units(accs[a_], mine)
                    pins = []
                    for a_ in range_constexpr(nacc):
                        pins += list(accs[a_])
                    # piece k's operands are consumed before piece k + 1's LDS reads
                    _pin(pins, mem=True)
                    for a_ in range_constexpr(nacc):
                        accs[a_] = pins[a_ * len(accs[a_]) : (a_ + 1) * len(accs[a_])]
                    cur = nxt
                return accs[0] if nacc == 1 else accs

            def quantize_moe_rows(act, stride, groups):
                """Quantize each LDS 128-K group in place: the first 32 words
                of its original 64 BF16 words hold FP8, with a separate f32 scale."""
                TPG = FP8_BLOCK // 4
                GPB = THREADS // TPG
                n = NT * groups
                for it, _c in range(
                    fx.Int32(0), fx.Int32((n + GPB - 1) // GPB), 1, init=[fx.Int32(0)]
                ):
                    g = fx.Int32(it) * GPB + tid // TPG
                    if g < n:
                        q = tid % TPG
                        w = (
                            act
                            + (g // groups) * stride
                            + (g % groups) * (FP8_BLOCK // 2)
                        )
                        v0, v1 = bf2_f32(lds_ld(xi, w + q * 2))
                        v2, v3 = bf2_f32(lds_ld(xi, w + q * 2 + 1))
                        amax = fx.max(
                            fx.max(fx.max(v0, -v0), fx.max(v1, -v1)),
                            fx.max(fx.max(v2, -v2), fx.max(v3, -v3)),
                        )
                        for o in (16, 8, 4, 2, 1):
                            amax = _xred(amax, o, fx.max)
                        scale = (amax == 0.0).select(
                            fx.Float32(1.0), amax * (1.0 / 448.0)
                        )
                        inv = fx.Float32(1.0) / scale
                        lo = rocdl.cvt_pk_fp8_f32(
                            T.i32, v0 * inv, v1 * inv, fx.Int32(0), False
                        )
                        packed = rocdl.cvt_pk_fp8_f32(
                            T.i32, v2 * inv, v3 * inv, lo, True
                        )
                        lds_st(xi, w + q, fx.Int32(packed))
                        if q == 0:
                            lds_st(xs, MOE_SCALE + g, scale)
                    _ = yield [fx.Int32(0)]
                gpu.barrier()

            def unit_block_fp8(rw, rs, rg, kc, nkc, act, stride, group, groups):
                # All 16 output rows of this tile share one weight scale.
                ws = fx.Float32(
                    bo.buffer_load(
                        rs,
                        (rg // (FP8_BLOCK // 16)) * nkc + kc,
                        vec_width=1,
                        dtype=T.f32,
                    )
                )
                return unit_f8(
                    rw,
                    rg,
                    kc,
                    nkc,
                    bcol8(act, stride, group * (FP8_BLOCK // 2)),
                    coef=lambda ct: (
                        ws * lds_ld(xs, MOE_SCALE + tcol(ct) * groups + group)
                    ),
                )

            def stage_gate_up(layer):
                """Wave-level tasks (slot, 16-row gate/up tile) over all CTAs, all S rows as MFMA columns, no barriers in
                the task loop; only the routed (row, expert) pairs p = t * 11 + rank are published. KPG 1: mid[p][640] =
                silu(g) * u (bf16, the up rows of a tile are lane ^ 32); KPG 2: CTA parity = K half, f32 partials
                mid[half][p][tile * 16 + r] (the down staging sums the halves)."""
                if const_expr(b2_verify):
                    assert KPG == 1
                    kh = 0
                    cta, NCTA = bid, G
                    # a router logit tile is published only once all 8 rows of x2 are: copy x2
                    # (the payload words of its tagged pairs) straight into LDS while the
                    # router tiles left select the experts
                    poll([(mb(layer, "logit"), (bid % (N_EXPERTS // 16)) * 16, 1)])
                    row = _ordered_i32(wave)
                    bank = _rsrc(mb(layer, "m.mixx"))
                    for col in range_constexpr(0, HIDDEN // 2, 64):
                        dst = xi + GU_ACT + wave * S_GU + col
                        rocdl.raw_ptr_buffer_load_lds(
                            bank,
                            dst.llvm_ptr,
                            4,
                            (row * (HIDDEN // 2) + col + lane) * 8,
                            fx.Int32(0),
                            0,
                            CM_DEV,
                        )
                    route(layer)
                    rocdl.s_waitcnt(vmcnt=0)
                    gpu.barrier()
                elif const_expr(KPG == 1):
                    kh = 0
                    cta, NCTA = bid, G
                    # x2 lands before the router logits
                    stage_bf16_mb(mb(layer, "m.mixx"), HIDDEN, GU_ACT, S_GU)
                else:
                    kh = bid % 2
                    cta, NCTA = bid // 2, G // 2
                    stage_bf16_mb(
                        mb(layer, "m.mixx"),
                        HIDDEN // 2,
                        GU_ACT,
                        S_GU,
                        row_elems=HIDDEN,
                        elem0=kh * (HIDDEN // 2),
                    )
                if const_expr(block_fp8):
                    quantize_moe_rows(GU_ACT, S_GU, GU_KT)
                if const_expr(not b2_verify):
                    route(layer)
                gu = ptr(layer, LY.P_GU)
                gus = ptr(layer, LY.P_GU_S)
                mid = mb(layer, "mid")
                gupart = mb(layer, "gupart") if KPG == 2 else None
                ns = n_slots()
                TPS = LY.GU_PAIRS  # tasks per slot
                ntask = ns * TPS
                if const_expr(b2_verify):
                    NWV = NCTA * WAVES
                    # wave pairs; the tiles start past the router's CTAs
                    gw = (wave // 2) * (NCTA * 2) + ((cta + 96) % G) * 2 + wave % 2
                    # a short final round: tiles with separate gate and up waves, each with
                    # its whole K dot
                    tail = ntask % NWV
                    paired_tiles = fx.min(tail, NWV - tail)
                    solo_tiles = tail - paired_tiles
                    regular_tasks = ntask - paired_tiles
                else:
                    gw = cta * WAVES + wave
                    NWV = NCTA * WAVES
                    regular_tasks = ntask
                nloop = _uniform((regular_tasks - gw + NWV - 1) // NWV)
                for it, _c in range(fx.Int32(0), nloop, 1, init=[fx.Int32(0)]):
                    it = fx.Int32(it)
                    task = gw + it * NWV
                    sl = task // TPS
                    tile = task % TPS
                    e = _uniform(lds_ld(xi, SLOT_E + sl))
                    KTP = GU_KT  # 128-K chunks of this CTA's K range
                    if const_expr(block_fp8):
                        r_g = _rsrc(gu + fx.Int64(e) * LY.FP8_GU_BYTES)
                        r_s = _rsrc(
                            gus
                            + fx.Int64(e)
                            * (4 * LY.FP8_GU_SCALE[0] * LY.FP8_GU_SCALE[1])
                        )
                    else:
                        r_g = _rsrc(gu + fx.Int64(e) * LY.GU_BYTES)
                        r_s = _rsrc(gus + fx.Int64(e) * LY.GU_SBYTES)

                    def gu_unit(u):
                        k_part = u % KTP
                        kc = kh * KTP + k_part
                        if const_expr(block_fp8):
                            return unit_block_fp8(
                                r_g,
                                r_s,
                                tile + (0 if u < KTP else LY.GU_PAIRS),
                                kc,
                                HIDDEN // FP8_BLOCK,
                                GU_ACT,
                                S_GU,
                                k_part,
                                KTP,
                            )
                        return unit_mxfp4a(
                            r_g,
                            r_s,
                            tile + (0 if u < KTP else LY.UP_TILE0),
                            kc,
                            HIDDEN,
                            bcolq(GU_ACT, S_GU, k_part * 64),
                        )

                    # The gate and up halves of w13 each have their own accumulator.
                    accg, accu = wave_mma(
                        gu_unit,
                        2 * KTP,
                        4 if block_fp8 else KTP // 2,
                        acc_of=lambda u: 0 if u < KTP else 1,
                        nacc=2,
                    )
                    for ct in range_constexpr(NCT):
                        t = lane % 16 + 16 * ct
                        tc = fx.min(t, NT - 1)
                        rk = pair_rank(tc, sl, e, ns)
                        ok = (t < NT) & (rk >= 0)
                        # this lane's 4 rows of the gate tile (and of the up tile)
                        rows = 4 * (lane // 16)
                        if const_expr(KPG == 1):
                            hv = []
                            for i in range_constexpr(4):
                                g = accg[ct * 4 + i]
                                hv.append(g * sigmoid(g) * accu[ct * 4 + i])
                            if ok:
                                base = (
                                    (tc * NPAIR + rk) * MOE_INTER + tile * 16 + rows
                                ) // 2
                                put_bf(mid, base, hv[0], hv[1])
                                put_bf(mid, base + 1, hv[2], hv[3])
                        else:
                            # K half 0 publishes its f32 gate (pairs [0, 640)) / up (pairs [640, 1280)) partials; the
                            # sibling CTA's wave (half 1, same task at the same loop step) adds them
                            pidx = (
                                (tc * NPAIR + fx.max(rk, fx.Int32(0))) * (2 * MOE_INTER)
                                + tile * 16
                                + rows
                            )
                            if kh == 0:
                                if ok:
                                    put4(gupart, pidx, accg[ct * 4 : ct * 4 + 4])
                                    put4(
                                        gupart,
                                        pidx + MOE_INTER,
                                        accu[ct * 4 : ct * 4 + 4],
                                    )
                            else:
                                got_h0 = poll(
                                    [(gupart, pidx + 2 * hf, 2, ok) for hf in range(2)]
                                    + [
                                        (gupart, pidx + MOE_INTER + 2 * hf, 2, ok)
                                        for hf in range(2)
                                    ]
                                )
                                hv_h = []
                                for i in range_constexpr(4):
                                    g_h = accg[ct * 4 + i] + got_h0[i // 2][
                                        i % 2
                                    ].bitcast(fx.Float32)
                                    u_h = accu[ct * 4 + i] + got_h0[2 + i // 2][
                                        i % 2
                                    ].bitcast(fx.Float32)
                                    hv_h.append(g_h * sigmoid(g_h) * u_h)
                                if ok:
                                    base_h = (
                                        (tc * NPAIR + rk) * MOE_INTER + tile * 16 + rows
                                    ) // 2
                                    put_bf(mid, base_h, hv_h[0], hv_h[1])
                                    put_bf(mid, base_h + 1, hv_h[2], hv_h[3])
                    _ = yield [fx.Int32(0)]
                if const_expr(b2_verify):
                    if paired_tiles > 0:
                        local = (gw - solo_tiles) // 2
                        active_pair = (gw >= solo_tiles) & (local < paired_tiles)
                        which = wave % 2
                        dst = GU_ACT + NT * S_GU
                        if active_pair:
                            task = regular_tasks + local
                            sl = task // TPS
                            tile = task % TPS
                            e = _uniform(lds_ld(xi, SLOT_E + sl))
                            wr = _rsrc(gu + fx.Int64(e) * LY.GU_BYTES)
                            sr = _rsrc(gus + fx.Int64(e) * LY.GU_SBYTES)
                            rg = tile + which * LY.UP_TILE0
                            dot = wave_mma(
                                lambda k: unit_mxfp4a(
                                    wr, sr, rg, k, HIDDEN, bcolq(GU_ACT, S_GU, k * 64)
                                ),
                                HIDDEN // 128,
                                10,
                            )
                            fx.ptr_store(
                                fx.Vector.from_elements(dot, fx.Float32),
                                xs + dst + tid * 4,
                            )
                        gpu.barrier()
                        if active_pair:
                            task = regular_tasks + local
                            sl = task // TPS
                            tile = task % TPS
                            e = _uniform(lds_ld(xi, SLOT_E + sl))
                            t = lane % 16
                            rank = pair_rank(fx.min(t, NT - 1), sl, e, ns)
                            if (t < NT) & (rank >= 0):
                                init = dst + ((wave // 2) * 128 + lane) * 4 + 2 * which
                                v2f = fx.Vector.make_type(2, fx.Float32)
                                g2 = fx.ptr_load(xs + init, result_type=v2f)
                                u2 = fx.ptr_load(xs + (init + 256), result_type=v2f)
                                v0 = g2[0] * sigmoid(g2[0]) * u2[0]
                                v1 = g2[1] * sigmoid(g2[1]) * u2[1]
                                out = (
                                    ((t * NPAIR + rank) * MOE_INTER + 16 * tile) // 2
                                    + (lane // 16) * 2
                                    + which
                                )
                                put_bf(mid, out, v0, v1)
                gpu.barrier()

            def stage_down(layer, h1_src, out_global):
                """Expert-group split down projection: CTA block of group g stages mid of slots [SG g, SG g + SG)
                (routed pairs; zero for unrouted rows) once and loops over its output row groups; partials
                dpart[g][t][2560]; then CTA rg < 160 sums the groups, applies the combine and publishes h2 (+ sum-of-squares
                partials)."""
                KT = DN_KT  # 128-K chunks per slot
                NU = SG * KT
                dn = ptr(layer, LY.P_DN)
                dns = ptr(layer, LY.P_DN_S)
                mid = mb(layer, "mid")
                dpart = mb(layer, "dpart")
                ns = n_slots()
                ng = (ns + SG - 1) // SG
                if const_expr(b2_verify):
                    # every CTA in a group: the first G % ng groups get one CTA more
                    small = G // ng
                    wide = small + 1
                    extra = G - small * ng
                    end = extra * wide
                    head = bid < end
                    cpg = head.select(wide, small)
                    relative = head.select(bid, bid - end)
                    local_group = relative // cpg
                    g = head.select(local_group, local_group + extra)
                    jj = relative - local_group * cpg
                    live_g = fx.Boolean(True)
                    gc = g
                else:
                    cpg = G // ng  # CTAs per group
                    g = bid // cpg
                    jj = bid % cpg
                    live_g = g < ng
                    gc = fx.min(g, ng - 1)
                w_bytes = LY.FP8_DN_BYTES if block_fp8 else LY.DN_BYTES
                s_bytes = (
                    (4 * LY.FP8_DN_SCALE[0] * LY.FP8_DN_SCALE[1])
                    if block_fp8
                    else LY.DN_SBYTES
                )

                def expert_rsrcs():
                    rds = []
                    for sj in range_constexpr(SG):
                        sl = gc * SG + sj
                        slc = fx.min(sl, ns - 1)
                        e = _uniform(lds_ld(xi, SLOT_E + slc))
                        okl = sl < ns
                        rds.append(
                            (
                                rsrc_if(dn + fx.Int64(e) * w_bytes, okl, w_bytes),
                                rsrc_if(dns + fx.Int64(e) * s_bytes, okl, s_bytes),
                            )
                        )
                    return rds

                lookahead = []
                if const_expr(b2_verify):
                    # wave w of CTA jj: row groups jj + w cpg and the next cpg WAVES
                    jw = wave * cpg + jj
                    rds = expert_rsrcs()
                    # the first tile's weights in flight before gate/up is polled (an idle
                    # wave reads an in-bounds row of its group)
                    first_rg = fx.min(jw, LY.DN_RG - 1)
                    for u in range_constexpr(5):
                        raw = bo.buffer_load(
                            rds[u // KT][0],
                            (
                                (first_rg * (LY.MOE_INTER_PAD // 128) + u % KT) * 64
                                + lane
                            )
                            * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_NT,
                        )
                        lookahead.append(fx.Vector(raw))
                    # the slot groups of each row's routed pairs (the sorted slot union
                    # partitions them; a row meets at most NPAIR groups)
                    assert (NS_MAX + SG - 1) // SG <= 32
                    GIDS = MID + NT * S_MID
                    assert GIDS + NT * NPAIR <= PERS_OFF
                    if tid < NT:
                        active = fx.Int32(1) << ((ns - 1) // SG)
                        for rr in range_constexpr(TOPK):
                            expert = lds_ld(xi, TOPI + tid * 16 + rr)
                            slot = lds_ld(xi, SLOT_OF + expert)
                            active = active | (fx.Int32(1) << (slot // SG))
                        for rr in range_constexpr(NPAIR):
                            gid = fx.Int32(
                                llvm.call_intrinsic(
                                    T.i32,
                                    "llvm.cttz.i32",
                                    [active.ir_value(), fx.Boolean(False).ir_value()],
                                    [],
                                    [],
                                )
                            )
                            lds_st(xi, GIDS + tid * NPAIR + rr, gid)
                            active = active & (active - 1)
                # pair rank / route weight of (group slot sj, row t); zero-filled mid tile
                for q0 in range_constexpr(0, SG * NT, THREADS):
                    q = tid + q0
                    if q < SG * NT:
                        sj = q // NT
                        t = q % NT
                        sl = gc * SG + sj
                        slc = fx.min(sl, ns - 1)
                        rk = pair_rank(t, slc, lds_ld(xi, SLOT_E + slc), ns)
                        rk = (sl < ns).select(rk, fx.Int32(-1))
                        lds_st(xi, RNK + q, rk)
                        lds_st(
                            xs,
                            SWG + q,
                            (rk >= 0).select(pair_weight(t, rk), fx.Float32(0.0)),
                        )
                if const_expr(b2_verify):
                    # a half-wave stages 32 contiguous quads of a routed row (its five loads
                    # issued together); unrouted rows read one shared zero row
                    zero_row = MOE_OUTS
                    assert zero_row + MOE_INTER // 2 <= MID
                    if tid < MOE_INTER // 2:
                        lds_st(xi, zero_row + tid, fx.Int32(0))
                    gpu.barrier()
                    assert SG * NT % (2 * WAVES) == 0 and MOE_INTER % 128 == 0
                    for row0 in range_constexpr(0, SG * NT, 2 * WAVES):
                        pair_q = row0 + tid // 32
                        token = pair_q % NT
                        slot = pair_q // NT
                        rank = lds_ld(xi, RNK + pair_q)
                        if rank >= 0:
                            src = (token * NPAIR + rank) * (MOE_INTER // 2)
                            dst = MID + token * S_MID + slot * (MOE_INTER // 2)
                            words = poll(
                                [
                                    (mid, src + 2 * (lane % 32 + q), 2)
                                    for q in range(0, MOE_INTER // 4, 32)
                                ]
                            )
                            for j in range_constexpr(MOE_INTER // 128):
                                offset = 2 * (lane % 32 + 32 * j)
                                fx.ptr_store(
                                    fx.Vector.from_elements(words[j], fx.Int32),
                                    xi + (dst + offset),
                                )
                    gpu.barrier()
                    row_bases = []
                    row_coeffs = []
                    token = tcol(0)
                    for sj in range_constexpr(SG):
                        routed = lds_ld(xi, RNK + sj * NT + token) >= 0
                        row_bases.append(
                            routed.select(
                                MID + token * S_MID + sj * (MOE_INTER // 2),
                                fx.Int32(zero_row),
                            )
                        )
                        # transposed MFMA operands: a result holds four rows
                        row_coeffs.append(
                            [
                                lds_ld(
                                    xs,
                                    SWG
                                    + sj * NT
                                    + fx.min((lane // 16) * 4 + i, NT - 1),
                                )
                                for i in range(4)
                            ]
                        )
                else:
                    NZ = NT * S_MID
                    for z0 in range_constexpr(0, NZ, THREADS):
                        if tid + z0 < NZ:
                            lds_st(xi, MID + tid + z0, fx.Int32(0))
                    gpu.barrier()
                    # routed (slot, row) pairs of the group, compacted -> PLIST (wave 0)
                    PLIST = MOE_OUTS  # [SG * S] (dead until the combine)
                    if wave == 0:
                        cnt = fx.Int32(0)
                        for q0 in range_constexpr(0, SG * NT, 64):
                            q = lane + q0
                            f = (
                                (q < SG * NT)
                                & (lds_ld(xi, RNK + fx.min(q, SG * NT - 1)) >= 0)
                            ).select(fx.Int32(1), fx.Int32(0))
                            incl = fx.coop.warp_inclusive_scan(
                                f, fx.ReductionOp.ADD, width=64
                            )
                            if f != 0:
                                lds_st(xi, PLIST + cnt + incl - 1, q)
                            cnt = cnt + fx.Int32(
                                rocdl.readlane(T.i32, fx.Int32(incl), fx.Int32(63))
                            )
                        if lane == 0:
                            lds_st(xi, NSV + 1, cnt)
                    gpu.barrier()
                    npr = _uniform(lds_ld(xi, NSV + 1))
                    if live_g:
                        # stage the routed rows' mid of the group's slots: LDS [S][SG * 640] (zero elsewhere)
                        NQP = MOE_INTER // 4  # 16-byte output quads per pair
                        IB = 4  # items per thread per poll round
                        nit = npr * NQP
                        nround = (nit + THREADS * IB - 1) // (THREADS * IB)
                        for it, _c in range(fx.Int32(0), nround, 1, init=[fx.Int32(0)]):
                            it = fx.Int32(it)
                            items = []
                            for k_ in range_constexpr(IB):
                                i = (it * IB + k_) * THREADS + tid
                                ok = i < nit
                                ic = fx.min(i, nit - 1)
                                pq = lds_ld(xi, PLIST + ic // NQP)
                                kq = ic % NQP
                                sj = pq // NT
                                t = pq % NT
                                rk = fx.max(lds_ld(xi, RNK + pq), fx.Int32(0))
                                items.append((ok, t, sj, kq, rk))
                            hw = poll(
                                [
                                    (
                                        mid,
                                        ((t * NPAIR + rk) * MOE_INTER + 4 * kq) // 2,
                                        2,
                                        ok,
                                    )
                                    for ok, t, sj, kq, rk in items
                                ]
                            )
                            for n_ in range_constexpr(len(items)):
                                ok, t, sj, kq, rk = items[n_]
                                if ok:
                                    o = MID + t * S_MID + sj * (MOE_INTER // 2) + kq * 2
                                    lds_st(xi, o, hw[n_][0])
                                    lds_st(xi, o + 1, hw[n_][1])
                            _ = yield [fx.Int32(0)]
                    gpu.barrier()
                    if const_expr(block_fp8):
                        quantize_moe_rows(MID, S_MID, SG * KT)
                if const_expr(not b2_verify):
                    # wave-level row-group tasks: wave w of CTA jj takes rg = jj * 8 + w + k * cpg * 8 (all of the group's K)
                    jw = jj * WAVES + wave
                    nrg = live_g.select(
                        (LY.DN_RG - jw + cpg * WAVES - 1) // (cpg * WAVES), fx.Int32(0)
                    )
                    nrg = _uniform(nrg)
                    rds = expert_rsrcs()

                def dn_unit(u, rg, sdws, early=False):
                    sj, kt = u // KT, u % KT
                    if const_expr(block_fp8):
                        return unit_block_fp8(
                            *rds[sj],
                            rg,
                            kt,
                            KT,
                            MID,
                            S_MID,
                            sj * KT + kt,
                            SG * KT,
                        )
                    if const_expr(b2_verify):
                        return unit_mxfp4a(
                            rds[sj][0],
                            rds[sj][1],
                            rg,
                            kt,
                            LY.MOE_INTER_PAD,
                            lambda ct: row_bases[sj] + kt * 64 + (lane // 16) * 16,
                            coef=row_coeffs[sj],
                            sdw=sdws[sj][kt // 2],
                            raw=lookahead[u] if early and u < len(lookahead) else None,
                            transposed=True,
                        )
                    coef = lambda ct, sj=sj: lds_ld(xs, SWG + sj * NT + tcol(ct))
                    return unit_mxfp4a(
                        rds[sj][0],
                        rds[sj][1],
                        rg,
                        kt,
                        LY.MOE_INTER_PAD,  # w2 rows: padded K
                        bcolq(MID, S_MID, sj * (MOE_INTER // 2) + kt * 64),
                        coef=coef,
                        sdw=sdws[sj][kt // 2],
                    )

                if const_expr(b2_verify):

                    def down_tile(rg, early):
                        sdws = [
                            [
                                mxfp4a_sdw(rds[sj][1], rg, d, LY.MOE_INTER_PAD)
                                for d in range((KT + 1) // 2)
                            ]
                            for sj in range(SG)
                        ]
                        acc = wave_mma(
                            lambda u: dn_unit(u, rg, sdws, early),
                            NU,
                            KT if NU > 2 * KT else NU,
                        )
                        for i in range_constexpr(4):
                            t = (lane // 16) * 4 + i
                            if t < NT:
                                put(
                                    dpart,
                                    (gc * NT + t) * HIDDEN + rg * 16 + lane % 16,
                                    acc[i],
                                )

                    # at most 81 slots make at most 21 groups of 4: two tiles a wave cover
                    # the smallest group's row groups
                    max_groups = (min(N_EXPERTS, NT * TOPK) + 1 + SG - 1) // SG
                    assert 2 * (G // max_groups) * WAVES >= LY.DN_RG
                    if jw < LY.DN_RG:
                        down_tile(jw, True)
                    second = jw + cpg * WAVES
                    if second < LY.DN_RG:
                        down_tile(second, False)
                else:
                    for ir, _c in range(fx.Int32(0), nrg, 1, init=[fx.Int32(0)]):
                        ir = fx.Int32(ir)
                        rg = jw + ir * (cpg * WAVES)
                        if const_expr(block_fp8):
                            # Scale each K chunk before summing the expert's dot; apply the route
                            # weight only after that expert's dot is complete.
                            accs = wave_mma(
                                lambda u: dn_unit(u, rg, None),
                                NU,
                                KT,
                                acc_of=lambda u: u // KT,
                                nacc=SG,
                            )
                            acc = zero_acc()
                            for sj in range_constexpr(SG):
                                for ct in range_constexpr(NCT):
                                    weight = lds_ld(xs, SWG + sj * NT + tcol(ct))
                                    for e in range_constexpr(4):
                                        c = ct * 4 + e
                                        acc[c] = acc[c] + accs[sj][c] * weight
                        else:
                            # The task's MXFP4 scale dwords (three blocks per slot).
                            sdws = [
                                [
                                    mxfp4a_sdw(rds[sj][1], rg, d, LY.MOE_INTER_PAD)
                                    for d in range((KT + 1) // 2)
                                ]
                                for sj in range(SG)
                            ]
                            acc = wave_mma(
                                lambda u: dn_unit(u, rg, sdws),
                                NU,
                                KT if NU > 2 * KT else NU,
                            )
                        for ct in range_constexpr(NCT):
                            t = lane % 16 + 16 * ct
                            if t < NT:
                                put4(
                                    dpart,
                                    (gc * NT + t) * HIDDEN + rg * 16 + 4 * (lane // 16),
                                    acc[ct * 4 : ct * 4 + 4],
                                )
                        _ = yield [fx.Int32(0)]
                gpu.barrier()
                if const_expr(b2_verify):
                    # the combining CTAs spread over the producer groups
                    crg = (bid % 8) * (G // 8) + bid // 8
                    if crg < LY.DN_RG:
                        combine_rows(
                            layer,
                            "m",
                            h1_src,
                            crg,
                            None,
                            mb(layer, "h2"),
                            mb(layer, "h2ssq"),
                            out_global,
                            gids_base=GIDS,
                        )
                        gpu.barrier()
                else:
                    if bid < LY.DN_RG:
                        rg = bid
                        # sum the group partials of rows [16 rg, 16 rg + 16) for all rows -> LDS MOE_OUTS[t][16]
                        # (poll rounds of NGC groups, only the ng live groups)
                        NGC = 16
                        nround = (ng + NGC - 1) // NGC
                        for p0 in range_constexpr(0, 16 * NT, THREADS):
                            q = tid + p0
                            qok = q < 16 * NT
                            qc = fx.min(q, 16 * NT - 1)
                            t = qc // 16
                            r = qc % 16
                            res = None
                            for it, st in range(
                                fx.Int32(0), nround, 1, init=[fx.Float32(0.0)]
                            ):
                                it = fx.Int32(it)
                                g0 = it * NGC
                                vs = poll(
                                    [
                                        (
                                            dpart,
                                            ((g0 + i) * NT + t) * HIDDEN + rg * 16 + r,
                                            1,
                                            qok & (g0 + i < ng),
                                        )
                                        for i in range(NGC)
                                    ]
                                )
                                tot = st[0]
                                for i in range_constexpr(NGC):
                                    tot = tot + vs[i][0].bitcast(fx.Float32)
                                res = yield [tot]
                            tot = fx.Float32(
                                res[0] if isinstance(res, (list, tuple)) else res
                            )
                            if qok:
                                lds_st(
                                    xs,
                                    MOE_OUTS + q,
                                    bf_round(tot) if block_fp8 else tot,
                                )
                        gpu.barrier()
                        combine_rows(
                            layer,
                            "m",
                            h1_src,
                            rg,
                            lambda p, t: (
                                lds_ld(xs, MOE_OUTS + t * 16 + 2 * p),
                                lds_ld(xs, MOE_OUTS + t * 16 + 2 * p + 1),
                            ),
                            mb(layer, "h2"),
                            mb(layer, "h2ssq"),
                            out_global,
                        )
                        gpu.barrier()

            # ---- QSA (sparse full attention)
            GI = n_layers  # global pointer-table row

            def rtt_at(rtt_row, tok):
                return fx.Int32(bo.buffer_load(rtt_row, tok, vec_width=1, dtype=T.i32))

            def req_p0(r):
                """Position of request r's first verify token (uniform for a uniform r)."""
                return _uniform(lds_ld(xi, RQ_P0 + r))

            def rtt_row_of(r):
                """req_to_token row of request r (r uniform)."""
                return _rsrc(
                    ptr(GI, LY.G_RTT)
                    + fx.Int64(_uniform(lds_ld(xi, RQ_REQ + r))) * (rtt_stride * 4)
                )

            def find_bucket(pfx_off, n, i):
                """Bucket b < n with pfx[b] <= i < pfx[b + 1] of a prefix-sum table in LDS."""
                b = fx.Int32(0)
                for k_ in range_constexpr(1, n):
                    b = b + (i >= lds_ld(xi, pfx_off + k_)).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                return b

            def rope_axis(i):
                """MRoPE (interleaved, section 11/11/10) axis of rotary pair i < 32."""
                m3 = i % 3
                return (m3 == 1).select(
                    fx.Int32(1), ((m3 == 2) & (i < 30)).select(fx.Int32(2), fx.Int32(0))
                )

            def rope_apply(x, e, cs):
                """Neox rope of element e (< 64, lanes = elements within one wave) with partner x[e ^ 32], with the
                (cos, sin) of rope_cs (loaded ahead of the producer poll)."""
                partner = _xshfl(x, 32)
                c, sn = cs
                return (e < 32).select(x * c - partner * sn, x * c + partner * sn)

            def rope_cs(e, p3, r_cos):
                """(cos, sin) of rope element e at the position p3 (callable axis -> position)."""
                i = e % 32
                ax = rope_axis(i)
                p = (ax == 0).select(p3(0), (ax == 1).select(p3(1), p3(2)))
                c = fx.Float32(
                    fx.BFloat16(
                        bo.buffer_load(r_cos, p * 64 + i, vec_width=1, dtype=T.bf16)
                    )
                )
                sn = fx.Float32(
                    fx.BFloat16(
                        bo.buffer_load(
                            r_cos, p * 64 + 32 + i, vec_width=1, dtype=T.bf16
                        )
                    )
                )
                return c, sn

            def tok_p3(t):
                return lambda a: lds_ld(xi, POS3 + a * NT + t)

            def qp_elems(qp, specs):
                """[(t, e)] -> elements e of token t of the fused projection mailbox (one batched poll)."""
                ws = poll([(qp, t * (LY.QP_ROWS // 2) + e // 2, 1) for t, e in specs])
                out = []
                for i in range_constexpr(len(specs)):
                    lo, hi = bf2_f32(ws[i][0])
                    out.append((specs[i][1] % 2 == 0).select(lo, hi))
                return out

            def stage_qsa_proj(layer, part="all"):
                """The fused q|gate / KV / index projection: part "all" (plain order: tile bid + i G), or with the
                index-chain hoist (QH) "r0" (tile (bid + k0) % QP_RG: KV and index tiles in round 0) then, after the
                chain, "r123" (tile 256 + m of the CTAs [0, sbase), m = bid + i sbase)."""
                if const_expr(block_fp8):
                    act_gemm(
                        stage_mb_phase(mb(layer, "a.mixx")),
                        None,
                        (LY.QP_RG + G - 1) // G,
                        lambda i: fx.min(bid + i * G, LY.QP_RG - 1),
                        emit_bf_rows(
                            mb(layer, "qp"),
                            LY.QP_ROWS // 2,
                            valid=lambda i: bid + i * G < LY.QP_RG,
                        ),
                        row_major=True,
                        split=(LY.QP_RG_QKV, ptr(layer, LY.P_IP), ptr(layer, LY.P_IP2)),
                    )
                    return
                if const_expr(b2_verify):
                    # A CTA projects four adjacent tiles; the CTAs past them
                    # quantize the input rows, then start the attention prep.
                    if bid < (LY.QP_RG + 3) // 4:
                        wide_projection(layer, True)
                    elif bid >= G - NT:
                        quantize_row(layer, mb(layer, "a.mixx"), HIDDEN)
                    return
                qsplit = (
                    LY.QP_RG_QKV,
                    ptr(layer, LY.P_IP),
                    ptr(layer, LY.P_IP_S),
                    ptr(layer, LY.P_IP2),
                    ptr(layer, LY.P_IP2_S),
                )
                if const_expr(part == "r0"):
                    act_gemm8(
                        lambda: stage_act8(layer, mb(layer, "a.mixx")),
                        None,
                        None,
                        1,
                        lambda i: (bid + QH.k0) % LY.QP_RG,
                        emit8_bf_rows(mb(layer, "qp"), LY.QP_ROWS // 2),
                        split=qsplit,
                    )
                    return
                if const_expr(part == "r123"):
                    EXTRA = LY.QP_RG - G
                    if bid < QH.sbase:
                        act_gemm8(
                            lambda: stage_act8(layer, mb(layer, "a.mixx")),
                            None,
                            None,
                            QH.nti,
                            lambda i: (
                                (G + fx.min(bid + i * QH.sbase, EXTRA - 1) + QH.k0)
                                % LY.QP_RG
                            ),
                            emit8_bf_rows(mb(layer, "qp"), LY.QP_ROWS // 2),
                            split=qsplit,
                            live=None
                            if EXTRA % QH.sbase == 0
                            else (
                                lambda i: (
                                    (bid + i * QH.sbase < EXTRA)
                                    if i + 1 == QH.nti
                                    else None
                                )
                            ),
                            restage=qsa_chain_ran(),
                        )
                    return
                act_gemm8(
                    lambda: stage_act8(layer, mb(layer, "a.mixx")),
                    None,
                    None,
                    (LY.QP_RG + G - 1) // G,
                    lambda i: fx.min(bid + i * G, LY.QP_RG - 1),
                    emit8_bf_rows(
                        mb(layer, "qp"),
                        LY.QP_ROWS // 2,
                        valid=lambda i: bid + i * G < LY.QP_RG,
                    ),
                    split=qsplit,
                )

            def heads_norm_rope(
                qp,
                base_of,
                n,
                w_addr,
                r_cos,
                rope,
                out_off,
                ntok_heads,
                extra=(),
                out_stride=None,
            ):
                """Elements of ntok_heads (token, head) rows of width n (one per 256- or 128-thread group):
                bf16(gemma_rmsnorm) then (e < 64) neox rope -> LDS bf16 at out_off + row * n/2 words.
                base_of(row) -> (token, element offset in qp). All passes (THREADS // n rows each) share one poll
                round and one block reduction."""
                RPI = THREADS // n  # rows per pass
                e = tid % n
                passes = []
                for r0 in range_constexpr(0, ntok_heads, RPI):
                    row = r0 + tid // n
                    rowc = fx.min(row, ntok_heads - 1)
                    t, base = base_of(rowc)
                    passes.append((row, rowc, t, base))
                # norm weight and rope (cos, sin) addresses are known before the payload: issued ahead of the poll
                wv = fx.Float32(
                    fx.BFloat16(
                        bo.buffer_load(_rsrc(w_addr), e, vec_width=1, dtype=T.bf16)
                    )
                )
                css = (
                    [rope_cs(e, tok_p3(t), r_cos) for _, _, t, _ in passes]
                    if const_expr(rope)
                    else []
                )
                # extra [(t, e)] payload elements of the caller share the poll round
                xall = qp_elems(
                    qp, [(t, base + e) for _, _, t, base in passes] + list(extra)
                )
                xv = xall[: len(passes)]
                xext = xall[len(passes) :]
                xx = [
                    (passes[i][0] < ntok_heads).select(xv[i], fx.Float32(0.0))
                    for i in range(len(passes))
                ]
                # row sums: one wave sum per pass, then the n / 64 waves of a row combine through LDS
                WPR = n // 64
                for i in range_constexpr(len(passes)):
                    ws = wave_sum(xx[i] * xx[i])
                    if lane == 0:
                        lds_st(red, i * WAVES + wave, ws)
                gpu.barrier()
                w0 = (wave // WPR) * WPR
                for i in range_constexpr(len(passes)):
                    row, rowc, t, base = passes[i]
                    tsel = lds_ld(red, i * WAVES + w0)
                    for w_ in range_constexpr(1, WPR):
                        tsel = tsel + lds_ld(red, i * WAVES + w0 + w_)
                    rstd = _rsq(tsel * (1.0 / n) + EPS)
                    y = bf_round(xx[i] * rstd * (fx.Float32(1.0) + wv))
                    if const_expr(rope):
                        yr = bf_round(rope_apply(y, e, css[i]))
                        y = (e < 64).select(yr, y)
                    if row < ntok_heads:
                        fx.ptr_store(
                            y.to(fx.BFloat16),
                            xb
                            + (
                                out_off * 2
                                + rowc * (n if out_stride is None else out_stride)
                                + e
                            ),
                        )
                gpu.barrier()
                return xext

            def ring_rope_loads(layer, req, ps):
                """The loads of the group starting at position ps (may be < 0: clamped) of request slot req: its 4
                ring members (this thread's dim, tid % 128) and its rope position's 3 axes. Used by the index prep
                and the inline scores' first level (scores_pre)."""
                r_ring = _rsrc(ptr(layer, LY.P_RING))
                r_rp = _rsrc(ptr(GI, LY.G_ROPEPOS))
                psc = fx.max(ps, fx.Int32(0))
                rmem = [
                    fx.Float32(
                        fx.BFloat16(
                            bo.buffer_load(
                                r_ring,
                                (req * ring + fx.max(ps + m_, fx.Int32(0)) % ring) * 128
                                + tid % 128,
                                vec_width=1,
                                dtype=T.bf16,
                            )
                        )
                    )
                    for m_ in range(4)
                ]
                rp_buf = [
                    _uniform(
                        fx.Int32(
                            bo.buffer_load(
                                r_rp,
                                ((req * ring + psc % ring) * 3 + a) * 2,
                                vec_width=1,
                                dtype=T.i32,
                            )
                        )
                    )
                    for a in range(3)
                ]
                return rmem, rp_buf

            def stage_qsa_prep(layer, part="all"):
                """part "qk": the attention q heads and the KV head(s); "writes" (inline index prep, hoisted order,
                after the attention): the index-key ring / RoPE-position / compressed-key stores; "all": both and the
                index q / keys (plain order)."""
                qp = mb(layer, "qp")
                r_cos = _rsrc(ptr(GI, LY.G_COS))
                # the 2-request verify: past the CTAs of its four-tile QSA projection
                ptask = placed((LY.QP_RG + 3) // 4 if b2_verify else LY.PREP_BASE)
                if const_expr(part in ("all", "qk")):
                    if ptask < LY.PREP_Q_TASKS:
                        h = ptask
                        heads_norm_rope(
                            qp,
                            lambda row: (row, h * 512),
                            256,
                            ptr(layer, LY.P_QNORM),
                            r_cos,
                            True,
                            PREP_OFF,
                            NT,
                        )
                        NW = NT * 128
                        for i in range_constexpr((NW + THREADS - 1) // THREADS):
                            q = tid + i * THREADS
                            if q < NW:
                                t = q // 128
                                put(
                                    mb(layer, "q"),
                                    t * (24 * 128) + h * 128 + q % 128,
                                    lds_ld(xi, PREP_OFF + q),
                                )
                        gpu.barrier()
                    if (ptask >= LY.PREP_K_CTA) & (ptask < LY.PREP_K_CTA + 2):
                        kvh = ptask - LY.PREP_K_CTA
                        kvnew = mb(layer, "kvnew")
                        r_loc = _rsrc(ptr(GI, LY.G_LOC))
                        NW = NT * 128
                        NIW = (NW + THREADS - 1) // THREADS
                        qcs = [fx.min(tid + i * THREADS, NW - 1) for i in range(NIW)]
                        # 128 threads (2 waves) per token: the KV row base is wave-uniform -> 64-bit descriptor base
                        # (the cache slots are loaded ahead of the poll)
                        locs = [
                            _uniform(
                                fx.Int32(
                                    bo.buffer_load(
                                        r_loc, (qc // 128) * 2, vec_width=1, dtype=T.i32
                                    )
                                )
                            )
                            for qc in qcs
                        ]
                        # v shares the k poll round
                        vall = heads_norm_rope(
                            qp,
                            lambda row: (row, LY.QP_K_OFF + kvh * 256),
                            256,
                            ptr(layer, LY.P_KNORM),
                            r_cos,
                            True,
                            PREP_OFF,
                            NT,
                            extra=[
                                (
                                    qc // 128,
                                    LY.QP_V_OFF + kvh * 256 + 2 * (qc % 128) + d_,
                                )
                                for qc in qcs
                                for d_ in range(2)
                            ],
                        )
                        for i in range_constexpr(NIW):
                            q = tid + i * THREADS
                            qc = qcs[i]
                            t = qc // 128
                            e = qc % 128
                            v = vall[2 * i : 2 * i + 2]
                            loc = locs[i]
                            r_k = _rsrc(
                                ptr(layer, LY.P_KBUF)
                                + fx.Int64(loc) * 1024
                                + fx.Int64(kvh * 512)
                            )
                            r_v = _rsrc(
                                ptr(layer, LY.P_VBUF)
                                + fx.Int64(loc) * 1024
                                + fx.Int64(kvh * 512)
                            )
                            if q < NW:
                                kw = lds_ld(xi, PREP_OFF + q)
                                vw = bf16_pair(v[0], v[1]).bitcast(fx.Int32)
                                put(kvnew, t * 512 + kvh * 128 + e, kw)
                                put(kvnew, t * 512 + 256 + kvh * 128 + e, vw)
                                bo.buffer_store(kw, r_k, e)
                                bo.buffer_store(vw, r_v, e)
                        gpu.barrier()
                if const_expr(b2_verify):
                    # the 2-request verify keeps the index keys of a request on a CTA of their own
                    assert part == "all"

                    def index_keys(r, tok0, pos0, req, rtt_row):
                        # index k of every token -> LDS (f32) and the pending ring; in token order, a completed group
                        # (pos % 4 == 3) is compressed from its 4 members (batch members from LDS, older ones from the ring)
                        r_ring = _rsrc(ptr(layer, LY.P_RING))
                        r_rp = _rsrc(ptr(GI, LY.G_ROPEPOS))
                        rp_flag = (
                            ptr(layer, LY.P_RP_STORE)
                            if const_expr(ring <= L + 2)
                            else None
                        )
                        NK = L * 128
                        NIK = (NK + THREADS - 1) // THREADS
                        qks = [fx.min(tid + i * THREADS, NK - 1) for i in range(NIK)]
                        kall = qp_elems(
                            qp,
                            [
                                (tok0 + q // 128, LY.QP_IDX_OFF + 512 + q % 128)
                                for q in qks
                            ],
                        )
                        for i in range_constexpr(NIK):
                            if tid + i * THREADS < NK:
                                lds_st(xs, PREP_KEYS + qks[i], kall[i])
                        gpu.barrier()
                        wk = fx.Float32(
                            fx.BFloat16(
                                bo.buffer_load(
                                    _rsrc(ptr(layer, LY.P_IKNORM)),
                                    tid % 128,
                                    vec_width=1,
                                    dtype=T.bf16,
                                )
                            )
                        )
                        gfirst = (
                            pos0 // 4
                        )  # first group that can complete in these tokens
                        for j in range_constexpr(L):
                            pos = pos0 + j
                            if tid < 128:
                                bo.buffer_store(
                                    fx.Float32(
                                        lds_ld(xs, PREP_KEYS + j * 128 + tid)
                                    ).to(fx.BFloat16),
                                    r_ring,
                                    (req * ring + pos % ring) * 128 + tid,
                                )
                            rp_on = tid < 3
                            if const_expr(rp_flag is not None):
                                rp_on = rp_on & (rp_flag != fx.Int64(0))
                            if rp_on:
                                bo.buffer_store(
                                    fx.Vector.from_elements(
                                        [
                                            lds_ld(xi, POS3 + tid * NT + tok0 + j),
                                            fx.Int32(0),
                                        ],
                                        fx.Int32,
                                    ),
                                    r_rp,
                                    ((req * ring + pos % ring) * 3 + tid) * 2,
                                )
                            if (pos + 1) % 4 == 0:
                                acc = fx.Float32(0.0)
                                if tid < 128:
                                    for g in range_constexpr(4):
                                        pm = pos - 3 + g
                                        src_batch = pm >= pos0
                                        tb = fx.max(pm - pos0, fx.Int32(0))
                                        from_lds = bf_round(
                                            lds_ld(xs, PREP_KEYS + tb * 128 + tid)
                                        )
                                        from_ring = fx.Float32(
                                            fx.BFloat16(
                                                bo.buffer_load(
                                                    r_ring,
                                                    (req * ring + (pos - 3 + g) % ring)
                                                    * 128
                                                    + tid,
                                                    vec_width=1,
                                                    dtype=T.bf16,
                                                )
                                            )
                                        )
                                        acc = acc + src_batch.select(
                                            from_lds, from_ring
                                        )
                                m = bf_round(acc * 0.25)
                                mm = (tid < 128).select(m, fx.Float32(0.0))
                                ss = block_sums([mm * mm])[0]
                                rstd = _rsq(ss * (1.0 / 128) + EPS)
                                yk = bf_round(mm * rstd * (fx.Float32(1.0) + wk))
                                ps = (
                                    pos - 3
                                )  # group start: rope position of the first member
                                tsb = ps - pos0

                                def sp3(a, tsb=tsb, ps=ps):
                                    from_lds = lds_ld(
                                        xi,
                                        POS3 + a * NT + tok0 + fx.max(tsb, fx.Int32(0)),
                                    )
                                    from_buf = _uniform(
                                        fx.Int32(
                                            bo.buffer_load(
                                                r_rp,
                                                ((req * ring + ps % ring) * 3 + a) * 2,
                                                vec_width=1,
                                                dtype=T.i32,
                                            )
                                        )
                                    )
                                    return (tsb >= 0).select(from_lds, from_buf)

                                ykr = bf_round(
                                    rope_apply(yk, tid, rope_cs(tid, sp3, r_cos))
                                )
                                yk = (tid < 64).select(ykr, yk)
                                if tid < 128:
                                    fx.ptr_store(
                                        yk.to(fx.BFloat16), xb + (PREP_OFF * 2 + tid)
                                    )
                                gpu.barrier()
                                cslot = rtt_at(rtt_row, ps) // 4
                                if tid < 64:
                                    w = lds_ld(xi, PREP_OFF + tid)
                                    put(
                                        mb(layer, "cnew"),
                                        (r * CN + pos // 4 - gfirst) * 64 + tid,
                                        w,
                                    )
                                    bo.buffer_store(
                                        w,
                                        _rsrc(ptr(layer, LY.P_COMP)),
                                        cslot * 64 + tid,
                                    )
                                gpu.barrier()

                    if (ptask >= LY.PREP_IDX_CTA0) & (ptask < LY.PREP_IDX_CTA0 + R):
                        # request r: index q (4 heads x 128) of its L tokens, then its index-key ring / compression
                        # Index q is unused on a draft decode that reuses the
                        # selection. Its index keys still have to reach the pool.
                        r = ptask - LY.PREP_IDX_CTA0
                        tok0 = r * L
                        pos0 = req_p0(r)
                        req = _uniform(lds_ld(xi, RQ_REQ + r))
                        rtt_row = rtt_row_of(r)
                        if const_expr(not reuse_mtp_indices):
                            heads_norm_rope(
                                qp,
                                lambda row: (
                                    tok0 + row // 4,
                                    LY.QP_IDX_OFF + (row % 4) * 128,
                                ),
                                128,
                                ptr(layer, LY.P_IQNORM),
                                r_cos,
                                True,
                                PREP_OFF,
                                4 * L,
                            )
                            NW = L * 256
                            for i in range_constexpr((NW + THREADS - 1) // THREADS):
                                q = tid + i * THREADS
                                if q < NW:
                                    put(
                                        mb(layer, "qi"),
                                        tok0 * 256 + q,
                                        lds_ld(xi, PREP_OFF + q),
                                    )
                            gpu.barrier()
                    # a request's index keys run on a CTA of their own, PREP_IDX_CTA0 + R + r
                    if (ptask >= LY.PREP_IDX_CTA0 + R) & (
                        ptask < LY.PREP_IDX_CTA0 + 2 * R
                    ):
                        r = ptask - (LY.PREP_IDX_CTA0 + R)
                        index_keys(
                            r,
                            r * L,
                            req_p0(r),
                            _uniform(lds_ld(xi, RQ_REQ + r)),
                            rtt_row_of(r),
                        )
                        # every ring read is done before the scores reuse PREP_KEYS for the
                        # index queries (sgl-project/sgl-amd-mono#297)
                        gpu.barrier()
                elif const_expr(part != "qk"):
                    # part "writes" (inline index prep, only with the hoist): only the ring / rope-position /
                    # compressed-key stores (the scores CTAs computed qi and the batch's compressed keys themselves)
                    WR = part == "writes"
                    assert not WR or QH is not None
                    itask = placed(QH.sbase) if WR else ptask - LY.PREP_IDX_CTA0
                    if (itask >= 0) & (itask < R):
                        r = itask
                        tok0 = r * L
                        pos0 = req_p0(r)
                        req = _uniform(lds_ld(xi, RQ_REQ + r))
                        rtt_row = rtt_row_of(r)
                        r_ring = _rsrc(ptr(layer, LY.P_RING))
                        r_rp = _rsrc(ptr(GI, LY.G_ROPEPOS))
                        rp_flag = (
                            ptr(layer, LY.P_RP_STORE)
                            if const_expr(ring <= L + 2)
                            else None
                        )
                        gfirst = (
                            pos0 // 4
                        )  # first group that can complete in these tokens
                        # Everything of the group compression except the batch payload is addressed by positions known at
                        # stage start: the older ring members, the group's rope position, its (cos, sin), its
                        # req_to_token slot and the norm weight are loaded ahead of the poll (a ring slot read here is
                        # never one this stage's ring stores of tokens <= the group's last token write: a 4-token window).
                        # Loads of tokens whose group does not complete are clamped in range and unused.
                        tidk = tid % 128
                        wk = fx.Float32(
                            fx.BFloat16(
                                bo.buffer_load(
                                    _rsrc(ptr(layer, LY.P_IKNORM)),
                                    tidk,
                                    vec_width=1,
                                    dtype=T.bf16,
                                )
                            )
                        )
                        pre = []
                        for j in range_constexpr(L):
                            pos = pos0 + j
                            ps = (
                                pos - 3
                            )  # group start: rope position of the first member
                            psc = fx.max(ps, fx.Int32(0))
                            rmem, rp_buf = ring_rope_loads(layer, req, ps)
                            tsb = ps - pos0

                            done = (pos + 1) % 4 == 0

                            def sp3(a, tsb=tsb, rp_buf=rp_buf, done=done):
                                from_lds = lds_ld(
                                    xi, POS3 + a * NT + tok0 + fx.max(tsb, fx.Int32(0))
                                )
                                # a token whose group does not complete: position 0 (its ring slot may be unwritten)
                                return done.select(
                                    (tsb >= 0).select(from_lds, rp_buf[a]), fx.Int32(0)
                                )

                            cs = rope_cs(tid, sp3, r_cos)
                            cslot = rtt_at(rtt_row, psc) // 4
                            pre.append((rmem, cs, cslot))
                        # index k of every token shares the index q poll round
                        NK = L * 128
                        NIK = (NK + THREADS - 1) // THREADS
                        qks = [fx.min(tid + i * THREADS, NK - 1) for i in range(NIK)]
                        kspecs = [
                            (tok0 + q // 128, LY.QP_IDX_OFF + 512 + q % 128)
                            for q in qks
                        ]
                        if const_expr(WR):
                            # every scores CTA read the ring / rope positions before its first ilog put, every
                            # row's selection (count) polled them: all of them are past their reads
                            poll(
                                [
                                    (
                                        mb(layer, "sel")
                                        + fx.Int64(t_ * LY.SEL_STRIDE * 8),
                                        1024,
                                        1,
                                    )
                                    for t_ in range(NT)
                                ]
                            )
                        if const_expr(WR or reuse_mtp_indices):
                            kall = qp_elems(qp, kspecs)
                        else:
                            kall = heads_norm_rope(
                                qp,
                                lambda row: (
                                    tok0 + row // 4,
                                    LY.QP_IDX_OFF + (row % 4) * 128,
                                ),
                                128,
                                ptr(layer, LY.P_IQNORM),
                                r_cos,
                                True,
                                PREP_OFF,
                                4 * L,
                                extra=kspecs,
                            )
                            NW = L * 256
                            for i in range_constexpr((NW + THREADS - 1) // THREADS):
                                q = tid + i * THREADS
                                if q < NW:
                                    put(
                                        mb(layer, "qi"),
                                        tok0 * 256 + q,
                                        lds_ld(xi, PREP_OFF + q),
                                    )
                        # index k of every token -> LDS (f32) and the pending ring; in token order, a completed group
                        # (pos % 4 == 3) is compressed from its 4 members (batch members from LDS, older ones from the ring)
                        for i in range_constexpr(NIK):
                            if tid + i * THREADS < NK:
                                lds_st(xs, PREP_KEYS + qks[i], kall[i])
                        gpu.barrier()
                        for j in range_constexpr(L):
                            pos = pos0 + j
                            rmem, cs, cslot = pre[j]
                            if tid < 128:
                                bo.buffer_store(
                                    fx.Float32(
                                        lds_ld(xs, PREP_KEYS + j * 128 + tid)
                                    ).to(fx.BFloat16),
                                    r_ring,
                                    (req * ring + pos % ring) * 128 + tid,
                                )
                            rp_on = tid < 3
                            if const_expr(rp_flag is not None):
                                rp_on = rp_on & (rp_flag != fx.Int64(0))
                            if rp_on:
                                bo.buffer_store(
                                    fx.Vector.from_elements(
                                        [
                                            lds_ld(xi, POS3 + tid * NT + tok0 + j),
                                            fx.Int32(0),
                                        ],
                                        fx.Int32,
                                    ),
                                    r_rp,
                                    ((req * ring + pos % ring) * 3 + tid) * 2,
                                )
                            if (pos + 1) % 4 == 0:
                                acc = fx.Float32(0.0)
                                if tid < 128:
                                    for g in range_constexpr(4):
                                        pm = pos - 3 + g
                                        src_batch = pm >= pos0
                                        tb = fx.max(pm - pos0, fx.Int32(0))
                                        from_lds = bf_round(
                                            lds_ld(xs, PREP_KEYS + tb * 128 + tid)
                                        )
                                        acc = acc + src_batch.select(from_lds, rmem[g])
                                m = bf_round(acc * 0.25)
                                mm = (tid < 128).select(m, fx.Float32(0.0))
                                ss = block_sums([mm * mm])[0]
                                rstd = _rsq(ss * (1.0 / 128) + EPS)
                                yk = bf_round(mm * rstd * (fx.Float32(1.0) + wk))
                                ykr = bf_round(rope_apply(yk, tid, cs))
                                yk = (tid < 64).select(ykr, yk)
                                if tid < 128:
                                    fx.ptr_store(
                                        yk.to(fx.BFloat16), xb + (PREP_OFF * 2 + tid)
                                    )
                                gpu.barrier()
                                if tid < 64:
                                    w = lds_ld(xi, PREP_OFF + tid)
                                    if const_expr(not WR):
                                        put(
                                            mb(layer, "cnew"),
                                            (r * CN + pos // 4 - gfirst) * 64 + tid,
                                            w,
                                        )
                                    bo.buffer_store(
                                        w,
                                        _rsrc(ptr(layer, LY.P_COMP)),
                                        cslot * 64 + tid,
                                    )
                                gpu.barrier()

            QS = 68  # LDS row stride (words) of the index q rows [4 S][128] bf16 ((stride / 4) odd)

            def qsa_chain_ran():
                """(QH) This CTA ran index scores or select tasks (past the chain CTAs only at long contexts): its ACT
                must be staged again before the qsa_proj tiles past round 0."""
                ntile = _uniform(lds_ld(xi, SC_PFX + R))
                ntask = _uniform(lds_ld(xi, SL_PFX + NT))
                return (placed(QH.sbase) * WAVES < ntile) | ((G - 1) - bid < ntask)

            def ck_select(inb, r, gfirst, bc, kb):
                """(QI_INLINE) The B operand words of a lane whose block was compressed inside this batch: from the
                scores CTA's own compressed keys in LDS (CK_OFF [R CN][64] words), else kb."""
                slot = r * CN + fx.min(
                    fx.max(bc - gfirst, fx.Int32(0)), fx.Int32(CN - 1)
                )
                out = []
                for ks in range_constexpr(4):
                    v = fx.ptr_load(
                        xs + (CK_OFF + slot * 64 + ks * 16 + (lane // 16) * 4),
                        result_type=v4f,
                    ).bitcast(fx.Int32)
                    out.append(
                        fx.Vector.from_elements(
                            [inb.select(v[e], kb[ks][e]) for e in range(4)], fx.Int32
                        )
                    )
                return out

            def scores_inline_prep(layer, inb0, r0, gf0, bc0, kb0, pre):
                """(QI_INLINE) What the index prep published, computed by this scores CTA: the index q rows of every batch
                row (norm + rope, prep's heads_norm_rope -> QI_OFF [4 S][QS]) and the compressed key of every group
                completed inside the batch (prep's code, 4 groups a pass on the thread quarters -> CK_OFF). Same code
                and reduction trees as prep -> bitwise. The loads addressed by positions (ring members, rope
                positions, cos / sin, norm weight) are issued before the qp poll (pre: their first level, issued at
                the start of the layer); the batch members' index k share it."""
                qp = mb(layer, "qp")
                r_cos = _rsrc(ptr(GI, LY.G_COS))
                NPS = CK_NPS
                qtr = tid // 128
                e = tid % 128
                wk = fx.Float32(
                    fx.BFloat16(
                        bo.buffer_load(
                            _rsrc(ptr(layer, LY.P_IKNORM)), e, vec_width=1, dtype=T.bf16
                        )
                    )
                )
                grp = []
                kspecs = []
                for p_ in range_constexpr(NPS):
                    r, k, req, pos0, tok0, g, valid = ck_group(p_)
                    ps = g * 4  # group start: rope position of the first member
                    rmem, rp_buf = pre[p_]
                    tsb = ps - pos0

                    def sp3(a, tsb=tsb, rp_buf=rp_buf, valid=valid, tok0=tok0):
                        from_lds = lds_ld(
                            xi, POS3 + a * NT + tok0 + fx.max(tsb, fx.Int32(0))
                        )
                        return valid.select(
                            (tsb >= 0).select(from_lds, rp_buf[a]), fx.Int32(0)
                        )

                    cs = rope_cs(e, sp3, r_cos)
                    srcb = [ps + m_ >= pos0 for m_ in range(4)]
                    for m_ in range_constexpr(4):
                        tb = fx.min(
                            fx.max(ps + m_ - pos0, fx.Int32(0)), fx.Int32(L - 1)
                        )
                        kspecs.append((tok0 + tb, LY.QP_IDX_OFF + 512 + e))
                    grp.append((r, k, valid, rmem, cs, srcb))
                # index q rows of every batch row (prep's heads_norm_rope, rows (t, head)), the members' index k
                # share the poll round
                kv = heads_norm_rope(
                    qp,
                    lambda row: (row // 4, LY.QP_IDX_OFF + (row % 4) * 128),
                    128,
                    ptr(layer, LY.P_IQNORM),
                    r_cos,
                    True,
                    QI_OFF,
                    4 * NT,
                    extra=kspecs,
                    out_stride=2 * QS,
                )
                # compressed keys: member mean, gemma norm over the group's 128 dims, rope at its first position
                mms = []
                for p_ in range_constexpr(NPS):
                    r, k, valid, rmem, cs, srcb = grp[p_]
                    acc = fx.Float32(0.0)
                    for m_ in range_constexpr(4):
                        acc = acc + srcb[m_].select(bf_round(kv[4 * p_ + m_]), rmem[m_])
                    mm = valid.select(bf_round(acc * 0.25), fx.Float32(0.0))
                    mms.append(mm)
                # one block reduction for all groups: value (pass, quarter) is the quarter's own (zeros elsewhere),
                # so its sum is the 2 waves of the quarter, as prep's (tid < 128) sum
                ss = block_sums_many(
                    [
                        (qtr == q_).select(mms[p_] * mms[p_], fx.Float32(0.0))
                        for p_ in range(NPS)
                        for q_ in range(4)
                    ]
                )
                for p_ in range_constexpr(NPS):
                    r, k, valid, rmem, cs, srcb = grp[p_]
                    sq = ss[4 * p_]
                    for q_ in range_constexpr(1, 4):
                        sq = (qtr == q_).select(ss[4 * p_ + q_], sq)
                    rstd = _rsq(sq * (1.0 / 128) + EPS)
                    yk = bf_round(mms[p_] * rstd * (fx.Float32(1.0) + wk))
                    ykr = bf_round(rope_apply(yk, e, cs))
                    yk = (e < 64).select(ykr, yk)
                    if valid:
                        fx.ptr_store(
                            yk.to(fx.BFloat16),
                            xb + ((CK_OFF + (r * CN + k) * 64) * 2 + e),
                        )
                gpu.barrier()
                return ck_select(inb0, r0, gf0, bc0, kb0)

            def scores_item(item):
                """Work item ``item`` of the index scores: (request, its first verify position, first group that can
                complete in the batch, this lane's block, its clamped block, the request's req_to_token row)."""
                r = _uniform(find_bucket(SC_PFX, R, item))
                tl = item - lds_ld(xi, SC_PFX + r)
                pos0 = req_p0(r)
                nb_all = (pos0 + L) // 4
                gfirst = pos0 // 4
                rtt_row = rtt_row_of(r)
                blk = tl * 16 + lane % 16
                # (>= 0 only matters for a wave without an item, whose loads must stay in range)
                bc = fx.max(fx.min(blk, nb_all - 1), fx.Int32(0))
                return r, pos0, gfirst, blk, bc, rtt_row

            def scores_pre(layer):
                """(QH) The first level of the index scores' dependent load chains, issued at the start of
                the QSA layer (they land during qsa_proj round 0): the wave's first item's req_to_token entry (-> its
                compressed-key slot) and, per compression pass, the group's ring members and its rope position (-> its
                cos / sin). The second level is issued right before the qp poll."""
                stask = placed(QH.sbase)
                gw = stask * WAVES + wave
                r, pos0, gfirst, blk, bc, rtt_row = scores_item(gw)
                rtt0 = rtt_at(rtt_row, bc * 4)
                passes = []
                for p_ in range_constexpr(CK_NPS):
                    r, k, req, pos0, tok0, g, valid = ck_group(p_)
                    ps = g * 4  # group start: rope position of the first member
                    rmem, rp_buf = ring_rope_loads(layer, req, ps)
                    passes.append((rmem, rp_buf))
                return rtt0, passes

            def ck_group(p_):
                """(QI_INLINE) Compression pass p_: this thread quarter's group (request r, k-th group completing in
                the batch) -> (r, k, req, pos0, tok0, group index, valid)."""
                qtr = tid // 128
                sg = fx.min(qtr + 4 * p_, fx.Int32(CK_NG - 1))
                r = sg // CK_NK1
                k = sg % CK_NK1
                pos0 = _uniform(lds_ld(xi, RQ_P0 + r))
                req = _uniform(lds_ld(xi, RQ_REQ + r))
                g = pos0 // 4 + k
                valid = (qtr + 4 * p_ < CK_NG) & (g < (pos0 + L) // 4)
                return r, k, req, pos0, r * L, g, valid

            def stage_qsa_scores(layer, pre=None):
                """Index logits of every complete block for every row: ilog[t][b] for b < nb_t = (pos_t + 1) // 4.
                Work item = (request r, tile of 16 blocks of its context), handled by the global wave item % (256 * 8).
                MFMA: A = index q rows (row, head) of request r from LDS, B = 16 compressed keys (blocks), k = 128 dims;
                a lane's 4 accumulator rows are the 4 heads of one row -> logit = sum relu / sqrt(128) in-lane.
                The first item's req_to_token / compressed-key loads are issued before the qi poll, and its in-batch
                keys (cnew) share the qi poll round."""
                ntile = _uniform(lds_ld(xi, SC_PFX + R))
                stask = placed(LY.SCORES_BASE if QH is None else QH.sbase)
                if stask * WAVES < ntile:
                    qi = mb(layer, "qi")
                    gw = stask * WAVES + wave
                    nloop = (ntile - gw + G * WAVES - 1) // (G * WAVES)
                    r_comp = _rsrc(ptr(layer, LY.P_COMP))
                    cnew = mb(layer, "cnew")
                    ilog = mb(layer, "ilog")

                    def item_setup(item, rtt0=None):
                        r, pos0, gfirst, blk, bc, rtt_row = scores_item(item)
                        cslot = (rtt_at(rtt_row, bc * 4) if rtt0 is None else rtt0) // 4
                        kb = [
                            fx.Vector(
                                bo.buffer_load(
                                    r_comp,
                                    cslot * 64 + ks * 16 + (lane // 16) * 4,
                                    vec_width=4,
                                    dtype=T.i32,
                                )
                            )
                            for ks in range(4)
                        ]
                        return r, pos0, gfirst, blk, bc, kb

                    def cnew_specs(r, gfirst, bc, ok):
                        return [
                            (
                                cnew,
                                (r * CN + fx.max(bc - gfirst, fx.Int32(0))) * 64
                                + ks * 16
                                + (lane // 16) * 4
                                + 2 * hf,
                                2,
                                ok,
                            )
                            for ks in range(4)
                            for hf in range(2)
                        ]

                    def item_finish(r, pos0, blk, kb, live):
                        for rt in range_constexpr((4 * L + 15) // 16):
                            row = r * (4 * L) + fx.min(rt * 16 + lane % 16, 4 * L - 1)
                            cacc = fx.Vector.filled(4, 0.0, fx.Float32)
                            for ks in range_constexpr(4):
                                a_ = fx.ptr_load(
                                    xs
                                    + (QI_OFF + row * QS + ks * 16 + (lane // 16) * 4),
                                    result_type=v4f,
                                ).bitcast(fx.BFloat16)
                                cacc = fx.Vector(
                                    rocdl.mfma_f32_16x16x32_bf16(
                                        T.vec(4, T.f32),
                                        [a_, kb[ks].bitcast(fx.BFloat16), cacc],
                                    )
                                )
                            j = rt * 4 + lane // 16  # verify token of the request
                            logit = fx.Float32(0.0)
                            for e in range_constexpr(4):
                                logit = logit + fx.max(cacc[e], fx.Float32(0.0))
                            nb_t = (pos0 + j + 1) // 4
                            if live & (j < L) & (blk < nb_t):
                                put(
                                    ilog,
                                    (r * L + j) * LY.MAX_BLOCKS + blk,
                                    logit * (1.0 / (128**0.5)),
                                )

                    # item 0 of this wave (it may have none: nloop == 0 -> nothing is put)
                    live0 = gw < ntile
                    r0, p00, gf0, blk0, bc0, kb0 = item_setup(
                        gw, None if pre is None else pre[0]
                    )
                    inb0 = live0 & (
                        bc0 >= gf0
                    )  # compressed inside this batch: from the mailbox
                    if const_expr(QI_INLINE):
                        kb0 = scores_inline_prep(
                            layer,
                            inb0,
                            r0,
                            gf0,
                            bc0,
                            kb0,
                            pre[1],
                        )
                    else:
                        NW = 256 * NT
                        NIW = (NW + THREADS - 1) // THREADS
                        qv = poll(
                            [
                                (qi, fx.min(tid + i * THREADS, NW - 1), 1)
                                for i in range(NIW)
                            ]
                            + cnew_specs(r0, gf0, bc0, inb0)
                        )
                        for i in range_constexpr(NIW):
                            w_ = tid + i * THREADS
                            # word w_ of row t = w_ // 256: head (w_ % 256) // 64, word w_ % 64
                            if w_ < NW:
                                lds_st(
                                    xi,
                                    QI_OFF
                                    + ((w_ // 256) * 4 + (w_ % 256) // 64) * QS
                                    + w_ % 64,
                                    qv[i][0],
                                )
                        cv = qv[NIW:]
                        kb0 = [
                            fx.Vector.from_elements(
                                [
                                    inb0.select(x, kb0[ks][e])
                                    for e, x in enumerate(cv[2 * ks] + cv[2 * ks + 1])
                                ],
                                fx.Int32,
                            )
                            for ks in range(4)
                        ]
                    gpu.barrier()
                    item_finish(r0, p00, blk0, kb0, live0)
                    for it, _c in range(fx.Int32(1), nloop, 1, init=[fx.Int32(0)]):
                        it = fx.Int32(it)
                        item = gw + it * (G * WAVES)
                        r, pos0, gfirst, blk, bc, kb = item_setup(item)
                        if const_expr(QI_INLINE):
                            kb = ck_select(bc >= gfirst, r, gfirst, bc, kb)
                        else:
                            if (
                                bc >= gfirst
                            ):  # compressed inside this batch: from the mailbox
                                v = poll(cnew_specs(r, gfirst, bc, None))
                                kb = [
                                    fx.Vector.from_elements(
                                        v[2 * ks] + v[2 * ks + 1], fx.Int32
                                    )
                                    for ks in range(4)
                                ]
                        item_finish(r, pos0, blk, kb, live0)
                        _ = yield [fx.Int32(0)]
                    gpu.barrier()

            def wide_radix_topk(item_keys, item_ok, topk, emit):
                """Exact radix top-k of the CTA's items (orderable u32 keys, per-thread lists); emit(slot, j) for the
                selected items of this thread (per-wave private 256-bin LDS histograms, ties: lowest scan order)."""
                keys = xi + KEYS_OFF
                SCR = WAVES * 256
                ITEMS = len(item_keys)
                # prefilter: if every thread holds an item and topk == THREADS, at least topk items are >= the smallest
                # per-thread maximum m, so items < m cannot be selected (cuts the contended histogram atomics ~10x)
                imin = fx.Int32(-(2**31))
                smax = imin
                has = fx.Int32(0)
                for jj in range_constexpr(ITEMS):
                    # signed order == unsigned key order
                    sk = fx.Int32(item_keys[jj] ^ fx.Uint32(2**31))
                    smax = item_ok[jj].select(fx.max(smax, sk), smax)
                    has = has | item_ok[jj].select(fx.Int32(1), fx.Int32(0))
                high = fx.coop.warp_reduce(smax, fx.ReductionOp.MAX, width=64)
                if lane == 0:
                    lds_st(keys, SCR + 32 + wave, high)
                mval = (has != 0).select(smax, fx.Int32(2**31 - 1))
                for off in (32, 16, 8, 4, 2, 1):
                    mval = _xred(mval, off, fx.min)
                    has = _xred(has, off, fx.min)
                if lane == 0:
                    lds_st(keys, SCR + 16 + wave, mval)
                    lds_st(keys, SCR + 24 + wave, has)
                gpu.barrier()
                m_all = lds_ld(keys, SCR + 16)
                h_all = lds_ld(keys, SCR + 24)
                for w in range_constexpr(1, WAVES):
                    m_all = fx.min(m_all, lds_ld(keys, SCR + 16 + w))
                    h_all = fx.min(h_all, lds_ld(keys, SCR + 24 + w))
                use_f = (h_all != 0) & (topk == THREADS)
                thr = use_f.select(m_all, imin)
                upper = lds_ld(keys, SCR + 32)
                for w in range_constexpr(1, WAVES):
                    upper = fx.max(upper, lds_ld(keys, SCR + 32 + w))
                low_bits = fx.Uint32(thr ^ imin)
                span = fx.Uint32(upper ^ imin) - low_bits
                leading = fx.Int32(
                    llvm.call_intrinsic(
                        T.i32,
                        "llvm.ctlz.i32",
                        [span.ir_value(), fx.Boolean(False).ir_value()],
                        [],
                        [],
                    )
                )
                hshift = _uniform(
                    fx.max(32 - (SCR.bit_length() - 1) - leading, fx.Int32(0))
                )
                item_ok = [
                    ok & (fx.Int32(k ^ fx.Uint32(2**31)) >= thr)
                    for ok, k in zip(item_ok, item_keys)
                ]
                gpu.barrier()

                def clear_hist(private):
                    if const_expr(not private):
                        if tid < 256:
                            lds_st(keys, tid, fx.Int32(0))
                        return
                    for q in range_constexpr(WAVES * 256 // THREADS):
                        lds_st(keys, tid + q * THREADS, fx.Int32(0))

                def select_digit(shift, prefix, remain, private):
                    digit = 255 - fx.min(tid, 255)
                    if const_expr(private):
                        count = fx.Int32(0)
                        for w in range_constexpr(WAVES):
                            count = count + lds_ld(keys, w * 256 + digit)
                    else:
                        count = lds_ld(keys, digit)
                    count = (tid < 256).select(count, fx.Int32(0))
                    inclusive = fx.coop.warp_inclusive_scan(
                        count, fx.ReductionOp.ADD, width=64
                    )
                    wave_total = fx.Int32(
                        rocdl.readlane(T.i32, fx.Int32(inclusive), fx.Int32(63))
                    )
                    if (wave < 4) & (lane == 63):
                        lds_st(keys, SCR + wave, wave_total)
                    gpu.barrier()
                    before_wave = fx.Int32(0)
                    for w in range_constexpr(4):
                        before_wave = before_wave + (wave > w).select(
                            lds_ld(keys, SCR + w), fx.Int32(0)
                        )
                    above = before_wave + inclusive - count
                    hit = (tid < 256) & (above < remain) & (above + count >= remain)
                    if hit:
                        lds_st(
                            keys,
                            SCR + 8,
                            fx.Int32(prefix | (fx.Uint32(digit) << shift)),
                        )
                        lds_st(keys, SCR + 9, remain - above)
                    gpu.barrier()
                    return fx.Uint32(lds_ld(keys, SCR + 8)), lds_ld(keys, SCR + 9)

                exact = fx.Int32(0)
                threshold = fx.Uint32(0)
                # Histogram the remaining integer key interval, then rank
                # the entries of the threshold bin exactly when it is small.
                if tid < 3:
                    lds_st(keys, SCR + 8 + tid, fx.Int32(0))
                for h0 in range_constexpr(0, SCR, THREADS):
                    lds_st(keys, tid + h0, fx.Int32(0))
                gpu.barrier()
                bins = [fx.Int32((k - low_bits) >> hshift) for k in item_keys]
                for jj in range_constexpr(ITEMS):
                    if item_ok[jj]:
                        fx.atomic_add(
                            keys + bins[jj], fx.Int32(1), syncscope="workgroup"
                        )
                gpu.barrier()
                count = fx.Int32(0)
                per_lane = SCR // THREADS
                counts = [
                    lds_ld(keys, SCR - 1 - (tid * per_lane + j))
                    for j in range(per_lane)
                ]
                for n in counts:
                    count = count + n
                incl = fx.coop.warp_inclusive_scan(count, fx.ReductionOp.ADD, width=64)
                if lane == 63:
                    lds_st(keys, SCR + wave, fx.Int32(incl))
                gpu.barrier()
                above = incl - count
                for w in range_constexpr(WAVES):
                    above = above + (w < wave).select(
                        lds_ld(keys, SCR + w), fx.Int32(0)
                    )
                for j in range_constexpr(per_lane):
                    nc = counts[j]
                    if (above < topk) & (topk <= above + nc):
                        lds_st(keys, SCR + 8, SCR - 1 - (tid * per_lane + j))
                        lds_st(keys, SCR + 9, nc)
                        lds_st(keys, SCR + 10, topk - above)
                    above = above + nc
                if tid == 0:
                    lds_st(keys, SCR + 11, fx.Int32(0))
                gpu.barrier()
                target = lds_ld(keys, SCR + 8)
                cnt = lds_ld(keys, SCR + 9)
                kth = lds_ld(keys, SCR + 10)
                if topk == 0:
                    exact = fx.Int32(1)
                elif hshift == 0:
                    threshold = low_bits + fx.Uint32(target)
                    exact = fx.Int32(1)
                elif cnt == 1:
                    for j in range_constexpr(ITEMS):
                        if item_ok[j] & (bins[j] == target):
                            lds_st(keys, SCR + 12, fx.Int32(item_keys[j]))
                    gpu.barrier()
                    threshold = fx.Uint32(lds_ld(keys, SCR + 12))
                    exact = fx.Int32(1)
                elif cnt <= 64:
                    for jj in range_constexpr(ITEMS):
                        if item_ok[jj] & (bins[jj] == target):
                            at = fx.atomic_add(
                                keys + SCR + 11, fx.Int32(1), syncscope="workgroup"
                            )
                            lds_st(keys, at, fx.Int32(item_keys[jj]))
                    gpu.barrier()

                    def rank_bin(peers, npeer):
                        item = tid // peers
                        key = fx.Uint32(lds_ld(keys, fx.min(item, cnt - 1)))
                        wins = fx.Int32(0)
                        for off in range_constexpr(0, npeer, peers):
                            peer = off + lane % peers
                            other = fx.Uint32(lds_ld(keys, peer))
                            before = (other > key) | ((other == key) & (peer < item))
                            wins = wins + ((peer < cnt) & before).select(
                                fx.Int32(1), fx.Int32(0)
                            )
                        rank = fx.coop.warp_reduce(
                            wins, fx.ReductionOp.ADD, width=peers
                        )
                        if (lane % peers == 0) & (item < cnt) & (rank == kth - 1):
                            lds_st(keys, SCR + 12, fx.Int32(key))

                    if cnt <= 16:
                        rank_bin(16, 16)
                    else:
                        rank_bin(8, 64)
                    gpu.barrier()
                    threshold = fx.Uint32(lds_ld(keys, SCR + 12))
                    exact = fx.Int32(1)
                if exact == 0:
                    prefix = fx.Uint32(0)
                    remain = topk
                    prefix_mask = 0
                    for shift in (24, 16, 8, 0):
                        private = shift >= 24
                        clear_hist(private)
                        gpu.barrier()
                        for jj in range_constexpr(ITEMS):
                            k = item_keys[jj]
                            if item_ok[jj] & ((k & fx.Uint32(prefix_mask)) == prefix):
                                digit = fx.Int32((k >> shift) & fx.Uint32(255))
                                fx.atomic_add(
                                    keys + ((wave * 256 if private else 0) + digit),
                                    fx.Int32(1),
                                    syncscope="workgroup",
                                )
                        gpu.barrier()
                        prefix, remain = select_digit(shift, prefix, remain, private)
                        prefix_mask |= 255 << shift
                    threshold = prefix
                gt = [ok & (k > threshold) for ok, k in zip(item_ok, item_keys)]
                eq = [ok & (k == threshold) for ok, k in zip(item_ok, item_keys)]

                def scan_flags():
                    local = fx.Int32(0)
                    offs = []
                    for j in range_constexpr(ITEMS):
                        offs.append(local)
                        local = local + gt[j].select(
                            fx.Int32(65536), eq[j].select(fx.Int32(1), fx.Int32(0))
                        )
                    inclusive = fx.coop.warp_inclusive_scan(
                        local, fx.ReductionOp.ADD, width=64
                    )
                    wave_total = fx.Int32(
                        rocdl.readlane(T.i32, fx.Int32(inclusive), fx.Int32(63))
                    )
                    if lane == 63:
                        lds_st(keys, SCR + wave, wave_total)
                    gpu.barrier()
                    before = fx.Int32(0)
                    total = fx.Int32(0)
                    for w in range_constexpr(WAVES):
                        wc = lds_ld(keys, SCR + w)
                        before = before + (wave > w).select(wc, fx.Int32(0))
                        total = total + wc
                    base = before + inclusive - local
                    return [base + o for o in offs], total

                offsets, total = scan_flags()
                n_gt = total >> 16
                need_eq = topk - n_gt
                for jj in range_constexpr(ITEMS):
                    above = offsets[jj] >> 16
                    equal = offsets[jj] & 65535
                    if gt[jj] | (eq[jj] & (equal < need_eq)):
                        emit(gt[jj].select(above, n_gt + equal), jj)

            def radix_topk(item_keys, item_ok, topk, emit):
                """Exact radix top-k of the CTA's items (orderable u32 keys, per-thread lists); emit(slot, j) for the
                selected items of this thread (per-wave private 256-bin LDS histograms, ties: lowest scan order)."""
                if const_expr(b2_verify):
                    wide_radix_topk(item_keys, item_ok, topk, emit)
                    return
                keys = xi + KEYS_OFF
                SCR = WAVES * 256
                ITEMS = len(item_keys)
                # prefilter: if every thread holds an item and topk == THREADS, at least topk items are >= the smallest
                # per-thread maximum m, so items < m cannot be selected (cuts the contended histogram atomics ~10x)
                imin = fx.Int32(-(2**31))
                smax = imin
                has = fx.Int32(0)
                for jj in range_constexpr(ITEMS):
                    # signed order == unsigned key order
                    sk = fx.Int32(item_keys[jj] ^ fx.Uint32(2**31))
                    smax = item_ok[jj].select(fx.max(smax, sk), smax)
                    has = has | item_ok[jj].select(fx.Int32(1), fx.Int32(0))
                mval = (has != 0).select(smax, fx.Int32(2**31 - 1))
                for off in (32, 16, 8, 4, 2, 1):
                    mval = _xred(mval, off, fx.min)
                    has = _xred(has, off, fx.min)
                if lane == 0:
                    lds_st(keys, SCR + 16 + wave, mval)
                    lds_st(keys, SCR + 24 + wave, has)
                gpu.barrier()
                m_all = lds_ld(keys, SCR + 16)
                h_all = lds_ld(keys, SCR + 24)
                for w in range_constexpr(1, WAVES):
                    m_all = fx.min(m_all, lds_ld(keys, SCR + 16 + w))
                    h_all = fx.min(h_all, lds_ld(keys, SCR + 24 + w))
                use_f = (h_all != 0) & (topk == THREADS)
                thr = use_f.select(m_all, imin)
                item_ok = [
                    ok & (fx.Int32(k ^ fx.Uint32(2**31)) >= thr)
                    for ok, k in zip(item_ok, item_keys)
                ]
                gpu.barrier()

                def clear_hist():
                    for q in range_constexpr(WAVES * 256 // THREADS):
                        lds_st(keys, tid + q * THREADS, fx.Int32(0))

                def select_digit(shift, prefix, remain):
                    digit = 255 - fx.min(tid, 255)
                    count = fx.Int32(0)
                    for w in range_constexpr(WAVES):
                        count = count + lds_ld(keys, w * 256 + digit)
                    count = (tid < 256).select(count, fx.Int32(0))
                    inclusive = fx.coop.warp_inclusive_scan(
                        count, fx.ReductionOp.ADD, width=64
                    )
                    wave_total = fx.Int32(
                        rocdl.readlane(T.i32, fx.Int32(inclusive), fx.Int32(63))
                    )
                    if (wave < 4) & (lane == 63):
                        lds_st(keys, SCR + wave, wave_total)
                    gpu.barrier()
                    before_wave = fx.Int32(0)
                    for w in range_constexpr(4):
                        before_wave = before_wave + (wave > w).select(
                            lds_ld(keys, SCR + w), fx.Int32(0)
                        )
                    above = before_wave + inclusive - count
                    hit = (tid < 256) & (above < remain) & (above + count >= remain)
                    if hit:
                        lds_st(
                            keys,
                            SCR + 8,
                            fx.Int32(prefix | (fx.Uint32(digit) << shift)),
                        )
                        lds_st(keys, SCR + 9, remain - above)
                    gpu.barrier()
                    return fx.Uint32(lds_ld(keys, SCR + 8)), lds_ld(keys, SCR + 9)

                prefix = fx.Uint32(0)
                remain = topk
                prefix_mask = 0
                for shift in (24, 16, 8, 0):
                    clear_hist()
                    gpu.barrier()
                    for jj in range_constexpr(ITEMS):
                        k = item_keys[jj]
                        if item_ok[jj] & ((k & fx.Uint32(prefix_mask)) == prefix):
                            digit = fx.Int32((k >> shift) & fx.Uint32(255))
                            fx.atomic_add(
                                keys + (wave * 256 + digit),
                                fx.Int32(1),
                                syncscope="workgroup",
                            )
                    gpu.barrier()
                    prefix, remain = select_digit(shift, prefix, remain)
                    prefix_mask |= 255 << shift
                threshold = prefix
                gt = [ok & (k > threshold) for ok, k in zip(item_ok, item_keys)]
                eq = [ok & (k == threshold) for ok, k in zip(item_ok, item_keys)]

                def scan_flags(flags):
                    local = fx.Int32(0)
                    offs = []
                    for f in flags:
                        offs.append(local)
                        local = local + f.select(fx.Int32(1), fx.Int32(0))
                    inclusive = fx.coop.warp_inclusive_scan(
                        local, fx.ReductionOp.ADD, width=64
                    )
                    wave_total = fx.Int32(
                        rocdl.readlane(T.i32, fx.Int32(inclusive), fx.Int32(63))
                    )
                    if lane == 63:
                        lds_st(keys, SCR + wave, wave_total)
                    gpu.barrier()
                    before = fx.Int32(0)
                    total = fx.Int32(0)
                    for w in range_constexpr(WAVES):
                        wc = lds_ld(keys, SCR + w)
                        before = before + (wave > w).select(wc, fx.Int32(0))
                        total = total + wc
                    base = before + inclusive - local
                    return [base + o for o in offs], total

                gt_off, n_gt = scan_flags(gt)
                gpu.barrier()
                eq_off, _ = scan_flags(eq)
                gpu.barrier()
                need_eq = topk - n_gt
                for jj in range_constexpr(ITEMS):
                    if gt[jj]:
                        emit(gt_off[jj], jj)
                    if eq[jj] & (eq_off[jj] < need_eq):
                        emit(n_gt + eq_off[jj], jj)

            def okey(bits):
                return fx.Uint32((bits >= 0).select(bits ^ fx.Int32(-(2**31)), ~bits))

            def put_sel(sel, slot, blk, loc):
                bo.buffer_store(
                    fx.Vector.from_elements(
                        [fx.Int32(blk), tag, fx.Int32(loc), tag], fx.Int32
                    ),
                    _rsrc(sel),
                    slot * 4,
                    cache_modifier=CM_DEV,
                )

            def sel_count(n):
                """Blocks the top-512 selection keeps of n candidate blocks: all of them up to 512. The segment
                select (n: the segment's blocks), the merge (n: a segment's candidates) and the attention (n: the
                row's blocks, which it counts itself instead of polling the select's count) all use it."""
                return fx.min(fx.Int32(512), n)

            def stage_qsa_select(layer):
                """Top-512 blocks per row. Task (row t, segment s), tasks from the top CTA down: exact radix top-512 of
                the blocks [8192 s, 8192 s + 8192) (16 per thread). One segment (contexts < 32k): the result is final
                -> sel[t]; else candidates -> cand[t][s], merged by CTA sel2_cta0 + t (stage_qsa_merge_select)."""
                ntask = _uniform(lds_ld(xi, SL_PFX + NT))
                ci = (G - 1) - bid
                nloop = (ntask - ci + G - 1) // G
                for it, _c in range(fx.Int32(0), nloop, 1, init=[fx.Int32(0)]):
                    it = fx.Int32(it)
                    i_task = ci + it * G
                    t = _uniform(find_bucket(SL_PFX, NT, i_task))
                    sg = i_task - lds_ld(xi, SL_PFX + t)
                    r = t // L
                    pos0 = req_p0(r)
                    rtt_row = rtt_row_of(r)
                    nb = (pos0 + t % L + 1) // 4
                    nseg = fx.max(
                        (nb + LY.SEG_BLOCKS - 1) // LY.SEG_BLOCKS, fx.Int32(1)
                    )
                    ITEMS = LY.SEG_BLOCKS // THREADS  # 16
                    b0 = sg * LY.SEG_BLOCKS
                    nbs = fx.min(fx.max(nb - b0, fx.Int32(0)), fx.Int32(LY.SEG_BLOCKS))
                    topk = sel_count(nbs)
                    item_idx = [
                        b0 + tid + THREADS * j_ for j_ in range_constexpr(ITEMS)
                    ]  # interleaved
                    item_ok = [i < nb for i in item_idx]
                    last = fx.max(nb - 1, fx.Int32(0))
                    item_loc = [rtt_at(rtt_row, fx.min(i, last) * 4) for i in item_idx]
                    # nb == 0: nothing to select; poll a pair this layer already published instead of ilog[-1]
                    ilog = (nb > 0).select(
                        mb(layer, "ilog") + fx.Int64(t) * (LY.MAX_BLOCKS * 8),
                        mb(layer, "qi")
                        if not QI_INLINE
                        else mb(layer, "qp") + fx.Int64(LY.QP_IDX_OFF // 2 * 8),
                    )
                    got = poll([(ilog, fx.min(i, last), 1) for i in item_idx], ITEMS)
                    item_keys = [okey(got[jj][0]) for jj in range(ITEMS)]
                    sel = mb(layer, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)
                    cs = t * LY.NSEG_MAX + sg
                    if nseg == 1:
                        radix_topk(
                            item_keys,
                            item_ok,
                            topk,
                            lambda slot, jj: put_sel(
                                sel, slot, item_idx[jj], item_loc[jj]
                            ),
                        )
                        if tid == 0:
                            put(sel, 1024, topk)
                    else:
                        ck = mb(layer, "cand_k")
                        cbl = mb(layer, "cand_bl")

                        def emit(slot, jj):
                            put(ck, cs * 512 + slot, got[jj][0])
                            put_sel(
                                cbl + fx.Int64(cs * 512 * 16),
                                slot,
                                item_idx[jj],
                                item_loc[jj],
                            )

                        radix_topk(item_keys, item_ok, topk, emit)
                    gpu.barrier()
                    _ = yield [fx.Int32(0)]

            def stage_qsa_merge_select(layer):
                """Long contexts: CTA sel2_cta0 + t merges the segment top-512s of row t (<= 9 x 512 candidates,
                one per (segment, thread)) into its top-512 -> sel[t]."""
                SEL2 = LY.sel2_cta0(NT)
                if bid >= SEL2:
                    t = bid - SEL2
                    nb = (req_p0(t // L) + t % L + 1) // 4
                    nseg = (nb + LY.SEG_BLOCKS - 1) // LY.SEG_BLOCKS
                    if nseg > 1:
                        # segment i holds min(512, its block count) candidates (known without polling cand_n)
                        def merge_prefix(bound):
                            cnt = [
                                sel_count(fx.max(nb - i * LY.SEG_BLOCKS, fx.Int32(0)))
                                for i in range(bound)
                            ]
                            item_ok = [
                                (i < nseg) & (tid < cnt[i]) for i in range(bound)
                            ]
                            # invalid items poll candidate 0 of segment 0 (always present)
                            cidx = [
                                item_ok[i].select(
                                    (t * LY.NSEG_MAX + i) * 512 + tid,
                                    t * LY.NSEG_MAX * 512,
                                )
                                for i in range(bound)
                            ]
                            ck = mb(layer, "cand_k")
                            cbl = mb(layer, "cand_bl")
                            got = poll(
                                [(ck, c, 1) for c in cidx]
                                + [(cbl, c * 2, 2) for c in cidx],
                                2 * bound,
                            )
                            item_keys = [okey(got[i][0]) for i in range(bound)]
                            blks = [got[bound + i][0] for i in range(bound)]
                            locs = [got[bound + i][1] for i in range(bound)]
                            sel = mb(layer, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)
                            radix_topk(
                                item_keys,
                                item_ok,
                                fx.Int32(512),
                                lambda slot, jj: put_sel(sel, slot, blks[jj], locs[jj]),
                            )
                            return sel

                        if const_expr(b2_verify):
                            # only as many segments as the row has
                            if nseg <= 2:
                                merge_prefix(2)
                            elif nseg <= 4:
                                merge_prefix(4)
                            else:
                                merge_prefix(LY.NSEG_MAX)
                            sel = mb(layer, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)
                        else:
                            sel = merge_prefix(LY.NSEG_MAX)
                        if tid == 0:
                            put(sel, 1024, fx.Int32(512))
                        gpu.barrier()

            def stage_qsa_capture_mtp(layer):
                """Publish the last accepted row's compact logical token indices
                to the shared SGLang buffer for this request pool slot."""
                r = bid
                if r < R:
                    req = _uniform(lds_ld(xi, RQ_REQ + r))
                    n = fx.Int32(
                        bo.buffer_load(
                            _rsrc(ptr(GI, LY.G_MTP_ACCEPT)), r, vec_width=1, dtype=T.i32
                        )
                    )
                    if (req > 0) & (n > 0) & (n <= L):
                        t = r * L + n - 1
                        seq = req_p0(r) + n
                        sel = mb(layer, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)
                        nsel = sel_count(seq // 4)
                        blk = poll([(sel, tid * 2, 1, tid < nsel)])[0][0]
                        tail = (seq // 4) * 4
                        ri = _rsrc(
                            ptr(GI, LY.G_MTP_INDICES)
                            + fx.Int64(req) * (mtp_index_stride * 4)
                        )
                        for j in range_constexpr(4):
                            tok = (tid < nsel).select(
                                blk * 4 + j,
                                ((tid == nsel) & (tail + j < seq)).select(
                                    tail + j, fx.Int32(-1)
                                ),
                            )
                            bo.buffer_store(tok, ri, tid * 4 + j)
                        if tid < 3:
                            tok = ((nsel == 512) & (tail + tid < seq)).select(
                                tail + tid, fx.Int32(-1)
                            )
                            bo.buffer_store(tok, ri, 2048 + tid)
                        if tid == 0:
                            bo.buffer_store(
                                seq, _rsrc(ptr(GI, LY.G_MTP_CAPTURED_LEN)), req
                            )

            def attn_task(layer, t, c, task, is_blk):
                """Split flash-decode on MFMA: task (token t, chunk c of 64 selected tokens) -> partial (o, m, l) of all
                24 heads in part slot ``task``; waves [4 kvh, 4 kvh + 4) serve kv head kvh. Batch tokens of the row's
                request (pos >= pos0 of the request) read K/V from kvnew. ``is_blk`` (trace time): a chunk of 16
                selected blocks; else the tail chunk (the <= 3 tokens of the incomplete last block, c = 32)."""
                r = t // L
                pos0 = req_p0(r)
                rtt_row = rtt_row_of(r)
                pos = pos0 + t % L
                seq = pos + 1
                sel = mb(layer, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)
                j = tid // 8
                ch = tid % 8
                qmb = mb(layer, "q")
                # the select's count, computed here (sel_count), so q and this thread's (block, loc) share one poll
                # round
                nsel = sel_count(seq // 4)
                qspec = [(qmb, t * (24 * 128) + tid + i * THREADS, 1) for i in range(6)]
                if const_expr(is_blk and not reuse_mtp_indices):
                    si = c * 16 + j // 4
                    got = poll(qspec + [(sel, fx.min(si, 511) * 2, 2, si < nsel)])
                else:
                    # The tail and reused-index chunks don't read the select mailbox.
                    got = poll(qspec)
                for i in range_constexpr(6):
                    pq = tid + i * THREADS
                    hd = pq // 128
                    lds_st(
                        xi,
                        ATT_Q_OFF + ((hd // 12) * 16 + hd % 12) * ATT_KS + pq % 128,
                        got[i][0],
                    )
                for i in range_constexpr(2):
                    z = tid + i * THREADS
                    lds_st(
                        xi,
                        ATT_Q_OFF
                        + ((z // 512) * 16 + 12 + (z % 512) // 128) * ATT_KS
                        + z % 128,
                        fx.Int32(0),
                    )
                if const_expr(reuse_mtp_indices):
                    req = _uniform(lds_ld(xi, RQ_REQ + r))
                    ri = _rsrc(
                        ptr(GI, LY.G_MTP_INDICES)
                        + fx.Int64(req) * (mtp_index_stride * 4)
                    )
                    slot = c * LY.ATT_CHUNK + j
                    frozen = fx.Int32(
                        bo.buffer_load(
                            ri,
                            fx.min(slot, LY.MTP_INDEX_WIDTH - 1),
                            vec_width=1,
                            dtype=T.i32,
                        )
                    )
                    captured = fx.Int32(
                        bo.buffer_load(
                            _rsrc(ptr(GI, LY.G_MTP_CAPTURED_LEN)),
                            req,
                            vec_width=1,
                            dtype=T.i32,
                        )
                    )
                    tok = (slot < LY.MTP_INDEX_WIDTH).select(
                        frozen, captured + slot - LY.MTP_INDEX_WIDTH
                    )
                    valid = (slot < mtp_index_stride) & (tok >= 0) & (tok < seq)
                    tokc = valid.select(tok, fx.Int32(0))
                    locv = rtt_at(rtt_row, tokc)
                elif const_expr(is_blk):
                    tok = got[6][0] * 4 + j % 4
                    valid = si < nsel
                    locv = got[6][1] + j % 4
                    tokc = fx.min(fx.max(tok, fx.Int32(0)), seq - 1)
                else:
                    # the incomplete last block: tokens [(seq // 4) * 4, seq)
                    tok = (seq // 4) * 4 + j
                    valid = tok < seq
                    locv = rtt_at(rtt_row, fx.min(tok, seq - 1))
                    tokc = fx.min(tok, seq - 1)
                # thread ch holds the 16 B chunks ch + 8 q (dims 8 (ch + 8 q) .. + 8) of its K/V rows; 64-bit
                # addresses: the KV pools may exceed 4 GB
                rowk = ptr(layer, LY.P_KBUF) + fx.Int64(locv) * 1024
                rowv = ptr(layer, LY.P_VBUF) + fx.Int64(locv) * 1024
                kw = [
                    [
                        fx.Vector(
                            global_load(rowk + (kvh * 512 + (ch + 8 * q) * 16), 4)
                        )
                        for q in range(4)
                    ]
                    for kvh in range(2)
                ]
                vw = [
                    [
                        fx.Vector(
                            global_load(rowv + (kvh * 512 + (ch + 8 * q) * 16), 4)
                        )
                        for q in range(4)
                    ]
                    for kvh in range(2)
                ]
                if valid & (tokc >= pos0):
                    kvnew = mb(layer, "kvnew")
                    tb = r * L + tokc - pos0
                    for kvh in range_constexpr(2):
                        kn = poll(
                            [
                                (
                                    kvnew,
                                    tb * 512 + kvh * 128 + (ch + 8 * q) * 4 + 2 * hf,
                                    2,
                                )
                                for q in range(4)
                                for hf in range(2)
                            ]
                        )
                        vn = poll(
                            [
                                (
                                    kvnew,
                                    tb * 512
                                    + 256
                                    + kvh * 128
                                    + (ch + 8 * q) * 4
                                    + 2 * hf,
                                    2,
                                )
                                for q in range(4)
                                for hf in range(2)
                            ]
                        )
                        kw[kvh] = [
                            fx.Vector.from_elements(kn[2 * q] + kn[2 * q + 1], fx.Int32)
                            for q in range(4)
                        ]
                        vw[kvh] = [
                            fx.Vector.from_elements(vn[2 * q] + vn[2 * q + 1], fx.Int32)
                            for q in range(4)
                        ]
                for kvh in range_constexpr(2):
                    for q in range_constexpr(4):
                        for e in range_constexpr(4):
                            lds_st(
                                xi,
                                ATT_OFF
                                + kvh * ATT_KV_WORDS
                                + j * ATT_KS
                                + (ch + 8 * q) * 4
                                + e,
                                kw[kvh][q][e],
                            )
                if ch == 0:
                    lds_st(
                        xi,
                        ATT_M_OFF + 64 + j,
                        valid.select(fx.Int32(1), fx.Int32(0)),
                    )
                gpu.barrier()
                # ---- S = Q K^T (MFMA): wave -> (kv head, 16-token tile), full 256 dims
                kvw = wave // 4
                nt_ = wave % 4
                cacc = fx.Vector.filled(4, 0.0, fx.Float32)
                for ks in range_constexpr(8):
                    dw = ks * 16 + (lane // 16) * 4
                    a = fx.ptr_load(
                        xs + (ATT_Q_OFF + (kvw * 16 + lane % 16) * ATT_KS + dw),
                        result_type=v4f,
                    ).bitcast(fx.BFloat16)
                    bk = fx.ptr_load(
                        xs
                        + (
                            ATT_OFF
                            + kvw * ATT_KV_WORDS
                            + (nt_ * 16 + lane % 16) * ATT_KS
                            + dw
                        ),
                        result_type=v4f,
                    ).bitcast(fx.BFloat16)
                    cacc = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, bk, cacc])
                    )
                for i in range_constexpr(4):
                    lds_st(
                        xs,
                        ATT_S_OFF
                        + kvw * 1024
                        + (4 * (lane // 16) + i) * 64
                        + nt_ * 16
                        + lane % 16,
                        cacc[i],
                    )
                gpu.barrier()
                # ---- V^T into the K regions (K is dead), softmax of the 2 x 16 (padded) head rows -> P (bf16)
                for kvh in range_constexpr(2):
                    for q in range_constexpr(4):
                        if const_expr(b2_verify):
                            # V rows as they are (transposed by the PV reads)
                            fx.ptr_store(
                                vw[kvh][q],
                                xi
                                + (
                                    ATT_OFF
                                    + kvh * ATT_KV_WORDS
                                    + j * ATT_KS
                                    + (ch + 8 * q) * 4
                                ),
                            )
                        else:
                            vv = vw[kvh][q].bitcast(fx.BFloat16)
                            for e in range_constexpr(8):
                                fx.ptr_store(
                                    vv[e],
                                    xb
                                    + (
                                        (ATT_OFF + kvh * ATT_KV_WORDS) * 2
                                        + ((ch + 8 * q) * 8 + e) * ATT_VS
                                        + j
                                    ),
                                )
                okv = lds_ld(xi, ATT_M_OFF + 64 + lane) != 0
                for r in range_constexpr(4):
                    row = wave + 8 * r  # (kvh, head) row: kvh = row // 16
                    hl = row % 16
                    sv = lds_ld(xs, ATT_S_OFF + row * 64 + lane) * (1.0 / 16.0)
                    live = okv & (hl < 12)
                    sv = live.select(sv, fx.Float32(NEG_INF))
                    mx = sv
                    for off in (32, 16, 8, 4, 2, 1):
                        mx = _xred(mx, off, fx.max)
                    pv = live.select(_exp(sv - mx), fx.Float32(0.0))
                    sm = wave_sum(pv)
                    fx.ptr_store(
                        pv.to(fx.BFloat16),
                        xb + (ATT_P_OFF * 2 + row * ATT_VS + lane),
                    )
                    if (lane == 0) & (hl < 12):
                        hh = (row // 16) * 12 + hl
                        lds_st(xs, ATT_M_OFF + hh, mx)
                        lds_st(xs, ATT_M_OFF + 24 + hh, sm)
                gpu.barrier()
                # ---- O = P V (MFMA): wave -> (kv head, 64 dims)
                part = mb(layer, "part")
                pbase = task * LY.PART_STRIDE
                for t2 in range_constexpr(4):
                    n0 = nt_ * 64 + t2 * 16
                    oacc = fx.Vector.filled(4, 0.0, fx.Float32)
                    for ks in range_constexpr(2):
                        ke = ks * 32 + (lane // 16) * 8
                        a = fx.ptr_load(
                            xs
                            + (ATT_P_OFF + ((kvw * 16 + lane % 16) * ATT_VS + ke) // 2),
                            result_type=v4f,
                        ).bitcast(fx.BFloat16)
                        if const_expr(b2_verify):
                            # 16 lanes transpose 4 tokens x 16 dims a read
                            offs = (
                                ATT_OFF
                                + kvw * ATT_KV_WORDS
                                + (ke + (lane % 16) // 4) * ATT_KS
                                + n0 // 2
                                + 2 * (lane % 4)
                            )
                            fragments = [
                                fx.Vector(
                                    llvm.call_intrinsic(
                                        T.vec(4, T.i16),
                                        "llvm.amdgcn.ds.read.tr16.b64",
                                        [(xs + (offs + u * 4 * ATT_KS)).llvm_ptr],
                                        [],
                                        [],
                                    )
                                ).bitcast(fx.BFloat16)
                                for u in range(2)
                            ]
                            bv = fx.Vector.from_elements(
                                [fragments[u][e] for u in range(2) for e in range(4)],
                                fx.BFloat16,
                            )
                        else:
                            bv = fx.ptr_load(
                                xs
                                + (
                                    ATT_OFF
                                    + kvw * ATT_KV_WORDS
                                    + ((n0 + lane % 16) * ATT_VS + ke) // 2
                                ),
                                result_type=v4f,
                            ).bitcast(fx.BFloat16)
                        oacc = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, bv, oacc])
                        )
                    if lane < 48:  # rows (heads) 4 (lane // 16) + i < 12
                        for i in range_constexpr(4):
                            if const_expr(b2_verify):
                                # untagged partials, released by the chunk's (m, l) record
                                head = kvw * 12 + 4 * (lane // 16) + i
                                index = (
                                    ((t * 24 + head) * LY.ATT_CHUNKS + c) * 256
                                    + n0
                                    + lane % 16
                                )
                                bo.buffer_store(
                                    oacc[i],
                                    _rsrc(scratch + fx.Int64(attn_partial_off)),
                                    index,
                                    cache_modifier=CM_DEV,
                                )
                            else:
                                put(
                                    part,
                                    pbase
                                    + (kvw * 12 + 4 * (lane // 16) + i) * 256
                                    + n0
                                    + lane % 16,
                                    oacc[i],
                                )
                if const_expr(b2_verify):
                    rocdl.s_waitcnt(vmcnt=0)
                    gpu.barrier()
                    if tid < 24:
                        vals = [
                            lds_ld(xi, ATT_M_OFF + tid),
                            tag,
                            lds_ld(xi, ATT_M_OFF + 24 + tid),
                            tag,
                        ]
                        bo.buffer_store(
                            fx.Vector.from_elements(vals, fx.Int32),
                            _rsrc(part),
                            (pbase + 24 * 256 + 2 * tid) * 2,
                            cache_modifier=CM_DEV,
                        )
                else:
                    if tid < 48:
                        put(
                            part,
                            pbase + 24 * 256 + tid,
                            lds_ld(xs, ATT_M_OFF + tid),
                        )
                gpu.barrier()

            def stage_qsa_attn(layer):
                """Block chunks, or all chunks when reusing the compact MTP selection."""
                chunks = LY.ATT_TASKS if reuse_mtp_indices else LY.ATT_BLK_TASKS
                NTASK = NT * chunks
                nloop = (NTASK - bid + G - 1) // G
                for it, _c in range(fx.Int32(0), nloop, 1, init=[fx.Int32(0)]):
                    it = fx.Int32(it)
                    task = bid + it * G
                    t = task // chunks
                    c = task % chunks
                    attn_task(layer, t, c, t * LY.ATT_TASKS + c, True)
                    _ = yield [fx.Int32(0)]

            def stage_qsa_tail(layer):
                """The tail chunk of token t (part slot t * ATT_TASKS + 32) on CTA tail_base + t (QH.tail + t in the
                hoisted order): it needs only q and kvnew / the KV cache (prep), not the selection, so it runs while
                scores and select run elsewhere. It comes after the scores / select stages in program order (right
                before the attention): on the CTAs they leave idle it still starts right after the prep, and on a CTA
                that also has a scores tile (a context past ~8k widens the scores) it no longer delays that tile."""
                # the 2-request verify: row t's tail on CTA t
                tt = placed(
                    0 if b2_verify else (LY.tail_base(R, NT) if QH is None else QH.tail)
                )
                if tt < NT:
                    attn_task(
                        layer,
                        tt,
                        LY.ATT_BLK_TASKS,
                        tt * LY.ATT_TASKS + LY.ATT_BLK_TASKS,
                        False,
                    )

            def stage_qsa_merge(layer):
                """Task (token, head): combine the chunk partials, sigmoid gate -> og."""
                qp = mb(layer, "qp")
                NTASK = NT * LY.MERGE_TASKS
                MG = G
                nloop = (NTASK - bid + MG - 1) // MG
                for it, _c in range(fx.Int32(0), nloop, 1, init=[fx.Int32(0)]):
                    it = fx.Int32(it)
                    task = bid + it * MG
                    t = task // LY.MERGE_TASKS
                    h = task % LY.MERGE_TASKS
                    part = mb(layer, "part")
                    NC = LY.ATT_CHUNKS
                    tb = t * LY.ATT_TASKS * LY.PART_STRIDE
                    if const_expr(b2_verify):
                        # a wave polls the (m, l) records of all chunks, one a lane, then copies
                        # its chunks' untagged partials to LDS while wave 0 forms the weights
                        lane_c = fx.min(lane, NC - 1)
                        at = tb + lane_c * LY.PART_STRIDE + 24 * 256 + 2 * h
                        header = poll([(part, at, 2)])[0]
                        first = _ordered_i32(wave)
                        bank = _rsrc(scratch + fx.Int64(attn_partial_off))
                        for base in range_constexpr(0, NC, WAVES):
                            chunk = base + first
                            if chunk < NC:
                                dst = xi + ACT + (base + wave) * 256
                                src = (((t * 24 + h) * NC + chunk) * 256 + lane * 4) * 4
                                rocdl.raw_ptr_buffer_load_lds(
                                    bank, dst.llvm_ptr, 16, src, fx.Int32(0), 0, CM_DEV
                                )
                        if wave == 0:
                            mc = header[0].bitcast(fx.Float32)
                            maximum = mc
                            for off in (32, 16, 8, 4, 2, 1):
                                maximum = _xred(maximum, off, fx.max)
                            wgt = (mc > NEG_INF * 0.5).select(
                                _exp(mc - maximum), fx.Float32(0.0)
                            )
                            if lane < NC:
                                lds_st(xs, OUTS + lane, wgt)
                                lds_st(xi, OUTS + 64 + lane, header[1])
                        rocdl.s_waitcnt(vmcnt=0)
                        gpu.barrier()
                        if tid < 256:
                            d = tid
                            gate_word = poll(
                                [
                                    (
                                        qp,
                                        t * (LY.QP_ROWS // 2)
                                        + (h * 512 + 256 + d) // 2,
                                        1,
                                    )
                                ]
                            )[0][0]
                            L = fx.Float32(0.0)
                            O = fx.Float32(0.0)
                            for cc in range_constexpr(NC):
                                wgt = lds_ld(xs, OUTS + cc)
                                L = L + wgt * lds_ld(xs, OUTS + 64 + cc)
                                O = O + wgt * lds_ld(xs, ACT + cc * 256 + d)
                            glo, ghi = bf2_f32(gate_word)
                            gt = (d % 2 == 0).select(glo, ghi)
                            og = O * _rcp(L) * sigmoid(gt)
                            fx.ptr_store(
                                og.to(fx.BFloat16), xb + ((OUTS + 128) * 2 + tid)
                            )
                    else:
                        if tid < NC:
                            pb = tb + tid * LY.PART_STRIDE + 24 * 256
                            ml = poll([(part, pb + h, 1), (part, pb + 24 + h, 1)])
                            lds_st(xs, OUTS + tid, ml[0][0].bitcast(fx.Float32))
                            lds_st(xs, OUTS + 64 + tid, ml[1][0].bitcast(fx.Float32))
                        gpu.barrier()
                        if tid < 256:
                            d = tid
                            M = lds_ld(xs, OUTS)
                            for cc in range_constexpr(1, NC):
                                M = fx.max(M, lds_ld(xs, OUTS + cc))
                            L = fx.Float32(0.0)
                            O = fx.Float32(0.0)
                            got = poll(
                                [
                                    (part, tb + cc * LY.PART_STRIDE + h * 256 + d, 1)
                                    for cc in range(NC)
                                ]
                                + [
                                    (
                                        qp,
                                        t * (LY.QP_ROWS // 2)
                                        + (h * 512 + 256 + d) // 2,
                                        1,
                                    )
                                ],
                                NC + 1,
                            )
                            for cc in range_constexpr(NC):
                                mc = lds_ld(xs, OUTS + cc)
                                wgt = (mc > NEG_INF * 0.5).select(
                                    _exp(mc - M), fx.Float32(0.0)
                                )
                                L = L + wgt * lds_ld(xs, OUTS + 64 + cc)
                                O = O + wgt * got[cc][0].bitcast(fx.Float32)
                            glo, ghi = bf2_f32(got[NC][0])
                            gt = (d % 2 == 0).select(glo, ghi)
                            og = O * _rcp(L) * sigmoid(gt)
                            fx.ptr_store(
                                og.to(fx.BFloat16), xb + ((OUTS + 128) * 2 + tid)
                            )
                    gpu.barrier()
                    if tid < 128:
                        put(
                            mb(layer, "og"),
                            t * (GDN_VAL_DIM // 2) + h * 128 + tid,
                            lds_ld(xi, OUTS + 128 + tid),
                        )
                    if const_expr(not block_fp8):
                        # The Quark o_proj needs the activation max over both waves.
                        g0_, g1_ = bf2_f32(lds_ld(xi, OUTS + 128 + fx.min(tid, 127)))
                        gm = fx.max(fx.max(g0_, -g0_), fx.max(g1_, -g1_))
                        for off in (32, 16, 8, 4, 2, 1):
                            gm = _xred(gm, off, fx.max)
                        if lane == 0:
                            lds_st(red, wave, gm)
                        gpu.barrier()
                        if tid == 0:
                            put(
                                mb(layer, "og_amax"),
                                t * 24 + h,
                                fx.max(lds_ld(red, 0), lds_ld(red, 1)),
                            )
                    gpu.barrier()
                    _ = yield [fx.Int32(0)]

            # ---- PLE (per-layer n-gram embedding, layer 1)
            def stage_ple_proj(layer):
                """[key; value] = [W_key; W_value] @ emb[t]  (800 row groups, <= 4 per CTA), all rows."""
                emb = ptr(GI, LY.G_PLE_EMB)
                act_gemm(
                    lambda h: stage_bf16_global(
                        emb, KH, ACT, S_ACT, row_elems=HIDDEN, elem0=h * KH
                    ),
                    _rsrc(ptr(layer, LY.P_PLE_W)),
                    (LY.PLE_RG + G - 1) // G,
                    lambda i: fx.min(bid + i * G, LY.PLE_RG - 1),
                    emit_bf_rows(
                        mb(layer, "ple_kv"),
                        LY.PLE_ROWS // 2,
                        valid=lambda i: bid + i * G < LY.PLE_RG,
                    ),
                )

            def stage_ple_apply(layer, src):
                """Every CTA, token by token: gates of the 4 branches (redundant), gated value + its group norm;
                then the dilated short conv of channels [40 bid, 40 bid + 40) over the T tokens (window after every
                token -> intermediate_conv_state[step]) -> mailbox ple_h[t] = H + gated + silu(conv) (+ ssq partials)."""
                kv = mb(layer, "ple_kv")
                NQ = HC_DIM // 4 // THREADS  # 5 quads per thread
                js = [tid + i * THREADS for i in range(NQ)]
                grp = [j // (HIDDEN // 4) for j in js]
                r_nk, r_nq, r_nc = (
                    _rsrc(ptr(layer, sl))
                    for sl in (LY.P_PLE_NK, LY.P_PLE_NQ, LY.P_PLE_NC)
                )
                c0 = bid * LY.PLE_CH_PER_CTA
                PO = W0  # [T][3][64] gv, gvn, h of this CTA's 40 channels

                def ldw(r, j):
                    return (
                        fx.Vector(bo.buffer_load(r, j * 2, vec_width=2, dtype=T.i32))
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                    )

                wk = [ldw(r_nk, j) for j in js]
                wq = [ldw(r_nq, j) for j in js]
                wc = [ldw(r_nc, j) for j in js]

                def per_group(vals):
                    acc = [fx.Float32(0.0) for _ in range(HC)]
                    for i in range_constexpr(NQ):
                        for g in range_constexpr(HC):
                            acc[g] = acc[g] + (grp[i] == g).select(
                                vals[i], fx.Float32(0.0)
                            )
                    return acc

                def gsel(vals, i):
                    r = vals[0]
                    for g in range_constexpr(1, HC):
                        r = (grp[i] == g).select(vals[g], r)
                    return r

                sq = lambda v: v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]  # noqa: E731
                for t in range_constexpr(NT):
                    hv = h_quads(src, [(t, j) for j in js])
                    got = poll(
                        [(kv, t * (LY.PLE_ROWS // 2) + j * 2, 2) for j in js]
                        + [
                            (
                                kv,
                                t * (LY.PLE_ROWS // 2)
                                + HC_DIM // 2
                                + (j % (HIDDEN // 4)) * 2,
                                2,
                            )
                            for j in js
                        ]
                    )
                    key = [
                        fx.Vector.from_elements(got[i], fx.Int32)
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                        for i in range(NQ)
                    ]
                    val = [
                        fx.Vector.from_elements(got[NQ + i], fx.Int32)
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                        for i in range(NQ)
                    ]
                    tots = block_sums(
                        per_group([sq(k) for k in key])
                        + per_group([sq(h_) for h_ in hv])
                    )
                    rk = [_rsq(tt * (1.0 / HIDDEN) + EPS) for tt in tots[:HC]]
                    rq = [_rsq(tt * (1.0 / HIDDEN) + EPS) for tt in tots[HC:]]
                    prods = []
                    for i in range_constexpr(NQ):
                        a, b = gsel(rk, i), gsel(rq, i)
                        pr = fx.Float32(0.0)
                        for e in range_constexpr(4):
                            kn = bf_round(key[i][e] * a * (fx.Float32(1.0) + wk[i][e]))
                            qn = bf_round(hv[i][e] * b * (fx.Float32(1.0) + wq[i][e]))
                            pr = pr + bf_round(kn * qn)
                        prods.append(pr)
                    gs = block_sums(per_group(prods))
                    act = []
                    for g in range_constexpr(HC):
                        gt = bf_round(bf_round(gs[g]) * (1.0 / HIDDEN**0.5))
                        mag = fx.max(fx.max(gt, -gt), fx.Float32(1.0e-6))
                        root = bf_round(_rcp(_rsq(mag)))
                        sgn = (gt > 0.0).select(
                            fx.Float32(1.0),
                            (gt < 0.0).select(fx.Float32(-1.0), fx.Float32(0.0)),
                        )
                        act.append(bf_round(sigmoid(bf_round(root * sgn))))
                    gv = [
                        [bf_round(gsel(act, i) * val[i][e]) for e in range(4)]
                        for i in range(NQ)
                    ]
                    tc = block_sums(
                        per_group(
                            [
                                g_[0] * g_[0]
                                + g_[1] * g_[1]
                                + g_[2] * g_[2]
                                + g_[3] * g_[3]
                                for g_ in gv
                            ]
                        )
                    )
                    rc = [_rsq(tt * (1.0 / HIDDEN) + EPS) for tt in tc]
                    for i in range_constexpr(NQ):
                        for e in range_constexpr(4):
                            el = js[i] * 4 + e
                            li_ = el - c0
                            if (li_ >= 0) & (li_ < LY.PLE_CH_PER_CTA):
                                gvn = bf_round(
                                    gv[i][e]
                                    * gsel(rc, i)
                                    * (fx.Float32(1.0) + wc[i][e])
                                )
                                lds_st(xs, PO + t * 192 + li_, gv[i][e])
                                lds_st(xs, PO + t * 192 + 64 + li_, gvn)
                                lds_st(xs, PO + t * 192 + 128 + li_, hv[i][e])
                gpu.barrier()
                r_cw = _rsrc(ptr(layer, LY.P_PLE_CW))
                r_ist = _rsrc(ptr(layer, LY.P_PLE_ISTATE))
                PH = PO + NT * 192  # [S][40] ple_h values
                if tid < LY.PLE_CH_PER_CTA:
                    c = c0 + tid
                    cw = (
                        fx.Vector(bo.buffer_load(r_cw, c * 2, vec_width=2, dtype=T.i32))
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                    )
                    for r_ in range_constexpr(R):
                        msr = _uniform(lds_ld(xi, RQ_MS + r_))
                        r_st = _rsrc(
                            ptr(layer, LY.P_PLE_STATE)
                            + fx.Int64(msr) * LY.PLE_STATE_SLOT_BYTES
                        )
                        win = [
                            fx.Float32(
                                fx.BFloat16(
                                    bo.buffer_load(
                                        r_st,
                                        c * LY.PLE_STATE_LEN + k,
                                        vec_width=1,
                                        dtype=T.bf16,
                                    )
                                )
                            )
                            for k in range(LY.PLE_STATE_LEN)
                        ]
                        for j_ in range_constexpr(L):
                            t = r_ * L + j_
                            win.append(lds_ld(xs, PO + t * 192 + 64 + tid))
                            w = win[j_ : j_ + LY.PLE_STATE_LEN + 1]
                            cv = bf_round(
                                cw[0] * w[0]
                                + cw[1] * w[3]
                                + cw[2] * w[6]
                                + cw[3] * w[9]
                            )
                            cv = bf_round(cv * sigmoid(cv))
                            out = bf_round(lds_ld(xs, PO + t * 192 + tid) + cv)
                            lds_st(
                                xs,
                                PH + t * 40 + tid,
                                bf_round(lds_ld(xs, PO + t * 192 + 128 + tid) + out),
                            )
                            for k in range_constexpr(LY.PLE_STATE_LEN):
                                bo.buffer_store(
                                    fx.Float32(w[k + 1]).to(fx.BFloat16),
                                    r_ist,
                                    r_ * ple_ist_row
                                    + (j_ * HC_DIM + c) * LY.PLE_STATE_LEN
                                    + k,
                                )
                gpu.barrier()
                NPP = NT * (LY.PLE_CH_PER_CTA // 2)
                for q0 in range_constexpr(0, NPP, THREADS):
                    q = tid + q0
                    if q < NPP:
                        t = q // (LY.PLE_CH_PER_CTA // 2)
                        p = q % (LY.PLE_CH_PER_CTA // 2)
                        a = lds_ld(xs, PH + t * 40 + 2 * p)
                        b = lds_ld(xs, PH + t * 40 + 2 * p + 1)
                        put_bf(
                            mb(layer, "ple_h"), t * (HC_DIM // 2) + c0 // 2 + p, a, b
                        )
                # sum-of-squares partial of this CTA's 40 channels (one branch) per token (not MIX_BRANCH: the mixer
                # reduces its own)
                if const_expr(not MIX_BRANCH):
                    if wave == 0:
                        for t in range_constexpr(NT):
                            v = (lane < LY.PLE_CH_PER_CTA).select(
                                lds_ld(xs, PH + t * 40 + fx.min(lane, 39)),
                                fx.Float32(0.0),
                            )
                            ss = wave_sum(v * v)
                            if lane == 0:
                                br = c0 // HIDDEN
                                put(
                                    mb(layer, "ple_ssq"),
                                    (t * 4 + br) * LY.PLE_PARTS
                                    + (c0 % HIDDEN) // LY.PLE_CH_PER_CTA,
                                    ss,
                                )
                gpu.barrier()

            # ---- verify prelude (embeddings + n-gram history)
            def stage_prelude():
                """CTA PRELUDE_CTA0 + t (row t of request r = t // L, step j = t % L): 16 PLE n-gram ids from (the
                request's history, its batch tokens) -> fp8 rows * scale -> emb[t] (global bf16); the n-gram context
                after step j -> intermediate_context[r][j]."""
                if (bid >= LY.PRELUDE_CTA0) & (bid < LY.PRELUDE_CTA0 + NT):
                    t = bid - LY.PRELUDE_CTA0
                    r = t // L
                    j = t % L
                    msr = _uniform(lds_ld(xi, RQ_MS + r))
                    r_ctx = _rsrc(ptr(GI, LY.G_NGRAM_CTX) + fx.Int64(msr) * 16)
                    r_meta = _rsrc(ptr(GI, LY.G_NGRAM_META))
                    r_ids = _rsrc(ptr(GI, LY.G_INPUT_IDS))

                    def ld64(r_, i):
                        w = fx.Vector(
                            bo.buffer_load(r_, i * 2, vec_width=2, dtype=T.i32)
                        )
                        return (fx.Int64(w[1]) << 32) | fx.Int64(fx.Uint32(w[0]))

                    def c_at(k):
                        """Token k of the request's sequence (k < 0: history c[-2], c[-1])."""
                        from_ids = ld64(r_ids, r * L + fx.max(k, fx.Int32(0)))
                        from_ctx = ld64(
                            r_ctx, fx.min(fx.max(k + 2, fx.Int32(0)), fx.Int32(1))
                        )
                        return (k >= 0).select(from_ids, from_ctx)

                    t0 = c_at(j - 2)
                    t1 = c_at(j - 1)
                    t2 = c_at(j)
                    eos = fx.Int64(eos_token_id)
                    NH = LY.NGRAM_HEADS
                    if tid < NH:
                        hd = tid
                        p2 = ((t0 == eos) | (t1 == eos)).select(eos, t0)
                        mixed = (t2 * ld64(r_meta, 0)) ^ (t1 * ld64(r_meta, 1))
                        mixed3 = mixed ^ (p2 * ld64(r_meta, 2))
                        m = (hd < LY.HEADS_PER_NGRAM).select(mixed, mixed3)
                        vsz = ld64(r_meta, 3 + hd)
                        off = ld64(r_meta, 3 + NH + hd)
                        nid = fx.Int64(fx.Uint64(m) % fx.Uint64(vsz)) + off
                        lds_st(xi, PREP_OFF + 2 * tid, fx.Int32(nid))
                        lds_st(xi, PREP_OFF + 2 * tid + 1, fx.Int32(nid >> 32))
                    gpu.barrier()
                    scale = fx.Float32(
                        fx.BFloat16(
                            bo.buffer_load(
                                _rsrc(ptr(GI, LY.G_NGRAM_SCALE)),
                                0,
                                vec_width=1,
                                dtype=T.bf16,
                            )
                        )
                    )
                    r_emb = _rsrc(ptr(GI, LY.G_PLE_EMB))
                    DW = LY.NGRAM_DIM // 4  # 40 dwords per head row
                    for rr in range_constexpr((NH + WAVES - 1) // WAVES):
                        hd = wave + WAVES * rr
                        if hd < NH:
                            lo = _uniform(lds_ld(xi, PREP_OFF + 2 * hd))
                            hi = _uniform(lds_ld(xi, PREP_OFF + 2 * hd + 1))
                            rowaddr = (
                                ptr(GI, LY.G_NGRAM_W)
                                + ((fx.Int64(hi) << 32) | fx.Int64(fx.Uint32(lo)))
                                * LY.NGRAM_DIM
                            )
                            if lane < DW:
                                word = fx.Int32(
                                    bo.buffer_load(
                                        _rsrc(rowaddr), lane, vec_width=1, dtype=T.i32
                                    )
                                )
                                one = fx.Float32(1.0).ir_value()
                                vals = []
                                for half in range_constexpr(2):
                                    pr = fx.Vector(
                                        rocdl.cvt_scalef32_pk_bf16_fp8(
                                            T.vec(2, T.bf16),
                                            word.ir_value(),
                                            one,
                                            bool(half),
                                        )
                                    )
                                    vals += [
                                        fx.Float32(pr[0]) * scale,
                                        fx.Float32(pr[1]) * scale,
                                    ]
                                # = t * HIDDEN + hd * 160 + 4 lane
                                e0 = (t * NH + hd) * LY.NGRAM_DIM + lane * 4
                                bo.buffer_store(
                                    fx.Vector.from_elements(
                                        [
                                            bf16_pair(vals[0], vals[1]).bitcast(
                                                fx.Int32
                                            ),
                                            bf16_pair(vals[2], vals[3]).bitcast(
                                                fx.Int32
                                            ),
                                        ],
                                        fx.Int32,
                                    ),
                                    r_emb,
                                    e0 // 2,
                                )
                    if tid == 0:
                        bo.buffer_store(
                            fx.Vector.from_elements(
                                [
                                    fx.Int32(t1),
                                    fx.Int32(t1 >> 32),
                                    fx.Int32(t2),
                                    fx.Int32(t2 >> 32),
                                ],
                                fx.Int32,
                            ),
                            _rsrc(ptr(GI, LY.G_NGRAM_ICTX)),
                            r * (2 * ictx_row) + j * 4,
                        )
                    gpu.barrier()

            # ---- MTP draft input fusion
            def stage_mtp_fusion():
                """H[t] = fc_embedding(gemma_norm(embed(tok_t)))  (broadcast to the 4 branches)
                          + fc_hidden(gemma_norm(hc_hidden[t]) per branch)   -> mailbox mtp_h (+ sum-of-squares partials).
                Every CTA computes the row norms; CTA rg < 160 runs both GEMMs for rows [16 rg, 16 rg + 16): fc_embedding
                with the S row columns, fc_hidden with the 4 S (row, branch) columns, the normalized B rows staged in MF_KP
                K phases (accumulators kept across the phases)."""
                r_hin = _rsrc(ptr(GI, LY.G_MTP_HIN))
                r_emb = ptr(GI, LY.G_EMBED_W)
                r_pe = _rsrc(ptr(GI, LY.G_MTP_PE))
                r_ph = _rsrc(ptr(GI, LY.G_MTP_PH))
                NQE = HIDDEN // 4
                NQH = HC_DIM // 4

                def emb_quad(t, q):
                    tok = lds_ld(xi, EMB_TOK + t)
                    w = fx.Vector(
                        bo.buffer_load(
                            _rsrc(r_emb + fx.Int64(tok) * (HIDDEN * 2)),
                            q * 2,
                            vec_width=2,
                            dtype=T.i32,
                        )
                    )
                    return w.bitcast(fx.BFloat16).to(fx.Float32)

                def hin_quad(t, q):
                    w = fx.Vector(
                        bo.buffer_load(
                            r_hin, t * (HC_DIM // 2) + q * 2, vec_width=2, dtype=T.i32
                        )
                    )
                    return w.bitcast(fx.BFloat16).to(fx.Float32)

                # rstd of every embedding row and hidden row: wave per row, loop over the row's 16-byte quads
                for t0 in range_constexpr(0, NT, WAVES):
                    t = t0 + wave
                    if t < NT:
                        ae = fx.Float32(0.0)
                        for i in range_constexpr(NQE // 64):
                            v = emb_quad(t, lane + 64 * i)
                            ae = (
                                ae
                                + v[0] * v[0]
                                + v[1] * v[1]
                                + v[2] * v[2]
                                + v[3] * v[3]
                            )
                        ae = wave_sum(ae)
                        if lane == 0:
                            lds_st(xs, MF_RS + t, _rsq(ae * (1.0 / HIDDEN) + EPS))
                        res = None
                        for it, st in range(
                            fx.Int32(0), fx.Int32(NQH // 256), 1, init=[fx.Float32(0.0)]
                        ):
                            it = fx.Int32(it)
                            ah = st[0]
                            for i in range_constexpr(4):
                                v = hin_quad(t, (it * 4 + i) * 64 + lane)
                                ah = (
                                    ah
                                    + v[0] * v[0]
                                    + v[1] * v[1]
                                    + v[2] * v[2]
                                    + v[3] * v[3]
                                )
                            res = yield [ah]
                        ah = wave_sum(
                            fx.Float32(
                                res[0] if isinstance(res, (list, tuple)) else res
                            )
                        )
                        if lane == 0:
                            lds_st(xs, MF_RS + NT + t, _rsq(ah * (1.0 / HC_DIM) + EPS))
                gpu.barrier()
                is_g = bid < LY.OUT_RG
                rg = fx.min(bid, LY.OUT_RG - 1)
                NKC = HIDDEN // 64
                NQP = MF_KC // 32  # 32-K sub-chunks per phase
                QPW = (NQP + WAVES - 1) // WAVES
                r_fe = rsrc_if(ptr(GI, LY.G_MTP_FCE), is_g, HIDDEN * HIDDEN * 2)
                r_fh = rsrc_if(ptr(GI, LY.G_MTP_FCH), is_g, HIDDEN * HIDDEN * 2)
                acc_e = zero_acc()
                acc_h = [fx.Float32(0.0)] * (4 * NCTH)
                NQC = MF_KC // 4  # staged quads per row per phase
                for ph in range_constexpr(MF_KP):
                    k0 = ph * MF_KC
                    if const_expr(ph > 0):
                        _pin(acc_e + acc_h)
                        gpu.barrier()
                    # normalized B rows of this K phase -> LDS (bf16): embedding rows, then (row, branch) hidden rows
                    NE_ = NT * NQC
                    for i in range_constexpr((NE_ + THREADS - 1) // THREADS):
                        q = fx.min(tid + i * THREADS, NE_ - 1)
                        row = q // NQC
                        kq = q % NQC
                        k = k0 + 4 * kq
                        v = emb_quad(row, k // 4)
                        w = (
                            fx.Vector(
                                bo.buffer_load(r_pe, k // 2, vec_width=2, dtype=T.i32)
                            )
                            .bitcast(fx.BFloat16)
                            .to(fx.Float32)
                        )
                        re_ = lds_ld(xs, MF_RS + row)
                        o = [
                            bf_round(v[e] * re_ * (fx.Float32(1.0) + w[e]))
                            for e in range(4)
                        ]
                        if tid + i * THREADS < NE_:
                            lds_st(
                                xs, MF_B + row * S_MF + 2 * kq, bf16_pair(o[0], o[1])
                            )
                            lds_st(
                                xs,
                                MF_B + row * S_MF + 2 * kq + 1,
                                bf16_pair(o[2], o[3]),
                            )
                    NH_ = 4 * NT * NQC
                    for i in range_constexpr((NH_ + THREADS - 1) // THREADS):
                        q = fx.min(tid + i * THREADS, NH_ - 1)
                        c = q // NQC
                        kq = q % NQC
                        t = c // 4
                        kk = (c % 4) * HIDDEN + k0 + 4 * kq
                        v = hin_quad(t, kk // 4)
                        w = (
                            fx.Vector(
                                bo.buffer_load(r_ph, kk // 2, vec_width=2, dtype=T.i32)
                            )
                            .bitcast(fx.BFloat16)
                            .to(fx.Float32)
                        )
                        rh_ = lds_ld(xs, MF_RS + NT + t)
                        o = [
                            bf_round(v[e] * rh_ * (fx.Float32(1.0) + w[e]))
                            for e in range(4)
                        ]
                        if tid + i * THREADS < NH_:
                            lds_st(
                                xs,
                                MF_B + (NT + c) * S_MF + 2 * kq,
                                bf16_pair(o[0], o[1]),
                            )
                            lds_st(
                                xs,
                                MF_B + (NT + c) * S_MF + 2 * kq + 1,
                                bf16_pair(o[2], o[3]),
                            )
                        if const_expr(i % 4 == 3):
                            _pin(
                                acc_e + acc_h, mem=True
                            )  # bounds the staging loads in flight
                    gpu.barrier()
                    # every CTA runs the MMAs (CTAs >= 160 read zero-size weight descriptors: no traffic)
                    units_e, units_h = [], []
                    for j in range_constexpr(QPW):
                        ql = wave + WAVES * j
                        qlc = fx.min(ql, NQP - 1)
                        gq = ph * NQP + qlc
                        cf = (ql < NQP).select(fx.Float32(1.0), fx.Float32(0.0))
                        units_e.append(
                            unit_bf16(
                                r_fe,
                                rg,
                                0,
                                NKC,
                                lambda ct, ph=ph: (
                                    MF_B
                                    + fx.min(lane % 16 + 16 * ct, NT - 1) * S_MF
                                    - ph * NQP * 16
                                    + (lane // 16) * 4
                                ),
                                coef=cf,
                                subs=(gq,),
                            )
                        )
                        units_h.append(
                            unit_bf16(
                                r_fh,
                                rg,
                                0,
                                NKC,
                                lambda ct, ph=ph: (
                                    MF_B
                                    + (NT + fx.min(lane % 16 + 16 * ct, 4 * NT - 1))
                                    * S_MF
                                    - ph * NQP * 16
                                    + (lane // 16) * 4
                                ),
                                coef=cf,
                                subs=(gq,),
                            )
                        )
                    acc_e = mma_units(acc_e, units_e)
                    acc_h = mma_units(acc_h, units_h, NCTH)
                _pin(acc_e + acc_h)
                gpu.barrier()
                for ct in range_constexpr(NCTE):
                    fx.ptr_store(
                        fx.Vector.from_elements(acc_e[4 * ct : 4 * ct + 4], fx.Float32),
                        red + ((ct * WAVES + wave) * 64 + lane) * 4,
                    )
                for ct in range_constexpr(NCTH):
                    fx.ptr_store(
                        fx.Vector.from_elements(acc_h[4 * ct : 4 * ct + 4], fx.Float32),
                        red + (((NCTE + ct) * WAVES + wave) * 64 + lane) * 4,
                    )
                gpu.barrier()

                def red_col(slot, r, c):
                    tot = fx.Float32(0.0)
                    for w_ in range_constexpr(WAVES):
                        tot = tot + lds_ld(
                            red,
                            ((slot * WAVES + w_) * 64 + 16 * (r // 4) + c) * 4 + r % 4,
                        )
                    return tot

                if is_g:
                    for q0 in range_constexpr(0, 32 * NT, THREADS):
                        q = tid + q0
                        if q < 32 * NT:
                            t = q // 32
                            b = (q % 32) // 8
                            p = q % 8
                            ch = 4 * t + b
                            o = []
                            for e in range_constexpr(2):
                                r = 2 * p + e
                                ye = bf_round(red_col(t // 16, r, t % 16))
                                yh = bf_round(red_col(NCTE + ch // 16, r, ch % 16))
                                o.append(bf_round(ye + yh))
                            put_bf(
                                mb(0, "mtp_h"),
                                t * (HC_DIM // 2) + (b * HIDDEN + rg * 16) // 2 + p,
                                o[0],
                                o[1],
                            )
                            if const_expr(not MIX_BRANCH):
                                # (MIX_BRANCH: the mixer reduces its own branch's sum of squares)
                                ss = o[0] * o[0] + o[1] * o[1]
                                for off in (4, 2, 1):
                                    ss = _xred(ss, off, lambda a, c: a + c)
                                if p == 0:
                                    put(
                                        mb(0, "mtp_ssq"),
                                        (t * 4 + b) * LY.NPART + rg,
                                        ss,
                                    )
                gpu.barrier()

            # ---- target verify of 1 MXFP4 request (b1_verify): its stages
            def output_group_b1():
                # Keep both residual updates on the same CTA so the next update can read LDS.
                return (bid + G - 32) % G

            def store_four_rows_b1(acc, slot):
                # A column of the MFMA is a verify token. Arrange its 16
                # output rows consecutively for the cross-wave reduction.
                if lane % 16 < NT:
                    at = slot * 64 + (lane % 16) * 16 + (lane // 16) * 4
                    fx.ptr_store(fx.Vector.from_elements(acc, fx.Float32), red + at)

            def reduced_mix_b1(layer, hc):
                # A separate tagged slice for each mixer, within the spare layer
                # of the existing scratch allocation.
                offset = (2 * layer + (1 if hc == "m" else 0)) * NT * HC_LOWRANK * 4
                return mb(n_layers, "part") + fx.Int64(offset)

            def mix_gate_b1(layer, hc):
                return mb(n_layers, "og") + fx.Int64(
                    (2 * layer + (1 if hc == "m" else 0)) * NT * HC * 8
                )

            def sum_gate_b1(layer, hc):
                if tid < NT * HC:
                    parts = poll(
                        [
                            (mb(layer, hc + ".injp"), sl * NT * HC + tid, 1)
                            for sl in range(LY.MIX_KSPLIT)
                        ]
                    )
                    v = parts[0][0].bitcast(fx.Float32)
                    for sl in range_constexpr(1, LY.MIX_KSPLIT):
                        v = v + parts[sl][0].bitcast(fx.Float32)
                    put(
                        mix_gate_b1(layer, hc),
                        tid,
                        fx.Float32(2.0) * sigmoid(v * (1.0 / HC)),
                    )

            def sum_mix_tile_b1(layer, hc, rg):
                if tid < NT * 8:
                    t = tid // 8
                    k = rg * 16 + (tid % 8) * 2
                    mixd = mb(layer, hc + ".mixd")
                    parts = poll(
                        [
                            (mixd, (sl * NT + t) * HC_LOWRANK + k, 2)
                            for sl in range(LY.MIX_KSPLIT)
                        ]
                    )
                    out = []
                    for e in range_constexpr(2):
                        v = fx.Float32(0.0)
                        for sl in range_constexpr(LY.MIX_KSPLIT):
                            v = v + parts[sl][e].bitcast(fx.Float32)
                        v = v * (1.0 / HC)
                        out.append(v * sigmoid(v))
                    put_bf(
                        reduced_mix_b1(layer, hc),
                        (t * HC_LOWRANK + k) // 2,
                        out[0],
                        out[1],
                    )

            def norm_rows_b1(layer, hc):
                index = 2 * layer + (1 if hc == "m" else 0)
                return mb(n_layers, "ilog") + fx.Int64(index * NT * HC_DIM * 4)

            def publish_hn_b1(layer, hc, src, p_norm):
                # Each producer normalizes 256 features of all four tokens. The
                # down and up projections consume identical rounded BF16 values.
                block = bid - (G - HC_DIM // 256)
                branch = block // (HIDDEN // 256)
                t = tid // 128
                word = block * 128 + tid % 128
                _, haddr, skind, saddr, npart = src
                sidx = [
                    (t * HC + branch) * npart + fx.min(lane + i, npart - 1)
                    for i in range(0, npart, 64)
                ]
                if const_expr(skind == "mb"):
                    got = poll(
                        [(saddr, j, 1) for j in sidx]
                        + [(haddr, t * (HC_DIM // 2) + word, 1)]
                    )
                    ss = [v[0].bitcast(fx.Float32) for v in got[:-1]]
                    h0, h1 = bf2_f32(got[-1][0])
                else:
                    ss = [
                        fx.Float32(
                            bo.buffer_load(_rsrc(saddr), j, vec_width=1, dtype=T.f32)
                        )
                        for j in sidx
                    ]
                    h0, h1 = bf2_f32(h_words(src, t, [word])[0])
                acc = fx.Float32(0.0)
                for i in range_constexpr(len(ss)):
                    acc = acc + (lane + 64 * i < npart).select(ss[i], fx.Float32(0.0))
                inv = _rsq(wave_sum(acc) * (1.0 / HIDDEN) + EPS)
                w = fx.Int32(
                    bo.buffer_load(
                        _rsrc(ptr(layer, p_norm)), word, vec_width=1, dtype=T.i32
                    )
                )
                w0, w1 = bf2_f32(w)
                put_bf(
                    norm_rows_b1(layer, hc),
                    t * (HC_DIM // 2) + word,
                    h0 * inv * (fx.Float32(1.0) + w0),
                    h1 * inv * (fx.Float32(1.0) + w1),
                )

            def fetch_mixer_b1(layer, weight):
                if bid < LY.MIX_UP_TASKS:
                    desc = _rsrc(ptr(layer, weight))
                    rg = (wave // 2) * (HIDDEN // 16) + bid
                    nk = HC_LOWRANK // 64
                    for unit in range_constexpr(6):
                        kc = fx.min(wave % 2 + 2 * (unit // 2), nk - 1)
                        word = (((rg * nk + kc) * 2 + unit % 2) * 64 + lane) * 16
                        dest = MIX_PREFETCH + (unit * THREADS + wave * 64) * 4
                        rocdl.raw_ptr_buffer_load_lds(
                            desc, (xi + dest).llvm_ptr, 16, word, fx.Int32(0), 0, CM_NT
                        )

            def grouped_mix_down_b1(layer, hc, weight):
                # Two adjacent row tiles share one normalized 1024-feature
                # slice. Each tile keeps the eight original K partials.
                tiles = 2
                nparts = LY.MIX_KSPLIT
                count = ((LY.MIX_DOWN_RG + tiles - 1) // tiles) * nparts
                if bid < count:
                    slice_ = bid % nparts
                    first_rg = (bid // nparts) * tiles
                    tile = wave // (WAVES // tiles)
                    part = wave % (WAVES // tiles)
                    rg = fx.min(first_rg + tile, LY.MIX_DOWN_RG - 1)
                    rd = _rsrc(ptr(layer, weight))
                    groups = []
                    for i in range_constexpr(tiles):
                        pw = part + i * (WAVES // tiles)
                        units = []
                        for chunk in range_constexpr(2):
                            k = pw * 2 + chunk
                            units.append(
                                unit_bf16(
                                    rd,
                                    rg,
                                    slice_ * 16 + k,
                                    HC_DIM // 64,
                                    bcol(MIX_HNS, S_HNS, k * 32),
                                )
                            )
                        groups.append(units)
                    addr = norm_rows_b1(layer, hc)
                    t0 = tid // 256
                    word = slice_ * 512 + (tid % 256) * 2
                    val = poll(
                        [
                            (addr, (t0 + i * 2) * (HC_DIM // 2) + word, 2)
                            for i in range(2)
                        ]
                    )
                    for i in range_constexpr(2):
                        fx.ptr_store(
                            fx.Vector.from_elements(val[i], fx.Int32),
                            xi + MIX_HNS + (t0 + i * 2) * S_HNS + (tid % 256) * 2,
                        )
                    gpu.barrier()
                    for i in range_constexpr(tiles):
                        pw = part + i * (WAVES // tiles)
                        acc = mma_units(zero_acc(), groups[i])
                        _pin(acc, mem=True)
                        store_four_rows_b1(acc, tile * WAVES + pw)
                    gpu.barrier()
                    if tid < tiles * NT * 16:
                        dest_tile = tid // (NT * 16)
                        dest_rg = first_rg + dest_tile
                        t = tid // 16 % NT
                        r = tid % 16
                        part_sum = red_rows(0, WAVES, r, t, dest_tile)
                        if dest_rg < LY.MIX_DOWN_RG - 1:
                            put(
                                mb(layer, hc + ".mixd"),
                                (slice_ * NT + t) * HC_LOWRANK + dest_rg * 16 + r,
                                part_sum,
                            )
                        elif (dest_rg == LY.MIX_DOWN_RG - 1) & (r < HC):
                            put(
                                mb(layer, hc + ".injp"),
                                (slice_ * NT + t) * HC + r,
                                part_sum,
                            )
                    gpu.barrier()

            def stage_mix_b1(layer, hc, src, p_norm, p_down, p_up, x_out=None):
                """x[t] = mean_b sigmoid(W_up silu(W_down Hn[t] / HC))_b * Hn[t]_b -> mailbox mixx [T][2560];
                combine-gate partials (per K-slice; the gate's rows are the last tile of the down weight) -> injp."""
                shared_hn = src[0] != "embed"
                up_src = ("mb", norm_rows_b1(layer, hc)) if shared_hn else src
                r_wn = _rsrc(ptr(layer, p_norm))
                mixd = mb(layer, hc + ".mixd")
                mixx = mb(layer, hc + ".mixx")
                if const_expr(shared_hn):
                    grouped_mix_down_b1(layer, hc, p_down)
                    if const_expr(
                        hc == "a" and layer < n_layers and (plan[layer] == "gdn")
                    ):
                        fetch_gdn_projection_b1(layer)
                    # Dedicated workgroups reduce the ten split-K partials for the up projection.
                    reducer = (bid + G - 198) % G
                    if reducer < HC_LOWRANK // 16:
                        sum_mix_tile_b1(layer, hc, reducer)
                    if const_expr(x_out is None):
                        if reducer == HC_LOWRANK // 16:
                            sum_gate_b1(layer, hc)
                else:
                    NKC_D = HC_DIM // 64
                    CPT = NKC_D // LY.MIX_KSPLIT  # 16 chunks = 1024 K per slice
                    CPW = CPT // WAVES
                    is_dn = bid < LY.MIX_DOWN_TASKS
                    r_wd = _rsrc(ptr(layer, p_down))
                    rg_d = fx.min(bid, LY.MIX_DOWN_TASKS - 1) // LY.MIX_KSPLIT
                    ks_d = fx.min(bid, LY.MIX_DOWN_TASKS - 1) % LY.MIX_KSPLIT
                    k0 = ks_d * (CPT * 64)
                    dunits = [
                        unit_bf16(
                            r_wd,
                            rg_d,
                            ks_d * CPT + wave * CPW + c,
                            NKC_D,
                            bcol(MIX_HNS, S_HNS, (wave * CPW + c) * 32),
                        )
                        for c in range(CPW)
                    ]
                    NQ = (
                        256 * NT
                    )  # quads of the Hn K-slice [k0, k0 + 1024) of all tokens
                    NIQ = (NQ + THREADS - 1) // THREADS
                    hitems = []
                    for i in range_constexpr(NIQ):
                        # affine in i: the poll addresses share base registers
                        if const_expr(NQ % THREADS == 0):
                            hitems.append(
                                (tid // 256 + (THREADS // 256) * i, tid % 256)
                            )
                        else:
                            q = fx.min(tid + i * THREADS, NQ - 1)
                            hitems.append((q // 256, q % 256))
                    if const_expr(src[0] == "embed"):
                        embed_rstd(src)
                        hvs = h_quads(src, [(t, k0 // 4 + j) for t, j in hitems])
                    else:
                        # one poll round: this wave's sum-of-squares partials (rstd of its (t, b) combos) + the H quads
                        _, haddr, skind, saddr, npart = src
                        NC = 4 * NT
                        NPL = (npart + 63) // 64
                        combos = [c0 + wave for c0 in range(0, NC, WAVES)]
                        sidx = [
                            (c if c0_ + WAVES <= NC else fx.min(c, NC - 1)) * npart
                            + (
                                lane + 64 * i
                                if 64 * i + 64 <= npart
                                else fx.min(lane + 64 * i, npart - 1)
                            )
                            for c0_, c in zip(range(0, NC, WAVES), combos)
                            for i in range(NPL)
                        ]
                        hspecs = [(t, k0 // 4 + j) for t, j in hitems]
                        if const_expr(skind == "mb" and src[0] == "mb"):
                            got = poll(
                                [(saddr, j_, 1) for j_ in sidx]
                                + [
                                    (haddr, t * (HC_DIM // 2) + q * 2, 2)
                                    for t, q in hspecs
                                ],
                                32,
                            )
                            svals = [
                                g_[0].bitcast(fx.Float32) for g_ in got[: len(sidx)]
                            ]
                            hvs = [
                                fx.Vector.from_elements(g_, fx.Int32)
                                for g_ in got[len(sidx) :]
                            ]  # bf16, widened at use
                        else:
                            if const_expr(skind == "global"):
                                r_ss = _rsrc(saddr)
                                svals = [
                                    fx.Int32(
                                        bo.buffer_load(
                                            r_ss, j_, vec_width=1, dtype=T.i32
                                        )
                                    ).bitcast(fx.Float32)
                                    for j_ in sidx
                                ]
                            else:
                                svals = [
                                    g_[0].bitcast(fx.Float32)
                                    for g_ in poll([(saddr, j_, 1) for j_ in sidx])
                                ]
                            hvs = h_quads(src, hspecs)
                        for ci in range_constexpr(len(combos)):
                            acc = fx.Float32(0.0)
                            for i in range_constexpr(NPL):
                                acc = acc + (lane + 64 * i < npart).select(
                                    svals[ci * NPL + i], fx.Float32(0.0)
                                )
                            tot = wave_sum(acc)
                            if (lane == 0) & (combos[ci] < NC):
                                lds_st(
                                    xs,
                                    MIX_RSTD + combos[ci],
                                    _rsq(tot * (1.0 / HIDDEN) + EPS),
                                )
                        gpu.barrier()
                    if is_dn:
                        for n_ in range_constexpr(NIQ):
                            t, j = hitems[n_]
                            k = k0 + 4 * j
                            wv = (
                                fx.Vector(
                                    bo.buffer_load(
                                        r_wn, k // 2, vec_width=2, dtype=T.i32
                                    )
                                )
                                .bitcast(fx.BFloat16)
                                .to(fx.Float32)
                            )
                            hq = hvs[n_]
                            if const_expr(src[0] == "mb" and skind == "mb"):
                                hq = hq.bitcast(fx.BFloat16).to(fx.Float32)
                            o = [hn_value(t, k, hq[e], wv[e]) for e in range(4)]
                            lds_st(
                                xs, MIX_HNS + t * S_HNS + j * 2, bf16_pair(o[0], o[1])
                            )
                            lds_st(
                                xs,
                                MIX_HNS + t * S_HNS + j * 2 + 1,
                                bf16_pair(o[2], o[3]),
                            )
                    if is_dn:
                        gpu.barrier()
                        gemm_tile(dunits)
                        gpu.barrier()
                        if rg_d < LY.MIX_DOWN_RG - 1:
                            if tid < 16 * NT:
                                r = tid % 16
                                t = tid // 16
                                put(
                                    mixd,
                                    (ks_d * NT + t) * HC_LOWRANK + rg_d * 16 + r,
                                    red_rows(0, WAVES, r, t),
                                )
                        else:  # combine-gate tile: rows 0..3 = Hn[t, slice] . Winj_b[slice]
                            if tid < 4 * NT:
                                b = tid % 4
                                t = tid // 4
                                put(
                                    mb(layer, hc + ".injp"),
                                    (ks_d * NT + t) * 4 + b,
                                    red_rows(0, WAVES, b, t),
                                )
                # ---- up + branch mean: task u covers outputs [16u, 16u+16) of all 4 branches, all tokens
                NKC_U = HC_LOWRANK // 64
                is_up = bid < LY.MIX_UP_TASKS
                r_wu = rsrc_if(ptr(layer, p_up), is_up, HC_DIM * HC_LOWRANK * 2)
                u = fx.min(bid, LY.MIX_UP_TASKS - 1)
                b = wave // 2
                h = wave % 2
                pre = []
                for c in range_constexpr(3):
                    kk = h + 2 * c
                    kc = fx.min(kk, NKC_U - 1)
                    if const_expr((hc == "a" and 0 < layer < n_layers) and 2 * c < 6):
                        if const_expr(c == 0):
                            rocdl.s_waitcnt(vmcnt=0)
                        halves = [
                            (
                                sp,
                                fx.ptr_load(
                                    xi
                                    + MIX_PREFETCH
                                    + ((2 * c + sp) * THREADS + tid) * 4,
                                    result_type=fx.Vector.make_type(4, fx.Int32),
                                ),
                            )
                            for sp in range(2)
                        ]
                        pre.append(
                            (
                                "bf16",
                                halves,
                                (kk < NKC_U).select(fx.Float32(1.0), fx.Float32(0.0)),
                                bcol(MIX_TACT, S_TACT, kc * 32),
                                None,
                            )
                        )
                    else:
                        pre.append(
                            unit_bf16(
                                r_wu,
                                b * (HIDDEN // 16) + u,
                                kc,
                                NKC_U,
                                bcol(MIX_TACT, S_TACT, kc * 32),
                                coef=(kk < NKC_U).select(
                                    fx.Float32(1.0), fx.Float32(0.0)
                                ),
                            )
                        )
                if is_up:
                    NPP = NT * (HC_LOWRANK // 2)
                    NI = (NPP + THREADS - 1) // THREADS
                    qs = [fx.min(tid + i * THREADS, NPP - 1) for i in range(NI)]
                    # + the residual words of this thread's output elements o = tid + p THREADS < 64 T:
                    #   token o // 64, k = bb * HIDDEN + 16 u + r
                    NOP = (64 * NT + THREADS - 1) // THREADS
                    hspec = []
                    if const_expr(up_src[0] == "mb"):
                        for p_ in range_constexpr(NOP):
                            o_ = fx.min(tid + p_ * THREADS, 64 * NT - 1)
                            ko = ((o_ % 64) // 16) * HIDDEN + u * 16 + o_ % 16
                            hspec.append(
                                (up_src[1], (o_ // 64) * (HC_DIM // 2) + ko // 2, 1)
                            )
                    up_values = poll(
                        [(reduced_mix_b1(layer, hc), q, 1) for q in qs] + hspec
                    )
                    if const_expr(up_src[0] == "mb"):
                        for p_ in range_constexpr(NOP):
                            lds_st(
                                xi,
                                MIX_OUTS + 64 * NT + tid + p_ * THREADS,
                                up_values[NI + p_][0],
                            )
                    for i in range_constexpr(NI):
                        if tid + i * THREADS < NPP:
                            q = qs[i]
                            lds_st(
                                xi,
                                MIX_TACT
                                + (q // (HC_LOWRANK // 2)) * S_TACT
                                + q % (HC_LOWRANK // 2),
                                up_values[i][0],
                            )
                gpu.barrier()
                if is_up:
                    gemm_tile(pre)
                    gpu.barrier()
                    for p_ in range_constexpr((64 * NT + THREADS - 1) // THREADS):
                        o_ = tid + p_ * THREADS
                        if o_ < 64 * NT:
                            t = o_ // 64
                            bb = (o_ % 64) // 16
                            r = o_ % 16
                            uval = red_rows(bb * 2, 2, r, t)
                            k = bb * HIDDEN + u * 16 + r
                            if const_expr(up_src[0] == "mb"):
                                w = lds_ld(xi, MIX_OUTS + 64 * NT + o_)
                            else:
                                w = h_words(src, t, [k // 2])[0]
                            lo, hi = bf2_f32(w)
                            hv = (k % 2 == 0).select(lo, hi)
                            if const_expr(shared_hn):
                                hn = hv
                            else:
                                wn = fx.Float32(
                                    fx.BFloat16(
                                        bo.buffer_load(
                                            r_wn, k, vec_width=1, dtype=T.bf16
                                        )
                                    )
                                )
                                hn = hn_value(t, k, hv, wn)
                            lds_st(xs, MIX_OUTS + o_, sigmoid(uval) * hn)
                    gpu.barrier()
                    if tid < 8 * NT:
                        t = tid // 8
                        p = tid % 8
                        xv = []
                        for e in range_constexpr(2):
                            r = p * 2 + e
                            o_ = MIX_OUTS + t * 64 + r
                            s_ = (
                                lds_ld(xs, o_)
                                + lds_ld(xs, o_ + 16)
                                + lds_ld(xs, o_ + 32)
                                + lds_ld(xs, o_ + 48)
                            )
                            xv.append(s_ * (1.0 / HC))
                        put_bf(mixx, t * (HIDDEN // 2) + u * 8 + p, xv[0], xv[1])
                        if const_expr(x_out is not None):
                            bo.buffer_store(
                                bf16_pair(xv[0], xv[1]).bitcast(fx.Int32),
                                _rsrc(x_out),
                                t * (HIDDEN // 2) + u * 8 + p,
                            )
                    gpu.barrier()

            def mix_b1(layer, hc, src, p_norm, p_down, p_up, x_out=None):
                if const_expr(src[0] != "embed"):
                    if bid >= G - HC_DIM // 256:
                        publish_hn_b1(layer, hc, src, p_norm)
                    stage_mix_b1(layer, hc, src, p_norm, p_down, p_up, x_out)
                else:
                    if (bid >= LY.MIX_DOWN_TASKS) & (
                        bid < LY.MIX_DOWN_TASKS + HC_LOWRANK // 16
                    ):
                        sum_mix_tile_b1(layer, hc, bid - LY.MIX_DOWN_TASKS)
                    if const_expr(x_out is None):
                        if bid == LY.MIX_DOWN_TASKS + HC_LOWRANK // 16:
                            sum_gate_b1(layer, hc)
                    if bid < max(LY.MIX_DOWN_TASKS, LY.MIX_UP_TASKS):
                        stage_mix_b1(layer, hc, src, p_norm, p_down, p_up, x_out)

            def combine_rows_b1(
                layer,
                hc,
                src,
                rg,
                block_val,
                dst,
                dst_ssq,
                out_global=False,
                groups=None,
            ):
                """dst[t, b*HIDDEN + 16 rg + r] = H + block_out[t, 16 rg + r] * gate[t, b], the combine gate
                2 sigmoid(Hn[t] . Winj_b / HC) from the mix's per-slice partials (tid < 32 T); plus the per-(t, b)
                sum-of-squares partial rg of the new stream. block_val(p, t) -> (v0, v1)."""
                NQ = 32 * NT
                for i in range_constexpr((NQ + THREADS - 1) // THREADS):
                    q = tid + i * THREADS
                    if q < NQ:
                        t = q // 32
                        b = (q % 32) // 8
                        p = q % 8
                        row = b * HIDDEN + rg * 16 + p * 2
                        if const_expr(groups is not None):
                            dpart = mb(layer, "dpart")
                            tiles = [
                                (
                                    dpart,
                                    (i * NT + t) * HIDDEN + rg * 16 + 2 * p,
                                    2,
                                    i < groups,
                                )
                                for i in range(LY.max_groups(NT, SG))
                            ]
                            vs = poll(tiles + [(mix_gate_b1(layer, hc), t * HC + b, 1)])
                            hw = lds_ld(xi, LOCAL_RESID + q)
                            v0 = fx.Float32(0.0)
                            v1 = fx.Float32(0.0)
                            for i in range_constexpr(LY.max_groups(NT, SG)):
                                v0 = v0 + vs[i][0].bitcast(fx.Float32)
                                v1 = v1 + vs[i][1].bitcast(fx.Float32)
                            gt = vs[-1][0].bitcast(fx.Float32)
                        else:
                            gspec = (mix_gate_b1(layer, hc), t * HC + b, 1)
                            if const_expr(layer > 0):
                                hw = lds_ld(xi, LOCAL_RESID + q)
                                gt = poll([gspec])[0][0].bitcast(fx.Float32)
                            elif const_expr(src[0] == "mb"):
                                got = poll(
                                    [(src[1], t * (HC_DIM // 2) + row // 2, 1), gspec]
                                )
                                hw = got[0][0]
                                gt = got[1][0].bitcast(fx.Float32)
                            else:
                                hw = h_words(src, t, [row // 2])[0]
                                gt = poll([gspec])[0][0].bitcast(fx.Float32)
                        h0, h1 = bf2_f32(hw)
                        if const_expr(groups is None):
                            v0, v1 = block_val(p, t)
                        o0 = bf_round(h0 + v0 * gt)
                        o1 = bf_round(h1 + v1 * gt)
                        lds_st(xi, LOCAL_RESID + q, bf16_pair(o0, o1).bitcast(fx.Int32))
                        put_bf(dst, t * (HC_DIM // 2) + row // 2, o0, o1)
                        if const_expr(out_global):
                            bo.buffer_store(
                                bf16_pair(o0, o1).bitcast(fx.Int32),
                                _rsrc(h_out),
                                t * (HC_DIM // 2) + row // 2,
                            )
                        ss = o0 * o0 + o1 * o1
                        for off in (4, 2, 1):
                            ss = _xred(ss, off, lambda a, c: a + c)
                        if p == 0:
                            put(dst_ssq, (t * 4 + b) * LY.NPART + rg, ss)
                            if const_expr(out_global):
                                bo.buffer_store(
                                    ss.bitcast(fx.Int32),
                                    _rsrc(ptr(GI, LY.G_HOUT_SSQ)),
                                    (t * 4 + b) * LY.NPART + rg,
                                )

            def stage_f8_mb_b1(
                base_addr,
                n_elems,
                act_off,
                stride,
                row_elems=None,
                elem0=0,
                amax_known=False,
                xform=None,
                batch=POLL_MAX,
            ):
                """LDS FP8 [S][n_elems] (row stride words, 4 values per word) := per-token dynamic FP8 quantization of
                elements [elem0, elem0 + n_elems) of the packed bf16 mailbox [S][row_elems] (optionally transformed by
                xform(row, element, f32) first). amax_known: ASC / AINV already hold the rows' scales; else the row amax
                is reduced here (a wave's 64 quads lie in one row) and ASC[t] = amax / 448, AINV[t] = 448 / amax."""
                row_elems = n_elems if row_elems is None else row_elems
                nq = n_elems // 4
                assert nq % 64 == 0
                tot = NT * nq
                NI = (tot + THREADS - 1) // THREADS
                if const_expr(
                    WAVES % NT == 0
                    and xform is None
                    and nq % (THREADS // NT) == 0
                    and NI <= batch
                ):
                    # Each wave stays on one row. Compute its maximum once over
                    # all chunks, then share the scale across the row's waves.
                    threads_per_row = THREADS // NT
                    waves_per_row = WAVES // NT
                    t = tid // threads_per_row
                    q0 = tid % threads_per_row
                    got = poll(
                        [
                            (
                                base_addr,
                                t * (row_elems // 2)
                                + elem0 // 2
                                + (q0 + i * threads_per_row) * 2,
                                2,
                            )
                            for i in range(NI)
                        ],
                        batch,
                    )
                    values = [
                        fx.Vector.from_elements(pair, fx.Int32)
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                        for pair in got
                    ]
                    if const_expr(not amax_known):
                        peak = fx.Float32(1e-12)
                        for v in values:
                            for j in range_constexpr(4):
                                peak = fx.max(peak, fx.max(v[j], -v[j]))
                        peak = fx.coop.warp_reduce(peak, fx.ReductionOp.MAX, width=64)
                        if lane == 0:
                            lds_st(red, wave, peak)
                        gpu.barrier()
                        peak = lds_ld(red, t * waves_per_row)
                        for w in range_constexpr(1, waves_per_row):
                            peak = fx.max(peak, lds_ld(red, t * waves_per_row + w))
                        scale = peak * (1.0 / 448.0)
                        inv = fx.Float32(1.0) / scale
                        if q0 == 0:
                            lds_st(xs, ASC + t, scale)
                            lds_st(xs, AINV + t, inv)
                    else:
                        inv = lds_ld(xs, AINV + t)
                    for i in range_constexpr(NI):
                        v = values[i]
                        lo = fx.Int32(
                            rocdl.cvt_pk_fp8_f32(
                                T.i32, v[0] * inv, v[1] * inv, fx.Int32(0), False
                            )
                        )
                        word = fx.Int32(
                            rocdl.cvt_pk_fp8_f32(
                                T.i32, v[2] * inv, v[3] * inv, lo, True
                            )
                        )
                        lds_st(
                            xi, act_off + t * stride + q0 + i * threads_per_row, word
                        )
                    gpu.barrier()
                    return
                qs = [tid + i * THREADS for i in range(NI)]
                words = [None] * NI

                def poll_batch(i0):
                    got = poll(
                        [
                            (
                                base_addr,
                                (fx.min(q, tot - 1) // nq) * (row_elems // 2)
                                + elem0 // 2
                                + (fx.min(q, tot - 1) % nq) * 2,
                                2,
                            )
                            for q in qs[i0 : i0 + batch]
                        ],
                        batch,
                    )
                    for k_ in range_constexpr(len(got)):
                        words[i0 + k_] = got[k_]

                def quant_store(i):
                    q = fx.min(qs[i], tot - 1)
                    v = vals_of(i)
                    inv = lds_ld(xs, AINV + q // nq)
                    w01 = fx.Int32(
                        rocdl.cvt_pk_fp8_f32(
                            T.i32, v[0] * inv, v[1] * inv, fx.Int32(0), False
                        )
                    )
                    w = fx.Int32(
                        rocdl.cvt_pk_fp8_f32(T.i32, v[2] * inv, v[3] * inv, w01, True)
                    )
                    if qs[i] < tot:
                        lds_st(xi, act_off + (q // nq) * stride + q % nq, w)

                def vals_of(i):
                    q = fx.min(qs[i], tot - 1)
                    lo0, hi0 = bf2_f32(words[i][0])
                    lo1, hi1 = bf2_f32(words[i][1])
                    v = [lo0, hi0, lo1, hi1]
                    if const_expr(xform is not None):
                        v = [
                            xform(q // nq, elem0 + (q % nq) * 4 + e, v[e])
                            for e in range(4)
                        ]
                    return v

                # quantize each poll round as it lands (no values held across rounds)
                if const_expr(amax_known):
                    for i0 in range_constexpr(0, NI, batch):
                        poll_batch(i0)
                        for i in range_constexpr(i0, min(i0 + batch, NI)):
                            quant_store(i)
                    gpu.barrier()
                    return
                # more than one poll round: reduce the amax round by round, re-poll to quantize
                TWO_PASS = NI > batch
                for i0 in range_constexpr(0, NI, batch):
                    poll_batch(i0)
                    if const_expr(TWO_PASS):
                        for i in range_constexpr(i0, min(i0 + batch, NI)):
                            v = vals_of(i)
                            m = fx.max(
                                fx.max(fx.max(v[0], -v[0]), fx.max(v[1], -v[1])),
                                fx.max(fx.max(v[2], -v[2]), fx.max(v[3], -v[3])),
                            )
                            for off in (32, 16, 8, 4, 2, 1):
                                m = _xred(m, off, fx.max)
                            if lane == 0:
                                lds_st(red, i * WAVES + wave, m)
                if const_expr(not TWO_PASS):
                    for i in range_constexpr(NI):
                        v = vals_of(i)
                        m = fx.max(
                            fx.max(fx.max(v[0], -v[0]), fx.max(v[1], -v[1])),
                            fx.max(fx.max(v[2], -v[2]), fx.max(v[3], -v[3])),
                        )
                        for off in (32, 16, 8, 4, 2, 1):
                            m = _xred(m, off, fx.max)
                        if lane == 0:
                            lds_st(red, i * WAVES + wave, m)
                gpu.barrier()
                if tid < NT:
                    NPR = nq // 64  # wave partials per row
                    am = lds_ld(red, tid * NPR)
                    for k_ in range_constexpr(1, NPR):
                        am = fx.max(am, lds_ld(red, tid * NPR + k_))
                    am = fx.max(am, fx.Float32(1e-12))
                    lds_st(xs, ASC + tid, am * (1.0 / 448.0))
                    lds_st(xs, AINV + tid, fx.Float32(1.0) / (am * (1.0 / 448.0)))
                gpu.barrier()
                if const_expr(TWO_PASS):
                    for i0 in range_constexpr(0, NI, batch):
                        poll_batch(i0)  # the data has landed: one L2 round per batch
                        for i in range_constexpr(i0, min(i0 + batch, NI)):
                            quant_store(i)
                else:
                    for i in range_constexpr(NI):
                        quant_store(i)
                gpu.barrier()

            def quantized_output_b1(layer):
                # One four-byte word per four FP8 elements followed by one
                # eight-byte (scale, tag) pair per token.
                return mb(n_layers, "ple_kv") + fx.Int64(layer * NT * (GDN_VAL_DIM + 8))

            def quantize_output_b1(layer):
                nq = GDN_VAL_DIM // 4
                src_q = mb(layer, "og")
                t = G - 1 - bid
                if t < NT:
                    qs = [fx.min(tid + i, nq - 1) for i in range(0, nq, THREADS)]
                    vals = poll([(src_q, (t * nq + q) * 2, 2) for q in qs])
                    vs = [
                        fx.Vector.from_elements(x, fx.Int32)
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                        for x in vals
                    ]
                    peak = fx.Float32(1e-12)
                    for x in vs:
                        for e in range_constexpr(4):
                            peak = fx.max(peak, fx.max(x[e], -x[e]))
                    peak = fx.coop.warp_reduce(peak, fx.ReductionOp.MAX, width=64)
                    if lane == 0:
                        lds_st(red, wave, peak)
                    gpu.barrier()
                    peak = lds_ld(red, 0)
                    for w in range_constexpr(1, WAVES):
                        peak = fx.max(peak, lds_ld(red, w))
                    scale = peak * (1.0 / 448.0)
                    inv = fx.Float32(1.0) / scale
                    dst = quantized_output_b1(layer)
                    for i in range_constexpr(len(vs)):
                        x = vs[i]
                        lo = fx.Int32(
                            rocdl.cvt_pk_fp8_f32(
                                T.i32, x[0] * inv, x[1] * inv, fx.Int32(0), False
                            )
                        )
                        bits = fx.Int32(
                            rocdl.cvt_pk_fp8_f32(
                                T.i32, x[2] * inv, x[3] * inv, lo, True
                            )
                        )
                        if tid + i * THREADS < nq:
                            bo.buffer_store(
                                bits,
                                _rsrc(dst),
                                t * nq + tid + i * THREADS,
                                cache_modifier=CM_DEV,
                            )
                    # Publish the scale after every wave has finished its FP8 stores.
                    rocdl.s_waitcnt(vmcnt=0)
                    gpu.barrier()
                    if tid == 0:
                        put(dst, NT * nq // 2 + t, scale)

            def stage_quantized_output_b1(layer):
                nq = GDN_VAL_DIM // 4
                dst = quantized_output_b1(layer)
                # A pair of waves stages one token, independently of the
                # other three rows' scale publications.
                row = tid // (THREADS // NT)
                col = tid % (THREADS // NT)
                scale = poll([(dst, NT * nq // 2 + row, 1)])[0][0]
                if col == 0:
                    lds_st(xi, ASC + row, scale)
                for i in range_constexpr(nq // (4 * (THREADS // NT))):
                    word = (col + i * (THREADS // NT)) * 4
                    lane0_word = word - lane * 4
                    rocdl.raw_ptr_buffer_load_lds(
                        _rsrc(dst),
                        (xi + ACT + row * S_OG + lane0_word).llvm_ptr,
                        16,
                        (row * nq + word) * 4,
                        fx.Int32(0),
                        0,
                        CM_DEV,
                    )
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()

            def stage_act8_b1(addr):
                """The [S][2560] activation of an FP8 GEMM: bf16 + scales (QB) or quantized FP8 rows."""
                # A wave owns a whole row, so its maximum and inverse scale stay in registers.
                quads_per_lane = HIDDEN // (4 * 64)
                if wave < NT:
                    first = wave * (HIDDEN // 2) + 2 * lane
                    values = poll(
                        [(addr, first + 128 * i, 2) for i in range(quads_per_lane)]
                    )
                    vectors = [
                        fx.Vector.from_elements(words, fx.Int32)
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                        for words in values
                    ]
                    peak = fx.Float32(1e-12)
                    for vec in vectors:
                        for e in range_constexpr(4):
                            peak = fx.max(peak, fx.max(vec[e], -vec[e]))
                    peak = fx.coop.warp_reduce(peak, fx.ReductionOp.MAX, width=64)
                    scale = peak * (1.0 / 448.0)
                    inv = fx.Float32(1.0) / scale
                    if lane == 0:
                        lds_st(xs, ASC + wave, scale)
                        lds_st(xs, AINV + wave, inv)
                    for i in range_constexpr(quads_per_lane):
                        vec = vectors[i]
                        lo = fx.Int32(
                            rocdl.cvt_pk_fp8_f32(
                                T.i32, vec[0] * inv, vec[1] * inv, fx.Int32(0), False
                            )
                        )
                        bits = fx.Int32(
                            rocdl.cvt_pk_fp8_f32(
                                T.i32, vec[2] * inv, vec[3] * inv, lo, True
                            )
                        )
                        lds_st(xi, ACT + wave * S_A8 + lane + 64 * i, bits)
                gpu.barrier()
                return
                stage_f8_mb_b1(addr, HIDDEN, ACT, S_A8, batch=A8_BATCH)

            def act_gemm8_b1(
                stage_phase, r_w, r_s, NTI, rg_of, emit, split=None, prefetched=False
            ):
                """Row tiles rg_of(i) (i < NTI) of a k128-packed FP8 [*, 2560] weight (F32 row scales r_s) times the S
                FP8 activation rows staged by stage_phase() into ACT [S][S_A8]; tiles one after the other, next weights in
                flight during the MMAs. emit(i, rg, val(r, t)) with val = dequantized output of row r, batch row t."""
                NKC = HIDDEN // 128  # 20 chunks of 128 K
                UPW = (NKC + WAVES - 1) // WAVES

                def rs_of(rg):
                    """(weight, scale) descriptors of tile rg; split = (RG0, w, s, w2, s2): tiles >= RG0 come from the
                    second param (base moved back RG0 tiles so tile rg keeps its offset)."""
                    if const_expr(split is None):
                        return r_w, r_s
                    RG0, pw, ps, pw2, ps2 = split
                    lo = rg < RG0
                    return (
                        _rsrc(lo.select(pw, pw2 - fx.Int64(RG0 * NKC * 2048))),
                        _rsrc(lo.select(ps, ps2 - fx.Int64(RG0 * 16 * 4))),
                    )

                if const_expr(NTI == 4):
                    # Four waves cover two output tiles. Reuse each activation fragment
                    # for both tiles and retain the eight split-K partials for each.
                    tiles_per_wave = 2
                    waves_per_team = 2 * tiles_per_wave
                    team = wave // waves_per_team
                    wave_in_team = wave % waves_per_team

                    def rowgroup(i):
                        return rg_of(team * tiles_per_wave + i)

                    def split_k(j):
                        return wave_in_team + j * waves_per_team

                    def chunks(j):
                        return 3 if j == 0 else 2

                    def read_weights(i, j, z):
                        pw = split_k(j)
                        kc = pw + WAVES * z
                        rg = rowgroup(i)
                        if const_expr(prefetched and i == 0 and j == 0 and z < 2):
                            if const_expr(i == 0 and j == 0 and z == 0):
                                rocdl.s_waitcnt(vmcnt=0)
                            return [
                                fx.Vector(
                                    fx.ptr_load(
                                        xi
                                        + IP_PREFETCH
                                        + ((2 * z + h) * THREADS + tid) * 4,
                                        result_type=fx.Vector.make_type(4, fx.Int32),
                                    )
                                )
                                for h in range(2)
                            ]
                        rw, _ = rs_of(rg)
                        return unit_f8(rw, rg, kc, NKC, bcol8(ACT, S_A8, kc * 32))[1]

                    rg_scale = rg_of(fx.min(tid // (8 * NT), NTI - 1))
                    _, desc = rs_of(rg_scale)
                    scale = fx.Vector(
                        bo.buffer_load(
                            desc,
                            rg_scale * 16 + 2 * (tid % 8),
                            vec_width=2,
                            dtype=T.f32,
                        )
                    )
                    weights = [
                        [
                            [read_weights(i, j, z) for z in range(chunks(j))]
                            for j in range(WAVES // waves_per_team)
                        ]
                        for i in range(tiles_per_wave)
                    ]
                    stage_phase()
                    one = fx.Int32(127)

                    def activation_fragment(kc):
                        at = ACT + tcol(0) * S_A8 + kc * 32 + (lane // 16) * 8
                        halves = [
                            fx.ptr_load(
                                xi + at + 4 * h,
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                            for h in range(2)
                        ]
                        return fx.Vector.from_elements(
                            [x[e] for x in halves for e in range(4)], fx.Int32
                        )

                    for j in range_constexpr(WAVES // waves_per_team):
                        pw = split_k(j)
                        accs = [zero_acc() for i in range(tiles_per_wave)]
                        for z in range_constexpr(chunks(j)):
                            kc = pw + WAVES * z
                            bx = activation_fragment(kc)
                            for i in range_constexpr(tiles_per_wave):
                                wv = weights[i][j][z]
                                ax = fx.Vector.from_elements(
                                    [x[e] for x in wv for e in range(4)], fx.Int32
                                )
                                vals = fx.Vector(
                                    rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                                        T.vec(4, T.f32),
                                        [
                                            ax,
                                            bx,
                                            fx.Vector.filled(4, 0.0, fx.Float32),
                                            0,
                                            0,
                                            0,
                                            one,
                                            0,
                                            one,
                                        ],
                                    )
                                )
                                for e in range_constexpr(4):
                                    accs[i][e] = accs[i][e] + vals[e]
                        for i in range_constexpr(tiles_per_wave):
                            store_four_rows_b1(
                                accs[i], (team * tiles_per_wave + i) * WAVES + pw
                            )
                    gpu.barrier()
                    if tid < 4 * 8 * NT:
                        i = tid // (8 * NT)
                        rg_out = rg_of(i)

                        def val(r, t, e):
                            return (
                                red_rows(0, WAVES, r, t, i)
                                * scale[e]
                                * lds_ld(xs, ASC + t)
                            )

                        emit(i, rg_out, val, tid % (8 * NT))
                    gpu.barrier()
                    return

                def units_for(i):
                    rg = rg_of(i)
                    rw_, _ = rs_of(rg)
                    out = []
                    for j in range_constexpr(UPW):
                        kc = wave + WAVES * j
                        kcc = fx.min(kc, NKC - 1)
                        out.append(
                            unit_f8(
                                rw_,
                                rg,
                                kcc,
                                NKC,
                                bcol8(ACT, S_A8, kcc * 32),
                                coef=None
                                if NKC % WAVES == 0 or j + 1 < UPW
                                else (kc < NKC).select(
                                    fx.Float32(1.0), fx.Float32(0.0)
                                ),
                                q=QB,
                            )
                        )
                    return out

                PD = min(G8_PD, NTI)  # weight tiles in flight
                row_scales = []
                for it in range_constexpr(NTI):
                    rg_s = rg_of(it)
                    _, desc = rs_of(rg_s)
                    row_scales.append(
                        fx.Vector(
                            bo.buffer_load(
                                desc,
                                rg_s * 16 + 2 * (tid % 8),
                                vec_width=2,
                                dtype=T.f32,
                            )
                        )
                    )
                q_ = [units_for(i) for i in range(PD)]
                stage_phase()
                for i in range_constexpr(NTI):
                    if const_expr(i + PD < NTI):
                        q_.append(units_for(i + PD))
                    cur = q_.pop(0)
                    gemm_tile(cur)
                    gpu.barrier()
                    rg = rg_of(i)

                    def val(r, t, e, i=i):
                        return (
                            red_rows(0, WAVES, r, t)
                            * row_scales[i][e]
                            * lds_ld(xs, ASC + t)
                        )

                    emit(i, rg, val)
                    gpu.barrier()

            def emit8_bf_rows_b1(mbx, row_words, valid=None):
                """emit(i, rg, val): rows [16 rg, 16 rg + 16) of every batch row -> bf16 pairs of mailbox [S][row_words]."""

                def emit(i, rg, val, thread=None):
                    for p0 in range_constexpr(0, 8 * NT, THREADS):
                        q = (tid if thread is None else thread) + p0
                        ok = q < 8 * NT
                        if const_expr(valid is not None):
                            ok = ok & valid(i)
                        if ok:
                            t = q // 8
                            p = q % 8
                            put_bf(
                                mbx,
                                t * row_words + rg * 8 + p,
                                val(p * 2, t, 0),
                                val(p * 2 + 1, t, 1),
                            )

                return emit

            def core_task_b1(group):
                # Spread neighboring workgroups over recurrent heads while keeping V and Z local.
                return (group % 8) * (C_TASKS // 8) + group // 8

            def fetch_gdn_projection_b1(layer):
                # Use the waves' first output tile and split-K group. Their first
                # two weight chunks can travel to LDS while the mixer finishes.
                owner = (bid + 32) % G
                task = core_task_b1(owner)
                tile = (wave // 4) * 2
                vz = 2 * (GDN_KEY_DIM // 16 + task) + (tile // 2) * (GDN_VAL_DIM // 16)
                rg = (owner < C_TASKS).select(vz, (owner - C_TASKS) * 4 + tile)
                desc = _rsrc(ptr(layer, LY.P_IP))
                for z in range_constexpr(2):
                    kc = wave % 4 + z * WAVES
                    for half in range_constexpr(2):
                        row = (rg * (HIDDEN // 128) + kc) * 512
                        word = row + ((lane // 16) * 2 + half) * 64 + (lane % 16) * 4
                        dest = IP_PREFETCH + ((2 * z + half) * THREADS + wave * 64) * 4
                        rocdl.raw_ptr_buffer_load_lds(
                            desc,
                            (xi + dest).llvm_ptr,
                            16,
                            word * 4,
                            fx.Int32(0),
                            0,
                            CM_NT,
                        )

            def stage_in_proj_b1(layer):
                # Core workgroups project their own 32 V and 32 Z channels.
                # The other 64 workgroups publish the Q and K channels shared across heads.
                def rg_of(i):
                    moved = bid - C_TASKS
                    qk = moved * 4 + i
                    vz = (
                        GDN_KEY_DIM * 2 // 16
                        + 2 * core_task_b1(bid)
                        + i % 2
                        + (i // 2) * (GDN_VAL_DIM // 16)
                    )
                    return (bid < C_TASKS).select(vz, qk)

                publish = emit8_bf_rows_b1(mb(layer, "ip"), LY.IP_ROWS // 2)

                def emit(i, rg, val, thread):
                    if bid < C_TASKS:
                        t = thread // 8
                        p = thread % 8
                        result = bf16_pair(val(p * 2, t, 0), val(p * 2 + 1, t, 1))
                        lds_st(xs, IP_LOCAL + t * 32 + i * 8 + p, result)
                    else:
                        publish(i, rg, val, thread)

                act_gemm8_b1(
                    lambda: stage_act8_b1(mb(layer, "a.mixx")),
                    _rsrc(ptr(layer, LY.P_IP)),
                    _rsrc(ptr(layer, LY.P_IP_S)),
                    LY.IP_RG_MAIN // G,
                    rg_of,
                    emit,
                    prefetched=True,
                )

            def project_ba_b1(layer, h):
                # In-proj leaves the per-row quantized activations resident on each CTA.
                # The 48 spare CTAs compute one b/a pair per head, shared by its V splits.
                if wave < NT:
                    t = wave
                    ba = _rsrc(ptr(layer, LY.P_BA))
                    sc = _rsrc(ptr(layer, LY.P_BA_S))
                    sb = fx.Float32(bo.buffer_load(sc, h, vec_width=1, dtype=T.f32))
                    sa = fx.Float32(
                        bo.buffer_load(sc, GDN_HV + h, vec_width=1, dtype=T.f32)
                    )

                    def unpack(w):
                        out = []
                        for half in range_constexpr(2):
                            p = fx.Vector(
                                rocdl.cvt_pk_f32_fp8(
                                    res=fx.Vector.make_type(2, fx.Float32),
                                    src=w,
                                    word_sel=bool(half),
                                )
                            )
                            out += [p[0], p[1]]
                        return out

                    pb = fx.Float32(0.0)
                    pa = fx.Float32(0.0)
                    for i in range_constexpr(HIDDEN // (4 * 64)):
                        q = lane + 64 * i
                        x = unpack(lds_ld(xi, ACT + t * S_A8 + q))
                        for ab in range_constexpr(2):
                            hr = h + GDN_HV * ab
                            wa = (
                                ((hr // 16) * (HIDDEN // 32) + q // 8) * 128
                                + ((q % 8) // 4) * 64
                                + (hr % 16) * 4
                                + q % 4
                            )
                            w = unpack(
                                fx.Int32(
                                    bo.buffer_load(ba, wa, vec_width=1, dtype=T.i32)
                                )
                            )
                            v = x[0] * w[0] + x[1] * w[1] + x[2] * w[2] + x[3] * w[3]
                            if const_expr(ab == 0):
                                pb = pb + v
                            else:
                                pa = pa + v
                    pb, pa = wave_sum(pb), wave_sum(pa)
                    if lane == 0:
                        scale = lds_ld(xs, ASC + t)
                        dtb = fx.Float32(
                            bo.buffer_load(
                                _rsrc(ptr(layer, LY.P_DT_BIAS)),
                                h,
                                vec_width=1,
                                dtype=T.f32,
                            )
                        )
                        neg = fx.Float32(
                            bo.buffer_load(
                                _rsrc(ptr(layer, LY.P_NEG_A)),
                                h,
                                vec_width=1,
                                dtype=T.f32,
                            )
                        )
                        xa = bf_round(pa * scale * sa) + dtb
                        sp = (xa > 20.0).select(
                            xa, _log2(fx.Float32(1.0) + _exp(xa)) * 0.6931471805599453
                        )
                        beta = sigmoid(bf_round(pb * scale * sb))
                        decay = _exp(neg * sp)
                        off = NT * C_TASKS + (t * GDN_HV + h) * 2
                        bo.buffer_store(
                            fx.Vector.from_elements(
                                [
                                    beta.bitcast(fx.Int32),
                                    tag,
                                    decay.bitcast(fx.Int32),
                                    tag,
                                ],
                                fx.Int32,
                            ),
                            _rsrc(mb(layer, "ssq")),
                            off * 2,
                            cache_modifier=CM_DEV,
                        )

            def stage_core_b1(layer):
                """Task (value head h, V-row split s), all R requests: conv1d over each request's L tokens (+ per-step
                conv windows), b/a projections, l2norm, gated delta rule token by token on the register-resident state
                of the request (state after every token -> intermediate_ssm[request row][step]); og[t] = o * w *
                sigmoid(z) and per-split sum of squares."""
                ip = mb(layer, "ip")
                bc = core_task_b1(bid)
                h = bc // CSPLIT
                s = bc % CSPLIT
                kh = h // (GDN_HV // (GDN_KEY_DIM // GDN_DK))
                RPT, KPT, ROWS = C_RPT, C_KPT, C_ROWS
                j = tid // RPT
                c = tid % RPT
                srow = (h * GDN_DK + s * ROWS + j) * GDN_DK + c * KPT
                msl = [_uniform(lds_ld(xi, RQ_MS + r_)) for r_ in range(R)]
                sts = []
                # bytes per mamba slot
                SSB = LY.SSM_SLOT_BYTES // 2
                for r_ in range_constexpr(R):
                    r_ssm = _rsrc(
                        ptr(layer, LY.P_SSM_STATE) + fx.Int64(msl[r_]) * SSB,
                        SSB,
                    )
                    sts.append(
                        [
                            fx.Vector(
                                bo.buffer_load(
                                    r_ssm,
                                    (srow + 4 * q) // 2,
                                    vec_width=2,
                                    dtype=T.i32,
                                )
                            )
                            .bitcast(fx.BFloat16)
                            .to(fx.Float32)
                            for q in range(KPT // 4)
                        ]
                    )
                r_cw = _rsrc(ptr(layer, LY.P_CONV_W))
                NCH = (
                    256 + ROWS
                )  # conv channels of this task: q, k of head kh + its v rows
                tc = fx.min(tid, NCH - 1)
                ch = (tc < 128).select(
                    kh * GDN_DK + tc,
                    (tc < 256).select(
                        GDN_KEY_DIM + kh * GDN_DK + (tc - 128),
                        2 * GDN_KEY_DIM + h * GDN_DK + s * ROWS + (tc - 256),
                    ),
                )
                cw = (
                    fx.Vector(bo.buffer_load(r_cw, ch * 2, vec_width=2, dtype=T.i32))
                    .bitcast(fx.BFloat16)
                    .to(fx.Float32)
                )
                cst = []  # per request: committed conv window (3) of channel ch
                for r_ in range_constexpr(R):
                    r_cs = _rsrc(
                        ptr(layer, LY.P_CONV_STATE)
                        + fx.Int64(msl[r_]) * LY.CONV_SLOT_BYTES
                    )
                    cst.append(
                        [
                            fx.Float32(
                                fx.BFloat16(
                                    bo.buffer_load(
                                        r_cs, ch * 3 + k_, vec_width=1, dtype=T.bf16
                                    )
                                )
                            )
                            for k_ in range(3)
                        ]
                    )
                # q/k channels are shared by the 12 tasks of a k head: (h % 3 == 0, s == 0) writes their windows
                own = (tid >= 256) | ((h % 3 == 0) & (s == 0))
                r_ic = _rsrc(ptr(layer, LY.P_ICONV))
                r_is = _rsrc(
                    ptr(layer, LY.P_ISSM),
                    R * issm_row * 2,
                )
                if tid < NCH:
                    words = fx.Vector.filled(NT, 0, fx.Int32)
                    if tid < 256:
                        got_ip = poll(
                            [
                                (ip, t * (LY.IP_ROWS // 2) + ch // 2, 1)
                                for t in range(NT)
                            ]
                        )
                        words = fx.Vector.from_elements(
                            [entry[0] for entry in got_ip], fx.Int32
                        )
                    else:
                        words = fx.Vector.from_elements(
                            [
                                lds_ld(xi, IP_LOCAL + t * 32 + (tid - 256) // 2)
                                for t in range(NT)
                            ],
                            fx.Int32,
                        )
                    xw = [[words[t]] for t in range(NT)]
                    for r_ in range_constexpr(R):
                        win = list(cst[r_])
                        for j_ in range_constexpr(L):
                            xlo, xhi = bf2_f32(xw[r_ * L + j_][0])
                            win.append((ch % 2 == 0).select(xlo, xhi))
                        for j_ in range_constexpr(L):
                            t = r_ * L + j_
                            acc = (
                                cw[0] * win[j_]
                                + cw[1] * win[j_ + 1]
                                + cw[2] * win[j_ + 2]
                                + cw[3] * win[j_ + 3]
                            )
                            lds_st(
                                xs,
                                C_Q + t * 288 + tid,
                                bf_round(acc * sigmoid(acc)),
                            )
                        if own:
                            base_ic = (r_ * IC_ROW + ch * IC_DIM) // 2
                            for q in range_constexpr((L + 2) // 2):
                                packed_window = bf16_pair(
                                    win[2 * q + 1], win[2 * q + 2]
                                )
                                bo.buffer_store(
                                    packed_window.bitcast(fx.Int32), r_ic, base_ic + q
                                )
                if (tid >= NCH) & (tid < NCH + ROWS):
                    zr = (
                        GDN_KEY_DIM * 2
                        + GDN_VAL_DIM
                        + h * GDN_DK
                        + s * ROWS
                        + (tid - NCH)
                    )
                    zw = [
                        [lds_ld(xi, IP_LOCAL + t * 32 + 16 + (tid - NCH) // 2)]
                        for t in range(NT)
                    ]
                    for t in range_constexpr(NT):
                        zlo, zhi = bf2_f32(zw[t][0])
                        lds_st(
                            xs,
                            C_Z + t * 32 + (tid - NCH),
                            (zr % 2 == 0).select(zlo, zhi),
                        )
                gpu.barrier()
                # Four waves fetch the b/a terms while the other four normalize q and k
                # (wave t: q/k l2 norms and k.q of token t -> LDS scalars).
                if (wave >= NT) & (lane == 0):
                    t_ba = wave - NT
                    off = NT * C_TASKS + (t_ba * GDN_HV + h) * 2
                    ba = poll([(mb(layer, "ssq"), off, 2)])[0]
                    lds_st(xi, C_SC + t_ba * 4, ba[0])
                    lds_st(xi, C_SC + t_ba * 4 + 1, ba[1])
                for t0 in range_constexpr(0, NT, WAVES):
                    if wave + t0 < NT:
                        t = wave + t0
                        qv = [
                            lds_ld(xs, C_Q + t * 288 + lane + 64 * i) for i in range(2)
                        ]
                        kv = [
                            lds_ld(xs, C_Q + t * 288 + 128 + lane + 64 * i)
                            for i in range(2)
                        ]
                        sqq = qv[0] * qv[0] + qv[1] * qv[1]
                        sqk = kv[0] * kv[0] + kv[1] * kv[1]
                        dqk = qv[0] * kv[0] + qv[1] * kv[1]
                        sqq, sqk, dqk = (wave_sum(v_) for v_ in (sqq, sqk, dqk))
                        rq = _rsq(sqq + 1e-6) * (GDN_DK**-0.5)
                        rk = _rsq(sqk + 1e-6)
                        for i in range_constexpr(2):
                            lds_st(xs, C_Q + t * 288 + lane + 64 * i, qv[i] * rq)
                            lds_st(xs, C_Q + t * 288 + 128 + lane + 64 * i, kv[i] * rk)
                        if lane == 0:
                            lds_st(xs, C_SC + t * 4 + 2, dqk * rq * rk)
                gpu.barrier()
                NQ4 = KPT // 4

                def rowsum2(a_, b_):
                    for off in C_RED:
                        a_ = _xred(a_, off, lambda x_, y_: x_ + y_)
                        b_ = _xred(b_, off, lambda x_, y_: x_ + y_)
                    return a_, b_

                # gated delta rule, token by token: o_t = decay (S q) + vnew (k . q) needs only S of the previous
                # step, so the two row reductions of a token run side by side; the R requests' chains are
                # independent and run interleaved (step j of every request, then step j + 1)
                svs = [
                    [sts[r_][q][e] for q in range(NQ4) for e in range(4)]
                    for r_ in range(R)
                ]
                own_o = c == 0
                for j_ in range_constexpr(L):
                    for r_ in range_constexpr(R):
                        t = r_ * L + j_
                        sv = svs[r_]
                        qq = [
                            fx.Vector(
                                fx.ptr_load(
                                    xs + (C_Q + t * 288 + c * KPT + 4 * q),
                                    result_type=v4f,
                                )
                            )
                            for q in range(NQ4)
                        ]
                        kk = [
                            fx.Vector(
                                fx.ptr_load(
                                    xs + (C_Q + t * 288 + 128 + c * KPT + 4 * q),
                                    result_type=v4f,
                                )
                            )
                            for q in range(NQ4)
                        ]
                        vj = lds_ld(xs, C_Q + t * 288 + 256 + j)
                        beta = lds_ld(xs, C_SC + t * 4)
                        decay = lds_ld(xs, C_SC + t * 4 + 1)
                        kq = lds_ld(xs, C_SC + t * 4 + 2)
                        kf = [kk[q][e] for q in range(NQ4) for e in range(4)]
                        qf = [qq[q][e] for q in range(NQ4) for e in range(4)]
                        sk = sv[0] * kf[0]
                        sq_ = sv[0] * qf[0]
                        for e in range_constexpr(1, KPT):
                            sk = sk + sv[e] * kf[e]
                            sq_ = sq_ + sv[e] * qf[e]
                        sk, sq_ = rowsum2(sk, sq_)
                        vnew = (vj - decay * sk) * beta
                        o = decay * sq_ + vnew * kq
                        sv = [sv[e] * decay + kf[e] * vnew for e in range(KPT)]
                        svs[r_] = sv
                        offset = r_ * issm_row + j_ * LY.SSM_STEP_WORDS + srow
                        packed = []
                        for q in range_constexpr(NQ4):
                            st4 = fx.Vector.from_elements(
                                sv[4 * q : 4 * q + 4], fx.Float32
                            )
                            packed.append(
                                st4.to(fx.BFloat16).bitcast(fx.Int32),
                            )
                        for q in range_constexpr(0, NQ4, 2):
                            words = [
                                pair[e] for pair in packed[q : q + 2] for e in range(2)
                            ]
                            bo.buffer_store(
                                fx.Vector.from_elements(words, fx.Int32),
                                r_is,
                                offset // 2 + 2 * q,
                                cache_modifier=CM_NT,
                            )
                        if own_o:
                            lds_st(xs, C_O + t * 32 + j, o)
                gpu.barrier()
                # outputs: per-(row, task) sum of squares of o; then, with the head's 4 split partials, the gated
                # RMS-normalized og = bf16(o rstd w sigmoid(z)) (one rounding, as SGLang's fused gated norm) and its
                # per-(row, task) max |og| (the out_proj FP8 activation scale)
                for t0 in range_constexpr(0, NT, WAVES):
                    if wave + t0 < NT:
                        t = wave + t0
                        ov = (lane < ROWS).select(
                            lds_ld(xs, C_O + t * 32 + fx.min(lane, ROWS - 1)),
                            fx.Float32(0.0),
                        )
                        ss = wave_sum(ov * ov)
                        if lane == 0:
                            put(mb(layer, "ssq"), t * C_TASKS + bc, ss)
                nwl = fx.Float32(
                    bo.buffer_load(
                        _rsrc(ptr(layer, LY.P_NORM_W)),
                        s * ROWS + fx.min(lane, ROWS - 1),
                        vec_width=1,
                        dtype=T.f32,
                    )
                )
                for t0 in range_constexpr(0, NT, WAVES):
                    if wave + t0 < NT:
                        t = wave + t0
                        sq = poll(
                            [
                                (mb(layer, "ssq"), t * C_TASKS + h * CSPLIT + p, 1)
                                for p in range(CSPLIT)
                            ]
                        )
                        tot = sq[0][0].bitcast(fx.Float32)
                        for p in range_constexpr(1, CSPLIT):
                            tot = tot + sq[p][0].bitcast(fx.Float32)
                        rs = _rsq(tot * (1.0 / GDN_DK) + EPS)
                        jl = fx.min(lane, ROWS - 1)
                        on = lds_ld(xs, C_O + t * 32 + jl) * rs * nwl
                        og = bf_round(on * sigmoid(lds_ld(xs, C_Z + t * 32 + jl)))
                        og = (lane < ROWS).select(og, fx.Float32(0.0))
                        nb_ = _xshfl(og, 1)
                        if (lane < ROWS) & (lane % 2 == 0):
                            put_bf(
                                mb(layer, "og"),
                                t * (GDN_VAL_DIM // 2)
                                + (h * GDN_DK + s * ROWS + lane) // 2,
                                og,
                                nb_,
                            )
                gpu.barrier()

            def stage_out_proj_b1(layer, src, kind):
                """W8A8 out_proj (GDN) / o_proj (QSA) + combine. The activation (GDN: the gated-RMS-normalized og, QSA: the
                merged attention output) is quantized per row. Small batches find the scale from og directly;
                output = acc x weight row scale x activation scale."""
                rg = output_group_b1()
                r_w = _rsrc(ptr(layer, LY.P_OUT), HIDDEN * GDN_VAL_DIM)
                r_ws = _rsrc(ptr(layer, LY.P_OUT_S))
                NKC = GDN_VAL_DIM // 128  # 48 chunks of 128 K
                NKH = NKC // OP_KS  # chunks per staged K part
                CPW = NKH // WAVES
                KP = GDN_VAL_DIM // OP_KS

                def part_units(hh):
                    part = []
                    # part hh + 1 loads stay behind part hh's MMAs
                    rg_p = rg if hh == 0 else _ordered_i32(rg)
                    for c in range_constexpr(CPW):
                        kc = hh * NKH + wave * CPW + c
                        part.append(
                            unit_f8(
                                r_w,
                                rg_p,
                                kc,
                                NKC,
                                bcol8(ACT, S_OG, (kc - hh * NKH) * 32),
                                q=QB,
                            )
                        )
                    return part

                row_scale = fx.Float32(
                    bo.buffer_load(r_ws, rg * 16 + tid % 16, vec_width=1, dtype=T.f32)
                )
                units0 = part_units(0)
                stage_quantized_output_b1(layer)
                # K part hh + 1: weights issued before the MMA of part hh (the og polls of part hh are done)
                nxt = part_units(1) if OP_KS > 1 else None
                acc = mma_units(zero_acc(), units0)
                for hh in range_constexpr(1, OP_KS):
                    cur = nxt
                    nxt = part_units(hh + 1) if hh + 1 < OP_KS else None
                    _pin(acc)  # part hh - 1 MMAs complete before part hh is staged
                    gpu.barrier()
                    stage_f8_mb_b1(
                        mb(layer, "og"),
                        KP,
                        ACT,
                        S_OG,
                        row_elems=GDN_VAL_DIM,
                        elem0=hh * KP,
                        amax_known=True,
                        batch=OG_BATCH,
                    )
                    acc = mma_units(acc, cur)
                store_acc(acc)
                gpu.barrier()
                for p0 in range_constexpr(0, 16 * NT, THREADS):
                    q = tid + p0
                    if q < 16 * NT:
                        r = q % 16
                        t = q // 16
                        ov_ = red_rows(0, WAVES, r, t) * row_scale * lds_ld(xs, ASC + t)
                        lds_st(xs, OUTS + q, ov_)
                gpu.barrier()
                combine_rows_b1(
                    layer,
                    "a",
                    src,
                    rg,
                    lambda p, t: (
                        lds_ld(xs, OUTS + t * 16 + 2 * p),
                        lds_ld(xs, OUTS + t * 16 + 2 * p + 1),
                    ),
                    mb(layer, "h1"),
                    mb(layer, "h1ssq"),
                )
                gpu.barrier()

            def stage_router_b1(layer):
                # Schedule the router on CTAs past the mixer's up projection.
                rg_cta = G - 1 - bid
                if rg_cta < LY.ROUTER_RG:
                    logit = mb(layer, "logit")

                    def emit(i, rg):
                        for p0 in range_constexpr(0, 16 * NT, THREADS):
                            q = tid + p0
                            if q < 16 * NT:
                                put(
                                    logit,
                                    (q // 16) * LY.ROUTER_ROWS + rg * 16 + q % 16,
                                    red_rows(0, WAVES, q % 16, q // 16),
                                )

                    act_gemm(
                        stage_mb_phase(mb(layer, "m.mixx")),
                        _rsrc(ptr(layer, LY.P_ROUTER)),
                        1,
                        lambda i: rg_cta,
                        emit,
                    )

            def full_precision_topk_b1(got, t, width, ok):
                NI = N_EXPERTS // width
                ll = lane if width == 64 else lane % 32
                ks = []
                for i in range_constexpr(NI):
                    kb = got[i][0]
                    ks.append((kb >= 0).select(kb ^ fx.Int32(-(2**31)), ~kb))
                ids = [ll + width * i for i in range(NI)]
                if const_expr(width == 64):
                    ks, ids = sort_desc(ks, ids, _MERGE_SORT_8)
                    lane_max = _wave_umax
                else:
                    ks, ids = sort_desc(ks, ids, _bitonic_pairs(NI))
                    lane_max = half_umax
                ks = ks + [fx.Int32(0)]
                ids = ids + [fx.Int32(N_EXPERTS)]
                if const_expr(width == 64):
                    my_k = fx.Int32(0)
                    my_i = fx.Int32(0)
                    peak = fx.Float32(0.0)
                    for r in range_constexpr(TOPK):
                        m = lane_max(ks[0])
                        prio = (ks[0] == m).select(N_EXPERTS - 1 - ids[0], fx.Int32(0))
                        expert = (N_EXPERTS - 1) - lane_max(prio)
                        hit = (ks[0] == m) & (ids[0] == expert)
                        my_k = (lane == r).select(m, my_k)
                        my_i = (lane == r).select(expert, my_i)
                        if const_expr(r == 0):
                            peak = (
                                (m < 0)
                                .select(m ^ fx.Int32(-(2**31)), ~m)
                                .bitcast(fx.Float32)
                            )
                        ks = [hit.select(ks[i + 1], ks[i]) for i in range(NI)] + [
                            ks[NI]
                        ]
                        ids = [hit.select(ids[i + 1], ids[i]) for i in range(NI)] + [
                            ids[NI]
                        ]
                    x = (
                        (my_k < 0)
                        .select(my_k ^ fx.Int32(-(2**31)), ~my_k)
                        .bitcast(fx.Float32)
                    )
                    weight = _exp(x - peak)
                    total = fx.Int32(
                        rocdl.readlane(T.i32, weight.bitcast(fx.Int32), fx.Int32(0))
                    ).bitcast(fx.Float32)
                    for i in range_constexpr(1, TOPK):
                        total = total + fx.Int32(
                            rocdl.readlane(T.i32, weight.bitcast(fx.Int32), fx.Int32(i))
                        ).bitcast(fx.Float32)
                    if lane < TOPK:
                        lds_st(xi, TOPI + t * 16 + lane, my_i)
                        lds_st(xs, TOPW + t * 16 + lane, weight * _rcp(total))
                        lds_st(xi, FLAG + my_i, fx.Int32(1))
                        lds_st(xi, PERS_OFF - NT * 512 + t * 512 + my_i, lane + 1)
                    if lane == 0:
                        lds_st(xs, SHG + t, sigmoid(got[NI][0].bitcast(fx.Float32)))
                else:
                    sel_k, sel_i = [], []
                    for r in range_constexpr(TOPK):
                        m = lane_max(ks[0])
                        winner = lane_max(
                            (ks[0] == m).select((N_EXPERTS - 1) - ids[0], fx.Int32(0))
                        )
                        expert = (N_EXPERTS - 1) - winner
                        hit = (ks[0] == m) & (ids[0] == expert)
                        ks = [hit.select(ks[i + 1], ks[i]) for i in range(NI)] + [
                            ks[NI]
                        ]
                        ids = [hit.select(ids[i + 1], ids[i]) for i in range(NI)] + [
                            ids[NI]
                        ]
                        sel_k.append(m)
                        sel_i.append(expert)
                    lg = [
                        (sel_k[r] < 0)
                        .select(sel_k[r] ^ fx.Int32(-(2**31)), ~sel_k[r])
                        .bitcast(fx.Float32)
                        for r in range(TOPK)
                    ]
                    ws = [_exp(lg[r] - lg[0]) for r in range(TOPK)]
                    tot = ws[0]
                    for r in range_constexpr(1, TOPK):
                        tot = tot + ws[r]
                    inv = _rcp(tot)
                    write = ll == 0
                    if const_expr(ok is not None):
                        write = ok & write
                    if write:
                        for r in range_constexpr(TOPK):
                            lds_st(xi, TOPI + t * 16 + r, fx.Int32(sel_i[r]))
                            lds_st(xs, TOPW + t * 16 + r, ws[r] * inv)
                            lds_st(xi, FLAG + sel_i[r], fx.Int32(1))
                        lds_st(xs, SHG + t, sigmoid(got[NI][0].bitcast(fx.Float32)))

            def topk_row_b1(logit, t, width, ok=None):
                """Top-10 of row t's router logits (softmax renormalized) + shared gate -> LDS on a wave (width 64)
                or a half wave (width 32, rows with a false ok are skipped): each lane sorts its 512 / width logits,
                then every round takes the lanes' maximum head."""
                NI = N_EXPERTS // width
                ll = lane if width == 64 else lane % 32
                extra = () if ok is None else (ok,)
                got = poll(
                    [
                        (logit, t * LY.ROUTER_ROWS + ll + width * i, 1) + extra
                        for i in range(NI)
                    ]
                    + [(logit, t * LY.ROUTER_ROWS + N_EXPERTS, 1) + extra]
                )
                if const_expr(width == 64):
                    # Use the leading score bits plus the inverted expert ID
                    # for a single unsigned max per rank. If a score bucket
                    # spans two of the first eleven ranks, resolve at full precision.
                    score_buf = GU_ACT + NT * S_GU + t * N_EXPERTS
                    heads = []
                    for i in range_constexpr(NI):
                        bits = got[i][0]
                        key = (bits >= 0).select(bits ^ fx.Int32(-(2**31)), ~bits)
                        eid = lane + 64 * i
                        lds_st(xi, score_buf + eid, bits)
                        heads.append(fx.Uint32((key & fx.Int32(-512)) | (511 - eid)))
                    for i, j in _MERGE_SORT_8:
                        hi = fx.max(heads[i], heads[j])
                        lo = fx.min(heads[i], heads[j])
                        heads[i], heads[j] = hi, lo
                    heads.append(fx.Uint32(0))
                    selected = fx.Int32(0)
                    ambiguous = fx.Int32(0)
                    previous = fx.Int32(0)
                    for rank in range_constexpr(TOPK + 1):
                        best = _wave_umax(fx.Int32(heads[0]))
                        if const_expr(rank > 0):
                            ambiguous = ambiguous | (
                                ((best ^ previous) & fx.Int32(-512)) == 0
                            ).select(fx.Int32(1), fx.Int32(0))
                        selected = (lane == rank).select(511 - (best & 511), selected)
                        previous = best
                        if const_expr(rank < TOPK):
                            pop = fx.Int32(heads[0]) == best
                            heads = [
                                pop.select(heads[i + 1], heads[i]) for i in range(NI)
                            ] + [heads[-1]]
                    if ambiguous == 0:
                        rocdl.s_waitcnt(lgkmcnt=0)
                        value = lds_ld(xs, score_buf + selected)
                        peak = fx.Int32(
                            rocdl.readlane(T.i32, value.bitcast(fx.Int32), fx.Int32(0))
                        ).bitcast(fx.Float32)
                        w = _exp(value - peak)
                        total = fx.Int32(
                            rocdl.readlane(T.i32, w.bitcast(fx.Int32), fx.Int32(0))
                        ).bitcast(fx.Float32)
                        for i in range_constexpr(1, TOPK):
                            total = total + fx.Int32(
                                rocdl.readlane(T.i32, w.bitcast(fx.Int32), fx.Int32(i))
                            ).bitcast(fx.Float32)
                        if lane < TOPK:
                            lds_st(xi, TOPI + t * 16 + lane, selected)
                            lds_st(xs, TOPW + t * 16 + lane, w * _rcp(total))
                            lds_st(xi, FLAG + selected, fx.Int32(1))
                            lds_st(
                                xi, PERS_OFF - NT * 512 + t * 512 + selected, lane + 1
                            )
                        if lane == 0:
                            lds_st(xs, SHG + t, sigmoid(got[NI][0].bitcast(fx.Float32)))
                    else:
                        full_precision_topk_b1(got, t, width, ok)
                else:
                    full_precision_topk_b1(got, t, width, ok)

            def route_b1(layer):
                """Every CTA: per-row top-10, union of the selected experts (sorted by id) + shared expert as slots."""
                logit = mb(layer, "logit")
                for row in range_constexpr(NT):
                    lds_st(xi, PERS_OFF - NT * 512 + row * 512 + tid, fx.Int32(0))
                lds_st(xi, FLAG + tid, fx.Int32(0))
                gpu.barrier()
                if const_expr(NT <= WAVES):
                    if wave < NT:
                        topk_row_b1(logit, wave, 64)
                else:  # two rows per wave (half waves), S / 16 rounds
                    for t0 in range_constexpr(0, NT, 2 * WAVES):
                        t = t0 + 2 * wave + lane // 32
                        topk_row_b1(logit, fx.min(t, NT - 1), 32, t < NT)
                gpu.barrier()
                f = lds_ld(xi, FLAG + tid)
                mask = fx.Int64(rocdl.ballot(T.i64, f != 0))
                low = fx.Int32(
                    rocdl.mbcnt_lo(
                        T.i32, fx.Int32(mask).ir_value(), fx.Int32(0).ir_value()
                    )
                )
                incl = (
                    fx.Int32(
                        rocdl.mbcnt_hi(
                            T.i32, fx.Int32(mask >> 32).ir_value(), low.ir_value()
                        )
                    )
                    + f
                )
                wtot = fx.Int32(
                    fx.Int64(
                        llvm.call_intrinsic(
                            T.i64, "llvm.ctpop.i64", [mask.ir_value()], [], []
                        )
                    )
                )
                if lane == 63:
                    lds_st(xi, WTOT + wave, wtot)
                gpu.barrier()
                before = fx.Int32(0)
                total = fx.Int32(0)
                for w in range_constexpr(WAVES):
                    wc = lds_ld(xi, WTOT + w)
                    before = before + (wave > w).select(wc, fx.Int32(0))
                    total = total + wc
                slot = before + incl - f
                if f != 0:
                    lds_st(xi, SLOT_E + slot, tid)
                if tid == 0:
                    lds_st(xi, SLOT_E + total, fx.Int32(LY.SHARED_EXPERT))
                    lds_st(xi, NSV, total + 1)
                gpu.barrier()

            def pair_rank_b1(t, sl, e, ns):
                """Rank of expert e (slot sl) in row t's top-10 (10: the shared slot; -1: not routed)."""
                r = lds_ld(xi, PERS_OFF - NT * 512 + t * 512 + fx.min(e, 511)) - 1
                return (sl == ns - 1).select(fx.Int32(TOPK), r)
                rk = (sl == ns - 1).select(fx.Int32(TOPK), fx.Int32(-1))
                for r in range_constexpr(TOPK):
                    rk = (lds_ld(xi, TOPI + t * 16 + r) == e).select(fx.Int32(r), rk)
                return rk

            def pair_weight_b1(t, rk):
                r = fx.min(fx.max(rk, fx.Int32(0)), fx.Int32(TOPK - 1))
                return (rk == TOPK).select(
                    lds_ld(xs, SHG + t), lds_ld(xs, TOPW + t * 16 + r)
                )

            def stage_gate_up_b1(layer):
                """Wave-level tasks (slot, 16-row gate/up tile) over all CTAs, all S rows as MFMA columns, no barriers in
                the task loop; only the routed (row, expert) pairs p = t * 11 + rank are published. KPG 1: mid[p][640] =
                silu(g) * u (bf16, the up rows of a tile are lane ^ 32); KPG 2: CTA parity = K half, f32 partials
                mid[half][p][tile * 16 + r] (the down staging sums the halves)."""
                if const_expr(KPG == 1):
                    kh = 0
                    cta, NCTA = bid, G
                    # x2 lands before the router logits
                    # route() synchronizes the workgroup after initializing its flags.
                    stage_bf16_mb(
                        mb(layer, "m.mixx"), HIDDEN, GU_ACT, S_GU, synchronize=False
                    )
                else:
                    kh = bid % 2
                    cta, NCTA = bid // 2, G // 2
                    stage_bf16_mb(
                        mb(layer, "m.mixx"),
                        HIDDEN // 2,
                        GU_ACT,
                        S_GU,
                        row_elems=HIDDEN,
                        elem0=kh * (HIDDEN // 2),
                    )
                route_b1(layer)
                gu = ptr(layer, LY.P_GU)
                gus = ptr(layer, LY.P_GU_S)
                mid = mb(layer, "mid")
                gupart = mb(layer, "gupart") if KPG == 2 else None
                ns = n_slots()
                TPS = LY.GU_PAIRS  # tasks per slot
                ntask = ns * TPS
                gw = cta * WAVES + wave
                NWV = NCTA * WAVES
                # Divide the live expert tiles evenly over the resident
                # workgroups. Every wave gets at most one tile.
                limit = (bid + 1) * ntask // NCTA
                gw = bid * ntask // NCTA + wave
                nloop = (gw < limit).select(fx.Int32(1), fx.Int32(0))
                for it, _c in range(fx.Int32(0), nloop, 1, init=[fx.Int32(0)]):
                    it = fx.Int32(it)
                    task = gw + it * NWV
                    sl = task // TPS
                    tile = task % TPS
                    e = _uniform(lds_ld(xi, SLOT_E + sl))
                    r_g = _rsrc(gu + fx.Int64(e) * LY.GU_BYTES)
                    r_s = _rsrc(gus + fx.Int64(e) * LY.GU_SBYTES)
                    KTP = (HIDDEN // 128) // KPG  # 128-K chunks of this CTA's K range
                    # units [0, KTP): gate tile `tile`; [KTP, 2 KTP): up tile `tile + 48` (w13 rows 768 + 16 tile ..)
                    accg, accu = wave_mma(
                        lambda u: unit_mxfp4a(
                            r_g,
                            r_s,
                            tile + (0 if u < KTP else LY.UP_TILE0),
                            kh * KTP + u % KTP,
                            HIDDEN,
                            bcolq(GU_ACT, S_GU, (u % KTP) * 64),
                        ),
                        2 * KTP,
                        8,
                        acc_of=lambda u: 0 if u < KTP else 1,
                        nacc=2,
                    )
                    for ct in range_constexpr(NCT):
                        t = lane % 16 + 16 * ct
                        tc = fx.min(t, NT - 1)
                        rk = pair_rank_b1(tc, sl, e, ns)
                        ok = (t < NT) & (rk >= 0)
                        # this lane's 4 rows of the gate tile (and of the up tile)
                        rows = 4 * (lane // 16)
                        if const_expr(KPG == 1):
                            hv = []
                            for i in range_constexpr(4):
                                g = accg[ct * 4 + i]
                                hv.append(g * sigmoid(g) * accu[ct * 4 + i])
                            if ok:
                                base = (
                                    (tc * NPAIR + rk) * MOE_INTER + tile * 16 + rows
                                ) // 2
                                put_bf(mid, base, hv[0], hv[1])
                                put_bf(mid, base + 1, hv[2], hv[3])
                        else:
                            # K half 0 publishes its f32 gate (pairs [0, 640)) / up (pairs [640, 1280)) partials; the
                            # sibling CTA's wave (half 1, same task at the same loop step) adds them
                            pidx = (
                                (tc * NPAIR + fx.max(rk, fx.Int32(0))) * (2 * MOE_INTER)
                                + tile * 16
                                + rows
                            )
                            if kh == 0:
                                if ok:
                                    put4(gupart, pidx, accg[ct * 4 : ct * 4 + 4])
                                    put4(
                                        gupart,
                                        pidx + MOE_INTER,
                                        accu[ct * 4 : ct * 4 + 4],
                                    )
                            else:
                                got_h0 = poll(
                                    [(gupart, pidx + 2 * hf, 2, ok) for hf in range(2)]
                                    + [
                                        (gupart, pidx + MOE_INTER + 2 * hf, 2, ok)
                                        for hf in range(2)
                                    ]
                                )
                                hv_h = []
                                for i in range_constexpr(4):
                                    g_h = accg[ct * 4 + i] + got_h0[i // 2][
                                        i % 2
                                    ].bitcast(fx.Float32)
                                    u_h = accu[ct * 4 + i] + got_h0[2 + i // 2][
                                        i % 2
                                    ].bitcast(fx.Float32)
                                    hv_h.append(g_h * sigmoid(g_h) * u_h)
                                if ok:
                                    base_h = (
                                        (tc * NPAIR + rk) * MOE_INTER + tile * 16 + rows
                                    ) // 2
                                    put_bf(mid, base_h, hv_h[0], hv_h[1])
                                    put_bf(mid, base_h + 1, hv_h[2], hv_h[3])
                    _ = yield [fx.Int32(0)]
                gpu.barrier()

            def stage_down_b1(layer, h1_src, out_global):
                """Expert-group split down projection: CTA block of group g stages mid of slots [SG g, SG g + SG)
                (routed pairs; zero for unrouted rows) once and loops over its output row groups; partials
                dpart[g][t][2560]; then CTA rg < 160 sums the groups, applies the combine and publishes h2 (+ sum-of-squares
                partials)."""
                KT = MOE_INTER // 128  # 128-K MXFP4 chunks per slot
                NU = SG * KT
                dn = ptr(layer, LY.P_DN)
                dns = ptr(layer, LY.P_DN_S)
                mid = mb(layer, "mid")
                dpart = mb(layer, "dpart")
                ns = n_slots()
                ng = (ns + SG - 1) // SG
                cpg = G // ng
                g = bid // cpg
                jj = bid % cpg
                live_g = g < ng
                gc = fx.min(g, ng - 1)

                def stage_mid():
                    # A half-wave covers one complete (expert slot, token)
                    # activation. All sixteen pairs can stage in one pass.
                    pair = tid // 32
                    sj = pair // NT
                    t = pair % NT
                    sl = gc * SG + sj
                    slc = fx.min(sl, ns - 1)
                    rk = pair_rank_b1(t, slc, lds_ld(xi, SLOT_E + slc), ns)
                    valid = (sl < ns) & (rk >= 0)
                    if lane % 32 == 0:
                        lds_st(
                            xs,
                            SWG + pair,
                            valid.select(pair_weight_b1(t, rk), fx.Float32(0.0)),
                        )
                    base = (t * NPAIR + rk) * (MOE_INTER // 2)
                    kk = (lane % 32) * 2
                    dst = MID + t * S_MID + sj * (MOE_INTER // 2) + kk
                    if valid:
                        vv = poll([(mid, base + kk + 64 * i, 2) for i in range(5)])
                        for i in range_constexpr(5):
                            fx.ptr_store(
                                fx.Vector.from_elements(vv[i], fx.Int32),
                                xi + dst + 64 * i,
                            )
                    else:
                        for i in range_constexpr(5):
                            fx.ptr_store(
                                fx.Vector.filled(2, 0, fx.Int32), xi + dst + 64 * i
                            )
                    gpu.barrier()

                if live_g:
                    tile = wave * cpg + jj
                    jw = fx.min(tile, LY.DN_RG - 1)
                    owns_tile = tile < LY.DN_RG
                    nrg = live_g.select(
                        (LY.DN_RG - jw + cpg * WAVES - 1) // (cpg * WAVES), fx.Int32(0)
                    )
                    nrg = _uniform(nrg)
                    rds = []
                    for sj in range_constexpr(SG):
                        sl = gc * SG + sj
                        slc = fx.min(sl, ns - 1)
                        e = _uniform(lds_ld(xi, SLOT_E + slc))
                        okl = sl < ns
                        rds.append(
                            (
                                rsrc_if(
                                    dn + fx.Int64(e) * LY.DN_BYTES, okl, LY.DN_BYTES
                                ),
                                rsrc_if(
                                    dns + fx.Int64(e) * LY.DN_SBYTES, okl, LY.DN_SBYTES
                                ),
                            )
                        )

                    def dn_unit(u, rg, sdws, weights=None):
                        sj, kt = u // KT, u % KT
                        if const_expr(weights is None):
                            coef = lambda ct, sj=sj: lds_ld(
                                xs, SWG + sj * NT + tcol(ct)
                            )
                        else:
                            coef = weights[sj]
                        return unit_mxfp4a(
                            rds[sj][0],
                            rds[sj][1],
                            rg,
                            kt,
                            LY.MOE_INTER_PAD,  # w2 rows: padded K
                            bcolq(MID, S_MID, sj * (MOE_INTER // 2) + kt * 64),
                            coef=coef,
                            sdw=sdws[sj][kt // 2],
                        )

                    def down_tile(rg):
                        # the task's scale dwords (3 blocks of 8 groups per slot) ahead of its weight stream: an AITER scale
                        # block is 256 B per 32 rows x 8 groups, of which one unit uses 64 B
                        sdws = [
                            [
                                mxfp4a_sdw(rds[sj][1], rg, d, LY.MOE_INTER_PAD)
                                for d in range((KT + 1) // 2)
                            ]
                            for sj in range(SG)
                        ]
                        stage_mid()
                        if owns_tile:
                            weights = [
                                lds_ld(xs, SWG + sj * NT + tcol(0)) for sj in range(SG)
                            ]
                            acc = wave_mma(
                                lambda u: dn_unit(u, rg, sdws, weights), NU, KT
                            )
                            for ct in range_constexpr(NCT):
                                t = lane % 16 + 16 * ct
                                if t < NT:
                                    put4(
                                        dpart,
                                        (gc * NT + t) * HIDDEN
                                        + rg * 16
                                        + 4 * (lane // 16),
                                        acc[ct * 4 : ct * 4 + 4],
                                    )

                    if const_expr(LY.max_groups(NT, SG) * (LY.DN_RG // WAVES) <= G):
                        down_tile(jw)
                    else:
                        for ir, _c in range(fx.Int32(0), nrg, 1, init=[fx.Int32(0)]):
                            down_tile(jw + fx.Int32(ir) * (cpg * WAVES))
                            _ = yield [fx.Int32(0)]
                    gpu.barrier()
                if output_group_b1() < LY.DN_RG:
                    rg = output_group_b1()
                    combine_rows_b1(
                        layer,
                        "m",
                        h1_src,
                        rg,
                        None,
                        mb(layer, "h2"),
                        mb(layer, "h2ssq"),
                        out_global,
                        ng,
                    )
                    gpu.barrier()

            def stage_qsa_proj_b1(layer):
                emit = emit8_bf_rows_b1(mb(layer, "qp"), LY.QP_ROWS // 2)
                if bid < QSA_MAIN_CTAS:
                    act_gemm8_b1(
                        lambda: stage_act8_b1(mb(layer, "a.mixx")),
                        _rsrc(ptr(layer, LY.P_IP)),
                        _rsrc(ptr(layer, LY.P_IP_S)),
                        4,
                        lambda i: bid * 4 + i,
                        emit,
                    )
                elif bid < QSA_INDEX_CTA0:
                    tile = bid - QSA_MAIN_CTAS

                    def put_index(i, rg, val):
                        emit(i, LY.QP_RG_QKV + rg, val)

                    act_gemm8_b1(
                        lambda: stage_act8_b1(mb(layer, "a.mixx")),
                        _rsrc(ptr(layer, LY.P_IP2)),
                        _rsrc(ptr(layer, LY.P_IP2_S)),
                        1,
                        lambda i: tile,
                        put_index,
                    )
                return
                act_gemm8_b1(
                    lambda: stage_act8_b1(mb(layer, "a.mixx")),
                    None,
                    None,
                    (LY.QP_RG + G - 1) // G,
                    lambda i: fx.min(bid + i * G, LY.QP_RG - 1),
                    emit8_bf_rows_b1(
                        mb(layer, "qp"),
                        LY.QP_ROWS // 2,
                        valid=lambda i: bid + i * G < LY.QP_RG,
                    ),
                    split=(
                        LY.QP_RG_QKV,
                        ptr(layer, LY.P_IP),
                        ptr(layer, LY.P_IP_S),
                        ptr(layer, LY.P_IP2),
                        ptr(layer, LY.P_IP2_S),
                    ),
                )

            def stage_qsa_prep_b1(layer):
                idx0 = QSA_INDEX_CTA0
                qp = mb(layer, "qp")
                r_cos = _rsrc(ptr(GI, LY.G_COS))
                if bid < LY.PREP_Q_TASKS:
                    h = bid
                    heads_norm_rope(
                        qp,
                        lambda row: (row, h * 512),
                        256,
                        ptr(layer, LY.P_QNORM),
                        r_cos,
                        True,
                        PREP_OFF,
                        NT,
                    )
                    NW = NT * 128
                    for i in range_constexpr((NW + THREADS - 1) // THREADS):
                        q = tid + i * THREADS
                        if q < NW:
                            t = q // 128
                            put(
                                mb(layer, "q"),
                                t * (24 * 128) + h * 128 + q % 128,
                                lds_ld(xi, PREP_OFF + q),
                            )
                    gpu.barrier()
                if (bid >= LY.PREP_K_CTA) & (bid < LY.PREP_K_CTA + 2):
                    kvh = bid - LY.PREP_K_CTA
                    heads_norm_rope(
                        qp,
                        lambda row: (row, LY.QP_K_OFF + kvh * 256),
                        256,
                        ptr(layer, LY.P_KNORM),
                        r_cos,
                        True,
                        PREP_OFF,
                        NT,
                    )
                    kvnew = mb(layer, "kvnew")
                    r_loc = _rsrc(ptr(GI, LY.G_LOC))
                    NW = NT * 128
                    NIW = (NW + THREADS - 1) // THREADS
                    qcs = [fx.min(tid + i * THREADS, NW - 1) for i in range(NIW)]
                    vall = qp_elems(
                        qp,
                        [
                            (qc // 128, LY.QP_V_OFF + kvh * 256 + 2 * (qc % 128) + d_)
                            for qc in qcs
                            for d_ in range(2)
                        ],
                    )
                    for i in range_constexpr(NIW):
                        q = tid + i * THREADS
                        qc = qcs[i]
                        t = qc // 128
                        e = qc % 128
                        v = vall[2 * i : 2 * i + 2]
                        # 128 threads (2 waves) per token: the KV row base is wave-uniform -> 64-bit descriptor base
                        loc = _uniform(
                            fx.Int32(
                                bo.buffer_load(r_loc, t * 2, vec_width=1, dtype=T.i32)
                            )
                        )
                        r_k = _rsrc(
                            ptr(layer, LY.P_KBUF)
                            + fx.Int64(loc) * 1024
                            + fx.Int64(kvh * 512)
                        )
                        r_v = _rsrc(
                            ptr(layer, LY.P_VBUF)
                            + fx.Int64(loc) * 1024
                            + fx.Int64(kvh * 512)
                        )
                        if q < NW:
                            kw = lds_ld(xi, PREP_OFF + q)
                            vw = bf16_pair(v[0], v[1]).bitcast(fx.Int32)
                            put(kvnew, t * 512 + kvh * 128 + e, kw)
                            put(kvnew, t * 512 + 256 + kvh * 128 + e, vw)
                            bo.buffer_store(kw, r_k, e)
                            bo.buffer_store(vw, r_v, e)
                    gpu.barrier()
                tq = bid - (idx0 + R)
                if (tq >= 0) & (tq < NT):
                    heads_norm_rope(
                        qp,
                        lambda head: (tq, LY.QP_IDX_OFF + head * 128),
                        128,
                        ptr(layer, LY.P_IQNORM),
                        r_cos,
                        True,
                        PREP_OFF,
                        4,
                    )
                    if tid < 256:
                        put(mb(layer, "qi"), tq * 256 + tid, lds_ld(xi, PREP_OFF + tid))
                    gpu.barrier()
                if (bid >= idx0) & (bid < idx0 + R):
                    # request r: index q (4 heads x 128) of its L tokens, then its index-key ring / compression
                    r = bid - idx0
                    tok0 = r * L
                    pos0 = req_p0(r)
                    req = _uniform(lds_ld(xi, RQ_REQ + r))
                    rtt_row = rtt_row_of(r)
                    # index k of every token -> LDS (f32) and the pending ring; in token order, a completed group
                    # (pos % 4 == 3) is compressed from its 4 members (batch members from LDS, older ones from the ring)
                    r_ring = _rsrc(ptr(layer, LY.P_RING))
                    r_rp = _rsrc(ptr(GI, LY.G_ROPEPOS))
                    rp_flag = (
                        ptr(layer, LY.P_RP_STORE) if const_expr(ring <= L + 2) else None
                    )
                    NK = L * 128
                    NIK = (NK + THREADS - 1) // THREADS
                    qks = [fx.min(tid + i * THREADS, NK - 1) for i in range(NIK)]
                    kall = qp_elems(
                        qp,
                        [(tok0 + q // 128, LY.QP_IDX_OFF + 512 + q % 128) for q in qks],
                    )
                    for i in range_constexpr(NIK):
                        if tid + i * THREADS < NK:
                            lds_st(xs, PREP_KEYS + qks[i], kall[i])
                    gpu.barrier()
                    wk = fx.Float32(
                        fx.BFloat16(
                            bo.buffer_load(
                                _rsrc(ptr(layer, LY.P_IKNORM)),
                                tid % 128,
                                vec_width=1,
                                dtype=T.bf16,
                            )
                        )
                    )
                    gfirst = pos0 // 4  # first group that can complete in these tokens
                    for j in range_constexpr(L):
                        pos = pos0 + j
                        if tid < 128:
                            bo.buffer_store(
                                fx.Float32(lds_ld(xs, PREP_KEYS + j * 128 + tid)).to(
                                    fx.BFloat16
                                ),
                                r_ring,
                                (req * ring + pos % ring) * 128 + tid,
                            )
                        rp_on = tid < 3
                        if const_expr(rp_flag is not None):
                            rp_on = rp_on & (rp_flag != fx.Int64(0))
                        if rp_on:
                            bo.buffer_store(
                                fx.Vector.from_elements(
                                    [
                                        lds_ld(xi, POS3 + tid * NT + tok0 + j),
                                        fx.Int32(0),
                                    ],
                                    fx.Int32,
                                ),
                                r_rp,
                                ((req * ring + pos % ring) * 3 + tid) * 2,
                            )
                        if (pos + 1) % 4 == 0:
                            acc = fx.Float32(0.0)
                            if tid < 128:
                                for g in range_constexpr(4):
                                    pm = pos - 3 + g
                                    src_batch = pm >= pos0
                                    tb = fx.max(pm - pos0, fx.Int32(0))
                                    from_lds = bf_round(
                                        lds_ld(xs, PREP_KEYS + tb * 128 + tid)
                                    )
                                    from_ring = fx.Float32(
                                        fx.BFloat16(
                                            bo.buffer_load(
                                                r_ring,
                                                (req * ring + (pos - 3 + g) % ring)
                                                * 128
                                                + tid,
                                                vec_width=1,
                                                dtype=T.bf16,
                                            )
                                        )
                                    )
                                    acc = acc + src_batch.select(from_lds, from_ring)
                            m = bf_round(acc * 0.25)
                            mm = (tid < 128).select(m, fx.Float32(0.0))
                            ss = block_sums([mm * mm])[0]
                            rstd = _rsq(ss * (1.0 / 128) + EPS)
                            yk = bf_round(mm * rstd * (fx.Float32(1.0) + wk))
                            ps = (
                                pos - 3
                            )  # group start: rope position of the first member
                            tsb = ps - pos0

                            def sp3(a, tsb=tsb, ps=ps):
                                from_lds = lds_ld(
                                    xi, POS3 + a * NT + tok0 + fx.max(tsb, fx.Int32(0))
                                )
                                from_buf = _uniform(
                                    fx.Int32(
                                        bo.buffer_load(
                                            r_rp,
                                            ((req * ring + ps % ring) * 3 + a) * 2,
                                            vec_width=1,
                                            dtype=T.i32,
                                        )
                                    )
                                )
                                return (tsb >= 0).select(from_lds, from_buf)

                            ykr = bf_round(
                                rope_apply(yk, tid, rope_cs(tid, sp3, r_cos))
                            )
                            yk = (tid < 64).select(ykr, yk)
                            if tid < 128:
                                fx.ptr_store(
                                    yk.to(fx.BFloat16), xb + (PREP_OFF * 2 + tid)
                                )
                            gpu.barrier()
                            cslot = rtt_at(rtt_row, ps) // 4
                            if tid < 64:
                                w = lds_ld(xi, PREP_OFF + tid)
                                put(
                                    mb(layer, "cnew"),
                                    (r * CN + pos // 4 - gfirst) * 64 + tid,
                                    w,
                                )
                                bo.buffer_store(
                                    w, _rsrc(ptr(layer, LY.P_COMP)), cslot * 64 + tid
                                )
                            gpu.barrier()

            def stage_score_keys_b1(layer):
                # Gather the first score tile before the QSA projections. The
                # current verify step supplies its new compressed keys via cnew.
                cta = (bid + G // 2) % G
                item = cta * WAVES + wave
                count = _uniform(lds_ld(xi, SC_PFX + R))
                first_new = req_p0(0) // 4
                comp = _rsrc(ptr(layer, LY.P_COMP))
                row = rtt_row_of(0)

                if (item < count) & (first_new > 0):
                    block = fx.min(item * 16 + lane // 4, first_new - 1)
                    loc = rtt_at(row, block * 4) // 4
                    for k in range_constexpr(4):
                        word = loc * 64 + k * 16 + (lane % 4) * 4
                        dest = KEY_PREFETCH + (k * THREADS + wave * 64) * 4
                        rocdl.raw_ptr_buffer_load_lds(
                            comp, (xi + dest).llvm_ptr, 16, word * 4, fx.Int32(0), 0, 0
                        )

            def stage_qsa_scores_b1(layer):
                """Index logits of every complete block for every row: ilog[t][b] for b < nb_t = (pos_t + 1) // 4.
                Work item = (request r, tile of 16 blocks of its context), handled by the global wave item % (256 * 8).
                MFMA: A = index q rows (row, head) of request r from LDS, B = 16 compressed keys (blocks), k = 128 dims;
                a lane's 4 accumulator rows are the 4 heads of one row -> logit = sum relu / sqrt(128) in-lane."""
                ntile = _uniform(lds_ld(xi, SC_PFX + R))
                score_cta = (bid + G // 2) % G
                gw = score_cta * WAVES + wave
                if score_cta * WAVES < ntile:
                    r_comp = _rsrc(ptr(layer, LY.P_COMP))
                    cnew = mb(layer, "cnew")
                    ilog = mb(layer, "ilog")

                    def load_keys(rtt_row, bc):
                        cslot = rtt_at(rtt_row, bc * 4) // 4
                        return [
                            fx.Vector(
                                bo.buffer_load(
                                    r_comp,
                                    cslot * 64 + ks * 16 + (lane // 16) * 4,
                                    vec_width=4,
                                    dtype=T.i32,
                                )
                            )
                            for ks in range(4)
                        ]

                    def staged_keys():
                        # The gather used four adjacent lanes per compressed key. Restore the MFMA lane order.
                        packed_lane = (lane % 16) * 4 + lane // 16
                        rocdl.s_waitcnt(vmcnt=0)
                        return [
                            fx.Vector(
                                fx.ptr_load(
                                    xi
                                    + KEY_PREFETCH
                                    + (k * THREADS + wave * 64 + packed_lane) * 4,
                                    result_type=fx.Vector.make_type(4, fx.Int32),
                                )
                            )
                            for k in range(4)
                        ]

                    qi = mb(layer, "qi")
                    NW = 256 * NT
                    NIW = (NW + THREADS - 1) // THREADS
                    qv = poll(
                        [(qi, fx.min(tid + i * THREADS, NW - 1), 1) for i in range(NIW)]
                    )
                    for i in range_constexpr(NIW):
                        w_ = tid + i * THREADS
                        # word w_ of row t = w_ // 256: head (w_ % 256) // 64, word w_ % 64
                        if w_ < NW:
                            lds_st(
                                xi,
                                QI_OFF
                                + ((w_ // 256) * 4 + (w_ % 256) // 64) * QS
                                + w_ % 64,
                                qv[i][0],
                            )
                    gpu.barrier()

                    def score_tile(item, prefetched=None):
                        r = 0
                        tl = item
                        pos0 = req_p0(r)
                        nb_all = (pos0 + L) // 4
                        gfirst = pos0 // 4
                        rtt_row = rtt_row_of(r)
                        blk = tl * 16 + lane % 16
                        bc = fx.min(blk, nb_all - 1)
                        kb = (
                            prefetched
                            if prefetched is not None
                            else load_keys(rtt_row, bc)
                        )
                        if (
                            bc >= gfirst
                        ):  # compressed inside this batch: from the mailbox
                            v = poll(
                                [
                                    (
                                        cnew,
                                        (r * CN + bc - gfirst) * 64
                                        + ks * 16
                                        + (lane // 16) * 4
                                        + 2 * hf,
                                        2,
                                    )
                                    for ks in range(4)
                                    for hf in range(2)
                                ]
                            )
                            kb = [
                                fx.Vector.from_elements(
                                    v[2 * ks] + v[2 * ks + 1], fx.Int32
                                )
                                for ks in range(4)
                            ]
                        for rt in range_constexpr((4 * L + 15) // 16):
                            row = r * (4 * L) + fx.min(rt * 16 + lane % 16, 4 * L - 1)
                            cacc = fx.Vector.filled(4, 0.0, fx.Float32)
                            for ks in range_constexpr(4):
                                a_ = fx.ptr_load(
                                    xs
                                    + (QI_OFF + row * QS + ks * 16 + (lane // 16) * 4),
                                    result_type=v4f,
                                ).bitcast(fx.BFloat16)
                                cacc = fx.Vector(
                                    rocdl.mfma_f32_16x16x32_bf16(
                                        T.vec(4, T.f32),
                                        [a_, kb[ks].bitcast(fx.BFloat16), cacc],
                                    )
                                )
                            j = rt * 4 + lane // 16  # verify token of the request
                            logit = fx.Float32(0.0)
                            for e in range_constexpr(4):
                                logit = logit + fx.max(cacc[e], fx.Float32(0.0))
                            nb_t = (pos0 + j + 1) // 4
                            if (j < L) & (blk < nb_t):
                                put(
                                    ilog,
                                    (r * L + j) * LY.MAX_BLOCKS + blk,
                                    logit * (1.0 / (128**0.5)),
                                )

                    # Stripe the second pass across workgroups for long contexts.
                    first = G * WAVES + wave * G + score_cta
                    if gw < ntile:
                        score_tile(gw, staged_keys())
                    for it, _c in range(
                        fx.Int32(first), ntile, fx.Int32(G * WAVES), init=[fx.Int32(0)]
                    ):
                        score_tile(fx.Int32(it))
                        _ = yield [fx.Int32(0)]
                    gpu.barrier()

            def radix_topk_b1(item_keys, item_ok, topk, emit):
                """Exact radix top-k of the CTA's items (orderable u32 keys, per-thread lists); emit(slot, j) for the
                selected items of this thread (per-wave private 256-bin LDS histograms, ties: lowest scan order)."""
                keys = xi + KEYS_OFF
                SCR = WAVES * 256
                ITEMS = len(item_keys)
                # prefilter: if every thread holds an item and topk == THREADS, at least topk items are >= the smallest
                # per-thread maximum m, so items < m cannot be selected (cuts the contended histogram atomics ~10x)
                imin = fx.Int32(-(2**31))
                smax = imin
                has = fx.Int32(0)
                for jj in range_constexpr(ITEMS):
                    # signed order == unsigned key order
                    sk = fx.Int32(item_keys[jj] ^ fx.Uint32(2**31))
                    smax = item_ok[jj].select(fx.max(smax, sk), smax)
                    has = has | item_ok[jj].select(fx.Int32(1), fx.Int32(0))
                high = fx.coop.warp_reduce(smax, fx.ReductionOp.MAX, width=64)
                if lane == 0:
                    lds_st(keys, SCR + 32 + wave, high)
                mval = (has != 0).select(smax, fx.Int32(2**31 - 1))
                for off in (32, 16, 8, 4, 2, 1):
                    mval = _xred(mval, off, fx.min)
                    has = _xred(has, off, fx.min)
                if lane == 0:
                    lds_st(keys, SCR + 16 + wave, mval)
                    lds_st(keys, SCR + 24 + wave, has)
                gpu.barrier()
                m_all = lds_ld(keys, SCR + 16)
                h_all = lds_ld(keys, SCR + 24)
                for w in range_constexpr(1, WAVES):
                    m_all = fx.min(m_all, lds_ld(keys, SCR + 16 + w))
                    h_all = fx.min(h_all, lds_ld(keys, SCR + 24 + w))
                use_f = (h_all != 0) & (topk == THREADS)
                thr = use_f.select(m_all, imin)
                upper = lds_ld(keys, SCR + 32)
                for w in range_constexpr(1, WAVES):
                    upper = fx.max(upper, lds_ld(keys, SCR + 32 + w))
                low_bits = fx.Uint32(thr ^ imin)
                span = fx.Uint32(upper ^ imin) - low_bits
                leading = fx.Int32(
                    llvm.call_intrinsic(
                        T.i32,
                        "llvm.ctlz.i32",
                        [span.ir_value(), fx.Boolean(False).ir_value()],
                        [],
                        [],
                    )
                )
                hshift = _uniform(
                    fx.max(32 - (SCR.bit_length() - 1) - leading, fx.Int32(0))
                )
                item_ok = [
                    ok & (fx.Int32(k ^ fx.Uint32(2**31)) >= thr)
                    for ok, k in zip(item_ok, item_keys)
                ]
                gpu.barrier()

                def clear_hist(private):
                    if const_expr(not private):
                        if tid < 256:
                            lds_st(keys, tid, fx.Int32(0))
                        return
                    for q in range_constexpr(WAVES * 256 // THREADS):
                        lds_st(keys, tid + q * THREADS, fx.Int32(0))

                def select_digit(shift, prefix, remain, private):
                    digit = 255 - fx.min(tid, 255)
                    if const_expr(private):
                        count = fx.Int32(0)
                        for w in range_constexpr(WAVES):
                            count = count + lds_ld(keys, w * 256 + digit)
                    else:
                        count = lds_ld(keys, digit)
                    count = (tid < 256).select(count, fx.Int32(0))
                    inclusive = fx.coop.warp_inclusive_scan(
                        count, fx.ReductionOp.ADD, width=64
                    )
                    wave_total = fx.Int32(
                        rocdl.readlane(T.i32, fx.Int32(inclusive), fx.Int32(63))
                    )
                    if (wave < 4) & (lane == 63):
                        lds_st(keys, SCR + wave, wave_total)
                    gpu.barrier()
                    before_wave = fx.Int32(0)
                    for w in range_constexpr(4):
                        before_wave = before_wave + (wave > w).select(
                            lds_ld(keys, SCR + w), fx.Int32(0)
                        )
                    above = before_wave + inclusive - count
                    hit = (tid < 256) & (above < remain) & (above + count >= remain)
                    if hit:
                        lds_st(
                            keys,
                            SCR + 8,
                            fx.Int32(prefix | (fx.Uint32(digit) << shift)),
                        )
                        lds_st(keys, SCR + 9, remain - above)
                    gpu.barrier()
                    return fx.Uint32(lds_ld(keys, SCR + 8)), lds_ld(keys, SCR + 9)

                exact = fx.Int32(0)
                threshold = fx.Uint32(0)
                # Histogram the remaining integer key interval, then rank
                # the entries of the threshold bin exactly when it is small.
                if tid < 3:
                    lds_st(keys, SCR + 8 + tid, fx.Int32(0))
                for h0 in range_constexpr(0, SCR, THREADS):
                    lds_st(keys, tid + h0, fx.Int32(0))
                gpu.barrier()
                bins = [fx.Int32((k - low_bits) >> hshift) for k in item_keys]
                for jj in range_constexpr(ITEMS):
                    if item_ok[jj]:
                        fx.atomic_add(
                            keys + bins[jj], fx.Int32(1), syncscope="workgroup"
                        )
                gpu.barrier()
                count = fx.Int32(0)
                per_lane = SCR // THREADS
                counts = [
                    lds_ld(keys, SCR - 1 - (tid * per_lane + j))
                    for j in range(per_lane)
                ]
                for n in counts:
                    count = count + n
                incl = fx.coop.warp_inclusive_scan(count, fx.ReductionOp.ADD, width=64)
                if lane == 63:
                    lds_st(keys, SCR + wave, fx.Int32(incl))
                gpu.barrier()
                above = incl - count
                for w in range_constexpr(WAVES):
                    above = above + (w < wave).select(
                        lds_ld(keys, SCR + w), fx.Int32(0)
                    )
                for j in range_constexpr(per_lane):
                    nc = counts[j]
                    if (above < topk) & (topk <= above + nc):
                        lds_st(keys, SCR + 8, SCR - 1 - (tid * per_lane + j))
                        lds_st(keys, SCR + 9, nc)
                        lds_st(keys, SCR + 10, topk - above)
                    above = above + nc
                if tid == 0:
                    lds_st(keys, SCR + 11, fx.Int32(0))
                gpu.barrier()
                target = lds_ld(keys, SCR + 8)
                cnt = lds_ld(keys, SCR + 9)
                kth = lds_ld(keys, SCR + 10)
                if topk == 0:
                    exact = fx.Int32(1)
                elif hshift == 0:
                    threshold = low_bits + fx.Uint32(target)
                    exact = fx.Int32(1)
                elif cnt == 1:
                    for j in range_constexpr(ITEMS):
                        if item_ok[j] & (bins[j] == target):
                            lds_st(keys, SCR + 12, fx.Int32(item_keys[j]))
                    gpu.barrier()
                    threshold = fx.Uint32(lds_ld(keys, SCR + 12))
                    exact = fx.Int32(1)
                elif cnt <= 64:
                    for jj in range_constexpr(ITEMS):
                        if item_ok[jj] & (bins[jj] == target):
                            at = fx.atomic_add(
                                keys + SCR + 11, fx.Int32(1), syncscope="workgroup"
                            )
                            lds_st(keys, at, fx.Int32(item_keys[jj]))
                    gpu.barrier()

                    def rank_bin(peers, npeer):
                        item = tid // peers
                        key = fx.Uint32(lds_ld(keys, fx.min(item, cnt - 1)))
                        wins = fx.Int32(0)
                        for off in range_constexpr(0, npeer, peers):
                            peer = off + lane % peers
                            other = fx.Uint32(lds_ld(keys, peer))
                            before = (other > key) | ((other == key) & (peer < item))
                            wins = wins + ((peer < cnt) & before).select(
                                fx.Int32(1), fx.Int32(0)
                            )
                        rank = fx.coop.warp_reduce(
                            wins, fx.ReductionOp.ADD, width=peers
                        )
                        if (lane % peers == 0) & (item < cnt) & (rank == kth - 1):
                            lds_st(keys, SCR + 12, fx.Int32(key))

                    if cnt <= 16:
                        rank_bin(16, 16)
                    else:
                        rank_bin(8, 64)
                    gpu.barrier()
                    threshold = fx.Uint32(lds_ld(keys, SCR + 12))
                    exact = fx.Int32(1)
                if exact == 0:
                    prefix = fx.Uint32(0)
                    remain = topk
                    prefix_mask = 0
                    for shift in (24, 16, 8, 0):
                        private = shift >= 24
                        clear_hist(private)
                        gpu.barrier()
                        for jj in range_constexpr(ITEMS):
                            k = item_keys[jj]
                            if item_ok[jj] & ((k & fx.Uint32(prefix_mask)) == prefix):
                                digit = fx.Int32((k >> shift) & fx.Uint32(255))
                                fx.atomic_add(
                                    keys + ((wave * 256 if private else 0) + digit),
                                    fx.Int32(1),
                                    syncscope="workgroup",
                                )
                        gpu.barrier()
                        prefix, remain = select_digit(shift, prefix, remain, private)
                        prefix_mask |= 255 << shift
                    threshold = prefix
                gt = [ok & (k > threshold) for ok, k in zip(item_ok, item_keys)]
                eq = [ok & (k == threshold) for ok, k in zip(item_ok, item_keys)]

                def scan_flags():
                    local = fx.Int32(0)
                    offs = []
                    for j in range_constexpr(ITEMS):
                        offs.append(local)
                        local = local + gt[j].select(
                            fx.Int32(65536), eq[j].select(fx.Int32(1), fx.Int32(0))
                        )
                    inclusive = fx.coop.warp_inclusive_scan(
                        local, fx.ReductionOp.ADD, width=64
                    )
                    wave_total = fx.Int32(
                        rocdl.readlane(T.i32, fx.Int32(inclusive), fx.Int32(63))
                    )
                    if lane == 63:
                        lds_st(keys, SCR + wave, wave_total)
                    gpu.barrier()
                    before = fx.Int32(0)
                    total = fx.Int32(0)
                    for w in range_constexpr(WAVES):
                        wc = lds_ld(keys, SCR + w)
                        before = before + (wave > w).select(wc, fx.Int32(0))
                        total = total + wc
                    base = before + inclusive - local
                    return [base + o for o in offs], total

                offsets, total = scan_flags()
                n_gt = total >> 16
                need_eq = topk - n_gt
                for jj in range_constexpr(ITEMS):
                    above = offsets[jj] >> 16
                    equal = offsets[jj] & 65535
                    if gt[jj] | (eq[jj] & (equal < need_eq)):
                        emit(gt[jj].select(above, n_gt + equal), jj)

            def stage_qsa_select_b1(layer):
                """Top-512 blocks per row. Task (row t, segment s), tasks from the top CTA down: exact radix top-512 of
                the blocks [8192 s, 8192 s + 8192) (16 per thread). One segment (contexts < 32k): the result is final
                -> sel[t]; else candidates -> cand[t][s], merged by CTA sel2_cta0 + t (stage_qsa_merge_select)."""
                ntask = _uniform(lds_ld(xi, SL_PFX + NT))
                ci = (G - 1) - bid
                nloop = (ntask - ci + G - 1) // G
                for it, _c in range(fx.Int32(0), nloop, 1, init=[fx.Int32(0)]):
                    it = fx.Int32(it)
                    i_task = ci + it * G
                    t = _uniform(find_bucket(SL_PFX, NT, i_task))
                    sg = i_task - lds_ld(xi, SL_PFX + t)
                    r = t // L
                    pos0 = req_p0(r)
                    rtt_row = rtt_row_of(r)
                    nb = (pos0 + t % L + 1) // 4
                    nseg = fx.max(
                        (nb + LY.SEG_BLOCKS - 1) // LY.SEG_BLOCKS, fx.Int32(1)
                    )
                    ITEMS = LY.SEG_BLOCKS // THREADS  # 16
                    b0 = sg * LY.SEG_BLOCKS
                    nbs = fx.min(fx.max(nb - b0, fx.Int32(0)), fx.Int32(LY.SEG_BLOCKS))
                    topk = fx.min(fx.Int32(512), nbs)
                    item_idx = [
                        b0 + tid + THREADS * j_ for j_ in range_constexpr(ITEMS)
                    ]  # interleaved
                    item_ok = [i < nb for i in item_idx]
                    last = fx.max(nb - 1, fx.Int32(0))
                    item_loc = [rtt_at(rtt_row, fx.min(i, last) * 4) for i in item_idx]
                    # nb == 0: nothing to select; poll a pair this layer already published instead of ilog[-1]
                    ilog = (nb > 0).select(
                        mb(layer, "ilog") + fx.Int64(t) * (LY.MAX_BLOCKS * 8),
                        mb(layer, "qi"),
                    )
                    got = poll([(ilog, fx.min(i, last), 1) for i in item_idx], ITEMS)
                    item_keys = [okey(got[jj][0]) for jj in range(ITEMS)]
                    sel = mb(layer, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)
                    cs = t * LY.NSEG_MAX + sg
                    ck = mb(layer, "cand_k")
                    cbl = mb(layer, "cand_bl") + fx.Int64(cs * 512 * 16)
                    out = (nseg == 1).select(sel, cbl)

                    def emit(slot, jj):
                        if nseg != 1:
                            put(ck, cs * 512 + slot, got[jj][0])
                        put_sel(out, slot, item_idx[jj], item_loc[jj])

                    radix_topk_b1(item_keys, item_ok, topk, emit)
                    if (nseg == 1) & (tid == 0):
                        put(sel, 1024, topk)
                    gpu.barrier()
                    _ = yield [fx.Int32(0)]

            def stage_qsa_merge_select_b1(layer):
                """Merge each token's segment candidates into its final, ordered list of 512 blocks."""
                SEL2 = LY.sel2_cta0(NT)
                if bid >= SEL2:
                    t = bid - SEL2
                    nb = (req_p0(t // L) + t % L + 1) // 4
                    nseg = (nb + LY.SEG_BLOCKS - 1) // LY.SEG_BLOCKS
                    if nseg > 1:
                        # Shorter contexts poll only the candidate segments their merge can use.
                        def merge_n(n):
                            # segment i holds min(512, its block count) candidates (known without polling cand_n)
                            cnt = [
                                fx.min(
                                    fx.Int32(512),
                                    fx.max(nb - i * LY.SEG_BLOCKS, fx.Int32(0)),
                                )
                                for i in range(n)
                            ]
                            item_ok = [(i < nseg) & (tid < cnt[i]) for i in range(n)]
                            # invalid items poll candidate 0 of segment 0 (always present)
                            cidx = [
                                item_ok[i].select(
                                    (t * LY.NSEG_MAX + i) * 512 + tid,
                                    t * LY.NSEG_MAX * 512,
                                )
                                for i in range(n)
                            ]
                            ck = mb(layer, "cand_k")
                            cbl = mb(layer, "cand_bl")
                            got = poll(
                                [(ck, c, 1) for c in cidx]
                                + [(cbl, c * 2, 2) for c in cidx],
                                2 * n,
                            )
                            item_keys = [okey(got[i][0]) for i in range(n)]
                            blks = [got[n + i][0] for i in range(n)]
                            locs = [got[n + i][1] for i in range(n)]
                            sel = mb(layer, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)
                            radix_topk_b1(
                                item_keys,
                                item_ok,
                                fx.Int32(512),
                                lambda slot, jj: put_sel(sel, slot, blks[jj], locs[jj]),
                            )

                        if nseg <= 2:
                            merge_n(2)
                        elif nseg <= 3:
                            merge_n(3)
                        elif nseg <= 5:
                            merge_n(5)
                        elif nseg <= 7:
                            merge_n(7)
                        else:
                            merge_n(9)
                        sel = mb(layer, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)
                        if tid == 0:
                            put(sel, 1024, fx.Int32(512))
                        gpu.barrier()

            def stage_attention_head_b1(layer):
                # One CTA per KV head and selected chunk. K and V fit in
                # separate LDS tiles, so V can be staged alongside K.
                # The 256 main chunks cover four tokens, two KV heads and
                # 32 block chunks. Eight CTAs also process their causal tails.
                ntail = NT * 2
                trips = (bid < ntail).select(fx.Int32(2), fx.Int32(1))
                for it, state in range(fx.Int32(0), trips, 1, init=[fx.Int32(0)]):
                    tail = (bid < ntail) & (fx.Int32(it) == 0)
                    t = tail.select(bid // 2, bid // 64)
                    kvh = tail.select(bid % 2, (bid // 32) % 2)
                    c = tail.select(fx.Int32(LY.ATT_CHUNKS - 1), bid % 32)
                    task = t * LY.ATT_TASKS + c
                    r = t // L
                    pos0 = req_p0(r)
                    rtt_row = rtt_row_of(r)
                    pos = pos0 + t % L
                    seq = pos + 1
                    sel = mb(layer, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)
                    j = tid // 8
                    ch = tid % 8
                    qmb = mb(layer, "q")
                    got = poll(
                        [
                            (qmb, (t * 24 + kvh * 12) * 128 + tid + i * THREADS, 1)
                            for i in range(3)
                        ]
                    )
                    for i in range_constexpr(3):
                        pq = tid + i * THREADS
                        lds_st(
                            xi, ATT_Q_OFF + (pq // 128) * ATT_KS + pq % 128, got[i][0]
                        )
                    lds_st(
                        xi,
                        ATT_Q_OFF + (12 + tid // 128) * ATT_KS + tid % 128,
                        fx.Int32(0),
                    )
                    nsel = fx.min(seq // 4, 512)
                    tail_start = (seq // 4) * 4
                    is_blk = c < LY.ATT_CHUNKS - 1
                    si = c * 16 + j // 4
                    blk = fx.Int32(0)
                    locb = fx.Int32(0)
                    if is_blk & (si < nsel):
                        bl = poll([(sel, fx.min(si, 511) * 2, 2)])[0]
                        blk = bl[0]
                        locb = bl[1]
                    tok_t = tail_start + j
                    tok = is_blk.select(blk * 4 + j % 4, tok_t)
                    valid = is_blk.select(si < nsel, tok_t < seq)
                    tokc = fx.min(fx.max(tok, fx.Int32(0)), seq - 1)
                    loc_t = rtt_at(rtt_row, fx.min(tok_t, seq - 1))
                    locv = is_blk.select(locb + j % 4, loc_t)
                    # thread ch holds the 16 B chunks ch + 8 q (dims 8 (ch + 8 q) .. + 8) of its K/V rows; 64-bit
                    # addresses: the KV pools may exceed 4 GB
                    rowk = ptr(layer, LY.P_KBUF) + fx.Int64(locv) * 1024
                    rowv = ptr(layer, LY.P_VBUF) + fx.Int64(locv) * 1024
                    kw = [
                        fx.Vector(global_load(rowk + kvh * 512 + (ch + 8 * q) * 16, 4))
                        for q in range(4)
                    ]
                    vw = [
                        fx.Vector(global_load(rowv + kvh * 512 + (ch + 8 * q) * 16, 4))
                        for q in range(4)
                    ]
                    if valid & (tokc >= pos0):
                        kvnew = mb(layer, "kvnew")
                        tb = r * L + tokc - pos0
                        kn = poll(
                            [
                                (
                                    kvnew,
                                    tb * 512 + kvh * 128 + (ch + 8 * q) * 4 + 2 * hf,
                                    2,
                                )
                                for q in range(4)
                                for hf in range(2)
                            ]
                        )
                        vn = poll(
                            [
                                (
                                    kvnew,
                                    tb * 512
                                    + 256
                                    + kvh * 128
                                    + (ch + 8 * q) * 4
                                    + 2 * hf,
                                    2,
                                )
                                for q in range(4)
                                for hf in range(2)
                            ]
                        )
                        kw = [
                            fx.Vector.from_elements(kn[q * 2] + kn[q * 2 + 1], fx.Int32)
                            for q in range(4)
                        ]
                        vw = [
                            fx.Vector.from_elements(vn[q * 2] + vn[q * 2 + 1], fx.Int32)
                            for q in range(4)
                        ]
                    for q in range_constexpr(4):
                        col = (ch + 8 * q) * 4
                        fx.ptr_store(kw[q], xi + ATT_OFF + j * ATT_KS + col)
                        fx.ptr_store(
                            vw[q], xi + ATT_OFF + ATT_KV_WORDS + j * ATT_V_ROW + col
                        )
                    if ch == 0:
                        lds_st(
                            xi,
                            ATT_M_OFF + 64 + j,
                            valid.select(fx.Int32(1), fx.Int32(0)),
                        )
                    gpu.barrier()
                    if wave < 4:
                        cacc = fx.Vector.filled(4, 0.0, fx.Float32)
                        for ks in range_constexpr(8):
                            dw = ks * 16 + (lane // 16) * 4
                            a = fx.ptr_load(
                                xs + (ATT_Q_OFF + (lane % 16) * ATT_KS + dw),
                                result_type=v4f,
                            ).bitcast(fx.BFloat16)
                            bk = fx.ptr_load(
                                xs + (ATT_OFF + (wave * 16 + lane % 16) * ATT_KS + dw),
                                result_type=v4f,
                            ).bitcast(fx.BFloat16)
                            cacc = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.vec(4, T.f32), [a, bk, cacc]
                                )
                            )
                        for i in range_constexpr(4):
                            lds_st(
                                xs,
                                ATT_S_OFF
                                + (4 * (lane // 16) + i) * 64
                                + wave * 16
                                + lane % 16,
                                cacc[i],
                            )
                    gpu.barrier()
                    okv = lds_ld(xi, ATT_M_OFF + 64 + lane) != 0
                    for r in range_constexpr(2):
                        row = wave + 8 * r  # (kvh, head) row: kvh = row // 16
                        hl = row % 16
                        sv = lds_ld(xs, ATT_S_OFF + row * 64 + lane) * (1.0 / 16.0)
                        live = okv & (hl < 12)
                        sv = live.select(sv, fx.Float32(NEG_INF))
                        mx = sv
                        for off in (32, 16, 8, 4, 2, 1):
                            mx = _xred(mx, off, fx.max)
                        pv = live.select(_exp(sv - mx), fx.Float32(0.0))
                        sm = wave_sum(pv)
                        fx.ptr_store(
                            pv.to(fx.BFloat16),
                            xb + (ATT_P_OFF * 2 + row * ATT_VS + lane),
                        )
                        if (lane == 0) & (hl < 12):
                            hh = hl
                            lds_st(xs, ATT_M_OFF + hh, mx)
                            lds_st(xs, ATT_M_OFF + 24 + hh, sm)
                    gpu.barrier()
                    part = mb(layer, "part")
                    pbase = task * LY.PART_STRIDE
                    for t2 in range_constexpr(2):
                        n0 = wave * 32 + t2 * 16
                        oacc = fx.Vector.filled(4, 0.0, fx.Float32)
                        for ks in range_constexpr(2):
                            ke = ks * 32 + (lane // 16) * 8
                            a = fx.ptr_load(
                                xs + (ATT_P_OFF + ((lane % 16) * ATT_VS + ke) // 2),
                                result_type=v4f,
                            ).bitcast(fx.BFloat16)
                            halves = []
                            for h in range_constexpr(2):
                                token = ke + 4 * h + (lane % 16) // 4
                                dim = n0 + (lane % 4) * 4
                                at = (
                                    ATT_OFF
                                    + ATT_KV_WORDS
                                    + token * ATT_V_ROW
                                    + dim // 2
                                )
                                halves.append(
                                    fx.Vector(
                                        rocdl.ds_read_tr16_b64(
                                            fx.Vector.make_type(4, fx.BFloat16),
                                            fx.to_llvm_ptr(xi + at),
                                        ).result
                                    )
                                )
                            bv = fx.Vector.from_elements(
                                [half[e] for half in halves for e in range(4)],
                                fx.BFloat16,
                            )
                            oacc = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.vec(4, T.f32), [a, bv, oacc]
                                )
                            )
                        if lane < 48:  # rows (heads) 4 (lane // 16) + i < 12
                            for i in range_constexpr(4):
                                off = (
                                    pbase * 2
                                    + (kvh * 12 + 4 * (lane // 16) + i) * 256
                                    + n0
                                    + lane % 16
                                )
                                bo.buffer_store(
                                    oacc[i], _rsrc(part), off, cache_modifier=CM_DEV
                                )
                    rocdl.s_waitcnt(vmcnt=0)
                    gpu.barrier()
                    if tid < 12:
                        h = kvh * 12 + tid
                        put(part, pbase + 24 * 256 + h, lds_ld(xs, ATT_M_OFF + tid))
                        put(
                            part,
                            pbase + 24 * 256 + 24 + h,
                            lds_ld(xs, ATT_M_OFF + 24 + tid),
                        )
                    gpu.barrier()
                    _ = yield [fx.Int32(0)]

            def stage_qsa_merge_b1(layer):
                """Task (token, head): combine the chunk partials, sigmoid gate -> og."""
                qp = mb(layer, "qp")
                NTASK = NT * LY.MERGE_TASKS
                MG = G
                nloop = (NTASK - bid + MG - 1) // MG
                for it, _c in range(fx.Int32(0), nloop, 1, init=[fx.Int32(0)]):
                    it = fx.Int32(it)
                    task = bid + it * MG
                    t = task // LY.MERGE_TASKS
                    h = task % LY.MERGE_TASKS
                    part = mb(layer, "part")
                    NC = LY.ATT_CHUNKS
                    tb = t * LY.ATT_TASKS * LY.PART_STRIDE
                    if wave == 0:
                        cc = fx.min(lane, NC - 1)
                        pb = tb + cc * LY.PART_STRIDE + 24 * 256
                        ml = poll([(part, pb + h, 1), (part, pb + 24 + h, 1)])
                        mc = ml[0][0].bitcast(fx.Float32)
                        peak = fx.coop.warp_reduce(mc, fx.ReductionOp.MAX, width=64)
                        wt = (mc > NEG_INF * 0.5).select(
                            _exp(mc - peak), fx.Float32(0.0)
                        )
                        if lane < NC:
                            lds_st(xs, OUTS + lane, wt)
                            lds_st(xs, OUTS + 64 + lane, ml[1][0].bitcast(fx.Float32))
                    gpu.barrier()
                    if tid < 256:
                        d = tid
                        L = fx.Float32(0.0)
                        O = fx.Float32(0.0)
                        got = [
                            [
                                fx.Int32(
                                    bo.buffer_load(
                                        _rsrc(part),
                                        (tb + cc * LY.PART_STRIDE) * 2 + h * 256 + d,
                                        vec_width=1,
                                        dtype=T.i32,
                                        cache_modifier=CM_DEV,
                                    )
                                )
                            ]
                            for cc in range(NC)
                        ]
                        got += poll(
                            [(qp, t * (LY.QP_ROWS // 2) + (h * 512 + 256 + d) // 2, 1)]
                        )
                        for cc in range_constexpr(NC):
                            wgt = lds_ld(xs, OUTS + cc)
                            L = L + wgt * lds_ld(xs, OUTS + 64 + cc)
                            O = O + wgt * got[cc][0].bitcast(fx.Float32)
                        glo, ghi = bf2_f32(got[NC][0])
                        gt = (d % 2 == 0).select(glo, ghi)
                        og = O * _rcp(L) * sigmoid(gt)
                        fx.ptr_store(og.to(fx.BFloat16), xb + ((OUTS + 128) * 2 + tid))
                    gpu.barrier()
                    if tid < 128:
                        put(
                            mb(layer, "og"),
                            t * (GDN_VAL_DIM // 2) + h * 128 + tid,
                            lds_ld(xi, OUTS + 128 + tid),
                        )
                    gpu.barrier()
                    _ = yield [fx.Int32(0)]

            def stage_ple_proj_b1(layer):
                """[key; value] = [W_key; W_value] @ emb[t]  (800 row groups, <= 4 per CTA), all rows."""
                emb = ptr(GI, LY.G_PLE_EMB)
                rw = _rsrc(ptr(layer, LY.P_PLE_W))
                off = bid * 4
                tile_count = (LY.PLE_RG + G - 1) // G

                def weights(rg):
                    return [
                        unit_bf16(
                            rw,
                            rg,
                            wave * 5 + k,
                            HIDDEN // 64,
                            bcol(ACT, S_ACT, (wave * 5 + k) * 32),
                        )
                        for k in range(5)
                    ]

                cur = weights(fx.min(off, LY.PLE_RG - 1))
                stage_bf16_global(emb, HIDDEN, ACT, S_ACT, row_elems=HIDDEN)
                for tile in range_constexpr(tile_count):
                    rg = off + tile
                    if const_expr(tile + 1 < tile_count):
                        next_group = weights(fx.min(rg + 1, LY.PLE_RG - 1))
                    if rg < LY.PLE_RG:
                        store_acc(mma_units(zero_acc(), cur), tile)
                    if const_expr(tile + 1 < tile_count):
                        cur = next_group
                gpu.barrier()
                if tid < tile_count * NT * 8:
                    tile = tid // (NT * 8)
                    rg = off + tile
                    t = tid // 8 % NT
                    r = (tid % 8) * 2
                    if rg < LY.PLE_RG:
                        put_bf(
                            mb(layer, "ple_kv"),
                            t * (LY.PLE_ROWS // 2) + rg * 8 + r // 2,
                            red_rows(0, WAVES, r, t, tile),
                            red_rows(0, WAVES, r + 1, t, tile),
                        )
                gpu.barrier()

            def stage_ple_apply_b1(layer, src):
                """Normalize the gated PLE values and apply the dilated convolution to this CTA's 40 channels.
                Publish each speculative window, the updated residual, and its sum-of-squares partials."""
                kv = mb(layer, "ple_kv")
                r_nk, r_nq, r_nc = (
                    _rsrc(ptr(layer, sl))
                    for sl in (LY.P_PLE_NK, LY.P_PLE_NQ, LY.P_PLE_NC)
                )
                c0 = bid * LY.PLE_CH_PER_CTA
                PO = W0  # [T][3][64] gv, gvn, h of this CTA's 40 channels

                def ldw(r, j):
                    return (
                        fx.Vector(bo.buffer_load(r, j * 2, vec_width=2, dtype=T.i32))
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                    )

                # A producer computes one token and branch. The quad-to-thread mapping
                # matches the original four-branch block reduction, including its tail.
                if bid < NT * HC:
                    row = bid
                    t, branch = row // HC, row % HC
                    width = HIDDEN // 4
                    k0 = (tid + THREADS - (branch * width) % THREADS) % THREADS
                    local_k = [k0, fx.min(k0 + THREADS, width - 1)]
                    seq = [branch * width + k for k in local_k]
                    hv = h_quads(src, [(t, k) for k in seq])
                    got = poll(
                        [(kv, t * (LY.PLE_ROWS // 2) + 2 * k, 2) for k in seq]
                        + [
                            (kv, t * (LY.PLE_ROWS // 2) + HC_DIM // 2 + 2 * k, 2)
                            for k in local_k
                        ]
                    )
                    v = [
                        fx.Vector.from_elements(x, fx.Int32)
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                        for x in got
                    ]
                    extra = k0 + THREADS < width

                    def norm2(x):
                        return x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]

                    sums = block_sums(
                        [
                            norm2(v[0]) + extra.select(norm2(v[1]), fx.Float32(0.0)),
                            norm2(hv[0]) + extra.select(norm2(hv[1]), fx.Float32(0.0)),
                        ]
                    )
                    rk = _rsq(sums[0] * (1.0 / HIDDEN) + EPS)
                    rq = _rsq(sums[1] * (1.0 / HIDDEN) + EPS)
                    dots = []
                    for j in range_constexpr(2):
                        wk = ldw(r_nk, seq[j])
                        wq = ldw(r_nq, seq[j])
                        u = fx.Float32(0.0)
                        for e in range_constexpr(4):
                            kn = bf_round(v[j][e] * rk * (fx.Float32(1.0) + wk[e]))
                            qn = bf_round(hv[j][e] * rq * (fx.Float32(1.0) + wq[e]))
                            u = u + bf_round(kn * qn)
                        dots.append(u)
                    dot = block_sums(
                        [dots[0] + extra.select(dots[1], fx.Float32(0.0))]
                    )[0]
                    gt = bf_round(bf_round(dot) * (1.0 / HIDDEN**0.5))
                    mag = fx.max(fx.max(gt, -gt), fx.Float32(1e-6))
                    root = bf_round(_rcp(_rsq(mag)))
                    sign = (gt > 0.0).select(
                        fx.Float32(1.0),
                        (gt < 0.0).select(fx.Float32(-1.0), fx.Float32(0.0)),
                    )
                    gate = bf_round(sigmoid(bf_round(root * sign)))
                    gv = [
                        [bf_round(gate * v[j + 2][e]) for e in range(4)]
                        for j in range(2)
                    ]
                    total = block_sums(
                        [norm2(gv[0]) + extra.select(norm2(gv[1]), fx.Float32(0.0))]
                    )[0]
                    rc = _rsq(total * (1.0 / HIDDEN) + EPS)
                    if tid == 0:
                        params = fx.Vector.from_elements(
                            [gate.bitcast(fx.Int32), tag, rc.bitcast(fx.Int32), tag],
                            fx.Int32,
                        )
                        bo.buffer_store(
                            params,
                            _rsrc(mb(n_layers, "qp")),
                            row * 4,
                            cache_modifier=CM_DEV,
                        )
                if tid < NT * LY.PLE_CH_PER_CTA:
                    t = tid // LY.PLE_CH_PER_CTA
                    loc = tid % LY.PLE_CH_PER_CTA
                    ch = c0 + loc
                    row = t * HC + ch // HIDDEN
                    gc = poll(
                        [
                            (mb(n_layers, "qp"), row * 2, 2),
                            (
                                kv,
                                t * (LY.PLE_ROWS // 2)
                                + HC_DIM // 2
                                + (ch % HIDDEN) // 2,
                                1,
                            ),
                        ]
                    )
                    gate = gc[0][0].bitcast(fx.Float32)
                    rc = gc[0][1].bitcast(fx.Float32)
                    lo, hi = bf2_f32(gc[1][0])
                    gv = bf_round(gate * (ch % 2 == 0).select(lo, hi))
                    wc = fx.Float32(
                        fx.BFloat16(bo.buffer_load(r_nc, ch, vec_width=1, dtype=T.bf16))
                    )
                    hpair = h_words(src, t, [ch // 2])[0]
                    h0, h1 = bf2_f32(hpair)
                    lds_st(xs, PO + t * 192 + loc, gv)
                    lds_st(
                        xs,
                        PO + t * 192 + 64 + loc,
                        bf_round(gv * rc * (fx.Float32(1.0) + wc)),
                    )
                    lds_st(xs, PO + t * 192 + 128 + loc, (ch % 2 == 0).select(h0, h1))
                gpu.barrier()
                r_cw = _rsrc(ptr(layer, LY.P_PLE_CW))
                r_ist = _rsrc(ptr(layer, LY.P_PLE_ISTATE))
                PH = PO + NT * 192  # [S][40] ple_h values
                if tid < LY.PLE_CH_PER_CTA:
                    c = c0 + tid
                    cw = (
                        fx.Vector(bo.buffer_load(r_cw, c * 2, vec_width=2, dtype=T.i32))
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                    )
                    for r_ in range_constexpr(R):
                        msr = _uniform(lds_ld(xi, RQ_MS + r_))
                        r_st = _rsrc(
                            ptr(layer, LY.P_PLE_STATE)
                            + fx.Int64(msr) * LY.PLE_STATE_SLOT_BYTES
                        )
                        win = [
                            fx.Float32(
                                fx.BFloat16(
                                    bo.buffer_load(
                                        r_st,
                                        c * LY.PLE_STATE_LEN + k,
                                        vec_width=1,
                                        dtype=T.bf16,
                                    )
                                )
                            )
                            for k in range(LY.PLE_STATE_LEN)
                        ]
                        for j_ in range_constexpr(L):
                            t = r_ * L + j_
                            win.append(lds_ld(xs, PO + t * 192 + 64 + tid))
                            w = win[j_ : j_ + LY.PLE_STATE_LEN + 1]
                            cv = bf_round(
                                cw[0] * w[0]
                                + cw[1] * w[3]
                                + cw[2] * w[6]
                                + cw[3] * w[9]
                            )
                            cv = bf_round(cv * sigmoid(cv))
                            out = bf_round(lds_ld(xs, PO + t * 192 + tid) + cv)
                            lds_st(
                                xs,
                                PH + t * 40 + tid,
                                bf_round(lds_ld(xs, PO + t * 192 + 128 + tid) + out),
                            )
                            for k in range_constexpr(LY.PLE_STATE_LEN):
                                bo.buffer_store(
                                    fx.Float32(w[k + 1]).to(fx.BFloat16),
                                    r_ist,
                                    r_ * ple_ist_row
                                    + (j_ * HC_DIM + c) * LY.PLE_STATE_LEN
                                    + k,
                                )
                gpu.barrier()
                NPP = NT * (LY.PLE_CH_PER_CTA // 2)
                for q0 in range_constexpr(0, NPP, THREADS):
                    q = tid + q0
                    if q < NPP:
                        t = q // (LY.PLE_CH_PER_CTA // 2)
                        p = q % (LY.PLE_CH_PER_CTA // 2)
                        a = lds_ld(xs, PH + t * 40 + 2 * p)
                        b = lds_ld(xs, PH + t * 40 + 2 * p + 1)
                        put_bf(
                            mb(layer, "ple_h"), t * (HC_DIM // 2) + c0 // 2 + p, a, b
                        )
                # sum-of-squares partial of this CTA's 40 channels (one branch) per token
                if wave == 0:
                    for t in range_constexpr(NT):
                        v = (lane < LY.PLE_CH_PER_CTA).select(
                            lds_ld(xs, PH + t * 40 + fx.min(lane, 39)), fx.Float32(0.0)
                        )
                        ss = wave_sum(v * v)
                        if lane == 0:
                            br = c0 // HIDDEN
                            put(
                                mb(layer, "ple_ssq"),
                                (t * 4 + br) * LY.PLE_PARTS
                                + (c0 % HIDDEN) // LY.PLE_CH_PER_CTA,
                                ss,
                            )
                gpu.barrier()

            # ---- layer program
            # per-request tables (every CTA): rope positions of the rows, req pool index / mamba slot / first position
            # of the requests, prefix sums of the index-score tiles and of the selection tasks
            r_pos = _rsrc(ptr(GI, LY.G_POS))
            if tid < 3 * NT:
                a_ = tid // NT
                t_ = tid % NT
                lds_st(
                    xi,
                    POS3 + tid,
                    fx.Int32(
                        bo.buffer_load(
                            r_pos, (a_ * pos_stride + t_) * 2, vec_width=1, dtype=T.i32
                        )
                    ),
                )
            if tid < R:
                rq_ = fx.Int32(
                    bo.buffer_load(
                        _rsrc(ptr(GI, LY.G_REQ)), tid * 2, vec_width=1, dtype=T.i32
                    )
                )
                lds_st(xi, RQ_REQ + tid, rq_)
                lds_st(
                    xi,
                    RQ_MS + tid,
                    fx.Int32(
                        bo.buffer_load(
                            _rsrc(ptr(GI, LY.G_MAMBA_MAP)),
                            rq_ * (2 if map_i64 else 1),
                            vec_width=1,
                            dtype=T.i32,
                        )
                    ),
                )
                # the request's first sequence position: with seq_p0 its seq_lens entry
                # (the rows' positions are then RoPE coordinates only: MRoPE's for
                # images or video), else its first row's position
                if const_expr(seq_p0):
                    p0 = bo.buffer_load(
                        _rsrc(ptr(GI, LY.G_SEQ)), tid * 2, vec_width=1, dtype=T.i32
                    )
                else:
                    p0 = bo.buffer_load(r_pos, tid * L * 2, vec_width=1, dtype=T.i32)
                lds_st(xi, RQ_P0 + tid, fx.Int32(p0))
            gpu.barrier()
            if tid == 0:
                acc_ = fx.Int32(0)
                for r_ in range_constexpr(R):
                    lds_st(xi, SC_PFX + r_, acc_)
                    acc_ = acc_ + ((lds_ld(xi, RQ_P0 + r_) + L) // 4 + 15) // 16
                lds_st(xi, SC_PFX + R, acc_)
                acc_ = fx.Int32(0)
                for t_ in range_constexpr(NT):
                    lds_st(xi, SL_PFX + t_, acc_)
                    nb_ = (lds_ld(xi, RQ_P0 + t_ // L) + t_ % L + 1) // 4
                    acc_ = acc_ + fx.max(
                        (nb_ + LY.SEG_BLOCKS - 1) // LY.SEG_BLOCKS, fx.Int32(1)
                    )
                lds_st(xi, SL_PFX + NT, acc_)
            gpu.barrier()
            tid0 = fx.thread_idx.x
            if const_expr(first_src == "global"):
                src = ("global", h_in, "global", ptr(GI, LY.G_HIN_SSQ), LY.NPART)
            if const_expr(first_src == "mtp"):
                if tid < NT:
                    lds_st(
                        xi,
                        EMB_TOK + tid,
                        fx.Int32(
                            bo.buffer_load(
                                _rsrc(ptr(GI, LY.G_INPUT_IDS)),
                                tid * 2,
                                vec_width=1,
                                dtype=T.i32,
                            )
                        ),
                    )
                gpu.barrier()
                stage_mtp_fusion()
                tid = fresh(tid0)
                lane = tid % 64
                wave = tid // 64
                src = ("mb", mb(0, "mtp_h"), "mb", mb(0, "mtp_ssq"), LY.NPART)
            if const_expr(prelude):
                if tid < NT:
                    lds_st(
                        xi,
                        EMB_TOK + tid,
                        fx.Int32(
                            bo.buffer_load(
                                _rsrc(ptr(GI, LY.G_INPUT_IDS)),
                                tid * 2,
                                vec_width=1,
                                dtype=T.i32,
                            )
                        ),
                    )
                gpu.barrier()
                src = ("embed", ptr(GI, LY.G_EMBED_W))
                stage_prelude()
                tid = fresh(tid0)
                lane = tid % 64
                wave = tid // 64
            gpu.barrier()
            if const_expr(b1_verify):
                original_bid = bid
                original_table = ptab
                if const_expr(ple_first):
                    stage_ple_proj_b1(0)
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    stage_ple_apply_b1(0, src)
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    src = ("mb", mb(0, "ple_h"), "mb", mb(0, "ple_ssq"), LY.PLE_PARTS)
                for li in range_constexpr(n_layers):
                    bid = _fresh_block_id(original_bid)
                    ptab = sfresh64(original_table)
                    kind = plan[li]
                    if const_expr(src[0] == "embed" and kind == "gdn"):
                        fetch_gdn_projection_b1(li)
                    mix_b1(li, "a", src, LY.P_HCA_NORM, LY.P_HCA_DOWN, LY.P_HCA_UP)
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    if const_expr(kind == "gdn"):
                        previous_bid = bid
                        bid = (bid + 32) % G
                        stage_in_proj_b1(li)
                        tid = fresh(tid0)
                        lane = tid % 64
                        wave = tid // 64
                        if bid < C_TASKS:
                            stage_core_b1(li)
                        elif bid < C_TASKS + GDN_HV:
                            project_ba_b1(li, bid - C_TASKS)
                        tid = fresh(tid0)
                        lane = tid % 64
                        wave = tid // 64
                        bid = previous_bid
                    else:
                        stage_score_keys_b1(li)
                        stage_qsa_proj_b1(li)
                        tid = fresh(tid0)
                        lane = tid % 64
                        wave = tid // 64
                        stage_qsa_prep_b1(li)
                        tid = fresh(tid0)
                        lane = tid % 64
                        wave = tid // 64
                        stage_qsa_scores_b1(li)
                        tid = fresh(tid0)
                        lane = tid % 64
                        wave = tid // 64
                        stage_qsa_select_b1(li)
                        tid = fresh(tid0)
                        lane = tid % 64
                        wave = tid // 64
                        stage_qsa_merge_select_b1(li)
                        tid = fresh(tid0)
                        lane = tid % 64
                        wave = tid // 64
                        stage_attention_head_b1(li)
                        tid = fresh(tid0)
                        lane = tid % 64
                        wave = tid // 64
                        stage_qsa_merge_b1(li)
                        tid = fresh(tid0)
                        lane = tid % 64
                        wave = tid // 64
                    quantize_output_b1(li)
                    if output_group_b1() < LY.OUT_RG:
                        stage_out_proj_b1(li, src, kind)
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    bid = _fresh_block_id(original_bid)
                    ptab = sfresh64(original_table)
                    h1 = ("mb", mb(li, "h1"), "mb", mb(li, "h1ssq"), LY.NPART)
                    mix_b1(li, "m", h1, LY.P_HCM_NORM, LY.P_HCM_DOWN, LY.P_HCM_UP)
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    stage_router_b1(li)
                    if const_expr(li + 1 < n_layers):
                        fetch_mixer_b1(li + 1, LY.P_HCA_UP)
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    stage_gate_up_b1(li)
                    stage_down_b1(li, h1, li == n_layers - 1)
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    src = ("mb", mb(li, "h2"), "mb", mb(li, "h2ssq"), LY.NPART)
                if const_expr(final_mix):
                    mix_b1(
                        n_layers + 1,
                        "a",
                        src,
                        LY.P_HCA_NORM,
                        LY.P_HCA_DOWN,
                        LY.P_HCA_UP,
                        x_out=ptr(GI, LY.G_FIN_OUT),
                    )
                return
            if const_expr(ple_first):
                stage_ple_proj(0)
                tid = fresh(tid0)
                lane = tid % 64
                wave = tid // 64
                stage_ple_apply(0, src)
                tid = fresh(tid0)
                lane = tid % 64
                wave = tid // 64
                src = ("mb", mb(0, "ple_h"), "mb", mb(0, "ple_ssq"), LY.PLE_PARTS)
            for li in range_constexpr(n_layers):
                if const_expr(b2_verify):
                    ptab = sfresh64(ptab)
                    scratch = sfresh64(scratch)
                kind = plan[li]
                stage_mix(
                    li,
                    "a",
                    src,
                    LY.P_HCA_NORM,
                    LY.P_HCA_DOWN,
                    LY.P_HCA_UP,
                    base=LY.MIXA_BASE + LY.mix_shift(mix_branch(src)),
                )
                tid = fresh(tid0)
                lane = tid % 64
                wave = tid // 64
                if const_expr(kind == "gdn"):
                    stage_in_proj(li)
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    if const_expr(b2_verify):
                        if bid < C_TASKS:
                            stage_core(li)
                        elif bid < C_TASKS + GDN_HV:
                            project_ba(li, bid - C_TASKS)
                    else:
                        stage_core(li)
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                if const_expr(kind == "qsa"):
                    # (stage, args) in program order; every poll waits on an earlier stage of this sequence
                    if const_expr(QH is not None):
                        # index-chain hoist (always with the inline index prep): qsa_proj round 0 (KV / index
                        # tiles), the index chain on the chain CTAs, then the q|gate tiles, the q / KV prep, the
                        # tail, the attention, and the index-key stores after every read of them; the scores'
                        # first-level loads are issued ahead of round 0
                        qpre = scores_pre(li)
                        qsa_order = [
                            (stage_qsa_proj, "r0"),
                            (stage_qsa_scores, qpre),
                            (stage_qsa_select,),
                            (stage_qsa_merge_select,),
                            (stage_qsa_proj, "r123"),
                            (stage_qsa_prep, "qk"),
                            (stage_qsa_tail,),
                            (stage_qsa_attn,),
                            (stage_qsa_prep, "writes"),
                            (stage_qsa_merge,),
                        ]
                    else:
                        # the tail after the selection stages, so a CTA's scores / select tasks never wait for its
                        # tail task
                        qsa_order = [(stage_qsa_proj,), (stage_qsa_prep,)]
                        if const_expr(not reuse_mtp_indices):
                            qsa_order += [
                                (stage_qsa_scores,),
                                (stage_qsa_select,),
                                (stage_qsa_merge_select,),
                            ]
                            if const_expr(b2_verify):
                                # the 2-request verify runs the tails right after the scores (they do not depend
                                # on the selection)
                                qsa_order.insert(-2, (stage_qsa_tail,))
                            if const_expr(mtp_index_stride != 0):
                                qsa_order += [(stage_qsa_capture_mtp,)]
                            if const_expr(not b2_verify):
                                qsa_order += [(stage_qsa_tail,)]
                        qsa_order += [(stage_qsa_attn,), (stage_qsa_merge,)]
                    for si in range_constexpr(len(qsa_order)):
                        qsa_order[si][0](li, *qsa_order[si][1:])
                        tid = fresh(tid0)
                        lane = tid % 64
                        wave = tid // 64
                stage_out_proj(li, src, kind)
                tid = fresh(tid0)
                lane = tid % 64
                wave = tid // 64
                h1 = ("mb", mb(li, "h1"), "mb", mb(li, "h1ssq"), LY.NPART)
                mbase = LY.mixm_base(kind, NT) + LY.mix_shift(mix_branch(h1))
                stage_mix(
                    li, "m", h1, LY.P_HCM_NORM, LY.P_HCM_DOWN, LY.P_HCM_UP, base=mbase
                )
                tid = fresh(tid0)
                lane = tid % 64
                wave = tid // 64
                stage_router(
                    li,
                    LY.DN_RG if b2_verify else LY.router_base(kind, NT, mix_branch(h1)),
                )
                tid = fresh(tid0)
                lane = tid % 64
                wave = tid // 64
                stage_gate_up(li)
                tid = fresh(tid0)
                lane = tid % 64
                wave = tid // 64
                stage_down(li, h1, li == n_layers - 1)
                tid = fresh(tid0)
                lane = tid % 64
                wave = tid // 64
                src = ("mb", mb(li, "h2"), "mb", mb(li, "h2ssq"), LY.NPART)
            if const_expr(final_mix):
                # model-level hyper-connection mixer (no combine): row n_layers + 1 holds its weights
                stage_mix(
                    n_layers + 1,
                    "a",
                    src,
                    LY.P_HCA_NORM,
                    LY.P_HCA_DOWN,
                    LY.P_HCA_UP,
                    x_out=ptr(GI, LY.G_FIN_OUT),
                    base=LY.MIXA_BASE + LY.mix_shift(mix_branch(src)),
                )

    @flyc.jit
    def launch(
        h_in: Int64,
        h_out: Int64,
        ptab: Int64,
        scratch: Int64,
        epoch: Int64,
        launch_id: Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _ = keyed
        qwen38_flash_next_kernel(h_in, h_out, ptab, scratch, epoch, launch_id).launch(
            grid=(G,), block=(THREADS,), stream=stream
        )

    return launch
