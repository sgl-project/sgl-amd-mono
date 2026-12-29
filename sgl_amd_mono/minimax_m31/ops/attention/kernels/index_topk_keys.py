# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/topk/kernel.py
"""Top-k of the index scores with the attend's page table, FlyDSL (gfx950): AITER's ``pa_sparse_block_topk`` bit for
bit, for ragged prefill rows that carry their request, causal length and block count.

AITER's order: key = the fp32 score's order-preserving bits (NaN as -inf, -0 below +0), ties to the larger block
index; the top min(16, live) of a row in descending order, -1 after; live = block < min(the row's block count, slots *
64). Its page table: the full blocks in that order, the row's own (partial) block last, 8 pages each, zeros after; the
context bound from the same rule.

One wave per (row, head), no workgroup barriers. The row is read in windows of STRIPS 64-wide strips (lane l holds
blocks 64 j + l; up to 32 strips, fewer if max_seq_len needs fewer); the first window's loads go out before the row's
length is known. A window's candidates are the keys at or above the 16th largest lane maximum (its top 16 bits) and the
running 16th of the earlier windows, compacted into LDS and ranked against each other while their pages load. A window
whose candidates overflow one wave, or whose NaNs or -infs could reach the top 16, takes an exact bit search for its
16th key and the index cut among the keys tied with it instead.
"""

import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr.typing import T

KEY_NEG_INF = (0xFF800000 ^ 0x7FFFFFFF) - (1 << 32)  # signed key of -inf (NaN's)
KEY_POS_INF = 0x7F800000
# LDS: cand = (index, key) pairs (layout in ``index_topk``); sel = (index, key, page, -) of the running top 16
# in order


def _s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= 1 << 31 else v


def _key(bits):
    """Signed key in AITER's order (the float's bits, negatives flipped); NaNs land above +inf / below -inf and are
    folded to -inf only where they could matter (``_fold_nan``)."""
    return bits ^ ((bits >> 31) & 0x7FFFFFFF)


def _fold_nan(k):
    return ((k > KEY_POS_INF) | (k < KEY_NEG_INF)).select(fx.Int32(KEY_NEG_INF), k)


def _ballot(c):
    return fx.Int64(fx.rocdl.ballot(T.i64, c))


def _popc(m):
    """Set bits of a wave mask as i32 (two 32-bit counts keep the compare scalar)."""
    lo = fx.math.ctpop(m.to(fx.Int32)).to(fx.Int32)
    hi = fx.math.ctpop((m >> 32).to(fx.Int32)).to(fx.Int32)
    return fx.Int32(lo) + fx.Int32(hi)


def _below(mask, base):
    """The set bits of ``mask`` below this lane, plus ``base`` (v_mbcnt)."""
    lo = mask.to(fx.Int32)
    hi = (mask >> 32).to(fx.Int32)
    r = _rocdl_ops.mbcnt_lo(T.i32, lo.ir_value(), fx.Int32(base).ir_value())
    return fx.Int32(_rocdl_ops.mbcnt_hi(T.i32, hi.ir_value(), r))


def _one(c):
    return c.select(fx.Int32(1), fx.Int32(0))


def _comp(k, i):
    """(key, index) as one i64, the key in the high word: the signed compare is AITER's order."""
    return (k.to(fx.Int64) << 32) | (i.to(fx.Int64) & 0xFFFFFFFF)
