# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/attention/nvfp4_sparse_decode_gqa16_d128_p128_top16/fp8/kernel.py
"""Convert NVFP4 fragments to FP8 pairs for the gfx950 sparse decoder."""

import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Vector as Vec

from ...common.device import _as_f32
from .decode import MAG4, SIGN4, _pk_fp8
from .shared import _perm

P_SCALE = 448.0  # NV's FP8 probability scale
# O and the sum are kept against the last chunk's max m_c (a "reference"), so alpha may exceed 1; a chunk more than
# REF_SPAN (log2 units) below the running max is taken against max - REF_SPAN instead: its weight is < 2^-REF_SPAN (no
# visible difference), and O stays below 2^(REF_SPAN + 9 + 11) x |V|.
REF_SPAN = 32.0


def _mfma_fp8(a, b, acc):
    """v_mfma_f32_16x16x32_fp8_fp8: lane (i, q) gives A[i][8q:8q+8], B[8q:8q+8][i] (8 e4m3 bytes, one i64 each), gets
    D[4q + e][i]."""
    return Vec(
        fx.rocdl.mfma_f32_16x16x32_fp8_fp8(
            Vec.make_type(4, fx.Float32), [a, b, acc, 0, 0, 0]
        )
    )


def _i64(lo, hi):
    return Vec.from_elements([fx.Int32(lo), fx.Int32(hi)], fx.Int32).bitcast(fx.Int64)[
        0
    ]


def _pack_fp8x8(x):
    """Eight fp32 -> eight e4m3 bytes (RNE, v_cvt_pk_fp8_f32) as one i64, x[0] lowest."""
    words = []
    for i in range_constexpr(2):
        lo = _pk_fp8(x[4 * i], x[4 * i + 1], fx.Int32(0), False)
        words.append(_pk_fp8(x[4 * i + 2], x[4 * i + 3], lo, True))
    return _i64(words[0], words[1])


def _q_fp8x8(w4):
    """Match the key layout by packing even dimensions first, then odd."""
    xs = []
    for i in range_constexpr(4):
        xs.append(_as_f32(fx.Int32(w4[i]) << 16))
        xs.append(_as_f32(fx.Int32(w4[i]) & fx.Int32(-65536)))
    xs = [
        fx.arith.minimumf(fx.arith.maximumf(x, fx.Float32(-448.0)), fx.Float32(448.0))
        for x in xs
    ]
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    xs = [xs[i] for i in order]
    words = []
    for i in range_constexpr(2):
        lo = _pk_fp8(xs[4 * i], xs[4 * i + 1], fx.Int32(0), False)
        words.append(_pk_fp8(xs[4 * i + 2], xs[4 * i + 3], lo, True))
    return words


def _fp8_pair(codes, tab_lo, tab_hi):
    """Expand eight NVFP4 values with one FP8 table, even and odd nibbles separately."""
    even = _perm(tab_hi, tab_lo, codes & MAG4) ^ ((codes << 4) & SIGN4)
    odd = _perm(tab_hi, tab_lo, codes.shrui(fx.Int32(4)) & MAG4) ^ (codes & SIGN4)
    return [even, odd]
