# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Convert NVFP4 K fragments to FP8 pairs for the gfx950 sparse decoder."""

import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import rocdl as _rocdl_ops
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


def _mfma128(a8, b8, acc):
    """v_mfma_scale_f32_16x16x128_f8f6f4 on e4m3 A / B (8 dwords per lane) with unit scales."""
    zero = fx.as_ir_value(fx.Int32(0))
    e4m3 = _ir.Attribute.parse("#rocdl<matrix_format fp8_e4m3>")
    sel = _ir.IntegerAttr.get(_ir.IntegerType.get_signless(32), 0)
    return Vec(
        _rocdl_ops.mfma_scale_f32_16x16x128_f8f6f4(
            Vec.make_type(4, fx.Float32),
            fx.as_ir_value(a8),
            fx.as_ir_value(b8),
            fx.as_ir_value(acc),
            e4m3,
            e4m3,
            sel,
            zero,
            sel,
            zero,
        ).result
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


def _q_fp8x8(w4, pair=False):
    """Four dwords of bf16 pairs (dims 0-7) -> their e4m3_rn_satfinite bytes (two dwords): NV's Q8 with a unit q
    scale (clamp to +-448, one RNE rounding). Dims in order, or (``pair``) 0, 2, 4, 6 then 1, 3, 5, 7 as
    ``_k_fp8x8(pair=True)``."""
    xs = []
    for i in range_constexpr(4):
        xs.append(_as_f32(fx.Int32(w4[i]) << 16))
        xs.append(_as_f32(fx.Int32(w4[i]) & fx.Int32(-65536)))
    xs = [
        fx.arith.minimumf(fx.arith.maximumf(x, fx.Float32(-448.0)), fx.Float32(448.0))
        for x in xs
    ]
    order = [0, 2, 4, 6, 1, 3, 5, 7] if pair else list(range(8))
    xs = [xs[i] for i in order]
    words = []
    for i in range_constexpr(2):
        lo = _pk_fp8(xs[4 * i], xs[4 * i + 1], fx.Int32(0), False)
        words.append(_pk_fp8(xs[4 * i + 2], xs[4 * i + 3], lo, True))
    return words


def _k_fp8x8(codes, tab_lo, tab_hi, pair=False):
    """``kernel._k_bf16x8`` without the widening: the eight e4m3 bytes (dims 0-7) as two dwords; ``pair`` skips the
    interleave (dims 0, 2, 4, 6 then 1, 3, 5, 7: with Q packed by ``_q_fp8x8(pair=True)`` the same score bits)."""
    even = _perm(tab_hi, tab_lo, codes & MAG4) ^ ((codes << 4) & SIGN4)
    odd = _perm(tab_hi, tab_lo, (codes >> 4) & MAG4) ^ (codes & SIGN4)
    if pair:
        return [even, odd]
    return [_perm(odd, even, 0x05010400), _perm(odd, even, 0x07030602)]
