# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Device helpers shared by more than one sampling kernel."""

import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr.typing import T

from ...common.device import _fbits

F, I, I64 = fx.Float32, fx.Int32, fx.Int64


def _bf(x):
    return x.bitcast(F)


def _bi(x):
    return x.bitcast(I)


def _dpp(src, ctrl, old=None, bank_mask=0xF, row_mask=0xF, bound=True):
    o = _llvm.mlir_undef(T.i32) if old is None else fx.as_ir_value(old)
    return I(
        _rocdl_ops.update_dpp(
            T.i32, o, fx.as_ir_value(src), ctrl, row_mask, bank_mask, bound
        )
    )


def _exp(d):
    """Triton's fp32 ``tl.exp`` (llvm.exp2.f32 of d * log2e) on gfx950."""
    t = d * F(LOG2E)
    small = t < F(-126.0)
    r = F(
        _rocdl_ops.exp2(
            T.f32,
            fx.as_ir_value(fx.math.fma(d, F(LOG2E), small.select(F(64.0), F(0.0)))),
        )
    )
    return small.select(r * F(_fbits(0x1F800000)), r)  # 2^-64


def _fmax(a, b):
    """maxnum (v_max_f32), as Triton's tl.maximum / tl.max."""
    return F(_arith.maxnumf(fx.as_ir_value(F(a)), fx.as_ir_value(F(b))))


def _imin(a, b):
    return (a < b).select(a, b)


def _lane_val(v, k):
    """``v`` of lane k (uniform)."""
    if v.dtype == F:
        return _bf(
            I(fx.rocdl.readlane(T.i32, fx.as_ir_value(_bi(v)), fx.as_ir_value(I(k))))
        )
    return I(fx.rocdl.readlane(T.i32, fx.as_ir_value(v), fx.as_ir_value(I(k))))


def _scan63(v, op):
    """Triton's wave reduction (row_shr 8, 4, 2, 1, row_bcast 15, row_bcast 31; the value of lane 63), uniform."""
    for ctrl in (0x118, 0x114, 0x112, 0x111):
        v = op(v, _bf(_dpp(_bi(v), ctrl)))
    v = op(v, _bf(_dpp(_bi(v), 0x142, old=_bi(v), row_mask=0xA)))
    v = op(v, _bf(_dpp(_bi(v), 0x143)))
    return _lane_val(v, 63)


def _swap(op, v):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = op(pair_ty, fx.as_ir_value(v), fx.as_ir_value(v), False, False)
    return I(_llvm.extractvalue(T.i32, res, [0])), I(
        _llvm.extractvalue(T.i32, res, [1])
    )


def _uni(v):
    """Wave-uniform copy (readfirstlane); also an opaque value for fma fusion."""
    if v.dtype == F:
        return _bf(I(fx.rocdl.readfirstlane(T.i32, fx.as_ir_value(_bi(v)))))
    return I(fx.rocdl.readfirstlane(T.i32, fx.as_ir_value(v)))


def _wmax(v):
    return _scan63(v, _fmax)


def _wsum(v):
    return _scan63(v, lambda a, b: a + b)


def _xor_lane(v, m, lane):
    """i32 value of lane ``lane ^ m`` (m a power of two < 64)."""
    if m == 1:
        return _dpp(v, 0xB1)  # quad_perm [1, 0, 3, 2]
    if m == 2:
        return _dpp(v, 0x4E)  # quad_perm [2, 3, 0, 1]
    if m == 4:  # row_shr:4 into banks 1, 3, then row_shl:4 into banks 0, 2
        return _dpp(v, 0x104, old=_dpp(v, 0x114, bank_mask=0xA), bank_mask=0x5)
    if m == 8:
        return _dpp(v, 0x128)  # row_ror:8
    a, b = _swap(
        _rocdl_ops.permlane16_swap if m == 16 else _rocdl_ops.permlane32_swap, v
    )
    return ((lane & m) != 0).select(a, b)


def _xred(v, op, lane, width=64):
    """Exact (order-free) wave reduction (min / max / integer-valued sums) within aligned groups of ``width`` lanes."""
    o = 1
    while o < width:
        v = op(
            v,
            _bf(_xor_lane(_bi(v), o, lane)) if v.dtype == F else _xor_lane(v, o, lane),
        )
        o *= 2
    return v


LOG2E = _fbits(0x3FB8AA3B)
