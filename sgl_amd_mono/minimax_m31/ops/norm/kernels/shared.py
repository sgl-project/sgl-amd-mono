# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Device helpers shared by more than one norm kernel."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr.typing import T

from ...common.device import _bits, _f32, _maxnum, _minnum

TINY = 0x00800000  # fp32 tiny, the amax floor
I = 3072  # output columns per row
SCALE_K1 = I // 256  # AITER scale layout: 256-column blocks per row


def _bf(vals):
    """Round 8 fp32 to bf16 (RNE) and back to fp32."""
    return _unpack8([_pk(vals[2 * i], vals[2 * i + 1]) for i in range(4)])


def _code_off(m, p):
    """Byte of (row, 16-column piece) in the (16, 16) code layout."""
    return (m // 16) * (16 * I) + (p // 4) * 1024 + (p % 4) * 256 + (m % 16) * 16


def _e8m0(y):
    """(scale byte as fp32, 2^(127 - byte)) of the 32-column group whose 4 lanes hold ``y``."""
    a = fx.math.absf(y[0])
    for v in y[1:]:
        a = _maxnum(a, fx.math.absf(v))
    a = _max_dpp(a, 0x4E)  # quad_perm [2, 3, 0, 1]
    a = _maxnum(_max_dpp(a, 0xB1), _f32(TINY))  # quad_perm [1, 0, 3, 2]
    d = a / fx.Float32(448.0)
    small = d < _f32(TINY)
    lg = fx.Float32(
        _rocdl_ops.log(T.f32, fx.as_ir_value(small.select(d * fx.Float32(2.0**32), d)))
    ) - small.select(fx.Float32(32.0), fx.Float32(0.0))
    sb = _minnum(
        _maxnum(fx.math.ceil(lg) + fx.Float32(127.0), fx.Float32(0.0)),
        fx.Float32(254.0),
    )
    rescale = fx.Float32(_rocdl_ops.exp2(T.f32, fx.as_ir_value(fx.Float32(127.0) - sb)))
    return sb, rescale


def _max_dpp(a, ctrl):
    b = fx.Int32(
        _rocdl_ops.update_dpp(
            T.i32,
            _llvm.mlir_undef(T.i32),
            fx.as_ir_value(_bits(a)),
            ctrl,
            0xF,
            0xF,
            True,
        )
    ).bitcast(fx.Float32)
    return _maxnum(a, b)


def _pk(a, b):
    """Two fp32 -> two bf16 in a dword (v_cvt_pk_bf16_f32, RNE), ``a`` low."""
    return fx.Int32(
        fx.rocdl.cvt_pk_bf16_f32(
            fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))
        )
    )


def _scale_off(m, g):
    """Byte of (row, group) in AITER's shuffled scale layout."""
    return (
        ((((m // 32) * SCALE_K1 + g // 8) * 4 + g % 4) * 16 + m % 16) * 2 + (g % 8) // 4
    ) * 2 + (m % 32) // 16


def _swap_xor1(words):
    return [
        fx.Int32(
            _rocdl_ops.update_dpp(
                T.i32, _llvm.mlir_undef(T.i32), fx.as_ir_value(w), 0xB1, 0xF, 0xF, True
            )
        )
        for w in words
    ]


def _swiglu_bf16_chain(gate, up, alpha, beta, limit):
    g = [_minnum(v, limit) for v in gate]
    u = [_minnum(_maxnum(v, -limit), limit) for v in up]
    t1 = _bf([alpha * v for v in g])
    t2 = _bf([fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp(-v)) for v in t1])
    t3 = _bf([a * b for a, b in zip(g, t2)])
    t4 = _bf([v + beta for v in u])
    return _bf([a * b for a, b in zip(t3, t4)])


def _swiglu_fp32(gate, up, alpha, beta, limit):
    """swiglu_oai_split's form: fp32 math, one bf16 rounding of the result."""
    out = []
    for gv, uv in zip(gate, up):
        g = _minnum(gv, limit)
        u = _minnum(_maxnum(uv, -limit), limit)
        sig = fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp(-(alpha * g)))
        out.append((g * sig) * (u + beta))
    return _bf(out)


def _unpack8(v):
    """8 fp32 of 4 dwords of bf16 (low half first)."""
    out = []
    for i in range(4):
        w = fx.Int32(v[i])
        out += [(w << 16).bitcast(fx.Float32), (w & -65536).bitcast(fx.Float32)]
    return out


def _xcd_grid(m):
    return (m + 7) // 8 * 8


def _xcd_row(bid, m):
    x, k = bid % 8, bid // 8
    q8, r8 = m // 8, m % 8
    extra = x < r8
    row = x * q8 + extra.select(x, r8) + k
    return row, k < q8 + extra.select(fx.Int32(1), fx.Int32(0))
