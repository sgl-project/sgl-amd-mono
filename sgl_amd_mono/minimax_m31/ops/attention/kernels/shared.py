# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/attention/swa_decode_fp8kv_gqa16_d128/bf16mfma_gqa16_d128_r7_tq2.py
"""Device helpers shared by more than one attention kernel."""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec


def _mfma_fp8_16x16x128(a8, b8, acc4):
    """``v_mfma_f32_16x16x128_f8f6f4`` (e4m3 x e4m3, f32 accumulate, container FlyDSL native)."""
    zero = fx.as_ir_value(fx.Int32(0))
    args = [
        fx.as_ir_value(a8),
        fx.as_ir_value(b8),
        fx.as_ir_value(acc4),
        0,
        0,
        0,
        zero,
        0,
        zero,
    ]
    return Vec(
        fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(Vec.make_type(4, fx.Float32), args)
    )


def _atomic_add(addr, v):
    """Returning scalar global RMW, called only by the epoch publisher/poller (one active lane).

    FlyDSL has no SMEM atomic wrapper. Native assembly fixes the SGPR instruction and return acknowledgement.
    The caller drains coherent slab stores before publication; the memory clobber prevents compiler reordering.
    """
    low = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int64(addr).to(fx.Int32)))
    high = fx.Int32(fx.rocdl.readfirstlane(T.i32, (fx.Int64(addr) >> 32).to(fx.Int32)))
    pointer = (
        low.to(fx.Uint32).to(fx.Uint64) | (high.to(fx.Uint32).to(fx.Uint64) << 32)
    ).bitcast(fx.Int64)
    inc = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(v)))
    return fx.Int32(
        _llvm.inline_asm(
            T.i32,
            [fx.as_ir_value(inc), fx.as_ir_value(pointer)],
            "s_atomic_add $0, $2, 0 glc\n\ts_waitcnt lgkmcnt(0)",
            "=s,0,s,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
        )
    )


def _exp2(x):
    """v_exp_f32 (no denormal range reduction: the P it feeds is rounded to 16 or 8 bits)."""
    return fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, fx.Float32(x).ir_value()))


def _lds_ptr(addr):
    return _llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), fx.as_ir_value(fx.Int64(addr)))


def _maxf_nn(a, b):
    """v_max_f32 with nnan (no canonicalizing v_max x, x, x on the inputs)."""
    return fx.Float32(
        _arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=_nnan()).result
    )


def _nnan():
    return ir.Attribute.parse("#arith.fastmath<nnan>")


def _perm(hi, lo, sel):
    """v_perm_b32: byte i of the result is byte sel_i of (hi:lo), 0-3 = lo."""
    return fx.Int32(_rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _permlane_swap(op, d_a, d_b):
    """v_permlane{16,32}_swap (raw rocdl op; fx has no wrapper)."""
    pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = op(pair_ty, fx.as_ir_value(d_a), fx.as_ir_value(d_b), False, False)
    return fx.Int32(_llvm.extractvalue(T.i32, res, [0])), fx.Int32(
        _llvm.extractvalue(T.i32, res, [1])
    )
