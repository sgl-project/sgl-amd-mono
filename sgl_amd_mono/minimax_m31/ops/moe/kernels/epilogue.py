# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/moe/mxfp4_h6144_i768_e128_top4/common/epilogue.py
"""LDS vector access, bf16 / e4m3 packing and the nnan max of the MoE GEMM epilogues."""

import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr.typing import T as _T
from flydsl.expr.typing import Vector as Vec

from ...common.device import _lds_ptr_t

_NUM_XCDS = 8


def _lds_ptr(addr_i32):
    return _llvm.inttoptr(_lds_ptr_t(), fx.as_ir_value(addr_i32))


def _lds_load_vec(addr_i32, n):
    ty = _ir.VectorType.get([n], _T.i32)
    return _llvm.LoadOp(ty, _lds_ptr(addr_i32), alignment=4 * n).result


def _lds_store_vec(vec, addr_i32, n):
    _llvm.StoreOp(vec, _lds_ptr(addr_i32), alignment=4 * n)


def _bf16x2(a, b):
    """Two f32 -> one i32 of two bf16 (RNE, v_cvt_pk_bf16_f32: the same rounding as ``arith.truncf``)."""
    return Vec.from_elements([a, b], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]


def _v2i32(a, b):
    return Vec.from_elements([a, b], fx.Int32).ir_value()


_STORE_CPOL = 0x2
