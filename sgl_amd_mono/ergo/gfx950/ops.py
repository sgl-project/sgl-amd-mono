# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted for SGLang from vllm-project/vllm at 2573ec592e (Apache-2.0):
# vllm/models/ergo/amd/mono/ops.py
"""Ergo-specific FlyDSL device helpers (shared primitives live in ``common.ops``)."""

from __future__ import annotations

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.compiler.ast_rewriter import ASTRewriter

from sgl_amd_mono.common.ops import butterfly, hw_exp2, hw_rcp, rsrc

LOG2E = 1.4426950408889634


def traced(fn):
    """Apply FlyDSL AST rewriting to a helper so ``while`` / ``if`` lower to scf ops."""
    return ASTRewriter.transform(fn)


def ld(addr, i, dtype=fx.Int32, n=1, cm=0, nbytes=None, mask=None):
    """Load ``n`` (1, 2, 4) elements of ``dtype`` at element ``i`` of ``addr``."""
    v = bo.buffer_load(
        rsrc(addr, nbytes),
        fx.Int32(i),
        vec_width=n,
        dtype=dtype,
        cache_modifier=cm,
        mask=mask,
    )
    return fx.Vector(v) if n > 1 else dtype(v)


def st(addr, i, value, cm=0, nbytes=None):
    """Store ``value`` (Numeric or Vector) at element ``i`` of ``addr``."""
    bo.buffer_store(
        fx.Vector(value).ir_value() if isinstance(value, fx.Vector) else value,
        rsrc(addr, nbytes),
        fx.Int32(i),
        cache_modifier=cm,
    )


def _gptr(addr, dtype, n):
    return fx.inttoptr(
        fx.PointerType.get(
            dtype.ir_type, fx.AddressSpace.Global, 4 * max(1, n * dtype.width // 32)
        ),
        fx.Int64(addr),
    )


def gld(addr, dtype=fx.Int32, n=1):
    """Load ``n`` elements from a per-lane 64-bit byte address (no buffer descriptor)."""
    v = fx.generic_load(_gptr(addr, dtype, n), dtype=dtype, count=n)
    return fx.Vector(v) if n > 1 else v


def lds_ld(ptr, n=1, dtype=fx.Int32):
    """Load ``n`` elements from LDS pointer ``ptr``."""
    if n == 1:
        return fx.ptr_load(ptr)
    return fx.Vector(fx.ptr_load(ptr, result_type=fx.Vector.make_type(n, dtype)))


def lds_st(ptr, value):
    fx.ptr_store(value, ptr)


def wave_max(v):
    """Butterfly wave-64 maximum (preserves exact reduction order for routing)."""
    return butterfly(v, (32, 16, 8, 4, 2, 1), fx.max)


def sigmoid(x):
    """1 / (1 + exp(-x)) via ``v_exp_f32`` and ``v_rcp_f32``."""
    return hw_rcp(fx.Float32(1.0) + hw_exp2(x * fx.Float32(-LOG2E)))


def silu(x):
    return x * sigmoid(x)


def zeros(n, dtype=fx.Float32):
    return fx.Vector.from_elements([dtype(0)] * n, dtype)
