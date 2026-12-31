# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm-project/vllm#67421 at 28f094565b (Apache-2.0):
# vllm/models/qwen3_5/amd/specialized_decode/ops.py
"""Qwen3.8-specific FlyDSL device helpers (shared primitives live in ``common.ops``)."""

from __future__ import annotations

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import math as fmath

from sgl_amd_mono.common.ops import bf_hi, bf_lo, butterfly, rsrc, xshfl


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


def wave_max(v):
    """Butterfly wave-64 maximum (preserves exact reduction order for routing)."""
    return butterfly(v, (32, 16, 8, 4, 2, 1), fx.max)


def pack_bf16x8(values):
    """Eight f32 rounded to bf16 as four packed Int32 words."""
    return (
        fx.Vector.from_elements(list(values), fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)
    )


def hadamard32_quad(vs, tid):
    """The 8 f32 ``vs`` of lane ``tid`` in its 1 x 32 block (elements 8 (tid % 4)
    .. 8 (tid % 4) + 7, the block on 4 adjacent lanes) -> the same elements of
    the block times the 32-point Hadamard matrix / sqrt(32), f32, not rounded.
    The add order is the numerical contract: ROCm/aiter#6734's
    ``hadamard32_rotate`` runs stages 1 .. 16 with v[j], v[j + h] = a + b, a - b;
    stages 1, 2 and 4 are in the lane, 8 and 16 with lane ^ 1 and ^ 2, where the
    lane of v[j] keeps a + b and the lane of v[j + h] keeps -b + a, the same
    bits as a - b. The partner's value has one use, so its DPP move can fold
    into the add."""
    v = list(vs)
    for h in (1, 2, 4):
        for j in range(8):
            if not j & h:
                v[j], v[j + h] = v[j] + v[j + h], v[j] - v[j + h]
    for off in (1, 2):
        upper = (tid & off) != 0
        p = [xshfl(x, off) for x in v]
        v = [upper.select(-v[j], v[j]) + p[j] for j in range(8)]
    scale = fx.Float32(0.17677669529663687)  # 1 / sqrt(32) in f32, as aiter
    return [x * scale for x in v]


def hadamard32(vs):
    """The 32 f32 ``vs`` of a 1 x 32 block in one lane -> the block times the
    32-point Hadamard matrix / sqrt(32), f32, not rounded: the stages, the add
    order and the factor of ``hadamard32_quad``, with no other lane."""
    v = list(vs)
    for h in (1, 2, 4, 8, 16):
        for j in range(32):
            if not j & h:
                v[j], v[j + h] = v[j] + v[j + h], v[j] - v[j + h]
    scale = fx.Float32(0.17677669529663687)  # 1 / sqrt(32) in f32, as aiter
    return [x * scale for x in v]


def hadamard32_lds(ptr):
    """A lane's 1 x 32 block at LDS ``ptr`` (16 words of bf16) through
    ``hadamard32``, rounded to bf16 as aiter rounds it before its amax -> its four
    vectors of 4 words and its amax."""
    vs = []
    for q in range(4):
        wv = fx.Vector(
            fx.ptr_load(ptr + 4 * q, result_type=fx.Vector.make_type(4, fx.Int32))
        )
        vs += [half(wv[d]) for d in range(4) for half in (bf_lo, bf_hi)]
    r = hadamard32(vs)
    wvs = [pack_bf16x8(r[8 * q : 8 * q + 8]) for q in range(4)]
    amax = fx.Float32(0.0)
    for wv in wvs:
        for d in range(4):
            for half in (bf_lo, bf_hi):
                amax = fx.max(amax, fx.Float32(fmath.absf(half(wv[d]))))
    return wvs, amax
