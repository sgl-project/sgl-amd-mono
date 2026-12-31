# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scoped memory operations shared by whole-layer and standalone kernels.

Pair the synchronization-only fences with store-available and load-visible
data at the reader's scope. See ``minimax_m31/gfx950/sync.py`` for the inter-workgroup protocol.
"""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr.typing import T, as_ir_value


def _ptr(addr, i, bits=64):
    """The global pointer to element i (of ``bits``) of address ``addr``."""
    at = addr + fx.Int64(i) * (bits // 8)
    return fx.inttoptr(
        fx.PointerType.get(
            T.i64 if bits == 64 else T.i32, fx.AddressSpace.Global, bits // 8
        ),
        at,
    )


def store64(addr, i, word, scope):
    fx.generic_store(
        _ptr(addr, i), word, memory_order=fx.AtomicOrdering.Monotonic, syncscope=scope
    )


def load64(addr, i, scope):
    return fx.generic_load(
        _ptr(addr, i),
        dtype=fx.Int64,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=scope,
    )


def store32(addr, i, word, scope):
    fx.generic_store(
        _ptr(addr, i, 32),
        fx.Int32(word),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=scope,
    )


def load32(addr, i, scope):
    return fx.generic_load(
        _ptr(addr, i, 32),
        dtype=fx.Int32,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=scope,
    )


def store16(addr, i, v, scope):
    at = addr + fx.Int64(i) * 2
    fx.generic_store(
        fx.inttoptr(fx.PointerType.get(T.bf16, fx.AddressSpace.Global, 2), at),
        v,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=scope,
    )


def _vector_ref(addr, i, scope):
    ptr = _llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<1>"), as_ir_value(addr + fx.Int64(i) * 4)
    ).result
    md = _llvm.MetadataAsValueOp(
        ir.Attribute.parse(f'#llvm.md_node<#llvm.md_string<"{scope}">>'),
        results=[ir.Type.parse("!llvm.metadata")],
    ).result
    return ptr, md


def store128(addr, i, value, scope):
    """Store four aligned dwords starting at i, available at the given scope."""
    ptr, md = _vector_ref(addr, i, scope)
    _llvm.CallIntrinsicOp(
        None, "llvm.amdgcn.av.store.b128.p1", [ptr, as_ir_value(value), md], [], []
    )


def load128(addr, i, scope):
    """Load four aligned dwords starting at i, visible at the given scope."""
    ptr, md = _vector_ref(addr, i, scope)
    return fx.Vector(
        _llvm.CallIntrinsicOp(
            T.vec(4, T.i32), "llvm.amdgcn.av.load.b128.p1", [ptr, md], [], []
        ).results[0]
    )


def _sync_fence(ordering, scope):
    """A fence that synchronizes without making anything available or
    visible."""
    fence = _llvm.FenceOp(ordering, syncscope=scope)
    fence.attributes["llvm.mmra"] = ir.Attribute.parse(
        '#llvm.mmra_tag<"amdgcn-av":"none">'
    )


def sync_release(scope):
    _sync_fence(_llvm.AtomicOrdering.release, scope)


def sync_acquire(scope):
    _sync_fence(_llvm.AtomicOrdering.acquire, scope)
