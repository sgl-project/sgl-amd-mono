# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Device helpers shared by more than one comm kernel."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ...common import buffer_ops
from ...common.device import _as_f32, _global_i32_ptr, _gptr, pk_bf16

WORLD = 4


def _add_ftz(a, b):
    return _ftz((_as_f32(a) + _as_f32(_ftz(b))).bitcast(fx.Int32))


def _block_sum6(w):
    return ((w[0] + w[3]) + (w[1] + w[4])) + (w[2] + w[5])


def _dpp_i(v, ctrl):
    return fx.Int32(
        _rocdl_ops.update_dpp(
            T.i32,
            _llvm.mlir_undef(T.i32),
            fx.as_ir_value(fx.Int32(v)),
            ctrl,
            0xF,
            0xF,
            True,
        )
    )


def _flag_add(addr_i64, v):
    """Atomic add at system scope on an uncached word; returns the old value."""
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.add,
            _global_i32_ptr(addr_i64).llvm_ptr,
            fx.Int32(v).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="",
            alignment=4,
        ).result
    )


def _flag_read(addr):
    """A monotonic system-scope load (never hoisted out of a spin loop; zero L2 atomic RMW contention)."""
    return fx.Int32(
        _llvm.LoadOp(
            T.i32,
            _gptr(addr).llvm_ptr,
            alignment=4,
            ordering=_llvm.AtomicOrdering.monotonic,
            syncscope="",
        ).result
    )


def _flag_store(addr, v):
    """An atomic exchange at system scope (write-through)."""
    _llvm.AtomicRMWOp(
        _llvm.AtomicBinOp.xchg,
        _gptr(addr).llvm_ptr,
        fx.Int32(v).ir_value(),
        _llvm.AtomicOrdering.monotonic,
        syncscope="",
        alignment=4,
    )


def _ftz(u):
    """fp32 bits with a denormal flushed to a zero of its sign."""
    return ((u & 0x7F800000) == 0).select(u & fx.Int32(-0x80000000), u)


def _gptr64(addr):
    return fx.inttoptr(
        fx.PointerType.get(T.i64, address_space=fx.AddressSpace.Global, alignment=8),
        fx.Int64(addr),
    )


def _load_clean(rsrc, off, valid):
    v = Vec(buffer_ops.buffer_load(rsrc, off, vec_width=4, dtype=fx.Int32, mask=valid))
    clean = []
    for i in range(4):
        w = fx.Int32(v[i])
        low = ((w & 0x7F80) == 0).select(fx.Int32(0), w & 0xFFFF)
        high = ((w & 0x7F800000) == 0).select(fx.Int32(0), w & fx.Int32(-65536))
        clean.append(low | high)
    return Vec.from_elements(clean, fx.Int32)


def _load_u64_sys(addr):
    return fx.Int64(
        _llvm.LoadOp(
            T.i64,
            _gptr64(addr).llvm_ptr,
            alignment=8,
            ordering=_llvm.AtomicOrdering.monotonic,
            syncscope="",
        ).result
    )


def _max(a, b):
    return (a > b).select(a, b)


def _sel4(p, a0, a1, a2, a3):
    return (p == 0).select(a0, (p == 1).select(a1, (p == 2).select(a2, a3)))


def _uni(x):
    return fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(x)))


def _wave_scan(x, lane, steps):
    """Inclusive prefix sum through the first 2**steps lanes."""
    for d in range_constexpr(steps):
        y = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (lane - (1 << d)) * 4, x))
        x = x + (lane >= (1 << d)).select(y, fx.Int32(0))
    return x


def load_ptrs(arg_xs):
    """The 4 ranks' input addresses from the int64[4] at arg_xs (scalar loads)."""
    tr = buffer_ops.create_buffer_resource_from_addr(arg_xs, num_records_bytes=32)
    out = []
    for h in range_constexpr(2):
        v = Vec(buffer_ops.buffer_load(tr, h * 4, vec_width=4, is_scalar=True))
        for i in range_constexpr(2):
            lo = fx.Int64(fx.Int32(v[2 * i])) & fx.Int64(0xFFFFFFFF)
            out.append(lo | (fx.Int64(fx.Int32(v[2 * i + 1])) << 32))
    return out


def sel4(p, a0, a1, a2, a3):
    return (p == 0).select(a0, (p == 1).select(a1, (p == 2).select(a2, a3)))


def sub_rows(rpw):
    """Rows per staging handshake (R // sub_rows(R) sub-batches per workgroup): 2 up to R16, 4 at R32, measured."""
    return 2 if rpw <= 16 else 4


def sum4(packs):
    """bf16(((p0 + p1) + p2) + p3) per element of four 16 B packs in fp32, with AITER's denormal flush
    (-fgpu-flush-denormals-to-zero: operands and sums)."""
    out = []
    for i in range_constexpr(4):
        ws = [fx.Int32(p[i]) for p in packs]
        lo = _ftz(ws[0] << 16)
        hi = _ftz(ws[0] & fx.Int32(-65536))
        for r in range_constexpr(1, WORLD):
            lo = _add_ftz(lo, ws[r] << 16)
            hi = _add_ftz(hi, ws[r] & fx.Int32(-65536))
        out.append(pk_bf16(_as_f32(lo), _as_f32(hi)))
    return Vec.from_elements(out, fx.Int32)


def unrotate(rot, vs):
    """The 3 packs loaded in rotated order (slot t = peer 1 + (t + rot) % 3) back in peer order 1, 2, 3."""
    out = []
    for i in range_constexpr(3):
        a, b, c = vs[i], vs[(i + 2) % 3], vs[(i + 1) % 3]
        out.append(
            Vec.from_elements(
                [
                    (rot == 0).select(
                        fx.Int32(a[d]),
                        (rot == 1).select(fx.Int32(b[d]), fx.Int32(c[d])),
                    )
                    for d in range_constexpr(4)
                ],
                fx.Int32,
            )
        )
    return out
