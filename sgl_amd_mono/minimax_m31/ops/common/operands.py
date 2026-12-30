# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/gemm/mxfp8_common/mxfp8_gemm_4wave.py
"""Shared four-wave loads for dense MXFP8 and expert MXFP4 matrix products."""

import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T as _T
from flydsl.expr.typing import Vector as Vec

from .device import _lds_ptr_t, _swizzle_128, _uniform_i32


class _Buf:
    def __init__(self, base_ptr, byte_off):
        self.base_ptr = base_ptr
        self.byte_off = byte_off

    @property
    def ptr(self):
        return fx.add_offset(self.base_ptr, self.byte_off)


def _issue_load(addr, voff, rsrc, soff, nt=False):
    """Move one 16-byte row per lane into LDS with an explicit destination."""
    dst = _llvm.inttoptr(_lds_ptr_t(), fx.as_ir_value(fx.Int64(fx.Int32(addr))))
    rocdl.raw_ptr_buffer_load_async_lds(
        rsrc,
        dst,
        fx.Int32(16).ir_value(),
        voff,
        soff,
        fx.Int32(0).ir_value(),
        aux=_ir.IntegerAttr.get(_ir.IntegerType.get_signless(32), 2 if nt else 0),
    )


class G2SLoader:
    """Transfer 1 KiB per wave. Four waves advance the LDS offset by 4 KiB per step."""

    def __init__(self, rsrc, gl_offsets, n_load_steps, wave_id, *, non_temporal=False):
        self.non_temporal = non_temporal
        self.rsrc = fx.as_ir_value(rsrc)
        self.gl_offsets = gl_offsets
        self.n_load_steps = n_load_steps
        self.wave_id = wave_id

    def set_wave_base(self, base_ptr):
        wb = fx.Int32(fx.ptrtoint(base_ptr)) + fx.Int32(self.wave_id * 1024)
        self._wave_base_s = _rocdl.readfirstlane(_T.i32, fx.as_ir_value(wb))

    def load_one(self, lds_dst, k_offset, step):
        voff = fx.as_ir_value(fx.Int32(self.gl_offsets[step]))
        soff = _uniform_i32(k_offset)
        addr = fx.Int32(self._wave_base_s) + fx.Int32(lds_dst.byte_off + step * 4096)
        _issue_load(addr, voff, self.rsrc, soff, self.non_temporal)

    def load(self, lds_dst, k_offset):
        for step in range_constexpr(self.n_load_steps):
            self.load_one(lds_dst, k_offset, step)


class S2RLoader:
    """LDS -> the 32-byte MFMA operand of lane (row lane % 16, klane lane // 16): the two
    16-byte K segments at 16 * klane and 64 + 16 * klane of the 128-byte row."""

    def __init__(self, wave_idx, n_tiles):
        self.lane_id = fx.thread_idx.x % 64
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles

    def _vec_load_16(self, lds_src, dyn_offset, const_offset):
        from aiter.ops.flydsl.kernels import buffer_ops as bo

        total_off = lds_src.byte_off + const_offset
        window_base = (total_off // 0x10000) * 0x10000
        imm = total_off - window_base
        assert 0 <= imm <= 0xFFFF
        vaddr = fx.Int32(fx.ptrtoint(lds_src.base_ptr)) + fx.Int32(
            window_base + dyn_offset
        )
        lds_ptr = _llvm.inttoptr(_lds_ptr_t(), fx.as_ir_value(vaddr))
        if imm != 0:
            lds_ptr = bo.get_element_ptr(lds_ptr, static_byte_offset=imm)
        vec4_i32 = _ir.VectorType.get([4], fx.Int32.ir_type)
        return Vec(_llvm.LoadOp(vec4_i32, lds_ptr, alignment=16).result)

    def _dyn_offset(self, seg, preshuffled):
        row = self.wave_idx * (self.n_tiles * 16) + self.lane_id % 16
        col = (self.lane_id // 16) * 16 + seg * 64
        if const_expr(preshuffled):
            return (row // 8) * 1024 + (row % 8) * 16 + (col // 16) * 128
        row_swz, col_swz = _swizzle_128(row, col)
        return row_swz * 128 + col_swz

    def load_seg(self, lds_src, i, seg, preshuffled=False):
        """One 16-byte segment (tile i, K segment seg) as i32x4."""
        return self._vec_load_16(
            lds_src, self._dyn_offset(seg, preshuffled), i * 2048
        ).bitcast(fx.Int32)

    def load_halves(self, src, preshuffled=False):
        """FP4 consumes each half with a separate scale byte."""
        return [
            [self.load_seg(src, i, h, preshuffled) for h in range_constexpr(2)]
            for i in range_constexpr(self.n_tiles)
        ]

    def load(self, src, preshuffled=False):
        """FP8 consumes one eight-register operand."""
        return [
            _pack8(
                self.load_seg(src, i, 0, preshuffled),
                self.load_seg(src, i, 1, preshuffled),
            )
            for i in range_constexpr(self.n_tiles)
        ]


def _pack8(lo, hi):
    return lo.shuffle(hi, list(range(8)))
