# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/gemm/mxfp8_n6144_k4096/prefill_256x192_one_tile.py
"""MXFP8 scale movement for rectangular tiles and the 48-column BF16 epilogue."""

import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from ...common.device import (
    _acc_read,
    _cvt_pk_bf16,
    _lds_ptr_t,
    _uniform_i32,
)
from .four_wave import (
    _PACK,
    _SCALE_SLOT_BYTES,
)
from .four_wave import ScaleGatherLDS as ScaleGatherBase


class ScaleGatherLDS(ScaleGatherBase):
    def tile_group(self, a_base_tile, b_base_tile):
        """This wave's first 32-row group of a tile (wave-uniform)."""
        base_tile = fx.arith.select(
            self._is_a,
            a_base_tile + self._q * fx.Int32(128),
            b_base_tile + self._q * fx.Int32(128),
        )
        return _uniform_i32(base_tile // fx.Int32(32))

    def set_tile_voff(self, G):
        """This tile's per-lane gather offset with the K-block folded out (it rides
        the uniform soffset instead): computed once per tile, so the K loop carries
        no per-gather voffset math."""
        grp = fx.Int32(G) + self._blk
        self._voff_g = fx.as_ir_value(
            (grp * fx.Int32(self.row_i32) + self._in16 * fx.Int32(4)) * fx.Int32(4)
        )


class ScaleLoaderLDS:
    """The wave's scale dwords of a block: lane (klane, r) reads the dword of group
    (half, gi) at its (klane, mlane) position -- the layout the MFMA wants."""

    def __init__(self, n_tiles, lane_id, quarter, lds_base_ptr, region_off):
        self.n_groups = (n_tiles + 1) // _PACK
        self.n_tiles = n_tiles
        self.quarter = quarter
        self.lane_id = lane_id
        self._region_base = fx.Int32(fx.ptrtoint(lds_base_ptr)) + fx.Int32(region_off)

    def read_half(self, slot, half):
        L = self.lane_id
        base = (
            self._region_base
            + fx.Int32(slot) * fx.Int32(_SCALE_SLOT_BYTES)
            + fx.Int32((L // 4) * 16 + (L % 4) * 4)
        )
        out = []
        for gi in range_constexpr(self.n_groups):
            row = (
                self.quarter * (16 * self.n_tiles)
                + half * (32 * self.n_tiles)
                + gi * 32
            )
            group = row // 32
            ptr = _llvm.inttoptr(_lds_ptr_t(), fx.as_ir_value(base + group * 256))
            lo = fx.Int32(_llvm.LoadOp(fx.Int32.ir_type, ptr, alignment=4).result)
            if const_expr(self.n_tiles % 2 == 1):
                ptr2 = _llvm.inttoptr(
                    _lds_ptr_t(), fx.as_ir_value(base + (group + 1) * 256)
                )
                hi = fx.Int32(_llvm.LoadOp(fx.Int32.ir_type, ptr2, alignment=4).result)
                odd = (row % 32) != 0
                packed = (lo.shrui(fx.Int32(8)) & 0x00FF00FF) | ((hi & 0x00FF00FF) << 8)
                lo = odd.select(packed, lo)
            out.append(lo)

        return out

    def read(self, slot):
        return self.read_half(slot, 0), self.read_half(slot, 1)


class StoreCLds:
    """BF16 transpose for 48-column quadrants, padded to 64 columns in LDS.

    Each MFMA row writes three 16-column fragments into a 64-column block.
    A warp reads eight whole rows; the final two 8-column pieces are masked.
    Power-of-two LDS rows retain the original XOR bank-conflict swizzle.
    """

    def __init__(
        self,
        C,
        c_rows,
        c_cols,
        c_idx_fn,
        lds_base_ptr,
        wave_id,
        n_a,
        n_b,
        nt=False,
        *,
        read=_acc_read,
    ):
        from aiter.ops.flydsl.kernels import buffer_ops as bo

        self.read = read
        self.c_cols = c_cols
        self.c_rows = c_rows
        self.c_idx_fn = c_idx_fn
        self.n_a = n_a
        self.n_b = n_b
        n_b = 4  # 48 useful columns, 64-column LDS rows
        self.pieces = 2 * n_b  # 16-byte pieces per block row (32 n_b bytes)
        self.rows_per_read = 64 // self.pieces  # rows one 64-lane read / store covers
        self.slabs = 16 // self.rows_per_read  # reads per block
        self.buf_bytes = 16 * 32 * n_b
        self.cpol = (
            2 if nt else 0
        )  # gfx950 buffer_store bits: 0x2 = nt (streaming, write-once output)
        self.rsrc = bo.create_buffer_resource(
            C, max_size=False, num_records_bytes=c_rows * c_cols * 2
        )
        lane = fx.thread_idx.x % 64
        g = lane // 16
        r = lane % 16
        row_b = 32 * n_b
        base = fx.Int32(fx.ptrtoint(lds_base_ptr)) + wave_id * fx.Int32(
            2 * self.buf_bytes
        )
        # write side: lane (g, r) holds columns 4 g .. 4 g + 3 of row r of each 16x16 tile
        self.w_off = [
            base
            + r * fx.Int32(row_b)
            + (((fx.Int32(2 * tj) + g // 2) ^ (r % self.pieces)) * fx.Int32(16))
            + (g % 2) * fx.Int32(8)
            for tj in range_constexpr(n_b)
        ]
        # read side: lane (r2 = lane // pieces, q = lane % pieces) takes piece q of row r2 of each slab
        q = lane % self.pieces
        r2 = lane // self.pieces
        self.r_off = [
            base
            + (r2 + h * self.rows_per_read) * fx.Int32(row_b)
            + ((q ^ (r2 % self.pieces)) * fx.Int32(16))
            for h in range_constexpr(self.slabs)
        ]
        self.st_off = (
            r2 * c_cols + q * 8
        ) * 2  # the per-lane part of the store byte offset

    @property
    def n_thunks(self):
        return self.n_a * (1 + self.slabs)

    def _write(self, c_frag, ti, tj, buf):
        v = c_frag[self.c_idx_fn(ti, tj)]
        rd = self.read
        d0 = _cvt_pk_bf16(rd(v, 0), rd(v, 1))
        d1 = _cvt_pk_bf16(rd(v, 2), rd(v, 3))
        vec = Vec.from_elements([fx.Int32(d0), fx.Int32(d1)], fx.Int32)
        ptr = _llvm.inttoptr(
            _lds_ptr_t(),
            fx.as_ir_value(self.w_off[tj] + fx.Int32(buf * self.buf_bytes)),
        )
        _llvm.StoreOp(fx.as_ir_value(vec), ptr, alignment=8)

    def _read_store(self, base_row, base_col, ti, h, buf):
        from aiter.ops.flydsl.kernels import buffer_ops as bo

        ptr = _llvm.inttoptr(
            _lds_ptr_t(), fx.as_ir_value(self.r_off[h] + fx.Int32(buf * self.buf_bytes))
        )
        vec4 = _ir.VectorType.get([4], fx.Int32.ir_type)
        data = Vec(_llvm.LoadOp(vec4, ptr, alignment=16).result)
        off = (
            (base_row + ti * 16 + h * self.rows_per_read) * self.c_cols + base_col
        ) * 2 + self.st_off
        bo.buffer_store(
            data,
            self.rsrc,
            off,
            offset_is_bytes=True,
            cache_modifier=self.cpol,
            mask=(fx.thread_idx.x % 8 < 6),
        )

    def thunks(self, c_frag, base_row, base_col):
        """n_a (1 + slabs) thunks per quadrant: the blocks through the two buffers -- W0 W1
        R0 W2 R1 ... (a wave's LDS ops run in order, so a buffer's re-write after its reads
        needs no wait); quadrants sharing the buffers must be concatenated, not
        interleaved."""
        order = [("w", 0)]
        for b in range(1, self.n_a):
            order += [("w", b), ("r", b - 1)]
        order.append(("r", self.n_a - 1))
        ts = []
        for kind, ti in order:
            if kind == "w":
                ts.append(
                    lambda ti=ti: [
                        self._write(c_frag, ti, tj, ti % 2) for tj in range(self.n_b)
                    ]
                )
            else:
                for h in range(self.slabs):
                    ts.append(
                        lambda ti=ti, h=h: self._read_store(
                            base_row, base_col, ti, h, ti % 2
                        )
                    )
        return ts

    def store(self, c_frag, base_row, base_col):
        for t in self.thunks(c_frag, base_row, base_col):
            t()
