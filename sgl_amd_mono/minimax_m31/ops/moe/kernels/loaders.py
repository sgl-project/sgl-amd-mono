# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/moe/mxfp4_h6144_i768_e128_top4/common/loaders.py
"""Global -> LDS and LDS -> register loaders, the scale gathers and the SwiGLU of the MXFP4 MoE GEMMs (gfx950)."""

import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T as _T

from ...common.device import (
    _lds_ptr_t,
    _swizzle_128,
    _uniform_i32,
)
from ...common.operands import _issue_load

_N_WAVES = 4


def divmod(a, b):
    """Divmod for DSL values (the builtin rejects them)."""
    return (a // b, a % b)


def _swizzled_col(row, col):
    """The swizzled 128-B-row byte column ``_swizzle_128`` lands (row, col) on."""
    _, c = _swizzle_128(row, col)
    return c


def packed_w4_offset(row, col):
    """Byte offset inside the preshuffled 16-row weight panel."""
    return fx.Int32(
        (row % 16) * 16 + (col // 64) * 1024 + ((col % 64) // 16) * 256 + (col % 16)
    )


def down_offsets(lane, wave, m_base, active, end, bm, bn, row_bytes):
    """Address both halves of the sorted activation and W2 for a down tile.

    Loads from padded rows point just beyond the activation descriptor. They
    return zero while still contributing to the same vector memory count.
    """
    step = _N_WAVES * 8

    def activations(half):
        offsets = []
        col = (lane % 8) * 16
        for start in range(0, bm // 2, step):
            row = lane // 8 + wave * 8 + start
            local = fx.Int32(half * (bm // 2)) + row
            pos = (m_base + local) * fx.Int32(row_bytes) + _swizzled_col(row, col)
            offsets.append((local >= active).select(end, pos))
        return offsets

    def weights(half):
        offsets = []
        col = (lane // 8) * 16
        for start in range(0, bn // 2, step):
            row = lane % 8 + wave * 8 + start
            panel = fx.Int32(half * (bn // 2) + row) // fx.Int32(16)
            offsets.append(
                panel * fx.Int32(row_bytes * 16) + packed_w4_offset(row, col)
            )
        return offsets

    return activations(0), activations(1), weights(0), weights(1)


def _flat_frag(frag):
    return [fx.as_ir_value(x) for t in frag for x in t]


def _unflat_frag(flat, n_tiles, arity=2):
    return [list(flat[arity * i : arity * i + arity]) for i in range(n_tiles)]


def _s2r_thunks(s2r, src, holder, n, pre):
    ts = []
    for i in range(n):
        for ks in range(_FP4_PACK):

            def f(i=i, ks=ks):
                if holder[i] is None:
                    holder[i] = [None, None]
                holder[i][ks] = s2r.load_seg(src, i, ks, preshuffled=pre)

            ts.append(f)
    return ts


def _min(a, b):
    return (a < b).select(a, b)


def _divmod_nonneg(a, b):
    if const_expr(isinstance(b, int) and b > 0 and (b & (b - 1)) == 0):
        sh = b.bit_length() - 1
        return (a >> sh, a & (b - 1)) if const_expr(sh > 0) else (a, 0)
    return divmod(a, b)


_FP4_PACK = 2  # pack_M = pack_N = pack_K = 2


_SCALE_QUARTER_BYTES = 1024  # one gather = 4 blocks = one wave's share of one operand


_SCALE_REGION_BYTES = 2 * _SCALE_QUARTER_BYTES  # all of A (or all of B) for one K-step


_SCALE_SLOT_BYTES = _N_WAVES * _SCALE_QUARTER_BYTES  # 4096


_SCALE_SLOTS = 4


_SCALE_LDS_BYTES = _SCALE_SLOTS * _SCALE_SLOT_BYTES  # 16 KB


_SCALE_A_REGION = 0


_SCALE_B_REGION = _SCALE_REGION_BYTES


class ScaleGatherMoE:
    """One ``buffer_load_dwordx4 ... lds`` per wave per K-step: waves 0 / 1 fetch the A-scale blocks (rows of the
    sorted scale), waves 2 / 3 the B-scale blocks (gate slab + up slab of the expert). A 256-B block = 32 rows x 8
    K-blocks; lane block ``blk = lane // 16`` fetches row group ``G_wave + (blk // 2) * half_groups + blk % 2``: blocks
    0 / 1 belong to LDS half 0 (rows R0 / gate), blocks 2 / 3 to half 1 (rows R1 / up)."""

    def __init__(
        self,
        a_scale,
        b_scale,
        K,
        lane_id,
        wave_id,
        lds_base_ptr,
        a_scale_bytes,
        b_scale_bytes,
        a_wave_groups,
        a_half_groups,
        b_wave_groups,
        b_half_groups,
    ):
        from aiter.ops.flydsl.kernels import buffer_ops as bo

        self.row_i32 = (K // 256) * 64  # i32 per 32-row group (32 rows x K/32 bytes)
        self.wave_id = wave_id
        self.a_rsrc = fx.as_ir_value(
            bo.create_buffer_resource(
                a_scale, max_size=False, num_records_bytes=a_scale_bytes
            )
        )
        self.b_rsrc = fx.as_ir_value(
            bo.create_buffer_resource(
                b_scale, max_size=False, num_records_bytes=b_scale_bytes
            )
        )
        self._blk = lane_id // 16
        self._in16 = lane_id % 16
        self._lds_base = fx.Int32(fx.ptrtoint(lds_base_ptr))
        self._a_wave_groups = a_wave_groups
        self._a_half_groups = a_half_groups
        self._b_wave_groups = b_wave_groups
        self._b_half_groups = b_half_groups

    def set_wave_base(self, a_base_row, b_base_row):
        """``a_base_row``: first sorted row of the m-tile; ``b_base_row``: first W13 row (gate) of the n-tile, both
        multiples of 32."""
        wid = fx.Int32(_rocdl.readfirstlane(_T.i32, fx.as_ir_value(self.wave_id)))
        self._wave_base_s = fx.as_ir_value(
            self._lds_base + wid * fx.Int32(_SCALE_QUARTER_BYTES)
        )
        is_a = wid < fx.Int32(2)
        q = wid % fx.Int32(2)
        g_a = a_base_row // fx.Int32(32) + q * fx.Int32(self._a_wave_groups)
        g_b = b_base_row // fx.Int32(32) + q * fx.Int32(self._b_wave_groups)
        self._G = _uniform_i32(is_a.select(g_a, g_b))
        self._HS = _uniform_i32(
            is_a.select(fx.Int32(self._a_half_groups), fx.Int32(self._b_half_groups))
        )
        self._rsrc = fx.arith.select(is_a, self.a_rsrc, self.b_rsrc)
        self._soff0 = _uniform_i32(fx.Int32(0))

    def gather(self, kstep, slot):
        grp = (
            fx.Int32(self._G) + (self._blk // 2) * fx.Int32(self._HS) + (self._blk % 2)
        )
        i32_off = (
            grp * fx.Int32(self.row_i32)
            + fx.Int32(kstep) * fx.Int32(64)
            + self._in16 * fx.Int32(4)
        )
        voff = fx.as_ir_value(i32_off * fx.Int32(4))  # bytes
        addr = fx.Int32(self._wave_base_s) + fx.Int32(slot) * fx.Int32(
            _SCALE_SLOT_BYTES
        )
        _issue_load(fx.as_ir_value(addr), voff, self._rsrc, self._soff0)


class ScaleLoaderLDS:
    def __init__(self, n_tiles, lane_id, quarter, lds_base_ptr, region_off):
        assert n_tiles % _FP4_PACK == 0
        self.n_groups = n_tiles // _FP4_PACK
        self.lane_id = lane_id
        self._region_base = (
            fx.Int32(fx.ptrtoint(lds_base_ptr))
            + fx.Int32(region_off)
            + quarter * fx.Int32(_SCALE_QUARTER_BYTES)
        )

    def _slot_wave_byte(self, slot):
        return self._region_base + fx.Int32(slot) * fx.Int32(_SCALE_SLOT_BYTES)

    def read_half(self, slot, half):
        L = self.lane_id
        base = self._slot_wave_byte(slot) + fx.Int32((L // 4) * 16 + (L % 4) * 4)
        grp_list = []
        for gi in range_constexpr(self.n_groups):
            blk = half * 2 + gi
            vaddr = base + fx.Int32(blk * 256)
            lds_ptr = _llvm.inttoptr(_lds_ptr_t(), fx.as_ir_value(vaddr))
            load = _llvm.LoadOp(fx.Int32.ir_type, lds_ptr, alignment=4)
            grp_list.append(fx.Int32(load.result))
        return grp_list

    def read(self, slot):
        return self.read_half(slot, 0), self.read_half(slot, 1)


def _permlane16_swap(d_a, d_b):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = _rocdl.permlane16_swap(
        pair_ty, fx.as_ir_value(d_a), fx.as_ir_value(d_b), False, False
    )
    return fx.Int32(_llvm.extractvalue(_T.i32, res, [0])), fx.Int32(
        _llvm.extractvalue(_T.i32, res, [1])
    )
