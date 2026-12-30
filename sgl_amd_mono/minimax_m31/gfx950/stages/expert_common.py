# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Copyright (C) 2025-2026 FlyDSL Project Contributors
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/common/tile_map.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/layout.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/gemm1_a4w4_id_rows.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/common/utils.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/common/loaders.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/i3072/gemm1_prefill_h6144_i3072_persistent.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/a16w4_utils.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/common/epilogue.py
"""Layouts, loaders and epilogues shared by the routed-expert kernels."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .device import (
    _as_f32,
    _bits,
    _global_i32_ptr,
    _issue_load,
    _lds_ptr_t,
    _maxf_nn,
    _raw,
    _swizzle_128,
    _uniform_i32,
    row_stationary_order,
)

# GEMM1's expert-major tile order. Sorted rows come in expert order, so an expert's valid m-blocks are one run
# ``[lo, hi)`` of ``sorted_expert_ids``; its (m, n) tiles are listed together, n-major, so consecutive blocks share the
# W13 slab::
#
#     tile_map[NB_N*lo + n*(hi - lo) + (m - lo)] = m << N_BITS | n  (n < NB_N)
#     tile_map[valid_blocks*NB_N .. grid)        = -1               (idle blocks)
#     tile_map[grid]                              = valid_blocks*NB_N
#
# ``tile_map_grid`` keeps the table's last ``CLAIM_COUNTERS`` entries past every valid one, so they always come out -1:
# the persistent GEMM1s use them as per-XCD claim counters (the others see idle blocks). The routing sorts
# (``moe_sort_count_all``, ``moe_sort_tile_map``, ``moe_sort_scales_all``) and ``scale_sort_tile_map`` write it.

_MAX_BLOCKS = (
    4096  # >= max_sorted / BM: 1409 at 32768 tokens (BM 128) and at 65536 (BM 256)
)
CLAIM_COUNTERS = 8  # one per XCD (fp4)


def tile_map_grid(num_m_blocks: int, I: int) -> int:  # noqa: E741
    """GEMM1's grid for the table: every (m, n) tile of the allocation rounded up to 8 XCDs, plus the
    ``CLAIM_COUNTERS`` spare entries."""
    return (num_m_blocks * (I // 128) + 7) // 8 * 8 + CLAIM_COUNTERS


# The routed experts' MXFP4 values in the layout the W4A4 kernels read: a pure permutation of the checkpoint's bytes,
# within a 16-row block aiter's ``shuffle_weight`` (16, 16). The scales go through
# ``prefill_h6144_i768.Mxfp4PrefillScales.from_row_major``.
#
#   W13  [E, I/16, 2 (gate, up), K/128, klane 4, nlane 16, 16 B]   K = H
#   W2   [E, H/16, I/128, klane 4, nlane 16, 16 B]

TILE_K = 128  # K per 1 KB block of 16 columns


def _shuffle_values(packed: torch.Tensor) -> torch.Tensor:
    """[E, N, K/2] u8 -> [E, N/16, K/128, klane 4, nlane 16, 16 B]."""
    e, n, half_k = packed.shape
    k = half_k * 2
    v = packed.view(e, n // 16, 16, k // TILE_K, 4, 16)  # e nb nl kt kl j
    return v.permute(0, 1, 3, 4, 2, 5).contiguous()


def w13_layout(packed: torch.Tensor) -> torch.Tensor:
    """Gate / up e2m1 codes ``[E, 2I, H/2]`` (gate rows first) -> W13 (module docstring): per gate / up half, then the
    halves interleaved per 16 rows."""
    e, n2, half_k = packed.shape
    inter = n2 // 2
    assert n2 % 32 == 0 and (half_k * 2) % 256 == 0, packed.shape
    w = _shuffle_values(packed.reshape(e * 2, inter, half_k))
    return w.view(e, 2, inter // 16, *w.shape[2:]).transpose(1, 2).contiguous()


def w2_layout(packed: torch.Tensor) -> torch.Tensor:
    """Down e2m1 codes ``[E, H, I/2]`` -> W2 (module docstring)."""
    e, h, half_k = packed.shape
    assert h % 16 == 0 and (half_k * 2) % 256 == 0, packed.shape
    return _shuffle_values(packed)


def router_line_layout(weight: torch.Tensor) -> torch.Tensor:
    """FP32 [128,6144] -> [192,8,2,4,16,4] for contiguous router loads.

    A wave's 64 lanes read 16 bytes each: eight complete 128-byte lines.
    This pure permutation runs once at weight loading, before graph capture.
    """
    assert weight.shape == (128, 6144) and weight.dtype == torch.float32
    return weight.reshape(8, 16, 192, 4, 2, 4).permute(2, 0, 4, 3, 1, 5).contiguous()


# Device helpers shared by more than one moe kernel.


def _fp4(old, a, b, scale, sel):
    """FlyDSL lacks a wrapper for this FP32-to-FP4 intrinsic."""
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.cvt.scalef32.pk.fp4.f32",
            [
                _raw_value(old),
                _raw_value(a),
                _raw_value(b),
                _raw_value(scale),
                _raw_value(fx.Int32(sel)),
            ],
            [],
            [],
        )
    )


def _hold(xs):
    """Keep the required inline-MFMA latency before any accumulator reads."""
    if len(xs) == 1:  # one output cannot be an LLVM inline-asm struct
        return [
            llvm.inline_asm(
                T.vec(4, T.f32),
                [_raw_value(xs[0])],
                "s_nop 7\ns_nop 7\ns_nop 7",
                "=a,0",
                has_side_effects=True,
            )
        ]
    ty = _ir.Type.parse(
        "!llvm.struct<(" + ", ".join(["vector<4xf32>"] * len(xs)) + ")>"
    )
    cons = ",".join(["=a"] * len(xs) + [str(i) for i in range(len(xs))])
    v = llvm.inline_asm(
        ty,
        [_raw_value(x) for x in xs],
        "s_nop 7\ns_nop 7\ns_nop 7",
        cons,
        has_side_effects=True,
    )
    return [llvm.extractvalue(T.vec(4, T.f32), v, [i]) for i in range(len(xs))]


def _lds_ptr(base, off):
    """Byte-address the aligned LDS exchange and transpose regions."""
    return llvm.inttoptr(
        _ir.Type.parse("!llvm.ptr<3>"), _raw_value(fx.Int64(base + off))
    )


def _load8_cm(rsrc, off, soff, plane=16, cm=0):
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    lo = Vec(
        bo.buffer_load(
            rsrc,
            off,
            vec_width=4,
            dtype=fx.Int32,
            soffset_bytes=soff,
            cache_modifier=cm,
        )
    )
    hi = Vec(
        bo.buffer_load(
            rsrc,
            off + plane,
            vec_width=4,
            dtype=fx.Int32,
            soffset_bytes=soff,
            cache_modifier=cm,
        )
    )
    return Vec.from_elements(
        [lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32
    )


def _mfma(a, b, acc, sa, sb, b_byte, transpose=False, *, fp8=False):
    """Scaled MFMA into AGPRs. Both operands use FP4 or both use FP8."""
    ty = T.vec(4, T.f32)
    fmt = 0 if fp8 else 4
    a_byte = 0
    if transpose:
        a, b, sa, sb = b, a, sb, sa
        a_byte, b_byte = b_byte, 0
    asm = (
        f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, {'$0' if acc is not None else '0'}, $3, $4 "
        f"op_sel:[{a_byte % 2},{b_byte % 2},0] op_sel_hi:[{a_byte // 2},{b_byte // 2},0] cbsz:{fmt} blgp:{fmt}"
    )
    ops = [_raw_value(a), _raw_value(b), _raw_value(sa), _raw_value(sb)]
    cons = "=a,v,v,v,v"
    if acc is not None:
        ops.append(_raw_value(acc))
        cons += ",0"
    return llvm.inline_asm(ty, ops, asm, cons, has_side_effects=True)


def _raw_value(x):
    """Unwrap only at LLVM intrinsic and inline-assembly boundaries."""
    return x.ir_value() if hasattr(x, "ir_value") else x


def _swiglu(g, u):
    """SwiGLU-OAI in fp32: g <= 7, -7 <= u <= 7, g * sigmoid(1.702 g) * (u + 1), the sigmoid by exp2 + rcp."""
    g = (g < fx.Float32(7)).select(g, fx.Float32(7))
    u = (u < fx.Float32(7)).select(u, fx.Float32(7))
    u = (u > fx.Float32(-7)).select(u, fx.Float32(-7))
    t = (g * fx.Float32(1.702)) * fx.Float32(-1.4426950408889634)
    e = fx.Float32(fx.rocdl.exp2(T.f32, _raw_value(t)))
    r = fx.Float32(fx.rocdl.rcp(T.f32, _raw_value(fx.Float32(1) + e)))
    return (g * r) * (u + fx.Float32(1))


def _ubfe8(word, shift_bits):
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.ubfe.i32",
            [
                _raw_value(fx.Int32(word)),
                _raw_value(fx.Int32(shift_bits)),
                _raw_value(fx.Int32(8)),
            ],
            [],
            [],
        )
    )


# Kernarg preload hints, raw-pointer and LDS-atomic helpers and the DPP wave scan.


def _lds_atomic_add_i32(ptr, value):
    """``old = *ptr; *ptr += value`` on an LDS i32 pointer (workgroup scope), returns ``old``; fx has no atomic
    wrapper, so this is a raw LLVM op."""
    return fx.Int32(
        llvm.AtomicRMWOp(
            llvm.AtomicBinOp.add,
            ptr.llvm_ptr,
            fx.Int32(value).ir_value(),
            llvm.AtomicOrdering.monotonic,
            syncscope="workgroup",
            alignment=4,
        ).result
    )


def _global_i32_at(addr_i64, idx):
    return _global_i32_ptr(addr_i64)[idx]


_WAVE_SCAN_DPP = (
    (0x111, 0xF, True),
    (0x112, 0xF, True),
    (0x114, 0xF, True),
    (0x118, 0xF, True),
    (0x142, 0xA, False),
    (0x143, 0xC, False),
)


def wave_incl_scan_i32(x):
    """Inclusive prefix sum of an i32 over the 64 lanes of a wave (DPP, no LDS)."""
    from flydsl._mlir.dialects import rocdl as _rocdl_ops

    zero = _raw(fx.Int32(0))
    for ctrl, row_mask, bound in _WAVE_SCAN_DPP:
        t = _rocdl_ops.update_dpp(T.i32, zero, _raw(x), ctrl, row_mask, 0xF, bound)
        x = x + fx.Int32(t)
    return x


# Global -> LDS and LDS -> register loaders, the scale gathers and the SwiGLU of the MXFP4 MoE GEMMs (gfx950).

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
        wid = fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(self.wave_id)))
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
            lds_ptr = llvm.inttoptr(_lds_ptr_t(), fx.as_ir_value(vaddr))
            load = llvm.LoadOp(fx.Int32.ir_type, lds_ptr, alignment=4)
            grp_list.append(fx.Int32(load.result))
        return grp_list

    def read(self, slot):
        return self.read_half(slot, 0), self.read_half(slot, 1)


def _permlane16_swap(d_a, d_b):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = rocdl.permlane16_swap(
        pair_ty, fx.as_ir_value(d_a), fx.as_ir_value(d_b), False, False
    )
    return fx.Int32(llvm.extractvalue(T.i32, res, [0])), fx.Int32(
        llvm.extractvalue(T.i32, res, [1])
    )


# Scaled MXFP4 tile math, work assignment and SwiGLU for MiniMax experts.

SWIGLU_ALPHA = 1.702
SWIGLU_LIMIT = 7.0

BLOCK_K = 128  # K per pipeline step (128 B per row)


def _fmed3(a, b, c):
    """v_med3_f32 (rocdl.fmed3): the exact median of finite inputs, so max(min(u, lim), -lim) in one op."""
    return fx.Float32(
        rocdl.fmed3(T.f32, *[fx.as_ir_value(fx.Float32(v)) for v in (a, b, c)])
    )


def _fmax3_abs(a, b, c):
    """Max of 3 absolute values by v_max3_f32 with |.| source modifiers (asm: the MLIR bridge lacks amdgcn.fmax3)."""
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [fx.as_ir_value(fx.Float32(v)) for v in (a, b, c)],
            "v_max3_f32 $0, |$1|, |$2|, |$3|",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


# The MFMAs are inline asm, so LLVM's hazard recognizer misses the XDL write -> v_accvgpr_read hazard and may copy a
# final accumulator out of the AGPRs before its last MFMA wrote it (BLOCK_M 256 with VGPR spills lost the last
# K-step). The last step hands each group's accumulators to the epilogue through ``Mfma16x16x128Fp4.hold`` only after
# the next group's 16 MFMAs (the last group after these wait states: 24 cover a 16x16x128 fp8 MFMA).
_MFMA_RESULT_WAIT = "s_nop 7\n s_nop 7\n s_nop 7"


class Mfma16x16x128Fp4:
    """e2m1 x e2m1 16x16x128 scaled MFMAs (``cbsz:4 blgp:4``, 4-VGPR operands): two per tile pair and 128-B step, on
    half h of the fragments (``a[i][h]``) with scale byte (row half, h); every pair's half 0 goes first, then half 1, so
    a pair's two dependent accumulates are a whole quadrant of MFMAs apart."""

    def __init__(self, n_tiles_a, n_tiles_b):
        assert n_tiles_a % 2 == 0
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        self.res_ty = Vec.make_type(4, fx.Float32)

    def idx(self, i, j):
        return i * self.n_tiles_b + j

    def _order(self):
        order = []
        j0s = list(range(0, self.n_tiles_b, 2))
        for n, i0 in enumerate(range(0, self.n_tiles_a, 2)):
            for j0 in reversed(j0s) if n % 2 else j0s:
                order += [(i0 + di, j0 + dj) for di in range(2) for dj in range(2)]
        return order

    def hold(self, c, wait=""):
        """``c`` through a side-effecting asm that ties each AGPR quad in place (``wait``: asm run first, e.g. wait
        states), so reads of the results cannot move above this point of the MFMA stream."""
        if wait:
            llvm.inline_asm(None, [], wait, "", has_side_effects=True)
        return [
            llvm.inline_asm(
                self.res_ty, [fx.as_ir_value(v)], "", "=a,0", has_side_effects=True
            )
            for v in c
        ]

    def call(
        self,
        a,
        b,
        c,
        sa,
        sb,
        gu,
        k2,
        interleave=None,
        zero_acc=False,
        sb_index=None,
    ):
        if sb_index is None:
            sb_index = lambda j, gu: (j, gu)  # noqa: E731
        thunks = list(interleave) if interleave else []
        order = self._order()
        seq = [(h, i, j) for h in range(2) for (i, j) in order]
        n_mfma = len(seq)
        by_slot: dict[int, list] = {}
        for t, th in enumerate(thunks):
            by_slot.setdefault((t * n_mfma) // len(thunks), []).append(th)
        for m, (h, i, j) in enumerate(seq):
            acc = None if (zero_acc and h == 0) else c[self.idx(i, j)]
            sbj, sbb = sb_index(j, gu)
            c[self.idx(i, j)] = self._mfma4(
                a[i][h], b[j][h], acc, sa[i // 2], sb[sbj], i % 2, sbb, h
            )
            for th in by_slot.get(m, ()):
                th()
        for m in range(n_mfma, n_mfma + len(thunks) + 1):
            for th in by_slot.get(m, ()):
                th()
        return c

    def _mfma4(self, a_op, b_op, acc, sa_v, sb_v, ia, jb, h):
        a_op, b_op = b_op, a_op
        sa_v, sb_v = sb_v, sa_v
        ia, jb = jb, ia
        src2 = "$0" if acc is not None else "0"
        asm = (
            f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, {src2}, $3, $4 "
            f"op_sel:[{ia},{jb},0] op_sel_hi:[{h},{h},0] cbsz:4 blgp:4"
        )
        ops = [
            fx.as_ir_value(a_op),
            fx.as_ir_value(b_op),
            fx.as_ir_value(sa_v),
            fx.as_ir_value(sb_v),
        ]
        cons = "=a,v,v,v,v"
        if acc is not None:
            ops.append(fx.as_ir_value(acc))
            cons += ",0"
        return llvm.inline_asm(self.res_ty, ops, asm, cons, has_side_effects=True)


class MfmaRowStationaryFp4(Mfma16x16x128Fp4):
    """``Mfma16x16x128Fp4`` issuing each half's quadrant row by row."""

    def _order(self):
        return row_stationary_order(self.n_tiles_a, self.n_tiles_b)


def _cvt_pk_fp4(old, a, b, scale_f32, sel):
    """v_cvt_scalef32_pk_fp4_f32: two f32 / scale -> 2 e2m1 into byte ``sel``."""
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.cvt.scalef32.pk.fp4.f32",
            [
                fx.as_ir_value(old),
                fx.as_ir_value(a),
                fx.as_ir_value(b),
                fx.as_ir_value(scale_f32),
                fx.as_ir_value(fx.Int32(sel)),
            ],
            [],
            [],
        )
    )


def _fmin_nn(a, b):
    """v_min_f32 with nnan: the select-based clamp lowers to minnum on a canonicalized input (one more ``v_max x, x``
    per value); an MFMA accumulator holds no signalling NaN, so the value is the same."""
    fm = _ir.Attribute.parse("#arith.fastmath<nnan>")
    return fx.Float32(
        _arith.MinNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=fm).result
    )


def _swiglu_oai_x4(gs, us):
    """``reference.swiglu_oai`` on four values: g clamped above (``_fmin_nn``), u both sides, t = (g * alpha) *
    (-log2 e) (one folded multiply changes the last bit), sigmoid = rcp(1 + exp2(t)), g * sig * (u + 1); the multiplies
    and adds as v_pk_mul_f32 / v_pk_add_f32 on two pairs, the two pairs interleaved in program order so a v_exp / v_rcp
    sits next to the other pair's work, not right after the packed op that produces its input (gfx950 puts a wait state
    between them)."""
    lim = fx.Float32(SWIGLU_LIMIT)
    nlim = fx.Float32(-SWIGLU_LIMIT)
    g = [
        Vec.from_elements(
            [_fmin_nn(gs[2 * q], lim), _fmin_nn(gs[2 * q + 1], lim)], fx.Float32
        )
        for q in range(2)
    ]
    u = [
        Vec.from_elements(
            [_fmed3(us[2 * q], nlim, lim), _fmed3(us[2 * q + 1], nlim, lim)], fx.Float32
        )
        for q in range(2)
    ]
    t = [g[q] * fx.Float32(SWIGLU_ALPHA) for q in range(2)]
    t = [t[q] * fx.Float32(-1.4426950408889634) for q in range(2)]
    e = [
        fx.Float32(rocdl.exp2(T.f32, fx.as_ir_value(fx.Float32(t[q][k]))))
        for k in range(2)
        for q in range(2)
    ]  # order e00 e10 e01 e11
    d = [
        Vec.from_elements([e[q], e[2 + q]], fx.Float32) + fx.Float32(1.0)
        for q in range(2)
    ]
    r = [
        fx.Float32(rocdl.rcp(T.f32, fx.as_ir_value(fx.Float32(d[q][k]))))
        for k in range(2)
        for q in range(2)
    ]
    u1 = [u[q] + fx.Float32(1.0) for q in range(2)]
    gs_ = [g[q] * Vec.from_elements([r[q], r[2 + q]], fx.Float32) for q in range(2)]
    h = [gs_[q] * u1[q] for q in range(2)]
    return [fx.Float32(h[q][k]) for q in range(2) for k in range(2)]


def _permlane32_swap(d_a, d_b):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = rocdl.permlane32_swap(
        pair_ty, fx.as_ir_value(d_a), fx.as_ir_value(d_b), False, False
    )
    return fx.Int32(llvm.extractvalue(T.i32, res, [0])), fx.Int32(
        llvm.extractvalue(T.i32, res, [1])
    )


def _e8m0_even_e2m1(amax):
    """Quark FP4 even scale of a nonnegative f32 amax, exponent byte >= 1: exponent(amax + half an e2m1 mantissa ulp,
    0x200000) - 2, the subtraction folded into the bias (a signed shift for tiny inputs)."""
    t = (_bits(amax) - fx.Int32(0xE00000)) >> 23
    return (t > fx.Int32(1)).select(t, fx.Int32(1))


def _e8m0_pair(amax_a, amax_b):
    """The e8m0 of two row tiles (ti 2 tp, 2 tp + 1) from their per-lane amaxes: a permlane16 swap of a with b puts rows
    (0, 1) / (2, 3) of each side by side, a permlane32 swap of that with a copy gives a in rows 0 / 2 and b in
    rows 1 / 3, one e8m0 per lane covers both tiles, and a permlane16 swap of it with a copy broadcasts each tile's
    to all rows. Per tile the same max over the same 4 lanes (l, l ^ 16, l ^ 32, l ^ 48) as two shuffle_xor steps
    (max is exact and order-free)."""
    x, y = _permlane16_swap(_bits(amax_a), _bits(amax_b))
    m = _maxf_nn(_as_f32(x), _as_f32(y))
    x, y = _permlane32_swap(_bits(m), _bits(m))
    e = _e8m0_even_e2m1(_maxf_nn(_as_f32(x), _as_f32(y)))
    return _permlane16_swap(e, e)


N_XCDS = 8
# the per-XCD claim counters: the tile map table's last entries
assert CLAIM_COUNTERS >= N_XCDS


def _cu_count() -> int:
    import torch

    return torch.cuda.get_device_properties(
        torch.accelerator.current_device_index()
    ).multi_processor_count


def _buffer_atomic_add(rsrc, voffset_bytes, value):
    """``old = rsrc[voffset]; rsrc[voffset] += value`` (i32, per lane; lanes with an out-of-range offset do nothing and
    return 0)."""
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.raw.ptr.buffer.atomic.add.i32",
            [
                fx.as_ir_value(fx.Int32(value)),
                fx.as_ir_value(rsrc),
                fx.as_ir_value(fx.Int32(voffset_bytes)),
                fx.as_ir_value(fx.Int32(0)),
                fx.as_ir_value(fx.Int32(0)),
            ],
            [],
            [],
        )
    )


def interleave_w13_scales(w13_scale_shuffled: torch.Tensor) -> torch.Tensor:
    """Aiter's e8m0_shuffle'd W13 scales [E, 2I, H/32] (gate rows, then up rows) -> the gate/up-interleaved shuffle
    GEMM1 reads (the MXFP8 chain's layout)."""
    from ..launch import shuffle_scale

    e, n, k32 = w13_scale_shuffled.shape
    t = w13_scale_shuffled.reshape(e * n // 32, k32 // 8, 4, 16, 2, 2)
    raw = t.permute(0, 5, 3, 1, 4, 2).reshape(e, n, k32)  # row-major again
    return shuffle_scale(
        raw.reshape(e * n, k32), e, is_guinterleave=True, gate_up=True
    ).view(torch.uint8)


# Helpers of the MXFP4 MoE GEMMs: raw pointers, the agent-scope ready counters that order a fused GEMM1 -> GEMM2
# launch, and the inline-sort routing table.

# cache policy bit SC1 (device scope: write-through stores) and the bytes between two m-blocks' counters (ready
# count, then consumer count): each block in its own 256 B line, so the polls of waiting tiles spread over channels
SC1 = 16
READY_STRIDE = 256


def _global_atomic_agent(op, addr_i64, value):
    ptr = _global_i32_ptr(addr_i64)
    return fx.Int32(
        llvm.AtomicRMWOp(
            op,
            ptr.llvm_ptr,
            fx.Int32(value).ir_value(),
            llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        ).result
    )


def _global_load_agent(addr_i64):
    """Read-only monotonic device-scope load on global i32 (no L2 atomic RMW contention during spin)."""
    ptr = _global_i32_ptr(addr_i64)
    return fx.Int32(
        llvm.LoadOp(
            T.i32,
            ptr.llvm_ptr,
            alignment=4,
            ordering=llvm.AtomicOrdering.monotonic,
            syncscope="agent",
        ).result
    )


def global_atomic_add_agent(addr_i64, value):
    """``old = *addr; *addr += value`` on a global i32, device (agent) scope, relaxed."""
    return _global_atomic_agent(llvm.AtomicBinOp.add, addr_i64, value)


def _wait_for_gemm1(addr, need, got):
    """Keep both counters available for the producer and last consumer.

    These are intra-grid waits, so no peer rank needs an IPC error flag.
    A missing producer must terminate the kernel before a row is consumed.
    """
    from .device import wait_local

    def load():
        return _global_load_agent(addr)

    def pending(value):
        return value < need

    wait_local(load, pending, first=got)


@flyc.jit
def wait_ready(addr, need, consumers):
    """A fused launch's GEMM2 tile: thread 0 spins until the m-block's ready count at ``addr`` reaches ``need`` (every
    GEMM1 tile of the block stored its rows), then counts itself at ``addr + 4``; the block's last consumer resets
    both words to 0 for the next call (every consumer has passed its wait by then, and no GEMM1 tile of the block is
    left). The workgroup waits at a barrier. No acquire fence: the rows were stored write-through and no load of this
    launch touched their lines before the wait; an agent acquire (``buffer_inv sc1``) per tile cost +13 us at 8 tokens
    and +76 us at 32 (it invalidates the XCD's L2 each time)."""
    if fx.thread_idx.x == 0:
        got = _global_load_agent(addr)
        _wait_for_gemm1(addr, need, got)
        old = global_atomic_add_agent(addr + fx.Int64(4), 1)
        if old == consumers - 1:
            _global_atomic_agent(llvm.AtomicBinOp.xchg, addr, 0)
            _global_atomic_agent(llvm.AtomicBinOp.xchg, addr + fx.Int64(4), 0)
    gpu.barrier()


def poll_ready(addr, cpol=SC1):
    """Thread 0's first read of a ready counter (device scope; the other lanes' out-of-range offset drops theirs),
    issued early so its latency overlaps the work item's setup; ``wait_ready_from`` consumes the value."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    rsrc = bo.create_buffer_resource_from_addr(addr, num_records_bytes=8)
    off = (fx.thread_idx.x == 0).select(fx.Int32(0), fx.Int32(0x7FFFFFF0))
    return fx.Int32(
        bo.buffer_load(rsrc, off, vec_width=1, dtype=fx.Int32, cache_modifier=cpol)
    )


@flyc.jit
def wait_ready_from(addr, need, consumers, got):
    """``wait_ready`` whose first poll ``got`` (``poll_ready``) was issued earlier."""
    if fx.thread_idx.x == 0:
        _wait_for_gemm1(addr, need, got)
        old = global_atomic_add_agent(addr + fx.Int64(4), 1)
        if old == consumers - 1:
            _global_atomic_agent(llvm.AtomicBinOp.xchg, addr, 0)
            _global_atomic_agent(llvm.AtomicBinOp.xchg, addr + fx.Int64(4), 0)
    gpu.barrier()


def inline_sort_table(
    arg_topk, i32_ntok, TOPK, p_i32, lane, tab, max_pairs=64, bm=16, multi_block=False
):
    """Inline sort: each block builds its own sorted-ids table from ``topk_ids`` with a wave ballot, no sort kernel.

    Routing pair q = token * TOPK + slot (row-major topk_ids). Block p owns expert e = topk_ids[p] iff p is the first
    pair with that expert; its rows are all pairs with expert e, in pair order (n_tokens <= bm: one m-block per
    expert). ``tab`` (i32 LDS, ``bm + 1`` entries) holds token | slot << 24 per row, token = n_tokens for padding rows
    (the sort's rows for this block); non-matching pairs are parked in slot ``bm``. Returns (expert id, owner, row
    count, build_table); non-owner blocks (duplicate experts) must exit. Pairs are scanned 64 per wave pass;
    ``max_pairs`` (``inline_sort_max_pairs``) sets the number of passes.

    ``multi_block`` (n_tokens > bm, trace-time): an expert can have more than ``bm`` rows. Block p owns iff the rank r
    of pair p among its expert's pairs is a multiple of ``bm``, and its rows are that expert's ranks r .. r + bm - 1.
    """
    n_chunks = (int(max_pairs) + 63) // 64
    n_pairs = i32_ntok * fx.Int32(TOPK)
    last = n_pairs - fx.Int32(1)
    p_lane = p_i32 % fx.Int32(64)
    p_chunk = p_i32 // fx.Int32(64)
    qs, pvs = [], []
    for c in range_constexpr(n_chunks):
        q = lane + fx.Int32(c * 64)
        idx = fx.Int32(arith.minsi(_raw(q), _raw(last)))
        v = fx.Int32(_global_i32_at(arg_topk, idx))
        qs.append(q)
        pvs.append((q < n_pairs).select(v, fx.Int32(-1)))
    # my expert = value of pair p (uniform)
    e = fx.Int32(rocdl.readlane(T.i32, _raw(pvs[0]), _raw(p_lane)))
    for c in range_constexpr(1, n_chunks):
        e_c = fx.Int32(rocdl.readlane(T.i32, _raw(pvs[c]), _raw(p_lane)))
        e = (p_chunk == fx.Int32(c)).select(e_c, e)
    base = fx.Int32(0)
    rank_p = fx.Int32(0)
    slots, fuseds, ranks, matches = [], [], [], []
    for c in range_constexpr(n_chunks):
        is_match = pvs[c] == e
        mask = rocdl.ballot(T.i64, _raw(is_match))
        mask_lo = arith.trunci(T.i32, mask)
        mask_hi = arith.trunci(T.i32, arith.shrui(mask, arith.constant(32, type=T.i64)))
        below = fx.Int32(
            rocdl.mbcnt_hi(
                T.i32, mask_hi, rocdl.mbcnt_lo(T.i32, mask_lo, _raw(fx.Int32(0)))
            )
        )
        rank = base + below  # row of pair q among this expert's pairs (pair order)
        fuseds.append(
            (qs[c] // fx.Int32(TOPK)) | ((qs[c] % fx.Int32(TOPK)) << fx.Int32(24))
        )
        if multi_block:
            ranks.append(rank)
            matches.append(is_match)
        else:
            slots.append(is_match.select(rank, fx.Int32(bm)))  # non-matching -> slot bm
        r_p = fx.Int32(rocdl.readlane(T.i32, _raw(rank), _raw(p_lane)))
        rank_p = (p_chunk == fx.Int32(c)).select(r_p, rank_p)
        # matches so far = rank at lane 63 + lane 63's own match bit
        tot = rank + is_match.select(fx.Int32(1), fx.Int32(0))
        base = fx.Int32(rocdl.readlane(T.i32, _raw(tot), _raw(fx.Int32(63))))
    if multi_block:
        # block p: ranks rank_p .. rank_p+bm-1 of its expert; other pairs -> slot bm
        owner = (rank_p % fx.Int32(bm)) == fx.Int32(0)
        for c in range_constexpr(n_chunks):
            rel = ranks[c] - rank_p
            mine = matches[c] & (rel >= fx.Int32(0)) & (rel < fx.Int32(bm))
            slots.append(mine.select(rel, fx.Int32(bm)))
    else:
        owner = rank_p == fx.Int32(0)

    def build_table():
        # padding sentinel in every row slot first (0..31 covers bm <= 32), then the rows
        tab[lane % 32] = i32_ntok
        gpu.barrier()
        for c in range_constexpr(n_chunks):
            tab[slots[c]] = fuseds[c]
        gpu.barrier()

    # the kernel calls build_table() under `if owner:` (a uniform scf.if), so duplicate-expert blocks leave after the
    # loads and ballots without the two barriers
    return e, owner, base, build_table


# LDS vector access, bf16 / e4m3 packing and the nnan max of the MoE GEMM epilogues.

_NUM_XCDS = 8


def _lds_ptr_at(addr_i32):
    return llvm.inttoptr(_lds_ptr_t(), fx.as_ir_value(addr_i32))


def _lds_load_vec(addr_i32, n):
    ty = _ir.VectorType.get([n], T.i32)
    return llvm.LoadOp(ty, _lds_ptr_at(addr_i32), alignment=4 * n).result


def _lds_store_vec(vec, addr_i32, n):
    llvm.StoreOp(vec, _lds_ptr_at(addr_i32), alignment=4 * n)


def _bf16x2(a, b):
    """Two f32 -> one i32 of two bf16 (RNE, v_cvt_pk_bf16_f32: the same rounding as ``arith.truncf``)."""
    return Vec.from_elements([a, b], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]


def _v2i32(a, b):
    return Vec.from_elements([a, b], fx.Int32).ir_value()


_STORE_CPOL = 0x2
