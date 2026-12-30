# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Copyright (c) 2025 FlyDSL Project Contributors
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/gemm/mxfp8_gateup_swiglu_n6144_k6144_i3072/gateup_swiglu_bf16.py
#   amd_kernels/gemm/mxfp8_common/mxfp8_gemm_4wave.py
#   amd_kernels/gemm/mxfp8_common/mxfp8_gemm_decode.py
#   amd_kernels/gemm/mxfp8_common/mxfp8_quant.py
#   amd_kernels/gemm/mxfp8_n6144_k4096/prefill_256x192_one_tile.py
#   amd_kernels/gemm/mxfp8_n6144_k8192/prefill_256x192_split2.py
#   amd_kernels/gemm/mxfp8_n6144_k2048/tile_128x192.py
#   amd_kernels/gemm/mxfp8_n6144_k2048/decode_astage.py
#   amd_kernels/gemm/mxfp8_common/mxfp8_gemm_kernel.py
#   amd_kernels/gemm/mxfp8_common/mxfp8_gemm_staged.py
# Adapted from ROCm/aiter revision 1e2e3a5 (PR #4254):
# https://github.com/ROCm/aiter/blob/1e2e3a5/aiter/ops/flydsl/kernels/mxscale_preshuffle.py
# (its MXFP8 x MXFP8, batch-1, per-32-scale case; the MXFP4 / MXFP6 operands, the strided batches and the block
# scales are left out).
"""MXFP8 and BF16 matrix products with a BF16 or MXFP8 result, dense and from sparse-attention output."""

import functools
from functools import partial

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly, llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import (
    BFloat16,
    Constexpr,
    Float8E4M3FN,
    Float16,
    Float32,
    Int8,
    Int32,
    T,
)
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common import atomics
from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from .compiled import PRELOAD_HINTS
from .device import (
    G2SLoader,
    S2RLoader,
    _acc_read,
    _amax_bf16,
    _Buf,
    _ceildiv,
    _cvt_pk_bf16,
    _divmod_nonneg,
    _e8m0_bf16,
    _g2s_thunks,
    _global_swizzle,
    _i32_max,
    _issue_load,
    _lds_ptr_t,
    _pack8,
    _pack8_dwords,
    _quant_bf16,
    _raw,
    _riffle,
    _uniform_i32,
    row_stationary_order,
    wait_barrier,
)

SOURCES = kernel_sources(__name__)


# Device helpers shared by more than one gemm kernel.

# VGPRs the kernel may hold at once. An MFMA operand is 8 contiguous VGPRs, so the register
# allocator runs out well before all 256 are live (measured: clean at 199 live, parking
# operands in AGPRs at 202). A parked operand is copied back with v_accvgpr_read right
# before its MFMA and races the AGPR write: wrong sums, some of them only now and then.
VGPR_BUDGET = 192


def _addr(t):
    """A tensor argument's device address (in a launch body)."""
    return fx.Int64(fx.ptrtoint(fx.get_iter(t)))


def _lds_ptr(byte_addr):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(byte_addr)))


def _lookahead(SW, RT, NI, RP, CP, a_vgprs=8, reserve=0, fold=1):
    """(W steps, A blocks) issued ahead of the MFMAs: the longest common horizon whose
    registers fit. Held at once: the operands in flight plus the one in use of each
    queue (8 VGPRs per 128-K operand), a scale dword per 32-row / 32-column group for
    every other W step, and the per-lane offset vector of every row / column tile.
    An A block is one (step, row tile) pair, or ``fold`` steps of the folded bf16 mode."""
    budget = VGPR_BUDGET - (RT + NI) - reserve
    best = None
    for la_a in range(1, SW * RT // fold + 1):
        la_w = min(SW, -(-la_a * fold // RT))
        regs = a_vgprs * (la_a + 1) + 8 * NI * (la_w + 1) + (CP + RP) * (la_w // 2 + 2)
        if regs > budget:
            break
        best = (la_w, la_a)
    assert best is not None, f"RT {RT} x NI {NI} leaves no VGPRs for the operands"
    return best


def _mfma(w_op, a_op, acc, sw, sa, jw, ia, k2):
    """One scaled 16x16x128 fp8 MFMA, accumulator pinned in AGPR (``=a`` / tied ``0``).
    Operand order (W, A): lane (q, r) accumulates out[row r, columns 4q .. 4q+3].
    Scale byte of a dword = op_sel + 2 * op_sel_hi (16-row / 16-col half, 128-K half)."""
    src2 = "$0" if acc is not None else "0"
    asm = (
        f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, {src2}, $3, $4 "
        f"op_sel:[{jw},{ia},0] op_sel_hi:[{k2},{k2},0] cbsz:0 blgp:0"
    )
    ops = [
        fx.as_ir_value(w_op),
        fx.as_ir_value(a_op),
        fx.as_ir_value(sw),
        fx.as_ir_value(sa),
    ]
    cons = "=a,v,v,v,v"
    if acc is not None:
        ops.append(fx.as_ir_value(acc))
        cons += ",0"
    return llvm.inline_asm(
        Vec.make_type(4, fx.Float32), ops, asm, cons, has_side_effects=True
    )


def _pin_accumulators(values):
    """Route the accumulators through an inline asm that outputs them again (tied
    ``=a`` / ``0``) with the XDL wait states inside: the reads that follow depend on
    this fence and cannot be hoisted right behind the last inline-asm MFMA (the
    compiler sees no hazard through the asm; without it the last MFMA of a wave was
    missing from half of each accumulator)."""
    one = len(values) == 1  # an inline asm with one output returns it bare
    ty = ir.Type.parse(
        "vector<4xf32>"
        if one
        else "!llvm.struct<(" + ", ".join(["vector<4xf32>"] * len(values)) + ")>"
    )
    constraints = ",".join(["=a"] * len(values) + [str(i) for i in range(len(values))])
    r = llvm.inline_asm(
        ty,
        [_raw(v) for v in values],
        "s_nop 15\ns_nop 15",
        constraints,
        has_side_effects=True,
    )
    if one:
        return [r]
    return [llvm.extractvalue(T.vec(4, T.f32), r, [i]) for i in range(len(values))]


def _row_shl(vals, n):
    """Each lane takes the value of lane + n of its 16-lane row (v_mov_b32 dpp row_shl;
    the last n lanes of a row get 0)."""
    zero = _raw(fx.Int32(0))
    return [
        fx.Int32(
            fx.rocdl.update_dpp(
                T.i32, zero, _raw(fx.Int32(v)), 0x100 + n, 0xF, 0xF, True
            )
        )
        for v in vals
    ]


def _sb():
    fx.rocdl.sched_barrier(0)


def _swap16(v):
    """(even-row value, odd-row value) of this lane's 16-lane row pair (klane q, q ^ 1)."""
    pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    raw = _raw(fx.Int32(v))
    res = fx.rocdl.permlane16_swap(pair_ty, raw, raw, False, False)
    return fx.Int32(llvm.extractvalue(T.i32, res, [0])), fx.Int32(
        llvm.extractvalue(T.i32, res, [1])
    )


def _swap32(v):
    """(low-half value, high-half value): the values of klanes 0/1 and 2/3."""
    pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    raw = _raw(fx.Int32(v))
    res = fx.rocdl.permlane32_swap(pair_ty, raw, raw, False, False)
    return fx.Int32(llvm.extractvalue(T.i32, res, [0])), fx.Int32(
        llvm.extractvalue(T.i32, res, [1])
    )


def ring_depth(mt: int) -> int:
    """Ring slots that fit the 160 KB LDS (one slot = (14 + mt) x 2 KB)."""
    return 4 if mt <= 6 else 3


def head_loader(lds_base, ring, slot_bytes):
    """Build the 16-byte LDS load shared by the BF16 and MXFP8 output heads."""

    def issue(rs, dst, src, b, soff, aux):
        addr = fx.rocdl.readfirstlane(T.i32, lds_base + (b % ring) * slot_bytes + dst)
        _rocdl_ops.raw_ptr_buffer_load_async_lds(
            rs,
            _lds_ptr(fx.Int32(addr)),
            fx.Int32(16).ir_value(),
            fx.Int32(src).ir_value(),
            fx.Int32(soff).ir_value(),
            fx.Int32(0).ir_value(),
            aux=aux,
        )

    return issue


# 4-wave MXFP8 GEMM for gfx950: C[M, N] = A[M, K] @ W[N, K]^T with per-32 e8m0 scales on
# both operands (the scaled MFMA applies them), bf16 out.
#
# The structure of FlyDSL's ``fp4_gemm_4wave`` (HipKittens' 4-wave layout): a workgroup of
# 4 waves computes a 256x256 tile, each wave a 2x2 of 64x64 quadrants (c00 / c01 / c10 /
# c11) as 4x4 tiles of ``v_mfma_scale_f32_16x16x128_f8f6f4``; A and W go through 8 LDS
# buffers (cur / next x two 128-row halves x A / W, 16 KB each) filled by
# ``buffer_load ... lds`` two K-steps ahead, the LDS reads and the global loads of the next
# step interleaved between the MFMAs of this one. Compared with the 8-wave (2x4) staged
# kernel a wave reads half the LDS bytes per MFMA (A 16 KB + W 16 KB for 64 MFMAs).
#
# MXFP8 specifics: a K-step is 128 K = 128 bytes per row (one MFMA K-block), which is half
# a 256-K scale block; the scales of a block (AITER's shuffled layout, one dword per lane =
# 2 K-halves x 2 row-halves of a 32-row group) are gathered into LDS by one
# ``buffer_load_dwordx4 ... lds`` per wave per block, read back into VGPRs one step ahead,
# and the MFMA picks its byte with op_sel = (tile parity in the 32-row / 32-column group)
# and op_sel_hi = (K-step parity). A: row-major fp8 [M, K]; W: ``shuffle_weight(.., (16, 16))``;
# scales: ``shuffle_scale_a16w4(.., 1, False)`` (the branch's ``preshuffle_mxfp8_weight`` /
# ``mxfp8_e4m3_quantize_aiter`` outputs). M and N must be multiples of 256.
#
# Persistent: min(tiles, 256) workgroups, each walking the tiles w, w + grid, ...; the next
# tile's first loads and scale gather go out in the last two steps of the current tile, and
# the stores of a finished quadrant are interleaved with the MFMAs that follow (the old and
# the new accumulators share the 256 AGPRs half and half). The bf16 output goes through a
# per-wave LDS transpose so every store writes whole 128-byte rows (``StoreCLds``).

_N_WAVES = 4
PARENT_M = 256  # the tile of the 4x4 layout; the 4x2 / 2x2 layouts run sub-tiles of it
PARENT_N = 256
BLOCK_K = 128  # one MFMA K-block per step; a scale block is two steps
_PACK = 2  # 16-row tiles per 32-row scale group
_LDS_BUF_BYTES = 16384


def _s2r_thunks(s2r, src, holder, n, pre):
    """Thunks loading tile i's two segments into holder[i] (packed after the second)."""
    ts = []
    for i in range(n):
        for seg in range(2):

            def f(i=i, seg=seg):
                v = s2r.load_seg(src, i, seg, preshuffled=pre)
                if seg == 0:
                    holder[i] = v
                else:
                    holder[i] = _pack8_dwords(holder[i], v)

            ts.append(f)
    return ts


def _min(a, b):
    return fx.arith.select(a < b, a, b)


def _xcd_swizzle(num_pid_m, num_pid_n, wgid):
    """Tile index -> (tile_i, tile_j), aiter's XCD-aware grouping for any grid: workgroup
    ``w`` runs on XCD ``w % 8``, so XCD ``x`` gets the indices ``8 q + x`` and walks its
    own eighth of the tiles in groups of 4 rows, column-major -- its 32 CUs hold about 8
    column tiles of W and 4 row tiles of A at a time. (The row-major order below 1024
    tiles spread an XCD over every column unless the column count was a multiple of 8:
    N 9856 = 39 columns ran 10% slower than N 10240 = 40 at M 4096.) An index beyond the
    grid lands on row ``num_pid_m``, beyond M, where the buffer bounds drop its stores.
    """
    NUM_XCDS = 8
    WGM = 4
    num_wg = num_pid_m * num_pid_n
    in_grid = (wgid >= 0) & (wgid < num_wg)
    wgid = fx.arith.select(in_grid, wgid, 0)
    intra_xcd, xcd = _divmod_nonneg(wgid, NUM_XCDS)
    base, extra = _divmod_nonneg(num_wg, NUM_XCDS)
    wgid_remap = xcd * base + _min(xcd, extra) + intra_xcd
    group_id, intra_group = _divmod_nonneg(wgid_remap, WGM * num_pid_n)
    first_pid_m = group_id * WGM
    group_size_m = _min(num_pid_m - first_pid_m, WGM)
    pid_n, intra_group_m = _divmod_nonneg(intra_group, group_size_m)
    pid_m = fx.arith.select(in_grid, first_pid_m + intra_group_m, num_pid_m)
    return pid_m, pid_n


class MfmaRowStationary:
    """The scaled fp8 16x16x128 MFMA with the accumulator pinned in AGPRs (``=a`` / tied
    ``0``). Operands are fed (W, A) so lane (klane, r) accumulates out[row r, 4 klane ..]
    (C^T = W A^T); ``sa`` / ``sb`` are the packed e8m0 dwords of the 32-row / 32-column
    groups, op_sel = (tile parity) picks the row half, op_sel_hi = (K-step parity) the
    K half. A quadrant issues row by row (``row_stationary_order``, the order of the MoE
    gemm1/gemm2 PP kernels' ``MfmaRowStationary``)."""

    def __init__(self, n_a, n_b):
        self.res_ty = Vec.make_type(4, fx.Float32)
        self.n_a = n_a
        self.n_b = n_b

    def idx(self, i, j):
        return i * self.n_b + j

    def _order(self):
        return row_stationary_order(self.n_a, self.n_b)

    def call(self, a, b, c, sa, sb, khalf, interleave=None, zero_acc=False):
        tasks = interleave or ()
        order = self._order()
        active = 0
        # Issue the loads and stores evenly before each matrix operation.
        # Some steps have more transfers than matrix instructions.
        for index, (i, j) in enumerate(order, 1):
            while active * len(order) < index * len(tasks):
                tasks[active]()
                active += 1
            acc = None if zero_acc else c[self.idx(i, j)]
            c[self.idx(i, j)] = self._mfma(
                a[i],
                b[j],
                acc,
                sa[i // _PACK],
                sb[j // _PACK],
                khalf,
                i % _PACK,
                j % _PACK,
            )
        return c

    def _mfma(self, a_op, b_op, acc, sa_v, sb_v, khalf, ia, jb):
        # (W, A) order: swap the roles
        a_op, b_op = b_op, a_op
        sa_v, sb_v = sb_v, sa_v
        ia, jb = jb, ia
        src2 = "$0" if acc is not None else "0"
        asm = (f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, {src2}, $3, $4 "
               f"op_sel:[{ia},{jb},0] op_sel_hi:[{khalf},{khalf},0] cbsz:0 blgp:0")  # fmt: skip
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


_SCALE_QUARTER_BYTES = 1024  # one wave's gather: 4 groups x 256 B of one 256-K block
_SCALE_REGION_BYTES = 2 * _SCALE_QUARTER_BYTES  # all of A (or all of W) for one block
_SCALE_SLOT_BYTES = _N_WAVES * _SCALE_QUARTER_BYTES  # 4 KB
_SCALE_SLOTS = 2  # the block in use (VGPR carry) and the next one
_SCALE_A_REGION = 0
_SCALE_B_REGION = _SCALE_REGION_BYTES


class ScaleGatherLDS:
    """Per 256-K block one ``buffer_load_dwordx4 ... lds`` per wave: waves 0 / 1 fetch
    the A scales of their row quarters (groups {0, 1, 4, 5} and {2, 3, 6, 7} of the tile's
    eight 32-row groups -- each wave's own rows), waves 2 / 3 the W scales alike."""

    def __init__(
        self,
        a_scale,
        b_scale,
        K,
        lane_id,
        wave_id,
        lds_base_ptr,
        a_rows,
        b_rows,
        n_a,
        n_b,
        fused_gu=False,
    ):
        from aiter.ops.flydsl.kernels import buffer_ops as bo

        # Gate and up use corresponding panels N/2 rows apart.
        self.fused_gu = fused_gu
        self._up_groups = b_rows // 64 if fused_gu else None
        self.row_i32 = (K // 256) * 64  # dwords per 32-row group
        self.wave_id = wave_id
        self.n_a = (
            n_a  # 16-row tiles per wave quadrant: the wave's quarter is 16 n_a rows,
        )
        self.n_b = n_b  # a 128-row half of the parent layout holds n_a groups
        row_bytes = K // 32
        # the shuffled scale layout interleaves a 32-row group, so the bound is whole groups
        # (the quantizer pads the rows to 32; a bound of M rows zeroes the last group's scales)
        a_rows = (a_rows + 31) // 32 * 32
        # aiter's create_buffer_resource returns the raw !llvm.ptr<8> resource
        self.a_rsrc = fx.as_ir_value(
            bo.create_buffer_resource(
                a_scale, max_size=False, num_records_bytes=a_rows * row_bytes
            )
        )
        self.b_rsrc = fx.as_ir_value(
            bo.create_buffer_resource(
                b_scale, max_size=False, num_records_bytes=b_rows * row_bytes
            )
        )
        self._blk = lane_id // 16
        self._in16 = lane_id % 16
        self._lds_base = fx.Int32(fx.ptrtoint(lds_base_ptr))

    def set_wave_base(self):
        wid = fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(self.wave_id)))
        self._wave_base_s = fx.as_ir_value(
            self._lds_base + wid * fx.Int32(_SCALE_QUARTER_BYTES)
        )
        self._is_a = wid < fx.Int32(2)
        self._q = wid % fx.Int32(2)
        self._rsrc = fx.arith.select(self._is_a, self.a_rsrc, self.b_rsrc)
        self._soff0 = _uniform_i32(fx.Int32(0))

    def tile_group(self, a_base_tile, b_base_tile):
        """This wave's first 32-row group of a tile (wave-uniform)."""
        if const_expr(self.fused_gu):
            b_base_tile = b_base_tile // 2
        base_tile = fx.arith.select(
            self._is_a,
            a_base_tile + self._q * fx.Int32(16 * self.n_a),
            b_base_tile + self._q * fx.Int32(16 * self.n_b),
        )
        return _uniform_i32(base_tile // fx.Int32(32))

    def set_tile_voff(self, G):
        """This tile's per-lane gather offset with the K-block folded out (it rides
        the uniform soffset instead): computed once per tile, so the K loop carries
        no per-gather voffset math. Lane blocks 0 / 1 = the wave's groups of the first
        tile half, 2 / 3 of the second (a half holds n_a / n_b groups); blocks beyond the
        wave's groups fetch neighbours."""
        half = fx.arith.select(
            self._is_a,
            fx.Int32(self.n_a),
            self._up_groups if self.fused_gu else fx.Int32(self.n_b),
        )
        grp = fx.Int32(G) + (self._blk // 2) * half + (self._blk % 2)
        self._voff_g = fx.as_ir_value(
            (grp * fx.Int32(self.row_i32) + self._in16 * fx.Int32(4)) * fx.Int32(4)
        )

    def gather_soff(self, m0_s, soff):
        """The gather of one scale block: the K-block byte offset in the uniform soffset,
        the slot's LDS address precomputed (m0_s)."""
        soff_v = fx.Int32(soff) if isinstance(soff, int) else soff
        _issue_load(
            fx.as_ir_value(m0_s), self._voff_g, self._rsrc, _uniform_i32(soff_v)
        )


class ScaleLoaderLDS:
    """The wave's scale dwords of a block: lane (klane, r) reads the dword of group
    (half, gi) at its (klane, mlane) position -- the layout the MFMA wants."""

    def __init__(self, n_tiles, lane_id, quarter, lds_base_ptr, region_off):
        assert n_tiles % _PACK == 0
        self.n_groups = n_tiles // _PACK
        self.lane_id = lane_id
        self._region_base = (
            fx.Int32(fx.ptrtoint(lds_base_ptr))
            + fx.Int32(region_off)
            + quarter * fx.Int32(_SCALE_QUARTER_BYTES)
        )

    def read_half(self, slot, half):
        L = self.lane_id
        base = (
            self._region_base
            + fx.Int32(slot) * fx.Int32(_SCALE_SLOT_BYTES)
            + fx.Int32((L // 4) * 16 + (L % 4) * 4)
        )
        out = []
        for gi in range_constexpr(self.n_groups):
            blk = half * 2 + gi
            lds_ptr = llvm.inttoptr(
                _lds_ptr_t(), fx.as_ir_value(base + fx.Int32(blk * 256))
            )
            out.append(
                fx.Int32(llvm.LoadOp(fx.Int32.ir_type, lds_ptr, alignment=4).result)
            )
        return out

    def read(self, slot):
        return self.read_half(slot, 0), self.read_half(slot, 1)


class StoreCLds:
    """bf16 output through a per-wave LDS transpose (2 buffers): a block of 16 rows x
    (16 n_b) columns of a quadrant is written in the MFMA layout (8 bytes per lane per
    tile: 4 columns of one row) and read back as slabs of (32 / n_b) rows x (32 n_b) bytes,
    so every ``buffer_store_dwordx4`` writes whole rows (8 columns per lane, 2 n_b lanes
    per row) instead of 64 scattered 16-byte pieces (consecutive lanes are consecutive
    rows in the MFMA layout, and the store path handles those pieces one by one: ~3x the
    issue cost); no permlane swaps and their wait states. The 16-byte pieces of a row are
    XOR-swizzled by (row % pieces) against LDS bank conflicts. (Writing the f32
    accumulators straight from the AGPRs with ``ds_write_b128`` and converting on the read
    side was measured too: no faster, twice the LDS bytes.)"""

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
        peer_cols=0,
    ):
        from aiter.ops.flydsl.kernels import buffer_ops as bo

        self.peer_cols = peer_cols
        self.c_cols = peer_cols or c_cols
        self.c_rows = c_rows
        self.c_idx_fn = c_idx_fn
        self.n_a = n_a
        self.n_b = n_b
        self.pieces = 2 * n_b  # 16-byte pieces per block row (32 n_b bytes)
        self.rows_per_read = 64 // self.pieces  # rows one 64-lane read / store covers
        self.slabs = 16 // self.rows_per_read  # reads per block
        self.buf_bytes = 16 * 32 * n_b
        self.cpol = (
            2 if nt else 0
        )  # gfx950 buffer_store bits: 0x2 = nt (streaming, write-once output)
        if peer_cols:
            self.peers = C
            self.peer_bytes = fx.Int64(c_rows) * fx.Int64(peer_cols * 2)
        else:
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
            r2 * self.c_cols + q * 8
        ) * 2  # the per-lane part of the store byte offset

    @property
    def n_thunks(self):
        return self.n_a * (1 + self.slabs)

    def _write(self, c_frag, ti, tj, buf):
        v = c_frag[self.c_idx_fn(ti, tj)]
        rd = _acc_read
        d0 = _cvt_pk_bf16(rd(v, 0), rd(v, 1))
        d1 = _cvt_pk_bf16(rd(v, 2), rd(v, 3))
        vec = Vec.from_elements([fx.Int32(d0), fx.Int32(d1)], fx.Int32)
        ptr = llvm.inttoptr(
            _lds_ptr_t(),
            fx.as_ir_value(self.w_off[tj] + fx.Int32(buf * self.buf_bytes)),
        )
        llvm.StoreOp(fx.as_ir_value(vec), ptr, alignment=8)

    def _read_store(self, rsrc, base_row, base_col, ti, h, buf):
        from aiter.ops.flydsl.kernels import buffer_ops as bo

        ptr = llvm.inttoptr(
            _lds_ptr_t(), fx.as_ir_value(self.r_off[h] + fx.Int32(buf * self.buf_bytes))
        )
        vec4 = ir.VectorType.get([4], fx.Int32.ir_type)
        data = Vec(llvm.LoadOp(vec4, ptr, alignment=16).result)
        off = (
            (base_row + ti * 16 + h * self.rows_per_read) * self.c_cols + base_col
        ) * 2 + self.st_off
        bo.buffer_store(data, rsrc, off, offset_is_bytes=True, cache_modifier=self.cpol)

    def thunks(self, c_frag, base_row, base_col):
        """n_a (1 + slabs) thunks per quadrant: the blocks through the two buffers -- W0 W1
        R0 W2 R1 ... (a wave's LDS ops run in order, so a buffer's re-write after its reads
        needs no wait); quadrants sharing the buffers must be concatenated, not
        interleaved."""
        from aiter.ops.flydsl.kernels import buffer_ops as bo

        if self.peer_cols:
            # Every tile is wholly inside one slab. Bound the descriptor to
            # that slab so a padded row can never reach a neighbour.
            width = fx.Int32(self.peer_cols)
            peer = base_col // width
            base_col = base_col - peer * width
            a, b, c, d = self.peers
            address = (peer == 0).select(
                a, (peer == 1).select(b, (peer == 2).select(c, d))
            )
            rsrc = bo.create_buffer_resource_from_addr(
                address, num_records_bytes=self.peer_bytes
            )
        else:
            rsrc = self.rsrc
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
                            rsrc, base_row, base_col, ti, h, ti % 2
                        )
                    )
        return ts

    def store(self, c_frag, base_row, base_col):
        for t in self.thunks(c_frag, base_row, base_col):
            t()

    def previous(self, c10, c11, row, col, valid):
        """Vacate the old accumulators before the first step reuses them."""
        right = fx.arith.select(valid, col + 32 * self.n_b, fx.Int32(0))
        stores = self.thunks(c10, row, col) + self.thunks(c11, row, right)
        count = (len(stores) + 2) // 3
        return lambda group, c00, c01: stores[count * group : count * (group + 1)]

    def current(self, base_row, base_col):
        """The two halves share LDS, so finish the left half first."""
        n_q3 = (2 * self.n_thunks + 2) // 3

        def stores(g, c00, c01):
            if const_expr(g == 0):
                return ()
            t00 = self.thunks(c00, base_row, base_col)
            if const_expr(g == 1):
                return t00[:n_q3]
            t01 = self.thunks(c01, base_row, base_col + 32 * self.n_b)
            if const_expr(g == 2):
                return t00[n_q3:] + t01[: 2 * n_q3 - len(t00)]
            return t01[2 * n_q3 - len(t00) :]

        return stores

    def drain(self, c10, c11, row, col):
        self.store(c10, row, col)
        self.store(c11, row, col + 32 * self.n_b)


class TileState:
    """Compile-time layout of a four-wave GEMM's loop-carried registers.

    Both loops carry A, B0, B1 and four groups of packed scales. The K
    loop keeps all four quadrants with five load addresses. The tile loop
    defers the last two stores and keeps only those quadrants and two IDs.
    """

    def __init__(self, tiles):
        m, n = tiles
        sa, sb = (m + 1) // _PACK, (n + 1) // _PACK
        self.panels = (m, n, n, sa, sa, sb, sb)
        self.accums = m * n

    @staticmethod
    def pack(a, b, b1, scales, accum, tail):
        return [
            fx.as_ir_value(x)
            for group in (a, b, b1, *scales, *accum, tail)
            for x in group
        ]

    def unpack(self, state, quadrants):
        parts = []
        start = 0
        for width in self.panels + (self.accums,) * quadrants:
            parts.append(list(state[start : start + width]))
            start += width
        return parts[0], parts[1], parts[2], tuple(parts[3:7]), tuple(parts[7:])

    def first(
        self,
        wg,
        coords,
        bases,
        offsets,
        buffers,
        gather,
        slots,
        scale_slot,
        loaders_a,
        loaders_b,
    ):
        """Prime both LDS stages and read only the panels needed for step 0."""
        a_load, a_read, a_scale = loaders_a
        b_load, b_read, b_scale = loaders_b
        m, n = self.panels[:2]
        ac0, ac1, an0, an1, bc0, bc1, bn0, bn1 = buffers
        row, col = coords(wg)
        base = bases(row, col)
        gather.set_tile_voff(gather.tile_group(row * (64 * m), col * (64 * n)))
        gather.gather_soff(slots[0], 0)
        gather.gather_soff(slots[1], 256)
        s0, s1 = offsets(base, 0), offsets(base, 1)
        a_load.load(ac0, s0[0])
        b_load.load(bc0, s0[2])
        b_load.load(bc1, s0[3])
        a_load.load(ac1, s0[1])
        a_load.load(an0, s1[0])
        b_load.load(bn0, s1[2])
        b_load.load(bn1, s1[3])
        a_load.load(an1, s1[1])
        wait_barrier(3 * m + 4 * n)
        a = a_read.load(ac0)
        wait_barrier(3 * m + 2 * n)
        b0 = b_read.load(bc0, preshuffled=True)
        b1 = b_read.load(bc1, preshuffled=True)
        scales = (*a_scale.read(scale_slot(0)), *b_scale.read(scale_slot(0)))
        zeros = [Vec.filled(4, 0.0, fx.Float32)] * self.accums
        return self.pack(
            a, b0, b1, scales, (zeros, zeros), (fx.Int32(wg), fx.Int32(-1))
        )

    def last(self, state):
        start = sum(self.panels)
        end = start + self.accums
        return (
            list(state[start:end]),
            list(state[end : end + self.accums]),
            fx.Int32(state[-1]),
        )


def _g2s_bases(bases, step):
    # Each weight panel spans 16 preshuffled rows of 128 bytes.
    a0, a1, b0, b1 = bases
    st = fx.Int32(step)
    return (
        fx.Int32(a0) + st * fx.Int32(BLOCK_K),
        fx.Int32(a1) + st * fx.Int32(BLOCK_K),
        fx.Int32(b0) + st * fx.Int32(2048),
        fx.Int32(b1) + st * fx.Int32(2048),
    )


def make_k_step(mfma, a, b, scale_gather):
    """Build one four-wave MXFP8 step for dense, peer and split-K tiles.

    Only a split-K tail can omit a global load or the final LDS read.
    These choices are fixed before the GPU code is emitted.
    """
    a_g2s, a_s2r, a_scale_ld = a
    b_g2s, b_s2r, b_scale_ld = b
    na, nb = mfma.n_a, mfma.n_b
    # Each wave issues A0, B0, B1, A1 in that order.
    all_loads = 2 * na + 2 * nb
    mid_loads = 2 * na + nb

    def _read_scale_thunks(slot, outputs):
        def load(index, loader, half):
            outputs[index] = loader.read_half(slot, half)

        return [
            lambda: load(0, a_scale_ld, 0),
            lambda: load(1, a_scale_ld, 1),
            lambda: load(2, b_scale_ld, 0),
            lambda: load(3, b_scale_ld, 1),
        ]

    def step(
        parity,
        a0f,
        b0f,
        b1f_in,
        sc,
        accs,
        bufs,
        load,
        gather,
        read_block,
        zero_acc=False,
        extra=None,
        load_next=True,
        read_next=True,
    ):
        # LDS reads feed the next panel while global loads prepare the
        # panel after it. A scale block covers both halves. The stores
        # supplied by extra run only after their quadrants have retired.
        ac0, ac1, an0, an1, bc0, bc1, bn0, bn1 = bufs
        saR0, saR1, sbC0, sbC1 = sc
        c00f, c01f, c10f, c11f = accs
        _a1 = [None] * na
        _a0n = [None] * na
        _b0n = [None] * nb
        _b1n = [None] * nb
        a0_off, a1_off, b0_off, b1_off = load
        _scn = [None, None, None, None]
        _rd_scn = (
            _read_scale_thunks(read_block, _scn) if parity == 1 and read_next else []
        )
        _sc_gather = (
            []
            if parity == 1 or not load_next
            else [lambda: scale_gather.gather_soff(gather[0], gather[1])]
        )
        ex = extra if extra is not None else (lambda g, c00, c01: ())

        wait_barrier(all_loads if load_next else 0)
        il = _riffle(
            (_g2s_thunks(a_g2s, ac0, a0_off, na) if load_next else []),
            _s2r_thunks(a_s2r, ac1, _a1, na, False),
        ) + list(ex(0, None, None))
        c00f = mfma.call(
            a0f, b0f, c00f, saR0, sbC0, parity, interleave=il, zero_acc=zero_acc
        )
        il = _riffle(
            (_g2s_thunks(b_g2s, bc0, b0_off, nb) if load_next else []),
            list(ex(1, c00f, None)),
        )
        c01f = mfma.call(
            a0f, b1f_in, c01f, saR0, sbC1, parity, interleave=il, zero_acc=zero_acc
        )
        a1f = _a1

        if load_next:
            wait_barrier(mid_loads)
        else:
            # Every operand DMA completed at this tail step's first barrier.
            # No future writer reuses these immutable LDS slots.
            rocdl.s_waitcnt(lgkmcnt=0)
        il = (
            _riffle(
                (_g2s_thunks(b_g2s, bc1, b1_off, nb) if load_next else []),
                (_s2r_thunks(a_s2r, an0, _a0n, na, False) if read_next else []),
            )
            + _sc_gather
            + _rd_scn[:2]
            + list(ex(2, c00f, c01f))
        )
        c10f = mfma.call(
            a1f, b0f, c10f, saR1, sbC0, parity, interleave=il, zero_acc=zero_acc
        )
        a0nf = _a0n if read_next else a0f
        il = (
            _riffle(
                (_g2s_thunks(a_g2s, ac1, a1_off, na) if load_next else []),
                (_s2r_thunks(b_s2r, bn0, _b0n, nb, True) if read_next else [])
                + (_s2r_thunks(b_s2r, bn1, _b1n, nb, True) if read_next else []),
            )
            + _rd_scn[2:]
            + list(ex(3, c00f, c01f))
        )
        c11f = mfma.call(
            a1f, b1f_in, c11f, saR1, sbC1, parity, interleave=il, zero_acc=zero_acc
        )
        b0nf, b1nf = (_b0n, _b1n) if read_next else (b0f, b1f_in)

        sc_next = (
            (_scn[0], _scn[1], _scn[2], _scn[3]) if parity == 1 and read_next else sc
        )
        new_bufs = (an0, an1, ac0, ac1, bn0, bn1, bc0, bc1)
        return a0nf, b0nf, b1nf, sc_next, (c00f, c01f, c10f, c11f), new_bufs

    return step


def make_k_loop(tiles, iterations):
    """Shared MXFP8 inner loop between the first and last two K panels.

    One scale block serves two K panels. Unroll by four where possible so
    both scale slots are known at compile time. The tile owns the pipeline
    prologue, the address mapping and the final stores.
    """
    layout = TileState(tiles)
    UNROLL = 4 if iterations % 4 == 0 else 2
    assert iterations >= 4 and iterations % 2 == 0
    A_K_STEP, B_K_STEP = BLOCK_K, 2048

    @flyc.jit
    def loop(_one_step, _g2s_bases, _gm0_s, bufs0, bases, a0f, b0f, b1f, sc, accs):
        # Carry five uniform addresses to avoid recomputing offsets per step.
        pointers = (
            fx.Int32(bases[0]) + fx.Int32(4 * A_K_STEP),
            fx.Int32(bases[1]) + fx.Int32(4 * A_K_STEP),
            fx.Int32(bases[2]) + fx.Int32(4 * B_K_STEP),
            fx.Int32(bases[3]) + fx.Int32(4 * B_K_STEP),
            fx.Int32(512),
        )
        init_state = layout.pack(a0f, b0f, b1f, sc, accs, pointers)
        for kk, state in range(2, iterations - 2, UNROLL, init=init_state):
            a0f, b0f, b1f, sc, accs = layout.unpack(state, 4)
            bufs = bufs0
            ka0, ka1, kb0, kb1, kg = [fx.Int32(x) for x in state[-5:]]
            for u in range_constexpr(UNROLL):
                if const_expr(UNROLL == 4):
                    # kk == 2 (mod 4): u=0 gathers an even block (slot 0), u=2 an
                    # odd one (slot 1) -- gather m0 slots folded; read slots stay
                    # runtime (see below).
                    lds_off = (ka0, ka1, kb0, kb1)
                    gath = None
                    if const_expr(u % 2 == 0):
                        gath = (
                            _gm0_s[u // 2],
                            kg if u == 0 else kg + fx.Int32(256),
                        )
                    rslot = None
                    if const_expr(u % 2 == 1):
                        # keep the read slot a runtime value: folding it to a
                        # constant made LLVM un-pair the scale ds_read2st64
                        # into 2 ds_read_b32 (+2 LDS/step at the ISA gate)
                        rslot = (
                            fx.Int32(kk) // fx.Int32(2) + fx.Int32(1 + u // 2)
                        ) % fx.Int32(2)
                else:
                    kc = fx.Int32(kk) + fx.Int32(u)
                    block = kc // fx.Int32(2) + fx.Int32(1)
                    lds_off = _g2s_bases(bases, kc + fx.Int32(2))
                    gath = None
                    if const_expr(u % 2 == 0):
                        gath = (
                            fx.as_ir_value(
                                fx.Int32(_gm0_s[0])
                                + (block % fx.Int32(2)) * fx.Int32(_SCALE_SLOT_BYTES)
                            ),
                            block * fx.Int32(256),
                        )
                    rslot = None
                    if const_expr(u % 2 == 1):
                        rslot = block % fx.Int32(2)
                a0f, b0f, b1f, sc, accs, bufs = _one_step(
                    u % 2,
                    a0f,
                    b0f,
                    b1f,
                    sc,
                    accs,
                    bufs,
                    lds_off,
                    gath,
                    rslot,
                )
                ka0 = ka0 + fx.Int32(A_K_STEP)
                ka1 = ka1 + fx.Int32(A_K_STEP)
                kb0 = kb0 + fx.Int32(B_K_STEP)
                kb1 = kb1 + fx.Int32(B_K_STEP)
            pointers = (ka0, ka1, kb0, kb1, kg + fx.Int32(UNROLL * 128))
            state = yield layout.pack(a0f, b0f, b1f, sc, accs, pointers)
        return layout.unpack(state, 4)

    return loop, layout


def four_wave_tile(
    *,
    K,
    tiles,
    grid_max=256,
    use_xcd_remap=True,
    peer_cols=0,
    store_nt=False,
    gate_store=None,
):
    """Build a shared persistent workgroup tile for direct, peer and SwiGLU outputs.

    Gate/up pairs two halves of W. Their FP8 output and scale are produced
    together. Ordinary and peer outputs drain two adjacent BF16 panels.
    """
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    gated = gate_store is not None
    assert not gated or not peer_cols
    N_TILES_A, N_TILES_B = tiles
    assert N_TILES_A in (2, 4) and N_TILES_B in (2, 4)
    BLOCK_M = 64 * N_TILES_A
    BLOCK_N = 64 * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    SUB_M = PARENT_M // BLOCK_M  # sub-tiles per parent tile
    SUB_N = PARENT_N // BLOCK_N
    SUB_SPLIT = SUB_M * SUB_N
    assert K % 256 == 0
    K_ITERS = K // BLOCK_K  # even
    run_k, layout = make_k_loop((N_TILES_A, N_TILES_B), K_ITERS)
    N_ACCUMS = N_TILES_A * N_TILES_B
    assert (
        LDS_BLOCK_M * BLOCK_K <= _LDS_BUF_BYTES
        and LDS_BLOCK_N * BLOCK_K <= _LDS_BUF_BYTES
    )
    # grid_max: workgroups of the launch (256 = one per CU, persistent); a larger value gives
    # every work item its own workgroup (a plain grid), which no co-resident kernel holds back
    GRID_MAX = grid_max
    COLS = LDS_BLOCK_N if gated else BLOCK_N
    SCALE_SLOTS = _SCALE_SLOTS
    OUT_LDS_BYTES = _N_WAVES * 2 * 16 * 32 * N_TILES_B

    @fx.struct
    class SharedStorage:
        all_lds: fx.Array[fx.Int8, 8 * _LDS_BUF_BYTES, 16]
        scale_lds: fx.Array[fx.Int8, SCALE_SLOTS * _SCALE_SLOT_BYTES, 16]
        out_lds: fx.Array[fx.Int8, OUT_LDS_BYTES, 16]

    @flyc.jit
    def compute(
        _base_ptr,
        _scale_base_ptr,
        out_ptr,
        wg,
        A,
        B_T,
        C,
        A_scale,
        B_scale,
        c_m,
        c_n,
        tile_off,
        n_work,
    ):
        def _buf(idx):
            return _Buf(_base_ptr, idx * _LDS_BUF_BYTES)

        a_cur0, a_cur1, a_next0, a_next1 = _buf(0), _buf(1), _buf(2), _buf(3)
        b_cur0, b_cur1, b_next0, b_next1 = _buf(4), _buf(5), _buf(6), _buf(7)

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        n_pid_m = _ceildiv(c_m, PARENT_M)
        if const_expr(peer_cols != 0):
            n_blocks = const_expr(4 * peer_cols // PARENT_N)
        else:
            n_blocks = _ceildiv(c_n, PARENT_N)
        grid = _min(fx.Int32(n_work), fx.Int32(GRID_MAX))
        my_tiles = (fx.Int32(n_work) - wg + grid - fx.Int32(1)) // grid
        wave_i = wave_id // 2
        wave_j = wave_id % 2

        def tile_coords(t):
            """work item -> (tile_i, tile_j) in units of this kernel's tile. The parent tiles
            are indexed in the XCD order of ``_xcd_swizzle``; a sub-tile launch keeps a
            workgroup on its XCD's parents: item ``t = 8 q + x`` is sub-tile ``q % SUB_SPLIT``
            of parent ``tile_off + 8 (q / SUB_SPLIT) + x`` (``tile_off`` a multiple of 8). A
            negative / out-of-range index lands beyond M so its stores are dropped by the
            buffer bounds."""
            if const_expr(use_xcd_remap and SUB_SPLIT > 1):
                q, x = _divmod_nonneg(t, 8)
                p_intra, sub = _divmod_nonneg(q, SUB_SPLIT)
                parent = fx.Int32(tile_off) + p_intra * 8 + x
            else:
                parent, sub = _divmod_nonneg(t, SUB_SPLIT)
                parent = fx.Int32(tile_off) + parent
            if const_expr(use_xcd_remap):
                pi, pj = _xcd_swizzle(n_pid_m, n_blocks, parent)
            else:
                pi, pj = parent // n_blocks, parent % n_blocks
            si, sj = _divmod_nonneg(sub, SUB_N)
            return pi * SUB_M + si, pj * SUB_N + sj

        def tile_bases(ti, tj):
            """the g2s bases of a tile (row-major A, preshuffled W) and its scale groups"""
            return (
                (ti * BLOCK_M) * K,
                (ti * BLOCK_M + LDS_BLOCK_M) * K,
                (tj * COLS) * K,
                (tj * COLS + (c_n // 2 if const_expr(gated) else LDS_BLOCK_N)) * K,
            )

        mfma = MfmaRowStationary(N_TILES_A, N_TILES_B)
        scale_gather = ScaleGatherLDS(
            A_scale,
            B_scale,
            K,
            lane_id,
            wave_id,
            _scale_base_ptr,
            c_m,
            c_n,
            N_TILES_A,
            N_TILES_B,
            fused_gu=gated,
        )
        scale_gather.set_wave_base()
        # the two scale-slot LDS addresses (slot 0 / 1) precomputed once; the
        # gather's K-block offset rides the uniform soffset inside the K loop
        _gm0_s = (
            scale_gather._wave_base_s,
            fx.as_ir_value(
                fx.Int32(scale_gather._wave_base_s) + fx.Int32(_SCALE_SLOT_BYTES)
            ),
        )
        a_scale_ld = ScaleLoaderLDS(
            N_TILES_A, lane_id, wave_i, _scale_base_ptr, _SCALE_A_REGION
        )
        b_scale_ld = ScaleLoaderLDS(
            N_TILES_B, lane_id, wave_j, _scale_base_ptr, _SCALE_B_REGION
        )

        def _slot(b):
            return fx.Int32(b) % fx.Int32(SCALE_SLOTS)

        gl_off_a = _global_swizzle(lane_id, wave_id, K, N_TILES_A, False)
        gl_off_b = _global_swizzle(lane_id, wave_id, K, N_TILES_B, True)
        a_rsrc = bo.create_buffer_resource(A, max_size=False, num_records_bytes=c_m * K)
        b_rsrc = bo.create_buffer_resource(
            B_T, max_size=False, num_records_bytes=c_n * K
        )
        a_g2s = G2SLoader(a_rsrc, gl_off_a, N_TILES_A, wave_id)
        b_g2s = G2SLoader(b_rsrc, gl_off_b, N_TILES_B, wave_id)
        a_g2s.set_wave_base(_base_ptr)
        b_g2s.set_wave_base(_base_ptr)
        a_s2r = S2RLoader(wave_i, N_TILES_A)
        b_s2r = S2RLoader(wave_j, N_TILES_B)

        if const_expr(gated):
            store = gate_store(
                C[0], C[1], c_m, c_n // 2, mfma.idx, lane_id, N_TILES_A, N_TILES_B
            )
        else:
            store = StoreCLds(
                C,
                c_m,
                c_n,
                mfma.idx,
                out_ptr,
                wave_id,
                N_TILES_A,
                N_TILES_B,
                nt=store_nt,
                peer_cols=peer_cols,
            )

        _one_step = make_k_step(
            mfma,
            (a_g2s, a_s2r, a_scale_ld),
            (b_g2s, b_s2r, b_scale_ld),
            scale_gather,
        )
        bufs0 = (a_cur0, a_cur1, a_next0, a_next1, b_cur0, b_cur1, b_next0, b_next1)

        tile_state = layout.first(
            wg,
            tile_coords,
            tile_bases,
            _g2s_bases,
            bufs0,
            scale_gather,
            _gm0_s,
            _slot,
            (a_g2s, a_s2r, a_scale_ld),
            (b_g2s, b_s2r, b_scale_ld),
        )

        for jt, tstate in range(0, my_tiles, 1, init=tile_state):
            a0f, b0f, b1f, sc, prev_accs = layout.unpack(tstate, 2)
            c10p, c11p = prev_accs
            t_cur = fx.Int32(tstate[-2])
            t_prev = fx.Int32(tstate[-1])
            t_next = t_cur + grid
            ti, tj = tile_coords(t_cur)
            bases = tile_bases(ti, tj)
            G = scale_gather.tile_group(ti * BLOCK_M, tj * BLOCK_N)
            scale_gather.set_tile_voff(G)
            # the next tile (the last tile loads a tile beyond the grid: rows beyond M read
            # zero through the buffer bounds and nothing of it is stored)
            tin, tjn = tile_coords(t_next)
            bases_n = tile_bases(tin, tjn)
            Gn = scale_gather.tile_group(tin * BLOCK_M, tjn * BLOCK_N)
            # the previous tile's c10 / c11 store bases (row beyond M when there is none)
            tip, tjp = tile_coords(t_prev)
            has_prev = t_prev >= fx.Int32(0)
            prev_row1 = fx.arith.select(
                has_prev,
                tip * BLOCK_M + wave_i * (N_TILES_A * 16) + LDS_BLOCK_M,
                fx.Int32(c_m),
            )
            prev_col0 = fx.arith.select(
                has_prev, tjp * COLS + wave_j * (N_TILES_B * 16), fx.Int32(0)
            )
            base_row = ti * BLOCK_M + wave_i * (N_TILES_A * 16)
            base_col = tj * COLS + wave_j * (N_TILES_B * 16)

            accs = (
                [None] * N_ACCUMS,
                [None] * N_ACCUMS,
                [None] * N_ACCUMS,
                [None] * N_ACCUMS,
            )
            # Retire the preceding tile while starting this tile.
            prev = store.previous(c10p, c11p, prev_row1, prev_col0, has_prev)
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                0, a0f, b0f, b1f, sc, accs, bufs0, _g2s_bases(bases, 2), (_gm0_s[1], 256), None, zero_acc=True,
                extra=prev,
            )  # fmt: skip
            # step 1: read block 1
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                1, a0f, b0f, b1f, sc, accs, bufs, _g2s_bases(bases, 3), None, 1
            )
            a0f, b0f, b1f, sc, accs = run_k(
                _one_step, _g2s_bases, _gm0_s, bufs0, bases, a0f, b0f, b1f, sc, accs
            )
            # step K_ITERS - 2 (even): loads of the next tile's step 0, gather of its block 0
            scale_gather.set_tile_voff(Gn)
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                0,
                a0f,
                b0f,
                b1f,
                sc,
                accs,
                bufs0,
                _g2s_bases(bases_n, 0),
                (_gm0_s[0], 0),
                None,
            )
            # Once both panels are final, overlap output with the next loads.
            current = store.current(base_row, base_col)
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                1,
                a0f,
                b0f,
                b1f,
                sc,
                accs,
                bufs,
                _g2s_bases(bases_n, 1),
                None,
                0,
                extra=current,
            )
            new_tile_state = layout.pack(
                a0f, b0f, b1f, sc, (accs[2], accs[3]), (t_next, t_cur)
            )
            tstate = yield new_tile_state

        # ---- epilogue: the last tile's c10 / c11 ----
        c10_last, c11_last, t_last = layout.last(tstate)
        til, tjl = tile_coords(t_last)
        last_row1 = til * BLOCK_M + wave_i * (N_TILES_A * 16) + LDS_BLOCK_M
        last_col0 = tjl * COLS + wave_j * (N_TILES_B * 16)
        store.drain(c10_last, c11_last, last_row1, last_col0)

    sizes = (8 * _LDS_BUF_BYTES, SCALE_SLOTS * _SCALE_SLOT_BYTES, OUT_LDS_BYTES)
    return compute, SharedStorage, SUB_SPLIT, sizes


def compile_mxfp8_gemm_4w(
    *,
    K: int,
    use_xcd_remap: bool = True,
    peer_cols: int = 0,
    store_nt: bool = False,
    tiles: tuple = (4, 4),
    grid_max: int = 256,
):
    """MXFP8 GEMM to one BF16 tensor or four directly addressed output slabs.

    Each 256x256 parent contributes 1, 2 or 4 work items. Persistent workgroups
    load the next tile during the last two K steps and retire BF16 stores during
    the next tile's first MFMA groups. Only the output addressing differs.
    """
    assert peer_cols >= 0 and peer_cols % PARENT_N == 0
    keyed = key_tuple({**locals(), "tiles": str(tiles)}, SOURCES)
    N_TILES_A, N_TILES_B = tiles
    GRID_MAX = grid_max
    name = f"m31_mxfp8_4w_k{K}_t{N_TILES_A}x{N_TILES_B}_g{grid_max}"
    if store_nt:
        name += "_nt"
    if peer_cols:
        name += f"_peer{peer_cols}"
    compute, SharedStorage, sub_split, sizes = four_wave_tile(
        K=K,
        tiles=tiles,
        grid_max=grid_max,
        use_xcd_remap=use_xcd_remap,
        peer_cols=peer_cols,
        store_nt=store_nt,
    )

    if peer_cols:

        @flyc.kernel(name=name)
        def kernel_gemm(
            A: fx.Tensor,
            B_T: fx.Tensor,
            arg_c0: fx.Int64,
            arg_c1: fx.Int64,
            arg_c2: fx.Int64,
            arg_c3: fx.Int64,
            A_scale: fx.Tensor,
            B_scale: fx.Tensor,
            c_m: fx.Int32,
            tile_off: fx.Int32,
            n_work: fx.Int32,
        ):
            lds = fx.SharedAllocator().allocate(SharedStorage).peek()
            compute(
                lds.all_lds.ptr,
                lds.scale_lds.ptr,
                lds.out_lds.ptr,
                fx.Int32(fx.block_idx.x),
                A,
                B_T,
                (arg_c0, arg_c1, arg_c2, arg_c3),
                A_scale,
                B_scale,
                c_m,
                4 * peer_cols,
                tile_off,
                n_work,
            )

        @flyc.jit
        def launch_gemm(
            A: fx.Tensor,
            B_T: fx.Tensor,
            arg_c0: fx.Int64,
            arg_c1: fx.Int64,
            arg_c2: fx.Int64,
            arg_c3: fx.Int64,
            A_scale: fx.Tensor,
            B_scale: fx.Tensor,
            c_m: fx.Int32,
            tile_off: fx.Int32,
            n_work: fx.Int32,
            stream: fx.Stream,
        ):
            _ = keyed
            grid_x = _min(n_work, fx.Int32(GRID_MAX))
            kernel_gemm(
                A,
                B_T,
                arg_c0,
                arg_c1,
                arg_c2,
                arg_c3,
                A_scale,
                B_scale,
                c_m,
                tile_off,
                n_work,
                value_attrs={
                    "rocdl.waves_per_eu": 1,
                    "rocdl.flat_work_group_size": "256,256",
                },
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    else:

        @flyc.kernel(name=name)
        def kernel_gemm(
            A: fx.Tensor,
            B_T: fx.Tensor,
            C: fx.Tensor,
            A_scale: fx.Tensor,
            B_scale: fx.Tensor,
            c_m: fx.Int32,
            c_n: fx.Int32,
            tile_off: fx.Int32,
            n_work: fx.Int32,
        ):
            lds = fx.SharedAllocator().allocate(SharedStorage).peek()
            compute(
                lds.all_lds.ptr,
                lds.scale_lds.ptr,
                lds.out_lds.ptr,
                fx.Int32(fx.block_idx.x),
                A,
                B_T,
                C,
                A_scale,
                B_scale,
                c_m,
                c_n,
                tile_off,
                n_work,
            )

        @flyc.jit
        def launch_gemm(
            A: fx.Tensor,
            B_T: fx.Tensor,
            C: fx.Tensor,
            A_scale: fx.Tensor,
            B_scale: fx.Tensor,
            c_m: fx.Int32,
            c_n: fx.Int32,
            tile_off: fx.Int32,
            n_work: fx.Int32,
            stream: fx.Stream,
        ):
            """work items [tile_off, tile_off + n_work / SUB_SPLIT) of the parent grid
            ceil(M / 256) x ceil(N / 256); the whole GEMM is (0, parents * SUB_SPLIT)"""
            _ = keyed
            grid_x = _min(n_work, fx.Int32(GRID_MAX))
            kernel_gemm(
                A, B_T, C, A_scale, B_scale, c_m, c_n, tile_off, n_work,
                value_attrs={"rocdl.waves_per_eu": 1, "rocdl.flat_work_group_size": "256,256"},
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)  # fmt: skip

    launch_gemm.kernel_name = name
    launch_gemm.sub_split = sub_split
    launch_gemm.tile = compute
    launch_gemm.lds_bytes = sizes
    return launch_gemm


# gfx950 MXFP8 x MXFP8 GEMM for decode-size M, one launch, no LDS staging of A or W:
#
#     out[m, n] = sum_k A[m, k] * W[n, k]          (E4M3 codes, per-32 E8M0 scales, bf16 out)
#
# A is taken in the same (16, 16) preshuffled layout as W (16-row tiles instead of
# 16-column tiles), so one ``buffer_load`` brings a contiguous 1 KB block of either
# operand straight into the 64 lanes of a wave: lane (klane, r) gets K bytes
# ``[16*klane, +16)`` of row / column r of a 64-K block, and two blocks (K ``+0`` and
# ``+64``) make one 8-VGPR operand of ``v_mfma_scale_f32_16x16x128_f8f6f4``.
#
# A workgroup is ``KW`` K-waves over the same ``NI`` 16-column tiles and ``RT`` 16-row
# tiles: wave w covers K-steps ``[w*SW, (w+1)*SW)`` (128 K each); W (non-temporal
# loads) and A blocks are issued ahead of the MFMAs as far as the registers allow
# (a decode wave has all of them in flight from the start). After the last step every
# K-wave parks the fp32 partial sums of the tiles it does not own in LDS; the owner of a
# tile (K-wave tile % KW) adds the KW partials in wave order (deterministic) and stores
# it: the MFMA is fed (W, A), so a lane ends up with 4 consecutive columns of one row =
# one 8 B store.
#
# Layouts (bytes):
#   A        [RT*16, K]          shuffle_weight(A padded to 16 rows, (16, 16))
#   A_scale  [ceil(M/32)*32, K/32]  shuffle_scale_a16w4: [M/32, K/256, klane 4, r 16] dwords,
#                                   bytes = (16-row half) + 2 * (128-K half)
#   W        [N, K], W_scale     the same two shuffles of the weight
#   OUT      [M, N] bf16
#
# Odd RT (a 16*RT-row tile with RT % 2 == 1, e.g. RT=7 for a 112-row tile): the A_scale
# atom pairs two 16-row tiles per dword, so the MFMA's half-select (op_sel, a trace-time
# immediate) would flip meaning with the m-block's parity. The kernel re-pairs instead:
# scale dwords are addressed from the m-block's first tile rounded DOWN to even
# (r16[0] // 2), and when the block starts on the odd half, each dword consumed by the
# MFMAs is rebuilt at load time as (d[p] >> 8 & 0x00FF00FF) | ((d[p+1] & 0x00FF00FF) << 8)
# -- bytes 0/2 from the odd half of group p, bytes 1/3 from the even half of group p+1 --
# which restores the even-parity layout the immediates assume. The last pair mixes the
# last dword with itself (its byte 1/3 name a tile past the block, never consumed). RT=1
# keeps its own shift path; A_BF16 builds its own scale dwords and stays even-RT.

W_CACHE_MOD = 2  # non-temporal W loads: a decode GEMM reads every weight byte once


# (N, K, RT, NI, KW, KS) rows that run the park-all K-reduce (``PARK_ALL``). It moves
# KW / (KW - 1) times the owner form's LDS bytes; measured in graph replay on the TP4 shapes
# (bitwise equal outputs): QKV 64x32 kw3 / kw4 -0.6..-1.3%,
# 96x32 kw4 -2.8..-3.7%, 96..160x80 kw3 -0.9..-1.6%, deferred 48x64 / 64x64 kw3 split 2
# -0.3..-0.6%, o_proj 80x48 kw4 -1.7..-2.5%. It is flat or slower on 64x64 / 64x80 / 96x64
# kw3 and 80x80 kw4 standalone rows (-0.1..+0.4%) and loses 2-5% with two K-waves (o_proj
# 64x96 / 80x96 kw2). The deferred 64x80 / 96x64 split-2 rows take four K-waves with it
# (``_deferred_qkv_config``), the o_proj 96x48 (161-192) and 80x96 (257-320) rows four
# instead of two (-1.4..-1.5%, -2.9..-3.3%). Other shapes keep the owner form until they are measured.
_PARK_ALL_ROWS = frozenset(
    [(2560, 6144, rt, 2, kw, 1) for rt, kw in ((4, 3), (4, 4), (6, 4))]
    + [(2560, 6144, rt, 5, 3, 1) for rt in (6, 7, 8, 9, 10)]
    + [
        (2560, 6144, 3, 4, 3, 2),
        (2560, 6144, 4, 4, 3, 2),
        (2560, 6144, 4, 5, 4, 2),
        (2560, 6144, 6, 4, 4, 2),
    ]
    + [(6144, 2048, 5, 3, 4, 1), (6144, 2048, 6, 3, 4, 1), (6144, 2048, 5, 6, 4, 1)]
)


# Read owned accumulators inside the owning K-wave's branch. Explicit reads avoid
# LLVM copying them before both wave branches (144 -> 96 static reads, same LDS writes).
# The public-entry A/B at M193-256 / 321-512 is 2.0-2.9% faster, bitwise equal.
_OWNER_READ_ROWS = frozenset((6144, 2048, rt, 6, 2, 1) for rt in (4, 6, 7, 8))

# (N, K, RT, NI, KW, KS) rows whose output stores are non-temporal (``OUT_CM``). The next launch
# reads these outputs at once: the deferred TP4 QKV partial slabs (fp32, read by the split-K
# reduce-insert) at 81-288 rows. With default stores the slab's dirty lines wait in the writing
# XCD's L2 and the hand-off cost the chain ~0.5 us at 128-256 rows (the same reduce-insert on a
# slab written long before ran 0.5 us faster). Chain -1.7..-4.2% at
# 81-288 rows (3 x 5 rounds, all faster), bitwise; the 16x32 .. 80x32 rows (1-80) lose 0.2-3.1%
# with them, and the bf16 standalone rows 0.1-1.5% (96x32 four K-waves mixed at 193-288).
_NT_OUT_ROWS = frozenset(
    [
        (2560, 6144, 3, 4, 1, 3),
        (2560, 6144, 4, 4, 1, 3),  # 81-96 48x64, 97-128 64x64, split 3
        (2560, 6144, 3, 4, 3, 2),
        (2560, 6144, 4, 4, 3, 2),  # 129-144 48x64, 145-192 64x64, split 2
        (2560, 6144, 4, 5, 4, 2),
        (2560, 6144, 6, 4, 4, 2),  # 193-256 64x80, 257-288 96x64, split 2
    ]
)


# At the same lookahead, interleave one W step with its A fragments; A first for o_proj.
# Deferred QKV M97-128 chain -2.3..-2.4%; o_proj M257-320 -1.6..-1.9%,
# M385-448 -4.2..-4.7%. Other rows keep the W-first burst.
_INTERLEAVED_PRIME_ROWS = frozenset(
    (
        (2560, 6144, 4, 4, 1, 3),
        (6144, 2048, 5, 6, 4, 1),
        (6144, 2048, 7, 6, 2, 1),
    )
)


def compile_mxfp8_gemm_decode(
    *,
    N: int,
    K: int,
    RT: int,
    NI: int,
    KW: int,
    KS: int = 1,
    sched_barriers: bool = True,
    LA: tuple[int, int] | None = None,
    A_BF16: bool = False,
    FOLD: int = 1,
    W_CM: int | None = None,
):
    """Kernel for one (N, K) weight, ``RT`` 16-row tiles per workgroup (M <= 16*RT per
    m-block), ``NI`` 16-column tiles per workgroup, ``KW`` K-waves. Grid =
    ``KS * ceil(M / (16*RT)) * launch.n_blocks`` workgroups of ``64*KW`` threads.

    ``KS`` > 1 splits K over workgroups as well (a workgroup then reads only its
    ``K / KS`` of A: what bounds a workgroup at M >= 64 is the A it has to ingest);
    OUT is then the fp32 ``[KS, M, N]`` partial slabs for the split-K reduce kernel.

    ``A_BF16``: A is the bf16 activation itself, row-major [M, K] (rows beyond M read
    zero), quantized in registers right before the MFMA -- the per-32 amax needs the two
    16-K segments a lane holds and their neighbours' (klane q ^ 1 through a 16-lane row
    swap, q ^ 2 through a 32-lane swap), the scale byte is the Triton quantizer's, the
    codes are x / 2^(sb - 127) rounded to nearest even (v_cvt_scalef32_pk_fp8_bf16, the
    per-32 maxima on packed bf16 patterns); A_scale is unused. Saves the quantizer launch at
    decode M (2.1 us of 7.5 at M 4). Every workgroup quantizes its rows again, so the cost
    is the VALU work per step (~70 instructions per lane, for the 16 rows of a tile);
    ``FOLD`` 2 / 4 (M <= 8 / 4, ``RT`` 1): a tile holds 16 / FOLD rows and the lanes of
    MFMA row r + (16 / FOLD) * j quantize step j of every FOLD-step block for row r --
    one load and a FOLD-th of the VALU work per step, the codes and the scale byte move
    to MFMA row r with a DPP row shift right before the MFMA; MFMA rows beyond 16 / FOLD
    compute junk that the store masks.

    LA sets the number of W steps and A blocks in flight. Without an
    explicit entry, fit the deepest pair in the register budget. Each
    row also selects the load order, LDS reduction and store policy.
    """
    keyed = key_tuple({**locals(), "LA": str(LA)}, SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    row = (N, K, RT, NI, KW, KS)
    interleave_prime = row in _INTERLEAVED_PRIME_ROWS and not A_BF16 and LA is None
    a_first_prime = (N, K) == (6144, 2048)
    assert not interleave_prime or (not A_BF16 and FOLD == 1)
    w_cm = W_CACHE_MOD if W_CM is None else W_CM
    assert w_cm in (0, 1, 2), w_cm
    assert K % 256 == 0 and N % (16 * NI) == 0
    KSTEPS = K // 128  # 128-K steps
    assert KSTEPS % (KS * KW) == 0 and (KSTEPS // (KS * KW)) % 2 == 0, (K, KS, KW)
    SW = KSTEPS // (KS * KW)  # steps per K-wave (even: starts on a 256-K scale block)
    # Odd RT is legal only on the quantized-A path, where the A-scale dwords are
    # re-paired to the m-block's parity at load time (module docstring). A_BF16 builds
    # each scale dword itself with the byte at (rt % 2) and stays even-RT.
    assert RT == 1 or RT % 2 == 0 or not A_BF16
    BM = 16 * RT // FOLD  # rows per m-block
    NB = N // (16 * NI)
    SCB = K // 256  # scale blocks (64 dwords) per 32-row / 32-column group
    RP = max(1, RT // 2)  # 32-row scale groups per workgroup
    if RT > 1 and RT % 2 == 1:
        RP = (RT + 1) // 2  # the parity-straddling block needs one group more
    # W scale dwords per step: one per 32-column group, or one per 16-column tile when
    # NI is odd (a group can then straddle two workgroups: each tile shifts its half down)
    CP = NI if NI % 2 else NI // 2
    LA_W, LA_A = LA or _lookahead(
        SW, RT, NI, RP, CP, a_vgprs=16 if A_BF16 else 8,
        reserve=(24 + (8 if FOLD > 1 else 0)) if A_BF16 else 0, fold=FOLD,
    )  # fmt: skip
    assert FOLD in (1, 2, 4) and (
        FOLD == 1 or (A_BF16 and RT == 1 and SW % FOLD == 0)
    ), (FOLD, RT, SW)
    RPT = 16 // FOLD  # rows per 16-row tile
    NA = SW * RT // FOLD  # A blocks per K-wave
    assert 1 <= LA_W <= SW and 1 <= LA_A <= NA, (LA_W, LA_A, SW, RT, FOLD)
    RED_SLOT = RT * NI * 64 * 16  # bytes parked per K-wave
    park_all = row in _PARK_ALL_ROWS and KW * RED_SLOT <= 160 * 1024
    owner_read = not A_BF16 and not park_all and row in _OWNER_READ_ROWS
    out_cm = W_CACHE_MOD if row in _NT_OUT_ROWS else 0
    out_kw = dict(cache_modifier=out_cm) if out_cm else {}
    LDS_BYTES = KW * RED_SLOT if park_all else max(16, (KW - 1) * RED_SLOT)
    assert LDS_BYTES <= 160 * 1024, "K-reduce scratch exceeds the LDS"
    assert N * K <= 0xFFFFFFFF

    # The 80-column N2560 rows share both operands within each XCD's L2 when
    # its contiguous eighth of a column-major, four-row group is a 2D tile block.
    # The same four-row order improves N6144 K2048's 96-column, two-K-wave
    # rows at M385-512. Keep the preceding rows and the four-K-wave QKV tile.
    grouped = (
        KS == 1
        and not A_BF16
        and (
            (
                N == 2560
                and K == 6144
                and NI == 5
                and RT in (4, 6, 7, 8, 9, 10, 11, 12)
                and KW == 3
            )
            or (
                N == 6144
                and K == 2048
                and NI == 6
                and RT in (7, 8)
                and KW == 2
                and w_cm == W_CACHE_MOD
            )
        )
    )

    @fx.struct
    class Shared:
        red: fx.Array[fx.Uint8, LDS_BYTES, 16]

    name = (
        f"flydsl_mxfp8_dec_n{N}_k{K}_rt{RT}_ni{NI}_kw{KW}_ks{KS}_la{LA_W}x{LA_A}"
        + ("sb" if sched_barriers else "")
        + (("_fq" + (str(FOLD) if FOLD > 1 else "")) if A_BF16 else "")
        + (f"_wcm{w_cm}" if w_cm != W_CACHE_MOD else "")
        + ("_g4" if grouped else "")
        + ("_ip" if interleave_prime else "")
        + ("_ont" if out_cm else "")
        + ("_ownread" if owner_read else "")
    )

    # addresses, not tensors (a tensor argument ends the preload): every argument
    # arrives preloaded in SGPRs
    @flyc.kernel(name=name, known_block_size=[64 * KW, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        a_scale_bytes: fx.Int32,
        n_mb: fx.Int32,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_as: fx.Int64,
        arg_a: fx.Int64,
        arg_out: fx.Int64,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        l16, q16 = lane % 16, lane // 16
        if const_expr(KS > 1):
            kz, wg = bx // (n_mb * NB), bx % (n_mb * NB)
            kwave = kz * KW + wave
        else:
            kz, wg, kwave = 0, bx, wave
        if const_expr(grouped):
            # Workgroup w runs on XCD w % 8. Deal each XCD a contiguous
            # eighth of the grouped order, with columns inside four-row groups.
            total = n_mb * NB
            x, q = wg % 8, wg // 8
            base, extra = total // 8, total % 8
            idx = x * base + (x < extra).select(x, extra) + q
            first = (idx // (4 * NB)) * 4
            rows_in = (n_mb - first < 4).select(n_mb - first, fx.Int32(4))
            rem = idx % (4 * NB)
            mb, nb = first + rem % rows_in, rem // rows_in
        else:
            mb, nb = wg // NB, wg % NB
        lane_off = q16 * 256 + l16 * 16  # a lane's 16 B inside a 1 KB block
        k_base = kwave * (SW * 2048)  # this K-wave's first block pair (bytes)

        if const_expr(A_BF16):
            a_rsrc = bo.create_buffer_resource_from_addr(
                arg_a, num_records_bytes=i32_m * (2 * K)
            )
        else:
            a_rsrc = bo.create_buffer_resource_from_addr(
                arg_a, num_records_bytes=n_mb * (BM * K)
            )
        w_rsrc = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=N * K)
        as_rsrc = bo.create_buffer_resource_from_addr(
            arg_as, num_records_bytes=a_scale_bytes
        )
        ws_rsrc = bo.create_buffer_resource_from_addr(
            arg_ws, num_records_bytes=(N // 32) * SCB * 256
        )
        out_rsrc = bo.create_buffer_resource_from_addr(
            arg_out, num_records_bytes=i32_m * (N * (2 if KS == 1 else 4 * KS))
        )

        n16 = [nb * NI + ni for ni in range_constexpr(NI)]
        r16 = [mb * RT + rt for rt in range_constexpr(RT)]
        w_dw = [
            (n16[ni] * (16 * K) + k_base + lane_off) // 4 for ni in range_constexpr(NI)
        ]
        if const_expr(A_BF16):
            # row-major bf16: this lane's row, its 32-byte K segment, this K-wave's first
            # step (folded: the lane's row r and step j of each block)
            a_row, a_fold = l16 % RPT, l16 // RPT
            a_dw = [
                (
                    (r16[rt] * RPT + a_row) * (2 * K)
                    + kwave * (SW * 256)
                    + a_fold * 256
                    + q16 * 32
                )
                // 4
                for rt in range_constexpr(RT)
            ]
            sa_shift = (
                ((a_fold % 2) * 16) if FOLD > 1 else None
            )  # the block step's parity
        else:
            a_dw = [
                (r16[rt] * (16 * K) + k_base + lane_off) // 4
                for rt in range_constexpr(RT)
            ]
        sc_lane = q16 * 16 + l16
        sc_k = kwave * (SW // 2 * 64)  # this K-wave's first 256-K scale block (dwords)
        ws_dw = [
            ((n16[cp if NI % 2 else 2 * cp] // 2) * SCB) * 64 + sc_k + sc_lane
            for cp in range_constexpr(CP)
        ]
        if const_expr(RT > 1 and RT % 2 == 1):
            # odd RT: address the 32-row groups from the m-block's first tile rounded
            # down to even (r16[0] // 2 floors); the parity mix below re-pairs them
            # (const_expr: a bare if is rewritten to a dynamic scf.if whose branch
            # assignments never bind in this scope -> as_dw NameError)
            as_dw = [
                ((r16[0] // 2 + rp) * SCB) * 64 + sc_k + sc_lane
                for rp in range_constexpr(RP)
            ]
        else:
            as_dw = [
                ((r16[2 * rp] // 2) * SCB) * 64 + sc_k + sc_lane
                for rp in range_constexpr(RP)
            ]
        a_par = r16[0] % 2 if RT > 1 and RT % 2 == 1 else None  # m-block parity
        # a 16-column (row) tile of an odd count sits in either half of its 32 group:
        # move its bytes (half, half + 2) down to (0, 2) and select half 0
        w_shift = [(n16[ni] % 2) * 8 for ni in range_constexpr(NI)] if NI % 2 else None
        a_shift = (r16[0] % 2) * 8 if RT == 1 else None

        def load_pair(rsrc, dw, s, nt):
            kw = dict(vec_width=4, dtype=fx.Int32)
            if const_expr(nt):
                kw["cache_modifier"] = w_cm
            return _pack8(
                bo.buffer_load(rsrc, dw, soffset_bytes=s * 2048, **kw),
                bo.buffer_load(rsrc, dw, soffset_bytes=s * 2048 + 1024, **kw),
            )

        def load_scales(rsrc, dws, s, shift):
            vals = [
                fx.Int32(
                    bo.buffer_load(
                        rsrc,
                        dw,
                        vec_width=1,
                        dtype=fx.Int32,
                        soffset_bytes=(s // 2) * 256,
                    )
                )
                for dw in dws
            ]
            if const_expr(shift is None):
                return vals
            if const_expr(isinstance(shift, list)):
                return [v.shrui(sh) for v, sh in zip(vals, shift)]
            return [v.shrui(shift) for v in vals]

        def repair_a_scale(vals, p):
            """Odd RT: re-pair scale dword p to the even-parity layout the MFMA immediates
            assume -- dword p must carry block tiles 2p (bytes 0/2) and 2p+1 (bytes 1/3).
            An odd-parity block shifts every atom by one half: bytes 0/2 come from half 1
            of group p, bytes 1/3 from half 0 of group p+1 (the last pair's byte 1/3 name a
            tile past the block and are never consumed). Called at the dword's first MFMA,
            not at its load, so the load keeps its full look-ahead (VMLEAD)."""
            nxt = vals[p + 1] if p + 1 < RP else vals[p]
            return (a_par == 1).select(
                (vals[p].shrui(fx.Int32(8)) & fx.Int32(0x00FF00FF))
                | ((nxt & fx.Int32(0x00FF00FF)) << 8),
                vals[p],
            )

        def load_w_step(s):
            bb = [load_pair(w_rsrc, w_dw[ni], s, True) for ni in range_constexpr(NI)]
            if const_expr(s % 2 == 0):
                return bb, (
                    load_scales(ws_rsrc, ws_dw, s, w_shift),
                    None if A_BF16 else load_scales(as_rsrc, as_dw, s, a_shift),
                )
            return bb, None

        def load_a(t):
            rt, s = t % RT, (t // RT) * FOLD  # block t: row tile, first step
            if const_expr(A_BF16):
                # the two 16-K segments (K 16q and 64 + 16q of the step), 32 B each, bf16
                return [
                    bo.buffer_load(
                        a_rsrc,
                        a_dw[rt],
                        vec_width=4,
                        dtype=fx.Int32,
                        soffset_bytes=s * 256 + off,
                    )
                    for off in (0, 16, 128, 144)
                ]
            return load_pair(a_rsrc, a_dw[rt], s, False)

        def quantize(raw, rt, s):
            """raw bf16 of (row tile rt, step s) -> (fp8 operand, this MFMA's scale dword)."""
            seg0 = [Vec(raw[0])[i] for i in range(4)] + [
                Vec(raw[1])[i] for i in range(4)
            ]
            seg1 = [Vec(raw[2])[i] for i in range(4)] + [
                Vec(raw[3])[i] for i in range(4)
            ]
            # per-32 groups of this row: pair (q, q ^ 1) holds group q // 2 in segment 0 and
            # group 2 + q // 2 in segment 1; the other pair's values come with the 32-swap
            e0, o0 = _swap16(_amax_bf16(seg0))
            e1, o1 = _swap16(_amax_bf16(seg1))
            own0, own1 = _i32_max(e0, o0), _i32_max(e1, o1)
            (sb0, sc0), (sb1, sc1) = _e8m0_bf16(own0), _e8m0_bf16(own1)
            # the scale byte the MFMA reads from this lane is group q's
            lo0, hi0 = _swap32(sb0)
            lo1, hi1 = _swap32(sb1)
            sbm = (q16 == 0).select(
                sb0, (q16 == 1).select(hi0, (q16 == 2).select(lo1, sb1))
            )
            a_op = _pack8(_quant_bf16(seg0, sc0), _quant_bf16(seg1, sc1))
            if const_expr(FOLD > 1):
                return a_op, sbm << sa_shift
            return a_op, sbm << (8 * (2 * (s % 2) + (rt % 2)))

        # Both operands run ahead of the MFMAs: W by LA_W steps, A by LA_A (step, row
        # tile) blocks in the order the MFMAs consume them; with everything in flight
        # from the start a wave ends when its last block lands, not after one memory
        # latency per step.
        acc = [[None] * NI for _ in range(RT)]
        w_q = [None] * SW
        a_q = [None] * NA
        if const_expr(park_all):
            # K-wave `wave` parks tile i at (wave * RT * NI + i) KB, a lane's 16 B at lane * 16
            park_base = fx.Int32(fx.ptrtoint(smem.red.ptr)) + lane * 16

            def park_tile(i, v):
                llvm.StoreOp(
                    _raw(Vec(v).bitcast(fx.Int32)),
                    llvm.inttoptr(
                        ir.Type.parse("!llvm.ptr<3>"),
                        _raw(fx.Int64(park_base + (wave * (RT * NI) + i) * 1024)),
                    ),
                    alignment=16,
                )

        if const_expr(interleave_prime):
            for p in range_constexpr(max(LA_W, (LA_A + RT - 1) // RT)):
                if const_expr(not a_first_prime and p < LA_W):
                    w_q[p] = load_w_step(p)
                    fx.rocdl.sched_barrier(0)
                for rt in range_constexpr(RT):
                    if const_expr(p * RT + rt < LA_A):
                        a_q[p * RT + rt] = load_a(p * RT + rt)
                fx.rocdl.sched_barrier(0)
                if const_expr(a_first_prime and p < LA_W):
                    w_q[p] = load_w_step(p)
                    fx.rocdl.sched_barrier(0)
        else:
            for s in range_constexpr(LA_W):
                w_q[s] = load_w_step(s)
            for t in range_constexpr(LA_A):
                a_q[t] = load_a(t)
        if const_expr(sched_barriers):
            fx.rocdl.sched_barrier(0)
        sw = sa = None
        held = None  # folded mode: the block's quantized operand and scale dword
        for s in range_constexpr(SW):
            if const_expr(s + LA_W < SW):
                w_q[s + LA_W] = load_w_step(s + LA_W)
            bb, sc = w_q[s]
            if const_expr(s % 2 == 0):
                sw, sa = sc
                if const_expr(RT > 1 and RT % 2 == 1):
                    sa_raw, sa = sa, [None] * RP  # repaired at first use (both steps)
            for rt in range_constexpr(RT):
                if const_expr(FOLD == 1):
                    t = s * RT + rt
                    if const_expr(t + LA_A < NA):
                        a_q[t + LA_A] = load_a(t + LA_A)
                    if const_expr(A_BF16):
                        a_op, sa_v = quantize(a_q[t], rt, s)
                    else:
                        if const_expr(RT > 1 and RT % 2 == 1 and sa[rt // 2] is None):
                            sa[rt // 2] = repair_a_scale(sa_raw, rt // 2)
                        a_op, sa_v = a_q[t], sa[rt // 2]
                    a_q[t] = None
                else:
                    b, j = s // FOLD, s % FOLD
                    if const_expr(j == 0):
                        if const_expr(b + LA_A < NA):
                            a_q[b + LA_A] = load_a(b + LA_A)
                        held = quantize(a_q[b], rt, s)
                        a_q[b] = None
                    if const_expr(j == 0):
                        a_op, sa_v = held
                    else:
                        moved = _row_shl(
                            [Vec(held[0])[i] for i in range(8)] + [held[1]], RPT * j
                        )
                        a_op, sa_v = Vec.from_elements(moved[:8], fx.Int32), moved[8]
                for ni in range_constexpr(NI):
                    acc[rt][ni] = _mfma(
                        bb[ni],
                        a_op,
                        acc[rt][ni],
                        sw[ni if NI % 2 else ni // 2],
                        sa_v,
                        0 if NI % 2 else ni % 2,
                        rt % 2,
                        s % 2,
                    )
                # the loads depend on nothing, so the scheduler would pull later steps'
                # loads up to here: more operands alive than _lookahead budgeted
                if const_expr(sched_barriers):
                    fx.rocdl.sched_barrier(0)
                if const_expr(park_all and s == SW - 1 and rt >= 1):
                    # row tile rt - 1 is final: park it behind row tile rt's NI MFMAs (the
                    # >= 2 * 32 cycles they issue in cover the XDL-write -> LDS-read wait
                    # states, which the compiler cannot see through the asm); the fences
                    # keep the writes there
                    if const_expr(not sched_barriers):
                        fx.rocdl.sched_barrier(0)
                    for ni in range_constexpr(NI):
                        park_tile((rt - 1) * NI + ni, acc[rt - 1][ni])
                    fx.rocdl.sched_barrier(0)
            w_q[s] = None

        def store_tile(i, v):
            rt, ni = i // NI, i % NI
            row = mb * BM + rt * 16 + l16
            valid = row < i32_m if FOLD == 1 else (row < i32_m) & (l16 < RPT)
            col = (nb * NI + ni) * 16 + q16 * 4
            if const_expr(KS == 1):
                bo.buffer_store(
                    v.to(fx.BFloat16).bitcast(fx.Int32),
                    out_rsrc,
                    (row * N + col) * 2,
                    offset_is_bytes=True,
                    mask=valid,
                    **out_kw,
                )
            else:
                bo.buffer_store(
                    v.bitcast(fx.Int32),
                    out_rsrc,
                    ((kz * i32_m + row) * N + col) * 4,
                    offset_is_bytes=True,
                    mask=valid,
                    **out_kw,
                )

        def store_tile_dyn(i, v, live):
            """store_tile for a wave-uniform runtime tile index (``live``: i < RT * NI): the
            lane's part of the offset is fixed, the tile's part goes in the scalar offset"""
            rt_d, ni_d = i // NI, i % NI
            esz = 2 if KS == 1 else 4
            # rows past M: the lane offset is masked out of the buffer (as store_tile's)
            valid = l16 < i32_m - (mb * BM + rt_d * 16)
            if const_expr(FOLD > 1):
                valid = valid & (l16 < RPT)
            if const_expr(live is not None):
                valid = valid & live
            data = (
                v.to(fx.BFloat16).bitcast(fx.Int32) if KS == 1 else v.bitcast(fx.Int32)
            )
            bo.buffer_store(
                data,
                out_rsrc,
                lane_out,
                offset_is_bytes=True,
                mask=valid,
                soffset_bytes=(rt_d * (16 * N) + ni_d * 16) * esz,
                **out_kw,
            )

        if const_expr(park_all):
            last = _pin_accumulators([acc[RT - 1][ni] for ni in range(NI)])
            for ni in range_constexpr(NI):
                park_tile((RT - 1) * NI + ni, last[ni])
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            if const_expr(KS == 1):
                lane_out = ((mb * BM + l16) * N + nb * (NI * 16) + q16 * 4) * 2
            else:
                lane_out = (
                    ((kz * i32_m) + mb * BM + l16) * N + nb * (NI * 16) + q16 * 4
                ) * 4
            n_t = RT * NI
            n_j = -(
                -n_t // KW
            )  # tiles per wave (the last one only for waves < n_t % KW)
            red_base = (
                park_base + wave * 1024
            )  # this wave's first tile, K-wave 0's slot
            # a wave whose last tile index runs past the tiles reads tile n_t - 1 instead
            # and masks the store
            last_i = (wave + (n_j - 1) * KW < n_t).select(
                wave + (n_j - 1) * KW, fx.Int32(n_t - 1)
            )

            def lds_vec(addr):
                return Vec(
                    llvm.load(
                        T.vec(4, T.i32),
                        llvm.inttoptr(
                            ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(addr))
                        ),
                        alignment=16,
                    )
                ).bitcast(fx.Float32)

            # all LDS reads of a group of tiles go out before its first store (the stores
            # would otherwise order every read behind the previous tile's store)
            GROUP = max(1, 24 // KW)
            for j0 in range_constexpr(0, n_j, GROUP):
                js = list(range(j0, min(n_j, j0 + GROUP)))
                parts = []
                for j in js:
                    if const_expr(j * KW + KW <= n_t):
                        base = red_base + j * KW * 1024
                    else:
                        base = park_base + last_i * 1024
                    parts.append(
                        [lds_vec(base + w * n_t * 1024) for w in range_constexpr(KW)]
                    )
                for j, ps in zip(js, parts):
                    v = ps[0]
                    for w in range_constexpr(1, KW):
                        v = v + ps[w]
                    full = j * KW + KW <= n_t
                    store_tile_dyn(
                        wave + j * KW if full else last_i,
                        v,
                        None if full else (wave + j * KW < n_t),
                    )
        else:
            flat = _pin_accumulators(
                [acc[rt][ni] for rt in range(RT) for ni in range(NI)]
            )
            if const_expr(KW > 1):
                # K-reduce: tile i belongs to K-wave i % KW; the other K-waves park their
                # partial sums of it in LDS, the owner adds the KW partials in wave order
                # (the sums one reducing wave made) and stores the tile
                lds_base = fx.Int32(fx.ptrtoint(smem.red.ptr))

                def lds_ptr(i, w):
                    """where K-wave w parks tile i (w != the owner)"""
                    o = i % KW
                    off = (w if w < o else w - 1) * RED_SLOT + i * 1024
                    return llvm.inttoptr(
                        ir.Type.parse("!llvm.ptr<3>"),
                        _raw(fx.Int64(lds_base + off + lane * 16)),
                    )

                def park(w):
                    for i in range_constexpr(RT * NI):
                        if const_expr(i % KW != w):
                            llvm.StoreOp(
                                _raw(Vec(flat[i]).bitcast(fx.Int32)),
                                lds_ptr(i, w),
                                alignment=16,
                            )

                def owned_value(v):
                    if const_expr(owner_read):
                        # Side-effecting AGPR reads stay after the ownership branch.
                        # Other rows retain their compiler-selected copies and ISA.
                        return Vec.from_elements(
                            [_acc_read(v, z) for z in range(4)], fx.Float32
                        )
                    return Vec(v)

                def reduce_store(o):
                    for i in range_constexpr(RT * NI):
                        if const_expr(i % KW == o):
                            v = None
                            for w in range_constexpr(KW):
                                p = (
                                    owned_value(flat[i])
                                    if w == o
                                    else Vec(
                                        llvm.load(
                                            T.vec(4, T.i32), lds_ptr(i, w), alignment=16
                                        )
                                    ).bitcast(fx.Float32)
                                )
                                v = p if v is None else v + p
                            store_tile(i, v)

                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                for w in range_constexpr(KW):
                    if wave == w:
                        park(w)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                for w in range_constexpr(KW):
                    if wave == w:
                        reduce_store(w)
            else:
                for i in range_constexpr(RT * NI):
                    store_tile(i, Vec(flat[i]))

    @flyc.jit
    def launch(
        A: fx.Tensor,
        W: fx.Tensor,
        OUT: fx.Tensor,
        A_scale: fx.Tensor,
        W_scale: fx.Tensor,
        i32_m: fx.Int32,
        a_scale_bytes: fx.Int32,
        n_mb: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_m, a_scale_bytes, n_mb, _addr(W), _addr(W_scale), _addr(A_scale), _addr(A),
            _addr(OUT),
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(64 * KW, 1, 1), stream=stream)  # fmt: skip

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    launch.k_split = KS
    launch.n_blocks = NB
    launch.block_m = BM
    launch.fold = FOLD
    return launch


# gfx950 MXFP8 activation quantizer: bf16 [M, K] row-major -> fp8 e4m3 codes [M, K]
# row-major + e8m0 scales in AITER's shuffled layout (``shuffle_scale_a16w4``: [M/32, K/256,
# klane 4, mlane 16, kpack 2, mpack 2]), what the staged / aiter GEMM kernels take.
#
# A workgroup per 32-row x 256-K tile, by default 16 waves of one row pair each (``rpw``): a
# load instruction covers 2 rows x 512 contiguous bytes (8 full lines; lanes 0-31 row 2j, 32-63
# row 2j + 1, a lane one 16-byte piece = 8 values, a 32-K group = 4 adjacent lanes), then the
# per-32 maximum on the packed bf16 patterns, completed over the quad with two DPP shuffles,
# the Triton quantizer's scale byte from the bf16 pattern of the maximum (the decode kernel's
# helpers) and 8 codes per lane from ``v_cvt_scalef32_pk_fp8_bf16``, stored as 2 rows x 256
# contiguous bytes per instruction. One lane per group drops the scale byte into the tile's
# 256-byte chunk of the shuffled layout in LDS; after a barrier wave 0 reads it back a dword
# per lane and stores the chunk contiguously. Rows beyond M read zero
# and store nowhere (buffer resource bounds); the scale tensor's padded rows get byte 0.
# 64-byte row pieces per instruction (half lines, four klanes per group joined by permlane
# swaps, 32-byte output pieces) run no faster than the Triton kernel: the access pattern, not
# the VALU work, bounds such a kernel.

WAVES = 4  # waves per workgroup (consecutive K blocks of the same 32 rows)
TPW = 1  # tiles per wave (consecutive K blocks, all loads issued up front)
QUAD_SWAP_ADJ = 0xB1  # dpp quad_perm [1, 0, 3, 2]
QUAD_SWAP_PAIR = 0x4E  # dpp quad_perm [2, 3, 0, 1]


def _dpp(v, ctrl):
    return fx.Int32(
        fx.rocdl.update_dpp(
            T.i32, _raw(fx.Int32(0)), _raw(fx.Int32(v)), ctrl, 0xF, 0xF, True
        )
    )


def _quad_max(v):
    """max over the 4 lanes of a quad, in every lane of it"""
    m = _i32_max(v, _dpp(v, QUAD_SWAP_ADJ))
    return _i32_max(m, _dpp(m, QUAD_SWAP_PAIR))


def compile_mxfp8_quant(
    *,
    K: int,
    waves: int = WAVES,
    tpw: int = TPW,
    shuffled: bool = False,
    rpw: int = 32,
):
    """``waves`` per workgroup, ``tpw`` consecutive tiles per wave (their loads all in flight
    together), ``shuffled``: the codes in the weight's
    (16, 16) preshuffled layout for the decode kernel (byte (m, k) at (m // 16) * 16K + (k // 64)
    * 1024 + ((k % 64) // 16) * 256 + (m % 16) * 16 + k % 16; the code buffer then holds the
    row count padded to the decode row's tile, and rows beyond M get zero codes).
    ``rpw`` < 32: rows per wave -- a tile is shared by 32 / rpw waves of one workgroup (one
    tile per workgroup), which puts many short chains in flight instead of a few long ones
    (what the decode-row launches with a handful of tiles need, and what the short K 2048
    rows want at prefill M too); the scale chunk is assembled by all of them and stored by
    wave 0. The default is 2."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert K % 256 == 0 and (K // 256) % tpw == 0
    assert rpw in (2, 4, 8, 16, 32) and (rpw == 32 or tpw == 1)
    KB = K // 256  # 256-K blocks per row
    JP = rpw // 2  # row pairs per wave
    WPT = 32 // rpw  # waves per tile
    WAVES, TPW = (waves, tpw) if rpw == 32 else (WPT, 1)
    name = (f"flydsl_mxfp8_quant_k{K}_w{WAVES}_t{TPW}"
            + ("_sh" if shuffled else "") + (f"_r{rpw}" if rpw < 32 else ""))  # fmt: skip

    @fx.struct
    class Shared:
        sc: fx.Array[fx.Uint8, 256 * (WAVES * TPW if rpw == 32 else 1), 16]

    @flyc.kernel(name=name, known_block_size=[64 * WAVES, 1, 1])
    def kernel(
        X: fx.Tensor,
        Q: fx.Tensor,
        S: fx.Tensor,
        i32_m: fx.Int32,
        q_rows: fx.Int32,
        n_tiles: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        half, piece = lane // 32, lane % 32  # row of the pair, 16-byte piece of its 512
        group = piece // 4  # 32-K group of the 256-K block (0..7)
        if const_expr(rpw == 32):
            tile = (bx * WAVES + wave) * TPW  # this wave's first tile
            wrow = 0
        else:
            tile = bx  # the workgroup's tile, this wave's rows wrow .. wrow + rpw
            wrow = wave * rpw
        mb, kb = tile // KB, tile % KB
        x_rsrc = bo.create_buffer_resource(
            X, max_size=False, num_records_bytes=i32_m * (2 * K)
        )
        q_rsrc = bo.create_buffer_resource(
            Q, max_size=False, num_records_bytes=q_rows * K
        )
        s_rsrc = bo.create_buffer_resource(
            S, max_size=False, num_records_bytes=n_tiles * 256
        )
        row0 = (
            mb * 32 + wrow + half
        )  # this lane's row in its first row pair (pair j: + 2j)
        x_dw = (row0 * (2 * K) + kb * 512 + piece * 16) // 4
        if const_expr(shuffled):
            # this lane's 8 codes: K-chunk of 64 (kb * 4 + piece // 8), 16-chunk (piece % 8) // 2,
            # byte (piece % 2) * 8; the row part is added per row pair below
            q_off = (
                (kb * 4 + piece // 8) * 1024
                + ((piece % 8) // 2) * 256
                + (piece % 2) * 8
            )
        else:
            q_off = row0 * K + kb * 256 + piece * 8  # bytes
        lds_base = fx.Int32(fx.ptrtoint(smem.sc.ptr)) + (
            wave * (256 * TPW) if rpw == 32 else 0
        )
        # the scale byte of (group, row): shuffled chunk position
        # ((klane * 16 + mlane) * 2 + kpack) * 2 + mpack
        sc_pos = ((group % 4) * 16) * 4 + (group // 4) * 2

        def lds_ptr(byte_off):
            return llvm.inttoptr(
                ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(lds_base + byte_off))
            )

        raw = [
            [
                bo.buffer_load(
                    x_rsrc,
                    x_dw,
                    vec_width=4,
                    dtype=fx.Int32,
                    soffset_bytes=t * 512 + j * (2 * 2 * K),
                    cache_modifier=W_CACHE_MOD,
                )  # fmt: skip
                for j in range_constexpr(JP)
            ]
            for t in range_constexpr(TPW)
        ]
        for t in range_constexpr(TPW):
            for j in range_constexpr(JP):
                vals = [Vec(raw[t][j])[i] for i in range(4)]
                sb, scale = _e8m0_bf16(_quad_max(_amax_bf16(vals)))
                if const_expr(shuffled):
                    row = row0 + 2 * j
                    q_addr = q_off + t * 4096 + (row // 16) * (16 * K) + (row % 16) * 16
                else:
                    q_addr = q_off + (t * 256 + j * (2 * K))
                bo.buffer_store(
                    _quant_bf16(vals, scale),
                    q_rsrc,
                    q_addr,
                    offset_is_bytes=True,
                )
                # row of the tile wrow + 2j + half -> mlane (.) % 16, mpack (.) // 16
                m_row = wrow + 2 * j + half
                if piece % 4 == 0:
                    llvm.StoreOp(
                        llvm.TruncOp(
                            T.i8, _raw(sb), llvm.IntegerOverflowFlags.none
                        ).result,
                        lds_ptr(t * 256 + sc_pos + (m_row % 16) * 4 + m_row // 16),
                    )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        if const_expr(rpw < 32):
            fx.gpu.barrier()
            if wave == 0:
                s_val = fx.Int32(llvm.load(T.i32, lds_ptr(lane * 4), alignment=4))
                bo.buffer_store(
                    s_val, s_rsrc, (tile * 64 + lane) * 4, offset_is_bytes=True
                )
        else:
            for t in range_constexpr(TPW):
                s_val = fx.Int32(
                    llvm.load(T.i32, lds_ptr(t * 256 + lane * 4), alignment=4)
                )
                bo.buffer_store(
                    s_val, s_rsrc, ((tile + t) * 64 + lane) * 4, offset_is_bytes=True
                )

    @flyc.jit
    def launch(
        X: fx.Tensor,
        Q: fx.Tensor,
        S: fx.Tensor,
        i32_m: fx.Int32,
        q_rows: fx.Int32,
        n_tiles: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(X, Q, S, i32_m, q_rows, n_tiles).launch(
            grid=(fx.Int64(grid), 1, 1), block=(64 * WAVES, 1, 1), stream=stream
        )

    launch.kernel_name = name
    launch.waves = WAVES
    launch.tpw = TPW
    launch.tiles_per_wg = WAVES * TPW if rpw == 32 else 1
    return launch


DEFAULT_RPW = (
    2  # 16 waves per tile: equal at K 6144, -2..-3% linear at K 2048 (prefill), and
)
# the only way the decode-row launches (a few tiles) keep enough chains in flight
PREFILL_RPW = (
    4  # from PREFILL_ROWS rows: the quantizer alone -6..-12% at K 3072 / 6144 / 8192
)
PREFILL_ROWS = (
    1024  # (M 16384: 29.2 / 53.2 / 67.1 -> 26.9 / 47.1 / 61.2 us), same bytes out
)


@functools.cache
def _launcher(k, shuffled, rpw):
    return compile_mxfp8_quant(K=k, shuffled=shuffled, rpw=rpw)


def quantize(x, quant, scale, shuffled=False, rpw=None):
    """``x`` bf16 [M, K] contiguous -> ``quant`` fp8 [M, K] row-major (or [padded rows, K] in
    the (16, 16) layout when ``shuffled``), ``scale`` uint8 [padded M, K/32] (shuffled scale
    layout); flat views, one launch. The scale tensor's row count sets the tiles."""
    from .compiled import run_compiled

    m, k = x.shape
    if rpw is None:
        rpw = PREFILL_RPW if m >= PREFILL_ROWS and not shuffled else DEFAULT_RPW
    exe = _launcher(k, shuffled, rpw)
    n_tiles = (scale.shape[0] // 32) * (k // 256)
    per_wg = exe.tiles_per_wg
    grid = (n_tiles + per_wg - 1) // per_wg
    u8 = lambda t: t.view(torch.uint8).view(-1)  # noqa: E731
    run_compiled(
        exe,
        u8(x),
        u8(quant),
        u8(scale),
        m,
        quant.shape[0],
        n_tiles,
        grid,
        torch.cuda.current_stream(),
    )


# MXFP8 scale movement for rectangular tiles and the 48-column BF16 epilogue.


class RectScaleGatherLDS(ScaleGatherLDS):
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


class RectScaleLoaderLDS:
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
            ptr = llvm.inttoptr(_lds_ptr_t(), fx.as_ir_value(base + group * 256))
            lo = fx.Int32(llvm.LoadOp(fx.Int32.ir_type, ptr, alignment=4).result)
            if const_expr(self.n_tiles % 2 == 1):
                ptr2 = llvm.inttoptr(
                    _lds_ptr_t(), fx.as_ir_value(base + (group + 1) * 256)
                )
                hi = fx.Int32(llvm.LoadOp(fx.Int32.ir_type, ptr2, alignment=4).result)
                odd = (row % 32) != 0
                packed = (lo.shrui(fx.Int32(8)) & 0x00FF00FF) | ((hi & 0x00FF00FF) << 8)
                lo = odd.select(packed, lo)
            out.append(lo)

        return out

    def read(self, slot):
        return self.read_half(slot, 0), self.read_half(slot, 1)


class RectStoreCLds:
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
        ptr = llvm.inttoptr(
            _lds_ptr_t(),
            fx.as_ir_value(self.w_off[tj] + fx.Int32(buf * self.buf_bytes)),
        )
        llvm.StoreOp(fx.as_ir_value(vec), ptr, alignment=8)

    def _read_store(self, base_row, base_col, ti, h, buf):
        from aiter.ops.flydsl.kernels import buffer_ops as bo

        ptr = llvm.inttoptr(
            _lds_ptr_t(), fx.as_ir_value(self.r_off[h] + fx.Int32(buf * self.buf_bytes))
        )
        vec4 = ir.VectorType.get([4], fx.Int32.ir_type)
        data = Vec(llvm.LoadOp(vec4, ptr, alignment=16).result)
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


# The 192 x 256 QKV and 256 x 192 output projections share a 48-MFMA step.
#
# Each workgroup covers four quadrants. The 48-column quadrant needs padding
# in the LDS store, while the full 64-column quadrant writes all lanes.
# For the 8192-wide projection, a small grid can split each output tile's
# K reduction in half. The first workgroup publishes FP32 partials on the
# same XCD. The second adds them before the single BF16 conversion.


def _read_partial(values, index):
    """Split-K holds the reduced tile in vector registers instead of accumulators."""
    return fx.Float32(Vec(values)[index])


def _spin_nonzero(addr):
    from .device import wait_local

    def load():
        return atomics.load32(addr, 0, "agent")

    def pending(value):
        return value == fx.Int32(0)

    wait_local(load, pending)
    atomics.sync_acquire("agent")


def compile_projection(
    n: int, K: int, grid_max: int = 256, *, single=False, split_k=False
):
    """The smaller dimension uses three 64-wide tiles, the other uses four."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert (n, K) in ((2560, 6144), (6144, 8192), (6144, 2048))
    qkv = n == 2560
    Store = StoreCLds if qkv else RectStoreCLds
    if split_k:
        Store = partial(RectStoreCLds, read=_read_partial)
    single = single or split_k
    assert not single or (n, K) == (6144, 8192)
    N_TILES_A, N_TILES_B = (3, 4) if qkv else (4, 3)
    BLOCK_M = 64 * N_TILES_A
    BLOCK_N = 64 * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    assert K % 256 == 0
    KOFF = K // 2 if split_k else 0
    K_ITERS = (K - KOFF) // BLOCK_K
    KB = K // 256  # scale blocks
    run_k, layout = make_k_loop((N_TILES_A, N_TILES_B), K_ITERS)
    N_ACCUMS = N_TILES_A * N_TILES_B
    assert (
        LDS_BLOCK_M * BLOCK_K <= _LDS_BUF_BYTES
        and LDS_BLOCK_N * BLOCK_K <= _LDS_BUF_BYTES
    )
    # grid_max: workgroups of the launch (256 = one per CU, persistent); a larger value gives
    # every work item its own workgroup (a plain grid), which no co-resident kernel holds back
    GRID_MAX = grid_max
    name = f"flydsl_mxfp8_{BLOCK_M}x{BLOCK_N}_n{n}_k{K}_nt" + (
        "" if grid_max == 256 else f"_g{grid_max}"
    )
    if single:
        name += "_split2" if split_k else "_single"
    SCALE_SLOTS = _SCALE_SLOTS
    OUT_LDS_BYTES = _N_WAVES * 2 * 16 * 32 * 4

    @fx.struct
    class SharedStorage:
        all_lds: fx.Array[fx.Int8, 8 * _LDS_BUF_BYTES, 16]
        scale_lds: fx.Array[fx.Int8, SCALE_SLOTS * _SCALE_SLOT_BYTES, 16]
        out_lds: fx.Array[fx.Int8, OUT_LDS_BYTES, 16]

    @flyc.kernel(name=name)
    def kernel_gemm(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        tile_off: fx.Int32,
        n_work: fx.Int32,
        scr_addr: fx.Int64,
        flg_addr: fx.Int64,
    ):
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        _base_ptr = lds.all_lds.ptr

        def _buf(idx):
            return _Buf(_base_ptr, idx * _LDS_BUF_BYTES)

        a_cur0, a_cur1, a_next0, a_next1 = _buf(0), _buf(1), _buf(2), _buf(3)
        b_cur0, b_cur1, b_next0, b_next1 = _buf(4), _buf(5), _buf(6), _buf(7)

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        n_pid_m = _ceildiv(c_m, BLOCK_M)  # the parent tiles' grid
        n_blocks = _ceildiv(c_n, BLOCK_N)
        grid = _min(fx.Int32(n_work), fx.Int32(GRID_MAX))
        wg = fx.Int32(fx.block_idx.x)
        if const_expr(split_k):
            # both K halves of a tile on one XCD (WG g runs on XCD g % 8)
            _x8 = wg % fx.Int32(8)
            _q8 = wg // fx.Int32(8)
            split = _q8 % fx.Int32(2)
            wg = (_q8 // fx.Int32(2)) * fx.Int32(8) + _x8
            _sp64 = fx.Int64(split)
        my_tiles = (fx.Int32(n_work) - wg + grid - fx.Int32(1)) // grid
        wave_i = wave_id // 2
        wave_j = wave_id % 2

        def tile_coords(t):
            return _xcd_swizzle(n_pid_m, n_blocks, fx.Int32(tile_off) + t)

        def tile_bases(ti, tj):
            """the g2s bases of a tile (row-major A, preshuffled W) and its scale groups"""
            return (
                (ti * BLOCK_M) * K,
                (ti * BLOCK_M + LDS_BLOCK_M) * K,
                (tj * BLOCK_N) * K,
                (tj * BLOCK_N + LDS_BLOCK_N) * K,
            )

        mfma = MfmaRowStationary(N_TILES_A, N_TILES_B)
        _scale_base_ptr = lds.scale_lds.ptr
        scale_gather = RectScaleGatherLDS(
            A_scale,
            B_scale,
            K,
            lane_id,
            wave_id,
            _scale_base_ptr,
            c_m,
            c_n,
            N_TILES_A,
            N_TILES_B,
        )
        if const_expr(split_k):
            _sa_rows = (c_m + fx.Int32(31)) // fx.Int32(32) * fx.Int32(32)
            scale_gather.a_rsrc = fx.as_ir_value(
                bo.create_buffer_resource_from_addr(
                    _addr(A_scale) + _sp64 * fx.Int64(KOFF),
                    num_records_bytes=_sa_rows * fx.Int32(K // 32)
                    - split * fx.Int32(KOFF),
                )
            )
            scale_gather.b_rsrc = fx.as_ir_value(
                bo.create_buffer_resource_from_addr(
                    _addr(B_scale) + _sp64 * fx.Int64(KOFF),
                    num_records_bytes=c_n * fx.Int32(K // 32) - split * fx.Int32(KOFF),
                )
            )
        scale_gather.set_wave_base()
        # the two scale-slot LDS addresses (slot 0 / 1) precomputed once; the
        # gather's K-block offset rides the uniform soffset inside the K loop
        _gm0_s = (
            scale_gather._wave_base_s,
            fx.as_ir_value(
                fx.Int32(scale_gather._wave_base_s) + fx.Int32(_SCALE_SLOT_BYTES)
            ),
        )
        a_scale_ld = RectScaleLoaderLDS(
            N_TILES_A, lane_id, wave_i, _scale_base_ptr, _SCALE_A_REGION
        )
        b_scale_ld = RectScaleLoaderLDS(
            N_TILES_B, lane_id, wave_j, _scale_base_ptr, _SCALE_B_REGION
        )

        def _slot(b):
            return fx.Int32(b) % fx.Int32(SCALE_SLOTS)

        gl_off_a = _global_swizzle(lane_id, wave_id, K, N_TILES_A, False)
        gl_off_b = _global_swizzle(lane_id, wave_id, K, N_TILES_B, True)
        if const_expr(split_k):
            a_rsrc = bo.create_buffer_resource_from_addr(
                _addr(A) + _sp64 * fx.Int64(KOFF),
                num_records_bytes=c_m * fx.Int32(K) - split * fx.Int32(KOFF),
            )
            b_rsrc = bo.create_buffer_resource_from_addr(
                _addr(B_T) + _sp64 * fx.Int64(16 * KOFF),
                num_records_bytes=c_n * fx.Int32(K) - split * fx.Int32(16 * KOFF),
            )
        else:
            a_rsrc = bo.create_buffer_resource(
                A, max_size=False, num_records_bytes=c_m * K
            )
            b_rsrc = bo.create_buffer_resource(
                B_T, max_size=False, num_records_bytes=c_n * K
            )
        a_g2s = G2SLoader(a_rsrc, gl_off_a, N_TILES_A, wave_id)
        b_g2s = G2SLoader(b_rsrc, gl_off_b, N_TILES_B, wave_id)
        a_g2s.set_wave_base(_base_ptr)
        b_g2s.set_wave_base(_base_ptr)
        a_s2r = S2RLoader(wave_i, N_TILES_A)
        b_s2r = S2RLoader(wave_j, N_TILES_B)
        store_c = Store(
            C,
            c_m,
            c_n,
            mfma.idx,
            lds.out_lds.ptr,
            wave_id,
            N_TILES_A,
            N_TILES_B,
            nt=True,
        )

        _one_step = make_k_step(
            mfma,
            (a_g2s, a_s2r, a_scale_ld),
            (b_g2s, b_s2r, b_scale_ld),
            scale_gather,
        )
        bufs0 = (a_cur0, a_cur1, a_next0, a_next1, b_cur0, b_cur1, b_next0, b_next1)

        tile_state = layout.first(
            wg,
            tile_coords,
            tile_bases,
            _g2s_bases,
            bufs0,
            scale_gather,
            _gm0_s,
            _slot,
            (a_g2s, a_s2r, a_scale_ld),
            (b_g2s, b_s2r, b_scale_ld),
        )

        def run_tile(tstate):
            a0f, b0f, b1f, sc, prev_accs = layout.unpack(tstate, 2)
            c10p, c11p = prev_accs
            t_cur = fx.Int32(tstate[-2])
            t_prev = fx.Int32(tstate[-1])
            t_next = t_cur + grid
            ti, tj = tile_coords(t_cur)
            bases = tile_bases(ti, tj)
            G = scale_gather.tile_group(ti * BLOCK_M, tj * BLOCK_N)
            scale_gather.set_tile_voff(G)
            # the next tile (the last tile loads a tile beyond the grid: rows beyond M read
            # zero through the buffer bounds and nothing of it is stored)
            tin, tjn = tile_coords(t_next)
            bases_n = tile_bases(tin, tjn)
            Gn = scale_gather.tile_group(tin * BLOCK_M, tjn * BLOCK_N)
            # the previous tile's c10 / c11 store bases (row beyond M when there is none)
            tip, tjp = tile_coords(t_prev)
            has_prev = t_prev >= fx.Int32(0)
            prev_row1 = fx.arith.select(
                has_prev,
                tip * BLOCK_M + wave_i * (N_TILES_A * 16) + LDS_BLOCK_M,
                fx.Int32(c_m),
            )
            prev_col0 = fx.arith.select(
                has_prev, tjp * BLOCK_N + wave_j * (N_TILES_B * 16), fx.Int32(0)
            )
            prev_col1 = fx.arith.select(has_prev, prev_col0 + LDS_BLOCK_N, fx.Int32(0))
            base_row = ti * BLOCK_M + wave_i * (N_TILES_A * 16)
            base_col = tj * BLOCK_N + wave_j * (N_TILES_B * 16)

            accs = (
                [None] * N_ACCUMS,
                [None] * N_ACCUMS,
                [None] * N_ACCUMS,
                [None] * N_ACCUMS,
            )
            # step 0: zero accumulators, the previous tile's c10 / c11 stores spread over the
            # groups before the new c10 (born in group 2) / c11 (group 3), gather block 1
            prev_thunks = store_c.thunks(c10p, prev_row1, prev_col0) + store_c.thunks(
                c11p, prev_row1, prev_col1
            )
            n_prev3 = (
                len(prev_thunks) + 2
            ) // 3  # over the three groups before the new c11
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                0, a0f, b0f, b1f, sc, accs, bufs0, _g2s_bases(bases, 2), (_gm0_s[1], 256), None, zero_acc=True,
                extra=None if single else lambda g, c00, c01: prev_thunks[n_prev3 * g : n_prev3 * (g + 1)],
            )  # fmt: skip
            # step 1: read block 1
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                1, a0f, b0f, b1f, sc, accs, bufs, _g2s_bases(bases, 3), None, 1
            )
            a0f, b0f, b1f, sc, accs = run_k(
                _one_step, _g2s_bases, _gm0_s, bufs0, bases, a0f, b0f, b1f, sc, accs
            )
            # step K_ITERS - 2 (even): loads of the next tile's step 0, gather of its block 0
            scale_gather.set_tile_voff(Gn)
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                0,
                a0f,
                b0f,
                b1f,
                sc,
                accs,
                bufs0,
                _g2s_bases(bases_n, 0),
                (_gm0_s[0], 0),
                None,
                load_next=not single,
            )
            # step K_ITERS - 1 (odd): loads of the next tile's step 1, read of its block 0;
            # this tile's c00 / c01 stored over the groups after their last MFMAs (c00: 1..3,
            # c01: 2..3; the two quadrants' thunks stay concatenated, they share the LDS buffer)
            n_q3 = (
                2 * store_c.n_thunks + 2
            ) // 3  # thunks per group: two quadrants over 3 groups

            def _last_extra(g, c00, c01):
                # (compile-time python only: no mutable state -- the DSL rewriter turns
                # body-level literals into None -- and every `if` under const_expr)
                if const_expr(g == 0):
                    return ()
                t00 = store_c.thunks(c00, base_row, base_col)
                if const_expr(g == 1):
                    return t00[:n_q3]
                t01 = store_c.thunks(c01, base_row, base_col + LDS_BLOCK_N)
                if const_expr(g == 2):
                    return t00[n_q3:] + t01[: 2 * n_q3 - len(t00)]
                return t01[2 * n_q3 - len(t00) :]

            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                1,
                a0f,
                b0f,
                b1f,
                sc,
                accs,
                bufs,
                _g2s_bases(bases_n, 1),
                None,
                0,
                extra=None if split_k else _last_extra,
                load_next=not single,
                read_next=not single,
            )
            if const_expr(split_k):
                # The first workgroup on each XCD publishes. The second reads
                # the partial and re-arms the stream-local flag for reuse.
                tid = fx.Int32(fx.thread_idx.x)
                FRAG = 4 * N_ACCUMS * 256 * 16  # one WG's partial, bytes
                flg1 = flg_addr + fx.Int64(wg * fx.Int32(32)) * fx.Int64(4)
                is_prod = split == fx.Int32(0)
                is_cons = split == fx.Int32(1)
                my_base = wg * fx.Int32(FRAG) + tid * fx.Int32(16)

                def _publish():
                    for qd in range_constexpr(4):
                        for i in range_constexpr(N_ACCUMS):
                            v = accs[qd][i]
                            f = [_acc_read(v, e) for e in range_constexpr(4)]
                            # One aligned vector per lane, made available at agent scope.
                            word = Vec.from_elements(f, fx.Float32).bitcast(fx.Int32)
                            byte = my_base + fx.Int32((qd * N_ACCUMS + i) * 256 * 16)
                            atomics.store128(scr_addr, byte // 4, word, "agent")

                if is_prod:
                    _publish()
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                fx.gpu.barrier()
                if is_prod:
                    if tid == fx.Int32(0):
                        # Every producer wave has drained its stores. Publish once and
                        # acquire once after a successful poll, as in minimax_m31.gfx950.sync.
                        atomics.sync_release("agent")
                        atomics.store32(flg1, 0, 1, "agent")
                if is_cons:
                    if tid == fx.Int32(0):
                        _spin_nonzero(flg1)
                fx.gpu.barrier()

                def _finish():
                    def _ld(qd):
                        return [
                            atomics.load128(
                                scr_addr,
                                (my_base + fx.Int32((qd * N_ACCUMS + i) * 256 * 16))
                                // 4,
                                "agent",
                            ).bitcast(fx.Float32)
                            for i in range_constexpr(N_ACCUMS)
                        ]

                    def _sum(qd, part):
                        out = []
                        for i in range_constexpr(N_ACCUMS):
                            v = accs[qd][i]
                            own = Vec.from_elements(
                                [_acc_read(v, e) for e in range_constexpr(4)],
                                fx.Float32,
                            )
                            out.append(own + part[i])
                        return out

                    row0 = base_row
                    row1 = base_row + LDS_BLOCK_M
                    col0 = base_col
                    col1 = base_col + LDS_BLOCK_N
                    p0 = _ld(0)
                    p1 = _ld(1)
                    store_c.store(_sum(0, p0), row0, col0)
                    p2 = _ld(2)
                    store_c.store(_sum(1, p1), row0, col1)
                    p3 = _ld(3)
                    store_c.store(_sum(2, p2), row1, col0)
                    store_c.store(_sum(3, p3), row1, col1)

                if is_cons:
                    _finish()
                if is_cons:
                    if tid == fx.Int32(0):
                        # No same-launch reader observes the reset. The next use is
                        # ordered by the kernel boundary on the owning stream.
                        atomics.store32(flg1, 0, 0, "agent")

            new_tile_state = layout.pack(
                a0f, b0f, b1f, sc, (accs[2], accs[3]), (t_next, t_cur)
            )
            return new_tile_state

        if const_expr(single):
            # A single CU round has no previous tile and drains its final
            # two steps without loading the next tile.
            tstate = run_tile(tile_state)
        else:
            for jt, tstate in range(0, my_tiles, 1, init=tile_state):
                tstate = yield run_tile(tstate)

        if const_expr(not split_k):
            # ---- epilogue: the last tile's c10 / c11 ----
            c10_last, c11_last, t_last = layout.last(tstate)
            til, tjl = tile_coords(t_last)
            last_row1 = til * BLOCK_M + wave_i * (N_TILES_A * 16) + LDS_BLOCK_M
            last_col0 = tjl * BLOCK_N + wave_j * (N_TILES_B * 16)
            store_c.store(c10_last, last_row1, last_col0)
            store_c.store(c11_last, last_row1, last_col0 + LDS_BLOCK_N)

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        tile_off: fx.Int32,
        n_work: fx.Int32,
        scratch: fx.Int64,
        flags: fx.Int64,
        stream: fx.Stream,
    ):
        """Launch a contiguous span of output tiles in XCD order."""
        _ = keyed
        grid_x = _min(n_work, fx.Int32(GRID_MAX))
        kernel_gemm(
            A, B_T, C, A_scale, B_scale, c_m, c_n, tile_off, n_work,
            scratch, flags,
            value_attrs={"rocdl.waves_per_eu": 1, "rocdl.flat_work_group_size": "256,256"},
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)  # fmt: skip

    launch.kernel_name = name
    return launch


# 128-row MXFP8 projection with four waves and a four-step pipeline drain.
#
# Output uses a three-panel A ring to fit the wider W tile. QKV can keep
# four panels of both operands in LDS. Both paths accumulate in increasing K.


def compile_tile(n: int, K: int):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert (n, K) in ((6144, 2048), (2560, 6144))
    qkv = n == 2560
    BM, BN = 128, 160 if qkv else 192
    A_SLOTS = 4 if qkv else 3
    GROUP_M = 8
    K_UNROLL = 4 if qkv else 12
    KSTEPS = K // 128
    NA, NB = BM // 32, BN // 32  # MFMA tiles per wave; also DMA rounds per panel
    AB, BB = BM * 128, BN * 128
    CPOL = 2  # Non-temporal stores leave L2 for the next operands.
    pending = (A_SLOTS - 2) * NA + 2 * NB
    name = f"m31_mxfp8_128x{BN}_n{n}_k{K}"

    @fx.struct
    class Shared:
        data: fx.Array[fx.Int8, A_SLOTS * AB + 4 * BB, 16]
        scales: fx.Array[fx.Int8, 8192, 16]

    @flyc.kernel(name=name, known_block_size=(256, 1, 1))
    def kernel(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        AS: fx.Tensor,
        BS: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        tid = fx.Int32(fx.gpu.thread_id("x"))
        wid = fx.Int32(_uniform_i32(tid // 64))
        lane = tid % 64
        wi, wj = wid // 2, wid % 2
        wg = fx.Int32(fx.gpu.block_id("x"))
        nm, nn = (m + BM - 1) // BM, n // BN
        # Workgroup w runs on XCD w%8. Deal contiguous column strips to it,
        # so its CUs share W through L2 rather than reading every W column.
        total = nm * nn
        x, q = wg % 8, wg // 8
        base, extra = total // 8, total % 8
        idx = x * base + (x < extra).select(x, extra) + q
        if const_expr(qkv):
            first = (idx // (GROUP_M * nn)) * GROUP_M
            rows_in = (nm - first < GROUP_M).select(nm - first, fx.Int32(GROUP_M))
            rem = idx % (GROUP_M * nn)
            pi, pj = first + rem % rows_in, rem // rows_in
        else:
            pi, pj = idx % nm, idx // nm
        ar, br = pi * BM, pj * BN
        lds = fx.SharedAllocator().allocate(Shared).peek()
        a0, a1 = _Buf(lds.data.ptr, 0), _Buf(lds.data.ptr, AB)
        b0, b1 = _Buf(lds.data.ptr, A_SLOTS * AB), _Buf(lds.data.ptr, A_SLOTS * AB + BB)
        ag = G2SLoader(
            bo.create_buffer_resource(A, max_size=False, num_records_bytes=m * K),
            _global_swizzle(lane, wid, K, NA, False),
            NA,
            wid,
        )
        bg = G2SLoader(
            bo.create_buffer_resource(B, max_size=False, num_records_bytes=n * K),
            _global_swizzle(lane, wid, K, NB, True),
            NB,
            wid,
        )
        ag.set_wave_base(lds.data.ptr)
        bg.set_wave_base(lds.data.ptr)
        al, bl = S2RLoader(wi, NA), S2RLoader(wj, NB)
        sar = bo.create_buffer_resource(
            AS,
            max_size=False,
            num_records_bytes=((m + 31) // 32 * 32) * (K // 32),
        )
        sbr = bo.create_buffer_resource(
            BS, max_size=False, num_records_bytes=n * (K // 32)
        )
        sp = fx.recast_iter(fx.Int32, lds.scales.ptr)
        is_a = wid == 0
        sr = fx.arith.select(is_a, sar, sbr)
        grp = is_a.select(ar // 32, br // 32 + (wid - 1) * 4) + lane // 16
        svoff = grp * (K // 256) * 256 + (lane % 16) * 16
        swb = _uniform_i32(fx.Int32(fx.ptrtoint(lds.scales.ptr)) + wid * 1024)

        def gather(blk, slot):
            _issue_load(
                fx.as_ir_value(fx.Int32(swb) + slot * 4096),
                fx.as_ir_value(svoff),
                fx.as_ir_value(sr),
                _uniform_i32(blk * 256),
            )

        def scales(kt):
            sa, sb = [], []
            slot = (kt // 2) % 2
            sl = (lane // 16) * 16 + lane % 16
            for i in range_constexpr(NA):
                r = wi * (NA * 16) + i * 16
                off = slot * 1024 + (r // 32) * 64 + sl
                sa.append(fx.Int32(sp[off]).shrui((r % 32) // 16 * 8))
            for j in range_constexpr(NB):
                r = wj * (NB * 16) + j * 16
                off = slot * 1024 + 256 + (r // 32) * 64 + sl
                sb.append(fx.Int32(sp[off]).shrui((r % 32) // 16 * 8))
            return sa, sb

        mf = MfmaRowStationary(NA, NB)
        ag.load(a0, ar * K)
        bg.load(b0, br * K)
        ag.load(a1, ar * K + 128)
        bg.load(b1, br * K + 2048)
        if const_expr(A_SLOTS == 4):
            ag.load(_Buf(lds.data.ptr, 2 * AB), ar * K + 256)
        bg.load(_Buf(lds.data.ptr, A_SLOTS * AB + 2 * BB), br * K + 4096)
        gather(fx.Int32(0), fx.Int32(0))
        gather(fx.Int32(1), fx.Int32(1))
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        rocdl.s_barrier()
        zero = Vec.filled(4, 0.0, fx.Float32)
        init = (
            [fx.as_ir_value(zero)] * (NA * NB)
            + [fx.as_ir_value(v) for v in al.load(a0)]
            + [fx.as_ir_value(v) for v in bl.load(b0, True)]
        )
        if const_expr(A_SLOTS == 3):
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()

        def one_step(it, u, acc, av, bv, final=False):
            kt = fx.Int32(it) + u
            fut, nr = fx.Int32((u + 3) % 4), fx.Int32((u + 1) % 4)
            an = _Buf(lds.data.ptr, fx.Int32((u + A_SLOTS - 1) % A_SLOTS) * AB)
            bn = _Buf(lds.data.ptr, A_SLOTS * AB + fut * BB)
            na_buf = _Buf(
                fx.add_offset(lds.data.ptr, fx.Int32((u + 1) % A_SLOTS) * AB), 0
            )
            nb_buf = _Buf(fx.add_offset(lds.data.ptr, A_SLOTS * AB + nr * BB), 0)
            sa, sb = scales(kt)
            nxt = (kt + 3) % (K // 128)
            if const_expr(not final or u < 5 - A_SLOTS):
                ag.load(an, ar * K + ((kt + A_SLOTS - 1) % KSTEPS) * 128)
            if const_expr(not final or u == 0):
                bg.load(bn, br * K + nxt * 2048)
            # Last four steps retire both rings. After the second step
            # only the final pair of panels can still be in flight.
            wait_loads = (
                ((pending + 1) if u == 0 else (NA + NB if u == 1 else 0))
                if final
                else (pending + (1 if u % 2 == 0 else 0))
            )
            rocdl.s_waitcnt(vmcnt=wait_loads, lgkmcnt=0)
            rocdl.s_barrier()
            if const_expr(u % 2 == 1 and not final):
                # Waves 0-2 gather the packets every wave reads: overwrite the slot of
                # this step's packet only after the barrier, when every wave's reads of
                # it (lgkmcnt(0) above) are complete.
                gather((kt // 2 + 2) % (K // 256), (kt // 2 + 2) % 2)
            anext, bnext = [None] * NA, [None] * NB
            rd = (
                (
                    _s2r_thunks(al, na_buf, anext, NA, False)
                    + _s2r_thunks(bl, nb_buf, bnext, NB, True)
                )
                if not final or u < 3
                else []
            )
            for z, (i, j) in enumerate(mf._order()):
                if const_expr(z < len(rd)):
                    rd[z]()
                # Inline-asm MFMA pins the accumulator in AGPRs.
                acc[i * NB + j] = mf._mfma(
                    av[i], bv[j], acc[i * NB + j], sa[i], sb[j], u % 2, 0, 0
                )
            av, bv = (anext, bnext) if not final or u < 3 else (av, bv)
            return acc, av, bv

        # Unroll a full period of both rings before draining.
        for it, state in range(
            fx.Index(0), fx.Index(KSTEPS - 4), fx.Index(K_UNROLL), init=init
        ):
            acc = list(state[: NA * NB])
            av = list(state[NA * NB : NA * NB + NA])
            bv = list(state[NA * NB + NA :])
            for u in range_constexpr(K_UNROLL):
                acc, av, bv = one_step(it, u, acc, av, bv)
            state = (
                yield acc
                + [fx.as_ir_value(v) for v in av]
                + [fx.as_ir_value(v) for v in bv]
            )
        acc = list(state[: NA * NB])
        av = list(state[NA * NB : NA * NB + NA])
        bv = list(state[NA * NB + NA :])
        for u in range_constexpr(4):
            acc, av, bv = one_step(fx.Int32(KSTEPS - 4), u, acc, av, bv, final=True)
        results = (
            acc + [fx.as_ir_value(v) for v in av] + [fx.as_ir_value(v) for v in bv]
        )

        # All DMAs and fragment reads finish before the operand ring becomes output LDS.
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        rocdl.s_barrier()
        p16 = fx.recast_iter(fx.Int16, lds.data.ptr)
        for i in range_constexpr(NA):
            for j in range_constexpr(NB):
                a = Vec(results[i * NB + j]).to(fx.BFloat16).bitcast(fx.Int16)
                for z in range_constexpr(4):
                    # MFMA is W*A^T: lane%16 is row, 4*(lane//16)+z is column.
                    rr = wi * (NA * 16) + i * 16 + lane % 16
                    cc = wj * (NB * 16) + j * 16 + 4 * (lane // 16) + z
                    if const_expr(qkv):
                        p16[rr * BN + cc] = a[z]
                    else:
                        p16[rr * BN + (cc ^ ((rr % 8) * 8))] = a[z]
        rocdl.s_waitcnt(lgkmcnt=0)
        rocdl.s_barrier()
        out = bo.create_buffer_resource(C, max_size=False, num_records_bytes=m * n * 2)
        p32 = fx.recast_iter(fx.Int32, lds.data.ptr)
        for z in range_constexpr(BM * BN // 2048):
            lin = (tid + z * 256) * 8
            rr, cc = lin // BN, lin % BN
            off = ((ar + rr) * n + br + cc) // 2
            if const_expr(qkv):
                read = lin // 2
            else:
                read = (rr * BN + (cc ^ ((rr % 8) * 8))) // 2
            v = Vec.from_elements([p32[read + i] for i in range(4)], fx.Int32)
            bo.buffer_store(v, out, off, cache_modifier=CPOL)

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        AS: fx.Tensor,
        BS: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(A, B, C, AS, BS, m, n, value_attrs={"rocdl.waves_per_eu": 1}).launch(
            grid=(((m + BM - 1) // BM) * (n // BN), 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    launch.kernel_name = name
    return launch


# MXFP8 N6144 K2048 GEMM on 64x48 tiles and immutable activation LDS.
#
# All four waves stage A and two 32-column/row scale groups. Three waves then
# compute 64x16 columns each, with the fourth finished after the only barrier.
# A 139264-byte allocation keeps one workgroup per CU. The M97-128 producer's
# 64-row codes, scale layouts, increasing-K accumulation and BF16 output stay
# unchanged. The constants come from a cold-weight screen.

# Fixed at weight shape, independent of M. Weight cache 2 is non-temporal.
_N, _K, _BLOCK_M, _BLOCK_N = 6144, 2048, 64, 48
_LOOKAHEAD_W, _WEIGHT_CACHE_MOD = 8, 2


def compile_mxfp8_gemm_n6144_k2048_astage():
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    LA, WCM = _LOOKAHEAD_W, _WEIGHT_CACHE_MOD
    N, K, BM, BN = _N, _K, _BLOCK_M, _BLOCK_N
    NA, SW, SCB, AB = BM // 16, K // 128, K // 256, BM * 128
    name = "flydsl_mxfp8_astage_n6144_k2048_64x48_nw3_svec"

    @fx.struct
    class Shared:
        a: fx.Array[fx.Int8, SW * AB, 16]
        scales: fx.Array[fx.Int32, 2048, 16]

    @flyc.kernel(name=name, known_block_size=(256, 1, 1))
    def kernel(
        A: fx.Tensor,
        W: fx.Tensor,
        C: fx.Tensor,
        AS: fx.Tensor,
        WS: fx.Tensor,
        m: fx.Int32,
    ):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // 64))
        bx = fx.block_idx.x
        nm = (m + BM - 1) // BM
        nn = N // BN
        nt = nm * nn
        x, q = (bx % 8, bx // 8)
        per, extra = (nt // 8, nt % 8)
        idx = x * per + (x < extra).select(x, extra) + q
        mi, ni = (idx % nm, idx // nm)
        ar, br = (mi * BM, ni * BN)
        sm = fx.SharedAllocator().allocate(Shared).peek()
        a_r = bo.create_buffer_resource(
            A, max_size=False, num_records_bytes=nm * BM * K
        )
        w_r = bo.create_buffer_resource(W, max_size=False, num_records_bytes=N * K)
        as_r = bo.create_buffer_resource(
            AS, max_size=False, num_records_bytes=(m + 31) // 32 * 32 * (K // 32)
        )
        ws_r = bo.create_buffer_resource(
            WS, max_size=False, num_records_bytes=N * (K // 32)
        )
        out_r = bo.create_buffer_resource(
            C, max_size=False, num_records_bytes=m * N * 2
        )
        ag = G2SLoader(a_r, _global_swizzle(lane, wave, K, 2, True), 2, wave)
        ag.set_wave_base(sm.a.ptr)
        for z in range_constexpr(SW):
            ag.load(_Buf(sm.a.ptr, z * AB), ar * K + z * 2048)
        # Two immutable 4-KB packets: 64 rows of A scales and the 64 columns
        # surrounding this tile's 48 W columns. Each staging wave moves 1 KB.
        lds16 = fx.logical_divide(
            fx.make_view(sm.scales.ptr, fx.make_layout(2048, 1)),
            fx.make_layout(4, 1),
        )
        atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        for kind in range_constexpr(2):
            src = as_r if kind == 0 else ws_r
            group = ar // 32 if kind == 0 else br // 32
            value = bo.buffer_load(
                src,
                group * SCB * 64 + wave * 256 + lane * 4,
                vec_width=4,
                dtype=fx.Int32,
            )
            rmem = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
            rmem.store(value)
            fx.copy(atom, rmem, fx.slice(lds16, (None, kind * 256 + wave * 64 + lane)))
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        rocdl.s_barrier()
        # Every staging write has completed. The arrays never refill, so the
        # fourth wave can finish while the other three read the shared panels.
        if wave < 3:
            al = S2RLoader(fx.Int32(0), NA)
            l16, q16 = (lane % 16, lane // 16)
            lo = q16 * 256 + l16 * 16
            n16 = br // 16 + wave
            woff = n16 * 16 * K + lo
            scales_a = [
                [
                    fx.Int32(sm.scales.ptr[(r * SCB + z) * 64 + lane])
                    for r in range_constexpr(2)
                ]
                for z in range_constexpr(SW // 2)
            ]
            # A 48-column tile can start on the odd half of a 32-column group.
            scales_w = [
                fx.Int32(
                    sm.scales.ptr[1024 + ((n16 // 2 - br // 32) * SCB + z) * 64 + lane]
                ).shrui(n16 % 2 * 8)
                for z in range_constexpr(SW // 2)
            ]

            def load_w(kt):
                return _pack8_dwords(
                    Vec(
                        bo.buffer_load(
                            w_r,
                            woff // 4,
                            vec_width=4,
                            dtype=fx.Int32,
                            soffset_bytes=kt * 2048,
                            cache_modifier=WCM,
                        )
                    ),
                    Vec(
                        bo.buffer_load(
                            w_r,
                            woff // 4 + 256,
                            vec_width=4,
                            dtype=fx.Int32,
                            soffset_bytes=kt * 2048,
                            cache_modifier=WCM,
                        )
                    ),
                )

            wq = [load_w(z) for z in range_constexpr(LA)]
            av = al.load(_Buf(sm.a.ptr, 0), True)
            zero = Vec.filled(4, 0.0, fx.Float32)
            acc = [fx.as_ir_value(zero)] * NA
            mf = MfmaRowStationary(NA, 1)
            for kt in range_constexpr(SW):
                if const_expr(kt + LA < SW):
                    wq.append(load_w(kt + LA))
                an = [None] * NA
                rd = _s2r_thunks(
                    al,
                    _Buf(fx.add_offset(sm.a.ptr, (kt + 1) % SW * AB), 0),
                    an,
                    NA,
                    True,
                )
                for z, (i, j) in enumerate(mf._order()):
                    if const_expr(z < len(rd)):
                        rd[z]()
                    acc[i] = mf._mfma(
                        av[i],
                        wq[kt],
                        acc[i],
                        scales_a[kt // 2][i // 2],
                        scales_w[kt // 2],
                        kt % 2,
                        i % 2,
                        0,
                    )
                # Four MFMAs have only four interleave slots for eight A reads.
                # Finish the other reads before carrying the next panel.
                for z in range_constexpr(NA, len(rd)):
                    rd[z]()
                av = an
            flat = _pin_accumulators(acc)
            for i in range_constexpr(NA):
                row = ar + i * 16 + l16
                col = br + wave * 16 + q16 * 4
                bo.buffer_store(
                    Vec(flat[i]).to(fx.BFloat16).bitcast(fx.Int32),
                    out_r,
                    (row * N + col) // 2,
                    mask=row < m,
                )

    @flyc.jit
    def launch_gemm_n6144_k2048_astage(
        A: fx.Tensor,
        W: fx.Tensor,
        C: fx.Tensor,
        AS: fx.Tensor,
        WS: fx.Tensor,
        m: fx.Int32,
        a_scale_bytes: fx.Int32,
        n_mb: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        # Keep the direct kernel's launcher ABI, including its shape scalars.
        _ = keyed
        kernel(A, W, C, AS, WS, m).launch(
            grid=(fx.Int64(grid), 1, 1), block=(256, 1, 1), stream=stream
        )

    launch_gemm_n6144_k2048_astage.kernel_name = name
    launch_gemm_n6144_k2048_astage.k_split = 1
    launch_gemm_n6144_k2048_astage.n_blocks = N // BN
    launch_gemm_n6144_k2048_astage.block_m = BM
    launch_gemm_n6144_k2048_astage.fold = 1
    return launch_gemm_n6144_k2048_astage


# MXFP8 A x MXFP8 B preshuffle GEMM (gfx950): per-32 E8M0 scales folded into a scaled
# 16x16x128 fx.gemm; A streams global->LDS via double-buffered async DMA. Layout matches the
# host preshuffle (shuffle_weight(., (16, 16)) + shuffle_scale_a16w4).

_DTYPE_SHORT = {"bf16": "B16", "fp16": "F16"}


def make_kernel_name(
    tile_m, tile_n, tile_k, out_dtype, waves_per_eu, xcd_swizzle=0, split_k=1
):
    """Match the symbol naming used by the upstream AITER kernel (fp8 x fp8)."""
    return (
        f"flydsl_mxpsh_{tile_m}x{tile_n}x{tile_k}_F8_F8"
        f"_{_DTYPE_SHORT[out_dtype]}_w{waves_per_eu}"
        f"_x{xcd_swizzle}_sk{split_k}"
    )


def _scale_mma_atoms():
    """16 (opsel_a, opsel_b) scaled-MFMA atoms, fp8 x fp8."""
    return {
        (osa, osb): fx.make_mma_atom(
            fx.rocdl.cdna4.MFMA_Scale(
                16, 16, 128, Float8E4M3FN, Float8E4M3FN, opsel_a=osa, opsel_b=osb
            )
        )
        for osa in range(4)
        for osb in range(4)
    }


def _bq_view(arg_bq_addr, row_elems, KH4, k_tiles, k_halves, pair):
    """Preshuffled B view for one N-row tile; index [l//16, l%16, kt, half, p, None] -> i32[4].

    `pair` = K0 blocks per 128-K MFMA: 2 for fp8 B (lo/hi halves packed into i32[8] by
    load_b). K0 blocks (256 i32 each) run contiguously along K as ((kt*k_halves + kh)*pair + p).
    """
    col_base = rocdl.readfirstlane(T.i32, row_elems * KH4)
    i32_ptr_ty = fx.PointerType.get(
        T.i32, address_space=fx.AddressSpace.Global, alignment=16
    )
    off_i64 = fx.Int64(col_base)
    base_iter = fx.inttoptr(i32_ptr_ty, arg_bq_addr + off_i64 * fx.Int64(4))
    shape = (4, 16, k_tiles, k_halves, pair, 4)
    strides = (64, 4, k_halves * pair * 256, pair * 256, 256, 1)
    view = fx.Tensor(fx.make_view(base_iter, fx.make_layout(shape, strides)))
    return fx.rocdl.make_buffer_tensor(view, max_size=False)


def _make_launch_gemm():
    keyed = key_tuple(locals(), SOURCES)

    @flyc.jit
    def launch_gemm(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_scale_a: fx.Pointer,
        arg_scale_b: fx.Pointer,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        stream: fx.Stream,
        N: Constexpr[int],
        K: Constexpr[int],
        tile_m: Constexpr[int],
        tile_n: Constexpr[int],
        tile_k: Constexpr[int],
        out_dtype: Constexpr[str],
        waves_per_eu: Constexpr[int],
        xcd_swizzle: Constexpr[int],
        k_batch: Constexpr[int] = 1,
    ):
        """Direct @flyc.jit launcher. Operands are fx.Pointer (pass ptr_arg(t): raw data_ptr, no
        per-launch DLPack). Compile once with flyc.compile, then cf(*runtime). Row-major fp8 A x
        preshuffled fp8 B, e8m0 scales, contiguous [M, N] C. waves_per_eu<=0 = unset.
        """
        _ = keyed
        BM, BN, BK = tile_m, tile_n, tile_k
        if const_expr(out_dtype == "bf16"):
            out_elem = BFloat16
        else:
            out_elem = Float16

        # Row sizes + read_a fragment layout (i32 units): fp8 reads two b128 halves -> i32[A_NDW].
        a_row_bytes, A_ROW_B = K, BK
        A_GK_I32, A_KH_I32, A_HI_OFF, A_NDW = 4, 32, 16, 8

        A_LDS_B = (
            BM * A_ROW_B
        )  # LDS A buffer bytes (row-major [m][col], shared by 4 N-waves)
        A_ROW_I32 = A_ROW_B // 4
        k_blk16 = A_ROW_B // 16
        # B fragment layout: fp8 B needs i32[8] (two K0 blocks / 128-K MFMA).
        b_row_bytes, B_NDW, B_BLK_PER_MMA = K, 8, 2
        KH4 = b_row_bytes // 4  # i32 per N-row in preshuffled B
        K_TILES = K // BK
        # split-K (k_batch>1): each grid.z split reduces k_tiles_local = K_TILES//k_batch
        # K-tiles and writes an fp32 partial slab to arg_c (viewed as [k_batch, M, N]);
        # a follow-up reduce kernel sums the k_batch slabs -> bf16 out. K/k_batch is 256-K
        # aligned (see fits_shape), so a split boundary lands on whole tiles + scale chunks.
        assert K_TILES % k_batch == 0, "K_TILES must be divisible by k_batch"
        k_tiles_local = K_TILES // k_batch
        k_halves = BK // 128  # 16x16x128 MFMA k-steps per K-tile
        # e8m0 scales are 256-K granular, B 128-K: tiles_per_chunk K-tiles share a word (hi/lo 16b = 128-K half).
        tiles_per_chunk = 256 // BK  # 1 for tile_k=256, 2 for tile_k=128
        m_chunks = BM // 16
        num_waves = min(4, BN // 16)
        num_threads = num_waves * 64
        num_acc_n = (BN // num_waves) // 16  # 16-col n-subblocks per wave
        _sc_k0 = 64  # e8m0 dwords per 256-K chunk of a 32-row group
        _scale_chunk_dw = (
            (K + 255) // 256
        ) * _sc_k0  # e8m0 stride per 32-row group, dwords
        _b_sc_rows = N // 32  # B scale super-rows
        n_coop = A_LDS_B // num_threads // 16  # 16B cooperative loads per thread
        n_pairs = max(1, num_acc_n // 2)
        m_pairs = max(1, m_chunks // 2)

        # Scheduler counts per loop iter: MFMAs, A LDS reads/thread (fp8: 2 per (mi,kh)), gmem loads.
        sched_mfma_total = k_halves * m_chunks * num_acc_n
        a_ds_per = 2
        sched_num_ds_load = m_chunks * k_halves * a_ds_per
        sched_num_gmem = (
            n_coop + num_acc_n * k_halves * B_BLK_PER_MMA + m_pairs + n_pairs
        )

        @fx.struct
        class SharedA:
            a0: fx.Array[Int8, A_LDS_B, 16]
            a1: fx.Array[Int8, A_LDS_B, 16]

        # Name the GPU symbol after the tuned-CSV kernelName instead of letting FlyDSL
        # fall back to "kernel_gemm_<id>" -- otherwise every config profiles under the
        # same symbol and rocprof/att traces can't tell them apart.
        _kname = make_kernel_name(
            BM, BN, BK, out_dtype, waves_per_eu, xcd_swizzle, k_batch
        )

        @flyc.kernel(name=_kname)
        def kernel_gemm(
            arg_c: fx.Int64,
            arg_a: fx.Int64,
            arg_b: fx.Int64,
            arg_scale_a: fx.Int64,
            arg_scale_b: fx.Int64,
            i32_m: fx.Int32,
            i32_n: fx.Int32,
        ):
            scale_atoms = _scale_mma_atoms()

            tid = fx.Int32(fx.thread_idx.x)
            bid_x, bid_y, bid_z = fx.block_idx
            # split-K: grid.z = k_batch; bid_z selects this split's K range [kt0, kt0+k_tiles_local).
            # When k_batch==1, kt0 folds to 0 (no-split codegen).
            if const_expr(k_batch > 1):
                _ = (
                    bid_z // k_batch
                )  # traced, unused (the batch index of AITER's strided batches)
                kt0 = fx.Int32(bid_z % k_batch) * fx.Int32(k_tiles_local)
            else:
                kt0 = fx.Int32(0)
            wave = rocdl.readfirstlane(T.i32, tid // 64)
            lane = tid % 64
            lane_div_16 = lane // 16
            lane_mod_16 = lane % 16
            # XCD swizzle: remap (bid_x, bid_y) for L2-cache reuse (no-op when xcd_swizzle<=0).
            if const_expr(xcd_swizzle > 0):
                from sgl_amd_mono.common.ops import remap_gemm_tiles

                _bx, _by = remap_gemm_tiles(
                    fx.Index(bid_x),
                    fx.Index(bid_y),
                    fx.Index(i32_m),
                    tile_m=BM,
                    tile_n=BN,
                    N=N,
                    xcd_swizzle=xcd_swizzle,
                )
                bx_m = fx.Int32(_bx) * BM
                by_n = fx.Int32(_by) * BN
            else:
                bx_m = bid_x * BM
                by_n = bid_y * BN

            a_rstride = fx.Int32(a_row_bytes)
            sca_rstride = fx.Int32(_scale_chunk_dw)

            # A source view, bound to the last valid M row (ragged M OOB -> 0).
            _i8g = fx.PointerType.get(
                T.i8, address_space=fx.AddressSpace.Global, alignment=16
            )
            a_nrec = fx.Int64(i32_m) * fx.Int64(a_row_bytes)
            a_flat = fx.rocdl.make_buffer_tensor(
                fx.Tensor(
                    fx.make_view(
                        fx.inttoptr(_i8g, arg_a),
                        fx.make_layout(65536 * a_row_bytes, 1),
                    )
                ),
                max_size=False,
                num_records_bytes=a_nrec,
            )
            a_flat_div = fx.logical_divide(a_flat, fx.make_layout(1, 1))
            lds = fx.SharedAllocator().allocate(SharedA).peek()
            # A-LDS modeled as i32 (16B = 4 i32): fx.copy is dtype-agnostic, only the MMA cares.
            sA0_i32 = fx.recast_iter(Int32, lds.a0.ptr)
            lds_db = fx.Int32(fx.ptrtoint(lds.a1.ptr)) - fx.Int32(
                fx.ptrtoint(lds.a0.ptr)
            )  # ping/pong byte stride
            lds_db_i32 = lds_db // 4
            lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), Int32)
            dma_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
            _i8s = fx.PointerType.get(Int8.ir_type, fx.AddressSpace.Shared, 512)
            sA0_i8 = fx.recast_iter(_i8s, lds.a0.ptr)

            def _iter_of(parity):  # parity in {0,1} (runtime) -> i32 LDS iterator
                return fx.add_offset(sA0_i32, parity * lds_db_i32)

            def _lds_view(base_iter, off_i32):
                return fx.make_view(
                    fx.add_offset(base_iter, off_i32), fx.make_layout(4, 1)
                )

            # Async A: gmem->LDS DMA (buffer_load_lds); issued after B/scale loads to overlap the MFMAs.
            def dma_a_to_lds(kt, parity):
                base_off = rocdl.readfirstlane(
                    T.i32, parity * lds_db + wave * (64 * 16)
                )
                lds_ptr = fx.add_offset(sA0_i8, base_off)
                base_k_byte = kt * A_ROW_B
                for i in range_constexpr(n_coop):
                    if const_expr(i > 0):
                        lds_ptr = fx.add_offset(lds_ptr, fx.Int32(num_threads * 16))
                    lin = (i * num_threads + tid) * 16
                    row = lin // A_ROW_B
                    col = lin % A_ROW_B
                    col = col ^ ((row % k_blk16) * 16)
                    gmem_byte = (bx_m + row) * a_rstride + base_k_byte + col
                    dst = fx.make_view(lds_ptr, fx.make_layout(1, 1))
                    src = fx.slice(a_flat_div, (None, gmem_byte))
                    fx.copy(dma_atom, src, dst)

            def _read16(base_iter, off_i32):
                # ds_read_b128 straight into an i32[4] register fragment.
                t = fx.make_rmem_tensor(4, Int32)
                fx.copy(lds_copy, _lds_view(base_iter, off_i32), t)
                return t

            def read_a(parity):
                base_iter = _iter_of(parity)
                av = []
                for mi in range_constexpr(m_chunks):
                    for kh in range_constexpr(k_halves):
                        row = mi * 16 + lane_mod_16
                        row_base = row * A_ROW_I32
                        lo_blk = kh * (A_KH_I32 // 4) + lane_div_16 * (A_GK_I32 // 4)
                        off = row_base + (lo_blk ^ (row % k_blk16)) * 4
                        # fp8: pack two halves (64 K apart, f8f6f4 ABI) into i32[A_NDW].
                        hi_off = (
                            row_base + ((lo_blk + A_HI_OFF // 4) ^ (row % k_blk16)) * 4
                        )
                        lo = Vec(fx.memref_load_vec(_read16(base_iter, off)))
                        hi = Vec(fx.memref_load_vec(_read16(base_iter, hi_off)))
                        t = fx.make_rmem_tensor(A_NDW, Int32)
                        t.store(lo.shuffle(hi, list(range(A_NDW))))
                        av.append(t)
                return av

            n_col_base = by_n + wave * (BN // num_waves)
            bq_views = [
                _bq_view(
                    arg_b, n_col_base + ni * 16, KH4, K_TILES, k_halves, B_BLK_PER_MMA
                )
                for ni in range_constexpr(num_acc_n)
            ]
            b_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), 32)
            bs_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)

            # e8m0 scale buffers bounded to real size (OOB rows read 0); scale_a to the last 32-row chunk.
            _i32g = fx.PointerType.get(
                T.i32, address_space=fx.AddressSpace.Global, alignment=4
            )
            _sc_layout = fx.make_layout(1 << 28, 1)
            _a_sc_chunks = (i32_m + 31) // 32
            a_sc_nrec = fx.Int64(_a_sc_chunks) * fx.Int64(_scale_chunk_dw) * fx.Int64(4)
            b_sc_nrec = fx.Int64(_b_sc_rows * _scale_chunk_dw * 4)
            sa_flat = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(
                    fx.Tensor(
                        fx.make_view(fx.inttoptr(_i32g, arg_scale_a), _sc_layout)
                    ),
                    max_size=False,
                    num_records_bytes=a_sc_nrec,
                ),
                fx.make_layout(1, 1),
            )
            sb_flat = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(
                    fx.Tensor(
                        fx.make_view(fx.inttoptr(_i32g, arg_scale_b), _sc_layout)
                    ),
                    max_size=False,
                    num_records_bytes=b_sc_nrec,
                ),
                fx.make_layout(1, 1),
            )
            a_sc_base = [
                (bx_m // 32 + mp) * sca_rstride for mp in range_constexpr(m_pairs)
            ]
            nsb = (by_n + wave * (BN // num_waves)) // 32
            b_sc_base = [
                (nsb + np) * _scale_chunk_dw for np in range_constexpr(n_pairs)
            ]
            sc_lane = lane_div_16 * 16 + lane_mod_16

            n_acc = m_chunks * num_acc_n

            def load_b(kt):
                # buffer_load_dwordx4 into i32[4] frags; fp8 B packs two K0 blocks (lo/hi, 64 K
                # apart, f8f6f4 ABI) into i32[8] — same shuffle as read_a's fp6/fp8 A path.
                ops = []
                for ni in range_constexpr(num_acc_n):
                    for kh in range_constexpr(k_halves):
                        lo = fx.make_rmem_tensor(4, Int32)
                        fx.copy_atom_call(
                            b_copy,
                            bq_views[ni][lane_div_16, lane_mod_16, kt, kh, 0, None],
                            lo,
                        )
                        # fp8: lo ++ hi -> i32[B_NDW]
                        hi = fx.make_rmem_tensor(4, Int32)
                        fx.copy_atom_call(
                            b_copy,
                            bq_views[ni][lane_div_16, lane_mod_16, kt, kh, 1, None],
                            hi,
                        )
                        t = fx.make_rmem_tensor(B_NDW, Int32)
                        t.store(
                            Vec(fx.memref_load_vec(lo)).shuffle(
                                Vec(fx.memref_load_vec(hi)), list(range(B_NDW))
                            )
                        )
                        ops.append(t)
                return ops

            def load_sc(chunk_kt):
                # (sa, sb) e8m0 words per m-/n-pair for one 256-K chunk (uniform base -> SGPR soffset).
                koff_a = chunk_kt * _sc_k0
                koff_b = chunk_kt * _sc_k0
                sa = [
                    Vec(
                        fly.copy_atom_call_ssa(
                            [T.vec(1, T.i32)],
                            bs_copy,
                            sa_flat[
                                None,
                                rocdl.readfirstlane(T.i32, a_sc_base[mp] + koff_a)
                                + sc_lane,
                            ],
                        )
                    )[0]
                    for mp in range_constexpr(m_pairs)
                ]
                sb = [
                    Vec(
                        fly.copy_atom_call_ssa(
                            [T.vec(1, T.i32)],
                            bs_copy,
                            sb_flat[
                                None,
                                rocdl.readfirstlane(T.i32, b_sc_base[np] + koff_b)
                                + sc_lane,
                            ],
                        )
                    )[0]
                    for np in range_constexpr(n_pairs)
                ]
                return sa, sb

            def compute(accs, av, bv, sa_v, sb_v, scale_shift=None):
                # tile_k=128: shift the active 128-K half of the shared 256-K word into the opsel's low bytes.
                if const_expr(scale_shift is not None):
                    sa_v = [v.shrui(scale_shift) for v in sa_v]
                    sb_v = [v.shrui(scale_shift) for v in sb_v]
                if const_expr(BN < 128):
                    _bnsh = ((by_n + wave * (BN // num_waves)) % 32) // 16 * 8
                    sb_v = [v.shrui(_bnsh) for v in sb_v]
                # kh OUTERMOST: consecutive MFMAs hit distinct accumulators (dense issue). Each
                # scaled MFMA = fx.gemm over rank-1 i32[4] A/B frags, e8m0 word on scale_a=/scale_b=.
                c_frags = [
                    fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(n_acc)
                ]
                for idx in range_constexpr(n_acc):
                    c_frags[idx].store(Vec(accs[idx]))
                for kh in range_constexpr(k_halves):
                    for ni in range_constexpr(num_acc_n):
                        np_i, in_b = ni // 2, ni % 2
                        for mi in range_constexpr(m_chunks):
                            mp_i, im = mi // 2, mi % 2
                            cf = c_frags[mi * num_acc_n + ni]
                            fx.gemm(
                                scale_atoms[(kh * 2 + im, kh * 2 + in_b)],
                                cf,
                                av[mi * k_halves + kh],
                                bv[ni * k_halves + kh],
                                cf,
                                scale_a=sa_v[mp_i],
                                scale_b=sb_v[np_i],
                            )
                for idx in range_constexpr(n_acc):
                    accs[idx] = c_frags[idx].load().ir_value()
                return accs

            def hot_loop_scheduler():
                # Interleave the MFMAs with the tile's vmem + A-LDS loads: preload all hints, then issue MFMAs 1-by-1.
                rocdl.sched_vmem(sched_num_gmem)
                rocdl.sched_dsrd(sched_num_ds_load)
                for _ in range_constexpr(sched_mfma_total):
                    rocdl.sched_mfma(1)
                rocdl.sched_barrier(0)

            accs_init = [
                Vec.filled(4, 0.0, Float32).ir_value() for _ in range_constexpr(n_acc)
            ]

            # Double-buffered LDS-A: prefetch tile iv+1 into the other buffer while MFMAs compute
            # tile iv. K-tile indices are ABSOLUTE (kt0-based) so split-K addresses its own K
            # range; the loop trips k_tiles_local times and the ping-pong parity tracks the local
            # iteration (iv), not the absolute tile.
            dma_a_to_lds(kt0, fx.Int32(0))
            rocdl.s_waitcnt(0)
            gpu.barrier()
            for iv, state in range(
                fx.Index(0), fx.Index(k_tiles_local), fx.Index(1), init=accs_init
            ):
                accs = list(state)
                ivi = fx.Int32(iv)
                cur = ivi % 2
                nxt = (ivi + 1) % 2
                kt = kt0 + ivi  # absolute K-tile for A/B/scale addressing
                nkt = ivi + 1
                # clamp last-iter prefetch to the local last tile, then rebase to absolute
                pf_kt = kt0 + (nkt - nkt // k_tiles_local)
                chunk_kt = kt if tiles_per_chunk == 1 else kt // tiles_per_chunk
                scale_shift = (
                    None if tiles_per_chunk == 1 else (kt % tiles_per_chunk) * 16
                )
                av = read_a(cur)
                bv = load_b(kt)
                sa_v, sb_v = load_sc(chunk_kt)
                dma_a_to_lds(
                    pf_kt, nxt
                )  # A DMA after B/scale loads -> overlaps the MFMAs
                accs = compute(accs, av, bv, sa_v, sb_v, scale_shift)
                hot_loop_scheduler()
                rocdl.s_waitcnt(0)  # drain the A DMA before the barrier
                gpu.barrier()
                results = yield accs
            accs = results

            # Epilogue via fx.copy: a lane owns 4 rows per (mi,ni) accm (row m*16+(l//16)*4+ii, col
            # base+l%16), c_stride apart.
            c_stride = N
            # split-K writes an fp32 partial slab (no cast); no-split writes bf16/fp16 out.
            if const_expr(k_batch > 1):
                store_elem = Float32
                _ebytes = 4
                # arg_c is tmp[k_batch, M, N] fp32; this WG's slab index == bid_z.
                c_addr = arg_c + fx.Int64(bid_z) * fx.Int64(i32_m) * fx.Int64(
                    N
                ) * fx.Int64(_ebytes)
            else:
                store_elem = out_elem
                _ebytes = 2
                c_addr = arg_c
            # >4GB output: buffer voffset is i32 and num_records is a 32-bit field, so a
            # [M,N] output exceeding 4GB overflows both. Fold THIS WG's row base (bx_m
            # rows) into the C buffer resource's i64 BASE, keep every store offset
            # relative to the WG row-tile (row_local*c_stride+col, always i32), and bound
            # num_records to this WG's own rows (also masks ragged-M OOB rows).
            c_tile_addr = c_addr + fx.Int64(bx_m) * fx.Int64(c_stride) * fx.Int64(
                _ebytes
            )
            _rows_rem = fx.Index(i32_m) - fx.Index(bx_m)
            _rows_wg = (_rows_rem < fx.Index(BM)).select(_rows_rem, fx.Index(BM))
            c_nrec = fx.Int64(_rows_wg) * fx.Int64(c_stride) * fx.Int64(_ebytes)
            c_ptr_ty = fx.PointerType.get(
                store_elem.ir_type,
                address_space=fx.AddressSpace.Global,
                alignment=_ebytes,
            )
            c_flat = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(
                    fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(c_ptr_ty, c_tile_addr),
                            fx.make_layout(1 << 28, 1),
                        )
                    ),
                    max_size=False,
                    num_records_bytes=c_nrec,
                ),
                fx.make_layout(1, 1),
            )
            if const_expr(k_batch > 1):
                c_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), store_elem)
            else:
                c_copy = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), store_elem)
            c_rstride = fx.Int32(c_stride)
            col_w = by_n + wave * (BN // num_waves) + lane_mod_16
            for mi in range_constexpr(m_chunks):
                row_local = (
                    mi * 16 + lane_div_16 * 4
                )  # relative to this WG (base folded into c_tile_addr)
                for ni in range_constexpr(num_acc_n):
                    col = col_w + ni * 16
                    acc = Vec(accs[mi * num_acc_n + ni]).to(store_elem)
                    for ii in range_constexpr(4):
                        cf = fx.make_rmem_tensor(1, store_elem)
                        cf.store(Vec.from_elements([acc[ii]], store_elem))
                        off = (row_local + ii) * c_rstride + col
                        fx.copy(c_copy, cf, c_flat[None, off])

        c_addr = fx.Int64(fx.ptrtoint(arg_c))
        a_addr = fx.Int64(fx.ptrtoint(arg_a))
        b_addr = fx.Int64(fx.ptrtoint(arg_b))
        sa_addr = fx.Int64(fx.ptrtoint(arg_scale_a))
        sb_addr = fx.Int64(fx.ptrtoint(arg_scale_b))
        if const_expr(waves_per_eu > 0):
            wpe = waves_per_eu
        else:
            wpe = None
        gx = (i32_m + (BM - 1)) // BM
        gy = i32_n // BN
        gz = k_batch  # split-K: k_batch splits on grid.z
        kernel_gemm(
            c_addr,
            a_addr,
            b_addr,
            sa_addr,
            sb_addr,
            i32_m,
            i32_n,
            value_attrs={"rocdl.waves_per_eu": wpe},
        ).launch(grid=(gx, gy, gz), block=(num_threads, 1, 1), stream=stream)

    return launch_gemm


launch_gemm = _make_launch_gemm()


# ── split-K reduce ────────────────────────────────────────────────────────────
# The split-K path above writes fp32 partial slabs tmp[k_batch, M, N]; this kernel
# sums the k_batch slabs elementwise in fp32 and casts to bf16/fp16 out in a single
# fused pass (load slabs -> fp32 add -> cast -> store).

_REDUCE_BLOCK = 256
_REDUCE_VEC = 2  # out elems per thread == one dword (2 fp32 in per slab)


def _make_launch_splitk_reduce():
    keyed = key_tuple(locals(), SOURCES)

    @flyc.jit
    def launch_splitk_reduce(
        arg_tmp: fx.Pointer,
        arg_out: fx.Pointer,
        n_out_dw: fx.Int32,  # output dwords = M*N // 2 (2 out elems per dword)
        slab_stride_dw: fx.Int32,  # dwords per split slab = M*N (fp32: 1 dword/elem)
        stream: fx.Stream,
        split_k: Constexpr[int],
        out_dtype: Constexpr[str],
    ):
        """Sum ``split_k`` fp32 slabs of ``arg_tmp`` -> bf16/fp16 ``arg_out``.

        arg_tmp: (split_k, M, N) fp32 contiguous. arg_out: (M, N) out_dtype. One output
        dword (= 2 out elems = 2 fp32 inputs per slab) per thread; grid.x covers all.
        """
        _ = keyed
        if const_expr(out_dtype == "bf16"):
            out_elem = BFloat16
        else:
            out_elem = Float16

        # Same reason as the GEMM kernel: keep the split-K reduce distinguishable per
        # config in a profile instead of a bare "reduce_kernel_<id>".
        _kname = f"flydsl_mxpsh_skreduce_sk{split_k}_{_DTYPE_SHORT[out_dtype]}"

        @flyc.kernel(name=_kname)
        def reduce_kernel(
            tmp: fx.Pointer,
            out: fx.Pointer,
            n_out_dw_i: fx.Int32,
            slab_dw_i: fx.Int32,
        ):
            frag_layout = fx.make_layout(_REDUCE_VEC, 1)
            vt = fx.Int32(fx.block_idx.x) * fx.Int32(_REDUCE_BLOCK) + fx.Int32(
                fx.thread_idx.x
            )
            slab_frags = slab_dw_i // fx.Int32(_REDUCE_VEC)

            def _tiled(ptr, elem, num_records_bytes):
                typed = fx.PointerType.get(
                    elem.ir_type,
                    address_space=fx.AddressSpace.Global,
                    alignment=_REDUCE_VEC * elem.width // 8,
                )
                buf = fx.rocdl.make_buffer_tensor(
                    fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(typed, fx.Int64(fx.ptrtoint(ptr))),
                            fx.make_layout(1 << 30, 1),
                        )
                    ),
                    max_size=False,
                    num_records_bytes=num_records_bytes,
                )
                return fx.logical_divide(buf, frag_layout)

            in_t = _tiled(
                tmp, Float32, fx.Int64(slab_dw_i) * fx.Int64(split_k) * fx.Int64(4)
            )
            out_t = _tiled(out, out_elem, fx.Int64(n_out_dw_i) * fx.Int64(4))
            in_copy = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), Float32)  # 2 x f32
            out_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), out_elem)  # 2 x 16b

            if vt < n_out_dw_i:
                acc = Vec.filled(_REDUCE_VEC, 0.0, Float32)
                for sk in range_constexpr(split_k):
                    frag = fx.make_rmem_tensor(frag_layout, Float32)
                    fx.copy_atom_call(
                        in_copy,
                        fx.slice(in_t, (None, vt + fx.Int32(sk) * slab_frags)),
                        frag,
                    )
                    acc = acc + frag.load()
                out_frag = fx.make_rmem_tensor(frag_layout, out_elem)
                out_frag.store(acc.to(out_elem))
                fx.copy_atom_call(out_copy, out_frag, fx.slice(out_t, (None, vt)))

        gx = (n_out_dw + (_REDUCE_BLOCK - 1)) // _REDUCE_BLOCK
        reduce_kernel(arg_tmp, arg_out, n_out_dw, slab_stride_dw).launch(
            grid=(gx, 1, 1), block=(_REDUCE_BLOCK, 1, 1), stream=stream
        )

    return launch_splitk_reduce


launch_splitk_reduce = _make_launch_splitk_reduce()


# gfx950 MXFP8 GEMM with double-buffered LDS staging for both operands.
#
# Adapted from AITER's eight-wave FP8 pipeline (PR #4714) and the vendored
# MXFP8 scaled-MFMA implementation. Supports 2x2 and 2x4 wave layouts, per-32
# E8M0 scales, BF16/FP16 output, and FP32 split-K partials.


def split_row_major_2d(index, minor_extent):
    """Split a linear row-major index into (major, minor) (aiter's helper)."""
    return index // minor_extent, index % minor_extent


def _xcd_swizzle_any(num_pid_m, num_pid_n, wgm):
    """Distribute a linear workgroup grid across XCDs."""
    NUM_XCDS = 8
    wgid = fx.Int32(fx.block_idx.x)
    num_wg = num_pid_m * num_pid_n
    xcd = wgid % NUM_XCDS
    intra_xcd = wgid // NUM_XCDS
    base = num_wg // NUM_XCDS
    extra = num_wg % NUM_XCDS
    wgid_remap = xcd * base + _min(xcd, extra) + intra_xcd
    num_in_group = wgm * num_pid_n
    group_id, intra_group = split_row_major_2d(wgid_remap, num_in_group)
    first_pid_m = group_id * wgm
    group_size_m = _min(num_pid_m - first_pid_m, wgm)
    pid_n, intra_m = split_row_major_2d(intra_group, group_size_m)
    return first_pid_m + intra_m, pid_n


def _make_launch_staged_gemm():
    keyed = key_tuple(locals(), SOURCES)

    @flyc.jit
    def launch_gemm(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_scale_a: fx.Pointer,
        arg_scale_b: fx.Pointer,
        arg_work: fx.Pointer,
        arg_slab: fx.Pointer,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        i32_grid: fx.Int32,
        stream: fx.Stream,
        N: Constexpr[int],
        K: Constexpr[int],
        tile_m: Constexpr[int],
        tile_n: Constexpr[int],
        tile_k: Constexpr[int],
        out_dtype: Constexpr[str],
        waves_per_eu: Constexpr[int],
        xcd_swizzle: Constexpr[int],
        k_batch: Constexpr[int] = 1,
        waves_m: Constexpr[int] = 2,
        waves_n: Constexpr[int] = 4,
    ):
        """Launch the LDS-staged kernel using the common MXFP8 GEMM ABI. ``arg_work``,
        ``arg_slab`` and ``i32_grid`` stay in the kernel's arguments unread."""
        _ = keyed
        assert waves_m == 2 and waves_n in (2, 4)
        assert tile_m in ((64, 128) if waves_n == 2 else (128, 256))
        assert tile_n in ((64, 128) if waves_n == 2 else (128, 256))
        assert tile_k == 128 and k_batch >= 1 and K % (256 * k_batch) == 0
        assert N % tile_n == 0 and out_dtype in ("bf16", "fp16")
        BM, BN, BK = tile_m, tile_n, 128
        WAVES = waves_m * waves_n
        K_TILES = K // (BK * k_batch)
        SC_DW = (K // 256) * 64  # e8m0 scale stride per 32-row/col group, dwords
        N_TILES_A = BM // (32 * waves_m)  # 16-row A tiles per wave per quadrant
        N_TILES_B = BN // (32 * waves_n)  # 16-column tiles per wave per quadrant
        N_ACC = N_TILES_A * N_TILES_B
        AG = BM // 32  # A-scale groups per CTA
        NA = BM // (16 * WAVES)  # DMA instructions per A half
        BG = BN // 32
        NB = BN // (16 * WAVES)  # g2s LDS steps per B half
        A_LDS_B = (BM // 2) * BK  # per A half-buffer
        B_LDS_B = (BN // 2) * BK
        SA_B = AG * 256  # A-scale stage bytes
        SB_B = BG * 256  # B-scale stage bytes

        @fx.struct
        class SharedStorage:
            a_cur0: fx.Array[Int8, A_LDS_B, 16]
            a_cur1: fx.Array[Int8, A_LDS_B, 16]
            a_next0: fx.Array[Int8, A_LDS_B, 16]
            a_next1: fx.Array[Int8, A_LDS_B, 16]
            b_cur0: fx.Array[Int8, B_LDS_B, 16]
            b_cur1: fx.Array[Int8, B_LDS_B, 16]
            b_next0: fx.Array[Int8, B_LDS_B, 16]
            b_next1: fx.Array[Int8, B_LDS_B, 16]
            sa_s0: fx.Array[Int8, SA_B, 16]
            sb_s0: fx.Array[Int8, SB_B, 16]
            sa_s1: fx.Array[Int8, SA_B, 16]
            sb_s1: fx.Array[Int8, SB_B, 16]

        _kname = (
            f"flydsl_mxpsh_{waves_m}x{waves_n}w_{BM}x{BN}x{BK}_F8_F8_B16"
            f"_w{waves_per_eu}_x{xcd_swizzle}_sk{k_batch}"
        )

        @flyc.kernel(name=_kname, known_block_size=[64 * WAVES, 1, 1])
        def kernel_gemm(
            arg_c: fx.Int64,
            arg_a: fx.Int64,
            arg_b: fx.Int64,
            arg_scale_a: fx.Int64,
            arg_scale_b: fx.Int64,
            arg_work: fx.Int64,
            arg_slab: fx.Int64,
            i32_m: fx.Int32,
            i32_n: fx.Int32,
            i32_grid: fx.Int32,
        ):
            scale_atoms = _scale_mma_atoms()
            if const_expr(k_batch > 1):
                split = fx.Int32(fx.block_idx.z)
                kt0 = split * K_TILES
            else:
                kt0 = fx.Int32(0)

            tid = fx.Int32(fx.thread_idx.x)
            wave = rocdl.readfirstlane(T.i32, tid // 64)
            lane = tid % 64
            lane_div_16 = lane // 16
            lane_mod_16 = lane % 16
            wave_m = wave // waves_n
            wave_n = wave % waves_n
            sc_lane = lane_div_16 * 16 + lane_mod_16

            n_blocks = i32_n // BN
            if const_expr(xcd_swizzle > 0):
                pid_m, pid_n = _xcd_swizzle_any(
                    (i32_m + (BM - 1)) // BM, n_blocks, xcd_swizzle
                )
            else:
                pid_m, pid_n = split_row_major_2d(fx.Int32(fx.block_idx.x), n_blocks)
            bx_m = fx.Int32(pid_m) * BM
            by_n = fx.Int32(pid_n) * BN

            # A source view, bound to the last valid M row (ragged M OOB -> 0).
            _i8g = fx.PointerType.get(
                T.i8, address_space=fx.AddressSpace.Global, alignment=16
            )
            a_nrec = fx.Int64(i32_m) * fx.Int64(K)
            a_flat = fx.rocdl.make_buffer_tensor(
                fx.Tensor(
                    fx.make_view(fx.inttoptr(_i8g, arg_a), fx.make_layout(65536 * K, 1))
                ),
                max_size=False,
                num_records_bytes=a_nrec,
            )
            a_div = fx.logical_divide(a_flat, fx.make_layout(1, 1))
            b_flat = fx.rocdl.make_buffer_tensor(
                fx.Tensor(
                    fx.make_view(fx.inttoptr(_i8g, arg_b), fx.make_layout(65536 * K, 1))
                ),
                max_size=False,
                num_records_bytes=fx.Int64(N * K),
            )
            b_div = fx.logical_divide(b_flat, fx.make_layout(1, 1))

            # Scale DMA uses byte offsets and bounds, including padded A rows.
            _sc_layout = fx.make_layout(1 << 30, 1)
            a_sc_nrec = fx.Int64((i32_m + 31) // 32) * fx.Int64(SC_DW) * fx.Int64(4)
            b_sc_nrec = fx.Int64((N // 32) * SC_DW * 4)
            sa_flat = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(
                    fx.Tensor(fx.make_view(fx.inttoptr(_i8g, arg_scale_a), _sc_layout)),
                    max_size=False,
                    num_records_bytes=a_sc_nrec,
                ),
                fx.make_layout(1, 1),
            )
            sb_flat = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(
                    fx.Tensor(fx.make_view(fx.inttoptr(_i8g, arg_scale_b), _sc_layout)),
                    max_size=False,
                    num_records_bytes=b_sc_nrec,
                ),
                fx.make_layout(1, 1),
            )

            lds = fx.SharedAllocator().allocate(SharedStorage).peek()
            _i8s = fx.PointerType.get(Int8.ir_type, fx.AddressSpace.Shared, 512)
            # data halves indexed [tile_parity][row_half]; scale stages [chunk_parity]
            a_i8 = [
                [
                    fx.recast_iter(_i8s, lds.a_cur0.ptr),
                    fx.recast_iter(_i8s, lds.a_cur1.ptr),
                ],
                [
                    fx.recast_iter(_i8s, lds.a_next0.ptr),
                    fx.recast_iter(_i8s, lds.a_next1.ptr),
                ],
            ]
            b_i8 = [
                [
                    fx.recast_iter(_i8s, lds.b_cur0.ptr),
                    fx.recast_iter(_i8s, lds.b_cur1.ptr),
                ],
                [
                    fx.recast_iter(_i8s, lds.b_next0.ptr),
                    fx.recast_iter(_i8s, lds.b_next1.ptr),
                ],
            ]
            a_i32 = [
                [fx.recast_iter(Int32, p.ptr) for p in h]
                for h in ((lds.a_cur0, lds.a_cur1), (lds.a_next0, lds.a_next1))
            ]
            b_i32 = [
                [fx.recast_iter(Int32, p.ptr) for p in h]
                for h in ((lds.b_cur0, lds.b_cur1), (lds.b_next0, lds.b_next1))
            ]
            sc_i8 = [
                (
                    fx.recast_iter(_i8s, lds.sa_s0.ptr),
                    fx.recast_iter(_i8s, lds.sb_s0.ptr),
                ),
                (
                    fx.recast_iter(_i8s, lds.sa_s1.ptr),
                    fx.recast_iter(_i8s, lds.sb_s1.ptr),
                ),
            ]
            sc_i32 = [
                (
                    fx.recast_iter(Int32, lds.sa_s0.ptr),
                    fx.recast_iter(Int32, lds.sb_s0.ptr),
                ),
                (
                    fx.recast_iter(Int32, lds.sa_s1.ptr),
                    fx.recast_iter(Int32, lds.sb_s1.ptr),
                ),
            ]

            sa_stride = fx.Int32(fx.ptrtoint(lds.sa_s1.ptr)) - fx.Int32(
                fx.ptrtoint(lds.sa_s0.ptr)
            )
            sb_stride = fx.Int32(fx.ptrtoint(lds.sb_s1.ptr)) - fx.Int32(
                fx.ptrtoint(lds.sb_s0.ptr)
            )

            # NA/NB count A/B DMA instructions per wave. Wait only for loads
            # older than the following batches: prologue NA+NB, steady NA+2*NB,
            # penultimate tile NA. Scale loads precede those batches.
            # The inline-asm barrier must also drain LDS operations explicitly.
            def _wait_barrier(cnt):
                llvm.inline_asm(
                    None,
                    [],
                    f"s_waitcnt vmcnt({cnt}) lgkmcnt(0)\ns_barrier",
                    "",
                    has_side_effects=True,
                )

            dma_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)

            def _g2s_a(dst_i8, half, kt):
                gl_base = (bx_m + half * (BM // 2)) * fx.Int32(K) + (kt0 + kt) * BK
                for st in range_constexpr(NA):
                    row = lane // 8 + wave * 8 + st * (8 * WAVES)
                    col = (lane % 8) * 16
                    scol = col ^ (((row // 2) % 8) * 16)  # swizzle_128
                    gmem = gl_base + row * fx.Int32(K) + scol
                    dst = fx.make_view(
                        fx.add_offset(dst_i8, wave * 1024 + st * (1024 * WAVES)),
                        fx.make_layout(1, 1),
                    )
                    fx.copy(dma_atom, fx.slice(a_div, (None, gmem)), dst)

            def _g2s_b(dst_i8, half, kt):
                # aiter preshuffle (16,16): byte(n,k) = (n//16)*16K + (k//64)*1024
                # + ((k%64)//16)*256 + (n%16)*16 + k%16 (== base's _bq_view map).
                gl_base = (by_n + half * (BN // 2)) * fx.Int32(K) + (kt0 + kt) * 2048
                for st in range_constexpr(NB):
                    row = lane % 8 + wave * 8 + st * (8 * WAVES)
                    c16 = lane // 8
                    gmem = (
                        gl_base
                        + (row // 16) * (K * 16)
                        + (row % 16) * 16
                        + (c16 // 4) * 1024
                        + (c16 % 4) * 256
                    )
                    dst = fx.make_view(
                        fx.add_offset(dst_i8, wave * 1024 + st * (1024 * WAVES)),
                        fx.make_layout(1, 1),
                    )
                    fx.copy(dma_atom, fx.slice(b_div, (None, gmem)), dst)

            def _g2s_sc(stage, chunk):
                # One 256-K scale chunk = AG+BG groups x 256B. Task id
                # t = wave*2 + (lane//16): t < AG -> A-scale group t; AG <= t <
                # AG+BG -> B-scale group t-AG. The copy atom adds lane*16 to the LDS
                # dst itself, so the dst base subtracts the in-wave lane offset.
                sa_i8 = fx.add_offset(sc_i8[0][0], stage * sa_stride)
                sb_i8 = fx.add_offset(sc_i8[0][1], stage * sb_stride)
                task = wave * 2 + lane // 16
                if lane // 16 < 2:
                    if task < AG:
                        src = (
                            (bx_m // 32 + task) * fx.Int32(SC_DW)
                            + (kt0 // 2 + chunk) * 64
                            + (lane % 16) * 4
                        ) * 4
                        dst = fx.make_view(
                            fx.add_offset(sa_i8, task * 256 - lane * 16),
                            fx.make_layout(1, 1),
                        )
                        fx.copy(dma_atom, fx.slice(sa_flat, (None, src)), dst)
                    if task >= AG:
                        if task < AG + BG:
                            src = (
                                (by_n // 32 + (task - AG)) * fx.Int32(SC_DW)
                                + (kt0 // 2 + chunk) * 64
                                + (lane % 16) * 4
                            ) * 4
                            dst = fx.make_view(
                                fx.add_offset(sb_i8, (task - AG) * 256 - lane * 16),
                                fx.make_layout(1, 1),
                            )
                            fx.copy(dma_atom, fx.slice(sb_flat, (None, src)), dst)

            lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), Int32)
            lds_copy32 = fx.make_copy_atom(fx.UniversalCopy32b(), Int32)

            def _read16(base_i32, off_i32):
                t = fx.make_rmem_tensor(4, Int32)
                fx.copy(
                    lds_copy,
                    fx.make_view(
                        fx.add_offset(base_i32, off_i32), fx.make_layout(4, 1)
                    ),
                    t,
                )
                return Vec(fx.memref_load_vec(t))

            def _read4(base_i32, off_i32):
                t = fx.make_rmem_tensor(1, Int32)
                fx.copy(
                    lds_copy32,
                    fx.make_view(
                        fx.add_offset(base_i32, off_i32), fx.make_layout(1, 1)
                    ),
                    t,
                )
                return Vec(fx.memref_load_vec(t))[0]

            def _a_s2r(buf_i32):
                fr = []
                for i in range_constexpr(N_TILES_A):
                    row = wave_m * (N_TILES_A * 16) + i * 16 + lane_mod_16
                    h = []
                    for st in range_constexpr(2):
                        col = lane_div_16 * 16 + st * 64
                        off = row * 128 + (col ^ (((row // 2) % 8) * 16))
                        h.append(_read16(buf_i32, off // 4))
                    t = fx.make_rmem_tensor(8, Int32)
                    t.store(h[0].shuffle(h[1], list(range(8))))
                    fr.append(t)
                return fr

            def _b_s2r(buf_i32):
                # Read the preshuffled layout written by _g2s_b.
                fr = []
                for j in range_constexpr(N_TILES_B):
                    row = wave_n * (N_TILES_B * 16) + j * 16 + lane_mod_16
                    h = []
                    for st in range_constexpr(2):
                        col = lane_div_16 * 16 + st * 64
                        off = (row // 8) * 1024 + (row % 8) * 16 + (col // 16) * 128
                        h.append(_read16(buf_i32, off // 4))
                    t = fx.make_rmem_tensor(8, Int32)
                    t.store(h[0].shuffle(h[1], list(range(8))))
                    fr.append(t)
                return fr

            def _sc_s2r(stage, k2):
                _g4 = max(1, N_TILES_A // 2)  # A-scale groups per wave per half
                sa_i32 = fx.add_offset(sc_i32[0][0], stage * sa_stride // 4)
                sb_i32 = fx.add_offset(sc_i32[0][1], stage * sb_stride // 4)
                sa0 = [
                    _read4(sa_i32, (wave_m * N_TILES_A // 2 + hh) * 64 + sc_lane)
                    for hh in range_constexpr(_g4)
                ]
                sa1 = [
                    _read4(
                        sa_i32, (AG // 2 + wave_m * N_TILES_A // 2 + hh) * 64 + sc_lane
                    )
                    for hh in range_constexpr(_g4)
                ]
                if const_expr(N_TILES_A == 1):
                    shift_a = (wave_m % 2) * 8
                    sa0 = [v.shrui(shift_a) for v in sa0]
                    sa1 = [v.shrui(shift_a) for v in sa1]
                sb_group = wave_n * N_TILES_B // 2
                sb0 = _read4(sb_i32, sb_group * 64 + sc_lane)
                sb1 = _read4(sb_i32, (BG // 2 + sb_group) * 64 + sc_lane)
                if const_expr(N_TILES_B == 1):
                    # Adjacent waves select different 16-column halves of one scale group.
                    shift = (wave_n % 2) * 8
                    sb0 = sb0.shrui(shift)
                    sb1 = sb1.shrui(shift)
                if const_expr(k2):
                    # odd K-tile: the 256-K word's high 16b hold this tile's bytes.
                    sa0 = [v.shrui(fx.Int32(16)) for v in sa0]
                    sa1 = [v.shrui(fx.Int32(16)) for v in sa1]
                    sb0 = sb0.shrui(fx.Int32(16))
                    sb1 = sb1.shrui(fx.Int32(16))
                return sa0, sa1, sb0, sb1

            def _burst(accs_q, a_frag, b_frag, sa2, sb1, brackets=True):
                cfs = [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(N_ACC)]
                for t in range_constexpr(N_ACC):
                    cfs[t].store(Vec(accs_q[t]))
                if const_expr(brackets):
                    rocdl.s_setprio(1)
                for i in range_constexpr(N_TILES_A):
                    for j in range_constexpr(N_TILES_B):
                        cf = cfs[i * N_TILES_B + j]
                        fx.gemm(
                            scale_atoms[(i % 2, j % 2)],
                            cf,
                            a_frag[i],
                            b_frag[j],
                            cf,
                            scale_a=sa2[i // 2],
                            scale_b=sb1,
                        )
                if const_expr(brackets):
                    rocdl.s_setprio(0)
                    rocdl.s_barrier()
                return [cfs[t].load().ir_value() for t in range_constexpr(N_ACC)]

            zero = Vec.filled(4, 0.0, Float32).ir_value()
            accs = [[[zero] * N_ACC for _ in range(2)] for _ in range(2)]

            # ---- prologue: fill tile 0 (all halves + scale chunk 0), then tile 1
            _g2s_b(b_i8[0][0], 0, 0)
            _g2s_a(a_i8[0][0], 0, 0)
            _g2s_sc(0, 0)
            _g2s_b(b_i8[0][1], 1, 0)
            _g2s_a(a_i8[0][1], 1, 0)
            if wave_m == 1:
                rocdl.s_barrier()  # Stagger the two M wave groups.
            _wait_barrier(NB + NA)  # B0(0), A0(0), SC(0) landed
            _g2s_b(b_i8[1][0], 0, 1)
            _g2s_a(a_i8[1][0], 0, 1)
            _g2s_b(b_i8[1][1], 1, 1)
            if const_expr(K_TILES == 2):
                _wait_barrier(0)
            else:
                _wait_barrier(NB + NA + NB)  # B1(0), A1(0) landed

            # ---- steady state: tile k computes while k+1/k+2 stream in
            if const_expr(K_TILES > 2):
                init = [
                    accs[i][j][t]
                    for i in range(2)
                    for j in range(2)
                    for t in range(N_ACC)
                ]
                _k_end = fx.Index(K_TILES - 2)
                for iv, state in range(fx.Index(0), _k_end, fx.Index(2), init=init):
                    accs = [
                        [
                            list(state[(i * 2 + j) * N_ACC : (i * 2 + j + 1) * N_ACC])
                            for j in range(2)
                        ]
                        for i in range(2)
                    ]
                    for parity in range_constexpr(2):
                        k = fx.Int32(iv) + fx.Int32(parity)
                        p = parity
                        sc_p = (k // 2) % 2
                        k2 = parity
                        # phase 1: read B0/A0/scales (tile k), issue A1(k+1) [+ SC(k+2)]
                        b0f = _b_s2r(b_i32[p][0])
                        a0f = _a_s2r(a_i32[p][0])
                        sa0, sa1, sb0, sb1 = _sc_s2r(sc_p, k2)
                        _g2s_a(a_i8[(parity + 1) % 2][1], 1, k + 1)
                        if const_expr(parity == 0):
                            _g2s_sc(((k // 2) + 1) % 2, (k + 2) // 2)
                        rocdl.s_barrier()
                        # phase 2
                        accs[0][0] = _burst(accs[0][0], a0f, b0f, sa0, sb0)
                        # phase 3: read B1(k), issue B0(k+2) into the just-freed buffer
                        b1f = _b_s2r(b_i32[p][1])
                        _g2s_b(b_i8[p][0], 0, k + 2)
                        rocdl.s_barrier()
                        # phase 4
                        accs[0][1] = _burst(accs[0][1], a0f, b1f, sa0, sb1)
                        # phase 5: read A1(k), issue A0(k+2)
                        a1f = _a_s2r(a_i32[p][1])
                        _g2s_a(a_i8[p][0], 0, k + 2)
                        rocdl.s_barrier()
                        # phase 6
                        accs[1][0] = _burst(accs[1][0], a1f, b0f, sa1, sb0)
                        # phase 7: issue B1(k+2); wait everything through phase 1 landed
                        _g2s_b(b_i8[p][1], 1, k + 2)
                        _wait_barrier(NB + NA + NB)
                        # phase 8
                        accs[1][1] = _burst(accs[1][1], a1f, b1f, sa1, sb1)
                    results = yield [
                        accs[i][j][t]
                        for i in range(2)
                        for j in range(2)
                        for t in range(N_ACC)
                    ]
                accs = [
                    [
                        list(results[(i * 2 + j) * N_ACC : (i * 2 + j + 1) * N_ACC])
                        for j in range(2)
                    ]
                    for i in range(2)
                ]

            # ---- peel k = K_TILES-2 (even): no k+2 issues; final A1 tile here
            sc_p = ((K_TILES - 2) // 2) % 2
            b0f = _b_s2r(b_i32[0][0])
            a0f = _a_s2r(a_i32[0][0])
            sa0, sa1, sb0, sb1 = _sc_s2r(sc_p, 0)
            sa0s = [v.shrui(fx.Int32(16)) for v in sa0]  # tile K-1's halves (k2=1)
            sa1s = [v.shrui(fx.Int32(16)) for v in sa1]
            sb0s = sb0.shrui(fx.Int32(16))
            sb1s = sb1.shrui(fx.Int32(16))
            rocdl.s_barrier()
            accs[0][0] = _burst(accs[0][0], a0f, b0f, sa0, sb0)
            b1f = _b_s2r(b_i32[0][1])
            rocdl.s_barrier()
            accs[0][1] = _burst(accs[0][1], a0f, b1f, sa0, sb1)
            a1f = _a_s2r(a_i32[0][1])
            _g2s_a(a_i8[1][1], 1, K_TILES - 1)
            rocdl.s_barrier()
            accs[1][0] = _burst(accs[1][0], a1f, b0f, sa1, sb0)
            _wait_barrier(NA)  # B0(K-1) landed; only the A1(K-1) batch in flight
            b0f = _b_s2r(b_i32[1][0])  # tile K-1's B0 (replaces tile K-2's)
            rocdl.s_barrier()
            accs[1][1] = _burst(accs[1][1], a1f, b1f, sa1, sb1)

            # ---- peel k = K_TILES-1: drain, then compute
            a0f = _a_s2r(a_i32[1][0])
            _wait_barrier(0)
            accs[0][0] = _burst(accs[0][0], a0f, b0f, sa0s, sb0s)
            b1f = _b_s2r(b_i32[1][1])
            rocdl.s_barrier()
            accs[0][1] = _burst(accs[0][1], a0f, b1f, sa0s, sb1s)
            a1f = _a_s2r(a_i32[1][1])
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            accs[1][0] = _burst(accs[1][0], a1f, b0f, sa1s, sb0s, brackets=False)
            accs[1][1] = _burst(accs[1][1], a1f, b1f, sa1s, sb1s, brackets=False)
            rocdl.s_setprio(0)
            rocdl.s_barrier()

            c_stride = N

            def _store_tile(store_elem, c_tile_addr, stride, rows_wg):
                """The wave's accumulators to ``c_tile_addr`` (this tile's first row),
                ``rows_wg`` rows of ``stride`` elements; lane (q, r) holds rows 4q .. 4q+3 of
                column r of each 16x16 tile."""
                store_bytes = 4 if store_elem == Float32 else 2
                c_nrec = fx.Int64(rows_wg) * fx.Int64(stride) * fx.Int64(store_bytes)
                c_ptr_ty = fx.PointerType.get(
                    store_elem.ir_type,
                    address_space=fx.AddressSpace.Global,
                    alignment=store_bytes,
                )
                c_flat = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(
                        fx.Tensor(
                            fx.make_view(
                                fx.inttoptr(c_ptr_ty, c_tile_addr),
                                fx.make_layout(1 << 28, 1),
                            )
                        ),
                        max_size=False,
                        num_records_bytes=c_nrec,
                    ),
                    fx.make_layout(1, 1),
                )
                if const_expr(store_elem == Float32):
                    c_copy = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), store_elem)
                else:
                    c_copy = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), store_elem)
                c_rstride = fx.Int32(stride)
                for hm in range_constexpr(2):
                    for i in range_constexpr(N_TILES_A):
                        row_local = (
                            hm * (BM // 2)
                            + wave_m * (BM // (2 * waves_m))
                            + i * 16
                            + lane_div_16 * 4
                        )
                        for hn in range_constexpr(2):
                            for j in range_constexpr(N_TILES_B):
                                col = (
                                    hn * (BN // 2)
                                    + wave_n * (BN // (2 * waves_n))
                                    + j * 16
                                    + lane_mod_16
                                )
                                acc = Vec(accs[hm][hn][i * N_TILES_B + j]).to(
                                    store_elem
                                )
                                for ii in range_constexpr(4):
                                    cf = fx.make_rmem_tensor(1, store_elem)
                                    cf.store(Vec.from_elements([acc[ii]], store_elem))
                                    fx.copy(
                                        c_copy,
                                        cf,
                                        c_flat[
                                            None, (row_local + ii) * c_rstride + col
                                        ],
                                    )

            out_elem = BFloat16 if const_expr(out_dtype == "bf16") else Float16
            _rows_rem = fx.Index(i32_m) - fx.Index(bx_m)
            _rows_wg = (_rows_rem < fx.Index(BM)).select(_rows_rem, fx.Index(BM))
            out_tile_addr = arg_c + (
                fx.Int64(bx_m) * fx.Int64(c_stride) + fx.Int64(by_n)
            ) * fx.Int64(2)
            if const_expr(k_batch > 1):
                slab_addr = (
                    arg_c
                    + fx.Int64(split) * fx.Int64(i32_m) * fx.Int64(N) * 4
                    + (fx.Int64(bx_m) * fx.Int64(N) + fx.Int64(by_n)) * fx.Int64(4)
                )
                _store_tile(Float32, slab_addr, N, _rows_wg)
            else:
                _store_tile(out_elem, out_tile_addr, c_stride, _rows_wg)

        c_addr = fx.Int64(fx.ptrtoint(arg_c))
        a_addr = fx.Int64(fx.ptrtoint(arg_a))
        b_addr = fx.Int64(fx.ptrtoint(arg_b))
        sa_addr = fx.Int64(fx.ptrtoint(arg_scale_a))
        sb_addr = fx.Int64(fx.ptrtoint(arg_scale_b))
        work_addr = fx.Int64(fx.ptrtoint(arg_work))
        slab_addr = fx.Int64(fx.ptrtoint(arg_slab))
        if const_expr(waves_per_eu > 0):
            wpe = waves_per_eu
        else:
            wpe = None
        gx = ((i32_m + (BM - 1)) // BM) * (i32_n // BN)
        kernel_gemm(
            c_addr,
            a_addr,
            b_addr,
            sa_addr,
            sb_addr,
            work_addr,
            slab_addr,
            i32_m,
            i32_n,
            i32_grid,
            value_attrs={"rocdl.waves_per_eu": wpe},
        ).launch(grid=(gx, 1, k_batch), block=(64 * WAVES, 1, 1), stream=stream)

    return launch_gemm


launch_staged_gemm = _make_launch_staged_gemm()
