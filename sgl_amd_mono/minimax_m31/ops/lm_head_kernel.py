# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/gemm/bf16_n50016_k6144/large.py
"""The vocabulary projections of the target and the draft."""

import functools
from contextlib import nullcontext

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple
from sgl_amd_mono.common.precompile import run_compiled

from .device import (
    _acc_read,
    _amax_bf16,
    _cvt_pk_bf16,
    _e8m0_bf16,
    _i32_max,
    _pack8,
    _quant_bf16,
)
from .mxfp8_gemm_kernel import (
    _dpp,
    _lds_ptr,
    _pin_accumulators,
    _sb,
    head_loader,
    ring_depth,
)
from .tables import K, N

SOURCES = kernel_sources(__name__)


# BF16 vocabulary projection. Accumulate in FP32 and round only the final sums.

G16 = N // 16  # 3126 16-row vocab groups
NWV = 4
LM_HEAD_NB = K // 64
W_CM = 2  # non-temporal weight loads
MT_MAX = 8


def compile_head(mt: int, mh: int, *, large: bool):
    """Compile an M tile with one or two groups of four waves.

    Up to 192 rows, a 256-tile grid keeps one group on each CU.
    Above that, 200 wider tiles reuse the LDS ring for coalesced stores.
    """
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    TILES = 200 if large else 256
    NRB, NBIG = divmod(G16, TILES)
    NR = NRB + 1
    NRW = (NR + NWV - 1) // NWV
    MT, MH = mt, mh
    assert not large or (MH == 2 and MT >= 5)
    NWT = NWV * MH  # waves per workgroup
    MTT = MT * MH  # activation fragments per workgroup
    R = ring_depth(MTT) if MH == 1 else 2
    TM = 16 * MTT
    XD = MTT * 2  # activation DMAs per block (2 per 16-row fragment)
    XPW = (XD + NWT - 1) // NWT
    PER = (
        NRW * 2 // MH + XPW
    )  # DMAs per wave per block (MH 2: each half issues one of a group's two DMAs)
    WF = NR + 1  # Padded DMAs target a spare fragment.
    SLOT = (WF + MTT) * 2048
    LDS = max(R * SLOT, TM * 256 * 2) if large else R * SLOT
    assert 1 <= MT <= MT_MAX and LDS <= 160 * 1024 and (R - 1) * PER <= 63, (
        LDS,
        R,
        PER,
    )

    @fx.struct
    class Shared:
        buf: fx.Array[fx.Uint8, LDS, 16]

    name = f"m31_head_tiles{TILES}_tm{TM}_r{R}_w{NWT}"

    @flyc.kernel(name=name, known_block_size=[64 * NWT, 1, 1])
    def kernel(
        arg_x: fx.Int64,
        arg_w: fx.Int64,
        arg_y: fx.Int64,
        i32_m: fx.Int32,
        i32_mtiles: fx.Int32,
    ):
        tx, bid = fx.thread_idx.x, fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave_all = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        wave = wave_all % NWV  # the weight groups
        mhalf = wave_all // NWV  # the M half (0 when MH 1)
        # workgroup b runs on XCD b % 8; the M tiles of one vocabulary tile follow each other on that XCD
        xcd = bid % 8
        j = bid // 8
        t = (j // i32_mtiles) * 8 + xcd
        m0 = (j % i32_mtiles) * TM
        big = t < NBIG
        n0 = big.select(t * (16 * NR), t * (16 * NRB) + NBIG * 16)
        nfrag = big.select(fx.Int32(NR), fx.Int32(NRB))
        g = lane // 16
        l16 = lane % 16
        r8 = lane // 8

        xr = bo.create_buffer_resource_from_addr(
            arg_x, num_records_bytes=i32_m * (K * 2)
        )
        wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=N * K * 2)
        yr = bo.create_buffer_resource_from_addr(
            arg_y, num_records_bytes=i32_m * (N * 2)
        )
        lds_base = fx.Int32(fx.ptrtoint(smem.buf.ptr))

        # DMA jj of a fragment: rows 8 jj + r8, 16-byte piece (lane % 8) ^ ((r8 >> 1) | (jj << 2)) of the line
        w_src, w_dst = [], []
        for i in range_constexpr(NRW):
            rn = wave + i * NWV
            ok = rn < nfrag
            for jq in range_constexpr(2 // MH):
                jj = mhalf + jq if MH == 2 else jq
                pc = (lane % 8) ^ ((r8 // 2) + jj * 4)
                off = (n0 // 16 + rn) * (K * 32) + (jj * 8 + r8) * 128 + pc * 16
                w_src.append(
                    ok.select(off, fx.Int32(0x70000000))
                )  # past the tile: zeros, no traffic
                w_dst.append((ok.select(rn, fx.Int32(NR)) * 2 + jj) * 1024)
        x_src, x_dst = [], []
        for i in range_constexpr(XPW):
            d = wave_all + i * NWT
            d = (d < XD).select(
                d, fx.Int32(XD - 1)
            )  # spare DMAs repeat the last one (same bytes, same place)
            jx = d % 2
            row = m0 + (d // 2) * 16 + jx * 8 + r8
            row = (row < i32_m).select(
                row, i32_m - 1
            )  # rows past M read the last row; never stored
            px = (lane % 8) ^ ((r8 // 2) + jx * 4)
            x_src.append(row * (K * 2) + px * 16)
            x_dst.append((WF * 2 + d) * 1024)
        aux_w = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), W_CM)
        aux_x = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)

        issue = head_loader(lds_base, R, SLOT)

        def dma(b):
            for q in range_constexpr(NRW * 2 // MH):
                issue(wr, w_dst[q], w_src[q], b, b * 2048, aux_w)
            for q in range_constexpr(XPW):
                issue(xr, x_dst[q], x_src[q], b, b * 128, aux_x)

        wpos = [
            (wave + i * NWV < NR).select(wave + i * NWV, fx.Int32(NR))
            for i in range_constexpr(NRW)
        ]
        r8r = l16 % 8
        hh = l16 // 8
        rd_off = [
            hh * 1024 + (r8r * 8 + ((kk * 4 + g) ^ ((r8r // 2) + hh * 4))) * 16
            for kk in range_constexpr(2)
        ]

        def rd(b, pos, kk):
            p = _lds_ptr(lds_base + (b % R) * SLOT + pos * 2048 + rd_off[kk])
            return Vec(llvm.load(T.vec(4, T.i32), p, alignment=16)).bitcast(fx.BFloat16)

        acc = [
            [Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(MT)]
            for _ in range_constexpr(NRW)
        ]

        def barrier():
            llvm.inline_asm(None, [], "s_barrier", "~{memory}", has_side_effects=True)

        # half-block software pipeline: the LDS reads of (b, kk 1) overlap the MFMAs of (b, kk 0), those of
        # (b + 1, kk 0) the MFMAs of (b, kk 1); slot b is refilled (block b + R) once every wave has read it
        # (lgkmcnt(0) before the barrier), so R blocks are in flight
        for b in range_constexpr(R):
            dma(b)
        _sb()
        fx.rocdl.s_waitcnt(vmcnt=(R - 1) * PER)
        barrier()
        _sb()

        if large:
            # Split X prefetch across the two halves of each wide tile.
            P = (MT + 1) // 2

            def read_w(b, kk):
                return [rd(b, wpos[i], kk) for i in range_constexpr(NRW)]

            def read_x(b, kk, lo, hi):
                return [rd(b, WF + mhalf * MT + m, kk) for m in range_constexpr(lo, hi)]

            def mfmas(wv, xv, lo, hi, prefetch=None, operand=0):
                for i in range_constexpr(NRW):
                    # Spread future DMA requests between four-MFMA groups instead
                    # of issuing an eight-request burst before the computation.
                    if prefetch is not None:
                        if operand == 0:
                            issue(
                                wr,
                                w_dst[i],
                                w_src[i],
                                prefetch,
                                prefetch * 2048,
                                aux_w,
                            )
                        elif i < XPW:
                            issue(
                                xr, x_dst[i], x_src[i], prefetch, prefetch * 128, aux_x
                            )
                    _sb()
                    for m in range_constexpr(lo, hi):
                        acc[i][m] = Vec(
                            fx.rocdl.mfma_f32_16x16x32_bf16(
                                Vec.make_type(4, fx.Float32),
                                [wv[i], xv[m - lo], acc[i][m], 0, 0, 0],
                            )
                        )

            w_a = read_w(0, 0)
            x_a0 = read_x(0, 0, 0, P)
            x_a1 = read_x(0, 0, P, MT)
            for b in range_constexpr(LM_HEAD_NB):
                _sb()
                w_b = read_w(b, 1)
                x_b0 = read_x(b, 1, 0, P)
                _sb()
                mfmas(w_a, x_a0, 0, P)
                _sb()
                x_b1 = read_x(b, 1, P, MT)
                _sb()
                mfmas(w_a, x_a1, P, MT)
                _sb()
                if const_expr(b + 1 < LM_HEAD_NB):
                    fx.rocdl.s_waitcnt(
                        lgkmcnt=0,
                        vmcnt=(min(b + R - 1, LM_HEAD_NB - 1) - (b + 1)) * PER,
                    )
                    barrier()
                    _sb()
                    w_a = read_w(b + 1, 0)
                    x_a0 = read_x(b + 1, 0, 0, P)
                    _sb()
                    _sb()
                mfmas(w_b, x_b0, 0, P, (b + R) if b + R < LM_HEAD_NB else None, 0)
                _sb()
                if const_expr(b + 1 < LM_HEAD_NB):
                    x_a1 = read_x(b + 1, 0, P, MT)
                    _sb()
                mfmas(w_b, x_b1, P, MT, (b + R) if b + R < LM_HEAD_NB else None, 1)

            fx.rocdl.s_waitcnt(lgkmcnt=0, vmcnt=0)
            barrier()
            out_view = fx.make_view(
                fx.recast_iter(fx.Int32, smem.buf.ptr), fx.make_layout(TM * 128, 1)
            )
            out8 = fx.logical_divide(out_view, fx.make_layout(2, 1))
            out16 = fx.logical_divide(out_view, fx.make_layout(4, 1))
            atom8 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)
            atom16 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            for i in range_constexpr(NRW):
                rn = wave + i * NWV
                for m in range_constexpr(MT):
                    r = (mhalf * MT + m) * 16 + l16
                    c = rn * 16 + g * 4
                    pk = acc[i][m].to(fx.BFloat16).bitcast(fx.Int32)
                    phys = (r * 128 + c // 2) ^ ((r % 8) * 4)
                    rmem = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
                    rmem.store(pk)
                    fx.copy(atom8, rmem, fx.slice(out8, (None, phys // 2)))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            barrier()
            for it in range_constexpr((TM * 256 // 8 + 64 * NWT - 1) // (64 * NWT)):
                v = tx + it * (64 * NWT)
                r = v // 32
                c = (v % 32) * 8
                phys = (r * 128 + c // 2) ^ ((r % 8) * 4)
                rmem = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                fx.copy(atom16, fx.slice(out16, (None, phys // 4)), rmem)
                val = Vec(rmem.load())
                bo.buffer_store(
                    val,
                    yr,
                    (m0 + r) * (N // 2) + (n0 + c) // 2,
                    mask=(r < TM) & (m0 + r < i32_m) & (c < nfrag * 16),
                )
        else:

            def read_ops(b, kk):
                return (
                    [rd(b, wpos[i], kk) for i in range_constexpr(NRW)],
                    [rd(b, WF + mhalf * MT + m, kk) for m in range_constexpr(MT)],
                )

            def mfmas(ops):
                wv, xv = ops
                for i in range_constexpr(NRW):
                    for m in range_constexpr(MT):
                        acc[i][m] = Vec(
                            fx.rocdl.mfma_f32_16x16x32_bf16(
                                Vec.make_type(4, fx.Float32),
                                [wv[i], xv[m], acc[i][m], 0, 0, 0],
                            )
                        )

            _sb()
            ops_a = read_ops(0, 0)
            for b in range_constexpr(LM_HEAD_NB):
                _sb()
                ops_b = read_ops(b, 1)
                _sb()
                mfmas(ops_a)
                _sb()
                if b + 1 < LM_HEAD_NB:
                    # blocks issued so far: 0 .. min(b + R - 1, NB - 1); block b + 1 must have landed
                    fx.rocdl.s_waitcnt(
                        lgkmcnt=0,
                        vmcnt=(min(b + R - 1, LM_HEAD_NB - 1) - (b + 1)) * PER,
                    )
                    barrier()
                    _sb()
                    ops_a = read_ops(b + 1, 0)
                    _sb()
                    if b + R < LM_HEAD_NB:
                        dma(b + R)
                    _sb()
                mfmas(ops_b)

            for i in range_constexpr(NRW):
                rn = wave + i * NWV
                n = n0 + rn * 16 + g * 4
                for m in range_constexpr(MT):
                    r = m0 + (mhalf * MT + m) * 16 + l16
                    pk = acc[i][m].to(fx.BFloat16).bitcast(fx.Int32)
                    bo.buffer_store(
                        pk,
                        yr,
                        r * (N // 2) + n // 2,
                        mask=(rn < nfrag) & (r < i32_m),
                    )

    @flyc.jit
    def launch(
        arg_x: fx.Int64,
        arg_w: fx.Int64,
        arg_y: fx.Int64,
        i32_m: fx.Int32,
        i32_mtiles: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(arg_x, arg_w, arg_y, i32_m, i32_mtiles).launch(
            grid=(TILES * i32_mtiles, 1, 1), block=(64 * NWT, 1, 1), stream=stream
        )

    return launch


# MXFP8 projection of a draft vocabulary shard.
#
# Four waves double-buffer the weights. Eight waves read weights once and
# split activation loads to fit the smaller register budget per wave.

DRAFT_HEAD_NB = K // 128  # 48 128-K blocks
K4_BLOCKS = K // 512  # 12 4x128-K scale blocks


def _mfma_mxfp8(w_op, x_op, acc, sw, sx, sel_lo, sel_hi):
    """v_mfma_scale_f32_16x16x128_f8f6f4 pinned in AGPR; byte = sel_lo + 2 * sel_hi."""
    src2 = "$0" if acc is not None else "0"
    asm = (
        f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, {src2}, $3, $4 "
        f"op_sel:[{sel_lo},{sel_lo},0] op_sel_hi:[{sel_hi},{sel_hi},0] cbsz:0 blgp:0"
    )
    ops = [
        fx.as_ir_value(w_op),
        fx.as_ir_value(x_op),
        fx.as_ir_value(sw),
        fx.as_ir_value(sx),
    ]
    cons = "=a,v,v,v,v"
    if acc is not None:
        ops.append(fx.as_ir_value(acc))
        cons += ",0"
    return llvm.inline_asm(
        Vec.make_type(4, fx.Float32), ops, asm, cons, has_side_effects=True
    )


def _ring_depth(mt: int, mh: int, tiles: int) -> int:
    if mh == 2:
        return 2
    if tiles == 256:
        return 4 if mt <= 6 else 3
    return 3 if mt <= 6 else 2


@functools.cache
def compile_mxfp8_gemm_n50016_k6144(mt: int, mh: int = 1, tiles: int = 256):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    from sgl_amd_mono.common.ops import written_order

    TILES = tiles
    NRB = G16 // TILES
    NBIG = G16 - NRB * TILES
    NR = NRB + 1
    NRW = (NR + NWV - 1) // NWV
    MT, MH = mt, mh
    # The full 256-row tile benefits from issuing weight loads before
    # activations. Let LLVM overlap the two streams on smaller tiles.
    load_order = written_order if MH == 2 and MT == MT_MAX else nullcontext
    NWT = NWV * MH
    MTT = MT * MH
    R = _ring_depth(MT, MH, TILES)
    TM = 16 * MTT
    XD = MTT * 2
    XPW = (XD + NWT - 1) // NWT
    PER = NRW * 2 // MH + XPW
    WF = NR + 1
    SLOT = (WF + MTT) * 2048
    USE_LDS_EPI = TILES == 200 and MH == 2
    LDS = max(R * SLOT, TM * 256 * 2) if USE_LDS_EPI else R * SLOT
    assert 1 <= MT <= MT_MAX and LDS <= 160 * 1024 and (R - 1) * PER <= 63, (
        LDS,
        R,
        PER,
    )

    @fx.struct
    class Shared:
        buf: fx.Array[fx.Uint8, LDS, 16]

    name = f"mxfp8_gemm_n50016_k6144_t{TILES}_tm{TM}_r{R}_w{NWT}"

    @flyc.kernel(name=name, known_block_size=[64 * NWT, 1, 1])
    def kernel(
        arg_x: fx.Int64,
        arg_xs: fx.Int64,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_y: fx.Int64,
        i32_m: fx.Int32,
        i32_m16: fx.Int32,
        i32_mtiles: fx.Int32,
    ):
        tx, bid = fx.thread_idx.x, fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave_all = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        wave = wave_all % NWV
        mhalf = wave_all // NWV

        xcd = bid % 8
        j = bid // 8
        t = (j // i32_mtiles) * 8 + xcd
        m0 = (j % i32_mtiles) * TM
        big = t < NBIG
        n0 = big.select(t * (16 * NR), t * (16 * NRB) + NBIG * 16)
        nfrag = big.select(fx.Int32(NR), fx.Int32(NRB))
        g = lane // 16
        l16 = lane % 16
        r8 = lane // 8

        xr = bo.create_buffer_resource_from_addr(
            arg_x, num_records_bytes=fx.Int64(i32_m) * fx.Int64(K)
        )
        xsr = bo.create_buffer_resource_from_addr(
            arg_xs, num_records_bytes=fx.Int64(i32_m16) * fx.Int64(K4_BLOCKS * 256)
        )
        wr = bo.create_buffer_resource_from_addr(
            arg_w, num_records_bytes=fx.Int64(N) * fx.Int64(K)
        )
        wsr = bo.create_buffer_resource_from_addr(
            arg_ws, num_records_bytes=fx.Int64(G16) * fx.Int64(K4_BLOCKS * 256)
        )
        yr = bo.create_buffer_resource_from_addr(
            arg_y, num_records_bytes=fx.Int64(i32_m) * fx.Int64(N * 2)
        )
        lds_base = fx.Int32(fx.ptrtoint(smem.buf.ptr))

        w_src, w_dst = [], []
        for i in range_constexpr(NRW):
            rn = wave + i * NWV
            ok = rn < nfrag
            for jq in range_constexpr(2 // MH):
                jj = mhalf + jq if MH == 2 else jq
                pc = (lane % 8) ^ ((r8 // 2) + jj * 4)
                off = (n0 // 16 + rn) * (K * 16) + (jj * 8 + r8) * 128 + pc * 16
                w_src.append(ok.select(off, fx.Int32(0x70000000)))
                w_dst.append((ok.select(rn, fx.Int32(NR)) * 2 + jj) * 1024)

        x_src, x_dst = [], []
        for i in range_constexpr(XPW):
            d = wave_all + i * NWT
            d = (d < XD).select(d, fx.Int32(XD - 1))
            jx = d % 2
            row = m0 + (d // 2) * 16 + jx * 8 + r8
            row = (row < i32_m).select(row, i32_m - 1)
            px = (lane % 8) ^ ((r8 // 2) + jx * 4)
            x_src.append(row * K + px * 16)
            x_dst.append((WF * 2 + d) * 1024)

        aux_w = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), W_CM)
        aux_x = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)

        issue = head_loader(lds_base, R, SLOT)

        def dma(b):
            with load_order():
                for q in range_constexpr(NRW * 2 // MH):
                    issue(wr, w_dst[q], w_src[q], b, b * 2048, aux_w)
                for q in range_constexpr(XPW):
                    issue(xr, x_dst[q], x_src[q], b, b * 128, aux_x)

        ws_base = []
        for i in range_constexpr(NRW):
            rn = wave + i * NWV
            ok = rn < nfrag
            grp = ok.select(n0 // 16 + rn, fx.Int32(0))
            ws_base.append(grp * (K4_BLOCKS * 64) + lane)

        xs_base = []
        for m in range_constexpr(MT):
            mg = m0 // 16 + mhalf * MT + m
            safe_mg = (mg < i32_m16).select(mg, fx.Int32(0))
            xs_base.append(safe_mg * (K4_BLOCKS * 64) + lane)

        def load_scales(k4):
            w_sc = [
                fx.Int32(
                    bo.buffer_load(
                        wsr,
                        ws_base[i] + k4 * 64,
                        vec_width=1,
                        dtype=fx.Int32,
                        cache_modifier=W_CM,
                    )
                )
                for i in range_constexpr(NRW)
            ]
            x_sc = [
                fx.Int32(
                    bo.buffer_load(
                        xsr, xs_base[m] + k4 * 64, vec_width=1, dtype=fx.Int32
                    )
                )
                for m in range_constexpr(MT)
            ]
            return w_sc, x_sc

        wpos = [
            (wave + i * NWV < NR).select(wave + i * NWV, fx.Int32(NR))
            for i in range_constexpr(NRW)
        ]
        r8r = l16 % 8
        hh = l16 // 8
        rd_off = [
            hh * 1024 + (r8r * 8 + ((kk * 4 + g) ^ ((r8r // 2) + hh * 4))) * 16
            for kk in range_constexpr(2)
        ]

        def rd_op(b, pos):
            base = lds_base + (b % R) * SLOT + pos * 2048
            h0 = llvm.load(T.vec(4, T.i32), _lds_ptr(base + rd_off[0]), alignment=16)
            h1 = llvm.load(T.vec(4, T.i32), _lds_ptr(base + rd_off[1]), alignment=16)
            return _pack8(h0, h1)

        def barrier():
            llvm.inline_asm(None, [], "s_barrier", "~{memory}", has_side_effects=True)

        for b in range_constexpr(R):
            dma(b)
        _sb()
        fx.rocdl.s_waitcnt(vmcnt=(R - 1) * PER)
        barrier()
        _sb()

        acc = [[None for _ in range_constexpr(MT)] for _ in range_constexpr(NRW)]

        if const_expr(MH == 1):
            # 4 waves/WG (256 VGPRs/wave): double-buffer W LDS reads + overlap next DMA with MFMAs
            P = (MT + 1) // 2 if MT >= 5 else MT
            ws_cur, xs_cur = load_scales(0)
            wv_cur = [rd_op(0, wpos[i]) for i in range_constexpr(NRW)]
            for b in range_constexpr(DRAFT_HEAD_NB):
                sel_lo = b & 1
                sel_hi = (b >> 1) & 1
                if const_expr(b > 0 and b % 4 == 0):
                    ws_cur, xs_cur = load_scales(b // 4)
                xv0 = [rd_op(b, WF + m) for m in range_constexpr(0, P)]
                _sb()
                if const_expr(P == MT and b + 1 < DRAFT_HEAD_NB):
                    fx.rocdl.s_waitcnt(
                        lgkmcnt=0,
                        vmcnt=(min(b + R - 1, DRAFT_HEAD_NB - 1) - (b + 1)) * PER,
                    )
                    barrier()
                    _sb()
                    if const_expr(b + R < DRAFT_HEAD_NB):
                        dma(b + R)
                    _sb()
                    wv_next = [rd_op(b + 1, wpos[i]) for i in range_constexpr(NRW)]
                    _sb()
                for i in range_constexpr(NRW):
                    for m in range_constexpr(0, P):
                        acc[i][m] = _mfma_mxfp8(
                            wv_cur[i],
                            xv0[m],
                            acc[i][m],
                            ws_cur[i],
                            xs_cur[m],
                            sel_lo,
                            sel_hi,
                        )
                if const_expr(P < MT):
                    _sb()
                    xv1 = [rd_op(b, WF + m) for m in range_constexpr(P, MT)]
                    _sb()
                    if const_expr(b + 1 < DRAFT_HEAD_NB):
                        fx.rocdl.s_waitcnt(
                            lgkmcnt=0,
                            vmcnt=(min(b + R - 1, DRAFT_HEAD_NB - 1) - (b + 1)) * PER,
                        )
                        barrier()
                        _sb()
                        if const_expr(b + R < DRAFT_HEAD_NB):
                            dma(b + R)
                        _sb()
                        wv_next = [rd_op(b + 1, wpos[i]) for i in range_constexpr(NRW)]
                        _sb()
                    for i in range_constexpr(NRW):
                        for m in range_constexpr(P, MT):
                            acc[i][m] = _mfma_mxfp8(
                                wv_cur[i],
                                xv1[m - P],
                                acc[i][m],
                                ws_cur[i],
                                xs_cur[m],
                                sel_lo,
                                sel_hi,
                            )
                _sb()
                if const_expr(b + 1 < DRAFT_HEAD_NB):
                    wv_cur = wv_next
        else:
            # 8 waves/WG (128 VGPRs/wave): single-buffered W (zero VGPR spills) + overlapped next DMA
            P = (MT + 1) // 2 if MT >= 5 else MT
            for b in range_constexpr(DRAFT_HEAD_NB):
                sel_lo = b & 1
                sel_hi = (b >> 1) & 1
                if const_expr(b % 4 == 0):
                    ws_cur, xs_cur = load_scales(b // 4)
                _sb()
                wv = [rd_op(b, wpos[i]) for i in range_constexpr(NRW)]
                xv0 = [rd_op(b, WF + mhalf * MT + m) for m in range_constexpr(0, P)]
                _sb()
                if const_expr(P == MT and b + 1 < DRAFT_HEAD_NB):
                    fx.rocdl.s_waitcnt(
                        lgkmcnt=0,
                        vmcnt=(min(b + R - 1, DRAFT_HEAD_NB - 1) - (b + 1)) * PER,
                    )
                    barrier()
                    _sb()
                    if const_expr(b + R < DRAFT_HEAD_NB):
                        dma(b + R)
                    _sb()
                for i in range_constexpr(NRW):
                    for m in range_constexpr(0, P):
                        acc[i][m] = _mfma_mxfp8(
                            wv[i],
                            xv0[m],
                            acc[i][m],
                            ws_cur[i],
                            xs_cur[m],
                            sel_lo,
                            sel_hi,
                        )
                if const_expr(P < MT):
                    _sb()
                    xv1 = [
                        rd_op(b, WF + mhalf * MT + m) for m in range_constexpr(P, MT)
                    ]
                    _sb()
                    if const_expr(b + 1 < DRAFT_HEAD_NB):
                        fx.rocdl.s_waitcnt(
                            lgkmcnt=0,
                            vmcnt=(min(b + R - 1, DRAFT_HEAD_NB - 1) - (b + 1)) * PER,
                        )
                        barrier()
                        _sb()
                        if const_expr(b + R < DRAFT_HEAD_NB):
                            dma(b + R)
                        _sb()
                    for i in range_constexpr(NRW):
                        for m in range_constexpr(P, MT):
                            acc[i][m] = _mfma_mxfp8(
                                wv[i],
                                xv1[m - P],
                                acc[i][m],
                                ws_cur[i],
                                xs_cur[m],
                                sel_lo,
                                sel_hi,
                            )
                _sb()

        flat = [acc[i][m] for i in range_constexpr(NRW) for m in range_constexpr(MT)]
        pinned = _pin_accumulators(flat)
        idx = 0
        for i in range_constexpr(NRW):
            for m in range_constexpr(MT):
                acc[i][m] = pinned[idx]
                idx += 1

        if const_expr(USE_LDS_EPI):
            fx.rocdl.s_waitcnt(lgkmcnt=0, vmcnt=0)
            barrier()
            out_view = fx.make_view(
                fx.recast_iter(fx.Int32, smem.buf.ptr), fx.make_layout(TM * 128, 1)
            )
            out8 = fx.logical_divide(out_view, fx.make_layout(2, 1))
            out16 = fx.logical_divide(out_view, fx.make_layout(4, 1))
            atom8 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)
            atom16 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            for i in range_constexpr(NRW):
                rn = wave + i * NWV
                for m in range_constexpr(MT):
                    r = (mhalf * MT + m) * 16 + l16
                    c = rn * 16 + g * 4
                    a = acc[i][m]
                    pk0 = _cvt_pk_bf16(_acc_read(a, 0), _acc_read(a, 1))
                    pk1 = _cvt_pk_bf16(_acc_read(a, 2), _acc_read(a, 3))
                    pk = Vec.from_elements([pk0, pk1], fx.Int32)
                    phys = (r * 128 + c // 2) ^ ((r % 8) * 4)
                    rmem = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
                    rmem.store(pk)
                    fx.copy(atom8, rmem, fx.slice(out8, (None, phys // 2)))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            barrier()
            for it in range_constexpr((TM * 256 // 8 + 64 * NWT - 1) // (64 * NWT)):
                v = tx + it * (64 * NWT)
                r = v // 32
                c = (v % 32) * 8
                phys = (r * 128 + c // 2) ^ ((r % 8) * 4)
                rmem = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                fx.copy(atom16, fx.slice(out16, (None, phys // 4)), rmem)
                val = Vec(rmem.load())
                bo.buffer_store(
                    val,
                    yr,
                    (m0 + r) * (N // 2) + (n0 + c) // 2,
                    mask=(r < TM) & (m0 + r < i32_m) & (c < nfrag * 16),
                )
        else:
            for i in range_constexpr(NRW):
                rn = wave + i * NWV
                n = n0 + rn * 16 + g * 4
                for m in range_constexpr(MT):
                    r = m0 + (mhalf * MT + m) * 16 + l16
                    a = acc[i][m]
                    pk0 = _cvt_pk_bf16(_acc_read(a, 0), _acc_read(a, 1))
                    pk1 = _cvt_pk_bf16(_acc_read(a, 2), _acc_read(a, 3))
                    pk = Vec.from_elements([pk0, pk1], fx.Int32)
                    bo.buffer_store(
                        pk,
                        yr,
                        r * (N // 2) + n // 2,
                        mask=(rn < nfrag) & (r < i32_m),
                    )

    @flyc.jit
    def launch(
        arg_x: fx.Int64,
        arg_xs: fx.Int64,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_y: fx.Int64,
        i32_m: fx.Int32,
        i32_m16: fx.Int32,
        i32_mtiles: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(arg_x, arg_xs, arg_w, arg_ws, arg_y, i32_m, i32_m16, i32_mtiles).launch(
            grid=(TILES * i32_mtiles, 1, 1), block=(64 * NWT, 1, 1), stream=stream
        )

    return launch


# Quantize the K=6144 draft head and its input rows to MXFP8.

WAVES = 4


def _quad_max(v):
    m = _i32_max(v, _dpp(v, 0xB1))
    return _i32_max(m, _dpp(m, 0x4E))


@functools.cache
def compile_mxfp8_quant_k6144():
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    name = "flydsl_mxfp8_quant_k6144_4x128"

    @flyc.kernel(name=name, known_block_size=[64 * WAVES, 1, 1])
    def quant(
        arg_x: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i32_m: fx.Int32,
        i32_m16: fx.Int32,
    ):
        tx = fx.thread_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        tile = fx.block_idx.x
        mb = tile // K4_BLOCKS
        k4 = tile % K4_BLOCKS
        row0 = mb * 16 + wave * 4
        x = bo.create_buffer_resource_from_addr(
            arg_x, num_records_bytes=fx.Int64(i32_m) * fx.Int64(K * 2)
        )
        q = bo.create_buffer_resource_from_addr(
            arg_q, num_records_bytes=fx.Int64(i32_m) * fx.Int64(K)
        )
        scales = bo.create_buffer_resource_from_addr(
            arg_s, num_records_bytes=fx.Int64(i32_m16) * fx.Int64(K4_BLOCKS * 256)
        )

        # Stage four coalesced rows. A partial final tile rereads its last row.
        src = []
        for j in range_constexpr(4):
            row = row0 + j
            src.append((row < i32_m).select(row, i32_m - 1))

        loads = []
        for j in range_constexpr(4):
            x_dw = src[j] * (K // 2) + k4 * 256 + lane * 4
            loads.append(
                bo.buffer_load(x, x_dw, vec_width=4, dtype=fx.Int32, cache_modifier=2)
            )

        # Adjacent lanes share one scale per row. Lane j of each quad stores
        # row j, so the four lanes cover four rows without LDS or a barrier.
        scale_byte = fx.Int32(0)
        for j in range_constexpr(4):
            row = row0 + j
            vals = [Vec(loads[j])[e] for e in range_constexpr(4)]
            sb, scale = _e8m0_bf16(_quad_max(_amax_bf16(vals)))
            bo.buffer_store(
                _quant_bf16(vals, scale),
                q,
                row * K + k4 * 512 + lane * 8,
                mask=row < i32_m,
                offset_is_bytes=True,
            )
            scale_byte = (lane % 4 == j).select(sb, scale_byte)
        # Packed scales are [row tile, K tile, group, row, 128-channel block].
        local_row = wave * 4 + lane % 4
        off = tile * 256 + (lane // 4 % 4) * 64 + local_row * 4 + lane // 16
        valid = mb * 16 + local_row < i32_m
        bo.buffer_store(
            valid.select(scale_byte, fx.Int32(0)).to(fx.Int8),
            scales,
            off,
            offset_is_bytes=True,
        )

    @flyc.jit
    def launch(
        arg_x: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i32_m: fx.Int32,
        i32_m16: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        quant(arg_x, arg_q, arg_s, i32_m, i32_m16).launch(
            grid=(fx.Int64(i32_m16) * fx.Int64(K4_BLOCKS), 1, 1),
            block=(64 * WAVES, 1, 1),
            stream=stream,
        )

    return launch


def quantize_k6144(
    x: torch.Tensor,
    q_out: torch.Tensor,
    s_out: torch.Tensor,
) -> None:
    """Pack BF16 rows to FP8 codes and the E8M0 scale layout for the draft head."""
    m = x.shape[0]
    run_compiled(
        compile_mxfp8_quant_k6144(),
        x.data_ptr(),
        q_out.data_ptr(),
        s_out.data_ptr(),
        m,
        (m + 15) // 16,
        torch.cuda.current_stream(x.device),
    )
