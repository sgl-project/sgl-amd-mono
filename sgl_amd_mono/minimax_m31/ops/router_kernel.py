# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/router_gemm.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/router_gemm_direct.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/router_mxfp4_quant.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/router_mxfp4_mxfp8_quant_line_layout.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/router_topk.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/router_topk_mxfp4_mxfp8_quant_sorted_tasks.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/router_topk_mxfp4_mxfp8_quant.py
"""Router projection and top-4 selection, with the expert input quantized in the same pass."""

import functools
import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple
from sgl_amd_mono.common.precompile import run_compiled

from .compiled import PRELOAD_HINTS
from .device import _amax_bf16, _as_f32, _i32_max, _maxf_nn, _scale_off, pk_bf16
from .expert_common import _lds_load_vec, _lds_store_vec, _raw_value
from .mxfp8_gemm_kernel import _swap16, _swap32
from .shared_expert_kernel import _e8m0_fp8, _fp8, dual_quant_group, store_dual_quant
from .warm_up import launcher

SOURCES = kernel_sources(__name__)


# Split-K router for M3.1. Each workgroup scores one block of experts.
#
# The gate can be row-major or packed in 16-expert by 32-column lines.
# Its three BF16 terms always use two FP32 accumulators, one for the high
# term and one for the two remainders in block order.

H, E = 6144, 128
BLOCKS = H // 32  # 32-value groups per row


def _split3(w):
    """4 fp32 (i32 bits) -> three terms of 2 bf16-pair dwords: RN(w), RN(w - w0), RN(w - w0 - w1), exact remainders."""
    parts = [[], [], []]
    for i in range_constexpr(2):
        a = fx.Int32(w[2 * i]).bitcast(fx.Float32)
        b = fx.Int32(w[2 * i + 1]).bitcast(fx.Float32)
        for p in range_constexpr(3):
            pk = pk_bf16(a, b)
            parts[p].append(pk)
            if p < 2:
                a = a - (pk << 16).bitcast(fx.Float32)
                b = b - (pk & -65536).bitcast(fx.Float32)
    return parts


@launcher
def compile_router_gemm(
    mfma: int,
    split_k: int,
    block_k: int,
    waves: int,
    helpers: int,
    quant: int = 0,
    x_direct: bool = False,
    token_major: bool = False,
    lines: bool = False,
):
    """Quantization groups can follow (1) or precede (2) the router."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert split_k % 8 == 0 and quant in (0, 1, 2)
    NW, NT = waves, waves + helpers
    NB = MT = mfma
    SUBK = 32 if mfma == 16 else 16
    KC = H // split_k
    SPB = block_k // SUBK
    NSTEP = KC // block_k
    assert KC % block_k == 0 and block_k % SUBK == 0
    NACC = MT * NB // 64
    NBLK = E // NB
    W_PIECES = NB * block_k // 4 // (64 * NT)
    X_PIECES = MT * block_k // 8 // 64
    assert NB * block_k // 4 == W_PIECES * 64 * NT and X_PIECES >= 1
    W_SLOT = 3 * SPB * 64
    X_SLOT = SPB * 64
    PPR = block_k // 8
    assert PPR <= 16
    Q8 = SUBK // 8

    def swz(chunk, kp):
        return chunk ^ (kp * (16 // PPR))

    name = (
        f"router_gemm_bf16x3_h6144_e128_mfma{mfma}_s{split_k}_bk{block_k}_w{NW}_hw{helpers}"
        + ("_lines" if lines else "")
        + (f"_dual_quant{quant}" if quant else "")
        + ("_xd" if x_direct else "")
        + ("_token_partials" if token_major else "")
    )

    @fx.struct
    class Shared:
        w: fx.Array[fx.Int32, NSTEP * W_SLOT * 4, 16]
        x: fx.Array[fx.Int32, 2 * NW * X_SLOT * 4, 16]

    def mfma_op(a, b, acc):
        av = Vec(a).bitcast(fx.BFloat16)
        bv = Vec(b).bitcast(fx.BFloat16)
        fn = (
            fx.rocdl.mfma_f32_16x16x32_bf16
            if mfma == 16
            else fx.rocdl.mfma_f32_32x32x16_bf16
        )
        return Vec(fn(Vec.make_type(NACC, fx.Float32), [av, bv, acc, 0, 0, 0]))

    @flyc.kernel(name=name, known_block_size=[64 * NT, 1, 1])
    def kernel(
        arg_x: fx.Int64,  # [m, H] bf16, row stride i32_sx
        arg_w: fx.Int64,  # FP32 gate, row-major or line layout
        arg_p: fx.Int64,  # partials [split_k, m, E] fp32
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
        arg_q: fx.Int64,  # quant: e2m1 codes [M, H / 2], e8m0 [M, H / 32], e4m3 [M, H], e8m0 [M, H / 32]
        arg_s: fx.Int64,
        arg_q8: fx.Int64,
        arg_s8: fx.Int64,
    ):
        tx, bid0 = fx.thread_idx.x, fx.block_idx.x
        n_router = (i32_m + (MT * NW - 1)) // (MT * NW) * (NBLK * split_k)
        n_q = (i32_m * BLOCKS + (64 * NT * 8 - 1)) // (64 * NT * 8) * 8
        if const_expr(quant == 1):
            if bid0 >= n_router:
                blk = (bid0 - n_router) * (64 * NT) + tx
                if blk < i32_m * BLOCKS:
                    dual_quant_group(i32_m, arg_x, arg_q, arg_s, arg_q8, arg_s8, blk)
        if const_expr(quant == 2):
            if bid0 < n_q:
                blk = bid0 * (64 * NT) + tx
                if blk < i32_m * BLOCKS:
                    dual_quant_group(i32_m, arg_x, arg_q, arg_s, arg_q8, arg_s8, blk)
        bid = bid0 - n_q if const_expr(quant == 2) else bid0
        if (bid >= 0) & (bid < n_router):
            lane = tx % 64
            wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            # bid = (g * NBLK + nbg) * split_k + s: a split's workgroups share an XCD
            s = bid % split_k
            nbg = (bid // split_k) % NBLK
            g = bid // (split_k * NBLK)
            t0 = (g * NW + wave) * MT
            smem = fx.SharedAllocator().allocate(Shared).peek()

            def view16(arr, n):
                return fx.logical_divide(
                    fx.make_view(
                        fx.recast_iter(fx.Int32, arr.ptr), fx.make_layout(n, 1)
                    ),
                    fx.make_layout(4, 1),
                )

            w16 = view16(smem.w, NSTEP * W_SLOT * 4)
            w8 = fx.logical_divide(
                fx.make_view(
                    fx.recast_iter(fx.Int32, smem.w.ptr),
                    fx.make_layout(NSTEP * W_SLOT * 4, 1),
                ),
                fx.make_layout(2, 1),
            )
            x16 = view16(smem.x, 2 * NW * X_SLOT * 4)
            atom16 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            atom8 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)
            wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=E * H * 4)
            xr = bo.create_buffer_resource_from_addr(
                arg_x, num_records_bytes=fx.Int64(i32_m) * fx.Int64(i32_sx * 2)
            )
            pr = bo.create_buffer_resource_from_addr(
                arg_p, num_records_bytes=fx.Int64(i32_m) * (split_k * E * 4)
            )
            k_base = s * KC

            def x_piece(it):
                u = it * 64 + lane
                return u // (block_k // 8), u % (block_k // 8)

            xl = []
            for st in range_constexpr(NSTEP if x_direct else 0):
                # x_direct: each wave's own m-tile in the MFMA lane order (row lane % 16, k piece lane // 16)
                for jj in range_constexpr(SPB):
                    row = t0 + lane % MT
                    xl.append(
                        Vec(
                            bo.buffer_load(
                                xr,
                                (
                                    row * i32_sx
                                    + k_base
                                    + st * block_k
                                    + jj * SUBK
                                    + (lane // MT) * 8
                                )
                                >> 1,
                                vec_width=4,
                                dtype=fx.Int32,
                                mask=row < i32_m,
                            )
                        )
                    )
            for st in range_constexpr(0 if x_direct else NSTEP):
                for it in range_constexpr(X_PIECES):
                    r, kp = x_piece(it)
                    row = t0 + r
                    xl.append(
                        Vec(
                            bo.buffer_load(
                                xr,
                                (row * i32_sx + k_base + st * block_k + kp * 8) >> 1,
                                vec_width=4,
                                dtype=fx.Int32,
                                mask=(row < i32_m) & (wave < NW)
                                if const_expr(helpers > 0)
                                else row < i32_m,
                            )
                        )
                    )

            def w_piece(it):
                # A lane reads four FP32 weights. Recover the LDS coordinates
                # from its linear piece number in the physical gate layout.
                u = it * 64 * NT + tx
                if const_expr(lines):
                    return u % NB, (u // 128) * 8 + (u % 64 // NB) * 2 + u // 64 % 2
                return u // (block_k // 4), u % (block_k // 4)

            def w_offset(it, st):
                k = k_base + st * block_k
                if const_expr(lines):
                    u = it * 64 * NT + tx
                    return ((k // 32 + u // 128) * E + nbg * NB) * 32 + u % 128 * 4
                n, kp = w_piece(it)
                return (nbg * NB + n) * H + k + kp * 4

            wl = []
            for st in range_constexpr(NSTEP):
                for it in range_constexpr(W_PIECES):
                    wl.append(
                        Vec(
                            bo.buffer_load(
                                wr,
                                w_offset(it, st),
                                vec_width=4,
                                dtype=fx.Int32,
                            )
                        )
                    )

            def stage_w(st):
                for it in range_constexpr(W_PIECES):
                    n, kp = w_piece(it)
                    slot = st * W_SLOT
                    kq = kp // 2
                    chunk = slot + swz((kq // Q8) * 64 + n + NB * (kq % Q8), kq)
                    parts = _split3(
                        [
                            fx.Int32(wl[st * W_PIECES + it][e])
                            for e in range_constexpr(4)
                        ]
                    )
                    for p in range_constexpr(3):
                        r8 = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
                        r8.store(Vec.from_elements(parts[p], fx.Int32))
                        dst = fx.slice(w8, (None, (chunk + p * SPB * 64) * 2 + kp % 2))
                        fx.copy(atom8, r8, dst)

            def stage_x(st):
                if const_expr(x_direct):
                    return
                xslot = ((st % 2) * NW + wave) * X_SLOT
                for it in range_constexpr(X_PIECES):
                    r, kp = x_piece(it)
                    r16 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    r16.store(xl[st * X_PIECES + it])
                    c = swz((kp // Q8) * 64 + r + MT * (kp % Q8), kp)
                    fx.copy(atom16, r16, fx.slice(x16, (None, xslot + c)))

            def operands(st):
                """x of step ``st`` and each n-block's weight terms, in the MFMA lane order."""
                xslot = ((st % 2) * NW + wave) * X_SLOT
                xs, ws = [], []
                for jj in range_constexpr(SPB if not x_direct else 0):
                    c = swz(jj * 64 + lane, jj * Q8 + lane // MT)
                    r16 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    fx.copy(atom16, fx.slice(x16, (None, xslot + c)), r16)
                    xs.append(Vec(r16.load()))
                if const_expr(x_direct):
                    xs = xl[st * SPB : (st + 1) * SPB]
                slot = st * W_SLOT
                for p in range_constexpr(3):
                    for jj in range_constexpr(SPB):
                        c = swz(jj * 64 + lane, jj * Q8 + lane // MT)
                        r16 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                        fx.copy(
                            atom16,
                            fx.slice(w16, (None, slot + p * SPB * 64 + c)),
                            r16,
                        )
                        ws.append(Vec(r16.load()))
                return xs, ws

            for st in range_constexpr(NSTEP):
                stage_w(st)
            fx.gpu.barrier()

            # Load-only waves take part in the weight barrier, then stop.
            def project():
                stage_x(0)
                acc_hi = Vec.filled(NACC, 0.0, fx.Float32)
                acc_lo = Vec.filled(NACC, 0.0, fx.Float32)
                nxt = operands(0)
                for st in range_constexpr(NSTEP):
                    xs, ws = nxt
                    if const_expr(st + 1 < NSTEP):
                        stage_x(st + 1)
                        nxt = operands(st + 1)
                    fx.rocdl.sched_barrier(0)
                    for jj in range_constexpr(SPB):
                        acc_hi = mfma_op(ws[jj], xs[jj], acc_hi)
                    for p in range_constexpr(1, 3):
                        for jj in range_constexpr(SPB):
                            acc_lo = mfma_op(ws[p * SPB + jj], xs[jj], acc_lo)
                m = t0 + lane % MT
                q = lane // MT
                out = [
                    fx.Float32(acc_hi[i]) + fx.Float32(acc_lo[i])
                    for i in range_constexpr(NACC)
                ]
                # 32-wide MFMA produces four groups of four experts per lane.
                base = (m * split_k + s) if const_expr(token_major) else (s * i32_m + m)
                for group in range_constexpr(NACC // 4):
                    n = nbg * NB + group * 8 + q * 4
                    bo.buffer_store(
                        Vec.from_elements(out[4 * group : 4 * group + 4], fx.Float32),
                        pr,
                        base * E + n,
                        mask=m < i32_m,
                    )

            if const_expr(helpers):
                if wave < NW:
                    project()
            else:
                project()

    @flyc.jit
    def launch_router_gemm_mxfp4_moe(
        arg_x: fx.Int64,
        arg_w: fx.Int64,
        arg_p: fx.Int64,
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_q8: fx.Int64,
        arg_s8: fx.Int64,
        stream: fx.Stream,
    ):
        _ = keyed
        groups = (i32_m + (MT * NW - 1)) // (MT * NW)
        nq = 0
        if const_expr(quant == 1):
            nq = (i32_m * BLOCKS + (64 * NT - 1)) // (64 * NT)
        if const_expr(quant == 2):
            nq = (i32_m * BLOCKS + (64 * NT * 8 - 1)) // (64 * NT * 8) * 8
        kernel(arg_x, arg_w, arg_p, i32_m, i32_sx, arg_q, arg_s, arg_q8, arg_s8).launch(
            grid=(fx.Int64(groups * (NBLK * split_k) + nq), 1, 1),
            block=(64 * NT, 1, 1),
            stream=stream,
        )

    launch_router_gemm_mxfp4_moe.kernel_name = name
    launch_router_gemm_mxfp4_moe.compile_hints = {
        **PRELOAD_HINTS,
        "waves_per_eu": 1 if mfma == 32 else 2,
    }
    return launch_router_gemm_mxfp4_moe


@functools.cache
def get_router(config, *, quant=0, x_direct=False, token_major=False, lines=False):
    return compile_router_gemm(*config, quant, x_direct, token_major, lines)


def router_config(rows: int) -> tuple[int, int, int, int, int] | None:
    """MFMA width, K splits, K tile, token waves, load-only waves.

    Keep the split count and K tile fixed for each tier. The verifier depends
    on the accumulation order, even when the top two scores are close.
    """
    if rows <= 64:
        return 16, 48, 64, 2 if rows <= 32 else 4, 0
    if rows <= 192:
        return 16, 16, 128, 4 if rows <= 128 else 8, 0
    if rows <= 384:
        return 16, 16, 64, 4, 0
    if rows <= 512:
        return 32, 16, 64, 4, 0
    if rows <= 2047:
        # Use the fewest token waves for the same number of rounds.
        # A single seven-wave round tied eight waves at 896 rows.
        rounds = (rows + 1023) // 1024
        waves = (rows + 128 * rounds - 1) // (128 * rounds)
        if rounds == 1 and waves == 7:
            waves = 8
        return 32, 16, 64, waves, 8 - waves
    return None  # Larger calls use the fused BF16x3 router and MXFP4 input quantizer.


def router_gemm_partials(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    router_weight_lines: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """FP32 partials [m, split_k, 128] in the configured split order, contiguous to 64 rows and a view of
    [split_k, m, 128] above; None outside the covered shapes and row counts.

    Args:
        router_weight_lines: the gate in ``router_line_layout``, used by the 1-32 row tiers when given.
    """
    m = hidden_states.shape[0]
    if (
        m == 0
        or hidden_states.dim() != 2
        or hidden_states.shape[1] != H
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.stride(1) != 1
        or hidden_states.stride(0) % 2
        or router_weight.shape != (E, H)
        or router_weight.dtype != torch.float32
        or not router_weight.is_contiguous()
    ):
        return None
    config = router_config(m)
    if config is None:
        return None
    split_k = config[1]
    token_major = m <= 64
    partials = torch.empty(
        (split_k, m, E), dtype=torch.float32, device=hidden_states.device
    )
    packed = (
        router_weight_lines is not None
        and m <= 32
        and router_weight_lines.dtype == torch.float32
        and router_weight_lines.is_contiguous()
        and router_weight_lines.numel() == E * H
    )
    gate = router_weight_lines if packed else router_weight
    if packed and m <= 16:
        # One wave can consume the packed gate directly, with no LDS.

        run_compiled(
            direct_router(),
            hidden_states.data_ptr(),
            gate.data_ptr(),
            partials.data_ptr(),
            m,
            hidden_states.stride(0),
            torch.cuda.current_stream(),
        )
    else:
        # Four waves benefit from direct x loads only below the quantized tier.
        run_compiled(
            get_router(
                config, x_direct=33 <= m <= 57, token_major=token_major, lines=packed
            ),
            hidden_states.data_ptr(),
            gate.data_ptr(),
            partials.data_ptr(),
            m,
            hidden_states.stride(0),
            0,
            0,
            0,
            0,
            torch.cuda.current_stream(),
        )
    return partials.view(m, split_k, E) if token_major else partials.permute(1, 0, 2)


# One-wave M3.1 router for up to 16 rows and a packed gate.
#
# Load one contiguous KiB per wave and split FP32 weights into three
# BF16 terms in registers. Each lane accumulates four expert scores.


@functools.cache
@launcher
def direct_router():
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    # Keep 48 splits of 128 columns and the router's 64-column order.
    split_k, block_k = 48, 64
    NB = 16
    SUBK = 32
    KC = H // split_k
    NK = KC // SUBK  # 32-k MFMA steps of the split
    SPB = block_k // SUBK  # MFMA steps per BLOCK_K
    assert KC % block_k == 0 and block_k % SUBK == 0
    NBLK = E // NB
    name = "router_gemm_bf16x3_direct_h6144_e128_mfma16_s48_lines"

    def mfma_op(a, b, acc):
        av = Vec(a).bitcast(fx.BFloat16)
        bv = Vec(b).bitcast(fx.BFloat16)
        return Vec(
            fx.rocdl.mfma_f32_16x16x32_bf16(
                Vec.make_type(4, fx.Float32), [av, bv, acc, 0, 0, 0]
            )
        )

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(
        arg_x: fx.Int64,  # [m, H] bf16, row stride i32_sx
        arg_w: fx.Int64,  # FP32 line layout
        arg_p: fx.Int64,  # partials [m, split_k, E] fp32
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
    ):
        tx, bid = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        s = bid % split_k
        nb = (bid // split_k) % NBLK
        i = lane % 16
        q = lane // 16
        wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=E * H * 4)
        xr = bo.create_buffer_resource_from_addr(
            arg_x, num_records_bytes=fx.Int64(i32_m) * fx.Int64(i32_sx * 2)
        )
        pr = bo.create_buffer_resource_from_addr(
            arg_p, num_records_bytes=fx.Int64(i32_m) * (split_k * E * 4)
        )
        k0 = s * KC + q * 8
        # weight: expert nb * 16 + i, 8 fp32 per 32-k step (two dwordx4)
        wl = []
        for kk in range_constexpr(NK):
            for h in range_constexpr(2):
                # [k-step, n-block, h, q, i, 4]: k-step s * NK + kk, lane = q * 16 + i
                off = (s * NK + kk) * (E * SUBK) + nb * (NB * SUBK) + h * 256 + lane * 4
                wl.append(Vec(bo.buffer_load(wr, off, vec_width=4, dtype=fx.Int32)))
        xl = []
        for kk in range_constexpr(NK):
            xl.append(
                Vec(
                    bo.buffer_load(
                        xr,
                        (i * i32_sx + k0 + kk * SUBK) >> 1,
                        vec_width=4,
                        dtype=fx.Int32,
                        mask=i < i32_m,
                    )
                )
            )
        # three bf16 terms of each step's 8 weights, 4 dwords each in k order
        terms = []
        for kk in range_constexpr(NK):
            a = _split3([fx.Int32(wl[2 * kk][e]) for e in range_constexpr(4)])
            b = _split3([fx.Int32(wl[2 * kk + 1][e]) for e in range_constexpr(4)])
            terms.append(
                [Vec.from_elements(a[p] + b[p], fx.Int32) for p in range_constexpr(3)]
            )
        acc_hi = Vec.filled(4, 0.0, fx.Float32)
        acc_lo = Vec.filled(4, 0.0, fx.Float32)
        for st in range_constexpr(NK // SPB):
            for j in range_constexpr(SPB):
                kk = st * SPB + j
                acc_hi = mfma_op(terms[kk][0], xl[kk], acc_hi)
            for p in range_constexpr(1, 3):
                for j in range_constexpr(SPB):
                    kk = st * SPB + j
                    acc_lo = mfma_op(terms[kk][p], xl[kk], acc_lo)
        out = [
            fx.Float32(acc_hi[e]) + fx.Float32(acc_lo[e]) for e in range_constexpr(4)
        ]
        bo.buffer_store(
            Vec.from_elements(out, fx.Float32),
            pr,
            (i * split_k + s) * E + nb * NB + q * 4,
            mask=i < i32_m,
        )

    @flyc.jit
    def launch_router_gemm_direct_mxfp4_moe(
        arg_x: fx.Int64,
        arg_w: fx.Int64,
        arg_p: fx.Int64,
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(arg_x, arg_w, arg_p, i32_m, i32_sx).launch(
            grid=(fx.Int64(NBLK * split_k), 1, 1),
            block=(64, 1, 1),
            stream=stream,
        )

    launch_router_gemm_direct_mxfp4_moe.kernel_name = name
    launch_router_gemm_direct_mxfp4_moe.compile_hints = PRELOAD_HINTS
    return launch_router_gemm_direct_mxfp4_moe


# Packed BF16 conversion, quantization and K-split helpers for the router.


def _cvt_pk_fp4_bf16(old, dword, scale_f32, sel):
    """v_cvt_scalef32_pk_fp4_bf16: the two bf16 of ``dword`` (low first) / scale -> 2 e2m1 in byte ``sel``, the f32
    form's codes (a bf16 is exact in f32) without unpacking the pair."""
    pair = _llvm.BitcastOp(T.bf16x2, fx.Int32(dword).ir_value()).result
    return fx.Int32(
        _llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.cvt.scalef32.pk.fp4.bf16",
            [
                fx.Int32(old).ir_value(),
                pair,
                scale_f32.ir_value(),
                fx.Int32(sel).ir_value(),
            ],
            [],
            [],
        )
    )


def _bf16_to_f32(v):
    """8 x bf16 (2 per dword) -> 8 x f32 by a shift / a mask per value; ``.to(fx.Float32)`` takes 16 VALU per 8 (a
    second v_cvt_pk_bf16_f32 of every source value plus the shift)."""
    d = v.bitcast(fx.Int32)
    return Vec.from_elements(
        [
            _as_f32(x)
            for i in range(4)
            for x in (fx.Int32(d[i]) << 16, fx.Int32(d[i]) & fx.Int32(-65536))
        ],
        fx.Float32,
    )


def _e8m0_e2m1_even_bf16(amax_bits):
    """Quark even scale of a BF16 amax: carry at mantissa 0x60, byte >= 1."""
    t = (fx.Int32(amax_bits) - fx.Int32(0xE0)) >> 7
    return _i32_max(t, fx.Int32(1))


# (max rows, K split) that fill whole CU rounds: router + top-k -2..-18 us vs a neighbour split at 2049-21760 rows
# (above the largest DBO microbatch only a BF16 call with sequence parallelism off comes: the 10881-16384 split)
K_SPLITS = (
    (2048, 16),
    (2688, 12),
    (4096, 8),
    (5376, 6),
    (8192, 4),
    (10880, 3),
    (16384, 2),
    (21760, 3),
)
K_SPLIT_ABOVE = 2


def router_k_split(m: int) -> int:
    for bound, ks in K_SPLITS:
        if m <= bound:
            return ks
    return K_SPLIT_ABOVE


# Fuse the line-layout router and routed MXFP4 input with optional shared MXFP8.

BLOCK_M = 128  # rows per CTA (8 MFMA row tiles)
N_WAVES = 8  # one 16-expert n-tile per wave: E = 128
KT_PER_CHUNK = 2  # k-tiles (32 K each) per LDS stage / quant chunk / load batch: 153 vs 184 us with 4 at 16384 rows
LDS_ROW_B = KT_PER_CHUNK * 64 + 16  # padded A row in LDS (conflict-free reads)
LDS_SLOTS = 2  # A stages: write c + 1 while reading c
_LD_NT = 2  # non-temporal loads of y (read once per K half)
_ST_NT = 0x2  # non-temporal stores for the write-once logits
# A chunks in flight in registers: 2 is -0.5..-2% vs 3 (4: +1%) and keeps every loop-carried value in place
A_AHEAD = 2


@functools.cache
@launcher
def _compile_router(K_SPLIT: int, shared: bool, row_scales: bool):
    """Per k-tile the hi, mid and lo terms' MFMAs, K split ``K_SPLIT`` ways."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    H, E = 6144, 128
    KC = KT_PER_CHUNK
    assert E == 16 * N_WAVES and H % (K_SPLIT * 32 * KC) == 0
    KH = H // K_SPLIT  # K per CTA
    NCHUNK = KH // (32 * KC)
    ROW_DW = H // 2  # bf16 row in dwords
    SROW_B = H // 32  # scale row in bytes
    N_RT = BLOCK_M // 16
    N_THREADS = 64 * N_WAVES
    PIECES = BLOCK_M * KC * 4  # 16 B pieces of an A stage (row x 64 B per k-tile)
    PIECES_PER_LANE = PIECES // N_THREADS
    SEGS = KC * 4  # 16 B segments per row per stage
    SLOT_B = BLOCK_M * LDS_ROW_B
    assert PIECES % N_THREADS == 0 and LDS_SLOTS * SLOT_B <= 160 * 1024
    name = f"router_bf16x3_mxfp4_even_quant_h6144_e128_ks{K_SPLIT}"
    if shared:
        name += "_fp8_rows" if row_scales else "_fp8_tiles"
    assert NCHUNK % 2 == 0  # the 2-chunk loop body
    # chunks per code / scale store, 4 (a row's 128 B of codes = one line) or 2: -6% at 32768 rows vs per-k-tile stores
    QC = 4 if NCHUNK % 4 == 0 else 2
    assert NCHUNK % QC == 0
    name += f"_store{QC * KC * 16}"
    # the next A load after the compute, except in the short split-16 body (same chunks and queue)
    A_AFTER_COMPUTE = K_SPLIT != 16
    name += "_weight_lines" + ("_a_after_compute" if A_AFTER_COMPUTE else "_a_ahead")
    QB = QC * KC  # scale bytes / 16 B code pieces per row and group
    Q4ST_ROW_B = QB * 16 + 16
    Q4ST_WAVE_B = 16 * Q4ST_ROW_B

    @fx.struct
    class Shared:
        a_lds: fx.Array[fx.Int8, LDS_SLOTS * SLOT_B, 16]
        q4_lds: fx.Array[fx.Int8, N_WAVES * Q4ST_WAVE_B, 16]

    @flyc.kernel(name=name, known_block_size=[N_THREADS, 1, 1])
    def kernel_router_quant(
        Y: fx.Tensor,
        W: fx.Tensor,
        Q4: fx.Tensor,
        S4: fx.Tensor,
        Q8: fx.Tensor,
        S8: fx.Tensor,
        LOGITS: fx.Tensor,
        n_rows: fx.Int32,
    ):
        tx = fx.thread_idx.x
        lane = tx % 64
        wave = tx // 64
        g = lane // 16  # K group of the A / B fragment, row group of C
        r16 = lane % 16
        row0 = (fx.block_idx.x // K_SPLIT) * BLOCK_M
        khalf = fx.block_idx.x % K_SPLIT
        k0_dw = khalf * (KH // 2)  # this CTA's K start in dwords
        lds = fx.SharedAllocator().allocate(Shared).peek()
        lds_base = fx.Int32(fx.ptrtoint(lds.a_lds.ptr))
        q4st_base = fx.Int32(fx.ptrtoint(lds.q4_lds.ptr)) + wave * Q4ST_WAVE_B
        y_rsrc = bo.create_buffer_resource(
            Y, max_size=False, num_records_bytes=n_rows * (H * 2)
        )
        w_rsrc = bo.create_buffer_resource(W, max_size=True)
        q4_rsrc = bo.create_buffer_resource(
            Q4, max_size=False, num_records_bytes=n_rows * (H // 2)
        )
        s4_rsrc = bo.create_buffer_resource(
            S4, max_size=False, num_records_bytes=n_rows * SROW_B
        )
        if const_expr(shared):
            q8_rsrc = bo.create_buffer_resource(
                Q8, max_size=False, num_records_bytes=n_rows * H
            )
            scale_rows = n_rows
            if const_expr(not row_scales):
                scale_rows = (n_rows + 31) // 32 * 32
            s8_rsrc = bo.create_buffer_resource(
                S8, max_size=False, num_records_bytes=scale_rows * SROW_B
            )
        l_rsrc = bo.create_buffer_resource(
            LOGITS, max_size=False, num_records_bytes=n_rows * (K_SPLIT * E * 4)
        )
        # the A pieces this lane stages: piece p = tx + j * N_THREADS -> row p // SEGS, segment p % SEGS
        piece_rows = [(tx + j * N_THREADS) // SEGS for j in range(PIECES_PER_LANE)]
        piece_segs = [(tx + j * N_THREADS) % SEGS for j in range(PIECES_PER_LANE)]
        piece_gdw = [
            (row0 + piece_rows[j]) * ROW_DW + k0_dw + piece_segs[j] * 4
            for j in range(PIECES_PER_LANE)
        ]
        piece_lds = [
            lds_base + piece_rows[j] * LDS_ROW_B + piece_segs[j] * 16
            for j in range(PIECES_PER_LANE)
        ]
        # this lane's A fragment addresses in a slot (row rt * 16 + r16, K group g)
        frag_lds = [
            [
                lds_base + (rt * 16 + r16) * LDS_ROW_B + kt * 64 + g * 16
                for kt in range(KC)
            ]
            for rt in range(N_RT)
        ]
        # fp32 B [K/32, wave, half, g, r16, 4]: a wave load reads 64 adjacent 16-byte pieces, whole 128-byte lines
        b_row_dw = k0_dw * 2 * E + wave * (2 * 64 * 4) + lane * 4
        # the quant row this wave owns: row tile ``wave`` (row wave * 16 + r16)
        qrow = row0 + wave * 16 + r16
        qfrag_lds = [
            lds_base + (wave * 16 + r16) * LDS_ROW_B + kt * 64 + g * 16
            for kt in range(KC)
        ]

        def load_a(c):
            """This lane's staged pieces of chunk ``c`` (global -> registers); none past the CTA's last chunk."""
            k_dw = c * (KC * 16)
            return [
                bo.buffer_load(
                    y_rsrc,
                    piece_gdw[j] + k_dw,
                    vec_width=4,
                    dtype=fx.Int32,
                    mask=(c < NCHUNK).ir_value(),
                    cache_modifier=_LD_NT,
                )
                for j in range(PIECES_PER_LANE)
            ]

        def store_a(pieces, slot):
            for j in range_constexpr(PIECES_PER_LANE):
                _lds_store_vec(pieces[j], piece_lds[j] + slot * SLOT_B, 4)

        def load_b(c):
            """fp32 B fragments [half][kt] of chunk ``c``, this wave's n-tile (two 4 x f32 halves of the lane's 8 K)."""
            k_dw = c * (KC * 16) * 2 * E
            return [
                [
                    bo.buffer_load(
                        w_rsrc,
                        b_row_dw + k_dw + kt * 32 * E + hf * 256,
                        vec_width=4,
                        dtype=fx.Float32,
                    )
                    for kt in range(KC)
                ]
                for hf in range(2)
            ]

        def split_b(b, kt):
            """The k-tile's fp32 B as bf16 hi = RN(w), mid = RN(w - hi), lo = RN(w - hi - mid): the router's split."""
            w = Vec.from_elements(
                [fx.Float32(Vec(b[0][kt])[i]) for i in range(4)]
                + [fx.Float32(Vec(b[1][kt])[i]) for i in range(4)],
                fx.Float32,
            )
            hi = w.to(fx.BFloat16)
            r1 = w - _bf16_to_f32(hi)
            mid = r1.to(fx.BFloat16)
            lo = (r1 - _bf16_to_f32(mid)).to(fx.BFloat16)
            return hi, mid, lo

        def mfma(a4, b8, acc):
            return Vec(
                rocdl.mfma_f32_16x16x32_bf16(
                    T.vec(4, T.f32),
                    [
                        Vec(a4).bitcast(fx.BFloat16).ir_value(),
                        b8.ir_value(),
                        acc.ir_value(),
                        0,
                        0,
                        0,
                    ],
                )
            )

        sb_acc = []

        def quant_tile(c, hq, kt, a4):
            """Quantizes this wave's row tile at k-tile ``kt`` of chunk ``c`` (``a4``: this lane's A fragment of it)."""
            v = Vec(a4)  # 4 x i32 = 8 bf16 of this lane's K
            dw = [fx.Int32(v[d]) for d in range(4)]
            am = _amax_bf16(dw)
            lo32, hi32 = _swap32(am)
            am = _i32_max(lo32, hi32)
            ev16, od16 = _swap16(am)
            am = _i32_max(ev16, od16)
            grp = khalf * (KH // 32) + c * KC + kt
            sb4 = _e8m0_e2m1_even_bf16(am)
            scale4 = _as_f32(sb4 << 23)
            code4 = fx.Int32(0)
            for j in range_constexpr(4):
                code4 = _cvt_pk_fp4_bf16(code4, dw[j], scale4, j)
            _lds_store_vec(
                Vec.from_elements([code4], fx.Int32).ir_value(),
                q4st_base + r16 * Q4ST_ROW_B + (hq * KC + kt) * 16 + g * 4,
                1,
            )
            sb_acc.append(sb4)
            if const_expr(shared):
                # The amax is already common to the four K lanes of this 32-value group.
                e8 = _e8m0_fp8(_as_f32(am << 16))
                scale8 = _as_f32(e8 << 23)
                pk8 = []
                for j in range_constexpr(2):
                    a, b = dw[2 * j], dw[2 * j + 1]
                    z = _fp8(
                        fx.Int32(0),
                        _as_f32(a << 16),
                        _as_f32(a & fx.Int32(-65536)),
                        scale8,
                        False,
                    )
                    z = _fp8(
                        z, _as_f32(b << 16), _as_f32(b & fx.Int32(-65536)), scale8, True
                    )
                    pk8.append(z)
                bo.buffer_store(
                    Vec.from_elements(pk8, fx.Int32),
                    q8_rsrc,
                    (qrow * H + grp * 32 + g * 8) // 4,
                )
                if const_expr(row_scales):
                    scale_off = qrow * SROW_B + grp
                else:
                    r32, c8 = qrow % 32, grp % 8
                    scale_off = (
                        ((qrow // 32) * (H // 256) + grp // 8) * 256
                        + (c8 % 4) * 64
                        + (r32 % 16) * 4
                        + (c8 // 4) * 2
                        + r32 // 16
                    )
                # The separate scale shuffle reads zero outside the valid input rows.
                e8 = (qrow < n_rows).select(e8, fx.Int32(0))
                bo.buffer_store(
                    e8.to(fx.Int8),
                    s8_rsrc,
                    scale_off,
                    mask=(g == 0),
                    offset_is_bytes=True,
                )

        def step(c, slot, hq, b, acc_hi, acc_lo):
            """One chunk: A fragments from LDS slot ``slot``, MFMAs; each wave also quantizes its row tile (16 B more
            LDS reads per k-tile)."""
            for kt in range_constexpr(KC):
                a_kt = [
                    _lds_load_vec(frag_lds[rt][kt] + slot * SLOT_B, 4)
                    for rt in range(N_RT)
                ]
                aq = _lds_load_vec(qfrag_lds[kt] + slot * SLOT_B, 4)
                # the k-tile's 9 LDS reads ahead of its MFMAs: LLVM sinks each to its MFMAs behind an lgkmcnt(0) (12
                # full waits per chunk); pinned 5 waits, 194 VGPRs, -7..-12% at 2048-32768 rows
                fx.rocdl.sched_barrier(0)
                b_hi, b_mid, b_lo = split_b(b, kt)
                for rt in range_constexpr(N_RT):
                    acc_hi[rt] = mfma(a_kt[rt], b_hi, acc_hi[rt])
                    acc_lo[rt] = mfma(a_kt[rt], b_mid, acc_lo[rt])
                    acc_lo[rt] = mfma(a_kt[rt], b_lo, acc_lo[rt])
                quant_tile(c, hq, kt, aq)
            return acc_hi, acc_lo

        def store_q(c):
            """After chunk ``c``, the last of a group of QC: the wave's 16 rows x QB * 16 B of MXFP4 codes (QB lanes per
            row) and QB scale bytes per row in dwords (lanes g == 0)."""
            assert len(sb_acc) == QB
            grp0 = khalf * (KH // 32) + (c - (QC - 1)) * KC
            words = []
            for w4 in range_constexpr(QB // 4):
                v = sb_acc[4 * w4]
                for j in range_constexpr(1, 4):
                    v = v | (sb_acc[4 * w4 + j] << (8 * j))
                words.append(v)
            sb_acc.clear()
            bo.buffer_store(
                Vec.from_elements(words, fx.Int32).ir_value()
                if len(words) > 1
                else words[0],
                s4_rsrc,
                qrow * SROW_B + grp0,
                mask=(g == fx.Int32(0)).ir_value(),
                offset_is_bytes=True,
            )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            k4_b = grp0 * 16
            RPP = 64 // QB  # rows per pass
            rq = lane // QB
            for ps in range_constexpr(16 // RPP):
                v4 = _lds_load_vec(
                    q4st_base + (ps * RPP + rq) * Q4ST_ROW_B + (lane % QB) * 16, 4
                )
                bo.buffer_store(
                    v4,
                    q4_rsrc,
                    (row0 + wave * 16 + ps * RPP + rq) * (H // 2)
                    + k4_b
                    + (lane % QB) * 16,
                    offset_is_bytes=True,
                )

        def flat_b(b):
            return [b[hf][kt] for hf in range(2) for kt in range(KC)]

        def unflat_b(vals):
            return [[vals[hf * KC + kt] for kt in range(KC)] for hf in range(2)]

        # prologue: stage chunk 0; A(1 .. DA) and B(0) in registers
        DA = A_AHEAD
        store_a(load_a(fx.Int32(0)), 0)
        a_q = [load_a(fx.Int32(1 + j)) for j in range_constexpr(DA)]
        b0 = load_b(fx.Int32(0))
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        zero4 = Vec.filled(4, 0.0, fx.Float32)
        n_b = 2 * KC
        n_a = PIECES_PER_LANE
        init_state = (
            [zero4.ir_value() for _ in range(2 * N_RT)]
            + flat_b(b0)
            + [v for aa in a_q for v in aa]
        )

        def chunk(c, h, hq, acc_hi, acc_lo, b, a_q):
            """Chunk c (parity h): write A(c + 1) to slot 1 - h (last read in chunk c - 1, behind the barrier), load
            A(c + 1 + DA) (after the compute with ``A_AFTER_COMPUTE``) and B(c + 1), compute chunk c, store a finished
            group's codes and scales, barrier."""
            store_a(a_q[0], 1 - h)
            a_new = a_q[0] if A_AFTER_COMPUTE else load_a(c + 1 + DA)
            b_next = load_b(c + 1)
            acc_hi, acc_lo = step(c, h, hq, b, acc_hi, acc_lo)
            if const_expr(hq == QC - 1):
                store_q(c)
            a_new = load_a(c + 1 + DA) if A_AFTER_COMPUTE else a_new
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            return acc_hi, acc_lo, b_next, a_q[1:] + [a_new]

        def unpack(state):
            acc_hi = [Vec(state[rt]) for rt in range(N_RT)]
            acc_lo = [Vec(state[N_RT + rt]) for rt in range(N_RT)]
            b = unflat_b(state[2 * N_RT : 2 * N_RT + n_b])
            o = 2 * N_RT + n_b
            a_q = [state[o + j * n_a : o + (j + 1) * n_a] for j in range(DA)]
            return acc_hi, acc_lo, b, a_q

        def pack(acc_hi, acc_lo, b, a_q):
            return (
                [v.ir_value() for v in acc_hi + acc_lo]
                + flat_b(b)
                + [v for aa in a_q for v in aa]
            )

        # loop-carried: the accumulators, this chunk's B and the next DA chunks' A. QC (even) chunks per iteration bring
        # the A queue and B back to their own registers (one chunk per iteration: 20 v_mov_b64 per chunk) and keep the
        # LDS slots and the group's store static; the last QC chunks follow the loop.
        for pi, state in range(  # type: ignore[call-overload]
            0, (NCHUNK - QC) // QC, 1, init=init_state
        ):
            acc_hi, acc_lo, b, a_q = unpack(state)
            for h in range_constexpr(QC):
                acc_hi, acc_lo, b, a_q = chunk(
                    fx.Int32(pi) * QC + h, h % 2, h, acc_hi, acc_lo, b, a_q
                )
            state = yield pack(acc_hi, acc_lo, b, a_q)
        acc_hi, acc_lo, b, a_q = unpack(state)
        for j in range_constexpr(QC - 1):
            acc_hi, acc_lo, b, a_q = chunk(
                fx.Int32(NCHUNK - QC + j), j % 2, j, acc_hi, acc_lo, b, a_q
            )
        state = pack(acc_hi, acc_lo, b, a_q)
        acc_hi = [Vec(state[rt]) for rt in range(N_RT)]
        acc_lo = [Vec(state[N_RT + rt]) for rt in range(N_RT)]
        b = unflat_b(state[2 * N_RT : 2 * N_RT + n_b])
        acc_hi, acc_lo = step(
            fx.Int32(NCHUNK - 1), (NCHUNK - 1) % LDS_SLOTS, QC - 1, b, acc_hi, acc_lo
        )
        store_q(fx.Int32(NCHUNK - 1))
        # logits of this K slice: the lane holds rows g * 4 + i of each row tile, expert wave * 16 + r16
        for rt in range_constexpr(N_RT):
            out = acc_hi[rt] + acc_lo[rt]
            for i in range_constexpr(4):
                row = row0 + rt * 16 + g * 4 + i
                # Mask excess rows: buffer bounds alone include the next K slice.
                bo.buffer_store(
                    fx.Float32(out[i]),
                    l_rsrc,
                    (khalf * n_rows + row) * E + wave * 16 + r16,
                    mask=(row < n_rows).ir_value(),
                    cache_modifier=_ST_NT,
                )

    @flyc.jit
    def launch_router(
        Y: fx.Tensor,
        W: fx.Tensor,
        Q4: fx.Tensor,
        S4: fx.Tensor,
        Q8: fx.Tensor,
        S8: fx.Tensor,
        LOGITS: fx.Tensor,
        n_rows: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        grid = ((n_rows + BLOCK_M - 1) // BLOCK_M) * K_SPLIT
        kernel_router_quant(
            Y,
            W,
            Q4,
            S4,
            Q8,
            S8,
            LOGITS,
            n_rows,
            value_attrs={
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": f"{N_THREADS},{N_THREADS}",
            },
        ).launch(grid=(grid, 1, 1), block=(N_THREADS, 1, 1), stream=stream)

    launch_router.kernel_name = name
    return launch_router


def route_and_quantize(
    x: torch.Tensor, gate_weight: torch.Tensor, *, shared_scales=None
):
    """Return routed codes/scales, optional shared codes/scales and fp32 router partials.

    Sharded inputs need row-major shared scales for concatenation. A full
    input writes them directly in the 32-row, 256-K dense GEMM layout.
    """
    assert shared_scales in (None, "rows", "tiles")
    m, h = x.shape
    assert h == 6144 and x.dtype == torch.bfloat16 and x.is_contiguous()
    ks = router_k_split(m)
    q4 = torch.empty((m, h // 2), dtype=torch.uint8, device=x.device)
    s4 = torch.empty((m, h // 32), dtype=torch.uint8, device=x.device)
    shared = shared_scales is not None
    row_scales = shared_scales == "rows"
    if shared:
        q8 = torch.empty((m, h), dtype=torch.uint8, device=x.device)
        scale_rows = m if row_scales else (m + 31) // 32 * 32
        s8 = torch.empty((scale_rows, h // 32), dtype=torch.uint8, device=x.device)
    else:
        # These arguments are compiled out in the routed-only specialization.
        q8, s8 = q4, s4
    parts = torch.empty((ks, m, 128), dtype=torch.float32, device=x.device)
    run_compiled(
        _compile_router(ks, shared, row_scales),
        x.view(torch.int32).view(-1),
        gate_weight.view(-1),
        q4.view(-1),
        s4.view(-1),
        q8.view(-1),
        s8.view(-1),
        parts.view(-1),
        m,
        torch.cuda.current_stream(),
    )
    return (q4, s4), (q8, s8) if shared else None, parts.permute(1, 0, 2)


# Recover the four winning experts using AITER's split order and DPP tie order.
#
# One wave processes one token at small sizes or two independent half waves
# above 4096 tokens. Both layouts give a lane the same quartet for selection.

# Use one wave per workgroup to distribute partial loads across CUs.
NW = 1
NEG_LOG2E = -1.44269504088896340736
# AITER's wave_reduce on gfx9: quad_perm [1,0,3,2], quad_perm [2,3,0,1],
# row_half_mirror, row_mirror, row_bcast:15, row_bcast:31
DPP_TREE = (0xB1, 0x4E, 0x141, 0x140, 0x142, 0x143)


def _dpp(v, ctrl):
    """v_mov_b32_dpp, all rows / banks: an invalid source lane keeps its value (the lane-63 result never reads one)."""
    return fx.Int32(
        _rocdl_ops.update_dpp(
            T.i32, _raw_value(v), _raw_value(v), ctrl, 0xF, 0xF, False
        )
    )


@launcher
def compile_router_topk(split_k: int, tokens_per_wave: int):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    from sgl_amd_mono.common.ops import written_order

    E, K, S = 128, 4, split_k
    assert tokens_per_wave in (1, 2)
    tpw = tokens_per_wave
    LPT = 64 // tpw
    width = 2 * tpw
    # The last DPP broadcast crosses the half-wave boundary.
    tree = DPP_TREE if tpw == 1 else DPP_TREE[:-1]
    name = f"router_splitk_top4_e128_s{S}_t{tpw}"

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        arg_part: fx.Int64,  # split-K partials, fp32, [M, S, E] by strides
        arg_bias: fx.Int64,  # correction bias [E] fp32
        arg_w: fx.Int64,  # top-k weights fp32, row stride i32_stk
        arg_ids: fx.Int64,  # top-k ids int32, row stride i32_stk
        i64_part_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sm: fx.Int32,  # partial strides (elements): token, split
        i32_sk: fx.Int32,
        i32_stk: fx.Int32,
        i32_scale: fx.Int32,  # routed_scaling_factor (fp32 bits)
    ):
        tx, pid = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        t0 = pid * tpw
        if t0 < i32_m:
            pr = bo.create_buffer_resource_from_addr(
                arg_part, num_records_bytes=i64_part_bytes
            )
            br = bo.create_buffer_resource_from_addr(arg_bias, num_records_bytes=E * 4)
            out_bytes = fx.Int64(i32_m) * fx.Int64(i32_stk) * 4
            wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=out_bytes)
            ir = bo.create_buffer_resource_from_addr(
                arg_ids, num_records_bytes=out_bytes
            )
            if const_expr(tpw == 1):
                # Lane j and j + 32 read two values each for the same token.
                t, lh = t0, lane
                base = t * i32_sm + lane % 32 * 4 + lane // 32 * 2
                has = lane < 32
                valid = None
            else:
                t, lh = t0 + lane // 32, lane % 32
                base = t * i32_sm + lh * 4
                has = t < i32_m
                valid = has
            # Mask both reads and writes for the odd token at the end.
            # Issue all independent split loads before consuming the first.
            with written_order():
                parts = [
                    Vec(
                        bo.buffer_load(
                            pr,
                            base + k * i32_sk,
                            vec_width=width,
                            dtype=fx.Float32,
                            mask=valid,
                        )
                    )
                    for k in range_constexpr(S)
                ]
                bias = Vec(
                    bo.buffer_load(
                        br, lh * 4, vec_width=4, dtype=fx.Float32, mask=lh < 32
                    )
                )
                sig = []
                for i in range_constexpr(width):
                    x = fx.Float32(0.0)
                    for k in range_constexpr(S):
                        x = x + fx.Float32(parts[k][i])
                    y = (x.to(fx.Float64) * fx.Float64(NEG_LOG2E)).to(fx.Float32)
                    sig.append(
                        fx.Float32(fx.rocdl.rcp(T.f32, fx.Float32(1.0) + y.exp2()))
                    )
            if const_expr(tpw == 1):
                for i in range_constexpr(2):
                    sig.append(
                        fx.Int32(
                            fx.rocdl.ds_bpermute(
                                T.i32, (lane ^ 32) * 4, sig[i].bitcast(fx.Int32)
                            )
                        ).bitcast(fx.Float32)
                    )
            neg_inf = fx.Float32(float("-inf"))
            choice = [
                has.select(sig[i] + fx.Float32(bias[i]), neg_inf)
                for i in range_constexpr(4)
            ]
            total = fx.Float32(0.0)
            out_id = fx.Int32(0)
            out_val = fx.Float32(0.0)
            for k in range_constexpr(K):
                mv = neg_inf
                mi = fx.Int32(k)
                for i in range_constexpr(4):
                    take = choice[i] > mv
                    mv = take.select(choice[i], mv)
                    mi = take.select(lh * 4 + i, mi)
                for ctrl in tree:
                    rv = _dpp(mv.bitcast(fx.Int32), ctrl).bitcast(fx.Float32)
                    ri = _dpp(mi, ctrl)
                    take = rv > mv
                    mv = take.select(rv, mv)
                    mi = take.select(ri, mi)
                picks = []
                for h in range_constexpr(tpw):
                    hidx = fx.Int32(
                        fx.rocdl.readlane(T.i32, mi, fx.Int32(LPT * h + LPT - 1))
                    )
                    howner = hidx // 4 + LPT * h
                    hcomp = hidx % 4
                    # The winning component is uniform for each half. Select
                    # first, then read just one register from its owner.
                    local = sig[0]
                    for i in range_constexpr(1, 4):
                        local = (hcomp == i).select(sig[i], local)
                    hw = fx.Int32(
                        fx.rocdl.readlane(T.i32, local.bitcast(fx.Int32), howner)
                    ).bitcast(fx.Float32)
                    picks.append((hidx, howner, hw))
                idx, owner, w = picks[0]
                if const_expr(tpw == 2):
                    upper = lane >= LPT
                    idx = upper.select(picks[1][0], idx)
                    owner = upper.select(picks[1][1], owner)
                    w = upper.select(picks[1][2], w)
                comp = idx % 4
                for i in range_constexpr(4):
                    choice[i] = ((lane == owner) & (comp == i)).select(
                        neg_inf, choice[i]
                    )
                total = total + w
                out_id = (lh == k).select(idx, out_id)
                out_val = (lh == k).select(w, out_val)
            scale = i32_scale.bitcast(fx.Float32)
            factor = scale / total
            off = t * i32_stk + lh
            keep = lh < K
            if const_expr(tpw == 2):
                keep = keep & (t < i32_m)
            bo.buffer_store(out_val * factor, wr, off, mask=keep)
            bo.buffer_store(out_id, ir, off, mask=keep)

    @flyc.jit
    def launch_router_topk_mxfp4_moe(
        arg_part: fx.Int64,
        arg_bias: fx.Int64,
        arg_w: fx.Int64,
        arg_ids: fx.Int64,
        i64_part_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sm: fx.Int32,
        i32_sk: fx.Int32,
        i32_stk: fx.Int32,
        i32_scale: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_part,
            arg_bias,
            arg_w,
            arg_ids,
            i64_part_bytes,
            i32_m,
            i32_sm,
            i32_sk,
            i32_stk,
            i32_scale,
        ).launch(
            grid=(fx.Int64((i32_m + (NW * tpw - 1)) // (NW * tpw)), 1, 1),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    launch_router_topk_mxfp4_moe.kernel_name = name
    launch_router_topk_mxfp4_moe.compile_hints = PRELOAD_HINTS
    return launch_router_topk_mxfp4_moe


_router_topk_kernel = functools.cache(compile_router_topk)


def splitk_biased_topk(
    partials: torch.Tensor,  # [M, split_k, E] fp32 (any strides, last dim dense)
    correction_bias: torch.Tensor,  # [E] fp32
    topk_weights: torch.Tensor,  # [M, topk] fp32 (row stride free)
    topk_ids: torch.Tensor,  # [M, topk] int32, same row stride
    routed_scaling_factor: float,
) -> None:
    """Sums the router's split-K partials and runs AITER's biased top-k (one group, renormalized) on the logits: AITER's
    ids and weights bit for bit."""
    m, split_k, num_experts = partials.shape
    if m == 0:
        return
    assert partials.dtype == torch.float32 and partials.stride(2) == 1
    assert correction_bias.dtype == torch.float32 and correction_bias.is_contiguous()
    assert topk_weights.stride(1) == 1 and topk_ids.stride(1) == 1
    assert topk_weights.stride(0) == topk_ids.stride(0)
    assert topk_weights.shape == topk_ids.shape == (m, 4)
    end = (
        (m - 1) * partials.stride(0) + (split_k - 1) * partials.stride(1) + num_experts
    )
    assert num_experts == 128 and correction_bias.numel() == 128
    tpw = 1 if m <= 4096 else 2
    run_compiled(
        _router_topk_kernel(split_k, tpw),
        partials.data_ptr(),
        correction_bias.data_ptr(),
        topk_weights.data_ptr(),
        topk_ids.data_ptr(),
        end * 4,
        m,
        partials.stride(0),
        partials.stride(1),
        topk_ids.stride(0),
        struct.unpack("<i", struct.pack("<f", routed_scaling_factor))[0],
        torch.cuda.current_stream(),
    )


# Stable top-4 routing with optional MXFP4 and MXFP8 quantization workgroups.

assert BLOCKS % 64 == 0 and NW == 1


# DPP steps whose source lane is valid in every lane (quad_perm, row_half_mirror, row_mirror)
FULL_DPP = (0xB1, 0x4E, 0x141, 0x140)


def _dpp_full(v, ctrl):
    """``_dpp`` for a step with a valid source in every lane: with bound_ctrl the old value is
    not read, so LLVM needs no copy of ``v`` before the v_mov_b32_dpp (same result)."""
    return fx.Int32(
        _rocdl_ops.update_dpp(T.i32, _raw_value(v), _raw_value(v), ctrl, 0xF, 0xF, True)
    )


@functools.cache
@launcher
def get_sorted(
    num_experts: int,
    topk: int,
    split_k: int,
    token_major: bool = False,
    *,
    quantize: bool = False,
):
    """Each lane sorts its four choices once; the winning lane pops its head after each pick.

    Strict adjacent swaps keep the lower component first on ties. The tree's sixth DPP step only copies lane 31's
    result to lane 63, so the tree stops at five steps and reads lane 31.

    Args:
        token_major: contiguous [m, S, 128] partials, read at constant split offsets.
        quantize: append three workgroups per token when the router GEMM did not quantize.
    """
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert num_experts == 128 and topk == 4
    E, K, S = num_experts, topk, split_k
    assert not token_major or S in (16, 48)
    mode = "mxfp4_mxfp8_quant_sorted_tasks" if quantize else "sorted"
    name = f"router_splitk_biased_top{K}_{mode}_h{H}_e{E}_s{S}"
    if token_major:
        name += "_token_partials"

    @flyc.jit
    def select(
        arg_part: fx.Int64,  # split-K partials, fp32, [M, S, E] by strides
        arg_bias: fx.Int64,  # correction bias [E] fp32
        arg_w: fx.Int64,  # top-k weights fp32, row stride i32_stk
        arg_ids: fx.Int64,  # top-k ids int32, row stride i32_stk
        i64_part_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sm: fx.Int32,  # partial strides (elements): token, split
        i32_sk: fx.Int32,
        i32_stk: fx.Int32,
        i32_scale: fx.Int32,  # routed_scaling_factor (fp32 bits)
    ):
        tx, pid = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        t = pid * NW + wave
        if t < i32_m:
            pr = bo.create_buffer_resource_from_addr(
                arg_part, num_records_bytes=i64_part_bytes
            )
            br = bo.create_buffer_resource_from_addr(arg_bias, num_records_bytes=E * 4)
            out_bytes = fx.Int64(i32_m) * fx.Int64(i32_stk) * 4
            wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=out_bytes)
            ir = bo.create_buffer_resource_from_addr(
                arg_ids, num_records_bytes=out_bytes
            )
            has = lane < E // 4
            el = lane % 32 * 4 + lane // 32 * 2
            base = t * (S * E if const_expr(token_major) else i32_sm) + el
            parts = [
                Vec(
                    bo.buffer_load(
                        pr,
                        base + k * (E if const_expr(token_major) else i32_sk),
                        vec_width=2,
                        dtype=fx.Float32,
                    )
                )
                for k in range_constexpr(S)
            ]
            bias = Vec(
                bo.buffer_load(br, lane * 4, vec_width=4, dtype=fx.Float32, mask=has)
            )
            neg_inf = fx.Float32(float("-inf"))
            ss = []
            for i in range_constexpr(2):
                x = fx.Float32(0.0)
                for k in range_constexpr(S):
                    x = x + fx.Float32(parts[k][i])
                y = (x.to(fx.Float64) * fx.Float64(NEG_LOG2E)).to(fx.Float32)
                ss.append(fx.Float32(fx.rocdl.rcp(T.f32, fx.Float32(1.0) + y.exp2())))
            # components 2 / 3 back to the quartet's lower lane, for the same argmax tree and ties
            sig = [
                ss[0],
                ss[1],
                fx.Int32(
                    fx.rocdl.ds_bpermute(
                        T.i32, (lane ^ 32) * 4, ss[0].bitcast(fx.Int32)
                    )
                ).bitcast(fx.Float32),
                fx.Int32(
                    fx.rocdl.ds_bpermute(
                        T.i32, (lane ^ 32) * 4, ss[1].bitcast(fx.Int32)
                    )
                ).bitcast(fx.Float32),
            ]
            choice = [
                has.select(sig[i] + fx.Float32(bias[i]), neg_inf)
                for i in range_constexpr(4)
            ]
            # Strict argmax ignores NaNs and -inf; keep that behavior in the queue.
            choice = [(v > neg_inf).select(v, neg_inf) for v in choice]
            local_ids = [lane * 4 + i for i in range_constexpr(4)]
            # stable insertion network: ties keep the component order
            for a, b in ((0, 1), (1, 2), (0, 1), (2, 3), (1, 2), (0, 1)):
                take = choice[b] > choice[a]
                va, vb = choice[a], choice[b]
                ia, ib = local_ids[a], local_ids[b]
                choice[a], choice[b] = take.select(vb, va), take.select(va, vb)
                local_ids[a], local_ids[b] = take.select(ib, ia), take.select(ia, ib)
            total = fx.Float32(0.0)
            out_id = fx.Int32(0)
            out_val = fx.Float32(0.0)
            for k in range_constexpr(K):
                mv = choice[0]
                mi = (mv > neg_inf).select(local_ids[0], fx.Int32(k))
                for ctrl in DPP_TREE[:-1]:
                    dpp = _dpp_full if ctrl in FULL_DPP else _dpp
                    rv = dpp(mv.bitcast(fx.Int32), ctrl).bitcast(fx.Float32)
                    ri = dpp(mi, ctrl)
                    take = rv > mv
                    mv = _maxf_nn(rv, mv)
                    mi = take.select(ri, mi)
                idx = fx.Int32(fx.rocdl.readlane(T.i32, mi, fx.Int32(31)))
                owner, comp = idx >> 2, idx & 3
                # expert idx: element comp % 2 of lane owner + 32 (comp // 2), also the strict argmax's fallback index
                source_lane = owner + ((comp & 2) << 4)
                local_w = ((comp & 1) == 1).select(ss[1], ss[0])
                w = fx.Int32(
                    fx.rocdl.readlane(T.i32, local_w.bitcast(fx.Int32), source_lane)
                ).bitcast(fx.Float32)
                # Only the lane that supplied the global pick advances its queue.
                pick = lane == owner
                for i in range_constexpr(3):
                    choice[i] = pick.select(choice[i + 1], choice[i])
                    local_ids[i] = pick.select(local_ids[i + 1], local_ids[i])
                choice[3] = pick.select(neg_inf, choice[3])
                total = total + w
                out_id = (lane == k).select(idx, out_id)
                out_val = (lane == k).select(w, out_val)
            scale = i32_scale.bitcast(fx.Float32)
            factor = scale / total
            off = t * i32_stk + lane
            bo.buffer_store(out_val * factor, wr, off, mask=lane < K)
            bo.buffer_store(out_id, ir, off, mask=lane < K)

    if quantize:

        @flyc.kernel(name=name, known_block_size=[64, 1, 1])
        def top4_quant(
            arg_part: fx.Int64,  # split-K partials, fp32, [M, S, E] by strides
            arg_bias: fx.Int64,  # correction bias [E] fp32
            arg_w: fx.Int64,  # top-k weights fp32, row stride i32_stk
            arg_ids: fx.Int64,  # top-k ids int32, row stride i32_stk
            i64_part_bytes: fx.Int64,
            i32_m: fx.Int32,
            i32_sm: fx.Int32,  # partial strides (elements): token, split
            i32_sk: fx.Int32,
            i32_stk: fx.Int32,
            i32_scale: fx.Int32,  # routed_scaling_factor (fp32 bits)
            arg_x: fx.Int64,  # bf16 [M, H] row-major (the router GEMM's input)
            arg_q: fx.Int64,  # e2m1 codes [M, H / 2]
            arg_s: fx.Int64,  # routed e8m0 [M,H/32]
            arg_q8: fx.Int64,
            arg_s8: fx.Int64,
        ):
            select(
                arg_part,
                arg_bias,
                arg_w,
                arg_ids,
                i64_part_bytes,
                i32_m,
                i32_sm,
                i32_sk,
                i32_stk,
                i32_scale,
            )
            if fx.block_idx.x >= i32_m:
                block = (fx.block_idx.x - i32_m) * 64 + fx.thread_idx.x
                dual_quant_group(i32_m, arg_x, arg_q, arg_s, arg_q8, arg_s8, block)

        @flyc.jit
        def launch(
            arg_part: fx.Int64,  # split-K partials, fp32, [M, S, E] by strides
            arg_bias: fx.Int64,  # correction bias [E] fp32
            arg_w: fx.Int64,  # top-k weights fp32, row stride i32_stk
            arg_ids: fx.Int64,  # top-k ids int32, row stride i32_stk
            i64_part_bytes: fx.Int64,
            i32_m: fx.Int32,
            i32_sm: fx.Int32,  # partial strides (elements): token, split
            i32_sk: fx.Int32,
            i32_stk: fx.Int32,
            i32_scale: fx.Int32,  # routed_scaling_factor (fp32 bits)
            arg_x: fx.Int64,  # bf16 [M, H] row-major (the router GEMM's input)
            arg_q: fx.Int64,  # e2m1 codes [M, H / 2]
            arg_s: fx.Int64,  # routed e8m0 [M,H/32]
            arg_q8: fx.Int64,
            arg_s8: fx.Int64,
            stream: fx.Stream,
        ):
            _ = keyed
            top4_quant(
                arg_part,
                arg_bias,
                arg_w,
                arg_ids,
                i64_part_bytes,
                i32_m,
                i32_sm,
                i32_sk,
                i32_stk,
                i32_scale,
                arg_x,
                arg_q,
                arg_s,
                arg_q8,
                arg_s8,
            ).launch(
                grid=(fx.Int64(i32_m * (1 + BLOCKS // 64)), 1, 1),
                block=(64, 1, 1),
                stream=stream,
            )
    else:

        @flyc.kernel(name=name, known_block_size=[64, 1, 1])
        def top4_only(
            arg_part: fx.Int64,  # split-K partials, fp32, [M, S, E] by strides
            arg_bias: fx.Int64,  # correction bias [E] fp32
            arg_w: fx.Int64,  # top-k weights fp32, row stride i32_stk
            arg_ids: fx.Int64,  # top-k ids int32, row stride i32_stk
            i64_part_bytes: fx.Int64,
            i32_m: fx.Int32,
            i32_sm: fx.Int32,  # partial strides (elements): token, split
            i32_sk: fx.Int32,
            i32_stk: fx.Int32,
            i32_scale: fx.Int32,  # routed_scaling_factor (fp32 bits)
        ):
            select(
                arg_part,
                arg_bias,
                arg_w,
                arg_ids,
                i64_part_bytes,
                i32_m,
                i32_sm,
                i32_sk,
                i32_stk,
                i32_scale,
            )

        @flyc.jit
        def launch(
            arg_part: fx.Int64,  # split-K partials, fp32, [M, S, E] by strides
            arg_bias: fx.Int64,  # correction bias [E] fp32
            arg_w: fx.Int64,  # top-k weights fp32, row stride i32_stk
            arg_ids: fx.Int64,  # top-k ids int32, row stride i32_stk
            i64_part_bytes: fx.Int64,
            i32_m: fx.Int32,
            i32_sm: fx.Int32,  # partial strides (elements): token, split
            i32_sk: fx.Int32,
            i32_stk: fx.Int32,
            i32_scale: fx.Int32,  # routed_scaling_factor (fp32 bits)
            stream: fx.Stream,
        ):
            _ = keyed
            top4_only(
                arg_part,
                arg_bias,
                arg_w,
                arg_ids,
                i64_part_bytes,
                i32_m,
                i32_sm,
                i32_sk,
                i32_stk,
                i32_scale,
            ).launch(grid=(fx.Int64(i32_m), 1, 1), block=(64, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


# Route one token per wave and quantize its input to MXFP4 and MXFP8.
#
# Each lane reads three 32-value blocks. Both formats share the same group
# maximum. Loads overlap top-k selection. Up to 256 rows use sorted tasks.

BPL = BLOCKS // 64  # blocks per lane
assert BLOCKS % 64 == 0


@launcher
def compile_router_topk_mxfp4_mxfp8_quant(
    num_experts: int, topk: int, split_k: int, s8_tiles: bool = False
):
    """``s8_tiles``: the FP8 scales in ``shared_expert._shuffle_scales``'s 32-row / 256-K tiled layout; the padding
    rows' waves write their zeros."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert num_experts % 4 == 0 and num_experts <= 256 and 1 <= topk <= 64
    E, K, S = num_experts, topk, split_k
    name = f"router_splitk_biased_top{K}_mxfp4_mxfp8_quant_h{H}_e{E}_s{S}" + (
        "_s8tiles" if s8_tiles else ""
    )

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        arg_part: fx.Int64,  # split-K partials, fp32, [M, S, E] by strides
        arg_bias: fx.Int64,  # correction bias [E] fp32
        arg_w: fx.Int64,  # top-k weights fp32, row stride i32_stk
        arg_ids: fx.Int64,  # top-k ids int32, row stride i32_stk
        i64_part_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sm: fx.Int32,  # partial strides (elements): token, split
        i32_sk: fx.Int32,
        i32_stk: fx.Int32,
        i32_scale: fx.Int32,  # routed_scaling_factor (fp32 bits)
        arg_x: fx.Int64,  # bf16 [M, H] row-major (the router GEMM's input)
        arg_q: fx.Int64,  # e2m1 codes [M, H / 2]
        arg_s: fx.Int64,  # routed e8m0 [M,H/32]
        arg_q8: fx.Int64,
        arg_s8: fx.Int64,
    ):
        tx, pid = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        t = pid * NW + wave
        if const_expr(s8_tiles):
            m32 = (i32_m + 31) // 32 * 32
            if t >= i32_m:
                if t < m32:
                    zr = bo.create_buffer_resource_from_addr(
                        arg_s8, num_records_bytes=fx.Int64(m32) * (H // 32)
                    )
                    for b in range_constexpr(BPL):
                        bo.buffer_store(
                            fx.Int32(0).to(fx.Int8),
                            zr,
                            _scale_off(t, lane + 64 * b, H // 256),
                            offset_is_bytes=True,
                        )
        if t < i32_m:
            pr = bo.create_buffer_resource_from_addr(
                arg_part, num_records_bytes=i64_part_bytes
            )
            br = bo.create_buffer_resource_from_addr(arg_bias, num_records_bytes=E * 4)
            out_bytes = fx.Int64(i32_m) * fx.Int64(i32_stk) * 4
            wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=out_bytes)
            ir = bo.create_buffer_resource_from_addr(
                arg_ids, num_records_bytes=out_bytes
            )
            has = lane < E // 4
            base = t * i32_sm + lane * 4
            parts = [
                Vec(
                    bo.buffer_load(
                        pr, base + k * i32_sk, vec_width=4, dtype=fx.Float32, mask=has
                    )
                )
                for k in range_constexpr(S)
            ]
            # token t's row, loaded behind the partials: lane l takes 32-value blocks l + 64 b (4 x 16 B each)
            row_bytes = fx.Int64(i32_m) * (H * 2)
            xr = bo.create_buffer_resource_from_addr(arg_x, num_records_bytes=row_bytes)
            xv = [
                [
                    Vec(
                        bo.buffer_load(
                            xr,
                            (t * BLOCKS + lane + 64 * b) * 16 + j * 4,
                            vec_width=4,
                            dtype=fx.Int32,
                        )
                    )
                    for j in range_constexpr(4)
                ]
                for b in range_constexpr(BPL)
            ]
            bias = Vec(
                bo.buffer_load(br, lane * 4, vec_width=4, dtype=fx.Float32, mask=has)
            )
            neg_inf = fx.Float32(float("-inf"))
            sig, choice = [], []
            for i in range_constexpr(4):
                x = fx.Float32(0.0)
                for k in range_constexpr(S):
                    x = x + fx.Float32(parts[k][i])
                y = (x.to(fx.Float64) * fx.Float64(NEG_LOG2E)).to(fx.Float32)
                s = fx.Float32(fx.rocdl.rcp(T.f32, fx.Float32(1.0) + y.exp2()))
                sig.append(s)
                choice.append(has.select(s + fx.Float32(bias[i]), neg_inf))
            total = fx.Float32(0.0)
            out_id = fx.Int32(0)
            out_val = fx.Float32(0.0)
            for k in range_constexpr(K):
                mv = neg_inf
                mi = fx.Int32(k)
                for i in range_constexpr(4):
                    take = choice[i] > mv
                    mv = take.select(choice[i], mv)
                    mi = take.select(lane * 4 + i, mi)
                for ctrl in DPP_TREE:
                    rv = _dpp(mv.bitcast(fx.Int32), ctrl).bitcast(fx.Float32)
                    ri = _dpp(mi, ctrl)
                    take = rv > mv
                    mv = take.select(rv, mv)
                    mi = take.select(ri, mi)
                idx = fx.Int32(fx.rocdl.readlane(T.i32, mi, fx.Int32(63)))
                owner = idx // 4
                comp = idx % 4
                # the selected expert's unbiased sigmoid, from its owner lane
                sv = [
                    fx.Int32(
                        fx.rocdl.readlane(T.i32, sig[i].bitcast(fx.Int32), owner)
                    ).bitcast(fx.Float32)
                    for i in range_constexpr(4)
                ]
                w = sv[0]
                for i in range_constexpr(1, 4):
                    w = (comp == i).select(sv[i], w)
                for i in range_constexpr(4):
                    choice[i] = ((lane == owner) & (comp == i)).select(
                        neg_inf, choice[i]
                    )
                total = total + w
                out_id = (lane == k).select(idx, out_id)
                out_val = (lane == k).select(w, out_val)
            scale = i32_scale.bitcast(fx.Float32)
            factor = scale / total
            off = t * i32_stk + lane
            bo.buffer_store(out_val * factor, wr, off, mask=lane < K)
            bo.buffer_store(out_id, ir, off, mask=lane < K)
            # Use the same rounding as the standalone MXFP4 and MXFP8 quantizers.
            qr = bo.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=fx.Int64(i32_m) * (H // 2)
            )
            sr = bo.create_buffer_resource_from_addr(
                arg_s, num_records_bytes=fx.Int64(i32_m) * (H // 32)
            )
            q8r = bo.create_buffer_resource_from_addr(
                arg_q8, num_records_bytes=fx.Int64(i32_m) * H
            )
            s8_rows = i32_m
            if const_expr(s8_tiles):
                s8_rows = (i32_m + 31) // 32 * 32
            s8r = bo.create_buffer_resource_from_addr(
                arg_s8, num_records_bytes=fx.Int64(s8_rows) * (H // 32)
            )
            for b in range_constexpr(BPL):
                blk = t * BLOCKS + lane + 64 * b
                scale_index = (
                    _scale_off(t, lane + 64 * b, H // 256)
                    if const_expr(s8_tiles)
                    else blk
                )
                store_dual_quant(xv[b], qr, sr, q8r, s8r, blk, scale_index)

    @flyc.jit
    def launch_router_topk_mxfp4_mxfp8_quant(
        arg_part: fx.Int64,
        arg_bias: fx.Int64,
        arg_w: fx.Int64,
        arg_ids: fx.Int64,
        i64_part_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sm: fx.Int32,
        i32_sk: fx.Int32,
        i32_stk: fx.Int32,
        i32_scale: fx.Int32,
        arg_x: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_q8: fx.Int64,
        arg_s8: fx.Int64,
        stream: fx.Stream,
    ):
        _ = keyed
        rows = i32_m
        if const_expr(s8_tiles):
            rows = (i32_m + 31) // 32 * 32
        kernel(
            arg_part,
            arg_bias,
            arg_w,
            arg_ids,
            i64_part_bytes,
            i32_m,
            i32_sm,
            i32_sk,
            i32_stk,
            i32_scale,
            arg_x,
            arg_q,
            arg_s,
            arg_q8,
            arg_s8,
        ).launch(
            grid=(fx.Int64((rows + (NW - 1)) // NW), 1, 1),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    launch_router_topk_mxfp4_mxfp8_quant.kernel_name = name
    launch_router_topk_mxfp4_mxfp8_quant.compile_hints = PRELOAD_HINTS
    return launch_router_topk_mxfp4_mxfp8_quant


@functools.cache
def _router_quant_kernel(
    num_experts: int, topk: int, split_k: int, s8_tiles: bool = False
):
    return compile_router_topk_mxfp4_mxfp8_quant(num_experts, topk, split_k, s8_tiles)


def splitk_biased_topk_mxfp4_mxfp8_quant(
    partials: torch.Tensor,  # [M, split_k, E] fp32 (any strides, last dim dense)
    correction_bias: torch.Tensor,  # [E] fp32
    topk_weights: torch.Tensor,  # [M, topk] fp32
    topk_ids: torch.Tensor,  # [M, topk] int32, same row stride
    routed_scaling_factor: float,
    x: torch.Tensor,  # bf16 [M, H] contiguous
    *,
    s8_tiles: bool = False,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Top-k and both input quants from one bf16 read -> ((FP4 codes, e8m0 scales), (FP8 codes, e8m0 scales)).

    ``s8_tiles`` (> 256 rows): the FP8 scales [ceil32(M), H/32] in the shared GEMMs' tiled layout, padding zero.
    """
    m, split_k, num_experts = partials.shape
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape == (m, H)
    assert partials.dtype == torch.float32 and partials.stride(2) == 1
    assert correction_bias.dtype == torch.float32 and correction_bias.is_contiguous()
    assert topk_weights.stride(1) == 1 and topk_ids.stride(1) == 1
    assert topk_weights.stride(0) == topk_ids.stride(0)
    q = torch.empty((m, H // 2), dtype=torch.uint8, device=x.device)
    s = torch.empty((m, H // 32), dtype=torch.uint8, device=x.device)
    q8 = torch.empty((m, H), dtype=torch.uint8, device=x.device)
    s8 = torch.empty(
        (((m + 31) // 32 * 32) if s8_tiles else m, H // 32),
        dtype=torch.uint8,
        device=x.device,
    )
    end = (
        (m - 1) * partials.stride(0) + (split_k - 1) * partials.stride(1) + num_experts
    )
    # Through 256 rows the separate quantization workgroups finish earlier.
    if 0 < m <= 256 and not s8_tiles:
        token_major = (
            split_k == 48
            and partials.stride(0) == split_k * num_experts
            and partials.stride(1) == num_experts
        )
        launch = get_sorted(
            num_experts, topk_ids.shape[1], split_k, token_major, quantize=True
        )
    else:
        launch = _router_quant_kernel(num_experts, topk_ids.shape[1], split_k, s8_tiles)
    run_compiled(
        launch,
        partials.data_ptr(),
        correction_bias.data_ptr(),
        topk_weights.data_ptr(),
        topk_ids.data_ptr(),
        end * 4,
        m,
        partials.stride(0),
        partials.stride(1),
        topk_ids.stride(0),
        struct.unpack("<i", struct.pack("<f", routed_scaling_factor))[0],
        x.data_ptr(),
        q.data_ptr(),
        s.data_ptr(),
        q8.data_ptr(),
        s8.data_ptr(),
        torch.cuda.current_stream(),
    )
    return (q, s), (q8, s8)
