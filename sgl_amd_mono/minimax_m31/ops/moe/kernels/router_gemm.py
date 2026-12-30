# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/moe/mxfp4_h6144_i768_e128_top4/router_gemm.py
"""Split-K router for M3.1. Each workgroup scores one block of experts.

The gate can be row-major or packed in 16-expert by 32-column lines.
Its three BF16 terms always use two FP32 accumulators, one for the high
term and one for the two remainders in block order.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common.device import pk_bf16
from ...common.launch import PRELOAD_HINTS, run_compiled
from ...common.warm_up import launcher
from .shared_quant import dual_quant_group

SOURCES = kernel_sources(__name__)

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
        router_weight_lines: the gate in ``layout.router_line_layout``, used by the 1-32 row tiers when given.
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
        from .router_gemm_direct import direct_router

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
