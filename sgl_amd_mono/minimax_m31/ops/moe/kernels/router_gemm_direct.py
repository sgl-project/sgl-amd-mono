# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/moe/mxfp4_h6144_i768_e128_top4/router_gemm_direct.py
"""One-wave M3.1 router for up to 16 rows and a packed gate.

Load one contiguous KiB per wave and split FP32 weights into three
BF16 terms in registers. Each lane accumulates four expert scores.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common.launch import PRELOAD_HINTS
from ...common.warm_up import launcher
from .router_gemm import _split3

SOURCES = kernel_sources(__name__)

H, E = 6144, 128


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
