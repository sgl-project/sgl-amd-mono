# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/norm/gemma_add_rmsnorm_h6144/add_rmsnorm/add_rmsnorm_mxfp8.py
"""Residual add, Gemma RMSNorm and MXFP8 quantization for 6144 columns.

Each thread processes 8 adjacent columns and up to 8 more at offset 4096.
Keep the Triton reduction tree for both layouts. Only the code stores differ.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common.device import (
    _codes,
    _e8m0,
    _set_fp16_ovfl,
    bf16x8,
    pk_bf16,
    rsqrt_rn,
    seq_sum_sq,
    swap_xor1,
    wave_sum_lane63,
    xcd_grid,
    xcd_row,
)
from ...common.h6144_layout import H, _code_off, _scale_off
from ...common.launch import PRELOAD_HINTS

SOURCES = kernel_sources(__name__)

NW = 8
NT = 2  # buffer store cache policy: non-temporal


def _block_sum(w):
    """Triton's fold of the 8 wave sums (lane 0 of xor 4, 2, 1)."""
    return ((w[0] + w[4]) + (w[2] + w[6])) + ((w[1] + w[5]) + (w[3] + w[7]))


def compile_add_rmsnorm_mxfp8(tiled: bool):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    name = f"gemma_add_rmsnorm_mxfp8_{'tiled' if tiled else 'row_major'}_h6144"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, NW]

    # the first loads' arguments lead (the first 56 bytes arrive preloaded)
    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
        i32_sr: fx.Int32,
        i32_so: fx.Int32,
        i32_sa: fx.Int32,  # unused, kept in the launch ABI
        arg_x: fx.Int64,  # [m, H] bf16, row stride i32_sx
        arg_r: fx.Int64,  # residual [m, H] bf16, row stride i32_sr
        arg_w: fx.Int64,  # norm weight [H] bf16
        arg_res: fx.Int64,  # residual out [m, H] bf16, row stride i32_so
        arg_aux: fx.Int64,  # unused, kept in the launch ABI
        arg_q: fx.Int64,  # E4M3 codes, tiled or row-major
        arg_s: fx.Int64,  # scales u8, AITER layout
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_eps: fx.Int32,  # fp32 bits
    ):
        _set_fp16_ovfl()
        tx = fx.thread_idx.x
        row, live = xcd_row(fx.block_idx.x, i32_m)
        if live:
            lane = tx % 64
            wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            nb = H * 2
            xr = bo.create_buffer_resource_from_addr(
                arg_x + fx.Int64(row) * fx.Int64(i32_sx * 2), num_records_bytes=nb
            )
            rr = bo.create_buffer_resource_from_addr(
                arg_r + fx.Int64(row) * fx.Int64(i32_sr * 2), num_records_bytes=nb
            )
            wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=nb)
            resr = bo.create_buffer_resource_from_addr(
                arg_res + fx.Int64(row) * fx.Int64(i32_so * 2), num_records_bytes=nb
            )
            qr = bo.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=i64_q_bytes
            )
            sr = bo.create_buffer_resource_from_addr(
                arg_s, num_records_bytes=i64_s_bytes
            )
            has1 = tx < 256  # second chunk (columns 4096 + 8 t) inside the row
            offs = [tx * 4, tx * 4 + 2048]
            masks = [None, has1]

            def ld(rs, c):
                return bf16x8(
                    Vec(
                        bo.buffer_load(
                            rs, offs[c], vec_width=4, dtype=fx.Int32, mask=masks[c]
                        )
                    )
                )

            xv = [ld(xr, c) for c in range_constexpr(2)]
            rv = [ld(rr, c) for c in range_constexpr(2)]
            wv = [ld(wr, c) for c in range_constexpr(2)]
            s = [
                [xv[c][i] + rv[c][i] for i in range_constexpr(8)]
                for c in range_constexpr(2)
            ]
            for c in range_constexpr(2):
                res = [
                    pk_bf16(s[c][2 * i], s[c][2 * i + 1]) for i in range_constexpr(4)
                ]
                bo.buffer_store(
                    Vec.from_elements(res, fx.Int32), resr, offs[c], mask=masks[c]
                )
            acc = wave_sum_lane63(seq_sum_sq(s[0] + s[1]))
            if lane == 63:
                part[wave] = acc
            fx.gpu.barrier()
            rstd = rsqrt_rn(
                _block_sum([part[i] for i in range_constexpr(NW)]),
                i32_eps.bitcast(fx.Float32),
            )
            codes, sbs = [], []
            for c in range_constexpr(2):
                y = [
                    (s[c][i] * rstd) * (wv[c][i] + fx.Float32(1.0))
                    for i in range_constexpr(8)
                ]
                sb, rescale = _e8m0(y)
                codes.append(_codes(y, rescale))
                sbs.append(fx.Int32(sb.to(fx.Int32)))
            if const_expr(tiled):
                # lane pairs: the even lane stores chunk 0's 16 columns, the odd chunk 1's
                odd = (lane & 1) == 1
                recv = swap_xor1(
                    [odd.select(codes[0][i], codes[1][i]) for i in range_constexpr(2)]
                )
                piece = Vec.from_elements(
                    [
                        odd.select(recv[0], codes[0][0]),
                        odd.select(recv[1], codes[0][1]),
                        odd.select(codes[1][0], recv[0]),
                        odd.select(codes[1][1], recv[1]),
                    ],
                    fx.Int32,
                )
                p = tx // 2 + odd.select(fx.Int32(256), fx.Int32(0))  # 16-column piece
                # nt: these 16-byte pieces of 16 rows' lines are read by the next GEMM only
                bo.buffer_store(
                    piece,
                    qr,
                    _code_off(row, p) // 4,
                    mask=((lane & 1) == 0) | has1,
                    cache_modifier=NT,
                )
            else:
                for c in range_constexpr(2):
                    bo.buffer_store(
                        Vec.from_elements(codes[c], fx.Int32),
                        qr,
                        row * (H // 4) + tx * 2 + c * 1024,
                        mask=masks[c],
                    )
            # one lane per 32-column group stores its scale byte
            q4 = lane % 4
            g = tx // 4 + (q4 == 1).select(fx.Int32(128), fx.Int32(0))
            sb = (q4 == 1).select(sbs[1], sbs[0])
            bo.buffer_store(
                sb.to(fx.Int8),
                sr,
                _scale_off(row, g),
                mask=(q4 == 0) | ((q4 == 1) & has1),
                offset_is_bytes=True,
            )

    @flyc.jit
    def launch(
        arg_x: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_res: fx.Int64,
        arg_aux: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
        i32_sr: fx.Int32,
        i32_so: fx.Int32,
        i32_sa: fx.Int32,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_m,
            i32_sx,
            i32_sr,
            i32_so,
            i32_sa,
            arg_x,
            arg_r,
            arg_w,
            arg_res,
            arg_aux,
            arg_q,
            arg_s,
            i64_q_bytes,
            i64_s_bytes,
            i32_eps,
        ).launch(
            grid=(fx.Int64(xcd_grid(i32_m)), 1, 1), block=(64 * NW, 1, 1), stream=stream
        )

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch
