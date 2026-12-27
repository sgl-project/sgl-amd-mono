# SPDX-License-Identifier: Apache-2.0
"""The four-slot MoE combine plus shared add, staged as INT8 with one BF16 scale per 32 columns for the SDMA
reduce-scatter.

A row is 6528 bytes, a multiple of 128: 1536 dwords of signed codes for columns 0..6143, then 96 dwords holding 192
BF16 scales, the even group in the low half. ``reduce_residual_int8_b32`` decodes it."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import buffer_ops
from ...common.device import bf16x8, max_dpp, maxnum, minnum, pk_bf16

SOURCES = kernel_sources(__name__)

H = 6144
Q_DW = H // 4  # 1536 dwords = 6144 B codes
INT8_ROWB = H + (H // 32) * 2  # 6528 B
NT = 256  # 4 waves of 64; 256 * 8 = 2048 elems/piece -> 3 pieces/row
MAGIC_RNE = 12582912.0
TINY_F32 = 1.17549435e-38


def compile_slots4_stage_rows_int8(wgs: int | None = None, load_cm: int | None = None):
    keyed = key_tuple(locals(), SOURCES)
    if wgs is None:
        wgs = 512
    if load_cm is None:
        load_cm = 2
    WGS = wgs
    LCM = load_cm
    name = f"slots4_shared_stage_rows_int8_w{WGS}_cm{LCM}_h6144_ranks4"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_slots: fx.Int64,
        arg_shared: fx.Int64,
        arg_dst: fx.Int64,
        i32_rows: fx.Int32,
    ):
        tx = fx.thread_idx.x
        lane = tx % 64
        w_in_p = tx // 64
        l8 = lane & 7
        hr = buffer_ops.create_buffer_resource_from_addr(
            arg_shared, num_records_bytes=fx.Int64(i32_rows) * (H * 2)
        )
        piece = fx.block_idx.x
        total_pieces = i32_rows * 3
        while piece < total_pieces:
            row = piece // 3
            p = piece % 3
            col = p * (NT * 4) + tx * 4
            off = piece * (NT * 4) + tx * 4
            sr = buffer_ops.create_buffer_resource_from_addr(
                arg_slots + fx.Int64(row) * (4 * H * 2), num_records_bytes=4 * H * 2
            )
            vals = [
                bf16x8(
                    Vec(
                        buffer_ops.buffer_load(
                            sr,
                            col + k * (H // 2),
                            vec_width=4,
                            dtype=fx.Int32,
                            cache_modifier=LCM,
                        )
                    )
                )
                for k in range_constexpr(4)
            ]
            shared = bf16x8(
                Vec(
                    buffer_ops.buffer_load(
                        hr, off, vec_width=4, dtype=fx.Int32, cache_modifier=LCM
                    )
                )
            )
            acc = [
                (((vals[0][j] + vals[1][j]) + vals[2][j]) + vals[3][j]) + shared[j]
                for j in range_constexpr(8)
            ]
            # Block-32 amax across 4 consecutive lanes (4 lanes x 8 cols = 32 cols)
            amax = fx.math.absf(acc[0])
            for j in range_constexpr(1, 8):
                amax = maxnum(amax, fx.math.absf(acc[j]))
            amax = max_dpp(amax, 0xB1)  # quad_perm [1,0,3,2]
            amax = max_dpp(amax, 0x4E)  # quad_perm [2,3,0,1]
            # BF16 scale + fast hardware rcp
            s_raw = amax * fx.Float32(1.0 / 126.5)
            s16 = pk_bf16(s_raw, fx.Float32(0.0)) & 0xFFFF
            scale = (s16 << 16).bitcast(fx.Float32)
            nz = scale > fx.Float32(TINY_F32)
            rcp_s = fx.Float32(
                _rocdl.rcp(T.f32, fx.as_ir_value(maxnum(scale, fx.Float32(TINY_F32))))
            )
            inv_scale = nz.select(rcp_s, fx.Float32(0.0))
            bs = []
            for j in range_constexpr(8):
                clamped = minnum(
                    maxnum(acc[j] * inv_scale, fx.Float32(-127.0)), fx.Float32(127.0)
                )
                bs.append((clamped + fx.Float32(MAGIC_RNE)).bitcast(fx.Int32) & 0xFF)
            q0 = bs[0] | (bs[1] << 8) | (bs[2] << 16) | (bs[3] << 24)
            q1 = bs[4] | (bs[5] << 8) | (bs[6] << 16) | (bs[7] << 24)

            dst_row = buffer_ops.create_buffer_resource_from_addr(
                arg_dst + fx.Int64(row) * INT8_ROWB, num_records_bytes=INT8_ROWB
            )
            buffer_ops.buffer_store(
                Vec.from_elements([q0, q1], fx.Int32), dst_row, p * 512 + tx * 2
            )
            s_lo = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8) * 4, s16))
            s_hi = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8 + 4) * 4, s16))
            s_dw = (s_lo & 0xFFFF) | (s_hi << 16)
            vw = p * 4 + w_in_p
            buffer_ops.buffer_store(
                s_dw, dst_row, fx.Int32(Q_DW) + vw * 8 + lane, mask=lane < 8
            )
            piece = piece + WGS

    @flyc.jit
    def launch_slots4_stage_rows_int8(
        arg_slots: fx.Int64,
        arg_shared: fx.Int64,
        arg_dst: fx.Int64,
        i32_rows: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(arg_slots, arg_shared, arg_dst, i32_rows).launch(
            grid=(WGS, 1, 1), block=(NT, 1, 1), stream=stream
        )

    launch_slots4_stage_rows_int8.kernel_name = name
    return launch_slots4_stage_rows_int8


def compile_slots4_only_stage_rows_int8(
    wgs: int | None = None, load_cm: int | None = None
):
    """The routed slots only: the shared expert is added after the reduce-scatter."""
    keyed = key_tuple(locals(), SOURCES)
    if wgs is None:
        wgs = 512
    if load_cm is None:
        load_cm = 2
    WGS = wgs
    LCM = load_cm
    name = f"slots4_only_stage_rows_int8_w{WGS}_cm{LCM}_h6144_ranks4"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_slots: fx.Int64,
        arg_dst: fx.Int64,
        i32_rows: fx.Int32,
    ):
        tx = fx.thread_idx.x
        lane = tx % 64
        w_in_p = tx // 64
        l8 = lane & 7
        piece = fx.block_idx.x
        total_pieces = i32_rows * 3
        while piece < total_pieces:
            row = piece // 3
            p = piece % 3
            col = p * (NT * 4) + tx * 4
            sr = buffer_ops.create_buffer_resource_from_addr(
                arg_slots + fx.Int64(row) * (4 * H * 2), num_records_bytes=4 * H * 2
            )
            vals = [
                bf16x8(
                    Vec(
                        buffer_ops.buffer_load(
                            sr,
                            col + k * (H // 2),
                            vec_width=4,
                            dtype=fx.Int32,
                            cache_modifier=LCM,
                        )
                    )
                )
                for k in range_constexpr(4)
            ]
            acc = [
                ((vals[0][j] + vals[1][j]) + vals[2][j]) + vals[3][j]
                for j in range_constexpr(8)
            ]
            amax = fx.math.absf(acc[0])
            for j in range_constexpr(1, 8):
                amax = maxnum(amax, fx.math.absf(acc[j]))
            amax = max_dpp(amax, 0xB1)
            amax = max_dpp(amax, 0x4E)
            s_raw = amax * fx.Float32(1.0 / 126.5)
            s16 = pk_bf16(s_raw, fx.Float32(0.0)) & 0xFFFF
            scale = (s16 << 16).bitcast(fx.Float32)
            nz = scale > fx.Float32(TINY_F32)
            rcp_s = fx.Float32(
                _rocdl.rcp(T.f32, fx.as_ir_value(maxnum(scale, fx.Float32(TINY_F32))))
            )
            inv_scale = nz.select(rcp_s, fx.Float32(0.0))
            bs = []
            for j in range_constexpr(8):
                clamped = minnum(
                    maxnum(acc[j] * inv_scale, fx.Float32(-127.0)), fx.Float32(127.0)
                )
                bs.append((clamped + fx.Float32(MAGIC_RNE)).bitcast(fx.Int32) & 0xFF)
            q0 = bs[0] | (bs[1] << 8) | (bs[2] << 16) | (bs[3] << 24)
            q1 = bs[4] | (bs[5] << 8) | (bs[6] << 16) | (bs[7] << 24)

            dst_row = buffer_ops.create_buffer_resource_from_addr(
                arg_dst + fx.Int64(row) * INT8_ROWB, num_records_bytes=INT8_ROWB
            )
            buffer_ops.buffer_store(
                Vec.from_elements([q0, q1], fx.Int32), dst_row, p * 512 + tx * 2
            )
            s_lo = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8) * 4, s16))
            s_hi = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8 + 4) * 4, s16))
            s_dw = (s_lo & 0xFFFF) | (s_hi << 16)
            vw = p * 4 + w_in_p
            buffer_ops.buffer_store(
                s_dw, dst_row, fx.Int32(Q_DW) + vw * 8 + lane, mask=lane < 8
            )
            piece = piece + WGS

    @flyc.jit
    def launch_slots4_only_stage_rows_int8(
        arg_slots: fx.Int64,
        arg_dst: fx.Int64,
        i32_rows: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(arg_slots, arg_dst, i32_rows).launch(
            grid=(WGS, 1, 1), block=(NT, 1, 1), stream=stream
        )

    launch_slots4_only_stage_rows_int8.kernel_name = name
    return launch_slots4_only_stage_rows_int8
