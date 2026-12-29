# SPDX-License-Identifier: Apache-2.0
"""Quantize the K=6144 draft head and optional gathered rows to MXFP8."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import buffer_ops as bo
from ...common.device import _amax_bf16, _e8m0_bf16, _i32_max, _quant_bf16, _raw
from ...common.launch import run_compiled
from ..draft_head_constants import K

SOURCES = kernel_sources(__name__)
K4_BLOCKS = K // 512
WAVES = 4


def _dpp(v, ctrl):
    return fx.Int32(
        fx.rocdl.update_dpp(
            T.i32, _raw(fx.Int32(0)), _raw(fx.Int32(v)), ctrl, 0xF, 0xF, True
        )
    )


def _quad_max(v):
    m = _i32_max(v, _dpp(v, 0xB1))
    return _i32_max(m, _dpp(m, 0x4E))


@functools.cache
def compile_mxfp8_quant_k6144(index_bytes: int):
    keyed = key_tuple(locals(), SOURCES)
    name = "flydsl_mxfp8_quant_k6144_4x128" + ("_indexed" if index_bytes else "")

    @flyc.kernel(name=name, known_block_size=[64 * WAVES, 1, 1])
    def quant(
        arg_x: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_indices: fx.Tensor,
        i32_xrows: fx.Int32,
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
            arg_x, num_records_bytes=fx.Int64(i32_xrows) * fx.Int64(K * 2)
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
            safe = (row < i32_m).select(row, i32_m - 1)
            if const_expr(index_bytes != 0):
                safe = fx.Int32(arg_indices[safe])
            src.append(safe)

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
        arg_indices: fx.Tensor,
        i32_xrows: fx.Int32,
        i32_m: fx.Int32,
        i32_m16: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        quant(arg_x, arg_q, arg_s, arg_indices, i32_xrows, i32_m, i32_m16).launch(
            grid=(fx.Int64(i32_m16) * fx.Int64(K4_BLOCKS), 1, 1),
            block=(64 * WAVES, 1, 1),
            stream=stream,
        )

    return launch


def quantize_k6144(
    x: torch.Tensor,
    q_out: torch.Tensor,
    s_out: torch.Tensor,
    row_indices: torch.Tensor | None = None,
) -> None:
    """Pack BF16 rows to FP8 codes and the E8M0 scale layout for the draft head."""
    # FlyDSL specializes the index tensor on first use. A cached 64-bit
    # reader would pair adjacent 32-bit indices on a later launch.
    m = x.shape[0] if row_indices is None else row_indices.numel()
    index_bytes = 0 if row_indices is None else row_indices.element_size()
    run_compiled(
        compile_mxfp8_quant_k6144(index_bytes),
        x.data_ptr(),
        q_out.data_ptr(),
        s_out.data_ptr(),
        # The dense specialization compiles out all reads of this argument.
        x if row_indices is None else row_indices,
        x.shape[0],
        m,
        (m + 15) // 16,
        torch.cuda.current_stream(x.device),
    )
