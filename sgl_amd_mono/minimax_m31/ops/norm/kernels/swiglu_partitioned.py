# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""SwiGLU-OAI of a split-layout gate_up row + MXFP8 (1x32, E8M0) quant of the result, FlyDSL (gfx950),
I = 3072 output columns per row (the M3.1 dense FFN at TP4: gate_up N 6144 = [gate 3072 | up 3072]).

``form`` (compile time, the caller's numerics; never chosen by row count):
  ``bf16_chain``: the aten chain of ``SiluAndMulWithClamp.forward_native`` (each op in fp32, rounded to
  bf16): g = min(gate, limit); u = clamp(up, -limit, limit); t1 = bf(alpha * g); t2 = bf(1 / (1 + exp(-t1)));
  t3 = bf(g * t2); t4 = bf(u + beta); act = bf(t3 * t4)  (the DSpark draft).
  ``fp32``: ``swiglu_oai_split``'s form: act = bf((g * (1 / (1 + exp(-alpha * g)))) * (u + beta)), fp32
  throughout, one rounding (the target's dense layers 0-2).
The quant then reads the bf16 ``act`` exactly as the Triton MXFP8 quantizer (``_mxfp8_quantize_kernel``)
does: amax over 32 columns, scale byte ``clamp(ceil(log2(amax / 448)) + 127, 0, 254)``, codes by
``v_cvt_scalef32_pk_fp8_f32`` of ``act * 2^(127 - byte)`` with MODE.fp16_ovfl. Codes row-major [m, I] or in the
decode GEMM's (16, 16) layout; scales in AITER's shuffled layout.

Layout: six independent workgroups per row, one 64-lane wave per 512-column piece.
Thread t owns eight columns; each 32-column MX group stays within four adjacent lanes.
The XCD mapping deals out pieces; the activation and quantization order is unchanged."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import buffer_ops
from ...common.device import (
    _codes,
    _set_fp16_ovfl,
)
from ...common.launch import PRELOAD_HINTS
from .shared import (
    _code_off,
    _e8m0,
    _scale_off,
    _swap_xor1,
    _swiglu_bf16_chain,
    _swiglu_fp32,
    _unpack8,
    _xcd_grid,
    _xcd_row,
)

SOURCES = kernel_sources(__name__)

I = 3072  # output columns per row
PIECES = 6
NT = I // 8 // PIECES  # one wave per 512-column piece
TINY = 0x00800000  # fp32 tiny, the amax floor
FORMS = ("bf16_chain", "fp32")


def compile_swiglu_oai_mxfp8_partitioned(form="bf16_chain", shuffled=False):
    keyed = key_tuple(locals(), SOURCES)
    assert form in FORMS, form
    name = f"swiglu_oai_partition{PIECES}_{form}_mxfp8_{'tiled' if shuffled else 'rowmajor'}_i{I}"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        i32_sx: fx.Int32,  # gate_up row stride (elements)
        arg_x: fx.Int64,  # [m, 2I] bf16
        arg_q: fx.Int64,  # codes e4m3
        arg_s: fx.Int64,  # scales u8, AITER layout
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_alpha: fx.Int32,  # fp32 bits
        i32_beta: fx.Int32,
        i32_limit: fx.Int32,
    ):
        _set_fp16_ovfl()
        tx = fx.thread_idx.x
        item, live = _xcd_row(fx.block_idx.x, i32_m * PIECES)
        row = item // PIECES
        tx = tx + (item % PIECES) * NT
        if live:
            xr = buffer_ops.create_buffer_resource_from_addr(
                arg_x + fx.Int64(row) * fx.Int64(i32_sx * 2), num_records_bytes=4 * I
            )
            qr = buffer_ops.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=i64_q_bytes
            )
            sr = buffer_ops.create_buffer_resource_from_addr(
                arg_s, num_records_bytes=i64_s_bytes
            )
            gv = _unpack8(
                Vec(buffer_ops.buffer_load(xr, tx * 4, vec_width=4, dtype=fx.Int32))
            )
            uv = _unpack8(
                Vec(
                    buffer_ops.buffer_load(
                        xr, I // 2 + tx * 4, vec_width=4, dtype=fx.Int32
                    )
                )
            )
            alpha = i32_alpha.bitcast(fx.Float32)
            beta = i32_beta.bitcast(fx.Float32)
            limit = i32_limit.bitcast(fx.Float32)
            if const_expr(form == "bf16_chain"):
                y = _swiglu_bf16_chain(gv, uv, alpha, beta, limit)
            else:
                y = _swiglu_fp32(gv, uv, alpha, beta, limit)
            sb, rescale = _e8m0(y)
            codes = _codes(y, rescale)
            if const_expr(shuffled):
                recv = _swap_xor1(codes)
                piece = Vec.from_elements(
                    [codes[0], codes[1], recv[0], recv[1]], fx.Int32
                )
                buffer_ops.buffer_store(
                    piece, qr, _code_off(row, tx // 2) // 4, mask=(tx % 2) == 0
                )
            else:
                buffer_ops.buffer_store(
                    Vec.from_elements(codes, fx.Int32), qr, row * (I // 4) + tx * 2
                )
            if (tx % 4) == 0:
                buffer_ops.buffer_store(
                    fx.Int32(sb.to(fx.Int32)).to(fx.Int8),
                    sr,
                    _scale_off(row, tx // 4),
                    offset_is_bytes=True,
                )

    @flyc.jit
    def launch_swiglu_oai_mxfp8_partitioned(
        arg_x: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
        i32_alpha: fx.Int32,
        i32_beta: fx.Int32,
        i32_limit: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_m,
            i32_sx,
            arg_x,
            arg_q,
            arg_s,
            i64_q_bytes,
            i64_s_bytes,
            i32_alpha,
            i32_beta,
            i32_limit,
        ).launch(
            grid=(fx.Int64(_xcd_grid(i32_m * PIECES)), 1, 1),
            block=(NT, 1, 1),
            stream=stream,
        )

    launch_swiglu_oai_mxfp8_partitioned.kernel_name = name
    launch_swiglu_oai_mxfp8_partitioned.compile_hints = PRELOAD_HINTS
    return launch_swiglu_oai_mxfp8_partitioned
