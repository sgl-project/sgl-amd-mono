# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""DSpark gate/up projection and SwiGLU for one to eight live rows.

Each workgroup computes a pair of 16-column tiles. Two waves cover disjoint
halves of K, add in FP32 and round to BF16 before the draft activation.
Input rows come from the preceding MXFP8 norm in a single padded tile.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.ops import written_order
from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import buffer_ops
from ...common.device import (
    _pack8,
    _raw,
)
from ...common.launch import PRELOAD_HINTS
from .shared import (
    _addr,
    _mfma,
    _pin_accumulators,
)

SOURCES = kernel_sources(__name__)


def compile_mxfp8_gateup_swiglu_bf16():
    keyed = key_tuple(locals(), SOURCES)
    N, K = 6144, 6144
    NI, KW = 2, 2  # paired projections, two K waves
    SW = K // (128 * KW)
    SCB = K // 256
    LOOKAHEAD = 7
    RED_SLOT = 64 * NI * 16
    LDS_BYTES = KW * RED_SLOT

    @fx.struct
    class Shared:
        red: fx.Array[fx.Uint8, LDS_BYTES, 16]

    name = f"m31_draft_gate_up_mxfp8_kw{KW}_la{LOOKAHEAD}"

    @flyc.kernel(name=name, known_block_size=[64 * KW, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        a_scale_bytes: fx.Int32,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_as: fx.Int64,
        arg_a: fx.Int64,
        arg_out: fx.Int64,
        i32_alpha: fx.Int32,
        i32_beta: fx.Int32,
        i32_limit: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        l16, q16 = lane % 16, lane // 16
        lane_off = q16 * 256 + l16 * 16
        k_base = wave * (SW * 2048)
        a_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_a, num_records_bytes=16 * K
        )
        w_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_w, num_records_bytes=N * K
        )
        as_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_as, num_records_bytes=a_scale_bytes
        )
        ws_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_ws, num_records_bytes=(N // 32) * SCB * 256
        )
        out_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_out, num_records_bytes=i32_m * ((N // 2) * 2)
        )

        # Each 128-K step reads two 16-byte vectors per lane and operand.
        # Adjacent steps share a scale word. The shifted bytes are selected
        # by the scaled matrix instruction's K parity.
        n16 = [bx, bx + N // 32]
        a_dw = (k_base + lane_off) // 4
        w_dw = [a_dw + n16[i] * (16 * K // 4) for i in range_constexpr(NI)]
        scale_lane = wave * (SW // 2 * 64) + lane
        ws_dw = [n16[i] // 2 * SCB * 64 + scale_lane for i in range_constexpr(NI)]
        shifts = [n16[i] % 2 * 8 for i in range_constexpr(NI)]

        def load_pair(rsrc, dw, step, weight):
            kw = dict(vec_width=4, dtype=fx.Int32)
            if const_expr(weight):
                kw["cache_modifier"] = 2  # read each weight once
            return _pack8(
                buffer_ops.buffer_load(rsrc, dw, soffset_bytes=step * 2048, **kw),
                buffer_ops.buffer_load(
                    rsrc, dw, soffset_bytes=step * 2048 + 1024, **kw
                ),
            )

        def scale(rsrc, dw, step):
            v = buffer_ops.buffer_load(
                rsrc, dw, vec_width=1, dtype=fx.Int32, soffset_bytes=step // 2 * 256
            )
            return fx.Int32(v)

        def weights(step):
            values = [
                load_pair(w_rsrc, w_dw[i], step, True) for i in range_constexpr(NI)
            ]
            if const_expr(step % 2 == 0):
                sw = [
                    scale(ws_rsrc, ws_dw[i], step).shrui(shifts[i])
                    for i in range_constexpr(NI)
                ]
                return values, (sw, scale(as_rsrc, scale_lane, step))
            return values, None

        acc = [None] * NI
        wq = [None] * SW
        aq = [None] * SW
        for step in range_constexpr(LOOKAHEAD):
            wq[step] = weights(step)
        for step in range_constexpr(LOOKAHEAD):
            aq[step] = load_pair(a_rsrc, a_dw, step, False)
        sw = sa = None
        with written_order():
            for step in range_constexpr(SW):
                if const_expr(step + LOOKAHEAD < SW):
                    wq[step + LOOKAHEAD] = weights(step + LOOKAHEAD)
                    aq[step + LOOKAHEAD] = load_pair(
                        a_rsrc, a_dw, step + LOOKAHEAD, False
                    )
                w, sc = wq[step]
                if const_expr(step % 2 == 0):
                    sw, sa = sc
                for i in range_constexpr(NI):
                    acc[i] = _mfma(w[i], aq[step], acc[i], sw[i], sa, 0, 0, step % 2)
                wq[step] = aq[step] = None

        # Keep GEMM's BF16 materialization before the model's activation.
        flat = _pin_accumulators(acc)
        lds_base = fx.Int32(fx.ptrtoint(smem.red.ptr))

        def lds_ptr(i, w):
            off = w * RED_SLOT + i * 1024
            return llvm.inttoptr(
                ir.Type.parse("!llvm.ptr<3>"),
                _raw(fx.Int64(lds_base + off + lane * 16)),
            )

        for i in range_constexpr(NI):
            llvm.StoreOp(
                _raw(Vec(flat[i]).bitcast(fx.Int32)), lds_ptr(i, wave), alignment=16
            )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if wave == 0:
            vals = []
            for i in range_constexpr(2):
                v = Vec(flat[i])
                for w in range_constexpr(1, KW):
                    v = v + Vec(
                        llvm.load(T.vec(4, T.i32), lds_ptr(i, w), alignment=16)
                    ).bitcast(fx.Float32)
                vals.append(v.to(fx.BFloat16).to(fx.Float32))
            gate, up = vals
            alpha, beta, limit = (
                i32_alpha.bitcast(fx.Float32),
                i32_beta.bitcast(fx.Float32),
                i32_limit.bitcast(fx.Float32),
            )

            def bf(v):
                return v.to(fx.BFloat16).to(fx.Float32)

            ys = []
            for e in range_constexpr(4):
                gv = fx.Float32(gate[e]).minimumf(limit)
                uv = fx.Float32(up[e]).maximumf(-limit).minimumf(limit)
                ag = bf(alpha * gv)
                sig = bf(fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp(-ag)))
                ys.append(bf(bf(gv * sig) * bf(uv + beta)))
            row = l16
            col = bx * 16 + q16 * 4
            packed = Vec.from_elements(ys, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
            buffer_ops.buffer_store(
                packed, out_rsrc, (row * (N // 2) + col) // 2, mask=row < i32_m
            )

    @flyc.jit
    def launch(
        A: fx.Tensor,
        W: fx.Tensor,
        OUT: fx.Tensor,
        A_scale: fx.Tensor,
        W_scale: fx.Tensor,
        i32_m: fx.Int32,
        a_scale_bytes: fx.Int32,
        i32_alpha: fx.Int32,
        i32_beta: fx.Int32,
        i32_limit: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_m, a_scale_bytes, _addr(W), _addr(W_scale), _addr(A_scale), _addr(A),
            _addr(OUT), i32_alpha, i32_beta, i32_limit,
        ).launch(grid=(N // 32, 1, 1), block=(64 * KW, 1, 1), stream=stream)  # fmt: skip

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch
