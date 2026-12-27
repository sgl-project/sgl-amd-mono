# SPDX-License-Identifier: Apache-2.0
"""Project each rank's packed Markov states onto the full vocabulary.

A block owns 64 logits for up to two 16-row tiles. Its four waves each
read a disjoint slice of the checkpoint once. For tiny batches the MFMA
lanes store directly. Larger batches use LDS to write complete cache lines.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.ops import mfma_bf16, written_order
from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import buffer_ops
from ..vocab_constants import K, N

SOURCES = kernel_sources(__name__)


def compile_projection(tiles: int, transpose: bool):
    keyed = key_tuple(locals(), SOURCES)
    assert tiles in (1, 2) and N % 64 == 0 and K == 256
    words = tiles * 16 * 32

    @fx.struct
    class Scratch:
        logits: fx.Array[fx.Int32, words, 16]

    @flyc.kernel(
        name=f"m31_markov_m{tiles * 16}_lds{int(transpose)}",
        known_block_size=[256, 1, 1],
    )
    def project(state: fx.Int64, weight: fx.Int64, out: fx.Int64, rows: fx.Int32):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid // 64))
        tile = fx.block_idx.x * 64
        src = buffer_ops.create_buffer_resource_from_addr(
            state, num_records_bytes=tiles * 16 * K * 2
        )
        table = buffer_ops.create_buffer_resource_from_addr(
            weight, num_records_bytes=N * K * 2
        )
        dst = buffer_ops.create_buffer_resource_from_addr(
            out, num_records_bytes=rows * N * 2
        )
        # The packer has already zeroed inactive rows.
        wbase = (tile + wave * 16 + lane % 16) * (K // 2) + lane // 16 * 4
        weights = [
            Vec(
                buffer_ops.buffer_load(
                    table, wbase + k * 16, vec_width=4, dtype=fx.Int32
                )
            ).bitcast(fx.BFloat16)
            for k in range_constexpr(8)
        ]
        accum = [Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(tiles)]
        with written_order():
            for m in range_constexpr(tiles):
                x = [
                    Vec(
                        buffer_ops.buffer_load(
                            src,
                            m * 2048 + k * 256 + lane * 4,
                            vec_width=4,
                            dtype=fx.Int32,
                        )
                    ).bitcast(fx.BFloat16)
                    for k in range_constexpr(8)
                ]
                for k in range_constexpr(8):
                    accum[m] = mfma_bf16(weights[k], x[k], accum[m])

        if const_expr(transpose):
            shared = fx.SharedAllocator().allocate(Scratch).peek()
        for m in range_constexpr(tiles):
            row = 16 * m + lane % 16
            pair = wave * 8 + lane // 16 * 2
            rounded = accum[m].to(fx.BFloat16).bitcast(fx.Int32)
            for i in range_constexpr(2):
                if const_expr(transpose):
                    shared.logits.ptr[(row * 32 + pair + i) ^ (row % 8 * 4)] = rounded[
                        i
                    ]
                else:
                    buffer_ops.buffer_store(
                        fx.Int32(rounded[i]),
                        dst,
                        row * (N // 2) + tile // 2 + pair + i,
                        mask=row < rows,
                    )
        if const_expr(transpose):
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            # Eight lanes copy a 128-byte row. Undo the bank swizzle on read.
            row = tid // 8
            col = tid % 8
            if tid < words // 4:
                addr = (row * 8 + (col ^ (row % 8))) * 4
                value = Vec.from_elements(
                    [fx.Int32(shared.logits.ptr[addr + i]) for i in range_constexpr(4)],
                    fx.Int32,
                )
                buffer_ops.buffer_store(
                    value, dst, row * (N // 2) + tile // 2 + col * 4, mask=row < rows
                )

    @flyc.jit
    def launch(
        state: fx.Int64,
        weight: fx.Int64,
        out: fx.Int64,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        project(state, weight, out, rows).launch(
            grid=(N // 64, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch
