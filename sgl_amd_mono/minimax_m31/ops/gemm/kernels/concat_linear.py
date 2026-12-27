# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""gfx950 kernels of ``concat_linear``: a bf16 GEMM that writes fp32 partial sums, one per
split of the inner dimension, and the kernel that adds them and rounds once to bf16."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.ops import bf16_pair, mfma_bf16, rsrc, written_order
from sgl_amd_mono.common.plan import kernel_sources, key_tuple

SOURCES = kernel_sources(__name__)

N, H, TAPS = 1536, 6144, 5
K = H * TAPS
TAP_STEPS = H // 32  # one matrix instruction consumes 32 of the inner dimension
UNROLL = 2


def build_gemm(waves: int, row_tiles: int, col_tiles: int, splits: int):
    keyed = key_tuple(locals(), SOURCES)
    assert row_tiles % waves == 0 and N % (16 * col_tiles * waves) == 0
    assert K % (32 * splits) == 0
    steps = K // 32 // splits
    assert steps % UNROLL == 0 and TAP_STEPS % UNROLL == 0
    col_groups = N // (16 * col_tiles * waves)
    tiles = row_tiles * col_tiles
    reads = row_tiles // waves  # tap rows each lane loads, in units of 16 * waves
    name = f"m31_concat_linear_w{waves}_r{row_tiles}_c{col_tiles}_s{splits}"

    @fx.struct
    class Shared:
        a: fx.Array[fx.Int32, UNROLL * row_tiles * 64 * 4, 16]

    @flyc.kernel(name=name, known_block_size=[64 * waves, 1, 1])
    def kernel(
        x0: fx.Int64,
        x1: fx.Int64,
        x2: fx.Int64,
        x3: fx.Int64,
        x4: fx.Int64,
        weight: fx.Int64,
        partials: fx.Int64,
        rows: fx.Int32,
        sx0: fx.Int32,
        sx1: fx.Int32,
        sx2: fx.Int32,
        sx3: fx.Int32,
        sx4: fx.Int32,
    ):
        tid, group = fx.thread_idx.x, fx.block_idx.x
        lane = tid % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid // 64))
        split = group % splits
        col_tile = (group // splits) % col_groups * waves * col_tiles + wave * col_tiles
        row_tile = group // (splits * col_groups) * row_tiles

        shared = fx.SharedAllocator().allocate(Shared).peek()
        lds = fx.logical_divide(
            fx.make_view(
                fx.recast_iter(fx.Int32, shared.a.ptr),
                fx.make_layout(UNROLL * row_tiles * 64 * 4, 1),
            ),
            fx.make_layout(4, 1),
        )
        copy16 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        w_buf = rsrc(weight, N * K * 2)
        p_buf = rsrc(partials, fx.Int64(rows) * (N * splits * 4))
        acc = [Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(tiles)]

        # Walk the part of each tap inside this split, so no step picks its tap at run time.
        # FlyDSL traces the loop below only from inside a range_constexpr loop.
        bases, strides = (x0, x1, x2, x3, x4), (sx0, sx1, sx2, sx3, sx4)
        for tap in range_constexpr(TAPS):
            stride = strides[tap]
            x_buf = rsrc(bases[tap], fx.Int64(rows) * fx.Int64(stride * 2))
            lo, hi = tap * TAP_STEPS, (tap + 1) * TAP_STEPS
            first = (split * steps > lo).select(split * steps, fx.Int32(lo))
            last = ((split + 1) * steps < hi).select((split + 1) * steps, fx.Int32(hi))
            span = (last > first).select(last - first, fx.Int32(0))

            def load(step, valid):
                w = [
                    Vec(
                        bo.buffer_load(
                            w_buf,
                            ((col_tile + j) * (K // 32) + step) * 256 + lane * 4,
                            vec_width=4,
                            dtype=fx.Int32,
                            mask=valid,
                        )
                    )
                    for j in range_constexpr(col_tiles)
                ]
                x = []
                for i in range_constexpr(reads):
                    row = row_tile * 16 + tid // 4 + i * (waves * 16)
                    col = (step - lo) * 32 + tid % 4 * 8
                    x.append(
                        Vec(
                            bo.buffer_load(
                                x_buf,
                                row * (stride // 2) + col // 2,
                                vec_width=4,
                                dtype=fx.Int32,
                                mask=valid & (row < rows),
                            )
                        )
                    )
                return w + x

            init = [fx.as_ir_value(v) for v in acc + load(first, span > 0)]
            result = init
            for it, state in range(
                fx.Index(0), fx.Index(span // UNROLL), fx.Index(1), init=init
            ):
                with written_order():
                    for u in range_constexpr(UNROLL):
                        # Load the next step before computing this one.
                        step = fx.Int32(it) * UNROLL + u + 1
                        ahead = load(
                            (step < span).select(first + step, first), step < span
                        )
                        w = [Vec(state[tiles + j]) for j in range_constexpr(col_tiles)]
                        # The waves share their tap rows through LDS. Two slots keep a slow
                        # wave's reads valid until the next barrier.
                        for i in range_constexpr(reads):
                            row = tid // 4 + i * (waves * 16)
                            slot = row // 16 * 64 + tid % 4 * 16 + row % 16
                            tmp = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                            tmp.store(Vec(state[tiles + col_tiles + i]))
                            dst = fx.slice(lds, (None, u * row_tiles * 64 + slot))
                            fx.copy(copy16, tmp, dst)
                        fx.gpu.barrier()
                        x = []
                        for i in range_constexpr(row_tiles):
                            tmp = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                            src = fx.slice(lds, (None, (u * row_tiles + i) * 64 + lane))
                            fx.copy(copy16, src, tmp)
                            x.append(Vec(tmp.load()))
                        done = [
                            mfma_bf16(
                                w[j].bitcast(fx.BFloat16),
                                x[i].bitcast(fx.BFloat16),
                                Vec(state[i * col_tiles + j]),
                            )
                            for i in range_constexpr(row_tiles)
                            for j in range_constexpr(col_tiles)
                        ]
                        state = [fx.as_ir_value(v) for v in done + ahead]
                result = yield state
            acc = [Vec(result[t]) for t in range_constexpr(tiles)]

        for i in range_constexpr(row_tiles):
            for j in range_constexpr(col_tiles):
                row = (row_tile + i) * 16 + lane % 16
                col = (col_tile + j) * 16 + lane // 16 * 4
                bo.buffer_store(
                    acc[i * col_tiles + j],
                    p_buf,
                    (split * rows + row) * N + col,
                    mask=row < rows,
                )

    @flyc.jit
    def launch_m31_concat_linear(
        x0: fx.Int64,
        x1: fx.Int64,
        x2: fx.Int64,
        x3: fx.Int64,
        x4: fx.Int64,
        weight: fx.Int64,
        partials: fx.Int64,
        rows: fx.Int32,
        sx0: fx.Int32,
        sx1: fx.Int32,
        sx2: fx.Int32,
        sx3: fx.Int32,
        sx4: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        row_groups = (rows + row_tiles * 16 - 1) // (row_tiles * 16)
        kernel(
            x0, x1, x2, x3, x4, weight, partials, rows, sx0, sx1, sx2, sx3, sx4
        ).launch(
            grid=(fx.Int64(row_groups * col_groups * splits), 1, 1),
            block=(64 * waves, 1, 1),
            stream=stream,
        )

    return launch_m31_concat_linear


def build_sum(splits: int):
    keyed = key_tuple(locals(), SOURCES)

    @flyc.kernel(name=f"m31_concat_linear_sum_s{splits}", known_block_size=[256, 1, 1])
    def kernel(partials: fx.Int64, out: fx.Int64, rows: fx.Int32):
        pair = fx.block_idx.x * 256 + fx.thread_idx.x
        valid = pair < rows * (N // 2)
        src = rsrc(partials, fx.Int64(rows) * (N * splits * 4))
        a, b = fx.Float32(0.0), fx.Float32(0.0)
        for s in range_constexpr(splits):
            part = Vec(
                bo.buffer_load(
                    src,
                    s * rows * N + pair * 2,
                    vec_width=2,
                    dtype=fx.Float32,
                    mask=valid,
                )
            )
            a, b = a + part[0], b + part[1]
        dst = rsrc(out, fx.Int64(rows) * (N * 2))
        bo.buffer_store(bf16_pair(a, b), dst, pair, mask=valid)

    @flyc.jit
    def launch_m31_concat_linear_sum(
        partials: fx.Int64, out: fx.Int64, rows: fx.Int32, stream: fx.Stream
    ):
        _ = keyed
        kernel(partials, out, rows).launch(
            grid=(fx.Int64((rows * (N // 2) + 255) // 256), 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    return launch_m31_concat_linear_sum
