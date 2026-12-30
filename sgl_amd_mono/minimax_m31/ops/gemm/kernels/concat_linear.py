# SPDX-License-Identifier: Apache-2.0
"""Project five DSpark hidden states directly into one local BF16 output.

A workgroup owns a rectangle of the result and a consecutive slice of K.
Two tap descriptors suffice for every such slice. No temporary concatenation
or table of device pointers is needed, including for strided inputs.
"""

from contextlib import nullcontext
from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.ops import mfma_bf16, rsrc, written_order
from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ....gfx950.tables import HIDDEN, OUT, TAPS, Tile

SOURCES = kernel_sources(__name__)

K = TAPS * HIDDEN
TAP_STEPS = HIDDEN // 32


@cache
def build_gemm(tile: Tile):
    keyed = key_tuple(tile._asdict(), SOURCES)
    waves, row_tiles, col_tiles, splits, direct, lookahead = tile
    assert lookahead in (1, 2)
    # On MI350X six-wave tiles run faster with compiler scheduling.
    issue_order = nullcontext if waves == 6 else written_order
    tiles = row_tiles * col_tiles
    loads = row_tiles if direct else (row_tiles + waves - 1) // waves
    # LDS stores a 16 x 32 BF16 tile per wave. Pad the 256 dwords
    # to shift consecutive tiles to different banks.
    plane_stride = 256 + 16
    row_step = 8 if direct else 8 * waves
    steps = K // (32 * splits)
    operands = loads + col_tiles
    col_groups = OUT // (16 * waves * col_tiles)
    assert col_groups * 16 * waves * col_tiles == OUT
    assert steps * splits == TAPS * TAP_STEPS and steps % 2 == 0
    # The two-stage loop operates on pairs of MFMA steps and visits
    # at most two adjacent taps. Check both assumptions at build time.
    assert TAP_STEPS % 2 == 0
    assert all(
        ((s + 1) * steps - 1) // TAP_STEPS - s * steps // TAP_STEPS <= 1
        for s in range(splits)
    )

    @fx.struct
    class Shared:
        a: fx.Array[fx.Int32, 2 * loads * waves * plane_stride, 16]

    name = f"m31_tap_w{waves}_m{row_tiles}_n{col_tiles}_k{splits}"

    @flyc.kernel(
        name=f"{name}_d{int(direct)}_p{lookahead}",
        known_block_size=[64 * waves, 1, 1],
    )
    def project(
        weight: fx.Int64,
        partials: fx.Int64,
        rows: fx.Int32,
        x0: fx.Int64,
        sx0: fx.Int32,
        x1: fx.Int64,
        sx1: fx.Int32,
        x2: fx.Int64,
        sx2: fx.Int32,
        x3: fx.Int64,
        sx3: fx.Int32,
        x4: fx.Int64,
        sx4: fx.Int32,
    ):
        # Adjacent workgroups cover K partitions of one panel, then advance along N.
        t, cta = fx.thread_idx.x, fx.block_idx.x
        lane = t % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, t // 64))
        panel = (cta // splits) % col_groups
        block = cta // (splits * col_groups)
        part = cta % splits
        col0 = (panel * waves + wave) * col_tiles
        row0 = block * (row_tiles * 16)
        w = rsrc(weight, K * OUT * 2)
        weight_lane = lane * 4
        if const_expr(direct):
            # The lane reads its own eight BF16 values for each 16-row tile.
            row, segment = row0 + lane % 16, lane // 16
        else:
            # Four adjacent lanes load a row, then transpose for MFMA in LDS.
            row, segment = row0 + t // 4, lane % 4
            sm = fx.SharedAllocator().allocate(Shared).peek().a.ptr
            # XOR each row with twice its column group to spread writes
            # over LDS banks. MFMA lanes apply the same XOR on read.
            write = (wave * 64 + segment * 16 + ((lane // 4) ^ (segment * 2))) * 4
            pad = wave * (plane_stride - 256)

        # A K partition can cross at most one boundary of the five taps.
        # Bind its two possible descriptors once outside the MFMA loop.
        start = part * steps
        left = start // TAP_STEPS
        avail = (left + 1) * TAP_STEPS - start
        boundary = (avail < steps).select(avail, fx.Int32(steps))
        xs = (x0, x1, x2, x3, x4)
        strides = (sx0, sx1, sx2, sx3, sx4)
        acc = [Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(tiles)]

        for side in range_constexpr(2):
            which = left + side
            base, stride = x0, sx0
            for i in range_constexpr(1, TAPS):
                base = (which == i).select(xs[i], base)
                stride = (which == i).select(strides[i], stride)
            first = start + (fx.Int32(0), boundary)[side]
            count = (boundary, steps - boundary)[side]
            a = rsrc(base, fx.Int64(rows) * fx.Int64(stride) * 2)
            a_offset = row * (stride // 2) + segment * 4
            a_offset = a_offset + (first - which * TAP_STEPS) * 16
            w_offset = (col0 * (K // 32) + first) * 256 + weight_lane

            def load_inputs(i):
                return [
                    bo.buffer_load(
                        a,
                        a_offset + i * 16 + j * row_step * stride,
                        vec_width=4,
                        dtype=fx.Int32,
                    )
                    for j in range_constexpr(loads)
                ]

            # Load taps first when the next iteration immediately needs them
            # in LDS. With two iterations in flight, issue the weights first.
            def issue(i):
                if const_expr(lookahead == 1):
                    inputs = load_inputs(i)
                weights = [
                    bo.buffer_load(
                        w, w_offset + i * 256 + j * (K * 8), vec_width=4, dtype=fx.Int32
                    )
                    for j in range_constexpr(col_tiles)
                ]
                if const_expr(lookahead == 2):
                    inputs = load_inputs(i)
                return [fx.as_ir_value(x) for x in inputs + weights]

            if count > 0:
                initial = [fx.as_ir_value(v) for v in acc]
                for i in range_constexpr(lookahead):
                    initial = initial + issue(fx.Int32(i))
                final = initial
                for iteration, reg in range(
                    fx.Index(0), fx.Index(count // 2), fx.Index(1), init=initial
                ):
                    # Each staged phase publishes one LDS half and retires
                    # reads of the other. The register queue also covers
                    # direct loads, which need no cross-wave barrier.
                    with issue_order():
                        for phase in range_constexpr(2):
                            if const_expr(not direct):
                                lds = sm + phase * (waves * loads * plane_stride)
                                for i in range_constexpr(loads):
                                    fx.generic_store(
                                        lds + i * (waves * plane_stride) + write + pad,
                                        Vec(reg[tiles + i]),
                                    )
                            nxt = fx.Int32(iteration) * 2 + phase + lookahead
                            preload = issue((nxt < count).select(nxt, fx.Int32(0)))
                            if const_expr(direct):
                                xrows = [
                                    Vec(reg[tiles + i]).bitcast(fx.BFloat16)
                                    for i in range_constexpr(row_tiles)
                                ]
                            else:
                                fx.gpu.barrier()
                                read = (lane ^ ((lane // 16) * 2)) * 4
                                xrows = [
                                    fx.generic_load(
                                        lds + i * plane_stride + read, count=4
                                    ).bitcast(fx.BFloat16)
                                    for i in range_constexpr(row_tiles)
                                ]
                            weights = [
                                Vec(reg[tiles + loads + j]).bitcast(fx.BFloat16)
                                for j in range_constexpr(col_tiles)
                            ]
                            vals = [
                                mfma_bf16(
                                    weights[j], xrows[i], Vec(reg[i * col_tiles + j])
                                )
                                for i in range_constexpr(row_tiles)
                                for j in range_constexpr(col_tiles)
                            ]
                            reg = (
                                [fx.as_ir_value(v) for v in vals]
                                + list(reg[tiles + operands :])
                                + preload
                            )
                    final = yield reg
                acc = [Vec(final[i]) for i in range_constexpr(tiles)]

        dst = rsrc(partials, fx.Int64(rows) * (splits * OUT * 4))
        for i in range_constexpr(row_tiles):
            out_row = row0 + 16 * i + lane % 16
            begin = (part * rows + out_row) * OUT + col0 * 16 + (lane // 16) * 4
            for j in range_constexpr(col_tiles):
                bo.buffer_store(
                    acc[i * col_tiles + j], dst, begin + 16 * j, mask=out_row < rows
                )

    @flyc.jit
    def launch_project(
        weight: fx.Int64,
        partials: fx.Int64,
        rows: fx.Int32,
        x0: fx.Int64,
        sx0: fx.Int32,
        x1: fx.Int64,
        sx1: fx.Int32,
        x2: fx.Int64,
        sx2: fx.Int32,
        x3: fx.Int64,
        sx3: fx.Int32,
        x4: fx.Int64,
        sx4: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        groups = (rows + 16 * row_tiles - 1) // (16 * row_tiles)
        project(
            weight, partials, rows, x0, sx0, x1, sx1, x2, sx2, x3, sx3, x4, sx4
        ).launch(
            block=(waves * 64, 1, 1),
            grid=(fx.Int64(groups * splits * col_groups), 1, 1),
            stream=stream,
        )

    return launch_project


@cache
def build_sum(splits: int):
    """Reduce contiguous vectors in split order with one final BF16 rounding."""
    keyed = key_tuple(locals(), SOURCES)
    width = 4
    threads = 128
    assert OUT % (threads * width) == 0

    @flyc.kernel(name=f"m31_tap_sum_{splits}", known_block_size=[threads, 1, 1])
    def reduce_panels(parts: fx.Int64, dest: fx.Int64, n: fx.Int32):
        vec = fx.block_idx.x * threads + fx.thread_idx.x
        pitch = n * OUT
        panel = rsrc(parts, fx.Int64(pitch) * (4 * splits))
        total = Vec.filled(width, 0.0, fx.Float32)
        for k in range_constexpr(splits):
            total = total + Vec(
                bo.buffer_load(
                    panel, k * pitch + width * vec, vec_width=width, dtype=fx.Float32
                )
            )
        dst = rsrc(dest, fx.Int64(pitch) * 2)
        bo.buffer_store(
            total.to(fx.BFloat16).bitcast(fx.Int32), dst, vec * (width // 2)
        )

    @flyc.jit
    def launch_sum(parts: fx.Int64, dest: fx.Int64, n: fx.Int32, stream: fx.Stream):
        _ = keyed
        blocks = n * (OUT // (threads * width))
        reduce_panels(parts, dest, n).launch(
            grid=(fx.Int64(blocks), 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch_sum
