# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The DSpark draft's input projection on gfx950: ``cat(taps, -1) @ weight.T`` in bf16,
reading the five target-layer taps in place instead of concatenating them first.

Two launches: a GEMM that writes one fp32 partial sum per split of the inner dimension, then
a sum of the splits, rounded once to bf16."""

import functools
from collections.abc import Sequence
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.operators import Prepared, Rows, lookup
from sgl_amd_mono.common.ops import bf16_pair, mfma_bf16, rsrc, written_order
from sgl_amd_mono.common.plan import kernel_sources, key_tuple

SOURCES = kernel_sources(__name__)

OUT, HIDDEN, TAPS = 1536, 6144, 5
K = HIDDEN * TAPS
WEIGHT_SHAPE = (OUT, K)
TAP_STEPS = HIDDEN // 32  # one matrix instruction consumes 32 of the inner dimension
UNROLL = 2


class Tile(NamedTuple):
    """Each wave owns 16 columns per tile. All waves share 16 rows per wave."""

    waves: int
    col_tiles: int
    splits: int


# Changing the split count changes BF16 rounding. Preserve the submitted
# projection's split boundaries while tuning wave and column counts.
SCHEDULE = (
    Rows(1, 128, Tile(4, 3, 32), "64-row blocks for small batches"),
    Rows(129, 256, Tile(4, 3, 16), "halve the number of partials"),
    Rows(
        257,
        320,
        Tile(4, 2, 8),
        "MI350X, 320 rows: 15% less time than the legacy kernel",
    ),
    Rows(321, 512, Tile(4, 3, 8), "reuse three weight tiles per wave"),
    Rows(513, 640, Tile(4, 4, 8), "MI350X, 576 rows: 13% less time"),
    Rows(641, 1024, Tile(8, 3, 8), "128-row blocks amortize the shared reads"),
    Rows(1025, 2048, Tile(8, 3, 4), "halve partial storage on long prefills"),
)
MAX_ROWS = SCHEDULE[-1].last


@functools.cache
def build_gemm(waves: int, col_tiles: int, splits: int):
    keyed = key_tuple(locals(), SOURCES)
    assert OUT % (16 * col_tiles * waves) == 0
    assert K % (32 * splits) == 0
    steps = K // 32 // splits
    assert steps % UNROLL == 0 and TAP_STEPS % UNROLL == 0
    col_groups = OUT // (16 * col_tiles * waves)
    tiles = waves * col_tiles
    name = f"m31_concat_linear_w{waves}_c{col_tiles}_s{splits}"

    @fx.struct
    class Shared:
        a: fx.Array[fx.Int32, UNROLL * waves * 64 * 4, 16]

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
        row_tile = group // (splits * col_groups) * waves

        shared = fx.SharedAllocator().allocate(Shared).peek()
        lds = fx.logical_divide(
            fx.make_view(
                fx.recast_iter(fx.Int32, shared.a.ptr),
                fx.make_layout(UNROLL * waves * 64 * 4, 1),
            ),
            fx.make_layout(4, 1),
        )
        copy16 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        w_buf = rsrc(weight, OUT * K * 2)
        p_buf = rsrc(partials, fx.Int64(rows) * (OUT * splits * 4))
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
            span = last - first

            def load(step):
                w = [
                    Vec(
                        bo.buffer_load(
                            w_buf,
                            ((col_tile + j) * (K // 32) + step) * 256 + lane * 4,
                            vec_width=4,
                            dtype=fx.Int32,
                        )
                    )
                    for j in range_constexpr(col_tiles)
                ]
                # The descriptor bounds each vector load at the last valid row.
                row = row_tile * 16 + tid // 4
                col = (step - lo) * 32 + tid % 4 * 8
                x = bo.buffer_load(
                    x_buf, row * (stride // 2) + col // 2, vec_width=4, dtype=fx.Int32
                )
                return w + [Vec(x)]

            if span > 0:
                init = [fx.as_ir_value(v) for v in acc + load(first)]
                result = init
                for it, state in range(
                    fx.Index(0), fx.Index(span // UNROLL), fx.Index(1), init=init
                ):
                    with written_order():
                        for u in range_constexpr(UNROLL):
                            # Load the next step before computing this one.
                            step = fx.Int32(it) * UNROLL + u + 1
                            ahead = load((step < span).select(first + step, first))
                            w = [
                                Vec(state[tiles + j])
                                for j in range_constexpr(col_tiles)
                            ]
                            # The waves share their tap rows through LDS. Two slots keep a slow
                            # wave's reads valid until the next barrier.
                            row = tid // 4
                            slot = row // 16 * 64 + tid % 4 * 16 + row % 16
                            tmp = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                            tmp.store(Vec(state[tiles + col_tiles]))
                            dst = fx.slice(lds, (None, u * waves * 64 + slot))
                            fx.copy(copy16, tmp, dst)
                            fx.gpu.barrier()
                            x = []
                            for i in range_constexpr(waves):
                                tmp = fx.make_rmem_tensor(
                                    fx.make_layout(4, 1), fx.Int32
                                )
                                src = fx.slice(lds, (None, (u * waves + i) * 64 + lane))
                                fx.copy(copy16, src, tmp)
                                x.append(Vec(tmp.load()))
                            done = [
                                mfma_bf16(
                                    w[j].bitcast(fx.BFloat16),
                                    x[i].bitcast(fx.BFloat16),
                                    Vec(state[i * col_tiles + j]),
                                )
                                for i in range_constexpr(waves)
                                for j in range_constexpr(col_tiles)
                            ]
                            state = [fx.as_ir_value(v) for v in done + ahead]
                    result = yield state
                acc = [Vec(result[t]) for t in range_constexpr(tiles)]

        for i in range_constexpr(waves):
            for j in range_constexpr(col_tiles):
                row = (row_tile + i) * 16 + lane % 16
                col = (col_tile + j) * 16 + lane // 16 * 4
                bo.buffer_store(
                    acc[i * col_tiles + j],
                    p_buf,
                    (split * rows + row) * OUT + col,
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
        row_groups = (rows + waves * 16 - 1) // (waves * 16)
        kernel(
            x0, x1, x2, x3, x4, weight, partials, rows, sx0, sx1, sx2, sx3, sx4
        ).launch(
            grid=(fx.Int64(row_groups * col_groups * splits), 1, 1),
            block=(64 * waves, 1, 1),
            stream=stream,
        )

    return launch_m31_concat_linear


@functools.cache
def build_sum(splits: int):
    keyed = key_tuple(locals(), SOURCES)

    @flyc.kernel(name=f"m31_concat_linear_sum_s{splits}", known_block_size=[256, 1, 1])
    def kernel(partials: fx.Int64, out: fx.Int64, rows: fx.Int32):
        pair = fx.block_idx.x * 256 + fx.thread_idx.x
        valid = pair < rows * (OUT // 2)
        src = rsrc(partials, fx.Int64(rows) * (OUT * splits * 4))
        a, b = fx.Float32(0.0), fx.Float32(0.0)
        for s in range_constexpr(splits):
            part = Vec(
                bo.buffer_load(
                    src,
                    s * rows * OUT + pair * 2,
                    vec_width=2,
                    dtype=fx.Float32,
                    mask=valid,
                )
            )
            a, b = a + part[0], b + part[1]
        dst = rsrc(out, fx.Int64(rows) * (OUT * 2))
        bo.buffer_store(bf16_pair(a, b), dst, pair, mask=valid)

    @flyc.jit
    def launch_m31_concat_linear_sum(
        partials: fx.Int64, out: fx.Int64, rows: fx.Int32, stream: fx.Stream
    ):
        _ = keyed
        kernel(partials, out, rows).launch(
            grid=(fx.Int64((rows * (OUT // 2) + 255) // 256), 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    return launch_m31_concat_linear_sum


def _weight_blocker(weight: torch.Tensor) -> str | None:
    if weight.shape != WEIGHT_SHAPE:
        return f"weight is {tuple(weight.shape)}, the kernels need {WEIGHT_SHAPE}"
    if weight.dtype != torch.bfloat16:
        return f"weight is {weight.dtype}, the kernels need bf16"
    if not weight.is_cuda and not weight.is_meta:
        return "weight must be on a GPU"
    return None


def _pack(weight: torch.Tensor) -> torch.Tensor:
    """Reorder into the 16 x 32 blocks one matrix instruction reads."""
    blocks = weight.reshape(OUT // 16, 16, WEIGHT_SHAPE[1] // 32, 4, 8)
    return blocks.permute(0, 2, 3, 1, 4).reshape(WEIGHT_SHAPE)


class ConcatLinear(Prepared):
    def __init__(self, weight: torch.Tensor):
        self._packed = _pack(weight).contiguous()

    def blocker(
        self, taps: Sequence[torch.Tensor], out: torch.Tensor | None = None
    ) -> str | None:
        if len(taps) != TAPS:
            return f"{len(taps)} taps, the kernels read {TAPS}"
        if taps[0].ndim != 2:
            return "expected a matrix for tap 0"
        rows, device = taps[0].shape[0], self._packed.device
        for i, x in enumerate(taps):
            if x.shape != (rows, HIDDEN) or x.dtype != torch.bfloat16:
                return f"tap {i} is {tuple(x.shape)} {x.dtype}, not ({rows}, {HIDDEN}) bf16"
            if (
                x.stride(1) != 1
                or x.stride(0) < HIDDEN
                or x.stride(0) % 8
                or x.stride(0) * min(rows, MAX_ROWS) * 2 >= 2**32
            ):
                return f"tap {i} has strides {x.stride()}, the kernels need (8n, 1)"
            if x.device != device:
                return f"tap {i} is on {x.device}, the weight on {device}"
        if out is None:
            return None
        if out.shape != (rows, OUT) or out.dtype != torch.bfloat16:
            return f"out is {tuple(out.shape)} {out.dtype}, not ({rows}, {OUT}) bf16"
        if not out.is_contiguous() or out.device != device:
            return f"out must be contiguous on {device}"
        return None

    def warm_up(self) -> None:
        # The row count is a launch argument, so one row compiles the whole range.
        tap = self._packed.new_zeros((1, HIDDEN))
        out = self._packed.new_empty((1, OUT))
        for entry in SCHEDULE:
            self._run(entry.config, [tap] * TAPS, out)

    def reload(self, weight: torch.Tensor) -> None:
        if reason := _weight_blocker(weight):
            raise ValueError(reason)
        if weight.device != self._packed.device:
            raise ValueError("reload must use the original device")
        self._packed.copy_(_pack(weight))

    def __call__(
        self, taps: Sequence[torch.Tensor], out: torch.Tensor | None = None
    ) -> torch.Tensor:
        if reason := self.blocker(taps, out):
            raise ValueError(reason)
        rows = taps[0].shape[0]
        if out is None:
            out = self._packed.new_empty((rows, OUT))
        if 0 < rows <= MAX_ROWS:
            self._run(lookup(SCHEDULE, rows).config, taps, out)
            return out
        for start in range(0, rows, MAX_ROWS):
            part = slice(start, start + MAX_ROWS)
            block = [x[part] for x in taps]
            tile = lookup(SCHEDULE, block[0].shape[0]).config
            self._run(tile, block, out[part])
        return out

    def _run(self, tile: Tile, taps: Sequence[torch.Tensor], out: torch.Tensor) -> None:
        partials = self._partials(tile, taps)
        _run_compiled(
            build_sum(tile.splits),
            partials.data_ptr(),
            out.data_ptr(),
            out.shape[0],
            torch.cuda.current_stream(),
        )

    def _partials(self, tile: Tile, taps: Sequence[torch.Tensor]) -> torch.Tensor:
        rows = taps[0].shape[0]
        partials = torch.empty(
            (tile.splits, rows, OUT), device=self._packed.device, dtype=torch.float32
        )
        _run_compiled(
            build_gemm(*tile),
            *(x.data_ptr() for x in taps),
            self._packed.data_ptr(),
            partials.data_ptr(),
            rows,
            *(x.stride(0) for x in taps),
            torch.cuda.current_stream(),
        )
        return partials


def prepare(weight: torch.Tensor) -> ConcatLinear | str:
    """Pack a copy of one rank's ``(1536, 30720)`` bf16 weight; the caller may free it."""
    return _weight_blocker(weight) or ConcatLinear(weight)
