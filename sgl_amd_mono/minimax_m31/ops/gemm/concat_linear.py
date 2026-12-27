# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The DSpark draft's input projection: ``cat(taps, -1) @ weight.T`` in bf16, reading the
five target-layer taps in place instead of concatenating them first."""

import functools
from collections.abc import Sequence
from typing import NamedTuple

import torch

from sgl_amd_mono.common.launch import Launch
from sgl_amd_mono.common.operators import Prepared, Rows, lookup

OUT, HIDDEN, TAPS = 1536, 6144, 5
WEIGHT_SHAPE = (OUT, HIDDEN * TAPS)


class Tile(NamedTuple):
    """What one workgroup computes: ``16 * row_tiles`` rows by ``16 * col_tiles`` columns
    a wave, over one of ``splits`` equal parts of the inner dimension."""

    waves: int
    row_tiles: int
    col_tiles: int
    splits: int


# ``splits`` sets the order the products are added in, so changing it changes the last bit.
SCHEDULE = (
    Rows(1, 16, Tile(4, 4, 4, 32), "MI355X: within 2.3% of the best of 4 builders"),
    Rows(17, 128, Tile(4, 4, 3, 32), "MI355X: 11-18% faster at 48-63 rows"),
    Rows(129, 256, Tile(4, 8, 3, 16), "MI355X: fastest at 256 rows"),
    Rows(257, 512, Tile(4, 8, 3, 8), "keeps the amd-kernels summation order"),
    Rows(513, 1024, Tile(8, 8, 3, 8), "MI355X: 8 waves beat 4 by 10% at 1024 rows"),
    Rows(1025, 2048, Tile(8, 8, 3, 4), "MI355X: 8 waves beat 4 by 6% at 2048 rows"),
)
MAX_ROWS = SCHEDULE[-1].last  # a longer call runs in pieces of this many rows


@functools.cache
def _kernels(tile: Tile) -> tuple[Launch, Launch]:
    from .kernels import concat_linear as kernels

    return Launch(kernels.build_gemm(*tile)), Launch(kernels.build_sum(tile.splits))


def _weight_blocker(weight: torch.Tensor) -> str | None:
    if weight.shape != WEIGHT_SHAPE:
        return f"weight is {tuple(weight.shape)}, the kernels need {WEIGHT_SHAPE}"
    if weight.dtype != torch.bfloat16:
        return f"weight is {weight.dtype}, the kernels need bf16"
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
        rows, device = taps[0].shape[0], self._packed.device
        for i, x in enumerate(taps):
            if x.shape != (rows, HIDDEN) or x.dtype != torch.bfloat16:
                return f"tap {i} is {tuple(x.shape)} {x.dtype}, not ({rows}, {HIDDEN}) bf16"
            if x.stride(1) != 1 or x.stride(0) % 8:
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
        self._packed.copy_(_pack(weight))

    def __call__(
        self, taps: Sequence[torch.Tensor], out: torch.Tensor | None = None
    ) -> torch.Tensor:
        if reason := self.blocker(taps, out):
            raise ValueError(reason)
        rows = taps[0].shape[0]
        if out is None:
            out = self._packed.new_empty((rows, OUT))
        for start in range(0, rows, MAX_ROWS):
            part = slice(start, start + MAX_ROWS)
            block = [x[part] for x in taps]
            tile = lookup(SCHEDULE, block[0].shape[0]).config
            self._run(tile, block, out[part])
        return out

    def _run(self, tile: Tile, taps: Sequence[torch.Tensor], out: torch.Tensor) -> None:
        gemm, add = _kernels(tile)
        rows, stream = out.shape[0], torch.cuda.current_stream()
        partials = torch.empty(
            (tile.splits, rows, OUT), device=out.device, dtype=torch.float32
        )
        gemm(
            *(x.data_ptr() for x in taps),
            self._packed.data_ptr(),
            partials.data_ptr(),
            rows,
            *(x.stride(0) for x in taps),
            stream,
        )
        add(partials.data_ptr(), out.data_ptr(), rows, stream)


def prepare_concat_linear(weight: torch.Tensor) -> ConcatLinear | str:
    """Pack a copy of one rank's ``(1536, 30720)`` bf16 weight; the caller may free it."""
    return _weight_blocker(weight) or ConcatLinear(weight)
