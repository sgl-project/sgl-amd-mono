# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The DSpark draft's input projection: ``cat(taps, -1) @ weight.T`` in bf16, reading the
five target-layer taps in place instead of concatenating them first."""

import functools
from collections.abc import Sequence
from typing import NamedTuple

import torch

from sgl_amd_mono.common.arch import ARCH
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
# Sources: GEMM time on MI355X against the four amd-kernels builders this one replaces,
# FlyDSL 0.6.1.dev1146 (written order) then 0.5.0.
SCHEDULE = (
    Rows(
        1, 128, Tile(4, 4, 3, 32), "8: +0% +7%, 32: -1% +4%, 64: -7% -4%, 128: -1% -1%"
    ),
    Rows(129, 256, Tile(4, 4, 3, 16), "129: -19% -6%, 192: -13% -3%, 256: -2% -1%"),
    Rows(257, 384, Tile(4, 8, 3, 16), "257: -27% -16%, 384: -22% -10%"),
    Rows(385, 512, Tile(8, 8, 3, 16), "512: -15% -14%"),
    Rows(513, 1024, Tile(8, 8, 3, 8), "768: +3% +6%, 1024: +4% +3%"),
    Rows(1025, 2048, Tile(8, 8, 3, 4), "2048: +1% +12%"),
)
MAX_ROWS = SCHEDULE[-1].last  # a longer call runs in pieces of this many rows


@functools.cache
def _kernels(tile: Tile) -> tuple[Launch, Launch]:
    from .kernels import concat_linear as kernels

    return Launch(kernels.build_gemm(*tile)), Launch(kernels.build_sum(tile.splits))


def _weight_blocker(weight: torch.Tensor) -> str | None:
    if ARCH != "gfx950":
        return f"the kernels are built for gfx950, this is {ARCH}"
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
