# SPDX-License-Identifier: Apache-2.0
"""Project five DSpark hidden states into one local BF16 output, without concatenating them."""

from collections.abc import Sequence

import torch
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from sgl_amd_mono.common.operators import Prepared, lookup

from ...gfx950.tables import CONCAT, HIDDEN, OUT, TAPS, Tile
from .kernels.concat_linear import build_gemm, build_sum

K = TAPS * HIDDEN
WEIGHT_SHAPE = OUT, K
MAX_ROWS = CONCAT[-1].last


def _check_weight(w: torch.Tensor) -> str | None:
    if tuple(w.shape) != WEIGHT_SHAPE or w.dtype != torch.bfloat16:
        return f"expected bf16 weight {WEIGHT_SHAPE}, got {w.dtype} {tuple(w.shape)}"
    if w.device.type not in ("cuda", "meta"):
        return "expected a device weight"
    return None


def _packed_view(w: torch.Tensor) -> torch.Tensor:
    """One packed weight panel gives each MFMA lane eight consecutive values."""
    return w.reshape(OUT // 16, 16, K // 32, 4, 8).transpose(1, 2).transpose(2, 3)


def _check_output(
    taps: Sequence[torch.Tensor], out: torch.Tensor, width: int
) -> str | None:
    rows = taps[0].size(0)
    if out.shape != (rows, width) or out.dtype != torch.bfloat16:
        return f"out is {tuple(out.shape)}, expected bf16 {(rows, width)}"
    if out.device != taps[0].device or not out.is_contiguous():
        return f"expected contiguous output on {taps[0].device}"
    if not rows or out.is_meta:
        return None

    # Check every tap before writing the first chunk. Rows can be padded, so
    # test the last row starting before the output ends, including its offset.
    start = out.data_ptr()
    end = start + out.nbytes
    itemsize = out.element_size()
    for i, tap in enumerate(taps):
        base = tap.data_ptr()
        pitch = tap.stride(0) * itemsize
        last = min(rows - 1, (end - 1 - base) // pitch)
        if last >= 0 and base + last * pitch + HIDDEN * itemsize > start:
            return f"out overlaps tap {i}"
    return None


class ConcatLinear(Prepared):
    """Compute cat(taps, -1) @ weight.T, accumulating in FP32 in split order."""

    def __init__(self, weight: torch.Tensor):
        self._packed = _packed_view(weight).contiguous().view(OUT, K)

    def reload(self, weight: torch.Tensor) -> None:
        """Refresh graph-visible storage without replacing its address."""
        if reason := _check_weight(weight):
            raise ValueError(reason)
        if weight.device != self._packed.device:
            raise ValueError("weight device changed during reload")
        panel = _packed_view(weight)
        self._packed.view_as(panel).copy_(panel)

    def blocker(
        self, taps: Sequence[torch.Tensor], out: torch.Tensor | None = None
    ) -> str | None:
        if len(taps) != TAPS:
            return f"received {len(taps)} taps, expected {TAPS}"
        if taps[0].ndim != 2:
            return "tap 0 must have two dimensions"
        rows = taps[0].size(0)
        device = self._packed.device
        for i, tap in enumerate(taps):
            if (
                tap.shape != (rows, HIDDEN)
                or tap.dtype != torch.bfloat16
                or tap.device != device
            ):
                return f"tap {i} must be a bf16 matrix of shape {(rows, HIDDEN)} on {device}"
            stride = tap.stride(0)
            if (
                tap.stride(1) != 1
                or stride < HIDDEN
                or stride % 8
                or stride * min(rows, MAX_ROWS) >= 2**31
            ):
                return f"unsupported tap {i} strides {tap.stride()}"
        return _check_output(taps, out, OUT) if out is not None else None

    def _partials(self, tile: Tile, taps: Sequence[torch.Tensor]) -> torch.Tensor:
        """Expose FP32 panels to the optional fused peer gather."""
        rows = taps[0].size(0)
        parts = self._packed.new_empty((tile.splits, rows, OUT), dtype=torch.float32)
        _run_compiled(
            build_gemm(tile),
            self._packed.data_ptr(),
            parts.data_ptr(),
            rows,
            *(v for x in taps for v in (x.data_ptr(), x.stride(0))),
            torch.cuda.current_stream(),
        )
        return parts

    def _run(self, tile: Tile, taps: Sequence[torch.Tensor], out: torch.Tensor) -> None:
        parts = self._partials(tile, taps)
        _run_compiled(
            build_sum(tile.splits),
            parts.data_ptr(),
            out.data_ptr(),
            out.size(0),
            torch.cuda.current_stream(),
        )

    def warm_up(self) -> None:
        taps = [self._packed.new_zeros((1, HIDDEN))] * TAPS
        out = self._packed.new_empty((1, OUT))
        for row in CONCAT:
            self._run(row.config, taps, out)

    def __call__(
        self, taps: Sequence[torch.Tensor], out: torch.Tensor | None = None
    ) -> torch.Tensor:
        if reason := self.blocker(taps, out):
            raise ValueError(reason)
        n = taps[0].size(0)
        if out is None:
            out = self._packed.new_empty((n, OUT))
        if 0 < n <= MAX_ROWS:
            self._run(lookup(CONCAT, n).config, taps, out)
        else:
            for i in range(0, n, MAX_ROWS):
                part = slice(i, i + MAX_ROWS)
                tile = lookup(CONCAT, min(MAX_ROWS, n - i)).config
                self._run(tile, [x[part] for x in taps], out[part])
        return out
