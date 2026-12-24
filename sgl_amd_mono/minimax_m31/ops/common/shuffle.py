# SPDX-License-Identifier: Apache-2.0
"""Pack MXFP8 weights and E8M0 scales in the layouts read by gfx950 MFMA."""

import torch


def shuffle_weight(x: torch.Tensor, layout: tuple[int, int] = (16, 16)) -> torch.Tensor:
    """Tile 16 output rows together, keeping each lane's 16 input bytes contiguous."""
    if layout != (16, 16) or x.element_size() != 1:
        raise ValueError("expected 16x16 MXFP8 weight tiles")
    n, k = x.shape
    if n % 16 or k % 32:
        raise ValueError(f"cannot pack a {n}x{k} matrix into 16x32 tiles")
    out = x.view(n // 16, 16, k // 16, 16).transpose(1, 2).contiguous().view_as(x)
    out.is_shuffled = True
    out.aiter_shuffle_layout = layout
    out.aiter_shuffle_is_guinterleave = False
    return out


def shuffle_scale(
    src: torch.Tensor,
    experts_cnt: int | None = None,
    is_guinterleave: bool = False,
    gate_up: bool = False,
) -> torch.Tensor:
    """Pack E8M0 exponents for a 32-row by 8-block MFMA scale tile.

    Dense tiles pad to 256 rows. For interleaved gate and up projections the
    low bit of each tile address selects the projection within the expert.
    """
    if src is None or src.dtype == torch.float32:
        return src
    if src.ndim != 2 or src.element_size() != 1:
        raise ValueError("expected a matrix of E8M0 exponents")
    rows, cols = src.shape
    stride = (cols + 7) // 8 * 8
    if is_guinterleave:
        if not experts_cnt or experts_cnt < 1 or rows % (32 * experts_cnt):
            raise ValueError("expected a whole number of 32-row tiles per expert")
        padded = rows
    else:
        padded = (rows + 255) // 256 * 256
        experts_cnt = 1
    if (padded, stride) != (rows, cols):
        # E8M0 encodes 2**0 with exponent 127.
        scale = src.new_empty((padded, stride))
        scale.view(torch.uint8).fill_(127)
        scale[:rows, :cols] = src
        src = scale
    tiles = padded // (32 * experts_cnt)
    if gate_up:
        view = src.view(experts_cnt, 2, tiles, 16, stride // 8, 2, 4)
        packed = view.permute(0, 2, 4, 6, 3, 5, 1)
    else:
        view = src.view(experts_cnt, tiles, 2, 16, stride // 8, 2, 4)
        packed = view.permute(0, 1, 4, 6, 3, 5, 2)
    out = packed.contiguous().view_as(src)
    if is_guinterleave:
        out.gate_up_interleave = gate_up
    return out


def shuffle_scale_a16w4(
    src: torch.Tensor, experts_cnt: int, gate_up: bool
) -> torch.Tensor:
    return shuffle_scale(src, experts_cnt, is_guinterleave=True, gate_up=gate_up)


def e8m0_shuffle(scale: torch.Tensor) -> torch.Tensor:
    return shuffle_scale(scale)
