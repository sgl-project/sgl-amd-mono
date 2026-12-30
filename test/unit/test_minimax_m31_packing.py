# SPDX-License-Identifier: Apache-2.0
"""Checkpoint weights keep every byte through the packed layouts."""

import pytest
import torch

from sgl_amd_mono.minimax_m31.ops import expert_common
from sgl_amd_mono.minimax_m31.ops.packing import (
    e8m0_shuffle,
    shuffle_scale_a16w4,
    shuffle_weight,
)


def test_mxfp8_weight_tile_bytes():
    weight = torch.randint(
        256, (48, 96), generator=torch.Generator().manual_seed(7), dtype=torch.uint8
    )
    packed = shuffle_weight(weight)
    r, c = torch.arange(48)[:, None], torch.arange(96)[None, :]
    offsets = r // 16 * 16 * 96 + c // 16 * 256 + r % 16 * 16 + c % 16
    torch.testing.assert_close(packed.flatten()[offsets], weight, rtol=0, atol=0)
    assert packed.is_shuffled
    with pytest.raises(ValueError, match="16x32"):
        shuffle_weight(weight[:, :48])


@pytest.mark.parametrize("experts,gate_up", [(0, False), (2, False), (2, True)])
def test_e8m0_lane_addresses_and_neutral_padding(experts, gate_up):
    rows, cols = (259 if not experts else 256), 13
    raw = torch.randint(
        256, (rows, cols), generator=torch.Generator().manual_seed(4), dtype=torch.uint8
    )
    packed = (
        shuffle_scale_a16w4(raw, experts, gate_up) if experts else e8m0_shuffle(raw)
    )
    height = rows if experts else 512
    assert packed.shape == (height, 16)
    r, c = torch.arange(height)[:, None], torch.arange(16)[None, :]
    if gate_up:
        # Each expert has 64 gate rows followed by the 64 matching up rows.
        tile = r // 128 * 4 + (r % 64) // 16
        half = (r // 64) % 2
    else:
        tile, half = r // 32, (r // 16) % 2
    offsets = (
        (tile * 2 + c // 8) * 256 + c % 4 * 64 + r % 16 * 4 + (c // 4) % 2 * 2 + half
    )
    expected = torch.full((height, 16), 127, dtype=torch.uint8)
    expected[:rows, :cols] = raw
    torch.testing.assert_close(packed.flatten()[offsets], expected, rtol=0, atol=0)


def test_mxfp4_interleaves_separate_gate_up_rows():
    source = torch.arange(2 * 64 * 256).byte().view(2, 64, 256)
    source += torch.arange(128, dtype=torch.uint8).view(2, 64, 1)
    gate_up = expert_common.w13_layout(source)
    assert gate_up.shape == (2, 2, 2, 4, 4, 16, 16) and gate_up.is_contiguous()
    for i, half in enumerate(source.chunk(2, dim=1)):
        rows = gate_up[:, :, i].permute(0, 1, 4, 2, 3, 5).reshape_as(half)
        assert torch.equal(rows, half)
    down = expert_common.w2_layout(source)
    assert down.shape == (2, 4, 4, 4, 16, 16) and down.is_contiguous()
    assert torch.equal(down.permute(0, 1, 4, 2, 3, 5).reshape_as(source), source)


def test_router_line_layout_preserves_every_element():
    source = torch.arange(128 * 6144, dtype=torch.float32).view(128, 6144)
    lines = expert_common.router_line_layout(source)
    assert lines.shape == (192, 8, 2, 4, 16, 4) and lines.is_contiguous()
    assert torch.equal(lines.permute(1, 4, 0, 3, 2, 5).reshape_as(source), source)
