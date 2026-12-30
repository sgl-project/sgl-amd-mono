# SPDX-License-Identifier: Apache-2.0
"""Prove the offline Quark permutations preserve every byte on the CPU."""

import torch

from sgl_amd_mono.minimax_m31.gfx950.stages import expert_common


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
