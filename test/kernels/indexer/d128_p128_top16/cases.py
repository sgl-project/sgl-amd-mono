# SPDX-License-Identifier: Apache-2.0
"""Run the single-launch block selector over padded M3.1 scores."""

CASES = {"short_tail": (64, 9), "middle": (4096, 3073), "high_ties": (16384, 8257)}


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.ops.attention.kernels import (
        index_topk_wide_top16 as m31_wide_top16,
    )

    from .reference import select

    width, live = case
    scores = torch.zeros((1, 3, width), device="cuda")
    scores[0, 1] = torch.arange(width, device="cuda", dtype=torch.float32)
    scores[0, 2] = scores[0, 1].remainder(7)
    # Invalid padding must not displace any real block, even for a tie.
    scores[..., live:] = 1.0e6
    # Rank-owned scoring writes each 64-block group as four 16-column
    # strips. Physical slot (i % 4) * 16 + i // 4 holds logical score i.
    packed = scores.view(1, 3, -1, 16, 4).transpose(-1, -2).reshape_as(scores)
    lengths = torch.full((3,), 128 * live, dtype=torch.int32, device="cuda")
    actual = torch.full((1, 3, 16), -2, dtype=torch.int32, device="cuda")
    kernel = m31_wide_top16.compile_top16_adaptive("adapt_c1_c4_c8")
    m31_wide_top16.run_wide_top16(kernel, packed, actual, lengths, width)
    torch.testing.assert_close(actual, select(scores, live), rtol=0, atol=0)
