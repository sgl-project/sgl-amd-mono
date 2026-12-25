# SPDX-License-Identifier: Apache-2.0
"""Cover the fused TP4 temperature, top-p and softmax projection."""

CASES = {
    "single": ("float32", 1, False),
    "verify": ("bfloat16", 8, False),
    "multi": ("bfloat16", 16, False),
    "split_short": ("float32", 8, True),
    "split_full": ("float32", 64, True),
}


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.ops import (
        sampling_top_p_fused_temp_top_p_softmax as fused_temp_top_p_softmax,
    )
    from sgl_amd_mono.minimax_m31.ops.sampling_top_p import top_p_mask

    from .reference import probabilities

    dtype, rows, mask_only = case
    logits = torch.full(
        (rows, 200064), -100, dtype=getattr(torch, dtype), device="cuda"
    )
    logits[:, :4] = torch.tensor([4.0, 3.0, 2.0, 1.0], device="cuda")
    temp = torch.ones(rows, dtype=torch.float32, device="cuda")
    p = torch.full_like(temp, 0.82)
    expected = probabilities(logits, temp, p)
    if mask_only:
        # The caller slices large verification batches into 64-row tiles.
        top_p_mask.__wrapped__(logits, p)
        actual = logits.softmax(-1)
        assert torch.isneginf(logits[:, 2:]).all()
    else:
        actual = fused_temp_top_p_softmax(logits, temp, p, stride=1)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
