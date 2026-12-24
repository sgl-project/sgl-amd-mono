# SPDX-License-Identifier: Apache-2.0
"""Cover the fused TP4 temperature, top-p and softmax projection."""

CASES = {"single": "float32", "verify": "bfloat16"}


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.ops.sampling.top_p_mask_v200064 import (
        fused_temp_top_p_softmax,
    )

    from .reference import probabilities

    rows = 1 if case == "float32" else 8
    logits = torch.full((rows, 200064), -100, dtype=getattr(torch, case), device="cuda")
    logits[:, :4] = torch.tensor([4.0, 3.0, 2.0, 1.0], device="cuda")
    temp = torch.ones(rows, dtype=torch.float32, device="cuda")
    p = torch.full_like(temp, 0.82)
    expected = probabilities(logits, temp, p)
    actual = fused_temp_top_p_softmax(logits, temp, p, stride=1)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
