# SPDX-License-Identifier: Apache-2.0
"""Reference for a TP4 reduction followed by residual and Gemma RMSNorm."""


def reference(sign, residual, weight):
    import torch

    # Rank r submits ±2**r. Their sum and residual are exactly representable.
    x = sign * 15 + residual.float()
    norm = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)
    return (norm * (1 + weight.float())).bfloat16(), x.bfloat16()
