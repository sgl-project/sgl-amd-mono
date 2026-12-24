# SPDX-License-Identifier: Apache-2.0
"""Logical weights and per-32 E8M0 scales before device-specific packing."""


def linear(x, weight, scale):
    import torch

    factors = torch.exp2(scale.float() - 127).repeat_interleave(32, dim=1)
    return (x.float() @ (weight.float() * factors).T).bfloat16()
