# SPDX-License-Identifier: Apache-2.0
"""Logical weights and per-32 E8M0 scales before device-specific packing."""


def linear(x, weight, scale):
    import torch

    # Per-32 E8M0 scaling precedes round-to-nearest-even to E4M3.
    # Ignore the storage shuffle and multiply in logical K order.
    blocks = x.float().reshape(x.shape[0], -1, 32)
    peak = blocks.abs().amax(dim=-1, keepdim=True)
    exponent = torch.ceil(torch.log2(peak / 448)).clamp(-127, 127)
    step = torch.where(peak == 0, 1, torch.exp2(exponent))
    rounded = (blocks / step).to(torch.float8_e4m3fn).float() * step
    factors = torch.exp2(scale.float() - 127).repeat_interleave(32, dim=1)
    return (rounded.reshape_as(x) @ (weight.float() * factors).T).bfloat16()
