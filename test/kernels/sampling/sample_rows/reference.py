# SPDX-License-Identifier: Apache-2.0
"""Exponential race over the selected distribution, with the serving RNG."""

import torch


def draw(probs, rows, seed):
    def mix(x, key):
        x = x ^ key
        x = ((x ^ (x >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
        x = ((x ^ (x >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
        return x ^ (x >> 16)

    batch = torch.arange(len(probs), device=probs.device)
    key = mix((batch * 0x9E3779B9 + 0x7F4A7C15) & 0xFFFFFFFF, seed.long())
    token = torch.arange(probs.shape[-1], device=probs.device)
    bits = mix(token[None, :], key[:, None])
    u = (bits >> 8).clamp_min(1).float() / (1 << 24)
    return (probs[batch, rows] / -u.log2()).argmax(-1)
