# SPDX-License-Identifier: Apache-2.0
"""Logical MXFP8 projection, independent of the kernel's weight and scale layouts."""

import torch


def quantize(x):
    """Round BF16 blocks of 32 to E4M3FN with one E8M0 byte per block.

    The scale exponent rises just above 1.75 times a power of two. Byte
    zero is preserved in storage but the conversion uses a normal divisor.
    """
    x = x.bfloat16()
    blocks = x.reshape(x.shape[0], -1, 32)
    peak = (blocks.view(torch.int16).int() & 0x7FFF).amax(dim=-1)
    byte = ((peak >> 7) - 8 + ((peak & 127) > 96)).clamp_min(0)
    divisor = (byte.clamp_min(1) << 23).view(torch.float32)
    codes = (blocks.float() / divisor.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return codes.reshape_as(x), byte.byte()


def dequantize(codes, scale):
    factors = (scale.int() << 23).view(torch.float32)
    blocks = codes.float().reshape(codes.shape[0], -1, 32)
    return (blocks * factors.unsqueeze(-1)).reshape_as(codes)


def linear(x, weight, scale):
    """Accumulate the logical product in FP32 and round the output to BF16."""
    return (dequantize(*quantize(x)) @ dequantize(weight, scale).T).bfloat16()
