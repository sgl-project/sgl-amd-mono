# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Paired MXFP8 projection and BF16 SwiGLU for the DSpark draft."""

import functools
import struct

import torch

from ...gfx950.launch import run_compiled
from ...gfx950.stages.draft_block import compile_mxfp8_gateup_swiglu_bf16

_kernel = functools.cache(compile_mxfp8_gateup_swiglu_bf16)


def mxfp8_gateup_swiglu_bf16(
    activation,
    activation_scale,
    weight,
    weight_scale,
    m,
    alpha=1.702,
    beta=1.0,
    limit=7.0,
):
    """Project the paired gate and up tiles from the preceding quantized norm."""
    assert 1 <= m <= 8
    assert (
        activation.shape == (16, 6144)
        and activation.element_size() == 1
        and activation.is_contiguous()
    )
    assert (
        weight.shape == (6144, 6144)
        and weight.element_size() == 1
        and weight.is_contiguous()
    )
    assert activation_scale.shape[0] >= 32 and activation_scale.shape[1] == 192
    out = torch.empty((m, 3072), device=activation.device, dtype=torch.bfloat16)
    u8 = lambda t: t.view(torch.uint8).view(-1)
    bits = lambda v: struct.unpack("<i", struct.pack("<f", v))[0]
    run_compiled(
        _kernel(),
        u8(activation),
        u8(weight),
        u8(out),
        u8(activation_scale),
        u8(weight_scale),
        m,
        activation_scale.numel(),
        bits(alpha),
        bits(beta),
        bits(limit),
        torch.cuda.current_stream(),
    )
    return out
