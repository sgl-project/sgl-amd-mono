# SPDX-License-Identifier: Apache-2.0
"""Check Quark input contracts and dispatch boundaries before kernel compilation."""

import pytest
import torch

from sgl_amd_mono.minimax_m31.ops.moe import h6144_i768_e128_top4 as moe
from sgl_amd_mono.minimax_m31.ops.moe.h6144_i768_e128_top4 import chain


def test_quark_input_layout():
    def tensor(*shape, dtype=torch.uint8):
        return torch.empty(shape, dtype=dtype, device="meta")

    fp8 = torch.float8_e4m3fn
    weights = (
        tensor(128, 1536, 3072),
        tensor(128, 1536, 192),
        tensor(128, 6144, 384),
        tensor(128, 6144, 24),
        tensor(1536, 6144, dtype=fp8),
        tensor(1536, 192),
        tensor(6144, 768, dtype=fp8),
        tensor(6144, 24),
    )
    assert moe.unsupported_reason(*weights) is None
    for idx in range(len(weights)):
        bad = list(weights)
        bad[idx] = bad[idx].transpose(0, 1)
        assert moe.unsupported_reason(*bad) is not None
    for swiglu in [(1.702, 7.0), (1.702, 7.0, 1.0, 1.0), (1.7, 7.0, 1.0)]:
        assert "SwiGLU" in moe.unsupported_reason(*weights, swiglu=swiglu)


@pytest.mark.parametrize(
    "n,name",
    [
        (1, "a4w4_small"),
        (768, "a4w4_small"),
        (769, "a4w4_bm128"),
        (2047, "a4w4_bm128"),
        (2048, "a4w4_bm128_router_quant"),
        (4096, "a4w4_bm128_router_quant"),
        (4097, "a4w4_router_quant"),
        (32768, "a4w4_router_quant"),
    ],
)
def test_moe_dispatch(n, name):
    assert chain.variant_for(n) == name


@pytest.mark.parametrize("n", [-1, 0, 87382])
def test_invalid_moe_dispatch(n):
    with pytest.raises(ValueError, match="token count"):
        chain.variant_for(n)
