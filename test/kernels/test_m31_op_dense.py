# SPDX-License-Identifier: Apache-2.0
"""Exercise dense, split-K and shape-specific QKV and output projections on gfx950."""

import pytest
import torch

from sgl_amd_mono.minimax_m31.ops.gemm.common import gemm


@pytest.mark.parametrize(
    "m,n,k",
    [
        (7, 2560, 6144),
        (49, 6144, 2048),
        (3073, 2560, 6144),
        (513, 6144, 8192),
        (4096, 6144, 8192),
    ],
)
def test_mxfp8_projection_and_replay(m, n, k):
    pytest.importorskip("flydsl")
    if not torch.cuda.is_available() or "gfx950" not in getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", ""
    ):
        pytest.skip("requires gfx950")

    # Powers of two eliminate quantization error and keep every partial sum
    # exactly representable in fp32, even if split-K reorders the reduction.
    gen = torch.Generator(device="cuda").manual_seed(109)

    def signs(*shape):
        return (
            torch.randint(0, 2, shape, generator=gen, device="cuda", dtype=torch.int8)
            .mul_(2)
            .sub_(1)
        )

    x = signs(m, k).bfloat16()
    w = signs(n, k)
    scale = torch.randint(
        127, 129, (n, k // 32), generator=gen, device="cuda", dtype=torch.uint8
    )
    weight, exponents = gemm.preshuffle_mxfp8_weight(w.to(torch.float8_e4m3fn), scale)
    ref = w.float() * torch.exp2(scale.float() - 127).repeat_interleave(32, dim=1)
    expected = (x.float() @ ref.T).bfloat16()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        got = gemm.mxfp8_linear(x, weight, exponents)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            replayed = gemm.mxfp8_linear(x, weight, exponents)
        x.neg_()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(got, expected, atol=0, rtol=0)
    torch.testing.assert_close(replayed, -expected, atol=0, rtol=0)
