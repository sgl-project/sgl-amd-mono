# SPDX-License-Identifier: Apache-2.0
"""Top-four MoE routing and replay on gfx950."""

CASES = {"decode": 7, "router_quant": 96, "bm128": 1024, "prefill": 4097}


def _weights(MoeWeights, SharedWeights, torch):
    def packed(value, *shape):
        return torch.full(shape, value, dtype=torch.uint8, device="cuda")

    gate = torch.zeros((128, 6144), device="cuda")
    bias = torch.arange(128, device="cuda", dtype=torch.float32)
    # E2M1 nibble 0x2 and E4M3 byte 0x38 both encode +1.
    shared = SharedWeights.from_row_major(
        packed(0x38, 1536, 6144),
        packed(115, 1536, 192),
        packed(0x38, 6144, 768),
        packed(115, 6144, 24),
    )
    return MoeWeights.from_row_major(
        gate,
        bias,
        packed(0x22, 128, 1536, 3072),
        packed(115, 128, 1536, 192),
        packed(0x22, 128, 6144, 384),
        packed(115, 128, 6144, 24),
        shared=shared,
    )


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.gfx950 import experts
    from sgl_amd_mono.minimax_m31.gfx950.experts import SharedWeights

    from . import reference

    weights = _weights(experts.MoeWeights, SharedWeights, torch)
    x = torch.ones((case, 6144), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        wt, ids = experts.route(x, weights)
        expected, selected = reference.route(
            x, weights.router_weight, weights.correction_bias
        )
        warm = experts.mxfp4_moe(x, weights)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = experts.mxfp4_moe(x, weights)
        graph.replay()
        nonzero = actual.clone()
        x.zero_()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(
        ids.sort(dim=1).values, selected.sort(dim=1).values, atol=0, rtol=0
    )
    torch.testing.assert_close(wt, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        warm, torch.full_like(warm, reference.constant_output()), atol=0, rtol=0
    )
    torch.testing.assert_close(nonzero, warm, atol=0, rtol=0)
    assert not actual.count_nonzero()
