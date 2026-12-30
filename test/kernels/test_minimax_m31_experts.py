# SPDX-License-Identifier: Apache-2.0
"""``minimax_m31.experts`` against PyTorch on one GPU: top-four routing, and the output
of experts whose weights are all one, which has a closed form."""

import math

import pytest
import torch

pytest.importorskip("flydsl")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)

from sgl_amd_mono.minimax_m31.gfx950 import experts  # noqa: E402

ROWS = {"decode": 7, "router_quant": 96, "bm128": 1024, "prefill": 4097}


def reference_route(x, gate, bias):
    logits = (x.float() @ gate.T).sigmoid()
    selected = (logits + bias).topk(4, dim=-1).indices
    weights = torch.gather(logits, 1, selected)
    return weights * 2 / weights.sum(dim=1, keepdim=True), selected.to(torch.int32)


def reference_output():
    """The value of every output element for an input of ones.

    Every expert's two positive unit projections use exponent -12. The routed path sums
    four equal experts scaled to 2, and the shared path adds a third copy. Quantizing the
    SwiGLU product to MXFP4 and MXFP8 is the only lossy operation."""
    gate = 6144 * 2**-12
    swiglu = gate / (1 + math.exp(-1.702 * gate)) * (1 + gate)

    def scaled_round(values):
        # normalize the maximum to a representable E2M1 or E4M3 binade
        scale = 2 ** (
            math.floor(math.log2(swiglu)) - math.floor(math.log2(max(values)))
        )
        return scale * min(values, key=lambda x: abs(x - swiglu / scale))

    e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    e4m3 = [
        (1 + i / 8) * 2**k for k in range(-6, 9) for i in range(8) if (k, i) != (8, 7)
    ]
    return (2 * scaled_round(e2m1) + scaled_round(e4m3)) * 768 * 2**-12


def _weights():
    def packed(value, *shape):
        return torch.full(shape, value, dtype=torch.uint8, device="cuda")

    # E2M1 nibble 0x2 and E4M3 byte 0x38 both encode +1.
    shared = experts.SharedWeights.from_row_major(
        packed(0x38, 1536, 6144),
        packed(115, 1536, 192),
        packed(0x38, 6144, 768),
        packed(115, 6144, 24),
    )
    return experts.MoeWeights.from_row_major(
        torch.zeros((128, 6144), device="cuda"),
        torch.arange(128, device="cuda", dtype=torch.float32),
        packed(0x22, 128, 1536, 3072),
        packed(115, 128, 1536, 192),
        packed(0x22, 128, 6144, 384),
        packed(115, 128, 6144, 24),
        shared=shared,
    )


@pytest.mark.parametrize("rows", ROWS.values(), ids=ROWS)
def test_matches_pytorch(rows):
    weights = _weights()
    x = torch.ones((rows, 6144), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        wt, ids = experts.route(x, weights)
        expected, selected = reference_route(
            x, weights.router_weight, weights.correction_bias
        )
        eager = experts.mxfp4_moe(x, weights)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = experts.mxfp4_moe(x, weights)
        graph.replay()
        replayed = out.clone()
        x.zero_()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(ids.sort(dim=1).values, selected.sort(dim=1).values)
    torch.testing.assert_close(wt, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        eager, torch.full_like(eager, reference_output()), atol=0, rtol=0
    )
    assert torch.equal(replayed, eager)
    assert not out.count_nonzero()
