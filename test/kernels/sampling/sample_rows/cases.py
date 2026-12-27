# SPDX-License-Identifier: Apache-2.0
"""Replaying the same graph must pick up new row indices and random bits."""

CASES = {"broadcast": (3, True), "per_request": (17, False)}


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.ops.sampling import sample_rows

    from .reference import draw

    n, broadcast = case
    op = sample_rows.prepare(torch.device("cuda", torch.cuda.current_device()))
    op.warm_up()
    probs = torch.zeros(n, 8, 200064, device="cuda")
    probs[:, :, ::197] = 1
    probs[:, 7, :] = 0
    probs[:, 7, -1] = 1
    indices = torch.arange(1 if broadcast else n, device="cuda") % 8
    rows = indices.expand(n)
    seed = torch.zeros(1, dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = op(probs, rows, seed)
    for key in (0, 12345, 2**31 - 1):
        seed.fill_(key)
        indices.add_(7).remainder_(8)
        graph.replay()
        torch.testing.assert_close(got, draw(probs, rows, seed), rtol=0, atol=0)
