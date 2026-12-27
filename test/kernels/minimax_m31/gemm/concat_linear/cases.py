# SPDX-License-Identifier: Apache-2.0
"""Small integers: every partial sum is exact in fp32, so any summation order must give
the reference's bits."""

import torch

from sgl_amd_mono.minimax_m31.ops.gemm import concat_linear as op

from .reference import concat_linear

# both sides of every schedule boundary, then a call that has to be split
EDGES = sorted({r for e in op.SCHEDULE for r in (e.first, e.last)})
CASES = {f"rows{m}": m for m in (*EDGES, op.MAX_ROWS + 17)}


def _integers(shape, bound, gen):
    x = torch.randint(-bound, bound + 1, shape, device="cuda", generator=gen)
    return x.to(torch.bfloat16)


def check(rows):
    gen = torch.Generator(device="cuda").manual_seed(rows)
    weight = _integers(op.WEIGHT_SHAPE, 3, gen)
    # each tap is a slice of a wider tensor, and the rows past it hold NaN
    wide = [_integers((rows + 1, op.HIDDEN + 8), 3, gen) for _ in range(op.TAPS)]
    for x in wide:
        x[rows:] = float("nan")
    taps = [x[:rows, : op.HIDDEN] for x in wide]
    guard = torch.full((rows + 2, op.OUT), 7.0, dtype=torch.bfloat16, device="cuda")

    linear = op.prepare_concat_linear(weight)
    assert not isinstance(linear, str), linear
    assert linear.blocker(taps, guard[1:-1]) is None
    linear(taps, out=guard[1:-1])
    assert torch.equal(guard[1:-1], concat_linear(taps, weight))
    assert (guard[0] == 7).all() and (guard[-1] == 7).all(), "wrote outside out"

    # new weights reach a captured graph through the same storage
    out = torch.empty_like(guard[1:-1])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        linear(taps, out=out)
    weight = _integers(op.WEIGHT_SHAPE, 3, gen)
    linear.reload(weight)
    graph.replay()
    assert torch.equal(out, concat_linear(taps, weight))
