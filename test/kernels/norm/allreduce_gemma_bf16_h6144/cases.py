# SPDX-License-Identifier: Apache-2.0
"""Exercise eager staging followed by graph input exchange and replay."""

CASES = {"oneshot": 7, "staged": 257}
WORLD_SIZE = 4


def check(case):
    import torch
    import torch.distributed as dist

    from sgl_amd_mono.minimax_m31.ops.norm.allreduce_gemma_bf16_h6144 import (
        Bf16ArNormComm,
    )

    from .reference import reference

    group = dist.group.WORLD
    rank = dist.get_rank()
    device = torch.device("cuda", torch.cuda.current_device())
    x = torch.full((case, 6144), 1 << rank, dtype=torch.bfloat16, device=device)
    weight = torch.full((6144,), 0.25, dtype=x.dtype, device=device)
    residual = torch.ones_like(x)
    comm = Bf16ArNormComm(rank, group, device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        eager = comm.ar_add_rmsnorm(x, residual, weight)
        graph = torch.cuda.CUDAGraph()
        with comm.capture(), torch.cuda.graph(graph, stream=stream):
            out = comm.ar_add_rmsnorm(x, residual, weight)
        graph.replay()
        positive = tuple(t.clone() for t in out)
        x.neg_()
        graph.replay()
    comm.close()
    comm.close()
    expected = reference(1, residual, weight)
    torch.testing.assert_close(eager, expected, atol=0, rtol=0)
    torch.testing.assert_close(positive, expected, atol=0, rtol=0)
    torch.testing.assert_close(out, reference(-1, residual, weight), atol=0, rtol=0)
