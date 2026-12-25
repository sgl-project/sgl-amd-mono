# SPDX-License-Identifier: Apache-2.0
"""Check both sequence domains through capture, collective reset and reuse."""

WORLD_SIZE = 4
CASES = {"owner_logits": "logits", "draft_ids": "tokens"}


def check(case):
    import torch
    import torch.distributed as dist

    from sgl_amd_mono.minimax_m31.ops.comm.all_gather_c7_ranks4 import I64C7AllGather
    from sgl_amd_mono.minimax_m31.ops.comm.all_to_all_n50016_ranks4 import RowAllToAll

    from .reference import row

    rank = dist.get_rank()
    device = torch.device("cuda", torch.cuda.current_device())
    group = dist.group.WORLD
    expected = row(rank, case, device)
    out = torch.empty_like(expected)
    if case == "logits":
        x = (
            (torch.arange(4, device=device) + rank * 10)
            .bfloat16()[:, None]
            .expand(4, 50016)
            .contiguous()
        )
        counts = torch.ones(4, device=device, dtype=torch.int32)
        comm = RowAllToAll(rank, group, device, max_rows=4)
        args = (x, counts, out)
    else:
        x = (
            (torch.arange(4, device=device) + 100 * rank)[:, None]
            .expand(4, 7)
            .contiguous()
        )
        src = torch.arange(4, device=device) * 4 + rank
        comm = I64C7AllGather(rank, group, device)
        args = (x, src, 4, out)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        comm(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            comm(*args)
        comm.reset_after_capture()
        observed = []
        for _ in range(5):
            graph.replay()
            observed.append(out.clone())
            x.add_(1)
    comm.close()
    comm.close()
    for step, actual in enumerate(observed):
        torch.testing.assert_close(actual, expected + step, atol=0, rtol=0)
