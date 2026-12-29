# SPDX-License-Identifier: Apache-2.0
"""Check both sequence domains through capture, collective reset and reuse."""

WORLD_SIZE = 4
CASES = {"owner_logits": "logits", "draft_ids": "tokens", "verify": "decisions"}


def check(case):
    import torch
    import torch.distributed as dist

    from sgl_amd_mono.minimax_m31.ops.comm.tokens import DecisionGather, I64C7AllGather
    from sgl_amd_mono.minimax_m31.ops.comm.verify_exchange import RowAllToAll

    from .reference import row

    rank = dist.get_rank()
    device = torch.device("cuda", torch.cuda.current_device())
    group = dist.group.WORLD
    if case == "decisions":
        # Two active owners, two empty ranks. The result must outlive a later exchange.
        comm = DecisionGather(rank, group, device)
        try:
            src = torch.tensor([1, 0], device=device)
            lengths = torch.tensor(
                [rank] if rank < 2 else [], dtype=torch.int32, device=device
            )
            bonus = lengths.long() + 100
            accepted, ids, trim = comm(lengths, bonus, src, 1)
            bonus.add_(10)
            _, updated, _ = comm(lengths, bonus, src, 1)
            torch.testing.assert_close(accepted, src.int())
            torch.testing.assert_close(ids, src + 100)
            torch.testing.assert_close(updated, src + 110)
            torch.testing.assert_close(trim, torch.zeros_like(accepted))
        finally:
            comm.close()
        return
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
