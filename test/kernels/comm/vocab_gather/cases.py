# SPDX-License-Identifier: Apache-2.0
"""Check peer shard boundaries and changed token IDs on graph replay."""

WORLD_SIZE = 4
CASES = {"shard_boundaries": (0, 7, 8, 15, 16, 23, 24, 31, 8)}


def check(case):
    import torch
    import torch.distributed as dist

    from sgl_amd_mono.minimax_m31.ops.comm import prepare_vocab_gather

    from .reference import table

    weight = table("cuda")
    local = weight.chunk(WORLD_SIZE)[dist.get_rank()].clone()
    gather = prepare_vocab_gather(dist.group.WORLD, local)
    assert not isinstance(gather, str), gather
    try:
        gather.warm_up()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for dtype in (torch.int32, torch.int64):
                ids = torch.tensor(case, dtype=dtype, device="cuda")
                assert torch.equal(gather(ids), weight[ids])
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    result = gather(ids)
                ids.copy_(ids.flip(0))
                graph.replay()
                assert torch.equal(result, weight[ids])
    finally:
        gather.close()
