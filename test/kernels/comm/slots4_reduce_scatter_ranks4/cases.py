# SPDX-License-Identifier: Apache-2.0
"""Replay both four-slot push sizes with changed inputs on every rank."""

WORLD_SIZE = 4
CASES = {"local_shared": (128, 4096)}


def check(sizes):
    import torch
    import torch.distributed as dist

    from sgl_amd_mono.minimax_m31.ops.comm.pull_slots4_host import (
        SlotsReduceScatterComm,
    )

    from .reference import check_row

    rank = dist.get_rank()
    dev = torch.device("cuda", rank)
    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
        comm = SlotsReduceScatterComm(rank, dist.group.WORLD, dev, max(sizes))
        try:
            comm.warm_up()
            for n in sizes:
                slots = torch.empty((n, 4, 6144), dtype=torch.bfloat16, device=dev)
                for dst, slab in enumerate(slots.chunk(WORLD_SIZE)):
                    slab.fill_(2 ** (rank + dst) / 4)
                local = slots.new_full((n // WORLD_SIZE, 6144), rank + 1)
                residual = torch.full_like(local, 2)
                weight = slots.new_zeros((6144,))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs = comm.slots4_only_reduce_scatter_add_rmsnorm_mxfp8(
                        slots, local, residual, weight, 1e-6
                    )
                graph.replay()
                check_row(outputs, rank, 1)
                slots.neg_()
                graph.replay()
                check_row(outputs, rank, -1)
        finally:
            comm.close()
