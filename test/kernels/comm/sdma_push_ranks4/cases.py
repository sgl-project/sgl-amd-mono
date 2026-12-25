# SPDX-License-Identifier: Apache-2.0
"""Four-rank SDMA copy and ready-signal handoff on a nondefault stream."""

WORLD_SIZE = 4
CASES = {"all_peers": False, "neighbor": True}


def check(case):
    import torch
    import torch.distributed as dist

    from sgl_amd_mono.minimax_m31.ops.comm.sdma_push_ranks4.transport import (
        RING,
        SdmaPush,
    )

    from .reference import expected

    group = dist.group.WORLD
    rank = dist.get_rank()
    width = 4096
    device = torch.device("cuda", torch.cuda.current_device())
    tx = SdmaPush(rank, group, device, [WORLD_SIZE * width])
    srcs = [(rank - 1) % 4] if case else [p for p in range(4) if p != rank]
    dests = [(rank + 1) % 4] if case else srcs
    stream = torch.cuda.Stream()
    snapshots = []
    with torch.cuda.stream(stream):
        tx.region(0).zero_()
        stream.synchronize()
        dist.barrier(group=group)
        for i in range(RING + 1):
            buf = torch.full(
                (width,), (4 * i + rank + 1) % 256, dtype=torch.uint8, device=device
            )
            copies = [(p, buf.data_ptr(), rank * width, width) for p in dests]
            seq = tx.push(0, copies, keep=(buf,))
            tx.wait(0, seq, peers=srcs if case else None)
            snapshots.append(tx.region(0).view(4, width).clone())
            # Ensure readers finished before peers overwrite the same slice.
            stream.synchronize()
            dist.barrier(group=group)
    tx.close()
    tx.close()
    for i, actual in enumerate(snapshots):
        torch.testing.assert_close(
            actual, expected(i, rank, srcs, width, device), rtol=0, atol=0
        )
