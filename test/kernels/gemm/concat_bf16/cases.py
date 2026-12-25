# SPDX-License-Identifier: Apache-2.0
"""Four TP ranks own disjoint columns of each identity block."""

WORLD_SIZE = 4
CASES = {"reuse_and_wrap": (7, 65, 257, 7, 2048, 1)}


def check(case):
    import torch
    import torch.distributed as dist

    from sgl_amd_mono.minimax_m31.ops import comm_concat as comm
    from sgl_amd_mono.minimax_m31.ops import gemm_concat as host

    from .reference import project

    rank = dist.get_rank()
    rows = torch.arange(1536, device="cuda")
    w = torch.zeros((1536, 30720), dtype=torch.bfloat16, device="cuda")
    for t in range(5):
        w[rows, t * 6144 + rank * 1536 + rows] = 1
    packed = host.pack_weight(w)
    gen = torch.Generator(device="cuda").manual_seed(119)
    for fuse in (True, False):
        op = comm.ConcatLinearComm(packed, rank, dist.group.WORLD, fuse_reduce=fuse)
        try:
            for m in case:
                taps = tuple(
                    torch.randint(
                        -5, 6, (m, 6144), device="cuda", generator=gen
                    ).bfloat16()
                    for _ in range(5)
                )
                result = op(taps, torch.empty_like(taps[0]))
                torch.testing.assert_close(result, project(taps), atol=0, rtol=0)
        finally:
            op.close()
            op.close()
