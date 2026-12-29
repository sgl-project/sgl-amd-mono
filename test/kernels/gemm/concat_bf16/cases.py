# SPDX-License-Identifier: Apache-2.0
"""Four TP ranks own disjoint columns of each identity block."""

WORLD_SIZE = 4
CASES = {"reuse_and_wrap": (7, 65, 257, 7, 2048, 2057, 1)}


def check(case):
    import torch
    import torch.distributed as dist

    from sgl_amd_mono.minimax_m31.ops import concat_linear
    from sgl_amd_mono.minimax_m31.ops.comm import concat_gather as comm
    from sgl_amd_mono.minimax_m31.ops.comm.kernels.concat import compile_reduce_gather

    from .reference import project

    rank = dist.get_rank()
    rows = torch.arange(1536, device="cuda")
    w = torch.zeros((1536, 30720), dtype=torch.bfloat16, device="cuda")
    for t in range(5):
        w[rows, t * 6144 + rank * 1536 + rows] = 1
    local = concat_linear.prepare(w)
    gen = torch.Generator(device="cuda").manual_seed(119)
    op = comm.prepare(local, rank, dist.group.WORLD)
    try:
        op.warm_up()
        builders = (concat_linear.build_gemm, compile_reduce_gather)
        misses = [f.cache_info().misses for f in builders]
        edges = sorted(
            {n for row in concat_linear.SCHEDULE for n in (row.first, row.last)}
        )
        for m in (*case, *edges):
            taps = tuple(
                torch.randint(-5, 6, (m, 6144), device="cuda", generator=gen).bfloat16()
                for _ in range(5)
            )
            assert op.blocker(taps, taps[-1]) == "out overlaps tap 4"
            result = op(taps, torch.empty_like(taps[0]))
            torch.testing.assert_close(result, project(taps), atol=0, rtol=0)
        assert [f.cache_info().misses for f in builders] == misses
    finally:
        op.close()
        op.close()
