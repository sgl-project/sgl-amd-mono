# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun --standalone --nproc-per-node=4 test/kernels/test_m31_op_concat.py."""

import os

import torch
import torch.distributed as dist


def main():
    from sgl_amd_mono.ops.gemm.minimax_m31.bf16.concat_n1536_k30720 import comm, host

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo")
    try:
        # Every rank contributes one distinct 1536-column shard per tap.
        # The five sparse unit terms keep the projected sum exact in bf16.
        rows = torch.arange(1536, device="cuda")
        w = torch.zeros((1536, 30720), dtype=torch.bfloat16, device="cuda")
        for t in range(5):
            w[rows, t * 6144 + rank * 1536 + rows] = 1
        packed = host.pack_weight(w)
        gen = torch.Generator(device="cuda").manual_seed(119)
        for fuse in (True, False):
            op = comm.ConcatLinearComm(packed, rank, dist.group.WORLD, fuse_reduce=fuse)
            try:
                for m in (7, 65, 257, 7, 2048, 1):
                    taps = tuple(
                        torch.randint(
                            -5, 6, (m, 6144), device="cuda", generator=gen
                        ).bfloat16()
                        for _ in range(5)
                    )
                    result = op(taps, torch.empty_like(taps[0]))
                    torch.testing.assert_close(result, sum(taps), atol=0, rtol=0)
            finally:
                op.close()
                op.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
