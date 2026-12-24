# SPDX-License-Identifier: Apache-2.0
"""MiniMax TP4 vocabulary projection with a shuffled BF16 head."""

CASES = {"partial_tile": 7, "wide_tile": 193}


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.ops.gemm import bf16_n50016_k6144 as op

    from .reference import K, N, bf16_gemm_n50016_k6144_reference

    gen = torch.Generator(device="cuda").manual_seed(184)

    def rows(count):
        return torch.randint(
            -3, 4, (count, K), device="cuda", generator=gen, dtype=torch.int8
        ).bfloat16()

    # Reuse an irregular set of rows across the full shard to keep the FP64
    # reference small. The integer-valued inputs also sum exactly in FP32.
    x = rows(case)
    pool = rows(257)
    ids = torch.randint(len(pool), (N,), generator=gen, device=x.device)
    packed = op.shuffle_weight(pool.index_select(0, ids))
    expected = bf16_gemm_n50016_k6144_reference(x, pool).index_select(1, ids)

    # Compile only the selected tile instead of all serving warmup shapes.
    actual = op.bf16_gemm_n50016_k6144.__wrapped__(x, packed, shuffled=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
