# SPDX-License-Identifier: Apache-2.0
"""MiniMax TP4 vocabulary projection with a block-scaled MXFP8 head."""

CASES = {"partial_tile": 7, "wide_tile": 193}


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.ops.gemm import mxfp8_n50016_k6144 as op

    from .reference import K, N, reference_mxfp8_gemm_n50016_k6144

    gen = torch.Generator(device="cuda").manual_seed(403)

    def rows(count):
        # Vary scale independently in each group of 32. The resulting dot
        # products are small integers, exactly representable in FP32.
        values = torch.randint(
            -3, 4, (count, K // 32, 32), device="cuda", generator=gen, dtype=torch.int8
        )
        shift = torch.randint(
            3, (count, K // 32, 1), device="cuda", generator=gen, dtype=torch.int8
        )
        return (values << shift).view(count, K).bfloat16()

    x = rows(case)
    pool = rows(257)
    ids = torch.randint(len(pool), (N,), generator=gen, device=x.device)
    packed = op.pack_mxfp8_weight(pool.index_select(0, ids))
    expected = reference_mxfp8_gemm_n50016_k6144(x, pool).index_select(1, ids)
    actual = op.mxfp8_gemm_n50016_k6144(x, packed)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
