# SPDX-License-Identifier: Apache-2.0
"""MiniMax draft head projections with reordered and repeated input rows."""

CASES = {
    "direct": 7,
    "transpose": 8,
    "padded_32": 25,
    "padded_64": 33,
    "padded_128": 65,
}


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.ops.gemm import vocab_project as op

    from .reference import K, N, bf16_gemm_reference, pack_rows_reference

    gen = torch.Generator(device="cuda").manual_seed(652)

    def rows(count):
        return torch.randint(
            -3, 4, (count, K), device="cuda", generator=gen, dtype=torch.int8
        ).bfloat16()

    x = rows(31)
    indices = torch.randint(len(x), (case,), generator=gen, device=x.device)
    indices[-1] = indices[0]
    expected_pack = pack_rows_reference(x, indices)
    packed = x.new_empty((op.padded_rows(case), K))
    op.pack_bf16_rows(x, indices, packed)
    torch.testing.assert_close(packed, expected_pack, atol=0, rtol=0)

    # Use a small FP64 reference while exercising the complete output width.
    pool = rows(257)
    ids = torch.randint(len(pool), (N,), generator=gen, device=x.device)
    expected = bf16_gemm_reference(expected_pack, pool, case).index_select(1, ids)
    out = x.new_empty((case, N))
    op.bf16_gemm_packed_rows(packed, pool.index_select(0, ids), case, out)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
