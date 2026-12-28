# SPDX-License-Identifier: Apache-2.0
"""MiniMax TP4 vocabulary projection with a block-scaled MXFP8 head."""

CASES = {"scale_bytes": None, "partial_tile": 7, "wide_tile": 193}


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.ops.gemm import draft_head as op

    from .reference import K, N, reference_mxfp8_gemm_n50016_k6144

    if case is None:
        # Every finite BF16 magnitude occurs as a block maximum, including
        # the tiny scale-byte-zero region and the largest finite input.
        from ..mxfp8.reference import quantize

        bits = torch.arange(176 * (K // 32), device="cuda") % 0x7F80
        x = bits.short().view(torch.bfloat16).repeat_interleave(32).view(-1, K)
        codes, scales = quantize(x)
        # Exercise the dense path and both index widths in the same process.
        # The final partial tile must zero all of its unused scale bytes.
        for dtype in (None, torch.int32, torch.int64):
            ids = None
            if dtype is not None:
                ids = torch.arange(17, dtype=dtype, device="cuda") * 13 % 173
            rows = x.size(0) if ids is None else ids.numel()
            tiles = (rows + 15) // 16
            q = torch.empty((rows, K), dtype=torch.uint8, device="cuda")
            s = torch.full((tiles, 12, 64), -1, dtype=torch.int32, device="cuda")
            op.quantize_k6144(x, q, s, ids)
            expected = codes.view(torch.uint8)
            assert torch.equal(q, expected if ids is None else expected[ids])
            padded = scales.new_zeros((tiles * 16, K // 32))
            padded[:rows] = scales if ids is None else scales[ids]
            packed = padded.view(tiles, 16, 12, 4, 4).permute(0, 2, 4, 1, 3)
            assert torch.equal(s.view(torch.uint8), packed.reshape(tiles, 12, 256))
        return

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
