# SPDX-License-Identifier: Apache-2.0
"""Both local DSpark schedules, including a partial page after the first sweep."""

CASES = {"split": (1536 * 128 + 4,), "independent": (1536 * 128 + 4, 129)}


def check(lengths):
    import torch

    from sgl_amd_mono.minimax_m31.ops.attention.index_decode import score_local

    from .reference import scores

    n, width = len(lengths), 1600
    seq = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    query = torch.arange(1, 8 * n + 1, device="cuda")[:, None].repeat(1, 128)
    query = query.to(torch.float8_e4m3fn)
    # Packed E2M1 +1 and -1 with an E4M3 scale of one.
    pages = torch.full((2, 9216), 0x38, dtype=torch.uint8, device="cuda")
    pages[0, :8192] = 0x22
    pages[1, :8192] = 0xAA
    table = torch.arange(n * width, dtype=torch.int32, device="cuda").view(n, width) % 2
    result = torch.zeros((1, 8 * n, width), device="cuda")
    score_local(query, pages.view(2, 128, 72), result, table, seq, width * 128)
    torch.testing.assert_close(
        result.view(n, 8, width), scores(query, table, seq), rtol=0, atol=0
    )
