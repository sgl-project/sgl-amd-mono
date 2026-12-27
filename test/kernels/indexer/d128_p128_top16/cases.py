# SPDX-License-Identifier: Apache-2.0
"""Check local verification against padded scores, including exact ties."""

CASES = {
    "short_tail": (64, 9),
    "middle": (4096, 3073),
    "high_ties": (8192, 8191),
    "verify_lookahead": (8256, 8193),
    "last_page": (16384, 16384),
}


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.ops.attention.index_decode import select_local

    from .reference import select

    width, live = case
    scores = torch.zeros((1, 8, width), device="cuda")
    scores[0, 1] = torch.arange(width, device="cuda", dtype=torch.float32)
    scores[0, 2] = scores[0, 1].remainder(7)
    # Invalid padding must not displace any real block, even for a tie.
    scores[..., live:] = 1.0e6
    # The fifth query crosses onto a new page. Earlier queries must ignore it.
    boundary = 128 * (live - 1)
    lengths = torch.arange(boundary - 3, boundary + 5, dtype=torch.int32, device="cuda")
    actual = torch.full((1, 8, 16), -2, dtype=torch.int32, device="cuda")
    select_local(scores, lengths, actual)
    expected = torch.cat(
        [select(scores[:, :4], live - 1), select(scores[:, 4:], live)], dim=1
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
