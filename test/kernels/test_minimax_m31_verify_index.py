# SPDX-License-Identifier: Apache-2.0
"""``minimax_m31.verify_index`` against PyTorch on one GPU: exact page scores for uniform
queries and signed unit keys, with a partial last page after the first sweep."""

import pytest
import torch

pytest.importorskip("flydsl")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)

from sgl_amd_mono.minimax_m31.gfx950.verify_index import score_local  # noqa: E402

PAGES = 1600
# the lengths of one request, split over the GPU, or of two that run independently
LENGTHS = {"split": (1536 * 128 + 4,), "independent": (1536 * 128 + 4, 129)}


def reference(query, table, lengths):
    pages = torch.arange(table.shape[1], device=table.device)
    row_end = lengths[:, None, None] - 8 + torch.arange(8, device=table.device)[:, None]
    last = row_end // 128
    signs = 1 - 2 * table[:, None]
    dots = query.float().sum(-1).view(-1, 8, 1) * signs
    dots.masked_fill_(pages > last, -torch.inf)
    dots.masked_fill_(pages == last, 1e29)
    return torch.where(pages * 128 < lengths[:, None, None], dots, 0.0)


@pytest.mark.parametrize("lengths", LENGTHS.values(), ids=LENGTHS)
def test_matches_pytorch(lengths):
    n = len(lengths)
    seq = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    query = torch.arange(1, 8 * n + 1, device="cuda")[:, None].repeat(1, 128)
    query = query.to(torch.float8_e4m3fn)
    # packed E2M1 +1 and -1 with an E4M3 scale of one
    pages = torch.full((2, 9216), 0x38, dtype=torch.uint8, device="cuda")
    pages[0, :8192] = 0x22
    pages[1, :8192] = 0xAA
    table = torch.arange(n * PAGES, dtype=torch.int32, device="cuda").view(n, PAGES) % 2
    result = torch.zeros((1, 8 * n, PAGES), device="cuda")
    score_local(query, pages.view(2, 128, 72), result, table, seq, PAGES * 128)
    assert torch.equal(result.view(n, 8, PAGES), reference(query, table, seq))
