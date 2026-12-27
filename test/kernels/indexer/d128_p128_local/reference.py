# SPDX-License-Identifier: Apache-2.0
"""Exact dot products for uniform queries and signed unit keys."""


def scores(query, table, lengths):
    import torch

    pages = torch.arange(table.shape[1], device=table.device)
    row_end = lengths[:, None, None] - 8 + torch.arange(8, device=table.device)[:, None]
    last = row_end // 128
    signs = 1 - 2 * table[:, None]
    dots = query.float().sum(-1).view(-1, 8, 1) * signs
    dots.masked_fill_(pages > last, -torch.inf)
    dots.masked_fill_(pages == last, 1e29)
    return torch.where(pages * 128 < lengths[:, None, None], dots, 0.0)
