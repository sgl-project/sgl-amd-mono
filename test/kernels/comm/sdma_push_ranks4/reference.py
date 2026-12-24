# SPDX-License-Identifier: Apache-2.0
"""Expected source rank and generation in a region of per-rank slices."""


def expected(step, rank, peers, width, device):
    import torch

    out = torch.zeros((4, width), dtype=torch.uint8, device=device)
    for peer in peers:
        if peer != rank:
            out[peer].fill_((step * 4 + peer + 1) % 256)
    return out
