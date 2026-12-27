# SPDX-License-Identifier: Apache-2.0
"""Small logical embedding table with distinct BF16 rows and columns."""


def table(device):
    import torch

    rows = torch.arange(32, device=device)[:, None]
    cols = torch.arange(6144, device=device)
    return ((31 * rows + cols) % 257 - 128).bfloat16()
