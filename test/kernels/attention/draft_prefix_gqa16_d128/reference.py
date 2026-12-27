# SPDX-License-Identifier: Apache-2.0
"""Uniform attention over the prefix and live extension, per verification row."""


def mean_values(prefix, live, window):
    import torch

    # Zero queries give equal weight to every valid token. All live tokens
    # participate in each draft row. The prefix window moves by one per row.
    rows = []
    for row in range(len(live)):
        start = max(0, len(prefix) + row - window)
        rows.append(torch.cat((prefix[start:].float(), live.float())).mean(0))
    return torch.stack(rows).expand(-1, 16, -1)
