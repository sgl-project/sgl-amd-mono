# SPDX-License-Identifier: Apache-2.0
"""Each input row holds 50,016 logits per rank or seven drafted token IDs."""


def row(rank, variant, device):
    import torch

    if variant == "logits":
        return torch.cat(
            [
                torch.full(
                    (1, 50016), 10 * p + rank, device=device, dtype=torch.bfloat16
                )
                for p in range(4)
            ],
            dim=1,
        )
    return torch.tensor(
        [[100 * p + rank] * 7 for p in range(4)], device=device, dtype=torch.long
    )
