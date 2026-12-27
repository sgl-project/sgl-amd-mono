# SPDX-License-Identifier: Apache-2.0
"""Match score order, resolving exact ties by descending block index."""


def select(scores, live):
    import torch

    valid = scores[..., :live]
    reversed_ids = valid.flip(-1).argsort(descending=True, stable=True)[..., :16]
    chosen = (live - 1 - reversed_ids).int()
    return torch.nn.functional.pad(chosen, (0, 16 - chosen.shape[-1]), value=-1)
