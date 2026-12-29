# SPDX-License-Identifier: Apache-2.0
"""Independent threshold calculation on the small finite logit prefix."""


def probabilities(logits, temp, p):
    import torch

    values = logits.float() / temp[:, None]
    # Input logits are already sorted. Keep the first value crossing p.
    before = torch.nn.functional.pad(values.softmax(-1).cumsum(-1)[:, :-1], (1, 0))
    return values.masked_fill(before >= p[:, None], -torch.inf).softmax(-1)
