# SPDX-License-Identifier: Apache-2.0
"""The right answer in plain PyTorch. Does not import the package."""

import torch


def concat_linear(taps, weight):
    """Exact in float64, then rounded once to bf16."""
    x = torch.cat([t.double() for t in taps], dim=-1)
    return (x @ weight.double().T).to(torch.bfloat16)
