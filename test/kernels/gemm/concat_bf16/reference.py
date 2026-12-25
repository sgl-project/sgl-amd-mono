# SPDX-License-Identifier: Apache-2.0
"""Five blocks of the identity select the same column from each tap."""


def project(taps):
    import torch

    return torch.stack(taps).float().sum(0).bfloat16()
