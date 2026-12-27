# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""NVFP4 index page geometry and score buffer padding."""

BLK = 128
D = 128
TOPK = 16


def score_width(max_seq_len: int) -> int:
    """Pad the score axis to a power of two of 64-page strips."""
    tokens_per_strip = BLK * 64
    strips = (max(1, max_seq_len) + tokens_per_strip - 1) // tokens_per_strip
    return 64 << (strips - 1).bit_length()
