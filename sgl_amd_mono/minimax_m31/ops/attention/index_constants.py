# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Switches of the indexer at their served defaults; tests monkeypatch them."""

# the prefill scorer (``score_prefill.kernel``) writes each row's scores 16 blocks (64 B) at a time from LDS; False
# stores every 4-block group as it completes, the same scores byte for byte
INDEX_SCORE_STAGED = True


BLK = 128
D = 128
TOPK = 16


def score_width(max_seq_len: int) -> int:
    """Pad the score axis to a power of two of 64-page strips."""
    tokens_per_strip = BLK * 64
    strips = (max(1, max_seq_len) + tokens_per_strip - 1) // tokens_per_strip
    return 64 << (strips - 1).bit_length()
