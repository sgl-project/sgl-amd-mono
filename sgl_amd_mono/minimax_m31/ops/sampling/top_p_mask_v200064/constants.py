# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Fixed dimensions and tiling of the M3.1 sampling kernels."""

V, F, ROUNDS = 200064, 8, 5
SPLIT_MAX_BATCH = 64


def splits_for(rows: int, vocab: int = V, num_cu: int = 256) -> int:
    """``_topp_split_count``: slices per row."""
    s = 1
    while s < 32 and (s * 2 * rows <= num_cu or s * 2 * 7168 <= vocab):
        s *= 2
    return s


TILE, CHUNK = 8192, 4096
TILES = -(-V // TILE)
ITERS = 18
