# SPDX-License-Identifier: Apache-2.0
"""TP4 selection boundaries and workspace sizing for gfx950."""

from sgl_amd_mono.minimax_m31.ops.attention.sparse_decode_gqa16_d128_p128_top16 import (
    m31_sparse_fp8 as fp8,
)
from sgl_amd_mono.minimax_m31.ops.attention.sparse_decode_gqa16_d128_p128_top16 import (
    m31_sparse_fused as fused,
)


def test_decode_splits():
    assert [fused.stock_chunks_for(rows) for rows in (32, 33, 64, 65, 128, 129)] == [
        8,
        4,
        4,
        2,
        2,
        1,
    ]


def test_tail_storage():
    for rows in range(257, 409):
        heavy, tpx, splits, grid = fp8._schedule(rows, 256, 8)
        if splits == 1:
            assert tpx == 0 and grid >= rows
        else:
            assert heavy == 256
            assert 2 <= splits <= 4
            assert rows <= heavy + 8 * tpx < rows + 8
            assert grid == heavy + 8 * tpx * splits
        assert fp8._schedule(rows, 256, 0) == (0, 0, 1, rows)
    assert fp8.maybe_alloc_fp8_scratch(409, None) is None
