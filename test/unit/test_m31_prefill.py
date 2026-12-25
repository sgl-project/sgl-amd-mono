# SPDX-License-Identifier: Apache-2.0
"""Preserve the query tile boundaries of the gfx950 dispatch table."""

from sgl_amd_mono.minimax_m31.ops.attention.sparse_prefill_gqa16_d128_p128_top16 import (
    host,
)


def test_prefill_tile_boundaries():
    for first, last, expected in (
        (1, 256, host._walk),
        (257, 512, host._two),
        (513, 1025, host._shared),
        (1026, 1536, host._three),
        (1537, 32768, host._four),
    ):
        assert host._variant(first) is expected
        assert host._variant(last) is expected
