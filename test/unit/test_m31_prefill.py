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


def test_supported_head_layouts():
    supports = host.supports_nvfp4_sparse_prefill
    assert supports(16, 1, 128, 16, 128)
    assert supports(64, 4, 128, 16, 128)
    for layout in (
        (32, 2, 128, 16, 128),
        (64, 1, 128, 16, 128),
        (64, 4, 64, 16, 128),
        (64, 4, 128, 8, 128),
        (64, 4, 128, 16, 64),
    ):
        assert not supports(*layout)


def test_warm_up_reaches_every_tile():
    tiles = {host._walk, host._two, host._shared, host._three, host._four}
    for heads in (1, 4):
        sizes = host.warm_sizes((heads, False, True, 0))
        assert {host._variant(n * heads) for n in sizes} == tiles
