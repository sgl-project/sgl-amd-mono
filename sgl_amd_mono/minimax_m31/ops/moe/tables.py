# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/moe/mxfp4_h6144_i768_e128_top4/chain.py
"""Row ranges of the MXFP4 experts, their router and the MXFP8 shared expert. Plain data, no device imports."""

from sgl_amd_mono.common.operators import Rows, lookup

H, I, E, TOPK = 6144, 768, 128, 4

_AMDK = "amd-kernels 3b70bbe, gfx950, inherited"
_MOVED = "boundary moved from amd-kernels 3b70bbe, measurement not recorded"

SMALL_MAX = 768
# one Quark-even MXFP4 activation quant at every row count
EXPERTS = (
    Rows(1, SMALL_MAX, "a4w4_small", _MOVED),
    Rows(SMALL_MAX + 1, 2047, "a4w4_bm128", _MOVED),
    Rows(2048, 4096, "a4w4_bm128_router_quant", _AMDK),
    Rows(4097, 87381, "a4w4_router_quant", _AMDK),
)
# fused router + quant from here, every call site: routing prep -3.7..-8.6 us at 1025-2047, +1.0..+4.5 at 513-1024
ROUTER_QUANT_FROM = 1025

# where the input quant joins the router launch: 1 appended, 2 prepended
ROUTER_QUANT = (
    Rows(58, 64, 1, "router + top-k + sort chain -0.042..-0.053 us"),
    Rows(65, 128, 2, _AMDK),
    Rows(193, 256, 1, _AMDK),
)

# the MXFP4 + MXFP8 input quant in one launch on these rows (the same bits as two)
SHARED_DUAL_QUANT = (
    Rows(1, 1024, "both", _AMDK),
    Rows(4032, 4096, "reduced", "wins only when the slots are summed"),
    Rows(7425, 8192, "both", _AMDK),
    Rows(10240, 11264, "both", _MOVED),
    Rows(13568, 32768, "both", _AMDK),
)

# (gate / up tile, down tile) of the shared expert's own launches
SHARED_DENSE = (
    Rows(96, 512, ((2, 2), (2, 2)), _AMDK),
    Rows(513, 1024, ((2, 4), (4, 4)), _AMDK),
    Rows(1025, 87381, ((4, 4), (4, 4)), _AMDK),
)


def variant_for(rows: int) -> str:
    row = lookup(EXPERTS, rows)
    if row is None:
        raise ValueError(f"unsupported token count {rows}")
    return row.config


def router_quant_placement(rows: int) -> int:
    """0 (the quant stays in the top-k launch), 1 appended, 2 prepended."""
    row = lookup(ROUTER_QUANT, rows)
    return row.config if row else 0
