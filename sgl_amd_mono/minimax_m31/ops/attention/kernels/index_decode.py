# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/score_decode/kernel.py
"""NVFP4 page geometry and MFMA column reduction shared by local and TP scoring."""

from flydsl.expr import rocdl as _rocdl

from ...common.device import _as_f32, _bits, _maxf_nn
from .shared import _permlane_swap

CP_CH = 16  # consecutive blocks scored by a rank
WORLD = 4
BLK = 128  # tokens per block (one page)
D = 128  # index head dim
PAGE_CODES = BLK * D // 2  # [128 x 64 B] e2m1 codes, then [128 x 8 B] e4m3 group scales
PAGE_BYTES = PAGE_CODES + BLK * 8
MT = BLK // 16  # token tiles per page
SENTINEL_INIT = 1e30  # AITER's forced-selection scores (its top-k orders by them)
SENTINEL_LOCAL = 1e29
NT = 2  # buffer cache policy of the page loads


def _xlane_max4(x):
    """Max over lanes L, L^16, L^32, L^48, broadcast to every lane."""
    a, b = _permlane_swap(_rocdl.permlane32_swap, _bits(x), _bits(x))
    m = _bits(_maxf_nn(_as_f32(a), _as_f32(b)))
    a, b = _permlane_swap(_rocdl.permlane16_swap, m, m)
    return _maxf_nn(_as_f32(a), _as_f32(b))
