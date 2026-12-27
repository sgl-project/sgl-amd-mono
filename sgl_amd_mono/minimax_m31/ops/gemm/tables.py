# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MXFP8 schedules for local (N, K) and the M actually presented to the kernel.

The same gfx950 selection is legal for graph capture and eager execution.
The four input paths are distinct. A tiled producer may use the decode rows.
Row-major codes may not. A deferred QKV reduction can choose a different
split from the standalone projection. No online search runs in serving.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from sgl_amd_mono.common.operators import Rows, gap
from sgl_amd_mono.common.operators import lookup as lookup_rows

if TYPE_CHECKING:
    import torch

FOURWAVE_GRID_MAX = 256
DECODE_KERNEL = "decode"


class Key(NamedTuple):
    n: int
    k: int
    x: str = "bf16"
    arch: str = "gfx950"
    weight: str = "mfma_packed"
    mode: str = "graph"


@dataclass(frozen=True)
class Config:
    tile_m: int
    tile_n: int
    tile_k: int
    waves_per_eu: int
    xcd_swizzle: int
    split_k: int
    kernel: str = "aiter"
    waves_m: int = 0
    waves_n: int = 0
    # decode kernel only: W steps / A blocks in flight ahead of the MFMAs
    la_w: int = 0
    la_a: int = 0
    min_m: int = 0
    w_cm: int | None = None


def _inherited(first: int, last: int, config: Config) -> Rows:
    return Rows(first, last, config, "mono 2c266983, gfx950, inherited")


# AITER denotes the bundled schedule derived from ROCm/aiter, not a call
# to an external package. Ranges below are inclusive after padding.
# fmt: off
_BF16_1280_6144 = (
    _inherited(1, 16, Config(32, 64, 128, 0, 0, 24)),
    _inherited(17, 64, Config(64, 64, 128, 0, 0, 24)),
    _inherited(65, 80, Config(16, 64, 128, 0, 0, 8, "decode", 1, 0, min_m=65, w_cm=0)),
    _inherited(81, 128, Config(32, 32, 128, 0, 0, 8, "decode", 1, 0, w_cm=0)),
    _inherited(129, 192, Config(48, 64, 128, 0, 0, 6, "decode", 1, 0, w_cm=0)),
    _inherited(193, 256, Config(48, 64, 128, 0, 0, 4, "decode", 1, 0, w_cm=0)),
    _inherited(257, 512, Config(80, 32, 128, 0, 0, 1, "decode", 1, 0, w_cm=0)),
    _inherited(513, 1024, Config(176, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(1025, 2048, Config(32, 128, 128, 2, 4, 1)),
    _inherited(2049, 32768, Config(128, 256, 128, 2, 4, 1)),
)

_ROW_MAJOR_1280_6144 = (
    _inherited(1, 16, Config(32, 64, 128, 0, 0, 24)),
    _inherited(17, 64, Config(64, 64, 128, 0, 0, 24)),
    _inherited(65, 128, Config(64, 64, 128, 0, 0, 8)),
    _inherited(129, 192, Config(64, 64, 128, 0, 0, 6)),
    _inherited(193, 256, Config(64, 64, 128, 0, 0, 4)),
    _inherited(257, 1024, Config(128, 128, 128, 2, 4, 1)),
    _inherited(1025, 2048, Config(32, 128, 128, 2, 4, 1)),
    _inherited(2049, 32768, Config(128, 256, 128, 2, 4, 1)),
)

_BF16_1536_6144 = (
    _inherited(1, 4, Config(4, 16, 128, 0, 0, 1, "decode_fq", 3, 0)),
    _inherited(5, 8, Config(8, 16, 128, 0, 0, 1, "decode_fq", 3, 0, la_w=4, la_a=2)),
    _inherited(9, 16, Config(16, 32, 128, 0, 0, 3, "decode_fq", 2, 0, la_w=3, la_a=4)),
    _inherited(17, 32, Config(16, 16, 128, 0, 0, 1, "decode", 3, 0, la_w=16, la_a=4)),
    _inherited(33, 64, Config(16, 16, 128, 0, 0, 1, "decode", 1, 0, w_cm=0)),
    _inherited(65, 80, Config(16, 32, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(81, 96, Config(32, 16, 128, 0, 0, 1, "decode", 1, 0, w_cm=0)),
    _inherited(97, 128, Config(16, 32, 128, 0, 0, 1, "decode", 1, 0, w_cm=0)),
    _inherited(129, 192, Config(32, 32, 128, 0, 0, 1, "decode", 1, 0, w_cm=0)),
    _inherited(193, 256, Config(64, 32, 128, 0, 0, 1, "decode", 4, 0, la_w=12, la_a=6, w_cm=0)),
    _inherited(257, 1024, Config(128, 128, 256, 0, 0, 2)),
    _inherited(1025, 4096, Config(128, 128, 256, 0, 0, 1)),
    _inherited(4097, 8192, Config(128, 128, 128, 0, 0, 1)),
    _inherited(8193, 10240, Config(128, 256, 128, 2, 4, 1)),
    _inherited(10241, 14336, Config(128, 128, 128, 2, 4, 1)),
    _inherited(14337, 20480, Config(128, 256, 128, 2, 4, 1)),
    _inherited(20481, 22528, Config(128, 128, 128, 2, 4, 1)),
    _inherited(22529, 32768, Config(128, 256, 128, 2, 4, 1)),
)

_ROW_MAJOR_1536_6144 = (
    _inherited(1, 16, Config(32, 64, 256, 2, 0, 8)),
    _inherited(17, 256, Config(64, 64, 256, 0, 0, 4)),
    _inherited(257, 1024, Config(128, 128, 256, 0, 0, 2)),
    _inherited(1025, 4096, Config(128, 128, 256, 0, 0, 1)),
    _inherited(4097, 8192, Config(128, 128, 128, 0, 0, 1)),
    _inherited(8193, 10240, Config(128, 256, 128, 2, 4, 1)),
    _inherited(10241, 14336, Config(128, 128, 128, 2, 4, 1)),
    _inherited(14337, 20480, Config(128, 256, 128, 2, 4, 1)),
    _inherited(20481, 22528, Config(128, 128, 128, 2, 4, 1)),
    _inherited(22529, 32768, Config(128, 256, 128, 2, 4, 1)),
)

_BF16_2304_6144 = (
    _inherited(1, 8, Config(8, 16, 128, 0, 0, 1, "decode_fq", 3, 0)),
    _inherited(9, 16, Config(8, 32, 128, 0, 0, 1, "decode_fq", 2, 0)),
    _inherited(17, 32, Config(8, 48, 128, 0, 0, 1, "decode_fq", 3, 0)),
    _inherited(33, 96, Config(32, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(97, 112, Config(32, 32, 128, 0, 0, 1, "decode", 2, 0, w_cm=0)),
    _inherited(113, 160, Config(32, 48, 128, 0, 0, 1, "decode", 2, 0)),
    _inherited(161, 192, Config(64, 32, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(193, 224, Config(80, 32, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(225, 320, Config(64, 48, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(321, 384, Config(128, 32, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(385, 448, Config(64, 64, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(449, 512, Config(128, 48, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(513, 768, Config(128, 128, 256, 2, 4, 1)),
    _inherited(769, 896, Config(32, 128, 256, 2, 4, 1, min_m=769)),
    _inherited(897, 1024, Config(128, 128, 256, 2, 4, 1)),
    _inherited(1025, 8192, Config(128, 128, 256, 0, 0, 1)),
    _inherited(8193, 8224, Config(128, 256, 128, 2, 4, 1)),
    _inherited(8225, 10240, Config(128, 128, 256, 0, 0, 1)),
    _inherited(10241, 14336, Config(128, 256, 128, 0, 0, 1)),
    _inherited(14337, 16384, Config(128, 256, 128, 2, 4, 1)),
    _inherited(16385, 32768, Config(128, 256, 128, 0, 0, 1)),
)

_ROW_MAJOR_2304_6144 = (
    _inherited(1, 16, Config(32, 64, 128, 0, 0, 12)),
    _inherited(17, 256, Config(64, 64, 256, 0, 0, 4)),
    _inherited(257, 768, Config(128, 128, 256, 2, 4, 1)),
    _inherited(769, 896, Config(32, 128, 256, 2, 4, 1, min_m=769)),
    _inherited(897, 1024, Config(128, 128, 256, 2, 4, 1)),
    _inherited(1025, 8192, Config(128, 128, 256, 0, 0, 1)),
    _inherited(8193, 8224, Config(128, 256, 128, 2, 4, 1)),
    _inherited(8225, 10240, Config(128, 128, 256, 0, 0, 1)),
    _inherited(10241, 14336, Config(128, 256, 128, 0, 0, 1)),
    _inherited(14337, 16384, Config(128, 256, 128, 2, 4, 1)),
    _inherited(16385, 32768, Config(128, 256, 128, 0, 0, 1)),
)

_BF16_2560_6144 = (
    _inherited(1, 4, Config(4, 16, 128, 0, 0, 1, "decode_fq", 3, 0, la_w=8, la_a=2)),
    _inherited(5, 8, Config(8, 16, 128, 0, 0, 1, "decode_fq", 2, 0, la_w=8, la_a=4)),
    _inherited(9, 16, Config(16, 16, 128, 0, 0, 1, "decode", 4, 0, la_w=11, la_a=11)),
    _inherited(17, 32, Config(32, 32, 128, 0, 0, 3, "decode", 1, 0)),
    _inherited(33, 64, Config(32, 64, 128, 0, 0, 3, "decode", 1, 0)),
    _inherited(65, 96, Config(32, 32, 128, 0, 0, 1, "decode", 2, 0)),
    _inherited(97, 128, Config(64, 32, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(129, 192, Config(64, 32, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(193, 288, Config(96, 32, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(289, 384, Config(64, 64, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(385, 512, Config(64, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(513, 576, Config(96, 64, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(577, 640, Config(80, 80, 128, 0, 0, 1, "decode", 4, 0, w_cm=0)),
    _inherited(641, 768, Config(96, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(769, 896, Config(112, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(897, 1024, Config(128, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(1025, 1152, Config(144, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(1153, 1280, Config(160, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(1281, 1408, Config(176, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(1409, 1536, Config(192, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(1537, 2048, Config(128, 160, 128, 1, 1, 1, "rect_n2560_k6144", 2, 2)),
    _inherited(2049, 3072, Config(128, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(3073, 4800, Config(192, 256, 128, 1, 1, 1, "prefill_n2560_k6144_192x256", 2, 2)),
    _inherited(4801, 12288, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(12289, 32768, Config(256, 256, 128, 1, 1, 1, "4wave", 2, 2)),
)

_ROW_MAJOR_2560_6144 = (
    _inherited(1, 4, Config(32, 64, 128, 0, 0, 12)),
    _inherited(5, 16, Config(32, 32, 256, 0, 0, 4)),
    _inherited(17, 64, Config(64, 64, 256, 0, 0, 4)),
    _inherited(65, 128, Config(64, 64, 256, 0, 0, 6)),
    _inherited(129, 192, Config(64, 64, 256, 2, 4, 4)),
    _inherited(193, 256, Config(64, 64, 256, 2, 4, 3)),
    _inherited(257, 384, Config(128, 64, 256, 2, 4, 4)),
    _inherited(385, 512, Config(128, 64, 256, 2, 4, 3)),
    _inherited(513, 768, Config(128, 64, 256, 2, 4, 2)),
    _inherited(769, 1024, Config(128, 64, 256, 2, 4, 1)),
    _inherited(1025, 1536, Config(128, 128, 128, 0, 0, 1)),
    _inherited(1537, 2048, Config(128, 160, 128, 1, 1, 1, "rect_n2560_k6144", 2, 2)),
    _inherited(2049, 3072, Config(128, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(3073, 4800, Config(192, 256, 128, 1, 1, 1, "prefill_n2560_k6144_192x256", 2, 2)),
    _inherited(4801, 12288, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(12289, 32768, Config(256, 256, 128, 1, 1, 1, "4wave", 2, 2)),
)

_PREQUANT_2560_6144 = (
    _inherited(1, 4, Config(4, 16, 128, 0, 0, 1, "decode_fq", 3, 0, la_w=8, la_a=2)),
    _inherited(5, 8, Config(8, 16, 128, 0, 0, 1, "decode_fq", 2, 0, la_w=8, la_a=4)),
    _inherited(9, 16, Config(16, 16, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(17, 32, Config(32, 32, 128, 0, 0, 3, "decode", 1, 0)),
    _inherited(33, 64, Config(32, 64, 128, 0, 0, 3, "decode", 1, 0)),
    _inherited(65, 96, Config(32, 32, 128, 0, 0, 1, "decode", 2, 0)),
    _inherited(97, 128, Config(64, 32, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(129, 192, Config(64, 32, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(193, 288, Config(96, 32, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(289, 384, Config(64, 64, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(385, 512, Config(64, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(513, 576, Config(96, 64, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(577, 640, Config(80, 80, 128, 0, 0, 1, "decode", 4, 0, w_cm=0)),
    _inherited(641, 768, Config(96, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(769, 896, Config(112, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(897, 1024, Config(128, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(1025, 1152, Config(144, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(1153, 1280, Config(160, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(1281, 1408, Config(176, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(1409, 1536, Config(192, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(1537, 2048, Config(128, 160, 128, 1, 1, 1, "rect_n2560_k6144", 2, 2)),
    _inherited(2049, 3072, Config(128, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(3073, 4800, Config(192, 256, 128, 1, 1, 1, "prefill_n2560_k6144_192x256", 2, 2)),
    _inherited(4801, 12288, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(12289, 32768, Config(256, 256, 128, 1, 1, 1, "4wave", 2, 2)),
)

_DEFERRED_2560_6144 = (
    _inherited(1, 16, Config(16, 32, 128, 0, 0, 3, "decode", 1, 0)),
    _inherited(17, 32, Config(32, 32, 128, 0, 0, 3, "decode", 1, 0)),
    _inherited(33, 48, Config(48, 32, 128, 0, 0, 3, "decode", 1, 0)),
    _inherited(49, 64, Config(64, 32, 128, 0, 0, 3, "decode", 1, 0)),
    _inherited(65, 80, Config(80, 32, 128, 0, 0, 3, "decode", 1, 0)),
    _inherited(81, 96, Config(48, 64, 128, 0, 0, 3, "decode", 1, 0)),
    _inherited(97, 128, Config(64, 64, 128, 0, 0, 3, "decode", 1, 0)),
    _inherited(129, 144, Config(48, 64, 128, 0, 0, 2, "decode", 3, 0)),
    _inherited(145, 192, Config(64, 64, 128, 0, 0, 2, "decode", 3, 0)),
    _inherited(193, 256, Config(64, 80, 128, 0, 0, 2, "decode", 4, 0, w_cm=0)),
    _inherited(257, 288, Config(96, 64, 128, 0, 0, 2, "decode", 4, 0, w_cm=0)),
    _inherited(289, 384, Config(64, 64, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(385, 512, Config(64, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(513, 576, Config(96, 64, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(577, 640, Config(80, 80, 128, 0, 0, 1, "decode", 4, 0, w_cm=0)),
    _inherited(641, 768, Config(96, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(769, 896, Config(112, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(897, 1024, Config(128, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(1025, 1152, Config(144, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(1153, 1280, Config(160, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(1281, 1408, Config(176, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(1409, 1536, Config(192, 80, 128, 0, 0, 1, "decode", 3, 0, w_cm=0)),
    _inherited(1537, 2048, Config(128, 160, 128, 1, 1, 1, "rect_n2560_k6144", 2, 2)),
    _inherited(2049, 3072, Config(128, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(3073, 4800, Config(192, 256, 128, 1, 1, 1, "prefill_n2560_k6144_192x256", 2, 2)),
    _inherited(4801, 12288, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(12289, 32768, Config(256, 256, 128, 1, 1, 1, "4wave", 2, 2)),
)

_BF16_6144_768 = (
    _inherited(1, 8, Config(8, 32, 128, 0, 0, 1, "decode_fq", 3, 0)),
    _inherited(9, 32, Config(16, 48, 128, 0, 0, 1, "decode_fq", 3, 0)),
    _inherited(33, 64, Config(16, 96, 128, 0, 0, 1, "decode_fq", 3, 0)),
    _inherited(65, 80, Config(16, 64, 128, 0, 0, 1, "decode_fq", 1, 0)),
    _inherited(81, 128, Config(32, 96, 128, 0, 0, 1, "decode_fq", 3, 0)),
    _inherited(129, 160, Config(32, 64, 128, 0, 0, 1, "decode_fq", 3, 0)),
    _inherited(161, 192, Config(48, 64, 128, 0, 0, 1, "decode", 1, 0, w_cm=0)),
    _inherited(193, 256, Config(64, 96, 128, 0, 0, 1, "decode_fq", 3, 0)),
    _inherited(257, 1024, Config(128, 128, 256, 2, 4, 1)),
    _inherited(1025, 8192, Config(128, 128, 256, 0, 0, 1)),
    _inherited(8193, 32768, Config(128, 128, 256, 2, 4, 1)),
)

_ROW_MAJOR_6144_768 = (
    _inherited(1, 16, Config(32, 16, 128, 0, 0, 1)),
    _inherited(17, 64, Config(64, 128, 256, 0, 0, 1)),
    _inherited(65, 1024, Config(128, 128, 256, 2, 4, 1)),
    _inherited(1025, 8192, Config(128, 128, 256, 0, 0, 1)),
    _inherited(8193, 32768, Config(128, 128, 256, 2, 4, 1)),
)

# The o_proj tables. Two kernels cover one range each: 128x192 for 513-1024 rows, 256x192 for 3329-3968.
_BF16_6144_2048 = (
    _inherited(1, 8, Config(8, 32, 128, 0, 0, 1, "decode_fq", 2, 0)),
    _inherited(9, 16, Config(16, 32, 128, 0, 0, 1, "decode_fq", 2, 0)),
    _inherited(17, 32, Config(16, 64, 128, 0, 0, 1, "decode_fq", 2, 0)),
    _inherited(33, 48, Config(48, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(49, 64, Config(32, 48, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(65, 80, Config(80, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(81, 96, Config(96, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(97, 128, Config(64, 48, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(129, 160, Config(80, 48, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(161, 192, Config(96, 48, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(193, 256, Config(64, 96, 128, 0, 0, 1, "decode", 2, 0)),
    _inherited(257, 320, Config(80, 96, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(321, 384, Config(96, 96, 128, 0, 0, 1, "decode", 2, 0)),
    _inherited(385, 448, Config(112, 96, 128, 0, 0, 1, "decode", 2, 0)),
    _inherited(449, 512, Config(128, 96, 128, 0, 0, 1, "decode", 2, 0)),
    _inherited(513, 1024, Config(128, 192, 128, 1, 1, 1, "n6144_k2048_128x192", 2, 2)),
    _inherited(1025, 1280, Config(256, 128, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(1281, 3328, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(3329, 3968, Config(256, 192, 128, 1, 1, 1, "prefill_n6144_k8192_256x192", 2, 2)),
    _inherited(3969, 4096, Config(128, 256, 128, 2, 4, 1)),
    _inherited(4097, 12288, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(12289, 16384, Config(256, 256, 128, 1, 1, 1, "4wave", 2, 2)),
    _inherited(16385, 32768, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
)

_ROW_MAJOR_6144_2048 = (
    _inherited(1, 16, Config(32, 32, 256, 0, 0, 4)),
    _inherited(17, 64, Config(64, 128, 256, 0, 0, 1)),
    _inherited(65, 192, Config(64, 64, 256, 2, 4, 1)),
    _inherited(193, 256, Config(128, 64, 256, 2, 4, 1)),
    _inherited(257, 320, Config(64, 64, 256, 2, 4, 1)),
    _inherited(321, 512, Config(128, 64, 256, 2, 4, 1)),
    _inherited(513, 1024, Config(128, 192, 128, 1, 1, 1, "n6144_k2048_128x192", 2, 2)),
    _inherited(1025, 1280, Config(256, 128, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(1281, 3328, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(3329, 3968, Config(256, 192, 128, 1, 1, 1, "prefill_n6144_k8192_256x192", 2, 2)),
    _inherited(3969, 4096, Config(128, 256, 128, 2, 4, 1)),
    _inherited(4097, 12288, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(12289, 16384, Config(256, 256, 128, 1, 1, 1, "4wave", 2, 2)),
    _inherited(16385, 32768, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
)

_PREQUANT_6144_2048 = (
    _inherited(1, 16, Config(16, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(17, 32, Config(32, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(33, 48, Config(48, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(49, 64, Config(32, 48, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(65, 80, Config(80, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(81, 96, Config(96, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(97, 128, Config(64, 48, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(129, 160, Config(80, 48, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(161, 192, Config(96, 48, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(193, 256, Config(64, 96, 128, 0, 0, 1, "decode", 2, 0)),
    _inherited(257, 320, Config(80, 96, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(321, 384, Config(96, 96, 128, 0, 0, 1, "decode", 2, 0)),
    _inherited(385, 448, Config(112, 96, 128, 0, 0, 1, "decode", 2, 0)),
    _inherited(449, 512, Config(128, 96, 128, 0, 0, 1, "decode", 2, 0)),
    _inherited(513, 1024, Config(128, 192, 128, 1, 1, 1, "n6144_k2048_128x192", 2, 2)),
    _inherited(1025, 1280, Config(256, 128, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(1281, 3328, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(3329, 3968, Config(256, 192, 128, 1, 1, 1, "prefill_n6144_k8192_256x192", 2, 2)),
    _inherited(3969, 4096, Config(128, 256, 128, 2, 4, 1)),
    _inherited(4097, 12288, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(12289, 16384, Config(256, 256, 128, 1, 1, 1, "4wave", 2, 2)),
    _inherited(16385, 32768, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
)

_BF16_6144_3072 = (
    _inherited(1, 8, Config(8, 32, 128, 0, 0, 1, "decode_fq", 2, 0)),
    _inherited(9, 16, Config(16, 32, 128, 0, 0, 1, "decode_fq", 2, 0)),
    _inherited(17, 32, Config(32, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(33, 64, Config(64, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(65, 80, Config(48, 48, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(81, 128, Config(64, 48, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(129, 192, Config(96, 48, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(193, 224, Config(112, 48, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(225, 256, Config(128, 48, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(257, 320, Config(96, 96, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(321, 384, Config(96, 96, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(385, 512, Config(128, 96, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(513, 640, Config(128, 128, 128, 2, 4, 1, "staged_ab", 2, 4)),
    _inherited(641, 768, Config(96, 96, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(769, 1280, Config(256, 128, 128, 1, 1, 1, "4wave", 2, 2)),
    _inherited(1281, 32768, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
)

_ROW_MAJOR_6144_3072 = (
    _inherited(1, 16, Config(32, 64, 128, 0, 0, 4)),
    _inherited(17, 64, Config(64, 64, 256, 0, 0, 2)),
    _inherited(65, 192, Config(64, 64, 256, 2, 4, 1)),
    _inherited(193, 256, Config(128, 128, 256, 2, 4, 1)),
    _inherited(257, 512, Config(128, 64, 256, 2, 4, 1)),
    _inherited(513, 640, Config(128, 128, 128, 2, 4, 1, "staged_ab", 2, 4)),
    _inherited(641, 768, Config(64, 128, 256, 2, 4, 1)),
    _inherited(769, 1280, Config(256, 128, 128, 1, 1, 1, "4wave", 2, 2)),
    _inherited(1281, 32768, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
)

_BF16_6144_6144 = (
    _inherited(1, 8, Config(8, 32, 128, 0, 0, 1, "decode_fq", 2, 0, la_w=6, la_a=3)),
    _inherited(9, 16, Config(16, 32, 128, 0, 0, 1, "decode", 1, 0, la_w=7, la_a=7)),
    _inherited(17, 32, Config(32, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(33, 64, Config(64, 32, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(65, 80, Config(48, 48, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(81, 96, Config(96, 32, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(97, 128, Config(64, 48, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(129, 192, Config(96, 48, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(193, 224, Config(112, 48, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(225, 256, Config(128, 48, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(257, 384, Config(96, 96, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(385, 512, Config(128, 96, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(513, 640, Config(160, 96, 128, 0, 0, 1, "decode", 3, 0)),
    _inherited(641, 768, Config(96, 96, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(769, 1280, Config(128, 256, 128, 1, 1, 1, "4wave", 2, 2)),
    _inherited(1281, 32768, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
)

_ROW_MAJOR_6144_6144 = (
    _inherited(1, 1, Config(32, 64, 128, 0, 0, 12)),
    _inherited(2, 4, Config(32, 32, 256, 0, 0, 4)),
    _inherited(5, 16, Config(32, 64, 256, 0, 0, 8)),
    _inherited(17, 64, Config(64, 64, 256, 0, 0, 4)),
    _inherited(65, 128, Config(128, 64, 256, 2, 4, 4)),
    _inherited(129, 192, Config(64, 128, 256, 2, 4, 3)),
    _inherited(193, 256, Config(128, 128, 256, 0, 0, 2)),
    _inherited(257, 384, Config(128, 64, 256, 2, 4, 1)),
    _inherited(385, 512, Config(64, 128, 256, 2, 4, 1)),
    _inherited(513, 640, Config(128, 128, 256, 2, 4, 1)),
    _inherited(641, 768, Config(64, 128, 256, 2, 4, 1)),
    _inherited(769, 1280, Config(128, 256, 128, 1, 1, 1, "4wave", 2, 2)),
    _inherited(1281, 32768, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
)

_BF16_6144_8192 = (
    _inherited(1, 3, Config(16, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(4, 4, Config(8, 32, 128, 0, 0, 1, "decode_fq", 2, 0, la_w=6, la_a=3)),
    _inherited(5, 16, Config(16, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(17, 32, Config(32, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(33, 64, Config(32, 48, 128, 0, 0, 1, "decode", 2, 0)),
    _inherited(65, 96, Config(96, 32, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(97, 128, Config(64, 48, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(129, 192, Config(96, 48, 128, 0, 0, 1, "decode", 4, 0)),
    _inherited(193, 256, Config(128, 48, 128, 0, 0, 1, "decode", 2, 0)),
    _inherited(257, 288, Config(96, 64, 128, 0, 0, 1, "decode", 2, 1, min_m=257, w_cm=0)),
    _inherited(289, 384, Config(96, 96, 128, 0, 0, 1, "decode", 4, 1)),
    _inherited(385, 416, Config(112, 96, 128, 0, 0, 1, "decode", 4, 1)),
    _inherited(417, 1024, Config(256, 192, 128, 1, 1, 1, "prefill_n6144_k8192_256x192_split2", 2, 2)),
    _inherited(1025, 1280, Config(128, 256, 128, 1, 1, 1, "4wave_nt", 2, 2, min_m=417)),
    _inherited(1281, 1536, Config(256, 192, 128, 1, 1, 1, "prefill_n6144_k8192_256x192_one_tile", 2, 2)),
    _inherited(1537, 3072, Config(256, 192, 128, 1, 1, 1, "prefill_n6144_k8192_256x192", 2, 2)),
    _inherited(3073, 4608, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2, min_m=1281)),
    _inherited(4609, 16384, Config(256, 256, 128, 1, 1, 1, "4wave", 2, 2, min_m=4609)),
    _inherited(16385, 32768, Config(128, 256, 128, 2, 4, 1)),
)

_ROW_MAJOR_6144_8192 = (
    _inherited(1, 1, Config(32, 64, 128, 0, 0, 16)),
    _inherited(2, 4, Config(32, 128, 256, 0, 0, 8)),
    _inherited(5, 16, Config(32, 64, 128, 0, 0, 16)),
    _inherited(17, 64, Config(64, 64, 256, 0, 0, 4)),
    _inherited(65, 256, Config(128, 128, 256, 0, 0, 2)),
    _inherited(257, 416, Config(128, 128, 128, 2, 4, 1)),
    _inherited(417, 1024, Config(256, 192, 128, 1, 1, 1, "prefill_n6144_k8192_256x192_split2", 2, 2)),
    _inherited(1025, 1280, Config(128, 256, 128, 1, 1, 1, "4wave_nt", 2, 2, min_m=417)),
    _inherited(1281, 1536, Config(256, 192, 128, 1, 1, 1, "prefill_n6144_k8192_256x192_one_tile", 2, 2)),
    _inherited(1537, 3072, Config(256, 192, 128, 1, 1, 1, "prefill_n6144_k8192_256x192", 2, 2)),
    _inherited(3073, 4608, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2, min_m=1281)),
    _inherited(4609, 16384, Config(256, 256, 128, 1, 1, 1, "4wave", 2, 2, min_m=4609)),
    _inherited(16385, 32768, Config(128, 256, 128, 2, 4, 1)),
)

# fmt: on
_ROUTES = {
    (1280, 6144): (
        _BF16_1280_6144,
        _ROW_MAJOR_1280_6144,
        _BF16_1280_6144,
        _BF16_1280_6144,
    ),
    (1536, 6144): (
        _BF16_1536_6144,
        _ROW_MAJOR_1536_6144,
        _BF16_1536_6144,
        _BF16_1536_6144,
    ),
    (2304, 6144): (
        _BF16_2304_6144,
        _ROW_MAJOR_2304_6144,
        _BF16_2304_6144,
        _BF16_2304_6144,
    ),
    (2560, 6144): (
        _BF16_2560_6144,
        _ROW_MAJOR_2560_6144,
        _PREQUANT_2560_6144,
        _DEFERRED_2560_6144,
    ),
    (6144, 768): (
        _BF16_6144_768,
        _ROW_MAJOR_6144_768,
        _BF16_6144_768,
        _BF16_6144_768,
    ),
    (6144, 2048): (
        _BF16_6144_2048,
        _ROW_MAJOR_6144_2048,
        _PREQUANT_6144_2048,
        _PREQUANT_6144_2048,
    ),
    (6144, 3072): (
        _BF16_6144_3072,
        _ROW_MAJOR_6144_3072,
        _BF16_6144_3072,
        _BF16_6144_3072,
    ),
    (6144, 6144): (
        _BF16_6144_6144,
        _ROW_MAJOR_6144_6144,
        _BF16_6144_6144,
        _BF16_6144_6144,
    ),
    (6144, 8192): (
        _BF16_6144_8192,
        _ROW_MAJOR_6144_8192,
        _BF16_6144_8192,
        _BF16_6144_8192,
    ),
}


def validate(rows):
    """Reject overlaps and malformed intervals. A gap is a deliberate fallback."""
    previous = 0
    for first, last, *_ in rows:
        if first <= previous or last < first:
            raise ValueError(f"Invalid or overlapping MXFP8 range {first}..{last}")
        previous = last


MAX_ROWS = 32768
SHAPES = frozenset(_ROUTES)
INPUTS = ("bf16", "row_major", "prequant", "deferred")
ROUTES = {
    Key(n, k, x, mode=mode): rows
    for (n, k), choices in _ROUTES.items()
    for x, rows in zip(INPUTS, choices, strict=True)
    for mode in ("eager", "graph")
}
for _rows in set(ROUTES.values()):
    validate(_rows)


def lookup(key: Key, m: int) -> Rows | None:
    """Return the selected row for a physical batch, including any padding."""
    return lookup_rows(ROUTES.get(key, ()), m)


def covers(n: int, k: int, max_rows: int = MAX_ROWS) -> bool:
    """Check every input producer before repacking an immutable weight."""
    return 1 <= max_rows <= MAX_ROWS and all(
        gap(ROUTES.get(Key(n, k, x, mode=mode), ()), max_rows) is None
        for x in INPUTS
        for mode in ("eager", "graph")
    )


def warmup_rows(n: int, k: int, max_rows: int, mode: str) -> list[int]:
    """Only row starts and four-wave parent-tile transitions can change a launcher."""
    if not covers(n, k, max_rows):
        raise ValueError(
            f"Incomplete packed MXFP8 coverage for {n}x{k} through {max_rows}"
        )
    starts = set(range(1, max_rows + 1, 256))
    for x in INPUTS:
        starts.update(
            row.first
            for row in ROUTES[Key(n, k, x, mode=mode)]
            if row.first <= max_rows
        )
    return sorted(starts)


# Bind launchers once. Device builders load only when their route warms up.
_RECT_N2560_K6144_KERNEL = "rect_n2560_k6144"
_PREFILL_N2560_K6144_192_KERNEL = "prefill_n2560_k6144_192x256"


@functools.cache
def _prefill_n2560_k6144_192_launcher():
    from .kernels.qkv_prefill_192x256 import compile_mxfp8_gemm_n2560_k6144_192x256

    return compile_mxfp8_gemm_n2560_k6144_192x256()


def _launch_prefill_n2560_k6144_192(
    activation, activation_scale, weight, weight_scale, out
):
    import torch

    from ..common.launch import run_compiled

    m, n = out.shape
    run_compiled(
        _prefill_n2560_k6144_192_launcher(),
        activation.view(torch.int8).view(-1),
        weight.view(torch.int8).view(-1),
        out.view(-1),
        activation_scale.view(torch.uint8).view(-1),
        weight_scale.view(torch.uint8).view(-1),
        m,
        n,
        0,
        ((m + 191) // 192) * (n // 256),
        torch.cuda.current_stream(),
    )


@functools.cache
def _rect_n2560_k6144_launcher():
    from .kernels.qkv_rect_128x160 import compile_mxfp8_gemm_n2560_k6144

    return compile_mxfp8_gemm_n2560_k6144()


def _launch_rect_n2560_k6144(activation, activation_scale, weight, weight_scale, out):
    import torch

    from ..common.launch import run_compiled

    assert activation.shape[1] == 6144 and out.shape[1] == 2560
    assert out.dtype == torch.bfloat16
    run_compiled(
        _rect_n2560_k6144_launcher(),
        activation.view(torch.int8).view(-1),
        weight.view(torch.int8).view(-1),
        out.view(-1),
        activation_scale.view(torch.uint8).view(-1),
        weight_scale.view(torch.uint8).view(-1),
        activation.shape[0],
        2560,
        torch.cuda.current_stream(),
    )


_N6144_K2048_128_KERNEL = "n6144_k2048_128x192"


def _decode_output(config: Config, a_bf16: bool):
    """The decode row whose activation stages through LDS, or None (the common decode kernel)."""
    if (
        not a_bf16
        and config.kernel == DECODE_KERNEL
        and (config.tile_m, config.tile_n, config.waves_m, config.split_k)
        == (64, 48, 1, 1)
        and not config.la_w
        and not config.la_a
        and config.w_cm is None
    ):
        # M97-128 keeps its producer's 64-row code tile and deterministic K order.
        from .kernels.output_decode_astage import compile_mxfp8_gemm_n6144_k2048_astage

        return compile_mxfp8_gemm_n6144_k2048_astage()
    return None


@functools.cache
def _n6144_k2048_128_launcher():
    from .kernels.output_tile_128x192 import compile_mxfp8_gemm_n6144_k2048_128x192

    return compile_mxfp8_gemm_n6144_k2048_128x192()


def _launch_n6144_k2048_128(activation, activation_scale, weight, weight_scale, out):
    import torch

    from ..common.launch import run_compiled

    assert (
        activation.shape[1] == 2048
        and out.shape[1] == 6144
        and out.dtype == torch.bfloat16
    )
    run_compiled(
        _n6144_k2048_128_launcher(),
        activation.view(torch.int8).view(-1),
        weight.view(torch.int8).view(-1),
        out.view(-1),
        activation_scale.view(torch.uint8).view(-1),
        weight_scale.view(torch.uint8).view(-1),
        activation.shape[0],
        6144,
        torch.cuda.current_stream(),
    )


_PREFILL_N6144_K8192_192_KERNEL = "prefill_n6144_k8192_256x192"
_PREFILL_N6144_K8192_192_ONE_KERNEL = "prefill_n6144_k8192_256x192_one_tile"
_PREFILL_N6144_K8192_192_SPLIT2_KERNEL = "prefill_n6144_k8192_256x192_split2"


@functools.cache
def _prefill_n6144_k8192_192_launcher(k: int = 8192, grid_max: int = 256):
    from .kernels.output_full_prefill_256x192 import (
        compile_mxfp8_gemm_n6144_k8192_256x192,
    )

    return compile_mxfp8_gemm_n6144_k8192_256x192(k, grid_max)


@functools.cache
def _prefill_n6144_k8192_192_one_launcher():
    from .kernels.output_full_prefill_256x192_one_tile import (
        compile_mxfp8_gemm_n6144_k8192_256x192_one_tile,
    )

    return compile_mxfp8_gemm_n6144_k8192_256x192_one_tile()


def _launch_prefill_n6144_k8192_192(
    activation, activation_scale, weight, weight_scale, out, *, one_tile=False
):
    import torch

    from ..common.launch import run_compiled

    m, n = out.shape
    n_work = ((m + 255) // 256) * (n // 192)
    if one_tile and n_work > 256:
        raise ValueError("one-tile prefill GEMM requires at most 256 workgroups")
    k = activation.shape[1]
    if one_tile and k != 8192:
        raise ValueError("the one-tile 256x192 GEMM is compiled for K 8192 only")
    grid_max = FOURWAVE_GRID_MAX
    run_compiled(
        _prefill_n6144_k8192_192_one_launcher()
        if one_tile
        else _prefill_n6144_k8192_192_launcher(k, grid_max),
        activation.view(torch.int8).view(-1),
        weight.view(torch.int8).view(-1),
        out.view(-1),
        activation_scale.view(torch.uint8).view(-1),
        weight_scale.view(torch.uint8).view(-1),
        m,
        n,
        0,
        n_work,
        torch.cuda.current_stream(),
    )


@functools.cache
def _prefill_n6144_k8192_192_split2_launcher(p_steps: int = 32):
    from .kernels.output_full_prefill_256x192_split2 import (
        compile_mxfp8_gemm_n6144_k8192_256x192_split2,
    )

    return compile_mxfp8_gemm_n6144_k8192_256x192_split2(p_steps)


_SPLIT2_PARTIAL_FLOATS = 256 * 192  # one tile's fp32 partial
_SPLIT2_WORD_STRIDE = 32  # one ready word per tile, each on its own 128-byte line


_SPLIT2_WORDS: dict[tuple[torch.device, int], torch.Tensor] = {}


def _split2_ready_words(device: torch.device) -> torch.Tensor:
    import torch

    """Eager calls reuse stream-local words; each captured call owns private words.

    A graph may replay on any stream, beside another graph or an eager call. Never borrow
    an eager stream's words during capture.
    """
    from .kernels.output_full_split2_ready import clear

    if torch.cuda.is_current_stream_capturing():
        words = torch.empty(256 * _SPLIT2_WORD_STRIDE, dtype=torch.int32, device=device)
        clear(words)
        return words
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    if key not in _SPLIT2_WORDS:
        words = torch.empty(256 * _SPLIT2_WORD_STRIDE, dtype=torch.int32, device=device)
        clear(words)
        _SPLIT2_WORDS[key] = words
    return _SPLIT2_WORDS[key]


def _launch_prefill_n6144_k8192_192_split2(
    activation, activation_scale, weight, weight_scale, out
):
    import torch

    from ..common.launch import run_compiled

    m, n = out.shape
    tiles = ((m + 255) // 256) * (n // 192)
    if 2 * tiles > 256:
        raise ValueError(
            "the split-2 prefill GEMM needs both splits of every tile in one round"
        )
    partials = torch.empty(
        (tiles, _SPLIT2_PARTIAL_FLOATS), dtype=torch.float32, device=out.device
    )
    run_compiled(
        _prefill_n6144_k8192_192_split2_launcher(),
        activation.view(torch.int8).view(-1),
        weight.view(torch.int8).view(-1),
        out.view(-1),
        activation_scale.view(torch.uint8).view(-1),
        weight_scale.view(torch.uint8).view(-1),
        m,
        n,
        0,
        2 * tiles,
        partials.view(-1),
        _split2_ready_words(out.device),
        torch.cuda.current_stream(),
    )


LAUNCHERS = {
    _PREFILL_N2560_K6144_192_KERNEL: lambda config, a, sa, w, sw, out: (
        _launch_prefill_n2560_k6144_192(a, sa, w, sw, out)
    ),
    _RECT_N2560_K6144_KERNEL: lambda config, a, sa, w, sw, out: (
        _launch_rect_n2560_k6144(a, sa, w, sw, out)
    ),
    _N6144_K2048_128_KERNEL: lambda config, a, sa, w, sw, out: _launch_n6144_k2048_128(
        a, sa, w, sw, out
    ),
    _PREFILL_N6144_K8192_192_KERNEL: lambda config, a, sa, w, sw, out: (
        _launch_prefill_n6144_k8192_192(a, sa, w, sw, out)
    ),
    _PREFILL_N6144_K8192_192_ONE_KERNEL: lambda config, a, sa, w, sw, out: (
        _launch_prefill_n6144_k8192_192(a, sa, w, sw, out, one_tile=True)
    ),
    _PREFILL_N6144_K8192_192_SPLIT2_KERNEL: lambda config, a, sa, w, sw, out: (
        _launch_prefill_n6144_k8192_192_split2(a, sa, w, sw, out)
    ),
}

DECODE_OVERRIDES = {(6144, 2048): _decode_output}
