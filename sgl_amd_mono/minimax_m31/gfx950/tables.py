# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/chain.py
#   amd_kernels/norm/allreduce_gemma_bf16_mxfp8_h6144/host.py
"""Row ranges and constants of every operator. Plain Python: no torch, FlyDSL or AITER."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from sgl_amd_mono.common.operators import Rows, gap
from sgl_amd_mono.common.operators import lookup as lookup_rows

# MXFP8 schedules for local (N, K) and the M actually presented to the kernel.
#
# The same gfx950 selection is legal for graph capture and eager execution.
# The four input paths are distinct. A tiled producer may use the decode rows.
# Row-major codes may not. A deferred QKV reduction can choose a different
# split from the standalone projection. No online search runs in serving.

FOURWAVE_GRID_MAX = 256
DECODE_KERNEL = "decode"
_PROJECTION_128 = "projection_128"
_PROJECTION = "projection"
_PROJECTION_SINGLE = "projection_single"
_PROJECTION_SPLIT2 = "projection_split2"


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
    w_cm: int | None = None


def _inherited(first: int, last: int, config: Config) -> Rows:
    return Rows(first, last, config, "mono 2c266983, gfx950, inherited")


def _measured(first: int, last: int, config: Config) -> Rows:
    return Rows(
        first,
        last,
        config,
        "MI350X gfx950, warm and rotating MXFP8 weights, FlyDSL 0.5 and 0.6.1.dev",
    )


def _from_row(table: tuple[Rows, ...], first: int) -> tuple[Rows, ...]:
    """Reuse a schedule from an explicit row boundary, independent of its position."""
    for i, row in enumerate(table):
        if row.first == first:
            return table[i:]
    raise ValueError(f"Missing MXFP8 schedule boundary at row {first}")


# AITER entries use the bundled schedule derived from ROCm/aiter.
# Row ranges include both ends after padding.
# fmt: off
_BF16_1280_6144 = (
    _inherited(1, 16, Config(32, 64, 128, 0, 0, 24)),
    _inherited(17, 64, Config(64, 64, 128, 0, 0, 24)),
    _inherited(65, 80, Config(16, 64, 128, 0, 0, 8, "decode", 1, 0, w_cm=0)),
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
    *_from_row(_BF16_1536_6144, 257),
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
    _inherited(769, 896, Config(32, 128, 256, 2, 4, 1)),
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
    *_from_row(_BF16_2304_6144, 769),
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
    _inherited(1537, 2048, Config(128, 160, 128, 1, 1, 1, _PROJECTION_128, 2, 2)),
    _measured(2049, 3072, Config(128, 256, 128, 1, 0, 1, "4wave_nt", 2, 2)),
    _inherited(3073, 4800, Config(192, 256, 128, 1, 1, 1, _PROJECTION, 2, 2)),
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
    *_from_row(_BF16_2560_6144, 1537),
)

_PREQUANT_2560_6144 = (
    _inherited(1, 4, Config(4, 16, 128, 0, 0, 1, "decode_fq", 3, 0, la_w=8, la_a=2)),
    _inherited(5, 8, Config(8, 16, 128, 0, 0, 1, "decode_fq", 2, 0, la_w=8, la_a=4)),
    _inherited(9, 16, Config(16, 16, 128, 0, 0, 1, "decode", 1, 0)),
    *_from_row(_BF16_2560_6144, 17),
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
    *_from_row(_BF16_2560_6144, 289),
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

# Output projection. At 1025-1280 rows, consecutive workgroup IDs process
# the two 256x128 halves of each 256x256 tile.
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
    _inherited(513, 1024, Config(128, 192, 128, 1, 1, 1, _PROJECTION_128, 2, 2)),
    _measured(1025, 1280, Config(256, 128, 128, 1, 0, 1, "4wave_nt", 2, 2)),
    _measured(1281, 1792, Config(256, 192, 128, 1, 1, 1, _PROJECTION, 2, 2)),
    _inherited(1793, 2560, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    # At 21 x 24 tiles the 128-row AITER grid avoids a small tail launch.
    _measured(2561, 2688, Config(128, 256, 128, 2, 4, 1)),
    _inherited(2689, 3328, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _measured(3329, 4096, Config(256, 192, 128, 1, 1, 1, _PROJECTION, 2, 2)),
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
    *_from_row(_BF16_6144_2048, 513),
)

_PREQUANT_6144_2048 = (
    _inherited(1, 16, Config(16, 32, 128, 0, 0, 1, "decode", 1, 0)),
    _inherited(17, 32, Config(32, 32, 128, 0, 0, 1, "decode", 1, 0)),
    *_from_row(_BF16_6144_2048, 33),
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
    _measured(769, 1280, Config(256, 128, 128, 1, 0, 1, "4wave", 2, 2)),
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
    *_from_row(_BF16_6144_3072, 769),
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
    _measured(769, 1280, Config(128, 256, 128, 1, 0, 1, "4wave", 2, 2)),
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
    *_from_row(_BF16_6144_6144, 769),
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
    _inherited(257, 288, Config(96, 64, 128, 0, 0, 1, "decode", 2, 1, w_cm=0)),
    _inherited(289, 384, Config(96, 96, 128, 0, 0, 1, "decode", 4, 1)),
    _inherited(385, 416, Config(112, 96, 128, 0, 0, 1, "decode", 4, 1)),
    _inherited(417, 1024, Config(256, 192, 128, 1, 1, 1, _PROJECTION_SPLIT2, 2, 2)),
    _inherited(1025, 1280, Config(128, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    # 8 x 32 tiles fit one round. Then switch to 256-column tiles.
    _measured(1281, 2048, Config(256, 192, 128, 1, 1, 1, _PROJECTION_SINGLE, 2, 2)),
    _measured(2049, 4608, Config(256, 256, 128, 1, 1, 1, "4wave_nt", 2, 2)),
    _inherited(4609, 16384, Config(256, 256, 128, 1, 1, 1, "4wave", 2, 2)),
    _inherited(16385, 32768, Config(128, 256, 128, 2, 4, 1)),
)

_ROW_MAJOR_6144_8192 = (
    _inherited(1, 1, Config(32, 64, 128, 0, 0, 16)),
    _inherited(2, 4, Config(32, 128, 256, 0, 0, 8)),
    _inherited(5, 16, Config(32, 64, 128, 0, 0, 16)),
    _inherited(17, 64, Config(64, 64, 256, 0, 0, 4)),
    _inherited(65, 256, Config(128, 128, 256, 0, 0, 2)),
    _inherited(257, 416, Config(128, 128, 128, 2, 4, 1)),
    *_from_row(_BF16_6144_8192, 417),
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


# The draft head projects five concatenated hidden states.
HIDDEN, TAPS, OUT = 6144, 5, 1536


class Tile(NamedTuple):
    """One wave produces row_tiles by col_tiles 16×16 output tiles."""

    waves: int
    row_tiles: int
    col_tiles: int
    splits: int
    direct: bool = False
    lookahead: int = 1


# MI350X, BF16 projection and sum. K boundaries fix the accumulation order.
# Tune only the workgroup shape, tap staging and load distance.
CONCAT = (
    Rows(1, 56, Tile(4, 4, 3, 32, direct=True), "skip the LDS round trip"),
    Rows(57, 64, Tile(4, 4, 3, 32), "share all 64 rows across four waves"),
    Rows(65, 96, Tile(6, 6, 2, 32), "one 96-row block"),
    Rows(97, 128, Tile(4, 8, 3, 32, lookahead=2), "one 128-row block"),
    Rows(129, 192, Tile(6, 6, 2, 16), "two 96-row blocks"),
    Rows(193, 256, Tile(4, 8, 3, 16, lookahead=2), "two 128-row blocks"),
    Rows(257, 448, Tile(4, 4, 3, 8), "reuse taps across three column tiles"),
    Rows(449, 512, Tile(8, 7, 2, 8, lookahead=2), "keep five row blocks in flight"),
    Rows(513, 640, Tile(4, 4, 4, 8), "reuse each load across four column tiles"),
    Rows(641, 1024, Tile(8, 8, 3, 8), "share tap data across eight waves"),
    Rows(1025, 2048, Tile(8, 8, 3, 4), "four partials for long prefills"),
)
N, K = 50016, 6144


# Row ranges of the QKV insert and the draft prefix. Plain data, no device imports.

_TUNED = "tuned for this model, measurement not recorded"

# (16-row tiles, K waves, share tap buffers) of the fused projection, norm, RoPE and page write
QKV_FUSED_LARGE = (
    Rows(289, 384, (2, 3, True), _TUNED),
    Rows(385, 576, (3, 3, True), _TUNED),
    Rows(577, 768, (4, 4, True), _TUNED),
    Rows(769, 960, (5, 4, False), _TUNED),
    Rows(961, 1152, (6, 4, False), _TUNED),
)


# Row ranges of the MXFP4 experts, their router and the MXFP8 shared expert. Plain data, no device imports.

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
    row = lookup_rows(EXPERTS, rows)
    if row is None:
        raise ValueError(f"unsupported token count {rows}")
    return row.config


def router_quant_placement(rows: int) -> int:
    """0 (the quant stays in the top-k launch), 1 appended, 2 prepended."""
    row = lookup_rows(ROUTER_QUANT, rows)
    return row.config if row else 0


# Row ranges of the four-rank reductions. Plain data, no device imports.

MAX_DECODE_ROWS = 1024

# rows per workgroup of the BF16-row norm. The peers must all reach the handshake: at most 256 workgroups
NORM_ROWS_PER_GROUP = (
    Rows(1, 256, 1, "256 workgroups"),
    Rows(257, 512, 2, "256 workgroups"),
    Rows(513, 1024, 4, "256 workgroups"),
    Rows(1025, 2048, 8, "256 workgroups"),
)

# (rows per wave, sub-slices, push the second phase) of the streaming reductions
SLOTS_STREAM_FROM = 161
SLOTS_STREAM = (
    Rows(SLOTS_STREAM_FROM, 448, (2, 1, False), _TUNED),
    Rows(449, 832, (4, 2, False), _TUNED),
    Rows(833, MAX_DECODE_ROWS, (4, 2, True), "at most 224 workgroups"),
)
PARTIAL_STREAM_FROM = 225
PARTIAL_STREAM = (
    Rows(PARTIAL_STREAM_FROM, 384, (2, 1, False), _TUNED),
    Rows(385, 640, (4, 2, False), _TUNED),
    Rows(641, MAX_DECODE_ROWS, (4, 2, True), "at most 256 workgroups"),
)

# the MXFP8 output reads registered inputs in one launch, then streams: (path, rows per wave)
TWO_PHASE_FROM = 128
PARTIAL_MXFP8 = (
    Rows(TWO_PHASE_FROM, 256, ("register", 1), _TUNED),
    Rows(257, 384, ("register", 2), _TUNED),
    Rows(385, 512, ("stream", 2), _TUNED),
    Rows(513, 768, ("stream", 3), _TUNED),
    Rows(769, MAX_DECODE_ROWS, ("stream", 4), _TUNED),
)


# Fixed dimensions and tiling of the M3.1 sampling kernels.

V_TOTAL = 200064
V_SHARD = 50016
R = 256
NO_INDEX = 0x7FFFFFFF
