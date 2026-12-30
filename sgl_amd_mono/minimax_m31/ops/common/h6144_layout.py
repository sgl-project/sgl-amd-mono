# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/norm/allreduce_gemma_bf16_mxfp8_h6144_ranks2/quant_math.py
"""Where one hidden row of 6144 MXFP8 values lands in AITER's shuffled code and scale layouts."""

H = 6144


def _scale_off(m, g, scale_k1=H // 256):
    """Byte of (row m, group g) in AITER's shuffled scale layout [M/32, K/256, KLane 4, NLane 16, KPack 2, MPack 2].
    ``scale_k1`` is the number of 256-column blocks per row."""
    return (
        ((((m // 32) * scale_k1 + g // 8) * 4 + g % 4) * 16 + m % 16) * 2 + (g % 8) // 4
    ) * 2 + (m % 32) // 16


def _code_off(m, p):
    """Byte of (row, 16-column piece) in the (16, 16) code layout."""
    return (m // 16) * (16 * H) + (p // 4) * 1024 + (p % 4) * 256 + (m % 16) * 16
