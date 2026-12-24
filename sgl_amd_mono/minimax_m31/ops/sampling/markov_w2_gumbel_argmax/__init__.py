# SPDX-License-Identifier: Apache-2.0
"""Fused FlyDSL Markov W2 GEMM + Philox4x32-10 Gumbel-max + TP4 IPC reduce (BS <= 12)."""

from .constants import V_SHARD, V_TOTAL, R
from .host import MarkovTP4Walker, markov_w2_gumbel_step

__all__ = [
    "MarkovTP4Walker",
    "R",
    "V_SHARD",
    "V_TOTAL",
    "markov_w2_gumbel_step",
]
