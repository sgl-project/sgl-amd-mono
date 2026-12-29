# SPDX-License-Identifier: Apache-2.0
"""Unsupported queries stay on the engine's ordinary attention path."""

import torch

from sgl_amd_mono.minimax_m31.ops.attention.sparse_attention import SparseAttention


def test_short_and_oversized_queries_decline_before_reading_metadata():
    for rows in (0, 1024, 1536, 32769):
        q = torch.empty((rows, 16, 128), device="meta")
        reason = SparseAttention._check(q, None, None, None, None, None, None)
        assert "query count" in reason
