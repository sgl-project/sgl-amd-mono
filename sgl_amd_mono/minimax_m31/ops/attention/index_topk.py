# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Select pages from ragged prefill and verification scores."""

import functools

import torch

from ..common.host_stream import current_stream as _current_stream
from ..common.launch import run_compiled
from ..common.warm_up import launcher
from .index_constants import BLK, TOPK, score_width
from .kernels.index_topk import IDX_BITS, PREFILL_STRIPS, compile_topk_prefill


@functools.cache
@launcher
def _selector(strips: int):
    return compile_topk_prefill(strips)


def select_top16(
    score: torch.Tensor,
    topk_idx: torch.Tensor,
    counts: torch.Tensor,
    *,
    max_seq_len: int | None = None,
    count_tokens: bool = False,
    stream=None,
) -> None:
    """Select IDs with per-row page counts or, for verification, causal token counts."""
    heads, rows, capacity = score.shape
    assert score.dtype == torch.float32 and score.stride(2) == 1
    assert topk_idx.dtype == torch.int32 and topk_idx.stride(2) == 1
    assert topk_idx.shape == (heads, rows, TOPK)
    assert counts.dtype == torch.int32
    assert counts.is_contiguous() and counts.numel() >= rows
    if rows == 0:
        return

    # Prefill can reuse a larger workspace. Verification pads the second
    # window separately, so rounding the full width up again can read past it.
    if max_seq_len is None:
        width = capacity
        max_seq_len = width * BLK
    else:
        width = score_width(max_seq_len)
    assert 0 < width <= min(capacity, 1 << IDX_BITS) and width % 64 == 0
    strips = next(
        (s for s in PREFILL_STRIPS if max_seq_len <= s * BLK * 64), PREFILL_STRIPS[-1]
    )
    run_compiled(
        _selector(strips),
        score.data_ptr(),
        score.stride(0),
        score.stride(1),
        width,
        counts.data_ptr(),
        int(count_tokens),
        topk_idx.data_ptr(),
        topk_idx.stride(0),
        topk_idx.stride(1),
        rows,
        heads,
        stream if stream is not None else _current_stream(),
    )
