# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/topk/host.py
"""Select pages from ragged prefill and verification scores."""

import functools

import torch

from ...gfx950.launch import INDEX_TOPK, PAGE_TOKENS
from ...gfx950.launch import current_stream as _current_stream
from ...gfx950.launch import run_compiled, score_width
from ...gfx950.stages.index_topk import IDX_BITS, PREFILL_STRIPS, compile_topk_prefill
from ...gfx950.warm_up import launcher


@functools.cache
@launcher
def _selector(strips: int):
    return compile_topk_prefill(strips)


def select_top16(
    score: torch.Tensor,
    topk_idx: torch.Tensor,
    num_valid_pages: torch.Tensor,
    *,
    max_seq_len: int | None = None,
    stream=None,
) -> None:
    """Use the live prefill width or the verification buffer's two-window width."""
    heads, rows, capacity = score.shape
    assert score.dtype == torch.float32 and score.stride(2) == 1
    assert topk_idx.dtype == torch.int32 and topk_idx.stride(2) == 1
    assert topk_idx.shape == (heads, rows, INDEX_TOPK)
    assert num_valid_pages.dtype == torch.int32
    assert num_valid_pages.is_contiguous() and num_valid_pages.numel() >= rows
    if rows == 0:
        return

    # Prefill can reuse a larger workspace. Verification pads the second
    # window separately, so rounding the full width up again can read past it.
    if max_seq_len is None:
        width = capacity
        max_seq_len = width * PAGE_TOKENS
    else:
        width = score_width(max_seq_len)
    assert 0 < width <= min(capacity, 1 << IDX_BITS) and width % 64 == 0
    strips = next(
        (s for s in PREFILL_STRIPS if max_seq_len <= s * PAGE_TOKENS * 64),
        PREFILL_STRIPS[-1],
    )
    run_compiled(
        _selector(strips),
        score.data_ptr(),
        score.stride(0),
        score.stride(1),
        width,
        num_valid_pages.data_ptr(),
        topk_idx.data_ptr(),
        topk_idx.stride(0),
        topk_idx.stride(1),
        rows,
        heads,
        stream if stream is not None else _current_stream(),
    )
