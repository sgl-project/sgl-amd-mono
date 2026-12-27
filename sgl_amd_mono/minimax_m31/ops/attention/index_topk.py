# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache + launch wrappers of the FlyDSL index top-k (decode and prefill rows)."""

import functools

import torch

from ..common.host_stream import current_stream as _current_stream
from ..common.launch import run_compiled
from ..common.warm_up import launcher
from .index_topk_decode_indices_kernel import (
    index_topk_decode_indices as index_topk_decode_indices,
)
from .kernels import index_topk as _prefill_kernel
from .kernels import index_topk_keys as _kernel

MAX_SLOTS = 128  # AITER's TOPK_MAX_SLOTS: 8192 blocks


@functools.lru_cache(maxsize=len(_prefill_kernel.PREFILL_STRIPS))
@launcher
def _get_prefill_indices_kernel(strips: int):
    return _prefill_kernel.compile_topk_prefill(strips)


def index_topk_prefill_indices(
    score: torch.Tensor,
    topk_idx: torch.Tensor,
    *,
    max_seq_len: int,
    block_size: int,
    num_valid_pages: torch.Tensor,
    stream=None,
) -> None:
    """The top-16 block ids of ragged prefill rows, without the attend's page table; ``stream``: the launch stream
    (default the current one)."""
    heads, rows, width = score.shape
    assert score.dtype == torch.float32 and score.stride(2) == 1
    assert topk_idx.dtype == torch.int32 and topk_idx.stride(2) == 1
    assert topk_idx.shape == (heads, rows, _kernel.TOPK)
    assert block_size == _kernel.BLK
    assert num_valid_pages.dtype == torch.int32
    assert num_valid_pages.is_contiguous() and num_valid_pages.numel() >= rows
    slots = _pow2_ceil((max_seq_len + block_size * 64 - 1) // (block_size * 64))
    assert slots <= MAX_SLOTS and width >= slots * 64
    if rows == 0:
        return
    tiles = _prefill_kernel.PREFILL_STRIPS
    strips = next((s for s in tiles if max_seq_len <= s * block_size * 64), tiles[-1])
    run_compiled(
        _get_prefill_indices_kernel(strips),
        score.data_ptr(),
        score.stride(0),
        score.stride(1),
        slots * 64,
        num_valid_pages.data_ptr(),
        1,
        topk_idx.data_ptr(),
        topk_idx.stride(0),
        topk_idx.stride(1),
        rows,
        heads,
        stream if stream is not None else _current_stream(),
    )


def _pow2_ceil(n: int) -> int:
    return 1 << (n - 1).bit_length() if n >= 1 else 1
