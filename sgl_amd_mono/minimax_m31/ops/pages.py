# SPDX-License-Identifier: Apache-2.0
"""Metadata views over MiniMax NVFP4 page slabs."""

import torch

PAGE_TOKENS = 128
INDEX_DIM = 128
INDEX_TOPK = 16


def score_width(max_seq_len: int) -> int:
    """One score per page, padded to a power of two and at least one 64-page tile."""
    last_page = max(0, max_seq_len - 1) // PAGE_TOKENS
    return max(64, 1 << last_page.bit_length())


def main_slab(k, v):
    """Only the contiguous MSA-v1 slab has the offsets used by the packer."""
    first = k.payload
    n = first.shape[0]
    if n < 1 or first.data_ptr() % 16:
        return None
    expected = (
        (k.payload, 0, 64),
        (k.scales, 8192, 8),
        (v.payload, 9216, 64),
        (v.scales, 17408, 8),
    )
    for t, offset, dim in expected:
        if (
            t.dtype != torch.uint8
            or t.device != first.device
            or t.shape != (n, 1, PAGE_TOKENS, dim)
            or t.stride(0) != 18432
            or t.stride(2) != dim
            or t.stride(3) != 1
            or t.untyped_storage().data_ptr() != first.untyped_storage().data_ptr()
            or t.data_ptr() != first.data_ptr() + offset
        ):
            return None
    return first.as_strided((n, 18432), (18432, 1))


def index_pages(cache) -> torch.Tensor:
    # MiniMaxM3Nvfp4IndexKPool packs 8192 code bytes and 1024 scale
    # bytes consecutively. The library accepts a view of the whole page.
    codes, scales = cache.payload, cache.scales
    if not (
        codes.dtype == scales.dtype == torch.uint8
        and codes.stride() == (9216, 64, 1)
        and scales.stride() == (9216, 8, 1)
        and codes.shape[1:] == (PAGE_TOKENS, 64)
        and scales.shape == (codes.size(0), PAGE_TOKENS, 8)
        and codes.device == scales.device
        and scales.untyped_storage().data_ptr() == codes.untyped_storage().data_ptr()
        and scales.data_ptr() == codes.data_ptr() + 8192
    ):
        raise ValueError(
            "Expected contiguous NVFP4 index pages with 9216 bytes per page"
        )
    return codes.as_strided((codes.shape[0], PAGE_TOKENS, 72), (9216, 72, 1))


def page_table(req_to_token, request_ids, max_seqlen):
    slots = req_to_token[request_ids.long(), :max_seqlen:PAGE_TOKENS]
    return (
        torch.div(slots, PAGE_TOKENS, rounding_mode="floor")
        .to(torch.int32)
        .contiguous()
    )
