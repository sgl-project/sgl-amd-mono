# SPDX-License-Identifier: Apache-2.0
"""Draft and sparse attention, and the writes that fill their caches."""

import torch

__all__ = [
    "prepare_draft_commit",
    "prepare_draft_verify",
    "prepare_qkv_insert",
    "prepare_sparse_attention",
]


def prepare_draft_commit(device, dtype, eps):
    """Write only accepted keys and values for the five draft layers.

    Apply RMSNorm and RoPE to keys, then saturate both K and V to E4M3.
    attention/draft_prefix_commit_d128 checks exact bytes and untouched slots."""
    from .draft_commit import DraftCommit

    if dtype not in (torch.bfloat16, torch.float32):
        return "draft K normalization requires BF16 or FP32 weights"
    return DraftCommit(device, dtype, eps)


def prepare_draft_verify():
    """Attend to the E4M3 prefix and live draft tokens.

    Combine split softmax partials before rounding to BF16. On uniform
    attention, attention/draft_prefix_gqa16_d128 uses rtol=0.008 and atol=0."""
    from .draft_verify import DraftVerify

    return DraftVerify()


def prepare_qkv_insert(cos_sin):
    """Project QKV, normalize and rotate, then write NVFP4 pages.

    attention/mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128 checks
    exact query values and packed KV bytes for the BF16 writer."""
    from .qkv_insert import QkvInsert

    if (
        cos_sin.ndim != 2
        or cos_sin.shape[1] != 64
        or cos_sin.dtype not in (torch.bfloat16, torch.float32)
        or not cos_sin.is_contiguous()
    ):
        return "expected a contiguous BF16 or FP32 cosine/sine table with 64 columns"
    return QkvInsert(cos_sin)


def prepare_sparse_attention(device, cache_type):
    """Bind sparse attention using the caller's two-tensor NVFP4 cache type.

    attention/pack_nvfp4_prefill checks bytes, including partial pages.
    Under attention/, sparse_prefill_gqa16_d128_p128_top16 and
    sparse_decode_gqa16_d128_p128_top16 check exact unit outputs."""
    from .sparse_attention import SparseAttention

    return SparseAttention(torch.device(device), cache_type)
