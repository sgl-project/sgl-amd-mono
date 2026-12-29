# SPDX-License-Identifier: Apache-2.0
"""Select the SRT packed target pool without changing the Quark weight format."""

from __future__ import annotations

from sgl_amd_mono import _model_forward_api

SGLANG_READS = {
    "srt/configs/model_config.py": (
        "get_minimax_sparse_attention_config",
        "get_minimax_sparse_disable_value_layer_ids",
        "get_minimax_sparse_layer_ids",
    ),
    "srt/mem_cache/minimax_m3_nvfp4_pool.py": (
        "MSA_V1_PAGE_SIZE",
        "MiniMaxM3Nvfp4KVPool",
        "msa_v1_page_row_bytes",
    ),
    "srt/runtime_context.py": ("get_parallel",),
}


def packed_layout(hf_config):
    from sglang.srt.configs.model_config import (
        get_minimax_sparse_attention_config,
        get_minimax_sparse_disable_value_layer_ids,
        get_minimax_sparse_layer_ids,
    )
    from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import (
        MSA_V1_PAGE_SIZE,
        MiniMaxM3Nvfp4KVPool,
        msa_v1_page_row_bytes,
    )
    from sglang.srt.runtime_context import get_parallel

    text = getattr(hf_config, "text_config", None) or hf_config
    sparse = get_minimax_sparse_attention_config(hf_config)
    dense_ids, ids = get_minimax_sparse_layer_ids(sparse)
    k_only = get_minimax_sparse_disable_value_layer_ids(sparse)
    heads, remainder = divmod(text.num_key_value_heads, get_parallel().attn_tp_size)
    if dense_ids or set(k_only) != set(ids) or remainder or not heads:
        raise ValueError(
            "NVFP4 requires all sparse, K-only layers with whole local KV heads"
        )
    index_dim = sparse["sparse_index_dim"]
    rows = msa_v1_page_row_bytes(heads, text.head_dim, index_dim, MSA_V1_PAGE_SIZE)

    def build(*, size, page_size, dtype, device):
        return MiniMaxM3Nvfp4KVPool(
            size=size,
            page_size=page_size,
            dtype=dtype,
            index_dtype=dtype,
            head_num=heads,
            head_dim=text.head_dim,
            idx_head_dim=index_dim,
            dense_layer_ids=dense_ids,
            sparse_layer_ids=ids,
            disable_value_sparse_layer_ids=k_only,
            device=device,
            start_layer=0,
            end_layer=text.num_hidden_layers,
            enable_memory_saver=False,
            enable_hisparse=False,
        )

    return _model_forward_api().KVPoolLayout(
        page_size=MSA_V1_PAGE_SIZE,
        bytes_per_token=len(ids) * sum(rows) // MSA_V1_PAGE_SIZE,
        build=build,
    )
