# SPDX-License-Identifier: Apache-2.0
"""Tier 3 structural smoke test for DeepSeek-V4.1-Flash on ``torch.device('meta')``."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch


def _build_meta_deepseek_v41(*, tp_size: int = 4):
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
    from sglang.srt.runtime_context import get_parallel, reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.test.parallel_groups import publish
    from transformers import PretrainedConfig

    cfg = PretrainedConfig(
        architectures=["DeepseekV4ForCausalLM"],
        model_type="deepseek_v41",
        vocab_size=256,
        hidden_size=256,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=3,
        first_k_dense_replace=0,
        moe_layer_freq=1,
        num_attention_heads=16,
        num_key_value_heads=1,
        n_routed_experts=16,
        num_experts_per_tok=4,
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        topk_method="noaux_tc",
        hidden_act="silu",
        swiglu_limit=10.0,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        rms_norm_eps=1e-20,
        hc_pre_from_prev_sublayer=True,
        q_head_norm=False,
        n_hash_layers=0,
        head_dim=64,
        v_head_dim=64,
        q_lora_rank=128,
        kv_lora_rank=64,
        o_lora_rank=128,
        o_groups=4,
        qk_nope_head_dim=32,
        qk_rope_head_dim=32,
        sliding_window=128,
        window_size=128,
        index_topk=64,
        index_n_heads=8,
        index_head_dim=64,
        max_position_embeddings=128,
        rope_theta=10000,
        compress_rope_theta=40000,
        rope_parameters={
            "rope_type": "yarn",
            "original_max_position_embeddings": 128,
            "factor": 1.0,
            "rope_theta": 10000.0,
        },
        attention_bias=False,
        tie_word_embeddings=False,
        pad_token_id=0,
        vision_n_layers=0,
        engram_layer_ids=[],
        compress_ratios=[0, 1, 2],
        kv_source_layer_ids=[-1, 1, 2],
        index_source_layer_ids=[-1, 1, 2],
        candidate_source_layer_id=1,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
    )

    reset_context()
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with (
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True),
            patch("sglang.srt.layers.rotary_embedding.base._is_hip", True),
            patch(
                "sglang.srt.layers.rotary_embedding.rope_variant.get_device",
                return_value="meta",
            ),
        ):
            publish(
                ServerArgs(
                    model_path="dummy",
                    device="cuda",
                    tp_size=tp_size,
                    ep_size=1,
                    moe_a2a_backend="none",
                    page_size=64,
                ),
                role="test",
            )
            group = SimpleNamespace(rank_in_group=0, world_size=tp_size, cpu_group=None)
            get_parallel().override_permanently(
                tp_group=group,
                attn_tp_group=group,
                moe_tp_group=group,
                pp_group=SimpleNamespace(
                    is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
                ),
                moe_ep_group=SimpleNamespace(rank_in_group=0, world_size=1),
            )
            with torch.device("meta"):
                model = DeepseekV4ForCausalLM(cfg)
    finally:
        torch.set_default_dtype(prev_dtype)
        reset_context()
    return cfg, model


def test_real_deepseek_v41_meta_model_exposes_spec_and_layer_seams() -> None:
    """Catch SGLang DeepSeek-V4.1 MQA, indexer, compressor, or MoE layout drift."""
    from sgl_amd_mono.deepseek_v41.spec import (
        MAX_ROWS,
        _indexer_reasons,
        attn_layout_reasons,
        shuffled_layout,
    )

    tp = 4
    cfg, model = _build_meta_deepseek_v41(tp_size=tp)

    inner = model.model
    assert len(inner.layers) == cfg.num_hidden_layers
    assert inner.start_layer == 0
    assert inner.end_layer == cfg.num_hidden_layers
    assert hasattr(inner, "embed_tokens")
    assert hasattr(inner, "norm") and hasattr(inner.norm, "weight")
    assert hasattr(model, "lm_head") and hasattr(model, "logits_processor")

    assert shuffled_layout(layer.self_attn for layer in inner.layers) is False

    hidden = cfg.hidden_size
    local_heads = cfg.num_attention_heads // tp
    moe_inter = cfg.moe_intermediate_size // tp

    for layer_id, layer in enumerate(inner.layers):
        attn = layer.self_attn
        assert attn.compress_ratio == cfg.compress_ratios[layer_id]
        assert attn.q_head_norm is False
        assert attn.fuse_wqa_wkv is True
        assert attn.n_local_heads == local_heads
        assert attn.freqs_cis.dtype == torch.complex64
        assert attn.wqkv_a.weight.device.type == "meta"
        assert tuple(attn.wqkv_a.weight.shape) == (
            cfg.q_lora_rank + cfg.kv_lora_rank,
            hidden,
        )
        assert tuple(attn.wq_b.weight.shape) == (
            local_heads * cfg.head_dim,
            cfg.q_lora_rank,
        )
        assert tuple(attn.wo_a.weight.shape) == (
            cfg.o_lora_rank,
            local_heads * cfg.v_head_dim,
        )
        assert tuple(attn.wo_b.weight.shape) == (hidden, cfg.o_lora_rank)
        assert attn_layout_reasons(f"layer {layer_id}", attn) == []

        if layer_id == 0:
            assert attn.indexer is None
            assert attn.compressor is None
            assert _indexer_reasons(i=layer_id, attn=attn) == []
        else:
            ix = attn.indexer
            assert type(ix).__name__ == "DeepseekV41Indexer"
            assert type(attn.compressor).__name__ == "DeepseekV41Compressor"
            assert ix.is_candidate_source is (layer_id == 1)
            assert ix.uses_candidates is (layer_id == 2)
            assert (ix.candidate_topk_blocks, ix.candidate_block_size) == (
                cfg.candidate_topk_blocks,
                cfg.candidate_block_size,
            )
            assert tuple(ix.wq_b.weight.shape) == (
                cfg.index_n_heads * cfg.index_head_dim,
                cfg.q_lora_rank,
            )
            assert tuple(ix.wk.weight.shape) == (cfg.index_head_dim, cfg.kv_lora_rank)
            assert tuple(ix.weights_proj.weight.shape) == (cfg.index_n_heads, hidden)
            # ROCm builds enable split-K head-weight GEMV (>= MAX_ROWS); CPU leaves it -1
            reasons = _indexer_reasons(i=layer_id, attn=attn)
            if ix.weights_proj_hip_max_tokens >= MAX_ROWS:
                assert reasons == []
            else:
                assert len(reasons) == 1 and "split-K head-weight GEMV" in reasons[0]

        moe = layer.mlp
        assert moe.is_nextn is False
        assert moe.is_hash is False
        assert tuple(moe.experts.w13_weight.shape) == (
            cfg.n_routed_experts,
            2 * moe_inter,
            hidden,
        )
        assert tuple(moe.experts.w2_weight.shape) == (
            cfg.n_routed_experts,
            hidden,
            moe_inter,
        )
        assert moe.shared_experts is not None
        assert hasattr(moe.shared_experts, "gate_up_proj")
        assert hasattr(moe.shared_experts, "down_proj")
