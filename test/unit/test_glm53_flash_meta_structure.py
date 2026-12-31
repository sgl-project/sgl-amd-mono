# SPDX-License-Identifier: Apache-2.0
"""Tier 3 structural smoke test for GLM-5.3-Flash on ``torch.device('meta')``."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch


def _build_meta_glm53_flash(*, tp_size: int = 4):
    from sglang.srt.configs.glm5_next import Glm5NextConfig, Glm5NextTextConfig
    from sglang.srt.configs.shared_experts import SharedExpertsConfig
    from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
    from sglang.srt.runtime_context import get_model, get_parallel, reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.test.parallel_groups import publish

    text_cfg = Glm5NextTextConfig(
        architectures=["Glm5NextForConditionalGeneration"],
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=256,
        num_hidden_layers=4,
        first_k_dense_replace=2,
        moe_layer_freq=1,
        num_attention_heads=16,
        n_routed_experts=16,
        num_experts_per_tok=4,
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        q_lora_rank=128,
        kv_lora_rank=64,
        qk_nope_head_dim=32,
        qk_rope_head_dim=0,
        v_head_dim=32,
        swiglu_limit=10.0,
        mhc=True,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        index_n_heads=8,
        index_head_dim=32,
        index_topk=64,
        index_kpool=4,
        index_kpool_compress=True,
        index_kpool_always_select_tail=True,
        layer_types=[
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
        linear_attn_config={
            "num_heads": 16,
            "head_dim": 32,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
            "kda_layers": [0, 2],
            "full_attn_layers": [1, 3],
        },
        max_position_embeddings=128,
    )

    reset_context()
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with (
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True),
            patch("sglang.srt.layers.rotary_embedding.base._is_hip", True),
        ):
            publish(
                ServerArgs(
                    model_path="dummy",
                    device="cuda",
                    tp_size=tp_size,
                    ep_size=1,
                    moe_a2a_backend="none",
                    language_only=True,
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
            with (
                get_model().override(
                    shared_experts=SharedExpertsConfig(num_fused_shared_experts=1)
                ),
                torch.device("meta"),
            ):
                model = Glm5NextForConditionalGeneration(
                    Glm5NextConfig(
                        architectures=["Glm5NextForConditionalGeneration"],
                        text_config=text_cfg.to_dict(),
                        vision_config={"swiglu_limit": 10.0},
                    )
                )
    finally:
        torch.set_default_dtype(prev_dtype)
        reset_context()
    return text_cfg, model


def test_real_glm53_flash_meta_model_exposes_spec_and_weight_seams() -> None:
    """Catch SGLang Glm5Next mHC, KDA, DSA IndexerKPool, or MoE layout drift."""
    tp = 4
    cfg, model = _build_meta_glm53_flash(tp_size=tp)

    inner = model.model
    assert len(inner.layers) == cfg.num_hidden_layers
    assert hasattr(inner, "embed_tokens")
    assert hasattr(inner, "norm") and hasattr(inner.norm, "weight")
    assert hasattr(model, "lm_head") and hasattr(model, "logits_processor")

    hidden = cfg.hidden_size
    hc_mult = cfg.hc_mult
    hc_mix = hc_mult * (2 + hc_mult)
    mla_heads = cfg.num_attention_heads // tp
    kda_heads = cfg.linear_attn_config["num_heads"] // tp
    kda_dim = cfg.linear_attn_config["head_dim"]
    kda_proj = kda_heads * kda_dim
    # fused [q | k | v | beta | f_a | g_a] input projection
    kda_in_rows = 3 * kda_proj + kda_heads + 2 * kda_dim
    dense_inter = cfg.intermediate_size // tp
    moe_inter = cfg.moe_intermediate_size // tp
    fused_experts = cfg.n_routed_experts + 1

    for layer_id, layer in enumerate(inner.layers):
        for prefix in ("hc_attn", "hc_ffn"):
            assert tuple(getattr(layer, f"{prefix}_fn").shape) == (
                hc_mix,
                hc_mult * hidden,
            )
            assert tuple(getattr(layer, f"{prefix}_scale").shape) == (3,)
            assert tuple(getattr(layer, f"{prefix}_base").shape) == (hc_mix,)
        assert tuple(layer.input_layernorm.weight.shape) == (hidden,)
        assert tuple(layer.post_attention_layernorm.weight.shape) == (hidden,)

        attn = layer.self_attn
        if layer_id in cfg.linear_attn_config["kda_layers"]:
            assert attn.do_fuse_qkvbfg is True
            assert attn.fused_qkvbfg_a_proj.weight.device.type == "meta"
            assert tuple(attn.fused_qkvbfg_a_proj.weight.shape) == (kda_in_rows, hidden)
            assert tuple(attn.fused_fg_b_proj.weight.shape) == (2, kda_proj, kda_dim)
            assert tuple(attn.qkv_conv1d.weight.shape) == (3 * kda_proj, 1, 4)
            assert attn.qkv_conv1d.bias is None
            assert tuple(attn.A_log.shape) == (1, 1, kda_heads, 1)
            assert attn.A_log.dtype == torch.float32
            assert tuple(attn.dt_bias.shape) == (kda_proj,)
            assert attn.dt_bias.dtype == torch.float32
            assert tuple(attn.o_norm.weight.shape) == (kda_dim,)
            assert tuple(attn.o_proj.weight.shape) == (hidden, kda_proj)
        else:
            assert tuple(attn.fused_qkv_a_proj_with_mqa.weight.shape) == (
                cfg.q_lora_rank + cfg.kv_lora_rank,
                hidden,
            )
            assert tuple(attn.q_a_layernorm.weight.shape) == (cfg.q_lora_rank,)
            assert tuple(attn.kv_a_layernorm.weight.shape) == (cfg.kv_lora_rank,)
            assert tuple(attn.q_b_proj.weight.shape) == (
                mla_heads * cfg.qk_nope_head_dim,
                cfg.q_lora_rank,
            )
            assert tuple(attn.kv_b_proj.weight.shape) == (
                mla_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim),
                cfg.kv_lora_rank,
            )
            assert tuple(attn.o_proj.weight.shape) == (
                hidden,
                mla_heads * cfg.v_head_dim,
            )
            indexer = attn.indexer
            assert type(indexer).__name__ == "IndexerKPool"
            assert tuple(indexer.wk.weight.shape) == (cfg.index_head_dim, hidden)
            assert tuple(indexer.wq_b.weight.shape) == (
                cfg.index_n_heads * cfg.index_head_dim,
                cfg.q_lora_rank,
            )
            assert tuple(indexer.weights_proj.weight.shape) == (
                cfg.index_n_heads,
                hidden,
            )
            assert tuple(indexer.index_kpool_compress_gate.shape) == (
                cfg.index_head_dim,
                hidden,
            )
            assert tuple(indexer.index_kpool_compress_ape.shape) == (
                cfg.index_kpool,
                cfg.index_head_dim,
            )
            assert tuple(indexer.k_norm.weight.shape) == (cfg.index_head_dim,)
            assert tuple(indexer.k_norm.bias.shape) == (cfg.index_head_dim,)

        mlp = layer.mlp
        if layer_id < cfg.first_k_dense_replace:
            assert tuple(mlp.gate_up_proj.weight.shape) == (2 * dense_inter, hidden)
            assert tuple(mlp.down_proj.weight.shape) == (hidden, dense_inter)
            assert mlp.swiglu_limit == cfg.swiglu_limit
        else:
            assert mlp.num_fused_shared_experts == 1
            assert tuple(mlp.gate.weight.shape) == (cfg.n_routed_experts, hidden)
            assert tuple(mlp.gate.e_score_correction_bias.shape) == (
                cfg.n_routed_experts,
            )
            assert tuple(mlp.experts.w13_weight.shape) == (
                fused_experts,
                2 * moe_inter,
                hidden,
            )
            assert tuple(mlp.experts.w2_weight.shape) == (
                fused_experts,
                hidden,
                moe_inter,
            )
