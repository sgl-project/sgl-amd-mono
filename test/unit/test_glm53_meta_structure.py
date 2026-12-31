# SPDX-License-Identifier: Apache-2.0
"""Tier 3 structural smoke test for GLM-5.3 on ``torch.device('meta')``."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch


def _build_meta_glm53(*, tp_size: int = 4):
    from sglang.srt.configs.shared_experts import SharedExpertsConfig
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLM
    from sglang.srt.runtime_context import get_model, get_parallel, reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.test.parallel_groups import publish
    from transformers import PretrainedConfig

    cfg = PretrainedConfig(
        architectures=["GlmMoeDsaForCausalLM"],
        model_type="glm_moe_dsa",
        pad_token_id=0,
        tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=512,
        num_hidden_layers=5,
        first_k_dense_replace=2,
        moe_layer_freq=1,
        num_attention_heads=16,
        num_key_value_heads=16,
        n_routed_experts=16,
        num_experts_per_tok=4,
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        hidden_act="silu",
        rms_norm_eps=1e-5,
        attention_bias=False,
        q_lora_rank=128,
        kv_lora_rank=128,
        qk_nope_head_dim=32,
        qk_rope_head_dim=32,
        v_head_dim=32,
        rope_interleave=True,
        index_n_heads=8,
        index_head_dim=64,
        index_topk=64,
        indexer_rope_interleave=True,
        index_topk_freq=4,
        index_skip_topk_offset=3,
        max_position_embeddings=128,
        use_mla=True,
    )
    quant_cfg = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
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
                    shared_experts=SharedExpertsConfig(
                        num_fused_shared_experts=1, appended_by_layer=True
                    )
                ),
                torch.device("meta"),
            ):
                model = GlmMoeDsaForCausalLM(cfg, quant_config=quant_cfg)
    finally:
        torch.set_default_dtype(prev_dtype)
        reset_context()
    return cfg, model


def test_real_glm53_meta_model_exposes_spec_and_weight_seams() -> None:
    """Catch SGLang GlmMoeDsa MLA, DSA indexer, block-FP8, MoE, or head layout drift."""
    from sgl_amd_mono.glm53.gfx950.weights import is_dense, unshuffled_projections

    tp = 4
    cfg, model = _build_meta_glm53(tp_size=tp)

    inner = model.model
    assert len(inner.layers) == cfg.num_hidden_layers
    assert inner.start_layer == 0
    assert inner.end_layer == cfg.num_hidden_layers
    assert tuple(inner.norm.weight.shape) == (cfg.hidden_size,)

    vocab_shard = cfg.vocab_size // tp
    for module in (inner.embed_tokens, model.lm_head):
        assert type(module.quant_method).__name__ == "UnquantizedEmbeddingMethod"
        assert module.enable_tp is True
        assert module.use_attn_tp_group is False
        assert module.tp_size == tp
        assert tuple(module.weight.shape) == (vocab_shard, cfg.hidden_size)
        si = module.shard_indices
        assert si.org_vocab_end_index - si.org_vocab_start_index == vocab_shard
        assert si.num_org_vocab_padding == 0
        assert si.added_vocab_end_index == si.added_vocab_start_index
    assert inner.embed_tokens.output_dtype is None

    lp = model.logits_processor
    assert callable(lp._get_logits)
    assert lp.do_tensor_parallel_all_gather is True
    assert lp.do_tensor_parallel_all_gather_dp_attn is False
    assert lp.use_attn_tp_group is False
    assert lp.use_fp32_lm_head is False
    assert lp.use_fp32_lm_head_output is False
    assert not lp.logit_scale
    assert not lp.final_logit_softcapping

    hidden = cfg.hidden_size
    mla_heads = cfg.num_attention_heads // tp
    qkv_a_rows = cfg.q_lora_rank + cfg.kv_lora_rank + cfg.qk_rope_head_dim
    dense_inter = cfg.intermediate_size // tp
    moe_inter = cfg.moe_intermediate_size // tp
    fused_experts = cfg.n_routed_experts + 1

    for layer_id, layer in enumerate(inner.layers):
        assert tuple(layer.input_layernorm.weight.shape) == (hidden,)
        assert tuple(layer.post_attention_layernorm.weight.shape) == (hidden,)

        attn = layer.self_attn
        assert attn.fused_qkv_a_proj_with_mqa.weight.device.type == "meta"
        assert tuple(attn.fused_qkv_a_proj_with_mqa.weight.shape) == (
            qkv_a_rows,
            hidden,
        )
        assert tuple(attn.fused_qkv_a_proj_with_mqa.weight_scale_inv.shape) == (
            -(-qkv_a_rows // 128),
            hidden // 128,
        )
        assert tuple(attn.q_a_layernorm.weight.shape) == (cfg.q_lora_rank,)
        assert tuple(attn.kv_a_layernorm.weight.shape) == (cfg.kv_lora_rank,)
        assert tuple(attn.q_b_proj.weight.shape) == (
            mla_heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim),
            cfg.q_lora_rank,
        )
        assert tuple(attn.o_proj.weight.shape) == (hidden, mla_heads * cfg.v_head_dim)
        assert hasattr(attn, "rotary_emb")

        if layer_id < 3:
            indexer = attn.indexer
            assert indexer is not None
            assert hasattr(indexer, "use_gfx950_fused_indexer")
            assert tuple(indexer.wq_b.weight.shape) == (
                cfg.index_n_heads * cfg.index_head_dim,
                cfg.q_lora_rank,
            )
            assert tuple(indexer.wk.weight.shape) == (cfg.index_head_dim, hidden)
            assert tuple(indexer.weights_proj.weight.shape) == (
                cfg.index_n_heads,
                hidden,
            )
            assert tuple(indexer.k_norm.weight.shape) == (cfg.index_head_dim,)
            assert tuple(indexer.k_norm.bias.shape) == (cfg.index_head_dim,)
            assert hasattr(indexer, "rotary_emb")
        else:
            assert attn.indexer is None

        unshuffled = set(unshuffled_projections(layer))
        assert {"fused_qkv_a_proj_with_mqa", "q_b_proj", "o_proj"} <= unshuffled

        mlp = layer.mlp
        if layer_id < cfg.first_k_dense_replace:
            assert is_dense(layer) is True
            assert tuple(mlp.gate_up_proj.weight.shape) == (2 * dense_inter, hidden)
            assert tuple(mlp.down_proj.weight.shape) == (hidden, dense_inter)
            assert {"mlp.gate_up_proj", "mlp.down_proj"} <= unshuffled
        else:
            assert is_dense(layer) is False
            assert tuple(mlp.gate.weight.shape) == (cfg.n_routed_experts, hidden)
            assert tuple(mlp.gate.e_score_correction_bias.shape) == (
                cfg.n_routed_experts,
            )
            assert tuple(mlp.experts.w13_weight.shape) == (
                fused_experts,
                2 * moe_inter,
                hidden,
            )
            assert tuple(mlp.experts.w13_weight_scale_inv.shape) == (
                fused_experts,
                2 * moe_inter // 128,
                hidden // 128,
            )
            assert tuple(mlp.experts.w2_weight.shape) == (
                fused_experts,
                hidden,
                moe_inter,
            )
            assert tuple(mlp.experts.w2_weight_scale_inv.shape) == (
                fused_experts,
                hidden // 128,
                moe_inter // 128,
            )
