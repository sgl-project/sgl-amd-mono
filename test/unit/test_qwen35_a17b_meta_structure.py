# SPDX-License-Identifier: Apache-2.0
"""Tier 3 structural smoke test for Qwen3.5-A17B block-FP8 on ``torch.device('meta')``."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch

_BLOCK = 128


def _build_meta_qwen35(*, tp_size: int = 4):
    from sglang.srt.configs.qwen3_5 import Qwen3_5MoeConfig, Qwen3_5MoeTextConfig
    from sglang.srt.configs.shared_experts import SharedExpertsConfig
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.srt.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration
    from sglang.srt.runtime_context import get_model, get_parallel, reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.test.parallel_groups import publish

    text_cfg = Qwen3_5MoeTextConfig(
        vocab_size=256,
        hidden_size=512,
        num_hidden_layers=4,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        full_attention_interval=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        linear_num_key_heads=8,
        linear_key_head_dim=128,
        linear_num_value_heads=16,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=16,
        num_experts_per_tok=10,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        decoder_sparse_step=1,
        norm_topk_prob=True,
        rope_parameters={
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
        },
    )
    quant_cfg = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[_BLOCK, _BLOCK],
        ignored_layers=["in_proj_ba", "gate", "shared_expert_gate", "lm_head"],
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
                        num_fused_shared_experts=1,
                        appended_by_layer=True,
                    )
                ),
                torch.device("meta"),
            ):
                model = Qwen3_5MoeForConditionalGeneration(
                    Qwen3_5MoeConfig(text_config=text_cfg.to_dict()),
                    quant_config=quant_cfg,
                )
    finally:
        torch.set_default_dtype(prev_dtype)
        reset_context()
    return text_cfg, model


def _assert_block_fp8(module, rows: int, cols: int) -> None:
    assert module.weight.device.type == "meta"
    assert module.weight.dtype == torch.float8_e4m3fn
    assert tuple(module.weight.shape) == (rows, cols)
    assert module.weight_scale_inv.dtype == torch.float32
    assert tuple(module.weight_scale_inv.shape) == (rows // _BLOCK, cols // _BLOCK)
    assert getattr(module, "bias", None) is None


def test_real_qwen35_meta_model_exposes_block_fp8_spec_and_runner_seams() -> None:
    """Catch SGLang Qwen3.5 module-tree, GDN/attention shard, or fused-MoE layout drift."""
    tp = 4
    cfg, model = _build_meta_qwen35(tp_size=tp)

    assert hasattr(model, "is_mrope_enabled")
    assert hasattr(model, "lm_head") and hasattr(model, "logits_processor")

    inner = model.model
    assert hasattr(inner, "embed_tokens")
    assert type(inner.norm).__name__ == "GemmaRMSNorm"
    assert hasattr(inner.norm, "weight") and hasattr(inner.norm, "variance_epsilon")
    assert len(inner.layers) == cfg.num_hidden_layers

    hidden = cfg.hidden_size
    fused_experts = cfg.num_experts + 1
    expert_inter = cfg.moe_intermediate_size // tp

    key_dim = (cfg.linear_num_key_heads // tp) * cfg.linear_key_head_dim
    val_heads = cfg.linear_num_value_heads // tp
    val_dim = val_heads * cfg.linear_value_head_dim
    conv_dim = 2 * key_dim + val_dim
    qkvz_rows = conv_dim + val_dim

    q_shard = (cfg.num_attention_heads // tp) * cfg.head_dim
    kv_shard = (cfg.num_key_value_heads // tp) * cfg.head_dim
    # output gate doubles the Q rows in qkv_proj
    fa_qkv_rows = 2 * q_shard + 2 * kv_shard

    for layer_id, layer in enumerate(inner.layers):
        assert layer.layer_id == layer_id
        for norm_name in ("input_layernorm", "post_attention_layernorm"):
            norm = getattr(layer, norm_name)
            assert type(norm).__name__ == "GemmaRMSNorm"
            assert hasattr(norm, "weight") and hasattr(norm, "variance_epsilon")

        mlp = layer.mlp
        assert mlp.enable_shared_expert_fusion is True
        assert mlp.num_fused_shared_experts == 1
        assert mlp.reduce_results is False
        assert mlp.gate.weight.dtype == torch.bfloat16
        assert tuple(mlp.gate.weight.shape) == (cfg.num_experts, hidden)
        assert hasattr(mlp.shared_expert_gate, "weight")
        assert callable(mlp._shared_expert_scale)
        assert callable(mlp._append_shared_to_topk_output)
        assert mlp.topk.topk_config.top_k == cfg.num_experts_per_tok
        assert mlp.topk.topk_config.renormalize is True

        experts = mlp.experts
        assert experts.w13_weight.dtype == torch.float8_e4m3fn
        assert tuple(experts.w13_weight.shape) == (
            fused_experts,
            2 * expert_inter,
            hidden,
        )
        assert experts.w13_weight_scale_inv.dtype == torch.float32
        assert tuple(experts.w13_weight_scale_inv.shape) == (
            fused_experts,
            (2 * expert_inter) // _BLOCK,
            hidden // _BLOCK,
        )
        assert experts.w2_weight.dtype == torch.float8_e4m3fn
        assert tuple(experts.w2_weight.shape) == (fused_experts, hidden, expert_inter)
        assert experts.w2_weight_scale_inv.dtype == torch.float32
        assert tuple(experts.w2_weight_scale_inv.shape) == (
            fused_experts,
            hidden // _BLOCK,
            expert_inter // _BLOCK,
        )

        if layer_id % cfg.full_attention_interval != cfg.full_attention_interval - 1:
            gdn = layer.linear_attn
            _assert_block_fp8(gdn.in_proj_qkvz, qkvz_rows, hidden)
            assert gdn.in_proj_ba.weight.dtype == torch.bfloat16
            assert tuple(gdn.in_proj_ba.weight.shape) == (2 * val_heads, hidden)
            assert tuple(gdn.conv1d.weight.shape) == (
                conv_dim,
                1,
                cfg.linear_conv_kernel_dim,
            )
            _assert_block_fp8(gdn.out_proj, hidden, val_dim)
            assert tuple(gdn.A_log.shape) == (val_heads,)
            assert tuple(gdn.dt_bias.shape) == (val_heads,)
            assert hasattr(gdn.norm, "weight") and hasattr(gdn.norm, "eps")
        else:
            _assert_block_fp8(layer.qkv_proj, fa_qkv_rows, hidden)
            _assert_block_fp8(layer.o_proj, hidden, q_shard)
            assert hasattr(layer, "attn")
            assert callable(layer._prepare_qkv_gate)
