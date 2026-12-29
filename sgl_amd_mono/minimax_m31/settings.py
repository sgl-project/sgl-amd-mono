# SPDX-License-Identifier: Apache-2.0
"""Defaults for the selected MiniMax provider, before SRT resolves page geometry."""

from __future__ import annotations

import os

SGLANG_READS = {
    "srt/arg_groups/model_override_base.py": ("model_config_of", "resolving_view"),
    "srt/arg_groups/overrides.py": ("declare_resolution",),
    "srt/environ.py": ("envs",),
    "srt/arg_groups/model_overrides/minimax_m3_hip.py": ("is_m31_quark_export",),
}


def resolve_defaults(server_args, previous):
    from sglang.srt.arg_groups.model_override_base import resolving_view

    cfg = resolving_view(server_args)
    if cfg.model_forward_backend == "mono" and cfg.speculative_algorithm == "DSPARK":
        from sglang.srt.arg_groups.model_override_base import model_config_of
        from sglang.srt.arg_groups.model_overrides.minimax_m3_hip import (
            is_m31_quark_export,
        )
        from sglang.srt.environ import envs

        hf = model_config_of(server_args).hf_config
        if (
            any(
                arch
                in {
                    "MiniMaxM3SparseForConditionalGeneration",
                    "MiniMaxM3SparseForCausalLM",
                }
                for arch in (hf.architectures or ())
            )
            and is_m31_quark_export(hf)
            and envs.SGLANG_MINIMAX_M3_AMD_KV_FORMAT.get().strip().lower()
            in ("auto", "nvfp4")
        ):
            _packed_defaults(server_args, cfg, envs)
    previous(server_args)


def _packed_defaults(server_args, cfg, envs):
    from sglang.srt.arg_groups.overrides import declare_resolution

    defaults = {}
    if cfg.page_size is None:
        defaults["page_size"] = 128
    if cfg.speculative_draft_kv_cache_dtype in (None, "auto"):
        defaults["speculative_draft_kv_cache_dtype"] = "fp8_e4m3"
    if cfg.speculative_draft_attention_backend is None:
        defaults["speculative_draft_attention_backend"] = "triton"
    if defaults:
        declare_resolution(server_args, "handle_model_specific_adjustments", **defaults)

    # The provider performs full-precision TP reductions and keeps draft
    # and acceptance RNG streams synchronized across the four ranks.
    os.environ.setdefault("ROCM_QUICK_REDUCE_QUANTIZATION", "NONE")
    for field, value in (
        (envs.SGLANG_ENABLE_MINIMAX_M3_AMD_QUICK_REDUCE_INT4, False),
        (envs.SGLANG_SYNC_TOKEN_IDS_ACROSS_TP, True),
        (envs.SGLANG_SPEC_TP_SYNC, "rng"),
        (envs.SGLANG_OPT_USE_BF16_ROUTER_GEMM, False),
        (envs.SGLANG_AITER_CAPTURE_COPY_IN, True),
        (envs.SGLANG_MINIMAX_M3_INDEXER_CP, True),
        (envs.SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE, True),
        (envs.SGLANG_OPT_DSV41_DSPARK_MID_FOLD, True),
        (envs.SGLANG_OPT_DSV41_DSPARK_POST_FOLD, True),
        (envs.SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS, True),
        (envs.SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW, True),
    ):
        if not field.is_set():
            field.set(value)


def packed_disable_reasons(cfg):
    from sglang.srt.environ import envs

    reasons = []
    if (
        not cfg.speculative_use_block_verification
        or cfg.speculative_num_draft_tokens != 8
    ):
        reasons.append("requires DSpark-7 block verification (8 target rows)")
    if cfg.page_size != 128 or cfg.kv_cache_dtype != "fp8_e4m3":
        reasons.append(
            "requires page size 128 with the FP8 dtype sentinel for packed NVFP4"
        )
    if (
        cfg.speculative_draft_kv_cache_dtype != "fp8_e4m3"
        or cfg.speculative_draft_attention_backend != "triton"
    ):
        reasons.append("requires a Triton FP8 E4M3 draft")
    if not envs.SGLANG_USE_AITER.get() or not envs.SGLANG_MINIMAX_M3_INDEXER_CP.get():
        reasons.append("requires AITER and indexer context parallelism")
    if envs.SGLANG_RAGGED_VERIFY_MODE.get() != "static" or cfg.speculative_adaptive:
        reasons.append("requires static verification")
    if os.environ.get("ROCM_QUICK_REDUCE_QUANTIZATION", "NONE").upper() != "NONE":
        reasons.append("requires uncompressed TP reductions")
    if (
        cfg.enable_layernorm_sp
        or cfg.enable_attn_tp_input_scattered
        or cfg.enable_two_batch_overlap
        or cfg.enable_single_batch_overlap
        or cfg.enable_torch_compile
        or cfg.enable_dynamic_chunking
    ):
        reasons.append("requires local TP4 boundaries and static chunking")
    if (
        cfg.chunked_prefill_size is not None
        and not 1 <= cfg.chunked_prefill_size <= 32768
        or cfg.max_prefill_tokens is not None
        and cfg.max_prefill_tokens > 32768
    ):
        reasons.append("supports up to 32768 prefill rows")
    if cfg.attention_backend != "triton" or cfg.moe_runner_backend not in (
        "auto",
        "aiter",
    ):
        reasons.append("requires Triton attention and AITER experts")
    return reasons
