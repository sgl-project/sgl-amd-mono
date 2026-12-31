# SPDX-License-Identifier: Apache-2.0
"""Which setups the M3.1 forward accepts, and the defaults it needs."""

from __future__ import annotations

import os

SGLANG_READS = {
    "srt/arg_groups/model_override_base.py": ("model_config_of", "resolving_view"),
    "srt/arg_groups/overrides.py": ("declare_resolution",),
    "srt/environ.py": ("envs", "SGLANG_MINIMAX_M3_AMD_KV_FORMAT"),
    "srt/arg_groups/model_overrides/minimax_m3_hip.py": ("is_m31_quark_export",),
}

ARCHITECTURES = {
    "MiniMaxM3SparseForConditionalGeneration",
    "MiniMaxM3SparseForCausalLM",
}


def is_supported_checkpoint(hf_config):
    """AMD's Quark export, or MiniMax's own checkpoint with NVFP4 experts."""
    from sglang.srt.arg_groups.model_overrides.minimax_m3_hip import (
        is_m31_quark_export,
    )

    quant = getattr(hf_config, "quantization_config", None)
    return is_m31_quark_export(hf_config) or (
        isinstance(quant, dict)
        and quant.get("quant_method") == "mxfp8"
        and quant.get("moe_quant_algo") == "NVFP4"
        and quant.get("moe_quant_format") == "nvfp4-pack-quantized"
    )


def allows_packed_kv():
    """SGLang's own switch between the packed NVFP4 cache and the FP8 one."""
    from sglang.srt.environ import envs

    return envs.SGLANG_MINIMAX_M3_AMD_KV_FORMAT.get().strip().lower() == "auto"


def _serves(server_args, cfg):
    """Whether this launch runs the packed M3.1 forward with DSpark."""
    if cfg.model_forward_backend != "mono" or cfg.speculative_algorithm != "DSPARK":
        return False
    from sglang.srt.arg_groups.model_override_base import model_config_of

    hf = model_config_of(server_args).hf_config
    return (
        bool(ARCHITECTURES.intersection(hf.architectures or ()))
        and is_supported_checkpoint(hf)
        and allows_packed_kv()
    )


def resolve_graph_defaults(server_args, previous):
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import declare_resolution

    cfg = resolving_view(server_args)
    if cfg.cuda_graph_max_bs_prefill is None and _serves(server_args, cfg):
        # Sequence-parallel prefill starts at 4096 rows and never runs inside a graph.
        declare_resolution(
            server_args, "handle_cuda_graph_config", cuda_graph_max_bs_prefill=2048
        )
    previous(server_args)


def resolve_defaults(server_args, previous):
    from sglang.srt.arg_groups.model_override_base import resolving_view

    cfg = resolving_view(server_args)
    if _serves(server_args, cfg):
        _packed_defaults(server_args, cfg)
    previous(server_args)


def _packed_defaults(server_args, cfg):
    from sglang.srt.arg_groups.overrides import declare_resolution
    from sglang.srt.environ import envs

    defaults = {}
    if cfg.page_size is None:
        defaults["page_size"] = 128
    if cfg.kv_cache_dtype == "auto":
        defaults["kv_cache_dtype"] = "fp8_e4m3"
    if cfg.speculative_draft_kv_cache_dtype in (None, "auto"):
        defaults["speculative_draft_kv_cache_dtype"] = "fp8_e4m3"
    if cfg.speculative_draft_attention_backend is None:
        defaults["speculative_draft_attention_backend"] = "triton"
    if defaults:
        declare_resolution(server_args, "handle_model_specific_adjustments", **defaults)

    for field, value in (
        # Fewer launches between the draft and the verify graph.
        (envs.SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE, True),
        (envs.SGLANG_OPT_DSV41_DSPARK_MID_FOLD, True),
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
    if not envs.SGLANG_USE_AITER.get():
        reasons.append("requires AITER")
    if envs.SGLANG_RAGGED_VERIFY_MODE.get() != "static" or cfg.speculative_adaptive:
        reasons.append("requires static verification")
    if os.environ.get("ROCM_QUICK_REDUCE_QUANTIZATION", "NONE").upper() != "NONE":
        # The ROCm image exports INT8. SGLang has already set INT4 here if it was unset.
        reasons.append("requires ROCM_QUICK_REDUCE_QUANTIZATION=NONE")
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
    prefill = cfg.cuda_graph_config.prefill
    largest = max(prefill.bs or [prefill.max_bs or 0])
    if prefill.backend != "disabled" and largest > 4096:
        # Captured as one long prompt, these record an index query that short prompts can't score.
        reasons.append("supports prefill graphs up to 4096 rows")
    if cfg.attention_backend != "triton" or cfg.moe_runner_backend not in (
        "auto",
        "aiter",
    ):
        reasons.append("requires Triton attention and AITER experts")
    return reasons
