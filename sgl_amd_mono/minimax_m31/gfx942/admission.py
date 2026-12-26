# SPDX-License-Identifier: Apache-2.0
"""What the gfx942 (MI300X) launches of MiniMax-M3.1-Flash serve, and why a setup is
refused.

They are built for one setup: the Quark MXFP4 export of the checkpoint
(``amd/MiniMax-M3.1-Flash-Quark-MXFP4``: MXFP4 routed experts next to MXFP8
attention, dense-MLP and shared-expert linears) on four cards (``--tp-size 4``: a
card holds 16 of the 64 query heads, one KV head and one index head, and a quarter
of every expert's and MLP's intermediate), and DSpark verify steps of 8 rows a
request (the bonus token and the block's 7 draft tokens), of one to four requests
(``WIDTHS``). Every other step runs SGLang's forward.

``config_reasons`` is gfx942's part of the spec's ``config_disable_reasons``. SGLang
collects every rank's reasons before a launch is built and refuses the start on all
ranks when one has any, so nothing here raises: a condition that does not hold is a
reason.
"""

from __future__ import annotations

import importlib.util

from sgl_amd_mono.common.arch import BLOCKS

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/arg_groups/fields/*.py": (
        "tp_size",
        "speculative_algorithm",
        "speculative_num_draft_tokens",
        "kv_cache_dtype",
        "enable_hisparse",
        "expert_distribution_recorder_mode",
        "enable_aiter_allreduce_fusion",
        "disable_custom_all_reduce",
        "enable_deterministic_inference",
    ),
    "srt/environ.py": (
        "SGLANG_USE_AITER",
        "SGLANG_SIMULATE_UNIFORM_EXPERTS",
        "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS",
        "SGLANG_MINIMAX_M3_INDEX_TOPK_FREQ",
    ),
}

TP = 4
TP_SIZES = (TP,)
# a DSpark verify request's rows: the bonus token and the block's 7 draft tokens
# (--speculative-num-draft-tokens, the block size + 1)
VERIFY_ROWS = 8
# the launch widths: a step of one to four requests, each at its own rows (a wider
# launch would run it with pad rows). Another width is another entry here: the spec's
# device limits, the buffers the build allocates and the steps the forward takes all
# follow from this one tuple
WIDTHS = (8, 16, 24, 32)
# the workgroups that must be resident at once: the largest grid of the launches
# (the FFN layer launch's ``layout.GRID``, a workgroup a compute unit of an MI300X;
# the front's and the select's run on ``BLOCKS``). A unit test holds it to them
RESIDENT_BLOCKS = 304
assert RESIDENT_BLOCKS >= BLOCKS
# the speculative decoding the launches serve, as server arguments
SERVED = "--speculative-algorithm DSPARK --speculative-dspark-block-size 7"

# The checkpoint's text config the launches are built for. A rank's share at TP4:
# 16 query heads of 128 (o_proj reads 2048 columns), one KV and one index head, 768
# of an expert's 3072 intermediate columns, 3072 of a dense MLP's 12288
HIDDEN = 6144
LAYERS = 60
DENSE_LAYERS = 3  # layers 0 to 2 run a dense MLP, the 57 after them the MoE
HEADS, KV_HEADS, HEAD_DIM = 64, 4, 128
EXPERTS, TOPK = 128, 4
VOCAB = 200064
TEXT_CONFIG = (
    ("hidden_size", HIDDEN),
    ("num_hidden_layers", LAYERS),
    ("num_attention_heads", HEADS),
    ("num_key_value_heads", KV_HEADS),
    ("head_dim", HEAD_DIM),
    ("intermediate_size", 3072),
    ("shared_intermediate_size", 3072),
    ("dense_intermediate_size", 12288),
    ("num_local_experts", EXPERTS),
    ("num_experts_per_tok", TOPK),
    ("n_shared_experts", 1),
    ("routed_scaling_factor", 2.0),
    ("scoring_func", "sigmoid"),
    ("use_routing_bias", True),
    ("hidden_act", "swigluoai"),
    ("swiglu_alpha", 1.702),
    ("swiglu_limit", 7.0),
    ("use_gemma_norm", True),
    ("rms_norm_eps", 1e-6),
    ("use_qk_norm", True),
    ("qk_norm_type", "per_head"),
    ("rotary_dim", 64),
    ("vocab_size", VOCAB),
)
# its sparse attention: every layer picks the 16 best blocks of 128 tokens with one
# index head a rank (max score; the block of the current position always counts),
# and adds no index value to the attention output
SPARSE_BLOCK, SPARSE_TOPK = 128, 16
SPARSE_ATTENTION = (
    ("use_sparse_attention", True),
    ("sparse_index_dim", HEAD_DIM),
    ("sparse_num_index_heads", KV_HEADS),
    ("sparse_topk_blocks", SPARSE_TOPK),
    ("sparse_block_size", SPARSE_BLOCK),
    ("sparse_score_type", "max"),
    ("sparse_init_block", 0),
    ("sparse_local_block", 1),
)

# What the spec's ``Requirements`` state, as SGLang checks them for every spec
DTYPES = frozenset({"bfloat16"})
# the decode-phase backend whose KV, index-key and req_to_token layout the launches read
ATTENTION_BACKENDS = frozenset({"triton"})
SERVER_ARGS = {
    # the launches read and write SGLang's bf16 K, V and index-key pools
    "kv_cache_dtype": frozenset({"auto", "bf16", "bfloat16"}),
    "enable_hisparse": frozenset({False}),
    # the launches record no expert distribution
    "expert_distribution_recorder_mode": frozenset({None}),
    # A layer's inter-card sums are AITER's custom all-reduce (the four ranks' bf16
    # parts added in f32 in rank order, rounded once), each followed by SGLang's add
    # and norm: what the hand-offs take and return and the launches' sums reproduce.
    # The fused all-reduce + norm computes the layer boundary another way, and
    # without the custom all-reduce the sums go through NCCL, which rounds otherwise
    "enable_aiter_allreduce_fusion": frozenset({False}),
    "disable_custom_all_reduce": frozenset({False}),
    # Deterministic inference changes SGLang's own arithmetic: its sparse attention
    # then splits a row's blocks the same way at every row count, where the launches
    # reproduce the split of each width. What the launches are held to is SGLang
    # without it
    "enable_deterministic_inference": frozenset({False}),
}
ENV = {
    # the FP8 linears as AITER's block-scale GEMM keeps them, and its all-reduce
    "SGLANG_USE_AITER": True,
    # benchmark routing overrides: the launches route with the model's own router
    "SGLANG_SIMULATE_UNIFORM_EXPERTS": False,
    "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": False,
    # every layer selects its own blocks
    "SGLANG_MINIMAX_M3_INDEX_TOPK_FREQ": 1,
}


def text_config(hf_config):
    return getattr(hf_config, "text_config", None) or hf_config


def quantization_config(hf_config):
    """The checkpoint's ``quantization_config``: at the top level of the
    vision-language config, or in its text config."""
    return getattr(hf_config, "quantization_config", None) or getattr(
        text_config(hf_config), "quantization_config", None
    )


def is_quark_export(hf_config) -> bool:
    """The Quark MXFP4 export of M3.1: MXFP4 routed experts (fp4, groups of 32, e8m0
    scales) next to attention, dense-MLP and shared-expert linears that stay MXFP8
    (fp8, block [1, 32], e8m0 scales), the test of SGLang's ``is_m31_quark_export``.
    The MiniMax-M3 Quark export lists no MXFP8 layer."""
    q = quantization_config(hf_config)
    if not isinstance(q, dict) or str(q.get("quant_method", "")).lower() != "quark":
        return False
    experts = ((q.get("global_quant_config") or {}).get("weight")) or {}
    if (
        experts.get("dtype") != "fp4"
        or experts.get("group_size") != 32
        or experts.get("scale_format") != "e8m0"
    ):
        return False
    for layer in (q.get("layer_quant_config") or {}).values():
        w = (layer or {}).get("weight") or {}
        if (
            w.get("dtype") in ("fp8_e4m3", "fp8_e4m3fn")
            and w.get("block_size") == [1, 32]
            and "e8m0" in str(w.get("scale_type") or "")
        ):
            return True
    return False


def _checkpoint_reason(hf_config) -> str | None:
    if is_quark_export(hf_config):
        return None
    q = quantization_config(hf_config)
    method = q.get("quant_method") if isinstance(q, dict) else None
    if isinstance(q, dict) and str(q.get("moe_quant_algo", "")).upper() == "NVFP4":
        got = "the NVFP4 checkpoint, which SGLang serves on gfx950 only"
    else:
        got = f"quant_method {method!r} without that layout"
    return (
        "gfx942 runs the Quark MXFP4 export of MiniMax-M3.1-Flash only (MXFP4 routed "
        f"experts next to MXFP8 linears): got {got}"
    )


def _model_reasons(hf_config) -> list[str]:
    """Where the checkpoint's text config is not the one the launches are built for."""
    t = text_config(hf_config)
    reasons = [
        f"config {key}={getattr(t, key, None)!r}, built for {want!r}"
        for key, want in TEXT_CONFIG
        if getattr(t, key, None) != want
    ]
    freq = getattr(t, "moe_layer_freq", None)
    dense = None if freq is None else [i for i, f in enumerate(freq) if f == 0]
    if freq is None or len(freq) != LAYERS or dense != list(range(DENSE_LAYERS)):
        reasons.append(
            f"config moe_layer_freq: dense MLP layers {dense}, built for layers 0 to "
            f"{DENSE_LAYERS - 1} of {LAYERS}"
        )
    sparse = getattr(t, "sparse_attention_config", None)
    if not isinstance(sparse, dict):
        return reasons + ["config sparse_attention_config: none, built for one"]
    reasons += [
        f"config sparse_attention_config.{key}={sparse.get(key)!r}, built for {want!r}"
        for key, want in SPARSE_ATTENTION
        if sparse.get(key) != want
    ]
    for key in ("sparse_attention_freq", "sparse_disable_index_value"):
        flags = sparse.get(key)
        if flags is None or len(flags) != LAYERS or not all(flags):
            reasons.append(
                f"config sparse_attention_config.{key}: built for every one of the "
                f"{LAYERS} layers set"
            )
    return reasons


def config_reasons(cfg, hf_config) -> list[str]:
    """What gfx942 refuses before the weights load: what ``Requirements`` cannot
    state. Another checkpoint is refused by that alone."""
    reason = _checkpoint_reason(hf_config)
    if reason is not None:
        return [reason]
    reasons = _model_reasons(hf_config)
    algorithm = cfg.speculative_algorithm
    if algorithm != "DSPARK":
        reasons.append(
            f"speculative algorithm {algorithm}: the gfx942 launches serve only "
            f"DSpark verify steps of {VERIFY_ROWS} rows a request ({SERVED}); "
            + (
                "decode steps without speculative decoding are not built"
                if algorithm is None
                else "another draft's verify steps are not built"
            )
        )
    elif cfg.speculative_num_draft_tokens != VERIFY_ROWS:
        reasons.append(
            f"--speculative-num-draft-tokens {cfg.speculative_num_draft_tokens}: the "
            f"gfx942 launches serve only DSpark verify steps of {VERIFY_ROWS} rows a "
            f"request ({SERVED})"
        )
    if importlib.util.find_spec("flydsl") is None:
        reasons.append("needs FlyDSL")
    return reasons
