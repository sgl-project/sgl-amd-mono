# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 4 on gfx950: the decode monokernel spec and its forward (RFC
sgl-project/sglang#43949).

A routed decode step (1, 2 or 4 rows) runs ``PixtralForConditionalGeneration``'s
text model as: the embedding and the dense layer 0 with SGLang's modules, the 71 MoE
layers as one persistent launch each (``runner.Ml4Runner.run_step``), then SGLang's
final norm and logits processor. That is ``DeepseekV2ForCausalLM.forward`` with the
MoE layers replaced; every other step (prefill, mixed, wider decode) runs SGLang's
forward unchanged. Each launch runs the input norm, the latent and query projections
with SSMax and RoPE, the DSA indexer (its projections, index-key write, scores and
exact top-2048), the sparse MLA, o_proj, the softmax top-4 router, the shared and
routed MXFP4 experts and both TP all-reduces.

Contracts with SGLang's Mistral Large 4 model (sgl-project/sglang#47271, with the
MXFP4 checkpoint's gfx950 path of #53101; neither is in main yet):

- The index keys are stored unrotated: the kernels write and score them without the
  indexer's Hadamard, which SGLang applies by default. Refused unless
  ``text_config.index_apply_hadamard`` is false
  (``--json-model-override-args '{"text_config": {"index_apply_hadamard": false}}'``).
- The latent and index caches are read in place: 64-token pages, raw e4m3 latent
  rows [slots, 1, 576], and SGLang's preshuffled FP8 index keys with ue8m0 scales.
- The kernels' DSA top-k is built for the server's whole context. Without the
  indexer's context parallelism (at TP8; TP4 runs it), that is one 16384-key
  selection leaf per 16384 keys of capacity, paid at every decode step whatever the
  request's real context: at SGLang's default 1M-token context the indexer layers
  run about 1.4x slower than at 262144. So at TP8 a larger context is refused
  (``--context-length 262144``); TP4 serves any context.
- Numerics differ from SGLang's layer (``weights``): kv_a, W_UK / W_UV and the
  indexer's wk are requantized to 128-row-block e4m3 and the shared expert from FP8
  to MXFP4, as vLLM does. Per-layer output cosine 0.992 to 0.998 against SGLang's
  layer; the router's top-4 differs only at near-ties.
"""

from __future__ import annotations

import importlib.util

import torch

try:
    from sglang.kernels.plugin_kernels.amd.spec import (
        DeviceLimits,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import (
        DeviceLimits,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )

# vLLM's decode widths; an 8-row launch is correct but slower than SGLang's layers
WIDTHS = (1, 2, 4)
TP_SIZES = (4, 8)
# one workgroup per CU, all co-resident
BLOCKS = 256
# vLLM's deployment context for Mistral Large 4: the largest a TP size without the
# indexer's context parallelism serves (see the module docstring)
MAX_CONTEXT = 262144
# the TP sizes that run the indexer with context parallelism (runner.Ml4Runner.setup)
INDEXER_CP_TP_SIZES = (4,)

# the text model's config values the kernels are built for (gfx950/mono/geometry_config.py)
TEXT_CONFIG = dict(
    model_type="mistral_large_4",
    hidden_size=6144,
    num_attention_heads=64,
    kv_lora_rank=512,
    qk_rope_head_dim=64,
    v_head_dim=128,
    n_routed_experts=128,
    num_experts_per_tok=4,
    index_topk=2048,
    index_n_heads=32,
    index_head_dim=128,
)

# The SGLang names this module reads (test/unit/test_contract.py pins them). The
# Mistral Large 4 model's own names (the decoder layers' attention and indexer
# attributes, read in weights.py) are in SGLang's mistral_large_4.py of
# sgl-project/sglang#47271, not in main yet: they are read by name and a model
# without them is refused (``_model_disable_reasons``).
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "DeviceLimits",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
        "widths",
        "deadline_s",
    ),
    "srt/arg_groups/fields/*.py": (
        "page_size",
        "kv_cache_dtype",
        "enable_hisparse",
        "expert_distribution_recorder_mode",
    ),
    "srt/environ.py": (
        "SGLANG_SIMULATE_UNIFORM_EXPERTS",
        "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS",
    ),
    "srt/configs/model_config.py": ("context_len",),
    "srt/layers/attention/dsa_backend.py": ("forward_metadata", "real_page_table"),
    # the indexer's switch for the Hadamard the kernels leave out (getattr(config, ...))
    "srt/layers/attention/dsa/dsa_indexer.py": ('"index_apply_hadamard"',),
    "srt/layers/layer_boundary/__init__.py": ("get_attn_tp_context",),
    "srt/layers/layer_boundary/adapters/attention.py": ("maybe_input_scattered",),
    "srt/layers/layer_boundary/residual/batch.py": (
        "start",
        "fold",
        "take_output",
        "clear",
    ),
    "srt/model_executor/forward_batch_info.py": ("out_cache_loc",),
    "srt/model_executor/forward_context.py": (
        "get_attn_backend",
        "get_token_to_kv_pool",
    ),
    "srt/models/deepseek_v2.py": (
        "embed_tokens",
        "layers",
        "norm",
        "logits_processor",
        "lm_head",
    ),
    "srt/runtime_context.py": (
        "get_parallel",
        "process_model_config",
        '"tp_rank"',
        '"tp_size"',
        '"tp_group"',
    ),
    "srt/distributed/parallel_state.py": ("cpu_group",),
    "srt/utils/common.py": ("BumpAllocator",),
}


def _text(hf_config):
    return getattr(hf_config, "text_config", None)


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    """What ``SPEC.requires`` cannot state: the nested text config, unrotated index
    keys, 64-token pages and FlyDSL."""
    tc = _text(hf_config)
    if tc is None:
        return ["no text_config (expected Mistral Large 4's Pixtral wrapper)"]
    reasons = [
        f"text_config.{k} {getattr(tc, k, None)!r} is not {v!r}"
        for k, v in TEXT_CONFIG.items()
        if getattr(tc, k, None) != v
    ]
    if getattr(tc, "index_apply_hadamard", True) is not False:
        reasons.append(
            "text_config.index_apply_hadamard must be false: the kernels write and "
            "score unrotated DSA index keys, and SGLang's indexer rotates them by "
            "default; pass --json-model-override-args "
            '\'{"text_config": {"index_apply_hadamard": false}}\''
        )
    if getattr(cfg, "page_size", None) not in (None, 64):
        reasons.append(f"page size {cfg.page_size}: the kernels address 64-token pages")
    if importlib.util.find_spec("flydsl") is None:
        reasons.append("FlyDSL is not installed")
    return reasons


def _context_reasons(context_len: int, tp_size: int) -> list[str]:
    if tp_size in INDEXER_CP_TP_SIZES or context_len <= MAX_CONTEXT:
        return []
    return [
        f"context length {context_len} > {MAX_CONTEXT} at TP{tp_size}: the kernels' "
        "DSA top-k is built for the whole context (one 16384-key selection leaf per "
        f"16384 keys, paid at every decode step), so a {context_len}-token build is "
        f"slower; pass --context-length {MAX_CONTEXT}"
    ]


def _model_disable_reasons(model, hf_config, copies) -> list[str]:
    from sglang.srt.runtime_context import get_parallel, process_model_config

    from sgl_amd_mono.mistral_large4 import weights

    # the effective context _build sizes the kernels with, not the raw flag
    reasons = _context_reasons(
        process_model_config().context_len, get_parallel().tp_size
    )
    lm = getattr(model, "language_model", None)
    m = getattr(lm, "model", None)
    if m is None or len(getattr(m, "layers", ())) < 2:
        return reasons + [
            "expected PixtralForConditionalGeneration.language_model.model.layers"
        ]
    if not hasattr(m.layers[1].self_attn, "kv_source_layer_id"):
        return reasons + [
            "needs SGLang's Mistral Large 4 model (sgl-project/sglang#47271, and "
            "#53101 for the MXFP4 checkpoint on gfx950)"
        ]
    if getattr(m, "llama_4_scaling_config", None) is not None:
        reasons.append(
            "Llama-4 attention scaling (Mistral Large 3) is not built into the kernels"
        )
    if getattr(lm, "capture_aux_hidden_states", False):
        reasons.append("aux hidden-state capture (EAGLE) at covered layers")
    try:
        weights.moe_kinds(list(m.layers))
    except weights.Ml4Unsupported as e:
        reasons.append(str(e))
    return reasons


class _Built:
    """The routed forward: ``DeepseekV2ForCausalLM.forward`` with the MoE layers as
    launches."""

    def __init__(self, model, runner):
        self.model, self.runner = model, runner
        self.lm = model.language_model
        self.m = self.lm.model

    def forward(
        self, plan, input_ids, positions, forward_batch, pp_proxy_tensors=None, **kw
    ):
        from sglang.srt.layers.layer_boundary import get_attn_tp_context
        from sglang.srt.layers.layer_boundary.residual.batch import (
            clear,
            fold,
            start,
            take_output,
        )
        from sglang.srt.model_executor.forward_context import (
            get_attn_backend,
            get_token_to_kv_pool,
        )
        from sglang.srt.utils.common import BumpAllocator

        lm, m, r = self.lm, self.m, self.runner
        rows = plan.key.rows
        pool = get_token_to_kv_pool()
        r.check_pool(pool)  # host-only, once
        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            # a decode step's tokens: no multimodal embeddings
            hidden = m.embed_tokens(input_ids)
            start(forward_batch)
            zero = BumpAllocator(
                buffer_size=4, dtype=torch.float32, device=positions.device
            )
            size = getattr(m, "gemm_output_zero_allocator_size", 0)
            gemm_zero = (
                BumpAllocator(
                    buffer_size=size, dtype=torch.float32, device=positions.device
                )
                if size
                else None
            )
            nxt = getattr(m, "next_full_attention_layer_id", {})
            out, _ = m.layers[0](
                positions,
                hidden,
                forward_batch,
                zero,
                gemm_zero,
                None,
                prev_topk_indices=None,
                captured_last_layer_outputs=None,
                next_full_attention_layer_id=(
                    nxt.get(0) if hasattr(nxt, "get") else None
                ),
            )
            x = take_output(fold(out, forward_batch), forward_batch)
            page_table = get_attn_backend().forward_metadata.real_page_table
            w = r.begin_step(positions, forward_batch.out_cache_loc, page_table, rows)
            y = r.run_step(x[:rows], w, pool)[:rows]
            r.end_step()
            normed = m.norm(y)
            clear(forward_batch)
        return lm.logits_processor(input_ids, normed, lm.lm_head, forward_batch, None)


def _build(model, hf_config, ctx) -> _Built:
    from sglang.srt.runtime_context import get_parallel, process_model_config

    from sgl_amd_mono.mistral_large4.runner import Ml4Runner

    p = get_parallel()

    def log(msg):
        if p.tp_rank == 0:
            print(f"[mistral_large4] {msg}", flush=True)

    widths = tuple(w for w in WIDTHS if w in ctx.widths)
    runner = Ml4Runner(
        model.language_model.model.layers,
        p.tp_rank,
        p.tp_size,
        p.tp_group.cpu_group,
        process_model_config().context_len,
        widths=widths,
        log=log,
    )
    runner.setup()
    # every width's launchers now, so no FlyDSL compile runs inside graph capture
    runner.compile_all()
    log(
        f"built: widths {widths}, {len(runner.launch)} launchers, "
        f"framework deadline {ctx.deadline_s:.0f} s; the kernels' waits stop after a "
        "fixed 10 s (gfx950/mono/kernel.py FAULT_TICKS)"
    )
    return _Built(model, runner)


NUMERICS = Numerics(
    kind=NumericsKind.TOLERANCE,
    # per-layer launch against SGLang's layer on the checkpoint at TP4: cosine 0.992
    # to 0.998 per step outside router near-ties; a near-tie flip took one layer to
    # 0.958
    bounds={"layer.streams.cosine": 0.95, "layer.streams.rel": 0.3},
)

SPEC = MonoSpec(
    name="mistral_large4_hip",
    devices={
        "gfx950": DeviceLimits(widths=WIDTHS, tp_sizes=TP_SIZES, resident_blocks=BLOCKS)
    },
    features=frozenset(),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"dsa"}),
        server_args={
            "kv_cache_dtype": frozenset({"auto", "fp8_e4m3"}),
            # HiSparse maps logical KV slots to device rows; the kernels write raw slots
            "enable_hisparse": frozenset({False}),
            # the launches record no expert distribution
            "expert_distribution_recorder_mode": frozenset({None}),
        },
        hf_config={"model_type": "pixtral"},
        env={
            # benchmark routing overrides: the kernels route with the model's router
            "SGLANG_SIMULATE_UNIFORM_EXPERTS": False,
            "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": False,
        },
    ),
    numerics=NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,
    config_disable_reasons=_config_disable_reasons,
)
