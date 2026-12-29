# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 Quark text forward for SGLang's ROCm model-forward binding."""

from __future__ import annotations

from functools import partial

import torch
from sglang.kernels.plugin_kernels.megakernel.spec import (
    Numerics,
    NumericsKind,
    Requirements,
    Step,
)
from sglang.srt.arg_groups.model_overrides.minimax_m3_hip import is_m31_quark_export

from sgl_amd_mono import _model_forward_api

SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py": ("Feature",),
    "kernels/plugin_kernels/megakernel/spec.py": (
        "Numerics",
        "NumericsKind",
        "Requirements",
        "Step",
    ),
    "srt/plugins/hook_registry.py": ("HookType", "plugin_hook"),
    "srt/configs/model_config.py": ("uses_minimax_m3_packed_nvfp4_kv",),
    "srt/layers/attention/attention_registry.py": ("attn_backend_wrapper",),
    "srt/model_loader/loader.py": ("get_model_architecture",),
    "srt/arg_groups/model_overrides/minimax_m3_hip.py": ("is_m31_quark_export",),
    "srt/kernel_plugins/amd/binding.py": ("device_isa", "features_in_use"),
    "srt/models/minimax_m3.py": (
        "layers_to_capture",
        "layers",
        "start_layer",
        "end_layer",
        "get_input_embeddings",
        "attn_boundary",
        "ffn_boundary",
        "self_attn",
        "is_layer_sparse",
        "mlp",
        "_norm_quant",
        "finalize_norm",
        "norm",
        "residual_batch",
        "forward(input_embeds)",
    ),
    "srt/environ.py": ("envs", "SGLANG_MINIMAX_M3_AMD_KV_FORMAT"),
    "srt/managers/mm_utils.py": ("general_mm_embed_routine",),
    "srt/models/minimax_m3_vl.py": (
        "is_mrope_enabled",
        "language_model_only",
        "capture_aux_hidden_states",
        "logits_processor",
        "lm_head",
        "forward(get_embedding)",
    ),
    "srt/models/minimax_common/amd/minimax_m3_hip.py": ("attn_quant_format",),
    "srt/layers/layer_boundary/residual/batch.py": (
        "start",
        "final_norm(capture)",
        "final_norm(finalize_norm)",
        "final_norm(skip_empty)",
    ),
    "srt/models/dspark_minimax.py": ("DSparkMiniMaxDraftModel", "layers", "norm"),
    "srt/models/dspark.py": ("forward_embed",),
    "srt/layers/logits_processor.py": ("LogitsProcessorOutput",),
    "srt/layers/aux_hidden_states.py": ("AuxHiddenStateList", "capture"),
    "srt/runtime_context.py": ("get_context", "get_spec"),
}


def config_disable_reasons(cfg, hf_config):
    from sglang.kernels.plugin_kernels.amd.spec import Feature
    from sglang.srt.kernel_plugins.amd.binding import features_in_use

    text = getattr(hf_config, "text_config", None) or hf_config
    allowed = {Feature.KV_OFFLOAD, Feature.SPECULATIVE_DECODING}
    reasons = [
        f"unsupported feature {feature.value}"
        for feature in features_in_use(cfg) - allowed
    ]
    if not is_m31_quark_export(hf_config) or (
        text.hidden_size,
        text.num_hidden_layers,
        text.num_local_experts,
        text.num_experts_per_tok,
    ) != (6144, 60, 128, 4):
        reasons.append("requires the MiniMax M3.1 Flash Quark MXFP4 checkpoint")
    if cfg.speculative_algorithm == "DSPARK" and cfg.speculative_dspark_block_size != 7:
        reasons.append("DSpark requires a block size of 7")
    fmt = _cache_format()
    if fmt == "nvfp4" and (
        cfg.speculative_algorithm != "DSPARK" or cfg.page_size != 128
    ):
        reasons.append("packed NVFP4 KV requires DSpark and --page-size 128")
    if cfg.speculative_algorithm == "DSPARK" and fmt in ("auto", "nvfp4"):
        from .settings import packed_disable_reasons

        reasons.extend(packed_disable_reasons(cfg))
        if text.num_key_value_heads % cfg.tp_size:
            reasons.append("packed NVFP4 KV requires whole local KV heads")
    if fmt not in ("auto", "fp8", "nvfp4"):
        reasons.append(f"unsupported MiniMax KV format {fmt!r}")
    if cfg.cuda_graph_config.decode.backend not in ("full", "disabled"):
        reasons.append("requires full or disabled decode graphs")
    if cfg.expert_distribution_recorder_mode is not None:
        reasons.append("expert distribution recording is unsupported")
    return reasons


def _cache_format():
    from sglang.srt.environ import envs

    return envs.SGLANG_MINIMAX_M3_AMD_KV_FORMAT.get().strip().lower()


def model_disable_reasons(model, hf_config):
    from sglang.srt.kernel_plugins.amd.binding import device_isa

    reasons = []
    if device_isa() != "gfx950":
        reasons.append("requires gfx950")
    if (model.model.start_layer, model.model.end_layer) != (0, 60):
        reasons.append("each rank must hold the complete layer stack")
    if hasattr(model, "language_model_only") and not model.language_model_only:
        reasons.append("only the text tower is supported")
    return reasons


def _packed_requested():
    from sglang.srt.runtime_context import get_context, get_spec

    fmt = _cache_format()
    return fmt == "nvfp4" or (
        fmt == "auto"
        and get_context().is_config_namespace_published("spec")
        and get_spec().speculative_algorithm == "DSPARK"
    )


def model_class(cls, *, draft):
    """Choose the checkpoint loader once, before any weight conversion."""
    if not _packed_requested():
        return cls
    if draft:
        from .serving.draft import DraftModel

        return DraftModel
    from .serving.target import TargetLoader

    class PackedMiniMax(TargetLoader, cls):
        pass

    return PackedMiniMax


def _rows(hidden):
    # The fused norm can supply (FP8 activations, scales, BF16 activations).
    return (hidden[0] if isinstance(hidden, tuple) else hidden).shape[0]


def _layer(layer, hidden, positions, batch, capture):
    options = {}
    if layer._norm_quant is not None:
        options["quant_format"] = layer._norm_quant.attn_quant_format(
            positions.shape[-1]
        )
    hidden = layer.attn_boundary.prepare(
        hidden, batch, capture_gathered=capture, **options
    )
    if _rows(hidden):
        hidden = layer.self_attn(
            positions=positions, hidden_states=hidden, forward_batch=batch
        )
    hidden = layer.attn_boundary.finish(hidden, batch)
    hidden = layer.ffn_boundary.prepare(hidden, batch)
    with layer.ffn_boundary.exit(batch) as exit_ffn:
        if layer.is_layer_sparse or _rows(hidden):
            hidden = layer.mlp(hidden, forward_batch=batch)
    return exit_ffn.finish(hidden)


class _Forward:
    """Every step uses the loaded weights. Only individual fusions can decline."""

    draft = False
    widths = ()
    draft_sampler = draft_loop = draft_extend = begin_draft_round = None
    graph_variants = speculative_runtime_hooks = None

    def summary(self):
        return "MiniMax M3.1 Quark " + ("draft" if self.draft else "target")

    def plan(self, input_ids, forward_batch, input_embeds=None, *args, **kwargs):
        mode = forward_batch.forward_mode
        if self.draft:
            name = "draft_decode" if mode.is_decode() else "draft_extend"
        elif mode.is_target_verify():
            name = "target_verify"
        else:
            name = "decode" if mode.is_decode() else "prefill"
        # The text tower passes embeddings and no IDs to its transformer.
        rows = input_ids.numel() if input_ids is not None else input_embeds.shape[0]
        return Step(name, rows)


class MiniMaxForward(_Forward):
    plan_body = _Forward.plan

    def __init__(self, model):
        self.model = model

    def refill_prefill_graph(self, metadata, forward_batch):
        # The attention backend already fills its own capture buffers.
        pass

    def linear_prefill_graph_seqs(self, backend):
        return None

    def forward_body(
        self,
        step,
        original,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
    ):
        """This is also the transformer entry captured by prefill graphs."""
        from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        backbone = self.model.model
        if hasattr(backbone, "_m31_sp"):
            from .serving.layers import body

            return body(backbone, input_ids, positions, forward_batch, input_embeds)
        batch = forward_batch
        hidden = input_embeds
        if hidden is None:
            hidden = backbone.get_input_embeddings()(input_ids)
        residual_batch.start(batch)
        aux = AuxHiddenStateList()
        # The worker selects DSpark taps after the weights have loaded.
        taps = backbone.layers_to_capture
        for i, layer in enumerate(backbone.layers):
            hidden = _layer(layer, hidden, positions, batch, aux if i in taps else None)
        hidden = residual_batch.final_norm(
            hidden,
            batch,
            backbone.norm,
            finalize_norm=backbone.finalize_norm,
            capture=aux.capture if backbone.end_layer in taps else None,
            skip_empty=True,
        )
        return (hidden, aux) if aux else hidden

    def _output(self, input_ids, batch, hidden, get_embedding=False):
        aux = None
        if self.model.capture_aux_hidden_states and isinstance(hidden, tuple):
            hidden, aux = hidden
            if getattr(self.model, "_dspark_target_hidden_projector", None) is not None:
                aux = self.model._project_dspark_taps(aux, batch)
        if get_embedding:
            return hidden
        return self.model.logits_processor(
            input_ids, hidden, self.model.lm_head, batch, aux
        )

    @torch.no_grad()
    def forward(
        self,
        step,
        original,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
    ):
        # Resolve the layer module on every call. During replay SRT temporarily
        # replaces its forward with the captured graph.
        hidden = self.model.model(
            input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
        )
        return self._output(input_ids, forward_batch, hidden)


class TextTowerForward(MiniMaxForward):
    """The conditional generation wrapper has a different fourth argument."""

    @torch.no_grad()
    def forward(
        self,
        step,
        original,
        input_ids,
        positions,
        forward_batch,
        get_embedding=False,
        pp_proxy_tensors=None,
    ):
        from sglang.srt.managers.mm_utils import general_mm_embed_routine

        if self.model.is_mrope_enabled:
            positions = forward_batch.mrope_positions
        hidden = general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self.model.model,
            multimodal_model=self.model,
            positions=positions,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        return self._output(input_ids, forward_batch, hidden, get_embedding)


class DraftForward(_Forward):
    """DSpark's non-causal draft backbone returns hidden states to the sampler."""

    draft = True

    @property
    def draft_sampler(self):
        if not getattr(self.model, "_m31_draft_ready", False):
            return None
        from .serving import draft_sampler

        if not draft_sampler.supports(self.model):
            return None
        return partial(draft_sampler.bind, self.model)

    def __init__(self, model, hf_config, context):
        from sglang.srt.models.dspark_minimax import DSparkMiniMaxDraftModel

        if not isinstance(model, DSparkMiniMaxDraftModel):
            raise ValueError(f"unexpected DSpark draft {type(model).__name__}")
        if _packed_requested() and not getattr(model, "_m31_draft_ready", False):
            raise RuntimeError("the packed MiniMax draft loader was not installed")
        self.model = model

    @torch.no_grad()
    def forward(
        self,
        step,
        original,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        get_embedding=False,
        pp_proxy_tensors=None,
    ):
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        if getattr(self.model, "_m31_draft_ready", False):
            from .serving.draft_layers import forward_fused

            fused = forward_fused(
                self.model, input_ids, positions, forward_batch, input_embeds
            )
            if fused is not None:
                return LogitsProcessorOutput(
                    next_token_logits=None, hidden_states=fused
                )
        hidden = (
            self.model.forward_embed(input_ids)
            if input_embeds is None
            else input_embeds
        )
        residual_batch.start(forward_batch)
        for layer in self.model.layers:
            hidden = layer(positions, hidden, forward_batch)
        hidden = residual_batch.final_norm(
            hidden, forward_batch, self.model.norm, skip_empty=True
        )
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=hidden)


def build(model, hf_config, context):
    from sglang.srt.models.dspark_minimax import DSparkMiniMaxDraftModel

    if isinstance(model, DSparkMiniMaxDraftModel):
        return DraftForward(model, hf_config, context)

    forward = (
        TextTowerForward if hasattr(model, "language_model_only") else MiniMaxForward
    )
    built = forward(model)
    if hasattr(model.model, "_m31_sp"):
        built.dspark_runtime = "sgl_amd_mono.minimax_m31.serving.runtime:DSparkRuntime"
    elif _packed_requested():
        raise RuntimeError("the packed MiniMax checkpoint loader was not installed")
    return built


def _attention_wrap(model):
    """The packed attention backend of a model our loader prepared, else None."""
    if getattr(model, "_m31_draft_ready", False):
        from .serving.draft_attention import wrap
    elif hasattr(getattr(model, "model", None), "_m31_sp"):
        from .serving.attention import wrap
    else:
        return None
    return wrap


def register_hooks():
    """Load packed weights, then give the target packed KV and both models our attention."""
    from sglang.srt.plugins.hook_registry import HookType, plugin_hook

    @plugin_hook("sglang.srt.model_loader.loader.get_model_architecture")
    def select(result, model_config):
        cls, name = result
        if name not in {
            "MiniMaxM3SparseForConditionalGeneration",
            "MiniMaxM3SparseForCausalLM",
            "DSparkMiniMaxDraftModel",
        }:
            return result
        return model_class(cls, draft=model_config.is_draft_model), name

    # SGLang picks the target's pool class and its bytes per token from this one
    # answer. It reads the quantization name, which the Quark checkpoint does not set.
    @plugin_hook("sglang.srt.configs.model_config.uses_minimax_m3_packed_nvfp4_kv")
    def packed_kv(result, quantization, *, speculative_algorithm):
        return result or _packed_requested()

    @plugin_hook(
        "sglang.srt.layers.attention.attention_registry.attn_backend_wrapper",
        HookType.AROUND,
    )
    def attention(original, runner, backend):
        wrap = _attention_wrap(getattr(runner, "model", None))
        return (original if wrap is None else wrap)(runner, backend)


def _spec():
    api = _model_forward_api()
    if api is None:
        return None
    return api.MegakernelSpec(
        name="minimax_m31",
        api_version=api.MEGAKERNEL_API_VERSION,
        max_rows=0,
        requires=Requirements(
            device_targets=frozenset({"rocm"}),
            tp_sizes=frozenset({4}),
            dtypes=frozenset({"bfloat16"}),
            server_args={
                "pp_size": frozenset({1}),
                "nnodes": frozenset({1}),
                "ep_size": frozenset({1}),
                "dp_size": frozenset({1}),
                "attn_cp_size": frozenset({1}),
                "language_model_only": frozenset({True}),
                "enable_hierarchical_cache": frozenset(),
                "enable_lmcache": frozenset({False}),
                "enable_flexkv": frozenset({False}),
                "enable_hisparse": frozenset({False}),
                "speculative_algorithm": frozenset({None, "DSPARK"}),
            },
        ),
        numerics=Numerics(
            NumericsKind.TOLERANCE,
            tolerances={"forward.logits.rel": 0.01, "forward.logits.max_abs": 0.01},
        ),
        config_disable_reasons=config_disable_reasons,
        model_disable_reasons=model_disable_reasons,
        build=build,
        prefill_graph=True,
        register_hooks=register_hooks,
    )


SPEC = _spec()
