# SPDX-License-Identifier: Apache-2.0
"""Checkpoint loading, derived layouts and DSpark target features."""

from __future__ import annotations

from dataclasses import replace

import torch
from sglang.srt.layers.layer_boundary import append_stages
from sglang.srt.layers.layer_boundary.factories import layer_stack
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.runtime_context import get_parallel
from torch import nn

from ..ops import experts, lm_head, mxfp8_linear
from . import post_norm, prefill, projection, qkv
from .prepare import prepare

SGLANG_READS = {
    "srt/layers/layer_boundary/__init__.py": ("append_stages",),
    "srt/layers/layer_boundary/factories.py": ("layer_stack",),
    "srt/layers/logits_processor.py": ("LogitsProcessor._compute_lm_head",),
    "srt/model_executor/model_runner_components/load_model_utils.py": (
        '"precompile_kernels_after_loading"',
    ),
    "srt/models/minimax_m3.py": (
        "stage_facts",
        "layer_id",
        "bf16_router_gemm",
        "MiniMaxM3SparseForCausalLM.load_weights",
        "MiniMaxM3SparseForCausalLM.precompile_kernels_after_loading",
    ),
    "srt/runtime_context.py": ("get_parallel",),
    "srt/speculative/dspark_components/dspark_worker_v2.py": (
        "_SupportsDSparkTargetHiddenProjection.set_dspark_target_hidden_projector",
        "_SupportsDSparkTargetHiddenProjection.should_project_dspark_target_hidden",
    ),
    "srt/layers/quantization/minimax_m3_nvfp4.py": ("MiniMaxM3Nvfp4MoE",),
    "srt/layers/quantization/minimax_m3_nvfp4_hip.py": ("_requantize_experts",),
    "srt/layers/quantization/quark/schemes/quark_w4a4_mxfp4_moe.py": (
        "QuarkW4A4MXFp4MoE",
    ),
}


class Logits(LogitsProcessor):
    """Keep SRT's gather, logprobs, masking and sampling around the packed head."""

    def _compute_lm_head(
        self, hidden_states, lm_head, embedding_bias=None, *, out=None
    ):
        head = getattr(lm_head, "_m31_head", None)
        if embedding_bias is None and head is not None:
            if head.blocker(hidden_states, out=out) is None:
                return head(hidden_states, out=out)
            if out is not None and head.blocker(hidden_states) is None:
                return head(hidden_states)
        return super()._compute_lm_head(hidden_states, lm_head, embedding_bias, out=out)


def prepare_head(layer) -> None:
    """Keep one tiled copy for decode on the module shared with DSpark.

    Leave the registered parameter row-major for prefill, logprobs and weight
    export.
    """
    weight = getattr(layer, "weight", None)
    if (
        weight is None
        or not weight.is_cuda
        or weight.shape != (50016, 6144)
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or getattr(layer, "bias", None) is not None
    ):
        return
    head = prepare(lm_head.prepare, weight.detach())
    head.warm_up()
    layer._m31_head = head


@torch.no_grad()
def prepare_mxfp4_moe(mlp):
    """Pack MX weights before AITER transforms the checkpoint tensors."""
    from sglang.srt.layers.quantization.minimax_m3_nvfp4 import MiniMaxM3Nvfp4MoE
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
        QuarkW4A4MXFp4MoE,
    )

    cfg = mlp.config
    scheme = getattr(mlp.experts, "scheme", None)
    if (
        mlp.tp_size != 4
        or get_parallel().moe_ep_size != 1
        or get_parallel().attn_tp_size != 4
        or not mlp.moe_a2a_backend.is_none()
        or not isinstance(scheme, (QuarkW4A4MXFp4MoE, MiniMaxM3Nvfp4MoE))
        or mlp.supports_deferred_finalize
        or mlp.num_fused_shared_experts
        or mlp.shared_experts is None
        or cfg.num_experts_per_tok != 4
        or cfg.scoring_func != "sigmoid"
        or mlp.e_score_correction_bias is None
        or cfg.hidden_act != "swigluoai"
    ):
        raise ValueError(
            "The MXFP4 operator requires M3.1, TP4, top-4 sigmoid and separate shared experts"
        )
    routed = mlp.experts
    if isinstance(scheme, MiniMaxM3Nvfp4MoE):
        from sglang.srt.layers.quantization.minimax_m3_nvfp4_hip import (
            _requantize_experts,
        )

        # SGLang converts these to MXFP4 after loading, which is too late for us.
        for prefix in ("w13", "w2"):
            _requantize_experts(routed, prefix)
    gate = mlp.shared_experts.gate_up_proj
    down = mlp.shared_experts.down_proj

    def scale(layer):
        return (
            layer.weight_scale
            if hasattr(layer, "weight_scale")
            else layer.weight_scale_inv
        )

    weights = (
        routed.w13_weight,
        routed.w13_weight_scale,
        routed.w2_weight,
        routed.w2_weight_scale,
        gate.weight,
        scale(gate),
        down.weight,
        scale(down),
    )
    mlp._mxfp4_moe = prepare(
        experts.prepare,
        mlp.gate.weight,
        mlp.e_score_correction_bias,
        *weights,
        swiglu=(
            cfg.swiglu_alpha,
            cfg.swiglu_limit,
            getattr(cfg, "swiglu_beta", 1.0),
        ),
        routed_scaling_factor=mlp.routed_scaling_factor,
        full=getattr(mlp, "_m31_sp_shared_full", None),
    )
    mlp._m31_sp_shared_full = None
    # Reuse the loader's parameter objects. Only one layout fits in memory.
    for param, data in zip(weights[:4], mlp._mxfp4_moe.routed_parameters, strict=True):
        param.data = data.view(param.dtype).view_as(param)
    # The prepared expert owns the packed layout. The loader skips
    # modules without a quantization method, as for fused QKV.
    routed.quant_method = None
    mlp._mxfp4_moe.warm_up()


def keep_router_fp32(mlp) -> None:
    """Load the checkpoint's FP32 router unrounded. SRT allocates it in BF16."""
    mlp.gate.float()
    mlp.bf16_router_gemm = False


class PackedQKV(nn.Module):
    """Consume the checkpoint exactly once, before block conversion."""

    def __init__(self, attn):
        super().__init__()
        main, index = attn.qkv_proj, attn.index_qkv_proj
        self.logical_widths = (
            main.output_size_per_partition,
            index.output_size_per_partition,
        )
        self.orig_dtype = getattr(main, "orig_dtype", main.params_dtype)
        for name in ("weight", "weight_scale_inv"):
            combined = torch.cat([getattr(p, name).detach() for p in (main, index)])
            self.register_parameter(name, nn.Parameter(combined, requires_grad=False))
        self._m31_linear = prepare(
            mxfp8_linear.prepare,
            self.weight.data,
            self.weight_scale_inv.data,
            max_rows=32768,
            inplace=True,
        )
        self._m31_linear.warm_up()
        for p in (main, index):
            p.quant_method = None
            for param in (p.weight, p.weight_scale_inv):
                param.data = param.new_empty(0)


def _no_quantization(num_tokens):
    return ""


def _boundaries(model, text):
    # Construct the complete chain together so each handoff knows the next read.
    with layer_stack():
        for layer in model.layers:
            norms = layer._norm_quant
            if norms is None:
                raise ValueError("MiniMax requires gfx950 Gemma normalization")
            # Installed boundaries already link to a producer. Start again
            # from the model's unbound declarations, including the last FFN.
            attn, ffn = layer.stage_facts(text, layer.layer_id)
            attn = replace(
                attn,
                read=qkv.MXFP8QKVReadout(attention=layer.self_attn),
            )
            # MXFP4 consumes a single BF16 activation for both sets of experts.
            fmt = _no_quantization if layer.is_layer_sparse else norms.ffn_quant_format
            ffn = replace(
                ffn,
                read=post_norm.PostNormReadout(quant_format_for=fmt),
            )
            layer.attn_boundary, layer.ffn_boundary = append_stages(
                (attn, layer.input_layernorm), (ffn, layer.post_attention_layernorm)
            )


class TargetLoader:
    """Prepare Mono weights after SGLang loads the checkpoint, and project the
    five target taps once before a sequence-parallel gather."""

    _dspark_target_hidden_projector = None
    _dspark_num_context_features = 0

    def set_dspark_target_hidden_projector(
        self, projector, *, num_context_features: int
    ) -> bool:
        if getattr(self.model, "_m31_sp", None) is None or num_context_features != 5:
            return False
        self._dspark_target_hidden_projector = projector
        self._dspark_num_context_features = num_context_features
        self.model._m31_dspark_projector = projector
        self.model._m31_dspark_num_features = num_context_features
        return True

    def should_project_dspark_target_hidden(
        self, *, forward_mode, capture_hidden_mode
    ) -> bool:
        return (
            self._dspark_target_hidden_projector is not None
            and capture_hidden_mode.is_full()
            and forward_mode.is_extend()
            and not forward_mode.is_target_verify()
        )

    def _project_dspark_taps(self, aux, batch):
        if aux is None or not self.should_project_dspark_target_hidden(
            forward_mode=batch.forward_mode,
            capture_hidden_mode=batch.capture_hidden_mode,
        ):
            return aux

        requested = self._dspark_num_context_features
        if isinstance(aux, list):
            if len(aux) != requested:
                raise ValueError(
                    f"DSpark expected {requested} MiniMax taps, got {len(aux)}"
                )
            aux = self._dspark_target_hidden_projector(aux)
        elif (
            not isinstance(aux, torch.Tensor)
            or len(self.model.layers_to_capture) != requested
        ):
            raise ValueError(
                "Expected a projected MiniMax tensor from all requested layers"
            )

        # The logits processor normally infers the count from concatenated
        # features. The five inputs have already been reduced to one tensor.
        if self.pp_group.is_last_rank:
            processor = self.logits_processor
            expected = processor.expected_aux_hidden_states
            if expected is not None and expected != requested:
                raise ValueError(
                    f"DSpark requested {requested} taps but logits expected {expected}"
                )
            processor._aux_hidden_states_checked = True
        return aux

    def __init__(self, config, **kwargs):
        super().__init__(config=config, **kwargs)
        if not getattr(self, "language_model_only", True):
            raise ValueError("MiniMax Mono requires --language-model-only")
        text = getattr(config, "text_config", None) or config
        self.logits_processor = Logits(text)
        _boundaries(self.model, text)
        for layer in self.model.layers:
            # SRT would otherwise convert QKV to a different scale layout
            # at the end of its checkpoint iterator.
            layer.self_attn._fuse_qkv_index_enabled = False
            if layer.is_layer_sparse:
                keep_router_fp32(layer.mlp)

    @torch.no_grad()
    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        prepare_head(self.lm_head)
        prefill.pack_before_quant(self.model)
        for layer in self.model.layers:
            attn = layer.self_attn
            attn._fused_qkv_index = PackedQKV(attn)
            projection.install_o(attn)
            if layer.is_layer_sparse:
                prepare_mxfp4_moe(layer.mlp)
            else:
                projection.install_dense(layer.mlp)
        self.model._m31_sp = prefill.Prefill(self.model, paired=True)
        return loaded

    def precompile_kernels_after_loading(self):
        post_norm.install(self)
        super().precompile_kernels_after_loading()
        self._m31_loaded = hasattr(self.model, "_m31_sp")
