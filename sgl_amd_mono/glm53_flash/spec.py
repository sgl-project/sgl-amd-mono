# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash on gfx950 and gfx942: the monokernel spec and its forward (RFC
sgl-project/sglang#43949).

Every layer is one launch for the whole decoder layer (``<isa>/kernel.py``:
``target.py`` picks the ISA directory once, for the process); the
dense layers 0 to 2 run the FP8 SwiGLU MLP in place of the MoE. On gfx950 it serves
the Quark checkpoint (MXFP4 experts) or the block-FP8 one (FP8 experts with 128 x 128
scales); the rest of the layer is block FP8 in both. Layer 0 takes the
step's tokens (SGLang's embedding is not run) and writes the step's tables. Between
layers the forward hands on ``_Owed`` (x, residual, post, comb): the kernel owes
each layer's FFN post to the next layer's seam. After the last layer the tail launch
runs the owed post, the stream mean, the final norm, the LM head and the logits'
all-gather; SGLang's final norm is not run, and its logits processor returns the
tail's logits (``_get_logits``) and stores the final norm's rows only when the step
captures hidden states.

A KDA pad row (state index not positive) keeps every state; a sparse-attention pad
row (SGLang's padding slot 0) writes no cache. After each KDA launch the forward runs
SGLang's decode track-state copy for the radix cache.

The kernels read SGLang's weights in place, except the copies logged at startup:
the router packed for the MFMA tiles and its bias in f32, W_UK^T from kv_b_proj, the indexer's
wk | weights_proj in bf16, the o_norm weight in f32, and the shared expert packed
as one AITER expert where SGLang keeps it apart (TP2).

A server with ``--enable-linear-replayssm-spec`` runs the wide launch instead
(``wide_spec``): its MTP verify steps of more than 16 rows, on SGLang's ReplaySSM
ring, which the launches above exclude (their verify scratch). The spec takes both
launches' widths; the one a server does not run hands its steps to SGLang's forward.
The wide launch is built for gfx950 only.

On gfx942 (MI300X) the launches serve what ``gfx942/admission.py`` states: the
block-FP8 checkpoint, whose FP8 SGLang holds as E4M3FNUZ there, on four cards with
expert parallel across them (a card's own 72 whole routed experts and its slice of
the shared one), and MTP verify steps of 6 rows a request, of as many requests as
the widest launch holds (two). There a step is mixed: the dense layers 0 to 2, the
31 KDA layers and the tail run as launches, and the 11 sparse-attention layers (3,
7, 11, 15, 19, 23, 27, 31, 35, 39 and 43) run SGLang's own layer, each between two
launches (``gfx942/forward.py``).
"""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING, cast

import msgspec
import torch
from sglang.kernels.plugin_kernels.amd.spec import (
    DeviceLimits,
    Feature,
    MonoSpec,
    Numerics,
    NumericsKind,
    Requirements,
)

from sgl_amd_mono.common.hooks import check_enabled
from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.glm53_flash import wide, wide_spec
from sgl_amd_mono.glm53_flash.config import checkpoint_reasons
from sgl_amd_mono.glm53_flash.target import ISA, isa_module

if TYPE_CHECKING:
    from sglang.srt.arg_groups.fields.device import Device
    from sglang.srt.layers.attention.dsa_backend import DSAMetadata
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )
    from sglang.srt.layers.attention.mamba.mamba2_metadata import (
        ForwardMetadata as MambaForwardMetadata,
    )
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

    from sgl_amd_mono.common.sglang_types import ServerArgsView

# what this process's launches serve, as its ISA's directory states it
# (``<isa>/admission.py``): the kernel widths (a step of fewer rows runs at the next
# width, the rest pad rows), the width from which the MoE runs expert-major
# (``FlashBuild.grouped``), a step's rows and the TP sizes the launches take, the
# rows a step runs on the kernels at most at a TP size, and the layer kinds
# (``_Layer.kind``) that run as launches
admission = isa_module("admission")
WIDTHS, GROUPED_FROM = admission.WIDTHS, admission.GROUPED_FROM
ROWS, TP_SIZES, TP_MAX_ROWS = admission.ROWS, admission.TP_SIZES, admission.TP_MAX_ROWS
LAUNCHED = admission.LAUNCHED
# SGLang's DSA cache: 256-token KV pages (an index page holds 64 kpool pools)
PAGE_SIZE = 256
# the SGLang features the launches take part in
FEATURES = frozenset({Feature.SPECULATIVE_DECODING})
if admission.EXPERT_PARALLEL:
    FEATURES |= {Feature.EXPERT_PARALLEL}


def _width(rows: int) -> int:
    return next(w for w in WIDTHS if w >= rows)


def state_dtypes():
    """The KDA state pool's dtypes (``mamba2_state_dtype(None)``)."""
    from sglang.srt.configs.mamba_utils import mamba2_state_dtype

    return mamba2_state_dtype(None)


def state_reasons(dtypes) -> list[str]:
    """Whether SGLang's KDA state dtypes are supported (temporal f32/bf16, conv bf16)."""
    if dtypes.temporal in (torch.float32, torch.bfloat16) and (
        dtypes.conv == torch.bfloat16
    ):
        return []
    return [
        f"needs the KDA state in f32 or bf16 and its conv state in bf16, got "
        f"{dtypes.temporal} and {dtypes.conv}"
    ]


# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/arg_groups/fields/*.py": (
        "enable_hisparse",
        "enable_linear_replayssm",
        "expert_distribution_recorder_mode",
        "kv_cache_dtype",
        "speculative_algorithm",
    ),
    "srt/configs/glm5_next.py": (
        "num_hidden_layers",
        "first_k_dense_replace",
        "moe_layer_freq",
        "linear_attn_config",
    ),
    "srt/environ.py": (
        "SGLANG_SIMULATE_UNIFORM_EXPERTS",
        "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS",
        "SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK",
        "SGLANG_ENABLE_PP_SPEC",
    ),
    "srt/configs/mamba_utils.py": ("mamba2_state_dtype",),
    "srt/configs/model_config.py": ("context_len",),
    "srt/distributed/parallel_state.py": ("cpu_group",),
    "srt/layers/attention/dsa/utils.py": ("aiter_can_use_preshuffle_paged_mqa",),
    "srt/layers/attention/dsa_backend.py": ("forward_metadata", "real_page_table"),
    "srt/layers/attention/hybrid_linear_attn_backend.py": (
        "full_attn_backend",
        "linear_attn_backend",
        "track_mamba_state_decode",
        "track_mamba_state_decode(forward_batch)",
        "track_mamba_state_decode(conv_states)",
        "track_mamba_state_decode(ssm_states)",
        "track_mamba_state_decode(cache_indices)",
        "track_mamba_state_decode(layer_id)",
        "state_layer_cache",
    ),
    "srt/layers/attention/mamba/mamba2_metadata.py": ("mamba_cache_indices",),
    # fused accept: the verify kernel seeds from the accepted step, not the state
    "srt/layers/attention/linear/kda_backend.py": ("accept_count",),
    "srt/layers/layer_boundary/__init__.py": ("get_attn_tp_context",),
    "srt/layers/layer_boundary/adapters/attention.py": ("maybe_input_scattered",),
    "srt/layers/layer_boundary/residual/batch.py": ("start", "clear"),
    # the logits, replaced on a routed step by the tail's
    "srt/layers/logits_processor.py": (
        "_get_logits",
        "_get_logits(hidden_states)",
        "_get_logits(lm_head)",
        "_get_logits(logits_metadata)",
        "do_tensor_parallel_all_gather",
        "do_tensor_parallel_all_gather_dp_attn",
        "use_attn_tp_group",
        "use_fp32_lm_head",
        "logit_scale",
        "final_logit_softcapping",
    ),
    "srt/mem_cache/memory_pool.py": (
        "conv",
        "temporal",
        "intermediate_ssm",
        "intermediate_conv_window",
        "get_key_buffer",
        "get_index_k_with_scale_buffer",
        "get_compress_tail_buffers",
    ),
    "srt/model_executor/forward_batch_info.py": (
        "out_cache_loc",
        "req_pool_indices",
        "capture_hidden_mode",
    ),
    # ForwardMode and CaptureHiddenMode, in forward_batch_info.py before forward_mode.py
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "need_capture",
    ),
    "srt/model_executor/forward_context.py": (
        "get_attn_backend",
        "get_token_to_kv_pool",
    ),
    "srt/models/deepseek_v2.py": ("indexer",),
    "srt/models/glm5_next.py": (
        "model",
        "layers",
        "input_layernorm",
        "do_fuse_qkvbfg",
        "self_attn",
        "mlp",
        "hc_post",
        "norm",
        "is_linear_attn",
        "is_mrope_enabled",
        "logits_processor",
        "lm_head",
    ),
    "kernels/plugin_kernels/amd/spec.py": (
        "DeviceLimits",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
        "Feature",
        "widths",
        "deadline_s",
        "copies",
        "tokens_per_request",
    ),
    # NEXTN resolves to EAGLE
    "srt/arg_groups/speculative_hook.py": ('"EAGLE"', '"NEXTN"'),
    "srt/runtime_context.py": (
        "get_device",
        "get_exec",
        "get_model",
        "get_parallel",
        "get_spec",
        "process_model_config",
        '"tp_rank"',
        '"tp_size"',
        '"tp_group"',
    ),
}

# Each launch against SGLang's normal path on the same input and caches
# (SGLANG_AMD_MONO_CHECK, the serving check test): the streams it writes and the
# state or cache rows; the last layer's are its contracted output. The kernel
# quantizes the expert inputs to MXFP8 and SGLang's AITER MoE its own way, so the
# streams differ by about the MoE's error. The dense MLP runs on bf16 activations
# where SGLang quantizes them to FP8 per 128, so the bound that catches errors in it
# is the one against an f32 MLP on the launch's own FFN input. The dense bounds are
# 3x the largest difference this check measured in serving (TP2, TP4, TP8): on layers
# 0 to 2 the streams are the embedding's, small, so SGLang's FP8-activation MLP sets
# the streams difference. The tail's are 3x the largest over 270 real inputs.
#
# That is gfx950, whose check runs on decode steps. gfx942's launches serve verify
# steps only: the check runs on those and judges the values above against the same
# bounds. A verify step does not write the state but SGLang's verify scratch, the
# state after each draft token (``inter_rec``, ``inter_conv``), which is held to the
# bounds of the dense launches' state on the KDA heads of every rank (the largest of
# the ranks' distances is judged). The committed state it leaves as it found it,
# to the bit (``committed``). On its own FFN input rows a launch routes by the rule
# of SGLang's gate and top-k on logits it sums itself: its router logit is its own
# f32 sum rounded to bf16 and SGLang's is its GEMM's, so the two logits of an
# expert may be adjacent bf16 values, and a row may so take one expert outside the
# 8 SGLang's gate and top-k pick for it for one of them, where one such step
# carries a key across the row's boundary (most often the 9th expert for the 8th).
# What a row leaves out of those 8 that one bf16 step of one logit does not
# explain is held to none (``route_same_input_unexplained``: the most a row leaves
# out so, on the rank that leaves out most: with expert parallel every rank routes
# for itself); the most a row leaves out at all is reported and has no bound
# (``route_same_input_missed``). gfx950's check reports none of these.
#
# What an expert reads as FP8 the gfx942 launches quantize as SGLang does there: the
# layer input and a routed expert's intermediate by AITER's per_1x128 (one f32 scale
# a 128-wide block, its largest magnitude x f32(1 / 240)), the shared expert's
# intermediate as AITER's fused clamp + SiLU + multiply makes it (the f32 product,
# the scale its block's largest magnitude / 240). Their dense MLP runs on bf16
# activations, as gfx950's (``gfx942/kernel.py``). So a gfx942 KDA launch's streams
# and FFN input rows stay much closer to SGLang's than gfx950's, and gfx942 holds
# them to bounds of its own on top of the ones below (``gfx942/admission.py``:
# ``BOUNDS``): the FFN input rows of the step, and the streams on the rows the
# launch routes to the same 8 experts as SGLang's layer routes its own
# (``streams_same_route``). gfx950 states no such table and has none of its own.
NUMERICS = Numerics(
    NumericsKind.TOLERANCE,
    {
        "kda.streams.cosine": 0.95,
        "kda.conv.cosine": 0.9999,
        "kda.state.cosine": 0.9999,
        # a verify step's scratch rows: the bounds of the dense state
        # (``dense.state.rel``, ``dense.conv.rel``)
        "kda.inter_rec.rel": 3.5e-3,
        "kda.inter_conv.rel": 3e-3,
        # a verify launch leaves the committed state as it found it, to the bit
        "kda.committed.max_abs": 0.0,
        # on its own FFN input rows a launch leaves out none of the 8 experts SGLang's
        # router picks for a row, but one for one outside them where one bf16 step
        # of one logit carries a key across the row's boundary
        "kda.route_same_input_unexplained.max_abs": 0.0,
        "dsa.streams.cosine": 0.95,
        "dsa.kv.cosine": 0.995,
        # the completed index pools' keys, dequantized (FP8 value x pool scale)
        "dsa.index.cosine": 0.999,
        "dsa.tail_k.cosine": 0.9999,
        "dsa.tail_g.cosine": 0.9999,
        "dense.streams.rel": 0.11,
        "dense.conv.rel": 3e-3,
        "dense.state.rel": 3.5e-3,
        "dense.inter_rec.rel": 3.5e-3,
        "dense.inter_conv.rel": 3e-3,
        "dense.committed.max_abs": 0.0,
        "dense.x_vs_fp32.rel": 1.2e-2,
        # the launch's FFN input against the input of SGLang's MLP (serving max
        # 6.2e-3 at TP2 and TP4)
        "dense.mlp_in.rel": 2e-2,
        # the tail's logits (f32 of bf16, as SGLang's LM head and all-gather leave
        # them): in one row of a few the two bf16 roundings part (median 3e-5, max
        # 5.8e-4 over 270 inputs; launch and SGLang equally far from an f32 tail)
        "head.logits.rel": 1.8e-3,
        # the bound that catches errors in the tail: against an f32 tail on the same
        # input (hc_post, the stream mean, RMSNorm and the LM head in f32), each row's
        # distance in excess of SGLang's, relative to SGLang's (median 1.7e-5, max
        # 1.95e-2 over 270 inputs)
        "head.logits_vs_fp32.rel": 0.06,
        # the bounds an ISA has of its own (``BOUNDS`` in its ``admission.py``); an
        # ISA without that table has none
        **getattr(admission, "BOUNDS", {}),
    },
)


def _text(config):
    return getattr(config, "text_config", config)


def _covered_layers(config) -> list[int]:
    """Every layer: the dense layers below ``first_k_dense_replace``, then the MoE
    layers (one in ``moe_layer_freq``, which HF_CONFIG fixes at 1)."""
    return list(range(_text(config).num_hidden_layers))


def _dense(config, i: int) -> bool:
    return i < _text(config).first_k_dense_replace


def _replayssm_spec() -> bool:
    """Whether this server's MTP verifies on SGLang's ReplaySSM ring, which the wide
    launch serves and the narrow launches exclude. Never on gfx942: the wide launch
    is gfx950's, and ``_config_disable_reasons`` refuses that server there."""
    from sglang.srt.runtime_context import get_exec

    return admission.WIDE and bool(get_exec().mamba.enable_linear_replayssm_spec)


# The narrow launches' server args (the wide launch does not need them), as the
# ISA's directory states them
_NARROW_ARGS = admission.NARROW_ARGS


def _config_disable_reasons(cfg: ServerArgsView, hf_config) -> list[str]:
    from sglang.srt.layers.attention.dsa.utils import (
        aiter_can_use_preshuffle_paged_mqa,
    )

    if cfg.enable_linear_replayssm_spec:
        if not admission.WIDE:
            return [admission.NO_WIDE]
        return wide_spec.config_disable_reasons(cfg, hf_config)
    reasons = checkpoint_reasons(hf_config)
    reasons += [
        f"{arg} {getattr(cfg, arg)!r} is not one of {list(ok)}"
        for arg, ok in _NARROW_ARGS.items()
        if getattr(cfg, arg) not in ok
    ]
    reasons += state_reasons(state_dtypes())
    if cfg.page_size not in (None, PAGE_SIZE):
        reasons.append(
            f"--page-size {cfg.page_size}: the kpool caches need {PAGE_SIZE}"
        )
    # a verify request's rows are one draft chain, each row the next position
    if cfg.speculative_algorithm is not None and (
        cfg.speculative_eagle_topk != 1
        or cfg.speculative_num_steps is None
        or cfg.speculative_num_draft_tokens != cfg.speculative_num_steps + 1
    ):
        reasons.append("MTP verifies one draft chain: topk 1, draft tokens = steps + 1")
    # SGLang's FlashInfer KDA verify fuses the accept (KDAAttnBackend's
    # _can_fuse_accept_state): it skips the KDA state commit, which a verify
    # launch reads. Unset, the verify backend follows a FlashInfer decode backend
    decode = cfg.linear_attn_decode_backend or cfg.linear_attn_backend
    verify = cfg.linear_attn_verify_backend or (
        "flashinfer" if decode == "flashinfer" else None
    )
    if cfg.speculative_algorithm is not None and verify == "flashinfer":
        reasons.append(
            "MTP with the FlashInfer KDA verify backend fuses the accept, leaving "
            "the KDA state a verify launch reads uncommitted"
        )
    # unified memory keeps the verify scratch per request unit; a verify launch
    # writes request r's to row r
    if cfg.speculative_algorithm is not None and cfg.enable_unified_memory:
        reasons.append(
            "MTP with --enable-unified-memory keeps the verify scratch per request "
            "unit; a verify launch writes it at the request's batch position"
        )
    if not aiter_can_use_preshuffle_paged_mqa():
        reasons.append(
            "needs the index cache in AITER's preshuffled layout, which the kernels "
            "write; without AITER's preshuffle paged MQA, SGLang keeps it row-major"
        )
    # the checkpoint (and, where the launches are built for one, the parallelism) the
    # ISA's launches serve
    reasons += admission.config_reasons(cfg, hf_config)
    if importlib.util.find_spec("flydsl") is None:
        reasons.append("needs FlyDSL")
    return reasons


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    from sglang.srt.runtime_context import get_parallel

    if _replayssm_spec():
        return wide_spec.model_disable_reasons(model, hf_config, copies)
    weights = isa_module("weights")
    p = get_parallel()
    tp = p.tp_size
    reasons = []
    if model.is_mrope_enabled:
        reasons.append("multimodal rotary positions: the kernels take one per row")
    lp = model.logits_processor
    if (
        not lp.do_tensor_parallel_all_gather
        or lp.do_tensor_parallel_all_gather_dp_attn
        or lp.use_attn_tp_group
    ):
        reasons.append(
            "the tail all-gathers the logits over the TP group, as the logits "
            "processor does without DP attention or a DP LM head"
        )
    if lp.use_fp32_lm_head:
        reasons.append("the tail runs the LM head in bf16, not f32")
    for name, value in (
        ("logit_scale", lp.logit_scale),
        ("final_logit_softcapping", lp.final_logit_softcapping),
    ):
        if value:
            reasons.append(f"the tail does not apply the logits processor's {name}")
    for name, view in (
        ("LM head", weights.head_weights),
        ("embedding", weights.embed_weights),
    ):
        try:
            view(model, tp)
        except ValueError as e:
            reasons.append(f"{name}: {e}")
    for i in _covered_layers(hf_config):
        layer = model.model.layers[i]
        if "dsa" not in LAUNCHED and not layer.is_linear_attn:
            if not _dense(hf_config, i):
                continue  # gfx942: SGLang's own layer runs it, whatever it holds
            # a dense layer runs as a launch, and no launch of this ISA runs sparse
            # attention: the build has no weights of it to bind
            reasons.append(
                f"layer {i}: a dense layer with sparse attention; the launches run a "
                "dense layer with KDA attention only"
            )
            continue
        if _dense(hf_config, i):
            try:
                weights.dense_weights(layer, i, tp, {})
            except ValueError as e:
                reasons.append(f"layer {i}: {e}")
        else:
            # (under expert parallel, of the experts this card holds)
            why = admission.experts_reason(weights, layer, p)
            if why is not None:
                reasons.append(f"layer {i}: {why}")
        attn = layer.self_attn
        if layer.is_linear_attn and not attn.do_fuse_qkvbfg:
            reasons.append(
                f"layer {i}: needs the fused q | k | v | beta | f_a | g_a projection"
            )
        if not layer.is_linear_attn and attn.indexer is None:
            reasons.append(f"layer {i}: sparse attention without its indexer")
    return reasons


class _Owed(msgspec.Struct, frozen=True):
    """A covered layer's output with its FFN post still owed: x [S, HIDDEN], the
    streams after its attention [S, HC, HIDDEN], post [S, HC, 1], comb [S, HC, HC]."""

    x: torch.Tensor
    residual: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


def normed_rows(lm, owed: _Owed, S: int) -> torch.Tensor:
    """The final norm's rows of the last layer's owed output, as SGLang's forward
    hands them to the logits processor."""
    from sgl_amd_mono.glm53_flash import check

    owed_rows = (owed.x, owed.residual, owed.post, owed.comb)
    written = _written(lm.model.layers[-1], *(t[:S] for t in owed_rows))
    return lm.model.norm(check.contract(written))


def check_verify_page_table(page_table: torch.Tensor, verify: int) -> None:
    """Refuse a verify step whose rows of one request differ in ``page_table``: the
    sparse-attention launch scores a request's keys once, from its first row."""
    rows = page_table.reshape(-1, verify, page_table.shape[-1])
    if not torch.equal(rows, rows[:, :1].expand_as(rows)):
        raise RuntimeError(
            "GLM-5.3-Flash monokernel: the DSA backend's page table no longer repeats "
            "a verify request's row for each of its rows"
        )


def _written(module, x, residual, post, comb) -> torch.Tensor:
    """The streams with the owed FFN post applied, as SGLang's FFN exit writes them."""
    s = x.shape[0]
    return module.hc_post(x, residual.reshape(s, -1), comb, post.reshape(s, -1))


class _Layer:
    """One layer: its module, kind ("kda", "dsa" or "dense": KDA attention and the
    dense MLP) and per-width ops; its state or caches bind at its first launch and
    rebind if they move."""

    def __init__(self, i: int, module, kind: str, attn):
        self.i, self.module, self.kind, self.attn = i, module, kind, attn
        self.kda = kind != "dsa"  # the launch updates a KDA state
        self.ops: dict = {}  # width -> FlashLayerOp
        self.state = None  # FlashKdaState
        self.caches = None  # FlashDsaCaches


class _Built:
    """One rank's monokernels: the runtimes per (width, kind), each layer's ops, the
    tail's ops, and the forward."""

    def __init__(
        self,
        lm,
        layers: dict,
        runtimes: dict,
        heads: dict,
        tp: int,
        device,
        verify: int = 1,
        max_position: int = 0,
    ):
        config, layout = isa_module("config"), isa_module("layout")
        HC_MULT, HIDDEN = config.HC_MULT, config.HIDDEN
        ROW_BT, ROW_WORDS = layout.ROW_BT, layout.ROW_WORDS

        self.lm, self.model = lm, lm.model
        self._layers, self.runtimes, self.heads = layers, runtimes, heads
        self.last = max(layers)
        self.max_rows = TP_MAX_ROWS.get(tp, max(WIDTHS))
        # a step's rows a request: the verify step's draft tokens with MTP, else 1
        self.verify, self.max_position = verify, max_position
        # the launch checks run SGLang's layer next to each launch: on decode steps,
        # and on verify steps where the ISA's launches serve those only
        # (``admission.CHECK_VERIFY``)
        self.check_layers = check_enabled() and (verify == 1 or admission.CHECK_VERIFY)
        # layer 0's input besides its tokens: every stream a copy of the embedding row
        # (x = the row, post 1, comb 0, residual 0)
        n = max(WIDTHS)
        self.zero_x = torch.zeros(n, HIDDEN, dtype=torch.bfloat16, device=device)
        self.zero_res = torch.zeros(
            n, HC_MULT, HIDDEN, dtype=torch.bfloat16, device=device
        )
        self.one_post = torch.ones(n, HC_MULT, 1, dtype=torch.float32, device=device)
        self.zero_comb = torch.zeros(
            n, HC_MULT, HC_MULT, dtype=torch.float32, device=device
        )
        # per width: the step's sparse-attention row table and KDA state indices,
        # which layer 0's launch writes
        self.rows, self.kda_idx = {}, {}
        for w in {w for w, _ in runtimes}:
            rows = torch.full((w, ROW_WORDS), -1, dtype=torch.int32, device=device)
            rows[:, ROW_BT] = 0
            self.rows[w] = rows
            self.kda_idx[w] = torch.zeros(w, dtype=torch.int32, device=device)
        # a verify step's positions and request rows, made per row: a graph's step
        # table holds their addresses, so they are an eager step's
        self.verify_in = {
            w: torch.zeros(2, w, dtype=torch.int64, device=device) for w, _ in runtimes
        }
        # the logits processor returns the tail's logits on a routed step
        lp = lm.logits_processor
        self._own_logits, self._logits = lp._get_logits, None
        lp._get_logits = self._get_logits

    def _get_logits(self, hidden_states, lm_head, logits_metadata, *args, **kwargs):
        """The logits processor's logits: the tail's on a routed step (f32 [rows,
        vocab], as SGLang's LM head and all-gather leave them), else its own."""
        if self._logits is None:
            return self._own_logits(
                hidden_states, lm_head, logits_metadata, *args, **kwargs
            )
        return self._logits[: hidden_states.shape[0]]

    def forward(
        self,
        plan,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
    ):
        """``Glm5NextForConditionalGeneration.forward`` for a routed decode or MTP
        verify step (a verify step's rows are its requests' draft chains)."""
        lm = self.lm
        if (
            plan.key.rows > self.max_rows
            or plan.key.tokens_per_request != self.verify
            or input_embeds is not None
        ):
            return type(lm).forward(
                lm, input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )
        from sglang.srt.layers.layer_boundary import get_attn_tp_context

        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            owed, self._logits = self._backbone(
                plan, input_ids, positions, forward_batch
            )
        S = plan.key.rows
        # the logits processor stores its hidden states only when the step captures
        # them (fixed per decode graph): then the final norm's rows, else any rows
        mode = forward_batch.capture_hidden_mode
        if mode is not None and mode.need_capture():
            hidden = normed_rows(lm, owed, S)
        else:
            hidden = owed.x[:S]
        try:
            return lm.logits_processor(
                input_ids, hidden, lm.lm_head, forward_batch, None
            )
        finally:
            self._logits = None

    def _backbone(self, plan, input_ids, positions, forward_batch):
        """``Glm5NextModel.forward`` with every layer a launch, layer 0 from the
        tokens, then the tail: the last layer's ``_Owed`` and the gathered logits."""
        from sglang.srt.layers.layer_boundary.residual.batch import clear, start

        from sgl_amd_mono.glm53_flash import check

        start(forward_batch)
        S = plan.key.rows
        W = _width(S)
        layer_ids = sorted(self._layers)
        owed = self._layer(
            self._layers[layer_ids[0]], plan, input_ids, positions, None, forward_batch
        )
        for i in layer_ids[1:]:
            owed = self._layer(
                self._layers[i], plan, input_ids, positions, owed, forward_batch
            )
        logits = self.heads[W].launch(owed.x, owed.residual, owed.post, owed.comb)
        if self.check_layers and not torch.cuda.is_current_stream_capturing():
            check.tail(self.lm, self._own_logits, owed, logits, forward_batch, S)
        for (w, _), rt in self.runtimes.items():
            if w == W:
                rt.advance_step()
        clear(forward_batch)
        return owed, logits

    def _layer(self, L: _Layer, plan, input_ids, positions, owed, forward_batch):
        """Layer 0 from the step's tokens, or the previous launch's ``_Owed``; returns
        the layer's ``_Owed``."""
        from sglang.srt.model_executor.forward_context import get_attn_backend

        from sgl_amd_mono.glm53_flash import check

        S = plan.key.rows
        W = _width(S)
        checking = self.check_layers and not torch.cuda.is_current_stream_capturing()
        backend = cast("HybridLinearAttnBackend", get_attn_backend())
        V = self.verify
        # the KDA state indices and request rows are a request's (a verify step:
        # bs of them), the launches' a row's
        kda_md = cast(
            "MambaForwardMetadata", backend.linear_attn_backend.forward_metadata
        )
        slots = kda_md.mamba_cache_indices[: S // V]
        op = L.ops[W]
        if L.i == 0:
            ins = (
                self.zero_x[:W],
                self.zero_res[:W],
                self.one_post[:W],
                self.zero_comb[:W],
            )
            rpi = forward_batch.req_pool_indices[: S // V]
            pos = positions[:S]
            if V > 1:
                if backend.linear_attn_backend.accept_count is not None:
                    raise RuntimeError(
                        "GLM-5.3-Flash monokernel: a verify launch reads the committed "
                        "KDA state, not the fused accept's"
                    )
                slots = slots.repeat_interleave(V)
                buf = self.verify_in[W]
                # verify rows past the context are lookahead the scheduler
                # discards; a row's pools end at the context's
                buf[0, :S].copy_(pos.clamp(max=self.max_position))
                buf[1, :S].copy_(rpi.repeat_interleave(V))
                pos, rpi = buf[0, :S], buf[1, :S]
            idx = slots if slots.dtype == torch.int32 else slots.int()
            dsa_md = cast("DSAMetadata", backend.full_attn_backend.forward_metadata)
            page_table = dsa_md.real_page_table
            # the DSA backend repeats a verify request's page-table row for each row;
            # an eager step checks it (a graph replays without the host) where a
            # sparse-attention launch reads the table: without one, SGLang's own
            # layer reads its page table as it is
            if (
                V > 1
                and "dsa" in LAUNCHED
                and not torch.cuda.is_current_stream_capturing()
            ):
                check_verify_page_table(page_table[:S], V)
            plan.state["dsa_rows"] = (self.rows[W], page_table[:S])
            step = {
                "ids": input_ids[:S],
                "positions": pos,
                "out_cache_loc": forward_batch.out_cache_loc[:S],
                "req_pool_indices": rpi,
                "slots": self.kda_idx[W],
                "rows": self.rows[W],
            }
            streams = None
        else:
            ins = (owed.x, owed.residual, owed.post, owed.comb)
            idx = self.kda_idx[W]
            step = None
            streams = _written(L.module, *(t[:S] for t in ins)) if checking else None
        if checking:
            hidden = self.model.embed_tokens(input_ids[:S]) if L.i == 0 else streams
            ref = check.reference(
                L,
                positions,
                hidden,
                forward_batch,
                S,
                idx[:S],
                verify=V,
                model=self.model,
                layers=len(self._layers),
            )
        if L.kda:
            state = self._bind_kda(L, backend.linear_attn_backend, V)
            out = op.launch(*ins, state=state, state_idx=idx, step=step)
            # a verify step's states are committed after it, with their radix copy
            if V == 1:
                backend.linear_attn_backend.track_mamba_state_decode(
                    forward_batch, state.conv_state, state.rec_state, slots, L.i
                )
        else:
            self._bind_dsa(L, V, op.rt.key.kv_fp8)
            rows, page_table = plan.state["dsa_rows"]
            out = op.launch(*ins, caches=L.caches, rows=rows, page_table=page_table)
        if checking:
            written = _written(L.module, *(t[:S] for t in out))
            if L.i == self.last:
                written = check.contract(written)
            check.compare(
                L, ref, written, out, positions, forward_batch, S, idx[:S], verify=V
            )
        return _Owed(*out)

    @staticmethod
    def _bind_kda(L: _Layer, kda, verify: int):
        """The layer's KDA state, and with MTP (``verify`` rows a request) its
        verify scratch."""
        FlashKdaState = isa_module("runner").FlashKdaState

        cache = kda.state_layer_cache(L.i)
        conv, rec = cache.conv[0], cache.temporal
        ir = ic = None
        if verify > 1:
            ir, ic = cache.intermediate_ssm, cache.intermediate_conv_window[0]
        bound = (conv, rec, ir, ic)
        if L.state is not None and all(
            (a is None and b is None)
            or (a is not None and b is not None and a.data_ptr() == b.data_ptr())
            for a, b in zip(
                (
                    L.state.conv_state,
                    L.state.rec_state,
                    L.state.inter_rec,
                    L.state.inter_conv,
                ),
                bound,
            )
        ):
            return L.state
        P3, H, D = L.attn.conv_w.shape[0], L.attn.a_log.shape[0], 128
        if not (
            conv.dtype == torch.bfloat16
            and tuple(conv.shape[1:]) == (3, P3)
            and conv.stride()[1:] == (P3, 1)
            and rec.dtype in (torch.float32, torch.bfloat16)
            and tuple(rec.shape[1:]) == (H, D, D)
            and rec.stride()[1:] == (D * D, D, 1)
            and conv.shape[0] == rec.shape[0]
        ):
            raise RuntimeError(
                f"GLM-5.3-Flash monokernel: layer {L.i}: KDA state conv "
                f"{conv.dtype} {tuple(conv.shape)} {conv.stride()}, recurrent "
                f"{rec.dtype} {tuple(rec.shape)} {rec.stride()}; needs bf16 "
                f"[slots, 3, {P3}] and f32 or bf16 [slots, {H}, {D}, {D}]"
            )
        if verify > 1 and not (
            ir is not None
            and ic is not None
            and ir.dtype == rec.dtype
            and tuple(ir.shape[1:]) == (verify, H, D, D)
            and ir.stride()[1:] == (H * D * D, D * D, D, 1)
            and ic.dtype == torch.bfloat16
            and tuple(ic.shape[1:]) == (verify, 3, P3)
            and ic.stride()[1:] == (3 * P3, P3, 1)
        ):
            raise RuntimeError(
                f"GLM-5.3-Flash monokernel: layer {L.i}: KDA verify scratch "
                f"{None if ir is None else (ir.dtype, tuple(ir.shape), ir.stride())}, "
                f"conv window "
                f"{None if ic is None else (ic.dtype, tuple(ic.shape), ic.stride())}; "
                f"needs {rec.dtype} [rows, {verify}, {H}, {D}, {D}] and dense bf16 "
                f"[rows, {verify}, 3, {P3}]"
            )
        L.state = FlashKdaState(
            conv_state=conv, rec_state=rec, inter_rec=ir, inter_conv=ic
        )
        return L.state

    @staticmethod
    def _bind_dsa(L: _Layer, verify: int, kv_fp8: bool) -> None:
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

        # (an ISA without a sparse-attention launch has neither name and never
        # comes here)
        runner = isa_module("runner")
        INDEX_BLOCK_POOLS = runner.INDEX_BLOCK_POOLS
        FlashDsaCaches = runner.FlashDsaCaches

        pool = cast("HybridLinearKVPool", get_token_to_kv_pool())
        kv = pool.get_key_buffer(L.i)
        kv = kv.view(kv.shape[0], -1)
        idx = pool.get_index_k_with_scale_buffer(L.i)
        tail_k, tail_g = pool.get_compress_tail_buffers(L.i)
        if L.caches is not None and all(
            a.data_ptr() == b.data_ptr()
            for a, b in zip(
                (
                    L.caches.kv_cache,
                    L.caches.idx_cache,
                    L.caches.tail_k,
                    L.caches.tail_g,
                ),
                (kv, idx, tail_k, tail_g),
            )
        ):
            return
        reasons = []
        # HIP TileLang / AITER / Triton: raw per-tensor E4M3 [slots, 512], no scales;
        # bf16 is the same layout at 2 bytes a value. The kernel was built for one
        # of them, and reads the other's bytes as its own
        dtype = torch.float8_e4m3fn if kv_fp8 else torch.bfloat16
        if (
            kv.dtype != dtype
            or (kv.shape[1] != 512 if kv_fp8 else kv.shape[1] < 512)
            or kv.stride(1) != 1
        ):
            reasons.append(
                f"MLA cache {kv.dtype} {tuple(kv.shape)} {kv.stride()}, the kernel "
                f"needs {dtype} [slots, {'' if kv_fp8 else '>= '}512] with unit stride"
            )
        if (
            idx.dtype != torch.uint8
            or idx.dim() != 2
            or idx.shape[1] != INDEX_BLOCK_POOLS * 132
            or not idx.is_contiguous()
        ):
            reasons.append(
                f"index cache {idx.dtype} {tuple(idx.shape)}, needs contiguous uint8 "
                f"[pages, {INDEX_BLOCK_POOLS * 132}]"
            )
        # SGLang's ring: 4 slots a request, plus a verify step's draft tokens; a
        # verify chain's pool reads the 3 slots before its row, after the chain's
        # earlier rows wrote theirs
        ring = 4 if verify == 1 else verify + 3
        for name, t in (("k", tail_k), ("gate", tail_g)):
            if (
                t.dtype != torch.bfloat16
                or t.dim() != 3
                or t.shape[1] < ring
                or t.shape[2] != 128
                or not t.is_contiguous()
            ):
                reasons.append(
                    f"kpool {name} ring {t.dtype} {tuple(t.shape)}, needs contiguous "
                    f"bf16 [slots, >= {ring}, 128]"
                )
        if reasons:
            raise RuntimeError(
                f"GLM-5.3-Flash monokernel: layer {L.i}: " + "; ".join(reasons)
            )
        L.caches = FlashDsaCaches(
            kv_cache=kv, idx_cache=idx, tail_k=tail_k, tail_g=tail_g
        )


def _deadline(key, deadline_s: float, longest_s: int) -> float:
    """A step's first launch waits up to half the watchdog, at most ``longest_s``."""
    from sglang.srt.runtime_context import get_device

    if not key.tokens:
        return deadline_s
    watchdog = cast("Device", get_device()).watchdog_timeout
    return min(max(deadline_s, 0.5 * watchdog), longest_s)


def _build(model, hf_config, ctx) -> _Built:
    from sglang.srt.runtime_context import (
        get_model,
        get_parallel,
        get_spec,
        process_model_config,
    )

    from sgl_amd_mono.common import guard

    if _replayssm_spec():
        return wide_spec.build(model, hf_config, ctx)
    config, layout = isa_module("config"), isa_module("layout")
    runner, views = isa_module("runner"), isa_module("weights")
    FlashBuild = isa_module("kernel").FlashBuild
    KPOOL, POOLS_PER_TASK = config.KPOOL, layout.POOLS_PER_TASK
    p = get_parallel()
    tp, rank = p.tp_size, p.tp_rank
    # the MoE side of this rank's build, as the ISA's directory states it: the launch
    # key's fields, what ``layer_weights`` takes for the experts, and the key's KDA
    # split
    moe, moe_weights, split = admission.moe_build(config, tp, rank)
    device = model.model.layers[0].input_layernorm.weight.device
    copies = ctx.copies
    layers, weights = {}, {}
    for i in _covered_layers(hf_config):
        module = model.model.layers[i]
        if "dsa" not in LAUNCHED and not (
            _dense(hf_config, i) or module.is_linear_attn
        ):
            # gfx942: SGLang's own layer runs it between the launches
            # (``gfx942/forward.py``): no weights to bind, no launch to build
            layers[i] = _Layer(i, module, "dsa", None)
            continue
        if _dense(hf_config, i):
            kind, ffn = "dense", views.dense_weights(module, i, tp, copies)
        else:
            kind = "kda" if module.is_linear_attn else "dsa"
            ffn = views.layer_weights(module, i, *moe_weights, copies)
        if module.is_linear_attn:
            attn = views.kda_weights(module, i, tp, copies)
        else:
            attn = views.dsa_weights(module, i, tp, copies)
        layers[i] = _Layer(i, module, kind, attn)
        weights[i] = (ffn, attn)
    embedding = views.embed_weights(model, tp)
    head = views.head_weights(model, tp)
    dsa_formats = {
        (weights[i][1].fp8, weights[i][1].shuffled)
        for i in weights
        if layers[i].kind == "dsa"
    }
    if len(dsa_formats) > 1:
        raise ValueError(
            f"GLM-5.3-Flash monokernel: sparse-attention projections differ between "
            f"layers (fp8, shuffled): {sorted(dsa_formats)}"
        )
    (qkv8, qb8, o8), (qkv_sh, qb_sh, o_sh) = (
        dsa_formats.pop() if dsa_formats else ((True, True, True), (False,) * 3)
    )
    dense_formats = {
        weights[i][0].shuffled for i in weights if layers[i].kind == "dense"
    }
    if len(dense_formats) > 1:
        raise ValueError(
            "GLM-5.3-Flash monokernel: the dense MLPs' FP8 layouts differ between layers"
        )
    dense_sh = dense_formats.pop() if dense_formats else False
    expert_formats = {weights[i][0].fp8 for i in weights if layers[i].kind != "dense"}
    if len(expert_formats) > 1:
        raise ValueError(
            "GLM-5.3-Flash monokernel: the routed experts are FP8 in some layers and "
            "MXFP4 in others"
        )
    expert_fp8 = expert_formats.pop() if expert_formats else False
    # layer 0 (from the tokens) has its own runtime; the other dense layers share one
    kinds = {"embed": [0]}
    for kind in ("dense", "kda", "dsa"):
        kinds[kind] = sorted(i for i in weights if layers[i].kind == kind and i != 0)
    if layers[0].kind != "dense":
        raise ValueError("GLM-5.3-Flash monokernel: layer 0 must be a dense layer")
    fault_site, fault_after = guard.fault_injection(rank) or (0, 0)
    # the pools a sparse-attention row scores at most: the served context's, whole
    # score tasks of 256 pools
    context_len = process_model_config().context_len
    pools = -(-context_len // KPOOL)
    max_pools = -(-pools // POOLS_PER_TASK) * POOLS_PER_TASK
    # MTP: the target's verify steps, a draft chain of draft-tokens rows a request
    sp = get_spec()
    verify = (
        int(sp.speculative_num_draft_tokens)
        if sp.speculative_algorithm is not None
        else 1
    )
    state_bf16 = state_dtypes().temporal == torch.bfloat16
    # the MLA cache's type, where a sparse-attention launch reads the cache: an ISA
    # whose sparse-attention layers run SGLang's own layer does not ask for it
    kv_fp8 = "dsa" in LAUNCHED and get_model().kv_cache_dtype == "fp8_e4m3"
    runtimes, heads = {}, {}
    cap = TP_MAX_ROWS.get(tp, max(WIDTHS))
    widths = sorted({_width(r) for r in ctx.widths if r <= cap})
    if not widths:
        raise ValueError(
            f"GLM-5.3-Flash monokernel: TP{tp} runs at most {cap} rows on the kernels, "
            f"and this server's decode graphs route {sorted(ctx.widths)}"
        )

    def runtime(key):
        rt = runner.FlashRuntime(key, rank, p.tp_group.cpu_group, device)
        # at most the guard's longest deadline, in whole seconds
        rt.set_deadline(
            _deadline(key, ctx.deadline_s, guard.MAX_DEADLINE_TICKS // guard.CLOCK_HZ)
        )
        return rt

    # each runtime's peer handshake is collective: every rank builds them in one order
    for w in widths:
        for kind, ids in kinds.items():
            if not ids:
                continue
            key = FlashBuild(
                rows=w,
                tp=tp,
                launches_per_step=len(ids),
                **moe,
                **split,
                kda=kind != "dsa",
                state_bf16=state_bf16 and kind != "dsa",
                dsa=kind == "dsa",
                max_pools=max_pools if kind == "dsa" else 0,
                qkv_fp8=qkv8,
                qb_fp8=qb8,
                o_fp8=o8,
                qkv_shuffled=qkv_sh,
                qb_shuffled=qb_sh,
                o_shuffled=o_sh,
                dense=kind in ("dense", "embed"),
                dense_shuffled=dense_sh if kind in ("dense", "embed") else False,
                tokens=kind == "embed",
                verify=verify,
                grouped=w >= GROUPED_FROM and kind not in ("dense", "embed"),
                expert_fp8=expert_fp8 and kind not in ("dense", "embed"),
                kv_fp8=kv_fp8 and kind == "dsa",
                fault_site=fault_site,
                fault_after=fault_after,
            )
            runtimes[w, kind] = rt = runtime(key)
            for n, i in enumerate(ids):
                ffn, attn = weights[i]
                layers[i].ops[w] = runner.FlashLayerOp(
                    rt,
                    ffn,
                    n,
                    kda=attn if kind != "dsa" else None,
                    dsa=attn if kind == "dsa" else None,
                    embedding=embedding if kind == "embed" else None,
                )
        key = FlashBuild(
            rows=w,
            tp=tp,
            launches_per_step=1,
            **moe,
            head=True,
            fault_site=fault_site,
            fault_after=fault_after,
        )
        runtimes[w, "head"] = rt = runtime(key)
        heads[w] = runner.FlashHeadOp(rt, head)
    # Every rank builds every width. FlyDSL's disk cache hands a rank the kernels
    # another rank built (a lock per kernel), so each rank starts at its own share.
    start = len(widths) * rank // tp
    for w in widths[start:] + widths[:start]:
        for (rw, _), rt in runtimes.items():
            if rw == w:
                rt.precompile()
    # an ISA with a forward of its own (``admission.FORWARD``: SGLang's own layer
    # where a layer has no launch) builds that one
    built = isa_module(admission.FORWARD).Built if admission.FORWARD else _Built
    return built(model, layers, runtimes, heads, tp, device, verify, context_len - 1)


SPEC = MonoSpec(
    name="glm53_flash_hip",
    # the ISA this process's launches are built for, and only it; the wide launch's
    # widths are gfx950's
    devices={
        ISA: DeviceLimits(
            widths=ROWS + wide.widths(wide.SUPPORTED_L[0]) if admission.WIDE else ROWS,
            tp_sizes=TP_SIZES,
            resident_blocks=BLOCKS,
        )
    },
    # decode steps, or the target's verify steps of MTP (the NextN draft runs
    # SGLang's forward); on gfx942 with expert parallel
    features=FEATURES,
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"dsa"}),
        server_args={
            # the MLA cache's type, where a launch reads the cache (``_NARROW_ARGS``
            # has no such entry on an ISA whose launches read none)
            **{
                arg: frozenset(ok)
                for arg, ok in _NARROW_ARGS.items()
                if arg == "kv_cache_dtype"
            },
            "moe_runner_backend": frozenset({"auto", "aiter"}),
            # MTP: the NextN draft's verify steps (NEXTN resolves to EAGLE)
            "speculative_algorithm": frozenset({None, "EAGLE"}),
            # the launches record no expert distribution, and layer 44 would record
            # outside its layer (SGLang's forward sets it per layer)
            "expert_distribution_recorder_mode": frozenset({None}),
        },
        env={
            # benchmark routing overrides: the kernel routes with the model's own router
            "SGLANG_SIMULATE_UNIFORM_EXPERTS": False,
            "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": False,
            # the kernel breaks router ties in AITER's grouped top-k order, the path
            # SGLang takes with this off; on, its Triton gate keeps the lower expert id
            "SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK": False,
            # PP spec remaps the verify scratch rows; a verify launch writes request
            # r's to row r
            "SGLANG_ENABLE_PP_SPEC": False,
        },
    ),
    numerics=NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    config_disable_reasons=_config_disable_reasons,
)
