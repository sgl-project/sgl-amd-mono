# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next's MTP draft on gfx950: its spec and forward (RFC #43949).

The NEXTN draft runs its own steps: a draft extend of R requests x 4 rows
(DRAFT_EXTEND_V2) and the chain's draft decode steps of R x 1 (DECODE on the
draft's runner). Monokernel API version 1 routes a draft model by the target's
key, ("target_verify", R, draft tokens), which the draft never runs, so the spec
routes the draft's own steps itself: at build, ``_route_draft_steps`` puts a
wrapper in front of the model's forward, before the runtime installs its own
over it. The wrapper routes a step by its forward mode, batch size, rows and
hidden-state buffer alone, so a captured graph replays the decision made at
capture, as a routed step does. It relies on every draft call site calling the
instance attribute ``model.forward`` (pinned by a unit test), and does itself
what the runtime does for a routed step, checking the draft's attention backend
("qsa") once per step mode. It can move to SGLang if a later monokernel API
routes a draft's own steps.

Every draft extend and draft decode step of 1 to 8 requests runs the launch: one
the launch cannot read raises instead of running SGLang's forward; larger steps
run SGLang's forward. ``_build`` turns SGLang's QSA MTP index sharing off for the
draft: with it on, SGLang's draft decode reuses the selection its own draft extend
stored, which a launched extend never writes, so a batch growing past 8 requests
would decode with a stale selection. SGLang's capture check never sees a draft
step, so this module logs each draft key the first time it launches. Check mode
(``SGLANG_AMD_MONO_CHECK``) does not cover the draft yet, and fault injection arms
the target's launches only.

A draft step is one launch (``gfx950/runner.DraftRunner``): the MTP input fusion
(the token embedding and the target's hyper-connection hidden states, each
normalized and projected), the QSA decoder layer and the draft's mixer;
``_Draft.forward`` returns what ``Qwen4ExpForCausalLMMTP.forward`` does. The
weights are SGLang's, read in place, except the copies logged at startup: the
hyper-connection mixers, router and input-fusion projections packed for the MFMA
tiles, and the FP8 projections SGLang keeps row-major, zero-padded in AITER's
shuffle.

The draft's lm_head is an FP8 copy (``_DraftHead``, README section 6), requantized
when SGLang hands the draft the target's lm_head (``set_lm_head_from_target``). At
TP > 1 it is the rank's vocab shard; the copy returns the shard's bf16 logits for
SGLang's logits all-gather.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Optional

import torch

try:
    from sglang.kernels.plugin_kernels.amd.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Requirements,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Requirements,
    )

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.qwen38_flash_next import spec as target

logger = logging.getLogger(__name__)

# The SGLang names this module reads, by file under the sglang package (``f(p)``: a
# parameter, ``"x"``: a string literal); test/unit/test_contract.py pins them.
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Requirements",
    ),
    "srt/models/qwen4_exp_mtp.py": (
        "Qwen4ExpForCausalLMMTP",
        "model",
        "lm_head",
        "logits_processor",
        "_set_hc_logits_hidden_states",
        "forward(input_ids)",
        "forward(positions)",
        "forward(forward_batch)",
        "forward(input_embeds)",
    ),
    "srt/models/qwen3_5.py": ("layers", "embed_tokens", "rotary_emb"),
    # the draft worker hands the draft the target's lm_head after the build
    "srt/models/qwen3_5_mtp.py": ("set_embed_and_head", "set_lm_head_from_target"),
    "srt/layers/radix_attention.py": ("layer_id",),
    "srt/model_executor/forward_batch_info.py": (
        "spec_info",
        "forward_mode",
        "batch_size",
        "next_token_logits_buffer",
    ),
    # the FP8 draft head enters _compute_lm_head's quant-method branch; the
    # logits are returned as is when they are the logits buffer
    "srt/layers/logits_processor.py": (
        "should_apply_lm_head_quant_method",
        "_UNQUANTIZED_LM_HEAD_METHODS",
        "_compute_lm_head",
        "_copy_logits_to_buffer",
        "next_token_logits_buffer",
    ),
    # ForwardMode and CaptureHiddenMode, in forward_batch_info.py before forward_mode.py
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_draft_extend_v2",
        "is_decode",
    ),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/layers/attention/base_attn_backend.py": ("decode_attention_backend_str",),
    "srt/layers/attention/qsa/glue.py": ("resolve_qsa_sparse_backend",),
    "srt/layers/attention/qwen_sparse_attn_backend.py": ("_mtp_shared_sparse_indices",),
    "srt/configs/qwen4_exp.py": ("text_config", "index_share_for_mtp_iteration"),
    # the draft worker reads the flag from the draft's config, text_config first,
    # when it sets up the draft's attention backends, after the draft's build
    "srt/speculative/eagle_worker_v2.py": (
        '"index_share_for_mtp_iteration"',
        "_configure_qsa_mtp_index_share",
    ),
    "srt/speculative/draft_utils.py": ('"qsa"',),
    "srt/speculative/*.py": ("hidden_states",),
    "srt/runtime_context.py": (
        "get_parallel",
        '"tp_size"',
        '"tp_rank"',
        '"tp_group"',
    ),
    "srt/distributed/parallel_state.py": ("cpu_group",),
}

# the TP sizes the draft launch serves: the target's. At TP > 1 the launch runs the
# rank's shard of the MTP layer (QSA q heads and KV head, MoE intermediate) with the
# all-reduces and the vocab-sharded embedding exchange inside the kernel; the
# logits are all-gathered by SGLang's logits processor, as for its own draft
TP_SIZES = target.TP_SIZES

# The draft runs on its own QSA backends whatever --speculative-draft-attention-backend
# says (speculative/draft_utils.py stamps them "qsa"); the launch writes their caches.
DRAFT_ATTENTION_BACKENDS = frozenset({"qsa"})


def _tokens_per_request(model) -> int:
    """A draft extend's rows a request: the target's verify rows."""
    return target.TOKENS


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.qwen38_flash_next.gfx950 import weights

    reasons = []
    tp = get_parallel().tp_size
    if tp not in TP_SIZES:
        reasons.append(f"the draft launch runs the MTP layer at TP {TP_SIZES}")
        return reasons
    return reasons + weights.mtp_reasons(model, tp)


def _step_backend() -> Optional[str]:
    """The decode attention backend the current step runs on."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    return get_attn_backend().decode_attention_backend_str


def _shares_mtp_sparse_indices() -> bool:
    """Whether the current step's QSA backend holds SGLang's shared MTP selection
    (index sharing on)."""
    from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = resolve_qsa_sparse_backend(get_attn_backend())
    return getattr(backend, "_mtp_shared_sparse_indices", None) is not None


def _turn_off_mtp_index_share(hf_config) -> None:
    """Turn SGLang's QSA MTP index sharing off for the draft (see the module
    docstring). The draft worker reads the flag from the draft's own config,
    text_config first, after the build and before it sets up the draft's
    attention backends, so no shared selection is ever created."""
    text = target._text(hf_config)
    was = getattr(text, "index_share_for_mtp_iteration", None)
    for config in (text, hf_config):
        config.index_share_for_mtp_iteration = False
    logger.info(
        "monokernel qwen38_flash_next MTP draft: SGLang's QSA MTP index sharing off "
        "(index_share_for_mtp_iteration %r -> False), so every draft decode "
        "selects its own blocks",
        was,
    )


DRAFT_HEAD_FP8_ENV = "SGLANG_AMD_MONO_QWEN38_DRAFT_HEAD_FP8"


class _Fp8HeadMethod:
    """The quant method SGLang's ``_compute_lm_head`` applies to ``_DraftHead``
    (any method outside its unquantized set)."""

    def apply(self, layer, x, bias=None):
        assert bias is None
        return layer.project(x)


class _DraftHead:
    """The lm_head a launched draft step passes SGLang's logits processor: an e4m3
    copy of the model's lm_head with a scale a vocab row (see the module
    docstring). It writes fp32 logits, into the step's logits buffer when the
    shapes match (the processor then returns them as they are)."""

    def __init__(self, lm, *, tp: int):
        self.lm = lm
        # TP > 1: the lm_head is the rank's vocab shard; the projection returns bf16
        # logits of the shard for SGLang's all-gather (see the module docstring)
        self.tp = int(tp)
        self.quant_method = _Fp8HeadMethod()
        self.weight = self.scale = None
        self.source = None
        self.out = None
        self.warned = False

    @staticmethod
    def _key(w):
        # _version counts in-place writes (an update copied into the same parameter)
        return (w.data_ptr(), w._version, tuple(w.shape), w.dtype, w.device)

    def refresh(self) -> None:
        """(Re)quantize the model's current lm_head weight if it changed."""
        import torch

        from sgl_amd_mono.qwen38_flash_next.gfx950 import draft_head

        w = getattr(self.lm.lm_head, "weight", None)
        if w is None or w.dtype != torch.bfloat16 or w.dim() != 2:
            self.weight = self.scale = self.source = None
            return
        key = self._key(w)
        if key == self.source:
            return
        with torch.no_grad():
            q, s = draft_head.quantize_rows(w.detach())
            if self.weight is not None and self.weight.shape == q.shape:
                # into the buffers captured draft graphs read, so they replay the new copy
                self.weight.copy_(q)
                self.scale.copy_(s)
            else:
                self.weight, self.scale = q, s
        self.source = key
        logger.info(
            "monokernel qwen38_flash_next MTP draft: FP8 lm_head copy %s (%.2f GB) "
            "for the draft's proposals; the target verifies with the bf16 lm_head",
            tuple(self.weight.shape),
            (self.weight.numel() + 4 * self.scale.numel()) / 1e9,
        )

    def current(self) -> bool:
        """Whether the copy is the model's current lm_head; refreshes it outside
        graph capture, else (a capture with a stale copy) the step uses bf16."""
        import torch

        w = getattr(self.lm.lm_head, "weight", None)
        if w is not None and self.source == self._key(w):
            return True
        if not torch.cuda.is_current_stream_capturing():
            self.refresh()
            return self.weight is not None
        if not self.warned:
            self.warned = True
            logger.warning(
                "monokernel qwen38_flash_next MTP draft: lm_head changed before a "
                "graph capture without a refresh; this graph runs the bf16 lm_head"
            )
        return False

    def project(self, x):
        # out: the step's logits buffer, set by the draft forward right before the logits processor, whose
        # quant-method branch does not forward it; with TP 1 (the only TP the spec builds) the processor returns
        # the head's output as the logits
        import torch

        from sgl_amd_mono.qwen38_flash_next.gfx950 import draft_head

        out, self.out = self.out, None
        if self.tp > 1:
            # the shard's logits, gathered by the logits processor (bf16, as the bf16
            # head's are, so its symmetric-memory all-gather takes them)
            return draft_head.gemv(
                x.to(torch.bfloat16), self.weight, self.scale, out_dtype=torch.bfloat16
            )
        n = self.weight.shape[0]
        if (
            out is None
            or out.dtype != torch.float32
            or tuple(out.shape) != (x.shape[0], n)
            or not out.is_contiguous()
        ):
            out = None
        return draft_head.gemv(
            x.to(torch.bfloat16),
            self.weight,
            self.scale,
            out_dtype=torch.float32,
            out=out,
        )


class _Draft:
    """The draft's launch and its forward."""

    def __init__(self, lm, runner):
        self.lm, self.runner = lm, runner
        self.seen: set = set()
        self.backend_checked: set = set()
        on = os.environ.get(DRAFT_HEAD_FP8_ENV, "1") == "1"
        self.head = _DraftHead(lm, tp=runner.tp) if on else None
        self.routes: dict = {}  # TP > 1: each draft step key's agreed verdict

    def lockstep(self, key, ok: bool) -> bool:
        """TP > 1: ``ok`` on every rank, agreed at the key's first eager step (every
        rank runs the same draft steps; a rank-local verdict would desync the
        launches' epochs and tags). TP 1: ``ok``."""
        group = getattr(self.runner, "cpu_group", None)
        if group is None:
            return ok
        if key not in self.routes:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Qwen3.8-Flash-Next MTP draft step {key} first seen in a capture"
                )
            self.routes[key] = target.agreed(group, ok)
        return self.routes[key]

    def takes(self, forward_batch, input_embeds=None) -> bool:
        """Whether the launch runs this step: static properties of the step only
        (mode, batch size, rows, the hidden-state buffer), so graph-capture safe.

        A draft extend or draft decode of 1 to ``max_reqs`` requests the launch
        cannot read raises, eager or in capture: SGLang's forward must not run a
        draft step the launch serves (see the module docstring)."""
        from sgl_amd_mono.qwen38_flash_next.gfx950.runner import (
            HC_DIM,
            draft_eligible,
        )

        r, fb = self.runner, forward_batch
        hidden = None if fb.spec_info is None else fb.spec_info.hidden_states
        ok = input_embeds is None and draft_eligible(fb, hidden, r.L_ext, r.max_reqs)
        mode, R = fb.forward_mode, int(fb.batch_size)
        is_extend = mode.is_draft_extend_v2()
        if not (is_extend or mode.is_decode()) or not 1 <= R <= r.max_reqs:
            return False  # (draft_eligible takes none of these)
        if self.lockstep((mode.name, R, int(fb.input_ids.numel())), ok):
            return True
        if input_embeds is not None:
            what = "input embeddings"
        elif hidden is None:
            what = "no hidden states"
        else:
            strided = "" if hidden.is_contiguous() else " (strided)"
            what = f"hidden states {hidden.dtype} {tuple(hidden.shape)}{strided}"
        key = (mode.name, R, int(fb.input_ids.numel()))
        rows = R * r.L_ext if is_extend else R
        raise ValueError(
            f"Qwen3.8-Flash-Next MTP draft step {key} has {what}: the launch takes "
            f"every draft step of 1 to {r.max_reqs} requests, {rows} rows of "
            f"contiguous bf16 [rows, {HC_DIM}] hidden states and no input "
            "embeddings; refusing to run SGLang's draft forward"
        )

    def check_backend(self, forward_batch) -> None:
        """Refuse a draft step on an attention backend whose caches the launch does
        not write, or that shares one QSA selection across the draft steps, once
        per step mode (what the runtime does for routed steps)."""
        mode = forward_batch.forward_mode.name
        if mode in self.backend_checked:
            return
        backend = _step_backend()
        if backend not in DRAFT_ATTENTION_BACKENDS:
            raise ValueError(
                f"monokernel {SPEC.name} needs a draft attention "
                f"backend in {sorted(DRAFT_ATTENTION_BACKENDS)}, this {mode} step's "
                f"is {backend!r}"
            )
        if _shares_mtp_sparse_indices():
            raise ValueError(
                f"monokernel {SPEC.name}: this {mode} step's QSA "
                "backend shares one sparse selection across the MTP draft steps "
                "(index_share_for_mtp_iteration on); SGLang's draft decode would "
                "read a selection the launched draft extend never writes"
            )
        self.backend_checked.add(mode)

    def step(self, input_ids, forward_batch):
        """``Qwen4ExpForCausalLMMTP.forward`` for a step the launch takes."""
        lm, fb = self.lm, forward_batch
        key = (fb.forward_mode.name, int(fb.batch_size), int(input_ids.numel()))
        if key not in self.seen:
            self.seen.add(key)
            logger.info("monokernel qwen38_flash_next MTP draft runs %s", key)
        x, hc = self.runner.launch(fb, fb.spec_info.hidden_states)
        head = lm.lm_head
        if self.head is not None and self.head.current():
            head = self.head
            head.out = getattr(fb, "next_token_logits_buffer", None)
        out = lm.logits_processor(input_ids, x, head, fb)
        lm._set_hc_logits_hidden_states(out, hc, fb)
        return out

    def forward(
        self, plan, input_ids, positions, forward_batch, input_embeds=None, *_, **kw
    ):
        """A step the runtime routes: the launch, or SGLang's forward. The draft's
        own steps reach the launch through ``_route_draft_steps``."""
        if self.takes(forward_batch, input_embeds):
            return self.step(input_ids, forward_batch)
        lm = self.lm
        return type(lm).forward(
            lm, input_ids, positions, forward_batch, input_embeds, **kw
        )


def _route_draft_steps(model, draft: _Draft) -> None:
    """The draft-step wrapper in front of the model's forward (see the module
    docstring); every other step runs the forward it wraps. Runs in build, so the
    runtime's forward wraps this one."""
    standard = model.forward

    # Graph runners inspect the original parameters to select forward arguments.
    @functools.wraps(standard)
    def forward(*args, **kwargs):
        # (input_ids, positions, forward_batch, input_embeds=None, ...)
        fb = kwargs["forward_batch"] if "forward_batch" in kwargs else args[2]
        embeds = kwargs.get("input_embeds", args[3] if len(args) > 3 else None)
        if draft.takes(fb, embeds):
            draft.check_backend(fb)
            ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
            return draft.step(ids, fb)
        return standard(*args, **kwargs)

    model.forward = forward


def _refresh_head_on_share(model, draft: _Draft) -> None:
    """Requantize the FP8 draft head after SGLang hands the draft the target's
    lm_head (after the build, before the draft's graphs are captured)."""
    if draft.head is None:
        return
    for name in ("set_embed_and_head", "set_lm_head_from_target"):
        standard = getattr(model, name, None)
        if standard is None:
            continue

        def share(*args, _standard=standard, **kwargs):
            result = _standard(*args, **kwargs)
            draft.head.refresh()
            return result

        setattr(model, name, functools.wraps(standard)(share))


def _build(model, hf_config, ctx) -> _Draft:
    import torch

    from sgl_amd_mono.qwen38_flash_next.gfx950 import weights
    from sgl_amd_mono.qwen38_flash_next.gfx950.runner import DraftRunner

    _turn_off_mtp_index_share(hf_config)
    tp, rank, group = target.tp_rank_group()
    params = weights.param_ptrs(model)
    views = weights.mtp_views(model, ctx.copies, params, tp)
    layer = model.model.layers[0]
    rope = layer.rotary_emb
    runner = DraftRunner(
        views=views,
        embed_w=model.model.embed_tokens.weight,
        cos_sin=lambda: rope.cos_sin_cache_as(torch.bfloat16),
        layer_id=layer.attn.layer_id,
        ntok_extend=target.TOKENS,
        max_reqs=target.MAX_R,
        eos_token_id=int(target._text(hf_config).eos_token_id),
        device=model.model.embed_tokens.weight.device,
        # SGLANG_AMD_MONO_FAULT_INJECT stalls the target's launches only, so the
        # fault-injection test knows which launch stopped
        fault=None,
        # TP > 1: the second peer buffer handshake, after the target's on every rank
        tp=tp,
        rank=rank,
        cpu_group=group,
    )
    runner.set_deadline(ctx.deadline_s)
    draft = _Draft(model, runner)
    _route_draft_steps(model, draft)
    _refresh_head_on_share(model, draft)
    logger.info(
        "monokernel qwen38_flash_next MTP draft: draft extend steps of up to %d x %d "
        "rows and draft decode steps of up to %d x 1 are routed by the spec's "
        "wrapper of the draft's forward, and one it cannot launch raises; each key "
        "logs 'MTP draft runs' at its first launch",
        runner.max_reqs,
        runner.L_ext,
        runner.max_reqs,
    )
    return draft


SPEC = MonoSpec(
    name="qwen38_flash_next_mtp_draft_hip",
    devices={
        "gfx950": DeviceLimits(
            widths=tuple(range(1, target.MAX_R * target.TOKENS + 1)),
            tp_sizes=TP_SIZES,
            resident_blocks=BLOCKS,
        )
    },
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    # the launcher checks the target's requirements; a draft step is checked
    # against these by the draft-step wrapper
    requires=Requirements(attention_backends=DRAFT_ATTENTION_BACKENDS),
    numerics=target.NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    tokens_per_request=_tokens_per_request,
)
