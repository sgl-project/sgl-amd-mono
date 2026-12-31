# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 on gfx950: the monokernel spec and its forward (RFC sgl-project/sglang#43949).

The model has 78 layers of weights and runs layers 26 to 53 twice: 106 passes (slots) a
step. Every pass is a launch of GLM-5.3's layer kernel (``glm53/gfx950/kernel.py``):

- the prelude (slots 0 to 25), the first cycle (26 to 53) and the coda (82 to 105) as
  GLM-5.3's layers;
- the second cycle (54 to 81) on the first cycle's weights, in the two-bank form: a row
  attends to the first cycle's keys at the top-k its paired first-cycle slot attended, and
  to its newest 128 keys of the slot's own cache, under one softmax.

Before slots 26, 54 and 82 a launch (``edge.py``) blends a cycle's output with its input
and computes the next blend's factor; the layer launches write to their runtime's buffers,
so the first cycle's input is kept as a copy.

SGLang's positions are multimodal (three axes a row). The launches read a row's own rotary
factors, filled once a step, and count its keys from its place in the sequence.

Steps the launches do not cover (prefill, more rows than the TP size's widths) run
SGLang's forward, as does every step without the switch.
"""

from __future__ import annotations

import functools
import importlib.util
import logging
from typing import Optional

import msgspec
import torch
from sglang.kernels.plugin_kernels.amd.spec import (
    DeviceLimits,
    Feature,
    MonoSpec,
    Requirements,
)

from sgl_amd_mono.common.hooks import check_enabled
from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.glm53 import spec as glm53
from sgl_amd_mono.glm54.config import TEXT_CONFIG, WINDOW

logger = logging.getLogger(__name__)

# the TP size each checkpoint's launches are tuned for, by its quantization method
TP_OF = {"quark": 4, "mxfp8": 8}
FORMAT_OF = {"quark": "MXFP4", "mxfp8": "MXFP8"}
TP_SIZES = tuple(sorted(TP_OF.values()))
# a build has those of these its decode graphs need, up to the TP size's last in
# ``TUNED_MOE``: 6 is one request with five draft steps
WIDTHS = (2, 4, 6, 8, 10, 12, 16)
ROWS = tuple(range(1, max(WIDTHS) + 1))
# the MXFP4 terms the launches read the bf16 shared expert as (``weights.py``)
SHARED_TERMS = 2
# the ``Glm53Build`` options each width of the MoE layers is fastest with at a TP size,
# beside ``lean``, which every launch has (test/kernels/glm53/check_build.py --time). A
# launch's values are those of a build without them, bit for bit, or up to the order of
# sums (``share_reads``)
TUNED_MOE = {
    4: {
        2: {},
        4: {
            "share_reads": True,
            "l2_values": True,
            "predict": 4,
            "down_ahead": 3,
            "early_down": 3,
        },
        6: {},
        8: {"two_shot": True, "l2_values": True, "predict": 4},
        10: {},
        12: {"l2_handoff": True, "predict": 5},
    },
    8: {
        2: {},
        4: {},
        6: {},
        8: {"predict": 4},
        10: {},
        12: {"predict": 4},
        16: {"l2_handoff": True},
    },
}


def tp_widths(tp: int) -> tuple[int, ...]:
    """The widths the launches are built for at a TP size."""
    return tuple(TUNED_MOE[tp])


# The SGLang names this module reads beside ``glm53/spec.py``'s (test/unit/test_contract.py
# pins them)
SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py": (
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Requirements",
    ),
    "srt/arg_groups/fields/*.py": ("enable_unified_memory",),
    "srt/configs/glm_loop.py": (
        "GlmLoopLayout",
        "effective_layers",
        "alias_pairs",
        "cycle_starts",
        "first_cycle_start",
        "first_coda_slot",
        "region_boundaries",
        "is_loop_slot",
        "effective_to_physical",
        "physical_layers",
    ),
    "srt/environ.py": ("SGLANG_FORCE_MXFP8_BLOCK_CONVERT_DENSE",),
    "srt/models/deepseek_v2.py": (
        "rotary_emb",
        "attn_mqa",
        "layer_id",
        "post_attention_layernorm",
        "experts",
    ),
    "srt/models/glm_loop.py": (
        "GlmLoopForConditionalGeneration",
        "loop_layout",
        "loop_damp_gates",
        "loop_state",
        "reset",
    ),
    "srt/layers/attention/base_attn_backend.py": ("kv_layers",),
    "srt/layers/attention/dsa_backend.py": (
        "forward_metadata",
        "real_page_table",
        "req_to_token_pool",
        "token_to_kv_pool",
    ),
    "srt/mem_cache/kv/alloc/id_space.py": ("IdSpaceKind", "SLIDING_WINDOW"),
    "srt/mem_cache/swa_memory_pool.py": ("full_to_swa_index_mapping",),
    "srt/mem_cache/kv/router.py": ("plays(layer_id)", "plays(role)"),
    "srt/layers/rotary_embedding/*.py": ("cos_sin_cache", '"axis_map"'),
    "srt/layers/layer_boundary/__init__.py": ("get_attn_tp_context",),
    "srt/layers/layer_boundary/residual/batch.py": ("start", "clear"),
    "srt/mem_cache/memory_pool.py": (
        "get_key_buffer",
        "get_index_k_with_scale_buffer",
        "req_to_token",
    ),
    "srt/model_executor/forward_batch_info.py": (
        "mrope_positions",
        "positions",
        "out_cache_loc",
        "req_pool_indices",
        "spec_info",
        "forward_mode",
    ),
    "srt/model_executor/forward_mode.py|srt/model_executor/forward_batch_info.py": (
        "is_target_verify",
    ),
    "srt/speculative/eagle_info.py|srt/speculative/eagle_utils.py": (
        "draft_token_num",
    ),
    "srt/model_executor/forward_context.py": (
        "get_attn_backend",
        "get_token_to_kv_pool",
    ),
    "srt/runtime_context.py": (
        "get_model",
        "get_parallel",
        "process_model_config",
        '"tp_rank"',
        '"tp_size"',
        '"tp_group"',
    ),
}


def _text(hf_config):
    return getattr(hf_config, "text_config", hf_config)


def _quant_reasons(cfg, quant: dict) -> list[str]:
    """Why the checkpoint's formats, or its TP size, are not ones the launches run."""
    from sglang.srt.environ import envs

    method, reasons = quant.get("quant_method"), []
    if method not in TP_OF:
        return [f"needs the MXFP4 or the MXFP8 checkpoint, got {method!r}"]
    if cfg.tp_size != TP_OF[method]:
        reasons.append(
            f"the {FORMAT_OF[method]} checkpoint needs --tp-size {TP_OF[method]}"
        )
    if method == "quark":
        if (why := glm53._quant_reason(quant)) is not None:
            reasons.append(why)
        return reasons
    if quant.get("fmt") != "e4m3":
        reasons.append(f"needs MXFP8 weights in E4M3, got {quant.get('fmt')!r}")
    if not envs.SGLANG_FORCE_MXFP8_BLOCK_CONVERT_DENSE.get():
        reasons.append(
            "the MXFP8 checkpoint needs SGLANG_FORCE_MXFP8_BLOCK_CONVERT_DENSE=1: the "
            "launches run the attention in block FP8"
        )
    return reasons


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    text = _text(hf_config)
    reasons = [
        f"needs GLM-5.4's {key} = {want!r}, got {getattr(text, key, None)!r}"
        for key, want in TEXT_CONFIG.items()
        if getattr(text, key, None) != want
    ]
    rope = getattr(text, "rope_parameters", None) or {}
    if rope.get("rope_type", "default") != "default":
        reasons.append(f"RoPE {rope.get('rope_type')!r}: the softmax scale is unscaled")
    if cfg.page_size not in (None, glm53.PAGE_SIZE):
        reasons.append(
            f"--page-size {cfg.page_size}: the DSA caches need {glm53.PAGE_SIZE}"
        )
    if cfg.enable_unified_memory:
        reasons.append(
            "--enable-unified-memory: the windows are looked up by real slots"
        )
    if cfg.speculative_algorithm is not None and (
        cfg.speculative_eagle_topk != 1
        or cfg.speculative_num_steps is None
        or cfg.speculative_num_draft_tokens != cfg.speculative_num_steps + 1
    ):
        reasons.append("MTP verifies one draft chain: topk 1, draft tokens = steps + 1")
    reasons += _quant_reasons(
        cfg, getattr(hf_config, "quantization_config", None) or {}
    )
    if importlib.util.find_spec("flydsl") is None:
        reasons.append("needs FlyDSL")
    return reasons


def _owned(layout) -> list[int]:
    """The slots whose layer holds its weights: all but the second cycle's."""
    aliases = {dst for dst, _ in layout.alias_pairs}
    return [i for i in range(layout.effective_layers) if i not in aliases]


def _model_disable_reasons(model, hf_config, copies: dict) -> list[str]:
    from sglang.srt.runtime_context import get_parallel

    from sgl_amd_mono.glm53.gfx950.weights import (
        N_EXPERTS,
        dense_reason,
        embedding,
        experts_reason,
        head_weights,
        is_dense,
        unshuffled_projections,
    )
    from sgl_amd_mono.glm54.edge import gate_reason
    from sgl_amd_mono.glm54.weights import shared_reason

    p, lm, reasons = get_parallel(), model.model, []
    reasons += [why for why in map(gate_reason, lm.loop_damp_gates) if why is not None]
    for i in _owned(model.loop_layout):
        layer = lm.layers[i]
        if is_dense(layer):
            why = dense_reason(layer, p.tp_size)
        else:
            physical = model.loop_layout.effective_to_physical[i]
            why = experts_reason(layer.mlp, N_EXPERTS) or shared_reason(
                layer.mlp, physical, copies
            )
        if why is not None:
            reasons.append(f"slot {i}: {why}")
        names = unshuffled_projections(layer)
        if names:
            reasons.append(f"slot {i}: {names} need AITER's (16, 16) FP8 layout")
        indexer = layer.self_attn.indexer
        if indexer is not None and not indexer.use_gfx950_fused_indexer:
            reasons.append(f"slot {i}: needs SGLang's gfx950 fused DSA indexer")
    rotary = lm.layers[0].self_attn.rotary_emb
    if getattr(rotary, "axis_map", None) is None:
        reasons.append("needs the multimodal rotary's axis map")
    lp = model.logits_processor
    if (
        not lp.do_tensor_parallel_all_gather
        or lp.do_tensor_parallel_all_gather_dp_attn
        or lp.use_attn_tp_group
    ):
        reasons.append("the tail all-gathers the logits over the TP group")
    if lp.use_fp32_lm_head or lp.use_fp32_lm_head_output:
        reasons.append("the tail runs the LM head in bf16, not f32")
    for name in ("logit_scale", "final_logit_softcapping"):
        if getattr(lp, name):
            reasons.append(f"the tail does not apply the logits processor's {name}")
    for name, weights in (("LM head", head_weights), ("embedding", embedding)):
        try:
            weights(model, p.tp_size, p.tp_rank)
        except ValueError as e:
            reasons.append(f"{name}: {e}")
    return reasons


class _Pass:
    """A slot's layer as check mode runs it: GLM-5.3's forward alone, without the loop's
    edge and the top-k hand-over, which ``_Built._backbone`` does for the launches."""

    def __init__(self, layer):
        self.mlp, self.self_attn = layer.mlp, layer.self_attn
        self.post_attention_layernorm = layer.post_attention_layernorm
        self._forward = super(type(layer), layer).forward

    def __call__(self, positions, hidden, forward_batch, zero, *_, prev_topk_indices):
        # GLM-5's layer takes the top-k where DeepSeek's takes another argument
        return self._forward(
            positions, hidden, forward_batch, zero, prev_topk_indices=prev_topk_indices
        )


class _Slot:
    """One pass: its layer module, its launch weights (a second-cycle slot's are its
    first-cycle partner's), its op a width, its caches once bound and, on a second-cycle
    slot, the rows' slots in its pool this step (check mode reads them)."""

    def __init__(self, i: int, kind: str, module, weights, prefix: Optional[int]):
        self.i, self.kind, self.module, self.w = i, kind, module, weights
        self.prefix = prefix  # a second-cycle slot's first-cycle partner
        self.ops: dict = {}
        self.caches = self.own_slots = None


class _Rows:
    """A width's tables, filled once a step."""

    def __init__(self, W: int, first_lists: int, device):
        from sgl_amd_mono.glm53.gfx950.config import HIDDEN
        from sgl_amd_mono.glm53.gfx950.runner import TOPK, Glm53Step

        i32, i64, bf16 = torch.int32, torch.int64, torch.bfloat16
        z = functools.partial(torch.zeros, device=device)
        self.step = Glm53Step(
            positions=z(W, dtype=i64),
            slots=torch.full((W,), -1, dtype=i64, device=device),
            indptr=z(W + 1, dtype=i32),
            req_ids=z(W, dtype=i32),
            page_table=z(W, 1, dtype=i32),
            topk=z(W * TOPK + 1, dtype=i32),
        )
        # the first cycle's top-k lists, one an indexer slot: the second cycle reads each
        # again after later indexer launches have run
        self.first = [z(W * TOPK + 1, dtype=i32) for _ in range(first_lists)]
        self.ids = torch.full((W,), -1, dtype=i32, device=device)
        self.window = z(W, WINDOW + 1, dtype=i32)
        self.own_slots = torch.full((W,), -1, dtype=i64, device=device)
        self.cos, self.sin = z(W, 32, dtype=bf16), z(W, 32, dtype=bf16)
        # the loop's edges: the first cycle's input, then its output blended (the second
        # cycle's input), whose place in turn takes the loop's output; a factor a cycle
        self.edges = [z(W, HIDDEN, dtype=bf16) for _ in range(2)]
        self.betas = [z(W, dtype=bf16) for _ in range(2)]


class _Built:
    """One rank's launches: a runtime a (width, kind), an op a (slot, width), the tail a
    width, and the forward."""

    def __init__(self, lm, slots, runtimes, heads, epochs, rows, device, context_len):
        self.lm, self.model, self.layout = lm, lm.model, lm.loop_layout
        self.slots, self.runtimes, self.heads = slots, runtimes, heads
        self.epochs, self.rows = epochs, rows
        self.max_position = context_len - 1
        self.widths = tuple(sorted(rows))
        self.max_rows = self.widths[-1]
        self.check_slots = check_enabled()
        rotary = self.model.layers[0].self_attn.rotary_emb
        # [positions, 64]: cos, then sin
        self.cos_sin = rotary.cos_sin_cache.to(torch.bfloat16).contiguous()
        self.axis_map = rotary.axis_map.to(device=device, dtype=torch.int64)
        lp = lm.logits_processor
        self._own_logits, self._logits = lp._get_logits, None
        # check mode: each slot's top-k as SGLang's layer selected it this step
        self._ref_topk: dict = {}
        lp._get_logits = self._get_logits

    def _get_logits(self, hidden_states, lm_head, logits_metadata, *args, **kwargs):
        """The tail's logits on a routed step, else the logits processor's own."""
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
        """``Glm5NextForConditionalGeneration.forward`` for a routed decode or verify
        step."""
        lm = self.lm
        if input_embeds is not None or plan.key.rows > self.max_rows:
            return type(lm).forward(
                lm, input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )
        from sglang.srt.layers.layer_boundary import get_attn_tp_context

        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            normed, self._logits = self._backbone(plan, input_ids, forward_batch)
        try:
            return lm.logits_processor(
                input_ids, normed, lm.lm_head, forward_batch, None
            )
        finally:
            self._logits = None

    def _backbone(self, plan, input_ids, forward_batch):
        from sglang.srt.layers.layer_boundary.residual.batch import clear, start

        start(forward_batch)
        S = plan.key.rows
        W = glm53._width(S, self.widths)
        rows = self.rows[W]
        step = self._step(rows, input_ids, forward_batch, S)
        own = msgspec.structs.replace(step, slots=rows.own_slots, window=rows.window)
        h = rows.ids
        now, lists, paired = step, iter(rows.first), {}
        for slot in self.slots:
            i = slot.i
            if i in self.layout.region_boundaries:
                h = self._edge(i, h, rows)
            if slot.prefix is not None:
                tables = msgspec.structs.replace(own, topk=paired[slot.prefix])
            else:
                if slot.kind == "index":
                    first = self.layout.is_loop_slot(i)
                    topk = next(lists) if first else step.topk
                    now = msgspec.structs.replace(step, topk=topk)
                tables = now
                if self.layout.is_loop_slot(i):
                    paired[i] = now.topk
            self._bind(slot, slot.ops[W].rt.kv_dtype)
            launch = functools.partial(
                slot.ops[W].launch, h, slot.caches, rows.cos, rows.sin, tables
            )
            h = self._checked(slot, launch, tables, h, input_ids, forward_batch, S, W)
        logits, normed = self.heads[W].launch(h)
        if self._checks():
            from sgl_amd_mono.glm53 import check

            check.tail(self.lm, h[:S], logits[:S], normed[:S])
            self.model.loop_state.reset()
        self.epochs[W].advance()
        clear(forward_batch)
        return normed[:S], logits

    def _checks(self) -> bool:
        return self.check_slots and not torch.cuda.is_current_stream_capturing()

    def _checked(
        self, slot, launch, tables, h, input_ids, forward_batch, S: int, W: int
    ):
        """``launch()``, in check mode next to SGLang's layer on the same input and
        caches (``glm53/check.py``)."""
        if not self._checks():
            return launch()
        from sgl_amd_mono.glm53 import check

        view = _Slot(slot.i, slot.kind, _Pass(slot.module), slot.w, slot.prefix)
        if slot.prefix is not None:
            view.own_slots = tables.slots
        x = self.model.embed_tokens(input_ids[:S]) if slot.i == 0 else h[:S].clone()
        topk = None
        if slot.w.index is None:  # the previous slot's list, or the paired one's
            topk = self._ref_topk[slot.i - 1 if slot.prefix is None else slot.prefix]
        ref = check.reference(
            view, forward_batch.mrope_positions, x, forward_batch, S, topk
        )
        self._ref_topk[slot.i] = topk if ref["topk"] is None else ref["topk"]
        out = launch()
        rt, indexer = slot.ops[W].rt, slot.w.index is not None
        check.compare(
            view,
            ref,
            out[:S],
            forward_batch.positions,
            forward_batch,
            S,
            step=tables,
            scores=check.launch_scores(rt, S) if indexer else None,
        )
        if slot.w.dense:
            check.dense(view, slot.ops[W], ref, out[:S], forward_batch.positions[:S])
        return out

    def _edge(self, i: int, z, rows: _Rows):
        """The loop's edge before slot ``i``, and the slot's input: ``z`` itself, kept as
        a copy, before the first cycle; after a cycle, its output blended with its input."""
        from sgl_amd_mono.glm54.edge import loop_edge

        layout, (kept, h), (beta, next_beta) = self.layout, rows.edges, rows.betas
        if i == layout.first_cycle_start:
            loop_edge(z, None, None, self.model.loop_damp_gates[0], kept, beta)
            return z
        if i < layout.first_coda_slot:
            loop_edge(z, kept, beta, self.model.loop_damp_gates[1], h, next_beta)
            return h
        loop_edge(z, h, next_beta, None, kept, None)
        return kept

    def prewarm(self) -> None:
        """Compile the small launches of a step at load, not in a step or a graph
        capture: its tables and the loop's three edges, on this rank's own buffers."""
        from sgl_amd_mono.glm54 import tables

        tables.prewarm(self.cos_sin, self.axis_map)
        rows = self.rows[self.widths[0]]
        z = torch.zeros_like(rows.edges[0])
        for i in (*self.layout.cycle_starts, self.layout.first_coda_slot):
            self._edge(i, z, rows)

    @staticmethod
    def _bind(slot: _Slot, kv_dtype: torch.dtype) -> None:
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

        from sgl_amd_mono.glm53.gfx950.runner import (
            INDEX_PAGE_TOKENS,
            KV_ROW,
            Glm53Caches,
        )

        pool = get_token_to_kv_pool()

        def bank(i):
            kv = pool.get_key_buffer(i)
            if kv.dtype != kv_dtype or kv.shape[-1] != KV_ROW or not kv.is_contiguous():
                raise RuntimeError(
                    f"GLM-5.4 monokernel: slot {i}: MLA cache {kv.dtype} "
                    f"{tuple(kv.shape)}; needs contiguous {kv_dtype} [slots, 1, {KV_ROW}]"
                )
            return kv.view(kv.shape[0], KV_ROW)

        kv = bank(slot.i)
        prefix = None if slot.prefix is None else bank(slot.prefix)
        idx = None
        if slot.w.index is not None:
            idx = pool.get_index_k_with_scale_buffer(slot.i)
            if idx.dtype != torch.uint8 or not idx.is_contiguous():
                raise RuntimeError(
                    f"GLM-5.4 monokernel: slot {slot.i}: index cache {idx.dtype} "
                    f"{tuple(idx.shape)}; needs contiguous uint8"
                )
            idx = idx.view(idx.shape[0], INDEX_PAGE_TOKENS, -1)
        slot.caches = Glm53Caches(kv=kv, idx=idx, prefix=prefix)

    def _step(self, rows: _Rows, input_ids, forward_batch, S: int):
        """The step's tables: GLM-5.3's from the rows' places in the sequence, their
        rotary factors, and the second cycle's window (its slots newest first) with the
        rows' slots in that bank, which are the window's first."""
        from sglang.srt.model_executor.forward_context import get_attn_backend

        from sgl_amd_mono.glm53 import tables
        from sgl_amd_mono.glm54.tables import loop_rows

        st, backend = rows.step, get_attn_backend()
        tables.step_rows(
            st,
            forward_batch.out_cache_loc,
            forward_batch.positions,
            S,
            self.max_position,
            ids_in=input_ids,
            ids=rows.ids,
        )
        later = self.model.layers[self.layout.cycle_starts[1]].self_attn.attn_mqa
        loop_rows(
            rows.cos,
            rows.sin,
            self.cos_sin,
            self.axis_map,
            forward_batch.mrope_positions,
            S,
            _window_lookup(backend, later, forward_batch),
            rows.window,
            rows.own_slots,
        )
        page_table = backend.forward_metadata.real_page_table[:S]
        return msgspec.structs.replace(st, page_table=page_table)


def _window_lookup(backend, layer, forward_batch):
    """Where the step's table launch looks the second cycle's windows up."""
    from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind

    from sgl_amd_mono.glm54.tables import WindowLookup

    verify, to_window = forward_batch.forward_mode.is_target_verify(), None
    if backend.kv_layers.plays(layer.layer_id, IdSpaceKind.SLIDING_WINDOW):
        to_window = backend.token_to_kv_pool.full_to_swa_index_mapping
        if to_window is None:
            raise RuntimeError("GLM-5.4 monokernel: the window pool has no slot map")
    return WindowLookup(
        req_to_token=backend.req_to_token_pool.req_to_token,
        req_rows=forward_batch.req_pool_indices,
        tokens_per_req=forward_batch.spec_info.draft_token_num if verify else 1,
        out_cache_loc=forward_batch.out_cache_loc,
        positions=forward_batch.positions,
        to_window=to_window,
    )


def moe_options(rows: int, tp: int) -> dict:
    """The ``Glm53Build`` options of a MoE layer's launch of ``rows`` rows."""
    return {"lean": True, **TUNED_MOE[tp][rows]}


def _build(model, hf_config, ctx) -> _Built:
    from sglang.srt.runtime_context import (
        get_model,
        get_parallel,
        process_model_config,
    )

    from sgl_amd_mono.common import guard
    from sgl_amd_mono.glm53.gfx950.layout import INDEX_KEYS_PER_TASK
    from sgl_amd_mono.glm53.gfx950.runner import (
        Glm53Build,
        Glm53Epochs,
        Glm53HeadOp,
        Glm53LayerOp,
        Glm53Runtime,
    )
    from sgl_amd_mono.glm53.gfx950.weights import (
        embedding,
        head_weights,
        is_dense,
        is_mxfp8,
        layer_weights,
        rope_tables,
    )
    from sgl_amd_mono.glm54.weights import expert_names, fuse_shared_expert

    p, lm, layout = get_parallel(), model.model, model.loop_layout
    tp, rank, copies = p.tp_size, p.tp_rank, ctx.copies
    device = lm.layers[0].input_layernorm.weight.device
    owned = _owned(layout)
    partner = dict(layout.alias_pairs)
    mxfp8 = is_mxfp8(lm.layers[owned[-1]].mlp.experts)
    terms = 1 if mxfp8 else SHARED_TERMS
    weights = {}
    for i in owned:
        layer = lm.layers[i]
        dense = is_dense(layer)
        physical = layout.effective_to_physical[i]
        fused = (
            None if dense else fuse_shared_expert(layer.mlp, physical, copies, terms)
        )
        weights[i] = layer_weights(layer, i, tp, copies, fused=fused)
    for dst, src in layout.alias_pairs:
        # a second-cycle slot holds its partner's Parameters: the same storage again
        for name in expert_names(lm.layers[src].mlp.experts):
            to, of = (getattr(lm.layers[j].mlp.experts, name) for j in (dst, src))
            if to.data_ptr() != of.data_ptr():
                to.data = of.data
    emb = embedding(model, tp, rank)
    vocab_rows = emb.shape[0]
    head = head_weights(model, tp, rank)
    weights[0] = msgspec.structs.replace(weights[0], w_r=emb)
    # checks that every indexer's rotary table is the attention's
    rope_tables([lm.layers[i] for i in owned], {})
    shuffled = {w.shuffled for w in weights.values()}
    if len(shuffled) != 1:
        raise ValueError("GLM-5.4 monokernel: the layers' FP8 layouts differ")
    shuffled = shuffled.pop()

    def kind(i: int) -> str:
        if i in partner:
            return "loop"
        w = weights[i]
        if w.dense:
            return "dense" if i else "embed"
        return "index" if w.index is not None else "shared"

    slots = [
        _Slot(i, kind(i), lm.layers[i], weights[partner.get(i, i)], partner.get(i))
        for i in range(layout.effective_layers)
    ]
    for s in slots:
        if s.w.dense and s.w.index is None:
            raise ValueError(f"GLM-5.4 monokernel: dense slot {s.i} runs no indexer")
    if slots[layout.first_cycle_start].kind != "index":
        raise ValueError("GLM-5.4 monokernel: the first cycle starts with no indexer")
    kinds: dict = {}
    for s in slots:
        kinds.setdefault(s.kind, []).append(s)
    lists = sum(s.kind == "index" and layout.is_loop_slot(s.i) for s in slots)
    kv_fp8 = get_model().kv_cache_dtype == "fp8_e4m3"
    context_len = process_model_config().context_len
    table = lm.layers[0].self_attn.rotary_emb.cos_sin_cache
    if table.shape[0] < context_len:
        raise ValueError(
            f"GLM-5.4 monokernel: the rotary table holds {table.shape[0]} positions, "
            f"the server's context is {context_len}"
        )
    max_seq = -(-context_len // INDEX_KEYS_PER_TASK) * INDEX_KEYS_PER_TASK
    cap = max(tp_widths(tp))
    widths = sorted({glm53._width(r, WIDTHS) for r in ctx.widths if r <= cap})
    if not widths:
        raise ValueError(
            f"GLM-5.4 monokernel: TP{tp} runs at most {cap} rows on the launches, and "
            f"this server's decode graphs route {sorted(ctx.widths)}"
        )
    fault_site, fault_after = guard.fault_injection(rank) or (0, 0)
    runtimes, heads = {}, {}
    epochs = {w: Glm53Epochs(len(kinds) + 1, device) for w in widths}

    def runtime(key):
        rt = Glm53Runtime(key, rank, p.tp_group.cpu_group, device, epochs[key.rows])
        longest = guard.MAX_DEADLINE_TICKS // guard.CLOCK_HZ
        rt.set_deadline(glm53._deadline(key, ctx.deadline_s, longest))
        return rt

    # each runtime's peer handshake is collective: every rank builds them in one order
    for w in widths:
        for name, members in kinds.items():
            one = members[0].w
            indexer = one.index is not None and name != "loop"
            key = Glm53Build(
                rows=w,
                tp=tp,
                launches_per_step=len(members),
                with_indexer=indexer,
                index_max_seq=max_seq if indexer else 0,
                fp8_shuffled=shuffled,
                kv_fp8=kv_fp8,
                fault_site=fault_site,
                fault_after=fault_after,
                dense=one.dense,
                tokens=name == "embed",
                vocab_rows=vocab_rows if name == "embed" else 0,
                mxfp4=one.mxfp4,
                native_fp4=one.mxfp4,
                mxfp8=one.mxfp8,
                window=WINDOW if name == "loop" else 0,
                rope_rows=True,
                shared_terms=1 if one.dense else terms,
                **({"lean": True} if one.dense else moe_options(w, tp)),
            )
            rt = runtimes[w, name] = runtime(key)
            for n, s in enumerate(members):
                own = (
                    msgspec.structs.replace(s.w, index=None) if name == "loop" else s.w
                )
                s.ops[w] = Glm53LayerOp(rt, own, n)
        key = Glm53Build(
            rows=w,
            tp=tp,
            launches_per_step=1,
            with_indexer=False,
            index_max_seq=0,
            fp8_shuffled=shuffled,
            fault_site=fault_site,
            fault_after=fault_after,
            head=True,
            vocab_rows=vocab_rows,
        )
        rt = runtimes[w, "head"] = runtime(key)
        heads[w] = Glm53HeadOp(rt, head)
    for s in kinds["loop"]:
        s.w = msgspec.structs.replace(s.w, index=None)
    start = len(widths) * rank // tp
    for w in widths[start:] + widths[:start]:
        for (rw, _), rt in runtimes.items():
            if rw == w:
                rt.precompile()
    # SGLang's startup line lists every batch size within the spec's widths, which are not
    # per TP size: say which of those steps this TP size's launches do not take
    fallback = sorted(r for r in ctx.widths if r > cap)
    logger.info(
        "monokernel %s: TP%d builds %s at widths %s; steps of more than %d rows run "
        "SGLang's forward%s",
        SPEC.name,
        tp,
        {k: len(v) for k, v in kinds.items()},
        widths,
        cap,
        f", the routed steps of {fallback} rows too" if fallback else "",
    )
    rows = {w: _Rows(w, lists, device) for w in widths}
    built = _Built(model, slots, runtimes, heads, epochs, rows, device, context_len)
    built.prewarm()
    return built


def _load_tensor(copies: dict, model, name: str, tensor: torch.Tensor) -> None:
    from sgl_amd_mono.glm54.weights import keep_shared

    keep_shared(copies, range(model.loop_layout.physical_layers), name, tensor)


SPEC = MonoSpec(
    name="glm54_hip",
    devices={
        "gfx950": DeviceLimits(widths=ROWS, tp_sizes=TP_SIZES, resident_blocks=BLOCKS)
    },
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"dsa"}),
        server_args={
            "kv_cache_dtype": frozenset({"auto", "bfloat16", "fp8_e4m3"}),
            "moe_runner_backend": frozenset({"auto", "aiter"}),
            "speculative_algorithm": frozenset({None, "EAGLE"}),
            "enable_hisparse": frozenset({False}),
            "expert_distribution_recorder_mode": frozenset({None}),
        },
        env={
            "SGLANG_DSA_FUSE_TOPK": True,
            "SGLANG_SIMULATE_UNIFORM_EXPERTS": False,
            "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": False,
        },
    ),
    numerics=glm53.NUMERICS,
    model_disable_reasons=_model_disable_reasons,
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    config_disable_reasons=_config_disable_reasons,
    load_tensor=_load_tensor,
)
