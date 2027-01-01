# SPDX-License-Identifier: Apache-2.0
# Adapted from sgl-project/sgl-amd-mono#138 at 4985c78 (sgl_amd_mono/minimax_m31/spec.py),
# which is not merged: the hand-off of the front launch's results to SGLang's attention
# (Built._front_handoff, _prepared) follows its _front.
"""MiniMax-M3.1-Flash's forward on gfx942: SGLang's own, a segment at a time.

A routed DSpark verify step runs ``Built.forward`` in place of the model's forward:
it takes what that takes and returns what it returns. The step is SGLang's walk over
the layers (``MiniMaxM3Model.forward``, entered through the vision-language
wrapper's embedding routine) with every layer opened into its segments, in the order
the layer runs them:

    front   the previous output's inter-card sum and residual add, the input norm,
            the q | k | v | index projection, the per-head norms and RoPE, and the
            step's K, V and index keys written to SGLang's caches
    select  the block selection: every row's scores of its request's cached index
            keys, a block at a time, and its 16 best blocks
    core    the sparse attention over those blocks and the merge: the rows o_proj
            reads
    ffn     o_proj, its inter-card sum, the residual add and the post-attention
            norm, then the MoE (the dense MLP in layers 0 to 2), whose inter-card
            sum the next layer's front completes

with the entry (the embedding) before the first layer and the tail (the final norm,
the logits) after the last. A segment runs as a launch where ``LAUNCHES`` names one,
and as SGLang's own modules where it names none: the same calls in the same order
as the model's forward makes, so a step without a launch is the model's bit for bit.

A launch takes whole requests only (8 rows each, a kernel a width). The server pads
a step into the smallest captured graph that holds it, so the graph of n requests
would replay steps of fewer where one of those has no graph of its own: a width is
launched only where every smaller one is served too (``whole_request_widths``), and
the other widths' steps run SGLang's own modules.

The hand-offs, as a launch takes a segment:

- ffn (``Built._ffn_handoff``): the attention runs without its o_proj and hands on
  this rank's rows [rows, 2048]; the segment takes them and the residual stream's
  residual [rows, 6144] and returns the FFN's output with its inter-card sum
  complete and the residual after the attention, both the same bits on every rank;
  the forward writes that residual to the stream and records the output with a
  plain add, so the next front only adds and norms.
- front (``Built._front_handoff``): the segment takes the previous output with its
  sum complete [rows, 6144] (the embeddings before layer 0) and the residual it is
  added to (none before layer 0), and returns the residual after the add, q
  [rows, 2048] and index q [rows, 128], with the step's K, V and index keys written
  to SGLang's caches. The forward writes the residual to the stream, hands it to
  the draft's capture where the layer is captured, and marks the layer's caches as
  written, so SGLang's attention reads them and stores nothing.

- select (``Built._select_handoff``): the segment takes the step's index q
  [rows, 128], the layer's index keys being in SGLang's cache, and returns every
  row's blocks, int32 [rows, 16] in ascending order, -1 past the blocks of a row
  that sees fewer. SGLang's attention takes them in place of its own scoring,
  through its backend's hook for layers that share a selection.
- core (``Built._core_handoff``): the segment takes the step's q [rows, 2048] and
  every row's blocks (the select launch's, or SGLang's own) and returns this rank's
  attention rows [rows, 2048]; the forward hands them to o_proj as the attention's
  ``forward_core`` does, or to the FFN segment where that applies o_proj.
- whole (``Built._whole_handoff``): a layer's core and ffn and the next layer's
  front and select as one, where all four are hand-offs. It takes the layer's q and
  blocks and the stream's residual, and returns the next layer's q and blocks and
  the residual after its front's add, with the step's K, V and index keys of the
  next layer in SGLang's caches. The step is then the first layer's front and
  select, a whole hand-off a layer, and the last layer's core and ffn
  (``Built._layers_whole``). Its two ends can be the hand-off's too
  (``Built._layers_ends``): the entry (the tokens to the first layer's q and blocks
  and the embeddings, ``Built._first_handoff``) and the last layer's core and ffn
  with the final norm (``Built._last_handoff``).

An eager step and a step captured in a CUDA graph run the same code: the same
launches on the same arguments. They differ in one place, after the step's last
launch: with the step's two ends as launches an eager step returns a copy of the
last launch's hidden states, and a captured step the launch's buffer
(``Built._own``). The test hook:

- Check mode (``SGLANG_AMD_MONO_CHECK=1``) runs SGLang's own forward on an eager
  step's batch first, twice, and logs whether this forward's hidden states are its
  bit for bit and whether SGLang's repeat themselves. It also runs the step once
  through each launch hand-off that has a stand-in and is not in use,
  and logs whether that is SGLang's bit for bit. A segment that runs as a launch is
  logged against SGLang's own modules on copies of its inputs, a layer at a time;
  a launched FFN's routing too, a row at a time: a row routed to other experts than
  SGLang's is counted and named, and the output is held to SGLang's bits on the
  others. A result outside what the launches declare is a warning, logged once
  more as ``monokernel check violation: ...``, the line a serving test greps
  (``_log_checked``). The runs SGLang makes of a step before it records it in a
  CUDA graph are eager too, but not held: SGLang's custom all-reduce returns zeros
  in them, so its own forward is no reference there (``_warming_up``). While a step
  is held, SGLang's routed experts run on triton_kernels, the path the launches
  reproduce: an SGLang that has ``moe.w4a16_experts_gfx942`` runs a batch of up to
  64 rows in that kernel otherwise, which adds the same products in another order
  (``_experts_on_triton_kernels``). Under such an SGLang a launched FFN's output
  is held twice: to the triton_kernels path's bytes, and to the kernel's, SGLang's
  standard path, within what the spec declares of it (``STANDARD_PATH_BOUNDS``,
  ``_log_standard``).
"""

from __future__ import annotations

import logging
import time
from contextlib import ExitStack, contextmanager
from typing import Callable, NamedTuple

import torch

from sgl_amd_mono.common.cache import ensure_writable_flydsl_cache
from sgl_amd_mono.common.hooks import check_enabled

from . import weights
from .admission import EXPERTS, LAYERS, SPARSE_BLOCK, SPARSE_TOPK, TP, VERIFY_ROWS

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them); what it
# reproduces of SGLang's forward is pinned by test_minimax_m31_gfx942_forward_drift.py
SGLANG_READS = {
    "srt/models/minimax_m3_vl.py": (
        "model",
        "lm_head",
        "logits_processor",
        "forward(get_embedding)",
        "forward(pp_proxy_tensors)",
        "capture_aux_hidden_states",
    ),
    "srt/models/minimax_m3.py": (
        "embed_tokens",
        "norm",
        "finalize_norm",
        "end_layer",
        "layers_to_capture",
        '"_is_layer_to_capture"',
        "_norm_quant",
        "_can_fuse_mega_moe_epilogue",
        "attn_boundary",
        "ffn_boundary",
        "self_attn",
        "mlp",
        "forward_prepare",
        "forward_core",
        "o_proj",
        "disable_index_value",
        "_mark_sparse_kv_cached_by_fusion",
        "head_dim",
        "attn",
        "layer_id",
        "pp_group",
        # check mode's reference of a launched FFN's shared expert
        "shared_experts",
        "act_fn",
        "_swiglu_oai_mxfp8",
        "_compute_router_logits",
        "topk",
        # check mode: the layer's routed experts, for their scheme (below)
        "experts",
    ),
    # check mode: the scheme whose path the routed experts take (EXPERTS_KERNEL)
    "srt/layers/quantization/quark/quark.py": ("scheme",),
    # what the router's top-k hands the experts: check mode holds a launch's to it
    "srt/layers/moe/topk.py": ("topk_weights", "topk_ids"),
    "srt/managers/mm_utils.py": (
        "general_mm_embed_routine",
        "general_mm_embed_routine(language_model)",
        "general_mm_embed_routine(multimodal_model)",
        "input_embeds",
    ),
    "srt/model_executor/forward_batch_info.py": (
        "input_embeds",
        "can_run_tbo",
        "out_cache_loc",
        "seq_lens",
        "req_pool_indices",
        "input_ids",
        "positions",
    ),
    "srt/layers/layer_boundary/stage.py": (
        "prepare",
        # the attention's prepare takes it through **call
        "_prepare_attention(capture_gathered)",
        "finish",
        "exit",
    ),
    "srt/layers/layer_boundary/residual/batch.py": (
        "start",
        "stream_of",
        # what the final norm does beside the norm (the last launch's hand-off)
        "clear",
        "final_norm",
        "final_norm(capture)",
        "final_norm(finalize_norm)",
        "final_norm(skip_empty)",
    ),
    "srt/layers/layer_boundary/residual/stream.py": (
        "ResidualStream",
        "residual",
        "write",
        "record",
        "export",
    ),
    "srt/layers/layer_boundary/residual/add_norm.py": ("PLAIN_ADD",),
    "srt/layers/aux_hidden_states.py": (
        "AuxHiddenStateList",
        "capture",
        "capture(owned)",
    ),
    # the rank's shard of the vocabulary, which the step's entry launch is built for
    "srt/layers/vocab_parallel_embedding.py": (
        "shard_indices",
        "org_vocab_start_index",
        "org_vocab_end_index",
        "num_org_vocab_padding",
        "added_vocab_start_index",
        "added_vocab_end_index",
    ),
    "srt/distributed/parallel_state.py": (
        "get_tp_group",
        "rank_in_group",
        "cpu_group",
        # check mode's log of how the layer boundaries' sums run
        "get_attn_tp_group",
        "unique_name",
        "_resolve_outplace_all_reduce_method",
        "ca_comm",
        # check mode: whether SGLang is running a step before it records it in a
        # graph (_warming_up). The group reads the two of its custom all-reduce by
        # these names, whichever class it is (AITER's on ROCm)
        '"disabled"',
        '"_IS_CAPTURING"',
    ),
    # ... and SGLang's own custom all-reduce
    "srt/distributed/device_communicators/custom_all_reduce.py": (
        "disabled",
        "_IS_CAPTURING",
    ),
    "srt/layers/moe/utils.py": ("post_experts_reduction_group",),
    # the caches a launch writes (FrontLaunch) and check mode's log of a step's
    # state (_step_state)
    "srt/model_executor/forward_context.py": (
        "get_forward_context",
        "attn_backend",
    ),
    "srt/layers/attention/minimax_sparse/hybrid_backend.py": ("sparse",),
    "srt/layers/attention/minimax_sparse/base.py": (
        "kv_pool",
        "req_to_token",
        "_linear_verify_meta",
    ),
    # the hook the select hand-off gives SGLang's attention its blocks through, and
    # what the attention does with what the hook returns
    "srt/layers/attention/minimax_sparse/bf16_backend.py": (
        "_prepare_decode_topk_reuse",
    ),
    "srt/layers/attention/minimax_sparse_ops/minimax_sparse.py": (
        "minimax_sparse_decode(cached_topk_idx)",
        "minimax_sparse_decode(topk_out)",
    ),
    # SGLang's sparse attention over the blocks it is handed, as its dispatch calls
    # it for a verify step: what the whole-layer launch's is held to at load
    "kernels/ops/attention/minimax_sparse/decode/topk_sparse.py": (
        "flash_decode_with_gqa_share_sparse",
        "flash_decode_with_gqa_share_sparse(q)",
        "flash_decode_with_gqa_share_sparse(sink)",
        "flash_decode_with_gqa_share_sparse(k_cache)",
        "flash_decode_with_gqa_share_sparse(v_cache)",
        "flash_decode_with_gqa_share_sparse(req_to_token)",
        "flash_decode_with_gqa_share_sparse(seq_lens)",
        "flash_decode_with_gqa_share_sparse(slot_ids)",
        "flash_decode_with_gqa_share_sparse(block_size)",
        "flash_decode_with_gqa_share_sparse(topk_idx)",
        "flash_decode_with_gqa_share_sparse(page_size)",
    ),
    "srt/mem_cache/memory_pool.py": (
        "main_pool",
        "kv_cache_layout",
        "layer_router",
        "get_index_k_buffer",
        "page_size",
    ),
    "srt/mem_cache/kv/router.py": ("read", "kv"),
}

NAME = "monokernel minimax_m31 on gfx942"
# a layer's segments, in the order it runs them; the step's are the entry and the tail
SEGMENTS = ("front", "select", "core", "ffn")
STEP_SEGMENTS = ("entry", "tail")


class Launchable(NamedTuple):
    """How a segment runs as a launch. ``make(built, ctx)`` builds, at load, what
    runs it through the segment's hand-off. ``bounds``: what the launch declares
    against check mode's reference, SGLang's own modules on the same input with its
    routed experts on triton_kernels, as the spec's Numerics bounds
    (``<segment>.<output>.<metric>``, an output's spaces as underscores); an output
    without one is that reference's bit for bit. What the spec declares against
    SGLang's standard path beside these is ``STANDARD_PATH_BOUNDS``."""

    make: Callable
    bounds: dict


# What serving runs as launches: the one place to change it. ``whole`` with ``ends``
# is the whole-layer launch (``WholeLaunch``) alone: it runs every segment of every
# layer and the step's entry and last layer. The four segments' launches
# (``CANDIDATES``, below the classes; the FFN's with its ``dense`` option) are built
# beside it only in check mode, which holds it to them; ``whole`` without ``ends`` is
# built over them. Segments named instead (front, select, core, ffn; ``dense`` beside
# ``ffn``) run as launches of their own, and SGLang's own modules run the rest
LAUNCHES = ("whole", "ends")
# A layer's core and ffn and the next layer's front and select as one hand-off, over
# the four segments' own
WHOLE = "whole"
# ... with the step's two ends in the hand-off too: the embeddings with the first
# layer's front and select, and the last layer's core and ffn with the final norm
ENDS = "ends"
# the hand-offs check mode runs a step through, where no launch is in use
HANDOFF_RUNS = (
    ("ffn",),
    ("front",),
    ("select",),
    ("core",),
    ("front", "select", "core", "ffn"),
    ("front", "select", "core", "ffn", WHOLE),
    ("front", "select", "core", "ffn", ENDS),
)
# check mode logs a width's first steps and its every CHECK_EVERY-th in full; of the
# others only what differs
CHECK_FIRST, CHECK_EVERY = 4, 100
# what check mode leaves in the step's rows of the caches a front launch writes, before
# the pass the step returns (``Built._blank``): no front writes a row of it
CHECK_BLANK = -1.0
# and of a layer's rows a launch routes to other experts than SGLang's, this many by
# name
CHECK_ROWS = 4


def whole_request_widths(widths) -> tuple:
    """The widths a launch may take, of the ones the server routes here (``widths``:
    with CUDA graphs the ones with a graph, else every one of the spec's). A step of
    fewer requests than a graph holds is padded into it where it has no graph of its
    own, and a launch takes no padded row: a width is kept where every smaller one is
    there too."""
    kept = []
    for requests, width in enumerate(sorted(widths), start=1):
        if width != requests * VERIFY_ROWS:
            break
        kept.append(width)
    return tuple(kept)


def walk_reasons(lm) -> list[str]:
    """Where SGLang's model is not in the state this walk reproduces its forward
    for: gfx942's part of ``model_disable_reasons`` that is not about a weight."""
    m = lm.model
    reasons = []
    if not (lm.pp_group.is_first_rank and lm.pp_group.is_last_rank):
        reasons.append("the forward runs the whole layer stack on one pipeline rank")
    layers = list(m.layers)
    if any(getattr(layer, "_norm_quant", None) is not None for layer in layers):
        reasons.append("the layers' norms quantize for the GEMMs (gfx950's path)")
    if any(layer._can_fuse_mega_moe_epilogue() for layer in layers):
        reasons.append("the layers fuse the next layer's norm into the MoE (MegaMoE)")
    return reasons


def flydsl_reasons() -> list[str]:
    """Where this process builds a segment's own launch (check mode's four, which it
    holds the whole-layer launch to): their compiled functions come at load from
    ``flyc.compile``'s ``compile_only``, which FlyDSL has from 0.5.1 on. The
    whole-layer launches take none of it: their runner loads each with a launch
    that returns at once."""
    if not any(segment in launchables() for segment in SEGMENTS):
        return []
    import flydsl.compiler as flyc

    if _names(flyc.compile, "compile_only"):
        return []
    return [
        "the four segments' own launches (SGLANG_AMD_MONO_CHECK=1 builds them) take "
        "their compiled functions at load from flyc.compile(compile_only=True), "
        "which this FlyDSL does not have (0.5.1 on)"
    ]


def model_reasons(lm, hf_config, copies: dict) -> list[str]:
    """gfx942's ``model_disable_reasons``: the weights' layout, then the walk's and
    what the launches built here need of FlyDSL."""
    reasons = weights.model_reasons(lm, hf_config, copies)
    return reasons or walk_reasons(lm) + flydsl_reasons()


def _step_state(forward_batch) -> list[str]:
    """Check mode: what a step's launches read beside the weights, as SGLang holds
    it: the batch's row tensors, the attention backend's caches of layer 0 and its
    position-to-slot table. For the log; nothing here is on the serving path."""
    from sglang.srt.model_executor.forward_context import get_forward_context

    out: list = []
    for name in (
        "input_ids",
        "positions",
        "out_cache_loc",
        "seq_lens",
        "req_pool_indices",
        "input_embeds",
    ):
        weights.describe_into(out, f"batch.{name}", getattr(forward_batch, name, None))
    backend = get_forward_context().attn_backend
    sparse = getattr(backend, "sparse", None)
    pool = getattr(sparse, "kv_pool", None)
    out.append(
        f"attention backend {type(backend).__name__}, sparse "
        f"{type(sparse).__name__}, pool {type(pool).__name__}"
    )
    for name in (
        "block_size_k",
        "topk_blocks",
        "init_blocks",
        "local_blocks",
        "page_size",
        "score_type",
        "max_kv_len",
        "_max_seqlen_k",
        "speculative_num_draft_tokens",
        "_linear_verify",
        "use_dense_sparse_decode",
        "_use_msa_decode",
        "fp8_attn_gemm",
    ):
        out.append(f"sparse.{name} = {getattr(sparse, name, '?')!r}")
    weights.describe_into(
        out, "sparse.req_to_token", getattr(sparse, "req_to_token", None)
    )
    weights.describe_into(
        out, "sparse._linear_verify_meta", getattr(sparse, "_linear_verify_meta", None)
    )
    if pool is not None:
        main = getattr(pool, "main_pool", None)
        out.append(
            f"pool.page_size = {getattr(pool, 'page_size', '?')!r}, main pool "
            f"{type(main).__name__}, layout {getattr(main, 'kv_cache_layout', '?')!r}"
        )
        weights.describe_into(
            out, "pool layer 0 (K, V)", pool.layer_router.read(0).kv()
        )
        weights.describe_into(out, "pool layer 0 index K", pool.get_index_k_buffer(0))
    return out


@contextmanager
def _o_proj_input(o_proj):
    """``o_proj`` returns its input while the attention runs: the FFN segment applies
    it. (A block inside another's leaves the outer one's in place.)"""
    own = vars(o_proj).get("forward", _o_proj_input)  # _o_proj_input: none of its own
    o_proj.forward = lambda x: (x, None)
    try:
        yield
    finally:
        if own is _o_proj_input:
            del o_proj.forward
        else:
            o_proj.forward = own


class StandInFront:
    """SGLang's own modules behind the front launch's hand-off: the layer's attention
    boundary and the attention's prepare (projection, head norms, RoPE, cache write)
    on a residual stream of their own."""

    is_launch = False

    def covers(self, layer: weights.Layer, rows: int) -> bool:
        return True

    def __call__(self, layer: weights.Layer, value, residual, positions, forward_batch):
        """``value``: the previous half-layer's output, its inter-card sum complete
        (the embeddings before layer 0) [rows, 6144]; ``residual``: what it is added
        to, None before layer 0. Returns the residual after the add, q [rows, 2048]
        and index q [rows, 128]; the step's K, V and index keys are in the caches."""
        from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
        from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream

        module = layer.module
        stream = ResidualStream(residual)
        hidden = value if residual is None else stream.record(value, PLAIN_ADD)
        saved = forward_batch.residual_stream
        forward_batch.residual_stream = stream
        try:
            x = module.attn_boundary.prepare(
                hidden, forward_batch, capture_gathered=None
            )
            _, _, inner = module.self_attn.forward_prepare(
                positions=positions, hidden_states=x, forward_batch=forward_batch
            )
            return stream.residual, inner[0], inner[3]
        finally:
            forward_batch.residual_stream = saved


class StandInFfn:
    """SGLang's own modules behind the FFN launch's hand-off: o_proj, the layer's two
    boundaries and its MLP on a residual stream of their own, from what an FFN launch
    takes to what it returns. Check mode's reference of a launched FFN segment."""

    is_launch = False

    def covers(self, layer: weights.Layer, rows: int) -> bool:
        return True

    def __call__(self, layer: weights.Layer, attn, residual, forward_batch):
        """``attn``: this rank's attention rows [rows, 2048]; ``residual``: the
        residual entering the layer's FFN half [rows, 6144] (it may be updated in
        place). Returns the FFN's output, its inter-card sum complete, and the
        residual after the attention."""
        from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream

        module = layer.module
        stream = ResidualStream(residual)
        saved = forward_batch.residual_stream
        forward_batch.residual_stream = stream
        try:
            projected, _ = module.self_attn.o_proj(attn)
            x = module.attn_boundary.finish(projected, forward_batch)
            x = module.ffn_boundary.prepare(x, forward_batch)
            with module.ffn_boundary.exit(forward_batch) as ffn_exit:
                x = module.mlp(x, forward_batch=forward_batch)
            return stream.export(ffn_exit.finish(x))
        finally:
            forward_batch.residual_stream = saved


def _sparse_backend():
    """The step's sparse attention backend."""
    from sglang.srt.model_executor.forward_context import get_forward_context

    return get_forward_context().attn_backend.sparse


@contextmanager
def _blocks(given=None, taken=None):
    """While the block runs, SGLang's sparse attention takes a layer's block
    selection from ``given`` (int32 [1, rows, 16]) in place of scoring the index
    keys, or publishes the one it makes to ``taken``: its backend's own hook, by
    which a layer shares another layer's selection (``cached_topk_idx`` and
    ``topk_out`` of ``minimax_sparse_decode``)."""
    sparse = _sparse_backend()
    sparse._prepare_decode_topk_reuse = lambda *args, **kwargs: (given, taken)
    try:
        yield
    finally:
        del sparse._prepare_decode_topk_reuse


class StandInSelect:
    """SGLang's own block selection behind the select launch's hand-off: its sparse
    attention run once on the layer's state, publishing the blocks it selects; the
    attention's rows are dropped (o_proj is not applied to them)."""

    is_launch = False

    def covers(self, layer: weights.Layer, rows: int) -> bool:
        return True

    def __call__(self, layer: weights.Layer, idx_q, state, forward_batch):
        """``idx_q``: the step's index q [rows, 128]; ``state``: the attention's
        prepared state it is part of. Returns every row's blocks, int32 [rows, 16]."""
        rows = idx_q.shape[0]
        blocks = torch.empty(
            (1, rows, SPARSE_TOPK), dtype=torch.int32, device=idx_q.device
        )
        attn = layer.module.self_attn
        with _o_proj_input(attn.o_proj), _blocks(taken=blocks):
            attn.forward_core(state)
        return blocks[0]


class StandInCore:
    """SGLang's own sparse attention behind the core launch's hand-off: on the blocks
    it is handed, without its o_proj."""

    is_launch = False

    def covers(self, layer: weights.Layer, rows: int) -> bool:
        return True

    def __call__(self, layer: weights.Layer, q, blocks, state, forward_batch):
        """``q``: the step's q [rows, 2048]; ``blocks``: every row's blocks, int32
        [rows, 16]; ``state``: the attention's prepared state they belong to. Returns
        this rank's attention rows [rows, 2048], o_proj's input."""
        attn = layer.module.self_attn
        given = blocks.view(1, *blocks.shape)
        with _o_proj_input(attn.o_proj), _blocks(given=given):
            return attn.forward_core(state)


def _prepared(layer: weights.Layer, q, idx_q, forward_batch) -> tuple:
    """The attention's prepared state as a front hand-off leaves it: q [rows, 2048]
    and index q [rows, 128] (None where a launch hands on none: the layer's blocks
    are selected), with the layer's caches marked as written, so that SGLang's
    attention reads them and stores nothing."""
    attn = layer.module.self_attn
    attn._mark_sparse_kv_cached_by_fusion(forward_batch, attn.attn.layer_id)
    unused = q[:, : attn.head_dim]
    return (
        None,
        forward_batch,
        (
            q,
            unused,
            unused,
            unused if idx_q is None else idx_q,
            unused,
            None,
            forward_batch,
        ),
    )


class StandInWhole:
    """SGLang's own modules behind the whole-layer launch's hand-off: the four
    segments' stand-ins one after another, from a layer's core to the next layer's
    select."""

    is_launch = False

    def __init__(self, standins: dict):
        self.standins = standins

    def covers(self, layer: weights.Layer, rows: int) -> bool:
        return True

    def __call__(
        self, layer, after, q, blocks, state, residual, positions, forward_batch
    ):
        """``q`` [rows, 2048], ``blocks`` int32 [rows, 16] and ``state``: ``layer``'s
        attention as its front and select left it; ``residual``: the stream's, after
        the layer's front [rows, 6144]; ``after``: the next layer. Returns that
        layer's q, its blocks, the residual after its front's add and its index q (a
        launch hands on none), with the step's K, V and index keys of the next layer
        in the caches."""
        run = self.standins
        attn = run["core"](layer, q, blocks, state, forward_batch)
        out, residual = run["ffn"](layer, attn, residual, forward_batch)
        residual, q, idx_q = run["front"](
            after, out, residual, positions, forward_batch
        )
        state = _prepared(after, q, idx_q, forward_batch)
        blocks = run["select"](after, idx_q, state, forward_batch)
        return q, blocks, residual, idx_q


class StandInEnds(StandInWhole):
    """``StandInWhole`` with the step's two ends in the hand-off: SGLang's own
    embedding with the first layer's front and select behind the entry launch's, and
    the last layer's core and FFN with SGLang's final norm behind the last
    launch's."""

    ends = True

    def __init__(self, standins: dict, model):
        super().__init__(standins)
        self.model = model

    def first(self, layer: weights.Layer, input_ids, positions, forward_batch):
        """The step's tokens to the first layer's q, its blocks, the embeddings
        (the layer's residual) and its index q (a launch hands on none)."""
        run = self.standins
        embeds = self.model.embed_tokens(input_ids)
        residual, q, idx_q = run["front"](layer, embeds, None, positions, forward_batch)
        state = _prepared(layer, q, idx_q, forward_batch)
        blocks = run["select"](layer, idx_q, state, forward_batch)
        return q, blocks, residual, idx_q

    def last(self, layer: weights.Layer, q, blocks, state, residual, forward_batch):
        """The last layer's q, blocks and state and the stream's residual to the
        model's normed hidden states and the updated residual: the layer's core and
        FFN, then SGLang's final norm on a residual stream of its own."""
        from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
        from sglang.srt.layers.layer_boundary.residual.batch import final_norm
        from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream

        run, m = self.standins, self.model
        attn = run["core"](layer, q, blocks, state, forward_batch)
        out, residual = run["ffn"](layer, attn, residual, forward_batch)
        stream = ResidualStream(residual)
        saved = forward_batch.residual_stream
        forward_batch.residual_stream = stream
        kept = []
        try:
            hidden = final_norm(
                stream.record(out, PLAIN_ADD),
                forward_batch,
                m.norm,
                finalize_norm=m.finalize_norm,
                capture=kept.append,
                skip_empty=True,
            )
        finally:
            forward_batch.residual_stream = saved
        return hidden, kept[0]


def _layer_caches(layer: weights.Layer) -> tuple:
    """The layer's K, V and index K caches (the pool of the step's attention backend,
    and whether it is in the token-major layout)."""
    from sglang.srt.model_executor.forward_context import get_forward_context

    pool = get_forward_context().attn_backend.sparse.kv_pool
    layer_id = layer.module.self_attn.attn.layer_id
    k, v = pool.layer_router.read(layer_id).kv()
    index_k = pool.get_index_k_buffer(layer_id)
    return (k, v, index_k), getattr(pool.main_pool, "kv_cache_layout", None)


def _guard_block(device, deadline_s: float) -> torch.Tensor:
    """A launch family's guard block (``common.guard``): word 0 the step, raised
    before every launch, then every wait's deadline."""
    from sgl_amd_mono.common import guard

    block = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=device)
    ticks = guard.deadline_ticks(deadline_s)
    low = ticks & 0xFFFFFFFF
    block[guard.GUARD_DEADLINE] = low - (1 << 32) if low >= 1 << 31 else low
    block[guard.GUARD_DEADLINE + 1] = ticks >> 32
    return block


# the seconds this process spent compiling launches (``_compile``), for the build's log
_COMPILED = [0.0]


def _compile(launch, name: str):
    """A launch compiled for this process without running it, refused where it would
    not stay resident: (what a step calls with the launch's arguments in its order,
    FlyDSL's compiled function of it; its budget)."""
    from .layer import assert_resident

    ensure_writable_flydsl_cache()
    start = time.perf_counter()
    try:
        return _compiled(launch), assert_resident(launch, name)
    finally:
        _COMPILED[0] += time.perf_counter() - start


def _compiled(launch):
    """What a step calls of a launch: FlyDSL's compiled function, which costs a
    dispatch a call. The launch object is not for a step: FlyDSL traces the kernel
    again on every call of it. ``flyc.compile`` hands the function out at load
    without running the launch (``compile_only``, which FlyDSL has from 0.5.1 on:
    ``flydsl_reasons`` refuses the launches built here on an older one)."""
    import inspect

    import flydsl.compiler as flyc

    # the launch's arguments in its order: zeros, but the stream where it takes it
    # (a salt, where it takes one, comes after the stream)
    names = list(inspect.signature(launch.func).parameters)
    args = [torch.cuda.current_stream() if n == "stream" else 0 for n in names]
    return flyc.compile(launch, *args, compile_only=True)


def _names(call, parameter: str) -> bool:
    """Whether a callable names a parameter (not where its signature cannot be
    read)."""
    import inspect

    try:
        return parameter in inspect.signature(call).parameters
    except (TypeError, ValueError):
        return False


def _dense(t, dtype, *shape) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == dtype
        and t.is_contiguous()
        and tuple(t.shape) == shape
    )


def _uncached(nbytes: int, rank: int, device) -> tuple:
    """A launch's scratch in device memory that no cache holds (``common.peer``, as
    the layer launches' is): a workgroup reads the line another published where it
    lies, whichever compute unit held it last. Returns (what owns the memory, its
    bytes: uint8 [nbytes], zeroed)."""
    from sgl_amd_mono.common.peer import PeerBuffer

    buffer = PeerBuffer(nbytes, None, rank, 1, device)
    return buffer, buffer.bytes


def _nbytes(**tensors) -> dict:
    """The bytes each tensor holds, by a launch's names of its buffers: what a
    stage's ``check_launch`` holds to the bytes the launch reads or writes."""
    return {name: t.numel() * t.element_size() for name, t in tensors.items()}


def _rope_table(view: weights.Model, copies: dict) -> torch.Tensor:
    """The RoPE table as SGLang's own front reads it: its bf16 conversion of the f32
    table (SGLang keeps one a layer; every launch reads this one). A weight copy."""
    table = view.layers[0].attention.cos_sin
    for layer in view.layers:
        a = layer.attention
        if a.cos_sin.data_ptr() != table.data_ptr() or a.cos_sin.shape != table.shape:
            raise ValueError(
                f"layer {layer.index}: the launches read one RoPE table, and the "
                "layers hold different ones"
            )
    rope = table.to(torch.bfloat16).contiguous()
    copies["rope_bf16", 0] = rope
    return rope


def _rope_held(layer: weights.Layer, rope: torch.Tensor) -> None:
    """Where a launch binds a layer, at the layer's first step: SGLang's RoPE table
    of the layer holds no position past the launches' copy. For such a position a
    launch reads zeros where SGLang's own front reads the table's row. The build has
    SGLang make the rows it adds after the build before it copies the table
    (``weights.settle_rope``); a table longer than the copy all the same stops the
    step."""
    positions = weights.rope_positions(layer)
    if positions is not None and positions > rope.shape[0]:
        raise RuntimeError(
            f"{NAME}: layer {layer.index}: SGLang's RoPE table holds {positions} "
            f"positions and the launches' copy of it {rope.shape[0]}: SGLang "
            "lengthened the table after the build"
        )


def _expert_tables(device, copies: dict) -> tuple:
    """The two tables the experts' SwiGLU reads, f32 over every bf16 by its bit
    pattern: torch.sigmoid (the routed experts') and the shared expert's SwiGLU
    gate factor as SGLang computes it. Weight copies."""
    from .stages import mlp

    every = torch.arange(1 << 16, dtype=torch.int32, device=device)
    sigmoid = torch.sigmoid(every.to(torch.int16).view(torch.bfloat16))
    sigmoid = sigmoid.float().contiguous()
    copies["sigmoid_table", 0] = sigmoid
    swiglu = mlp.swiglu_table(device)
    copies["swiglu_table", 0] = swiglu
    return sigmoid, swiglu


class FrontLaunch:
    """The front segment as a launch of its own (``stages/front.py``, ``build_front``):
    the input norm (with the residual add from layer 1 on), the fused projection, the
    head norms with RoPE and the write of the step's K, V and index keys to SGLang's
    caches; one launch a layer, on this GPU alone, SGLang's bits on the same input.

    Built at load for every width: its two kernels (layer 0 norms the embeddings,
    without an add), its outputs and its scratch. A launch's arguments are those
    buffers, the layer's weights where SGLang loaded them and the step's tensors;
    the layer's caches are bound at its first step (SGLang makes them after the
    build) and stay. Every launch is handed its tensors by ``front.front_args``,
    which holds each to the bytes the launch reads or writes of it and tells the
    launch the RoPE table's positions and the caches' slots: a position or a slot
    of the step's outside them reads zeros or writes nothing."""

    is_launch = True

    # how a launch's waits tell its flags from an earlier launch's
    EPOCH = "the forward steps its epoch once a pass over the layers, a salt a layer"

    def __init__(
        self, view: weights.Model, widths, deadline_s, copies, compile=None, rank=0
    ):
        from types import SimpleNamespace

        from sgl_amd_mono.common import guard

        from .stages import front, linear

        compile = compile or _compile
        self.widths = tuple(widths)
        if len(view.layers) > linear.SALTS:
            raise ValueError(
                f"a step's front launches take a salt each, of {linear.SALTS}: the "
                f"model has {len(view.layers)} layers"
            )
        # the test hook that stalls one of this rank's waits (None: none)
        site, after = guard.fault_injection(rank) or (0, 0)
        device = view.embedding.device
        self.guard = _guard_block(device, deadline_s)
        self._last = LAYERS  # the layer of the latest launch
        self.rope = _rope_table(view, copies)
        self._weights = {}
        for layer in view.layers:
            a = layer.attention
            # by the launch's names of them (``front.FRONT_ARGS``)
            self._weights[layer.index] = dict(
                norm_w=a.norm,
                w=a.qkv.weight,
                ws=a.qkv.scale,
                q_w=a.q_norm,
                k_w=a.k_norm,
                iq_w=a.index_q_norm,
                ik_w=a.index_k_norm,
            )
        self._args = front.front_args
        self._keys, self._kernels, self._buffers, self.budget = {}, {}, {}, {}
        bf16 = dict(dtype=torch.bfloat16, device=device)
        for rows in self.widths:
            for add in (False, True):
                key = self._keys[rows, add] = front.FrontBuild(
                    rows=rows, add=add, fault_site=site, fault_after=after
                )
                name = front.front_name(key)
                self._kernels[rows, add], self.budget[name] = compile(
                    front.build_front(key), name
                )
            # the workgroups hand rows on through the scratch: uncached
            owner, scratch = _uncached(front.front_scratch_bytes(key), rank, device)
            self._buffers[rows] = SimpleNamespace(
                # two: SGLang's seam may update the stream's residual in place, so
                # a layer's input residual can be the one the layer before wrote
                residual=[torch.zeros(rows, weights.HIDDEN, **bf16) for _ in range(2)],
                q=torch.zeros(rows, weights.Q_ROWS, **bf16),
                index_q=torch.zeros(rows, weights.KV_ROWS, **bf16),
                scratch=scratch,
                # the scratch is a view of this buffer's memory: kept with it
                uncached=owner,
            )
        self._caches: dict = {}

    def describe(self) -> str:
        """What was built, for the log."""
        lds = max(b["lds_bytes"] for b in self.budget.values())
        registers = max(b["registers"] for b in self.budget.values())
        return (
            f"{len(self._kernels)} kernels (widths {list(self.widths)}, with and "
            f"without the residual add), at most {lds} B of LDS and {registers} "
            "registers"
        )

    def salted(self) -> list:
        """(a scratch's address, a salt) of every launch of a step: a width's two
        kernels share its scratch, a layer's launch takes the layer's index."""
        return [
            (b.scratch.data_ptr(), index)
            for b in self._buffers.values()
            for index in self._weights
        ]

    def covers(self, layer: weights.Layer, rows: int) -> bool:
        return rows in self.widths

    def _layer_caches(self, layer: weights.Layer) -> tuple:
        """The layer's K, V and index K caches as SGLang's own front writes them
        (``_aiter_sparse_qknorm_cache``): bf16 [slots, 1, 128] in the token-major
        layout. Read from the step's attention backend once a layer."""
        bound = self._caches.get(layer.index)
        if bound is not None:
            return bound
        (k, v, index_k), layout = _layer_caches(layer)
        slots = k.shape[0]
        if layout != "nhd" or not all(
            _dense(t, torch.bfloat16, slots, 1, weights.KV_ROWS)
            for t in (k, v, index_k)
        ):
            raise RuntimeError(
                f"{NAME}: the front launch writes K, V and the index keys as "
                f"contiguous bf16 [slots, 1, {weights.KV_ROWS}] in the nhd layout; "
                f"layer {layer.index}'s caches are {layout!r} "
                + ", ".join(f"{t.dtype} {tuple(t.shape)}" for t in (k, v, index_k))
            )
        _rope_held(layer, self.rope)
        bound = self._caches[layer.index] = (k, v, index_k)
        return bound

    def written(self, layer: weights.Layer, forward_batch) -> list:
        """Check mode: copies of the cache rows the step's front wrote (K, V and the
        index keys of the step's slots)."""
        locs = forward_batch.out_cache_loc
        return [t[locs].clone() for t in self._layer_caches(layer)]

    def blank(self, layer: weights.Layer, forward_batch) -> None:
        """Check mode: the rows ``written`` reads, the step's slots of the layer's
        three caches, set to ``CHECK_BLANK``."""
        locs = forward_batch.out_cache_loc
        for cache in self._layer_caches(layer):
            cache[locs] = CHECK_BLANK

    def __call__(self, layer: weights.Layer, value, residual, positions, forward_batch):
        """As ``StandInFront``: the previous output with its sum complete and the
        residual it is added to (None before layer 0) to the residual after the add
        (the embeddings themselves before layer 0), q and index q, with the step's K,
        V and index keys in the caches. The outputs are this width's buffers: the
        next layer's launch writes them again."""
        rows = value.shape[0]
        add = residual is not None
        locs = forward_batch.out_cache_loc
        hidden = (rows, weights.HIDDEN)
        if not (
            _dense(value, torch.bfloat16, *hidden)
            and (not add or _dense(residual, torch.bfloat16, *hidden))
            and _dense(positions, torch.int64, rows)
            and _dense(locs, torch.int64, rows)
            and value.data_ptr() % 16 == 0
            and (not add or residual.data_ptr() % 16 == 0)
        ):
            raise RuntimeError(
                f"{NAME}: the front launch of {rows} rows takes contiguous bf16 "
                f"[{rows}, {weights.HIDDEN}] rows at 16-byte addresses and int64 "
                f"[{rows}] positions and slots; layer {layer.index} got "
                + ", ".join(
                    "none" if t is None else f"{t.dtype} {tuple(t.shape)}"
                    for t in (value, residual, positions, locs)
                )
            )
        k, v, index_k = self._layer_caches(layer)
        b = self._buffers[rows]
        out = b.residual[layer.index % 2] if add else value
        spare = b.residual[0]  # layer 0's kernel reads no residual and writes none
        try:
            # the launch's arguments before the stream, each tensor held to the bytes
            # the launch reads or writes of it
            args = self._args(
                self._keys[rows, add],
                dict(
                    self._weights[layer.index],
                    x=value,
                    res=residual if add else spare,
                    res_out=out if add else spare,
                    rope=self.rope,
                    positions=positions,
                    locs=locs,
                    q_out=b.q,
                    iq_out=b.index_q,
                    k_pool=k,
                    v_pool=v,
                    ik_pool=index_k,
                    scratch=b.scratch,
                    epoch=self.guard,
                ),
            )
        except ValueError as short:
            raise RuntimeError(f"{NAME}: layer {layer.index}: {short}") from None
        if layer.index <= self._last:
            # the first launch of a pass over the layers: a new epoch
            self.guard[:1].add_(1)
        self._last = layer.index
        self._kernels[rows, add](
            *args,
            torch.cuda.current_stream(),
            # the copy of the scratch's flags this launch takes
            layer.index,
        )
        return out, b.q, b.index_q

    def errors(self) -> dict:
        """The guard's sticky error words: all zero unless a wait failed."""
        from sgl_amd_mono.common import guard

        words = self.guard.cpu()
        return {
            "deadline": int(words[guard.ERR_DEADLINE]),
            "peer": int(words[guard.ERR_PEER]),
            "fault": int(words[guard.ERR_FAULT]),
        }


class SelectLaunch:
    """The select segment as the indexer launch (``stages/index.py``,
    ``build_index``): a verify step's index q to every row's 16 blocks, over the
    layer's index-key cache; one launch a layer, on this GPU alone. The blocks are
    SGLang's own: its scores bit for bit, and its order of them.

    Built at load for every width: its kernel, its scratch (every row's scores of its
    request's blocks) and its output. A launch's arguments are those, the step's
    index q and requests, and SGLang's position-to-slot table; a layer's index-key
    cache is bound at its first step (SGLang makes it after the build) and stays.
    The launch addresses its buffers by the sizes it is told: every launch's are
    held to them first (``index.check_launch``), and a cache or a table the launch
    does not address is refused there (``index.size_reasons``)."""

    is_launch = True

    EPOCH = "the forward steps its epoch once a pass over the layers, a salt a layer"

    def __init__(self, view: weights.Model, widths, deadline_s, copies, compile=None):
        from types import SimpleNamespace

        from .stages import index

        compile = compile or _compile
        self.widths = tuple(widths)
        device = view.embedding.device
        self._layers = tuple(layer.index for layer in view.layers)
        if max(self._layers) >= index.LAYER_SLOTS:
            raise ValueError(
                f"a step's select launches tag by their layer, below "
                f"{index.LAYER_SLOTS}: the model has layer {max(self._layers)}"
            )
        # word 0 is the step: a step's launches tag by it and their layer
        self.guard = _guard_block(device, deadline_s)
        self._check = index.check_launch
        self._keys, self._kernels, self._buffers, self.budget = {}, {}, {}, {}
        for rows in self.widths:
            key = self._keys[rows] = index.IndexBuild(rows=rows)
            name = index.kernel_name(key)
            self._kernels[rows], self.budget[name] = compile(
                index.build_index(key), name
            )
            self._buffers[rows] = SimpleNamespace(
                blocks=torch.zeros(rows, SPARSE_TOPK, dtype=torch.int32, device=device),
                scratch=torch.zeros(
                    index.scratch_bytes(key), dtype=torch.uint8, device=device
                ),
            )
        self._caches: dict = {}  # layer -> (its index-key cache, the table)
        self._last = LAYERS  # the layer of the latest launch

    def describe(self) -> str:
        """What was built, for the log."""
        budget = self.budget.values()
        return (
            f"{len(self._kernels)} kernels (widths {list(self.widths)}), at most "
            f"{max((b['lds_bytes'] for b in budget), default=0)} B of LDS and "
            f"{max((b['registers'] for b in budget), default=0)} registers"
        )

    def salted(self) -> list:
        """(a scratch's address, a salt) of every launch of a step: a width's scratch,
        the layer's index."""
        return [
            (b.scratch.data_ptr(), index)
            for b in self._buffers.values()
            for index in self._layers
        ]

    def covers(self, layer: weights.Layer, rows: int) -> bool:
        return rows in self.widths

    def _bound(self, layer: weights.Layer) -> tuple:
        """The layer's index-key cache and SGLang's position-to-slot table, as the
        launch reads them: contiguous bf16 [slots, 1, 128] in the token-major layout
        and int32 [requests, positions] (their sizes are held a launch: ``__call__``)."""
        bound = self._caches.get(layer.index)
        if bound is not None:
            return bound
        (_, _, index_k), layout = _layer_caches(layer)
        table = _sparse_backend().req_to_token
        if (
            layout != "nhd"
            or not _dense(index_k, torch.bfloat16, index_k.shape[0], 1, weights.KV_ROWS)
            or not _dense(table, torch.int32, *table.shape[:2])
        ):
            raise RuntimeError(
                f"{NAME}: the select launch reads the index keys as contiguous bf16 "
                f"[slots, 1, {weights.KV_ROWS}] in the nhd layout and the "
                f"position-to-slot table as int32 [requests, positions]; layer "
                f"{layer.index}'s are {layout!r} {index_k.dtype} "
                f"{tuple(index_k.shape)} and {table.dtype} {tuple(table.shape)}"
            )
        bound = self._caches[layer.index] = (index_k, table)
        return bound

    def __call__(self, layer: weights.Layer, idx_q, state, forward_batch):
        """As ``StandInSelect``: the step's index q [rows, 128] to every row's
        blocks, int32 [rows, 16] in ascending order, -1 past a row's blocks. The
        output is this width's buffer: the next layer's launch writes it again."""
        rows = idx_q.shape[0]
        requests = rows // VERIFY_ROWS
        lengths, slots_of = forward_batch.seq_lens, forward_batch.req_pool_indices
        if not (
            _dense(idx_q, torch.bfloat16, rows, weights.KV_ROWS)
            and _dense(lengths, torch.int64, requests)
            and _dense(slots_of, torch.int64, requests)
        ):
            raise RuntimeError(
                f"{NAME}: the select launch of {rows} rows takes a contiguous bf16 "
                f"[{rows}, {weights.KV_ROWS}] index q and int64 [{requests}] prefix "
                f"lengths and request slots; layer {layer.index} got "
                + ", ".join(
                    f"{t.dtype} {tuple(t.shape)}" for t in (idx_q, lengths, slots_of)
                )
            )
        index_k, table = self._bound(layer)
        b = self._buffers[rows]
        # the sizes the launch is told: the table's, the cache's slots and a slot's
        # 4-byte words in it
        requests_of, positions = table.shape
        slots, stride = index_k.shape[0], weights.KV_ROWS // 2
        try:
            # every buffer holds the bytes a launch told these sizes reads or writes
            self._check(
                self._keys[rows],
                _nbytes(
                    idx_q=idx_q,
                    idx_k=index_k,
                    r2t=table,
                    seq_lens=lengths,
                    req_pool_indices=slots_of,
                    topk=b.blocks,
                    scratch=b.scratch,
                    step=self.guard,
                ),
                requests_of,
                positions,
                slots,
                stride,
                layer.index,
            )
        except ValueError as short:
            raise RuntimeError(f"{NAME}: layer {layer.index}: {short}") from None
        if layer.index <= self._last:
            # the first launch of a pass over the layers: a new step
            self.guard[:1].add_(1)
        self._last = layer.index
        self._kernels[rows](
            idx_q.data_ptr(),
            index_k.data_ptr(),
            table.data_ptr(),
            lengths.data_ptr(),
            slots_of.data_ptr(),
            b.blocks.data_ptr(),
            b.scratch.data_ptr(),
            self.guard.data_ptr(),
            requests_of,
            positions,
            stride,
            slots,
            layer.index,
            torch.cuda.current_stream(),
        )
        return b.blocks

    def errors(self) -> dict:
        """The guard's sticky error words: all zero unless a wait failed."""
        from sgl_amd_mono.common import guard

        words = self.guard.cpu()
        return {
            "deadline": int(words[guard.ERR_DEADLINE]),
            "peer": int(words[guard.ERR_PEER]),
            "fault": int(words[guard.ERR_FAULT]),
        }


class CoreLaunch:
    """The core segment as the sparse attention launch (``stages/sparse.py``,
    ``build_sparse``): a verify step's q and every row's blocks to this rank's
    attention rows, the rows o_proj reads, over the layer's K and V caches; one launch
    a layer, on this GPU alone. SGLang's bits: the launch runs the sums of SGLang's
    two kernels in their order, which follows the step's row count (the parts a
    row's blocks are split in) and the code the installed Triton makes of them:
    the whole-layer launch, whose stage this is, holds it to SGLang's own op at
    load (``WholeLaunch.selfcheck``), and check mode every layer's.

    Built at load for every width: its kernel, its scratch (every row's parts) and
    its output. A launch's arguments are those, the step's q, blocks and requests,
    and SGLang's position-to-slot table; a layer's K and V caches are bound at its
    first step (SGLang makes them after the build) and stay. The launch addresses
    its buffers by the sizes it is told: every launch's are held to them first
    (``sparse.check_launch``), and caches or a table the launch does not address
    are refused there (``sparse.size_reasons``)."""

    is_launch = True

    EPOCH = "the forward steps its epoch once a pass over the layers, a salt a layer"

    def __init__(self, view: weights.Model, widths, deadline_s, copies, compile=None):
        from types import SimpleNamespace

        from .stages import sparse

        compile = compile or _compile
        self.widths = tuple(widths)
        device = view.embedding.device
        self._layers = tuple(layer.index for layer in view.layers)
        if max(self._layers) >= sparse.LAYER_SLOTS:
            raise ValueError(
                f"a step's core launches tag by their layer, below "
                f"{sparse.LAYER_SLOTS}: the model has layer {max(self._layers)}"
            )
        # word 0 is the step: a step's launches tag by it and their layer
        self.guard = _guard_block(device, deadline_s)
        self._check = sparse.check_launch
        self._keys, self._kernels, self._buffers, self.budget = {}, {}, {}, {}
        for rows in self.widths:
            key = self._keys[rows] = sparse.SparseBuild(rows=rows)
            name = sparse.kernel_name(key)
            self._kernels[rows], self.budget[name] = compile(
                sparse.build_sparse(key), name
            )
            self._buffers[rows] = SimpleNamespace(
                out=torch.zeros(
                    rows, weights.Q_ROWS, dtype=torch.bfloat16, device=device
                ),
                scratch=torch.zeros(
                    sparse.scratch_bytes(key), dtype=torch.uint8, device=device
                ),
            )
        self._caches: dict = {}  # layer -> (its K cache, its V cache, the table)
        self._last = LAYERS  # the layer of the latest launch

    def describe(self) -> str:
        """What was built, for the log."""
        budget = self.budget.values()
        return (
            f"{len(self._kernels)} kernels (widths {list(self.widths)}), at most "
            f"{max((b['lds_bytes'] for b in budget), default=0)} B of LDS and "
            f"{max((b['registers'] for b in budget), default=0)} registers"
        )

    def salted(self) -> list:
        """(a scratch's address, a salt) of every launch of a step: a width's scratch,
        the layer's index."""
        return [
            (b.scratch.data_ptr(), index)
            for b in self._buffers.values()
            for index in self._layers
        ]

    def covers(self, layer: weights.Layer, rows: int) -> bool:
        return rows in self.widths

    def _bound(self, layer: weights.Layer) -> tuple:
        """The layer's K and V caches and SGLang's position-to-slot table, as the
        launch reads them: contiguous bf16 [slots, 1, 128] in the token-major layout
        and int32 [requests, positions] (their sizes are held a launch: ``_launch``)."""
        bound = self._caches.get(layer.index)
        if bound is not None:
            return bound
        (k, v, _), layout = _layer_caches(layer)
        table = _sparse_backend().req_to_token
        slots = k.shape[0]
        if (
            layout != "nhd"
            or not all(
                _dense(t, torch.bfloat16, slots, 1, weights.KV_ROWS) for t in (k, v)
            )
            or not _dense(table, torch.int32, *table.shape[:2])
        ):
            raise RuntimeError(
                f"{NAME}: the core launch reads K and V as contiguous bf16 [slots, 1, "
                f"{weights.KV_ROWS}] in the nhd layout and the position-to-slot table "
                f"as int32 [requests, positions]; layer {layer.index}'s are "
                f"{layout!r} "
                + ", ".join(f"{t.dtype} {tuple(t.shape)}" for t in (k, v, table))
            )
        bound = self._caches[layer.index] = (k, v, table)
        return bound

    def __call__(self, layer: weights.Layer, q, blocks, state, forward_batch):
        """As ``StandInCore``: the step's q [rows, 2048] and every row's blocks, int32
        [rows, 16], to this rank's attention rows [rows, 2048], o_proj's input. The
        output is this width's buffer: the next layer's launch writes it again."""
        rows = q.shape[0]
        requests = rows // VERIFY_ROWS
        lengths, slots_of = forward_batch.seq_lens, forward_batch.req_pool_indices
        if not (
            _dense(q, torch.bfloat16, rows, weights.Q_ROWS)
            and _dense(blocks, torch.int32, rows, SPARSE_TOPK)
            and _dense(lengths, torch.int64, requests)
            and _dense(slots_of, torch.int64, requests)
        ):
            raise RuntimeError(
                f"{NAME}: the core launch of {rows} rows takes a contiguous bf16 "
                f"[{rows}, {weights.Q_ROWS}] q, int32 [{rows}, {SPARSE_TOPK}] blocks "
                f"and int64 [{requests}] prefix lengths and request slots; layer "
                f"{layer.index} got "
                + ", ".join(
                    f"{t.dtype} {tuple(t.shape)}"
                    for t in (q, blocks, lengths, slots_of)
                )
            )
        k, v, table = self._bound(layer)
        return self._launch(
            rows, layer.index, q, blocks, k, v, table, lengths, slots_of
        )

    def _launch(self, rows, index, q, blocks, k, v, table, lengths, slots_of):
        """A launch of the width's kernel as the step's launch of layer ``index``,
        into the width's output."""
        b = self._buffers[rows]
        try:
            # every buffer holds the bytes a launch told these sizes reads or writes
            self._check(
                self._keys[rows],
                _nbytes(
                    q=q,
                    k_cache=k,
                    v_cache=v,
                    topk=blocks,
                    out=b.out,
                    r2t=table,
                    seq_lens=lengths,
                    req_pool_indices=slots_of,
                    scratch=b.scratch,
                    step=self.guard,
                ),
                table.shape[0],
                table.shape[1],
                k.shape[0],
                index,
            )
        except ValueError as short:
            raise RuntimeError(f"{NAME}: layer {index}: {short}") from None
        if index <= self._last:
            # the first launch of a pass over the layers: a new step
            self.guard[:1].add_(1)
        self._last = index
        self._kernels[rows](
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            blocks.data_ptr(),
            b.out.data_ptr(),
            table.data_ptr(),
            lengths.data_ptr(),
            slots_of.data_ptr(),
            b.scratch.data_ptr(),
            self.guard.data_ptr(),
            table.shape[0],
            table.shape[1],
            k.shape[0],
            index,
            torch.cuda.current_stream(),
        )
        return b.out

    def errors(self) -> dict:
        """The guard's sticky error words: all zero unless a wait failed."""
        from sgl_amd_mono.common import guard

        words = self.guard.cpu()
        return {
            "deadline": int(words[guard.ERR_DEADLINE]),
            "peer": int(words[guard.ERR_PEER]),
            "fault": int(words[guard.ERR_FAULT]),
        }


def _layer_runner(build: dict, widths, deadline_s: float, device):
    """This rank's layer launches (``runner.LayerRunner``) on a peer buffer that
    every rank maps: (the runner, the peer buffer). Every rank makes them at the
    same point of its build: the peer buffers are exchanged over the CPU group."""
    from sglang.srt.distributed import get_tp_group

    from sgl_amd_mono.common.peer import PeerBuffer

    from . import layout
    from .runner import LayerRunner

    group = get_tp_group()
    rank = group.rank_in_group
    peer = PeerBuffer(layout.peer_bytes(TP), group.cpu_group, rank, TP, device)
    runner = LayerRunner(
        TP,
        rank,
        peer.local,
        peer.addresses,
        device,
        tuple(widths),
        # the runner is given the buffer's address alone: it holds its bytes to what
        # a rank's launches write of it
        sym_bytes=peer.bytes.numel(),
        **build,
    )
    runner.set_deadline(deadline_s)
    return runner, peer


def _ffn_weights(layer: weights.Layer, sigmoid, swiglu) -> dict:
    """A layer's weights by the layer launch's names of them (``layer.WEIGHTS``,
    ``layer.SHARED_WEIGHTS``), where SGLang loaded them, with the two tables the
    experts' SwiGLU reads. A dense layer's MLP stands where the shared expert's
    weights do; its launch reads none of the MoE's, whose names hold the norm."""
    a, f = layer.attention, layer.ffn
    if not layer.is_moe:
        return dict(
            norm_w=f.norm,
            wo=a.o.weight,
            wos=a.o.scale,
            router_w=f.norm,
            router_b=f.norm,
            w13=f.norm,
            s13=f.norm,
            w2=f.norm,
            s2=f.norm,
            sig=f.norm,
            wsu=f.gate_up.weight,
            wsus=f.gate_up.scale,
            wsd=f.down.weight,
            wsds=f.down.scale,
            swt=swiglu,
        )
    return dict(
        norm_w=f.norm,
        wo=a.o.weight,
        wos=a.o.scale,
        router_w=f.router,
        router_b=f.router_bias,
        w13=f.experts.w13,
        s13=f.experts.s13,
        w2=f.experts.w2,
        s2=f.experts.s2,
        sig=sigmoid,
        wsu=f.shared_gate_up.weight,
        wsus=f.shared_gate_up.scale,
        wsd=f.shared_down.weight,
        wsds=f.shared_down.scale,
        swt=swiglu,
    )


class FfnLaunch:
    """The FFN segment of a MoE layer as the layer launch (``layer.py``, through
    ``runner.LayerRunner``): o_proj, its inter-card sum and the residual add, the
    post-attention norm, the router, the routed experts, the shared expert, their
    sum and the output's inter-card sum; one launch a layer, the four ranks' at
    once. The dense layers' FFN stays SGLang's unless the launch is built with
    ``dense``: their launch runs o_proj, the sum, the add and the norm alike and the
    layer's MLP in the shared expert's stages. The launch declares nothing: its
    outputs are SGLang's bits, a MoE layer's and a dense layer's.

    Built at load: the peer buffer, every width's kernel (refused where it would not
    stay resident on the card's compute units), the two tables the experts' SwiGLU
    reads (the routed experts' sigmoid, the shared expert's gate factor), and a
    layer's table of the addresses of its weights where SGLang loaded them; with
    ``dense`` the same of the dense layers' launch, on a peer buffer of its own."""

    is_launch = True
    EPOCH = "the launch moves its own epoch"
    # the launch's build (``layout.LayerBuild``) but the width and the TP size
    BUILD = dict(oproj="stage", shared="stage", router=True, routed=True)
    # a dense layer's: its MLP in the shared expert's stages, no router and no experts
    DENSE_BUILD = dict(oproj="stage", shared="stage", dense=True)

    def __init__(
        self, view: weights.Model, widths, deadline_s, copies, make=None, dense=False
    ):
        from types import SimpleNamespace

        make = make or _layer_runner
        self.widths = tuple(widths)
        device = view.embedding.device
        self.runner, self.peer = make(self.BUILD, self.widths, deadline_s, device)
        # the dense layers' launches, where this launch takes them
        self.dense = self.dense_peer = None
        if dense and not all(layer.is_moe for layer in view.layers):
            self.dense, self.dense_peer = make(
                self.DENSE_BUILD, self.widths, deadline_s, device
            )
        self._dense_last = False  # whether the latest launch was a dense layer's
        moe = sum(layer.is_moe for layer in view.layers)
        self._counts = (moe, len(view.layers) - moe)  # the MoE layers, the dense ones
        self.sigmoid, self.swiglu = _expert_tables(device, copies)
        self._tables = {}
        for layer in view.layers:
            runner = self.runner if layer.is_moe else self.dense
            if runner is None:
                continue
            named = SimpleNamespace(**_ffn_weights(layer, self.sigmoid, self.swiglu))
            # A routed-expert tensor is a transposed view of row-major bytes: the
            # launch reads them from their first byte in memory order, which is the
            # view's own first byte. The runner holds every weight to the bytes its
            # launches read of it: a tensor of fewer is refused here, at load
            self._tables[layer.index] = runner.weight_table(named)
        # the layer each runner's kernels are loaded on
        first = {
            self.runner: next((x for x in view.layers if x.is_moe), None),
            self.dense: next((x for x in view.layers if not x.is_moe), None),
        }
        if self.widths:
            units = torch.cuda.get_device_properties(device).multi_processor_count
            start = time.perf_counter()
            for runner, layer in first.items():
                if runner is not None and layer is not None:
                    runner.warm(self._tables[layer.index], units)
            _COMPILED[0] += time.perf_counter() - start

    def describe(self) -> str:
        """What was built, for the log."""
        budget = list(self.runner.budget.values())
        dense = ""
        if self.dense is not None:
            budget += list(self.dense.budget.values())
            dense = f" and {len(self.widths)} for {self._counts[1]} dense layers"
        return (
            f"{len(self.widths)} kernels (widths {list(self.widths)}) for "
            f"{self._counts[0]} MoE layers{dense}, at most "
            f"{max((b['lds_bytes'] for b in budget), default=0)} B of LDS and "
            f"{max((b['registers'] for b in budget), default=0)} registers"
        )

    def covers(self, layer: weights.Layer, rows: int) -> bool:
        return rows in self.widths and (layer.is_moe or self.dense is not None)

    def __call__(self, layer: weights.Layer, attn, residual, forward_batch):
        """As ``StandInFfn``: this rank's attention rows [rows, 2048] and the residual
        entering the layer's FFN half to the FFN's output, its inter-card sum
        complete, and the residual after the attention."""
        rows = attn.shape[0]
        locs = forward_batch.out_cache_loc
        taken = (
            (attn, torch.bfloat16, (rows, weights.Q_ROWS)),
            (residual, torch.bfloat16, (rows, weights.HIDDEN)),
            (locs, torch.int64, (rows,)),
        )
        if not all(
            isinstance(t, torch.Tensor) and t.dtype == dtype and tuple(t.shape) == shape
            for t, dtype, shape in taken
        ):
            raise RuntimeError(
                f"{NAME}: the ffn launch of {rows} rows takes bf16 "
                f"[{rows}, {weights.Q_ROWS}] attention rows, a bf16 "
                f"[{rows}, {weights.HIDDEN}] residual and int64 [{rows}] slots; layer "
                f"{layer.index} got "
                + ", ".join(
                    "none" if t is None else f"{t.dtype} {tuple(t.shape)}"
                    for t, _, _ in taken
                )
            )
        self._dense_last = not layer.is_moe
        runner = self.dense if self._dense_last else self.runner
        return runner(
            attn.contiguous(),
            residual.contiguous(),
            self._tables[layer.index],
            locs,
        )

    def picked(self, rows: int):
        """The experts the width's last launch routed its rows to, in rank order,
        int32 [rows, 4], and their weights, f32 [rows, 4], as its route stage left
        them in the launch's scratch (check mode holds them to SGLang's); None
        where the launch has no router (a dense layer's has none)."""
        from sgl_amd_mono.common.plan import PAIR_BYTES

        from .layout import TOPK

        if self._dense_last or not self.BUILD["router"]:
            return None
        pairs = self.runner.region(rows, "route")[: rows * 2 * TOPK * PAIR_BYTES]
        # a tagged pair: the value's word, then its tag's
        words = pairs.view(torch.int32).view(rows, 2 * TOPK, 2)[:, :, 0]
        return words[:, :TOPK], words[:, TOPK:].contiguous().view(torch.float32)

    def shared_mid(self, rows: int):
        """The shared expert's SwiGLU output in the width's last launch, bf16
        [rows, 768], as its stage left it in the launch's scratch (check mode holds
        it to SGLang's bits); None where the shared expert is no stage, and after a
        dense layer's launch, which has none."""
        from .layout import SHARED_INTER

        if self._dense_last or self.BUILD["shared"] != "stage":
            return None
        mid = self.runner.region(rows, "smid")[: rows * SHARED_INTER * 2]
        return mid.view(torch.bfloat16).view(rows, SHARED_INTER)

    def errors(self) -> dict:
        """The guard's sticky error words: all zero unless a wait failed (of the MoE
        layers' launches, or of the dense layers')."""
        words = dict(self.runner.errors())
        if self.dense is not None:
            for name, word in self.dense.errors().items():
                words[name] = words.get(name, 0) or word
        return words


def _row_major(name: str, t: torch.Tensor) -> torch.Tensor:
    """The tensor whose bytes a launch reads from a weight's first byte on: the
    weight itself, or, of a routed-expert tensor (SGLang holds a transposed view of
    row-major bytes), the row-major tensor it is a view of."""
    if t.is_contiguous():
        return t
    under = t.transpose(1, 2) if t.dim() == 3 else t
    if not under.is_contiguous() or under.data_ptr() != t.data_ptr():
        raise ValueError(
            f"{name} is neither contiguous nor a transposed view of row-major bytes "
            f"({tuple(t.shape)}, {t.dtype}): a launch reads it in memory order"
        )
    return under


# The load-time check's probe steps a width, and a probe request's prefix: fewer
# blocks than a row selects, or enough to choose. Over the four widths the steps hold
# 1,310,720 attention outputs; on regular inputs a change of what SGLang's merge
# keeps of its parts shows in some 4 of 100,000 of them
PROBE_STEPS = 8
PROBE_PREFIXES = (700, 2300)


def _probe(rows: int, step: int, device):
    """A probe step of ``rows`` rows for a layer's launch, the same on every rank and
    at every load: the layer's q [rows, 2048], every row's blocks and the residual
    before its attention [rows, 6144]; its K and V caches, and the next layer's K, V
    and index-key caches, whose rows of the step the launch writes (``ahead``); the
    position-to-slot table, the requests' prefix lengths and their rows of the
    table, and the step's rows' positions and slots. A request's positions map to
    scattered slots; a row selects the block it ends in and 15 of the others it
    sees, in ascending order (all of them, and -1 after, where it sees no more)."""
    from types import SimpleNamespace

    seeded = torch.Generator().manual_seed(20261221 + 1000 * rows + step)
    requests = rows // VERIFY_ROWS
    short, long = PROBE_PREFIXES
    prefixes = [
        (short if (r + step) % 4 == 0 else long) + 131 * r + 37 * step
        for r in range(requests)
    ]
    positions = max(prefixes) + VERIFY_ROWS
    slots = requests * positions + 1
    # slot 0 is SGLang's padding slot, row 0 of the table no request's
    table = torch.zeros(requests + 1, positions, dtype=torch.int32)
    order = torch.randperm(slots - 1, generator=seeded) + 1
    table[1:] = order.view(requests, positions).to(torch.int32)
    blocks = torch.full((rows, SPARSE_TOPK), -1, dtype=torch.int32)
    for row in range(rows):
        sees = prefixes[row // VERIFY_ROWS] + row % VERIFY_ROWS + 1
        last = (sees - 1) // SPARSE_BLOCK
        if last < SPARSE_TOPK:
            mine = torch.arange(last + 1)
        else:
            others = torch.randperm(last, generator=seeded)[: SPARSE_TOPK - 1]
            mine = torch.cat([others, torch.tensor([last])]).sort().values
        blocks[row, : len(mine)] = mine.to(torch.int32)
    bf16 = torch.bfloat16

    def cache():
        return torch.randn(slots, 1, weights.KV_ROWS, generator=seeded).to(bf16)

    q = torch.randn(rows, weights.Q_ROWS, generator=seeded).to(bf16)
    k, v = cache(), cache()
    residual = (torch.randn(rows, weights.HIDDEN, generator=seeded) * 3.0).to(bf16)
    ahead = [cache() for _ in range(3)]
    # a row's position follows its request's prefix, and its slot is the table's
    at = torch.tensor(
        [prefixes[row // VERIFY_ROWS] + row % VERIFY_ROWS for row in range(rows)]
    )
    locs = table[1 + torch.arange(rows) // VERIFY_ROWS, at].to(torch.int64)
    fields = dict(
        q=q,
        blocks=blocks,
        residual=residual,
        k=k,
        v=v,
        table=table,
        lengths=torch.tensor(prefixes, dtype=torch.int64),
        slots_of=torch.arange(1, requests + 1, dtype=torch.int64),
        positions=at.to(torch.int64),
        locs=locs,
    )
    return SimpleNamespace(
        **{name: t.to(device).contiguous() for name, t in fields.items()},
        ahead=[t.to(device).contiguous() for t in ahead],
    )


def _whole_runner(build: dict, widths, deadline_s: float, device):
    """This rank's whole-layer launches (``whole_runner.WholeRunner``) on a peer
    buffer of their own that every rank maps, compiled and held to the card's
    compute units: (the runner, the peer buffer). Every rank makes them at the same
    point of its build."""
    from sglang.srt.distributed import get_tp_group

    from sgl_amd_mono.common.peer import PeerBuffer

    from . import layout
    from .whole_runner import EntryRunner, WholeRunner

    group = get_tp_group()
    rank = group.rank_in_group
    peer = PeerBuffer(layout.peer_bytes(TP), group.cpu_group, rank, TP, device)
    # a build that names the rank's shard of the vocabulary is the entry launch's
    runner = (EntryRunner if "vocab" in build else WholeRunner)(
        TP,
        rank,
        peer.local,
        peer.addresses,
        device,
        tuple(widths),
        sym_bytes=peer.bytes.numel(),
        **build,
    )
    runner.set_deadline(deadline_s)
    start = time.perf_counter()
    runner.warm(torch.cuda.get_device_properties(device).multi_processor_count)
    _COMPILED[0] += time.perf_counter() - start
    return runner, peer


class WholeLaunch:
    """A layer's core and FFN and the next layer's front and select as one launch
    (``whole_layer.py``, through ``whole_runner.WholeRunner``): from the layer's q
    and blocks and the residual before its attention to the next layer's q and
    blocks and the residual before that layer's attention, with the step's K, V and
    index keys of the next layer in SGLang's caches; one launch a layer but the
    last, the four ranks' at once. Its stages are the four launches' own, which
    state their numerics: what it hands on is what those give run one after another
    (check mode builds those too and holds it to that, ``Built._whole_handoff``).
    Before it serves, it holds what follows the installed SGLang, Triton and
    hipBLASLt to SGLang's own on probe steps (``selfcheck``).

    Built at load: a peer buffer and every width's kernel (the dense layers' on a
    peer buffer of their own), the buffers a launch hands the next, and for every
    layer and width the launch's table of addresses: the layer's weights and the
    next layer's where SGLang loaded them, and the six buffers the launch reads and
    writes. A launch reads what the launch before it wrote; without the step's two
    ends as launches (below) the first layer's reads the first front's q, the first
    select's blocks and this launch's copy of the embeddings (``entry``), and the
    launch is built over those two launches. The RoPE table and the experts' two
    tables are the front and FFN launches' where those are built too, else made
    here. The layers' caches and SGLang's position-to-slot table are bound at a
    layer's first step.

    The residual a launch hands on is in a buffer of the next layer's own, which no
    other launch writes (``KEEPS``): what reads it after the step's last launch, the
    draft's capture of a layer's residual, takes the buffer as it is.

    With ``ends`` (the rank's shard of the vocabulary, ``entry.Shard``'s fields) the
    step's two ends are launches too, each on a peer buffer of its own: the entry
    launch (``first``: the tokens' embeddings and their inter-card sum, the first
    layer's front and its select; the first layer's launch then reads what it
    wrote), and the last layer's launch with the model's norm as its tail
    (``last``: the last layer's core and FFN, then the normed hidden states and the
    updated residual; the entry's embeddings and the last layer's updated residual
    are in buffers of their own too). The width's next step writes these buffers
    again: where SGLang's own modules would hand the caller a tensor of the step's
    own, the forward copies what leaves the step (``Built._captured``,
    ``Built._own``)."""

    is_launch = True
    EPOCH = "the launch moves its own epoch"
    # what a launch hands on is in buffers of its own, which the width's next step
    # writes again; a residual stays as the launch wrote it through the step
    KEEPS = True
    # the launch's build (``whole_layer.WholeBuild``) but the width and the TP size,
    # of a MoE layer, of a dense one and of the last layer
    BUILD: dict = {}
    DENSE_BUILD = dict(dense=True)
    FINAL_BUILD = dict(tail="final")

    def __init__(
        self,
        view: weights.Model,
        widths,
        deadline_s,
        copies,
        front=None,
        select=None,
        ffn=None,
        make=None,
        ends=None,
    ):
        from types import SimpleNamespace

        make = make or _whole_runner
        self.widths = tuple(widths)
        device = view.embedding.device
        layers = view.layers
        self.ends = ends is not None
        if self.ends and not layers[-1].is_moe:
            raise ValueError(
                "the last layer's launch ends a MoE layer with the model's norm: "
                f"layer {layers[-1].index} is dense"
            )
        if not self.ends and (front is None or select is None):
            raise ValueError(
                "without the step's two ends as launches the first layer's launch "
                "reads the first front's q and the first select's blocks: it is "
                "built over the front and select launches"
            )
        # the RoPE table every front reads, and the experts' two tables: the front
        # and FFN launches' where those are built too
        self.rope = front.rope if front is not None else _rope_table(view, copies)
        tables = (
            (ffn.sigmoid, ffn.swiglu)
            if ffn is not None
            else _expert_tables(device, copies)
        )
        spans = list(zip(layers, layers[1:]))
        # the layer whose launch checks itself at load (``selfcheck``)
        self._probed = next((span for span in spans if span[0].is_moe), None)
        self.runner, self.peer = make(self.BUILD, self.widths, deadline_s, device)
        self.dense = self.dense_peer = None
        if not all(layer.is_moe for layer, _ in spans):
            self.dense, self.dense_peer = make(
                self.DENSE_BUILD, self.widths, deadline_s, device
            )
        moe = sum(layer.is_moe for layer, _ in spans)
        self._counts = (moe, len(spans) - moe)  # the MoE layers, the dense ones
        # the step's two ends
        self.first_runner = self.first_peer = self.final = self.final_peer = None
        if self.ends:
            self.first_runner, self.first_peer = make(
                dict(ends), self.widths, deadline_s, device
            )
            self.final, self.final_peer = make(
                self.FINAL_BUILD, self.widths, deadline_s, device
            )
        self._first_tables, self._final_tables = {}, {}
        bf16 = dict(dtype=torch.bfloat16, device=device)
        self._buffers, self._tables = {}, {}
        for rows in self.widths:
            b = self._buffers[rows] = SimpleNamespace(
                # the embeddings, which the first layer's front adds to nothing: the
                # residual the first launch reads
                entry=torch.zeros(rows, weights.HIDDEN, **bf16),
                # two of each: a launch reads the one the launch before it wrote
                q=[torch.zeros(rows, weights.Q_ROWS, **bf16) for _ in range(2)],
                blocks=[
                    torch.zeros(rows, SPARSE_TOPK, dtype=torch.int32, device=device)
                    for _ in range(2)
                ],
                # the residual before a layer's attention, one a layer: the draft
                # reads some layers' after the step's last launch
                residual={
                    after.index: torch.zeros(rows, weights.HIDDEN, **bf16)
                    for _, after in spans
                },
            )
            if not self.ends:
                # the first layer's front and select hand the first launch theirs
                taken = (
                    front._buffers[rows].q,
                    select._buffers[rows].blocks,
                    b.entry,
                )
            else:
                # the entry launch writes the embeddings, the first layer's q and its
                # blocks: what the first layer's launch reads (and writes none of)
                taken = (b.q[1], b.blocks[1], b.entry)
                a = layers[0].attention
                self._first_tables[rows] = self.first_runner.table(
                    rows,
                    dict(
                        embed_w=view.embedding,
                        norm2_w=a.norm,
                        w_qkv=a.qkv.weight,
                        s_qkv=a.qkv.scale,
                        q_w=a.q_norm,
                        k_w=a.k_norm,
                        iq_w=a.index_q_norm,
                        ik_w=a.index_k_norm,
                        res_new=taken[2],
                        q_out=taken[0],
                        topk_out=taken[1],
                    ),
                )
            for layer, after in spans:
                at = layer.index % 2
                given = (b.q[at], b.blocks[at], b.residual[after.index])
                a = after.attention
                own = _ffn_weights(layer, *tables)
                named = dict(
                    # a launch reads a weight from its first byte in memory order
                    {name: _row_major(name, t) for name, t in own.items()},
                    # the next layer's front
                    norm2_w=a.norm,
                    w_qkv=a.qkv.weight,
                    s_qkv=a.qkv.scale,
                    q_w=a.q_norm,
                    k_w=a.k_norm,
                    iq_w=a.index_q_norm,
                    ik_w=a.index_k_norm,
                    # what the launch reads of the launch before, and what it writes
                    q=taken[0],
                    topk=taken[1],
                    res_in=taken[2],
                    res_new=given[2],
                    q_out=given[0],
                    topk_out=given[1],
                )
                runner = self.runner if layer.is_moe else self.dense
                # the runner holds every tensor to the bytes its launch reads or
                # writes of it: one of fewer is refused here, at load
                self._tables[layer.index, rows] = runner.table(rows, named)
                taken = given
            if self.ends:
                # the last layer's launch reads what the launch before it wrote, and
                # writes the normed hidden states and the updated residual
                last = layers[-1]
                b.hidden = torch.zeros(rows, weights.HIDDEN, **bf16)
                b.updated = torch.zeros(rows, weights.HIDDEN, **bf16)
                own = _ffn_weights(last, *tables)
                self._final_tables[rows] = self.final.table(
                    rows,
                    dict(
                        {name: _row_major(name, t) for name, t in own.items()},
                        norm2_w=view.final_norm,
                        q=taken[0],
                        topk=taken[1],
                        res_in=taken[2],
                        res_new=b.updated,
                        hidden=b.hidden,
                    ),
                )
        self._caches: dict = {}  # layer -> what its launch reads of SGLang's
        self._last = None  # the runner of the latest launch

    def _left(self, rows: int) -> tuple:
        """Copies of what the width's latest MoE layer launch left on its scratch: its
        attention rows [rows, 2048] (o_proj's input) and its normed rows after the
        attention [rows, 6144], both bf16, and the router's scores of those rows,
        f32 [rows, 128], as its route ranked them."""
        region = self.runner.region
        core = region(rows, "core")[: rows * weights.Q_ROWS * 2]
        xn = region(rows, "xn")[: rows * weights.HIDDEN * 2]
        logits = region(rows, "logits")[: rows * EXPERTS * 4]
        return (
            core.view(torch.bfloat16).view(rows, weights.Q_ROWS).clone(),
            xn.view(torch.bfloat16).view(rows, weights.HIDDEN).clone(),
            logits.view(torch.float32).view(rows, EXPERTS).clone(),
        )

    def selfcheck(self) -> list:
        """This rank's reasons against the launches (``_stays``). A layer's launch is
        SGLang's bit for bit only while SGLang's kernels sum as its stages were
        written to, and two of them follow what is installed: the sparse attention's
        two kernels the code Triton makes of them (and the step's row count), the
        router's scores the order hipBLASLt sums them in. ``PROBE_STEPS`` probe
        steps of every width run the first MoE layer's launch on the layer's own
        weights, the four ranks' at once; what each leaves of the two on its scratch
        (``_left``) is then held to SGLang's own sparse attention over the same
        blocks, called as its dispatch calls it for a verify step, and to the
        model's own scores of the launch's normed rows. A third sum is not held
        here: the routed experts' products are added in triton_kernels' order
        whatever kernel the installed SGLang runs them in, which the kernel tests
        and check mode hold to that path's bytes, and the spec declares against
        SGLang's standard path (``STANDARD_PATH_BOUNDS``).

        The launches run first and the references after them: SGLang's kernel is
        compiled at its first call, and no rank's launch waits on a rank that is
        compiling. A probe's caches and table are its own, not SGLang's; the launch
        reads its q, blocks and residual where its table names them, as in a step."""
        from sglang.kernels.ops.attention.minimax_sparse.decode.topk_sparse import (
            flash_decode_with_gqa_share_sparse,
        )

        if self._probed is None:
            return []
        layer, _ = self._probed
        device = self.rope.device
        left = {}
        for rows in self.widths:
            table = self._tables[layer.index, rows]
            held = table.tensors
            for step in range(PROBE_STEPS):
                probe = _probe(rows, step, device)
                held["q"].copy_(probe.q)
                held["topk"].copy_(probe.blocks)
                held["res_in"].copy_(probe.residual)
                k_ahead, v_ahead, index_k_ahead = probe.ahead
                self._launch(
                    self.runner,
                    layer,
                    rows,
                    table,
                    dict(
                        seq_lens=probe.lengths,
                        req_pool_indices=probe.slots_of,
                        locs=probe.locs,
                        positions=probe.positions,
                        r2t=probe.table,
                        k_cache=probe.k,
                        v_cache=probe.v,
                        k_pool=k_ahead,
                        v_pool=v_ahead,
                        ik_pool=index_k_ahead,
                        rope=self.rope,
                    ),
                )
                left[rows, step] = self._left(rows)
        failed = {name: word for name, word in self.errors().items() if word}
        if failed:
            return [f"a probe step's wait failed: {failed}"]
        reasons = []
        heads = weights.Q_ROWS // weights.KV_ROWS
        offsets = torch.arange(1, VERIFY_ROWS + 1, device=device)
        for rows in self.widths:
            differ = total = 0
            scores = None
            for step in range(PROBE_STEPS):
                core, xn, logits = left[rows, step]
                probe = _probe(rows, step, device)  # the same step again
                # SGLang's attention takes a row's own length and request
                ref = flash_decode_with_gqa_share_sparse(
                    q=probe.q.view(rows, heads, weights.KV_ROWS),
                    sink=None,
                    k_cache=probe.k,
                    v_cache=probe.v,
                    req_to_token=probe.table,
                    seq_lens=(probe.lengths[:, None] + offsets[None, :]).reshape(-1),
                    slot_ids=probe.slots_of.repeat_interleave(VERIFY_ROWS),
                    block_size=SPARSE_BLOCK,
                    topk_idx=probe.blocks.view(1, rows, SPARSE_TOPK),
                    # the probe's slots are scattered: a slot a position
                    page_size=1,
                )
                ref = ref.reshape(rows, -1).contiguous()
                total += core.numel()
                if core.shape != ref.shape or core.dtype != ref.dtype:
                    differ += core.numel()
                else:
                    differ += int(
                        (core.view(torch.int16) != ref.view(torch.int16)).sum()
                    )
                theirs = layer.module.mlp._compute_router_logits(xn)
                if scores is None and not _same_bytes(logits, theirs):
                    scores = f"probe step {step}: {_difference(logits, theirs)}"
            if differ:
                reasons.append(
                    f"{rows} rows: {differ} of the {total} attention values of "
                    f"{PROBE_STEPS} probe steps are not SGLang's sparse attention's "
                    "bit for bit"
                )
            if scores is not None:
                reasons.append(
                    f"{rows} rows: the router's scores are not SGLang's bit for bit "
                    f"({scores})"
                )
        return reasons

    def describe(self) -> str:
        """What was built, for the log."""
        budget = list(self.runner.budget.values())
        dense = ""
        if self.dense is not None:
            budget += list(self.dense.budget.values())
            dense = f" and {len(self.widths)} for {self._counts[1]} dense layers"
        return (
            f"{len(self.widths)} kernels (widths {list(self.widths)}) for "
            f"{self._counts[0]} MoE layers{dense}, at most "
            f"{max((b['lds_bytes'] for b in budget), default=0)} B of LDS and "
            f"{max((b['registers'] for b in budget), default=0)} registers; "
            f"{len(self._tables)} tables of a launch's addresses"
            + (
                "; the step's entry and the last layer with the model's norm are "
                f"launches too ({2 * len(self.widths)} kernels)"
                if self.ends
                else ""
            )
        )

    def covers(self, layer: weights.Layer, rows: int) -> bool:
        return (layer.index, rows) in self._tables

    def entry(self, rows: int, embeddings):
        """The step's embeddings in this launch's own buffer: the first layer's
        front hands them on as the residual, which the first launch reads where
        its table says."""
        return self._buffers[rows].entry.copy_(embeddings)

    def _bound(self, layer: weights.Layer, after: weights.Layer) -> tuple:
        """The layer's K and V caches, the next layer's K, V and index-key caches
        and SGLang's position-to-slot table, as the launch reads and writes them:
        contiguous bf16 [slots, 1, 128] in the token-major layout and int32
        [requests, positions] (their sizes are held a launch, by the runner)."""
        bound = self._caches.get(layer.index)
        if bound is not None:
            return bound
        (k, v, _), layout = _layer_caches(layer)
        ahead, layout_ahead = _layer_caches(after)
        table = _sparse_backend().req_to_token
        slots = k.shape[0]
        if (
            layout != "nhd"
            or layout_ahead != "nhd"
            or not all(
                _dense(t, torch.bfloat16, slots, 1, weights.KV_ROWS)
                for t in (k, v, *ahead)
            )
            or not _dense(table, torch.int32, *table.shape[:2])
        ):
            raise RuntimeError(
                f"{NAME}: the whole launch reads a layer's K and V and writes the "
                f"next layer's K, V and index keys as contiguous bf16 [slots, 1, "
                f"{weights.KV_ROWS}] in the nhd layout, and reads the "
                f"position-to-slot table as int32 [requests, positions]; layer "
                f"{layer.index}'s are {layout!r} and {layout_ahead!r} "
                + ", ".join(
                    f"{t.dtype} {tuple(t.shape)}" for t in (k, v, *ahead, table)
                )
            )
        # the launch runs the next layer's front, on that layer's RoPE rows
        _rope_held(after, self.rope)
        bound = self._caches[layer.index] = (k, v, *ahead, table)
        return bound

    def _step(self, rows: int, layer: weights.Layer, forward_batch, positions=None):
        """The step's tensors every launch takes, as it reads them: contiguous int64
        prefix lengths and request slots a request, slots (and positions, where the
        launch has a front) a row."""
        requests = rows // VERIFY_ROWS
        lengths, slots_of = forward_batch.seq_lens, forward_batch.req_pool_indices
        locs = forward_batch.out_cache_loc
        taken = [(lengths, requests), (slots_of, requests), (locs, rows)]
        if positions is not None:
            taken.append((positions, rows))
        if not all(_dense(t, torch.int64, n) for t, n in taken):
            raise RuntimeError(
                f"{NAME}: the whole launch of {rows} rows takes contiguous int64 "
                f"[{requests}] prefix lengths and request slots and int64 [{rows}] "
                f"slots and positions; layer {layer.index} got "
                + ", ".join(f"{t.dtype} {tuple(t.shape)}" for t, _ in taken)
            )
        step = dict(seq_lens=lengths, req_pool_indices=slots_of, locs=locs)
        if positions is not None:
            step["positions"] = positions
        return step

    def _taken(self, layer: weights.Layer, table, given: dict) -> None:
        """Refuse tensors the launch's table does not name: a launch reads its
        inputs where the launch before it wrote them."""
        for name, got in given.items():
            mine = table.tensors[name]
            if (
                not isinstance(got, torch.Tensor)
                or got.data_ptr() != mine.data_ptr()
                or got.shape != mine.shape
                or got.dtype != mine.dtype
            ):
                raise RuntimeError(
                    f"{NAME}: the whole launch of layer {layer.index} reads {name} "
                    "where the launch before it wrote it; it was handed another "
                    f"tensor ({getattr(got, 'dtype', None)} "
                    f"{tuple(getattr(got, 'shape', ()))})"
                )

    def _launch(self, runner, layer: weights.Layer, rows: int, table, step: dict):
        self._last = runner
        try:
            # the runner holds every buffer to the bytes the launch reads or writes
            runner(rows, table, **step)
        except ValueError as short:
            raise RuntimeError(f"{NAME}: layer {layer.index}: {short}") from None

    def __call__(
        self, layer, after, q, blocks, state, residual, positions, forward_batch
    ):
        """As ``StandInWhole``: the layer's q [rows, 2048] and blocks [rows, 16] and
        the residual before its attention [rows, 6144] to the next layer's q, its
        blocks and the residual before its attention (and no index q). The three
        taken are the buffers the launch's table names: what the launch before it,
        or the first layer's front and select, wrote."""
        rows = q.shape[0]
        table = self._tables[layer.index, rows]
        self._taken(layer, table, dict(q=q, topk=blocks, res_in=residual))
        step = self._step(rows, layer, forward_batch, positions)
        k, v, k_ahead, v_ahead, index_k_ahead, r2t = self._bound(layer, after)
        self._launch(
            self.runner if layer.is_moe else self.dense,
            layer,
            rows,
            table,
            dict(
                step,
                r2t=r2t,
                k_cache=k,
                v_cache=v,
                k_pool=k_ahead,
                v_pool=v_ahead,
                ik_pool=index_k_ahead,
                rope=self.rope,
            ),
        )
        held = table.tensors
        return held["q_out"], held["topk_out"], held["res_new"], None

    def first(self, layer: weights.Layer, input_ids, positions, forward_batch):
        """The step's entry launch: the tokens [rows] to the first layer's q
        [rows, 2048], its blocks [rows, 16] and the embeddings, which are its
        residual [rows, 6144] (and no index q), with the step's K, V and index keys
        of the first layer in the caches. ``layer``: the first layer."""
        rows = input_ids.shape[0]
        if not _dense(input_ids, torch.int64, rows):
            raise RuntimeError(
                f"{NAME}: the entry launch takes the step's tokens as contiguous "
                f"int64 [rows]; it got {input_ids.dtype} {tuple(input_ids.shape)}"
            )
        step = self._step(rows, layer, forward_batch, positions)
        bound = self._caches.get("first")
        if bound is None:
            (k, v, index_k), layout = _layer_caches(layer)
            table = _sparse_backend().req_to_token
            slots = k.shape[0]
            if (
                layout != "nhd"
                or not all(
                    _dense(t, torch.bfloat16, slots, 1, weights.KV_ROWS)
                    for t in (k, v, index_k)
                )
                or not _dense(table, torch.int32, *table.shape[:2])
            ):
                raise RuntimeError(
                    f"{NAME}: the entry launch writes the first layer's K, V and "
                    f"index keys as contiguous bf16 [slots, 1, {weights.KV_ROWS}] in "
                    "the nhd layout, and reads the position-to-slot table as int32 "
                    f"[requests, positions]; they are {layout!r} "
                    + ", ".join(
                        f"{t.dtype} {tuple(t.shape)}" for t in (k, v, index_k, table)
                    )
                )
            _rope_held(layer, self.rope)
            bound = self._caches["first"] = (k, v, index_k, table)
        k, v, index_k, r2t = bound
        table = self._first_tables[rows]
        self._launch(
            self.first_runner,
            layer,
            rows,
            table,
            dict(
                step,
                input_ids=input_ids,
                r2t=r2t,
                k_pool=k,
                v_pool=v,
                ik_pool=index_k,
                rope=self.rope,
            ),
        )
        held = table.tensors
        return held["q_out"], held["topk_out"], held["res_new"], None

    def last(self, layer: weights.Layer, q, blocks, state, residual, forward_batch):
        """The last layer's launch: its q, its blocks and the residual before its
        attention to the model's normed hidden states [rows, 6144] and the updated
        residual, which the draft's capture reads."""
        rows = q.shape[0]
        table = self._final_tables[rows]
        self._taken(layer, table, dict(q=q, topk=blocks, res_in=residual))
        step = self._step(rows, layer, forward_batch)
        bound = self._caches.get("last")
        if bound is None:
            (k, v, _), layout = _layer_caches(layer)
            r2t = _sparse_backend().req_to_token
            slots = k.shape[0]
            if (
                layout != "nhd"
                or not all(
                    _dense(t, torch.bfloat16, slots, 1, weights.KV_ROWS) for t in (k, v)
                )
                or not _dense(r2t, torch.int32, *r2t.shape[:2])
            ):
                raise RuntimeError(
                    f"{NAME}: the last layer's launch reads K and V as contiguous "
                    f"bf16 [slots, 1, {weights.KV_ROWS}] in the nhd layout and the "
                    "position-to-slot table as int32 [requests, positions]; layer "
                    f"{layer.index}'s are {layout!r} "
                    + ", ".join(f"{t.dtype} {tuple(t.shape)}" for t in (k, v, r2t))
                )
            bound = self._caches["last"] = (k, v, r2t)
        k, v, r2t = bound
        self._launch(
            self.final, layer, rows, table, dict(step, r2t=r2t, k_cache=k, v_cache=v)
        )
        return table.tensors["hidden"], table.tensors["res_new"]

    def region(self, rows: int, name: str):
        """A region of the scratch of the width's latest launch (the kernel tests
        read the launch's own values there: ``core``, ``resm``, ``fo``, ``iqn``,
        ``ikn`` and the layer launch's)."""
        return self._last.region(rows, name)

    def errors(self) -> dict:
        """The guard's sticky error words: all zero unless a wait failed (of the MoE
        layers' launches, the dense layers', or the step's two ends')."""
        words = dict(self.runner.errors())
        for runner in (self.dense, self.first_runner, self.final):
            if runner is not None:
                for name, word in runner.errors().items():
                    words[name] = words.get(name, 0) or word
        return words


class InWhole:
    """A segment's place in ``Built.launches`` where the whole-layer launch with the
    step's two ends runs it in every layer and no launch of the segment's own is
    built (a serving process; check mode builds the four, which it holds the
    whole-layer launch to). It runs nothing: ``Built._whole`` finds every segment
    of every layer taken and hands the step to the whole-layer launch, whose entry,
    layers and last layer leave no segment over."""

    is_launch = False

    def __init__(self, whole):
        self.widths = whole.widths

    def covers(self, layer: weights.Layer, rows: int) -> bool:
        return rows in self.widths


# What the FFN launch declares (the stages' own declarations, gfx942/stages/):
# nothing. The seam, the router's scores, the experts they pick, the shared expert and
# the routed experts' output are SGLang's bit for bit, a dense layer's MLP too (check
# mode holds each): the experts' products sum in the order of SGLang's W4A16 path
# through triton_kernels. An SGLang that has moe.w4a16_experts_gfx942 sums a batch of
# up to 64 rows in another order: there the launch is triton_kernels' bits and not
# that kernel's, and check mode holds it to the triton_kernels path, which that
# SGLang keeps for deterministic and batch-invariant inference
# (_experts_on_triton_kernels), and to the kernel's within what the spec declares
# against it (STANDARD_PATH_BOUNDS)

# The launches built here, by segment: how each is made at load and what it declares
# against SGLang's own modules. LAUNCHES names the ones serving runs
CANDIDATES = {
    "front": Launchable(
        lambda built, ctx: FrontLaunch(
            built.view,
            built.launch_widths,
            ctx.deadline_s,
            ctx.copies,
            rank=built.rank,
        ),
        {},
    ),
    # the blocks are SGLang's own: no bound
    "select": Launchable(
        lambda built, ctx: SelectLaunch(
            built.view, built.launch_widths, ctx.deadline_s, ctx.copies
        ),
        {},
    ),
    # the rows are SGLang's own (the whole-layer launch holds its stage to that at
    # load, check mode every layer's launch): no bound
    "core": Launchable(
        lambda built, ctx: CoreLaunch(
            built.view, built.launch_widths, ctx.deadline_s, ctx.copies
        ),
        {},
    ),
    "ffn": Launchable(
        lambda built, ctx: FfnLaunch(
            built.view, built.launch_widths, ctx.deadline_s, ctx.copies
        ),
        {},
    ),
}


# What LAUNCHES may name beside a candidate: the candidate's segment, and the launch
# it then builds in the candidate's place
OPTIONS = {
    # the FFN launch over the dense layers' MLP too
    "dense": (
        "ffn",
        Launchable(
            lambda built, ctx: FfnLaunch(
                built.view, built.launch_widths, ctx.deadline_s, ctx.copies, dense=True
            ),
            {},
        ),
    ),
}


# The whole-layer launch, which ``LAUNCHES`` names alone: it is built
# after the four segments' launches (the FFN's over the dense layers too), which run
# the first layer's front and select and the last layer's core and ffn, and are what
# check mode holds it to. It declares nothing of its own: its stages are theirs
WHOLE_LAUNCH = Launchable(
    lambda built, ctx: WholeLaunch(
        built.view,
        built.launch_widths,
        ctx.deadline_s,
        ctx.copies,
        built.launches["front"],
        built.launches["select"],
        built.launches["ffn"],
    ),
    {},
)


def _shard(built) -> dict:
    """This rank's shard of the vocabulary as the step's entry launch is built for
    it (``entry.Shard``'s fields), from SGLang's embedding."""
    at = built.model.embed_tokens.shard_indices
    return dict(
        vocab=built.view.embedding.shape[0],
        org_start=at.org_vocab_start_index,
        org_end=at.org_vocab_end_index,
        org_padding=at.num_org_vocab_padding,
        added_start=at.added_vocab_start_index,
        added_end=at.added_vocab_end_index,
    )


# ... with the step's two ends as launches too (``ends`` beside ``whole``): it runs
# every segment of every layer and is built alone, over the four segments' launches
# only where those are built too (check mode, which holds it to them)
WHOLE_ENDS_LAUNCH = Launchable(
    lambda built, ctx: WholeLaunch(
        built.view,
        built.launch_widths,
        ctx.deadline_s,
        ctx.copies,
        built.launches.get("front"),
        built.launches.get("select"),
        built.launches.get("ffn"),
        ends=_shard(built),
    ),
    {},
)


def _check_mode() -> bool:
    """Whether this process runs the shared test hook SGLANG_AMD_MONO_CHECK."""
    return check_enabled()


def launchables(check: bool | None = None) -> dict:
    """The launches this process builds, by segment: the candidates ``LAUNCHES`` names
    (an option of a candidate beside it). ``whole`` with ``ends`` is the whole-layer
    launch alone: it runs every segment of every layer and the step's two ends. In
    check mode (``check``; None: this process's) the four candidates, the FFN's with
    its ``dense`` option, are built before it: check mode holds the whole-layer
    launch to them. ``whole`` without ``ends`` is built over the four in either mode:
    they run the step's two ends."""
    if check is None:
        check = _check_mode()
    known = (*CANDIDATES, *OPTIONS, WHOLE, ENDS)
    unknown = [n for n in LAUNCHES if n not in known]
    if unknown:
        raise ValueError(
            f"LAUNCHES names {', '.join(unknown)}: the launches built here are "
            f"{', '.join(known)}"
        )
    if WHOLE in LAUNCHES:
        if set(LAUNCHES) - {WHOLE, ENDS}:
            raise ValueError(
                f"LAUNCHES {', '.join(LAUNCHES)}: {WHOLE} runs with the four "
                f"segments' launches, which it builds: name it alone, or with {ENDS}"
            )
        wanted = {}
        if check or ENDS not in LAUNCHES:
            wanted.update(CANDIDATES)
            wanted["ffn"] = OPTIONS["dense"][1]
        wanted[WHOLE] = WHOLE_ENDS_LAUNCH if ENDS in LAUNCHES else WHOLE_LAUNCH
        return wanted
    if ENDS in LAUNCHES:
        raise ValueError(
            f"LAUNCHES {', '.join(LAUNCHES)}: {ENDS} is an option of the {WHOLE} "
            f"launch: name {WHOLE} too"
        )
    wanted = {name: CANDIDATES[name] for name in LAUNCHES if name in CANDIDATES}
    for name in LAUNCHES:
        if name in OPTIONS:
            segment, launchable = OPTIONS[name]
            if segment not in LAUNCHES:
                raise ValueError(
                    f"LAUNCHES {', '.join(LAUNCHES)}: {name} is an option of the "
                    f"{segment} launch: name {segment} too"
                )
            wanted[segment] = launchable
    return wanted


def bounds() -> dict:
    """What this process's launches declare against check mode's reference (SGLang's
    own modules, its routed experts on triton_kernels); empty where the forward is
    that reference's bit for bit. Check mode holds the launches to these."""
    declared: dict = {}
    for launchable in launchables().values():
        declared.update(launchable.bounds)
    return declared


# What the spec declares against SGLang's standard path beside the launches' own
# bounds. One stage's arithmetic is not the standard path's own on every SGLang: a
# MoE layer's routed experts sum their two matrix products in triton_kernels' order
# (stages/experts.py). An SGLang that has moe.w4a16_experts_gfx942 runs a batch of
# up to 64 rows in that kernel, which adds the same products in another order: a
# MoE layer's FFN output (the routed experts' with the shared expert's, its
# inter-card sum complete) is then within these of SGLang's own on the same input
# (rel: the relative L2 distance of the layer's output; cosine: the least cosine
# of a row), and SGLang's bit for bit where SGLang runs them on triton_kernels.
# Check mode holds both: the launch to the triton_kernels path's bytes
# (``bounds``) and to these against the standard path (``_log_standard``)
STANDARD_PATH_BOUNDS = {"ffn.out.rel": 5e-3, "ffn.out.cosine": 0.99997}


def numerics() -> dict:
    """The spec's Numerics bounds: what the launches declare against check mode's
    reference (``bounds``) and what the spec declares against SGLang's standard
    path where that is not the reference (``STANDARD_PATH_BOUNDS``). A launch that
    declared a bound of its own for an output named there would have to restate
    the standard path's with it: the two are not added here."""
    declared = bounds()
    both = sorted(STANDARD_PATH_BOUNDS.keys() & declared.keys())
    if both:
        raise ValueError(
            f"{', '.join(both)}: declared by a launch and against SGLang's standard "
            "path; state the standard path's bound for what the launch now is"
        )
    return {**STANDARD_PATH_BOUNDS, **declared}


def _same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two tensors hold the same bits (a NaN equals the same NaN)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    a, b = a.contiguous(), b.contiguous()
    return bool(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))


def _finite(got: torch.Tensor, ref: torch.Tensor) -> tuple:
    """Two tensors of one shape as f32, zero where either is not finite: (the two,
    the places where either is not finite, whether the values that are not finite sit
    at the same places in both and are the same there: NaN, +Inf or -Inf)."""
    g, r = got.float(), ref.float()

    def kinds(t):
        return torch.isnan(t) + 2 * torch.isposinf(t) + 3 * torch.isneginf(t)

    mine, theirs = kinds(g), kinds(r)
    off = (mine != 0) | (theirs != 0)
    if bool(off.any()):
        g, r = g.masked_fill(off, 0.0), r.masked_fill(off, 0.0)
    return g, r, off, bool(torch.equal(mine, theirs))


def _difference(got: torch.Tensor, ref: torch.Tensor) -> str:
    if got.shape != ref.shape or got.dtype != ref.dtype:
        return f"{got.dtype} {tuple(got.shape)} against {ref.dtype} {tuple(ref.shape)}"
    g, r, off, alike = _finite(got, ref)
    differ = int((g != r).sum().item())
    text = (
        f"{differ} of {g.numel()} values differ, max |diff| "
        f"{(g - r).abs().max().item():.3g} at max |ref| {r.abs().max().item():.3g}"
    )
    if bool(off.any()):
        where = "as SGLang's are" if alike else "NOT as SGLang's are"
        text += (
            f" (of the finite ones; {int(off.sum())} places hold a NaN or an Inf, "
            f"{where})"
        )
    return text


def _against(got: torch.Tensor, ref: torch.Tensor) -> str:
    """A launch's output against SGLang's on the same input: bitwise, or how far."""
    if _same_bytes(got, ref):
        return "bitwise"
    if got.shape != ref.shape or got.dtype != ref.dtype:
        return _difference(got, ref)
    rel, cosine = _distance(got, ref)
    return f"{_difference(got, ref)}, rel {rel:.3g}, least row cosine {cosine:.6f}"


def _distance(got: torch.Tensor, ref: torch.Tensor) -> tuple:
    """(the relative L2 distance of two tensors of one shape, their least cosine over
    the rows): of their finite values (``_finite``)."""
    g, r, _, _ = _finite(got, ref)
    rel = ((g - r).norm() / r.norm().clamp_min(1e-30)).item()
    cosine = torch.nn.functional.cosine_similarity(g, r, dim=-1).min().item()
    return rel, cosine


def _within(declared: dict, segment: str, name: str, got, ref) -> bool:
    """Whether a launch's output is what its segment declares against SGLang's own:
    its bits where it declares nothing, else within every bound it declares, with
    every NaN and Inf where SGLang's has one (a bound holds the finite values)."""
    if _same_bytes(got, ref):
        return True
    prefix = f"{segment}.{name.replace(' ', '_')}."
    mine = {k[len(prefix) :]: v for k, v in declared.items() if k.startswith(prefix)}
    if not mine or got.shape != ref.shape or got.dtype != ref.dtype:
        return False
    g, r, _, alike = _finite(got, ref)
    if not alike:
        return False
    rel, cosine = _distance(got, ref)
    max_abs = (g - r).abs().max().item()
    return (
        rel <= mine.get("rel", float("inf"))
        and cosine >= mine.get("cosine", float("-inf"))
        and max_abs <= mine.get("max_abs", float("inf"))
    )


def _log_checked(level: int, line: str, *args) -> None:
    """Log a result of check mode (``line``, what follows "monokernel check: ") at
    its level. A warning is a result outside what the launches declare: it is logged
    once more as the line every model's check mode has for a miss, which a serving
    test greps."""
    logger.log(level, "monokernel check: " + line, *args)
    if level >= logging.WARNING:
        logger.error("monokernel check violation: " + line, *args)


def _routed(out):
    """What SGLang's top-k hands the experts: (every row's expert ids in rank order
    [rows, 4], their weights), copied; None where it hands on no picks (a routing
    left to the experts' kernel)."""
    ids = getattr(out, "topk_ids", None)
    weights = getattr(out, "topk_weights", None)
    if ids is None or weights is None:
        return None
    return ids.clone(), weights.clone()


def _ranked(row: int, ids: list, ref_ids: list, scores, bias, step=None) -> str:
    """How a row a launch routes to other experts than SGLang's is logged: the row
    (of which of the width's steps), its experts, SGLang's, and, where SGLang's
    scores before the gate were seen (``scores`` [rows, 128], with the correction
    ``bias``), where SGLang's router ranks the launch's and how it scores the first
    two that differ."""
    text = f"row {row} routed to {ids}"
    if step is not None:
        text = f"row {row} of step {step} routed to {ids}"
    if scores is None or bias is None:
        return f"{text} for SGLang's {ref_ids}"
    value = torch.sigmoid(scores[row].float()) + bias.float()
    value = torch.where(value.isnan(), torch.full_like(value, -1e30), value).tolist()
    # SGLang's own four lead its ranking; then the others by its score, the lower
    # expert first of two that score alike
    rest = sorted(
        (e for e in range(len(value)) if e not in ref_ids),
        key=lambda e: (-value[e], e),
    )
    rank = {e: i for i, e in enumerate(ref_ids + rest)}
    text += f" (SGLang ranks them {[rank.get(e, '?') for e in ids]})"
    text += f" for SGLang's {ref_ids}"
    k = next(i for i, (a, b) in enumerate(zip(ids, ref_ids)) if a != b)
    if ids[k] in rank:
        a, b = value[ref_ids[k]], value[ids[k]]
        text += (
            f" (it scores expert {ref_ids[k]} {a:.9g} and {ids[k]} {b:.9g}, "
            f"{abs(a - b):.3g} apart)"
        )
    return text


def _experts(mine, theirs, scores, bias, step=None) -> tuple:
    """A launch's routing against SGLang's on the same rows: (the rows routed to
    SGLang's experts in SGLang's order, as a mask [rows]; how that is logged;
    whether it is SGLang's in every row, to the weights' bits). ``mine``,
    ``theirs``: (expert ids [rows, 4] in rank order, their weights)."""
    ids, weights = mine[0].long(), mine[1].float().contiguous()
    ref_ids, ref_weights = theirs[0].long(), theirs[1].float().contiguous()
    rows = ids.shape[0]
    if ids.shape != ref_ids.shape or weights.shape != ref_weights.shape:
        return (
            torch.zeros(rows, dtype=torch.bool, device=ids.device),
            f"{tuple(ids.shape)} against SGLang's {tuple(ref_ids.shape)}",
            False,
        )
    same = (ids == ref_ids).all(dim=-1)
    bits = weights.view(torch.int32) == ref_weights.view(torch.int32)
    exact = int((same & bits.all(dim=-1)).sum())
    alike = int(same.sum())
    if exact == rows:
        return same, "identical", True
    if alike == rows:
        gap = (weights - ref_weights).abs().max().item()
        return (
            same,
            f"SGLang's in every row, their weights bit for bit in {exact} of {rows} "
            f"(max |diff| {gap:.3g})",
            False,
        )
    changed = (~same).nonzero().flatten().tolist()
    listed = [
        _ranked(row, ids[row].tolist(), ref_ids[row].tolist(), scores, bias, step)
        for row in changed[:CHECK_ROWS]
    ]
    if len(changed) > CHECK_ROWS:
        listed.append(f"and {len(changed) - CHECK_ROWS} more rows")
    return same, f"SGLang's in {alike} of {rows} rows: {', '.join(listed)}", False


def _sums(sample: torch.Tensor) -> list:
    """Check mode: how SGLang runs the inter-card sums of the layer boundaries for
    rows like ``sample`` (bf16 [rows, 6144]): of the attention's output, a MoE's and
    a dense MLP's, the group, the method it resolves for the tensor (``ca``: its
    custom all-reduce) and the custom all-reduce's class; and whether the three are
    one group."""
    from sglang.srt.distributed.parallel_state import get_attn_tp_group, get_tp_group
    from sglang.srt.layers.moe.utils import post_experts_reduction_group

    groups = (
        ("attn", get_attn_tp_group()),
        ("moe", post_experts_reduction_group()),
        ("dense", get_tp_group()),
    )
    lines = []
    for name, group in groups:
        custom = getattr(group, "ca_comm", None)
        lines.append(
            f"all-reduce of {name} output: group {group.unique_name}, method "
            f"{group._resolve_outplace_all_reduce_method(sample)}, custom "
            f"{'none' if custom is None else type(custom).__name__}, rows "
            f"{sample.shape[0]}"
        )
    one = all(group is groups[0][1] for _, group in groups)
    lines.append(
        f"all-reduce: the three sums run over {'one group' if one else 'OTHER groups'}"
    )
    return lines


def _warming_up() -> bool:
    """Whether SGLang is running a step before it records it in a CUDA graph. It
    runs the step twice there, inside the capture context of its groups' custom
    all-reduce (AITER's communicator on ROCm, SGLang's own with the one-stage sum),
    and either returns zeros in those runs in place of the sums over the cards (it
    only mimics its allocation): then SGLang's own forward is no reference for the
    step. A group without a custom all-reduce, or with a disabled one, sums by
    another method, which sums in those runs as in any other. Where a communicator
    does sum inside its context (SGLang's own, for the eager ops of a piecewise
    graph), the run is not held either: check mode holds less there, never to a
    wrong reference."""
    from sglang.srt.distributed.parallel_state import get_attn_tp_group, get_tp_group
    from sglang.srt.layers.moe.utils import post_experts_reduction_group

    for group in (get_attn_tp_group(), post_experts_reduction_group(), get_tp_group()):
        custom = getattr(group, "ca_comm", None)
        # (the two names as SGLang's group reads them of either class)
        if custom is None or getattr(custom, "disabled", True):
            continue
        if getattr(custom, "_IS_CAPTURING", False):
            return True
    return False


@contextmanager
def _tapped(owner, attr: str, seen):
    """``owner.attr`` (a method, or a module's ``forward``) also hands what it returns
    to ``seen`` while the block runs."""
    inner = getattr(owner, attr)
    own = vars(owner).get(attr, _tapped)  # _tapped: the instance holds none

    def outer(*args, **kwargs):
        out = inner(*args, **kwargs)
        seen(out)
        return out

    setattr(owner, attr, outer)
    try:
        yield
    finally:
        if own is _tapped:
            delattr(owner, attr)
        else:
            setattr(owner, attr, own)


# What SGLang's Quark MXFP4 scheme of a layer's routed experts holds where it has
# prepared moe.w4a16_experts_gfx942 for the layer, and None where it has not: the
# scheme then keeps triton_kernels at every row count, as it does under deterministic
# or batch-invariant inference. An SGLang before that kernel has no such name, so
# SGLANG_READS cannot list it: test_minimax_m31_gfx942_forward_drift.py pins how the
# scheme reads it
EXPERTS_KERNEL = "_w4a16_experts"


@contextmanager
def _experts_on_triton_kernels(layers):
    """Check mode: SGLang's routed experts of ``layers`` run on triton_kernels while
    the block runs; yields what that changes: a layer's index -> (its scheme, the
    kernel the scheme prepared), for a caller that takes the layer's standard path
    inside the block.

    The launches reproduce SGLang's W4A16 path through triton_kernels bit for bit. An
    SGLang that has moe.w4a16_experts_gfx942 runs a batch of up to 64 rows in that
    kernel instead, which adds the same products in another order: its output is no
    reference for a launch's bytes, and no pass to hold to one. A layer whose scheme
    has not prepared the kernel is left as it is, whatever kept SGLang from it: an
    SGLang without the kernel, deterministic or batch-invariant inference, a layer
    the kernel does not cover or was not built for, a dense layer."""
    held = {}
    try:
        for layer in layers:
            experts = getattr(getattr(layer.module, "mlp", None), "experts", None)
            scheme = getattr(experts, "scheme", None)
            prepared = getattr(scheme, EXPERTS_KERNEL, None)
            if prepared is not None:
                held[layer.index] = (scheme, prepared)
                setattr(scheme, EXPERTS_KERNEL, None)
        yield held
    finally:
        for scheme, prepared in held.values():
            setattr(scheme, EXPERTS_KERNEL, prepared)


class Built:
    """One rank's forward on gfx942 and what it runs on (``build`` makes it)."""

    def __init__(self, lm, view: weights.Model, widths: tuple, rank: int):
        self.lm, self.model = lm, lm.model
        self.view = view
        self.widths = widths  # the rows the server's steps route here
        # the ones a launch may take; the others' steps run SGLang's own modules
        self.launch_widths = whole_request_widths(widths)
        self.rank = rank
        # segment -> what runs it through a launch's hand-off; the segments not named
        # run SGLang's own modules
        self.launches: dict = {}
        # segment -> SGLang's own modules behind its launch's hand-off
        self.standins = {
            "front": StandInFront(),
            "select": StandInSelect(),
            "core": StandInCore(),
            "ffn": StandInFfn(),
        }
        self.standins[WHOLE] = StandInWhole(self.standins)
        self.standins[ENDS] = StandInEnds(self.standins, self.model)
        # what the launches in use declare against check mode's reference
        # (``Launchable``)
        self.bounds: dict = {}
        self.check = check_enabled()
        # check mode, in a held step: the layers whose routed experts the step took
        # off SGLang's standard path, each with what puts them back on it
        # (``_experts_on_triton_kernels``); empty outside one
        self._held: dict = {}
        # width -> the eager steps checked; whether the step in hand logs only what
        # differs (every step but a width's first few and its every 100th)
        self._checked: dict = {}
        self._quiet = False
        self._in_handoffs = False
        # whether the step in hand is a run before SGLang records it in a CUDA graph,
        # which check mode does not hold (``_warming``)
        self._warm = False
        # the (rows, captured) whose first step this rank has logged
        self._reported: set = set()
        # why no launch serves and every routed step is ``stock`` (``build``), or ""
        self.stock_why = ""

    def stock(self, plan, *args, **kwargs):
        """A routed step where no launch serves (a rank's reason against the
        whole-layer launch at load: ``build`` puts this in ``forward``'s place): the
        model's own forward, called as SGLang calls it."""
        return type(self.lm).forward(self.lm, *args, **kwargs)

    def summary(self) -> str:
        """What the step runs on, for the log."""
        if self.stock_why:
            return (
                "no launch: SGLang's own forward runs every routed step "
                f"({self.stock_why})"
            )
        order = STEP_SEGMENTS[:1] + SEGMENTS + STEP_SEGMENTS[1:]
        own = [s for s in order if s not in self.launches]
        if not self.launches:
            return (
                f"no launch: every segment ({', '.join(own)}) of {LAYERS} layers runs "
                "SGLang's own modules"
            )
        taken = []
        rows = min(self.launch_widths, default=0)
        how = lambda op: (  # noqa: E731
            "a launch"
            if op.is_launch
            else "a launch's hand-off around SGLang's own modules (test hook)"
        )
        # the layers whose core and ffn, and the next layer's front and select, the
        # whole hand-off takes: the four segments' own run the others
        whole = self._whole(rows)
        spans = set()
        if whole is not None:
            spans = {
                layer.index
                for layer in self.view.layers[:-1]
                if whole.covers(layer, rows)
            }
        # ... and, with the step's two ends in the hand-off, the first layer's front
        # and select and the last layer's core and ffn
        ends = whole is not None and getattr(whole, "ends", False)
        end = {True: self.view.layers[0].index, False: self.view.layers[-1].index}
        for segment in order:
            op = self.launches.get(segment)
            if op is None or isinstance(op, InWhole):
                continue
            ahead = segment in ("front", "select")
            layers = sum(
                self._op(segment, layer, rows) is not None
                and layer.index - ahead not in spans
                and not (ends and layer.index == end[ahead])
                for layer in self.view.layers
            )
            taken.append(f"{segment}: {how(op)} in {layers} layers")
        if whole is not None:
            taken.append(
                f"{WHOLE}: {how(whole)} in {len(spans)} layers, from the layer's core "
                "to the next layer's select"
                + (
                    ", and the step's two ends (the embeddings with the first "
                    "layer's front and select; the last layer's core and ffn with "
                    "the final norm)"
                    if ends
                    else ""
                )
            )
            if ends:
                own = ["the logits"]
        elif WHOLE in self.launches:
            taken.append(
                f"{WHOLE}: not in use (a segment runs SGLang's own modules in some "
                "layer)"
            )
        out = f"{'; '.join(taken)}; SGLang's own modules for {', '.join(own) or 'none'}"
        padded = [w for w in self.widths if w not in self.launch_widths]
        if padded:
            out += (
                f"; steps of {padded} rows run SGLang's own modules throughout (a "
                "step of fewer requests pads into their graphs)"
            )
        return out

    def _op(self, segment: str, layer: weights.Layer, rows: int):
        """What runs ``segment`` of ``layer`` through a launch's hand-off in a step of
        ``rows`` rows; None where SGLang's own modules run it."""
        op = self.launches.get(segment)
        if op is None or rows not in self.launch_widths or not op.covers(layer, rows):
            return None
        return op

    def forward(
        self,
        plan,
        input_ids,
        positions,
        forward_batch,
        get_embedding: bool = False,
        pp_proxy_tensors=None,
    ):
        """``MiniMaxM3SparseForConditionalGeneration.forward`` for a routed step."""
        lm = self.lm
        rows = plan.key.rows
        if rows not in self.widths:
            raise RuntimeError(
                f"{NAME}: a step of {rows} rows was routed here, built for "
                f"{list(self.widths)}"
            )
        is_capturing = torch.cuda.is_current_stream_capturing()
        # check mode holds an eager step that SGLang's own forward is a reference for
        self._warm = self.check and not is_capturing and self._warming(rows)
        ref = None
        with ExitStack() as held:
            if self.check and not is_capturing and not self._warm:
                # ... with SGLang's routed experts on the path the launches
                # reproduce, in its own forward and in this one's pass alike
                self._hold_experts(held)
                count = self._checked[rows] = self._checked.get(rows, 0) + 1
                self._quiet = not (count <= CHECK_FIRST or count % CHECK_EVERY == 0)
                self._log_state(rows, forward_batch)
                self._log_sums(rows, input_ids.device)
                ref = self._reference(input_ids, positions, forward_batch)
                handoffs = self._handoffs(plan, input_ids, positions, forward_batch)
                self._blank(rows, forward_batch)
            hidden, aux = self._backbone(plan, input_ids, positions, forward_batch)
            if ref is not None:
                self._log_check(rows, count, (hidden, aux), ref, handoffs)
        self._report(rows, is_capturing)
        if get_embedding:
            return hidden
        return lm.logits_processor(input_ids, hidden, lm.lm_head, forward_batch, aux)

    def _hold_experts(self, held: ExitStack) -> None:
        """Check mode: SGLang's routed experts run on triton_kernels until ``held``
        closes (``_experts_on_triton_kernels``). The rank's first step in which that
        changes a layer says so."""
        self._held = held.enter_context(_experts_on_triton_kernels(self.view.layers))
        held.callback(setattr, self, "_held", {})
        if self._held and "experts" not in self._reported:
            self._reported.add("experts")
            logger.info(
                "monokernel check: rank %d holds SGLang's routed experts to "
                "triton_kernels in the steps it checks (%d layers): this SGLang runs "
                "them in moe.w4a16_experts_gfx942 otherwise, which adds the same "
                "products in another order",
                self.rank,
                len(self._held),
            )

    def _standard_reference(self, layer, attn, residual, forward_batch):
        """Check mode: SGLang's own modules on what a launched FFN segment takes (the
        stand-in, on copies), with the layer's routed experts back on SGLang's
        standard path for the call: the kernel the held step took them off. None
        where the step took nothing off for the layer (a dense layer, an SGLang
        whose standard path is triton_kernels): the reference is then that path's
        own. The call sums across the cards as the stand-in does, so every rank
        makes it or none does: SGLang prepares the kernel on each rank under the
        same conditions, and builds it in each rank's own process. A rank that
        prepared none where the others did (its build failed: SGLang logs that and
        keeps the rank on triton_kernels) would leave them waiting on that sum,
        until the watchdog stops the server."""
        scheme, prepared = self._held.get(layer.index, (None, None))
        if prepared is None:
            return None
        setattr(scheme, EXPERTS_KERNEL, prepared)
        try:
            return self.standins["ffn"](
                layer, attn.clone(), residual.clone(), forward_batch
            )
        finally:
            setattr(scheme, EXPERTS_KERNEL, None)

    def _log_standard(self, layer, rows, out, ref_out, same) -> None:
        """Check mode: a launched FFN's output in a MoE layer against SGLang's
        standard path on the same input, held to what the spec declares of it
        (``STANDARD_PATH_BOUNDS``): outside it a warning, in every step. ``same``:
        the rows the launch routed as SGLang did (``_log_ffn``), or None where that
        is every row; the others differ by construction, and have their warning."""
        if same is not None:
            out, ref_out = out[same], ref_out[same]
        within = out.shape[0] == 0 or _within(
            STANDARD_PATH_BOUNDS, "ffn", "out", out, ref_out
        )
        level = self._level(within)
        if level is None:
            return
        _log_checked(
            level,
            "rank %d, layer %d ffn, %d rows, against SGLang's standard path: out %s",
            self.rank,
            layer.index,
            rows,
            "not compared (no row has SGLang's experts)"
            if out.shape[0] == 0
            else _against(out, ref_out),
        )

    def _warming(self, rows: int) -> bool:
        """Check mode: whether this is a run SGLang makes of the step before it
        records it in a CUDA graph (``_warming_up``): such a run is not held to
        SGLang's own forward, and a width's first one says so."""
        try:
            warming = _warming_up()
        except Exception:  # a test hook's read of SGLang's state must not stop a step
            warming = False
        if warming and (rows, "warming") not in self._reported:
            self._reported.add((rows, "warming"))
            logger.info(
                "monokernel check: rank %d does not hold the runs before a CUDA graph "
                "of %d rows is recorded to SGLang's own forward: its custom "
                "all-reduce returns zeros there",
                self.rank,
                rows,
            )
        return warming

    def _blank(self, rows: int, forward_batch) -> None:
        """Check mode, before the pass the step returns: the step's rows of the caches
        a front launch writes are blanked. SGLang's own forward and the hand-off
        passes have written them by then, with the values a launch is held to: a
        launch that left a row unwritten, or wrote another slot, would show those
        where check mode reads back the rows it wrote (``written``). The pass
        writes every one of them again before a segment reads it."""
        front = self.launches.get("front")
        blank = getattr(front, "blank", None)
        if blank is None:  # no front launch: no line holds a launch's cache rows
            return
        for layer in self.view.layers:
            if self._op("front", layer, rows) is not None:
                blank(layer, forward_batch)

    def _backbone(self, plan, input_ids, positions, forward_batch):
        """``MiniMaxM3Model.forward`` on the embeddings ``prepare_mm_inputs`` makes
        for a step without multimodal inputs; returns the normed hidden states and
        the captured ones (None without any)."""
        from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
        from sglang.srt.layers.layer_boundary.residual.batch import final_norm, start

        m = self.model
        aux = AuxHiddenStateList()
        # the DSpark draft reads the last layer's updated residual
        capture = aux.capture if m.end_layer in m.layers_to_capture else None
        whole = self._whole(plan.key.rows)
        if whole is not None and getattr(whole, "ends", False):
            # the step's two ends are the hand-off's too
            start(forward_batch)
            hidden = self._layers_ends(
                whole, plan, input_ids, positions, forward_batch, aux, capture
            )
            return self._own(hidden, whole), self._captured(aux, whole)
        hidden = self._entry(input_ids, forward_batch)
        start(forward_batch)
        if whole is None:
            for layer in self.view.layers:
                hidden = self._layer(layer, plan, positions, hidden, forward_batch, aux)
        else:
            hidden = self._layers_whole(
                whole, plan, positions, hidden, forward_batch, aux
            )
        hidden = final_norm(
            hidden,
            forward_batch,
            m.norm,
            finalize_norm=m.finalize_norm,
            capture=capture,
            skip_empty=True,
        )
        return hidden, self._captured(aux, whole)

    @staticmethod
    def _captured(aux, whole):
        """The step's captured hidden states as the logits processor takes them
        (None without any). SGLang concatenates two or more, which copies them,
        and hands a lone one on as it is (``pack_aux_hidden_states``): a lone one
        that may be a launch's buffer (``KEEPS``), which the width's next step
        writes again, is copied here, as SGLang's own capture copies it."""
        if not len(aux):
            return None
        if len(aux) == 1 and getattr(whole, "KEEPS", False):
            aux[0] = aux[0].clone()
        return aux

    @staticmethod
    def _own(hidden, whole):
        """The normed hidden states of a step whose last layer and final norm are
        the hand-off's, as the step returns them. SGLang's final norm returns a
        tensor of the step's own, which the logits processor may hand on (the last
        hidden states); a launch's are in its buffer (``KEEPS``), which the width's
        next step writes again, and leave the step as a copy. Not while a CUDA graph
        is captured: every tensor of the step is then the graph's static storage,
        which its next replay writes again as the launch writes its buffer."""
        if getattr(whole, "KEEPS", False) and not (
            torch.cuda.is_current_stream_capturing()
        ):
            return hidden.clone()
        return hidden

    def _entry(self, input_ids, forward_batch):
        """The step's embeddings, summed over the cards, in the batch's buffer where
        it has one (a CUDA graph's)."""
        embeds = self.model.embed_tokens(input_ids)
        if forward_batch.input_embeds is not None:
            forward_batch.input_embeds.copy_(embeds)
            embeds = forward_batch.input_embeds
        return embeds

    @staticmethod
    def _capture(layer: weights.Layer, aux):
        """Where the draft reads the residual entering the layer: the step's
        captured hidden states; None for a layer it does not read."""
        return aux if getattr(layer.module, "_is_layer_to_capture", False) else None

    def _whole(self, rows: int):
        """What runs a layer's core and ffn and the next layer's front and select as
        one hand-off in a step of ``rows`` rows; None where the layers run a segment
        at a time: without it, or where one of the four segments runs SGLang's own
        modules in some layer."""
        op = self.launches.get(WHOLE)
        if op is None or rows not in self.launch_widths:
            return None
        for layer in self.view.layers:
            if any(self._op(segment, layer, rows) is None for segment in SEGMENTS):
                return None
        return op

    def _layers_whole(self, whole, plan, positions, hidden, forward_batch, aux):
        """The step's layers with the whole hand-off: the first layer's front and
        select through their own hand-offs, then from each layer's core to the next
        layer's select as one (the four segments' own hand-offs one after another
        where ``whole`` does not take the layer), and the last layer's core and
        ffn. The segments run in the model's order: only their grouping differs."""
        rows = plan.key.rows
        layers = self.view.layers
        first, last = layers[0], layers[-1]
        entry = getattr(whole, "entry", None)
        if entry is not None:
            # a launch reads the residual before the first layer's attention, the
            # embeddings, in a buffer of its own
            hidden = entry(rows, hidden)
        state = self._front_handoff(
            self._op("front", first, rows),
            first,
            positions,
            hidden,
            forward_batch,
            self._capture(first, aux),
        )
        blocks = self._selected(
            self._op("select", first, rows), first, state, forward_batch
        )
        state, blocks = self._between(
            whole, rows, state, blocks, positions, forward_batch, aux
        )
        attn = self._core_rows(
            self._op("core", last, rows), last, state, blocks, forward_batch
        )
        return self._ffn_handoff(self._op("ffn", last, rows), last, attn, forward_batch)

    def _between(self, whole, rows, state, blocks, positions, forward_batch, aux):
        """From the first layer's core to the last layer's select: a whole hand-off a
        layer (the four segments' own where ``whole`` does not take the layer).
        Returns the last layer's prepared state and its blocks."""
        layers = self.view.layers
        for layer, after in zip(layers, layers[1:]):
            step = (layer, after, state, blocks, positions, forward_batch)
            capture = self._capture(after, aux)
            if whole.covers(layer, rows):
                state, blocks = self._whole_handoff(whole, *step, capture)
            else:
                state, blocks = self._four(*step, capture)
        return state, blocks

    def _layers_ends(
        self, whole, plan, input_ids, positions, forward_batch, aux, capture
    ):
        """The whole step where its two ends are the hand-off's too: the entry (the
        embeddings, the first layer's front and its select), a whole hand-off a
        layer, and the last layer's core and FFN with the model's norm. Returns the
        normed hidden states; ``capture``: where the draft reads the last layer's
        updated residual."""
        rows = plan.key.rows
        layers = self.view.layers
        state, blocks = self._first_handoff(
            whole,
            layers[0],
            input_ids,
            positions,
            forward_batch,
            self._capture(layers[0], aux),
        )
        state, blocks = self._between(
            whole, rows, state, blocks, positions, forward_batch, aux
        )
        return self._last_handoff(
            whole, layers[-1], state, blocks, forward_batch, capture
        )

    def _first_handoff(
        self, whole, first, input_ids, positions, forward_batch, capture
    ):
        """The step's entry as a launch takes it: from the tokens to the first
        layer's prepared state and its blocks. The embeddings are the stream's
        residual (and in the batch's buffer where it has one, a CUDA graph's, as the
        model's entry leaves them), and the first layer's caches are written.

        Check mode holds a launch to SGLang's own embedding followed by the first
        layer's front and select launches, each of which it holds to SGLang's own."""
        from sglang.srt.layers.layer_boundary.residual.batch import stream_of

        stream = stream_of(forward_batch)
        rows = input_ids.shape[0]
        q, blocks, residual, idx_q = whole.first(
            first, input_ids, positions, forward_batch
        )
        if self._checks(whole):
            front = self._op("front", first, rows)
            # copies: the front launch writes the same cache rows
            got = [t.clone() for t in (residual, q, blocks)]
            got += front.written(first, forward_batch)
            theirs = self._front_handoff(
                front,
                first,
                positions,
                self.model.embed_tokens(input_ids),
                forward_batch,
                None,
            )
            their_blocks = self._selected(
                self._op("select", first, rows), first, theirs, forward_batch
            )
            ref = [stream.residual, theirs[2][0], their_blocks]
            ref += front.written(first, forward_batch)
            names = ("embeddings", "q", "blocks", "K", "V", "index K")
            self._log_segment(
                "entry",
                first,
                rows,
                names,
                got,
                ref,
                "SGLang's embedding and the first layer's front and select launches",
            )
            idx_q = theirs[2][3]
        if forward_batch.input_embeds is not None:
            forward_batch.input_embeds.copy_(residual)
        stream.write(residual)
        if capture is not None:
            # (a launch's embeddings are in a buffer no other launch writes)
            capture.capture(residual, owned=getattr(whole, "KEEPS", False))
        return _prepared(first, q, idx_q, forward_batch), blocks

    def _last_handoff(self, whole, last, state, blocks, forward_batch, capture):
        """The last layer's core and FFN and the model's norm as a launch takes them:
        from the layer's q and blocks and the stream's residual to the normed hidden
        states, with what SGLang's final norm does beside the norm: the stream is
        cleared, and the draft's capture gets the updated residual.

        Check mode holds a launch to the layer's core and FFN launches followed by
        SGLang's final norm."""
        from sglang.srt.layers.layer_boundary.residual.batch import (
            clear,
            final_norm,
            stream_of,
        )

        stream = stream_of(forward_batch)
        rows = blocks.shape[0]
        hidden, residual = whole.last(
            last, state[2][0], blocks, state, stream.residual, forward_batch
        )
        if self._checks(whole):
            got = [hidden.clone(), residual.clone()]
            attn = self._core_rows(
                self._op("core", last, rows), last, state, blocks, forward_batch
            )
            theirs = self._ffn_handoff(
                self._op("ffn", last, rows), last, attn, forward_batch
            )
            kept, m = [], self.model
            normed = final_norm(
                theirs,
                forward_batch,
                m.norm,
                finalize_norm=m.finalize_norm,
                capture=kept.append,
                skip_empty=True,
            )
            self._log_segment(
                "tail",
                last,
                rows,
                ("hidden", "residual"),
                got,
                [normed, kept[0]],
                "the layer's core and ffn launches and SGLang's final norm",
            )
        # the terminal consumer owns the pair now, as after SGLang's final norm
        clear(forward_batch)
        if capture is not None:
            # (a launch's updated residual is in a buffer no other launch writes)
            capture(residual, owned=getattr(whole, "KEEPS", False))
        return hidden

    def _four(self, layer, after, state, blocks, positions, forward_batch, capture):
        """From ``layer``'s core to the next layer's select through the four
        segments' own hand-offs: what the whole hand-off takes and returns (the next
        layer's prepared state and blocks), with the residual in the stream."""
        rows = blocks.shape[0]
        attn = self._core_rows(
            self._op("core", layer, rows), layer, state, blocks, forward_batch
        )
        hidden = self._ffn_handoff(
            self._op("ffn", layer, rows), layer, attn, forward_batch
        )
        state = self._front_handoff(
            self._op("front", after, rows),
            after,
            positions,
            hidden,
            forward_batch,
            capture,
        )
        return state, self._selected(
            self._op("select", after, rows), after, state, forward_batch
        )

    def _whole_handoff(
        self, whole, layer, after, state, blocks, positions, forward_batch, capture
    ):
        """From ``layer``'s core to the next layer's select as a launch takes it:
        from the layer's q and blocks and the stream's residual to the next layer's
        q and blocks and the residual after its front's add, which goes to the
        stream (and to the draft's capture where the next layer is captured), with
        the next layer's caches written. Returns the next layer's prepared state and
        its blocks.

        Check mode holds a launch to the four segments' launches run one after
        another on the same input, each of which it holds to SGLang's own as in a
        step of four launches a layer: the launch's outputs and the cache rows it
        wrote are theirs bit for bit, or the layer is a warning."""
        from sglang.srt.layers.layer_boundary.residual.batch import stream_of

        stream = stream_of(forward_batch)
        rows = blocks.shape[0]
        q, blocks_after, residual, idx_q = whole(
            layer,
            after,
            state[2][0],
            blocks,
            state,
            stream.residual,
            positions,
            forward_batch,
        )
        if self._checks(whole):
            front = self._op("front", after, rows)
            # copies: the four launches write the same cache rows
            got = [t.clone() for t in (residual, q, blocks_after)]
            got += front.written(after, forward_batch)
            theirs, their_blocks = self._four(
                layer, after, state, blocks, positions, forward_batch, None
            )
            ref = [stream.residual, theirs[2][0], their_blocks]
            ref += front.written(after, forward_batch)
            names = ("residual", "q", "blocks", "K", "V", "index K")
            self._log_segment(
                WHOLE, layer, rows, names, got, ref, "the four launches' of their own"
            )
            # the step goes on with the launch's; the next core's reference reads
            # the index q the launch hands on none of
            idx_q = theirs[2][3]
        stream.write(residual)
        if capture is not None:
            # the draft reads the residual entering the next layer: a launch's is in
            # a buffer no other launch of the step writes and is taken as it is (the
            # step's captured states are copied when they are packed: ``_captured``),
            # a hand-off's is SGLang's own and is copied as SGLang copies it
            capture.capture(residual, owned=getattr(whole, "KEEPS", False))
        return _prepared(after, q, idx_q, forward_batch), blocks_after

    def _layer(self, layer: weights.Layer, plan, positions, hidden, forward_batch, aux):
        """``MiniMaxM3DecoderLayer.forward``, a segment at a time."""
        capture = self._capture(layer, aux)
        front = self._op("front", layer, plan.key.rows)
        if front is None:
            state = self._front(layer, positions, hidden, forward_batch, capture)
        else:
            state = self._front_handoff(
                front, layer, positions, hidden, forward_batch, capture
            )
        ffn = self._op("ffn", layer, plan.key.rows)
        select = self._op("select", layer, plan.key.rows)
        core = self._op("core", layer, plan.key.rows)
        if ffn is None:
            projected = self._attend(select, core, layer, state, forward_batch)
            return self._ffn(layer, projected, forward_batch)
        with _o_proj_input(layer.module.self_attn.o_proj):
            attn = self._attend(select, core, layer, state, forward_batch)
        return self._ffn_handoff(ffn, layer, attn, forward_batch)

    def _front(self, layer: weights.Layer, positions, hidden, forward_batch, capture):
        """SGLang's front: the attention's prepared state (q, k, v, index q, index k,
        with K, V and the index keys already in the caches)."""
        module = layer.module
        x = module.attn_boundary.prepare(
            hidden, forward_batch, capture_gathered=capture
        )
        return module.self_attn.forward_prepare(
            positions=positions, hidden_states=x, forward_batch=forward_batch
        )

    def _attn(self, layer: weights.Layer, state):
        """SGLang's block selection, sparse attention and merge, with its o_proj:
        this rank's partial attention output."""
        return layer.module.self_attn.forward_core(state)

    def _attend(self, select, core, layer: weights.Layer, state, forward_batch):
        """The select and core segments: SGLang's attention, taking its blocks from a
        select launch where the layer has one; or a core launch on the blocks."""
        if core is not None:
            return self._core_handoff(select, core, layer, state, forward_batch)
        if select is None:
            return self._attn(layer, state)
        return self._select_handoff(select, layer, state, forward_batch)

    def _selected(self, select, layer: weights.Layer, state, forward_batch):
        """A select launch's blocks for the layer's state (check mode holds them to
        SGLang's own)."""
        idx_q = state[2][3]
        ref = None
        if self._checks(select):
            ref = self.standins["select"](layer, idx_q, state, forward_batch).clone()
        blocks = select(layer, idx_q, state, forward_batch)
        if ref is not None:
            rows = idx_q.shape[0]
            self._log_segment("select", layer, rows, ("blocks",), (blocks,), (ref,))
        return blocks

    def _select_handoff(self, select, layer: weights.Layer, state, forward_batch):
        """The block selection as a launch takes it: from the step's index q to every
        row's blocks, which SGLang's attention takes in place of its own scoring."""
        blocks = self._selected(select, layer, state, forward_batch)
        with _blocks(given=blocks.view(1, *blocks.shape)):
            return self._attn(layer, state)

    def _core_handoff(self, select, core, layer: weights.Layer, state, forward_batch):
        """The sparse attention as a launch takes it: from the step's q and every
        row's blocks (the select launch's, or SGLang's own) to this rank's attention
        rows, which go on as ``forward_core`` hands its attention's: to o_proj (its
        input itself where the FFN segment applies o_proj)."""
        if select is None:
            blocks = self.standins["select"](layer, state[2][3], state, forward_batch)
        else:
            blocks = self._selected(select, layer, state, forward_batch)
        rows = self._core_rows(core, layer, state, blocks, forward_batch)
        output, _ = layer.module.self_attn.o_proj(rows)
        return output

    def _core_rows(self, core, layer: weights.Layer, state, blocks, forward_batch):
        """A core launch's attention rows for the layer's state and blocks, o_proj's
        input (check mode holds them to SGLang's own)."""
        q = state[2][0]
        ref = None
        if self._checks(core):
            ref = self.standins["core"](layer, q, blocks, state, forward_batch).clone()
        rows = core(layer, q, blocks, state, forward_batch)
        if ref is not None:
            self._log_segment("core", layer, q.shape[0], ("out",), (rows,), (ref,))
        return rows

    def _ffn(self, layer: weights.Layer, projected, forward_batch):
        """SGLang's attention seam and FFN on o_proj's output; hands on the FFN's
        output as SGLang does, its inter-card sum still owed."""
        module = layer.module
        x = module.attn_boundary.finish(projected, forward_batch)
        x = module.ffn_boundary.prepare(x, forward_batch)
        with module.ffn_boundary.exit(forward_batch) as ffn_exit:
            x = module.mlp(x, forward_batch=forward_batch)
        return ffn_exit.finish(x)

    def _front_handoff(
        self, front, layer: weights.Layer, positions, hidden, forward_batch, capture
    ):
        """The front segment as a launch takes it: from the previous output (its sum
        completed here where SGLang's FFN left it owed) and the stream's residual to
        the residual after the add and the attention's q and index q; returns the
        attention's prepared state as SGLang's front does."""
        from sglang.srt.layers.layer_boundary.residual.batch import stream_of

        stream = stream_of(forward_batch)
        value, residual = stream.export(hidden)
        ref = None
        if self._checks(front):
            # SGLang's own first, on copies: it writes the step's cache rows, which
            # the launch then writes again
            ref = self.standins["front"](
                layer,
                value.clone(),
                None if residual is None else residual.clone(),
                positions,
                forward_batch,
            )
            ref = [t.clone() for t in ref] + front.written(layer, forward_batch)
        residual, q, idx_q = front(layer, value, residual, positions, forward_batch)
        if ref is not None:
            got = [residual, q, idx_q] + front.written(layer, forward_batch)
            names = ("residual", "q", "index q", "K", "V", "index K")
            self._log_segment("front", layer, value.shape[0], names, got, ref)
        stream.write(residual)
        if capture is not None:
            # the draft reads the residual entering the layer; the buffer is reused
            capture.capture(residual)
        # the caches hold the step's K, V and index keys: the attention stores none
        return _prepared(layer, q, idx_q, forward_batch)

    def _ffn_handoff(self, ffn, layer: weights.Layer, attn, forward_batch):
        """The FFN segment as a launch takes it: from this rank's attention rows and
        the stream's residual to the FFN's complete output and the residual after
        the attention, which go back to the stream for the next front."""
        from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
        from sglang.srt.layers.layer_boundary.residual.batch import stream_of

        stream = stream_of(forward_batch)
        ref = routed = standard = None
        if self._checks(ffn):
            # SGLang's own on copies: its add and norm may write the residual in place
            ref, routed, mid = self._ffn_reference(
                layer, attn.clone(), stream.residual.clone(), forward_batch
            )
            # ... and once more with the layer's routed experts on SGLang's standard
            # path, where the step took them off it
            standard = self._standard_reference(
                layer, attn, stream.residual, forward_batch
            )
        out, residual = ffn(layer, attn, stream.residual, forward_batch)
        if ref is not None:
            got = (out, residual)
            same = self._log_ffn(ffn, layer, attn.shape[0], got, ref, routed, mid)
            if standard is not None:
                self._log_standard(layer, attn.shape[0], out, standard[0], same)
        # the output's sum is complete: the next front adds it and norms
        stream.write(residual)
        return stream.record(out, PLAIN_ADD)

    def _ffn_reference(self, layer: weights.Layer, attn, residual, forward_batch):
        """Check mode's reference of a launched FFN segment: SGLang's own modules on
        what the launch takes (the stand-in), and what the layer's router made of the
        rows on the way: (their expert ids in rank order [rows, 4], their weights,
        the scores before the gate [rows, 128] or None), or None where its top-k
        handed on no picks; and its shared expert's SwiGLU output [rows, 768], or
        None where that was not seen."""
        seen: dict = {}
        mlp = layer.module.mlp
        topk = getattr(mlp, "topk", None)
        with ExitStack() as taps:
            shared = getattr(mlp, "shared_experts", None)
            if shared is not None:
                # the activation the model runs: its fused one where that takes the
                # rows (it returns None where it does not), else ``act_fn``
                mid = lambda out: out is not None and seen.update(mid=out.clone())  # noqa: E731
                if getattr(shared, "_swiglu_oai_mxfp8", None) is not None:
                    taps.enter_context(_tapped(shared, "_swiglu_oai_mxfp8", mid))
                act = getattr(shared, "act_fn", None)
                if isinstance(act, torch.nn.Module):
                    taps.enter_context(_tapped(act, "forward", mid))
                elif act is not None:
                    taps.enter_context(_tapped(shared, "act_fn", mid))
            if topk is not None:
                if hasattr(mlp, "_compute_router_logits"):
                    scores = lambda out: seen.update(scores=out.clone())  # noqa: E731
                    taps.enter_context(_tapped(mlp, "_compute_router_logits", scores))
                picks = lambda out: seen.update(picks=_routed(out))  # noqa: E731
                taps.enter_context(_tapped(topk, "forward", picks))
            ref = self.standins["ffn"](layer, attn, residual, forward_batch)
        picks = seen.get("picks")
        routed = None if picks is None else (*picks, seen.get("scores"))
        return ref, routed, seen.get("mid")

    def _log_ffn(self, launch, layer, rows, got, ref, routed, mid=None):
        """Check mode: a launched FFN segment against SGLang's own on the same input,
        as ``_log_segment``, its routing first (``routed``: SGLang's, from
        ``_ffn_reference``): the experts, their order and their weights are SGLang's
        bit for bit, or the layer is a warning, in every step. A row routed to other
        experts than SGLang's, or to the same in another order, differs by
        construction: it is counted and named, and the output is held to what the
        segment declares on the other rows. Returns those rows as a mask [rows], or
        None where they are every row."""
        (out, residual), (ref_out, ref_residual) = got, ref
        mine = launch.picked(rows) if hasattr(launch, "picked") else None
        same, experts, exact = None, None, True
        if mine is not None and routed is None:
            experts = "not held to SGLang's, whose router handed on none"
            if "picks" not in self._reported:
                self._reported.add("picks")
                logger.warning(
                    "monokernel check: rank %d could not read the experts SGLang's "
                    "router picks (layer %d): the launch's rows are held to its "
                    "bounds, not their routing",
                    self.rank,
                    layer.index,
                )
        elif mine is not None:
            bias = getattr(layer.ffn, "router_bias", None)
            step = self._checked.get(rows)
            same, experts, exact = _experts(mine, routed[:2], routed[2], bias, step)
        alike = same is None or bool(same.all())
        kept = None if alike else same
        if not alike:
            out, ref_out = out[same], ref_out[same]
        within = _within(self.bounds, "ffn", "residual", residual, ref_residual) and (
            out.shape[0] == 0 or _within(self.bounds, "ffn", "out", out, ref_out)
        )
        # the shared expert, where it is a stage of the launch: its SwiGLU output is
        # SGLang's bit for bit, whatever the rows' routing
        smid = launch.shared_mid(rows) if hasattr(launch, "shared_mid") else None
        if smid is not None and mid is None:
            smid = None
            if "smid" not in self._reported:
                self._reported.add("smid")
                logger.warning(
                    "monokernel check: rank %d could not read the SwiGLU output of "
                    "SGLang's shared expert (layer %d): the launch's is not held to "
                    "it",
                    self.rank,
                    layer.index,
                )
        elif smid is not None:
            within = within and _same_bytes(smid, mid)
        # of an output that is not SGLang's, a row at a time: a layer's distance
        # hides one row's among the others'
        rels = None
        if (
            out.shape[0]
            and out.shape == ref_out.shape
            and not _same_bytes(out, ref_out)
        ):
            g, r, _, _ = _finite(out, ref_out)
            rels = (g - r).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-30)
        # the routing is SGLang's to the weights' bits, or the layer is a warning
        level = self._level(within and alike and exact)
        if level is None:
            return kept
        parts = [] if experts is None else [f"experts {experts}"]
        if smid is not None:
            parts.append(f"smid {_against(smid, mid)}")
        if out.shape[0] == 0:
            parts.append("out not compared (no row has SGLang's experts)")
        elif alike:
            parts.append(f"out {_against(out, ref_out)}")
        else:
            parts.append(
                f"out {_against(out, ref_out)} (the {out.shape[0]} rows with "
                "SGLang's experts)"
            )
        if rels is not None:
            parts.append(f"rows rel [{', '.join(f'{v:.3g}' for v in rels.tolist())}]")
        parts.append(f"residual {_against(residual, ref_residual)}")
        _log_checked(
            level,
            "rank %d, layer %d ffn, %d rows: %s",
            self.rank,
            layer.index,
            rows,
            "; ".join(parts),
        )
        return kept

    def _level(self, within: bool):
        """The level a checked segment's line is logged at: a warning, in every step,
        where the segment is outside what it declares; None (not logged) in a quiet
        step otherwise."""
        if not within:
            return logging.WARNING
        return None if self._quiet else logging.INFO

    def _checks(self, op) -> bool:
        """Whether check mode holds this segment's launch to SGLang's own modules
        here: a real launch, in an eager step's own pass (not in the passes that run
        the other segments' hand-offs, and not in a run before a CUDA graph is
        recorded)."""
        return (
            self.check
            and not self._warm
            and op.is_launch
            and not self._in_handoffs
            and not torch.cuda.is_current_stream_capturing()
        )

    def _log_segment(self, segment, layer, rows, names, got, ref, whose="") -> None:
        """Check mode: a launched segment's outputs against SGLang's own on the same
        input (or ``whose``, where the line names another reference). An output
        outside what the segment declares (``self.bounds``; its bits, where it
        declares nothing) is a warning, every step; the rest is logged in the steps
        that are not quiet."""
        within = all(
            _within(self.bounds, segment, name, g, r)
            for name, g, r in zip(names, got, ref)
        )
        level = self._level(within)
        if level is None:
            return
        against = [_against(g, r) for g, r in zip(got, ref)]
        _log_checked(
            level,
            "rank %d, layer %d %s, %d rows: %s%s",
            self.rank,
            layer.index,
            segment,
            rows,
            "; ".join(f"{name} {a}" for name, a in zip(names, against)),
            f" (against {whose})" if whose else "",
        )

    def _report(self, rows: int, is_capturing: bool) -> None:
        """Log that a step ran here on this rank: the first one of each width, eager
        and captured in a CUDA graph."""
        how = (rows, is_capturing)
        if how in self._reported:
            return
        self._reported.add(how)
        logger.info(
            "%s: rank %d ran a step of %d rows (%s): %s",
            NAME,
            self.rank,
            rows,
            "captured in a CUDA graph" if is_capturing else "eager",
            self.summary(),
        )

    def _log_sums(self, rows: int, device) -> None:
        """Check mode: every rank logs, at the first eager step of each width, how
        SGLang runs the layer boundaries' inter-card sums for the step's rows."""
        how = (rows, "sums")
        if how in self._reported:
            return
        self._reported.add(how)
        try:
            shape = (rows, weights.HIDDEN)
            lines = _sums(torch.empty(shape, dtype=torch.bfloat16, device=device))
        except Exception as e:  # the log of a test hook must not stop a step
            lines = [f"all-reduce: could not be read: {type(e).__name__}: {e}"]
        for line in lines:
            logger.info("monokernel check: rank %d %s", self.rank, line)

    def _log_state(self, rows: int, forward_batch) -> None:
        """Check mode: rank 0 logs the state of the first eager step of each width."""
        how = (rows, "state")
        if self.rank != 0 or how in self._reported:
            return
        self._reported.add(how)
        try:
            lines = _step_state(forward_batch)
        except Exception as e:  # the log of a test hook must not stop a step
            lines = [f"could not be read: {type(e).__name__}: {e}"]
        for line in lines:
            logger.info("monokernel check, step of %d rows: %s", rows, line)

    def _reference(self, input_ids, positions, forward_batch):
        """Check mode: SGLang's own forward up to the logits on the step's batch,
        twice. It writes the cache slots this forward's walk writes again."""
        from sglang.srt.managers.mm_utils import general_mm_embed_routine

        runs = []
        for _ in range(2):
            out = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.model,
                multimodal_model=self.lm,
                positions=positions,
                pp_proxy_tensors=None,
            )
            hidden, aux = out if isinstance(out, tuple) else (out, None)
            # the next run may reuse the storage
            runs.append((hidden.clone(), [a.clone() for a in aux or ()]))
        return runs

    def _handoffs(self, plan, input_ids, positions, forward_batch) -> dict:
        """Check mode: the step's hidden states once more for each of
        ``HANDOFF_RUNS`` whose segments run SGLang's own modules in this forward,
        through the launches' hand-offs around those modules."""
        runs = {}
        in_use = self.launches
        if plan.key.rows not in self.launch_widths:
            return runs  # the width takes no launch: the hand-offs are not its path
        for segments in HANDOFF_RUNS:
            if any(segment in in_use for segment in segments):
                continue
            name = " + ".join(segments)
            # (the hand-off over the step's ends too is the whole hand-off's place)
            self.launches = {
                **in_use,
                **{WHOLE if s == ENDS else s: self.standins[s] for s in segments},
            }
            self._in_handoffs = True
            try:
                hidden, aux = self._backbone(plan, input_ids, positions, forward_batch)
            except Exception as e:  # a test hook's extra pass must not stop a step
                logger.warning(
                    "monokernel check: rank %d, step of %d rows, hand-off %s around "
                    "SGLang's own modules: could not run: %s: %s",
                    self.rank,
                    plan.key.rows,
                    name,
                    type(e).__name__,
                    e,
                )
                continue
            finally:
                self.launches, self._in_handoffs = in_use, False
            runs[name] = [hidden.clone()] + [a.clone() for a in aux or ()]
        return runs

    def _log_check(self, rows: int, count: int, got, ref, handoffs: dict) -> None:
        """Log this forward's hidden states against SGLang's own (``ref``: its two
        runs) in the width's ``count``-th checked step: every difference, and the
        width's first few steps and its every 100th without. Then each hand-off's
        (``handoffs``), likewise: against SGLang's own, or, where a launch in use
        declares a bound, against this forward's own pass (a hand-off around
        SGLang's modules changes nothing of the step it is taken in)."""
        hidden, aux = got
        names = ["hidden"] + [f"captured {i}" for i in range(len(aux or ()))]
        mine = [hidden] + list(aux or ())
        first, second = ([h] + a for h, a in ref)
        repeats = len(first) == len(second) and all(
            _same_bytes(a, b) for a, b in zip(first, second)
        )

        def against(theirs: list, base: list) -> list:
            if len(theirs) != len(base):
                return [f"{len(theirs) - 1} captured against {len(base) - 1}"]
            return [
                f"{name}: {_difference(a, b)}"
                for name, a, b in zip(names, theirs, base)
                if not _same_bytes(a, b)
            ]

        differ = against(mine, second)
        quiet = self._quiet
        base, whose = (
            (mine, "this forward's own") if self.bounds else (second, "SGLang's")
        )
        for segment, theirs in handoffs.items():
            off = against(theirs, base)
            if off:
                _log_checked(
                    logging.WARNING,
                    "rank %d, step %d of %d rows, hand-off %s around SGLang's own "
                    "modules: %s",
                    self.rank,
                    count,
                    rows,
                    segment,
                    "; ".join(off),
                )
            elif not quiet:
                logger.info(
                    "monokernel check: rank %d, step %d of %d rows, hand-off %s "
                    "around SGLang's own modules: bit for bit %s",
                    self.rank,
                    count,
                    rows,
                    segment,
                    whose,
                )
        # a launch that declares a bound need not be bitwise: its own lines say how
        # far each layer's is
        if differ and repeats and self.bounds:
            logger.info(
                "monokernel check: rank %d, step %d of %d rows, with launches: %s",
                self.rank,
                count,
                rows,
                "; ".join(differ),
            )
        elif differ or not repeats:
            # (a reference that does not repeat itself holds the step to nothing)
            _log_checked(
                logging.WARNING,
                "rank %d, step %d of %d rows: %s; SGLang's own forward %s",
                self.rank,
                count,
                rows,
                "; ".join(differ) or "bit for bit SGLang's",
                "repeats itself bit for bit" if repeats else "does NOT repeat itself",
            )
        elif not quiet:
            logger.info(
                "monokernel check: rank %d, step %d of %d rows: the hidden states "
                "and %d captured are SGLang's bit for bit, and SGLang's own forward "
                "repeats itself",
                self.rank,
                count,
                rows,
                len(mine) - 1,
            )


def _every_rank(mine) -> list:
    """What every rank holds of ``mine`` (a picklable value), in rank order: exchanged
    over the TP group's CPU group, at the same point of every rank's build."""
    import torch.distributed as dist
    from sglang.srt.distributed import get_tp_group

    got = [None] * TP
    dist.all_gather_object(got, mine, group=get_tp_group().cpu_group)
    return got


def _stays(segment: str, op, rank: int) -> bool:
    """Whether a launch built at load serves. A launch may check itself against
    SGLang's own ops at load (``selfcheck()``: this rank's reasons against it, none
    where it agrees); the ranks decide alike, before any of them runs a step: one
    rank's reason is every rank's, and every rank says whose it is and why.

    A rank's probe launches wait on the other ranks', within the launch's deadline:
    no rank starts them before every rank has built the launch."""
    check = getattr(op, "selfcheck", None)
    if check is None:
        return True
    _every_rank(segment)  # every rank is here: the probe launches start together
    reasons = [
        f"rank {r}: {reason}"
        for r, mine in enumerate(_every_rank(list(check())))
        for reason in mine
    ]
    if not reasons:
        logger.info(
            "%s: rank %d: the %s launch is SGLang's own ops on its probe steps on "
            "every rank",
            NAME,
            rank,
            segment,
        )
        return True
    logger.warning(
        "%s: rank %d does not run the %s launch: %s",
        NAME,
        rank,
        segment,
        "; ".join(reasons),
    )
    return False


def _salts(launches: dict) -> None:
    """Hold the launches whose epoch the forward steps to what tells their flags
    apart: no two launches of a step take the same salt on the same scratch."""
    taken: dict = {}
    for segment, op in launches.items():
        for where in getattr(op, "salted", list)():
            if where in taken:
                raise RuntimeError(
                    f"{NAME}: two launches of a step would take salt {where[1]} on "
                    f"one scratch ({taken[where]}, {segment})"
                )
            taken[where] = segment


def build(lm, hf_config, ctx) -> Built:
    """The spec's ``build`` on gfx942: this rank's view of the weights, the launches
    of the segments that run as one, compiled for every width they take, and the
    forward over them."""
    from sglang.srt.distributed import get_tp_group

    rank = get_tp_group().rank_in_group
    # SGLang's RoPE tables as long as SGLang serves with, before the view takes one
    weights.settle_rope(lm)
    built = Built(lm, weights.model_view(lm), tuple(ctx.widths), rank)
    launched = launchables(built.check)
    refused = []
    for segment, launchable in launched.items():
        if refused:
            break  # nothing built after it would serve
        start, compiled = time.perf_counter(), _COMPILED[0]
        op = launchable.make(built, ctx)
        if _stays(segment, op, rank):
            built.launches[segment] = op
            built.bounds.update(launchable.bounds)
        else:
            refused.append(segment)
        epoch = getattr(op, "EPOCH", None)  # how its waits tell two launches apart
        logger.info(
            "%s: rank %d built the %s launch in %.1f s (%.1f s of it compiling and "
            "checking its kernels): %s%s",
            NAME,
            rank,
            segment,
            time.perf_counter() - start,
            _COMPILED[0] - compiled,
            op.describe(),
            f"; {epoch}" if epoch else "",
        )
    whole = built.launches.get(WHOLE)
    if refused:
        # a rank's reason against a launch (``_stays``): no rank runs any, and
        # every routed step is the model's own forward. No step mixes launches
        # with SGLang's own modules
        built.launches, built.bounds = {}, {}
        built.stock_why = (
            f"a rank's reason against the {', '.join(refused)} launch at load"
        )
        built.forward = built.stock
        logger.warning(
            "%s: rank %d runs no launch: SGLang's own forward runs every routed step",
            NAME,
            rank,
        )
    elif getattr(whole, "is_launch", False) and getattr(whole, "ends", False):
        # it runs every segment of every layer: where no launch of a segment's own
        # was built, the segment's place says so
        for segment in SEGMENTS:
            if segment not in built.launches:
                built.launches[segment] = InWhole(whole)
    _salts(built.launches)
    logger.info(
        "%s: rank %d built widths %s: %s",
        NAME,
        rank,
        list(built.widths),
        built.summary(),
    )
    if built.check and not built.stock_why:
        logger.info(
            "monokernel check: rank %d holds every eager step to SGLang's own "
            "forward; it logs a width's first %d steps and its every %dth, and every "
            "step that differs",
            rank,
            CHECK_FIRST,
            CHECK_EVERY,
        )
    return built
