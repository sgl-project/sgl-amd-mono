# SPDX-License-Identifier: Apache-2.0
"""The MiniMax DSpark draft: MXFP8 projections, fused residual updates and prefix writes."""

from __future__ import annotations

import logging
from functools import wraps
from types import SimpleNamespace

import msgspec
import torch
from sglang.srt.environ import envs
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models.dspark import DSparkDraftMixin
from sglang.srt.models.dspark_minimax import DSparkMiniMaxDraftModel
from sglang.srt.runtime_context import get_forward, get_parallel, get_spec

from ..ops import concat_gather, draft_block, draft_commit
from . import post_norm, projection
from .prepare import optional, prepare

SGLANG_READS = {
    "srt/environ.py": ("envs",),
    "srt/layers/layernorm.py": ("GemmaRMSNorm",),
    "srt/mem_cache/memory_pool.py": ("MHATokenToKVPool",),
    "srt/model_executor/runner_backend_utils/breakable_cuda_graph/__init__.py": (
        "is_in_breakable_cuda_graph",
    ),
    "srt/runtime_context.py": ("get_forward", "get_parallel", "get_spec"),
    "srt/models/dspark.py": ("DSparkDraftMixin",),
    "srt/models/dspark_minimax.py": ("DSparkMiniMaxDraftModel",),
    "srt/distributed/communication_op.py": ("tensor_model_parallel_all_gather",),
}

logger = logging.getLogger(__name__)


def prepare_prefix_write(model):
    if not envs.SGLANG_DSPARK_STACKED_CTX_KV.get():
        return
    norm = model.layers[0].self_attn.k_norm
    op = prepare(
        draft_commit.prepare,
        norm.weight.device,
        norm.weight.dtype,
        norm.variance_epsilon,
    )
    op.warm_up()
    model._m31_commit_fp8 = op


class _PrefixWrite(msgspec.Struct, frozen=True):
    weights: torch.Tensor
    eps: float
    cos_sin: torch.Tensor
    keys: tuple[torch.Tensor, ...]
    values: tuple[torch.Tensor, ...]


def _prefix_write(model, pool) -> _PrefixWrite | None:
    if not (
        pool.kv_cache_layout == "nhd"
        and pool.dtype == torch.float8_e4m3fn
        and not pool.requires_physical_write_loc
        and not pool.is_quantized_kv_cache
        and pool.start_layer == 0
        and pool.layer_num == len(model.layers) == 5
    ):
        return None
    layers = [layer.self_attn for layer in model.layers]
    eps = layers[0].k_norm.variance_epsilon
    trig = layers[0].rotary_emb.cos_sin_cache_as(torch.bfloat16)
    if trig.ndim != 2 or trig.shape[1] != 64 or not trig.is_contiguous():
        return None
    for i, layer in enumerate(layers):
        rope = layer.rotary_emb
        route = pool.layer_router.layer(i)
        attn = layer.attn
        if not (
            attn.layer_id == i
            and route.plain
            and route.view is pool
            and route.view_layer_id == i
            and layer.kv_size == layer.head_dim == 128
            and isinstance(layer.k_norm, GemmaRMSNorm)
            and layer.k_norm.weight.shape == (128,)
            and layer.k_norm.variance_epsilon == eps
            and rope.is_neox_style
            and rope.rotary_dim == 64
            and rope.position_start == 0
            and rope.use_fallback_kernel
            and torch.equal(rope.cos_sin_cache_as(torch.bfloat16), trig)
            and attn.k_scale_float == attn.v_scale_float == 1.0
            and all(
                s is not None and s.numel() == 1 and s.item() == 1.0
                for s in (attn.k_scale, attn.v_scale)
            )
        ):
            return None
        for buf in (pool.k_buffer[i], pool.v_buffer[i]):
            if not (
                buf.shape == (pool.size + pool.page_size, 1, 128)
                and buf.is_contiguous()
                and buf.dtype in (torch.uint8, torch.float8_e4m3fn)
                and buf.device == trig.device
            ):
                return None
    return _PrefixWrite(
        torch.stack([layer.k_norm.weight.detach() for layer in layers]),
        eps,
        trig,
        tuple(k.view(torch.float8_e4m3fn) for k in pool.k_buffer),
        tuple(v.view(torch.float8_e4m3fn) for v in pool.v_buffer),
    )


def commit_prefix(model, original, args):
    """Use the fused write only for an eager, fixed-width verification commit."""
    loc, lengths = args.get("cache_loc_2d"), args.get("commit_lens")
    positions, pool = args["positions"], args["pool"]
    write = getattr(model, "_m31_commit_fp8", None)
    if (
        write is None
        or loc is None
        or lengths is None
        or loc.ndim != 2
        or not loc.is_cuda
        or loc.shape[0] == 0
        or loc.shape[1] not in (4, 8)
        or args.get("ctx_kv") is not None
        or args.get("swa_loc") is not None
        or torch.compiler.is_compiling()
        or torch.cuda.is_current_stream_capturing()
        or type(pool) is not MHATokenToKVPool
        or pool.post_capture_active
    ):
        return original(**args)
    stacked = model._stacked_ctx_kv_params()
    if stacked is None or stacked["widths"] != [256] * 5:
        return original(**args)

    # The tensors depend on both the active pool and the current checkpoint.
    # Loading weights discards this entry, including a cached negative result.
    cached = model._m31_prefix_write
    if cached is None or cached[0] is not pool:
        cached = model._m31_prefix_write = (pool, _prefix_write(model, pool))
    state = cached[1]
    if not (
        state is not None
        and positions.shape == (loc.numel(),)
        and lengths.shape == (loc.shape[0],)
        and loc.dtype == positions.dtype == torch.int64
        and lengths.dtype == torch.int32
        and all(
            t.device == state.cos_sin.device and t.is_contiguous()
            for t in (positions, lengths, loc)
        )
    ):
        return original(**args)
    hidden = args["target_hidden"]
    if not args.get("target_hidden_is_projected", False):
        hidden = model.project_target_hidden(hidden)
    kv = stacked["method"].apply(stacked["projection"], hidden)
    if (
        kv.shape != (loc.numel(), 1280)
        or kv.dtype != torch.bfloat16
        or not kv.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous BF16 [tokens, 1280] packed MiniMax draft KV"
        )
    write(
        kv,
        state.weights,
        state.cos_sin,
        positions,
        loc,
        lengths,
        state.keys,
        state.values,
        state.eps,
    )


QKV = (2304, 6144)
KV = (1280, 6144)


def _stacked_kv(projections):
    # Copy the K and V rows before the loader shuffles each QKV matrix.
    for proj in projections:
        projection._check(proj, QKV)

    def rows(name):
        return torch.cat([getattr(proj, name).detach()[2048:] for proj in projections])

    proj = SimpleNamespace(
        weight=rows("weight"),
        weight_scale_inv=rows("weight_scale_inv"),
        orig_dtype=torch.bfloat16,
        bias=None,
    )
    method = projection.MXFP8Projection(KV)
    method.process_weights_after_loading(proj)
    return {"method": method, "projection": proj, "widths": [256] * 5}


def install_projections(model):
    """Install draft projections before the loader processes checkpoint weights."""
    if len(model.layers) != 5 or any(
        layer.self_attn.q_size != 2048
        or layer.self_attn.kv_size != 128
        or layer.self_attn.head_dim != 128
        or layer.decoder_layer.is_layer_sparse
        or not layer.decoder_layer.mlp.fuse_swiglu_oai_mxfp8
        for layer in model.layers
    ):
        return
    projections = [layer.self_attn.qkv_proj for layer in model.layers]
    if not all(
        getattr(p.quant_method, "use_mxfp8", False)
        or isinstance(p.quant_method, projection.MXFP8Projection)
        for p in projections
    ):
        return
    if envs.SGLANG_DSPARK_STACKED_CTX_KV.get():
        model._mxfp8_ctx_kv_cache = _stacked_kv(projections)
    for layer in model.layers:
        attn = layer.self_attn
        mlp = layer.decoder_layer.mlp
        projection._install(attn.qkv_proj, QKV)
        projection._install(attn.o_proj, projection.O)
        projection.install_dense(mlp)
        attn.qkv_proj._m31_accepts_prequant = True
        mlp.gate_up_proj._m31_accepts_prequant = True
        mlp.down_proj._m31_accepts_prequant = True
    model._m31_draft_ready = True


def _can_fuse(model, device):
    layers = [layer.decoder_layer for layer in model.layers]
    norms = [model.norm]
    for layer in layers:
        norms.extend((layer.input_layernorm, layer.post_attention_layernorm))
    return all(
        isinstance(norm, GemmaRMSNorm)
        and norm.weight.shape == (6144,)
        and norm.weight.dtype == torch.bfloat16
        and norm.weight.device == device
        and norm.weight.is_contiguous()
        for norm in norms
    ) and all(
        not layer.self_attn.o_proj.reduce_results
        and not layer.mlp.down_proj.reduce_results
        for layer in layers
    )


def install_fused_runtime(model):
    if not getattr(model, "_m31_draft_ready", False):
        return
    if hasattr(model, "_m31_draft_runtime"):
        return
    prepare_prefix_write(model)
    parallel = get_parallel()
    tp = parallel.tp_group
    device = model.norm.weight.device
    if not post_norm._supported(parallel):
        logger.info("MiniMax draft using separate residual updates for this TP layout")
        return
    first = model.layers[0].decoder_layer
    norm = first.input_layernorm
    runtime = optional(
        draft_block.prepare,
        tp.cpu_group,
        norm.weight,
        norm.variance_epsilon,
        first.mlp.gate_up_proj.quant_method.linear,
        eligible=_can_fuse(model, device),
    )
    if runtime is None:
        return
    tp.on_destroy(runtime.close)
    runtime.warm_up()
    model._m31_draft_runtime = runtime
    model._m31_post_norm_capture = runtime.capture
    logger.info("Enabled MiniMax TP4 draft projection and fused residual updates")


def warmup_vocab_gather_norm(model):
    # The target owns this peer gather. The draft borrows it with its own norm.
    vg = getattr(model.embed_tokens, "_m31_vocab_gather", None)
    if vg is not None and hasattr(model, "_m31_draft_runtime"):
        weight = model.layers[0].decoder_layer.input_layernorm.weight
        vg.warm_up_norm(weight)


def forward_fused(model, input_ids, positions, forward_batch, input_embeds):
    runtime = getattr(model, "_m31_draft_runtime", None)
    if runtime is None or torch.compiler.is_compiling() or is_in_breakable_cuda_graph():
        return None
    # The fused path starts with a collective embedding gather. For embeddings
    # supplied by the caller, take the ordinary model path before any writes.
    vg = getattr(model.embed_tokens, "_m31_vocab_gather", None)
    if input_embeds is not None or vg is None or get_forward().sp_active:
        return None
    rows = input_ids.numel()
    if not 1 <= rows <= 2048:
        return None
    qkv = model.layers[0].self_attn.qkv_proj.quant_method.linear
    norm = model.layers[0].decoder_layer.input_layernorm
    q, scales, residual = vg.normalized(
        input_ids.reshape(-1).contiguous(), norm.weight, norm.variance_epsilon, qkv
    )

    for i, wrapper in enumerate(model.layers):
        layer = wrapper.decoder_layer
        partial = layer.self_attn(
            positions=positions,
            hidden_states=(q, scales, rows),
            forward_batch=forward_batch,
        )
        norm = layer.post_attention_layernorm
        mlp = layer.mlp
        gate = mlp.gate_up_proj.quant_method.linear
        q, scales, residual = runtime(
            partial, residual, norm.weight, norm.variance_epsilon, gate
        )
        partial = runtime.down_partial(
            gate,
            mlp.down_proj.quant_method.linear,
            q,
            scales,
            rows,
            mlp.swiglu_alpha,
            mlp.swiglu_limit,
        )
        if i + 1 == len(model.layers):
            hidden, _ = runtime(
                partial, residual, model.norm.weight, model.norm.variance_epsilon
            )
            return hidden
        norm = model.layers[i + 1].decoder_layer.input_layernorm
        q, scales, residual = runtime(
            partial, residual, norm.weight, norm.variance_epsilon, qkv
        )


class DraftModel(DSparkMiniMaxDraftModel):
    """Keep SRT checkpoint mapping and KV slot ownership."""

    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        self._m31_prefix_write = None
        install_projections(self)
        if not getattr(self, "_m31_draft_ready", False):
            raise ValueError("expected the five-layer MiniMax MXFP8 draft")
        return loaded

    def attach_shared_modules(self, *, embed_tokens, lm_head):
        super().attach_shared_modules(embed_tokens=embed_tokens, lm_head=lm_head)
        warmup_vocab_gather_norm(self)

    @wraps(DSparkDraftMixin.write_target_hidden_kv)
    def write_target_hidden_kv(self, **kwargs):
        return commit_prefix(self, super().write_target_hidden_kv, kwargs)

    def compute_base_logits(self, hidden):
        # Match the shared, unscaled, vocabulary-parallel draft head only.
        head = getattr(self.lm_head, "_m31_head", None)
        if (
            head is not None
            and not self.logits_mup_width_multiplier
            and self.markov_head.vocab_shard is not None
            and get_spec().speculative_dspark_lm_head_dtype in (None, "mxfp8")
            and hidden.ndim == 2
            and hidden.shape[0]
            and hidden.shape[1] == 6144
        ):
            return head.project_draft(hidden.to(torch.bfloat16).contiguous()), hidden
        return super().compute_base_logits(hidden)

    def project_sp_local_taps(self, taps):
        """Project sequence-parallel taps before gathering the narrower result."""
        weight = getattr(self, "_m31_fc_full_w", None)
        if weight is None or len(taps) != self.num_context_features:
            return None
        blocks = weight.t().chunk(self.num_context_features)
        projected = torch.mm(taps[0], blocks[0])
        for tap, block in zip(taps[1:], blocks[1:], strict=True):
            projected.addmm_(tap, block)
        return self.hidden_norm(projected)

    def project_target_hidden(self, target_hidden):
        linear = getattr(self, "_m31_fc_linear", None)
        separated = isinstance(target_hidden, (list, tuple))
        if linear is not None:
            taps = (
                target_hidden
                if separated
                else target_hidden.split(
                    self.target_hidden_width // self.num_context_features, dim=-1
                )
            )
            if linear.blocker(taps) is None:
                gather = getattr(self, "_m31_fc_comm", None)
                if gather is not None and not torch.cuda.is_current_stream_capturing():
                    return self.hidden_norm(gather(taps))
                return self.hidden_norm(self._fc_gatherer(linear(taps)))
        if separated:
            target_hidden = torch.cat(target_hidden, dim=-1)
        return super().project_target_hidden(target_hidden)

    def precompile_kernels_after_loading(self) -> None:
        from sglang.srt.distributed.communication_op import (
            tensor_model_parallel_all_gather,
        )
        from sglang.srt.runtime_context import get_parallel

        install_fused_runtime(self)
        weight = getattr(self.fc, "weight", None)
        if (
            weight is None
            or not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or weight.shape != (1536, 30720)
        ):
            return
        weight = weight.detach().contiguous()
        full = tensor_model_parallel_all_gather(weight, dim=0).contiguous()
        if hasattr(self, "_m31_fc_linear"):
            # Captured calls and the eager communicator keep these pointers.
            self._m31_fc_linear.reload(weight)
            self._m31_fc_full_w.copy_(full)
            return
        # The CPU tests import this module, and concat_linear needs AITER.
        from ..ops import concat_linear

        self._m31_fc_linear = prepare(concat_linear.prepare, weight)
        self._m31_fc_linear.warm_up()
        self._m31_fc_full_w = full
        parallel = get_parallel()
        if post_norm._supported(parallel):
            tp = parallel.tp_group
            self._m31_fc_comm = prepare(
                concat_gather.prepare,
                self._m31_fc_linear,
                tp.rank_in_group,
                tp.cpu_group,
            )
            tp.on_destroy(self._m31_fc_comm.close)
            self._m31_fc_comm.warm_up()
