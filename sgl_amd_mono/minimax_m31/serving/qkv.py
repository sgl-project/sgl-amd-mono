# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 TP4 target QKV + index projection, and its insert into the NVFP4 pools.

Keep this MXFP8 path independent of the [128,128] block FP8 path. The GEMM
and add+norm producer must agree on the code layout even for partial tiles.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import torch
from sglang.srt.layers.attention.minimax_sparse.rocm_backend import (
    MiniMaxROCmSparseAttnBackend,
)
from sglang.srt.layers.layer_boundary.residual.add_norm import NormQuantReadout
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import MiniMaxM3Nvfp4KVPool
from sglang.srt.model_executor.forward_context import get_forward_context
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models.minimax_common.amd.minimax_m3_hip import nvfp4_layer_caches
from sglang.srt.runtime_context import get_forward

from ..ops import mxfp8_linear, qkv_insert
from .prepare import optional
from .prepare import prepare as prepare_op

SGLANG_READS = {
    "srt/layers/layer_boundary/residual/add_norm.py": ("NormQuantReadout",),
    "srt/layers/layernorm.py": ("GemmaRMSNorm",),
    "srt/model_executor/runner_backend_utils/breakable_cuda_graph/__init__.py": (
        "is_in_breakable_cuda_graph",
    ),
    "srt/runtime_context.py": ("get_forward",),
    "srt/layers/attention/minimax_sparse/rocm_backend.py": (
        "MiniMaxROCmSparseAttnBackend",
    ),
    "srt/mem_cache/minimax_m3_nvfp4_pool.py": ("MiniMaxM3Nvfp4KVPool",),
    "srt/model_executor/forward_context.py": ("get_forward_context",),
    "srt/models/minimax_common/amd/minimax_m3_hip.py": ("nvfp4_layer_caches",),
}

logger = logging.getLogger(__name__)


class MXFP8QKVInput(NamedTuple):
    codes: torch.Tensor
    scales: torch.Tensor
    # The tiled code shape can include padding. Carry the true row count.
    rows: int


def prepare(proj):
    """Let the original quantization method handle incompatible checkpoint layouts."""
    widths = tuple(proj.logical_widths)
    if (
        proj.orig_dtype != torch.bfloat16
        or widths != (2304, 256)
        or proj.weight.shape != (2560, 6144)
    ):
        logger.warning_once(
            "Keeping the checkpoint QKV method for dtype=%s, widths=%s, weight=%s",
            proj.orig_dtype,
            widths,
            tuple(proj.weight.shape),
        )
        return None
    # This is the last point at which the unmodified checkpoint is available.
    linear = optional(
        mxfp8_linear.prepare,
        proj.weight.data,
        proj.weight_scale_inv.data,
        max_rows=32768,
        inplace=True,
    )
    if linear is not None:
        linear.warm_up()
    return linear


@dataclass(frozen=True)
class MXFP8QKVReadout(NormQuantReadout):
    """Preserve the regular readout when no compatible add can be fused."""

    attention: object = None

    def update_and_read(
        self,
        update,
        hidden_states,
        residual,
        norm,
        quant_format="",
        post_residual_addition=None,
    ):
        proj = self.attention._fused_qkv_index
        if (
            getattr(proj, "_m31_linear", None) is not None
            and not quant_format
            and update.is_plain_add
            and residual is not None
            and post_residual_addition is None
            and isinstance(norm, GemmaRMSNorm)
            and hidden_states.shape[0] > 0
        ):
            result = proj._m31_linear.add_norm(
                hidden_states, residual, norm.weight, norm.variance_epsilon
            )
            if result is not None:
                q, scales, res = result
                return MXFP8QKVInput(q, scales, hidden_states.shape[0]), res
        return super().update_and_read(
            update, hidden_states, residual, norm, quant_format, post_residual_addition
        )


def gather_input(model, input_ids, batch):
    """Read a TP4 embedding shard, then feed layer 0 its normalized MXFP8 input."""
    embeds = model.get_input_embeddings()
    gather = getattr(embeds, "_m31_vocab_gather", None)
    rows = input_ids.numel()
    if (
        gather is None
        or not getattr(embeds, "_m31_vocab_gather_norm_warmed", False)
        or not 1 <= rows <= 2048
        or not (batch.forward_mode.is_decode() or batch.forward_mode.is_target_verify())
        or batch.can_run_tbo
        or batch.tbo_parent_token_range is not None
        or torch.compiler.is_compiling()
        or is_in_breakable_cuda_graph()
        or get_forward().sp_active
        or getattr(model.layers[0], "_is_layer_to_capture", False)
        or getattr(model.layers[0].self_attn._fused_qkv_index, "_m31_linear", None)
        is None
    ):
        return None
    first = model.layers[0]
    norm = first.input_layernorm
    codes, scales, residual = gather.normalized(
        input_ids.reshape(-1).contiguous(),
        norm.weight,
        norm.variance_epsilon,
        first.self_attn._fused_qkv_index._m31_linear,
    )
    return MXFP8QKVInput(codes, scales, rows), residual


@lru_cache(maxsize=64)
def prepare_insert(cos_sin):
    """Share the prepared insert across layers with the same rotary table."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("MiniMax verification requires rotary warmup before capture")
    op = prepare_op(qkv_insert.prepare, cos_sin)
    op.warm_up()
    return op


def project_and_write(attn, x, pos, batch, projected):
    """Share the page writer across verify, prefill and exchanged projections."""
    n = pos.shape[0]
    lid = attn.attn.layer_id
    proj = attn._fused_qkv_index
    result = None
    pool = attn._get_sparse_kv_pool()
    backend = get_forward_context().attn_backend.sparse
    if (
        n > 0
        and 0 <= lid < 60
        and attn._can_use_rocm_sparse_qk_index_norm_rope_static
        and attn.disable_index_value
        and not attn._enable_hisparse
        and not attn._combined_qknorm_ok
        and not attn._use_fused_qknorm_rope
        and (attn.num_heads, attn.num_kv_heads, attn.num_idx_heads) == (16, 1, 1)
        and attn.head_dim == attn.idx_head_dim == 128
        and attn.rotary_dim == 64
        and attn.rotary_emb.is_neox_style
        and all(
            s in (None, 1.0)
            for s in (
                attn.attn.k_scale_float,
                attn.attn.v_scale_float,
                attn.attn.idx_k_scale_float,
            )
        )
        and isinstance(pool, MiniMaxM3Nvfp4KVPool)
        and isinstance(backend, MiniMaxROCmSparseAttnBackend)
        and tuple(proj.logical_widths) == (2304, 256)
    ):
        op = prepare_insert(attn.rotary_emb.cos_sin_cache)
        fp8_index = backend.uses_fp8_index_query(batch)
        weights = (
            attn.q_norm.weight,
            attn.k_norm.weight,
            attn.index_q_norm.weight,
            attn.index_k_norm.weight,
        )
        args = (
            pos,
            batch.out_cache_loc,
            weights,
            attn.q_norm.variance_epsilon,
            nvfp4_layer_caches(pool, lid),
        )
        if projected is None and batch.forward_mode.is_target_verify() and fp8_index:
            result = op(proj._m31_linear, x, *args)
        else:
            if projected is None:
                projected = proj._m31_linear(x)
            result = op.write_projected(projected, *args, fp8_index=fp8_index)
    if result is not None:
        attn._mark_sparse_kv_cached_by_fusion(batch, lid)
        return result
    if projected is None:
        projected = proj._m31_linear(x)
    q, k, v, iq, ik = projected.split((2048, 128, 128, 128, 128), dim=-1)
    q, k, iq, ik = attn._sparse_qk_index_norm_rope(pos, q, k, iq, ik)
    return q, k, v, iq, ik
