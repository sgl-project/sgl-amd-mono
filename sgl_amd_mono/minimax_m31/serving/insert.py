# SPDX-License-Identifier: Apache-2.0
"""Insert TP4 QKV and index keys into the MiniMax NVFP4 pools."""

from functools import lru_cache

import torch
from sglang.srt.layers.attention.minimax_sparse.rocm_backend import (
    MiniMaxROCmSparseAttnBackend,
)
from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import MiniMaxM3Nvfp4KVPool
from sglang.srt.model_executor.forward_context import get_forward_context
from sglang.srt.models.minimax_common.amd.minimax_m3_hip import nvfp4_layer_caches

from ..gfx950 import qkv_insert
from .prepare import prepare as prepare_op

SGLANG_READS = {
    "srt/layers/attention/minimax_sparse/rocm_backend.py": (
        "MiniMaxROCmSparseAttnBackend",
    ),
    "srt/mem_cache/minimax_m3_nvfp4_pool.py": ("MiniMaxM3Nvfp4KVPool",),
    "srt/model_executor/forward_context.py": ("get_forward_context",),
    "srt/models/minimax_common/amd/minimax_m3_hip.py": ("nvfp4_layer_caches",),
}


@lru_cache(maxsize=64)
def prepare(cos_sin):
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
        op = prepare(attn.rotary_emb.cos_sin_cache)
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
