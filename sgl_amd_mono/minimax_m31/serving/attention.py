# SPDX-License-Identifier: Apache-2.0
"""MiniMax packed page scoring and attention, owned by the selected backend."""

from __future__ import annotations

import torch
from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache
from sglang.kernels.ops.attention.minimax_sparse.prefill.gluon_prefill import (
    _build_gluon_prefill_meta,
)
from sglang.srt.layers.attention.minimax_sparse.hybrid_backend import (
    MiniMaxHybridAttnBackend,
)
from sglang.srt.layers.attention.minimax_sparse.rocm_backend import (
    MiniMaxROCmSparseAttnBackend,
)
from sglang.srt.layers.moe.utils import is_tbo_enabled
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from ..ops import sparse_attention
from ..ops.comm import verify_index
from . import packed, prepare

SGLANG_READS = {
    "kernels/ops/attention/minimax_sparse/common/nvfp4.py": ("Nvfp4Cache",),
    "kernels/ops/attention/minimax_sparse/prefill/index_topk_gfx950.py": (
        "_merge_partial_topk",
        "can_fuse_index_topk",
        "fused_index_topk",
    ),
    "kernels/ops/attention/minimax_sparse/prefill/gluon_prefill.py": (
        "_build_gluon_prefill_meta",
    ),
    "srt/layers/attention/minimax_sparse/hybrid_backend.py": (
        "MiniMaxHybridAttnBackend",
    ),
    "srt/layers/attention/minimax_sparse/rocm_backend.py": (
        "MiniMaxROCmSparseAttnBackend",
    ),
    "srt/layers/moe/utils.py": ("is_tbo_enabled",),
    "srt/model_executor/forward_batch_info.py": ("ForwardBatch",),
    "kernels/ops/attention/minimax_m3_qk_norm_rope.py": (
        "sparse_qk_index_gemma_rmsnorm_rope_cache",
    ),
}


def wrap(runner, dense):
    sparse = SparseAttention(runner)
    backend = MiniMaxHybridAttnBackend(dense, sparse, sparse.sparse_layer_ids)
    if not backend._builds_dense_metadata:
        backend.needs_cpu_seq_lens = sparse.needs_cpu_seq_lens
    return backend


def _warmup_short_prefill(backend, device):
    """Warm the merge for contexts up to 4096 tokens before admitting traffic."""
    from sglang.kernels.ops.attention.minimax_sparse.prefill.index_topk_gfx950 import (
        _merge_partial_topk,
    )

    # Up to eight splits of 16 candidates each. Triton keys the merge on
    # power-of-two width and on one, aligned or ragged row and request counts.
    for batch in (1, 2, 16):
        prefix = torch.zeros(batch, device=device, dtype=torch.int32)
        for rows in (1, 16, 17) if batch == 1 else (16, 17):
            cu = torch.arange(batch + 1, device=device, dtype=torch.int32)
            cu[-1] = rows
            for width in (16, 32, 64, 128):
                scores = torch.zeros((rows, width), device=device, dtype=torch.float32)
                ids = torch.full_like(scores, -1, dtype=torch.int32)
                _merge_partial_topk(
                    scores,
                    ids,
                    cu,
                    prefix,
                    rows,
                    backend.topk_blocks,
                    backend.init_blocks,
                    backend.local_blocks,
                    backend.block_size_k,
                )


def _warmup_cache_store(attn, caches):
    """Compile both index formats before the first prefill waits on peers.

    ROCm Triton specializes on the storage range of each pointer. Small
    scratch pages miss the wide-address variants of the live KV slabs.
    Compile against their views without issuing stores.
    """
    from sglang.kernels.ops.attention.minimax_m3_qk_norm_rope import (
        sparse_qk_index_gemma_rmsnorm_rope_cache,
    )

    device = attn.q_norm.weight.device
    qkv = torch.empty((512, 2560), dtype=torch.bfloat16, device=device)
    slots = torch.empty(512, dtype=torch.int64, device=device)
    # The tiled kernel changes its wave count above 256 tokens.
    for n in (16, 512):
        for fp8 in (False, True):
            sparse_qk_index_gemma_rmsnorm_rope_cache(
                *qkv[:n].split((2048, 128, 128, 128, 128), dim=1),
                *caches,
                slots[:n],
                attn.q_norm.weight,
                attn.k_norm.weight,
                attn.index_q_norm.weight,
                attn.index_k_norm.weight,
                slots[:n],
                attn.rotary_emb.cos_sin_cache,
                attn.q_norm.variance_epsilon,
                attn.head_dim,
                attn.rotary_dim,
                attn.rotary_emb.is_neox_style,
                idx_q_fp8=fp8,
                fp32_norm_rope=True,
                compile_only=True,
            )


class SparseAttention(MiniMaxROCmSparseAttnBackend):
    """Share SRT's page tables and padding, replacing the scorer and attention."""

    _verify_indexer = None
    _prefill_indexer = None
    _prefill_top = None

    def __init__(self, runner):
        super().__init__(runner)

        if not (
            self.kv_is_nvfp4
            and self.indexer_cp is not None
            and self._linear_verify
            and self._use_grouped_verify_indexer
            and self.speculative_num_draft_tokens in (4, 8)
            and not self.index_cache_enabled
            and not self.fp8_attn_gemm
            and not self._use_msa_decode
            and self.kv_pool.main_pool.head_num == 1
            and self.page_size == self.block_size_k == 128
            and self.topk_blocks == 16
            and self.hisparse_coordinator is None
            and not self.use_dense_sparse_decode
            and not is_tbo_enabled()
        ):
            raise ValueError(
                "MiniMax packed KV requires the gfx950 NVFP4 sparse backend and indexer CP"
            )

        attn = runner.model.model.layers[0].self_attn
        caches = self._get_layer_caches(attn.attn.layer_id, disable_value=True)
        _warmup_cache_store(attn, caches[:3])
        group = self.indexer_cp.group
        self._tp4_batches = {}
        self._m31_sparse = prepare(sparse_attention.prepare, group.device, Nvfp4Cache)
        self._m31_sparse.warm_up()
        _warmup_short_prefill(self, group.device)
        self._amd_index_pool = prepare(
            verify_index.prepare,
            group.cpu_group,
            group.device,
            self.max_kv_len,
            self.speculative_num_draft_tokens,
            self._m31_sparse,
        )
        group.on_destroy(self._amd_index_pool.close)
        self._amd_index_pool.warm_up()
        # The linear verifier reads accepted lengths from device memory.
        self.needs_cpu_seq_lens = False

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        self._tp4_batches.clear()
        self._prefill_indexer = None
        self._verify_indexer = None
        self._tp4_workspace = None
        # Device-only replay can have no host sequence lengths. Bound the
        # scorer by the allocated request table in that case, as in capture.
        mode = forward_batch.forward_mode
        device_only = (
            mode.is_target_verify() or mode.is_decode_or_idle()
        ) and forward_batch.seq_lens_cpu is None
        super().init_forward_metadata_out_graph(
            forward_batch, in_capture=in_capture or device_only
        )

    def _init_linear_verify_metadata(self, forward_batch: ForwardBatch):
        super()._init_linear_verify_metadata(forward_batch)
        if not forward_batch.seq_lens.numel():
            return

        args = (
            self.req_to_token,
            forward_batch.req_pool_indices,
            self._linear_verify_meta.seq_lens,
            self._max_seqlen_k,
        )
        # Choose the ordinary scorer before projecting or writing any query.
        pool = self._amd_index_pool
        self._verify_indexer = pool(*args) if pool.blocker(*args) is None else None

    def uses_fp8_index_query(self, forward_batch: ForwardBatch) -> bool:
        """Whether the sparse indexer consumes an E4M3 projection on this step."""

        mode = forward_batch.forward_mode
        if mode.is_target_verify():
            return self._verify_indexer is not None
        if not mode.is_extend():
            return False

        # The first projection precedes attention. Use only host metadata
        # there, then reuse the indexer's decision for all remaining layers.
        cached = self._tp4_batches.get(id(forward_batch))
        if cached is not None:
            return cached[1] is not None
        ext = forward_batch.extend_seq_lens_cpu
        if ext is None or not 0 < sum(ext) <= 32768:
            return False
        return 4096 < self._prefill_bound(forward_batch) <= 1048576

    def _prefill_bound(self, forward_batch: ForwardBatch) -> int:
        seq = forward_batch.seq_lens_cpu
        return (
            int(seq.max().item())
            if seq is not None and seq.numel()
            else self._max_seqlen_k
        )

    def _get_prefill_meta(self, forward_batch: ForwardBatch) -> tuple:

        # Sequence parallelism can interleave two microbatches of different
        # lengths. Each must keep its own page table, scores and launch bounds.
        key = id(forward_batch)
        if key not in self._tp4_batches:
            ext = forward_batch.extend_seq_lens_cpu
            if ext:
                self._max_seqlen_q = int(max(ext))
            self._max_seqlen_k = self._prefill_bound(forward_batch)
            meta = self._build_prefill_meta(forward_batch)
            _, cu_seqlens, lengths, prefix_lens, rows, _, _ = meta
            indexer = None
            if self.uses_fp8_index_query(forward_batch):
                indexer = self._m31_sparse.prefill_index(
                    self.req_to_token,
                    forward_batch.req_pool_indices,
                    cu_seqlens,
                    lengths,
                    prefix_lens,
                    rows,
                    self._max_seqlen_q,
                    self._max_seqlen_k,
                )
            self._tp4_batches[key] = (
                meta,
                indexer,
                packed.PrefillWorkspace(self._m31_sparse),
                self._max_seqlen_q,
                self._max_seqlen_k,
            )
        (
            meta,
            self._prefill_indexer,
            self._tp4_workspace,
            self._max_seqlen_q,
            self._max_seqlen_k,
        ) = self._tp4_batches[key]
        return meta

    def _prepare_prefill_topk_reuse(self, forward_batch, layer_id, disable_value):
        return self._prefill_top, False, None

    def _prefill_topk(self, query, cache, batch, cu, prefix):
        if self._prefill_indexer is not None:
            return self._prefill_indexer(
                query, cache, self.init_blocks, self.local_blocks
            )

        # Short contexts still use SRT's BF16 index scorer. Its top-16 page
        # list is also valid input for the packed attention kernel.
        from sglang.kernels.ops.attention.minimax_sparse.prefill.index_topk_gfx950 import (
            can_fuse_index_topk,
            fused_index_topk,
        )

        if not can_fuse_index_topk(
            query,
            cache,
            self.topk_blocks,
            self.local_blocks,
            self.page_size,
            self.block_size_k,
        ):
            return None
        return fused_index_topk(
            query,
            cache,
            self.req_to_token,
            batch.req_pool_indices,
            cu,
            prefix,
            self._max_seqlen_q,
            self._max_seqlen_k,
            self.topk_blocks,
            self.init_blocks,
            self.local_blocks,
            self.block_size_k,
        )

    def forward_extend(
        self,
        q,
        k,
        v,
        layer,
        forward_batch,
        save_kv_cache=True,
        *,
        idx_q,
        idx_k,
        idx_v,
        out_quant="",
    ):
        batch = forward_batch
        fp16_dot = False
        if not batch.forward_mode.is_target_verify():
            meta = self._get_prefill_meta(batch)
            self._prefill_seqblock_meta = meta
            _, cu, seq, prefix, rows, _, _ = meta
            # Match the two-query prefill cutoff. Below it, Gluon uses the
            # query dtype for the NVFP4 scratch and products. Keep the output
            # in BF16 for the following projection.
            short = rows < 2048
            fp16_dot = short and q.dtype == torch.bfloat16 and not out_quant
            use_packed = (
                not short
                and rows <= 32768
                and not save_kv_cache
                and rows == q.shape[0]
                and not out_quant
                and batch.seq_lens_cpu is not None
                and not torch.cuda.is_current_stream_capturing()
                and layer.k_scale_float in (None, 1.0)
                and layer.v_scale_float in (None, 1.0)
            )
            if (
                not save_kv_cache
                and idx_q.shape[1:] == (1, 128)
                and (self._prefill_indexer is not None or use_packed)
            ):
                cache_k, cache_v, cache_idx, _ = self._get_layer_caches(
                    layer.layer_id, True
                )
                top = self._prefill_topk(idx_q[:rows], cache_idx, batch, cu, prefix)
                if use_packed and top is not None:
                    workspace = self._tp4_workspace
                    if workspace.meta is None:
                        workspace.meta = _build_gluon_prefill_meta(
                            cu, prefix, seq, batch.seq_lens_cpu, rows
                        )
                    out = packed.try_prefill(
                        q,
                        cache_k,
                        cache_v,
                        top,
                        self.req_to_token,
                        batch.req_pool_indices,
                        seq,
                        workspace,
                        128**-0.5,
                    )
                    if out is not None:
                        return None, out.reshape(rows, -1)
                self._prefill_top = top
        try:
            aux, out = super().forward_extend(
                q.half() if fp16_dot else q,
                k,
                v,
                layer,
                batch,
                save_kv_cache=save_kv_cache,
                idx_q=idx_q,
                idx_k=idx_k,
                idx_v=idx_v,
                out_quant=out_quant,
            )
            return aux, out.bfloat16() if fp16_dot else out
        finally:
            self._prefill_top = None

    def forward_decode(
        self,
        q,
        k,
        v,
        layer,
        forward_batch,
        save_kv_cache=True,
        *,
        idx_q,
        idx_k,
        idx_v,
        out_quant="",
        **kwargs,
    ):
        if (
            self._verify_indexer is not None
            and forward_batch.forward_mode.is_target_verify()
            and idx_q.shape[1:] == (1, 128)
            and self._is_sparse_kv_cached_by_fusion(forward_batch, layer.layer_id)
        ):
            cache_k, cache_v, cache_idx, _ = self._get_layer_caches(
                layer.layer_id, True
            )
            _, out = self._verify_indexer.decode(
                q,
                cache_k,
                cache_v,
                idx_q,
                cache_idx,
                self.req_to_token,
                forward_batch.req_pool_indices,
                self.init_blocks,
                self.local_blocks,
                out_quant,
                layer.q_scale_float,
                layer.k_scale_float,
                layer.v_scale_float,
            )
            if out is not None:
                return None, out if isinstance(out, tuple) else out.reshape(
                    q.shape[0], -1
                )
        return super().forward_decode(
            q,
            k,
            v,
            layer,
            forward_batch,
            save_kv_cache=save_kv_cache,
            idx_q=idx_q.to(q.dtype),
            idx_k=idx_k,
            idx_v=idx_v,
            out_quant=out_quant,
            **kwargs,
        )
