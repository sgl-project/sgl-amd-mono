# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 local attention operations."""

import sys
from functools import partial

from . import attention_decode_fp8 as fp8
from . import attention_decode_frozen as single
from . import attention_decode_fused as fused
from . import attention_draft_qkv as draft_qkv
from . import attention_index_decode as decode_index
from . import attention_index_prefill_top16 as prefill_index
from . import attention_index_topk_wide_top16 as index_topk
from . import attention_prefill as sparse_prefill
from . import attention_qkv as qkv
from . import attention_qkv_wr3_kernel as qkv_writer

try:
    from . import attention_draft_commit as draft_commit
except ImportError:
    draft_commit = None

try:
    from .attention_pack import pack_nvfp4_prefill as pack_prefill
except ImportError:
    pack_prefill = None

__all__ = [
    "SparseDecodePlan",
    "decode_index",
    "draft_commit",
    "draft_qkv",
    "index_topk",
    "pack_prefill",
    "prefill_index",
    "qkv",
    "qkv_writer",
    "sparse_prefill",
]

api = sys.modules[__name__]


class SparseDecodePlan:
    is_contiguous_slab = staticmethod(single.is_contiguous_slab)
    can_use_sparse_decode = staticmethod(single.can_use_sparse_decode)

    def __init__(self, rows: int):
        self.rows = rows
        self.chunks = fused.stock_chunks_for(rows)
        self.scratch = None

    @staticmethod
    def warmup(q, k, v, table, lengths, slots, ids, scores):
        for splits in (4, 8):
            for out_quant in ("", "mxfp8_o"):
                fused.flash_decode_nvfp4_fused(
                    q,
                    k,
                    v,
                    table,
                    lengths,
                    slots,
                    128,
                    ids,
                    128**-0.5,
                    1.0,
                    out_quant,
                    splits=splits,
                    index_score=scores,
                    final_seq_lens=lengths[-1:],
                    index_max_seq_len=128,
                )

    def __call__(self, q, *metadata, index_score=None, final_lengths=None, bound=None):
        rows = self.rows
        if q.size(0) != rows:
            raise ValueError("Sparse decode plan and query batch sizes differ")
        device = q.device
        if self.chunks == 1:
            # The FP8 path is tuned for the second half of a 256-row tile.
            if rows >= 257:
                if self.scratch is None:
                    self.scratch = fp8.maybe_alloc_fp8_scratch(rows, device)
                return fp8.flash_decode_nvfp4_fp8(
                    q, *metadata, scratch_bufs=self.scratch
                )
            return single.flash_decode_nvfp4(q, *metadata)

        splits = min(8, self.chunks)
        if self.scratch is None:
            self.scratch = fused.alloc_fused_scratch(rows, splits, device)
        return fused.flash_decode_nvfp4_fused(
            q,
            *metadata,
            scratch_bufs=self.scratch,
            splits=splits,
            index_score=index_score,
            final_seq_lens=final_lengths,
            index_max_seq_len=bound,
        )


def __getattr__(name):
    # Resolve the optional reader once during DSpark setup. Sparse attention
    # must still load when the draft implementation is unavailable.
    if name != "try_verify":
        raise AttributeError(name)
    from . import attention_draft

    return partial(_try_verify, attention_draft)


def _try_verify(
    prefix,
    *,
    q_extend,
    k_extend,
    v_extend,
    k_buffer,
    v_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    sm_scale,
    o_out,
    k_scale,
    v_scale,
    sliding_window_size,
    l_ext,
    l_pad,
    att_out,
    att_lse,
    max_splits,
) -> bool:
    """Decline before writing output. A launched stage must finish or raise."""
    bs = qo_indptr.numel() - 1
    inputs = dict(
        bs=bs,
        q_extend=q_extend,
        k_buffer=k_buffer,
        v_buffer=v_buffer,
        qo_indptr=qo_indptr,
        kv_indptr=kv_indptr,
        kv_indices=kv_indices,
        sliding_window_size=sliding_window_size,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    if not prefix.can_serve(**inputs, l_ext=l_ext, l_pad=l_pad)[0]:
        return False

    # Both stages must agree on the split boundaries.
    launch = dict(
        att_out=att_out,
        att_lse=att_lse,
        num_splits=min(max_splits, prefix.choose_splits(bs)),
        sm_scale=sm_scale,
        balanced=True,
    )
    variant = prefix.VARIANTS["prefix16"]
    prefix.draft_prefix_stage1(**inputs, **launch, waves_per_eu=variant["s1_wpe"])
    prefix.draft_prefix_stage2(
        **launch,
        bs=bs,
        q_extend=q_extend,
        k_extend=k_extend,
        v_extend=v_extend,
        o_out=o_out,
        qo_indptr=qo_indptr,
        kv_indptr=kv_indptr,
        l_pad=l_pad,
        live_fp8=True,
        waves_per_eu=variant["s2_wpe"],
    )
    return True
