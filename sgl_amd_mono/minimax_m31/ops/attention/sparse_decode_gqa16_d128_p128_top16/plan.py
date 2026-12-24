# SPDX-License-Identifier: Apache-2.0
"""Choose a sparse decode implementation and reuse its scratch across layers."""

from . import m31_sparse_fp8 as fp8
from . import m31_sparse_frozen as single
from . import m31_sparse_fused as fused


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
