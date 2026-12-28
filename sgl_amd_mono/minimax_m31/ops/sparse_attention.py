# SPDX-License-Identifier: Apache-2.0
"""Sparse prefill and per-step decode on a contiguous NVFP4 slab."""

import torch

from .attention import index_prefill_top16, prefill
from .attention.api import SparseDecodePlan
from .attention.pack import pack_nvfp4_prefill
from .attention.pages import index_pages, main_slab, page_table, score_width


def unit_scale(value):
    return 1.0 if value is None else value


class PrefillIndex:
    """Compute the causal page counts once per ragged prompt chunk."""

    def __init__(
        self,
        req_to_token,
        request_ids,
        cu_seqlens,
        seq_lens,
        prefix_lens,
        num_rows,
        max_query_len,
        max_seq_len,
    ):
        self.table = page_table(req_to_token, request_ids, max_seq_len)
        self.cu_seqlens = cu_seqlens.contiguous()
        self.seq_lens = seq_lens.contiguous()
        self.max_query_len = max_query_len
        self.max_seq_len = max_seq_len

        # A row sees its request's cached prefix and this chunk up to
        # and including itself. Empty requests have no query rows.
        rows = torch.arange(num_rows, device=req_to_token.device, dtype=torch.int32)
        req = torch.searchsorted(self.cu_seqlens[1:], rows, right=True)
        positions = rows + (prefix_lens - self.cu_seqlens[:-1])[req]
        self.num_valid_pages = (positions + 128) // 128
        width = score_width(max_seq_len)
        self.score = torch.empty(
            (1, num_rows, width), dtype=torch.float32, device=req_to_token.device
        )

    def __call__(
        self, q: torch.Tensor, cache, init_blocks: int, local_blocks: int
    ) -> torch.Tensor:
        out = torch.empty((1, q.size(0), 16), dtype=torch.int32, device=q.device)
        return index_prefill_top16.index_prefill_top16(
            q.to(torch.float8_e4m3fn).contiguous(),
            index_pages(cache),
            self.table,
            self.cu_seqlens,
            self.seq_lens,
            init_blocks,
            local_blocks,
            out,
            max_query_len=self.max_query_len,
            max_seq_len=self.max_seq_len,
            num_valid_pages=self.num_valid_pages,
            score=self.score,
        )


class SparseDecode:
    """All layers of a captured forward share one mapping and one scratch pair."""

    def __init__(self, req_to_token, lengths, slot_ids):
        self.req_to_token = req_to_token
        self.lengths = lengths.int().contiguous()
        self.slot_ids = slot_ids.int().contiguous()
        self.plan = SparseDecodePlan(lengths.numel())

    def try_launch(
        self,
        q: torch.Tensor,
        k_cache,
        v_cache,
        top: torch.Tensor,
        out_quant: str,
        q_scale: float | None,
        k_scale: float | None,
        v_scale: float | None,
        *,
        index_score: torch.Tensor | None = None,
        final_lengths: torch.Tensor | None = None,
    ):
        rows = q.size(0)
        if not (
            self.req_to_token.dtype == top.dtype == torch.int32
            and self.req_to_token.stride(1) == 1
            and top.shape == (1, rows, 16)
            and self.lengths.numel() == self.slot_ids.numel() == rows
            and self.req_to_token.device
            == q.device
            == top.device
            == self.lengths.device
            == self.slot_ids.device
            and self.plan.is_contiguous_slab(k_cache, v_cache)
            and self.plan.can_use_sparse_decode(
                q, k_cache, v_cache, top, 128, out_quant
            )
        ):
            return None

        args = (
            q,
            k_cache,
            v_cache,
            self.req_to_token,
            self.lengths,
            self.slot_ids,
            128,
            top,
            128**-0.5 * unit_scale(q_scale) * unit_scale(k_scale),
            unit_scale(v_scale),
            out_quant,
        )
        return self.plan(*args, index_score=index_score, final_lengths=final_lengths)


def _warm_decode(device, cache_type) -> None:
    """Compile both local top-16 prologues before the first capture."""
    raw = torch.zeros((2, 18432), dtype=torch.uint8, device=device)

    def cache(offset):
        return cache_type(
            raw[:, offset : offset + 8192].view(2, 1, 128, 64),
            raw[:, offset + 8192 : offset + 9216].view(2, 1, 128, 8),
        )

    k, v = cache(0), cache(9216)
    q = torch.zeros((8, 16, 128), dtype=torch.bfloat16, device=device)
    table = torch.zeros((1, 128), dtype=torch.int32, device=device)
    lengths = torch.ones(8, dtype=torch.int32, device=device)
    slots = torch.zeros_like(lengths)
    ids = torch.zeros((1, 8, 16), dtype=torch.int32, device=device)
    scores = torch.zeros((1, 8, 64), dtype=torch.float32, device=device)
    SparseDecodePlan.warmup(q, k, v, table, lengths, slots, ids, scores)


class SparseAttention:
    """Device code is shared. Index scores and scratch belong to one batch."""

    decode = SparseDecode
    prefill_index = PrefillIndex

    def __init__(self, device, cache_type):
        self.device = device
        self.cache_type = cache_type

    def warm_up(self):
        _warm_decode(self.device, self.cache_type)
        index_prefill_top16.warm_up(self.device, 1)
        prefill.warm_up(self.device)

    def blocker(self, q, k, v, top, slots, which, seq, workspace, scale, *, dst=None):
        return self._check(q, main_slab(k, v), top, slots, which, seq, workspace)

    @staticmethod
    def _check(q, source, top, slots, which, seq, workspace):
        if not prefill.MIN_ROWS <= q.size(0) <= prefill.MAX_ROWS:
            return "query count outside the long prefill kernel range"
        _, _, _, req, pos, span = workspace.meta
        if source is None or not (
            slots.dtype in (torch.int32, torch.int64)
            and slots.ndim == 2
            and slots.stride(1) == 1
            and seq.numel() >= 1
            and which.numel() == seq.numel()
            and all(
                t.is_contiguous()
                and t.dtype in (torch.int32, torch.int64)
                and t.device == q.device
                for t in (seq, which, req, pos)
            )
            and 0 < span <= 65536
            and span % 2 == 0
            and top.shape == (1, q.size(0), 16)
            and top.dtype == torch.int32
            and top.stride(2) == 1
            and top.stride(1) == 16
            and q.device == slots.device == top.device == source.device
        ):
            return "incompatible NVFP4 slab, metadata or top-16 layout"
        return None

    def __call__(self, q, k, v, top, slots, which, seq, workspace, scale, *, dst=None):
        source = main_slab(k, v)
        if self._check(q, source, top, slots, which, seq, workspace):
            return None
        ids, positions, start, req, pos, span = workspace.meta
        # The Gluon layout has two 64-token tiles per NVFP4 page.
        packed = torch.empty(
            (span // 2, 2, 128, 72), dtype=torch.uint8, device=q.device
        )
        pack_nvfp4_prefill(source, slots, which, seq, req, pos, out=packed)
        if workspace.table is None:
            pages = torch.arange(span // 2, dtype=torch.int32, device=start.device)
            workspace.table = start[:, None] // 2 + pages[None, :]

        if not (
            dst is not None
            and dst.dtype == torch.uint8
            and dst.shape == (q.size(0), 2112)
            and dst.is_contiguous()
            and dst.device == q.device
        ):
            dst = None
        out = torch.empty_like(q) if dst is None else q
        prefill.nvfp4_sparse_prefill(
            q,
            packed,
            top,
            workspace.table,
            ids,
            positions,
            1,
            scale,
            out,
            pack_out=dst,
        )
        return out if dst is None else dst


def prepare(device, cache_type):
    """Bind sparse attention using the caller's two-tensor NVFP4 cache type.

    attention/pack_nvfp4_prefill checks bytes, including partial pages.
    Under attention/, sparse_prefill_gqa16_d128_p128_top16 and
    sparse_decode_gqa16_d128_p128_top16 check exact unit outputs."""
    return SparseAttention(torch.device(device), cache_type)
