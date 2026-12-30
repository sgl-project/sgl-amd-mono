# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/split4/host.py
"""TP4 scoring of replicated NVFP4 index pages for draft verification."""

from __future__ import annotations

import ctypes
import os

import torch
import torch.distributed as dist

from . import ipc, peer, verify_index_kernel
from .compiled import current_stream as _current_stream
from .compiled import run_compiled
from .pages import index_pages, page_table
from .sparse_attention import _cdiv, index_e4m3_lut
from .verify_index_kernel import WORLD

# Local index scoring for one or two DSpark requests. Larger batches use context parallelism.

TARGET_WAVES = 3072


def _end_bytes(t: torch.Tensor) -> int:
    """Bytes from the data pointer to the end of the last element."""
    return (
        sum((n - 1) * s for n, s in zip(t.shape, t.stride())) + 1
    ) * t.element_size()


def score_local(query, pages, score, table, lengths, bound):
    """Score one head and eight verify rows per request on the local rank."""
    from .verify_index_kernel import compile_score

    reqs = lengths.numel()
    if reqs not in (1, 2) or query.shape != (reqs * 8, 128):
        raise ValueError("Local scoring requires one or two eight-row requests")
    # One request uses two waves per page. Two requests use one wave each.
    splits = min(TARGET_WAVES // 2, _cdiv(bound, 128))
    run_compiled(
        compile_score(reqs),
        query.data_ptr(),
        pages.data_ptr(),
        index_e4m3_lut(query.device).data_ptr(),
        score.data_ptr(),
        table.data_ptr(),
        lengths.data_ptr(),
        int(pages.stride(0)),
        int(query.stride(0)),
        int(score.stride(1)),
        _end_bytes(score),
        _end_bytes(table),
        splits,
        int(table.stride(0)),
        _current_stream(),
    )


# Exchange index queries and compute the top 16 pages for each local head.
#
# All four ranks have a full page table. Rank r scores blocks b % 4 == r for
# all heads and sends the scores to their owners in the same kernel. Queries
# and scores each alternate between two IPC slots on successive forwards.

MAX_ROWS = 1024


def _exchange(obj, rank: int, group) -> list:
    out = [[None] for _ in range(WORLD)]
    out[rank][0] = obj
    ranks = sorted(dist.get_process_group_ranks(group=group))
    for i, r in enumerate(ranks):
        dist.broadcast_object_list(out[i], src=r, group=group, device="cpu")
    return [o[0] for o in out]


def _grid(requests, query_len):
    """gfx950 grid sizes selected over 16K to 336K token contexts."""
    if requests <= 16:
        return 256
    if requests <= (40 if query_len == 4 else 32):
        return 512
    return 768 if requests <= 128 else 1024


class IndexExchange:
    def __init__(self, group, device: torch.device, max_width: int, query_len: int):
        if dist.get_world_size(group) != WORLD or query_len not in (4, 8):
            raise ValueError("index exchange requires four ranks and 4 or 8 query rows")
        self.group, self.device = group, device
        self.rank = dist.get_rank(group)
        self.query_len = query_len
        self.max_width = max_width
        self.slot_bytes = MAX_ROWS * max_width * 4
        sizes = (
            2 * self.slot_bytes,
            2 * WORLD * MAX_ROWS * verify_index_kernel.D,
            verify_index_kernel.FLAG_BYTES + peer.GUARD_BYTES,
        )
        mine = [ipc.allocate_shared_buffer_and_handle(size) for size in sizes]
        peers = _exchange([handle for _, handle in mine], self.rank, group)

        def addresses(index):
            return [
                mine[index][0]
                if rank == self.rank
                else ipc.open_mem_handle(handles[index])
                for rank, handles in enumerate(peers)
            ]

        self.scores, self.queries, self.flags = map(addresses, range(len(sizes)))
        flags = torch.as_tensor(
            ipc.DeviceBytes(self.flags[self.rank], verify_index_kernel.FLAG_BYTES),
            device=device,
        )
        flags.zero_()
        peer.prepare(self.rank, self.flags, device, verify_index_kernel.FLAG_BYTES)
        self.counts = torch.zeros(
            verify_index_kernel.CNT_WORDS, dtype=torch.int32, device=device
        )
        torch.accelerator.synchronize(device)
        dist.barrier(group=group)

    def close(self):
        peer.release(
            self.rank, self.group, self.device, self.scores, self.queries, self.flags
        )

    def score_topk(
        self,
        iq,
        index_cache,
        block_table,
        seq_lens,
        init_blocks,
        local_blocks,
        width,
        topk_idx,
    ):
        """Exchange queries, publish scores and write IDs before reusing a slot."""
        from .verify_index_kernel import compile_score_push

        rows, requests = iq.shape[0], seq_lens.numel()
        assert 0 < rows <= MAX_ROWS and rows == requests * self.query_len
        assert iq.dtype == torch.float8_e4m3fn and iq.shape == (
            rows,
            verify_index_kernel.D,
        )
        assert iq.is_contiguous() and requests <= verify_index_kernel.SC_MAX_REQS
        assert 0 < width <= self.max_width <= 16384 and width % 64 == 0
        assert topk_idx.dtype == torch.int32 and topk_idx.stride(2) == 1
        assert topk_idx.shape == (1, rows, 16)
        run_compiled(
            compile_score_push(self.query_len, requests <= 32),
            iq.data_ptr(),
            index_cache.data_ptr(),
            index_e4m3_lut(iq.device).data_ptr(),
            *self.scores,
            block_table.data_ptr(),
            seq_lens.data_ptr(),
            self.counts.data_ptr(),
            *self.flags,
            *self.queries,
            MAX_ROWS,
            int(index_cache.stride(0)),
            width,
            self.slot_bytes,
            int(block_table.stride(0)),
            _end_bytes(block_table),
            requests,
            int(init_blocks),
            int(local_blocks),
            self.rank,
            _grid(requests, self.query_len),
            topk_idx.data_ptr(),
            int(topk_idx.stride(1)),
            _current_stream(),
        )


# TP4 scoring of replicated MiniMax NVFP4 index pages on gfx950.

_PAGE = 128
_WINDOW = 8192


def _score_width(bound: int) -> int:
    """Each of the two 8192-page windows uses power-of-two strips of 64 pages."""
    if not 0 < bound <= 2 * _WINDOW * _PAGE:
        raise ValueError(f"TP4 index scoring requires 1..{2 * _WINDOW * _PAGE} tokens")
    pages = (bound + _PAGE - 1) // _PAGE

    def padded(count):
        return max(64, 1 << (count - 1).bit_length())

    if pages <= _WINDOW:
        return padded(pages)
    return _WINDOW + padded(pages - _WINDOW)


def _check_hip_runtime() -> None:
    # Multiple HIP runtimes can be loaded in one process. An IPC allocation
    # through the wrong library would silently place every rank on device 0.

    hip = ipc.load_hip_runtime()
    torch_lib = ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)
    ordinal = ctypes.c_int(-1)
    if (
        ctypes.cast(hip.hipGetDevice, ctypes.c_void_p).value
        != ctypes.cast(torch_lib.hipGetDevice, ctypes.c_void_p).value
        or hip.hipGetDevice(ctypes.byref(ordinal))
        or ordinal.value != torch.cuda.current_device()
    ):
        raise RuntimeError("MiniMax index IPC must use the active PyTorch HIP runtime")


class IndexPool:
    """Allocate IPC buffers once on each of the four participating ranks."""

    def __init__(self, group, device, bound, draft_rows, attention):
        self.attention = attention
        self.bound = bound
        self.draft_rows = draft_rows
        self.cp = IndexExchange(group, device, _score_width(bound), draft_rows)

    def close(self):
        self.cp.close()

    def blocker(self, req_to_token, request_ids, lengths, bound):
        if (
            not 1 <= request_ids.numel() <= MAX_ROWS // self.draft_rows
            or lengths.numel() != request_ids.numel() * self.draft_rows
            or lengths.ndim != 1
            or request_ids.ndim != 1
            or not 0 < bound <= min(self.bound, req_to_token.shape[1])
        ):
            return "invalid verify row count or KV page-table bound"
        return None

    def __call__(self, req_to_token, request_ids, lengths, bound):
        if reason := self.blocker(req_to_token, request_ids, lengths, bound):
            raise ValueError(reason)
        return IndexStep(self, req_to_token, request_ids, lengths, bound)

    def warm_up(self):
        """Compile the launch shapes outside graph capture, in rank order."""
        device = self.cp.device
        pages = torch.zeros((1, 128, 72), device=device, dtype=torch.uint8)
        table = torch.zeros((1, self.bound), device=device, dtype=torch.int32)
        lens = torch.arange(1, self.draft_rows + 1, device=device, dtype=torch.int32)
        # Eight-row verification has two local scorers. The collective
        # specializes only on whether the request count exceeds 32.
        batches = (1, 2, 3, 33) if self.draft_rows == 8 else (1, 33)
        for n in batches:
            query = torch.zeros(
                (n * self.draft_rows, 128), dtype=torch.float8_e4m3fn, device=device
            )
            req_ids = torch.zeros((n,), device=device, dtype=torch.int32)
            step = IndexStep(self, table, req_ids, lens.repeat(n), self.bound)
            step._score(query, pages, 0, 1)
        torch.cuda.synchronize(device)


class IndexStep:
    """Device metadata shared by all verification layers in one forward."""

    def __init__(self, pool: IndexPool, req_to_token, request_ids, lengths, bound: int):
        count, draft_rows = request_ids.numel(), pool.draft_rows
        self.decoder = None
        self.pool = pool
        self.bound = bound
        self.rows = count * draft_rows
        self.width = _score_width(bound)
        self.table = page_table(req_to_token, request_ids, bound)
        self.lengths = lengths.to(torch.int32).contiguous()
        self.final = self.lengths[draft_rows - 1 :: draft_rows].contiguous()
        # Small batches skip the four-rank exchange. The local selector
        # supports 14-bit page IDs, including the verification lookahead.
        self.local_scores = (
            torch.empty(
                (1, self.rows, self.width), device=lengths.device, dtype=torch.float32
            )
            if draft_rows == 8 and count <= 2
            else None
        )

    def _score(self, query, pages, init_blocks, local_blocks):
        """Return either page IDs or the scores for the fused attention prologue."""
        top = torch.empty((1, self.rows, 16), dtype=torch.int32, device=query.device)
        if self.local_scores is not None and init_blocks == 0 and local_blocks == 1:
            score_local(
                query, pages, self.local_scores, self.table, self.final, self.bound
            )
            return top, self.local_scores

        self.pool.cp.score_topk(
            query,
            pages,
            self.table,
            self.final,
            init_blocks,
            local_blocks,
            self.width,
            top,
        )
        return top, None

    def decode(
        self,
        q,
        k_cache,
        v_cache,
        index_q,
        index_cache,
        req_to_token,
        slot_ids,
        init_blocks,
        local_blocks,
        out_quant,
        q_scale,
        k_scale,
        v_scale,
    ):
        if self.decoder is None:
            self.decoder = self.pool.attention.decode(
                req_to_token, self.lengths, slot_ids
            )
        if index_q.shape != (self.rows, 1, 128):
            raise ValueError("MiniMax TP4 scoring requires one index head per rank")
        query = index_q.view(self.rows, 128).to(torch.float8_e4m3fn).contiguous()
        top, scores = self._score(
            query, index_pages(index_cache), init_blocks, local_blocks
        )
        result = self.decoder.try_launch(
            q,
            k_cache,
            v_cache,
            top,
            out_quant,
            q_scale,
            k_scale,
            v_scale,
            index_score=scores,
            final_lengths=self.final,
        )
        if result is None and scores is not None:
            # Keep the prologue's ordering for equal scores, even when a
            # non-contiguous KV cache requires backend attention.
            from .sparse_attention import select_top16

            select_top16(scores, top, (self.lengths + _PAGE - 1) // _PAGE)
        return top, result


def prepare(group, device, bound, draft_rows, attention):
    """Score replicated NVFP4 pages and exchange top-16 candidates.

    Scores are FP32. test_minimax_m31_verify_index.py checks them exactly for
    signed unit keys, and test_minimax_m31_sparse_attention.py checks ties."""

    if dist.get_world_size(group) != 4 or draft_rows not in (4, 8):
        return "index scoring requires 4 ranks and 4 or 8 draft rows"
    if not 0 < bound <= 2 * _WINDOW * _PAGE:
        return f"index bound must be 1..{2 * _WINDOW * _PAGE} tokens"
    _check_hip_runtime()
    return IndexPool(group, device, bound, draft_rows, attention)
