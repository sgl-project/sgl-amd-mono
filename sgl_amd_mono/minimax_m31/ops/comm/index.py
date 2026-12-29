# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Exchange index queries and compute the top 16 pages for each local head.

All four ranks have a full page table. Rank r scores blocks b % 4 == r for
all heads and sends the scores to their owners in the same kernel. Queries
and scores each alternate between two IPC slots on successive forwards.
"""

import torch
import torch.distributed as dist

from ..common import hip_runtime as hip_ipc
from ..common import peers as ipc
from ..common.host_stream import current_stream as _current_stream
from ..common.launch import run_compiled
from .kernels import index as _kernel

WORLD = _kernel.WORLD
MAX_ROWS = 1024


def _end_bytes(t: torch.Tensor) -> int:
    """Bytes from the data pointer to the end of the last element."""
    return (
        sum((n - 1) * s for n, s in zip(t.shape, t.stride())) + 1
    ) * t.element_size()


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
            2 * WORLD * MAX_ROWS * _kernel.D,
            _kernel.FLAG_BYTES + ipc.GUARD_BYTES,
        )
        mine = [hip_ipc.allocate_shared_buffer_and_handle(size) for size in sizes]
        peers = _exchange([handle for _, handle in mine], self.rank, group)

        def addresses(index):
            return [
                mine[index][0]
                if rank == self.rank
                else hip_ipc.open_mem_handle(handles[index])
                for rank, handles in enumerate(peers)
            ]

        self.scores, self.queries, self.flags = map(addresses, range(len(sizes)))
        flags = torch.as_tensor(
            ipc.DeviceBytes(self.flags[self.rank], _kernel.FLAG_BYTES), device=device
        )
        flags.zero_()
        ipc.prepare(self.rank, self.flags, device, _kernel.FLAG_BYTES)
        self.counts = torch.zeros(_kernel.CNT_WORDS, dtype=torch.int32, device=device)
        torch.accelerator.synchronize(device)
        dist.barrier(group=group)

    def close(self):
        ipc.release(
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
        from ..attention.index_prefill import nvfp4_e4m3_lut
        from .kernels.index_decode_score import compile_score_push

        rows, requests = iq.shape[0], seq_lens.numel()
        assert 0 < rows <= MAX_ROWS and rows == requests * self.query_len
        assert iq.dtype == torch.float8_e4m3fn and iq.shape == (rows, _kernel.D)
        assert iq.is_contiguous() and requests <= _kernel.SC_MAX_REQS
        assert 0 < width <= self.max_width <= 16384 and width % 64 == 0
        assert topk_idx.dtype == torch.int32 and topk_idx.stride(2) == 1
        assert topk_idx.shape == (1, rows, 16)
        run_compiled(
            compile_score_push(self.query_len, requests <= 32),
            iq.data_ptr(),
            index_cache.data_ptr(),
            nvfp4_e4m3_lut(iq.device).data_ptr(),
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
