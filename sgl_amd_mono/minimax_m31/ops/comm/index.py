# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/split4/host.py
"""Exchange index queries and compute the top 16 pages for each local head.

All four ranks have a full page table. Rank r scores blocks b % 4 == r for
all heads and sends the scores to their owners in the same kernel. Queries
and scores each alternate between two IPC slots on successive forwards.
"""

import torch
import torch.distributed as dist

from ...gfx950 import launch
from ...gfx950.launch import current_stream as _current_stream
from ...gfx950.launch import run_compiled
from ...gfx950.stages import verify_index
from ..attention.index_decode import _end_bytes

WORLD = verify_index.WORLD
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
            2 * WORLD * MAX_ROWS * verify_index.D,
            verify_index.FLAG_BYTES + launch.GUARD_BYTES,
        )
        mine = [launch.allocate_shared_buffer_and_handle(size) for size in sizes]
        peers = _exchange([handle for _, handle in mine], self.rank, group)

        def addresses(index):
            return [
                mine[index][0]
                if rank == self.rank
                else launch.open_mem_handle(handles[index])
                for rank, handles in enumerate(peers)
            ]

        self.scores, self.queries, self.flags = map(addresses, range(len(sizes)))
        flags = torch.as_tensor(
            launch.DeviceBytes(self.flags[self.rank], verify_index.FLAG_BYTES),
            device=device,
        )
        flags.zero_()
        launch.prepare(self.rank, self.flags, device, verify_index.FLAG_BYTES)
        self.counts = torch.zeros(
            verify_index.CNT_WORDS, dtype=torch.int32, device=device
        )
        torch.accelerator.synchronize(device)
        dist.barrier(group=group)

    def close(self):
        launch.release(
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
        from ...gfx950.stages.verify_index import compile_score_push
        from ..attention.index_prefill import nvfp4_e4m3_lut

        rows, requests = iq.shape[0], seq_lens.numel()
        assert 0 < rows <= MAX_ROWS and rows == requests * self.query_len
        assert iq.dtype == torch.float8_e4m3fn and iq.shape == (rows, verify_index.D)
        assert iq.is_contiguous() and requests <= verify_index.SC_MAX_REQS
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
