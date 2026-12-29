# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Eager four-rank N-shard projection with a two-slot peer gather."""

import torch
import torch.distributed as dist

from ..common import hip_runtime as ops
from ..common import peers
from ..common.launch import run_compiled
from ..common.peers import exchange


def prepare(linear, rank, group):
    """Gather four BF16 projection shards in rank order, eager only.

    Use the same FP32 partial sums and final rounding as concat_linear.
    The gather preserves the BF16 bits checked in gemm/concat_bf16."""
    if dist.get_world_size(group) != 4 or dist.get_rank(group) != rank:
        return "concat gather requires four ranks and the group-local rank"
    return ConcatLinearComm(linear, rank, group)


class ConcatLinearComm:
    def __init__(self, linear, rank, group):
        from sgl_amd_mono.common.operators import lookup

        from ..concat_linear import MAX_ROWS, OUT, SCHEDULE
        from .kernels.concat import DATA_OFF, GROUPS

        self.linear, self.rank, self.group = linear, rank, group
        self.device = linear._packed.device
        self.slot_bytes = MAX_ROWS * OUT * 2
        ptr, handle = ops.allocate_shared_buffer_and_handle(
            DATA_OFF + 2 * self.slot_bytes
        )
        every = exchange(handle, rank, group)
        self.bufs = [
            ptr if r == rank else ops.open_mem_handle(every[r]) for r in range(4)
        ]
        peers.prepare(rank, self.bufs, self.device, 16)
        self.counts = torch.zeros(GROUPS, dtype=torch.int32, device=self.device)
        # One workgroup counter per group of consecutive rows. Both dimensions
        # of the launch key can change within the projection schedule.
        self.variants = tuple(
            (lookup(SCHEDULE, rows).config, 1 << ((rows - 1) // GROUPS).bit_length())
            for rows in range(1, MAX_ROWS + 1)
        )
        self.call = 0
        torch.cuda.synchronize()
        dist.barrier(group=group)

    def blocker(self, taps, out=None):
        if reason := self.linear.blocker(taps):
            return reason
        if out is not None:
            from ..concat_linear import HIDDEN, _check_output

            if reason := _check_output(taps, out, HIDDEN):
                return reason
        if torch.cuda.is_current_stream_capturing():
            return (
                "concat gather rotates peer buffers on the host and requires eager mode"
            )
        return None

    def __call__(self, taps, out=None):
        if reason := self.blocker(taps, out):
            raise ValueError(reason)
        if out is None:
            out = taps[0].new_empty(taps[0].shape)
        rows = out.size(0)
        limit = len(self.variants)
        if 0 < rows <= limit:
            self._gather(taps, out, self.variants[rows - 1])
            return out
        for start in range(0, rows, limit):
            part = slice(start, start + limit)
            variant = self.variants[min(limit, rows - start) - 1]
            self._gather([x[part] for x in taps], out[part], variant)
        return out

    def _gather(self, taps, out, variant):
        from .kernels.concat import compile_reduce_gather

        rows = out.shape[0]
        tile, rpw = variant
        partials = self.linear._partials(tile, taps)
        slot = self.call % 2
        self.call += 1
        run_compiled(
            compile_reduce_gather(rpw, tile.splits),
            partials,
            *self.bufs,
            self.counts.data_ptr(),
            out,
            rows,
            self.rank,
            slot,
            self.slot_bytes,
            torch.cuda.current_stream(),
        )

    def warm_up(self):
        from ..concat_linear import HIDDEN, TAPS

        # Rows are a runtime argument. One row exercises the same compiled
        # kernel as a full batch without allocating full-size partial sums.
        tap = torch.zeros((1, HIDDEN), dtype=torch.bfloat16, device=self.device)
        out = torch.empty_like(tap)
        taps = [tap] * TAPS
        for variant in dict.fromkeys(self.variants):
            self._gather(taps, out, variant)

    def close(self):
        peers.release(self.rank, self.group, self.device, self.bufs)
