# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Eager four-rank N-shard projection with a two-slot peer gather."""

import torch
import torch.distributed as dist

from ..common import hip_runtime as ops
from ..common import peers
from ..common.launch import run_compiled
from .reduce_residual_host import exchange


def prepare(linear, rank, group):
    """Gather four BF16 projection shards in rank order, eager only.

    Use the same FP32 partial sums and final rounding as concat_linear.
    The gather preserves the BF16 bits checked in gemm/concat_bf16."""
    if dist.get_world_size(group) != 4 or dist.get_rank(group) != rank:
        return "concat gather requires four ranks and the group-local rank"
    return ConcatLinearComm(linear, rank, group)


class ConcatLinearComm:
    def __init__(self, linear, rank, group):
        from ..concat_linear import MAX_ROWS, OUT
        from .kernels.concat import DATA_OFF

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
        self.counts = torch.zeros(256, dtype=torch.int32, device=self.device)
        self.call = 0
        torch.cuda.synchronize()
        dist.barrier(group=group)

    def blocker(self, taps, out=None):
        if reason := self.linear.blocker(taps):
            return reason
        if out is not None and (
            out.shape != taps[0].shape
            or not out.is_contiguous()
            or out.dtype != torch.bfloat16
            or out.device != self.device
        ):
            return "expected contiguous BF16 output with the local tap shape and device"
        if torch.cuda.is_current_stream_capturing():
            return (
                "concat gather rotates peer buffers on the host and requires eager mode"
            )
        return None

    def __call__(self, taps, out=None):
        from ..concat_linear import MAX_ROWS

        if reason := self.blocker(taps, out):
            raise ValueError(reason)
        if out is None:
            out = taps[0].new_empty(taps[0].shape)
        for start in range(0, out.shape[0], MAX_ROWS):
            part = slice(start, start + MAX_ROWS)
            self._gather([x[part] for x in taps], out[part])
        return out

    def _gather(self, taps, out):
        from sgl_amd_mono.common.operators import lookup

        from ..concat_linear import SCHEDULE
        from .kernels.concat import compile_reduce_gather

        rows = out.shape[0]
        tile = lookup(SCHEDULE, rows).config
        partials = self.linear._partials(tile, taps)
        slot = self.call % 2
        self.call += 1
        # One counter per workgroup, with at most 256 concurrent row groups.
        rpw = 1 << ((rows - 1) // 256).bit_length()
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
        from ..concat_linear import HIDDEN, MAX_ROWS, TAPS

        tap = torch.zeros((MAX_ROWS, HIDDEN), dtype=torch.bfloat16, device=self.device)
        for rows in (8, 256, 512, 1024, MAX_ROWS):
            self([tap[:rows]] * TAPS)

    def close(self):
        peers.release(self.rank, self.group, self.device, self.bufs)
