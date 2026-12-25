# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Shared lifetime for TP4 row exchange, draft selection and sampler gathers."""

import torch
import torch.distributed as dist

from . import common_hip_runtime as hip_runtime
from . import common_peers as peers
from .comm_pull_host import exchange

FLAG_BYTES = 256


class OwnerExchange:
    """An uncached, double-buffered IPC region and its device sequence."""

    def __init__(self, rank, group, device, slot_bytes):
        if dist.get_world_size(group) != 4 or rank != dist.get_rank(group):
            raise ValueError("owner exchange requires a matching TP4 group")
        self.rank, self.group = rank, group
        self.counter = torch.zeros(1, dtype=torch.int32, device=device)
        self.device = self.counter.device
        self.closed = False
        with torch.cuda.device(self.device):
            ptr, handle = hip_runtime.allocate_shared_buffer_and_handle(2 * slot_bytes)
            flag, fh = hip_runtime.allocate_shared_buffer_and_handle(
                FLAG_BYTES + peers.GUARD_BYTES
            )
            handles = exchange((handle, fh), rank, 4, group)
            self.ptrs = [
                ptr if r == rank else hip_runtime.open_mem_handle(h)
                for r, (h, _) in enumerate(handles)
            ]
            self.flags = [
                flag if r == rank else hip_runtime.open_mem_handle(h)
                for r, (_, h) in enumerate(handles)
            ]
            self.pool = torch.as_tensor(
                peers.DeviceBytes(ptr, 2 * slot_bytes), device=self.device
            )
            peers.prepare(rank, self.flags, self.device, FLAG_BYTES)
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

    def reset_after_capture(self):
        """Reset every rank after warm-up. Preserve the IPC guard and its sticky flags."""
        if self.closed:
            raise RuntimeError("the TP4 owner exchange is closed")
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        self.counter.zero_()
        torch.as_tensor(
            peers.DeviceBytes(self.flags[self.rank], FLAG_BYTES), device=self.device
        ).zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

    def close(self):
        if self.closed:
            return
        self.pool = None
        peers.release(self.rank, self.group, self.device, self.ptrs, self.flags)
        self.closed = True
