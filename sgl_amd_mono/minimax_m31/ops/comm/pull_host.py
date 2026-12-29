# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/collectives/pull_collectives_ranks4/host.py
"""The pools and the phase slots the pull collectives read (``kernels/pull.py``).

``Pools`` is created once per rank (a collective: every rank of the group calls
it): a data pool of ``sets x 2`` slots in coarse-grained device memory, mapped on
the peers by IPC, and a flag word per set in uncached memory. A set belongs to a
DBO microbatch (its collectives are issued on its own comm stream hand-offs, so
each set keeps its own sequence); without DBO only set 0 is used.

A phase takes one slot (alternating, ``Collectives``): its collectives copy their
inputs into the slot, publish, wait for the peers and pull. Two slots per set
suffice: a rank writes slot ``k`` for phase ``c + 2`` only after its phase
``c + 1`` completed, i.e. after every peer published phase ``c + 1``, which a peer
does after its own pull of phase ``c`` (the previous use of slot ``k``) finished.
"""

import logging
import math

import torch
import torch.distributed as dist

from ..common import hip_runtime as ops
from ..common import peers as ipc
from ..common.launch import run_compiled
from .kernels import pull as _kernel

logger = logging.getLogger(__name__)

WORLD = _kernel.WORLD
SLOTS = 2
_ALIGN = 256


class Pools:
    """One rank's pools and flags, with the peers' mapped. ``slot_bytes`` is the
    largest phase (the inputs of its collectives, 256 B aligned each)."""

    def __init__(
        self,
        rank: int,
        world: int,
        group,
        device: torch.device,
        slot_bytes: int,
        sets: int = 2,
    ):
        assert world == WORLD, world
        self.rank, self.world, self.device = rank, world, device
        self.group = group
        self.sets, self.slot_bytes = sets, slot_bytes
        nbytes = sets * SLOTS * slot_bytes
        ptr, handle, self.pool = ops.allocate_pool(nbytes, device)
        flag_ptr, flag_handle = ops.allocate_shared_buffer_and_handle(
            max(_ALIGN, sets * _kernel.FLAG_STRIDE)
        )
        peers = ipc.exchange((handle, flag_handle), rank, group)
        self.pool_ptrs = [
            ptr if r == rank else ops.open_pool(h, device)
            for r, (h, _) in enumerate(peers)
        ]
        self.flag_ptrs = [
            flag_ptr if r == rank else ops.open_mem_handle(h)
            for r, (_, h) in enumerate(peers)
        ]
        # per set: the sequence (the flag's next value) and the phase count
        self.seq = [0] * sets
        self.phase = [0] * sets
        self.fence_publish = _kernel.compile_fence_publish()
        # The allocator zeroed and synchronized the uncached flags and tickets
        # before publishing the IPC handle. Each guard starts 16 bytes later.
        for s in range(sets):
            ipc.prepare(rank, self.flag_ptrs, device, s * _kernel.FLAG_STRIDE + 16)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        logger.info(
            "pull_collectives_ranks4: %d sets x %d slots x %.0f MB pools",
            sets,
            SLOTS,
            slot_bytes / 2**20,
        )

    def close(self):
        self.pool = None
        ipc.release(self.rank, self.group, self.device, self.pool_ptrs, self.flag_ptrs)

    def slot(self, set_id: int) -> tuple[int, int]:
        """Begin a phase of ``set_id``: (byte offset of its slot in every pool,
        the set's flag offset)."""
        k = self.phase[set_id] % SLOTS
        self.phase[set_id] += 1
        return (set_id * SLOTS + k) * self.slot_bytes, _kernel.FLAG_STRIDE * set_id

    def next_seq(self, set_id: int) -> int:
        self.seq[set_id] += 1
        return self.seq[set_id]


class Collectives:
    """One phase in the next slot of ``set_id`` (the unpacking all-to-all of
    ``pull_unpack_q2048_shuffled`` reads it). Created before the compute that
    produces the phase's inputs: ``alloc`` hands the producers views of the slot,
    which the collective then reads in place; other inputs are copied in
    (``_stage``). Bound to the comm stream when the phase runs (``bind``)."""

    def __init__(self, pools: Pools, set_id: int):
        self.p = pools
        self.set_id = set_id
        self.base, self.flag_off = pools.slot(set_id)
        self.off = 0
        self.stream: torch.cuda.Stream | None = None

    def bind(self, stream: torch.cuda.Stream) -> "Collectives":
        self.stream = stream
        return self

    def alloc(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor | None:
        """A ``shape`` tensor of ``dtype`` in the slot for a producer to write
        (the collective it feeds reads it in place); None when it does not fit."""
        n = math.prod(shape) * dtype.itemsize
        off = self._take(n)
        if off is None:
            return None
        return self.p.pool[off : off + n].view(dtype).view(shape)

    def _take(self, nbytes: int) -> int | None:
        """Reserve ``nbytes`` of the slot (256 B aligned); None when it does not fit."""
        off = (self.off + _ALIGN - 1) // _ALIGN * _ALIGN
        if off + nbytes > self.p.slot_bytes:
            return None
        self.off = off + nbytes
        return self.base + off

    def _stage(self, x: torch.Tensor) -> int | None:
        """``x``'s byte offset in every pool: where it is when ``alloc`` placed it
        (the same offset on every rank: the producers allocate in one order),
        else after a copy into the slot; None when it does not fit."""
        n = x.numel() * x.element_size()
        start = self.p.pool.data_ptr() + self.base
        if start <= x.data_ptr() < start + self.p.slot_bytes:
            assert x.data_ptr() + n <= start + self.p.slot_bytes
            return x.data_ptr() - self.p.pool.data_ptr()
        off = self._take(n)
        if off is None:
            return None
        dst = self.p.pool[off : off + n].view(x.dtype).view(x.shape)
        dst.copy_(x)
        return off

    def _publish_wait(self) -> None:
        """Fence + publish this rank's slot; the pull that follows waits for the
        peers' flags itself."""
        p = self.p
        self.seq = p.next_seq(self.set_id)
        me_flag = p.flag_ptrs[p.rank] + self.flag_off
        run_compiled(p.fence_publish, me_flag, self.seq, self.stream)
