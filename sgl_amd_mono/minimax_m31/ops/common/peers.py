# SPDX-License-Identifier: Apache-2.0
"""TP4 guard records in IPC-visible flag buffers.

Each rank writes its own wait record before the communicator's first barrier.
The first eight words are the standard guard block. Four 64-bit IPC addresses
follow, then four system-scope error flags, one per possible failing rank.
Each pointer is the peer address *as seen by the writer*.
"""

import torch

GUARD_BYTES = 80


class DeviceBytes:
    """A byte view of IPC memory. The caller owns the allocation."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


def prepare(rank, pointers, device, offset):
    """Populate the aligned 80 bytes reserved for the guard on this rank."""
    from sgl_amd_mono.common import guard

    if len(pointers) != 4 or not 0 <= rank < 4 or offset % 16:
        raise ValueError("TP4 needs four IPC addresses and a 16-byte aligned guard")
    records = [p + offset for p in pointers]
    # Half the shortest supported server watchdog. Standalone operators
    # have no monokernel spec from which to obtain a server deadline.
    ticks = guard.deadline_ticks(2.5)
    record = torch.zeros(GUARD_BYTES // 4, dtype=torch.int32, device="cpu")
    record[guard.GUARD_DEADLINE] = ticks
    record[7] = rank
    record[8:16].view(torch.int64).copy_(
        torch.tensor(records, dtype=torch.int64, device="cpu")
    )
    target = torch.as_tensor(DeviceBytes(records[rank], GUARD_BYTES), device=device)
    target.copy_(record.view(torch.uint8))


def wait(record, load, pending, first=None):
    """Trace a bounded poll with the same sticky peer failure as the TP4 launches."""
    import flydsl.expr as fx

    from sgl_amd_mono.common import guard, sync

    # Recover only the writer's rank on the error path. The common wait's
    # normal path needs no extra system loads when the first poll succeeds.
    class PeerGuard(guard.Guard):
        def fail(self, site):
            self.rank = self._word(7)
            super().fail(site)

    g = PeerGuard(
        record, own=record, peers=record + fx.Int64(32), npes=4, flags_offset=64
    )
    with guard.scope(g):
        return sync._spin(load, pending, first=first)


def release(rank, group, device, *allocations):
    """Close remote HIP mappings on all ranks before freeing any local owner."""
    import ctypes

    import torch.distributed as dist

    from sgl_amd_mono.minimax_m31.ops.common.hip_runtime import load_hip_runtime

    if not any(allocations):
        return
    if any(len(a) != 4 for a in allocations) or rank not in range(4):
        raise ValueError("each TP4 allocation must contain four peer addresses")
    hip = load_hip_runtime()
    hip.hipIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
    hip.hipFree.argtypes = [ctypes.c_void_p]
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    failures = []
    for table in allocations:
        for peer, ptr in enumerate(table):
            if peer != rank:
                rc = hip.hipIpcCloseMemHandle(ptr)
                if rc:
                    failures.append(f"hipIpcCloseMemHandle({peer})={rc}")
    dist.barrier(group=group)
    for table in allocations:
        rc = hip.hipFree(table[rank])
        table.clear()
        if rc:
            failures.append(f"hipFree({rank})={rc}")
    if failures:
        raise RuntimeError(", ".join(failures))
