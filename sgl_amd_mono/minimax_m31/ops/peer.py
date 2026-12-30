# SPDX-License-Identifier: Apache-2.0
"""TP4 setup, guard records and IPC teardown.

Each rank writes its own wait record before the communicator's first barrier.
Word seven holds the writer rank. Four 64-bit IPC addresses
follow, then four system-scope error flags, one per possible failing rank.
Each pointer is the peer address *as seen by the writer*.
"""

import ctypes

import torch

from .ipc import (
    DeviceBytes,
    allocate_shared_buffer_and_handle,
    load_hip_runtime,
    open_mem_handle,
)

GUARD_BYTES = 80
# Keep the domain's data and flag rows aligned after the guard.
PREFIX = 256


def exchange(obj, rank: int, group) -> list:
    """Exchange setup metadata in group order, including in inference mode.

    Broadcast one object per rank on the CPU group. Gloo all_gather_object
    cannot write its inference tensors outside the calling thread.
    """
    import torch.distributed as dist

    ranks = dist.get_process_group_ranks(group)
    out = [[None] for _ in ranks]
    out[rank][0] = obj
    for slot, src in zip(out, ranks):
        dist.broadcast_object_list(slot, src=src, group=group, device="cpu")
    return [item[0] for item in out]


def agree(error, rank: int, group) -> None:
    """Raise on every rank if one of them has an error, so none waits for it."""
    errors = exchange(error, rank, group)
    if any(errors):
        raise RuntimeError(f"mapping peer memory failed, by rank: {errors}")


def share(buffer, rank: int, group, offset: int = 0) -> list[int]:
    """Every rank's address of ``buffer``, this rank's (address, IPC handle), mapped on
    the current device. ``offset`` is where the address starts in its allocation. If a
    mapping fails on one rank, every rank closes its own and raises."""
    address, handle = buffer
    handles = exchange(handle, rank, group)
    addresses, error = [], None
    try:
        for peer, raw in enumerate(handles):
            addresses.append(address if peer == rank else open_mem_handle(raw) + offset)
    except (RuntimeError, ValueError) as exc:
        error = str(exc)
    try:
        agree(error, rank, group)
    except RuntimeError:
        close = load_hip_runtime().hipIpcCloseMemHandle
        for peer, ptr in enumerate(addresses):
            if peer != rank:
                close(ctypes.c_void_p(ptr - offset))
        raise
    return addresses


def allocate_guarded(nbytes):
    """Return the flag base, with an IPC-visible guard just before it."""

    address, handle = allocate_shared_buffer_and_handle(nbytes + PREFIX)
    return address + PREFIX, handle


def prepare(rank, pointers, device, offset):
    """Populate the aligned 80 bytes reserved for the guard on this rank."""
    if len(pointers) != 4 or not 0 <= rank < 4 or offset % 16:
        raise ValueError("TP4 needs four IPC addresses and a 16-byte aligned guard")
    records = [p + offset for p in pointers]
    record = torch.zeros(GUARD_BYTES // 4, dtype=torch.int32, device="cpu")
    record[7] = rank
    record[8:16].view(torch.int64).copy_(
        torch.tensor(records, dtype=torch.int64, device="cpu")
    )
    target = torch.as_tensor(DeviceBytes(records[rank], GUARD_BYTES), device=device)
    target.copy_(record.view(torch.uint8))


def release(rank, group, device, *allocations, guarded=(), borrowed=None):
    """Close remote HIP mappings on all ranks before freeing any local owner."""
    import torch.distributed as dist

    tables = [(table, 0) for table in allocations]
    tables.extend((table, PREFIX) for table in guarded)
    if not any(table for table, _ in tables):
        return
    if any(len(a) != 4 for a, _ in tables) or rank not in range(4):
        raise ValueError("each TP4 allocation must contain four peer addresses")
    hip = load_hip_runtime()
    hip.hipIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
    hip.hipFree.argtypes = [ctypes.c_void_p]
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    failures = []
    if borrowed is not None:
        for ptr in borrowed.values():
            rc = hip.hipIpcCloseMemHandle(ptr)
            if rc:
                failures.append(f"hipIpcCloseMemHandle(graph)={rc}")
        borrowed.clear()
    for table, offset in tables:
        for peer, ptr in enumerate(table):
            if peer != rank:
                rc = hip.hipIpcCloseMemHandle(ptr - offset)
                if rc:
                    failures.append(f"hipIpcCloseMemHandle({peer})={rc}")
    dist.barrier(group=group)
    for table, offset in tables:
        rc = hip.hipFree(table[rank] - offset)
        table.clear()
        if rc:
            failures.append(f"hipFree({rank})={rc}")
    if failures:
        raise RuntimeError(", ".join(failures))
