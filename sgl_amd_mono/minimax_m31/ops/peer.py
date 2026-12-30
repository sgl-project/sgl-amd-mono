# SPDX-License-Identifier: Apache-2.0
"""TP4 setup, guard records and IPC teardown.

Each rank writes its own wait record before the communicator's first barrier.
Word seven holds the writer rank. Four 64-bit IPC addresses
follow, then four system-scope error flags, one per possible failing rank.
Each pointer is the peer address *as seen by the writer*.
"""

import ctypes

import torch

from .compiled import available
from .ipc import (
    DeviceBytes,
    allocate_pool,
    allocate_shared_buffer_and_handle,
    ipc_runtime,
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
        raise RuntimeError(f"sharing peer memory failed, by rank: {errors}")


def connect(rank: int, group, buffers, error=None, offsets=None) -> list[list[int]]:
    """Map the peers' copies of ``buffers``, this rank's (base, IPC handle) pairs, on the
    current device. Returns the four addresses of each, ``offsets`` past its base. If one
    rank has an ``error`` or can't map, every rank closes its mappings and raises."""
    import torch.distributed as dist

    agree(error, rank, group)
    offsets = offsets or [0] * len(buffers)
    tables = [[base + offset] * 4 for (base, _), offset in zip(buffers, offsets)]
    handles = exchange([handle for _, handle in buffers], rank, group)
    opened = []
    try:
        for peer in (peer for peer in range(4) if peer != rank):
            for table, raw, offset in zip(tables, handles[peer], offsets):
                opened.append(open_mem_handle(raw))
                table[peer] = opened[-1] + offset
    except (RuntimeError, ValueError) as exc:
        error = str(exc)
    try:
        agree(error, rank, group)
    except RuntimeError:
        for ptr in opened:
            load_hip_runtime().hipIpcCloseMemHandle(ctypes.c_void_p(ptr))
        dist.barrier(group=group)  # the caller may free what the peers had mapped
        raise
    return tables


def share(rank: int, group, *sizes: int, pools=(), guarded=()) -> list[list[int]]:
    """Allocate buffers of these byte sizes on every rank and connect them: ``pools``
    (coarse-grained), then ``sizes`` (uncached), then ``guarded`` (uncached, with a guard
    before the address). If one rank fails, every rank frees its buffers and raises."""
    device = torch.device("cuda", torch.cuda.current_device())
    offsets = [0] * (len(pools) + len(sizes)) + [PREFIX] * len(guarded)
    owned, error = [], None
    try:
        for size in pools:
            owned.append(allocate_pool(size, device)[:2])
        for size in (*sizes, *(size + PREFIX for size in guarded)):
            owned.append(allocate_shared_buffer_and_handle(size))
    except RuntimeError as exc:
        error = str(exc)
    try:
        return connect(rank, group, owned, error, offsets)
    except RuntimeError:
        for base, _ in owned:
            load_hip_runtime().hipFree(ctypes.c_void_p(base))
        raise


def check_device(device) -> None:
    """Verify the device and stream before entering a collective."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("HIP IPC requires a CUDA device on ROCm")
    selected = torch.cuda.current_device()
    if device.index is not None and device.index != selected:
        raise ValueError("select the requested device before initializing TP4 IPC")
    stream = torch.cuda.Stream(device=device)
    stream.synchronize()
    lib = ipc_runtime()
    current = ctypes.c_int(-1)
    if (
        lib.hipGetDevice(ctypes.byref(current))
        or current.value != selected
        or lib.hipStreamQuery(ctypes.c_void_p(stream.cuda_stream))
    ):
        raise RuntimeError("TP4 IPC device or stream mismatch")


def blocker(group, device, local_error=None) -> str | None:
    """Reach the same decision on every peer before opening any mappings."""
    import torch.distributed as dist

    if dist.get_world_size(group) != 4:
        return "peer memory requires four ranks"
    if local_error is None and not available():
        local_error = "needs gfx950 with FlyDSL"
    rank = dist.get_rank(group)
    peers = exchange(device.index, rank, group)
    try:
        if len(set(peers)) != 4 or not all(
            torch.cuda.can_device_access_peer(device.index, other)
            for other in peers
            if other != device.index
        ):
            local_error = "expected four peer-accessible devices"
        else:
            check_device(device)
    except (RuntimeError, OSError, ValueError) as exc:
        local_error = str(exc)
    return next((r for r in exchange(local_error, rank, group) if r), None)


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
