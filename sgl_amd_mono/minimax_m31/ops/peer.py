# SPDX-License-Identifier: Apache-2.0
"""TP4 setup: buffers every rank allocates and maps, and the guard record in them.

Each rank writes its own wait record before the communicator's first barrier.
Word seven holds the writer rank. Four 64-bit IPC addresses
follow, then four system-scope error flags, one per possible failing rank.
Each pointer is the peer address *as seen by the writer*.

Buffers and mappings live until the process exits, and a failure here ends the server,
so nothing is freed.
"""

import ctypes

import torch

from sgl_amd_mono.common.peer import (
    DeviceBytes,
    allocate,
    export_handle,
    hip_runtime,
    open_handle,
)

from .compiled import available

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
    current device. Returns the four addresses of each, ``offsets`` past its base. Every
    rank raises if one has an ``error`` or can't map."""
    agree(error, rank, group)
    offsets = offsets or [0] * len(buffers)
    tables = [[base + offset] * 4 for (base, _), offset in zip(buffers, offsets)]
    handles = exchange([handle for _, handle in buffers], rank, group)
    try:
        for peer in (peer for peer in range(4) if peer != rank):
            for table, handle, offset in zip(tables, handles[peer], offsets):
                table[peer] = open_handle(handle) + offset
    except RuntimeError as exc:
        error = str(exc)
    agree(error, rank, group)
    return tables


def share(rank: int, group, *sizes: int, pools=(), guarded=()) -> list[list[int]]:
    """Allocate buffers of these byte sizes on every rank and connect them: ``pools``
    (cached), then ``sizes`` (uncached), then ``guarded`` (uncached, with a guard before
    the address)."""
    offsets = [0] * (len(pools) + len(sizes)) + [PREFIX] * len(guarded)
    buffers, error = [], None
    try:
        bases = [allocate(size, uncached=False) for size in pools]
        bases += [allocate(size) for size in sizes]
        bases += [allocate(size + PREFIX) for size in guarded]
        torch.cuda.synchronize()
        buffers = [(base, export_handle(base)) for base in bases]
    except RuntimeError as exc:
        error = str(exc)
    return connect(rank, group, buffers, error, offsets)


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
    lib = hip_runtime()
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


def write_guard(rank, pointers, device, offset):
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
