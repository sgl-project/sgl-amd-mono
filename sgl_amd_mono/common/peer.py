# SPDX-License-Identifier: Apache-2.0
"""Symmetric peer memory for in-kernel TP collectives, through this process's HIP runtime.

``create_shared_buffer`` supports only CUDA. Construction is collective, and all
ranks refuse together. A TP group on one host shares its buffers through HIP IPC
handles; a group that spans hosts (TP8 over two 4-GPU hosts of one UALink pod) shares
them through HIP fabric handles (``hip_fabric``).

Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6 (MIT License,
Copyright (C) 2026, Advanced Micro Devices, Inc.): atom/mono/runtime/peer_memory.py.
"""

from __future__ import annotations

import ctypes
import functools
import socket

import torch
import torch.distributed as dist

_IPC_HANDLE_BYTES = 64
_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 0x1
_DEVICE_MALLOC_UNCACHED = 0x3
# fine-grained (coherent, cached) memory: a peer sees a few-word push sooner than an
# uncached store on gfx1250
_DEVICE_MALLOC_FINEGRAINED = 0x1
# a peer maps an IPC handle in 2 MiB granules, so a partial last granule faults there
_GRANULE = 2 << 20
# closed buffers and their peer mappings, kept until the process exits: on MI355X, pages
# a kernel had used uncached, once freed and reused by ordinary allocations, gave later
# kernels stale cache lines (64-byte runs of zeros or older values)
_RETIRED: list = []


class PeerMemoryError(RuntimeError):
    """The peer handshake failed on this or another rank."""


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * _IPC_HANDLE_BYTES)]


@functools.cache
def hip_runtime():
    """The HIP runtime this process loaded (torch's), not a second copy."""
    path = None
    with open("/proc/self/maps") as maps:
        for line in maps:
            if "libamdhip64" in line:
                path = line.split()[-1]
                break
    lib = ctypes.CDLL(path or "libamdhip64.so", mode=ctypes.RTLD_GLOBAL)
    sig = {
        "hipExtMallocWithFlags": [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint,
        ],
        "hipMemset": [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t],
        "hipFree": [ctypes.c_void_p],
        "hipIpcGetMemHandle": [ctypes.POINTER(_IpcHandle), ctypes.c_void_p],
        "hipIpcOpenMemHandle": [
            ctypes.POINTER(ctypes.c_void_p),
            _IpcHandle,
            ctypes.c_uint,
        ],
        "hipIpcCloseMemHandle": [ctypes.c_void_p],
        "hipGetErrorString": [ctypes.c_int],
    }
    for name, args in sig.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = ctypes.c_char_p if name == "hipGetErrorString" else ctypes.c_int
    return lib


def _check(err: int, what: str) -> None:
    if err:
        msg = hip_runtime().hipGetErrorString(err)
        raise RuntimeError(f"{what}: {msg.decode() if msg else err}")


def _alloc_uncached(nbytes: int, flags: int = _DEVICE_MALLOC_UNCACHED) -> int:
    size = -(-nbytes // _GRANULE) * _GRANULE
    ptr = ctypes.c_void_p()
    _check(
        hip_runtime().hipExtMallocWithFlags(ctypes.byref(ptr), size, flags),
        "hipExtMallocWithFlags",
    )
    _check(hip_runtime().hipMemset(ptr, 0, size), "hipMemset")
    if ptr.value is None:
        raise RuntimeError("hipExtMallocWithFlags returned a null pointer")
    return int(ptr.value)


def _handle(ptr: int) -> bytes:
    h = _IpcHandle()
    _check(
        hip_runtime().hipIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(ptr)),
        "hipIpcGetMemHandle",
    )
    return bytes(ctypes.string_at(ctypes.byref(h), _IPC_HANDLE_BYTES))


def _open(handle: bytes) -> int:
    h = _IpcHandle()
    ctypes.memmove(ctypes.byref(h), handle, _IPC_HANDLE_BYTES)
    out = ctypes.c_void_p()
    _check(
        hip_runtime().hipIpcOpenMemHandle(
            ctypes.byref(out), h, _IPC_MEM_LAZY_ENABLE_PEER_ACCESS
        ),
        "hipIpcOpenMemHandle",
    )
    if out.value is None:
        raise RuntimeError("hipIpcOpenMemHandle returned a null pointer")
    return int(out.value)


class _DeviceBytes:
    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


def _agree(ok: bool, group) -> bool:
    """Whether every rank of ``group`` is ok (a collective every rank must reach)."""
    flag = torch.tensor([int(ok)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def _hosts(group, npes: int) -> list:
    """Every rank's host name (a collective every rank must reach)."""
    hosts: list = [None] * npes
    dist.all_gather_object(hosts, socket.gethostname(), group=group)
    return hosts


class PeerBuffer:
    """One uncached (``fine_grained``: coherent cached) buffer a rank and every peer's
    address (``addresses``, int64 on the device). ``group`` is a CPU (gloo) group of the
    ``npes`` ranks.

    ``transport``: ``"ipc"`` or ``"fabric"``; None picks fabric for a group that spans
    hosts (``hip_fabric.choose_transport``). A fabric buffer is HIP's
    pinned fabric type whatever ``fine_grained`` asks. ``fabric``: the VMM runtime
    (a CPU test injects a fake one)."""

    def __init__(
        self,
        nbytes: int,
        group,
        rank: int,
        npes: int,
        device: torch.device,
        fine_grained: bool = False,
        transport: str | None = None,
        fabric=None,
    ):
        from sgl_amd_mono.common.hip_fabric import FabricRuntime, choose_transport

        self.rank = rank
        self._opened: list[int] = []
        self.transport = "ipc"
        if npes > 1:
            hosts = _hosts(group, npes) if transport is None else ()
            self.transport = choose_transport(hosts, transport)
        if self.transport == "fabric":
            self._init_fabric(
                nbytes, group, rank, npes, device, fabric or FabricRuntime()
            )
            return
        self.local = _alloc_uncached(
            nbytes,
            _DEVICE_MALLOC_FINEGRAINED if fine_grained else _DEVICE_MALLOC_UNCACHED,
        )
        # a view, not an owner of the memory under it
        self.bytes = torch.as_tensor(_DeviceBytes(self.local, nbytes), device=device)
        addresses = [self.local]
        if npes > 1:
            handles: list = [None] * npes
            dist.all_gather_object(handles, (nbytes, _handle(self.local)), group=group)
            addresses, failure = [], None
            try:
                for peer, (size, handle) in enumerate(handles):
                    if size != nbytes:
                        raise RuntimeError(
                            f"rank {peer} offers {size} bytes, this rank {nbytes}: "
                            "the ranks build their buffers in different orders"
                        )
                    if peer == rank:
                        addresses.append(self.local)
                    else:
                        base = _open(handle)
                        self._opened.append(base)
                        addresses.append(base)
            except RuntimeError as err:  # every rank must still reach the agreement
                failure = err
            if not _agree(failure is None, group):
                self.close()
                raise PeerMemoryError(
                    f"peer memory handshake failed on {'this' if failure else 'another'} rank"
                ) from failure
        self.addresses = torch.tensor(addresses, dtype=torch.int64, device=device)

    def _init_fabric(self, nbytes, group, rank, npes, device, fabric) -> None:
        """The group spans hosts: every rank allocates and exports one fabric
        allocation of ``nbytes``, the (handle, size) pairs are gathered over ``group``
        (a CPU group reaches every host), and every rank maps every peer's. A failed
        allocation, export or mapping on any rank raises ``PeerMemoryError`` on all."""
        self.local, mine, failure = 0, None, None
        try:
            local = fabric.allocate(nbytes)
            self.local = local.va
            mine = (fabric.export_handle(local), local.size)
        except Exception as err:  # noqa: BLE001 - every rank must still reach the agreements
            failure = err
        if not _agree(failure is None, group):
            self.close()
            raise PeerMemoryError(
                f"fabric peer memory allocation failed on {'this' if failure else 'another'} rank"
            ) from failure
        pairs: list = [None] * npes
        dist.all_gather_object(pairs, mine, group=group)
        addresses, failure = [], None
        try:
            for peer, (handle, size) in enumerate(pairs):
                if peer == rank:
                    addresses.append(self.local)
                else:
                    mapping = fabric.open_handle(handle, size)
                    self._opened.append(mapping.va)
                    addresses.append(mapping.va)
        except Exception as err:  # noqa: BLE001 - every rank must still reach the agreement
            failure = err
        if not _agree(failure is None, group):
            self.close()
            raise PeerMemoryError(
                f"fabric peer memory mapping failed on {'this' if failure else 'another'} rank"
            ) from failure
        self.bytes = torch.as_tensor(_DeviceBytes(self.local, nbytes), device=device)
        self.addresses = torch.tensor(addresses, dtype=torch.int64, device=device)

    def close(self) -> None:
        """Drop the buffer, keeping its memory and peer mappings in ``_RETIRED``
        (idempotent)."""
        if self.local:
            _RETIRED.append((self.local, self._opened))
            self.bytes, self.local, self._opened = None, 0, []
