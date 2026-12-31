# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# ``hip_runtime`` and ``allocation_base`` are modified from Inferact/amd-kernels@3b70bbe:
# amd_kernels/common/hip_runtime.py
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
import os
import socket

import torch
import torch.distributed as dist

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
    _fields_ = [("reserved", ctypes.c_byte * 64)]


@functools.cache
def hip_runtime():
    """The HIP runtime torch uses, found through torch's own library. A process can map a
    second, uninitialized copy (UCX and NIXL load one), and /proc/self/maps lists the
    copies by address, not by owner."""
    lib = ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)
    out = ctypes.POINTER(ctypes.c_void_p)
    sig = {
        "hipExtMallocWithFlags": [out, ctypes.c_size_t, ctypes.c_uint],
        "hipMemset": [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t],
        "hipMemGetAddressRange": [
            out,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
        ],
        "hipIpcGetMemHandle": [ctypes.POINTER(_IpcHandle), ctypes.c_void_p],
        "hipIpcOpenMemHandle": [out, _IpcHandle, ctypes.c_uint],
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


def allocate(nbytes: int, *, uncached: bool = True, fine_grained: bool = False) -> int:
    """A buffer on the current device for peers to map, never freed. Uncached and
    ``fine_grained`` (coherent, cached) ones start zeroed. Zeroing a plain cached one could
    leave dirty lines in this GPU's caches, to land later on top of what a peer wrote."""
    flags = _DEVICE_MALLOC_UNCACHED if uncached else 0
    if fine_grained:
        flags = _DEVICE_MALLOC_FINEGRAINED
    size = -(-nbytes // _GRANULE) * _GRANULE
    ptr = ctypes.c_void_p()
    _check(
        hip_runtime().hipExtMallocWithFlags(ctypes.byref(ptr), size, flags),
        f"hipExtMallocWithFlags({size})",
    )
    if ptr.value is None:
        raise RuntimeError("hipExtMallocWithFlags returned a null pointer")
    if flags:
        _check(hip_runtime().hipMemset(ptr, 0, size), "hipMemset")
    return int(ptr.value)


def export_handle(ptr: int) -> bytes:
    """The IPC handle of the allocation that starts at ``ptr``."""
    h = _IpcHandle()
    _check(
        hip_runtime().hipIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(ptr)),
        "hipIpcGetMemHandle",
    )
    return bytes(h)


def allocation_base(ptr: int) -> int:
    """Where the allocation that holds ``ptr`` starts. Handles name whole allocations."""
    base, size = ctypes.c_void_p(), ctypes.c_size_t()
    _check(
        hip_runtime().hipMemGetAddressRange(
            ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(ptr)
        ),
        "hipMemGetAddressRange",
    )
    if base.value is None:
        raise RuntimeError("hipMemGetAddressRange returned a null pointer")
    return int(base.value)


def open_handle(handle: bytes) -> int:
    """Map a peer's allocation on the current device."""
    out = ctypes.c_void_p()
    _check(
        hip_runtime().hipIpcOpenMemHandle(
            ctypes.byref(out),
            _IpcHandle.from_buffer_copy(handle),
            _IPC_MEM_LAZY_ENABLE_PEER_ACCESS,
        ),
        "hipIpcOpenMemHandle",
    )
    if out.value is None:
        raise RuntimeError("hipIpcOpenMemHandle returned a null pointer")
    return int(out.value)


class DeviceBytes:
    """Device memory as bytes, for ``torch.as_tensor``: a view, not an owner."""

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
        self.local = allocate(nbytes, fine_grained=fine_grained)
        self.bytes = torch.as_tensor(DeviceBytes(self.local, nbytes), device=device)
        addresses = [self.local]
        if npes > 1:
            handles: list = [None] * npes
            dist.all_gather_object(
                handles, (nbytes, export_handle(self.local)), group=group
            )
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
                        base = open_handle(handle)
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
        self.bytes = torch.as_tensor(DeviceBytes(self.local, nbytes), device=device)
        self.addresses = torch.tensor(addresses, dtype=torch.int64, device=device)

    def close(self) -> None:
        """Drop the buffer, keeping its memory and peer mappings in ``_RETIRED``
        (idempotent)."""
        if self.local:
            _RETIRED.append((self.local, self._opened))
            self.bytes, self.local, self._opened = None, 0, []
