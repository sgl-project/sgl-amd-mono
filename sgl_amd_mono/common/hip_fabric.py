# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) pull request 4542 at c7217c23f,
# MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/mono/runtime/hip_fabric.py
"""Peer memory across hosts: HIP virtual memory (VMM) allocations shared through
fabric handles.

A HIP IPC handle (``peer.PeerBuffer`` on one host) does not cross hosts. When the TP
group spans two 4-GPU hosts of one UALink pod (TP8 on MI455X), a rank maps the other
host's memory with the VMM fabric handle type, 64 bytes any process of the pod can
import:

    create    hipMemCreate(requestedHandleType = fabric)  -> a physical allocation
    export    hipMemExportToShareableHandle(.., fabric)    -> 64 bytes, sent to every rank
    import    hipMemImportFromShareableHandle(.., fabric)  -> the peer's physical allocation
    map       hipMemAddressReserve + hipMemMap + hipMemSetAccess (read / write here)

Sizes are whole granules (``hipMemGetAllocationGranularity``). The allocation type is
pinned, the type ATOM uses across hosts; the uncached type is untested there. This module uses ctypes only, so a CPU test can run it over a fake library.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

FABRIC_HANDLE_BYTES = 64  # hipMemFabricHandle_t::data
HANDLE_TYPE_FABRIC = 0x8  # hipMemHandleTypeFabric
ALLOC_TYPE_PINNED = 0x1  # hipMemAllocationTypePinned
LOCATION_DEVICE = 1  # hipMemLocationTypeDevice
ACCESS_READ_WRITE = 3  # hipMemAccessFlagsProtReadWrite
GRANULARITY_RECOMMENDED = 1  # hipMemAllocationGranularityRecommended

FABRIC_SYMBOLS = (
    "hipMemCreate",
    "hipMemExportToShareableHandle",
    "hipMemImportFromShareableHandle",
    "hipMemAddressReserve",
    "hipMemMap",
    "hipMemSetAccess",
)


class _Location(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _AllocFlags(ctypes.Structure):
    _fields_ = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
    ]


class _AllocProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleType", ctypes.c_int),
        ("location", _Location),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", _AllocFlags),
    ]


class _AccessDesc(ctypes.Structure):
    _fields_ = [("location", _Location), ("flags", ctypes.c_int)]


class _FabricHandle(ctypes.Structure):
    _fields_ = [("data", ctypes.c_ubyte * FABRIC_HANDLE_BYTES)]


def choose_transport(hosts, explicit: str | None = None) -> str:
    """The transport of a peer group whose ranks run on ``hosts`` (one host name a
    rank, the same list on every rank): ``"ipc"`` or ``"fabric"``.

    A group on more than one host needs fabric handles; a group on one host keeps HIP
    IPC. ``explicit`` is for a caller that knows better."""
    if explicit is not None:
        if explicit not in ("ipc", "fabric"):
            raise ValueError(
                f"peer transport must be 'ipc' or 'fabric', got {explicit!r}"
            )
        return explicit
    return "fabric" if len(set(hosts)) > 1 else "ipc"


def hip_library():
    """The HIP runtime this process loaded (``peer.hip_runtime``)."""
    from sgl_amd_mono.common.peer import hip_runtime

    return hip_runtime()


def fabric_supported() -> bool:
    """Whether this process's HIP runtime has the VMM fabric-handle calls. Touches no
    device; a missing library or symbol is "not supported", never an error."""
    try:
        lib = hip_library()
        return all(hasattr(lib, name) for name in FABRIC_SYMBOLS)
    except Exception:  # noqa: BLE001 - a host without HIP
        return False


@dataclass
class FabricMapping:
    """One mapped fabric allocation: its virtual address range and its physical handle."""

    va: int
    size: int
    mem_handle: int


class FabricRuntime:
    """The VMM calls of the peer buffers over a ctypes HIP library (``library`` and
    ``device`` are injectable for a CPU test)."""

    def __init__(self, library=None, device: int | None = None) -> None:
        self._library = library
        self._device = device
        self._configured = None

    def library(self):
        if self._library is None:
            self._library = hip_library()
        if self._configured is not self._library:
            self._configure(self._library)
            self._configured = self._library
        return self._library

    @staticmethod
    def _configure(lib) -> None:
        vp, st, ull, ci = (
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_ulonglong,
            ctypes.c_int,
        )
        sig = {
            "hipMemGetAllocationGranularity": [
                ctypes.POINTER(st),
                ctypes.POINTER(_AllocProp),
                ci,
            ],
            "hipMemCreate": [ctypes.POINTER(vp), st, ctypes.POINTER(_AllocProp), ull],
            "hipMemExportToShareableHandle": [vp, vp, ci, ull],
            "hipMemImportFromShareableHandle": [ctypes.POINTER(vp), vp, ci],
            "hipMemAddressReserve": [ctypes.POINTER(vp), st, st, vp, ull],
            "hipMemMap": [vp, st, st, vp, ull],
            "hipMemSetAccess": [vp, st, ctypes.POINTER(_AccessDesc), st],
            "hipMemUnmap": [vp, st],
            "hipMemAddressFree": [vp, st],
            "hipMemRelease": [vp],
            "hipMemset": [vp, ci, st],
        }
        for name, argtypes in sig.items():
            fn = getattr(lib, name)
            fn.restype = ctypes.c_int
            fn.argtypes = argtypes

    def device(self) -> int:
        if self._device is None:
            import torch

            self._device = int(torch.cuda.current_device())
        return self._device

    @staticmethod
    def check(error: int, operation: str) -> None:
        if int(error) != 0:
            raise RuntimeError(f"{operation} failed: hipError({int(error)})")

    def _prop(self, alloc_type: int) -> _AllocProp:
        return _AllocProp(
            alloc_type,
            HANDLE_TYPE_FABRIC,
            _Location(LOCATION_DEVICE, self.device()),
            None,
            _AllocFlags(0, 0, 0),
        )

    def granularity(self, alloc_type: int = ALLOC_TYPE_PINNED) -> int:
        gran = ctypes.c_size_t(0)
        prop = self._prop(alloc_type)
        self.check(
            self.library().hipMemGetAllocationGranularity(
                ctypes.byref(gran), ctypes.byref(prop), GRANULARITY_RECOMMENDED
            ),
            "hipMemGetAllocationGranularity",
        )
        if gran.value <= 0:
            raise RuntimeError("hipMemGetAllocationGranularity returned 0")
        return int(gran.value)

    def _map(self, mem_handle: int, size: int, gran: int) -> int:
        lib = self.library()
        va = ctypes.c_void_p(0)
        self.check(
            lib.hipMemAddressReserve(ctypes.byref(va), size, gran, None, 0),
            "hipMemAddressReserve",
        )
        try:
            self.check(
                lib.hipMemMap(va, size, 0, ctypes.c_void_p(mem_handle), 0), "hipMemMap"
            )
            access = _AccessDesc(
                _Location(LOCATION_DEVICE, self.device()), ACCESS_READ_WRITE
            )
            self.check(
                lib.hipMemSetAccess(va, size, ctypes.byref(access), 1),
                "hipMemSetAccess",
            )
        except Exception:
            lib.hipMemUnmap(va, size)
            lib.hipMemAddressFree(va, size)
            raise
        return int(va.value)

    def allocate(
        self, nbytes: int, alloc_type: int = ALLOC_TYPE_PINNED
    ) -> FabricMapping:
        """``nbytes`` (whole granules, at least one) of zeroed, exportable fabric
        memory, mapped here."""
        if nbytes <= 0:
            raise ValueError(f"allocation size must be positive, got {nbytes}")
        lib = self.library()
        gran = self.granularity(alloc_type)
        size = -(-int(nbytes) // gran) * gran
        prop = self._prop(alloc_type)
        mh = ctypes.c_void_p(0)
        self.check(
            lib.hipMemCreate(ctypes.byref(mh), size, ctypes.byref(prop), 0),
            "hipMemCreate(fabric)",
        )
        va = 0
        try:
            va = self._map(int(mh.value or 0), size, gran)
            self.check(lib.hipMemset(ctypes.c_void_p(va), 0, size), "hipMemset")
        except Exception:
            if va:  # _map unmaps and frees its range when it fails
                lib.hipMemUnmap(ctypes.c_void_p(va), size)
                lib.hipMemAddressFree(ctypes.c_void_p(va), size)
            lib.hipMemRelease(mh)
            raise
        return FabricMapping(va=va, size=size, mem_handle=int(mh.value or 0))

    def export_handle(self, mapping: FabricMapping) -> bytes:
        """The 64-byte fabric handle of a local allocation (what the peers import)."""
        fh = _FabricHandle()
        self.check(
            self.library().hipMemExportToShareableHandle(
                ctypes.byref(fh),
                ctypes.c_void_p(mapping.mem_handle),
                HANDLE_TYPE_FABRIC,
                0,
            ),
            "hipMemExportToShareableHandle(fabric)",
        )
        return bytes(bytearray(fh.data))

    def open_handle(
        self, handle: bytes, size: int, alloc_type: int = ALLOC_TYPE_PINNED
    ) -> FabricMapping:
        """Map a peer's allocation from its 64-byte handle and its size."""
        if len(handle) != FABRIC_HANDLE_BYTES:
            raise ValueError(
                f"expected a {FABRIC_HANDLE_BYTES}-byte fabric handle, got {len(handle)} bytes"
            )
        fh = _FabricHandle()
        ctypes.memmove(ctypes.byref(fh), bytes(handle), FABRIC_HANDLE_BYTES)
        lib = self.library()
        mh = ctypes.c_void_p(0)
        self.check(
            lib.hipMemImportFromShareableHandle(
                ctypes.byref(mh), ctypes.byref(fh), HANDLE_TYPE_FABRIC
            ),
            "hipMemImportFromShareableHandle(fabric)",
        )
        try:
            va = self._map(int(mh.value or 0), int(size), self.granularity(alloc_type))
        except Exception:
            lib.hipMemRelease(mh)
            raise
        return FabricMapping(va=va, size=int(size), mem_handle=int(mh.value or 0))
