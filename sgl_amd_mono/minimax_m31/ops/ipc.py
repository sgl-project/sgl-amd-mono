# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/common/hip_runtime.py
"""HIP device memory shared between the ranks' processes, through the runtime that torch itself uses.

Images ship several ``libamdhip64.so`` copies (/opt/rocm, ``torch/lib``,
triton). A bare ``CDLL("libamdhip64.so")`` resolves through the loader search
path, so once UCX/NIXL (PD KV transfer) has loaded the /opt/rocm copy, ctypes
binds that second, uninitialized runtime instead of the one owning the device
context. The raw HIP calls in this package must all resolve there, as in the
``_C_stable_libtorch`` CMake target.

``allocate_shared_buffer_and_handle`` / ``open_mem_handle`` are vLLM's
``_custom_ops`` of the same names (``csrc/custom_all_reduce.cu``) through ctypes.
"""

import ctypes
import functools
import os

import torch

_HIP_DEVICE_MALLOC_UNCACHED = 0x3  # hip_runtime_api.h: hipDeviceMallocUncached
_HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 1


def load_hip_runtime() -> ctypes.CDLL:
    """Resolve HIP through the same torch extension that owns the allocations."""
    return ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


@functools.cache
def ipc_runtime():
    lib = load_hip_runtime()
    lib.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.hipMemGetAddressRange.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    lib.hipExtMallocWithFlags.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_uint,
    ]
    lib.hipFree.argtypes = [ctypes.c_void_p]
    lib.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]
    lib.hipIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        _IpcHandle,
        ctypes.c_uint,
    ]
    return lib


def _export(ptr) -> bytes:
    handle = _IpcHandle()
    rc = ipc_runtime().hipIpcGetMemHandle(ctypes.byref(handle), ptr)
    if rc:
        raise RuntimeError(f"hipIpcGetMemHandle failed: {rc}")
    # Accessing a c_char field directly truncates the handle at the first NUL.
    return bytes(handle)


def allocation_handle(ptr: int) -> tuple[int, bytes]:
    """Export the base allocation. Views keep their byte offset separately."""
    base, size = ctypes.c_void_p(), ctypes.c_size_t()
    rc = ipc_runtime().hipMemGetAddressRange(
        ctypes.byref(base), ctypes.byref(size), ptr
    )
    if rc:
        raise RuntimeError(f"hipMemGetAddressRange failed: {rc}")
    return base.value, _export(base)


def allocate_pool(nbytes: int, device: torch.device) -> tuple[int, bytes, torch.Tensor]:
    """Return a coarse-grained IPC pool and a non-owning byte view."""

    hip = ipc_runtime()
    ptr = ctypes.c_void_p()
    with torch.cuda.device(device):
        rc = hip.hipMalloc(ctypes.byref(ptr), nbytes)
        if rc:
            raise RuntimeError(f"hipMalloc({nbytes}) failed: {rc}")
        try:
            view = torch.as_tensor(DeviceBytes(ptr.value, nbytes), device=device)
            if view.data_ptr() != ptr.value:
                raise RuntimeError("IPC pool must alias the HIP allocation")
            return ptr.value, _export(ptr), view
        except BaseException:
            hip.hipFree(ptr)
            raise


def allocate_shared_buffer_and_handle(nbytes: int) -> tuple[int, bytes]:
    """A zeroed ``nbytes`` buffer in uncached device memory on the current device
    (``hipExtMallocWithFlags(hipDeviceMallocUncached)``: the flag words the peers
    poll), the caller owns the buffer. Returns its address and raw IPC handle."""
    hip = ipc_runtime()
    ptr = ctypes.c_void_p()
    rc = hip.hipExtMallocWithFlags(
        ctypes.byref(ptr), nbytes, _HIP_DEVICE_MALLOC_UNCACHED
    )
    if rc:
        raise RuntimeError(f"hipExtMallocWithFlags({nbytes}) failed: {rc}")
    try:
        rc = hip.hipMemset(ptr, 0, nbytes)
        if rc:
            raise RuntimeError(f"hipMemset failed: {rc}")
        torch.cuda.synchronize()
        return ptr.value, _export(ptr)
    except BaseException:
        hip.hipFree(ptr)
        raise


def open_pool(handle: bytes, device: torch.device) -> int:
    with torch.cuda.device(device):
        return open_mem_handle(handle)


def open_mem_handle(raw: bytes) -> int:
    """A peer's buffer mapped here (``hipIpcOpenMemHandle``, lazy peer access)."""
    hip = ipc_runtime()
    size = ctypes.sizeof(_IpcHandle)
    if len(raw) != size:
        raise ValueError(f"expected {size} IPC bytes, got {len(raw)}")
    h = _IpcHandle.from_buffer_copy(raw)
    ptr = ctypes.c_void_p()
    rc = hip.hipIpcOpenMemHandle(
        ctypes.byref(ptr), h, _HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS
    )
    if rc:
        raise RuntimeError(f"hipIpcOpenMemHandle failed: {rc}")
    return ptr.value


class DeviceBytes:
    """A byte view of IPC memory. The caller owns the allocation."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }
