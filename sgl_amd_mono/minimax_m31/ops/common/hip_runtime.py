# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Binding to the HIP runtime that torch itself uses.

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
    """A fresh ctypes handle on the HIP runtime to bind.

    Not cached: callers set ``argtypes`` on the function objects of their handle,
    and the all-reduce + norm host, the pull collectives and this module each
    declare ``hipIpcGetMemHandle`` / ``hipIpcOpenMemHandle`` with their own
    ``_IpcHandle`` type. A shared
    ``CDLL`` would share those function objects, so the last caller's argtypes
    would win and the other module's calls would fail ctypes type checks. Each
    ``CDLL`` of the same path reuses the already-loaded library.
    """
    return ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


@functools.cache
def _hip():
    lib = load_hip_runtime()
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


def allocate_shared_buffer_and_handle(nbytes: int) -> tuple[int, bytes]:
    """A zeroed ``nbytes`` buffer in uncached device memory on the current device
    (``hipExtMallocWithFlags(hipDeviceMallocUncached)``: the flag words the peers
    poll), the caller owns the buffer. Returns its address and raw IPC handle."""
    hip = _hip()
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
        h = _IpcHandle()
        rc = hip.hipIpcGetMemHandle(ctypes.byref(h), ptr)
        if rc:
            raise RuntimeError(f"hipIpcGetMemHandle failed: {rc}")
    except BaseException:
        hip.hipFree(ptr)
        raise
    # the raw bytes: a c_char field reads back only up to its first NUL
    return ptr.value, ctypes.string_at(ctypes.addressof(h), ctypes.sizeof(h))


def open_mem_handle(raw: bytes) -> int:
    """A peer's buffer mapped here (``hipIpcOpenMemHandle``, lazy peer access)."""
    hip = _hip()
    h = _IpcHandle()
    if len(raw) != ctypes.sizeof(h):
        raise ValueError(f"expected {ctypes.sizeof(h)} IPC bytes, got {len(raw)}")
    ctypes.memmove(ctypes.addressof(h), raw, len(raw))
    ptr = ctypes.c_void_p()
    rc = hip.hipIpcOpenMemHandle(
        ctypes.byref(ptr), h, _HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS
    )
    if rc:
        raise RuntimeError(f"hipIpcOpenMemHandle failed: {rc}")
    return ptr.value
