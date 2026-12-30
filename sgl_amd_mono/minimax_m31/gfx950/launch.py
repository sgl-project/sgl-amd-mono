# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/common/tensor_shim.py
#   amd_kernels/common/hip_runtime.py
#   amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/host_stream.py
"""Launching a compiled kernel: the HIP runtime, streams, peer buffers, weight shuffles and page views."""

import contextlib
import ctypes
import functools
import os
from importlib.util import find_spec

import torch

# Host helpers shared by every operator: the device check, a raw pointer argument, and compile once then dispatch.

# kernel arguments (<= 48 bytes) preloaded into SGPRs instead of s_load'ed before the first loads
PRELOAD_HINTS = {
    "llvm_options": {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    }
}


def available() -> bool:
    """gfx950 with FlyDSL importable."""
    return (
        torch.cuda.is_available()
        and "gfx950" in torch.cuda.get_device_properties(0).gcnArchName
        and find_spec("flydsl") is not None
    )


def ptr_arg(t: torch.Tensor, dtype=None):
    """Wrap a torch.Tensor as an fx.Pointer (PointerJitArg) for kernel launch."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    if dtype is None:
        dtype = fx.Uint8
    if type(t).__name__ == "FakeTensor" or "fake_tensor" in type(t).__module__:
        return flyc.from_c_void_p(dtype, 0)
    return flyc.from_c_void_p(dtype, t.data_ptr())


def run_compiled(exe, *args, waves_per_eu: int | None = None):
    """Compile and run on the first call, dispatch the cached CompiledFunction afterwards.

    ``waves_per_eu``: the occupancy the register allocator must leave room for.
    """
    cf = getattr(exe, "_cf", None)
    if cf is not None:
        cf(*args)
        return
    import flydsl.compiler as flyc
    from flydsl._mlir import ir

    build = (
        flyc.compile[{"waves_per_eu": waves_per_eu}] if waves_per_eu else flyc.compile
    )
    try:
        exe._cf = build(exe, *args)
    except Exception:
        # A failed compile leaves its ir.Context entered, and a retry would build into it.
        with contextlib.suppress(Exception):
            while ir.Context.current is not None:
                ir.Context.current.__exit__(None, None, None)
        raise


# Binding to the HIP runtime that torch itself uses.
#
# Images ship several ``libamdhip64.so`` copies (/opt/rocm, ``torch/lib``,
# triton). A bare ``CDLL("libamdhip64.so")`` resolves through the loader search
# path, so once UCX/NIXL (PD KV transfer) has loaded the /opt/rocm copy, ctypes
# binds that second, uninitialized runtime instead of the one owning the device
# context. The raw HIP calls in this package must all resolve there, as in the
# ``_C_stable_libtorch`` CMake target.
#
# ``allocate_shared_buffer_and_handle`` / ``open_mem_handle`` are vLLM's
# ``_custom_ops`` of the same names (``csrc/custom_all_reduce.cu``) through ctypes.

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


# The current HIP stream's raw handle for the launches' ``fx.Stream`` argument: ``torch.cuda.current_stream()``
# builds a Stream object per call, which host-bound eager prefill calls feel.


def current_stream() -> int:
    """The current device's current stream (the capture stream inside a graph capture), as the raw handle
    ``torch.cuda.current_stream().cuda_stream``."""
    return torch._C._cuda_getCurrentRawStream(torch._C._cuda_getDevice())


# TP4 setup, guard records and IPC teardown.
#
# Each rank writes its own wait record before the communicator's first barrier.
# Word seven holds the writer rank. Four 64-bit IPC addresses
# follow, then four system-scope error flags, one per possible failing rank.
# Each pointer is the peer address *as seen by the writer*.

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


def allocate_guarded(nbytes):
    """Return the flag base, with an IPC-visible guard just before it."""

    address, handle = allocate_shared_buffer_and_handle(nbytes + PREFIX)
    return address + PREFIX, handle


def open_guarded(handle):

    return open_mem_handle(handle) + PREFIX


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
    import ctypes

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


# Pack MXFP8 weights and E8M0 scales in the layouts read by gfx950 MFMA.


def shuffle_weight(x: torch.Tensor, layout: tuple[int, int] = (16, 16)) -> torch.Tensor:
    """Tile 16 output rows together, keeping each lane's 16 input bytes contiguous."""
    if layout != (16, 16) or x.element_size() != 1:
        raise ValueError("expected 16x16 MXFP8 weight tiles")
    n, k = x.shape
    if n % 16 or k % 32:
        raise ValueError(f"cannot pack a {n}x{k} matrix into 16x32 tiles")
    out = x.view(n // 16, 16, k // 16, 16).transpose(1, 2).contiguous().view_as(x)
    out.is_shuffled = True
    out.aiter_shuffle_layout = layout
    out.aiter_shuffle_is_guinterleave = False
    return out


def shuffle_scale(
    src: torch.Tensor,
    experts_cnt: int | None = None,
    is_guinterleave: bool = False,
    gate_up: bool = False,
) -> torch.Tensor:
    """Pack E8M0 exponents for a 32-row by 8-block MFMA scale tile.

    Dense tiles pad to 256 rows. For interleaved gate and up projections the
    low bit of each tile address selects the projection within the expert.
    """
    if src is None or src.dtype == torch.float32:
        return src
    if src.ndim != 2 or src.element_size() != 1:
        raise ValueError("expected a matrix of E8M0 exponents")
    rows, cols = src.shape
    stride = (cols + 7) // 8 * 8
    if is_guinterleave:
        if not experts_cnt or experts_cnt < 1 or rows % (32 * experts_cnt):
            raise ValueError("expected a whole number of 32-row tiles per expert")
        padded = rows
    else:
        padded = (rows + 255) // 256 * 256
        experts_cnt = 1
    if (padded, stride) != (rows, cols):
        # E8M0 encodes 2**0 with exponent 127.
        scale = src.new_empty((padded, stride))
        scale.view(torch.uint8).fill_(127)
        scale[:rows, :cols] = src
        src = scale
    tiles = padded // (32 * experts_cnt)
    if gate_up:
        view = src.view(experts_cnt, 2, tiles, 16, stride // 8, 2, 4)
        packed = view.permute(0, 2, 4, 6, 3, 5, 1)
    else:
        view = src.view(experts_cnt, tiles, 2, 16, stride // 8, 2, 4)
        packed = view.permute(0, 1, 4, 6, 3, 5, 2)
    out = packed.contiguous().view_as(src)
    if is_guinterleave:
        out.gate_up_interleave = gate_up
    return out


def shuffle_scale_a16w4(
    src: torch.Tensor, experts_cnt: int, gate_up: bool
) -> torch.Tensor:
    return shuffle_scale(src, experts_cnt, is_guinterleave=True, gate_up=gate_up)


def e8m0_shuffle(scale: torch.Tensor) -> torch.Tensor:
    return shuffle_scale(scale)


# Metadata views over MiniMax NVFP4 page slabs.

PAGE_TOKENS = 128
INDEX_DIM = 128
INDEX_TOPK = 16


def score_width(max_seq_len: int) -> int:
    """One score per page, padded to a power of two and at least one 64-page tile."""
    last_page = max(0, max_seq_len - 1) // PAGE_TOKENS
    return max(64, 1 << last_page.bit_length())


def main_slab(k, v):
    """Only the contiguous MSA-v1 slab has the offsets used by the packer."""
    first = k.payload
    n = first.shape[0]
    if n < 1 or first.data_ptr() % 16:
        return None
    expected = (
        (k.payload, 0, 64),
        (k.scales, 8192, 8),
        (v.payload, 9216, 64),
        (v.scales, 17408, 8),
    )
    for t, offset, dim in expected:
        if (
            t.dtype != torch.uint8
            or t.device != first.device
            or t.shape != (n, 1, PAGE_TOKENS, dim)
            or t.stride(0) != 18432
            or t.stride(2) != dim
            or t.stride(3) != 1
            or t.untyped_storage().data_ptr() != first.untyped_storage().data_ptr()
            or t.data_ptr() != first.data_ptr() + offset
        ):
            return None
    return first.as_strided((n, 18432), (18432, 1))


def index_pages(cache) -> torch.Tensor:
    # MiniMaxM3Nvfp4IndexKPool packs 8192 code bytes and 1024 scale
    # bytes consecutively. The library accepts a view of the whole page.
    codes, scales = cache.payload, cache.scales
    if not (
        codes.dtype == scales.dtype == torch.uint8
        and codes.stride() == (9216, 64, 1)
        and scales.stride() == (9216, 8, 1)
        and codes.shape[1:] == (PAGE_TOKENS, 64)
        and scales.shape == (codes.size(0), PAGE_TOKENS, 8)
        and codes.device == scales.device
        and scales.untyped_storage().data_ptr() == codes.untyped_storage().data_ptr()
        and scales.data_ptr() == codes.data_ptr() + 8192
    ):
        raise ValueError(
            "Expected contiguous NVFP4 index pages with 9216 bytes per page"
        )
    return codes.as_strided((codes.shape[0], PAGE_TOKENS, 72), (9216, 72, 1))


def page_table(req_to_token, request_ids, max_seqlen):
    slots = req_to_token[request_ids.long(), :max_seqlen:PAGE_TOKENS]
    return (
        torch.div(slots, PAGE_TOKENS, rounding_mode="floor")
        .to(torch.int32)
        .contiguous()
    )
