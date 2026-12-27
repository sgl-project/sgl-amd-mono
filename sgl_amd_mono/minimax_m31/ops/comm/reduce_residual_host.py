# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph input registration and four-slot expert reduction for MiniMax decode.

Each captured input gets a stable row in the peer address table. The slot path
stages directly into one peer allocation per rank and needs no registration.
"""

import contextlib
import ctypes
import functools

import torch
import torch.distributed as dist

from ..common import hip_runtime as ops
from ..common import peers as ipc
from ..common.hip_runtime import load_hip_runtime
from ..common.launch import run_compiled
from ..norm.add import _f32_bits, _out_or_empty, code_tile_rows_for
from .kernels import reduce_residual_common as _c
from .kernels import reduce_residual_slots4 as _slots4
from .kernels import reduce_residual_slots4_oneshot as _slots4_1x
from .kernels import reduce_residual_slots4_reducer as _slots4_reducer
from .kernels import reduce_residual_slots4_stream as _slots4_stream

WORLD = _c.WORLD
H = _c.H
MAX_ENTRIES = 1 << 15  # captured calls (rows of the address table)

MAX_DECODE_ROWS = 1024

_S4_STREAM_MIN = 161


def _int8_s4_cfg(rows: int) -> tuple[int, int | None, bool]:
    """(rpw, sub_s, p2_push) of the four-slot kernel for 161 to 1024 rows; the grid stays within 224 workgroups."""
    if rows <= 448:
        return 2, 1, False
    if rows <= 832:
        return 4, 2, False
    return 4, 2, True


@functools.cache
def _small_slots(oneshot, wave_handoffs, scoped_ftz, reducer_only):
    if oneshot:
        return _slots4_1x.compile_slots4_ar_add_rmsnorm_mxfp8_oneshot()
    if reducer_only:
        return _slots4_reducer.compile_slots4_ar_add_rmsnorm_mxfp8_reducer()
    return _slots4.compile_slots4_ar_add_rmsnorm_mxfp8(1, wave_handoffs, scoped_ftz)


@functools.lru_cache(maxsize=None)
def _slots4_int8_kernel(
    rpw: int, wave_handoffs: bool, use_e8m0: bool, owned_res: bool = True
):
    from .kernels.reduce_residual_slots4_int8 import (
        compile_slots4_ar_add_rmsnorm_mxfp8_int8,
    )

    return compile_slots4_ar_add_rmsnorm_mxfp8_int8(
        rpw=rpw, wave_handoffs=wave_handoffs, use_e8m0=use_e8m0, owned_res=owned_res
    )


@functools.lru_cache(maxsize=None)
def _slots4_stream_int8_kernel(
    rpw: int,
    use_e8m0: bool,
    owned_res: bool = True,
    sub_s: int | None = None,
    p2_push: bool = False,
):
    from .kernels.reduce_residual_slots4_stream_int8 import (
        compile_slots4_ar_add_rmsnorm_mxfp8_stream_int8,
    )

    return compile_slots4_ar_add_rmsnorm_mxfp8_stream_int8(
        rpw=rpw, use_e8m0=use_e8m0, owned_res=owned_res, sub_s=sub_s, p2_push=p2_push
    )


def _slot_kernel(rows, owned):
    if rows >= _S4_STREAM_MIN:
        rpw, sub_s, push = _int8_s4_cfg(rows)
        return _slots4_stream_int8_kernel(rpw, False, owned, sub_s, push)
    if rows >= 128:
        return _slots4_int8_kernel(1, True, False, owned)
    # Below 128 rows peer hand-offs win from 29, register FTZ through 96.
    return _small_slots(rows <= 14, rows >= 29, rows <= 96, 29 <= rows <= 64)


class _DevicePointer:
    """A raw device allocation as a tensor (``__cuda_array_interface__``)."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


@functools.cache
def _hip():
    lib = load_hip_runtime()
    lib.hipMemGetAddressRange.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    lib.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]
    lib.hipIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        _IpcHandle,
        ctypes.c_uint,
    ]
    return lib


def _alloc_handle(ptr: int) -> tuple[int, bytes]:
    """(base of the allocation holding ptr, its IPC handle's 64 raw bytes)."""
    hip = _hip()
    base, size = ctypes.c_void_p(), ctypes.c_size_t()
    rc = hip.hipMemGetAddressRange(ctypes.byref(base), ctypes.byref(size), ptr)
    if rc:
        raise RuntimeError(f"hipMemGetAddressRange failed: {rc}")
    h = _IpcHandle()
    rc = hip.hipIpcGetMemHandle(ctypes.byref(h), base)
    if rc:
        raise RuntimeError(f"hipIpcGetMemHandle failed: {rc}")
    # the raw bytes: a c_char field reads back only up to its first NUL
    return base.value, ctypes.string_at(ctypes.addressof(h), ctypes.sizeof(h))


def check_ipc(device):
    """Verify the device, stream and allocator before entering a collective."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("HIP IPC requires a CUDA device on ROCm")
    selected = torch.cuda.current_device()
    if device.index is not None and device.index != selected:
        raise ValueError("select the requested device before initializing TP4 IPC")
    stream = torch.cuda.Stream(device=device)
    stream.synchronize()
    runtime = load_hip_runtime()
    expected = ctypes.cast(runtime.hipGetDevice, ctypes.c_void_p).value
    # The two independently typed IPC bindings must resolve to the same
    # runtime as PyTorch, even when another extension loads a second HIP.
    for lib in (ops._hip(), _hip()):
        current = ctypes.c_int(-1)
        if (
            ctypes.cast(lib.hipGetDevice, ctypes.c_void_p).value != expected
            or lib.hipGetDevice(ctypes.byref(current))
            or current.value != selected
            or lib.hipStreamQuery(ctypes.c_void_p(stream.cuda_stream))
        ):
            raise RuntimeError("TP4 IPC runtime, device or stream mismatch")
    sample = torch.empty((320, 6144), dtype=torch.bfloat16, device=device)
    _alloc_handle(sample.data_ptr())


def _open_handle(raw: bytes) -> int:
    hip = _hip()
    h = _IpcHandle()
    ctypes.memmove(ctypes.addressof(h), raw, len(raw))
    ptr = ctypes.c_void_p()
    rc = hip.hipIpcOpenMemHandle(ctypes.byref(ptr), h, 1)  # lazy peer access
    if rc:
        raise RuntimeError(f"hipIpcOpenMemHandle failed: {rc}")
    return ptr.value


def exchange(obj, rank: int, group) -> list:
    """Every rank's ``obj`` (broadcasts on the CPU group: all_gather_object fails
    on gloo under inference mode)."""
    out = [[None] for _ in range(WORLD)]
    out[rank][0] = obj
    ranks = sorted(dist.get_process_group_ranks(group=group))
    for i, r in enumerate(ranks):
        dist.broadcast_object_list(out[i], src=r, group=group, device="cpu")
    return [o[0] for o in out]


class ArNormComm:
    def __init__(self, rank: int, group, device: torch.device):
        self.rank, self.group, self.device = rank, group, device
        ptr, handle = ipc.allocate_guarded(_c.BUF_BYTES)
        peers = exchange(handle, rank, group)
        self.bufs = [
            ptr if r == rank else ipc.open_guarded(peers[r]) for r in range(WORLD)
        ]
        flags = torch.as_tensor(_DevicePointer(ptr, _c.FLAG_BYTES), device=device)
        flags.zero_()
        self.counts = torch.zeros(_c.MAX_ROWS, dtype=torch.int32, device=device)
        self.table = torch.zeros((MAX_ENTRIES, WORLD), dtype=torch.int64, device=device)
        self._inputs: list[int] = []  # this rank's input address per table row
        self._filled = 0
        self._opened: dict[bytes, int] = {}
        self.capturing = False
        ipc.prepare(rank, self.bufs, device, -ipc.PREFIX)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def close(self):
        ipc.release(
            self.rank,
            self.group,
            self.device,
            guarded=(self.bufs,),
            borrowed=self._opened,
        )

    @contextlib.contextmanager
    def capture(self):
        """Around graph capture (every rank, same captures): the fused calls
        recorded inside take table rows, filled when it exits."""
        self.capturing = True
        try:
            yield
        finally:
            self.capturing = False
            self.register_graph_buffers()

    def _row(self, x: torch.Tensor) -> int:
        n = len(self._inputs)
        assert n < MAX_ENTRIES, "allreduce_add_rmsnorm: address table full"
        self._inputs.append(x.data_ptr())
        return self.table.data_ptr() + n * WORLD * 8

    def register_graph_buffers(self) -> None:
        """Fill the rows taken since the last call with the 4 ranks' input
        addresses (a collective: the ranks captured the same calls in order)."""
        new = self._inputs[self._filled :]
        counts = exchange(len(new), self.rank, self.group)
        assert len(set(counts)) == 1, (
            f"allreduce_add_rmsnorm: captured calls differ {counts}"
        )
        if not new:
            return
        handles: list[bytes] = []
        index: dict[int, int] = {}
        metas = []
        for p in new:
            base, raw = _alloc_handle(p)
            if base not in index:
                index[base] = len(handles)
                handles.append(raw)
            metas.append((index[base], p - base))
        every = exchange((handles, metas), self.rank, self.group)
        rows = torch.empty((len(new), WORLD), dtype=torch.int64)
        for r, (hs, ms) in enumerate(every):
            if r == self.rank:
                rows[:, r] = torch.tensor(new, dtype=torch.int64)
                continue
            bases = []
            for raw in hs:
                if raw not in self._opened:
                    self._opened[raw] = _open_handle(raw)
                bases.append(self._opened[raw])
            rows[:, r] = torch.tensor([bases[i] + off for i, off in ms])
        self.table[self._filled : self._filled + len(new)].copy_(rows)
        torch.cuda.synchronize(self.device)
        self._filled += len(new)


class SlotsArNormComm:
    """The communicator of ``slots4_ar_add_rmsnorm_mxfp8`` (a collective on the TP CPU group, once per rank).

    One uncached buffer per rank (flags, reduced rows, staged partials; the one-shot and streaming domains disjoint)
    mapped by the peers, and the per-row call counts. The kernels read no peer input, so calls need
    no registration: eager or captured alike. One communicator per stream; the call order must match on all ranks."""

    def __init__(self, rank: int, group, device: torch.device):
        self.rank, self.group, self.device = rank, group, device
        ptr, handle = ipc.allocate_guarded(
            _slots4_1x.ONESHOT_BUF_BYTES + ipc.PREFIX + _slots4_stream.STREAM_BUF_BYTES
        )
        peers = exchange(handle, rank, group)
        self.bufs = [
            ptr if r == rank else ipc.open_guarded(peers[r]) for r in range(WORLD)
        ]
        self.stream_bufs = [
            b + _slots4_1x.ONESHOT_BUF_BYTES + ipc.PREFIX for b in self.bufs
        ]
        ipc.prepare(rank, self.bufs, device, _slots4_1x.ONESHOT_BUF_BYTES)
        self.counts = torch.zeros(
            _slots4_stream.MAX_ROWS, dtype=torch.int32, device=device
        )
        ipc.prepare(rank, self.bufs, device, -ipc.PREFIX)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def close(self):
        ipc.release(self.rank, self.group, self.device, guarded=(self.bufs,))

    @staticmethod
    def supports(rows):
        return 0 < rows <= MAX_DECODE_ROWS

    def warm_up(self, weight, eps):
        # One call per distinct kernel key. Only two-phase reductions use ownership.
        for rows in (8, 16, 32, 68, 100, 128, 164, 452, 836):
            slots = torch.zeros((rows, 4, H), dtype=torch.bfloat16, device=self.device)
            row = torch.zeros((rows, H), dtype=torch.bfloat16, device=self.device)
            for owned in (False, True) if rows >= 128 else (False,):
                self.slots4_ar_add_rmsnorm_mxfp8(
                    slots, row, row, weight, eps, 16, owned_residual=owned
                )
        torch.cuda.synchronize(self.device)

    def slots4_ar_add_rmsnorm_mxfp8(
        self,
        slots: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        code_tile_rows: int | None = None,
        q_out: torch.Tensor | None = None,
        scale_out: torch.Tensor | None = None,
        res_out: torch.Tensor | None = None,
        *,
        gemm_weight: torch.Tensor | None = None,
        owned_residual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Combine four expert slots and one shared contribution into tiled MXFP8."""
        rows = slots.shape[0]
        if gemm_weight is not None:  # the layout that GEMM reads at this row count
            code_tile_rows = code_tile_rows_for(rows, gemm_weight)
        assert code_tile_rows is not None
        assert self.supports(rows), rows
        assert slots.shape == (rows, 4, H) and slots.dtype == torch.bfloat16
        assert shared.shape == (rows, H) and shared.dtype == torch.bfloat16
        assert slots.is_contiguous() and shared.is_contiguous()
        assert residual.shape == (rows, H) and residual.dtype == torch.bfloat16
        assert residual.stride(1) == 1 and residual.stride(0) % 8 == 0
        assert weight.dtype == torch.bfloat16 and weight.is_contiguous()
        if code_tile_rows <= 0 or code_tile_rows % 16:
            raise ValueError("MiniMax decode requires a tiled MXFP8 QKV projection")
        tiled = (rows + code_tile_rows - 1) // code_tile_rows * code_tile_rows
        q = _out_or_empty(q_out, (tiled, H), torch.float8_e4m3fn, self.device)
        scale = _out_or_empty(
            scale_out, ((tiled + 31) // 32 * 32, H // 32), torch.uint8, self.device
        )
        res_out = _out_or_empty(res_out, (rows, H), torch.bfloat16, self.device)
        bufs = self.stream_bufs if rows >= _S4_STREAM_MIN else self.bufs
        run_compiled(
            _slot_kernel(rows, bool(owned_residual)),
            rows,
            (rows + WORLD - 1) // WORLD,
            self.rank,
            residual.stride(0),
            slots.data_ptr(),
            shared.data_ptr(),
            *bufs,
            residual.data_ptr(),
            weight.data_ptr(),
            res_out.data_ptr(),
            q.data_ptr(),
            scale.data_ptr(),
            q.numel(),
            scale.numel(),
            self.counts.data_ptr(),
            _f32_bits(eps),
            torch.cuda.current_stream(),
        )
        return q, scale, res_out
