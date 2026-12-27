# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph input registration and four-slot expert reduction for MiniMax decode.

Each captured input gets a stable row in the peer address table. The slot path
stages directly into one peer allocation per rank and needs no registration.
"""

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
from .kernels import reduce_residual_slots4_oneshot as _slots4_1x
from .kernels import reduce_residual_slots4_stream as _slots4_stream
from .kernels.reduce_residual_mxfp8 import compile_ar_mxfp8
from .reduce_norm_ipc import GraphInputs

WORLD = _c.WORLD
H = _c.H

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
    return compile_ar_mxfp8(
        "slots", wave_handoffs, scoped_ftz, reducer_only=reducer_only
    )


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
    lib = ops.ipc_runtime()
    current = ctypes.c_int(-1)
    if (
        ctypes.cast(lib.hipGetDevice, ctypes.c_void_p).value != expected
        or lib.hipGetDevice(ctypes.byref(current))
        or current.value != selected
        or lib.hipStreamQuery(ctypes.c_void_p(stream.cuda_stream))
    ):
        raise RuntimeError("TP4 IPC runtime, device or stream mismatch")
    sample = torch.empty((320, 6144), dtype=torch.bfloat16, device=device)
    ops.allocation_handle(sample.data_ptr())


class ArNormComm(GraphInputs):
    def __init__(self, rank: int, group, device: torch.device):
        super().__init__(rank, group, device)
        ptr, handle = ipc.allocate_guarded(_c.BUF_BYTES)
        peers = ipc.exchange(handle, rank, group)
        self.bufs = [
            ptr if r == rank else ipc.open_guarded(peers[r]) for r in range(WORLD)
        ]
        flags = torch.as_tensor(ipc.DeviceBytes(ptr, _c.FLAG_BYTES), device=device)
        flags.zero_()
        self.counts = torch.zeros(_c.MAX_ROWS, dtype=torch.int32, device=device)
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
        peers = ipc.exchange(handle, rank, group)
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
