# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/norm/gemma_add_rmsnorm_h6144/allreduce_add_rmsnorm/host.py
#   amd_kernels/norm/gemma_add_rmsnorm_h6144/allreduce_add_rmsnorm/staged_host.py
#   amd_kernels/norm/gemma_add_rmsnorm_h6144/allreduce_add_rmsnorm/__init__.py
"""The two TP4 decode reductions, each fused with the residual add and Gemma RMSNorm."""

import contextlib
import ctypes
import functools

import torch
import torch.distributed as dist

from sgl_amd_mono.common.operators import lookup

from . import ipc, peer, residual_kernel
from .compiled import available, run_compiled
from .device import H
from .ipc import allocation_handle, load_hip_runtime, open_mem_handle
from .mxfp8_linear import _f32_bits, _out_or_empty, code_tile_rows_for
from .peer import exchange
from .residual_kernel import compile_ar_mxfp8
from .tables import (
    MAX_DECODE_ROWS,
    PARTIAL_MXFP8,
    PARTIAL_STREAM,
    PARTIAL_STREAM_FROM,
    SLOTS_STREAM,
    SLOTS_STREAM_FROM,
    TWO_PHASE_FROM,
)

# Graph-input registration, adapted from the existing norm family.

WORLD = 4
MAX_ENTRIES = 1 << 15


class GraphInputs:
    """IPC mapping of graph inputs, exchanged only after capture ends."""

    def __init__(self, rank, group, device):
        self.rank, self.group, self.device = rank, group, device
        self.table = torch.zeros((MAX_ENTRIES, WORLD), dtype=torch.int64, device=device)
        self._inputs: list[int] = []
        self._filled = 0
        self._opened: dict[bytes, int] = {}
        self.capturing = False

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
        if n >= MAX_ENTRIES:
            raise RuntimeError("allreduce_add_rmsnorm: address table full")
        self._inputs.append(x.data_ptr())
        return self.table.data_ptr() + n * WORLD * 8

    def register_graph_buffers(self) -> None:
        """Fill the rows taken since the last call with the 4 ranks' input
        addresses (a collective: the ranks captured the same calls in order)."""
        new = self._inputs[self._filled :]
        counts = exchange(len(new), self.rank, self.group)
        if len(set(counts)) != 1:
            raise RuntimeError(f"allreduce_add_rmsnorm: captured calls differ {counts}")
        if not new:
            return
        handles: list[bytes] = []
        index: dict[int, int] = {}
        metas = []
        for p in new:
            base, raw = allocation_handle(p)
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
                    self._opened[raw] = open_mem_handle(raw)
                bases.append(self._opened[raw])
            rows[:, r] = torch.tensor([bases[i] + off for i, off in ms])
        self.table[self._filled : self._filled + len(new)].copy_(rows)
        torch.cuda.synchronize(self.device)
        self._filled += len(new)


# Graph input registration and four-slot expert reduction for MiniMax decode.
#
# Each captured input gets a stable row in the peer address table. The slot path
# stages directly into one peer allocation per rank and needs no registration.


@functools.cache
def _small_slots(oneshot, wave_handoffs, scoped_ftz, reducer_only):
    if oneshot:
        return residual_kernel.compile_slots4_ar_add_rmsnorm_mxfp8_oneshot()
    return compile_ar_mxfp8(
        "slots", wave_handoffs, scoped_ftz, reducer_only=reducer_only
    )


@functools.lru_cache(maxsize=None)
def _slots4_int8_kernel(owned_res: bool = True):
    from .residual_kernel import compile_ar_mxfp8_reg_int8

    return compile_ar_mxfp8_reg_int8(owned_res=owned_res, slots=True)


@functools.lru_cache(maxsize=None)
def _slots4_stream_int8_kernel(
    rpw: int,
    owned_res: bool = True,
    sub_s: int | None = None,
    p2_push: bool = False,
):
    from .residual_kernel import compile_slots4_ar_add_rmsnorm_mxfp8_stream_int8

    return compile_slots4_ar_add_rmsnorm_mxfp8_stream_int8(
        rpw=rpw, owned_res=owned_res, sub_s=sub_s, p2_push=p2_push
    )


def _slot_kernel(rows, owned):
    if rows >= SLOTS_STREAM_FROM:
        rpw, sub_s, push = lookup(SLOTS_STREAM, rows).config
        return _slots4_stream_int8_kernel(rpw, owned, sub_s, push)
    if rows >= 128:
        return _slots4_int8_kernel(owned)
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
    lib = ipc.ipc_runtime()
    current = ctypes.c_int(-1)
    if (
        ctypes.cast(lib.hipGetDevice, ctypes.c_void_p).value != expected
        or lib.hipGetDevice(ctypes.byref(current))
        or current.value != selected
        or lib.hipStreamQuery(ctypes.c_void_p(stream.cuda_stream))
    ):
        raise RuntimeError("TP4 IPC runtime, device or stream mismatch")
    sample = torch.empty((320, 6144), dtype=torch.bfloat16, device=device)
    ipc.allocation_handle(sample.data_ptr())


class ArNormComm(GraphInputs):
    def __init__(self, rank: int, group, device: torch.device):
        super().__init__(rank, group, device)
        ptr, handle = peer.allocate_guarded(residual_kernel.BUF_BYTES)
        peers = peer.exchange(handle, rank, group)
        self.bufs = [
            ptr if r == rank else peer.open_guarded(peers[r]) for r in range(WORLD)
        ]
        flags = torch.as_tensor(
            ipc.DeviceBytes(ptr, residual_kernel.FLAG_BYTES), device=device
        )
        flags.zero_()
        self.counts = torch.zeros(
            residual_kernel.MAX_ROWS, dtype=torch.int32, device=device
        )
        peer.prepare(rank, self.bufs, device, -peer.PREFIX)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def close(self):
        peer.release(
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
        ptr, handle = peer.allocate_guarded(
            residual_kernel.SLOTS4_ONESHOT_BUF_BYTES
            + peer.PREFIX
            + residual_kernel.SLOTS4_STM_BUF_BYTES
        )
        peers = peer.exchange(handle, rank, group)
        self.bufs = [
            ptr if r == rank else peer.open_guarded(peers[r]) for r in range(WORLD)
        ]
        self.stream_bufs = [
            b + residual_kernel.SLOTS4_ONESHOT_BUF_BYTES + peer.PREFIX
            for b in self.bufs
        ]
        peer.prepare(rank, self.bufs, device, residual_kernel.SLOTS4_ONESHOT_BUF_BYTES)
        self.counts = torch.zeros(
            residual_kernel.SLOTS4_STM_MAX_ROWS, dtype=torch.int32, device=device
        )
        peer.prepare(rank, self.bufs, device, -peer.PREFIX)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def close(self):
        peer.release(self.rank, self.group, self.device, guarded=(self.bufs,))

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
        bufs = self.stream_bufs if rows >= SLOTS_STREAM_FROM else self.bufs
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


# The communicator of the staged-partial TP4 all-reduce + add + Gemma RMSNorm kernels (one bf16 partial per rank, the
# attention o_proj's): eager and unregistered graph calls stage the partials into uncached buffers; the optional
# capture context registers peer inputs, which the faster graph tiers read in place.

# registered graphs: the one-shot reads the peers' inputs in place and acks the reads (below the two-stage crossover)
ONESHOT_PULL_ACK_MAX_ROWS = 11
ONESHOT_PULL_ACK_MAX_ROWS_MXFP8 = 13


def _disjoint_input_outputs(x, *outputs):
    """No output overlaps ``x``: the direct readers ack only after the norm stores start, so an overlap takes the
    staged path."""
    start, end = x.data_ptr(), x.data_ptr() + x.numel() * x.element_size()
    return all(
        t.data_ptr() >= end or t.data_ptr() + t.numel() * t.element_size() <= start
        for t in outputs
    )


@functools.cache
def _oneshot_ack_kernel():
    return residual_kernel.compile_ar_add_rmsnorm_oneshot(registered=True)


@functools.cache
def _oneshot8_ack_kernel(cached_local=False):
    return residual_kernel.compile_ar_add_rmsnorm_mxfp8_oneshot(
        registered=True, cached_local=cached_local
    )


@functools.cache
def _oneshot_kernel(wide_flags=False, owner_order=False):
    return residual_kernel.compile_ar_add_rmsnorm_oneshot(owner_order, wide_flags)


@functools.cache
def _oneshot8_kernel(owner_order=False):
    return residual_kernel.compile_ar_add_rmsnorm_mxfp8_oneshot(owner_order)


@functools.cache
def _register_kernel(wave: bool, scoped: bool):
    return residual_kernel.compile_ar_add_rmsnorm_register(wave, scoped)


@functools.cache
def _register8_kernel(wave: bool, scoped: bool):
    return compile_ar_mxfp8("partial", wave, scoped)


@functools.cache
def _pull_kernel(wave: bool):
    return residual_kernel.compile_ar_add_rmsnorm_register(wave, True, registered=True)


@functools.lru_cache(maxsize=None)
def _reg_int8_kernel(owned_res: bool = True):
    from .residual_kernel import compile_ar_add_rmsnorm_register_int8

    return compile_ar_add_rmsnorm_register_int8(owned_res=owned_res)


@functools.lru_cache(maxsize=None)
def _stream_int8_kernel(
    rpw: int,
    owned_res: bool = True,
    sub_s: int | None = None,
    p2_push: bool = False,
):
    from .residual_kernel import compile_ar_add_rmsnorm_stream_int8

    return compile_ar_add_rmsnorm_stream_int8(
        rpw=rpw, owned_res=owned_res, sub_s=sub_s, p2_push=p2_push
    )


@functools.lru_cache(maxsize=None)
def _mxfp8_reg_int8_kernel(rpw: int, owned_res: bool = True):
    from .residual_kernel import compile_ar_mxfp8_reg_int8

    return compile_ar_mxfp8_reg_int8(rpw=rpw, owned_res=owned_res)


@functools.lru_cache(maxsize=None)
def _mxfp8_stream_int8_kernel(rpw: int, owned_res: bool = True):
    from .residual_kernel import compile_ar_mxfp8_stream_int8

    return compile_ar_mxfp8_stream_int8(rpw=rpw, owned_res=owned_res)


@functools.cache
def _pull8_kernel(wave: bool):
    return compile_ar_mxfp8("registered", wave, True)


class StagedArNormComm:
    """A collective on the TP CPU group, once per rank: uncached buffers per rank (staged partials and flags) mapped by
    the peers, and per-row call counts per flag domain (the same on every rank: the ranks make the same calls in the
    same order). One communicator per stream."""

    def __init__(self, rank: int, group, device: torch.device):
        self.rank, self.group, self.device = rank, group, device
        self._inplace = None
        ptr, handle = peer.allocate_guarded(residual_kernel.ONESHOT_BUF_BYTES)
        sptr, shandle = peer.allocate_guarded(residual_kernel.STM_BUF_BYTES)
        optr, ohandle = peer.allocate_guarded(residual_kernel.MXFP8_ONESHOT_BUF_BYTES)
        rptr, rhandle = peer.allocate_guarded(residual_kernel.REGISTER_BUF_BYTES)
        peers = exchange((handle, shandle, ohandle, rhandle), rank, group)
        self.bufs = [
            ptr if r == rank else peer.open_guarded(peers[r][0]) for r in range(WORLD)
        ]
        self.stream_bufs = [
            sptr if r == rank else peer.open_guarded(peers[r][1]) for r in range(WORLD)
        ]
        self.bufs8 = [
            optr if r == rank else peer.open_guarded(peers[r][2]) for r in range(WORLD)
        ]
        self.register_bufs = [
            rptr if r == rank else peer.open_guarded(peers[r][3]) for r in range(WORLD)
        ]
        self.register_counts = torch.zeros(
            residual_kernel.REG_MAX_ROWS, dtype=torch.int32, device=device
        )
        self.counts8 = torch.zeros(
            residual_kernel.MXFP8_ONESHOT_MAX_ROWS, dtype=torch.int32, device=device
        )
        # one count array per flag domain: a long run of one protocol must not push another's flags past the signed
        # comparison window
        self.counts = torch.zeros(
            residual_kernel.ONESHOT_MAX_ROWS, dtype=torch.int32, device=device
        )
        self.ack_counts = torch.zeros(
            residual_kernel.ONESHOT_MAX_ROWS, dtype=torch.int32, device=device
        )
        self.ack_counts8 = torch.zeros(
            residual_kernel.MXFP8_ONESHOT_MAX_ROWS, dtype=torch.int32, device=device
        )
        self.stream_counts = torch.zeros(
            residual_kernel.STM_MAX_ROWS, dtype=torch.int32, device=device
        )
        for buffers in (self.bufs, self.stream_bufs, self.bufs8, self.register_bufs):
            peer.prepare(rank, buffers, device, -peer.PREFIX)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def close(self):
        if self._inplace is not None:
            self._inplace.close()
            self._inplace = None
        peer.release(
            self.rank,
            self.group,
            self.device,
            guarded=(self.bufs, self.stream_bufs, self.bufs8, self.register_bufs),
        )

    oneshot_max_rows = 13
    oneshot_max_rows_mxfp8 = 15
    register_max_rows = TWO_PHASE_FROM - 1
    register_max_rows_mxfp8 = TWO_PHASE_FROM - 1
    oneshot_pull_ack_max_rows = ONESHOT_PULL_ACK_MAX_ROWS
    oneshot_pull_ack_max_rows_mxfp8 = ONESHOT_PULL_ACK_MAX_ROWS_MXFP8
    oneshot_ack_cached_local_max_rows_mxfp8 = (
        4  # the cached own-input read wins at 1-4 rows
    )
    graph_min_rows = 11
    graph_min_rows_mxfp8 = 14

    @contextlib.contextmanager
    def capture(self):
        """Optional, around CUDA graph capture on every rank (enter before ``torch.cuda.graph``, same captures):
        registers the captured calls' inputs for the registered tiers; without it every call stages."""
        if self._inplace is None:
            self._inplace = ArNormComm(self.rank, self.group, self.device)
        with self._inplace.capture():
            yield

    def _registered_oneshot_ack(self, x, mxfp8=False, code_tile_rows=16):
        c = self._inplace
        last = (
            self.oneshot_pull_ack_max_rows_mxfp8
            if mxfp8
            else self.oneshot_pull_ack_max_rows
        )
        return (
            c is not None
            and c.capturing
            and torch.cuda.is_current_stream_capturing()
            and x.is_contiguous()
            and 0 < x.shape[0] <= last
            and (not mxfp8 or code_tile_rows > 0)
        )

    def _registered(self, x, mxfp8=False, code_tile_rows=16):
        c = self._inplace
        limit = self.register_max_rows_mxfp8 if mxfp8 else self.register_max_rows
        lo = self.graph_min_rows_mxfp8 if mxfp8 else self.graph_min_rows
        return (
            c is not None
            and c.capturing
            and torch.cuda.is_current_stream_capturing()
            and x.is_contiguous()
            and lo <= x.shape[0] <= limit
            and (not mxfp8 or code_tile_rows > 0)
        )

    def pull_wave_handoffs(self, rows, mxfp8=False):
        """Registered small rows switch to per-wave hand-offs through 96 rows."""
        return (49 if mxfp8 else 37) <= rows <= 96

    def supports(self, rows: int, mxfp8: bool = False) -> bool:
        """All-reduce row counts supported for either output, eager and graphs."""
        return 4 <= rows <= MAX_DECODE_ROWS and rows % 4 == 0

    def accepts(self, x: torch.Tensor, residual: torch.Tensor) -> bool:
        """Whether ``ar_add_rmsnorm`` / ``ar_add_rmsnorm_mxfp8`` take these tensors (their
        asserts, without raising): bf16 [rows, H] with unit column stride and 16-byte rows."""
        return (
            x.dim() == 2
            and x.shape[1] == H
            and self.supports(x.shape[0])
            and residual.shape == x.shape
            and x.dtype == residual.dtype == torch.bfloat16
            and x.stride(1) == 1
            and residual.stride(1) == 1
            and x.stride(0) % 8 == 0
            and residual.stride(0) % 8 == 0
        )

    def register_config(self, rows):
        """(wave hand-offs, scoped FTZ) of the register kernels."""
        return rows >= 29, rows <= 96

    def warm_up(self, weight: torch.Tensor, eps: float):
        """Warm reachable eager tiers and capture the small registered peer reads."""
        for rows in (4, 8, 12, 16, 32, 100, 128, 228, 260, 388, 516, 644, 772):
            x = torch.zeros((rows, H), dtype=torch.bfloat16, device=self.device)
            for owned in (False, True) if rows >= TWO_PHASE_FROM else (False,):
                self.ar_add_rmsnorm(x, x, weight, eps, owned_residual=owned)
                self.ar_add_rmsnorm_mxfp8(x, x, weight, eps, 16, owned_residual=owned)
        # the registered one-shots: outside capture on the mapped buffers, no registration needed
        mapped = torch.tensor(self.bufs, dtype=torch.int64, device=self.device)
        x = torch.zeros((16, H), dtype=torch.bfloat16, device=self.device)
        y = torch.empty_like(x)
        q = torch.empty((16, H), dtype=torch.float8_e4m3fn, device=self.device)
        sc = torch.empty((32, H // 32), dtype=torch.uint8, device=self.device)
        run_compiled(
            _oneshot_ack_kernel(),
            8,
            2,
            self.rank,
            H,
            H,
            mapped.data_ptr(),
            *self.bufs,
            x.data_ptr(),
            weight.data_ptr(),
            y.data_ptr(),
            y.data_ptr(),
            self.ack_counts.data_ptr(),
            _f32_bits(eps),
            torch.cuda.current_stream(),
        )
        run_compiled(
            _oneshot8_ack_kernel(False),
            8,
            2,
            self.rank,
            H,
            H,
            mapped.data_ptr(),
            *self.bufs,
            x.data_ptr(),
            weight.data_ptr(),
            y.data_ptr(),
            q.data_ptr(),
            sc.data_ptr(),
            q.numel(),
            sc.numel(),
            self.ack_counts8.data_ptr(),
            _f32_bits(eps),
            torch.cuda.current_stream(),
        )
        run_compiled(
            _oneshot8_ack_kernel(True),
            4,
            1,
            self.rank,
            H,
            H,
            mapped.data_ptr(),
            *self.bufs,
            x.data_ptr(),
            weight.data_ptr(),
            y.data_ptr(),
            q.data_ptr(),
            sc.data_ptr(),
            q.numel(),
            sc.numel(),
            self.ack_counts8.data_ptr(),
            _f32_bits(eps),
            torch.cuda.current_stream(),
        )
        x = torch.zeros((128, H), dtype=torch.bfloat16, device=self.device)
        yo, ro = torch.empty_like(x), torch.empty_like(x)
        _ct = 16
        qo = torch.empty((128, H), dtype=torch.float8_e4m3fn, device=self.device)
        so = torch.empty((128, H // 32), dtype=torch.uint8, device=self.device)
        torch.cuda.synchronize(self.device)
        with self.capture():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for rows in (4, 8, 12, 16, 64):
                    self.ar_add_rmsnorm(
                        x[:rows],
                        x[:rows],
                        weight,
                        eps,
                        out=yo[:rows],
                        res_out=ro[:rows],
                    )
                    _tiled = ((rows + _ct - 1) // _ct) * _ct
                    _srows = ((_tiled + 31) // 32) * 32
                    self.ar_add_rmsnorm_mxfp8(
                        x[:rows],
                        x[:rows],
                        weight,
                        eps,
                        _ct,
                        q_out=qo[:_tiled],
                        scale_out=so[:_srows],
                        res_out=ro[:rows],
                    )
        graph.replay()
        torch.cuda.synchronize(self.device)

    def ar_add_rmsnorm(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out: torch.Tensor | None = None,
        res_out: torch.Tensor | None = None,
        owned_residual: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``add_rmsnorm.gemma_add_rmsnorm`` of all-reduce(x) + residual: (bf16 out, residual out); every rank passes
        its own bf16 [rows, H] partial (``reference.allreduce_rows_reference``)."""
        rows = x.shape[0]
        assert self.supports(rows), rows
        assert x.shape == (rows, H) and x.dtype == torch.bfloat16
        assert x.stride(1) == 1 and x.stride(0) % 8 == 0
        assert residual.shape == (rows, H) and residual.dtype == torch.bfloat16
        assert residual.stride(1) == 1 and residual.stride(0) % 8 == 0
        assert weight.dtype == torch.bfloat16 and weight.is_contiguous()
        out = _out_or_empty(out, (rows, H), torch.bfloat16, self.device)
        res_out = _out_or_empty(res_out, (rows, H), torch.bfloat16, self.device)
        if self._registered_oneshot_ack(x) and _disjoint_input_outputs(x, out, res_out):
            run_compiled(
                _oneshot_ack_kernel(),
                rows,
                (rows + WORLD - 1) // WORLD,
                self.rank,
                x.stride(0),
                residual.stride(0),
                self._inplace._row(x),
                *self.bufs,
                residual.data_ptr(),
                weight.data_ptr(),
                out.data_ptr(),
                res_out.data_ptr(),
                self.ack_counts.data_ptr(),
                _f32_bits(eps),
                torch.cuda.current_stream(),
            )
            return out, res_out
        _own = bool(owned_residual)
        if rows >= PARTIAL_STREAM_FROM:
            srpw, sub_s, p2p = lookup(PARTIAL_STREAM, rows).config
            run_compiled(
                _stream_int8_kernel(srpw, _own, sub_s, p2p),
                rows,
                (rows + WORLD - 1) // WORLD,
                self.rank,
                x.stride(0),
                residual.stride(0),
                x.data_ptr(),
                *self.register_bufs,
                residual.data_ptr(),
                weight.data_ptr(),
                out.data_ptr(),
                res_out.data_ptr(),
                self.register_counts.data_ptr(),
                _f32_bits(eps),
                torch.cuda.current_stream(),
            )
            return out, res_out
        if rows >= TWO_PHASE_FROM:
            run_compiled(
                _reg_int8_kernel(_own),
                rows,
                (rows + WORLD - 1) // WORLD,
                self.rank,
                x.stride(0),
                residual.stride(0),
                x.data_ptr(),
                *self.register_bufs,
                residual.data_ptr(),
                weight.data_ptr(),
                out.data_ptr(),
                res_out.data_ptr(),
                self.register_counts.data_ptr(),
                _f32_bits(eps),
                torch.cuda.current_stream(),
            )
            return out, res_out
        if self._registered(x):
            run_compiled(
                _pull_kernel(self.pull_wave_handoffs(rows)),
                rows,
                (rows + WORLD - 1) // WORLD,
                self.rank,
                x.stride(0),
                residual.stride(0),
                self._inplace._row(x),
                *self.register_bufs,
                residual.data_ptr(),
                weight.data_ptr(),
                out.data_ptr(),
                res_out.data_ptr(),
                self.register_counts.data_ptr(),
                _f32_bits(eps),
                torch.cuda.current_stream(),
            )
            return out, res_out
        if rows > self.oneshot_max_rows:
            run_compiled(
                _register_kernel(*self.register_config(rows)),
                rows,
                (rows + WORLD - 1) // WORLD,
                self.rank,
                x.stride(0),
                residual.stride(0),
                x.data_ptr(),
                *self.register_bufs,
                residual.data_ptr(),
                weight.data_ptr(),
                out.data_ptr(),
                res_out.data_ptr(),
                self.register_counts.data_ptr(),
                _f32_bits(eps),
                torch.cuda.current_stream(),
            )
            return out, res_out
        run_compiled(
            _oneshot_kernel(3 <= rows <= 6 or rows == 8, 3 <= rows <= 13),
            rows,
            (rows + WORLD - 1) // WORLD,
            self.rank,
            x.stride(0),
            residual.stride(0),
            x.data_ptr(),
            *self.bufs,
            residual.data_ptr(),
            weight.data_ptr(),
            out.data_ptr(),
            res_out.data_ptr(),
            self.counts.data_ptr(),
            _f32_bits(eps),
            torch.cuda.current_stream(),
        )
        return out, res_out

    def ar_add_rmsnorm_mxfp8(
        self,
        x: torch.Tensor,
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
        """Reduce the BF16 partial into tiled MXFP8 codes, scales and residual."""
        rows = x.shape[0]
        if gemm_weight is not None:
            code_tile_rows = code_tile_rows_for(rows, gemm_weight)
        assert code_tile_rows is not None
        assert self.supports(rows, True), rows
        assert x.shape == (rows, H) and x.dtype == torch.bfloat16
        assert x.stride(1) == 1 and x.stride(0) % 8 == 0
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
        common = (
            rows,
            (rows + WORLD - 1) // WORLD,
            self.rank,
            residual.stride(0),
            x.stride(0),
            x.data_ptr(),
        )
        tail = (
            residual.data_ptr(),
            weight.data_ptr(),
            res_out.data_ptr(),
            q.data_ptr(),
            scale.data_ptr(),
            q.numel(),
            scale.numel(),
        )
        if rows >= TWO_PHASE_FROM:
            _own = bool(owned_residual)
            path, rows_per_wave = lookup(PARTIAL_MXFP8, rows).config
            if path == "register":
                run_compiled(
                    _mxfp8_reg_int8_kernel(rows_per_wave, _own),
                    *common,
                    *self.register_bufs,
                    *tail,
                    self.register_counts.data_ptr(),
                    _f32_bits(eps),
                    torch.cuda.current_stream(),
                )
            else:
                run_compiled(
                    _mxfp8_stream_int8_kernel(rows_per_wave, _own),
                    *common,
                    *self.stream_bufs,
                    *tail,
                    self.stream_counts.data_ptr(),
                    _f32_bits(eps),
                    torch.cuda.current_stream(),
                )
            return q, scale, res_out
        if self._registered_oneshot_ack(
            x, True, code_tile_rows
        ) and _disjoint_input_outputs(x, q, scale, res_out):
            cached_local = rows <= self.oneshot_ack_cached_local_max_rows_mxfp8
            run_compiled(
                _oneshot8_ack_kernel(cached_local),
                rows,
                (rows + WORLD - 1) // WORLD,
                self.rank,
                residual.stride(0),
                x.stride(0),
                self._inplace._row(x),
                *self.bufs,
                *tail,
                self.ack_counts8.data_ptr(),
                _f32_bits(eps),
                torch.cuda.current_stream(),
            )
            return q, scale, res_out
        if self._registered(x, True, code_tile_rows):
            registered_common = (
                rows,
                (rows + WORLD - 1) // WORLD,
                self.rank,
                residual.stride(0),
                x.stride(0),
                self._inplace._row(x),
            )
            run_compiled(
                _pull8_kernel(self.pull_wave_handoffs(rows, True)),
                *registered_common,
                *self.register_bufs,
                *tail,
                self.register_counts.data_ptr(),
                _f32_bits(eps),
                torch.cuda.current_stream(),
            )
        elif rows <= self.oneshot_max_rows_mxfp8:
            run_compiled(
                _oneshot8_kernel(7 <= rows <= 15),
                *common,
                *self.bufs8,
                *tail,
                self.counts8.data_ptr(),
                _f32_bits(eps),
                torch.cuda.current_stream(),
            )
        else:
            run_compiled(
                _register8_kernel(*self.register_config(rows)),
                *common,
                *self.register_bufs,
                *tail,
                self.register_counts.data_ptr(),
                _f32_bits(eps),
                torch.cuda.current_stream(),
            )
        return q, scale, res_out


# Prepare both MiniMax TP4 decode reductions for graph replay.


def _expandable_segments() -> bool:
    """PyTorch's allocator hands out expandable segments (no ``hipIpcGetMemHandle`` on them, and the graph inputs are
    shared by IPC handle). The loaded weights already hold segments to read this from."""
    return any(s["is_expandable"] for s in torch.cuda.memory_snapshot())


@functools.cache
def unsupported_reason(world_size: int, hidden_size: int = 6144) -> str | None:
    """None when this process can run the communicators, else why not: 4 ranks, hidden 6144, gfx950 with FlyDSL,
    IPC-shareable graph inputs."""
    if world_size != 4:
        return f"needs 4 ranks (got {world_size})"
    if hidden_size != 6144:
        return f"needs hidden size 6144 (got {hidden_size})"
    if not available():
        return "needs gfx950 with FlyDSL"
    if _expandable_segments():
        return "not with PyTorch expandable segments (graph inputs are shared by IPC handle)"
    return None


class DecoderArNorm:
    """Both TP4 norm tails of a decoder layer: the staged communicator (one bf16 partial per rank) and the slots4 one
    (four weighted MoE slots + the shared expert), built and warmed up on every rank (a collective on the CPU group);
    with ``moe`` (one layer's ``MoeWeights``) also the MoE partial-output path."""

    def __init__(
        self,
        rank: int,
        cpu_group,
        device: torch.device,
        weight: torch.Tensor,
        eps: float,
        *,
        moe=None,
    ):

        self.staged = StagedArNormComm(rank, cpu_group, device)
        self.slots = SlotsArNormComm(rank, cpu_group, device)
        self._warm_inputs = weight, eps, moe

    def warm_up(self):
        weight, eps, moe = self._warm_inputs
        self.staged.warm_up(weight, eps)
        self.slots.warm_up(weight, eps)
        if moe is not None:
            from .experts import warm_up_mxfp4_moe

            warm_up_mxfp4_moe(moe, partials=True)
        torch.accelerator.synchronize(weight.device)

    def capture(self):
        """Enter around every graph capture of the group (registers the staged inputs)."""
        return self.staged.capture()

    def supports(self, rows: int) -> bool:
        return self.staged.supports(rows) and self.slots.supports(rows)

    def accepts(self, x: torch.Tensor, residual: torch.Tensor) -> bool:
        return self.staged.accepts(x, residual)

    def blocker(
        self, residual, weight, eps, *, partial=None, slots=None, shared=None, **kwargs
    ):
        if not self.supports(residual.shape[0]):
            return "unsupported residual row count"
        if partial is not None:
            if slots is not None or not self.accepts(partial, residual):
                return "expected one local BF16 partial matching the residual"
        elif (
            slots is None
            or shared is None
            or slots.shape != (residual.shape[0], 4, 6144)
        ):
            return "expected four routed slots and the shared expert"
        return None

    def __call__(
        self,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        partial: torch.Tensor | None = None,
        slots: torch.Tensor | None = None,
        shared: torch.Tensor | None = None,
        gemm_weight: torch.Tensor | None = None,
        owned_residual: bool = False,
    ):
        """all-reduce(``partial``, or ``slots`` summed + ``shared``) + residual -> Gemma RMSNorm: (out, residual).

        ``out`` is bf16 without ``gemm_weight``, else (codes, scales) in the layout that K 6144 GEMM reads at this row
        count."""
        if slots is not None:
            assert gemm_weight is not None, "the slots4 tail writes MXFP8 only"
            q, s, residual = self.slots.slots4_ar_add_rmsnorm_mxfp8(
                slots,
                shared,
                residual,
                weight,
                eps,
                gemm_weight=gemm_weight,
                owned_residual=owned_residual,
            )
            return (q, s), residual
        if gemm_weight is None:
            return self.staged.ar_add_rmsnorm(
                partial, residual, weight, eps, owned_residual=owned_residual
            )
        q, s, residual = self.staged.ar_add_rmsnorm_mxfp8(
            partial,
            residual,
            weight,
            eps,
            gemm_weight=gemm_weight,
            owned_residual=owned_residual,
        )
        return (q, s), residual

    def close(self):
        """Collectively release the peer mappings after the last graph replay."""
        self.slots.close()
        self.staged.close()


def peer_blocker(group, device, local_error=None):
    """Reach the same decision on every peer before opening any mappings."""

    if dist.get_world_size(group) != 4:
        return "the residual reduction requires four ranks"
    local_error = local_error or unsupported_reason(4)
    rank = dist.get_rank(group)
    peers = exchange(device.index, rank, group)
    try:
        if len(set(peers)) != 4 or not all(
            torch.cuda.can_device_access_peer(device.index, other)
            for other in peers
            if other != device.index
        ):
            return_reason = "expected four peer-accessible devices"
        else:
            check_ipc(device)
            return_reason = local_error
    except (RuntimeError, OSError, ValueError) as exc:
        return_reason = str(exc)
    return next((r for r in exchange(return_reason, rank, group) if r), None)


def prepare(group, weight, eps, moe, *, local_error=None):
    """Reduce the four partials, add the residual and apply Gemma RMSNorm.

    The output is BF16, or E4M3 codes with one E8M0 scale per 32 channels.
    From 128 rows the partials cross between ranks as INT8 with one BF16 scale
    per 32 channels. So does the BF16 output with ``owned_residual``.
    test_minimax_m31_residual.py checks the outputs and the residual exactly
    on rows of one magnitude."""

    if reason := peer_blocker(group, weight.device, local_error):
        return reason
    return DecoderArNorm(
        dist.get_rank(group), group, weight.device, weight, eps, moe=moe.weights
    )
