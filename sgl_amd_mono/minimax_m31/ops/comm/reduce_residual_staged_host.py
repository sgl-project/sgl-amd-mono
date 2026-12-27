# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The communicator of the staged-partial TP4 all-reduce + add + Gemma RMSNorm kernels (one bf16 partial per rank, the
attention o_proj's): eager and unregistered graph calls stage the partials into uncached buffers; the optional
capture context registers peer inputs, which the faster graph tiers read in place."""

import contextlib
import functools

import torch

from ..common import peers as ipc

_TWO_PHASE_MIN = 128
_AR_STREAM_MIN = 225


def _int8_stream_rpw(rows: int) -> int:
    if rows <= 512:
        return 2
    if rows <= 768:
        return 3
    return 4


def _int8_ar_cfg(rows: int) -> tuple[int, int | None, bool]:
    """(rpw, sub_s, p2_push) for 225 to 1024 rows; the grid stays within 256 workgroups."""
    if rows <= 384:
        return 2, 1, False
    if rows <= 640:
        return 4, 2, False
    return 4, 2, True


import torch.distributed as dist

from ..common.launch import run_compiled
from ..norm.add import _f32_bits, _out_or_empty, code_tile_rows_for
from .kernels import reduce_residual_mxfp8_oneshot as _oneshot8
from .kernels import reduce_residual_mxfp8_oneshot_owner_order as _oneshot8_order
from .kernels import reduce_residual_mxfp8_oneshot_pull_ack as _oneshot8_ack
from .kernels import (
    reduce_residual_mxfp8_oneshot_pull_ack_cached_local as _oneshot8_ack_cached_local,
)
from .kernels import reduce_residual_mxfp8_pull as _pull8
from .kernels import reduce_residual_mxfp8_register as _register8
from .kernels import reduce_residual_oneshot as _oneshot
from .kernels import (
    reduce_residual_oneshot_flags128_owner_order as _oneshot_flags128_order,
)
from .kernels import reduce_residual_oneshot_owner_order as _oneshot_order
from .kernels import reduce_residual_oneshot_pull_ack as _oneshot_ack
from .kernels import reduce_residual_pull as _pull
from .kernels import reduce_residual_register as _register
from .kernels import reduce_residual_stream as _stream
from .reduce_residual_host import MAX_DECODE_ROWS, WORLD, ArNormComm, H, exchange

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
    return _oneshot_ack.compile_ar_add_rmsnorm_oneshot_pull_ack()


@functools.cache
def _oneshot8_ack_cached_local_kernel():
    return _oneshot8_ack_cached_local.compile_ar_add_rmsnorm_mxfp8_oneshot_pull_ack_cached_local()


@functools.cache
def _oneshot8_ack_kernel():
    return _oneshot8_ack.compile_ar_add_rmsnorm_mxfp8_oneshot_pull_ack()


@functools.cache
def _oneshot_kernel(wide_flags=False, owner_order=False):
    if wide_flags:
        return _oneshot_flags128_order.compile_ar_add_rmsnorm_oneshot_flags128_owner_order()
    if owner_order:
        return _oneshot_order.compile_ar_add_rmsnorm_oneshot_owner_order()
    return _oneshot.compile_ar_add_rmsnorm_oneshot()


@functools.cache
def _oneshot8_kernel(owner_order=False):
    if owner_order:
        return _oneshot8_order.compile_ar_add_rmsnorm_mxfp8_oneshot_owner_order()
    return _oneshot8.compile_ar_add_rmsnorm_mxfp8_oneshot()


@functools.cache
def _register_kernel(wave: bool, scoped: bool):
    return _register.compile_ar_add_rmsnorm_register(wave, scoped)


@functools.cache
def _register8_kernel(wave: bool, scoped: bool):
    return _register8.compile_ar_add_rmsnorm_mxfp8_register(wave, scoped)


@functools.cache
def _pull_kernel(wave: bool):
    return _pull.compile_ar_add_rmsnorm_pull(wave)


@functools.lru_cache(maxsize=None)
def _reg_int8_kernel(wave_handoffs: bool, use_e8m0: bool, owned_res: bool = True):
    from .kernels.reduce_residual_register_int8 import (
        compile_ar_add_rmsnorm_register_int8,
    )

    return compile_ar_add_rmsnorm_register_int8(
        wave_handoffs=wave_handoffs, use_e8m0=use_e8m0, owned_res=owned_res
    )


@functools.lru_cache(maxsize=None)
def _stream_int8_kernel(
    rpw: int,
    use_e8m0: bool,
    owned_res: bool = True,
    sub_s: int | None = None,
    p2_push: bool = False,
):
    from .kernels.reduce_residual_stream_int8 import compile_ar_add_rmsnorm_stream_int8

    return compile_ar_add_rmsnorm_stream_int8(
        rpw=rpw, use_e8m0=use_e8m0, owned_res=owned_res, sub_s=sub_s, p2_push=p2_push
    )


@functools.lru_cache(maxsize=None)
def _mxfp8_reg_int8_kernel(rpw: int, use_e8m0: bool, owned_res: bool = True):
    from .kernels.reduce_residual_mxfp8_int8 import compile_ar_mxfp8_reg_int8

    return compile_ar_mxfp8_reg_int8(rpw=rpw, use_e8m0=use_e8m0, owned_res=owned_res)


@functools.lru_cache(maxsize=None)
def _mxfp8_stream_int8_kernel(rpw: int, use_e8m0: bool, owned_res: bool = True):
    from .kernels.reduce_residual_mxfp8_int8 import compile_ar_mxfp8_stream_int8

    return compile_ar_mxfp8_stream_int8(rpw=rpw, use_e8m0=use_e8m0, owned_res=owned_res)


@functools.cache
def _pull8_kernel(wave: bool):
    return _pull8.compile_ar_add_rmsnorm_mxfp8_pull(wave)


class StagedArNormComm:
    """A collective on the TP CPU group, once per rank: uncached buffers per rank (staged partials and flags) mapped by
    the peers, and per-row call counts per flag domain (the same on every rank: the ranks make the same calls in the
    same order). One communicator per stream."""

    def __init__(self, rank: int, group, device: torch.device):
        self.rank, self.group, self.device = rank, group, device
        self._inplace = None
        ptr, handle = ipc.allocate_guarded(
            max(_oneshot.ONESHOT_BUF_BYTES, _oneshot_flags128_order.ONESHOT_BUF_BYTES)
        )
        sptr, shandle = ipc.allocate_guarded(_stream.STREAM_BUF_BYTES)
        optr, ohandle = ipc.allocate_guarded(_oneshot8.ONESHOT_BUF_BYTES)
        rptr, rhandle = ipc.allocate_guarded(_register.REGISTER_BUF_BYTES)
        peers = exchange((handle, shandle, ohandle, rhandle), rank, group)
        self.bufs = [
            ptr if r == rank else ipc.open_guarded(peers[r][0]) for r in range(WORLD)
        ]
        self.stream_bufs = [
            sptr if r == rank else ipc.open_guarded(peers[r][1]) for r in range(WORLD)
        ]
        self.bufs8 = [
            optr if r == rank else ipc.open_guarded(peers[r][2]) for r in range(WORLD)
        ]
        self.register_bufs = [
            rptr if r == rank else ipc.open_guarded(peers[r][3]) for r in range(WORLD)
        ]
        self.register_counts = torch.zeros(
            _register.MAX_ROWS, dtype=torch.int32, device=device
        )
        self.counts8 = torch.zeros(_oneshot8.MAX_ROWS, dtype=torch.int32, device=device)
        # one count array per flag domain: a long run of one protocol must not push another's flags past the signed
        # comparison window
        self.counts = torch.zeros(_oneshot.MAX_ROWS, dtype=torch.int32, device=device)
        self.ack_counts = torch.zeros(
            _oneshot.MAX_ROWS, dtype=torch.int32, device=device
        )
        self.ack_counts8 = torch.zeros(
            _oneshot8.MAX_ROWS, dtype=torch.int32, device=device
        )
        self.stream_counts = torch.zeros(
            _stream.MAX_ROWS, dtype=torch.int32, device=device
        )
        for buffers in (self.bufs, self.stream_bufs, self.bufs8, self.register_bufs):
            ipc.prepare(rank, buffers, device, -ipc.PREFIX)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def close(self):
        if self._inplace is not None:
            self._inplace.close()
            self._inplace = None
        ipc.release(
            self.rank,
            self.group,
            self.device,
            guarded=(self.bufs, self.stream_bufs, self.bufs8, self.register_bufs),
        )

    oneshot_max_rows = 13
    oneshot_max_rows_mxfp8 = 15
    register_max_rows = _TWO_PHASE_MIN - 1
    register_max_rows_mxfp8 = _TWO_PHASE_MIN - 1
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
            for owned in (False, True) if rows >= _TWO_PHASE_MIN else (False,):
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
            _oneshot8_ack_kernel(),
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
            _oneshot8_ack_cached_local_kernel(),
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
        if rows >= _AR_STREAM_MIN:
            srpw, sub_s, p2p = _int8_ar_cfg(rows)
            run_compiled(
                _stream_int8_kernel(srpw, False, _own, sub_s, p2p),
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
        if rows >= _TWO_PHASE_MIN:
            run_compiled(
                _reg_int8_kernel(True, False, _own),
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
        if rows >= _TWO_PHASE_MIN:
            _own = bool(owned_residual)
            if rows <= 384:
                irpw = 1 if rows <= 256 else 2
                run_compiled(
                    _mxfp8_reg_int8_kernel(irpw, False, _own),
                    *common,
                    *self.register_bufs,
                    *tail,
                    self.register_counts.data_ptr(),
                    _f32_bits(eps),
                    torch.cuda.current_stream(),
                )
            else:
                srpw = _int8_stream_rpw(rows)
                run_compiled(
                    _mxfp8_stream_int8_kernel(srpw, False, _own),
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
            ack_kernel = (
                _oneshot8_ack_cached_local_kernel
                if rows <= self.oneshot_ack_cached_local_max_rows_mxfp8
                else _oneshot8_ack_kernel
            )
            run_compiled(
                ack_kernel(),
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
