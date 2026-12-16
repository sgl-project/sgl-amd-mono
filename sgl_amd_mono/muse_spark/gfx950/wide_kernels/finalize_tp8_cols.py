# SPDX-License-Identifier: Apache-2.0
"""Self-contained TP8 column-split fused MoE finalize + all-reduce (``finalize_allreduce_tp8_cols.hip``)."""

from __future__ import annotations

import ctypes
from pathlib import Path

import torch
import torch.distributed as dist

from sgl_amd_mono.common.peer import PeerBuffer

from ..wide_ops import _BoundaryArgs
from .hip import launch_struct, load

_HIP_SRC = Path(__file__).with_name("finalize_allreduce_tp8_cols.hip")
_SLICE_BYTES = 1024


class _Tp8ColsArgs(ctypes.Structure):
    _fields_ = [
        ("y", ctypes.c_uint64),
        ("gamma", ctypes.c_uint64),
        ("scores", ctypes.c_uint64),
        ("ids", ctypes.c_uint64),
        ("out", ctypes.c_uint64),
        ("scales", ctypes.c_uint64),
        ("peers", ctypes.c_uint64 * 8),
        ("slice_state", ctypes.c_uint64),
        ("local_start", ctypes.c_int32),
        ("num_local", ctypes.c_int32),
        ("eps", ctypes.c_float),
        ("gain", ctypes.c_float),
        ("rank", ctypes.c_int32),
        ("rows", ctypes.c_int32),
        ("max_rows", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("deadline_ticks", ctypes.c_uint64),
    ]


class _FillArgs(ctypes.Structure):
    _fields_ = [("p", ctypes.c_uint64), ("n16", ctypes.c_uint64)]


class _FinalizeUnpoolArgs(ctypes.Structure):
    _fields_ = [
        ("fin", _Tp8ColsArgs),
        ("weight", ctypes.c_uint64),
        ("partials", ctypes.c_uint64),
        ("phase", ctypes.c_uint64),
    ]


class _FinalizeQkvArgs(ctypes.Structure):
    _fields_ = [
        ("unpool", _FinalizeUnpoolArgs),
        ("boundary", _BoundaryArgs),
        ("weight", ctypes.c_uint64),
        ("partial", ctypes.c_uint64),
        ("phase", ctypes.c_uint64),
    ]


assert ctypes.sizeof(_FinalizeQkvArgs) == 296
assert ctypes.sizeof(_FinalizeUnpoolArgs) == 184
assert ctypes.sizeof(_Tp8ColsArgs) == 160 and ctypes.sizeof(_FillArgs) == 16


class _ColUnpoolArgs(ctypes.Structure):
    _fields_ = [
        ("fin", _Tp8ColsArgs),
        ("weight", ctypes.c_uint64),
        ("col_peers", ctypes.c_uint64 * 8),
        ("phase", ctypes.c_uint64),
        ("done", ctypes.c_uint64),
        ("col_epoch", ctypes.c_uint64),
        ("bank", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class _ColWaitArgs(ctypes.Structure):
    _fields_ = [
        ("col_peers", ctypes.c_uint64 * 8),
        ("wait_epoch", ctypes.c_uint64),
        ("rank", ctypes.c_uint32),
        ("bank", ctypes.c_uint32),
        ("deadline_ticks", ctypes.c_uint64),
    ]


assert ctypes.sizeof(_ColUnpoolArgs) == 264 and ctypes.sizeof(_ColWaitArgs) == 88
_COL_BANK_BYTES = 32 * 8192 * 2


class _ColShardPeers(ctypes.Structure):
    _fields_ = [
        ("peers", ctypes.c_uint64 * 8),
        ("phase", ctypes.c_uint64),
        ("rank", ctypes.c_uint32),
        ("bank", ctypes.c_uint32),
        ("limit", ctypes.c_uint64),
    ]


class _ColQkvArgs(ctypes.Structure):
    _fields_ = [
        ("col", _ColUnpoolArgs),
        ("boundary", _BoundaryArgs),
        ("weight", ctypes.c_uint64),
        ("partial", ctypes.c_uint64),
        ("seq", ctypes.c_uint64),
        ("wait_epoch", ctypes.c_uint64),
        ("shard", _ColShardPeers),
    ]


assert ctypes.sizeof(_ColShardPeers) == 88 and ctypes.sizeof(_ColQkvArgs) == 472


class Tp8ColsFinalizeAR:
    """TP8 column-split fused MoE finalize + all-reduce (M = 1..max_rows)."""

    def __init__(
        self,
        rank: int,
        npes: int,
        cpu_group,
        device: torch.device,
        max_rows: int = 512,
        *,
        scatter: bool = False,
    ):
        assert npes == 8
        self.rank = rank
        self.max_rows = max_rows
        self.device = torch.device(device)
        dev_idx = (
            self.device.index
            if self.device.index is not None
            else torch.cuda.current_device()
        )
        _, fns = load(
            dev_idx,
            _HIP_SRC,
            (
                "muse_tp8_2s_coop512",
                "muse_tp8_2s_coop512_bf16",
                "muse_tp8_rs512",
                "muse_tp8_rs512_bf16",
                "muse_tp8_cols_fill",
                "muse_tp8_fin_unpool32",
                "muse_tp8_fin_qkv32",
                "muse_tp8_fin_unpool64",
                "muse_tp8_fin_rs_unpool64",
                "muse_tp8_fin_rs_unpool128",
                "muse_tp8_fin_unpool32_bf16",
                "muse_tp8_fin_qkv32_bf16",
                "muse_tp8_fin_unpool64_bf16",
                "muse_tp8_fin_rs_unpool64_bf16",
                "muse_tp8_fin_rs_unpool128_bf16",
                "muse_tp8_fin_col_unpool32_bf16",
                "muse_tp8_fin_col_unpool64_bf16",
                "muse_tp8_fin_col_unpool128_bf16",
                "muse_tp8_col_wait",
                "muse_tp8_fin_col_qkv32_bf16",
                "muse_tp8_fin_col_qkv64_bf16",
            ),
            flags=("-ffp-contract=off", "-DMUSE_SQRT=__builtin_amdgcn_sqrtf", "-DNR=8"),
            headers=(_HIP_SRC.with_name("post_qkv.h"),),
        )
        self.fn_fill = fns["muse_tp8_cols_fill"]
        self.scatter = scatter
        if not scatter and max_rows >= 32:
            self.qkv_fn = fns["muse_tp8_fin_qkv32"]
            self.qkv_fn_bf16 = fns["muse_tp8_fin_qkv32_bf16"]
            # One epoch per CTA and 32 copies of the 128 unpool and
            # 32 normalized-row ready words, the latter on a 64-word pitch.
            self.qkv_phase = torch.zeros(
                256 + 32 * (128 + 64), dtype=torch.int32, device=self.device
            )
            self.qkv_phase_bf16 = torch.zeros(
                256 + 32 * (128 + 64), dtype=torch.int32, device=self.device
            )
        self.fn_run = fns["muse_tp8_rs512" if scatter else "muse_tp8_2s_coop512"]
        self.fn_run_bf16 = fns[
            "muse_tp8_rs512_bf16" if scatter else "muse_tp8_2s_coop512_bf16"
        ]
        rows = (64, 128) if scatter else (32, 64)
        prefix = "muse_tp8_fin_rs_unpool" if scatter else "muse_tp8_fin_unpool"
        self.unpool = {
            m: (
                fns[f"{prefix}{m}"],
                # One epoch per producer and reader. Each K half covers 8192
                # columns in 96-column tiles for eight owned rows, else 128.
                torch.zeros(
                    m + (172 if scatter and m == 64 else 128),
                    dtype=torch.int32,
                    device=self.device,
                ),
            )
            for m in rows
            if m <= max_rows
        }
        rows_bf16 = (64, 128) if scatter else (32,)
        self.unpool_bf16 = {
            m: (
                fns[f"{prefix}{m}_bf16"],
                torch.zeros(
                    m + (172 if scatter and m == 64 else 128),
                    dtype=torch.int32,
                    device=self.device,
                ),
            )
            for m in rows_bf16
            if m <= max_rows
        }
        self.col_wait_fn = fns["muse_tp8_col_wait"]
        col_rows = (32, 64, 128) if not scatter else ()
        self.col_unpool = {
            m: (
                fns[f"muse_tp8_fin_col_unpool{m}_bf16"],
                torch.zeros(m + 64, dtype=torch.int32, device=self.device),
            )
            for m in col_rows
            if m <= max_rows
        }
        col_nbytes = 2 * _COL_BANK_BYTES + 512 + 128
        self.col_peer = PeerBuffer(col_nbytes, cpu_group, rank, npes, self.device)
        self.col_peer.bytes.zero_()
        self.col_peers_arr = (ctypes.c_uint64 * 8)(
            *[int(x) for x in self.col_peer.addresses.cpu().tolist()]
        )
        self.col_bufs = (
            self.col_peer.bytes[:_COL_BANK_BYTES].view(torch.bfloat16).view(32, 8192),
            self.col_peer.bytes[_COL_BANK_BYTES : 2 * _COL_BANK_BYTES]
            .view(torch.bfloat16)
            .view(32, 8192),
        )
        self.col_done = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.col_epoch = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.col_wait_epoch = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.col_qkv = (
            {
                m: (
                    fns[f"muse_tp8_fin_col_qkv{m}_bf16"],
                    torch.zeros(256 + 32 * 64, dtype=torch.int32, device=self.device),
                    torch.zeros(64, dtype=torch.int32, device=self.device),
                    torch.zeros(2, dtype=torch.int32, device=self.device),
                )
                for m in (32, 64)
                if m <= max_rows
            }
            if not scatter
            else {}
        )

        self.deadline_ticks = 60 * 100_000_000
        nbytes = 48 * max_rows * _SLICE_BYTES + 128
        self.peer = PeerBuffer(nbytes, cpu_group, rank, npes, self.device)
        self.peers_arr = (ctypes.c_uint64 * 8)(
            *[int(x) for x in self.peer.addresses.cpu().tolist()]
        )
        self.slice_state = torch.zeros(max_rows, dtype=torch.int32, device=self.device)
        self.out_buf = torch.empty(
            (max_rows, 4096), dtype=torch.float8_e4m3fn, device=self.device
        )
        self.out_bf16 = torch.empty(
            (max_rows, 4096), dtype=torch.bfloat16, device=self.device
        )
        self.scales = torch.empty(max_rows, dtype=torch.float32, device=self.device)

        sp = torch.cuda.current_stream(self.device).cuda_stream
        launch_struct(
            self.fn_fill,
            (256, 1, 1),
            (256, 1, 1),
            _FillArgs(p=self.peer.local, n16=nbytes // 16),
            sp,
        )
        launch_struct(
            self.fn_fill,
            (256, 1, 1),
            (256, 1, 1),
            _FillArgs(p=self.col_peer.local, n16=(2 * _COL_BANK_BYTES) // 16),
            sp,
        )
        torch.cuda.synchronize(self.device)
        dist.barrier(group=cpu_group)

    def run(
        self,
        y: torch.Tensor,
        gamma: torch.Tensor,
        scores: torch.Tensor,
        ids: torch.Tensor,
        *,
        local_start: int,
        num_local: int = 32,
        eps: float = 1e-8,
        gain: float = 0.0,
        stream_ptr: int | None = None,
        unpool=None,
        project=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M = int(ids.shape[0])
        if self.scatter:
            # Each token owner can infer which peers must send from the
            # gathered global IDs only with contiguous, rank-ordered EP8.
            assert M % 8 == 0 and local_start == self.rank * 32 and num_local == 32
        out = self.out_buf[:M]
        sp = (
            stream_ptr
            if stream_ptr is not None
            else torch.cuda.current_stream(self.device).cuda_stream
        )
        args = _Tp8ColsArgs(
            y=y.data_ptr(),
            gamma=gamma.data_ptr(),
            scores=scores.data_ptr(),
            ids=ids.data_ptr(),
            out=out.data_ptr(),
            scales=self.scales.data_ptr(),
            peers=self.peers_arr,
            slice_state=self.slice_state.data_ptr(),
            local_start=local_start,
            num_local=num_local,
            eps=eps,
            gain=gain,
            rank=self.rank,
            rows=M,
            max_rows=self.max_rows,
            _pad=0,
            deadline_ticks=self.deadline_ticks,
        )
        rows = M // 8 if self.scatter else M
        if unpool is None:
            assert project is None
            launch_struct(self.fn_run, (M, 1, 1), (512, 1, 1), args, sp)
        else:
            weight, partials = unpool
            assert weight.shape == (8192, 4096) and weight.dtype == torch.float8_e4m3fn
            assert partials.shape == (2, rows, 8192) and partials.dtype == torch.float32
            assert weight.is_contiguous() and partials.is_contiguous()
            fn, phase = self.unpool[M]
            packed = _FinalizeUnpoolArgs(
                args, weight.data_ptr(), partials.data_ptr(), phase.data_ptr()
            )
            if project is None:
                launch_struct(fn, (phase.numel(), 1, 1), (512, 1, 1), packed, sp)
            else:
                boundary, w, out_qkv = project
                assert not self.scatter and M == boundary.M == 32
                assert w.shape == (2304, 8192) and w.dtype == torch.bfloat16
                assert out_qkv.shape == (8, M, 2304) and out_qkv.dtype == torch.float32
                assert w.is_contiguous() and out_qkv.is_contiguous()
                fused = _FinalizeQkvArgs(
                    packed,
                    boundary,
                    w.data_ptr(),
                    out_qkv.data_ptr(),
                    self.qkv_phase.data_ptr(),
                )
                launch_struct(self.qkv_fn, (256, 1, 1), (512, 1, 1), fused, sp)
        return out[:rows], self.scales[:rows]

    def run_bf16(
        self,
        y: torch.Tensor,
        gamma: torch.Tensor,
        scores: torch.Tensor,
        ids: torch.Tensor,
        *,
        local_start: int,
        num_local: int = 32,
        eps: float = 1e-8,
        gain: float = 0.0,
        stream_ptr: int | None = None,
        unpool=None,
        project=None,
    ) -> torch.Tensor:
        M = int(ids.shape[0])
        if self.scatter:
            assert M % 8 == 0 and local_start == self.rank * 32 and num_local == 32
        rows = M // 8 if self.scatter else M
        out = self.out_bf16[:rows]
        sp = (
            stream_ptr
            if stream_ptr is not None
            else torch.cuda.current_stream(self.device).cuda_stream
        )
        args = _Tp8ColsArgs(
            y=y.data_ptr(),
            gamma=gamma.data_ptr(),
            scores=scores.data_ptr(),
            ids=ids.data_ptr(),
            out=out.data_ptr(),
            scales=self.scales.data_ptr(),
            peers=self.peers_arr,
            slice_state=self.slice_state.data_ptr(),
            local_start=local_start,
            num_local=num_local,
            eps=eps,
            gain=gain,
            rank=self.rank,
            rows=M,
            max_rows=self.max_rows,
            _pad=0,
            deadline_ticks=self.deadline_ticks,
        )
        if unpool is None:
            assert project is None
            launch_struct(self.fn_run_bf16, (M, 1, 1), (512, 1, 1), args, sp)
        else:
            weight, partials = unpool
            assert weight.shape == (8192, 4096) and weight.dtype == torch.bfloat16
            assert partials.shape == (2, rows, 8192) and partials.dtype == torch.float32
            assert weight.is_contiguous() and partials.is_contiguous()
            fn, phase = self.unpool_bf16[M]
            packed = _FinalizeUnpoolArgs(
                args, weight.data_ptr(), partials.data_ptr(), phase.data_ptr()
            )
            if project is None:
                launch_struct(fn, (phase.numel(), 1, 1), (512, 1, 1), packed, sp)
            else:
                boundary, w, out_qkv = project
                assert not self.scatter and M == boundary.M == 32
                assert w.shape == (2304, 8192) and w.dtype == torch.bfloat16
                assert out_qkv.shape == (8, M, 2304) and out_qkv.dtype == torch.float32
                assert w.is_contiguous() and out_qkv.is_contiguous()
                fused = _FinalizeQkvArgs(
                    packed,
                    boundary,
                    w.data_ptr(),
                    out_qkv.data_ptr(),
                    self.qkv_phase_bf16.data_ptr(),
                )
                launch_struct(self.qkv_fn_bf16, (256, 1, 1), (512, 1, 1), fused, sp)
        return out

    def run_col_unpool_bf16(
        self,
        y: torch.Tensor,
        gamma: torch.Tensor,
        scores: torch.Tensor,
        ids: torch.Tensor,
        weight: torch.Tensor,
        *,
        local_start: int,
        bank: int,
        num_local: int = 32,
        eps: float = 1e-8,
        gain: float = 0.0,
        stream_ptr: int | None = None,
    ) -> torch.Tensor:
        M = int(ids.shape[0])
        assert M in self.col_unpool
        assert weight.shape == (8192, 4096) and weight.dtype == torch.bfloat16
        assert weight.is_contiguous()
        rows = M // 8 if M >= 64 else M
        sp = (
            stream_ptr
            if stream_ptr is not None
            else torch.cuda.current_stream(self.device).cuda_stream
        )
        fin = _Tp8ColsArgs(
            y=y.data_ptr(),
            gamma=gamma.data_ptr(),
            scores=scores.data_ptr(),
            ids=ids.data_ptr(),
            out=self.out_bf16.data_ptr(),
            scales=self.scales.data_ptr(),
            peers=self.peers_arr,
            slice_state=self.slice_state.data_ptr(),
            local_start=local_start,
            num_local=num_local,
            eps=eps,
            gain=gain,
            rank=self.rank,
            rows=M,
            max_rows=self.max_rows,
            _pad=0,
            deadline_ticks=self.deadline_ticks,
        )
        fn, phase = self.col_unpool[M]
        args = _ColUnpoolArgs(
            fin=fin,
            weight=weight.data_ptr(),
            col_peers=self.col_peers_arr,
            phase=phase.data_ptr(),
            done=self.col_done.data_ptr(),
            col_epoch=self.col_epoch.data_ptr(),
            bank=bank & 1,
            _pad=0,
        )
        launch_struct(fn, (M + 64, 1, 1), (512, 1, 1), args, sp)
        wargs = _ColWaitArgs(
            col_peers=self.col_peers_arr,
            wait_epoch=self.col_wait_epoch.data_ptr(),
            rank=self.rank,
            bank=bank & 1,
            deadline_ticks=self.deadline_ticks,
        )
        launch_struct(self.col_wait_fn, (1, 1, 1), (64, 1, 1), wargs, sp)
        return self.col_bufs[bank & 1][:rows]

    def run_col_qkv_bf16(
        self,
        y: torch.Tensor,
        gamma: torch.Tensor,
        scores: torch.Tensor,
        ids: torch.Tensor,
        weight: torch.Tensor,
        boundary: _BoundaryArgs,
        qkv_weight: torch.Tensor,
        qkv_partial: torch.Tensor,
        *,
        local_start: int,
        bank: int,
        shard_group=None,
        num_local: int = 32,
        eps: float = 1e-8,
        gain: float = 0.0,
        stream_ptr: int | None = None,
    ) -> None:
        M = int(ids.shape[0])
        assert M in self.col_qkv
        assert weight.shape == (8192, 4096) and weight.dtype == torch.bfloat16
        assert qkv_weight.shape == (2304, 8192) and qkv_weight.dtype == torch.bfloat16
        assert qkv_partial.shape == (8, M, 2304) and qkv_partial.dtype == torch.float32
        sp = (
            stream_ptr
            if stream_ptr is not None
            else torch.cuda.current_stream(self.device).cuda_stream
        )
        fin = _Tp8ColsArgs(
            y=y.data_ptr(),
            gamma=gamma.data_ptr(),
            scores=scores.data_ptr(),
            ids=ids.data_ptr(),
            out=self.out_bf16.data_ptr(),
            scales=self.scales.data_ptr(),
            peers=self.peers_arr,
            slice_state=self.slice_state.data_ptr(),
            local_start=local_start,
            num_local=num_local,
            eps=eps,
            gain=gain,
            rank=self.rank,
            rows=M,
            max_rows=self.max_rows,
            _pad=0,
            deadline_ticks=self.deadline_ticks,
        )
        _, phase = self.col_unpool[M]
        fn, seq, wait_ep, col_ep = self.col_qkv[M]
        col = _ColUnpoolArgs(
            fin=fin,
            weight=weight.data_ptr(),
            col_peers=self.col_peers_arr,
            phase=phase.data_ptr(),
            done=self.col_done.data_ptr(),
            col_epoch=col_ep.data_ptr(),
            bank=bank & 1,
            _pad=0,
        )
        boundary.p_unp = self.col_bufs[bank & 1].data_ptr()
        if shard_group is not None:
            peers_arr = (ctypes.c_uint64 * 8)(*shard_group.peers.p)
            shard = _ColShardPeers(
                peers=peers_arr,
                phase=shard_group.phase,
                rank=shard_group.rank,
                bank=shard_group.bank,
                limit=shard_group.limit,
            )
        else:
            shard = _ColShardPeers()
        args = _ColQkvArgs(
            col=col,
            boundary=boundary,
            weight=qkv_weight.data_ptr(),
            partial=qkv_partial.data_ptr(),
            seq=seq.data_ptr(),
            wait_epoch=wait_ep.data_ptr(),
            shard=shard,
        )
        launch_struct(fn, (256, 1, 1), (512, 1, 1), args, sp)
