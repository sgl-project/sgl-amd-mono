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
                "muse_tp8_rs512",
                "muse_tp8_cols_fill",
                "muse_tp8_fin_unpool32",
                "muse_tp8_fin_qkv32",
                "muse_tp8_fin_unpool64",
                "muse_tp8_fin_rs_unpool64",
                "muse_tp8_fin_rs_unpool128",
            ),
            flags=("-ffp-contract=off", "-DMUSE_SQRT=__builtin_amdgcn_sqrtf", "-DNR=8"),
            headers=(_HIP_SRC.with_name("post_qkv.h"),),
        )
        self.fn_fill = fns["muse_tp8_cols_fill"]
        self.scatter = scatter
        if not scatter and max_rows >= 32:
            self.qkv_fn = fns["muse_tp8_fin_qkv32"]
            # One epoch per CTA and 32 copies of the 128 unpool and
            # 32 normalized-row ready words, the latter on a 64-word pitch.
            self.qkv_phase = torch.zeros(
                256 + 32 * (128 + 64), dtype=torch.int32, device=self.device
            )
        self.fn_run = fns["muse_tp8_rs512" if scatter else "muse_tp8_2s_coop512"]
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
        self.scales = torch.empty(max_rows, dtype=torch.float32, device=self.device)

        sp = torch.cuda.current_stream(self.device).cuda_stream
        launch_struct(
            self.fn_fill,
            (256, 1, 1),
            (256, 1, 1),
            _FillArgs(p=self.peer.local, n16=nbytes // 16),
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
