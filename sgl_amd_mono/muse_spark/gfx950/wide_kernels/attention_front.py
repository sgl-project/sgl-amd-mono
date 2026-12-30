# SPDX-License-Identifier: Apache-2.0
"""Overlap the TP8 attention output reduction with router and pooler weight reads."""

import ctypes

import torch
import torch.distributed as dist

from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.muse_spark.gfx950.wide_ops import _BoundaryArgs, _Peers8

from .hip import launch_struct
from .verify_shard import _ShardPeers


class _NormArgs(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint64)
        for name in (
            "branch",
            "stream",
            "alpha",
            "beta",
            "pre",
            "new_stream",
            "output",
            "pool_input",
            "scale",
        )
    ]


class _Exchange(ctypes.Structure):
    _fields_ = [
        ("norm", _NormArgs),
        ("peers", _Peers8),
        ("phase", ctypes.c_uint64),
        ("rank", ctypes.c_int32),
        ("pad", ctypes.c_int32),
        ("limit", ctypes.c_uint64),
    ]


class _FrontArgs(ctypes.Structure):
    _fields_ = [
        ("exchange", _Exchange),
        ("pool", ctypes.c_uint64),
        ("router", ctypes.c_uint64),
        ("partial", ctypes.c_uint64),
        ("ready", ctypes.c_uint64),
        ("count", ctypes.c_uint64),
        ("slots", ctypes.c_uint64),
        ("blocks", ctypes.c_uint64),
        ("pitch", ctypes.c_int32),
        ("stride", ctypes.c_int32),
    ]


assert ctypes.sizeof(_FrontArgs) == 224


class _Owned(ctypes.Structure):
    _fields_ = [
        ("norm", _NormArgs),
        ("group", _ShardPeers),
        ("rows", ctypes.c_int32),
        ("pad", ctypes.c_int32),
    ]


class _OwnedFront(ctypes.Structure):
    _fields_ = [
        ("owner", _Owned),
        ("pool", ctypes.c_uint64),
        ("router", ctypes.c_uint64),
        ("partial", ctypes.c_uint64),
        ("phase", ctypes.c_uint64),
    ]


assert ctypes.sizeof(_Owned) == 168 and ctypes.sizeof(_OwnedFront) == 200


_PROJECT_FIELDS = [
    ("boundary", _BoundaryArgs),
    ("weight", ctypes.c_uint64),
    ("partial", ctypes.c_uint64),
    ("phase", ctypes.c_uint64),
]


class _Next(ctypes.Structure):
    _fields_ = _PROJECT_FIELDS + [
        ("peers", _Peers8),
        ("rank", ctypes.c_uint32),
        ("pad", ctypes.c_uint32),
        ("limit", ctypes.c_uint64),
    ]


class _ShardNext(ctypes.Structure):
    _fields_ = _PROJECT_FIELDS + [("group", _ShardPeers)]


assert ctypes.sizeof(_Next) == 192 and ctypes.sizeof(_ShardNext) == 200


class Front:
    """The row's three slots rotate independently of rows outside the current width."""

    def __init__(self, ops, rank, group, device, widths):
        self.rank = rank
        self.limit = 60 * 100_000_000
        self.epochs = {
            m: torch.zeros(256 + 16 * 64, dtype=torch.int32, device=device)
            for m in widths
            if m in (32, 64)
        }
        self.owned_fn = ops.fns["muse_wide_owned_output"]
        # The producers and readers of a given row count always advance
        # together. Keep their epochs independent across graph widths.
        self.owned_front = {}
        for rows in (8, 16, 32):
            if rows * 8 in widths:
                waves = 7 if rows == 16 else 8
                pool = (256 + waves - 1) // waves
                grid = rows + 4 * (pool + 16)
                assert grid <= 256
                phase = torch.zeros(256 + 16 * 64, dtype=torch.int32, device=device)
                self.owned_front[rows] = ops.fns[f"muse_wide_owned{rows}"], grid, phase
        self.fns = {m: ops.fns[f"muse_wide_front{m}"] for m in self.epochs}
        self.out = torch.empty((64, 8192), dtype=torch.bfloat16, device=device)
        self.pool = torch.empty_like(self.out, dtype=torch.float8_e4m3fn)
        self.scales = torch.empty(64, dtype=torch.float32, device=device)
        self.parts = torch.empty(4 * 64 * 4608, dtype=torch.float32, device=device)
        self.residual = torch.empty((2, 64, 8192), dtype=torch.float32, device=device)
        self.next_epochs = {
            m: torch.zeros(256 + 32 * 64, dtype=torch.int32, device=device)
            for m in self.epochs
        }
        self.next_fns = {m: ops.fns[f"muse_wide_post{m}"] for m in self.epochs}
        self.next_fns_bf16 = {
            m: ops.fns[f"muse_wide_post{m}_bf16"] for m in self.epochs
        }
        self.next_fns_bf16in = {
            m: ops.fns[f"muse_wide_post{m}_bf16in"] for m in self.epochs if m == 32
        }
        self.shard_post_epochs = {}
        self.shard_post_fns = {}
        self.shard_post_fns_bf16 = {}
        self.shard_post_fns_bf16in = {}
        for m in (64,):
            if m in widths:
                h = m // 8
                self.shard_post_epochs[h] = torch.zeros(
                    256 + 32 * 64, dtype=torch.int32, device=device
                )
                if m == 64:
                    self.shard_post_fns[h] = ops.fns["muse_wide_post_shard64"]
                    self.shard_post_fns_bf16in[h] = ops.fns[
                        "muse_wide_post_shard64_bf16in"
                    ]
                self.shard_post_fns_bf16[h] = ops.fns[f"muse_wide_post_shard{m}_bf16"]
        max_next = max(
            (*self.epochs, *(h * 8 for h in self.shard_post_epochs)), default=0
        )
        self.next_partial = (
            torch.empty(8 * max_next * 2304, dtype=torch.float32, device=device)
            if max_next
            else None
        )
        if not self.epochs:
            return
        self.peer = PeerBuffer(6 * 8 * 64 * 2048 + 128, group, rank, 8, device)
        self.peer.bytes.fill_(255)
        self.peers = _Peers8()
        for j, ptr in enumerate(self.peer.addresses.tolist()):
            self.peers.p[j] = ptr
        self.phase = torch.zeros(64, dtype=torch.int32, device=device)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def prepare(self, m, weight):
        return self, weight, self.next_partial[: 8 * m * 2304].view(8, m, 2304)

    def project(
        self, boundary, weight, partial, group=None, *, scaled=True, bf16_in=False
    ):
        m = boundary.M
        assert (
            weight.shape == (2304, 8192)
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
        )
        if group is not None:
            assert m in self.shard_post_epochs and partial.shape[1] == m * 8
            epoch = self.shard_post_epochs[m]
            fn = (
                self.shard_post_fns_bf16in[m]
                if bf16_in
                else (self.shard_post_fns[m] if scaled else self.shard_post_fns_bf16[m])
            )
            args = _ShardNext(
                boundary, weight.data_ptr(), partial.data_ptr(), epoch.data_ptr(), group
            )
        else:
            assert m == partial.shape[1]
            epoch = self.next_epochs[m]
            fn = (
                self.next_fns_bf16in[m]
                if bf16_in
                else (self.next_fns[m] if scaled else self.next_fns_bf16[m])
            )
            args = _Next(
                boundary,
                weight.data_ptr(),
                partial.data_ptr(),
                epoch.data_ptr(),
                self.peers,
                self.rank,
                0,
                self.limit,
            )
        launch_struct(
            fn,
            (m + 192, 1, 1),
            (512, 1, 1),
            args,
            torch.cuda.current_stream(weight.device).cuda_stream,
        )

    def run(self, branch, stream, layer, queue, transfers=None):
        m = stream.shape[0]
        v = layer.view
        residual = self.residual[v.layer_id & 1, :m]
        partial = self.parts[: 4 * m * 4608].view(4, m, 4608)
        norm = _NormArgs(
            branch.data_ptr(),
            stream.data_ptr(),
            v.alpha.data_ptr(),
            v.beta.data_ptr(),
            v.pre_w.data_ptr(),
            residual.data_ptr(),
            self.out.data_ptr(),
            self.pool.data_ptr(),
            self.scales.data_ptr(),
        )
        if transfers is not None:
            owner = _Owned(norm, transfers.groups[v.layer_id & 1], m, 0)
            if m in self.owned_front:
                fn, grid, phase = self.owned_front[m]
                args = _OwnedFront(
                    owner,
                    layer.pool[0].data_ptr(),
                    layer.packed[4096:].data_ptr(),
                    partial.data_ptr(),
                    phase.data_ptr(),
                )
            else:
                fn, grid, args, partial = self.owned_fn, m, owner, None
            launch_struct(
                fn,
                (grid, 1, 1),
                (1024, 1, 1),
                args,
                torch.cuda.current_stream(branch.device).cuda_stream,
            )
            return self.out[:m], residual, self.pool[:m], self.scales[:m], partial
        args = _FrontArgs(
            _Exchange(
                norm, self.peers, self.phase.data_ptr(), self.rank, 0, self.limit
            ),
            layer.pool[0].data_ptr(),
            layer.packed[4096:].data_ptr(),
            partial.data_ptr(),
            self.epochs[m].data_ptr(),
            queue.count.data_ptr(),
            queue.sid.data_ptr(),
            queue.eid.data_ptr(),
            queue.pitch,
            queue.stride,
        )
        launch_struct(
            self.fns[m],
            (m + 192, 1, 1),
            (512, 1, 1),
            args,
            torch.cuda.current_stream(branch.device).cuda_stream,
        )
        return self.out[:m], residual, self.pool[:m], self.scales[:m], partial
