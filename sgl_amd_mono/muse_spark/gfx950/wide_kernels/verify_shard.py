# SPDX-License-Identifier: Apache-2.0
"""Shard the replicated projections by token, retaining the model's EP routing.

A full token is owned by one TP rank between the attention output and the
next QKV. Only the packed MXFP4 input and top-8 decisions are gathered for
the experts. The residual stays on its owner up to the last BF16 layer.
"""

import ctypes

import torch
import torch.distributed as dist
import triton

from sgl_amd_mono.common.peer import PeerBuffer

from ..wide_ops import _BoundaryArgs, _Peers8
from .experts import allocate_routes
from .fp8w_small_m_gemm import _fp8_rowmajor_3d
from .hip import launch_struct
from .router_pooler_topk import _joint_finish, joint_router_pooler_topk_fp8

SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel", '"tp_group"'),
    "srt/distributed/parallel_state.py": (
        "all_gather_into_tensor",
        "reduce_scatter_tensor",
    ),
}


class _ShardPeers(ctypes.Structure):
    _fields_ = [
        ("peers", _Peers8),
        ("phase", ctypes.c_uint64),
        ("rank", ctypes.c_uint32),
        ("bank", ctypes.c_uint32),
        ("limit", ctypes.c_uint64),
    ]


class _SendArgs(ctypes.Structure):
    _fields_ = [("bnd", _BoundaryArgs), ("group", _ShardPeers)]


assert ctypes.sizeof(_SendArgs) == 176


class _ShardRoutes(ctypes.Structure):
    _fields_ = [
        ("group", _ShardPeers),
        ("q", ctypes.c_uint64),
        ("scales", ctypes.c_uint64),
        ("ids", ctypes.c_uint64),
        ("scores", ctypes.c_uint64),
        ("sid", ctypes.c_uint64),
        ("eid", ctypes.c_uint64),
        ("rows", ctypes.c_int32),
        ("bm", ctypes.c_int32),
        ("nb", ctypes.c_int32),
        ("start", ctypes.c_int32),
    ]


assert ctypes.sizeof(_ShardRoutes) == 152


class ShardTransfers:
    """Two IPC banks reserved for the 60 alternating MXFP4 layers."""

    def __init__(self, rank, group, device):
        # Each bank holds the owner's packed rows and scales followed
        # by top-8 IDs and scores for all eight ranks.
        stride = 64 * (2048 + 128 + 8 * 64)
        phases = 65 + 64
        exchange_start = 2 * stride + (phases + 1) * 128
        self.storage = PeerBuffer(
            exchange_start + 2 * 512 * 8192 * 2, group, rank, 8, device
        )
        self.phase = torch.zeros(phases, device=device, dtype=torch.int32)
        peers = _Peers8()
        for j, ptr in enumerate(self.storage.addresses.tolist()):
            peers.p[j] = ptr
        self.groups = tuple(
            _ShardPeers(peers, self.phase.data_ptr(), rank, bank, 60 * 100_000_000)
            for bank in range(2)
        )
        self.packets = self.storage.bytes[: 2 * stride].view(torch.int32).view(2, -1)
        self.inputs = (
            self.storage.bytes[exchange_start:].view(torch.bfloat16).view(2, 512, 8192)
        )
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def exchange_args(self, args, bank):
        return _SendArgs(args, self.groups[bank])

    def gather_routes(self, ops, bank, m, start):
        q, s = ops.xin_q[:m], ops.xin_s[:m]
        ids, scores = ops.ids[:m], ops.scores[:m]
        sid, eid, layout = allocate_routes(m, ops.device)
        args = _ShardRoutes(
            self.groups[bank],
            q.data_ptr(),
            s.data_ptr(),
            ids.data_ptr(),
            scores.data_ptr(),
            sid.data_ptr(),
            eid.data_ptr(),
            m,
            layout[2],
            eid.numel(),
            start,
        )
        launch_struct(
            ops.fns["muse_wide_shard_routes"],
            (1 + m // 8, 1, 1),
            (1024, 1, 1),
            args,
            torch.cuda.current_stream(ops.device).cuda_stream,
        )
        return scores, ids, q, s, (sid, eid)


class VerifyShard:
    def __init__(self, rows, rank, group):
        assert 64 <= rows <= 512 and rows % 64 == 0
        self.rows = rows
        self.size = rows // 8
        self.owned = slice(rank * self.size, (rank + 1) * self.size)
        self.group = group

    @staticmethod
    def applies(rows):
        return 64 <= rows <= 512 and rows % 64 == 0

    @classmethod
    def for_rows(cls, rows, rank):
        if not cls.applies(rows):
            return None
        from sglang.srt.runtime_context import get_parallel

        return cls(rows, rank, get_parallel().tp_group)

    def reduce_o(self, partial):
        out = torch.empty_like(partial[self.owned])
        self.group.reduce_scatter_tensor(out, partial)
        return out

    def gather(self, x):
        # AITER AG moves 16-byte packs. Using the BF16 view also admits
        # FP8 and integer payloads without casting the data.
        y = x.new_empty((x.shape[0] * 8, *x.shape[1:]))
        self.group.all_gather_into_tensor(
            y.view(torch.bfloat16), x.view(torch.bfloat16)
        )
        return y

    def route(self, transfers, ops, fb, fq, fs, layer, multiplier, projected):
        h = self.size
        bank = layer.view.layer_id & 1
        packet = transfers.packets[bank, : h * 672]
        q, s, ids, scores = packet.split((h * 512, h * 32, h * 64, h * 64))
        quant_out = q.view(torch.uint8), s.view(torch.uint8)
        ids = ids.view(self.rows, 8)[self.owned]
        scores = scores.view(torch.float32).view(self.rows, 8)[self.owned]
        route_out = scores, ids
        broadcast = (
            transfers.storage.addresses,
            ids.data_ptr() - transfers.storage.local,
        )
        args = layer.view.bias, layer.view.xn_w, multiplier, 1.0, 1e-5
        if projected is None:
            joint_router_pooler_topk_fp8(
                fq,
                fs,
                fb,
                layer.packed,
                layer.pool,
                *args,
                quant_out=quant_out,
                route_out=route_out,
                broadcast=broadcast,
            )
        else:
            _joint_finish(
                projected,
                4,
                h,
                *args,
                quant_out,
                (fs, layer.pool[1]),
                route_out,
                broadcast=broadcast,
            )
        return transfers.gather_routes(ops, bank, self.rows, layer.start)

    def unpool(self, q, s, weight):
        # Split K changes the accumulator order. Keep one unsplit dot and
        # stream 512 K columns at a time for the small token shard.
        h = self.size
        y = torch.empty((h, 8192), device=q.device, dtype=torch.bfloat16)
        _fp8_rowmajor_3d[(256, 1, 1)](
            q,
            weight[0],
            y,
            h,
            8192,
            4096,
            triton.next_power_of_2(h),
            32,
            512,
            1,
            True,
            s,
            weight[1],
            num_warps=4,
            num_stages=3,
            matrix_instr_nonkdim=16,
        )
        return y
