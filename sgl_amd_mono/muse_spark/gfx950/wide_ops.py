# SPDX-License-Identifier: Apache-2.0
"""Preloaded route exchange and FFN boundary kernels for Muse Spark on gfx950."""

from __future__ import annotations

import ctypes
from pathlib import Path

import torch

from .wide_kernels import hip

MAX_M = 512

_HIP_SRC = Path(__file__).with_name("wide_ops.hip")


class _Peers8(ctypes.Structure):
    _fields_ = [("p", ctypes.c_uint64 * 8)]


class _BoundaryArgs(ctypes.Structure):
    _fields_ = [
        ("p_unp", ctypes.c_uint64),
        ("xs", ctypes.c_uint64),
        ("ws", ctypes.c_uint64),
        ("stream", ctypes.c_uint64),
        ("post_w", ctypes.c_uint64),
        ("alpha", ctypes.c_uint64),
        ("beta", ctypes.c_uint64),
        ("next_w", ctypes.c_uint64),
        ("out_next", ctypes.c_uint64),
        ("aux_out", ctypes.c_uint64),
        ("aux_stride_u4", ctypes.c_int32),
        ("M", ctypes.c_int32),
    ]


assert ctypes.sizeof(_BoundaryArgs) == 88


class WideOps:
    """Scratch reused by successive layers on the same stream."""

    def __init__(self, device):
        self.device = torch.device(device)
        index = (
            self.device.index
            if self.device.index is not None
            else torch.cuda.current_device()
        )
        _, self.fns = hip.load(
            index,
            _HIP_SRC,
            (
                "muse_wide_shard_routes",
                "muse_wide_front32",
                "muse_wide_front64",
                "muse_wide_post32",
                "muse_wide_post64",
                "muse_wide_post_shard64",
                "muse_wide_post32_bf16",
                "muse_wide_post64_bf16",
                "muse_wide_post_shard64_bf16",
                "muse_wide_post32_bf16in",
                "muse_wide_post_shard64_bf16in",
                "muse_wide_owned_output",
                "muse_wide_owned8",
                "muse_wide_owned16",
                "muse_wide_owned32",
                "muse_wide_split",
                "muse_wide_split_bf16",
                "muse_wide_send_split",
                "muse_wide_send_split_bf16",
                "muse_wide_send_split_bf16_512",
                "muse_wide_send_bf16",
                "muse_wide_send_bf16_512",
                "muse_wide_split_last",
                "muse_wide_split_bf16_last",
                "muse_wide_bf16",
                "muse_wide_bf16_last",
            ),
            flags=("-ffp-contract=off",),
            headers=(_HIP_SRC.parent / "wide_kernels" / "post_qkv.h",),
        )
        self.xin_q = torch.empty((MAX_M, 2048), dtype=torch.uint8, device=device)
        self.xin_s = torch.empty((MAX_M, 128), dtype=torch.uint8, device=device)
        self.ids = torch.empty((MAX_M, 8), dtype=torch.int32, device=device)
        self.scores = torch.empty((MAX_M, 8), dtype=torch.float32, device=device)
        self.hidden = torch.empty((MAX_M, 8192), dtype=torch.bfloat16, device=device)

    @staticmethod
    def boundary_args(unpool, xs, ws, stream, layer, out, aux):
        return _BoundaryArgs(
            unpool.data_ptr(),
            xs.data_ptr() if xs is not None else 0,
            ws.data_ptr() if ws is not None else 0,
            stream.data_ptr(),
            layer.pfw.data_ptr(),
            layer.alpha2.data_ptr(),
            layer.beta2.data_ptr(),
            layer.npw.data_ptr(),
            out.data_ptr(),
            aux.data_ptr() if aux is not None else 0,
            aux.stride(0) // 8 if aux is not None else 0,
            stream.shape[0],
        )

    def boundary(
        self,
        unpool,
        xs,
        ws,
        stream,
        layer,
        *,
        final,
        aux,
        send=None,
        project=None,
    ):
        """Finish a split projection or take BF16, update the owned rows, and normalize."""
        m = stream.shape[0]
        assert 0 < m <= MAX_M
        is_split = unpool.dtype == torch.float32
        scaled = xs is not None
        if not is_split:
            name = "muse_wide_bf16"
        elif scaled:
            name = "muse_wide_split"
        else:
            name = "muse_wide_split_bf16"
        if final:
            name += "_last"
        out = self.hidden[:m]
        args = self.boundary_args(unpool, xs, ws, stream, layer, out, aux)
        if project is not None:
            assert not final
            front, weight, partial = project
            group = None
            if send is not None:
                bank = layer.layer_id & 1
                group = send.groups[bank]
                out = send.inputs[bank, : m * 8]
                args.out_next = out.data_ptr()
            front.project(
                args, weight, partial, group, scaled=scaled, bf16_in=not is_split
            )
            return out
        if send is not None:
            assert not final
            bank = layer.layer_id & 1
            args = send.exchange_args(args, bank)
            name = name.replace("wide_", "wide_send_")
            if (not scaled) and m == 64:
                name += "_512"
            out = send.inputs[bank, : m * 8]
        hip.launch_struct(
            self.fns[name],
            (m, 1, 1),
            (1024, 1, 1),
            args,
            torch.cuda.current_stream(self.device).cuda_stream,
        )
        return out
