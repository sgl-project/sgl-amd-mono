# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache + launch wrapper of the DSpark draft's fused q / k norm, RoPE and
fp8 K / V insert."""

import functools
import struct

import torch

from ..common.launch import run_compiled
from .kernels import draft_qkv as _kernel


@functools.cache
def _get_kernel(
    nq: int, nkv: int, block_size: int, insert: bool, in_place_qk: bool = False
):
    return _kernel.compile_qkv_norm_rope_insert(
        nq, nkv, block_size, insert, in_place_qk
    )


def qkv_norm_rope_inplace(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    num_heads: int,
    num_kv_heads: int,
) -> None:
    """In-place Gemma RMSNorm + partial NeoX RoPE (64 of 128) on Q and K heads inside qkv [n, (nq+2*nkv)*128]."""
    n = qkv.shape[0]
    if n == 0:
        return
    assert qkv.dtype == torch.bfloat16 and qkv.stride(1) == 1
    assert positions.dtype == torch.int64 and positions.is_contiguous()
    assert (
        cos_sin_cache.dtype == torch.bfloat16
        and cos_sin_cache.is_contiguous()
        and cos_sin_cache.shape[1] == _kernel.ROT
    )
    run_compiled(
        _get_kernel(num_heads, num_kv_heads, 1, False, True),
        qkv.data_ptr(),
        positions.data_ptr(),
        0,
        cos_sin_cache.data_ptr(),
        q_norm_weight.data_ptr(),
        k_norm_weight.data_ptr(),
        0,
        0,
        0,
        0,
        n,
        cos_sin_cache.shape[0],
        0,
        0,
        0,
        qkv.stride(0),
        struct.unpack("<q", struct.pack("<d", eps))[0],
        0,
        torch.cuda.current_stream(),
    )


def warmup_qkv_norm_rope_inplace(
    num_heads: int = 16, num_kv_heads: int = 1, device: torch.device | None = None
) -> None:
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    qkv = torch.zeros(
        (1, (num_heads + 2 * num_kv_heads) * _kernel.D),
        dtype=torch.bfloat16,
        device=device,
    )
    pos = torch.zeros((1,), dtype=torch.int64, device=device)
    w = torch.zeros((_kernel.D,), dtype=torch.bfloat16, device=device)
    cs = torch.zeros((2, _kernel.ROT), dtype=torch.bfloat16, device=device)
    qkv_norm_rope_inplace(qkv, pos, w, w, cs, 1e-6, num_heads, num_kv_heads)


class DraftQkv:
    __call__ = staticmethod(qkv_norm_rope_inplace)

    def __init__(self, device):
        self.device = device

    def warm_up(self):
        warmup_qkv_norm_rope_inplace(16, 1, self.device)

    def blocker(
        self,
        qkv,
        positions,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        eps,
        num_heads,
        num_kv_heads,
    ):
        if (
            (num_heads, num_kv_heads) != (16, 1)
            or qkv.ndim != 2
            or qkv.shape[1] != 2304
            or qkv.stride(1) != 1
            or qkv.dtype != torch.bfloat16
            or positions.shape != (qkv.shape[0],)
            or positions.dtype != torch.int64
            or not positions.is_contiguous()
            or cos_sin_cache.dtype != torch.bfloat16
            or not cos_sin_cache.is_contiguous()
            or cos_sin_cache.shape[1] != _kernel.ROT
            or any(
                t.device != self.device
                for t in (qkv, positions, q_norm_weight, k_norm_weight, cos_sin_cache)
            )
        ):
            return "expected a BF16 GQA16 draft projection and one position per token"
        return None


def prepare(device):
    return DraftQkv(device)
