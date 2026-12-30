# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/attention/nvfp4_sparse_prefill_gqa16_d128_p128_top16/host.py
"""NVFP4 sparse prefill for long query batches in the Quark recipe."""

import functools

import numpy as np
import torch

from ...gfx950.launch import run_compiled
from ...gfx950.stages.sparse_attention import compile_prefill

D, HG, BLK, TOPK = 128, 16, 128, 16
LOG2E_F32 = np.float32(1.4426950409)
MIN_ROWS, MAX_ROWS = 1537, 32768

_kernel = functools.cache(compile_prefill)


def nvfp4_sparse_prefill(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk: torch.Tensor,
    block_table: torch.Tensor,
    query_req_id: torch.Tensor,
    query_abs_pos: torch.Tensor,
    num_kv_heads: int,
    sm_scale: float,
    out: torch.Tensor,
    pack_out: torch.Tensor | None = None,
) -> None:
    """Attend over 16 selected 128-token pages with one KV head per TP rank.

    Write BF16 output to out or 2112-byte sequence-parallel MXFP8 rows to
    pack_out. In the latter mode out may alias q and is never written.
    """
    n, heads, dim = q.shape
    assert MIN_ROWS <= n <= MAX_ROWS
    assert (heads, dim) == (HG, D)
    assert out.dtype == q.dtype == torch.bfloat16
    assert out.shape == q.shape and q.is_contiguous() and out.is_contiguous()
    if pack_out is not None:
        assert pack_out.dtype == torch.uint8 and pack_out.is_contiguous()
        assert pack_out.shape == (n, HG * 132)
    assert kv_cache.dtype == torch.uint8 and kv_cache.shape[1:] == (2, BLK, 72)
    assert kv_cache.stride(1) == BLK * 72 and kv_cache.stride(3) == 1
    assert kv_cache.stride(0) < 2**31
    assert topk.dtype == torch.int32 and topk.shape == (1, n, TOPK)
    assert topk.stride(2) == 1 and topk.stride(1) == TOPK
    for t in (block_table, query_req_id, query_abs_pos):
        assert t.dtype == torch.int32 and t.stride(-1) == 1
    assert query_req_id.numel() >= n and query_abs_pos.numel() >= n
    exe = _kernel(pack=pack_out is not None)
    run_compiled(
        exe,
        q.data_ptr(),
        kv_cache.data_ptr(),
        topk.data_ptr(),
        block_table.data_ptr(),
        query_req_id.data_ptr(),
        query_abs_pos.data_ptr(),
        out.data_ptr(),
        0 if pack_out is None else pack_out.data_ptr(),
        n,
        HG,
        1,
        topk.stride(0),
        block_table.stride(0),
        kv_cache.stride(0),
        float(np.float32(sm_scale) * LOG2E_F32),
        torch.cuda.current_stream(q.device),
    )


def warm_up(dev):
    """Compile both output layouts with a valid page before graph capture."""
    n = MIN_ROWS
    q0 = torch.zeros((n, HG, D), dtype=torch.bfloat16, device=dev)
    kv = torch.zeros((2, 2, BLK, 72), dtype=torch.uint8, device=dev)
    idx = torch.full((1, n, TOPK), -1, dtype=torch.int32, device=dev)
    idx[..., 0] = 0
    zeros = torch.zeros(n, dtype=torch.int32, device=dev)
    table = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    out = torch.empty_like(q0)
    dst = torch.empty((n, HG * 132), dtype=torch.uint8, device=dev)
    for packed in (None, dst):
        nvfp4_sparse_prefill(
            q0, kv, idx, table, zeros, zeros, 1, D**-0.5, out, pack_out=packed
        )
