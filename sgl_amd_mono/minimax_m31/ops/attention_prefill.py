# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Dispatch TP4 sparse prefill by query count.

The one-query walk carries a page between iterations. For 257 to 1025
tokens, each pair shares converted Q in LDS once there is more than one
workgroup per CU. Larger tiles share dequantized pages across queries.
"""

import functools

import numpy as np
import torch

from .attention_prefill_bf16mfma_gqa16_d128_p128_top16_tq2 import (
    compile_nvfp4_bf16mfma_gqa16_d128_p128_top16_tq2 as _two,
)
from .attention_prefill_f16mfma_gqa16_d128_p128_top16_tq1_walk import (
    compile_nvfp4_f16mfma_gqa16_d128_p128_top16_tq1_walk as _walk,
)
from .attention_prefill_f16mfma_gqa16_d128_p128_top16_tq2_qlds import (
    compile_nvfp4_f16mfma_gqa16_d128_p128_top16_tq2_qlds as _shared,
)
from .attention_prefill_f16mfma_gqa16_d128_p128_top16_tq3_dsplit import (
    compile_nvfp4_f16mfma_gqa16_d128_p128_top16_tq3_dsplit as _three,
)
from .attention_prefill_f16mfma_gqa16_d128_p128_top16_tq4_dsplit import (
    compile_nvfp4_f16mfma_gqa16_d128_p128_top16_tq4_dsplit as _four,
)
from .common_tensor_shim import _run_compiled
from .common_warm_up import entry

D, HG, BLK, TOPK = 128, 16, 128, 16
LOG2E_F32 = np.float32(1.4426950409)


def _variant(tokens: int):
    if tokens <= 256:
        return _walk
    if tokens <= 512:
        return _two
    if tokens <= 1025:
        return _shared
    if tokens <= 1536:
        return _three
    return _four


@functools.cache
def _get_kernel(compile_kernel, pack: bool, lazy: bool):
    if compile_kernel is _walk:
        return _walk(pack)
    return compile_kernel(pack=pack, p_f16=True, lazy=lazy)


@functools.cache
def _unit_scale(device: torch.device) -> torch.Tensor:
    return torch.ones((), dtype=torch.float32, device=device)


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
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    pack_out: torch.Tensor | None = None,
    *,
    compute_dtype: str = "fp16",
    lazy_rescale: bool = False,
) -> None:
    """Attend over 16 selected 128-token pages with one KV head per TP rank.

    Write BF16 output to out or 2112-byte sequence-parallel MXFP8 rows to
    pack_out. In the latter mode out may alias q and is never written.
    """
    if compute_dtype != "fp16" or num_kv_heads != 1:
        raise ValueError("TP4 sparse prefill requires FP16 computation and one KV head")
    n, heads, dim = q.shape
    if n == 0:
        return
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
    unit = _unit_scale(q.device)
    ks = unit if k_scale is None else k_scale
    vs = unit if v_scale is None else v_scale
    exe = _get_kernel(_variant(n), pack_out is not None, lazy_rescale)
    _run_compiled(
        exe,
        q.data_ptr(),
        kv_cache.data_ptr(),
        topk.data_ptr(),
        block_table.data_ptr(),
        query_req_id.data_ptr(),
        query_abs_pos.data_ptr(),
        out.data_ptr(),
        ks.data_ptr(),
        vs.data_ptr(),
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


def _mode(
    q,
    kv_cache,
    topk,
    block_table,
    query_req_id,
    query_abs_pos,
    num_kv_heads,
    sm_scale,
    out,
    k_scale=None,
    v_scale=None,
    pack_out=None,
    *,
    compute_dtype="fp16",
    lazy_rescale=False,
):
    return (pack_out is not None, lazy_rescale, q.device.index)


def _inputs(mode, n, q, *args, **kwargs):
    pack, lazy, _ = mode
    dev = q.device
    q0 = torch.zeros((n, HG, D), dtype=torch.bfloat16, device=dev)
    kv = torch.zeros((2, 2, BLK, 72), dtype=torch.uint8, device=dev)
    idx = torch.full((1, n, TOPK), -1, dtype=torch.int32, device=dev)
    idx[..., 0] = 0
    zeros = torch.zeros(n, dtype=torch.int32, device=dev)
    table = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    dst = torch.empty((n, HG * 132), dtype=torch.uint8, device=dev) if pack else None
    return (
        (q0, kv, idx, table, zeros, zeros, 1, D**-0.5, torch.empty_like(q0)),
        dict(pack_out=dst, lazy_rescale=lazy),
    )


nvfp4_sparse_prefill = entry(
    "attention/nvfp4_sparse_prefill_gqa16_d128_p128_top16",
    mode=_mode,
    sizes=lambda mode: (8, 512, 1024, 1536, 2048),
    inputs=_inputs,
)(nvfp4_sparse_prefill)
