# SPDX-License-Identifier: Apache-2.0
"""Host dispatch for ``attention.minimax_m31.fp8.draft_prefix_gqa16_d128``."""

from __future__ import annotations

import torch

from .gfx950 import _run_compiled, compile_stage1

VARIANTS = {"prefix16": {"s1_wpe": 2}}


def can_serve(
    *,
    q_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    bs: int,
    l_ext: int,
    l_pad: int,
    sliding_window_size: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> tuple[bool, str]:
    """Return ``(True, "")`` when the gfx950 FlyDSL kernel serves this call, else ``(False, reason)``."""
    if l_ext not in (3, 7) or l_pad not in (4, 8):
        return False, f"unsupported l_ext={l_ext} / l_pad={l_pad} (expected l_ext in (3,7), l_pad in (4,8))"
    if q_extend.dtype != torch.bfloat16:
        return False, f"unsupported q dtype {q_extend.dtype} (expected bfloat16)"
    if k_buffer.dtype != torch.float8_e4m3fn or v_buffer.dtype != torch.float8_e4m3fn:
        return False, f"unsupported k/v dtype ({k_buffer.dtype}, {v_buffer.dtype}) (expected float8_e4m3fn)"
    if q_extend.shape != (bs * l_ext, 16, 128):
        return False, f"unsupported q shape {tuple(q_extend.shape)} (expected ({bs * l_ext}, 16, 128))"
    if qo_indptr.dtype != torch.int64 or kv_indptr.dtype != torch.int32 or kv_indices.dtype != torch.int64:
        return False, (
            f"unsupported indptr/indices dtypes ({qo_indptr.dtype}, {kv_indptr.dtype}, {kv_indices.dtype})"
        )
    if sliding_window_size <= 0:
        return False, f"sliding_window_size must be positive, got {sliding_window_size}"
    if k_scale != 1.0 or v_scale != 1.0:
        return False, f"unsupported k_scale={k_scale}, v_scale={v_scale} (expected 1.0)"
    return True, ""


def draft_prefix_stage1(
    *,
    bs: int,
    num_splits: int,
    q_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    att_out: torch.Tensor,
    att_lse: torch.Tensor,
    sm_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    sliding_window_size: int = 4095,
    waves_per_eu: int = 2,
) -> None:
    """Launch gfx950 FlyDSL FP8 draft prefix attention Stage 1 into ``att_out`` / ``att_lse``."""
    if (
        qo_indptr.dtype != torch.int64
        or kv_indptr.dtype != torch.int32
        or kv_indices.dtype != torch.int64
        or q_extend.dtype != torch.bfloat16
        or q_extend.ndim != 3
        or q_extend.shape[1] != 16
        or q_extend.shape[2] != 128
    ):
        raise ValueError(
            f"Unsupported draft_prefix_gqa16_d128 operands: q={tuple(q_extend.shape)}/{q_extend.dtype}, "
            f"qo={qo_indptr.dtype}, kv={kv_indptr.dtype}, idx={kv_indices.dtype}"
        )
    exe = compile_stage1(int(waves_per_eu), int(sliding_window_size))
    _run_compiled(
        exe,
        q_extend.data_ptr(),
        k_buffer.data_ptr(),
        v_buffer.data_ptr(),
        qo_indptr.data_ptr(),
        kv_indptr.data_ptr(),
        kv_indices.data_ptr(),
        att_out.data_ptr(),
        att_lse.data_ptr(),
        int(num_splits),
        int(q_extend.stride(0) * q_extend.element_size()),
        int(q_extend.stride(1) * q_extend.element_size()),
        int(k_buffer.stride(0) * k_buffer.element_size()),
        int(v_buffer.stride(0) * v_buffer.element_size()),
        int(att_out.stride(0)),
        int(att_out.stride(1)),
        int(att_out.stride(2)),
        int(att_out.stride(3)),
        int(att_lse.stride(0)),
        int(att_lse.stride(1)),
        int(att_lse.stride(2)),
        float(sm_scale * k_scale),
        float(v_scale),
        int(bs),
        torch.cuda.current_stream(q_extend.device),
    )
