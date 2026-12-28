# SPDX-License-Identifier: Apache-2.0
"""FP8 draft prefix attention with separate partials and combine stages."""

from __future__ import annotations

import torch

from .attention.kernels.draft_gfx950 import compile_stage1
from .attention.kernels.draft_stage2 import compile_stage2_combine
from .common.launch import run_compiled

VARIANTS = {"prefix16": {"s1_wpe": 2, "s2_wpe": 2}}


def choose_splits(bs: int) -> int:
    """Choose a split count within the 32-way verification workspace."""
    if bs <= 8:
        return 32
    if bs <= 32:
        return 16
    return max(1, min(32, 512 // max(1, int(bs))))


def draft_prefix_stage2(
    *,
    bs: int,
    num_splits: int,
    att_out: torch.Tensor,
    att_lse: torch.Tensor,
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    o_out: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    sm_scale: float,
    l_pad: int = 8,
    live_fp8: bool = True,
    rows_per_wg: int = 0,
    balanced: bool = False,
    waves_per_eu: int = 2,
) -> None:
    """Combine split prefix states and the live draft extension on gfx950."""
    if rows_per_wg <= 0:
        rows_per_wg = 1 if bs <= 4 else (2 if bs <= 16 else 4)
    n_row_grps = (int(l_pad) + rows_per_wg - 1) // rows_per_wg
    exe = compile_stage2_combine(
        int(rows_per_wg), int(waves_per_eu), bool(live_fp8), bool(balanced)
    )
    run_compiled(
        exe,
        att_out.data_ptr(),
        att_lse.data_ptr(),
        q_extend.data_ptr(),
        k_extend.data_ptr(),
        v_extend.data_ptr(),
        o_out.data_ptr(),
        qo_indptr.data_ptr(),
        kv_indptr.data_ptr(),
        int(num_splits),
        int(att_out.stride(0)),
        int(att_out.stride(1)),
        int(att_out.stride(2)),
        int(att_out.stride(3)),
        int(att_lse.stride(0)),
        int(att_lse.stride(1)),
        int(att_lse.stride(2)),
        int(q_extend.stride(0) * q_extend.element_size()),
        int(q_extend.stride(1) * q_extend.element_size()),
        int(k_extend.stride(0) * k_extend.element_size()),
        int(v_extend.stride(0) * v_extend.element_size()),
        int(o_out.stride(0) * o_out.element_size()),
        int(o_out.stride(1) * o_out.element_size()),
        float(sm_scale),
        int(bs),
        int(n_row_grps),
        torch.cuda.current_stream(q_extend.device),
    )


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
    if (l_ext, l_pad) not in ((3, 4), (7, 8)):
        return (
            False,
            f"unsupported l_ext={l_ext} / l_pad={l_pad} (expected (3,4) or (7,8))",
        )
    if q_extend.dtype != torch.bfloat16:
        return False, f"unsupported q dtype {q_extend.dtype} (expected bfloat16)"
    if k_buffer.dtype != torch.float8_e4m3fn or v_buffer.dtype != torch.float8_e4m3fn:
        return (
            False,
            f"unsupported k/v dtype ({k_buffer.dtype}, {v_buffer.dtype}) (expected float8_e4m3fn)",
        )
    if q_extend.shape != (bs * l_ext, 16, 128):
        return (
            False,
            f"unsupported q shape {tuple(q_extend.shape)} (expected ({bs * l_ext}, 16, 128))",
        )
    if (
        qo_indptr.dtype != torch.int64
        or kv_indptr.dtype != torch.int32
        or kv_indices.dtype != torch.int64
    ):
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
    balanced: bool = False,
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
    exe = compile_stage1(int(waves_per_eu), int(sliding_window_size), bool(balanced))
    run_compiled(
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


class DraftVerify:
    def warm_up(self):
        compile_stage1(2, 4096, True)
        for rows in (1, 2, 4):
            compile_stage2_combine(rows, 2, True, True)

    def blocker(self, **kwargs):
        fields = (
            "q_extend",
            "k_buffer",
            "v_buffer",
            "qo_indptr",
            "kv_indptr",
            "kv_indices",
            "sliding_window_size",
            "k_scale",
            "v_scale",
            "l_ext",
            "l_pad",
        )
        _, reason = can_serve(
            bs=kwargs["qo_indptr"].numel() - 1,
            **{name: kwargs[name] for name in fields},
        )
        return reason or None

    def __call__(
        self,
        *,
        q_extend,
        k_extend,
        v_extend,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        sm_scale,
        o_out,
        k_scale,
        v_scale,
        sliding_window_size,
        l_ext,
        l_pad,
        att_out,
        att_lse,
        max_splits,
    ) -> bool:
        """Decline before writing output. A launched stage must finish or raise."""
        bs = qo_indptr.numel() - 1
        inputs = dict(
            bs=bs,
            q_extend=q_extend,
            k_buffer=k_buffer,
            v_buffer=v_buffer,
            qo_indptr=qo_indptr,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            sliding_window_size=sliding_window_size,
            k_scale=k_scale,
            v_scale=v_scale,
        )
        if not can_serve(**inputs, l_ext=l_ext, l_pad=l_pad)[0]:
            return False

        # Both stages must agree on the split boundaries.
        launch = dict(
            att_out=att_out,
            att_lse=att_lse,
            num_splits=min(max_splits, choose_splits(bs)),
            sm_scale=sm_scale,
            balanced=True,
        )
        variant = VARIANTS["prefix16"]
        draft_prefix_stage1(**inputs, **launch, waves_per_eu=variant["s1_wpe"])
        draft_prefix_stage2(
            **launch,
            bs=bs,
            q_extend=q_extend,
            k_extend=k_extend,
            v_extend=v_extend,
            o_out=o_out,
            qo_indptr=qo_indptr,
            kv_indptr=kv_indptr,
            l_pad=l_pad,
            live_fp8=True,
            waves_per_eu=variant["s2_wpe"],
        )
        return True


def prepare():
    """Attend to the E4M3 prefix and live draft tokens.

    Combine split softmax partials before rounding to BF16. On uniform
    attention, attention/draft_prefix_gqa16_d128 uses rtol=0.008 and atol=0."""
    return DraftVerify()
