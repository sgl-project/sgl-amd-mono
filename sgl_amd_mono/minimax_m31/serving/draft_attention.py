# SPDX-License-Identifier: Apache-2.0
"""Windowed draft attention on the draft runner's own Triton backend."""

from __future__ import annotations

from functools import partial

import torch

from ..gfx950 import draft_verify
from .prepare import prepare

SGLANG_READS = {
    "kernels/ops/attention/verify_mla.py": ("MAX_N_SPLITS", "_get_vmla", "can_handle"),
    "kernels/ops/attention/verify_mla_window.py": ("WindowedVerifyMLA",),
}


def wrap(runner, backend):
    if not getattr(backend, "is_gfx950_m31_draft", False):
        raise ValueError(
            "packed draft attention requires the gfx950 MiniMax Triton backend"
        )
    op = prepare(draft_verify.prepare)
    op.warm_up()
    backend.verify_mla_draft_fwd = torch.compiler.disable(partial(_verify, op))
    return backend


def _verify(
    op,
    q,
    k,
    v,
    out,
    k_cache,
    v_cache,
    qo_indptr,
    kv_indptr,
    indices,
    custom_mask,
    causal,
    mask_indptr,
    length,
    k_scale,
    v_scale,
    sm_scale,
    *,
    logit_cap,
    sliding_window_size,
    sinks,
    window_kv_offsets,
    xai_temperature_len,
    max_bs,
    bf16_dot,
):
    # SRT falls through to its standard extend kernel on a decline. Validate
    # before touching output and never inspect device values during capture.
    from sglang.kernels.ops.attention.verify_mla import (
        MAX_N_SPLITS,
        _get_vmla,
        can_handle,
    )
    from sglang.kernels.ops.attention.verify_mla_window import WindowedVerifyMLA

    if (
        causal
        or sliding_window_size != 4095
        or length not in (3, 7)
        or not can_handle(
            q,
            k,
            v,
            k_cache,
            v_cache,
            qo_indptr,
            kv_indptr,
            indices,
            custom_mask,
            causal,
            mask_indptr,
            length,
            sliding_window_size=sliding_window_size,
            sinks=sinks,
            logit_cap=logit_cap,
            xai_temperature_len=xai_temperature_len,
            allow_sliding_window=True,
        )
        or q.shape[1:] != (16, 128)
        or k.shape != (q.shape[0], 1, 128)
        or v.shape != k.shape
        or out.shape != q.shape
        or not indices.numel()
        or any(x.dtype != torch.bfloat16 or x.stride(-1) != 1 for x in (q, k, v, out))
        or q.stride(1) != 128
        or out.stride(1) != 128
        or k_cache.stride(-1) != 1
        or v_cache.stride(-1) != 1
        or any(not x.is_contiguous() for x in (qo_indptr, kv_indptr, indices))
        or not isinstance(k_scale, (float, int))
        or not isinstance(v_scale, (float, int))
    ):
        return False

    scratch = _get_vmla(
        max(max_bs, qo_indptr.numel() - 1),
        16,
        128,
        128,
        length,
        q.device,
        16,
        WindowedVerifyMLA,
    )
    return op(
        q_extend=q,
        k_extend=k,
        v_extend=v,
        o_out=out,
        k_buffer=k_cache,
        v_buffer=v_cache,
        qo_indptr=qo_indptr,
        kv_indptr=kv_indptr,
        kv_indices=indices,
        sm_scale=sm_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        sliding_window_size=sliding_window_size,
        l_ext=scratch.l_ext,
        l_pad=scratch.l_pad,
        att_out=scratch.att_out,
        att_lse=scratch.att_lse,
        max_splits=MAX_N_SPLITS,
    )
