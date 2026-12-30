# SPDX-License-Identifier: Apache-2.0
"""TP8 QKV from the original BF16 weights. Keep the reference K splits."""

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.qk_norm_rope_cache import (
    _norm_rope,
    _project_slice,
)
from sglang.kernels.ops.gemm.bf16_splitk_gemm import _dense_partial

from .sliding import SWA, merge_gate, sliding

SGLANG_READS = {
    "kernels/ops/gemm/bf16_tiled_small_m_gemm.py": ("_rowmajor_partial",),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/layers/attention/aiter_backend.py": (
        "forward_metadata",
        "swa_page_table",
        "muse_verify_kernels",
        "verify_seqlen_k",
        "verify_seqlen_k_i32",
    ),
    "srt/rocm_muse_spark/attention_kv_write.py": (
        "FUSED_QKV_CACHE",
        "QK_ROPE_CACHE",
        "QK_ROPE_CACHE_MAX_ROWS",
        "_attention_shape_ok",
        "_kv_write_target",
        "qk_norm_rope_kv_write",
        "k_cache",
        "v_cache",
        "locations",
        "swa_mapping",
        "cos_sin",
        "k_scale",
        "v_scale",
    ),
    "srt/rocm_muse_spark/model.py": (
        "VERIFY_REDUCE_DEFERRAL",
        "_USE_FUSED_QK_NORM",
        "_VERIFY_REDUCE_NORM_GATE",
        "qkv_proj",
        "o_proj",
        "norm_eps",
        "scale_query_by",
        "_fused_o_norm_gate",
    ),
    "srt/layers/radix_attention.py": ("forward(save_kv_cache)",),
    "srt/layers/linear.py": ("forward(skip_all_reduce)",),
    "srt/rocm_muse_spark/fused_norm_gate.py": (
        "merges_verify_partials",
        "_effective_weight",
        "forward_verify_partials",
    ),
    "kernels/ops/attention/qk_norm_rope_cache.py": ("_norm_rope", "_project_slice"),
    "kernels/ops/gemm/bf16_splitk_gemm.py": ("_dense_partial",),
}

# M / N / K tile, waves, stages and MFMA width. Split 8192 into eight
# consecutive ranges, accumulate each in FP32, then round once to BF16.
LAUNCH = {
    32: (32, 32, 128, 4, 2, 16),
    64: (64, 128, 128, 4, 3, 16),
}
BATCHED_ROWS = (128, 256)


def partials(x, weight):
    m = x.shape[0]
    if m in BATCHED_ROWS:
        # Each batch is one K slice of the original BF16 weights. A strided
        # view avoids repacking or casting either operand. Sum the eight
        # FP32 outputs in the same order as the library's PostGSU kernel.
        a = x.view(m, 8, 1024).transpose(0, 1)
        b = weight.view(2304, 8, 1024).permute(1, 2, 0)
        return torch.bmm(a, b, out_dtype=torch.float32)
    bm, bn, bk, waves, stages, mfma = LAUNCH[m]
    p = torch.empty((8, m, 2304), device=x.device, dtype=torch.float32)
    _dense_partial[(2304 // bn, m // bm, 8)](
        x,
        weight,
        p,
        m,
        2304,
        8192,
        bm,
        bn,
        bk,
        8,
        ".cg",
        num_warps=waves,
        num_stages=stages,
        matrix_instr_nonkdim=mfma,
    )
    return p


@triton.jit
def _slice(P, row, part, M: tl.constexpr):
    # The 32-row reference pairs K splits in a tree. At larger widths
    # the BF16 library projection sums the eight partials in order.
    if M == 32:
        return _project_slice(P, row, part * 64, M, 2304, 8, 64)
    else:
        addr = P + row * 2304 + part * 64 + tl.arange(0, 64)
        v = tl.load(addr)
        for j in tl.static_range(1, 8):
            v += tl.load(addr + j * M * 2304)
        return v.to(tl.bfloat16)


@triton.jit
def _head_qkv(
    P,
    POS,
    COS,
    LOC,
    MAP,
    KC,
    VC,
    QO,
    KO,
    VO,
    GO,
    KS,
    VS,
    M: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
    ROPE: tl.constexpr,
    HAS_MAP: tl.constexpr,
    COS_STRIDE: tl.constexpr,
):
    # One wave per head, with K/V first so cache writes overlap the
    # gate and query work. _norm_rope indexes POS by program_id(0).
    row, task = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, 64)
    if task >= 20:
        head = task - 20
        q = _slice(P, row, head, M)
        q = _norm_rope(q, COS, POS, EPS, SCALE, 64, ROPE, True, COS_STRIDE)
        tl.store(QO + row * 1024 + head * 64 + d, q)
    elif task < 4:
        slot = tl.load(LOC + row).to(tl.int64)
        if HAS_MAP:
            slot = tl.load(MAP + slot, slot >= 0, -1).to(tl.int64)
        head = task % 2
        offset = row * 128 + head * 64 + d
        cache = slot * 128 + head * 64 + d
        x = _slice(P, row, task + 16, M)
        if task < 2:
            k = _norm_rope(x, COS, POS, EPS, 1.0, 64, ROPE, False, COS_STRIDE)
            tl.store(KO + offset, k)
            tl.store(KC + cache, k.to(tl.float32) / tl.load(KS), mask=slot >= 0)
        else:
            tl.store(VO + offset, x)
            tl.store(VC + cache, x.to(tl.float32) / tl.load(VS), mask=slot >= 0)
    else:
        gate = _slice(P, row, task + 16, M)
        tl.store(GO + row * 1024 + (task - 4) * 64 + d, gate)


def qkv(
    x,
    weight,
    pos,
    cos,
    kbuf,
    vbuf,
    loc,
    mapping,
    eps,
    q_scale,
    ks,
    vs,
    *,
    projected=None,
):
    m = x.shape[0]
    p = partials(x, weight) if projected is None else projected
    q = x.new_empty((m, 1024))
    gate = torch.empty_like(q)
    k = x.new_empty((m, 128))
    v = torch.empty_like(k)
    args = p, pos, cos, loc, mapping, kbuf, vbuf, q, k, v, gate, ks, vs, m
    params = (
        eps,
        q_scale,
        cos is not None,
        mapping is not None,
        cos.stride(0) if cos is not None else 64,
    )
    _head_qkv[(m, 36)](*args, *params, num_warps=1, enable_fp_fusion=True)
    return q, k, v, gate


def _output(module, x, reduce, dest):
    if dest is None:
        return module.o_proj(x, skip_all_reduce=not reduce)[0]
    m = x.shape[0]
    if m in (64, 128):
        from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import _rowmajor_partial

        _rowmajor_partial[(256, 1)](
            x,
            module.o_proj.weight,
            dest,
            m,
            8192,
            1024,
            m,
            32,
            256 if m == 64 else 128,
            1,
            0,
            num_warps=4,
            num_stages=3,
            matrix_instr_nonkdim=16,
        )
    else:
        from aiter.tuned_gemm import tgemm

        tgemm.mm(x, module.o_proj.weight, otype=x.dtype, out=dest)
    return dest


def attention(
    module,
    positions,
    hidden,
    batch,
    *,
    reduce,
    full,
    dest=None,
    projected=None,
    window=None,
):
    """Use the model's own attention, gated output and row-parallel linear."""
    from sglang.srt.rocm_muse_spark.attention_kv_write import (
        FUSED_QKV_CACHE,
        QK_ROPE_CACHE,
        QK_ROPE_CACHE_MAX_ROWS,
        _attention_shape_ok,
        _kv_write_target,
        qk_norm_rope_kv_write,
    )
    from sglang.srt.rocm_muse_spark.model import (
        _USE_FUSED_QK_NORM,
        _VERIFY_REDUCE_NORM_GATE,
        VERIFY_REDUCE_DEFERRAL,
    )

    rows = hidden.shape[0]
    window_plan = (
        full is not None
        and full.window_table is not None
        and module.attn.sliding_window_size == 2047
    )
    planned = full is not None and (
        (module.attn.sliding_window_size or -1) <= 0 or window_plan
    )
    split = rows in LAUNCH or rows in BATCHED_ROWS
    if (
        (not split and not planned and dest is None)
        or (not split and rows > QK_ROPE_CACHE_MAX_ROWS)
        or not QK_ROPE_CACHE
        or not _USE_FUSED_QK_NORM
        or (rows == 32 and not FUSED_QKV_CACHE)
        or not _attention_shape_ok(module, batch)
    ):
        return module(positions, hidden, batch, reduce=reduce)
    target = _kv_write_target(module, batch)
    if target is None:
        return module(positions, hidden, batch, reduce=reduce)
    sliding_data = None
    norm = module._fused_o_norm_gate
    if (
        module.attn.sliding_window_size == 2047
        and rows in SWA
        and norm.merges_verify_partials()
    ):
        from sglang.srt.model_executor.forward_context import get_attn_backend

        backend = get_attn_backend()
        meta = backend.forward_metadata
        kernel = "swa_splitkv" if rows <= 64 else "swa_gqa"
        if (
            kernel in backend.muse_verify_kernels
            and meta.swa_page_table is not None
            and meta.verify_seqlen_k is not None
        ):
            if (
                rows in (128, 256)
                and window is not None
                and norm._effective_weight is None
                and meta.verify_seqlen_k_i32 is not None
            ):
                result = window.run(
                    partials(hidden, module.qkv_proj.weight)
                    if projected is None
                    else projected,
                    positions,
                    target.cos_sin,
                    target.locations,
                    target.swa_mapping,
                    target.k_cache,
                    target.v_cache,
                    meta.verify_seqlen_k_i32,
                    meta.swa_page_table,
                    target.k_scale,
                    target.v_scale,
                    float(module.norm_eps),
                    float(module.scale_query_by),
                )
                return _output(module, result, reduce, dest)
            sliding_data = meta
    if split:
        q, k, v, gate = qkv(
            hidden,
            module.qkv_proj.weight,
            positions,
            target.cos_sin,
            target.k_cache,
            target.v_cache,
            target.locations,
            target.swa_mapping,
            float(module.norm_eps),
            float(module.scale_query_by),
            target.k_scale,
            target.v_scale,
            projected=projected,
        )
    else:
        # Keep the model's direct projection at the other widths. The full-attention
        # layers can still share their split plan across the verify step.
        q, k, v, gate = module.qkv_proj(hidden)[0].split((1024, 128, 128, 1024), dim=-1)
        q, k = qk_norm_rope_kv_write(module, positions, q, k, v, batch)
    if sliding_data is not None:
        p = sliding(
            q,
            target.k_cache,
            target.v_cache,
            sliding_data.verify_seqlen_k,
            sliding_data.swa_page_table,
            target.k_scale,
        )
        if rows in (32, 64, 256) and norm._effective_weight is None:
            result = merge_gate(p, target.v_scale, gate, float(module.norm_eps))
        else:
            result = norm.forward_verify_partials((*p, target.v_scale), q, gate)
        return _output(module, result, reduce, dest)
    if planned:
        result = full.run(
            q,
            target.k_cache.view(-1, 16, 2, 64),
            target.v_cache.view(-1, 16, 2, 64),
            float(module.scaling),
            target.k_scale,
            target.v_scale,
            gate,
            module._fused_o_norm_gate,
            window=window_plan,
        )
        return _output(module, result, reduce, dest)
    defer = _VERIFY_REDUCE_NORM_GATE and norm.merges_verify_partials()
    VERIFY_REDUCE_DEFERRAL.requested = defer
    try:
        result = module.attn(q, k, v, batch, save_kv_cache=False)
    finally:
        VERIFY_REDUCE_DEFERRAL.requested = False
    state = VERIFY_REDUCE_DEFERRAL.take() if defer else None
    if state is not None:
        result = norm.forward_verify_partials(state, result, gate)
    else:
        result = norm.forward(result, gate)
    return _output(module, result, reduce, dest)
