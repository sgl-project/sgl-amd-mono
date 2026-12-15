# SPDX-License-Identifier: Apache-2.0
"""The TP8 DFlash2 draft above the two monolithic widths.

Every rank runs the ordinary TP attention, with the same KV writes. At 32
and 64 rows we use the loader's tiled MLP weights. At larger widths a rank
owns complete draft blocks between the TP projections: reduce-scatter -> second
convolution, residual and norm -> coefficient projection and first convolution
-> all-gather. Neither tap can cross an ownership boundary.
"""

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import (
    _rowmajor_partial,
    _tiled_partial,
)
from sglang.kernels.ops.speculative.dflash_grouped_conv import conv_prepare
from sglang.srt.runtime_context import get_forward, get_parallel

SGLANG_READS = {
    "kernels/ops/gemm/bf16_tiled_small_m_gemm.py": (
        "_rowmajor_partial",
        "_tiled_partial",
    ),
    "srt/layers/quantization/unquant.py": ("small_m_tiled_weight",),
    "kernels/ops/speculative/dflash_grouped_conv.py": ("conv_prepare",),
    "srt/runtime_context.py": (
        "get_parallel",
        '"tp_group"',
        "get_forward",
        "scoped",
        '"mlp_reduce_scatter"',
    ),
    "srt/distributed/parallel_state.py": (
        "reduce_scatter_tensor",
        "all_gather_into_tensor",
        "all_reduce",
    ),
    "srt/layers/linear.py": ("should_skip_mlp_all_reduce",),
    "srt/layers/moe/utils.py": ("should_skip_mlp_all_reduce",),
    "srt/models/dflash.py": (
        "DFlash2DraftModel",
        "DFlashAttention",
        "DFlashMLP",
        "DFlashGroupedConv",
        "prepare",
        "finish_add_norm",
        "self_attn",
        "mlp",
        "kernel_projection",
        "base_kernel",
        "input_layernorm",
        "post_attention_layernorm",
        "gate_up_proj",
        "down_proj",
    ),
}


@triton.jit
def _draft_silu_sum(P, Y, M: tl.constexpr, B: tl.constexpr):
    # The tiled GEMM sums four FP32 slices in K order. Round gate and up
    # at the projection boundary and SiLU once more before the multiply.
    i = tl.program_id(0) * B + tl.arange(0, B)
    col = i // 3584 * 7168 + i % 3584
    gate = tl.load(P + col)
    up = tl.load(P + col + 3584)
    for s in tl.static_range(1, 4):
        gate += tl.load(P + s * M * 7168 + col)
        up += tl.load(P + s * M * 7168 + col + 3584)
    x = gate.to(tl.bfloat16).to(tl.float32)
    u = up.to(tl.bfloat16).to(tl.float32)
    act = (x / (1.0 + tl.exp(-x))).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + i, act * u)


def _tiled_mlp(mlp, x, group):
    m = x.shape[0]
    assert m in (32, 64) and x.shape[1] == 8192 and x.is_contiguous()
    p = torch.empty((4, m, 7168), dtype=torch.float32, device=x.device)
    _tiled_partial[(112, 4)](
        x,
        mlp.gate_up_proj.small_m_tiled_weight,
        p,
        m,
        7168,
        8192,
        m,
        64,
        128,
        4,
        num_warps=8,
        num_stages=2,
        matrix_instr_nonkdim=16,
    )
    y = x.new_empty((m, 3584))
    block = 256 if m == 32 else 512
    _draft_silu_sum[(m * 3584 // block,)](p, y, m, block, num_warps=block // 256)
    if m == 32:
        return mlp.down_proj(y)[0]
    # 64 rows use one unsplit dot. A third pipeline stage hides the
    # latency of the tiled 32 x 256 weight loads.
    out = torch.empty_like(x)
    _tiled_partial[(256, 1)](
        y,
        mlp.down_proj.small_m_tiled_weight,
        out,
        m,
        8192,
        3584,
        m,
        32,
        256,
        1,
        num_warps=4,
        num_stages=3,
        matrix_instr_nonkdim=16,
    )
    return group.all_reduce(out)


def _prepare(conv, x, rows):
    # Preserve the *full-batch* K cuts. A 48-64 row local shard would
    # otherwise choose four partials at the wide GSU8 widths.
    if rows < 384:
        return conv.prepare(x)
    work, parts, tm = rows // 8, 8, 64
    p = torch.empty((parts, work, 2048), device=x.device, dtype=torch.float32)
    _rowmajor_partial[(32, parts)](
        x,
        conv.kernel_projection.weight,
        p,
        work,
        2048,
        8192,
        tm,
        64,
        128,
        parts,
        0,
        num_warps=4,
        num_stages=3,
        matrix_instr_nonkdim=16,
    )
    return conv_prepare(p, x, conv.base_kernel[0], block_size=8, taps=2, num_groups=512)


def forward(model, x, positions, batch):
    """Keep small batches replicated and shard complete blocks at larger widths."""
    rows, hidden = x.shape
    sharded = rows >= 192
    assert rows in (32, 64) or (sharded and rows <= 512 and rows % 64 == 0)
    assert hidden == 8192
    assert x.dtype == torch.bfloat16
    tp = get_parallel()
    group = tp.tp_group
    h = rows // 8
    part = slice(tp.tp_rank * h, (tp.tp_rank + 1) * h) if sharded else slice(None)

    def gather(local):
        if not sharded:
            return local
        out = local.new_empty((rows, hidden))
        group.all_gather_into_tensor(out, local)
        return out

    def finish(partial, conv, coef, residual, norm):
        owned = partial
        if sharded:
            owned = partial.new_empty((h, hidden))
            group.reduce_scatter_tensor(owned, partial)
        return conv.finish_add_norm(owned, coef, residual, norm)

    residual = x[part]
    x = model.layers[0].input_layernorm(x)[part]
    for i, layer in enumerate(model.layers):
        local, coeff = _prepare(layer.attention_conv, x, rows)
        # Both row-parallel projections honor the decoder's reduce-scatter
        # flag. Scope it to the sublayer: the caller owns its outstanding sum.
        with get_forward().scoped(mlp_reduce_scatter=sharded):
            partial = layer.self_attn(
                positions=positions, hidden_states=gather(local), forward_batch=batch
            )
        x, residual = finish(
            partial,
            layer.attention_conv,
            coeff,
            residual,
            layer.post_attention_layernorm,
        )
        local, coeff = _prepare(layer.mlp_conv, x, rows)
        if sharded:
            with get_forward().scoped(mlp_reduce_scatter=True):
                partial = layer.mlp(gather(local))
        else:
            partial = _tiled_mlp(layer.mlp, local, group)
        norm = (
            model.layers[i + 1].input_layernorm
            if i + 1 < len(model.layers)
            else model.norm
        )
        x, residual = finish(partial, layer.mlp_conv, coeff, residual, norm)
    return gather(x)
