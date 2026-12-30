# SPDX-License-Identifier: Apache-2.0
"""The TP8 DFlash2 draft above the two monolithic widths.

Every rank runs the ordinary TP attention, with the same KV writes. At 32
and 64 rows we use the loader's tiled MLP weights. At larger widths a rank
owns complete draft blocks between the TP projections: reduce-scatter -> second
convolution, residual and norm -> coefficient projection and first convolution
-> all-gather. Neither tap can cross an ownership boundary.
"""

import ctypes
from pathlib import Path

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import (
    _rowmajor_partial,
    _tiled_partial,
)
from sglang.kernels.ops.speculative.dflash_grouped_conv import conv_prepare
from sglang.srt.runtime_context import get_forward, get_parallel

from sgl_amd_mono.common.peer import PeerBuffer

from .wide_kernels import hip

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
    "srt/layers/linear.py": ("should_skip_mlp_all_reduce", "forward(skip_all_reduce)"),
    "srt/layers/layernorm.py": ("variance_epsilon",),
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


class _DraftTransArgs(ctypes.Structure):
    _fields_ = [
        ("partial", ctypes.c_uint64),
        ("d1", ctypes.c_uint64),
        ("base1", ctypes.c_uint64),
        ("residual", ctypes.c_uint64),
        ("norm_w", ctypes.c_uint64),
        ("red_buf", ctypes.c_uint64),
        ("res_out", ctypes.c_uint64),
        ("x_norm", ctypes.c_uint64),
        ("w_kp", ctypes.c_uint64),
        ("kp_out", ctypes.c_uint64),
        ("peers", ctypes.c_uint64 * 8),
        ("slot_phase", ctypes.c_uint64),
        ("red_phase", ctypes.c_uint64),
        ("ready_phase", ctypes.c_uint64),
        ("rank", ctypes.c_uint32),
        ("eps", ctypes.c_float),
        ("deadline_ticks", ctypes.c_uint64),
    ]


assert ctypes.sizeof(_DraftTransArgs) == 184


class DraftTransition:
    """Single-launch AR + conv_finish_add_rmsnorm + next kernel_projection (M=32, 64)."""

    def __init__(self, rank: int, cpu_group, device, widths):
        self.rank = rank
        self.device = torch.device(device)
        self.deadline_ticks = 60 * 100_000_000
        idx = (
            self.device.index
            if self.device.index is not None
            else torch.cuda.current_device()
        )
        src = Path(__file__).parent / "wide_kernels" / "wide_draft_ops.hip"
        _, fns = hip.load(
            idx,
            src,
            ("muse_draft_ar_kp32", "muse_draft_ar_kp64"),
            flags=("-ffp-contract=off",),
        )
        self.ar_fns = {m: fns[f"muse_draft_ar_kp{m}"] for m in (32, 64) if m in widths}
        self.ar_peer = None
        if self.ar_fns:
            self.ar_peer = PeerBuffer(
                6 * 8 * 128 * 2048 + 128, cpu_group, rank, 8, device
            )
            self.ar_peer.bytes.fill_(255)
            self.ar_peers = (ctypes.c_uint64 * 8)(
                *[int(x) for x in self.ar_peer.addresses.cpu().tolist()]
            )
            self.ar_slot_phase = torch.zeros(128, dtype=torch.int32, device=device)
        all_w = tuple(self.ar_fns)
        self.red_phases = {
            m: torch.zeros(128, dtype=torch.int32, device=device) for m in all_w
        }
        self.ready_phases = {
            m: torch.zeros(256 + 32 * 128, dtype=torch.int32, device=device)
            for m in all_w
        }
        max_h = max(all_w, default=0)
        if max_h:
            self.red_buf = torch.empty(
                (max_h, 8192), dtype=torch.bfloat16, device=device
            )
            self.res_out = torch.empty(
                (2, max_h, 8192), dtype=torch.bfloat16, device=device
            )
            self.x_norm = torch.empty(
                (max_h, 8192), dtype=torch.bfloat16, device=device
            )
            self.kp_out = torch.empty(
                8 * max_h * 2048, dtype=torch.float32, device=device
            )
            torch.cuda.synchronize(device)
            dist.barrier(group=cpu_group)

    def supports(self, rows: int) -> bool:
        return rows in self.ar_fns

    def run(self, rows, partial, d1, base1, residual, norm, w_kp, slot_idx):
        h = rows
        fn = self.ar_fns[rows]
        res_dst = self.res_out[slot_idx & 1, :h]
        x_dst = self.x_norm[:h]
        kp_dst = (
            self.kp_out[: 8 * h * 2048].view(8, h, 2048) if w_kp is not None else None
        )
        args = _DraftTransArgs(
            partial.data_ptr(),
            d1.data_ptr(),
            base1.data_ptr(),
            residual.data_ptr(),
            norm.weight.data_ptr(),
            self.red_buf.data_ptr(),
            res_dst.data_ptr(),
            x_dst.data_ptr(),
            w_kp.data_ptr() if w_kp is not None else 0,
            kp_dst.data_ptr() if kp_dst is not None else 0,
            self.ar_peers,
            self.ar_slot_phase.data_ptr(),
            self.red_phases[rows].data_ptr(),
            self.ready_phases[rows].data_ptr(),
            self.rank,
            float(norm.variance_epsilon),
            self.deadline_ticks,
        )
        hip.launch_struct(
            fn,
            (h + 128, 1, 1),
            (512, 1, 1),
            args,
            torch.cuda.current_stream(self.device).cuda_stream,
        )
        return x_dst, res_dst, kp_dst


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


def _tiled_mlp(mlp, x, group, *, skip_ar: bool = False):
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
        return mlp.down_proj(y, skip_all_reduce=skip_ar)[0]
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
    return out if skip_ar else group.all_reduce(out)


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


def forward(model, x, positions, batch, trans=None):
    """Keep small batches replicated and shard complete blocks at larger widths."""
    rows, hidden = x.shape
    sharded = rows >= 192
    assert rows in (32, 64, 128) or (sharded and rows <= 512 and rows % 64 == 0)
    assert hidden == 8192
    assert x.dtype == torch.bfloat16
    use_trans = trans is not None and trans.supports(rows)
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

    def finish(partial, conv, coef, residual, norm, next_w_kp, slot_idx):
        if use_trans:
            return trans.run(
                rows,
                partial,
                coef,
                conv.base_kernel[1],
                residual,
                norm,
                next_w_kp,
                slot_idx,
            )
        owned = partial
        if sharded:
            owned = partial.new_empty((h, hidden))
            group.reduce_scatter_tensor(owned, partial)
        nx, nr = conv.finish_add_norm(owned, coef, residual, norm)
        return nx, nr, None

    residual = x[part]
    x = model.layers[0].input_layernorm(x)[part]
    kp_next = None
    for i, layer in enumerate(model.layers):
        if kp_next is not None:
            local, coeff = conv_prepare(
                kp_next,
                x,
                layer.attention_conv.base_kernel[0],
                block_size=8,
                taps=2,
                num_groups=512,
            )
        else:
            local, coeff = _prepare(layer.attention_conv, x, rows)
        # Both row-parallel projections honor the decoder's reduce-scatter
        # flag. Scope it to the sublayer: the caller owns its outstanding sum.
        with get_forward().scoped(mlp_reduce_scatter=sharded or use_trans):
            partial = layer.self_attn(
                positions=positions, hidden_states=gather(local), forward_batch=batch
            )
        x, residual, kp_next = finish(
            partial,
            layer.attention_conv,
            coeff,
            residual,
            layer.post_attention_layernorm,
            layer.mlp_conv.kernel_projection.weight if use_trans else None,
            2 * i,
        )
        if kp_next is not None:
            local, coeff = conv_prepare(
                kp_next,
                x,
                layer.mlp_conv.base_kernel[0],
                block_size=8,
                taps=2,
                num_groups=512,
            )
        else:
            local, coeff = _prepare(layer.mlp_conv, x, rows)
        if rows in (32, 64):
            partial = _tiled_mlp(layer.mlp, local, group, skip_ar=use_trans)
        else:
            with get_forward().scoped(mlp_reduce_scatter=sharded or use_trans):
                partial = layer.mlp(gather(local))
        has_next = i + 1 < len(model.layers)
        norm = model.layers[i + 1].input_layernorm if has_next else model.norm
        next_w_kp = (
            model.layers[i + 1].attention_conv.kernel_projection.weight
            if (has_next and use_trans)
            else None
        )
        x, residual, kp_next = finish(
            partial, layer.mlp_conv, coeff, residual, norm, next_w_kp, 2 * i + 1
        )
    return gather(x)
