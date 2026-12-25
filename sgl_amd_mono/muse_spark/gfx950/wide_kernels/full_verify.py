# SPDX-License-Identifier: Apache-2.0
"""One full-attention work list per Muse TP8 verify step.

Every full layer reads the same requests, lengths and page table. Launch
SGLang's existing FlyDSL kernel with that shared plan. Only its partials
are layer-specific, and the merge consumes them before the next launch.
"""

import flydsl.expr as fx
import torch
import triton
import triton.language as tl
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from sglang.kernels.ops.attention.muse_verify_balanced import (
    NS,
    _seg_reduce,
    segments_for,
    swa_verify_flydsl,
    use_balanced_full,
    use_flydsl_sliding,
    verify_plan,
)
from sglang.kernels.ops.attention.muse_verify_flydsl import _launcher, gqa_verify_flydsl

SGLANG_READS = {
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/layers/attention/aiter_backend.py": (
        "forward_metadata",
        "verify_seqlen_k",
        "verify_seqlen_k_i32",
        "swa_page_table",
        "kv_indices",
        "muse_verify_kernels",
    ),
    "kernels/ops/attention/muse_verify_balanced.py": (
        "NS",
        "_seg_reduce",
        "_seg_reduce(BLOCK_S)",
        "_seg_reduce(BLOCK_M)",
        "segments_for",
        "swa_verify_flydsl",
        "swa_verify_flydsl(defer_reduce)",
        "use_balanced_full",
        "use_flydsl_sliding",
        "verify_plan",
    ),
    "kernels/ops/attention/muse_verify_flydsl.py": (
        "_launcher",
        "_launcher(balanced)",
        "_launcher(spw)",
        "gqa_verify_flydsl",
    ),
    "srt/rocm_muse_spark/fused_norm_gate.py": (
        "merges_verify_partials",
        "_eps",
        "_use_o_gate",
        "_effective_weight",
    ),
}


@triton.jit
def _merge_full(P, MAX, DEN, FIRST, COUNT, V, G, Y, eps, n, stride_g):
    # One wave per (query, head). The native merge walks the segments
    # twice in groups of 32. If they fit in one group, load them once,
    # retaining all 32 lanes of the reduction even for a short request.
    row = tl.program_id(0)
    req = row // 128
    start = tl.load(FIRST + req)
    count = tl.load(COUNT + req)
    if count <= 32:
        s = tl.arange(0, 32)
        live = s < count
        idx = (start + s) * 128 + row % 128
        col = tl.arange(0, 64)
        gate = tl.load(G + (row // 16) * stride_g + (row % 16) * 64 + col)
        scale = tl.load(V)
        maximum = tl.load(MAX + idx, live, -float("inf"))
        denom = tl.load(DEN + idx, live, 0.0)
        part = tl.load(P + idx[:, None] * 64 + col[None, :], live[:, None], 0.0)
        best = tl.max(tl.where(denom > 0, maximum, -float("inf")), 0)
        best = tl.where(best > -float("inf"), best, 0.0)
        weight = tl.where(denom > 0, tl.exp2(maximum - best), 0.0)
        total = tl.sum(denom * weight, 0)
        # The native loop adds the first chunk to a positive zero.
        # Omitting this add would leave an all-negative-zero chunk negative.
        acc = tl.zeros((64,), tl.float32) + tl.sum(part * weight[:, None], 0)
        inverse = tl.where(total > 0, 1.0 / total, 0.0) * scale
        x = (acc * inverse).to(tl.bfloat16).to(tl.float32)
        rstd = 1.0 / tl.sqrt(tl.sum(x * x, 0) / 64.0 + eps)
        tl.store(Y + row * 64 + col, x * rstd * tl.sigmoid(gate.to(tl.float32)))
    else:
        _seg_reduce(
            P,
            MAX,
            DEN,
            FIRST,
            COUNT,
            V,
            G,
            None,
            Y,
            eps,
            n,
            16,
            1024,
            64,
            stride_g,
            1024,
            16,
            8,
            32,
            1,
            True,
            False,
            True,
        )


def merge_full(state, gate, eps):
    partial, maximum, denom, (first, count), scale = state
    rows = first.numel() * 8
    assert gate.shape == (rows, 1024) and gate.stride(-1) == 1
    out = gate.new_empty((rows, 1024))
    n = rows * 16
    _merge_full[(n,)](
        partial,
        maximum,
        denom,
        first,
        count,
        scale,
        gate,
        out,
        eps,
        n,
        gate.stride(0),
        num_warps=1,
    )
    return out


class FullVerify:
    def __init__(self, lengths, table, window_table=None):
        self.lengths = lengths.int()
        self.table = table.int()
        self.window_table = window_table
        n = lengths.numel()
        self.balanced = use_balanced_full(n, 2)
        if self.balanced:
            # One group of two KV heads, two segments per workgroup.
            self.segs = segments_for(n, 2, 2) * 2
            self.plan, start, count = verify_plan(self.lengths, self.segs)
            self.bounds = start, count
            shape = (self.segs + 1, 8, 16)
            self.partial = torch.empty(
                (*shape, 64), device=table.device, dtype=torch.float32
            )
            self.maximum = torch.empty(shape, device=table.device, dtype=torch.float32)
            self.denom = torch.empty_like(self.maximum)

    def run(self, q, k, v, scale, kd, vd, gate, norm_gate, *, window=False):
        q = q.view(-1, 16, 64)
        if window:
            # Same four-split FlyDSL window as the backend. Its int32
            # lengths can be shared across all 46 sliding layers.
            partials = swa_verify_flydsl(
                q,
                k,
                v,
                None,
                self.lengths,
                self.window_table,
                scale,
                kd,
                vd,
                window=2047,
                defer_reduce=True,
            )
            state = (*partials, vd)
        elif self.balanced:
            addr64 = max(k.nbytes, v.nbytes) >= 2**31
            kernel = _launcher(
                16,
                2,
                2,
                k.stride(0),
                k.stride(1),
                scale,
                1,
                True,
                NS,
                False,
                False,
                False,
                True,
                1,
                addr64,
                True,
                2,
                0,
                k.shape[1],
            )
            _run_compiled(
                kernel,
                q,
                k.view(torch.uint8),
                v.view(torch.uint8),
                self.table,
                self.lengths,
                kd,
                self.partial,
                self.maximum,
                self.denom,
                self.plan,
                self.segs,
                self.segs,
                self.table.stride(0),
                q.stride(0),
                self.segs // 2,
                fx.Stream(torch.cuda.current_stream(q.device).cuda_stream),
            )
            state = self.partial, self.maximum, self.denom, self.bounds, vd
            if (
                norm_gate.merges_verify_partials()
                and norm_gate._use_o_gate
                and norm_gate._effective_weight is None
                and vd is not None
            ):
                return merge_full(state, gate, norm_gate._eps)
        else:
            partials = gqa_verify_flydsl(
                q,
                k,
                v,
                None,
                self.lengths,
                self.table,
                scale,
                kd,
                vd,
                defer_reduce=True,
            )
            state = (*partials, vd)
        # The deferred op reads only the output shape and dtype of this view.
        return norm_gate.forward_verify_partials(state, q.view(-1, 1024), gate)


def shared_full_plan(rows):
    from sglang.srt.model_executor.forward_context import get_attn_backend

    if rows not in (32, 64, 128, 256, 512):
        return None
    backend = get_attn_backend()
    meta = backend.forward_metadata
    if (
        "full_fly" not in backend.muse_verify_kernels
        or "full_fly_bal" not in backend.muse_verify_kernels
        or meta.verify_seqlen_k is None
    ):
        return None
    n = rows // 8
    lengths = meta.verify_seqlen_k_i32
    if lengths is None:
        lengths = meta.verify_seqlen_k
    window_table = None
    if (
        "swa_fly" in backend.muse_verify_kernels
        and use_flydsl_sliding(n, 2)
        and meta.swa_page_table is not None
    ):
        window_table = meta.swa_page_table[:n].int()
    return FullVerify(lengths[:n], meta.kv_indices[:n], window_table)
