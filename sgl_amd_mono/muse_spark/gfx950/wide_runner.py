# SPDX-License-Identifier: Apache-2.0
"""Muse Spark DFlash2 target verification above 16 rows, TP8/EP8 on gfx950.

Preserve the BF16 attention projections and the rounding of the residual
update: these feed the top-8 router. The 60 interior MXFP4 layers can split
replicated projections by token without moving any experts between ranks.
"""

import torch

from sgl_amd_mono.muse_spark import TP
from sgl_amd_mono.muse_spark.gfx950.config import (
    HIDDEN,
    INTER,
    LOCAL_EXPERTS,
    MOE_HIDDEN,
    MXFP4_GROUP,
    RMS_EPS,
    ROUTE_SCALE,
    ROUTER_MULT,
)
from sgl_amd_mono.muse_spark.gfx950.wide_kernels.bf16_compact_moe import (
    compact_bf16_experts,
)
from sgl_amd_mono.muse_spark.gfx950.wide_kernels.experts import (
    InlineQueue,
    wide_experts,
)
from sgl_amd_mono.muse_spark.gfx950.wide_kernels.finalize_tp8_cols import (
    Tp8ColsFinalizeAR,
)
from sgl_amd_mono.muse_spark.gfx950.wide_kernels.fp8w_small_m_gemm import (
    fp8_gemm,
    fp8_gemm_partials,
)
from sgl_amd_mono.muse_spark.gfx950.wide_kernels.router_pooler_topk import (
    _joint_finish,
    joint_router_pooler_topk_fp8,
)
from sgl_amd_mono.muse_spark.gfx950.wide_kernels.verify_shard import (
    ShardTransfers,
    VerifyShard,
)
from sgl_amd_mono.muse_spark.gfx950.wide_ops import MAX_M, WideOps

from .wide_kernels.attention_front import Front
from .wide_kernels.bf16_verify import attention
from .wide_kernels.full_verify import shared_full_plan
from .wide_kernels.sliding import Window128

SGLANG_READS = {
    "srt/rocm_muse_spark/model.py": (
        "self_attn",
        "forward(reduce)",
        "_fused_attn_boundary",
        "small_m_fp8_weight",
        "a4w4_weights",
        "local_expert_start",
        "post_expert_proj",
    ),
    "srt/rocm_muse_spark/fused_norm_residual.py": (
        "forward_fp8",
        "forward_fp8(branch_dtype)",
    ),
    "srt/rocm_muse_spark/router_pooler.py": (
        '"router_pooler_fp8_weight"',
        '"router_pooler_fp8_scale"',
        '"router_pooler_packed_weight"',
    ),
}


class _Layer:
    """Only views over tensors that passed wide_layer_reasons on every rank."""

    def __init__(self, view, module):
        self.view = view
        self.attention = module.self_attn
        self.boundary = module._fused_attn_boundary
        moe = module.mlp
        self.start = int(moe.local_expert_start)
        self.packed = moe.router_pooler_packed_weight
        self.pool = (moe.router_pooler_fp8_weight, moe.router_pooler_fp8_scale)
        self.unpool = moe.post_expert_proj.small_m_fp8_weight
        self.experts = None
        if view.kind == "mxfp4":
            w13, w2, s13, s2 = moe.experts.a4w4_weights
            self.experts = (
                w13.view(torch.uint8).view(LOCAL_EXPERTS, 2 * INTER, MOE_HIDDEN // 2),
                w2.view(torch.uint8).view(LOCAL_EXPERTS, MOE_HIDDEN, INTER // 2),
                s13.view(torch.uint8).view(
                    LOCAL_EXPERTS, 2 * INTER, MOE_HIDDEN // MXFP4_GROUP
                ),
                s2.view(torch.uint8).view(
                    LOCAL_EXPERTS, MOE_HIDDEN, INTER // MXFP4_GROUP
                ),
            )


class WideTargetRunner:
    def __init__(self, *, views, modules, rank, npes, cpu_group, device, widths):
        assert npes == TP
        self.layers = [_Layer(v, m) for v, m in zip(views, modules)]
        self.rank = rank
        self.ops = WideOps(device)
        self.window = Window128(device) if 128 in widths else None
        self.queues = {
            m: InlineQueue(m, rank * LOCAL_EXPERTS, device)
            for m in widths
            if 16 < m <= 96 and not VerifyShard.applies(m)
        }
        self.front = (
            Front(self.ops, rank, cpu_group, device, widths)
            if any(m == 32 or VerifyShard.applies(m) for m in widths)
            else None
        )
        self.fin_ar = Tp8ColsFinalizeAR(rank, npes, cpu_group, device)
        self.fin_rs = None
        self.transfers = None
        if any(VerifyShard.applies(m) for m in widths):
            self.fin_rs = Tp8ColsFinalizeAR(rank, npes, cpu_group, device, scatter=True)
            self.transfers = ShardTransfers(rank, cpu_group, device)
        # The fused unpool writes two K halves of up to 64 owned rows.
        self.partial = torch.empty(2 * 64 * HIDDEN, device=device, dtype=torch.float32)

    def set_deadline(self, ticks):
        self.fin_ar.deadline_ticks = ticks
        if self.front is not None:
            self.front.limit = ticks
        if self.fin_rs is not None:
            self.fin_rs.deadline_ticks = ticks
            for group in self.transfers.groups:
                group.limit = ticks

    def _experts(self, rows, layer, shard, x, q, scale, projected):
        view = layer.view
        if shard is not None:
            scores, ids, q_in, s_in, queue = shard.route(
                self.transfers, self.ops, x, q, scale, layer, ROUTER_MULT, projected
            )
        elif projected is not None:
            queue = self.queues[rows]
            q_in, s_in = self.ops.xin_q[:rows], self.ops.xin_s[:rows]
            scores, ids, _ = _joint_finish(
                projected,
                4,
                rows,
                view.bias,
                view.xn_w,
                ROUTER_MULT,
                ROUTE_SCALE,
                RMS_EPS,
                (q_in, s_in),
                (scale, layer.pool[1]),
                queue=queue,
            )
        else:
            queue = self.queues.get(rows) if layer.experts is not None else None
            q_in, s_in = self.ops.xin_q[:rows], self.ops.xin_s[:rows]
            scores, ids, bf16 = joint_router_pooler_topk_fp8(
                q,
                scale,
                x,
                layer.packed,
                layer.pool,
                view.bias,
                view.xn_w,
                ROUTER_MULT,
                ROUTE_SCALE,
                RMS_EPS,
                quant_out=(q_in, s_in) if layer.experts is not None else None,
                queue=queue,
            )
        if layer.experts is not None:
            y = wide_experts(q_in, s_in, ids, layer.experts, layer.start, queue)
        else:
            y = compact_bf16_experts(
                bf16, ids, view.w13, view.w2, local_start=layer.start
            )
        return y, scores, ids

    def _finish_ffn(
        self, rows, layer, shard, y, scores, ids, *, stream, aux, final, project
    ):
        finalize = self.fin_rs if shard is not None else self.fin_ar
        fused = None
        if rows in finalize.unpool:
            owned = shard.size if shard is not None else rows
            parts = self.partial[: 2 * owned * HIDDEN].view(2, owned, HIDDEN)
            fused = layer.unpool[0], parts
        overlap = rows == 32 and project is not None
        next_qkv = None
        if overlap:
            assert not final and shard is None
            hidden = self.ops.hidden[:rows]
            boundary = self.ops.boundary_args(
                parts, finalize.scales, layer.unpool[1], stream, layer.view, hidden, aux
            )
            next_qkv = boundary, project[1], project[2]
        q, scale = finalize.run(
            y,
            layer.view.pen_w,
            scores,
            ids,
            local_start=layer.start,
            unpool=fused,
            project=next_qkv,
        )
        if overlap:
            return hidden
        if fused is not None:
            unpool, xs, ws = parts, scale, layer.unpool[1]
        elif rows <= 128:
            unpool, ws, _ = fp8_gemm_partials(q, layer.unpool)
            xs = scale
        else:
            # Scale the unsplit projection before the BF16 store.
            unpool = (
                shard.unpool(q, scale, layer.unpool)
                if shard is not None
                else fp8_gemm(q, scale, layer.unpool)
            )
            xs = ws = None
        return self.ops.boundary(
            unpool,
            xs,
            ws,
            stream,
            layer.view,
            final=final,
            aux=aux,
            send=self.transfers if shard is not None else None,
            project=project,
        )

    def forward_backbone(
        self,
        *,
        rows,
        positions,
        forward_batch,
        stream,
        attn_input,
        aux=None,
        capture_slots=None,
        check=None,
    ):
        assert 16 < rows <= MAX_M and rows % 8 == 0
        shard = VerifyShard.for_rows(rows, self.rank)
        last = len(self.layers) - 1
        slots = capture_slots or {}
        # Keep each owner's DFlash rows together until every capture is
        # complete. One gather can write directly into the graph's buffer.
        local_aux = (
            torch.empty_like(aux[shard.owned])
            if shard is not None and aux is not None and slots
            else None
        )
        full = shared_full_plan(rows)
        prepare_next = self.front is not None and rows in self.front.epochs
        prepared = None
        if check is not None:
            check_stream = stream
        for i, layer in enumerate(self.layers):
            if check is not None:
                ref = check.reference(i, check_stream, attn_input)

            part = shard if layer.experts is not None else None
            # Keep SGLang's BF16 projections, gate and KV write. Only the owner
            # of a residual row needs the corresponding reduced O result.
            front = self.front is not None and rows == 32 and layer.experts is not None
            dest = None
            if part is not None:
                dest = self.transfers.inputs[i & 1, :rows]
            attn = attention(
                layer.attention,
                positions,
                attn_input,
                forward_batch,
                reduce=(part is None and not front),
                full=full,
                dest=dest,
                projected=prepared,
                window=self.window,
            )
            if part is not None:
                if i == 1:
                    stream = stream[part.owned]
                if attn is not dest:
                    attn = part.reduce_o(attn)
            elif shard is not None and i == last:
                stream = shard.gather(stream)
            projected = None
            if dest is not None and attn is dest:
                x, stream, q, scale, projected = self.front.run(
                    attn, stream, layer, None, self.transfers
                )
            elif front:
                x, stream, q, scale, projected = self.front.run(
                    attn, stream, layer, self.queues[rows]
                )
            else:
                x, stream, _, q, scale = layer.boundary.forward_fp8(
                    stream, attn, branch_dtype=torch.bfloat16
                )
            expert = self._experts(rows, layer, part, x, q, scale, projected)

            captured = None
            if aux is not None and i in slots:
                begin = slots[i] * HIDDEN
                target = local_aux if part is not None else aux
                captured = target[:, begin : begin + HIDDEN]
            # At 64 rows the interior layers also publish their eight
            # normalized rows to all peers during the next BF16 projection.
            project = None
            if prepare_next and i < last:
                project = self.front.prepare(rows, self.layers[i + 1].view.w_qkvg)
                prepared = project[2]
            attn_input = self._finish_ffn(
                rows,
                layer,
                part,
                *expert,
                stream=stream,
                aux=captured,
                final=i == last,
                project=project,
            )
            if local_aux is not None and captured is not None and part is None:
                # A capture on a replicated BF16 endpoint also contributes
                # exactly the rows owned by this rank to the final packet.
                local_aux[:, begin : begin + HIDDEN].copy_(captured[shard.owned])
            if check is not None:
                check_stream = part.gather(stream) if part is not None else stream
                check.compare(i, ref, check_stream, attn_input)
        if local_aux is not None:
            shard.group.all_gather_into_tensor(aux, local_aux)
        return stream, attn_input
