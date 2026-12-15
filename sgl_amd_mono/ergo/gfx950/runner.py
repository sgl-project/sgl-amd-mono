# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted for SGLang from vllm-project/vllm at 2573ec592e (Apache-2.0):
# vllm/models/ergo/amd/mono/runtime.py
"""Build the persistent layer launches and bind SGLang's live Ergo tensors."""

import torch
import torch.distributed as dist
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.runtime_context import get_parallel

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.common.precompile import compile_only

from . import layer as K
from . import layout as L

SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel",),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/layers/attention/triton_backend.py": ("get_fused_kv_write_buffers",),
    "srt/layers/radix_attention.py": ("RadixAttention.forward(save_kv_cache)",),
    "srt/models/ergo.py": (
        "ErgoModel",
        "ErgoBlock",
        "core",
        "post_attention_norm",
        "post_ffn_norm",
        "attention_norm",
        "ffn_norm",
        "post_attention_residual",
        "post_ffn_residual",
        "experts",
        "expert_output_norm",
        "first_local_expert_id",
        "end_local_expert_id",
        '"residual_coefficient"',
        '"branch_coefficient"',
        "shared_expert_output_norm",
        "shared_up_proj",
        "shared_down_proj",
        "router_bias",
        "gate_kernel",
        "attn",
        "rotary_emb",
        "wqkv",
        "q_norm",
        "k_norm",
        "wo",
        "aux_capture_layer_ids",
        "compute_dtype",
        "output",
        "logits_processor",
        "tok_embeddings",
        "norm",
        "layers",
    ),
}


def layer_tensors(block, following):
    ffn = block.feed_forward
    e = ffn.experts
    norm = ffn.expert_output_norm.scale[
        ffn.first_local_expert_id : ffn.end_local_expert_id
    ]
    return dict(
        w_o=block.attention.wo.weight,
        post_attn_w=block.post_attention_norm.weight,
        attn_bc=block.post_attention_residual.branch_coefficient,
        attn_rc=block.post_attention_residual.residual_coefficient,
        ffn_w=block.ffn_norm.weight,
        w_gate=ffn.gate_kernel,
        router_bias=ffn.router_bias,
        w_su=ffn.shared_up_proj.weight,
        w_sd=ffn.shared_down_proj.weight,
        w13=e.w13_weight,
        w13s=e.w13_weight_scale,
        w2=e.w2_weight,
        w2s=e.w2_weight_scale,
        enorm=norm,
        shared_scale=ffn.shared_expert_output_norm.scale,
        post_ffn_w=block.post_ffn_norm.weight,
        ffn_bc=block.post_ffn_residual.branch_coefficient,
        ffn_rc=block.post_ffn_residual.residual_coefficient,
        next_w=following.weight,
    )


class ErgoRunner:
    def __init__(self, model, ctx):
        self.model = model
        m = model.model
        group = get_parallel().attn_tp_group
        self.rank = group.rank_in_group
        self.tp = tp = group.world_size
        device = m.norm.weight.device
        self.peer = PeerBuffer(
            K.peer_buffer_bytes(tp), group.cpu_group, self.rank, tp, device
        )
        K.arm_peer_regions(self.peer)
        torch.cuda.synchronize(device)
        dist.barrier(group=group.cpu_group)
        self.epoch = torch.zeros(
            guard.GUARD_WORDS + K.BLOCKS, dtype=torch.int32, device=device
        )
        ticks = guard.deadline_ticks(ctx.deadline_s)
        self.epoch[guard.GUARD_DEADLINE] = (ticks + (1 << 31)) % (1 << 32) - (1 << 31)
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
        fault = guard.fault_injection(self.rank) or (0, 0)
        self.keys = {}
        self.scratch = {}
        self.outputs = {}
        for s in ctx.widths:
            key = K.LayerBuild(
                tokens=s,
                tp=tp,
                eps=m.norm.eps,
                fault_site=fault[0],
                fault_after=fault[1],
            )
            self.keys[s] = key
            self.scratch[s] = torch.zeros(
                K.scratch_bytes(K.scratch_layout(s, tp)),
                dtype=torch.uint8,
                device=device,
            )
            self.outputs[s] = [self._buffers(s, device) for _ in range(2)]
            compile_only(K.build_layer(key))
        self.weights = {}
        self.rope = {}
        table = next(
            l.attention.rotary_emb.cos_sin_cache
            for l in m.layers
            if l.attention.rotary_emb is not None
        )
        for i in range(1, len(m.layers)):
            nxt = m.layers[i + 1] if i + 1 < len(m.layers) else None
            args = layer_tensors(m.layers[i], nxt.attention_norm if nxt else m.norm)
            if nxt is not None:
                a = nxt.attention
                self.rope[i] = a.rotary_emb is not None
                args.update(
                    w_qkv=a.wqkv.weight,
                    q_norm_w=a.q_norm.weight,
                    k_norm_w=a.k_norm.weight,
                    cos_sin=a.rotary_emb.cos_sin_cache if self.rope[i] else table,
                )
            self.weights[i] = args

    def _buffers(self, s, device):
        def bf(width):
            return torch.empty((s, width), device=device, dtype=torch.bfloat16)

        return dict(
            out=bf(L.HIDDEN),
            res_out=torch.empty((s, L.HIDDEN), device=device, dtype=torch.float32),
            q_out=bf(L.core(self.tp)),
            k_out=bf(L.kvh(self.tp) * L.HEAD_DIM),
            v_out=bf(L.kvh(self.tp) * L.HEAD_DIM),
        )

    @torch.no_grad()
    def forward(self, plan, input_ids, positions, forward_batch, input_embeds=None):
        m = self.model.model
        s = plan.key.rows
        self.epoch[:1].add_(1)
        residual = (
            m.tok_embeddings(input_ids) if input_embeds is None else input_embeds
        ).float()
        hidden = m.layers[0].attention_norm(residual).to(m.compute_dtype)
        aux = []
        qkv = None
        kv = 0
        backend = get_attn_backend().resolve(forward_batch.forward_mode)
        for i, layer in enumerate(m.layers):
            if i == 0:
                residual, hidden = layer(
                    residual,
                    hidden,
                    m.layers[1].attention_norm,
                    positions,
                    forward_batch,
                )
            else:
                a = layer.attention
                core = (
                    a.core(hidden, positions, forward_batch)
                    if qkv is None
                    else a.attn(*qkv, forward_batch, save_kv_cache=not kv)
                )
                buf = self.outputs[s][i % 2]
                args = dict(
                    self.weights[i],
                    **buf,
                    positions=positions,
                    core=core,
                    residual=residual,
                )
                kv = 0
                if i in self.rope:
                    nxt = m.layers[i + 1].attention.attn
                    views = backend.get_fused_kv_write_buffers(nxt, forward_batch)
                    if views is not None:
                        kc, vc, loc = views
                        if (
                            kc.dtype in (torch.bfloat16, torch.float8_e4m3fn)
                            and kc.dtype == vc.dtype
                            and kc.is_contiguous()
                            and vc.is_contiguous()
                            and loc.dtype == torch.int64
                            and loc.is_contiguous()
                            and loc.numel() == s
                        ):
                            kv = 1 if kc.dtype == torch.bfloat16 else 2
                            args.update(k_cache=kc, v_cache=vc, slot_mapping=loc)
                K.run_layer(
                    self.keys[s],
                    args,
                    scratch=self.scratch[s],
                    peers=self.peer.addresses,
                    rank=self.rank,
                    epoch=self.epoch,
                    layer=i,
                    front=i in self.rope,
                    rope=self.rope.get(i, False),
                    kv=kv,
                )
                residual, hidden = buf["res_out"], buf["out"]
                qkv = (buf["q_out"], buf["k_out"], buf["v_out"])
            if i in m.aux_capture_layer_ids:
                aux.append(residual.to(m.compute_dtype))
        return self.model.logits_processor(
            input_ids,
            hidden,
            self.model.output,
            forward_batch,
            aux_hidden_states=aux or None,
        )
