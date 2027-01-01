# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm-project/vllm at ca328e297b (Apache-2.0):
# vllm/models/glm5next/amd/mono/weights.py
# Adapted from sgl-project/sgl-amd-mono#268 at 53ef802e1f (Apache-2.0):
# sgl_amd_mono/glm53_flash/gfx950/weights.py (the block-FP8 experts: what is
# required of them, the shared expert's weights)
"""One GLM-5.3-Flash layer's tensors as the gfx942 launch reads them, and the
embedding and LM head the first and the tail launches read: views of SGLang's loaded
parameters, except the copies each function names (each records them in
``copies``, so attach logs their sizes).

On gfx942 SGLang holds every FP8 weight as E4M3FNUZ with its block scales doubled
(the bytes of the checkpoint, read at half their E4M3FN value), which is how the
ISA's FP8 instructions read them: the launch reads them in place. With expert
parallel across the TP group a card holds ``N_EXPERTS / TP`` whole routed experts,
the global ids from ``rank * N_EXPERTS / TP``, and apart from them its TP slice of
the shared expert, which SGLang does not fuse into the routed ones there."""

from __future__ import annotations

from typing import Optional

import torch

from .admission import FP8
from .config import (
    GLOBAL_INTER,
    HC_MULT,
    HIDDEN,
    KDA_DIM,
    N_EXPERTS,
    VOCAB,
    FlashShard,
)

N_MIX = HC_MULT * (2 + HC_MULT)

# The SGLang names these functions read
SGLANG_READS = {
    "srt/models/glm5_next.py": (
        "hc_attn_fn",
        "hc_attn_scale",
        "hc_attn_base",
        "hc_ffn_fn",
        "hc_ffn_scale",
        "hc_ffn_base",
        "do_fuse_qkvbfg",
        "fused_qkvbfg_a_proj",
        "fused_fg_b_proj",
        "qkv_conv1d",
        "A_log",
        "dt_bias",
        "o_norm",
        "num_fused_shared_experts",
        "self_attn",
        "mlp",
        "input_layernorm",
        "post_attention_layernorm",
        "o_proj",
        "model",
        "embed_tokens",
        "norm",
        "lm_head",
    ),
    "srt/models/deepseek_v2.py": (
        "shared_experts",
        "gate_up_proj",
        "down_proj",
        "gate",
        "experts",
        "e_score_correction_bias",
        "swiglu_limit",
    ),
    "srt/layers/vocab_parallel_embedding.py": (
        "enable_tp",
        "use_attn_tp_group",
        "tp_size",
        "shard_indices",
        "org_vocab_start_index",
        "org_vocab_end_index",
        "added_vocab_start_index",
        "added_vocab_end_index",
        "num_org_vocab_padding",
        "output_dtype",
        "quant_method",
        "UnquantizedEmbeddingMethod",
    ),
    "srt/layers/quantization/fp8.py": (
        "aiter_bpreshuffled",
        "is_shuffled",
        "weight_scale_inv",
        "_aiter_gate_up_interleaved",
        "w13_weight",
        "w13_weight_scale_inv",
        "w2_weight",
        "w2_weight_scale_inv",
    ),
    # the experts a card holds under expert parallel
    "srt/layers/moe/fused_moe_triton/layer.py": (
        "_map_global_expert_id_to_local_expert_id",
    ),
}


def _need(
    name: str, t: torch.Tensor, shape: tuple, dtypes: tuple[torch.dtype, ...]
) -> torch.Tensor:
    if tuple(t.shape) != shape or t.dtype not in dtypes or not t.is_contiguous():
        raise ValueError(
            f"needs {name} as contiguous {'/'.join(map(str, dtypes))} {shape}, "
            f"got {t.dtype} {tuple(t.shape)}"
        )
    return t


def _first_expert_reason(experts, n: int, rank: int) -> Optional[str]:
    """Why this card's ``n`` routed experts are not the global ids from ``rank * n``,
    by SGLang's own id map, or None. The launch tells a routed slot's card from its
    id and the rank; SGLang's AITER MoE tells it from an expert mask it builds at its
    first forward, which does not exist when the launches are built."""
    to_local = getattr(experts, "_map_global_expert_id_to_local_expert_id", None)
    if to_local is None:
        return (
            "cannot tell which routed experts this card holds: SGLang's MoE layer "
            "has no _map_global_expert_id_to_local_expert_id"
        )
    first = rank * n
    held = ((first, 0), (first + n - 1, n - 1))
    others = [g for g in (first - 1, first + n) if 0 <= g < N_EXPERTS]
    if any(to_local(g) != e for g, e in held) or any(to_local(g) != -1 for g in others):
        return (
            f"needs this card's routed experts to be the global ids {first} to "
            f"{first + n - 1} (rank {rank} of {N_EXPERTS // n} under expert parallel "
            "across the TP group); SGLang's id map holds others"
        )
    return None


def experts_reason(layer, tp: int, rank: int) -> Optional[str]:
    """Why the layer's routed experts are not what the launch reads in place, or None.
    It reads block FP8 as SGLang's AITER MoE keeps it on gfx942 ((16, 16)-shuffled
    E4M3FNUZ, gate rows, then up rows, f32 128 x 128 block scales), this card's
    ``N_EXPERTS / tp`` whole experts under expert parallel across the TP group, the
    shared expert apart from them."""
    mlp, experts = layer.mlp, layer.mlp.experts
    w13, w2 = experts.w13_weight, experts.w2_weight
    if w13.dtype == torch.float8_e4m3fn:
        return (
            "needs the FP8 experts as E4M3FNUZ, as SGLang converts them on gfx942, "
            "got E4M3FN"
        )
    if w13.dtype != FP8:
        return (
            "needs block-FP8 experts (gfx942 has no FP4 MFMA for MXFP4 ones), got "
            f"{w13.dtype}"
        )
    if not (getattr(w13, "is_shuffled", False) and getattr(w2, "is_shuffled", False)):
        return "needs the FP8 experts in AITER's shuffled layout"
    if getattr(experts, "_aiter_gate_up_interleaved", False):
        return "needs the FP8 experts as gate rows, then up rows, not GU-interleaved"
    if experts.w13_weight_scale_inv.dtype != torch.float32:
        return "needs the FP8 experts with f32 128 x 128 block scales"
    if mlp.num_fused_shared_experts:
        return (
            "needs the shared expert apart from the routed ones, as SGLang keeps it "
            "on gfx942, not fused into them"
        )
    n = N_EXPERTS // tp
    want = ((n, 2 * GLOBAL_INTER, HIDDEN), (n, HIDDEN, GLOBAL_INTER))
    got = (tuple(w13.shape), tuple(w2.shape))
    if got != want:
        return (
            f"needs this card's {n} whole routed experts (expert parallel across the "
            f"{tp} cards): w13 {want[0]} and w2 {want[1]}, got {got[0]} and {got[1]}"
        )
    return _first_expert_reason(experts, n, rank)


def _shared_expert(layer, i: int, inter: int, copies: dict):
    """The block-FP8 shared expert, a module of its own sliced by TP: its gate | up
    [2 inter, HIDDEN] and down [HIDDEN, inter] are one expert's tensors as they are,
    in AITER's (16, 16) layout (a shuffled copy if SGLang keeps them row-major)."""
    shared = layer.mlp.shared_experts
    out = []
    for name, linear, rows, k in (
        ("gate_up_proj", shared.gate_up_proj, 2 * inter, HIDDEN),
        ("down_proj", shared.down_proj, HIDDEN, inter),
    ):
        w, sc, shuffled = _proj(f"shared_experts.{name}", linear, rows, k)
        if sc is None:
            raise ValueError(f"needs shared_experts.{name} as block FP8, got bf16")
        if not shuffled:
            from aiter.ops.shuffle import shuffle_weight

            w = shuffle_weight(w, (16, 16))
            copies["shared expert shuffled", i, name] = w
        out += [w, sc]
    return tuple(out)


def layer_weights(layer, i: int, tp: int, rank: int, copies: dict):
    """The MoE side: this card's routed experts as stored, the router (every card
    holds all of it) packed once and its bias in f32, and this card's slice of the
    shared expert as stored."""
    from .packing import pack_bf16
    from .runner import FlashFfnWeights

    why = experts_reason(layer, tp, rank)
    if why is not None:
        raise ValueError(why)
    mlp, experts = layer.mlp, layer.mlp.experts
    n, inter, shared_inter = N_EXPERTS // tp, GLOBAL_INTER, GLOBAL_INTER // tp
    fp8, f32 = (FP8,), (torch.float32,)
    w_ug = _need("w13_weight", experts.w13_weight, (n, 2 * inter, HIDDEN), fp8)
    s_ug = _need(
        "w13_weight_scale_inv",
        experts.w13_weight_scale_inv,
        (n, 2 * inter // 128, HIDDEN // 128),
        f32,
    )
    w_dn = _need("w2_weight", experts.w2_weight, (n, HIDDEN, inter), fp8)
    s_dn = _need(
        "w2_weight_scale_inv",
        experts.w2_weight_scale_inv,
        (n, HIDDEN // 128, inter // 128),
        f32,
    )
    shared = _shared_expert(layer, i, shared_inter, copies)
    gate = _need(
        "gate.weight",
        mlp.gate.weight,
        (N_EXPERTS, HIDDEN),
        (torch.float32, torch.bfloat16),
    )
    router = gate.to(torch.bfloat16)
    if gate.dtype != torch.bfloat16 and not torch.equal(router.float(), gate):
        raise ValueError("needs router weights exactly representable in bf16")
    w_r = pack_bf16(router)
    copies["router packed", i] = w_r
    bias = _need(
        "gate.e_score_correction_bias",
        mlp.gate.e_score_correction_bias,
        (N_EXPERTS,),
        (torch.float32, torch.bfloat16),
    )
    if bias.dtype != torch.float32:
        bias = bias.float()
        copies["f32 router bias", i] = bias
    return FlashFfnWeights(
        w_r=w_r,
        bias=bias,
        w_ug=w_ug,
        s_ug=s_ug,
        w_dn=w_dn,
        s_dn=s_dn,
        w_sh_ug=shared[0],
        s_sh_ug=shared[1],
        w_sh_dn=shared[2],
        s_sh_dn=shared[3],
        hc_fn=_need(
            "hc_ffn_fn", layer.hc_ffn_fn, (N_MIX, HC_MULT * HIDDEN), (torch.float32,)
        ),
        hc_scale=_need("hc_ffn_scale", layer.hc_ffn_scale, (3,), (torch.float32,)),
        hc_base=_need("hc_ffn_base", layer.hc_ffn_base, (N_MIX,), (torch.float32,)),
        g_norm=_need(
            "post_attention_layernorm.weight",
            layer.post_attention_layernorm.weight,
            (HIDDEN,),
            (torch.bfloat16,),
        ),
        experts=n,
        first_expert=rank * n,
        inter=inter,
        shared_inter=shared_inter,
    )


def _proj(name: str, linear, rows: int, cols: int):
    """A projection as SGLang keeps it after loading: (weight, scales, shuffled).
    FP8 E4M3FNUZ with f32 128 x 128 block scales, row-major or AITER-shuffled in
    place, or row-major bf16 (scales None)."""
    w = linear.weight
    if w.dtype == torch.bfloat16:
        return _need(f"{name}.weight", w, (rows, cols), (torch.bfloat16,)), None, False
    sc = getattr(linear, "weight_scale_inv", None)
    if (
        w.dtype != FP8
        or tuple(w.shape) != (rows, cols)
        or not w.is_contiguous()
        or sc is None
        or sc.dtype != torch.float32
        or tuple(sc.shape) != (rows // 128, cols // 128)
        or not sc.is_contiguous()
    ):
        got = None if sc is None else f"{sc.dtype} {tuple(sc.shape)}"
        raise ValueError(
            f"needs {name} as row-major bf16 {(rows, cols)}, or FP8 E4M3FNUZ with f32 "
            f"{(rows // 128, cols // 128)} block scales; got {w.dtype} "
            f"{tuple(w.shape)} {tuple(w.stride())} and scale {got}"
        )
    shuffled = getattr(linear, "aiter_bpreshuffled", False) or getattr(
        w, "is_shuffled", False
    )
    return w, sc, bool(shuffled)


def kda_weights(layer, i: int, tp: int, copies: dict):
    """A KDA layer's attention side: views of SGLang's fused bf16 projections; the
    o_norm weight as f32 (a copy when SGLang keeps it in bf16)."""
    from .runner import FlashKdaWeights

    attn = layer.self_attn
    shard = FlashShard(tp=tp)
    P, H, D = shard.kda_proj, shard.kda_heads, KDA_DIM
    bf16, f32 = (torch.bfloat16,), (torch.float32,)
    if not attn.do_fuse_qkvbfg:
        raise ValueError("needs the fused q | k | v | beta | f_a | g_a projection")
    fg_b = _need("fused_fg_b_proj.weight", attn.fused_fg_b_proj.weight, (2, P, D), bf16)
    conv = _need("qkv_conv1d.weight", attn.qkv_conv1d.weight, (3 * P, 1, 4), f32)
    if attn.qkv_conv1d.bias is not None:
        raise ValueError("needs the short conv without bias")
    w_on = attn.o_norm.weight
    if w_on is None or tuple(w_on.shape) != (D,):
        got = None if w_on is None else tuple(w_on.shape)
        raise ValueError(f"needs o_norm.weight [{D}], got {got}")
    if w_on.dtype != torch.float32:
        w_on = w_on.float().contiguous()
        copies["o_norm f32", i] = w_on
    return FlashKdaWeights(
        hc_fn=_need("hc_attn_fn", layer.hc_attn_fn, (N_MIX, HC_MULT * HIDDEN), f32),
        hc_scale=_need("hc_attn_scale", layer.hc_attn_scale, (3,), f32),
        hc_base=_need("hc_attn_base", layer.hc_attn_base, (N_MIX,), f32),
        g_norm=_need(
            "input_layernorm.weight", layer.input_layernorm.weight, (HIDDEN,), bf16
        ),
        w_in=_need(
            "fused_qkvbfg_a_proj.weight",
            attn.fused_qkvbfg_a_proj.weight,
            (shard.kda_in_rows, HIDDEN),
            bf16,
        ),
        w_fb=fg_b[0],
        w_gb=fg_b[1],
        conv_w=conv.view(3 * P, 4),
        a_log=_need("A_log", attn.A_log, (1, 1, H, 1), f32).view(H),
        dt_bias=_need("dt_bias", attn.dt_bias, (P,), f32),
        w_on=w_on,
        w_o=_need("o_proj.weight", attn.o_proj.weight, (HIDDEN, P), bf16),
    )


def dense_weights(layer, i: int, tp: int, copies: dict):
    """A dense layer's FFN side: its MLP's gate | up and down as SGLang keeps them,
    block FP8 (row-major or AITER-shuffled, the same for both), and the FFN mHC."""
    from .runner import FlashDenseWeights

    mlp = layer.mlp
    inter = FlashShard(tp=tp).dense_inter
    if mlp.swiglu_limit != 10.0:
        raise ValueError(
            f"needs the dense MLP's SwiGLU limit 10, got {mlp.swiglu_limit}"
        )
    w_ug, s_ug, ug_sh = _proj("mlp.gate_up_proj", mlp.gate_up_proj, 2 * inter, HIDDEN)
    w_dn, s_dn, dn_sh = _proj("mlp.down_proj", mlp.down_proj, HIDDEN, inter)
    if s_ug is None or s_dn is None:
        raise ValueError("needs the dense MLP as block FP8, got bf16")
    if ug_sh != dn_sh:
        raise ValueError("needs the dense MLP's gate | up and down in one FP8 layout")
    return FlashDenseWeights(
        w_ug=w_ug,
        s_ug=s_ug,
        w_dn=w_dn,
        s_dn=s_dn,
        hc_fn=_need(
            "hc_ffn_fn", layer.hc_ffn_fn, (N_MIX, HC_MULT * HIDDEN), (torch.float32,)
        ),
        hc_scale=_need("hc_ffn_scale", layer.hc_ffn_scale, (3,), (torch.float32,)),
        hc_base=_need("hc_ffn_base", layer.hc_ffn_base, (N_MIX,), (torch.float32,)),
        g_norm=_need(
            "post_attention_layernorm.weight",
            layer.post_attention_layernorm.weight,
            (HIDDEN,),
            (torch.bfloat16,),
        ),
        shuffled=ug_sh,
    )


def _unquantized(name: str, module) -> None:
    method = type(module.quant_method).__name__
    if method != "UnquantizedEmbeddingMethod":
        raise ValueError(f"needs an unquantized {name}, got {method}")


def _vocab_shard(name: str, module, tp: int) -> None:
    """A plain vocab-parallel shard over the TP group: VOCAB / TP rows a rank, no
    added or padded rows."""
    if not module.enable_tp or module.use_attn_tp_group or module.tp_size != tp:
        raise ValueError(f"needs the {name} sharded over the TP group")
    si = module.shard_indices
    rows = VOCAB // tp
    if (
        si.num_org_vocab_padding
        or si.added_vocab_end_index != si.added_vocab_start_index
        or si.org_vocab_end_index - si.org_vocab_start_index != rows
    ):
        raise ValueError(
            f"needs the {name} as {rows} vocabulary rows a rank, no added or padded rows"
        )


def head_weights(model, tp: int):
    """The tail: the final RMSNorm weight and this rank's rows of the vocab-parallel
    LM head, both views."""
    from .runner import FlashHeadWeights

    head = model.lm_head
    _unquantized("LM head", head)
    _vocab_shard("LM head", head, tp)
    return FlashHeadWeights(
        g_norm=_need(
            "model.norm.weight", model.model.norm.weight, (HIDDEN,), (torch.bfloat16,)
        ),
        w_head=_need(
            "lm_head.weight", head.weight, (VOCAB // tp, HIDDEN), (torch.bfloat16,)
        ),
    )


def embed_weights(model, tp: int):
    """The input embedding as the step's first launch reads it: this rank's rows of
    the vocab-parallel table (a view) and the vocabulary ids they hold."""
    from .runner import FlashEmbedding

    emb = model.model.embed_tokens
    _unquantized("input embedding", emb)
    if emb.output_dtype is not None:
        raise ValueError("needs the input embedding in its weight's dtype")
    _vocab_shard("input embedding", emb, tp)
    si = emb.shard_indices
    return FlashEmbedding(
        weight=_need(
            "embed_tokens.weight", emb.weight, (VOCAB // tp, HIDDEN), (torch.bfloat16,)
        ),
        start=int(si.org_vocab_start_index),
        end=int(si.org_vocab_end_index),
    )
