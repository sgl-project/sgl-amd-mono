# SPDX-License-Identifier: Apache-2.0
"""One Mistral Large 4 MoE decoder layer's monokernel arguments, built from the
modules SGLang loaded: vLLM's ``runtime/weights.py`` ``build_moe_layer``
(vorapolsiloai/vllm at b55d7c2617) on SGLang's Mistral Large 4 model
(sgl-project/sglang#47271; the Quark MXFP4 routed experts and block-FP8 dense, shared
and attention matrices on gfx950 as in #53101).

  kernel arg            SGLang source                                    how
  g_in / g_post         input_layernorm / post_attention_layernorm       cast bf16
  w_qkv_a, s_qkv_a      attn.kv_a_proj_with_mqa (NoPE: 512 rows)         bf16: 128-block e4m3;
                                                                         NoPE: +64 zero rows
                        KV-sharing layers (kv_source_layer_id != id)     zeros, g_kv ones (as vLLM)
  g_kv                  attn.kv_a_layernorm                              cast bf16
  w_q_b, s_q_b          attn.q_proj (block FP8)                          as is (unshuffled)
  w_uk/s_uk, w_uv/s_uv  attn.w_kc / w_vc                                 bf16: 128-block e4m3;
                                                                         per-tensor FP8: re-tiled,
                                                                         every block scale w_scale
  w_o, s_o              attn.o_proj (block FP8)                          as is (unshuffled)
  w_r, bias             mlp.gate.weight; zero bias (softmax top-4)       cast bf16; a correction
                                                                         bias is refused
  g_q (param table)     attn.ssmax_scaling_s/b, indexer.q_input_norm,    fp32 at the geometry's
                        indexer.ssmax_scaling_s/b                        offsets
  w_index_q/s_index_q   attn.indexer.wq_b (block FP8)                    as is (unshuffled)
  w_index_k/s_index_k   attn.indexer.wk (block FP8 or bf16)              as is / 128-block e4m3
  w_index_w             attn.indexer.weights_proj                        cast bf16
  g_index_k/b_index_k   attn.indexer.k_norm (LayerNorm)                  fp32
  w_ug/s_ug/w_dn/s_dn   mlp.experts w13 / w2 weights and scales          in place: AITER's
                                                                         (16, 16) shuffle and
                                                                         e8m0_shuffle are the
                                                                         kernels' layout
  *_sh                  mlp.shared_experts gate_up_proj / down_proj      block FP8 -> MXFP4
                                                                         (numerics change, as vLLM)

"As is (unshuffled)": SGLang may have rewritten a block-FP8 linear in place into
AITER's (16, 16) layout (``aiter_bpreshuffled`` / ``weight.is_shuffled``); the kernels
pack from row-major, so the shuffle is inverted (a lossless permutation,
``unshuffle_fp8``). Every check raises ``Ml4Unsupported`` naming the tensor, so a layer
the kernels cannot read is refused at build, never misread.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

FP8 = torch.float8_e4m3fn
HIDDEN, KV_LORA, PE_DIM, V_DIM = 6144, 512, 64, 128
N_ROUTED, INDEX_HEADS, INDEX_DIM = 128, 32, 128


class Ml4Unsupported(ValueError):
    """A loaded layer the ML4 megakernel cannot read."""


# ----------------------------------------------------------------------------- layer kinds


class LayerKind:  # runtime/weights.py LayerKind
    ROPE = "rope"
    ROPE_SHARED = "rope_shared"
    NOPE = "nope"
    NOPE_KVS = "nope_kvs"


# kind -> (NoPE, KV-share, fused indexer)   (runtime/weights.py KINDS)
KINDS = {
    LayerKind.ROPE: (False, False, True),
    LayerKind.ROPE_SHARED: (False, False, False),
    LayerKind.NOPE: (True, False, True),
    LayerKind.NOPE_KVS: (True, True, True),
}


def _indexer_has_rope(ix) -> bool:
    # mistral_large_4.py _skip_rope_on_nope_indexers swaps in IdentityRotaryEmbedding on NoPE indexers
    return type(ix.rotary_emb).__name__ != "IdentityRotaryEmbedding"


def layer_kind(attn) -> str:
    """The kernel variant of one SGLang MistralLarge4AttentionMLA (mistral_large_4.py @ acc34be6)."""
    lid = attn.layer_id
    shares_kv = attn.kv_source_layer_id != lid
    ix = getattr(attn, "indexer", None)
    if attn.has_rope:
        if shares_kv:
            raise Ml4Unsupported(f"layer {lid}: RoPE layer sharing KV")
        if ix is not None and _indexer_has_rope(ix):
            return LayerKind.ROPE
        if ix is None:
            return LayerKind.ROPE_SHARED
    elif ix is not None and not _indexer_has_rope(ix):
        return LayerKind.NOPE_KVS if shares_kv else LayerKind.NOPE
    raise Ml4Unsupported(
        f"layer {lid}: unsupported layer type (rope={attn.has_rope}, indexer={ix is not None})"
    )


def moe_kinds(layers) -> list[str]:
    """Kernel variant per MoE layer 1..; refuses a mix the kernels do not serve (runtime/weights.py moe_kinds)."""
    kinds = [layer_kind(lyr.self_attn) for lyr in layers[1:]]
    last_indexer = None
    for i, kind in enumerate(kinds):
        if kind == LayerKind.ROPE_SHARED and last_indexer != LayerKind.ROPE:
            raise Ml4Unsupported(f"layer {i + 1}: shared top-k after {last_indexer}")
        if KINDS[kind][2]:
            last_indexer = kind
    return kinds


# ----------------------------------------------------------------------------- tensor helpers


def unshuffle_fp8(w: torch.Tensor) -> torch.Tensor:
    """Invert AITER shuffle_weight(layout=(16, 16)) for 1-byte elements (aiter/ops/shuffle.py @ 581579ab:
    view(-1, N/16, 16, K/32, 2, 16).permute(0, 1, 3, 4, 2, 5)). Returns a new row-major tensor."""
    *lead, n, k = w.shape
    if n % 16 or k % 32:
        raise Ml4Unsupported(
            f"shuffled FP8 weight {tuple(w.shape)} is not whole 16x32 tiles"
        )
    b = w.reshape(-1, n // 16, k // 32, 2, 16, 16)
    return b.permute(0, 1, 4, 2, 3, 5).reshape(*lead, n, k).contiguous()


def _shuffled(linear) -> bool:
    # set only on a linear SGLang rewrote into AITER's (16, 16) layout (fp8.py:955-973; glm53 weights._shuffled)
    return bool(
        getattr(linear, "aiter_bpreshuffled", False)
        or getattr(linear.weight, "is_shuffled", False)
    )


def _q128(w: torch.Tensor, block_cols: int = 128):
    """runtime/weights.py _q128, verbatim: bf16/fp32 [r, c] -> (fp8, fp32 scale per 128 x block_cols)."""
    r, c = w.shape
    w = w.float()
    wp = F.pad(w, (0, (-c) % block_cols, 0, (-r) % 128))
    b = wp.view(wp.shape[0] // 128, 128, wp.shape[1] // block_cols, block_cols)
    s = b.abs().amax((1, 3)).clamp_min(1e-12) / 448.0
    q = (b / s[:, None, :, None]).clamp(-448, 448).view_as(wp)[:r, :c].to(FP8)
    return q.contiguous(), s.contiguous()


def block_fp8(name: str, linear, rows: int | None = None, cols: int | None = None):
    """A block-FP8 linear as row-major fp8 [N, K] + fp32 [ceil(N/128), ceil(K/128)] scales."""
    w = linear.weight
    s = getattr(linear, "weight_scale_inv", None)
    if s is None:
        s = getattr(linear, "weight_scale", None)
    if w.dtype not in (FP8, torch.uint8) or s is None or s.dtype != torch.float32:
        raise Ml4Unsupported(
            f"{name}: expected block-FP8 weight, got {w.dtype} scale {None if s is None else s.dtype}"
        )
    w = w.view(FP8)
    n, k = w.shape[-2:]
    if (rows is not None and n != rows) or (cols is not None and k != cols):
        raise Ml4Unsupported(f"{name}: weight {(n, k)}, expected {(rows, cols)}")
    if tuple(s.shape) != ((n + 127) // 128, (k + 127) // 128):
        raise Ml4Unsupported(
            f"{name}: block scales {tuple(s.shape)} for weight {(n, k)}"
        )
    w = unshuffle_fp8(w) if _shuffled(linear) else w.contiguous()
    return w, s.contiguous()


def fp8_or_bf16(name: str, linear, rows: int, cols: int):
    """(fp8, scale) for a block-FP8 or bf16 linear (bf16 quantized by vLLM's _q128)."""
    w = linear.weight
    if w.dtype in (torch.bfloat16, torch.float32, torch.float16):
        if tuple(w.shape) != (rows, cols):
            raise Ml4Unsupported(
                f"{name}: weight {tuple(w.shape)}, expected {(rows, cols)}"
            )
        return _q128(w)
    return block_fp8(name, linear, rows, cols)


def dequant_block_fp8(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    sf = s.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
    return (w.float() * sf).to(torch.bfloat16)


def shared_expert_mxfp4(mlp) -> dict[str, torch.Tensor]:
    """The block-FP8 shared expert re-quantized to MXFP4 in AITER a4w4 storage (runtime/weights.py
    _shared_expert_mxfp4, with AITER's quantizer). NUMERICS CHANGE vs SGLang's fp8 shared expert."""
    from aiter.ops.shuffle import shuffle_weight
    from aiter.ops.triton.quant import dynamic_mxfp4_quant
    from aiter.utility.fp4_utils import e8m0_shuffle

    def mx(name, linear):
        w, s = block_fp8(name, linear)
        q, sc = dynamic_mxfp4_quant(dequant_block_fp8(w, s))
        return q.view(torch.uint8), sc.view(torch.uint8)

    ug, s_ug = mx(
        "shared_experts.gate_up_proj", mlp.gate_up_proj
    )  # rows [gate; up] as w13
    dn, s_dn = mx("shared_experts.down_proj", mlp.down_proj)
    fp4 = torch.float4_e2m1fn_x2
    w13 = shuffle_weight(ug[None].contiguous().view(fp4), layout=(16, 16))
    w2 = shuffle_weight(dn[None].contiguous().view(fp4), layout=(16, 16))
    return {
        "w_ug_sh": w13.view(torch.uint8).contiguous(),
        "w_dn_sh": w2.view(torch.uint8).contiguous(),
        "s_ug_sh": e8m0_shuffle(s_ug.contiguous()).contiguous(),
        "s_dn_sh": e8m0_shuffle(s_dn.contiguous()).contiguous(),
    }


def routed_experts(experts, inter: int) -> dict[str, torch.Tensor]:
    """Views of SGLang's Quark MXFP4 routed experts (no copy). The kernel's ATOM layout is AITER's non-interleaved
    a4w4 storage: shuffle_weight(16, 16) values + e8m0_shuffle scales (quark_w4a4_mxfp4_moe.py:1040-1078)."""
    out = {}
    for name, key, rows, cols in (
        ("w13_weight", "w_ug", 2 * inter, HIDDEN // 2),
        ("w13_weight_scale", "s_ug", 2 * inter, HIDDEN // 32),
        ("w2_weight", "w_dn", HIDDEN, inter // 2),
        ("w2_weight_scale", "s_dn", HIDDEN, inter // 32),
    ):
        t = getattr(experts, name, None)
        if t is None:
            raise Ml4Unsupported(f"experts.{name} missing (not a Quark MXFP4 MoE?)")
        t = t.data
        if (
            t.dtype != torch.uint8
            or tuple(t.shape) != (N_ROUTED, rows, cols)
            or not t.is_contiguous()
        ):
            raise Ml4Unsupported(
                f"experts.{name}: {t.dtype} {tuple(t.shape)}, expected uint8 {(N_ROUTED, rows, cols)}"
            )
        if key.startswith("w"):
            if not getattr(
                t, "is_shuffled", getattr(getattr(experts, name), "is_shuffled", False)
            ):
                raise Ml4Unsupported(f"experts.{name} not AITER-shuffled")
            if getattr(getattr(experts, name), "gate_up_interleave", False):
                raise Ml4Unsupported(
                    f"experts.{name} in the gate/up-interleaved layout (SiTU path)"
                )
            v = t.view(torch.uint8)
            v.is_shuffled = True
            out[key] = v
        else:
            out[key] = t.view(N_ROUTED * rows, cols)
    return out


def _w_uk_uv(attn, nh: int, nope: int):
    """W_UK [nh*512, nope] / W_UV [nh*128, 512] from SGLang's absorbed weights (glm53 weights._uk_uv)."""
    w_kc, w_vc, w_scale = attn.w_kc, attn.w_vc, attn.w_scale
    if tuple(w_kc.shape) != (nh, nope, KV_LORA) or tuple(w_vc.shape) != (
        nh,
        KV_LORA,
        V_DIM,
    ):
        raise Ml4Unsupported(
            f"w_kc {tuple(w_kc.shape)} / w_vc {tuple(w_vc.shape)}, expected "
            f"{(nh, nope, KV_LORA)} / {(nh, KV_LORA, V_DIM)}"
        )
    uk = w_kc.transpose(1, 2).reshape(nh * KV_LORA, nope)
    uv = w_vc.transpose(1, 2).reshape(nh * V_DIM, KV_LORA)
    if w_kc.dtype == torch.bfloat16:
        (w_uk, s_uk), (w_uv, s_uv) = _q128(uk, 64), _q128(uv)
        return w_uk, s_uk, w_uv, s_uv
    if (
        w_kc.dtype != FP8
        or w_vc.dtype != FP8
        or not isinstance(w_scale, torch.Tensor)
        or w_scale.numel() != 1
    ):
        raise Ml4Unsupported(
            f"w_kc/w_vc {w_kc.dtype}/{w_vc.dtype} with w_scale {w_scale!r}: expected bf16, or "
            "per-tensor FP8 E4M3 with a scalar w_scale"
        )
    sc = float(w_scale.float().item())
    dev = uk.device
    s_uk = torch.full(
        (nh * KV_LORA // 128, nope // 64), sc, dtype=torch.float32, device=dev
    )
    s_uv = torch.full(
        (nh * V_DIM // 128, KV_LORA // 128), sc, dtype=torch.float32, device=dev
    )
    return uk.contiguous(), s_uk, uv.contiguous(), s_uv


def _qkv_a(attn, kind: str, nope_layer: bool, dev):
    if KINDS[kind][
        1
    ]:  # KV-sharing: the kernel reads this launch's latent from the source cache
        w, s = _q128(torch.zeros(KV_LORA + PE_DIM, HIDDEN, device=dev))
        return w, s, torch.ones(KV_LORA, dtype=torch.bfloat16, device=dev)
    rows = KV_LORA if nope_layer else KV_LORA + PE_DIM
    w, s = fp8_or_bf16("kv_a_proj_with_mqa", attn.kv_a_proj_with_mqa, rows, HIDDEN)
    if nope_layer:  # zero rope-key rows -> cached rope key 0 (vLLM pads the same way)
        w = torch.cat([w, torch.zeros(PE_DIM, HIDDEN, dtype=FP8, device=dev)])
        s = torch.cat([s, torch.ones(1, s.shape[1], dtype=torch.float32, device=dev)])
    g_kv = attn.kv_a_layernorm.weight.to(torch.bfloat16).contiguous()
    return w.contiguous(), s.contiguous(), g_kv


@dataclass
class Ml4Layer:
    """One MoE layer's kernel inputs: `args` (launch-order tensors by name), `params` (int64 pointer table)."""

    layer_id: int
    kind: str
    args: dict[str, torch.Tensor]
    params: torch.Tensor
    attn: Any
    copies_bytes: int


def build_layer(layer, variant, rank: int, npes: int) -> Ml4Layer:
    """vLLM build_moe_layer on SGLang modules. `variant` is the kernel package for this layer's kind
    (gfx950.runtime.variants.load_variant(nope, kv_share))."""
    from sgl_amd_mono.mistral_large4.gfx950.mono.common.weights.config import (
        Mxfp4ScaleLayout,
        Mxfp4WeightLayout,
    )
    from sgl_amd_mono.mistral_large4.gfx950.mono.common.weights.layer import (
        LayerWeights,
    )
    from sgl_amd_mono.mistral_large4.gfx950.mono.common.weights.packing import (
        pack_bf16,
        pack_fp8,
    )

    attn = layer.self_attn
    lid = attn.layer_id
    kind = layer_kind(attn)
    nope_layer, _, _ = KINDS[kind]
    gc = variant.geometry_config
    C = gc.ml4_tp_config(npes)
    nh, nope = C.local_heads, C.nope_dim
    dev = layer.input_layernorm.weight.device
    if (
        attn.num_local_heads != nh
        or attn.v_head_dim != V_DIM
        or attn.qk_head_dim != nope + (0 if nope_layer else PE_DIM)
    ):
        raise Ml4Unsupported(
            f"layer {lid}: attention geometry heads={attn.num_local_heads} "
            f"qk_head_dim={attn.qk_head_dim} v={attn.v_head_dim}, kernel heads={nh} nope={nope}"
        )

    t: dict[str, torch.Tensor] = {}
    t["w_q_b"], t["s_q_b"] = block_fp8(
        "q_proj", attn.q_proj, nh * (nope + (0 if nope_layer else PE_DIM)), HIDDEN
    )
    t["w_qkv_a"], t["s_qkv_a"], t["g_kv"] = _qkv_a(attn, kind, nope_layer, dev)
    t["w_uk"], t["s_uk"], t["w_uv"], t["s_uv"] = _w_uk_uv(attn, nh, nope)
    t["w_o"], t["s_o"] = block_fp8("o_proj", attn.o_proj, HIDDEN, nh * V_DIM)
    t["g_in"] = layer.input_layernorm.weight.to(torch.bfloat16).contiguous()
    t["g_post"] = layer.post_attention_layernorm.weight.to(torch.bfloat16).contiguous()
    gate = layer.mlp.gate
    if getattr(gate, "e_score_correction_bias", None) is not None:
        raise Ml4Unsupported(
            f"layer {lid}: router correction bias (the kernel routes softmax top-4 without one)"
        )
    t["w_r"] = gate.weight.to(torch.bfloat16).contiguous()
    t["bias"] = torch.zeros(N_ROUTED, dtype=torch.float32, device=dev)

    prm = torch.zeros(gc.ML4_P_WORDS, dtype=torch.float32, device=dev)
    if attn.ssmax_scaling_s is None:
        raise Ml4Unsupported(f"layer {lid}: attention without SSMax")
    prm[gc.ML4_P_SS_S : gc.ML4_P_SS_S + nh] = attn.ssmax_scaling_s.float()
    prm[gc.ML4_P_SS_B : gc.ML4_P_SS_B + nh] = attn.ssmax_scaling_b.float()
    ix = attn.indexer
    if ix is not None:
        if getattr(ix, "ssmax_scaling_s", None) is None:
            raise Ml4Unsupported(f"layer {lid}: indexer without SSMax")
        prm[gc.ML4_P_IQ_W : gc.ML4_P_IQ_W + HIDDEN] = ix.q_input_norm.weight.float()
        prm[gc.ML4_P_IQ_B : gc.ML4_P_IQ_B + HIDDEN] = ix.q_input_norm.bias.float()
        prm[gc.ML4_P_ISS_S : gc.ML4_P_ISS_S + INDEX_HEADS] = ix.ssmax_scaling_s.float()
        prm[gc.ML4_P_ISS_B : gc.ML4_P_ISS_B + INDEX_HEADS] = ix.ssmax_scaling_b.float()
        t["w_index_q"], t["s_index_q"] = block_fp8(
            "indexer.wq_b", ix.wq_b, INDEX_HEADS * INDEX_DIM, HIDDEN
        )
        fused = getattr(ix, "wk_weights_proj", None)
        if fused is not None:
            # use_dsa_indexer_fusion (dsa_indexer.py:410-417): one bf16 [128 + 32, hidden] linear, vLLM's layout
            kw = fused.weight
            if tuple(kw.shape) != (INDEX_DIM + INDEX_HEADS, HIDDEN) or kw.dtype not in (
                torch.bfloat16,
                torch.float32,
            ):
                raise Ml4Unsupported(
                    f"layer {lid}: indexer.wk_weights_proj {kw.dtype} {tuple(kw.shape)}"
                )
            t["w_index_k"], t["s_index_k"] = _q128(kw[:INDEX_DIM])
            wp = kw[INDEX_DIM:]
        else:
            t["w_index_k"], t["s_index_k"] = fp8_or_bf16(
                "indexer.wk", ix.wk, INDEX_DIM, HIDDEN
            )
            wp = ix.weights_proj.weight
        if tuple(wp.shape) != (INDEX_HEADS, HIDDEN) or wp.dtype not in (
            torch.bfloat16,
            torch.float32,
        ):
            raise Ml4Unsupported(
                f"layer {lid}: indexer.weights_proj {wp.dtype} {tuple(wp.shape)}"
            )
        t["w_index_w"] = wp.to(torch.bfloat16).contiguous()
        t["g_index_k"] = ix.k_norm.weight.float().contiguous()
        t["b_index_k"] = ix.k_norm.bias.float().contiguous()
    t["g_q"] = prm

    t.update(routed_experts(layer.mlp.experts, C.inter))
    if layer.mlp.shared_experts is None:
        raise Ml4Unsupported(f"layer {lid}: MoE layer without a shared expert")
    t.update(shared_expert_mxfp4(layer.mlp.shared_experts))

    W = LayerWeights(
        nh, t, C, rank, npes,
        mxfp4_weight_layout=Mxfp4WeightLayout.ATOM,
        mxfp4_scale_layout=Mxfp4ScaleLayout.ATOM,
        physical_experts=N_ROUTED,
    )  # fmt: skip
    packed = variant.op.prepare_ml4_weights(W, "fp8_block128")
    if ix is not None:
        packed["w_index_k"] = pack_fp8(t["w_index_k"])
        packed["w_index_q"] = pack_fp8(t["w_index_q"])
        packed["w_index_w"] = pack_bf16(t["w_index_w"])
    args = dict(t, **packed)
    params = torch.tensor(
        variant.op.param_table(args, ix is not None, True),
        dtype=torch.int64,
        device=dev,
    )
    in_place = {"w_ug", "s_ug", "w_dn", "s_dn"}
    copies = sum(
        x.numel() * x.element_size() for n, x in args.items() if n not in in_place
    )
    return Ml4Layer(lid, kind, args, params, attn, copies)
