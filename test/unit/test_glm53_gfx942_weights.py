# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 on gfx942: the block-FP8 copy the build makes of a bf16 weight
(``weights._block_quant``; on gfx942 SGLang keeps GLM's kv_b_proj in bf16, so W_UK and
W_UV take this path) is FNUZ with a maximum of 224. Its bytes are the ones OCP
quantization gives with 448 and half the scale, negative zero aside (FNUZ has none: its
0x80 is NaN), and it dequantizes to the same values. And a layer's router's correction
bias, which a launch reads where SGLang holds it, in f32."""

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.moe.utils import MoeRunnerBackend

from sgl_amd_mono.glm53.gfx942 import weights as W
from sgl_amd_mono.glm53.gfx942.config import FP8_DTYPE, FP8_MAX

NAN_BYTE = 0x80


def _weight(shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    col = torch.randint(-12, 6, (*shape[:-2], 1, shape[-1]), generator=g).float()
    w = torch.randn(shape, generator=g) * torch.exp2(col)
    w[..., ::17] = -1e-30  # rounds to zero: OCP stores -0, which FNUZ cannot
    w[..., 5, :] = 0.0
    return w.bfloat16()


def test_the_convention():
    assert FP8_MAX == 224.0 and FP8_DTYPE == "float8_e4m3fnuz"
    assert W._FP8 is torch.float8_e4m3fnuz


@pytest.mark.parametrize("shape", [(256, 384), (3, 200, 300), (130, 70)])
def test_block_quant_is_fnuz_at_224(shape):
    w = _weight(shape)
    q, s = W._block_quant(w)
    rows, cols = shape[-2:]
    assert q.dtype == torch.float8_e4m3fnuz and q.shape == w.shape
    assert s.dtype == torch.float32
    assert s.shape == (*shape[:-2], -(-rows // 128), -(-cols // 128))
    b = q.view(torch.uint8)
    assert not (b == NAN_BYTE).any()
    assert ((b & 0x7F) <= 0x7E).all(), "a value above 224"
    scale = s.repeat_interleave(128, -2).repeat_interleave(128, -1)
    scale = scale[..., :rows, :cols]
    # every block holds its largest value as +-224
    assert ((b & 0x7F) == 0x7E).view(-1).any()
    # OCP at 448 with half the scale: the same bytes, -0 aside, and the same values
    ocp = (w.float() / (scale / 2)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    ob = ocp.view(torch.uint8)
    assert (ob == NAN_BYTE).any(), "the input has values OCP rounds to -0"
    assert ((b == ob) | ((ob == NAN_BYTE) & (b == 0))).all()
    assert torch.equal(q.float() * scale, ocp.float() * (scale / 2))
    # and half a step from the weight at most: FNUZ's widest step is 16, below 240
    assert ((q.float() * scale - w.float()).abs() <= 8 * scale).all()


def _moe_layer(indexer):
    """A MoE layer as SGLang loads it on gfx942 at TP8 (8 heads a rank): FNUZ block-FP8
    projections in AITER's layout, absorbed FNUZ W_UK / W_UV and FNUZ experts (meta
    tensors: only their shapes are read)."""
    HIDDEN, Q_LORA, KV_LORA, INTER = W.HIDDEN, W.Q_LORA, W.KV_LORA, 256
    fnuz, bf16 = torch.float8_e4m3fnuz, torch.bfloat16

    def norm(n):
        return SimpleNamespace(weight=torch.ones(n, dtype=bf16))

    def linear(rows, cols):
        return SimpleNamespace(
            weight=torch.empty(rows, cols, dtype=fnuz, device="meta"),
            weight_scale_inv=torch.ones(-(-rows // 128), -(-cols // 128)),
            aiter_bpreshuffled=True,
        )

    def meta(*shape, dtype=fnuz):
        return torch.empty(*shape, dtype=dtype, device="meta")

    attn = SimpleNamespace(
        q_a_layernorm=norm(Q_LORA),
        kv_a_layernorm=norm(KV_LORA),
        fused_qkv_a_proj_with_mqa=linear(W.QKV_A, HIDDEN),
        q_b_proj=linear(8 * (W.NOPE_DIM + W.PE_DIM), Q_LORA),
        o_proj=linear(HIDDEN, 8 * W.V_DIM),
        w_kc=torch.empty(8, W.NOPE_DIM, KV_LORA, dtype=fnuz),
        w_vc=torch.empty(8, KV_LORA, W.V_DIM, dtype=fnuz),
        w_scale=torch.tensor(0.02),
        rotary_emb=SimpleNamespace(cos_sin_cache=torch.randn(16, W.PE_DIM)),
        indexer=indexer,
    )
    runner = SimpleNamespace(runner_backend=MoeRunnerBackend.AITER)
    experts = SimpleNamespace(
        w13_weight=meta(W.PHYSICAL_EXPERTS, 2 * INTER, HIDDEN),
        w13_weight_scale_inv=meta(
            W.PHYSICAL_EXPERTS, 2 * INTER // 128, HIDDEN // 128, dtype=torch.float32
        ),
        w2_weight=meta(W.PHYSICAL_EXPERTS, HIDDEN, INTER),
        w2_weight_scale_inv=meta(
            W.PHYSICAL_EXPERTS, HIDDEN // 128, INTER // 128, dtype=torch.float32
        ),
        quant_method=SimpleNamespace(runner=runner),
    )
    gate = SimpleNamespace(
        weight=torch.zeros(W.N_EXPERTS, HIDDEN, dtype=bf16),
        e_score_correction_bias=torch.zeros(W.N_EXPERTS),
    )
    return SimpleNamespace(
        input_layernorm=norm(HIDDEN),
        post_attention_layernorm=norm(HIDDEN),
        self_attn=attn,
        mlp=SimpleNamespace(experts=experts, gate=gate),
    )


def test_a_layer_that_reuses_a_top_k_reads_its_tensors_in_place():
    layer = _moe_layer(None)
    attn, copies = layer.self_attn, {}
    w = W.layer_weights(layer, 3, 8, copies)
    assert w.index is None and w.keep == () and w.shuffled
    assert not w.mxfp4 and not w.dense
    # the projections and the experts in place; W_UK / W_UV and the router copied
    assert w.w_qkv_a is attn.fused_qkv_a_proj_with_mqa.weight
    assert w.w_ug is layer.mlp.experts.w13_weight
    assert sorted({k[0] for k in copies}) == ["W_UK / W_UV packed", "router packed"]
    assert W.unshuffled_projections(layer) == []
    cos, sin = W.rope_tables([layer], {})
    table = attn.rotary_emb.cos_sin_cache.to(torch.bfloat16)
    assert torch.equal(cos, table[:, :32]) and torch.equal(sin, table[:, 32:])


def test_a_launch_reads_the_routers_f32_bias_in_place():
    # a correction bias as a checkpoint's is: at an offset where bf16 steps by a
    # quarter, so no value is one bf16 holds
    g = torch.Generator().manual_seed(0)
    bias = 34.0 + 0.5 * torch.randn(W.N_EXPERTS, generator=g)
    assert (bias.bfloat16().float() != bias).all()
    layer = _moe_layer(None)
    layer.mlp.gate.e_score_correction_bias = bias
    copies = {}
    w = W.layer_weights(layer, 3, 8, copies)
    # SGLang's tensor itself: the launch's keys are sigmoid + every f32 bit of it
    assert w.bias is bias and w.bias.dtype == torch.float32
    assert sorted({k[0] for k in copies}) == ["W_UK / W_UV packed", "router packed"]
    # a bias SGLang holds in another dtype is refused, not converted
    layer.mlp.gate.e_score_correction_bias = bias.bfloat16()
    with pytest.raises(
        ValueError, match="needs e_score_correction_bias as contiguous torch.float32"
    ):
        W.layer_weights(layer, 3, 8, {})
