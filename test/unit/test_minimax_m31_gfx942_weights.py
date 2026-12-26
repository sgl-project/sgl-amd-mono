# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1-Flash's weights as the gfx942 launches read them
(``gfx942/weights.py``), on CPU: a model in the layouts SGLang leaves on MI300X for
the Quark MXFP4 export at TP4 is taken in place, and each other layout is refused by
the name of the tensor. The tensors are uninitialized storage of the real shapes,
shared between the layers."""

from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.minimax_m31.gfx942 import weights as W

FNUZ, OCP = torch.float8_e4m3fnuz, torch.float8_e4m3fn


def _param(*shape, dtype=torch.bfloat16):
    return SimpleNamespace(data=torch.empty(*shape, dtype=dtype))


def _fp8(n, k, *, dtype=FNUZ, shuffled=True, scale=None):
    """A linear as SGLang's Fp8LinearMethod leaves a 128 x 128 block-FP8 layer."""
    scale = scale if scale is not None else ((n + 127) // 128, k // 128)
    return SimpleNamespace(
        weight=_param(n, k, dtype=dtype),
        weight_scale_inv=_param(*scale, dtype=torch.float32),
        aiter_bpreshuffled=shuffled,
    )


def _triton(n, k_bytes):
    """triton_kernels' [E, K, N] tensor over row-major u8 [E, N, K]."""
    rows = torch.empty(W.EXPERTS, n, k_bytes, dtype=torch.uint8)
    return SimpleNamespace(storage=SimpleNamespace(data=rows.transpose(1, 2)))


def _scheme():
    return SimpleNamespace(
        w13_triton_weight=_triton(2 * W.INTER, W.HIDDEN // 2),
        w13_precision_config=SimpleNamespace(
            b_mx_scale=_triton(2 * W.INTER, W.HIDDEN // 32)
        ),
        w2_triton_weight=_triton(W.HIDDEN, W.INTER // 2),
        w2_precision_config=SimpleNamespace(
            b_mx_scale=_triton(W.HIDDEN, W.INTER // 32)
        ),
    )


def _attention():
    return SimpleNamespace(
        is_sparse_attention_layer=True,
        disable_index_value=True,
        fused_qkv_index_proj=_fp8(W.QKV_ROWS, W.HIDDEN),
        o_proj=_fp8(W.HIDDEN, W.Q_ROWS),
        q_norm=SimpleNamespace(weight=_param(128)),
        k_norm=SimpleNamespace(weight=_param(128)),
        index_q_norm=SimpleNamespace(weight=_param(128)),
        index_k_norm=SimpleNamespace(weight=_param(128)),
        rotary_emb=SimpleNamespace(cos_sin_cache=torch.empty(4096, 64)),
    )


def _layer(mlp, sparse):
    return SimpleNamespace(
        is_layer_sparse=sparse,
        self_attn=_attention(),
        mlp=mlp,
        input_layernorm=SimpleNamespace(weight=_param(W.HIDDEN)),
        post_attention_layernorm=SimpleNamespace(weight=_param(W.HIDDEN)),
    )


def _moe():
    return SimpleNamespace(
        gate=SimpleNamespace(weight=_param(W.EXPERTS, W.HIDDEN)),
        e_score_correction_bias=_param(W.EXPERTS, dtype=torch.float32),
        shared_experts=SimpleNamespace(
            gate_up_proj=_fp8(2 * W.INTER, W.HIDDEN), down_proj=_fp8(W.HIDDEN, W.INTER)
        ),
        experts=SimpleNamespace(scheme=_scheme()),
    )


def _dense():
    return SimpleNamespace(
        gate_up_proj=_fp8(2 * W.DENSE_INTER, W.HIDDEN),
        down_proj=_fp8(W.HIDDEN, W.DENSE_INTER),
    )


@pytest.fixture
def lm():
    """The model as SGLang holds it on MI300X: three dense layers, then 57 MoE ones
    (each kind's layers are one object here)."""
    dense, moe = _layer(_dense(), False), _layer(_moe(), True)
    return SimpleNamespace(
        is_mrope_enabled=False,
        lm_head=SimpleNamespace(weight=_param(W.VOCAB_ROWS, W.HIDDEN)),
        model=SimpleNamespace(
            layers=[dense] * W.DENSE_LAYERS + [moe] * (W.LAYERS - W.DENSE_LAYERS),
            embed_tokens=SimpleNamespace(weight=_param(W.VOCAB_ROWS, W.HIDDEN)),
            norm=SimpleNamespace(weight=_param(W.HIDDEN)),
        ),
    )


def _moe_layer(lm):
    return lm.model.layers[W.DENSE_LAYERS]


def test_a_ranks_share_at_tp4():
    assert (W.Q_ROWS, W.KV_ROWS, W.QKV_ROWS) == (2048, 128, 2560)
    assert (W.INTER, W.DENSE_INTER, W.VOCAB_ROWS) == (768, 3072, 50016)


def test_the_loaded_model_is_read_in_place(lm):
    view = W.model_view(lm)
    assert len(view.layers) == 60
    assert [layer.is_moe for layer in view.layers] == [False] * 3 + [True] * 57
    dense, moe = view.layers[0], view.layers[3]
    assert moe.index == 3 and moe.module is _moe_layer(lm)
    # no copy: every field is SGLang's tensor
    assert (
        moe.attention.qkv.weight
        is _moe_layer(lm).self_attn.fused_qkv_index_proj.weight.data
    )
    assert (
        moe.attention.o.scale is _moe_layer(lm).self_attn.o_proj.weight_scale_inv.data
    )
    assert tuple(moe.attention.qkv.weight.shape) == (2560, 6144)
    assert tuple(moe.attention.qkv.scale.shape) == (20, 48)
    assert tuple(moe.attention.o.weight.shape) == (6144, 2048)
    assert tuple(moe.attention.o.scale.shape) == (48, 16)
    assert tuple(moe.ffn.shared_gate_up.weight.shape) == (1536, 6144)
    assert tuple(moe.ffn.shared_down.weight.shape) == (6144, 768)
    assert tuple(moe.ffn.router.shape) == (128, 6144)
    assert tuple(dense.ffn.gate_up.weight.shape) == (6144, 6144)
    assert tuple(dense.ffn.down.weight.shape) == (6144, 3072)
    assert tuple(view.embedding.shape) == tuple(view.lm_head.shape) == (50016, 6144)


def test_the_routed_experts_are_row_major_under_their_views(lm):
    experts = W.model_view(lm).layers[3].ffn.experts
    scheme = _moe_layer(lm).mlp.experts.scheme
    assert experts.w13 is scheme.w13_triton_weight.storage.data
    # triton_kernels' [expert, column, row] views
    assert tuple(experts.w13.shape) == (128, 3072, 1536)
    assert tuple(experts.s13.shape) == (128, 192, 1536)
    assert tuple(experts.w2.shape) == (128, 384, 6144)
    assert tuple(experts.s2.shape) == (128, 24, 6144)
    # of memory that is [expert, row, column]: a row's bytes are adjacent
    assert experts.w13.stride() == (1536 * 3072, 1, 3072)
    assert W.address(experts.w13) == experts.w13.untyped_storage().data_ptr()


def test_describe_names_every_tensor_of_a_layer(lm):
    lines = W.describe(W.model_view(lm))
    names = [line.split(":")[0] for line in lines]
    assert "layer 0.attention.qkv.weight" in names
    assert "layer 0.ffn.gate_up.scale" in names
    assert "layer 3.ffn.experts.s2" in names
    assert "layer 59.ffn.router_bias" in names
    assert names[-3:] == ["embedding", "final_norm", "lm_head"]
    line = next(x for x in lines if x.startswith("layer 3.ffn.experts.w13:"))
    assert "uint8 (128, 3072, 1536) strides (4718592, 1, 3072)" in line


def _refused(lm) -> str:
    reasons = W.model_reasons(lm, None, {})
    assert len(reasons) == 1, reasons
    return reasons[0]


def test_a_model_in_the_layouts_is_admitted(lm):
    assert W.model_reasons(lm, None, {}) == []


def test_fp8_as_e4m3fn_is_refused(lm):
    _moe_layer(lm).self_attn.o_proj = _fp8(W.HIDDEN, W.Q_ROWS, dtype=OCP)
    assert _refused(lm) == (
        "needs layer 3 self_attn.o_proj.weight as contiguous torch.float8_e4m3fnuz "
        "(6144, 2048), got torch.float8_e4m3fn (6144, 2048)"
    )


def test_a_row_major_fp8_weight_is_refused(lm):
    _moe_layer(lm).mlp.shared_experts.down_proj = _fp8(
        W.HIDDEN, W.INTER, shuffled=False
    )
    assert _refused(lm) == (
        "needs layer 3 mlp.shared_experts.down_proj in AITER's (16, 16) preshuffled "
        "layout (--fp8-gemm-backend aiter with SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK), "
        "and SGLang left it row-major"
    )


def test_scales_of_another_block_are_refused(lm):
    # MXFP8 as the checkpoint has it: a scale a 32 columns of every row
    lm.model.layers[0].mlp.down_proj = _fp8(
        W.HIDDEN, W.DENSE_INTER, scale=(W.HIDDEN, W.DENSE_INTER // 32)
    )
    assert _refused(lm) == (
        "needs layer 0 mlp.down_proj.weight_scale_inv as contiguous torch.float32 "
        "(48, 24), got torch.float32 (6144, 96)"
    )


def test_separate_projections_are_refused(lm):
    _moe_layer(lm).self_attn.fused_qkv_index_proj = None
    assert _refused(lm) == (
        "layer 3 self_attn: needs q, k, v and the index q, k as SGLang's one fused "
        "projection (fused_qkv_index_proj), and it kept them apart"
    )


def test_an_index_value_is_refused(lm):
    lm.model.layers[0].self_attn.disable_index_value = False
    assert _refused(lm) == (
        "layer 0 self_attn: needs sparse attention without an index value, as every "
        "layer of the checkpoint has it"
    )


def test_experts_in_another_layout_are_refused(lm):
    # gfx950's: the layer's own w13_weight, no W4A16 scheme tensors
    _moe_layer(lm).mlp.experts = SimpleNamespace(
        scheme=SimpleNamespace(), w13_weight=torch.empty(1, dtype=torch.uint8)
    )
    assert _refused(lm) == (
        "needs layer 3 mlp.experts as the Quark MXFP4 W4A16 fallback keeps them for "
        "triton_kernels (SGLang's QuarkW4A4MXFp4MoE on gfx942), and the layer has no "
        "such scheme"
    )


def test_experts_that_are_not_row_major_are_refused(lm):
    scheme = _moe_layer(lm).mlp.experts.scheme
    # the [expert, column, row] shape over memory in that order
    scheme.w2_triton_weight = SimpleNamespace(
        storage=SimpleNamespace(
            data=torch.empty(W.EXPERTS, W.INTER // 2, W.HIDDEN, dtype=torch.uint8)
        )
    )
    assert _refused(lm) == (
        "needs layer 3 mlp.experts.w2 as triton_kernels' view (128, 384, 6144) of "
        "row-major u8 (128, 6144, 384), got torch.uint8 (128, 384, 6144) strides "
        "(2359296, 6144, 1) offset 0"
    )


def test_a_fused_shared_expert_is_refused(lm):
    _moe_layer(lm).mlp.shared_experts = None
    assert _refused(lm) == (
        "layer 3 mlp: needs the shared expert apart from the routed ones (SGLang "
        "does not fuse it on gfx942), and the layer has none"
    )


def test_another_layer_order_is_refused(lm):
    lm.model.layers = lm.model.layers[1:] + lm.model.layers[:1]
    assert _refused(lm) == (
        "needs 60 layers with the dense MLP in layers 0 to 2, got 60 with it in "
        "[0, 1, 59]"
    )


def test_mrope_is_refused(lm):
    lm.is_mrope_enabled = True
    assert _refused(lm) == "needs one position a row; the model runs with M-RoPE"
