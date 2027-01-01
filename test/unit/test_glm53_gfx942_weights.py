# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 on gfx942: the block-FP8 copy the build makes of a bf16 weight
(``weights._block_quant``; on gfx942 SGLang keeps GLM's kv_b_proj in bf16, so W_UK and
W_UV take this path) is FNUZ with a maximum of 224. Its bytes are the ones OCP
quantization gives with 448 and half the scale, negative zero aside (FNUZ has none: its
0x80 is NaN), and it dequantizes to the same values. And a layer's router's correction
bias, which a launch reads where SGLang holds it, in f32; and the rotary tables of
AITER's module, bf16 as it holds them, which the launches read where it holds them.

Then the module's checks and copies one by one, on small stand-in tensors. Each check
refuses a tensor the kernel cannot read in place. Each copy (AITER's (16, 16) layout,
W_UK and W_UV from SGLang's absorbed weights, a dense MLP as expert slices, the
router, an indexer layer's pointer table) is compared with the layout the kernel
reads, written out by hand; an MXFP4 dense MLP's slices are compared through
``check.unshuffle`` and AITER's ``e8m0_shuffle``. A bf16 weight's quantized bytes, and
the block scales of its (16, 16) copy, are ``_block_quant``'s, which the tests above
pin. The tail's tensors are read where SGLang holds them."""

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
    tables = {}
    cos, sin = W.rope_tables([layer], tables)
    table = attn.rotary_emb.cos_sin_cache.to(torch.bfloat16)
    assert torch.equal(cos, table[:, :32]) and torch.equal(sin, table[:, 32:])
    # the bf16 tables of SGLang's f32 one are copies, and listed as such
    assert sorted(tables) == [
        ("rotary cos / sin bf16", "cos"),
        ("rotary cos / sin bf16", "sin"),
    ]
    assert tables["rotary cos / sin bf16", "cos"] is cos
    assert tables["rotary cos / sin bf16", "sin"] is sin


def _aiter_rotary(seed=1):
    """A rotary as AITER's module holds its tables (the MI300X recipe's, with
    ``SGLANG_USE_AITER=1``): bf16 cos and sin [positions, 1, 1, 32], and no
    ``cos_sin_cache``."""
    g = torch.Generator().manual_seed(seed)
    shape = (16, 1, 1, W.PE_DIM // 2)
    return SimpleNamespace(
        cos_cache=torch.randn(shape, generator=g).bfloat16(),
        sin_cache=torch.randn(shape, generator=g).bfloat16(),
    )


def test_aiters_rotary_tables_are_read_where_the_rotary_holds_them():
    rotary = _aiter_rotary()
    layer = _moe_layer(None)
    layer.self_attn.rotary_emb = rotary
    copies = {}
    for cos, sin in (W._cos_sin(rotary), W.rope_tables([layer], copies)):
        # [positions, 32] over the rotary's own tables: they are bf16 and contiguous
        # as they are, so nothing is copied
        assert cos.shape == sin.shape == (16, W.PE_DIM // 2)
        assert cos.dtype == sin.dtype == torch.bfloat16
        assert cos.data_ptr() == rotary.cos_cache.data_ptr()
        assert sin.data_ptr() == rotary.sin_cache.data_ptr()
    # an indexer's rotary of this kind is held to the MLA one as SGLang's is
    same = SimpleNamespace(
        cos_cache=rotary.cos_cache.clone(), sin_cache=rotary.sin_cache.clone()
    )
    layer.self_attn.indexer = SimpleNamespace(rotary_emb=same)
    cos, sin = W.rope_tables([layer], copies)
    assert cos.data_ptr() == rotary.cos_cache.data_ptr()
    assert sin.data_ptr() == rotary.sin_cache.data_ptr()
    # tables read in place are not among the copies the startup log lists
    assert copies == {}
    layer.self_attn.indexer = SimpleNamespace(rotary_emb=_aiter_rotary(seed=2))
    with pytest.raises(ValueError, match="indexer's rotary table to equal the MLA"):
        W.rope_tables([layer], {})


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


# ----------------------------------------------- the checks and the copies, one by one
FNUZ, BF16 = torch.float8_e4m3fnuz, torch.bfloat16


def _u8(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)


def _fnuz(*shape, seed=0):
    """FNUZ bytes [shape] of every value but NaN's."""
    b = _u8(*shape, seed=seed)
    b[b == NAN_BYTE] = 0
    return b.view(FNUZ)


def _tiles(x: torch.Tensor) -> torch.Tensor:
    """Row-major bytes [..., rows, K] in AITER's (16, 16) layout as the kernel reads
    it (``ld_fp8_chunk``): [rows / 16, K / 32, 2, 16 rows, 16 bytes]."""
    *lead, rows, k = x.shape
    src = x.reshape(*lead, rows // 16, 16, k // 32, 32)
    out = torch.empty(*lead, rows // 16, k // 32, 2, 16, 16, dtype=x.dtype)
    for half in range(2):
        for r in range(16):
            out[..., half, r, :] = src[..., r, :, half * 16 : half * 16 + 16]
    return out.view(*lead, rows, k)


def _tiles_bf16(x: torch.Tensor) -> torch.Tensor:
    """Row-major bf16 [E, rows, K] in AITER's (16, 16) layout: [rows / 16, K / 32, 4,
    16 rows, 8 values]."""
    E, rows, k = x.shape
    src = x.reshape(E, rows // 16, 16, k // 32, 32)
    out = torch.empty(E, rows // 16, k // 32, 4, 16, 8, dtype=x.dtype)
    for quarter in range(4):
        for r in range(16):
            out[:, :, :, quarter, r, :] = src[:, :, r, :, quarter * 8 : quarter * 8 + 8]
    return out.view(E, rows, k)


def _packed_fp8(q: torch.Tensor) -> torch.Tensor:
    """Row-major FP8 bytes [rows, K] as the kernel reads a packed weight
    (``ld_fp8_chunk``): a 64-k chunk of a 16-row group is one KB, lane ``ln`` of its
    64 holding 16 bytes, row ``ln % 16``'s K 8 (ln // 16) .. + 8 of the chunk's first
    K32 block and then of its second."""
    rows, k = q.shape
    src = q.reshape(rows // 16, 16, k // 64, 64)
    out = torch.empty(rows // 16, k // 64, 64, 2, 8, dtype=torch.uint8)
    for ln in range(64):
        for half in range(2):
            c = half * 32 + 8 * (ln // 16)
            out[:, :, ln, half, :] = src[:, ln % 16, :, c : c + 8]
    return out.view(-1)


def _packed_bf16(w: torch.Tensor) -> torch.Tensor:
    """A bf16 [rows, K] weight as ``pack_bf16`` lays it out for the bf16 MFMA: per
    16-row group and 64-k chunk, each K32 block's four columns of 8 values, 16 rows
    of each."""
    rows, k = w.shape
    src = w.contiguous().view(torch.int16).view(rows // 16, 16, k // 64, 64)
    out = torch.empty(rows // 16, k // 64, 2, 4, 16, 8, dtype=torch.int16)
    for half in range(2):
        for col in range(4):
            c = half * 32 + col * 8
            out[:, :, half, col] = src[:, :, :, c : c + 8].permute(0, 2, 1, 3)
    return out.view(-1)


def test_a_weight_is_packed_in_whole_16_row_64_k_tiles():
    for rows, k in ((8, 64), (16, 32)):
        with pytest.raises(ValueError, match=r"divisible by \(16, 64\)"):
            W.pack_fp8(_fnuz(rows, k))
        with pytest.raises(ValueError, match=r"divisible by \(16, 64\)"):
            W.pack_bf16(torch.zeros(rows, k, dtype=BF16))
    with pytest.raises(ValueError, match="expects a matrix"):
        W.pack_bf16(torch.zeros(2, 16, 64, dtype=BF16))


def test_a_tensor_is_read_in_one_shape_dtype_and_contiguous():
    t = torch.zeros(4, 8, dtype=BF16)
    assert W._need("t", t, (4, 8), (BF16, torch.float32)) is t
    for bad in (
        torch.zeros(4, 9, dtype=BF16),
        torch.zeros(4, 8, dtype=torch.float16),
        torch.zeros(8, 4, dtype=BF16).t(),
    ):
        with pytest.raises(ValueError, match="needs t as contiguous"):
            W._need("t", bad, (4, 8), (BF16, torch.float32))


def test_a_block_fp8_weight_comes_with_its_block_scales():
    w, s = _fnuz(130, 70), torch.ones(2, 1)
    got = W._fp8("x", w, s, 130, 70)
    assert got[0] is w and got[1] is s
    with pytest.raises(ValueError, match="no weight_scale_inv"):
        W._fp8("x", w, None, 130, 70)
    with pytest.raises(ValueError, match="needs x scale"):
        W._fp8("x", w, torch.ones(1, 1), 130, 70)
    with pytest.raises(ValueError, match="needs x weight"):
        W._fp8("x", w.view(torch.uint8), s, 130, 70)


def test_mxfp4_bytes_are_one_byte_values_of_one_shape():
    t = _u8(4, 8)
    got = W._bytes("x", t.view(torch.int8), (4, 8))
    assert got.dtype == torch.uint8 and got.data_ptr() == t.data_ptr()
    for bad in (_u8(4, 9), t.to(torch.int16), _u8(8, 4).t()):
        with pytest.raises(ValueError, match="needs x as contiguous 1-byte"):
            W._bytes("x", bad, (4, 8))


def test_a_linear_is_shuffled_where_sglang_marked_it_or_its_weight():
    assert not W._shuffled(SimpleNamespace(weight=_fnuz(16, 32)))
    assert W._shuffled(SimpleNamespace(weight=_fnuz(16, 32), aiter_bpreshuffled=True))
    marked = _fnuz(16, 32)
    marked.is_shuffled = True
    assert W._shuffled(SimpleNamespace(weight=marked))


def test_qkv_a_is_the_q_a_the_kv_a_and_the_rope_rows():
    # GLM-5.3's q_lora_rank, kv_lora_rank and qk_rope_head_dim
    assert (W.Q_LORA, W.KV_LORA, W.PE_DIM) == (2048, 512, 64)
    assert W.QKV_A == 2624


def test_a_bf16_weight_is_copied_as_block_fp8_in_aiters_layout():
    pytest.importorskip("aiter.ops.shuffle")
    w = _weight((32, 64))
    q, s = W._block_quant(w)
    shuffled, scale = W._block_fp8(w)
    assert shuffled.dtype == FNUZ and torch.equal(scale, s)
    got = shuffled.contiguous().view(torch.uint8)
    assert torch.equal(got, _tiles(q.view(torch.uint8)))
    assert not torch.equal(got, q.view(torch.uint8))


def test_bf16_experts_come_back_row_major_from_aiters_layout():
    bits = torch.arange(2 * 32 * 64, dtype=torch.int16)
    plain = bits.view(BF16).view(2, 32, 64)
    back = W._unshuffle_bf16(_tiles_bf16(plain))
    assert torch.equal(back.contiguous().view(torch.int16), bits.view(2, 32, 64))


def test_bf16_experts_are_shuffled_where_aiters_moe_runs_them():
    def experts(runner, skip):
        return SimpleNamespace(
            quant_method=SimpleNamespace(_aiter_runner=runner),
            _skip_aiter_moe_shuffle=skip,
        )

    assert W._bf16_experts_shuffled(experts("aiter", False))
    for runner, skip in (("aiter", True), (None, False), (None, True)):
        assert not W._bf16_experts_shuffled(experts(runner, skip))


def test_bf16_experts_are_copied_as_shuffled_block_fp8_from_either_layout():
    pytest.importorskip("aiter.ops.shuffle")
    plain, copies = _weight((3, 32, 64), seed=3), {}
    q, s = W._experts_as_fp8("w13", plain, False, 7, copies)
    want, scale = W._block_quant(plain)
    got = q.contiguous().view(torch.uint8)
    assert torch.equal(got, _tiles(want.view(torch.uint8))) and torch.equal(s, scale)
    assert copies["bf16 experts as block FP8", 7, "w13", "w"] is q
    assert copies["bf16 experts as block FP8", 7, "w13", "s"] is s
    # experts SGLang shuffled for AITER's CK MoE: unshuffled first, so the same copy
    q2, s2 = W._experts_as_fp8("w13", _tiles_bf16(plain), True, 7, {})
    assert torch.equal(q2.contiguous().view(torch.uint8), got) and torch.equal(s2, s)


def test_a_linear_is_read_in_place_in_its_layout_or_copied_shuffled():
    pytest.importorskip("aiter.ops.shuffle")
    for shuffled in (False, True):
        linear = SimpleNamespace(
            weight=_fnuz(32, 64),
            weight_scale_inv=torch.ones(1, 1),
            aiter_bpreshuffled=shuffled,
        )
        copies = {}
        w, s, layout = W._linear("x", linear, 32, 64, 0, copies)
        assert w is linear.weight and s is linear.weight_scale_inv
        assert layout is shuffled and copies == {}
    # a bf16 linear: a shuffled block-FP8 copy, listed
    copies = {}
    linear = SimpleNamespace(weight=_weight((32, 64)))
    w, s, layout = W._linear("x", linear, 32, 64, 5, copies)
    assert layout is True and w.dtype == FNUZ
    assert copies["bf16 projections as block FP8", 5, "x", "w"] is w
    assert copies["bf16 projections as block FP8", 5, "x", "s"] is s
    assert len(copies) == 2


def test_an_mxfp4_linear_is_row_major_bytes_with_its_codes():
    linear = SimpleNamespace(weight=_u8(4, 32), weight_scale=_u8(4, 2))
    assert W._mxfp4_linear(linear)
    assert not W._mxfp4_linear(SimpleNamespace(weight=_u8(4, 32)))
    fp8 = SimpleNamespace(weight=_fnuz(4, 32), weight_scale=_u8(4, 2))
    assert not W._mxfp4_linear(fp8)
    w, s = W._mxfp4("x", linear, 4, 64)
    assert w is linear.weight and s is linear.weight_scale
    for flag in ("use_aiter_asm_fp4_gemm", "dequantized_bf16"):
        other = SimpleNamespace(**vars(linear), **{flag: True})
        with pytest.raises(ValueError, match="row-major Triton MXFP4"):
            W._mxfp4("x", other, 4, 64)


def _dense_layer(inter=512, shuffled=True, indexer=None):
    """A dense layer as SGLang loads it on gfx942 at TP8: ``_moe_layer`` with a SwiGLU
    MLP of ``inter`` intermediates a rank in the MoE's place (bytes: its slices are
    read)."""

    def linear(rows, cols, seed):
        blocks = (-(-rows // 128), -(-cols // 128))
        scales = torch.arange(blocks[0] * blocks[1], dtype=torch.float32)
        return SimpleNamespace(
            weight=_fnuz(rows, cols, seed=seed),
            weight_scale_inv=(1000 * seed + scales).view(blocks),
            aiter_bpreshuffled=shuffled,
        )

    layer = _moe_layer(indexer)
    layer.mlp = SimpleNamespace(
        gate_up_proj=linear(2 * inter, W.HIDDEN, 1),
        down_proj=linear(W.HIDDEN, inter, 2),
    )
    return layer


def test_the_row_major_fp8_projections_are_named():
    layer = _dense_layer()
    assert W.unshuffled_projections(layer) == []
    for linear in (layer.self_attn.o_proj, layer.mlp.gate_up_proj, layer.mlp.down_proj):
        linear.aiter_bpreshuffled = False
    names = ["o_proj", "mlp.gate_up_proj", "mlp.down_proj"]
    assert W.unshuffled_projections(layer) == names
    # a bf16 projection is copied, in whatever layout: not one of them
    layer.self_attn.o_proj = SimpleNamespace(
        weight=torch.empty(W.HIDDEN, 8 * W.V_DIM, dtype=BF16, device="meta")
    )
    assert W.unshuffled_projections(layer) == names[1:]
    # an indexer's two, under its name
    for name in ("wk", "wq_b"):
        layer = _dense_layer(indexer=_indexer(**{name: False}))
        assert W.unshuffled_projections(layer) == [f"indexer.{name}"]


def test_a_dense_mlp_is_at_most_9_slices_of_a_layer_that_runs_its_indexer():
    layer = _dense_layer(indexer=SimpleNamespace())
    assert W.dense_reason(layer, 8) is None
    layer.self_attn.indexer = None
    assert W.dense_reason(layer, 8) == "a dense layer without its indexer"
    layer.self_attn.indexer = SimpleNamespace()

    def mlp(inter):
        meta = dict(dtype=FNUZ, device="meta")
        return SimpleNamespace(
            gate_up_proj=SimpleNamespace(
                weight=torch.empty(2 * inter, W.HIDDEN, **meta),
                weight_scale_inv=torch.ones(2 * inter // 128, 48),
            ),
            down_proj=SimpleNamespace(
                weight=torch.empty(W.HIDDEN, inter, **meta),
                weight_scale_inv=torch.ones(48, inter // 128),
            ),
        )

    # 9 slices of TP8's 256 fill the MoE's slots; 10 are one more, and 1.5 no count
    layer.mlp = mlp(9 * 256)
    assert W.dense_reason(layer, 8) is None
    for inter in (10 * 256, 384):
        layer.mlp = mlp(inter)
        why = f"dense MLP: needs its {inter} intermediates a rank as at most 9 slices"
        assert W.dense_reason(layer, 8) == why + " of 256"


def _mxfp4_experts(inter=256, **kw):
    """Quark MXFP4 experts as SGLang loads them for AITER (meta tensors)."""

    def meta(*shape):
        return torch.empty(*shape, dtype=torch.uint8, device="meta")

    E = W.PHYSICAL_EXPERTS
    w13 = meta(E, 2 * inter, W.HIDDEN // 2)
    w13.is_shuffled = True
    runner = SimpleNamespace(runner_backend=MoeRunnerBackend.AITER)
    experts = dict(
        w13_weight=w13,
        w13_weight_scale=meta(E, 2 * inter, W.HIDDEN // 32),
        w2_weight=meta(E, W.HIDDEN, inter // 2),
        w2_weight_scale=meta(E, W.HIDDEN, inter // 32),
        moe_runner_config=SimpleNamespace(activation="silu"),
        quant_method=SimpleNamespace(runner=runner),
    )
    return SimpleNamespace(**{**experts, **kw})


def test_mxfp4_experts_are_one_byte_values_with_their_codes():
    moe = SimpleNamespace(experts=_mxfp4_experts())
    assert W.is_mxfp4_experts(moe) and W.experts_reason(moe) is None
    assert not W.is_mxfp4_experts(SimpleNamespace())
    assert not W.is_mxfp4_experts(_moe_layer(None).mlp)
    two_bytes = _mxfp4_experts()
    two_bytes.w13_weight = torch.empty(4, 4, dtype=torch.int16, device="meta")
    assert not W.is_mxfp4_experts(SimpleNamespace(experts=two_bytes))
    no_codes = _mxfp4_experts()
    del no_codes.w13_weight_scale
    assert not W.is_mxfp4_experts(SimpleNamespace(experts=no_codes))
    # read in place: a code a 32 values along K
    experts = _mxfp4_experts()
    w_ug, s_ug, w_dn, s_dn = W._mxfp4_experts(experts)
    assert w_ug is experts.w13_weight and s_ug is experts.w13_weight_scale
    assert w_dn is experts.w2_weight and s_dn is experts.w2_weight_scale
    experts.w13_weight_scale = torch.empty(
        W.PHYSICAL_EXPERTS, 512, W.HIDDEN // 16, dtype=torch.uint8, device="meta"
    )
    with pytest.raises(ValueError, match="needs w13_weight_scale"):
        W._mxfp4_experts(experts)


def test_experts_reasons_name_what_the_kernel_cannot_read_in_place():
    assert W.experts_reason(SimpleNamespace()) == "no fused experts (w13_weight)"
    interleaved = _mxfp4_experts()
    interleaved.w13_weight_scale = torch.empty(4, 4, dtype=torch.uint8, device="meta")
    why = W.experts_reason(SimpleNamespace(experts=interleaved))
    assert why == "needs the A4W4 MXFP4 expert layout, not GU-interleaved"
    gelu = _mxfp4_experts(moe_runner_config=SimpleNamespace(activation="gelu"))
    why = W.experts_reason(SimpleNamespace(experts=gelu))
    assert why == "needs SiLU MXFP4 experts (gate | up apart), got 'gelu'"


def test_w_uk_and_w_uv_are_both_bf16_or_both_fp8_in_their_shapes():
    attn = _moe_layer(None).self_attn
    assert W.uk_uv_reason(attn, 8) is None
    attn.w_vc = torch.empty(8, W.KV_LORA, W.V_DIM + 1, dtype=FNUZ)
    why = W.uk_uv_reason(attn, 8)
    assert why and "needs w_kc [8, 192, 512] and w_vc [8, 512, 256], got" in why
    mixed = _moe_layer(None).self_attn
    mixed.w_kc = torch.zeros(8, W.NOPE_DIM, W.KV_LORA, dtype=BF16)
    why = W.uk_uv_reason(mixed, 8)
    assert why and "as bf16 or per-tensor FP8 E4M3" in why
    two = _moe_layer(None).self_attn
    two.w_scale = torch.ones(2)
    with pytest.raises(ValueError, match="scalar w_scale"):
        W._uk_uv(two, 8, 4, {})


def _head_rows(w: torch.Tensor) -> torch.Tensor:
    """[heads, a, b] as [heads * b, a]: head h's row j is w[h, :, j]."""
    return torch.stack([w[h].t() for h in range(w.shape[0])]).reshape(-1, w.shape[1])


def test_w_uk_and_w_uv_are_packed_from_sglangs_absorbed_weights():
    attn, copies = _moe_layer(None).self_attn, {}
    attn.w_kc = _fnuz(8, W.NOPE_DIM, W.KV_LORA, seed=1)
    attn.w_vc = _fnuz(8, W.KV_LORA, W.V_DIM, seed=2)
    w_uk, s_uk, w_uv, s_uv = W._uk_uv(attn, 8, 4, copies)
    # W_UK [8 * 512, 192] and W_UV [8 * 256, 512], a head's rows together
    uk = _head_rows(attn.w_kc.view(torch.uint8))
    uv = _head_rows(attn.w_vc.view(torch.uint8))
    assert uk.shape == (8 * 512, 192) and uv.shape == (8 * 256, 512)
    assert torch.equal(w_uk.view(torch.uint8), _packed_fp8(uk))
    assert torch.equal(w_uv.view(torch.uint8), _packed_fp8(uv))
    # every block's scale is SGLang's one: 128 x 64 blocks of W_UK, 128 x 128 of W_UV
    assert s_uk.shape == (32, 3) and s_uv.shape == (16, 4)
    assert s_uk.dtype == s_uv.dtype == torch.float32
    assert (s_uk == attn.w_scale).all() and (s_uv == attn.w_scale).all()
    assert sorted(k[2] for k in copies) == ["s_uk", "s_uv", "w_uk", "w_uv"]


def test_bf16_w_uk_and_w_uv_are_quantized_in_128_by_64_and_128_by_128_blocks():
    attn, g = _moe_layer(None).self_attn, torch.Generator().manual_seed(5)
    attn.w_kc = torch.randn(8, W.NOPE_DIM, W.KV_LORA, generator=g).bfloat16()
    attn.w_vc = torch.randn(8, W.KV_LORA, W.V_DIM, generator=g).bfloat16()
    w_uk, s_uk, w_uv, s_uv = W._uk_uv(attn, 8, 4, {})
    uk, uv = _head_rows(attn.w_kc), _head_rows(attn.w_vc)
    # a block's scale: its largest magnitude over 224
    amax = uk.float().abs().view(32, 128, 3, 64).amax(dim=(1, 3))
    assert torch.equal(s_uk, amax / FP8_MAX)
    amax = uv.float().abs().view(16, 128, 4, 128).amax(dim=(1, 3))
    assert torch.equal(s_uv, amax / FP8_MAX)
    q_uk, q_uv = W._block_quant(uk, 128, 64)[0], W._block_quant(uv)[0]
    assert torch.equal(w_uk.view(torch.uint8), _packed_fp8(q_uk.view(torch.uint8)))
    assert torch.equal(w_uv.view(torch.uint8), _packed_fp8(q_uv.view(torch.uint8)))


def _indexer(**shuffled):
    """An indexer as SGLang loads it on gfx942: FNUZ wk and wq_b in AITER's layout
    (``wk=False``: row-major), bf16 weights_proj and k LayerNorm."""

    def linear(name, rows, cols, seed):
        return SimpleNamespace(
            weight=_fnuz(rows, cols, seed=seed),
            weight_scale_inv=torch.ones(-(-rows // 128), -(-cols // 128)),
            aiter_bpreshuffled=shuffled.get(name, True),
        )

    g = torch.Generator().manual_seed(9)
    return SimpleNamespace(
        wk=linear("wk", W.INDEX_DIM, W.HIDDEN, 3),
        wq_b=linear("wq_b", W.INDEX_HEADS * W.INDEX_DIM, W.Q_LORA, 4),
        weights_proj=SimpleNamespace(
            weight=torch.randn(W.INDEX_HEADS, W.HIDDEN, generator=g).bfloat16()
        ),
        k_norm=SimpleNamespace(
            weight=torch.randn(W.INDEX_DIM, generator=g).bfloat16(),
            bias=torch.randn(W.INDEX_DIM, generator=g).bfloat16(),
        ),
    )


def test_an_indexer_layers_pointer_table_and_what_it_points_at():
    ind, copies = _indexer(wq_b=False), {}
    table, keep, shuffles = W._indexer(SimpleNamespace(indexer=ind), 6, copies)
    w_k, s_k, w_w, w_q, s_q, g_k, b_k = keep
    assert w_k is ind.wk.weight and s_k is ind.wk.weight_scale_inv
    assert w_q is ind.wq_b.weight and s_q is ind.wq_b.weight_scale_inv
    # each linear's own layout: wk's, then wq_b's
    assert shuffles == (True, False)
    # the k LayerNorm in f32: its weight, then its bias
    assert g_k.dtype == b_k.dtype == torch.float32
    assert torch.equal(g_k, ind.k_norm.weight.float())
    assert torch.equal(b_k, ind.k_norm.bias.float())
    # weights_proj packed for the bf16 MFMA tiles
    assert w_w.dtype == torch.int16
    assert torch.equal(w_w, _packed_bf16(ind.weights_proj.weight))
    # the table: the seven addresses in that order, then 0
    assert table.dtype == torch.int64
    assert table.tolist() == [t.data_ptr() for t in keep] + [0]
    kinds = sorted({k[0] for k in copies})
    assert kinds == ["indexer k LayerNorm f32", "indexer weights_proj packed"]


def test_a_dense_mlp_is_copied_as_expert_slices_in_either_layout():
    inter, n, I = 128, 3, 384
    gu, dn = _u8(2 * I, W.HIDDEN, seed=11), _u8(W.HIDDEN, I, seed=12)
    gu[gu == NAN_BYTE], dn[dn == NAN_BYTE] = 0, 0
    s_gu = torch.arange(6 * 48, dtype=torch.float32).view(6, 48)
    s_dn = 1000 + torch.arange(48 * 3, dtype=torch.float32).view(48, 3)

    def mlp(shuffled):
        tiles = _tiles if shuffled else (lambda b: b)
        return SimpleNamespace(
            gate_up_proj=SimpleNamespace(
                weight=tiles(gu).view(FNUZ),
                weight_scale_inv=s_gu,
                aiter_bpreshuffled=shuffled,
            ),
            down_proj=SimpleNamespace(
                weight=tiles(dn).view(FNUZ),
                weight_scale_inv=s_dn,
                aiter_bpreshuffled=shuffled,
            ),
        )

    for shuffled in (False, True):
        tiles, copies = (_tiles if shuffled else (lambda b: b)), {}
        w_ug, s_ug, w_dn, s_out, slices, layout = W._dense_mlp(
            mlp(shuffled), 2, inter, copies
        )
        assert slices == n and layout is shuffled
        assert w_ug.shape == (n, 2 * inter, W.HIDDEN)
        assert w_dn.shape == (n, W.HIDDEN, inter)
        for e in range(n):
            rows = slice(e * inter, (e + 1) * inter)
            blocks = slice(e * inter // 128, (e + 1) * inter // 128)
            # slice e: its gate rows, then its up rows; down's matching K columns
            ug = torch.cat([gu[rows], gu[I:][rows]])
            assert torch.equal(w_ug[e].view(torch.uint8), tiles(ug))
            assert torch.equal(w_dn[e].view(torch.uint8), tiles(dn[:, rows]))
            both = torch.cat([s_gu[blocks], s_gu[I // 128 :][blocks]])
            assert torch.equal(s_ug[e], both)
            assert torch.equal(s_out[e], s_dn[:, blocks])
        assert sorted(k[2] for k in copies) == ["s_dn", "s_ug", "w_dn", "w_ug"]
    # 12 slices of 32 are more than the MoE's slots
    with pytest.raises(ValueError, match="at most 9 slices of 32"):
        W._dense_mlp(mlp(False), 2, 32, {})
    # and 1.5 slices of 256 are no count
    with pytest.raises(ValueError, match="at most 9 slices of 256"):
        W._dense_mlp(mlp(False), 2, 256, {})
    mixed = mlp(True)
    mixed.down_proj.aiter_bpreshuffled = False
    with pytest.raises(ValueError, match="one FP8 layout"):
        W._dense_mlp(mixed, 2, inter, {})


def test_an_mxfp4_dense_mlp_is_copied_as_expert_slices():
    # row-major E2M1 bytes with an E8M0 a 32, as the experts' slices in AITER's MoE
    # layouts: slice e's gate and up rows, then down's matching K columns, as (16, 16)
    # bytes and e8m0_shuffle'd codes
    fp4_utils = pytest.importorskip("aiter.utility.fp4_utils")
    from sgl_amd_mono.glm53 import check

    inter, n, di = 256, 6, 1536
    gu, s_gu = _u8(2 * di, W.HIDDEN // 2, seed=1), _u8(2 * di, W.HIDDEN // 32, seed=2)
    dn, s_dn = _u8(W.HIDDEN, di // 2, seed=3), _u8(W.HIDDEN, di // 32, seed=4)
    mlp = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=gu, weight_scale=s_gu),
        down_proj=SimpleNamespace(weight=dn, weight_scale=s_dn),
    )
    copies = {}
    w_ug, c_ug, w_dn, c_dn, slices = W._dense_mxfp4(mlp, 0, inter, copies)
    assert slices == n and len(copies) == 4
    assert w_ug.shape == (n, 2 * inter, W.HIDDEN // 2)
    assert w_dn.shape == (n, W.HIDDEN, inter // 2)
    for e in range(n):
        rows = slice(e * inter, (e + 1) * inter)
        both = torch.cat([gu[rows], gu[di:][rows]])
        assert torch.equal(check.unshuffle(w_ug[e]), both)
        cols = slice(e * inter // 2, (e + 1) * inter // 2)
        assert torch.equal(check.unshuffle(w_dn[e]), dn[:, cols])
        codes = torch.cat([s_gu[rows], s_gu[di:][rows]])
        assert torch.equal(c_ug[e], fp4_utils.e8m0_shuffle(codes))
        codes = s_dn[:, e * inter // 32 : (e + 1) * inter // 32].contiguous()
        assert torch.equal(c_dn[e], fp4_utils.e8m0_shuffle(codes))
    # 12 slices of 128 are more than the MoE's slots
    with pytest.raises(ValueError, match="at most 9 slices of 128"):
        W.dense_mxfp4_slices(gu, s_gu, dn, s_dn, 128)


def test_a_layer_with_mxfp4_experts_is_marked_so():
    layer = _moe_layer(None)
    layer.mlp.experts = _mxfp4_experts()
    w = W.layer_weights(layer, 3, 8, {})
    assert w.mxfp4 and w.w_ug is layer.mlp.experts.w13_weight


def test_layer_weights_refuses_experts_the_kernel_cannot_read():
    layer = _moe_layer(None)
    layer.mlp.experts.quant_method.runner.runner_backend = MoeRunnerBackend.TRITON
    with pytest.raises(ValueError, match="AITER MoE runner"):
        W.layer_weights(layer, 3, 8, {})


def test_the_router_is_packed_bf16_and_an_f32_one_holds_bf16_values():
    layer, g = _moe_layer(None), torch.Generator().manual_seed(2)
    router = torch.randn(W.N_EXPERTS, W.HIDDEN, generator=g).bfloat16()
    layer.mlp.gate.weight = router
    copies = {}
    w = W.layer_weights(layer, 3, 8, copies)
    assert w.w_r.dtype == torch.int16 and torch.equal(w.w_r, _packed_bf16(router))
    assert copies["router packed", 3] is w.w_r
    # SGLang's f32 router (router_fp32) of bf16 values: the same packed copy
    layer.mlp.gate.weight = router.float()
    assert torch.equal(W.layer_weights(layer, 3, 8, {}).w_r, w.w_r)
    layer.mlp.gate.weight = router.float() + 1e-4
    with pytest.raises(ValueError, match="exactly representable in bf16"):
        W.layer_weights(layer, 3, 8, {})


def test_a_layers_fp8_weights_are_in_one_layout():
    layer = _moe_layer(_indexer())
    w = W.layer_weights(layer, 3, 8, {})
    assert w.shuffled and w.index is not None and len(w.keep) == 7
    for name in ("wk", "wq_b"):
        other = _moe_layer(_indexer(**{name: False}))
        with pytest.raises(ValueError, match="every block-FP8 projection in one"):
            W.layer_weights(other, 3, 8, {})


def test_a_dense_layers_mlp_is_its_expert_slices_in_the_layers_layout():
    layer = _dense_layer()
    w = W.layer_weights(layer, 0, 8, {})
    # 512 intermediates a rank: two slices of TP8's 256
    assert w.dense == 2 and w.shuffled and not w.mxfp4
    assert w.w_ug.shape == (2, 512, W.HIDDEN) and w.w_dn.shape == (2, W.HIDDEN, 256)
    # no router: the kernel reads neither of its tensors
    assert w.w_r is w.g_post and w.bias is w.g_post
    with pytest.raises(ValueError, match="every block-FP8 projection in one"):
        W.layer_weights(_dense_layer(shuffled=False), 0, 8, {})


def test_the_rotary_tables_are_32_wide_and_an_indexers_equal_both():
    rotary, layer = _aiter_rotary(), _moe_layer(None)
    layer.self_attn.rotary_emb = rotary
    other_sin = SimpleNamespace(
        cos_cache=rotary.cos_cache.clone(), sin_cache=_aiter_rotary(seed=2).sin_cache
    )
    layer.self_attn.indexer = SimpleNamespace(rotary_emb=other_sin)
    with pytest.raises(ValueError, match="indexer's rotary table to equal the MLA"):
        W.rope_tables([layer], {})
    narrow = _moe_layer(None)
    narrow.self_attn.rotary_emb = SimpleNamespace(
        cos_cache=torch.zeros(16, 1, 1, 16, dtype=BF16),
        sin_cache=torch.zeros(16, 1, 1, 16, dtype=BF16),
    )
    with pytest.raises(ValueError, match=r"needs rotary tables \[positions, 32\]"):
        W.rope_tables([narrow], {})


def test_the_tail_reads_the_final_norm_and_its_ranks_lm_head_rows():
    from test_glm53_spec import _vocab_module

    tp, rank = 8, 1

    def norm(dtype=BF16):
        return SimpleNamespace(weight=torch.zeros(W.HIDDEN, dtype=dtype))

    def model(head=None):
        return SimpleNamespace(
            model=SimpleNamespace(embed_tokens=_vocab_module(tp), norm=norm()),
            lm_head=_vocab_module(tp) if head is None else head,
        )

    m = model()
    head = W.head_weights(m, tp, rank)
    assert head.g_norm is m.model.norm.weight and head.w_head is m.lm_head.weight
    # another final norm in the model's place
    other = norm()
    assert W.head_weights(m, tp, rank, norm=other).g_norm is other.weight
    with pytest.raises(ValueError, match="needs final norm"):
        W.head_weights(m, tp, rank, norm=norm(torch.float32))
    with pytest.raises(ValueError, match="LM head"):
        W.head_weights(model(_vocab_module(tp, padding=64)), tp, rank)
    # a shard over the attention TP group is not one over the TP group
    attn_group = _vocab_module(tp)
    attn_group.use_attn_tp_group = True
    with pytest.raises(ValueError, match="LM head sharded over the TP group"):
        W.head_weights(model(attn_group), tp, rank)
    m.model.embed_tokens.use_attn_tp_group = True
    with pytest.raises(ValueError, match="input embedding sharded over the TP group"):
        W.embedding(m, tp, rank)
