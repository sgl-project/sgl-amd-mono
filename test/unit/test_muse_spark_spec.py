"""The Muse Spark gfx950 monokernel spec on CPU (RFC #43949): its registry entry,
the configurations it refuses before load, the layers it refuses after load (meta
tensors of the real shapes at TP8 / EP8) and the verify widths it serves on the
DFlash recipe. SGLang checks the declared requirements, the same way for every spec."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

try:
    from sglang.kernels.plugin_kernels.amd import spec as registry
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels import spec as registry
try:
    from sglang.srt.kernel_plugins.amd.binding import covered_capture_sizes
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.guards import covered_capture_sizes

import sgl_amd_mono
from sgl_amd_mono.muse_spark import spec as muse
from sgl_amd_mono.muse_spark import weights as muse_weights
from sgl_amd_mono.muse_spark.config import HF_CONFIG
from sgl_amd_mono.muse_spark.gfx950.config import (
    EXPERTS,
    GATE_TEMPERATURE,
    HEAD_DIM,
    HIDDEN,
    INTER,
    LOCAL_EXPERTS,
    LOCAL_KV_HEADS,
    LOCAL_Q_HEADS,
    MOE_HIDDEN,
    POST_EPS,
    Q_K,
    QK_SCALE,
    QKVG_ROWS,
    RMS_EPS,
    ROUTE_EPS,
    ROUTE_SCALE,
    ROUTER_MULT,
    SOFTMAX_SCALE,
    TOP_K,
    WINDOW,
)
from sgl_amd_mono.muse_spark.weights import (
    LayerViews,
    expert_kind,
    layer_reasons,
    wide_layer_reasons,
)

# Muse Spark's text config (config.json, text_config): 46 sliding + 16 full layers
LAYERS = HF_CONFIG["num_hidden_layers"]
TEXT = SimpleNamespace(
    **HF_CONFIG,
    layer_types=[
        "full_attention" if i % 4 == 1 else "sliding_attention" for i in range(LAYERS)
    ],
    mlp_layer_types=["sparse"] * LAYERS,
)
OMNI = SimpleNamespace(
    model_type="muse_spark",
    text_config=TEXT,
    architectures=["MuseSparkForConditionalGeneration"],
)
# the AgentX recipe's server arguments the spec reads
CFG = SimpleNamespace(speculative_algorithm="DFLASH", speculative_num_draft_tokens=8)


def _replace(ns, **changes):
    return SimpleNamespace(**{**vars(ns), **changes})


def _config_reasons(cfg=CFG, hf_config=OMNI):
    with mock.patch.object(muse, "_has_flydsl", return_value=True):
        return muse._config_disable_reasons(cfg, hf_config)


def test_the_plugin_registers_the_architecture():
    # what SGLang's load_plugins() runs, from the sglang.srt.plugins entry point
    sgl_amd_mono.register_specs()
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND,
        architectures=["MuseSparkForConditionalGeneration"],
        isa="gfx950",
    )
    assert found is muse.SPEC, why
    # the DFlash2 draft's spec, by its architecture
    from sgl_amd_mono.muse_spark import draft

    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND, architectures=["DFlash2DraftModel"], isa="gfx950"
    )
    assert found is draft.SPEC, why
    assert draft.SPEC.tokens_per_request is not None
    assert draft.SPEC.widths("gfx950") == tuple(
        width
        for width in muse.SPEC.widths("gfx950")
        if width <= 16 or width in (32, 64, 192, 256, 320, 384, 448, 512)
    )


def test_wide_decode_does_not_group_unrelated_requests():
    # 32 decode rows and a four-request DFlash verify share the same row
    # count, but only the latter may share one page-table row per eight tokens.
    original = mock.Mock()
    model = SimpleNamespace(model=SimpleNamespace(language_model=None))
    built = muse._Built(model, SimpleNamespace(wide_runner=object()), original)
    key = registry.ShapeKey(forward_mode="decode", batch_size=32, tokens_per_request=1)
    batch = mock.Mock()
    assert built.forward(SimpleNamespace(key=key), 1, 2, batch) is original.return_value
    original.assert_called_once_with(1, 2, batch, None)


def test_wide_check_uses_independent_reference_inputs():
    # Stock layers may update their input buffers and return an additional
    # FP8 pair. Neither should affect the serving layer's BF16 input.
    hidden = torch.ones(3, 8, dtype=torch.bfloat16)
    stream = hidden.float()
    live = torch.tensor([True, False, True])
    layer = mock.Mock(return_value=(stream + 1, hidden + 1, object()))
    model = SimpleNamespace(layers=[layer], _ffn_boundaries=[object()])
    check = muse._WideCheck(model, torch.arange(3), object(), live)
    ref = check.reference(0, stream, hidden)
    assert layer.call_args.args[1].data_ptr() != stream.data_ptr()
    assert layer.call_args.kwargs["attn_input"].data_ptr() != hidden.data_ptr()
    assert layer.call_args.kwargs["pre_norm_dtype"] == torch.bfloat16
    torch.testing.assert_close(ref, layer.return_value[:2])


def test_the_draft_config_is_accepted():
    from types import SimpleNamespace

    from sgl_amd_mono.muse_spark import draft

    hf = SimpleNamespace(
        model_type="qwen3",
        architectures=["DFlash2DraftModel"],
        dflash_config={
            "block_size": 8,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "attention_mode": "gqa",
        },
        layer_types=["sliding_attention"] * 5,
        **draft.DRAFT_CONFIG,
    )
    assert draft._config_disable_reasons(None, hf) == []
    hf.head_dim = 64
    hf.dflash_config["block_size"] = 16
    reasons = draft._config_disable_reasons(None, hf)
    assert len(reasons) == 2 and "head_dim" in reasons[0] and "block_size" in reasons[1]


def test_the_recipe_is_accepted():
    assert _config_reasons() == []
    assert _config_reasons(cfg=_replace(CFG, speculative_algorithm=None)) == []
    # a config.json that rounds the multiplier is the same model
    rounded = _replace(TEXT, output_multiplier=0.1767766953)
    assert _config_reasons(hf_config=_replace(OMNI, text_config=rounded)) == []


@pytest.mark.parametrize(
    "cfg, text",
    [
        (_replace(CFG, speculative_num_draft_tokens=4), TEXT),
        (CFG, _replace(TEXT, hidden_size=4096)),
        (CFG, _replace(TEXT, num_experts_per_tok=4)),
        (CFG, _replace(TEXT, qk_scale_factor=1.0)),
        (CFG, _replace(TEXT, mlp_layer_types=["dense"] + ["sparse"] * (LAYERS - 1))),
    ],
    ids=["draft tokens", "hidden size", "top-k", "q scale", "dense layer"],
)
def test_each_unsupported_setting_is_one_reason(cfg, text):
    assert (
        len(_config_reasons(cfg=cfg, hf_config=_replace(OMNI, text_config=text))) == 1
    )


def test_the_recipe_routes_verify_batches_of_one_to_eight():
    # The default covers all 16 verify widths through 64 requests (512 rows) on gfx950.
    from sgl_amd_mono.muse_spark.gfx950.config import WIDTHS

    assert muse.SPEC.widths("gfx950") == WIDTHS and 8 in WIDTHS and 512 in WIDTHS
    # 8 verify rows a request: with every width served, the 8-, 16-, 32- and 64-row
    # launches route batch sizes 1, 2, 4 and 8, captured besides the configured sizes
    assert covered_capture_sizes(
        widths=(8, 16, 32, 64), tokens_per_request=8, sizes=[1, 2, 4, 8, 16, 32]
    ) == [1, 2, 4, 8, 16, 32]
    assert covered_capture_sizes(
        widths=(8,), tokens_per_request=8, sizes=[1, 2, 4, 8, 16, 32]
    ) == [1, 2, 4, 8, 16, 32]
    # Capture sizes are independent of the spec forwarding wide plain decode to stock.
    assert covered_capture_sizes(
        widths=(8, 16, 32, 64), tokens_per_request=1, sizes=[1, 8, 128]
    ) == [8, 16, 32, 64, 128]


class MuseSpark1xRMSNorm(torch.nn.Module):
    """Named as SGLang's: the checks read the norm's type by name."""

    def __init__(self, n, eps, weighted=True):
        super().__init__()
        self.eps, self.has_weight = eps, weighted
        self.weight = (
            torch.nn.Parameter(torch.empty(n, dtype=torch.bfloat16, device="meta"))
            if weighted
            else None
        )
        self._effective_weight_cache = None

    def _get_effective_weight(self):
        return None if self.weight is None else self.weight + 1


class MuseSpark1xRMSNormWithInputScale(MuseSpark1xRMSNorm):
    pass


class MuseSpark1xMxfp4Experts(SimpleNamespace):
    pass


class MuseSpark1xNativeExperts(SimpleNamespace):
    pass


def _meta(*shape, dtype=torch.bfloat16):
    return torch.empty(*shape, dtype=dtype, device="meta")


class _Gate:
    """A norm-preserving residual gate as the views read it (coefficients not precomputed)."""

    def __init__(self, gate=None):
        self.gate = _meta(HIDDEN) if gate is None else gate
        self.temperature = GATE_TEMPERATURE
        self._alpha = self._beta = None

    def _coefficients(self, w):
        beta = torch.sigmoid(w)
        return torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3)), beta


def _gate():
    return _Gate()


def _mxfp4_experts():
    E = LOCAL_EXPERTS
    return MuseSpark1xMxfp4Experts(
        w13_weight=_meta(E, 2 * INTER, MOE_HIDDEN // 2, dtype=torch.uint8),
        w2_weight=_meta(E, MOE_HIDDEN, INTER // 2, dtype=torch.uint8),
        w13_weight_scale=_meta(E, 2 * INTER, MOE_HIDDEN // 32, dtype=torch.uint8),
        w2_weight_scale=_meta(E, MOE_HIDDEN, INTER // 32, dtype=torch.uint8),
    )


def _bf16_experts():
    E = LOCAL_EXPERTS
    return MuseSpark1xNativeExperts(
        w13_weight=_meta(E, 2 * INTER, MOE_HIDDEN),
        w2_weight=_meta(E, MOE_HIDDEN, INTER),
    )


def _layer(sliding=True, experts=None, **changes):
    """A Muse Spark decoder layer at TP8 / EP8, its tensors on the meta device."""
    attn = SimpleNamespace(
        num_heads=LOCAL_Q_HEADS,
        num_kv_heads=LOCAL_KV_HEADS,
        head_dim=HEAD_DIM,
        use_qk_norm=True,
        use_o_gate=True,
        use_o_norm=True,
        scaling=SOFTMAX_SCALE,
        scale_query_by=QK_SCALE,
        norm_eps=RMS_EPS,
        qkv_proj=SimpleNamespace(weight=_meta(QKVG_ROWS, HIDDEN)),
        o_proj=SimpleNamespace(weight=_meta(HIDDEN, Q_K)),
        rotary_emb=SimpleNamespace(
            cos_sin_cache=_meta(1 << 20, HEAD_DIM, dtype=torch.float32),
            is_neox_style=False,
            rotary_dim=HEAD_DIM,
        )
        if sliding
        else None,
        attn=SimpleNamespace(
            sliding_window_size=WINDOW if sliding else -1, k_scale=None, v_scale=None
        ),
        pre_attn_norm=MuseSpark1xRMSNorm(HIDDEN, RMS_EPS),
    )
    mlp = SimpleNamespace(
        tp_size=8,
        ep_size=8,
        num_local_experts=LOCAL_EXPERTS,
        top_k=TOP_K,
        expert_hidden_size=MOE_HIDDEN,
        intermediate_size=INTER,
        route_scale=ROUTE_SCALE,
        route_eps=ROUTE_EPS,
        router_multiplier=ROUTER_MULT,
        router=SimpleNamespace(weight=_meta(HIDDEN, EXPERTS, dtype=torch.float32)),
        expert_bias=_meta(EXPERTS, dtype=torch.float32),
        pre_expert_proj=SimpleNamespace(weight=_meta(MOE_HIDDEN, HIDDEN)),
        post_expert_proj=SimpleNamespace(weight=_meta(HIDDEN, MOE_HIDDEN)),
        pre_expert_norm=MuseSpark1xRMSNorm(MOE_HIDDEN, RMS_EPS),
        post_expert_norm=MuseSpark1xRMSNormWithInputScale(MOE_HIDDEN, POST_EPS),
        experts=experts or _mxfp4_experts(),
    )
    layer = SimpleNamespace(
        is_moe_layer=True,
        self_attn=attn,
        mlp=mlp,
        post_attn_norm=MuseSpark1xRMSNorm(HIDDEN, POST_EPS, weighted=False),
        pre_feedforward_layernorm=MuseSpark1xRMSNorm(HIDDEN, RMS_EPS),
        post_feedforward_layernorm=MuseSpark1xRMSNormWithInputScale(HIDDEN, POST_EPS),
        post_attention_residual_gate=_gate(),
        post_feedforward_residual_gate=_gate(),
    )
    for path, value in changes.items():
        owner, name = layer, path
        while "." in name:
            head, name = name.split(".", 1)
            owner = getattr(owner, head)
        setattr(owner, name, value)
    return layer


def _wide_layer(bf16=False):
    """The dense FP8 pairs and preshuffled views already held by the SGLang loader."""
    layer = _layer(experts=_bf16_experts() if bf16 else _mxfp4_experts())
    moe = layer.mlp
    moe.local_expert_start = 0
    e = moe.experts
    if not bf16:
        e.a4w4_weights = (
            e.w13_weight,
            e.w2_weight,
            e.w13_weight_scale.flatten(0, 1),
            e.w2_weight_scale.flatten(0, 1),
        )
    moe.post_expert_proj.small_m_fp8_weight = (
        _meta(HIDDEN, MOE_HIDDEN, dtype=torch.float8_e4m3fn),
        _meta(HIDDEN, dtype=torch.float32),
    )
    moe.router_pooler_packed_weight = _meta(4608, HIDDEN)
    moe.router_pooler_fp8_weight = _meta(MOE_HIDDEN, HIDDEN, dtype=torch.float8_e4m3fn)
    moe.router_pooler_fp8_scale = _meta(MOE_HIDDEN, dtype=torch.float32)
    return layer


def test_wide_verify_expert_layouts():
    first, interior = _wide_layer(bf16=True), _wide_layer()
    for i in (0, 61):
        assert wide_layer_reasons(first, i, 0) == []
        assert "bf16" in wide_layer_reasons(interior, i, 0)[0]
    assert wide_layer_reasons(interior, 1, 0) == []
    assert "mxfp4" in wide_layer_reasons(first, 1, 0)[0]
    e = interior.mlp.experts
    w13, w2, s13, s2 = e.a4w4_weights
    e.a4w4_weights = w13.transpose(1, 2), w2, s13, s2[:-1]
    reasons = wide_layer_reasons(interior, 1, 0)
    assert len(reasons) == 2 and "w13" in reasons[0] and "s2" in reasons[1]
    e.a4w4_weights = None
    assert "a4w4_weights" in wide_layer_reasons(interior, 1, 0)[0]
    # None of the extra views are needed at 8 or 16 rows.
    assert layer_reasons(interior, 1) == []


def test_wide_verify_refuses_incompatible_dense_views():
    layer = _wide_layer()
    layer.mlp.local_expert_start = 32
    layer.mlp.router_pooler_fp8_scale = _meta(MOE_HIDDEN)
    layer.mlp.post_expert_proj.small_m_fp8_weight = (
        _meta(HIDDEN, MOE_HIDDEN, dtype=torch.float8_e4m3fn),
        _meta(HIDDEN * 2, dtype=torch.float32)[::2],
    )
    reasons = wide_layer_reasons(layer, 8, 0)
    assert len(reasons) == 3
    assert (
        "rank-ordered" in reasons[0]
        and "unpool scale" in reasons[1]
        and "router_pooler_fp8_scale" in reasons[2]
    )


def test_the_checks_accept_every_layer_kind():
    assert layer_reasons(_layer(), 3) == []
    assert layer_reasons(_layer(sliding=False), 1) == []
    bf16 = _layer(experts=_bf16_experts())
    assert layer_reasons(bf16, 0) == []
    assert (expert_kind(_layer()), expert_kind(bf16)) == ("mxfp4", "bf16")


@pytest.mark.parametrize(
    "changes",
    [
        {"is_moe_layer": False},
        {"self_attn.num_kv_heads": 4},  # TP4
        {"self_attn.use_qk_norm": False},
        {"self_attn.scale_query_by": 1.0},
        {
            "self_attn.qkv_proj": SimpleNamespace(
                weight=_meta(QKVG_ROWS, HIDDEN, dtype=torch.float8_e4m3fn)
            )
        },
        {
            "self_attn.attn": SimpleNamespace(
                sliding_window_size=4095, k_scale=None, v_scale=None
            )
        },
        {
            "self_attn.attn": SimpleNamespace(
                sliding_window_size=WINDOW,
                k_scale=_meta(2, dtype=torch.float32),
                v_scale=None,
            )
        },
        {"post_attn_norm": MuseSpark1xRMSNorm(HIDDEN, POST_EPS)},  # weighted post norm
        {
            "post_feedforward_layernorm": SimpleNamespace(weight=_meta(HIDDEN))
        },  # not a Muse norm
        {"post_attention_residual_gate": _Gate(_meta(1))},
        {"mlp.ep_size": 4},
        {"mlp.top_k": 4},
        {"mlp.router_multiplier": 1.0},
        {
            "mlp.router": SimpleNamespace(
                weight=_meta(EXPERTS, HIDDEN, dtype=torch.float32)
            )
        },  # transposed
        {"mlp.expert_bias": None},
        {"mlp.pre_expert_proj": None},
        {"mlp.experts": SimpleNamespace(w13_weight=None)},  # NVFP4 (another class)
        {
            "mlp.experts": MuseSpark1xMxfp4Experts(
                **{**vars(_mxfp4_experts()), "w2_weight_scale": None}
            )
        },
    ],
    ids=[
        "dense layer",
        "tp4 heads",
        "no qk norm",
        "q scale",
        "fp8 qkv",
        "window",
        "per-head k scale",
        "weighted post norm",
        "norm type",
        "scalar gate",
        "ep4",
        "top-k",
        "router multiplier",
        "transposed router",
        "no routing bias",
        "no pooler",
        "nvfp4 experts",
        "no block scales",
    ],  # fmt: skip
)
def test_each_unsupported_layer_is_refused(changes):
    reasons = layer_reasons(_layer(**changes), 3)
    assert len(reasons) == 1, reasons


def test_the_views_read_in_place_and_log_the_copies():
    layer = _layer()
    copies = {}
    v = LayerViews.build(layer, 3, MuseSpark1xRMSNorm(HIDDEN, RMS_EPS), copies)
    assert v.kind == "mxfp4" and v.is_swa and v.use_rope
    assert v.w_qkvg.data_ptr() == layer.self_attn.qkv_proj.weight.data_ptr()
    assert tuple(v.gate_hi.shape) == tuple(v.gate_lo.shape) == (EXPERTS, HIDDEN)
    assert (
        tuple(v.alpha.shape) == tuple(v.beta2.shape) == (HIDDEN,)
        and v.alpha.dtype == torch.float32
    )
    assert (
        v.pre_w.dtype == v.npw.dtype == torch.bfloat16 and v.pen_w.numel() == MOE_HIDDEN
    )
    # no packed router and no cached norms on this layer: the split and the effective weights are copies
    kinds = {k[0] for k in copies}
    from sgl_amd_mono.muse_spark import weights as W

    want = {"router hi/lo", "effective norm weight", "residual gate"}
    if W.FP8_DENSE:
        want.add("fp8 dense")  # the pooler / unpooler FP8 copies (off by default)
    assert kinds == want
    # a packed router is read in place
    packed = _meta(MOE_HIDDEN + 2 * EXPERTS, HIDDEN)
    layer.mlp.router_pooler_packed_weight = packed
    v2 = LayerViews.build(layer, 3, MuseSpark1xRMSNorm(HIDDEN, RMS_EPS), {})
    assert v2.gate_hi.data_ptr() == packed[MOE_HIDDEN].data_ptr()
    # bf16 experts: quantized online into Quark-layout copies with the switch on (the layer
    # then takes the kernels), else left to the modules (the default)
    bf16 = _layer(experts=_bf16_experts())
    copies = {}
    with mock.patch.object(muse_weights, "QUANT_BF16", True):
        q = LayerViews.build(bf16, 0, MuseSpark1xRMSNorm(HIDDEN, RMS_EPS), copies)
    assert q.quantized and q.kind == "mxfp4"
    assert (
        tuple(q.w13.shape) == (LOCAL_EXPERTS, 2 * INTER, MOE_HIDDEN // 2)
        and q.w13.dtype == torch.uint8
    )
    assert (
        tuple(q.s2.shape) == (LOCAL_EXPERTS, MOE_HIDDEN, INTER // 32)
        and q.s2.dtype == torch.uint8
    )
    assert {k[0] for k in copies} >= {"online MXFP4 experts"} and all(
        torch.is_tensor(v) for v in copies.values()
    )
    with mock.patch.object(muse_weights, "QUANT_BF16", False):
        plain = LayerViews.build(bf16, 0, MuseSpark1xRMSNorm(HIDDEN, RMS_EPS), {})
    assert (
        plain.kind == "bf16"
        and plain.w13.data_ptr() == bf16.mlp.experts.w13_weight.data.data_ptr()
        and plain.w2.data_ptr() == bf16.mlp.experts.w2_weight.data.data_ptr()
        and plain.s13 is None
        and plain.s2 is None
        and not plain.quantized
    )


def test_uncovered_verify_routes_to_a4w4_when_native_kept():
    calls = []

    class _MockMoE:
        mxfp4_checkpoint = True
        experts = SimpleNamespace(a4w4_weights=(1, 2, 3, 4), native_dropped=False)

        def uses_compact_a4(self, rows, target_verify):
            return target_verify and rows <= 512

        def uses_a4w4(self, rows, target_verify):
            calls.append((rows, target_verify))
            return not target_verify and rows >= 256

    moe = _MockMoE()
    layer = SimpleNamespace(mlp=moe)
    with mock.patch.dict(
        "sys.modules",
        {
            "sglang.srt.rocm_muse_spark.mxfp4_moe": SimpleNamespace(
                A4W4_ENABLED=True, A4W4_MIN_ROWS=256
            )
        },
    ):
        muse._route_uncovered_verify_a4w4([layer])
        assert moe.uses_a4w4(520, True) is True
        assert moe.uses_a4w4(576, True) is True
        assert moe.uses_a4w4(512, True) is False
        assert moe.uses_a4w4(128, False) is False
        assert moe.uses_a4w4(256, False) is True
    assert calls == [(512, True), (128, False), (256, False)]


def test_a4w4_unshuffle_inverts_aiter_preshuffle_bit_for_bit():
    from sgl_amd_mono.muse_spark.weights import unshuffle_a4w4_experts

    gen = torch.Generator().manual_seed(911)
    E = 2
    w13 = torch.randint(
        256, (E, 2 * INTER, MOE_HIDDEN // 2), generator=gen, dtype=torch.uint8
    )
    w2 = torch.randint(
        256, (E, MOE_HIDDEN, INTER // 2), generator=gen, dtype=torch.uint8
    )
    s13 = torch.randint(
        256, (E, 2 * INTER, MOE_HIDDEN // 32), generator=gen, dtype=torch.uint8
    )
    s2 = torch.randint(
        256, (E, MOE_HIDDEN, INTER // 32), generator=gen, dtype=torch.uint8
    )
    # Reproduce AITER's exact forward permutations (shuffle_weight, shuffle_weight_a16w4,
    # e8m0_shuffle, shuffle_scale_a16w4) on CPU so this test runs without AITER or a GPU.
    w13_s = (
        w13.view(E, (2 * INTER) // 16, 16, (MOE_HIDDEN // 2) // 16, 1, 16)
        .permute(0, 1, 3, 4, 2, 5)
        .contiguous()
        .view_as(w13)
    )
    w2_s = (
        w2.view(E, MOE_HIDDEN // 16, 16, (INTER // 2) // 64, 4, 16)
        .permute(0, 1, 3, 4, 2, 5)
        .contiguous()
        .view_as(w2)
    )
    s13_s = (
        s13.view(E * (2 * INTER) // 32, 2, 16, (MOE_HIDDEN // 32) // 8, 2, 4)
        .permute(0, 3, 5, 2, 4, 1)
        .contiguous()
        .view(E * 2 * INTER, MOE_HIDDEN // 32)
    )
    s2_s = (
        s2.view(E, MOE_HIDDEN // 32, 2, 16, (INTER // 32) // 8, 2, 4)
        .permute(0, 1, 4, 6, 3, 5, 2)
        .contiguous()
        .view(E * MOE_HIDDEN, INTER // 32)
    )
    u_w13, u_s13, u_w2, u_s2 = unshuffle_a4w4_experts((w13_s, w2_s, s13_s, s2_s))
    assert torch.equal(u_w13, w13)
    assert torch.equal(u_s13, s13)
    assert torch.equal(u_w2, w2)
    assert torch.equal(u_s2, s2)


def test_layer_reasons_accepts_dropped_native_mxfp4_with_a4w4_weights():
    import os

    layer = _wide_layer()
    e = layer.mlp.experts
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        setattr(e, name, torch.empty(0, dtype=torch.uint8, device="meta"))
    e.native_dropped = True
    assert layer_reasons(layer, 3) == []
    with mock.patch.dict(os.environ, {"SGLANG_AMD_MONO_MUSE_TPX": "0"}):
        reasons = layer_reasons(layer, 3)
        assert len(reasons) == 1 and "TPX=0" in reasons[0]
