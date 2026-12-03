"""The MiniMax-M3.1-Flash FFN monokernel spec on CPU: which checkpoint selects it, the
shared-expert shard its load hook keeps for a TP rank, the TP sizes and expert layouts
it accepts (TP4, and TP8 with SGLang's padded or K3_OPT routed experts)."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sgl_amd_mono.minimax import spec as family
from sgl_amd_mono.minimax_m3 import spec as m3
from sgl_amd_mono.minimax_m31 import spec as m31

# MiniMax-M3.1-Flash's config.json: the quantization config sits at the top level
M31 = SimpleNamespace(
    architectures=["MiniMaxM3SparseForConditionalGeneration"],
    quantization_config={"quant_method": "mxfp8", "moe_quant_algo": "NVFP4"},
    text_config=SimpleNamespace(hidden_size=6144),
)
M3 = SimpleNamespace(
    architectures=["MiniMaxM3SparseForConditionalGeneration"],
    text_config=SimpleNamespace(quantization_config={"quant_method": "quark"}),
)
# The Quark MXFP4 export of M3.1 (config.json, trimmed): no moe_quant_algo; the MXFP8
# linears are listed per layer next to the MXFP4 global config
M31_QUARK = SimpleNamespace(
    architectures=["MiniMaxM3SparseForConditionalGeneration"],
    quantization_config={
        "quant_method": "quark",
        "global_quant_config": {"weight": {"dtype": "fp4", "group_size": 32}},
        "layer_quant_config": {
            "language_model.model.layers.16.block_sparse_moe.shared_experts.gate_proj": {
                "weight": {
                    "dtype": "fp8_e4m3",
                    "qscheme": "per_block",
                    "block_size": [1, 32],
                    "scale_type": "float8_e8m0fnu",
                }
            }
        },
    },
    text_config=SimpleNamespace(hidden_size=6144),
)


def test_each_checkpoint_selects_its_own_spec():
    assert family._model(M31) is m31
    assert family._model(M31_QUARK) is m31
    assert family._model(M3) is m3


@pytest.mark.parametrize("tp", [4, 8])
def test_the_load_hook_keeps_this_ranks_shard(tp):
    """gate / up shard their rows and down its columns: a slice of the other dimension
    would hand the launch another rank's shared expert."""
    rows, cols, rank = 3072, 6144, 1
    ckpt = "language_model.model.layers.7.block_sparse_moe.shared_experts"
    full = {
        "gate": torch.arange(rows * cols, dtype=torch.int32).view(rows, cols),
        "down": torch.arange(cols * rows, dtype=torch.int32).view(cols, rows),
    }
    copies = {}
    with (
        mock.patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(tp_rank=rank, tp_size=tp),
        ),
        mock.patch.object(torch.cuda, "current_device", return_value="cpu"),
    ):
        for proj, tensor in full.items():
            m31.load_tensor(copies, None, f"{ckpt}.{proj}_proj.weight", tensor)
        m31.load_tensor(copies, None, "model.layers.7.mlp.gate.weight", full["gate"])
    shard = rows // tp
    assert shard == m31.ffn.rank_dims(tp).inter
    gate = copies["shared expert mxfp8", 7, "gate", "weight"]
    down = copies["shared expert mxfp8", 7, "down", "weight"]
    assert torch.equal(
        gate.view(torch.int32), full["gate"][rank * shard : (rank + 1) * shard]
    )
    assert torch.equal(
        down.view(torch.int32), full["down"][:, rank * shard : (rank + 1) * shard]
    )
    assert len(copies) == 2, "the hook kept a tensor that is not a shared expert's"


def test_the_quark_export_keeps_its_shared_experts_for_m31():
    """SGLang hands each checkpoint tensor to the shared spec's load hook. The Quark
    export names the shared experts' e8m0 scales ``weight_scale`` (the NVFP4 checkpoint:
    ``weight_scale_inv``), so the hook must pick M3.1 for it and keep both tensors of
    each projection under the names M3.1's build reads."""
    rows, cols, rank, tp = 256, 128, 1, 4
    ckpt = "language_model.model.layers.16.block_sparse_moe.shared_experts"
    full = {}
    for proj in ("gate", "up", "down"):
        r, c = (cols, rows) if proj == "down" else (rows, cols)
        for kind, width in (("weight", c), ("weight_scale", c // 32)):
            values = torch.arange(r * width) % 251  # rows differ: 251 is prime
            full[proj, kind] = values.to(torch.uint8).view(r, width)
    copies = {}
    with (
        mock.patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(tp_rank=rank, tp_size=tp),
        ),
        mock.patch.object(torch.cuda, "current_device", return_value="cpu"),
    ):
        for (proj, kind), tensor in full.items():
            name = f"{ckpt}.{proj}_proj.{kind}"
            family.SPEC.load_tensor(
                copies, SimpleNamespace(config=M31_QUARK), name, tensor
            )
    want = {}
    for (proj, kind), tensor in full.items():
        dim = 1 if proj == "down" else 0
        n = tensor.shape[dim] // tp
        key = "weight_scale_inv" if kind == "weight_scale" else kind
        want["shared expert mxfp8", 16, proj, key] = tensor.narrow(dim, rank * n, n)
    assert set(copies) == set(want), "the Quark export's shared experts were not kept"
    for key, shard in want.items():
        assert torch.equal(copies[key], shard), key


def test_both_models_serve_the_shared_specs_steps():
    """SGLang routes M3 and M3.1 by the shared spec's device limits, so a change to
    either model's widths or grid must change the other's too. TP sizes are each
    model's own (M3.1 serves TP8, M3 does not): the shared spec declares every model's,
    and ``_tp_reasons`` holds each checkpoint to its own."""
    assert (
        family.SPEC.devices.keys() == m3.SPEC.devices.keys() == m31.SPEC.devices.keys()
    )
    for isa, shared in family.SPEC.devices.items():
        own = {model: model.SPEC.devices[isa] for model in (m3, m31)}
        for limits in own.values():
            assert limits.widths == shared.widths
            assert limits.resident_blocks == shared.resident_blocks
        assert set(shared.tp_sizes) == set(own[m3].tp_sizes) | set(own[m31].tp_sizes)
    assert m31.SPEC.devices["gfx950"].tp_sizes == (4, 8)


@pytest.mark.parametrize(
    "model, tp, served",
    [(m3, 4, True), (m3, 8, False), (m31, 4, True), (m31, 8, True), (m31, 2, False)],
)
def test_each_model_is_held_to_its_own_tp_sizes(model, tp, served):
    reasons = family._tp_reasons(model.SPEC, SimpleNamespace(tp_size=tp))
    assert len(reasons) == (0 if served else 1), reasons
    if not served:
        assert f"tp_size {tp}" in reasons[0] and model.SPEC.name in reasons[0]


# MiniMax-M3.1-Flash's text config, what config_disable_reasons reads
M31_TEXT = SimpleNamespace(
    hidden_size=6144,
    num_local_experts=128,
    num_experts_per_tok=4,
    routed_scaling_factor=2.0,
    scoring_func="sigmoid",
    hidden_act="swigluoai",
    intermediate_size=3072,
)
M31_CFG = SimpleNamespace(
    speculative_algorithm="DSPARK",
    moe_runner_backend="auto",
    enable_hisparse=False,
    expert_distribution_recorder_mode=None,
)


@pytest.mark.parametrize("tp, served", [(4, True), (8, True), (2, False), (16, False)])
def test_the_shared_spec_rechecks_m31s_tp(tp, served):
    """The TP re-check runs on the shared spec's path (SGLang's own TP check passes any
    model's TP size)."""
    cfg = SimpleNamespace(**vars(M31_CFG), tp_size=tp)
    hf = SimpleNamespace(**{**vars(M31_QUARK), "text_config": M31_TEXT})
    with mock.patch.object(family, "_requirement_reasons", return_value=[]):
        reasons = family._config_disable_reasons(cfg, hf)
    if served:
        assert reasons == []
    else:
        assert len(reasons) == 1 and f"tp_size {tp}" in reasons[0], reasons


def test_m31s_config_check_is_the_whole_expert_width():
    cfg = SimpleNamespace(**vars(M31_CFG), tp_size=8)
    assert m31.config_disable_reasons(cfg, M31_TEXT) == []
    half = SimpleNamespace(**{**vars(M31_TEXT), "intermediate_size": 1536})
    assert m31.config_disable_reasons(cfg, half) == ["intermediate_size 1536"]


def _meta(*shape, dtype=torch.uint8, **attrs):
    t = torch.empty(*shape, dtype=dtype, device="meta")
    for k, v in attrs.items():
        setattr(t, k, v)
    return t


def _model(tp, stored, pad, s2_cols=None, attn_k=None, shared=None, layers=3):
    """Sparse M3.1 layers as SGLang leaves them on a TP rank (meta tensors): routed
    experts ``stored`` wide with ``pad`` padding, e8m0-shuffled scales, o_proj's
    rowwise-FP8 copy, and the load hook's ``shared``-wide shared expert shard."""
    E, H = 128, 6144
    shared = shared or 3072 // tp

    def layer():
        experts = SimpleNamespace(
            w13_weight=_meta(E, 2 * stored, H // 2, is_shuffled=True),
            w2_weight=_meta(E, H, stored // 2, is_shuffled=True),
            w13_weight_scale=_meta(E, 2 * stored, H // 32),
            w2_weight_scale=_meta(E, H, s2_cols or -(-stored // 256) * 8),
            intermediate_pad=pad,
        )
        o_proj = SimpleNamespace(
            weight=SimpleNamespace(
                _ptpc_weight=_meta(H, attn_k or 8192 // tp, dtype=torch.float8_e4m3fn),
                _ptpc_scale=_meta(H, 1, dtype=torch.float32),
            )
        )
        return SimpleNamespace(
            is_layer_sparse=True,
            mlp=SimpleNamespace(
                experts=experts,
                gate=SimpleNamespace(weight=_meta(E, H, dtype=torch.float32)),
                e_score_correction_bias=_meta(E, dtype=torch.float32),
            ),
            self_attn=SimpleNamespace(disable_index_value=True, o_proj=o_proj),
        )

    model = SimpleNamespace(
        model=SimpleNamespace(layers=[layer() for _ in range(layers)])
    )
    shard = {"gate": (shared, H), "up": (shared, H), "down": (H, shared)}
    copies = {
        ("shared expert mxfp8", i, proj, kind): _meta(
            rows, cols if kind == "weight" else cols // 32
        )
        for i in range(layers)
        for proj, (rows, cols) in shard.items()
        for kind in ("weight", "weight_scale_inv")
    }
    return model, copies


def _model_reasons(tp, *args, **kwargs):
    model, copies = _model(tp, *args, **kwargs)
    with mock.patch(
        "sglang.srt.runtime_context.get_parallel",
        return_value=SimpleNamespace(tp_rank=0, tp_size=tp),
    ):
        return m31.model_disable_reasons(model, M31, copies)


@pytest.mark.parametrize(
    "tp, stored, pad",
    [(4, 768, 0), (8, 512, 128), (8, 384, 0)],
    ids=["tp4", "tp8 padded for aiter", "tp8 k3opt"],
)
def test_each_tp_and_expert_layout_is_accepted(tp, stored, pad):
    assert _model_reasons(tp, stored, pad) == []
    model, _ = _model(tp, stored, pad)
    dims = m31.ffn.rank_dims(tp, m31._stored_inter(model.model.layers[0].mlp.experts))
    assert (dims.inter, dims.inter_stored, dims.attn_k) == (
        3072 // tp,
        stored,
        8192 // tp,
    )


@pytest.mark.parametrize(
    "tp, stored, pad, changes, reason",
    [
        (8, 512, 0, {}, "512 wide with 0 padding"),
        (8, 768, 0, {}, "768 wide with 0 padding"),
        (4, 512, 128, {}, "built for 768 at TP4"),
        (8, 384, 0, {"s2_cols": 12}, "scales are not e8m0_shuffle's"),
        (8, 512, 128, {"attn_k": 2048}, "o_proj"),
        (4, 768, 0, {"attn_k": 1024}, "o_proj"),
        (8, 512, 128, {"shared": 768}, "shared expert shard (768, 6144)"),
        (2, 1536, 0, {}, "TP2"),
    ],
    ids=[
        "pad unknown",
        "tp4 experts at tp8",
        "tp8 experts at tp4",
        "unpadded scale",
        "tp4 o_proj at tp8",
        "tp8 o_proj at tp4",
        "tp4 shared expert at tp8",
        "tp2",
    ],
)
def test_each_unsupported_layout_is_one_reason(tp, stored, pad, changes, reason):
    reasons = _model_reasons(tp, stored, pad, **changes)
    assert len(reasons) == 1 and reason in reasons[0], reasons


def test_the_shared_spec_rechecks_every_requirement():
    """The shared spec re-checks each model's Requirements as SGLang's guard does,
    except dtypes, which SGLang checks on the shared spec alone; a field SGLang adds
    would go unchecked for both models."""
    try:
        from sglang.kernels.plugin_kernels.amd.spec import Requirements
    except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
        from sglang.srt.monokernels.spec import Requirements

    rechecked = {"attention_backends", "server_args", "hf_config", "env"}
    assert set(Requirements.__struct_fields__) == rechecked | {"dtypes"}
    assert m3.SPEC.requires.dtypes == m31.SPEC.requires.dtypes
    assert family.SPEC.requires.dtypes == m3.SPEC.requires.dtypes


def test_what_the_shared_spec_takes_from_one_model_agrees():
    """SGLang reads the fields the shared spec does not hand to the checkpoint's own
    spec from the shared spec alone, so both models must agree on them."""
    try:
        from sglang.kernels.plugin_kernels.amd.spec import MonoSpec
    except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
        from sglang.srt.monokernels.spec import MonoSpec

    dispatched = {
        "features",
        "requires",
        "model_disable_reasons",
        "build",
        "config_disable_reasons",
        "load_tensor",
    }
    shared = {"devices", "api_version", "tokens_per_request", "unread_metadata"}
    # only the kind: each model's check mode reads its own bounds
    assert set(MonoSpec.__struct_fields__) == dispatched | shared | {"name", "numerics"}
    # devices: test_both_models_serve_the_shared_specs_steps (TP sizes are per model)
    for field in shared - {"devices"}:
        assert getattr(m3.SPEC, field) == getattr(m31.SPEC, field), field
        assert getattr(family.SPEC, field) == getattr(m3.SPEC, field), field
    assert m3.SPEC.numerics.kind == m31.SPEC.numerics.kind == family.SPEC.numerics.kind
