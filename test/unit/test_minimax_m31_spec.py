"""The MiniMax-M3.1-Flash FFN monokernel spec on CPU: which checkpoint it serves, the
shared-expert shard its load hook keeps for a TP rank, and the TP sizes and expert
layouts it accepts (TP4, and TP8 with SGLang's padded or K3_OPT routed experts)."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import sgl_amd_mono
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


def test_only_the_m31_checkpoint_is_served():
    """MiniMax-M3 shares the architecture the spec is registered under and has no
    kernels: the spec refuses it by its checkpoint, before any other check."""
    for architecture in M31.architectures + ["MiniMaxM3SparseForCausalLM"]:
        path = sgl_amd_mono.SPECS[(architecture, None)]
        assert path == "sgl_amd_mono.minimax_m31.spec:SPEC"
    assert m31.is_m31(M31) and m31.is_m31(M31_QUARK) and not m31.is_m31(M3)
    assert m31.SPEC.config_disable_reasons(None, M3) == [
        "not a MiniMax-M3.1-Flash checkpoint (neither NVFP4 experts nor its Quark "
        "MXFP4 export)"
    ]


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
    """SGLang hands each checkpoint tensor to the spec's load hook. The Quark export
    names the shared experts' e8m0 scales ``weight_scale`` (the NVFP4 checkpoint:
    ``weight_scale_inv``), so the hook must keep both tensors of each projection under
    the names the build reads."""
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
            m31.SPEC.load_tensor(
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


def test_the_spec_serves_tp4_and_tp8():
    """SGLang holds a step's TP size to these (``spec.devices[isa].tp_sizes``)."""
    assert m31.SPEC.devices["gfx950"].tp_sizes == (4, 8)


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


def test_m31s_config_check_is_the_whole_expert_width():
    cfg = SimpleNamespace(**vars(M31_CFG), tp_size=8)
    full = SimpleNamespace(**{**vars(M31_QUARK), "text_config": M31_TEXT})
    assert m31.config_disable_reasons(cfg, full) == []
    half_text = SimpleNamespace(**{**vars(M31_TEXT), "intermediate_size": 1536})
    half = SimpleNamespace(**{**vars(M31_QUARK), "text_config": half_text})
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
