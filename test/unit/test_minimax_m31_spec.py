"""The MiniMax-M3.1-Flash FFN monokernel spec on CPU: which checkpoint it serves, and
the shared-expert shard its load hook keeps for a TP rank."""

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


@pytest.mark.parametrize(
    "change",
    [{"block_size": [1, 16]}, {"dtype": "bfloat16"}, {"scale_type": "float32"}],
    ids=["block size", "bf16 layer", "fp32 scales"],
)
def test_other_quark_layouts_are_refused(change):
    """A Quark config one field off the export's MXFP8 layer is not M3.1's."""
    q = M31_QUARK.quantization_config
    ((layer, quant),) = q["layer_quant_config"].items()
    weight = {**quant["weight"], **change}
    other = {**q, "layer_quant_config": {layer: {"weight": weight}}}
    cfg = SimpleNamespace(**{**vars(M31_QUARK), "quantization_config": other})
    assert not m31.is_m31(cfg)
    assert m31.SPEC.config_disable_reasons(None, cfg)[0].startswith(
        "not a MiniMax-M3.1-Flash checkpoint"
    )


def test_the_load_hook_keeps_this_ranks_shard():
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
            return_value=SimpleNamespace(tp_rank=rank, tp_size=4),
        ),
        mock.patch.object(torch.cuda, "current_device", return_value="cpu"),
    ):
        for proj, tensor in full.items():
            m31.load_tensor(copies, None, f"{ckpt}.{proj}_proj.weight", tensor)
        m31.load_tensor(copies, None, "model.layers.7.mlp.gate.weight", full["gate"])
    shard = rows // 4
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
            m31.SPEC.load_tensor(copies, None, name, tensor)
    want = {}
    for (proj, kind), tensor in full.items():
        dim = 1 if proj == "down" else 0
        n = tensor.shape[dim] // tp
        key = "weight_scale_inv" if kind == "weight_scale" else kind
        want["shared expert mxfp8", 16, proj, key] = tensor.narrow(dim, rank * n, n)
    assert set(copies) == set(want), "the Quark export's shared experts were not kept"
    for key, shard in want.items():
        assert torch.equal(copies[key], shard), key
