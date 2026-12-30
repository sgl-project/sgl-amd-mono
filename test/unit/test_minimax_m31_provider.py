# SPDX-License-Identifier: Apache-2.0
"""How MiniMax M3.1 attaches to SGLang: the hooks, the graph runners, the draft sampler."""

import importlib
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("sglang.kernels.plugin_kernels.megakernel.spec")

from sgl_amd_mono import _model_forward_api  # noqa: E402

if _model_forward_api() is None:
    pytest.skip("SGLang has no model-forward binding", allow_module_level=True)

MODEL_CONFIG = "sglang.srt.configs.model_config"
REGISTRY = "sglang.srt.layers.attention.attention_registry"


@pytest.fixture
def kernels():
    """The serving modules import the kernels, so these run in the SGLang image."""
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")


@pytest.fixture
def hooks(monkeypatch):
    """Each registered hook by target, without patching SGLang for other tests."""
    from sglang.srt.plugins.hook_registry import HookRegistry

    from sgl_amd_mono.minimax_m31.serving.forward import SPEC

    registered = {}
    monkeypatch.setattr(
        HookRegistry,
        "register",
        lambda target, hook, kind, **_: registered.update({target: (hook, kind)}),
    )
    SPEC.register_hooks()
    for target in registered:
        module, name = target.rsplit(".", 1)
        assert callable(getattr(importlib.import_module(module), name))
    return registered


MXFP8 = {"quant_method": "mxfp8", "weight_block_size": [1, 32]}
NVFP4_EXPERTS = {"moe_quant_algo": "NVFP4", "moe_quant_format": "nvfp4-pack-quantized"}
QUARK_MXFP8 = {"dtype": "fp8_e4m3", "block_size": [1, 32], "scale_type": "e8m0"}


@pytest.mark.parametrize(
    "quantization, supported",
    [
        (MXFP8 | NVFP4_EXPERTS, True),  # MiniMaxAI/MiniMax-M3.1-Flash
        (
            {
                "quant_method": "quark",
                "layer_quant_config": {"q": {"weight": QUARK_MXFP8}},
            },
            True,
        ),  # amd/MiniMax-M3.1-Flash-Quark-MXFP4
        (MXFP8, False),
        ({"quant_method": "quark"}, False),
        (None, False),
    ],
)
def test_supported_checkpoints(quantization, supported):
    from sgl_amd_mono.minimax_m31.serving.settings import is_supported_checkpoint

    config = SimpleNamespace(quantization_config=quantization)
    assert is_supported_checkpoint(config) is supported


@pytest.mark.parametrize("chosen", [None, 4096])
def test_long_prefills_stay_out_of_the_graphs(monkeypatch, chosen):
    from sglang.srt.arg_groups import model_override_base

    from sgl_amd_mono.minimax_m31.serving import settings

    hf = SimpleNamespace(
        architectures=["MiniMaxM3SparseForConditionalGeneration"],
        quantization_config=MXFP8 | NVFP4_EXPERTS,
    )
    monkeypatch.setattr(
        model_override_base, "model_config_of", lambda _: SimpleNamespace(hf_config=hf)
    )
    for backend, expected in (("mono", chosen or 2048), (None, chosen)):
        args = SimpleNamespace(
            model_forward_backend=backend,
            speculative_algorithm="DSPARK",
            cuda_graph_max_bs_prefill=chosen,
        )
        seen = []
        settings.resolve_graph_defaults(args, seen.append)
        view = model_override_base.resolving_view(args)
        assert view.cuda_graph_max_bs_prefill == expected and seen == [args]


def test_packed_kv_follows_the_loader_and_keeps_sglangs_answer(hooks, monkeypatch):
    from sgl_amd_mono.minimax_m31.serving import forward

    hook, _ = hooks[f"{MODEL_CONFIG}.uses_minimax_m3_packed_nvfp4_kv"]
    for packed, stock, expected in (
        (True, False, True),
        (False, False, False),
        (False, True, True),
    ):
        monkeypatch.setattr(forward, "_packed_requested", lambda packed=packed: packed)
        assert hook(stock, "quark", speculative_algorithm="DSPARK") is expected


def test_attention_is_wrapped_only_on_models_the_loader_packed(
    kernels, hooks, monkeypatch
):
    from sglang.srt.plugins.hook_registry import HookType

    from sgl_amd_mono.minimax_m31.serving import attention, draft_attention

    monkeypatch.setattr(attention, "wrap", lambda runner, backend: "packed target")
    monkeypatch.setattr(draft_attention, "wrap", lambda runner, backend: "packed draft")
    hook, kind = hooks[f"{REGISTRY}.attn_backend_wrapper"]
    assert kind is HookType.AROUND
    for model, expected in (
        (SimpleNamespace(model=SimpleNamespace(_m31_sp=object())), "packed target"),
        (SimpleNamespace(_m31_draft_ready=True), "packed draft"),
        (SimpleNamespace(model=SimpleNamespace()), "stock"),
        (None, "stock"),
    ):
        runner = SimpleNamespace(model=model)
        assert hook(lambda *_: "stock", runner, object()) == expected


def test_sglangs_own_router_accepts_the_fp32_weight(kernels):
    from sglang.srt.models.minimax_m3 import MiniMaxM3MoE

    from sgl_amd_mono.minimax_m31.serving.loader import keep_router_fp32

    linear = torch.nn.Linear(64, 8, bias=False, dtype=torch.bfloat16)

    class Gate(torch.nn.Module):
        weight = property(lambda self: linear.weight)

        def __init__(self):
            super().__init__()
            self.linear = linear

        def forward(self, x):
            return self.linear(x), None

    mlp = SimpleNamespace(gate=Gate(), bf16_router_gemm=True)
    keep_router_fp32(mlp)
    weight = torch.rand(8, 64)
    linear.weight.data.copy_(weight)
    hidden = torch.rand(3, 64, dtype=torch.bfloat16)
    logits = MiniMaxM3MoE._compute_router_logits(mlp, hidden)
    assert torch.equal(logits, torch.nn.functional.linear(hidden.float(), weight))


def test_draft_exchange_restarts_after_capture(kernels, monkeypatch):
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )

    from sgl_amd_mono.minimax_m31.serving.dspark import DSparkRuntime

    events = []
    monkeypatch.setattr(
        DecodeCudaGraphRunner, "__init__", lambda self, runner: events.append("capture")
    )
    walk = SimpleNamespace(reset_after_capture=lambda: events.append("reset"))
    runner = DSparkRuntime.draft_graph_runner
    runner(SimpleNamespace(model=SimpleNamespace(_m31_draft_walk=walk)))
    runner(SimpleNamespace(model=SimpleNamespace()))
    assert events == ["capture", "reset", "capture"]


def test_ranks_share_the_decisions_drawn_from_the_rng(kernels, monkeypatch):
    from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite

    from sgl_amd_mono.minimax_m31.serving.dspark import DSparkRuntime

    monkeypatch.delenv("SGLANG_SPEC_TP_SYNC", raising=False)
    sync = SpecTpSync(SimpleNamespace(world_size=4, rank_in_group=0))
    sites = (SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE, SpecTpSyncSite.DSPARK_TARGET)
    assert not any(map(sync.enabled, sites))
    DSparkRuntime(SimpleNamespace(pull={"tp_sync": sync}.__getitem__), None)
    assert all(map(sync.enabled, sites))


def test_draft_sampler_writes_sglangs_buffers_for_small_batches(kernels, monkeypatch):
    from sgl_amd_mono.minimax_m31.serving import dspark as sampler

    class Walk:
        def warm_up(self):
            pass

        def close(self):
            pass

        def blocker(self, requests):
            return None if requests <= 12 else "too many requests"

        def __call__(self, base, anchor, temperatures, offset, out, corrected):
            assert base.shape == corrected.shape == (len(anchor), 7, sampler.WIDTH)
            assert len(temperatures) == len(anchor)
            corrected.copy_(base)
            out.copy_(anchor[:, None] + torch.arange(1, 8))
            return out

    walk = Walk()
    monkeypatch.setattr(sampler.draft_walk, "prepare", lambda *args: walk)
    closers = []
    group = SimpleNamespace(cpu_group=None, on_destroy=closers.append)
    weight = SimpleNamespace(weight=None)
    model = SimpleNamespace(
        markov_head=SimpleNamespace(
            vocab_shard=SimpleNamespace(gather=SimpleNamespace(group=group)),
            markov_w1=weight,
            markov_w2=weight,
        ),
        compute_base_logits=lambda hidden: (hidden, None),
    )
    buffers = dict(
        gamma=7,
        max_bs=16,
        greedy_draft=False,
        noise=SimpleNamespace(key=1, offset=torch.zeros(1)),
        draft_tokens=torch.zeros(16 * 7, dtype=torch.int64),
        step_logits=torch.zeros(16, 7, sampler.WIDTH, dtype=torch.bfloat16),
        step_temperatures=torch.ones(16),
    )
    whole_vocab = torch.empty(16, 7, sampler.VOCAB, dtype=torch.bfloat16, device="meta")
    for change in (
        dict(greedy_draft=True, step_logits=None),
        dict(gamma=5),
        dict(step_logits=whole_vocab),
    ):
        steps = sampler.bind(model, **{**buffers, **change})
        assert steps(1) is None and not closers

    steps = sampler.bind(model, **buffers)
    assert model._m31_draft_walk is walk and closers == [walk.close]
    assert steps(12) is not None and steps(13) is None
    hidden = torch.ones(2 * 7, sampler.WIDTH, dtype=torch.bfloat16)
    tokens, _ = steps(2)(hidden, torch.tensor([10, 20]))
    assert tokens.tolist() == [list(range(11, 18)), list(range(21, 28))]
    # SGLang's graph and its verification read these buffers, not the return value
    assert buffers["draft_tokens"][:14].tolist() == tokens.flatten().tolist()
    assert buffers["step_logits"][:2].eq(1).all()
    assert buffers["step_logits"][2:].eq(0).all()
