# SPDX-License-Identifier: Apache-2.0
"""How MiniMax M3.1 attaches to SGLang: the hooks, the capture order, the simulated bonus."""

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

    from sgl_amd_mono.minimax_m31.forward import SPEC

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


def test_packed_kv_follows_the_loader_and_keeps_sglangs_answer(hooks, monkeypatch):
    from sgl_amd_mono.minimax_m31 import forward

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


def test_verify_graphs_are_captured_after_the_draft(kernels, monkeypatch):
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )

    from sgl_amd_mono.minimax_m31.serving.runtime import DraftRunner, DSparkRuntime

    events = []
    monkeypatch.setattr(
        DecodeCudaGraphRunner, "__init__", lambda self, runner: events.append("draft")
    )
    owner = SimpleNamespace(
        begin_draft_capture=lambda: events.append("begin"),
        finish_capture=lambda: events.append("verify"),
    )
    assert DSparkRuntime.draft_graph_runner is DraftRunner
    DraftRunner(SimpleNamespace(model=SimpleNamespace(_m31_verification=owner)))
    assert events == ["begin", "draft", "verify"]
    # without request-local verification SGLang's own accept runs
    DraftRunner(SimpleNamespace(model=SimpleNamespace()))
    assert events[3:] == ["draft"]


def test_draft_buffers_are_built_once_whoever_asks_first(kernels, monkeypatch):
    from sgl_amd_mono.minimax_m31.serving import owner_logits

    resets = []
    monkeypatch.setattr(owner_logits, "LocalVerifyGraphs", lambda *args: args)
    owner = owner_logits.Tp4OwnerLogits.__new__(owner_logits.Tp4OwnerLogits)
    owner.graphs, owner.device, owner.simulated = None, "cpu", None
    owner.target = SimpleNamespace(reset_after_capture=lambda: resets.append(1))
    owner.begin_draft_capture()
    graphs = owner.graphs
    owner.begin_draft_capture()
    # the reset is collective: a second one would wait for ranks that skip it
    assert owner.graphs is graphs and resets == [1]


@pytest.mark.parametrize("simulated", [False, True])
def test_only_the_seed_and_published_length_depend_on_simulation(kernels, simulated):
    from sgl_amd_mono.minimax_m31.serving.batch_sharded_verify import RequestLayout
    from sgl_amd_mono.minimax_m31.serving.batch_sharded_verify_graph import (
        SimulatedBonus,
    )
    from sgl_amd_mono.minimax_m31.serving.owner_logits import Tp4OwnerLogits

    bs, rank = 8, 2
    replays, steps = [], iter([5, 6])
    owner = Tp4OwnerLogits.__new__(Tp4OwnerLogits)
    owner.rank, owner.target_batch, owner.draft_batch = rank, bs, bs
    owner.simulated = (
        SimulatedBonus(torch.tensor([3]), None, lambda: next(steps))
        if simulated
        else None
    )
    layout = RequestLayout.build(bs, rank, cyclic=False, device="cpu")
    owner.layouts = {(bs, False): layout}
    owner.target = SimpleNamespace(
        pull=lambda *_: None, decisions=lambda lengths, *_: lengths
    )

    def replay(*args):
        replays.append(args)
        return "lengths", "bonus"

    owner.graphs = SimpleNamespace(
        target=torch.zeros(64, 1), seed=torch.zeros(1, dtype=torch.int32), replay=replay
    )
    rows = torch.arange(bs, dtype=torch.float32)
    info = SimpleNamespace(temperatures=rows, top_ps=rows)
    draft = SimpleNamespace(temperatures=rows)
    for step in (5, 6):
        out = owner.accept(layout, rows, draft, info, rows, rows)
        assert out == "lengths"
        # each step pulls its own seed; ranks own different requests, so theirs differ
        expected = (step * 1_000_003 + rank * 97 + 1) & 0x7FFFFFFF if simulated else 0
        assert owner.graphs.seed.item() == expected
    for args in replays:
        assert args[0] == bs
        assert all(a.tolist() == rows[layout.local].tolist() for a in args[1:])
