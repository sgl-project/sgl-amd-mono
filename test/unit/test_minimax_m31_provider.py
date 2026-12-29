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


def test_draft_exchange_restarts_after_capture(kernels, monkeypatch):
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )

    from sgl_amd_mono.minimax_m31.serving.runtime import DSparkRuntime

    events = []
    monkeypatch.setattr(
        DecodeCudaGraphRunner, "__init__", lambda self, runner: events.append("capture")
    )
    walk = SimpleNamespace(reset_after_capture=lambda: events.append("reset"))
    runner = DSparkRuntime.draft_graph_runner
    runner(SimpleNamespace(model=SimpleNamespace(_m31_draft_walk=walk)))
    runner(SimpleNamespace(model=SimpleNamespace()))
    assert events == ["capture", "reset", "capture"]


def test_draft_sampler_writes_sglangs_buffers_for_small_batches(kernels, monkeypatch):
    from sgl_amd_mono.minimax_m31.serving import draft_sampler as sampler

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
    monkeypatch.setattr(sampler.comm, "prepare_draft_walk", lambda *args: walk)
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
