# SPDX-License-Identifier: Apache-2.0
"""Tiny text tower exercising the complete model forward without a GPU."""

from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono import _register_model_forward

registry = pytest.importorskip("sglang.kernels.plugin_kernels.megakernel.spec")


def test_forward_registration_is_optional_and_exact(monkeypatch):
    from sgl_amd_mono import _model_forward_api
    from sgl_amd_mono.minimax_m31.serving.forward import SPEC

    api = _model_forward_api()
    if api is None:
        before = registry._REGISTRY.copy()
        _register_model_forward()
        assert SPEC is None and registry._REGISTRY == before
        return
    monkeypatch.setattr(api, "_REGISTRY", {})
    assert SPEC.api_version == api.MEGAKERNEL_API_VERSION
    _register_model_forward()
    for arch in (
        "MiniMaxM3SparseForConditionalGeneration",
        "MiniMaxM3SparseForCausalLM",
    ):
        spec, path, reason = api.find_spec_with_path(
            architectures=[arch], isa="rocm", allow_default=False
        )
        assert spec is SPEC and not reason
        assert path == "sgl_amd_mono.minimax_m31.serving.forward:SPEC"
        assert api.find_target_registration([arch], target="cuda") is None


class Backbone(SimpleNamespace):
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Boundary:
    def prepare(self, x, batch, *, capture_gathered=None):
        if capture_gathered is not None:
            capture_gathered.capture(x)
        return x

    def finish(self, x, batch):
        return x

    def exit(self, batch):
        return nullcontext(SimpleNamespace(finish=batch.residual_stream.write))


def _attention(*, hidden_states, positions, forward_batch):
    forward_batch.cache.append(hidden_states.clone())
    return hidden_states + positions[:, None]


@pytest.mark.parametrize("rows", [0, 1, 8, 17])
def test_text_outputs_cache_and_late_dspark_taps(rows):
    from sgl_amd_mono.minimax_m31.serving.forward import build

    embeddings = torch.arange(40, dtype=torch.float32).view(20, 2)
    layer = SimpleNamespace(
        attn_boundary=Boundary(),
        ffn_boundary=Boundary(),
        self_attn=_attention,
        mlp=lambda x, forward_batch: x * 2,
        _norm_quant=None,
        is_layer_sparse=True,
    )
    backbone = Backbone(
        layers=[layer, layer],
        end_layer=2,
        layers_to_capture=[],
        get_input_embeddings=lambda: embeddings.__getitem__,
        norm=lambda x: x + 1,
        finalize_norm=None,
    )
    model = SimpleNamespace(
        model=backbone,
        lm_head=embeddings,
        capture_aux_hidden_states=False,
        logits_processor=lambda ids, x, head, batch, taps: (x @ head.T, taps),
    )
    ids = torch.arange(rows)
    pos = ids + 3
    batch = SimpleNamespace(
        cache=[],
        input_embeds=torch.empty((rows, 2)),
        forward_mode=SimpleNamespace(
            is_decode=lambda: True, is_target_verify=lambda: False
        ),
    )
    ctx = SimpleNamespace(tokens_per_request=1)
    causal = build(model, None, ctx)
    backbone.forward = partial(causal.forward_body, None, None)
    supplied = embeddings[ids] + 17
    out, taps = causal.forward(None, None, ids, pos, batch, supplied)
    torch.testing.assert_close(
        out, (4 * supplied + 6 * pos[:, None] + 1) @ embeddings.T
    )
    assert taps is None

    model.language_model_only = True
    model.is_mrope_enabled = False
    tower = build(model, None, ctx)

    def run_body(input_ids, positions, forward_batch, input_embeds, **kwargs):
        step = tower.plan_body(input_ids, forward_batch, input_embeds=input_embeds)
        assert step.rows == rows
        return tower.forward_body(
            step, None, input_ids, positions, forward_batch, input_embeds, **kwargs
        )

    backbone.forward = run_body
    model.capture_aux_hidden_states = True
    backbone.layers_to_capture = [1, 2]
    batch.cache.clear()
    out, taps = tower.forward(None, None, ids, pos, batch)
    first = (embeddings[ids] + pos[:, None]) * 2
    last = (first + pos[:, None]) * 2
    torch.testing.assert_close(
        batch.cache, [] if rows == 0 else [embeddings[ids], first]
    )
    torch.testing.assert_close(batch.input_embeds, embeddings[ids])
    torch.testing.assert_close(taps, [first, last])
    torch.testing.assert_close(out, (last + 1) @ embeddings.T)
    torch.testing.assert_close(
        tower.forward(None, None, ids, pos, batch, True), last + 1
    )
    assert batch.residual_stream is None

    # Mirror the temporary override in PrefillCudaGraphRunner. A direct layer
    # loop would ignore replay and write the cache a second time.
    batch.cache.clear()
    batch.mrope_positions = pos[None].expand(3, -1)
    model.is_mrope_enabled = True
    replay = []

    def replay_layer_forward(*, input_embeds, positions, **kwargs):
        assert positions is batch.mrope_positions
        assert input_embeds is batch.input_embeds
        replay.append(True)
        return first, [last]

    backbone.forward = replay_layer_forward
    out, taps = tower.forward(None, None, ids, pos, batch)
    torch.testing.assert_close((out, taps), (first @ embeddings.T, [last]))
    assert replay == [True] and not batch.cache


@pytest.mark.parametrize("rows", [1, 7, 28])
def test_draft_matches_loaded_model(rows):
    from sglang.srt.models.dspark_minimax import DSparkMiniMaxDraftModel

    from sgl_amd_mono.minimax_m31.serving.forward import DraftForward

    # Exercise the real draft call convention without allocating the checkpoint.
    class Draft(DSparkMiniMaxDraftModel):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.layers = [self.layer] * 5
            self.norm = lambda hidden: hidden + 1

        def layer(self, positions, hidden, batch):
            return batch.residual_stream.write(hidden + positions[:, None])

        def forward_embed(self, ids):
            return ids[:, None].float() * 2

    draft = Draft()
    built = DraftForward(draft, None, None)
    ids = torch.arange(rows)
    pos = ids + 2
    for embeds in (None, torch.zeros(rows, 1)):
        a, b = SimpleNamespace(), SimpleNamespace()
        expected = draft(ids, pos, a, embeds)
        actual = built.forward(None, None, ids, pos, b, embeds)
        torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
        assert actual.next_token_logits is expected.next_token_logits is None
        assert a.residual_stream is b.residual_stream is None
