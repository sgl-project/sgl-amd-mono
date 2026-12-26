# SPDX-License-Identifier: Apache-2.0
"""The span hosts of two requests a step (``gfx950/t2/``) on CPU: each key the glue makes at that batch built
through the glue's own ``host_build``, prepared on a layer's state by SGLang's names with the served shapes, and
run with its launch replaced by a recorder -- every kernel parameter bound, the outputs the glue reads given, and
no tensor read that the guard's table does not hold. What the template does not build (the model's first layer,
a post launch with the next layer's pre, a timeline build) it refuses, and says so to the glue.

No GPU, nothing compiled; skipped without FlyDSL (and, as the span stack test, not collected without AITER)."""

from types import SimpleNamespace as NS

import pytest

pytest.importorskip("flydsl")

import test_deepseek_v4_span_stack as STK  # noqa: E402
import torch  # noqa: E402

from sgl_amd_mono.deepseek_v4 import layer_launch as ll  # noqa: E402
from sgl_amd_mono.deepseek_v4 import span_host as SH  # noqa: E402
from sgl_amd_mono.deepseek_v4.gfx950.t2 import layer_host as t2  # noqa: E402

ROWS = 2 * ll.TOKENS


def keys():
    """The keys ``layer_launch.build`` makes at two requests: each span of a layer's form by compress ratio and
    routing (no first layer: the template builds none)."""
    return [
        ll.SpanKey(batch=2, preset=preset, ratio=ratio, hash_route=hr)
        for preset in ll.FORM
        for ratio in (128, 4)
        for hr in (False, True)
    ]


@pytest.fixture(scope="module")
def built():
    """Every key built once, in one order, as ``layer_launch.build`` builds them before any attach."""
    SH.reset()
    t2.reset()
    out = {key: ll.host_build(key) for key in keys()}
    yield out
    SH.reset()
    t2.reset()


def test_the_glue_takes_two_requests_from_the_template_of_two_requests():
    assert ll.TEMPLATE_OF == {1: "t1", 2: "t2"} and ll._template(2) is t2
    # what a template does not build: the glue's table is what the templates' modules say
    for batch, name in ll.TEMPLATE_OF.items():
        module = ll._template(batch)
        assert (name in ll.NO_FIRST_LAYER) is (not getattr(module, "FIRST_LAYER", True))
        assert (name in ll.NO_NEXT_PRE) is (not getattr(module, "NEXT_PRE", False))
    assert t2.FIRST_LAYER is False and not getattr(t2, "NEXT_PRE", False)
    for kw, why in (
        (dict(preset="pre", ratio=128, hash_route=True, first=True), "first layer"),
        (
            dict(preset="post", ratio=4, next_pre=True, next_ratio=128),
            "next layer's pre",
        ),
        (dict(preset="pre", ratio=4, timeline=True), "timeline"),
        (dict(preset="post", ratio=4, timeline=True), "timeline"),
    ):
        with pytest.raises(NotImplementedError, match=why):
            ll.host_build(ll.SpanKey(batch=2, **kw))
    # and another row count is not this template's
    with pytest.raises(NotImplementedError, match="14 rows, not 7"):
        t2.build(ll.SpanKey(batch=1, preset="pre", ratio=4))
    # nor another TP size: its launches are built for 8 ranks
    for preset in ("pre", "post"):
        with pytest.raises(NotImplementedError, match="for TP8, not TP4"):
            t2.build(ll.SpanKey(batch=2, preset=preset, ratio=4, tp=4))
    # the template's own refusals, asked directly (above, the glue's table answers before the template is asked)
    for kw, why in (
        (
            dict(preset="post", ratio=4, next_pre=True, next_ratio=128),
            "next layer's pre",
        ),
        (dict(preset="pre", ratio=4, timeline=True), "timeline"),
        (dict(preset="pre", ratio=128, first=True), "first layer"),
        (dict(preset="mid", ratio=4), "no mid launch"),
    ):
        with pytest.raises(NotImplementedError, match=why):
            t2.build(ll.SpanKey(batch=2, **kw))


def test_each_batch_has_its_templates_draft_kernels_and_markov_block():
    """One request a step and two have a template each -- for the layer's launches, the draft's host and the
    sampled Markov block alike -- and a template's kernels are its own (another symbol)."""
    import importlib

    from sgl_amd_mono.deepseek_v4 import draft, draft_sampler

    assert ll.TEMPLATE_OF == draft.TEMPLATE_OF == draft_sampler.TEMPLATE_OF
    assert draft_sampler.BMAX == 2
    g = "sgl_amd_mono.deepseek_v4.gfx950"
    for batch, name in ll.TEMPLATE_OF.items():
        host = importlib.import_module(draft.HOST_MODULE.format(template=name))
        assert host.ROWS == 6 * batch and callable(host.build)
        markov = draft_sampler._markov(name)
        assert markov is importlib.import_module(f"{g}.{name}.draft_markov")
        assert callable(markov.MarkovRunner)
    sources = {
        name: importlib.import_module(f"{g}.{name}.draft_markov").__file__
        for name in ("t1", "t2")
    }
    one, two = (open(sources[name]).read() for name in ("t1", "t2"))
    assert 'kernel_symbol("dsv4_draft_markov", ' in one
    assert 'kernel_symbol("dsv4_draft_markov_t2", ' in two


def _meta(key, layer=5):
    return {
        "layer": layer,
        "rank": 0,
        "ratio": key.ratio,
        "hash_route": key.hash_route,
        "first": key.first,
    }


@pytest.mark.parametrize("key", keys(), ids=STK._name)
def test_a_span_of_two_requests_is_built_bound_and_gives_what_the_glue_reads(
    built, key
):
    host = built[key]
    assert host.family == (key.span, 2, False) and host.built.name
    handle = host.prepare(STK.layer_state(key.ratio), _meta(key))
    ins, pools = STK.step(key)
    assert int(ins["in.input_ids"].shape[0]) == ROWS
    if key.preset == "pre":
        # the glue's span host over the template's own assembler: the launch replaced by a recorder
        assert type(host) is SH.SpanHost and host.built.name.startswith("dsv4_t2_pre_")
        host.state = NS(
            runtime_args=lambda: {k: 1 for k in STK.RUNTIME_ARGS},
            errors=lambda: [0, 0, 0],
        )
        rec = STK.Recorder(host.built)
        host.built = rec
        try:
            outs = host.run(key.preset, handle, ins, pools)
        finally:
            host.built = rec._b
        assert rec.values is not None and set(host.built.params) <= set(rec.values)
    else:
        # the post launch written by hand: its positional arguments recorded
        assert type(host) is t2.PostHost
        seen = []
        z = torch.zeros(4, dtype=torch.int32)
        host.rt, launch = NS(epoch=z, scratch=z, sym=1, peers=2, rank=0), host.launch
        host.launch = lambda *args, stream=None: seen.append(args)
        try:
            outs = host.run(key.preset, handle, ins, pools)
        finally:
            host.rt, host.launch = None, launch
        (args,) = seen
        # launch(epoch, scratch, sym, peers, rank, ...): 33 arguments, every address set but the one a routing
        # does not have (the gate's bias on a layer routed by the token id, the id table on one routed by its gate)
        assert len(args) == 33 and all(isinstance(a, int) for a in args)
        zero = [i for i, a in enumerate(args) if a == 0 and i != 4]
        assert zero == ([23] if key.hash_route else [24]), zero
        # the layer's own tensors are read in place
        state = STK.layer_state(key.ratio)
        handle2 = host.prepare(state, _meta(key))
        own = {t.data_ptr() for t in state.values() if isinstance(t, torch.Tensor)}
        assert handle2.static["w13"] in own and handle2.static["woa"] in own
    missing = STK.expected_outs(key) - set(outs)
    assert not missing, f"{STK._name(key)}: no {sorted(missing)}"
    for name in STK.expected_outs(key):
        assert int(outs[name].shape[0]) == ROWS or name.startswith(("pool", "idx")), (
            name
        )


@pytest.mark.parametrize("key", keys(), ids=STK._name)
def test_a_launch_of_two_requests_reads_no_tensor_the_guard_does_not_hold(built, key):
    """``layer_state``'s table is the layout of the tensors the launches read in place, and the spec takes the
    span launches only for a model whose tensors are in it: the two-request launches read none outside it."""
    used = STK._used(built[key], key)
    assert used and not used - set(STK._table()), sorted(used - set(STK._table()))


def test_the_pre_binders_of_two_requests_are_of_the_groups_and_layers_it_builds(built):
    """The template has the compressor's two groups and no launch of the model's first layer: a binder for each
    of its five pre groups, and boundary A takes no step without the residual of a layer before."""
    from sgl_amd_mono.deepseek_v4.gfx950.t2 import binders

    assert set(binders.BINDERS) == {"bnda", "fronta", "frontb", "compp", "compt"}
    key = ll.SpanKey(batch=2, preset="pre", ratio=4)
    ins, pools = STK.step(key)
    bnda = binders.BINDERS["bnda"]
    assert set(bnda.step(key, ins, pools, {})) == {"x", "res_in", "post_in", "comb_in"}
    ins["in.prev_residual"] = None  # as the first layer's step
    with pytest.raises(ValueError, match="boundary A without the previous layer's"):
        bnda.step(key, ins, pools, {})
    # through the host it is raised before any launch. The glue takes a launch that raises at its first-step
    # check as a disagreement: the layer keeps SGLang's own forward and the log says why
    # (test_deepseek_v4_layer_launch.py: test_a_failing_launch_is_a_disagreement)
    host = built[key]
    handle = host.prepare(STK.layer_state(key.ratio), _meta(key))
    host.state = NS(
        runtime_args=lambda: {k: 1 for k in STK.RUNTIME_ARGS},
        errors=lambda: [0, 0, 0],
    )
    rec = STK.Recorder(host.built)
    host.built = rec
    try:
        with pytest.raises(ValueError, match="pre binder: boundary A without"):
            host.run(key.preset, handle, ins, pools)
    finally:
        host.built = rec._b
    assert rec.values is None


def test_the_post_launchs_copies_are_held_for_the_build():
    """A tensor the post launch reads in another precision is a copy its host makes at prepare: the handle
    holds it, by the argument that reads it, so that the glue registers it with the build."""
    key = ll.SpanKey(batch=2, preset="post", ratio=4)
    host = t2.PostHost(key)
    state = STK.layer_state(key.ratio)
    state["post_attention_layernorm.weight"] = state[
        "post_attention_layernorm.weight"
    ].float()
    handle = host.prepare(state, _meta(key))
    copies, seen = {}, set()
    kept = ll.keep_copies(copies, 5, state, [handle], seen)
    assert list(copies) == [(ll.COPY, 5, "norm_w")] and kept == 7168 * 2
    assert copies[ll.COPY, 5, "norm_w"].dtype == torch.bfloat16
