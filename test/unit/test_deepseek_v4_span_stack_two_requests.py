# SPDX-License-Identifier: Apache-2.0
"""The span hosts of two requests a step (``gfx950/span/`` at 14 rows) on CPU: each key the glue makes at that
batch built through the glue's own ``host_build``, prepared on a layer's state by SGLang's names with the served
shapes, and run with its launch replaced by a recorder -- every kernel parameter bound, the outputs the glue reads
given, and no tensor read that the guard's table does not hold. What the template does not build at that row
count (the model's first layer, a post launch with the next layer's pre, a timeline build) it refuses, and says
so to the glue ahead of any build. One template serves both row counts: a launch of one holds nothing of the
other's.

No GPU, nothing compiled; skipped without FlyDSL (the template's kernel modules need AITER as well)."""

import re
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("flydsl")

import test_deepseek_v4_span_stack as STK  # noqa: E402
import torch  # noqa: E402

from sgl_amd_mono.deepseek_v4 import layer_launch as ll  # noqa: E402
from sgl_amd_mono.deepseek_v4 import span_host as SH  # noqa: E402
from sgl_amd_mono.deepseek_v4.gfx950.span import layer_host, post_host  # noqa: E402
from sgl_amd_mono.deepseek_v4.gfx950.span.widths import BATCHES, wide  # noqa: E402

ROWS = 2 * ll.TOKENS
# the groups of a ``pre`` launch at 14 rows (at 7 a CSA layer's has ``frontc`` after them)
PRE_GROUPS = {"bnda", "fronta", "frontb", "compp", "compt"}


def keys():
    """The keys ``layer_launch.build`` makes at two requests: each span of a layer's form by compress ratio and
    routing (no first layer: none is built at 14 rows)."""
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
    post_host.reset()
    out = {key: ll.host_build(key) for key in keys()}
    yield out
    SH.reset()
    post_host.reset()


def test_the_glue_takes_two_requests_from_the_span_template_at_14_rows():
    assert ll.BATCHES == (1, 2) and ll._host_module() is layer_host
    # what a row count does not build by design the host module says ahead of any build (the glue's build asks
    # it and makes no such key: test_deepseek_v4_layer_launch.py); a key that asks for it all the same is refused
    for batch, does in ((1, True), (2, False)):
        rows = batch * ll.TOKENS
        assert wide(rows) is not does
        assert layer_host.builds_first_layer(rows) is does
        assert layer_host.builds_next_pre(rows) is does
        assert layer_host.builds_timeline(rows) is does
    for kw, why in (
        (dict(preset="pre", ratio=128, hash_route=True, first=True), "first layer"),
        (
            dict(preset="post", ratio=4, next_pre=True, next_ratio=128),
            "next layer's pre",
        ),
        (dict(preset="pre", ratio=4, timeline=True), "timeline"),
        (dict(preset="post", ratio=4, timeline=True), "timeline"),
    ):
        with pytest.raises(NotImplementedError, match=f"{why}.* at 14 rows"):
            ll.host_build(ll.SpanKey(batch=2, **kw))
    # above 7 rows the template builds 14 and no other count
    with pytest.raises(NotImplementedError, match="14 rows, not 21"):
        layer_host.build(ll.SpanKey(batch=3, preset="pre", ratio=4))
    # nor another TP size: the launches of 14 rows are built for 8 ranks
    for preset in ("pre", "post"):
        with pytest.raises(NotImplementedError, match="for TP8, not TP4"):
            layer_host.build(ll.SpanKey(batch=2, preset=preset, ratio=4, tp=4))
    # the host module's own refusals, asked directly (above, of a post launch with the next layer's pre, the
    # glue answers from what the module says before its build is asked)
    for kw, why in (
        (
            dict(preset="post", ratio=4, next_pre=True, next_ratio=128),
            "next layer's pre",
        ),
        (dict(preset="pre", ratio=4, timeline=True), "timeline"),
        (dict(preset="pre", ratio=128, first=True), "first layer"),
        (dict(preset="mid", ratio=4), "no mid launch"),
    ):
        with pytest.raises(NotImplementedError, match=f"{why}.* at 14 rows"):
            layer_host.build(ll.SpanKey(batch=2, **kw))


def test_each_batch_has_its_own_draft_host_and_markov_kernel_from_one_module():
    """One request a step and two are served from the same modules -- the layer's launches, the draft's host
    and the sampled Markov block alike --, each batch by a host and a kernel of its own (another symbol: the
    batch is in it)."""
    import importlib

    from sgl_amd_mono.deepseek_v4 import draft, draft_sampler

    g = "sgl_amd_mono.deepseek_v4.gfx950.span"
    host = draft._host_module()
    assert host is importlib.import_module(f"{g}.draft_host") and callable(host.build)
    # the request counts are said once, by the template (``widths.BATCHES``): the glue's modules and the
    # draft's host build for what it says
    assert BATCHES == (1, 2)
    for module in (ll, draft, draft_sampler, host):
        assert module.BATCHES == BATCHES
    # a step's rows: its requests' 7 verify rows, and their draft blocks of 6
    assert ll.STEP_WIDTHS == tuple(batch * ll.TOKENS for batch in BATCHES)
    assert host.ROWS == draft.ROWS == 6
    assert draft.STEP_WIDTHS == tuple(batch * host.ROWS for batch in BATCHES)
    markov = draft_sampler._markov()
    assert markov is importlib.import_module(f"{g}.draft_markov")
    assert callable(markov.MarkovRunner)
    with open(markov.__file__) as source:
        assert 'kernel_symbol("dsv4_draft_markov", b=b, ' in source.read()


def test_a_row_counts_launches_hold_nothing_of_the_other_row_counts(built):
    """One template, one registry of groups and one of binders for both row counts: the arrangement follows
    ``widths.wide`` (up to 7 rows both launches assembled; above, ``post`` written by hand), a launch has the
    groups of its own row count alone, the kernels carry their rows in their names and no family holds both.
    Whichever row count is built first, a launch comes out the same."""
    one, again = {}, {}
    try:
        for preset in ll.FORM:
            for ratio in (128, 4):
                key = ll.SpanKey(batch=1, preset=preset, ratio=ratio)
                one[key] = ll.host_build(key)
        for key in keys():
            if key.preset == "pre":
                again[key] = ll.host_build(key)
        assert not wide(ll.TOKENS) and wide(ROWS)
        for hosts, rows in ((one, ll.TOKENS), (built, ROWS)):
            for key, host in hosts.items():
                assert key.rows == rows
                assembled = key.preset == "pre" or not wide(rows)
                kind = SH.SpanHost if assembled else post_host.PostHost
                assert type(host) is kind, (key, type(host))
                name = host.built.name
                if assembled:
                    # the one registry of binders, a binder a group for every row count
                    assert host.binders is SH.BINDERS
                    assert re.fullmatch(
                        rf"dsv4_span_{key.preset}_s{rows}_[0-9a-f]{{8}}", name
                    ), name
                else:
                    assert re.fullmatch(rf"dsv4_span_post2_s{rows}_h[01]_b[01]", name)
        # ``frontc`` is a group of 7 rows' CSA layers alone: its factory gives 14 rows none, and its binder,
        # in the registry beside the others, binds nothing there
        groups = {
            (key.rows, key.ratio): {g.name for g in host.groups}
            for hosts in (one, built)
            for key, host in hosts.items()
            if key.preset == "pre"
        }
        assert groups == {
            (7, 128): PRE_GROUPS,
            (7, 4): PRE_GROUPS | {"frontc"},
            (14, 128): PRE_GROUPS,
            (14, 4): PRE_GROUPS,
        }
        assert PRE_GROUPS | {"frontc"} <= set(SH.BINDERS)
        # no kernel name and no family (a family's hosts share one runtime state) at both row counts
        names = [{h.built.name for h in hosts.values()} for hosts in (one, built)]
        assert not names[0] & names[1]
        families = [{h.family for h in hosts.values()} for hosts in (one, built)]
        assert not families[0] & families[1]
        assert {batch for _, batch, _ in families[0]} == {1}
        assert {batch for _, batch, _ in families[1]} == {2}
        # a launch of 14 rows built once more, with every group module of 7 rows registered by now, is the
        # kernel it was (its name digests its plan and its sources)
        for key, host in again.items():
            assert host.built.name == built[key].built.name
            assert host.built.params == built[key].built.params
    finally:
        # the hosts built here leave their families as the fixture made them
        for host in (*one.values(), *again.values()):
            getattr(host, "drop", lambda: None)()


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
        # the glue's span host over the template's assembler: the launch replaced by a recorder
        assert type(host) is SH.SpanHost
        assert host.built.name.startswith("dsv4_span_pre_s14_")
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
        assert type(host) is post_host.PostHost
        assert host.built.name.startswith("dsv4_span_post2_s14_")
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
    """At 14 rows ``pre`` has the compressor's two groups and no launch of the model's first layer: a binder for
    each of its five groups in the registry, and boundary A takes no step without the residual of a layer
    before."""
    pre = [host for key, host in built.items() if key.preset == "pre"]
    assert pre and all({g.name for g in host.groups} == PRE_GROUPS for host in pre)
    assert all(host.binders is SH.BINDERS for host in pre)
    assert PRE_GROUPS <= set(SH.BINDERS)
    key = ll.SpanKey(batch=2, preset="pre", ratio=4)
    ins, pools = STK.step(key)
    bnda = SH.BINDERS["bnda"]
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
    host = post_host.PostHost(key)
    state = STK.layer_state(key.ratio)
    state["post_attention_layernorm.weight"] = state[
        "post_attention_layernorm.weight"
    ].float()
    handle = host.prepare(state, _meta(key))
    copies, seen = {}, set()
    kept = ll.keep_copies(copies, 5, state, [handle], seen)
    assert list(copies) == [(ll.COPY, 5, "norm_w")] and kept == 7168 * 2
    assert copies[ll.COPY, 5, "norm_w"].dtype == torch.bfloat16
