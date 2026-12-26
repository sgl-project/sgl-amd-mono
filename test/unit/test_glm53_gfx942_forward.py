# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3's routed step on gfx942 (``sgl_amd_mono/glm53/mixed.py``), on CPU with
stand-in launches and stand-in SGLang layers. Where only the layers that reuse a
top-k are launches: which layer runs where, what is settled and handed over at each
change of side, the keys a run of launches attends, what the tail and the logits
processor get, the width a step of 1 to 16 rows runs at, and what check mode compares:
each launch layer with SGLang's layer on the launch's input rows and the run's top-k,
no layer SGLang runs. Where every layer is a launch: one run from the step's tokens
(SGLang's embedding is not run) or, where layer 0 is a dense launch, from SGLang's
embedding rows, no layer of SGLang's, the keys the layers that run their indexer
select, and check mode's reference of every layer. Check mode reads FP8 as gfx942's
launches write it. The step tables run under Triton's interpreter."""

import contextlib
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import triton_interpreter
from test_glm53_spec import _Epochs, _Head, _Lm, _Processor, _Rt, registry

from sgl_amd_mono.glm53 import check, mixed
from sgl_amd_mono.glm53 import spec as glm53

# the layers SGLang runs: the dense layers, then every fourth layer from 6
SGLANG = [0, 1, 2] + list(range(6, 78, 4))
LAUNCHED = [i for i in range(78) if i not in SGLANG]
# the launch widths gfx942 builds
WIDTHS = (2, 4, 8, 12, 16)


class _Launch:
    """A layer's launch: records its input rows and the keys its step holds, and
    returns the rows plus one."""

    def __init__(self, i, events, rt):
        self.i, self.events, self.rt = i, events, rt

    def launch(self, h, caches, cos, sin, step):
        ptr = step.indptr.tolist()
        self.events.append(
            ("launch", self.i, h.float().clone(), ptr, step.topk[: ptr[-1]].tolist())
        )
        return (h.float() + 1).bfloat16()


def _seed(i, rows):
    """SGLang's top-k of layer i: row r keeps 3 + r keys, then -1."""
    topk = torch.full((rows, glm53.TOPK), -1, dtype=torch.int32)
    for r in range(rows):
        topk[r, : 3 + r] = 1000 * i + 10 * r + torch.arange(3 + r, dtype=torch.int32)
    return topk


def _mixed_step(rows, checking=False, before=0):
    """A step of ``rows`` rows; ``before``: after a step of that many rows on the
    same object, whose events are dropped."""
    import sglang.srt.model_executor.forward_context as forward_context

    from sgl_amd_mono.glm53.gfx942.config import HIDDEN

    events, boundary, grads = [], [], set()

    def layer_fn(i):
        def call(positions, hidden, fb, zero, gemm_zero, scaling, **kw):
            # the layer before a run of launches hands its top-k on; 0 and 1 do not
            topk = _seed(i, hidden.shape[0]) if i + 1 in LAUNCHED else None
            events.append(("sglang", i, hidden.float().clone(), kw))
            grads.add(torch.is_grad_enabled())
            return (hidden.float() + 1).bfloat16(), topk

        return call

    model = SimpleNamespace(
        embed_tokens=lambda ids: ids.float()[:, None].expand(-1, HIDDEN).bfloat16(),
        layers=[layer_fn(i) for i in range(78)],
        next_full_attention_layer_id={i: i + 100 for i in range(78)},
        gemm_output_zero_allocator_size=0,
    )

    def fold(hidden, fb):
        events.append(("fold", hidden.float().clone()))
        return hidden

    def set_written(hidden, fb):
        events.append(("set_written", hidden.float().clone()))
        return hidden

    class Share:
        def __init__(self, fb, topk):
            self.topk_indices = topk

        def update(self, topk):
            self.topk_indices = topk

    batch = SimpleNamespace(
        start=lambda fb: boundary.append("start"),
        clear=lambda fb: boundary.append("clear"),
        fold=fold,
        set_written=set_written,
    )
    ctx = SimpleNamespace(maybe_input_scattered=lambda fb: contextlib.nullcontext())
    backend = SimpleNamespace(forward_metadata=SimpleNamespace(real_page_table=None))
    runtimes = {(w, k): _Rt() for w in WIDTHS for k in ("shared", "head")}
    epochs = {w: _Epochs() for w in WIDTHS}
    layers = {}
    for i in LAUNCHED:
        layers[i] = glm53._Layer(i, None, SimpleNamespace(index=None, dense=False))
        for w in WIDTHS:
            layers[i].ops[w] = _Launch(i, events, runtimes[w, "shared"])
    lm = _Lm()
    lm.model, lm.lm_head = model, "lm_head"
    lm.logits_processor = _Processor()
    built = mixed.MixedBuilt(
        lm,
        layers,
        runtimes,
        {w: _Head(events) for w in WIDTHS},
        None,
        None,
        "cpu",
        context_len=202752,
        epochs=epochs,
    )
    built.check_layers = checking

    # check mode's calls, in the order of the launches they surround
    def reference(L, positions, h_in, fb, S, prev, **kw):
        events.append(("reference", L.i, h_in.float().clone(), prev))
        return {"topk": None}

    def compare(L, ref, streams, positions, fb, S, *, step, scores, runtime):
        # the runtime it is handed: the one of the launch at the step's width
        its = runtime is L.ops[min(w for w in WIDTHS if w >= S)].rt
        events.append(("compare", L.i, streams.float().clone(), scores, its))

    def tail(lm, x, logits, normed):
        events.append(("tail", None, x.float().clone()))

    def not_on_gfx942(*args, **kw):
        raise AssertionError("no launch runs an indexer or a dense MLP in this step")

    stand_ins = {
        "sglang.srt.layers.layer_boundary": SimpleNamespace(
            get_attn_tp_context=lambda: ctx
        ),
        "sglang.srt.layers.layer_boundary.residual.batch": batch,
        "sglang.srt.layers.attention.index_topk_share": SimpleNamespace(
            IndexTopKShareState=Share
        ),
        "sglang.srt.utils.common": SimpleNamespace(
            BumpAllocator=lambda **kw: ("zeros", kw["buffer_size"])
        ),
    }
    with (
        mock.patch.dict(sys.modules, stand_ins),
        mock.patch.object(forward_context, "get_attn_backend", lambda: backend),
        mock.patch.object(
            glm53._Built, "_bind", staticmethod(lambda L, kv_dtype: None)
        ),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False),
        mock.patch.object(check, "reference", reference),
        mock.patch.object(check, "compare", compare),
        mock.patch.object(check, "tail", tail),
        mock.patch.object(check, "dense", not_on_gfx942),
        mock.patch.object(check, "launch_scores", not_on_gfx942),
    ):
        out = None
        for n in filter(None, (before, rows)):
            events.clear()
            boundary.clear()
            backend.forward_metadata.real_page_table = torch.zeros(n, 4)
            key = registry.ShapeKey(
                forward_mode="decode", batch_size=n, tokens_per_request=1
            )
            fb = SimpleNamespace(out_cache_loc=torch.arange(300, 300 + n))
            out = built.forward(
                registry.Plan(key=key),
                torch.arange(11, 11 + n),
                torch.arange(42, 42 + n),
                fb,
            )
    S = rows
    where = [(e[0], e[1]) for e in events if e[0] in ("sglang", "launch")]
    launches = {e[1]: e for e in events if e[0] == "launch"}
    sglang = {e[1]: e for e in events if e[0] == "sglang"}
    kinds = [e[0] for e in events]
    refs = {e[1]: e for e in events if e[0] == "reference"}
    compared = {e[1]: e for e in events if e[0] == "compare"}
    tails = [e[2] for e in events if e[0] == "tail"]
    # SGLang's top-k that opened each launch layer's run, and what check mode saw
    opened = {i: sglang[max(j for j in SGLANG if j < i)][1] for i in LAUNCHED}
    return {
        "checked": [
            [e[0], e[1] if isinstance(e[1], int) else None]
            for e in events
            if e[0] in ("sglang", "reference", "launch", "compare", "tail", "head")
        ],
        "reference_in": all(torch.equal(refs[i][2], launches[i][2][:S]) for i in refs),
        "reference_topk": all(
            torch.equal(refs[i][3], _seed(opened[i], rows)) for i in refs
        ),
        "compared_out": all(
            torch.equal(compared[i][2], launches[i][2][:S] + 1) for i in compared
        ),
        "scores": sorted({str(e[3]) for e in compared.values()}),
        "compared_rt": all(e[4] for e in compared.values()),
        "tail_checked": [t[:, 0].tolist() for t in tails],
        "width_rows": len(launches[3][2]),
        "grad": sorted(grads),
        "where": [[k, i] for k, i in where],
        "kinds_around_layer_3": kinds[
            kinds.index("fold") - 1 : kinds.index("fold") + 3
        ],
        "folds": kinds.count("fold"),
        "set_written": kinds.count("set_written"),
        # the stream: the token id plus one a layer, whichever side ran it
        "first_launch_in": launches[3][2][:, 0].tolist(),
        "pad_rows_zero": not launches[3][2][S:].any().item(),
        "sglang_6_in": sglang[6][2][:, 0].tolist(),
        "tail_in": next(e for e in events if e[0] == "head")[1][:S, 0].tolist(),
        # the keys of the runs after layers 2 and 6, as the three launches see them
        "ptr_3": launches[3][3],
        "keys_3": launches[3][4],
        "same_in_run": launches[4][3:] == launches[3][3:] == launches[5][3:],
        "keys_7": launches[7][4][:3],
        # what SGLang's layers are called with
        "prev_topk_of_6": sglang[6][3]["prev_topk_indices"][0, :3].tolist(),
        "prev_topk_of_1": sglang[1][3]["prev_topk_indices"],
        "next_full_of_6": sglang[6][3]["next_full_attention_layer_id"],
        "out": out.tolist(),
        "hidden_shape": list(lm.logits_processor.hidden.shape),
        "cleared": built._logits is None and boundary == ["start", "clear"],
        "epochs": {w: e.steps for w, e in epochs.items()},
        "HIDDEN": HIDDEN,
    }


def _interpreted_one_row():
    return _mixed_step(1)


def _interpreted_two_rows():
    return _mixed_step(2)


def _interpreted_rows(rows):
    return _mixed_step(rows)


def _interpreted_checked(rows):
    return _mixed_step(rows, checking=True)


def _interpreted_rows_after(rows, before):
    return _mixed_step(rows, before=before)


def _expected_where():
    return [["sglang" if i in SGLANG else "launch", i] for i in range(78)]


def test_one_row_runs_at_width_2_with_a_pad_row():
    r = triton_interpreter.run(__file__, "_interpreted_one_row")
    assert r["where"] == _expected_where()
    # a run of launches opens with: SGLang's layer, fold, the three launches
    assert r["kinds_around_layer_3"] == ["sglang", "fold", "launch", "launch"]
    # 19 runs: each takes the settled rows once; 18 of them hand back to SGLang
    assert r["folds"] == 19 and r["set_written"] == 18
    # layer 3 gets the stream after layers 0 to 2, and a zero pad row
    assert r["first_launch_in"] == [11 + 3, 0]
    assert r["sglang_6_in"] == [11 + 6]
    assert r["tail_in"] == [11 + 78]
    # row 0 attends the 3 keys SGLang's layer 2 selected; the pad row none
    assert r["ptr_3"] == [0, 3, 3] and r["keys_3"] == [2000, 2001, 2002]
    assert r["same_in_run"]
    assert r["keys_7"] == [6000, 6001, 6002]
    # SGLang's layers get what DeepseekV2Model.forward gives them, without gradients
    # as under DeepseekV2ForCausalLM.forward
    assert r["grad"] == [False]
    assert r["prev_topk_of_6"] == [2000, 2001, 2002]
    assert r["prev_topk_of_1"] is None and r["next_full_of_6"] == 106
    assert r["out"] == [[89.0, 178.0]]
    assert r["hidden_shape"] == [1, r["HIDDEN"]] and r["cleared"]
    assert r["epochs"] == {"2": 1, "4": 0, "8": 0, "12": 0, "16": 0}


def test_two_rows_take_the_settled_rows_as_they_are():
    r = triton_interpreter.run(__file__, "_interpreted_two_rows")
    assert r["where"] == _expected_where()
    assert r["folds"] == 19 and r["set_written"] == 18
    assert r["first_launch_in"] == [11 + 3, 12 + 3]
    assert r["sglang_6_in"] == [11 + 6, 12 + 6]
    # row 0 keeps 3 keys and row 1 keeps 4, packed one after the other
    assert r["ptr_3"] == [0, 3, 7]
    assert r["keys_3"] == [2000, 2001, 2002, 2010, 2011, 2012, 2013]
    assert r["same_in_run"]
    assert r["tail_in"] == [11 + 78, 12 + 78]
    assert r["epochs"] == {"2": 1, "4": 0, "8": 0, "12": 0, "16": 0}


@pytest.mark.parametrize(
    "rows, width", [(3, 4), (5, 8), (8, 8), (9, 12), (12, 12), (13, 16), (16, 16)]
)
def test_a_step_of_up_to_16_rows_runs_at_the_next_width(rows, width):
    r = triton_interpreter.run(__file__, "_interpreted_rows", rows)
    assert r["where"] == _expected_where()
    assert r["folds"] == 19 and r["set_written"] == 18
    # the launches take the width's rows: the step's settled rows, then zero pad rows
    assert r["width_rows"] == width
    assert r["first_launch_in"] == [11 + 3 + s for s in range(rows)] + [0] * (
        width - rows
    )
    # row s keeps the 3 + s keys SGLang's layer 2 selected for it; a pad row none
    ends = [sum(3 + s for s in range(n)) for n in range(rows + 1)]
    assert r["ptr_3"] == ends + [ends[-1]] * (width - rows)
    assert r["keys_3"] == [2000 + 10 * s + k for s in range(rows) for k in range(3 + s)]
    assert r["same_in_run"]
    # SGLang's layers and the tail get the step's rows alone
    assert r["sglang_6_in"] == [11 + 6 + s for s in range(rows)]
    assert r["tail_in"] == [11 + 78 + s for s in range(rows)]
    assert r["hidden_shape"] == [rows, r["HIDDEN"]] and r["cleared"]
    assert r["epochs"] == {str(w): int(w == width) for w in WIDTHS}


def test_a_run_s_pad_rows_hold_nothing_of_an_earlier_step():
    # 7 rows, then 5 at the same width: rows 5 and 6 of the width's input held the
    # earlier step's rows, and are zero again in every run of the later one
    r = triton_interpreter.run(__file__, "_interpreted_rows_after", 5, 7)
    assert r["width_rows"] == 8
    assert r["epochs"] == {"2": 0, "4": 0, "8": 2, "12": 0, "16": 0}
    assert r["first_launch_in"] == [11 + 3 + s for s in range(5)] + [0] * 3
    assert r["pad_rows_zero"]
    assert r["tail_in"] == [11 + 78 + s for s in range(5)]


def test_check_mode_compares_each_launch_layer_with_sglangs_layer_on_its_input():
    rows = 3
    r = triton_interpreter.run(__file__, "_interpreted_checked", rows)
    # a layer SGLang runs is the reference itself: nothing is compared there. A
    # launch layer: SGLang's layer on its input, the launch, then their comparison
    want = []
    for i in range(78):
        if i in SGLANG:
            want.append(["sglang", i])
        else:
            want += [["reference", i], ["launch", i], ["compare", i]]
    assert r["checked"] == want + [["head", None], ["tail", None]]
    # the reference's input is the launch's step rows (no pad row), its top-k the one
    # SGLang's layer before the run handed over, which the run's launches attend
    assert r["reference_in"] and r["reference_topk"]
    # the launch's rows of the step are what is compared; no indexer scores
    assert r["compared_out"] and r["scores"] == ["None"]
    # with the launch's runtime: the scores a launch that splits its rows among the
    # ranks leaves on a rank are that rank's rows'
    assert r["compared_rt"]
    assert r["tail_checked"] == [[11 + 78 + s for s in range(rows)]]
    # the step is the one an unchecked forward runs
    plain = triton_interpreter.run(__file__, "_interpreted_rows", rows)
    for name in ("where", "folds", "set_written", "ptr_3", "keys_3", "out", "epochs"):
        assert r[name] == plain[name], name


# ------------------------------------------------------- every layer a launch
class _Selecting(_Launch):
    """A launch of a layer that runs its indexer: it also writes its selection, row
    r's keys 1000 i + 10 r + j, into the step's top-k."""

    def launch(self, h, caches, cos, sin, step):
        out = super().launch(h, caches, cos, sin, step)
        ptr = step.indptr.tolist()
        for r in range(len(ptr) - 1):
            n = ptr[r + 1] - ptr[r]
            step.topk[ptr[r] : ptr[r + 1]] = (
                1000 * self.i + 10 * r + torch.arange(n, dtype=torch.int32)
            )
        return out


class _FromTokens(_Selecting):
    """Layer 0's launch from the step's tokens: it takes their ids (int32 [width], -1
    a pad row) and returns each row's id plus one, as ``_Launch`` does of the
    embedding's rows."""

    def launch(self, ids, caches, cos, sin, step):
        from sgl_amd_mono.glm53.gfx942.config import HIDDEN

        assert ids.dtype == torch.int32 and ids.dim() == 1
        rows = ids.float()[:, None].expand(-1, HIDDEN).bfloat16()
        out = super().launch(rows, caches, cos, sin, step)
        # the event holds what the launch was handed: the ids
        kind, i, _, ptr, keys = self.events[-1]
        self.events[-1] = (kind, i, ids.float().clone(), ptr, keys)
        return out


def _full_step(rows, checking=False, before=0, tokens=False):
    """A step of ``rows`` rows; ``before``: after a step of that many rows on the
    same object, whose events are dropped; ``tokens``: layer 0 is a launch from the
    step's tokens (the ``embed`` kind), else a dense launch on SGLang's embedding
    rows."""
    import sglang.srt.model_executor.forward_context as forward_context

    from sgl_amd_mono.glm53.gfx942.config import HIDDEN

    events, boundary = [], []

    def no_layer(*args, **kw):
        raise AssertionError("no layer runs SGLang's forward")

    def embed_tokens(ids):
        # the step runs SGLang's embedding only where layer 0 does not start from the
        # tokens; check mode's reference of layer 0 runs it either way
        events.append(("embedding", None, ids.float().clone()))
        return ids.float()[:, None].expand(-1, HIDDEN).bfloat16()

    model = SimpleNamespace(
        embed_tokens=embed_tokens,
        layers=[no_layer] * 78,
        next_full_attention_layer_id={},
        gemm_output_zero_allocator_size=0,
    )

    def fold(hidden, fb):
        events.append(("fold", hidden.float().clone()))
        return hidden

    def no_allocator(**kw):
        raise AssertionError("SGLang's layers' allocators are not made")

    batch = SimpleNamespace(
        start=lambda fb: boundary.append("start"),
        clear=lambda fb: boundary.append("clear"),
        fold=fold,
        set_written=no_layer,
    )
    ctx = SimpleNamespace(maybe_input_scattered=lambda fb: contextlib.nullcontext())
    backend = SimpleNamespace(forward_metadata=SimpleNamespace(real_page_table=None))
    kinds = ("dense", "index", "shared", "head") + (("embed",) if tokens else ())
    runtimes = {(w, k): _Rt() for w in WIDTHS for k in kinds}
    epochs = {w: _Epochs() for w in WIDTHS}
    layers = {}
    for i in range(78):
        index = "table" if i in SGLANG else None
        kind = "dense" if i < 3 else "index" if index else "shared"
        if tokens and i == 0:
            kind = "embed"
        layers[i] = glm53._Layer(i, None, SimpleNamespace(index=index, dense=i < 3))
        for w in WIDTHS:
            op = _FromTokens if kind == "embed" else _Selecting if index else _Launch
            layers[i].ops[w] = op(i, events, runtimes[w, kind])
    lm = _Lm()
    lm.model, lm.lm_head = model, "lm_head"
    lm.logits_processor = _Processor()
    built = mixed.MixedBuilt(
        lm,
        layers,
        runtimes,
        {w: _Head(events) for w in WIDTHS},
        None,
        None,
        "cpu",
        context_len=202752,
        epochs=epochs,
    )
    built.check_layers = checking

    def reference(L, positions, h_in, fb, S, prev, **kw):
        events.append(("reference", L.i, h_in.float().clone(), prev))
        # SGLang's layer that runs its indexer hands its top-k on
        return {"topk": f"sglang's top-k of {L.i}" if L.w.index else None}

    def compare(L, ref, streams, positions, fb, S, *, step, scores, runtime):
        # the runtime it is handed: the one of the launch at the step's width
        its = runtime is L.ops[min(w for w in WIDTHS if w >= S)].rt
        events.append(("compare", L.i, streams.float().clone(), scores, its))

    def dense(L, op, ref, out, positions):
        events.append(("dense", L.i, (len(out), len(positions))))

    def tail(lm, x, logits, normed):
        events.append(("tail", None, x.float().clone()))

    stand_ins = {
        "sglang.srt.layers.layer_boundary": SimpleNamespace(
            get_attn_tp_context=lambda: ctx
        ),
        "sglang.srt.layers.layer_boundary.residual.batch": batch,
        "sglang.srt.layers.attention.index_topk_share": SimpleNamespace(
            IndexTopKShareState=lambda fb, topk: SimpleNamespace(topk_indices=topk)
        ),
        "sglang.srt.utils.common": SimpleNamespace(BumpAllocator=no_allocator),
    }
    with (
        mock.patch.dict(sys.modules, stand_ins),
        mock.patch.object(forward_context, "get_attn_backend", lambda: backend),
        mock.patch.object(
            glm53._Built, "_bind", staticmethod(lambda L, kv_dtype: None)
        ),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False),
        mock.patch.object(check, "reference", reference),
        mock.patch.object(check, "compare", compare),
        mock.patch.object(check, "tail", tail),
        mock.patch.object(check, "dense", dense),
        mock.patch.object(check, "launch_scores", lambda rt, S: f"scores of {S} rows"),
    ):
        out = None
        for n in filter(None, (before, rows)):
            events.clear()
            boundary.clear()
            backend.forward_metadata.real_page_table = torch.zeros(n, 4)
            key = registry.ShapeKey(
                forward_mode="decode", batch_size=n, tokens_per_request=1
            )
            fb = SimpleNamespace(out_cache_loc=torch.arange(300, 300 + n))
            out = built.forward(
                registry.Plan(key=key),
                torch.arange(11, 11 + n),
                torch.arange(42, 42 + n),
                fb,
            )
    S = rows
    launches = {e[1]: e for e in events if e[0] == "launch"}
    refs = {e[1]: e for e in events if e[0] == "reference"}
    compared = {e[1]: e for e in events if e[0] == "compare"}
    names = [e[0] for e in events]
    folded = [e[1][:, 0].tolist() for e in events if e[0] == "fold"]
    # layer 0's input: the embedding's rows (their first column), or the token ids
    first_in = launches[0][2] if tokens else launches[0][2][:, 0]
    # what a launch layer was handed, as rows: layer 0's ids stand for their rows
    rows_in = {i: e[2] for i, e in launches.items()}
    if tokens:
        rows_in[0] = launches[0][2][:, None].expand(-1, HIDDEN)
    return {
        "where": [[e[0], e[1]] for e in events if e[0] == "launch"],
        "checked": [
            [e[0], e[1] if isinstance(e[1], int) else None]
            for e in events
            if e[0] in ("reference", "launch", "compare", "dense", "tail", "head")
        ],
        "first": names[:2],
        "folds": names.count("fold"),
        "folded": folded[0] if folded else None,
        # SGLang's embedding: each call's token ids
        "embedded": [e[2].tolist() for e in events if e[0] == "embedding"],
        "width_rows": len(launches[0][2]),
        "layer_0_in": first_in.tolist(),
        "pad_rows_zero": not launches[0][2][S:].any().item(),
        "tail_in": next(e for e in events if e[0] == "head")[1][:S, 0].tolist(),
        # the keys: every row's own count, the keys the last selecting layer wrote
        "ptr": launches[0][3],
        "same_ptr": all(e[3] == launches[0][3] for e in launches.values()),
        "keys_3": launches[3][4],
        "keys_5": launches[5][4],
        "keys_7": launches[7][4][:3],
        "keys_77": launches[77][4][:3],
        "reference_in": all(torch.equal(refs[i][2], rows_in[i][:S]) for i in refs),
        # a layer that runs its indexer is referenced without a top-k; one that
        # reuses a top-k with the one SGLang's layer before it selected
        "reference_topk": {str(i): refs[i][3] for i in (0, 2, 3, 5, 6, 7, 77) if refs},
        "scores": {str(i): compared[i][3] for i in (0, 3, 6, 7) if compared},
        "compared_rt": all(e[4] for e in compared.values()),
        "compared_out": all(
            torch.equal(compared[i][2], rows_in[i][:S] + 1) for i in compared
        ),
        # each dense check's rows: of the launch's output, of the positions
        "dense_rows": [list(e[2]) for e in events if e[0] == "dense"],
        "out": out.tolist(),
        "hidden_shape": list(lm.logits_processor.hidden.shape),
        "cleared": built._logits is None and boundary == ["start", "clear"],
        "epochs": {w: e.steps for w, e in epochs.items()},
        "HIDDEN": HIDDEN,
    }


def _interpreted_full(rows):
    return _full_step(rows)


def _interpreted_full_checked(rows):
    return _full_step(rows, checking=True)


def _interpreted_full_after(rows, before):
    return _full_step(rows, before=before)


def _interpreted_tokens(rows):
    return _full_step(rows, tokens=True)


def _interpreted_tokens_checked(rows):
    return _full_step(rows, checking=True, tokens=True)


def _interpreted_tokens_after(rows, before):
    return _full_step(rows, before=before, tokens=True)


def _keys(layer, rows):
    """The keys ``_Selecting`` writes for layer ``layer``: 43 + r keys of row r (its
    position 42 + r, plus one)."""
    return [1000 * layer + 10 * r + j for r in range(rows) for j in range(43 + r)]


@pytest.mark.parametrize(
    "rows, width",
    [(1, 2), (2, 2), (3, 4), (8, 8), (9, 12), (12, 12), (13, 16), (16, 16)],
)
def test_every_layer_runs_as_a_launch_from_the_embedding_rows(rows, width):
    r = triton_interpreter.run(__file__, "_interpreted_full", rows)
    # one run: SGLang's embedding, settled, then the 78 launches and the tail
    assert r["where"] == [["launch", i] for i in range(78)]
    assert r["first"] == ["embedding", "fold"] and r["folds"] == 1
    assert r["embedded"] == [[11 + s for s in range(rows)]]
    assert r["folded"] == [11 + s for s in range(rows)]
    # layer 0 takes the width's rows: the embedding's, then zero pad rows
    assert r["width_rows"] == width
    assert r["layer_0_in"] == [11 + s for s in range(rows)] + [0] * (width - rows)
    assert r["tail_in"] == [11 + 78 + s for s in range(rows)]
    # every row has its own keys (its position + 1; none for a pad row) in every
    # launch, and a layer that reuses a top-k attends what the last layer that ran
    # its indexer selected
    ends = [sum(43 + s for s in range(n)) for n in range(rows + 1)]
    assert r["ptr"] == ends + [ends[-1]] * (width - rows) and r["same_ptr"]
    assert r["keys_3"] == _keys(2, rows) == r["keys_5"]
    assert r["keys_7"] == _keys(6, rows)[:3] and r["keys_77"] == _keys(74, rows)[:3]
    assert r["hidden_shape"] == [rows, r["HIDDEN"]] and r["cleared"]
    assert r["epochs"] == {str(w): int(w == width) for w in WIDTHS}


@pytest.mark.parametrize(
    "before, rows, width",
    [(7, 5, 8), (8, 5, 8), (11, 9, 12), (12, 9, 12), (15, 13, 16), (16, 13, 16)],
)
def test_layer_0_s_pad_rows_hold_nothing_of_an_earlier_step(before, rows, width):
    # an earlier step of more rows at the same width: where it filled the width the
    # launch took the embedding's own rows; where it did not, the rows it left in
    # the width's input are zero again
    r = triton_interpreter.run(__file__, "_interpreted_full_after", rows, before)
    assert r["width_rows"] == width
    assert r["epochs"] == {str(w): 2 * int(w == width) for w in WIDTHS}
    assert r["layer_0_in"] == [11 + s for s in range(rows)] + [0] * (width - rows)
    assert r["pad_rows_zero"]
    assert r["tail_in"] == [11 + 78 + s for s in range(rows)]


def test_check_mode_references_every_layer_when_every_layer_launches():
    rows = 3
    r = triton_interpreter.run(__file__, "_interpreted_full_checked", rows)
    want = []
    for i in range(78):
        want += [["reference", i], ["launch", i], ["compare", i]]
        if i < 3:
            want.append(["dense", i])
    assert r["checked"] == want + [["head", None], ["tail", None]]
    assert r["reference_in"] and r["compared_out"] and r["compared_rt"]
    # a dense check gets the step's rows, not the width's (here 3 of 4): what it
    # reports of a step of one row has a bound of its own
    assert r["dense_rows"] == [[rows, rows]] * 3
    # SGLang's layer that runs its indexer selects its own keys; one that reuses a
    # top-k gets the one SGLang's indexer layer before it selected
    assert r["reference_topk"] == {
        "0": None,
        "2": None,
        "3": "sglang's top-k of 2",
        "5": "sglang's top-k of 2",
        "6": None,
        "7": "sglang's top-k of 6",
        "77": "sglang's top-k of 74",
    }
    # the launch's index scores are compared on the layers that run the indexer
    assert r["scores"] == {
        "0": "scores of 3 rows",
        "3": None,
        "6": "scores of 3 rows",
        "7": None,
    }
    plain = triton_interpreter.run(__file__, "_interpreted_full", rows)
    for name in ("where", "folds", "ptr", "keys_3", "keys_7", "out", "epochs"):
        assert r[name] == plain[name], name


# ------------------------------------------- layer 0 from the step's tokens
@pytest.mark.parametrize(
    "rows, width",
    [(1, 2), (2, 2), (3, 4), (4, 4), (8, 8), (9, 12), (12, 12), (13, 16), (16, 16)],
)
def test_every_layer_runs_as_a_launch_from_the_step_s_tokens(rows, width):
    r = triton_interpreter.run(__file__, "_interpreted_tokens", rows)
    # one run of the 78 launches and the tail: SGLang's embedding is not run, and
    # there is nothing of SGLang's to settle
    assert r["where"] == [["launch", i] for i in range(78)]
    assert r["first"] == ["launch", "launch"]
    assert r["embedded"] == [] and r["folds"] == 0 and r["folded"] is None
    # layer 0 takes the width's token ids: the step's, then -1 for a pad row
    assert r["width_rows"] == width
    assert r["layer_0_in"] == [11 + s for s in range(rows)] + [-1] * (width - rows)
    assert r["tail_in"] == [11 + 78 + s for s in range(rows)]
    # the keys are the ones of a step from the embedding's rows, and so are the rows
    # the logits processor gets
    rows_step = triton_interpreter.run(__file__, "_interpreted_full", rows)
    for name in ("ptr", "same_ptr", "keys_3", "keys_5", "keys_7", "keys_77", "out"):
        assert r[name] == rows_step[name], name
    assert r["hidden_shape"] == [rows, r["HIDDEN"]] and r["cleared"]
    assert r["epochs"] == {str(w): int(w == width) for w in WIDTHS}


@pytest.mark.parametrize(
    "before, rows, width",
    [(7, 5, 8), (8, 5, 8), (11, 9, 12), (12, 9, 12), (15, 13, 16), (16, 13, 16)],
)
def test_layer_0_s_pad_ids_hold_nothing_of_an_earlier_step(before, rows, width):
    # an earlier step of more rows at the same width: the ids it left in the width's
    # rows are -1 again
    r = triton_interpreter.run(__file__, "_interpreted_tokens_after", rows, before)
    assert r["width_rows"] == width
    assert r["epochs"] == {str(w): 2 * int(w == width) for w in WIDTHS}
    assert r["layer_0_in"] == [11 + s for s in range(rows)] + [-1] * (width - rows)
    assert r["tail_in"] == [11 + 78 + s for s in range(rows)]


def test_check_mode_references_layer_0_on_the_embedding_of_its_tokens():
    rows = 3
    r = triton_interpreter.run(__file__, "_interpreted_tokens_checked", rows)
    want = []
    for i in range(78):
        want += [["reference", i], ["launch", i], ["compare", i]]
        if i < 3:
            want.append(["dense", i])
    assert r["checked"] == want + [["head", None], ["tail", None]]
    # the reference of layer 0 is SGLang's layer on SGLang's embedding of the step's
    # tokens, which check mode alone runs; every other layer's is on its input rows
    assert r["embedded"] == [[11 + s for s in range(rows)]]
    assert r["reference_in"] and r["compared_out"]
    assert r["dense_rows"] == [[rows, rows]] * 3
    assert r["reference_topk"]["0"] is None
    assert r["reference_topk"]["3"] == "sglang's top-k of 2"
    assert r["scores"]["0"] == "scores of 3 rows"
    # the step is the one an unchecked forward runs
    plain = triton_interpreter.run(__file__, "_interpreted_tokens", rows)
    for name in ("where", "folds", "ptr", "keys_3", "keys_7", "out", "epochs"):
        assert r[name] == plain[name], name


def test_layer_0_starts_from_the_tokens_only_where_every_layer_launches():
    layers = {
        i: glm53._Layer(i, None, SimpleNamespace(index=None, dense=False))
        for i in (3, 4, 5)
    }
    lm = _Lm()
    lm.model = SimpleNamespace(layers=[None] * 78)
    lm.logits_processor = _Processor()
    runtimes = {(2, "embed"): _Rt(), (2, "shared"): _Rt()}
    with pytest.raises(ValueError, match="only where every layer is a launch"):
        mixed.MixedBuilt(lm, layers, runtimes, {}, None, None, "cpu", context_len=1)


def test_a_layer_that_runs_its_indexer_launches_only_where_every_layer_does():
    layers = {
        6: glm53._Layer(6, None, SimpleNamespace(index="table", dense=False)),
        7: glm53._Layer(7, None, SimpleNamespace(index=None, dense=False)),
    }
    lm = _Lm()
    lm.model = SimpleNamespace(layers=[None] * 78)
    lm.logits_processor = _Processor()
    with pytest.raises(ValueError, match="only where every layer is one"):
        mixed.MixedBuilt(
            lm, layers, {(2, "shared"): _Rt()}, {}, None, None, "cpu", context_len=1
        )


# ------------------------------------------------------- check mode's FP8
def _on_gfx942(monkeypatch, name, *args):
    """``name(*args)`` of this file in a process whose target is gfx942."""
    for var in ("SGLANG_AMD_MONO_ARCH", "FLYDSL_GPU_ARCH"):
        monkeypatch.setenv(var, "gfx942")
    monkeypatch.delenv("SGLANG_AMD_MONO_BLOCKS", raising=False)
    return triton_interpreter.run(__file__, name, *args)


def _check_fp8():
    fp8, fp8_max = check._fp8()
    g = torch.Generator().manual_seed(5)
    x = torch.randn(3, 512, generator=g) * torch.exp2(
        torch.randint(-6, 6, (3, 1), generator=g).float()
    )
    x[:, ::19] = -1e-30  # rounds to zero: OCP stores -0, which FNUZ cannot
    q = check._q128(x)
    # OCP at 448: the values the gfx950 check dequantizes to
    y = x.reshape(3, -1, 128)
    sc = y.abs().amax(-1, keepdim=True) / 448.0
    ocp = ((y / sc).to(torch.float8_e4m3fn).float() * sc).reshape(x.shape)
    # an index page's FP8 values: FNUZ bytes stand for half the OCP value
    page = torch.zeros(1, check.INDEX_VALUE_BYTES + 4 * check.PAGE_TOKENS)
    page = page.to(torch.uint8)
    page[0, : check.INDEX_VALUE_BYTES] = 0x38  # OCP 1.0, FNUZ 0.5
    page[0, check.INDEX_VALUE_BYTES :] = (
        torch.full((check.PAGE_TOKENS,), 4.0).view(torch.uint8).flatten()
    )
    keys, scales = check._index_keys(page)
    return {
        "dtype": str(fp8),
        "max": fp8_max,
        "q128_equals_ocp_448": bool(torch.equal(q, ocp)),
        "q128_step": float((q - x).abs().max() / x.abs().max()),
        "keys": sorted(set(keys.flatten().tolist())),
        "scales": sorted(set(scales.flatten().tolist())),
    }


def test_the_check_reads_fp8_as_the_isa_writes_it(monkeypatch):
    r = _on_gfx942(monkeypatch, "_check_fp8")
    # gfx942's launches write FNUZ at 224: the same values OCP at 448 dequantizes to
    assert r["dtype"] == "torch.float8_e4m3fnuz" and r["max"] == 224.0
    assert r["q128_equals_ocp_448"] and r["q128_step"] < 0.04
    # an FNUZ index key is half the OCP value of its byte, times its token's scale
    assert r["keys"] == [2.0] and r["scales"] == [4.0]
    if glm53.ISA == "gfx950":
        assert check._fp8() == (torch.float8_e4m3fn, 448.0)


# ------------------------------- check mode's scores of a launch that splits its rows
def _check_split_scores():
    """Whose rows' index scores ``check`` reads on each rank of a TP8 step."""

    def rt(rows, rank, tp=8):
        return SimpleNamespace(key=SimpleNamespace(rows=rows, tp=tp), rank=rank)

    # the scores a rank's scratch holds: (value, tag) pairs of 3 keys a row
    def held(rows, rank):
        key = SimpleNamespace(rows=rows, tp=8, index_max_seq=3)
        pairs = torch.arange(2 * 3 * 16, dtype=torch.int32).view(torch.uint8)
        runtime = SimpleNamespace(key=key, rank=rank, sc={"index_scores": 0})
        runtime.scratch = pairs
        return check.launch_scores(runtime, rows).tolist()

    return {
        # a 12-row launch keeps a rank's two rows, a 2-row launch both of its rows
        "held_12": held(12, 0),
        "held_2": held(2, 0),
        "split": {str(rows): check.split_scores(rt(rows, 0)) for rows in WIDTHS},
        "no_peers": [check.split_scores(rt(rows, 0, tp=1)) for rows in WIDTHS],
        # a step of 9 rows runs at width 12, one of 2 rows at width 2
        "rows_12": [check.scored_rows(rt(12, rank), 9) for rank in range(8)],
        "rows_2": [check.scored_rows(rt(2, rank), 2) for rank in range(8)],
    }


def test_check_mode_reads_a_split_launch_s_scores_on_each_row_s_rank(monkeypatch):
    r = _on_gfx942(monkeypatch, "_check_split_scores")
    # gfx942's launches split their rows from 4 rows, with peers
    assert r["split"] == {"2": False, "4": True, "8": True, "12": True, "16": True}
    assert not any(r["no_peers"])
    # every row of the step on one rank: row s on rank s % 8
    assert r["rows_12"] == [[0, 8], [1], [2], [3], [4], [5], [6], [7]]
    assert r["rows_2"] == [[0, 1]] * 8
    # and its scratch holds the scores of its own rows, in their order: the values of
    # the (value, tag) pairs, 3 keys a row here
    assert r["held_12"] == r["held_2"] == [[0, 2, 4], [6, 8, 10]]
    if glm53.ISA == "gfx950":
        # gfx950's launches score every row on every rank
        rt = SimpleNamespace(key=SimpleNamespace(rows=8, tp=8), rank=3)
        assert not check.split_scores(rt)
        assert check.scored_rows(rt, 5) == [0, 1, 2, 3, 4]


def _check_split_counts():
    """``check.compare`` of a 9-row step at width 12, whose launch splits its rows, on
    ranks 0 and 3 of 8, and of a 2-row step, whose launch does not: the rows each
    rank's counters get, what the TP group's reduce is handed, what rank 0 logs."""
    import logging

    import sglang.srt.distributed.communication_op as comm
    import sglang.srt.runtime_context as runtime_context

    seen, reduced, logged = [], [], []

    # stand-in counts: a rank's rows, and ten times as many
    def exact(step, scores, S, rows=None):
        seen.append(["exact", rows])
        return {"topk_exact": {"max_abs": float(len(rows or ()))}}

    def own(step, slots, scores, S, rows=None):
        seen.append(["own", rows])
        return {"topk_own": {"max_abs": 10.0 * len(rows or ())}}

    def reduce(t):
        reduced.append(t.tolist())
        # the group's sum: rank 5's counts join this rank's
        t = t.clone()
        t[5] += torch.tensor([5.0, 7.0])
        return t

    class Lines(logging.Handler):
        def emit(self, record):
            logged.append(record.getMessage())

    lines, logger = Lines(), logging.getLogger(check.__name__)
    logger.addHandler(lines)
    logger.setLevel(logging.INFO)
    L = SimpleNamespace(i=6, w=SimpleNamespace(index=object(), dense=False))
    out = {}
    cases = (
        ("split_0", 12, 0),
        ("split_3", 12, 3),
        ("whole_0", 2, 0),
        ("whole_3", 2, 3),
    )
    for name, width, rank in cases:
        for kept in (seen, reduced, logged):
            kept.clear()
        S = min(9, width)
        x = torch.ones(S, 8)
        key = SimpleNamespace(rows=width, tp=8)
        rt = SimpleNamespace(key=key, rank=rank, scratch=torch.zeros(1))
        ref = {"streams": x, "topk": None, "poisoned": True}
        fb = SimpleNamespace(out_cache_loc=torch.arange(1, S + 1))
        parallel = SimpleNamespace(tp_rank=rank)
        with (
            mock.patch.object(runtime_context, "get_parallel", lambda: parallel),
            mock.patch.object(comm, "tensor_model_parallel_all_reduce", reduce),
            mock.patch.object(check, "_exact_topk_outputs", exact),
            mock.patch.object(check, "_own_outputs", own),
            mock.patch.object(check, "_regions", lambda L, fb, S: {}),
        ):
            check.compare(
                L,
                ref,
                x,
                torch.arange(100, 100 + S),
                fb,
                S,
                step=None,
                scores=torch.zeros(1),
                runtime=rt,
            )
        out[name] = {
            "seen": [list(e) for e in seen],
            "reduced": list(reduced),
            "logged": list(logged),
        }
    logger.removeHandler(lines)
    return out


def test_check_mode_counts_a_split_launch_s_scores_over_the_ranks(monkeypatch):
    r = _on_gfx942(monkeypatch, "_check_split_counts")
    # every rank counts over its own rows of the step: rank 0's are rows 0 and 8
    assert r["split_0"]["seen"] == [["exact", [0, 8]], ["own", [0, 8]]]
    assert r["split_3"]["seen"] == [["exact", [3]], ["own", [3]]]
    # and hands the TP group its counts, in its own row of the reduce
    none = [[0.0, 0.0]] * 8
    assert r["split_0"]["reduced"] == [[[2.0, 20.0]] + none[1:]]
    assert r["split_3"]["reduced"] == [none[:3] + [[1.0, 10.0]] + none[4:]]
    # rank 0 alone reports, the most of a rank: rank 5's 5, its own 20
    logged = r["split_0"]["logged"]
    (line,) = [m for m in logged if m.startswith("monokernel check layer")]
    assert "layer.topk_exact.max_abs=5 " in line + " "
    assert "layer.topk_own.max_abs=20 " in line + " "
    # and judges them: each is past its bound of 0
    missed = [m for m in logged if "violation" in m]
    assert len(missed) == len(logged) - 1 == 2
    assert any("layer.topk_exact.max_abs = 5," in m for m in missed)
    assert any("layer.topk_own.max_abs = 20," in m for m in missed)
    assert r["split_3"]["logged"] == []
    # a launch that scores every row on every rank: rank 0 counts every row and
    # nothing is reduced; another rank does nothing
    assert r["whole_0"]["seen"] == [["exact", None], ["own", None]]
    assert r["whole_0"]["reduced"] == [] and len(r["whole_0"]["logged"]) == 1
    assert r["whole_3"] == {"seen": [], "reduced": [], "logged": []}


def test_check_mode_counts_a_split_launch_s_rows_at_their_places_in_its_scores():
    """The scores of a launch that splits its rows hold a rank's rows in their order:
    of a 9-row step at width 12 and TP8, rank 0's rows 0 and 8 and rank 3's row 3.
    The counts read each row at its place there, not at its number."""
    page = check.PAGE_TOKENS
    step = SimpleNamespace(
        # rows 0-3 and 4-7 are the verify rows of a request each, row 8 a third's;
        # a request's keys sit on its one page, and a row selects 4 keys here
        req_ids=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2]),
        positions=torch.tensor([10, 11, 12, 13, 20, 21, 22, 23, 30]),
        page_table=torch.tensor([[5], [6], [7]]),
        indptr=torch.arange(0, 40, 4),
    )
    slots = step.page_table[step.req_ids, 0] * page + step.positions

    def picked(rows):
        # the launch's selection: these positions' slots of each of the rows
        topk = torch.zeros(36, dtype=torch.int64)
        for s, positions in rows.items():
            first = int(step.page_table[int(step.req_ids[s]), 0]) * page
            topk[4 * s : 4 * s + 4] = first + torch.tensor(positions)
        return topk

    def bits(*rows):
        return torch.stack(rows).view(torch.int32)

    up, down = torch.arange(1.0, 33.0), -torch.arange(1.0, 33.0)
    with mock.patch.object(check, "isa", lambda name: SimpleNamespace(TOPK=4)):
        # rank 0: row 0's best keys are its last and all selected; row 8's are its
        # first, one of them not selected, and its own key (position 30) scored on a
        # poisoned scale
        row_8 = down.clone()
        row_8[30] = -1e30
        scores = bits(up, row_8)
        step.topk = picked({0: [10, 9, 8, 7], 8: [0, 1, 2, 9]})
        exact = check._exact_topk_outputs(step, scores, 9, [0, 8])
        own = check._own_outputs(step, slots, scores, 9, [0, 8])
        assert exact == {"topk_exact": {"max_abs": 1.0}}
        assert own == {"topk_own": {"max_abs": 1.0}}
        # rank 3: row 3 is the first row of its scores; two of its best keys are not
        # selected, and two of its request's four keys (positions 10 to 13) scored on
        # a poisoned scale
        row_3 = down.clone()
        row_3[11] = row_3[13] = -1e30
        scores = bits(row_3, torch.zeros(32))
        step.topk = picked({3: [0, 1, 6, 7]})
        exact = check._exact_topk_outputs(step, scores, 9, [3])
        own = check._own_outputs(step, slots, scores, 9, [3])
        assert exact == {"topk_exact": {"max_abs": 2.0}}
        assert own == {"topk_own": {"max_abs": 2.0}}
