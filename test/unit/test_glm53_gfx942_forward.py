# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3's routed step on gfx942 (``sgl_amd_mono/glm53/gfx942/forward.py``), on
CPU with stand-in launches. Every layer is a launch: one run from the step's tokens
(SGLang's embedding is not run) or, where layer 0 is a dense launch, from SGLang's
embedding rows, settled, without gradients; no layer of SGLang's, the keys the
layers that run their indexer select, what the tail and the logits processor get,
the width a step of 1 to 8 rows runs at, and check mode's reference of every layer.
Check mode reads FP8 as gfx942's launches write it. The step tables run under
Triton's interpreter."""

import contextlib
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import triton_interpreter
from test_glm53_spec import _Epochs, _Head, _Lm, _Processor, _Rt, registry

from sgl_amd_mono.glm53 import check
from sgl_amd_mono.glm53 import spec as glm53
from sgl_amd_mono.glm53.gfx942 import forward

# the layers that run their own indexer: the dense layers, then every fourth from 6
INDEXER = [0, 1, 2] + list(range(6, 78, 4))
# the launch widths gfx942 builds
WIDTHS = (2, 4, 8)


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

    events, boundary, grads = [], [], set()

    def no_layer(*args, **kw):
        raise AssertionError("no layer runs SGLang's forward")

    def embed_tokens(ids):
        # the step runs SGLang's embedding only where layer 0 does not start from the
        # tokens; check mode's reference of layer 0 runs it either way
        events.append(("embedding", None, ids.float().clone()))
        grads.add(torch.is_grad_enabled())
        return ids.float()[:, None].expand(-1, HIDDEN).bfloat16()

    model = SimpleNamespace(embed_tokens=embed_tokens, layers=[no_layer] * 78)

    def fold(hidden, fb):
        events.append(("fold", hidden.float().clone()))
        return hidden

    batch = SimpleNamespace(
        start=lambda fb: boundary.append("start"),
        clear=lambda fb: boundary.append("clear"),
        fold=fold,
    )
    ctx = SimpleNamespace(maybe_input_scattered=lambda fb: contextlib.nullcontext())
    backend = SimpleNamespace(forward_metadata=SimpleNamespace(real_page_table=None))
    kinds = ("dense", "index", "shared", "head") + (("embed",) if tokens else ())
    runtimes = {(w, k): _Rt() for w in WIDTHS for k in kinds}
    epochs = {w: _Epochs() for w in WIDTHS}
    layers = {}
    for i in range(78):
        index = "table" if i in INDEXER else None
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
    built = forward.Built(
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

    def compare(L, ref, streams, positions, fb, S, *, step, scores):
        events.append(("compare", L.i, streams.float().clone(), scores))

    def dense(L, op, ref, out, positions):
        events.append(("dense", L.i, (len(out), len(positions))))

    def tail(lm, x, logits, normed):
        events.append(("tail", None, x.float().clone()))

    stand_ins = {
        "sglang.srt.layers.layer_boundary": SimpleNamespace(
            get_attn_tp_context=lambda: ctx
        ),
        "sglang.srt.layers.layer_boundary.residual.batch": batch,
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
    tails = [e[2] for e in events if e[0] == "tail"]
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
        # SGLang's embedding: each call's token ids, and whether gradients were on
        "embedded": [e[2].tolist() for e in events if e[0] == "embedding"],
        "grad": sorted(grads),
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
        "compared_out": all(
            torch.equal(compared[i][2], rows_in[i][:S] + 1) for i in compared
        ),
        # each dense check's rows: of the launch's output, of the positions
        "dense_rows": [list(e[2]) for e in events if e[0] == "dense"],
        "tail_checked": [t[:, 0].tolist() for t in tails],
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


@pytest.mark.parametrize("rows, width", [(1, 2), (2, 2), (3, 4), (8, 8)])
def test_every_layer_runs_as_a_launch_from_the_embedding_rows(rows, width):
    r = triton_interpreter.run(__file__, "_interpreted_full", rows)
    # one run: SGLang's embedding, settled, then the 78 launches and the tail
    assert r["where"] == [["launch", i] for i in range(78)]
    assert r["first"] == ["embedding", "fold"] and r["folds"] == 1
    assert r["embedded"] == [[11 + s for s in range(rows)]]
    assert r["folded"] == [11 + s for s in range(rows)]
    # SGLang's embedding runs without gradients, as under DeepseekV2ForCausalLM.forward
    assert r["grad"] == [False]
    # layer 0 takes the width's rows: the embedding's, then zero pad rows
    assert r["width_rows"] == width
    assert r["layer_0_in"] == [11 + s for s in range(rows)] + [0] * (width - rows)
    assert r["tail_in"] == [11 + 78 + s for s in range(rows)]
    # the logits processor returns the tail's logits of the step's rows
    assert r["out"] == [[11 + 78 + s, 2 * (11 + 78 + s)] for s in range(rows)]
    # every row has its own keys (its position + 1; none for a pad row) in every
    # launch, and a layer that reuses a top-k attends what the last layer that ran
    # its indexer selected
    ends = [sum(43 + s for s in range(n)) for n in range(rows + 1)]
    assert r["ptr"] == ends + [ends[-1]] * (width - rows) and r["same_ptr"]
    assert r["keys_3"] == _keys(2, rows) == r["keys_5"]
    assert r["keys_7"] == _keys(6, rows)[:3] and r["keys_77"] == _keys(74, rows)[:3]
    assert r["hidden_shape"] == [rows, r["HIDDEN"]] and r["cleared"]
    assert r["epochs"] == {str(w): int(w == width) for w in WIDTHS}


@pytest.mark.parametrize("before, rows, width", [(7, 5, 8), (8, 5, 8)])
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
    assert r["reference_in"] and r["compared_out"]
    # the tail check gets the step's rows of the last launch
    assert r["tail_checked"] == [[11 + 78 + s for s in range(rows)]]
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
@pytest.mark.parametrize("rows, width", [(1, 2), (2, 2), (3, 4), (4, 4), (8, 8)])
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


@pytest.mark.parametrize("before, rows, width", [(7, 5, 8), (8, 5, 8)])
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
