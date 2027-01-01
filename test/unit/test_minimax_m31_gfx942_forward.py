# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1-Flash's forward on gfx942 against SGLang's own, on CPU.

``gfx942/forward.py`` runs SGLang's forward a segment at a time, so that a segment
can run as a launch. Without a launch it must make the calls SGLang's own forward
makes, in its order, on the same values. Here both run over the same stand-ins for
what they call (the embedding, the stage boundaries, the attention's two halves and
its o_proj, the MLPs, the final norm, the logits processor): SGLang's own code, from
the vision-language wrapper down to the attention's ``forward``, and
``Built.forward``. The stand-in boundaries keep their state on SGLang's own residual
stream as the real ones do (the output's inter-card sum is owed until the next
boundary completes it), and the stand-in attention writes its caches and marks the
layer as SGLang's does, so the launches' hand-offs are held to the same comparison:
with SGLang's own modules behind them, the step must still make the model's calls.

Every stand-in returns a value that depends on its name and on every value of its
inputs (it is one-to-one in each), and records what it was called with, so the two
traces are equal only where the same calls were made in the same order on the same
data, and a value that differs anywhere differs at the end.

Check mode is tested on the same stand-ins: it finds this forward and the hand-offs
bitwise SGLang's, names the difference of one that is changed on purpose, and says
how far a launch is from SGLang's own on the same input.
"""

import hashlib
import logging
import os
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
from sglang.srt.layers.layer_boundary.residual.batch import stream_of
from sglang.srt.layers.layer_boundary.residual.stream import DeclaredSum
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.models import minimax_m3, minimax_m3_vl

from sgl_amd_mono.minimax_m31.gfx942 import forward as F
from sgl_amd_mono.minimax_m31.gfx942 import weights as W

SUMS = F._sums  # the tests run with it replaced (``_cpu``)

ROWS, WIDTH = 8, 16
# the stand-in stack: a dense layer, then MoE ones; layer 2 and the stack's end are
# captured for the draft (SGLang captures at the entry of the layer after)
SPARSE = (False, True, True, True, True)
CAPTURED = (2,)
# the stand-ins' values: integers below a prime, which bf16 holds exactly
PRIME = 251


def _digest(t: torch.Tensor) -> str:
    raw = t.detach().contiguous().view(torch.uint8).numpy().tobytes()
    return f"{tuple(t.shape)}:{hashlib.sha256(raw).hexdigest()[:12]}"


def _mix(label: str, *tensors: torch.Tensor) -> torch.Tensor:
    """A stand-in's output: bf16 [rows, WIDTH] of integers below PRIME, a sum of the
    stand-in's name and each input times its own factor: one-to-one in every input,
    so no difference is lost on the way."""
    rows = tensors[0].shape[0]
    out = torch.full(
        (rows, WIDTH), int(hashlib.sha256(label.encode()).hexdigest()[:6], 16) % PRIME
    )
    for k, t in enumerate(tensors):
        out = out + (k + 2) * t.to(torch.int64).reshape(rows, -1)
    return (out % PRIME).to(torch.bfloat16)


class _Trace:
    """What the stand-ins were called with, in order."""

    def __init__(self):
        self.calls = []

    def see(self, label: str, *tensors: torch.Tensor, **flags) -> None:
        digests = tuple(_digest(t) for t in tensors)
        self.calls.append((label, digests, tuple(sorted(flags.items()))))

    def op(self, label: str, *tensors: torch.Tensor, **flags) -> torch.Tensor:
        self.see(label, *tensors, **flags)
        return _mix(label, *tensors)


class _Exit:
    def __init__(self, boundary, forward_batch):
        self.boundary, self.forward_batch = boundary, forward_batch

    def __enter__(self):
        self.boundary.trace.see(f"{self.boundary.name}.exit: enter")
        return self

    def __exit__(self, kind, *_):
        self.boundary.trace.see(f"{self.boundary.name}.exit: leave", clean=kind is None)
        return False

    def finish(self, hidden_states):
        return self.boundary.hand_on("exit.finish", hidden_states, self.forward_batch)


class _Boundary:
    """A stage boundary on SGLang's residual stream. ``prepare`` completes the sum the
    previous output owes, adds it to the residual, writes the stream and returns the
    stage's input; the exits record the stage's output with its inter-card sum owed."""

    def __init__(self, trace, name):
        self.trace, self.name = trace, name

    def prepare(self, hidden_states, forward_batch, *, capture_gathered=None, **call):
        assert not call, f"{self.name}.prepare got {sorted(call)}"
        stream = stream_of(forward_batch)
        value = stream.complete(hidden_states)
        both = (value,) if stream.residual is None else (value, stream.residual)
        residual = self.trace.op(f"{self.name}.prepare: residual", *both)
        stream.write(residual)
        if capture_gathered is not None:
            capture_gathered.capture(residual)
        return self.trace.op(f"{self.name}.prepare", residual)

    def hand_on(self, how, hidden_states, forward_batch):
        self.trace.see(f"{self.name}.{how}", hidden_states)
        owed = DeclaredSum(None, lambda v: self.trace.op(f"{self.name} sum", v))
        return stream_of(forward_batch).record(
            hidden_states, PLAIN_ADD, declared_sum=owed
        )

    def finish(self, hidden_states, forward_batch):
        return self.hand_on("finish", hidden_states, forward_batch)

    def exit(self, forward_batch):
        self.trace.see(f"{self.name}.exit")
        return _Exit(self, forward_batch)


class _OProj:
    """A module as the forward detaches it: called through its ``forward``."""

    def __init__(self, trace, name):
        self.trace, self.name = trace, name

    def forward(self, x):
        return self.trace.op(self.name, x), None

    def __call__(self, x):
        return self.forward(x)


class _Sparse:
    """SGLang's sparse attention backend as the forward reads it: the hook by which
    a layer takes another layer's block selection (none is shared on gfx942)."""

    def _prepare_decode_topk_reuse(
        self, num_q_rows, layer_id, disable_value, has_dense_attn_fn
    ):
        return None, None


def _backend():
    """The step's sparse attention backend, or None without a forward context."""
    import sglang.srt.model_executor.forward_context as forward_context

    try:
        return forward_context.get_forward_context().attn_backend.sparse
    except Exception:
        return None


class _Attention:
    """The attention's two halves as gfx942 runs them: the prepare projects, norms,
    writes the step's K, V and index keys to the caches and marks the layer as
    stored; the core reads the caches and takes q and index q only."""

    head_dim = WIDTH // 4

    def __init__(self, trace, i: int):
        self.trace, self.name = trace, f"layer {i} self_attn"
        self.attn = SimpleNamespace(layer_id=i)
        self.o_proj = _OProj(trace, f"layer {i} o_proj")

    def __call__(self, **kwargs):
        return minimax_m3.MiniMaxM3Attention.forward(self, **kwargs)

    @staticmethod
    def _mark_sparse_kv_cached_by_fusion(forward_batch, layer_id):
        if forward_batch.minimax_m3_precached_sparse_layers is None:
            forward_batch.minimax_m3_precached_sparse_layers = set()
        forward_batch.minimax_m3_precached_sparse_layers.add(layer_id)

    def forward_prepare(self, positions, hidden_states, forward_batch):
        inputs = (positions, hidden_states)
        q = self.trace.op(f"{self.name}.forward_prepare", *inputs)
        idx_q = _mix(f"{self.name} index q", *inputs)
        k, v, idx_k = (_mix(f"{self.name} {x}", *inputs) for x in ("k", "v", "index k"))
        self.trace.see(f"{self.name}: cache write", k, v, idx_k)
        self._mark_sparse_kv_cached_by_fusion(forward_batch, self.attn.layer_id)
        return None, forward_batch, (q, k, v, idx_q, idx_k, None, forward_batch)

    def forward_core(self, state):
        q, _, _, idx_q, _, idx_v, forward_batch = state[2]
        # SGLang's backend stores the K, V and index K it is handed unless the layer
        # is marked: a hand-off's are not the layer's
        stored = forward_batch.minimax_m3_precached_sparse_layers or ()
        assert self.attn.layer_id in stored and idx_v is None
        # the backend's hook: the blocks of a layer that shares a selection, or the
        # buffer to publish this layer's to
        hook = getattr(_backend(), "_prepare_decode_topk_reuse", None)
        given, taken = (None, None) if hook is None else hook(len(q), 0, True, False)
        if given is None:
            blocks = self.trace.op(f"{self.name} select", idx_q).to(torch.int32)[None]
        else:
            blocks = given
        if taken is not None:
            taken.copy_(blocks)
        core = self.trace.op(f"{self.name}.forward_core", q, blocks[0])
        output, _ = self.o_proj(core)
        return output


class _Layer:
    def __init__(self, trace, i: int):
        name = f"layer {i}"
        self.is_layer_sparse = SPARSE[i]
        self._norm_quant = None
        if i in CAPTURED:
            self._is_layer_to_capture = True
        self.attn_boundary = _Boundary(trace, f"{name} attn")
        self.ffn_boundary = _Boundary(trace, f"{name} ffn")
        self.self_attn = _Attention(trace, i)
        self.mlp = lambda x, forward_batch: trace.op(f"{name} mlp", x)

    def _can_fuse_mega_moe_epilogue(self):
        return False

    def __call__(self, **kwargs):
        return minimax_m3.MiniMaxM3DecoderLayer.forward(self, **kwargs)


class _Model:
    def __init__(self, trace):
        self.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        self.embed_tokens = lambda ids: trace.op("embed_tokens", ids)
        self.layers = [_Layer(trace, i) for i in range(len(SPARSE))]
        self.start_layer, self.end_layer = 0, len(SPARSE)
        self.layers_to_capture = list(CAPTURED) + [len(SPARSE)]
        self.finalize_norm = None

        def norm(x, residual):
            # the final norm's pair: the normed output and the updated residual
            return trace.op("norm", x, residual), _mix("norm: residual", x, residual)

        self.norm = norm

    def get_input_embeddings(self):
        return self.embed_tokens

    def __call__(self, **kwargs):
        return minimax_m3.MiniMaxM3Model.forward(self, **kwargs)


def _lm(trace):
    model = _Model(trace)

    def logits_processor(input_ids, hidden, lm_head, forward_batch, aux=None):
        assert lm_head == "lm_head"
        captured = list(aux or ())
        return trace.op("logits", input_ids, hidden, *captured, captured=len(captured))

    return SimpleNamespace(
        is_mrope_enabled=False,
        capture_aux_hidden_states=True,
        pp_group=model.pp_group,
        model=model,
        lm_head="lm_head",
        logits_processor=logits_processor,
    )


def _batch(buffered: bool = False):
    """A verify step's batch as the forward reads it; with a CUDA graph's embedding
    buffer when ``buffered``."""
    return SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_decode=lambda: False, is_target_verify=lambda: True
        ),
        contains_mm_inputs=lambda: False,
        input_embeds=(
            torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16) if buffered else None
        ),
        residual_stream=None,
        can_run_tbo=False,
        minimax_m3_precached_sparse_layers=None,
    )


INPUT_IDS = torch.arange(ROWS) * 7 + 3
POSITIONS = torch.arange(ROWS) + 100
PLAN = SimpleNamespace(key=SimpleNamespace(rows=ROWS))


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    """SGLang's model forward and this one, without a server or a card."""
    # the model's loop asks the server's CUDA graph backend to pick a no-op context
    monkeypatch.setattr(minimax_m3, "check_cuda_graph_backend", lambda *a, **k: True)
    # no TP groups here: check mode's log of the inter-card sums has its own test
    monkeypatch.setattr(F, "_sums", lambda sample: [])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    import sglang.srt.model_executor.forward_context as forward_context

    context = SimpleNamespace(attn_backend=SimpleNamespace(sparse=_Sparse()))
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: context)


def _built(lm, widths=(ROWS,), cls=F.Built):
    layers = tuple(
        W.Layer(index=i, module=layer, attention=None, ffn=None)
        for i, layer in enumerate(lm.model.layers)
    )
    view = W.Model(layers=layers, embedding=None, final_norm=None, lm_head=None)
    return cls(lm, view, widths, rank=0)


def _sglang(buffered: bool = False, **kwargs):
    trace = _Trace()
    out = minimax_m3_vl.MiniMaxM3SparseForConditionalGeneration.forward(
        _lm(trace), INPUT_IDS, POSITIONS, _batch(buffered), **kwargs
    )
    return out, trace.calls


def _ours(buffered: bool = False, launches=None, cls=F.Built, **kwargs):
    trace = _Trace()
    built = _built(_lm(trace), cls=cls)
    built.launches.update(launches or {})
    out = built.forward(PLAN, INPUT_IDS, POSITIONS, _batch(buffered), **kwargs)
    return out, trace.calls


def _layer_labels(i: int) -> list:
    name = f"layer {i}"
    return [
        f"{name} attn.prepare: residual",
        f"{name} attn.prepare",
        f"{name} self_attn.forward_prepare",
        f"{name} self_attn: cache write",
        f"{name} self_attn select",
        f"{name} self_attn.forward_core",
        f"{name} o_proj",
        f"{name} attn.finish",
        f"{name} attn sum",
        f"{name} ffn.prepare: residual",
        f"{name} ffn.prepare",
        f"{name} ffn.exit",
        f"{name} ffn.exit: enter",
        f"{name} mlp",
        f"{name} ffn.exit: leave",
        f"{name} ffn.exit.finish",
        f"{name} ffn sum",
    ]


def _captures_layer_2(calls) -> bool:
    """Whether the logits processor got two captures, the first of them the residual
    entering layer 2 (the second is the last layer's updated residual)."""
    label, digests, flags = calls[-1]
    entering = next(d for name, d, _ in calls if name == "layer 2 attn.prepare")
    return (
        label == "logits" and dict(flags)["captured"] == 2 and digests[2] == entering[0]
    )


@pytest.mark.parametrize("buffered", [False, True], ids=["eager", "graph buffer"])
@pytest.mark.parametrize("get_embedding", [False, True], ids=["logits", "embedding"])
def test_a_step_without_a_launch_makes_sglangs_calls(buffered, get_embedding):
    theirs, their_calls = _sglang(buffered, get_embedding=get_embedding)
    ours, our_calls = _ours(buffered, get_embedding=get_embedding)
    assert our_calls == their_calls
    assert _digest(ours) == _digest(theirs)
    # the entry, every layer's segments, the final norm and the logits ran
    labels = [label for label, _, _ in our_calls]
    want = ["embed_tokens"]
    for i in range(len(SPARSE)):
        want += _layer_labels(i)
    assert labels == want + ["norm"] + ([] if get_embedding else ["logits"])


def test_the_captured_hidden_states_reach_the_logits_processor():
    _, calls = _ours()
    assert _captures_layer_2(calls)


def test_the_trace_tells_another_order_apart():
    """The comparison's own check: a forward that runs a layer's FFN on another
    value is not SGLang's."""

    class Changed(F.Built):
        def _ffn(self, layer, projected, forward_batch):
            return super()._ffn(layer, projected.flip(0), forward_batch)

    _, ours = _ours(cls=Changed)
    _, theirs = _sglang()
    assert ours != theirs
    assert [c[0] for c in ours] == [c[0] for c in theirs]


def _covered(only_moe: bool) -> list:
    return [i for i, sparse in enumerate(SPARSE) if sparse or not only_moe]


class _Ffn(F.StandInFfn):
    """The FFN stand-in, counting the layers it ran."""

    def __init__(self, only_moe: bool = False):
        self.ran, self.only_moe = [], only_moe

    def covers(self, layer, rows):
        return layer.module.is_layer_sparse or not self.only_moe

    def __call__(self, layer, attn, residual, forward_batch):
        assert tuple(attn.shape) == (ROWS, WIDTH)
        self.ran.append(layer.index)
        return super().__call__(layer, attn, residual, forward_batch)


class _Front(F.StandInFront):
    """The front stand-in, counting the layers it ran."""

    def __init__(self, only_moe: bool = False):
        self.ran, self.only_moe = [], only_moe

    def covers(self, layer, rows):
        return layer.module.is_layer_sparse or not self.only_moe

    def __call__(self, layer, value, residual, positions, forward_batch):
        # nothing to add the embeddings to: the residual starts at layer 0
        assert (residual is None) == (layer.index == 0)
        self.ran.append(layer.index)
        return super().__call__(layer, value, residual, positions, forward_batch)


@pytest.mark.parametrize("buffered", [False, True], ids=["eager", "graph buffer"])
@pytest.mark.parametrize("only_moe", [False, True], ids=["every layer", "MoE layers"])
def test_the_ffn_hand_off_is_the_models_step(buffered, only_moe):
    """The FFN launch's hand-off with SGLang's own modules behind it: the attention
    without its o_proj, the segment on a stream of its own, the complete output and
    the residual written back. The same calls on the same data as the model's."""
    ffn = _Ffn(only_moe)
    theirs, their_calls = _sglang(buffered)
    ours, our_calls = _ours(buffered, launches={"ffn": ffn})
    assert ffn.ran == _covered(only_moe)
    assert our_calls == their_calls
    assert _digest(ours) == _digest(theirs)


@pytest.mark.parametrize("with_ffn", [False, True], ids=["front", "front and ffn"])
@pytest.mark.parametrize("only_moe", [False, True], ids=["every layer", "MoE layers"])
def test_the_front_hand_off_is_the_models_step(with_ffn, only_moe):
    """The front launch's hand-off around SGLang's own modules: the previous output
    with its sum complete and the residual in; the residual after the add, q and
    index q out; the caches written; the capture and the mark made by the forward.
    Alone, and after the FFN's hand-off (as the tail of a layer's launch)."""
    front = _Front(only_moe)
    launches = {"front": front}
    if with_ffn:
        launches["ffn"] = _Ffn(only_moe)
    theirs, their_calls = _sglang()
    ours, our_calls = _ours(launches=launches)
    assert front.ran == _covered(only_moe)
    assert our_calls == their_calls
    assert _digest(ours) == _digest(theirs)
    assert _captures_layer_2(our_calls)


def test_the_hand_offs_restore_o_proj():
    built = _built(_lm(_Trace()))
    built.launches.update(built.standins)
    built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    for layer in built.model.layers:
        assert "forward" not in vars(layer.self_attn.o_proj)


def test_a_front_hand_off_hands_the_attention_no_keys():
    """SGLang's attention is handed q and index q; what stands for K, V and index K
    is not the layer's, and the layer is marked so that nothing stores it."""
    seen = {}

    class Spy(F.Built):
        def _attn(self, layer, state):
            seen[layer.index] = state[2]
            return super()._attn(layer, state)

    built = _built(_lm(_Trace()), cls=Spy)
    built.launches["front"] = built.standins["front"]
    batch = _batch()
    built.forward(PLAN, INPUT_IDS, POSITIONS, batch)
    assert batch.minimax_m3_precached_sparse_layers == set(range(len(SPARSE)))
    assert sorted(seen) == list(range(len(SPARSE)))
    for q, k, v, idx_q, idx_k, idx_v, _ in seen.values():
        assert tuple(q.shape) == tuple(idx_q.shape) == (ROWS, WIDTH)
        assert k is v is idx_k and tuple(k.shape) == (ROWS, WIDTH // 4)
        assert idx_v is None


def test_an_ffn_hand_off_that_drops_the_residual_is_not_the_models():
    """The comparison's own check on the FFN hand-off: the residual before the
    attention written back in place of the one after it."""

    class Stale(F.StandInFfn):
        def __call__(self, layer, attn, residual, forward_batch):
            out, _ = super().__call__(layer, attn, residual.clone(), forward_batch)
            return out, residual

    theirs, their_calls = _sglang()
    ours, our_calls = _ours(launches={"ffn": Stale()})
    assert our_calls != their_calls and _digest(ours) != _digest(theirs)


def test_a_front_hand_off_that_drops_the_add_is_not_the_models():
    """The same on the front hand-off: the residual before the add written back in
    place of the one after it."""

    class Stale(F.StandInFront):
        def __call__(self, layer, value, residual, positions, forward_batch):
            new, q, idx_q = super().__call__(
                layer, value, residual, positions, forward_batch
            )
            return (new if residual is None else residual), q, idx_q

    theirs, their_calls = _sglang()
    ours, our_calls = _ours(launches={"front": Stale()})
    assert our_calls != their_calls and _digest(ours) != _digest(theirs)


def test_a_width_that_was_not_built_is_refused():
    built = _built(_lm(_Trace()), widths=(16, 32))
    with pytest.raises(RuntimeError, match="a step of 8 rows was routed here"):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())


def test_each_width_is_reported_once_eager_and_once_captured(monkeypatch, caplog):
    built = _built(_lm(_Trace()))
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        for capturing in (False, False, True, True, False):
            monkeypatch.setattr(
                torch.cuda, "is_current_stream_capturing", lambda c=capturing: c
            )
            built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert [r.getMessage() for r in caplog.records] == [
        "monokernel minimax_m31 on gfx942: rank 0 ran a step of 8 rows (eager): no "
        "launch: every segment (entry, front, select, core, ffn, tail) of 60 layers runs "
        "SGLang's own modules",
        "monokernel minimax_m31 on gfx942: rank 0 ran a step of 8 rows (captured in a "
        "CUDA graph): no launch: every segment (entry, front, select, core, ffn, tail) of 60 "
        "layers runs SGLang's own modules",
    ]


def test_the_summary_names_what_each_segment_runs_on():
    built = _built(_lm(_Trace()))
    built.launches["ffn"] = _Ffn(only_moe=True)
    assert built.summary() == (
        "ffn: a launch's hand-off around SGLang's own modules (test hook) in 4 "
        "layers; SGLang's own modules for entry, front, select, core, tail"
    )


def _checks(caplog) -> list:
    return [r for r in caplog.records if "monokernel check: rank" in r.getMessage()]


VIOLATION = "monokernel check violation: "


def _violations(caplog) -> list:
    """The lines a serving test greps: (level, message) of each."""
    return [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.getMessage().startswith(VIOLATION)
    ]


def _as_violations(records) -> list:
    """What ``_violations`` holds for these results of check mode: each warning once
    more, as an error under the other models' prefix."""
    return [
        (logging.ERROR, r.getMessage().replace("monokernel check: ", VIOLATION, 1))
        for r in records
        if r.levelno == logging.WARNING
    ]


def test_a_checked_result_that_is_a_warning_is_logged_as_a_violation_too(caplog):
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        F._log_checked(logging.INFO, "rank %d, layer %d %s", 0, 1, "front")
        F._log_checked(logging.WARNING, "rank %d, layer %d %s", 0, 2, "front")
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.INFO, "monokernel check: rank 0, layer 1 front"),
        (logging.WARNING, "monokernel check: rank 0, layer 2 front"),
        (logging.ERROR, VIOLATION + "rank 0, layer 2 front"),
    ]


HAND_OFF = "monokernel check: rank 0, step 1 of 8 rows, hand-off %s around SGLang's "
ALL_FOUR = "front + select + core + ffn"
WHOLE_HAND_OFF = ALL_FOUR + " + whole"
ENDS_HAND_OFF = ALL_FOUR + " + ends"
IS_THE_MODELS = (
    "monokernel check: rank 0, step 1 of 8 rows: the hidden states and 2 captured "
    "are SGLang's bit for bit, and SGLang's own forward repeats itself"
)


def test_check_mode_finds_the_forward_and_the_hand_offs_bitwise(caplog):
    built = _built(_lm(_Trace()))
    built.check = True
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    checks = _checks(caplog)
    assert [r.levelno for r in checks] == [logging.INFO] * 8
    # the step once more through each hand-off, then the step itself
    assert [r.getMessage() for r in checks] == [
        HAND_OFF % "ffn" + "own modules: bit for bit SGLang's",
        HAND_OFF % "front" + "own modules: bit for bit SGLang's",
        HAND_OFF % "select" + "own modules: bit for bit SGLang's",
        HAND_OFF % "core" + "own modules: bit for bit SGLang's",
        HAND_OFF % ALL_FOUR + "own modules: bit for bit SGLang's",
        HAND_OFF % WHOLE_HAND_OFF + "own modules: bit for bit SGLang's",
        HAND_OFF % ENDS_HAND_OFF + "own modules: bit for bit SGLang's",
        IS_THE_MODELS,
    ]
    assert _violations(caplog) == []
    assert built.launches == {}


def test_check_mode_runs_only_the_hand_offs_not_in_use(caplog):
    built = _built(_lm(_Trace()))
    built.check = True
    built.launches["ffn"] = built.standins["ffn"]
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    # a stand-in is not a launch: no line a layer, and the step is held to the bits
    assert [r.getMessage() for r in _checks(caplog)] == [
        HAND_OFF % "front" + "own modules: bit for bit SGLang's",
        HAND_OFF % "select" + "own modules: bit for bit SGLang's",
        HAND_OFF % "core" + "own modules: bit for bit SGLang's",
        IS_THE_MODELS,
    ]


def test_check_mode_is_off_in_a_captured_step(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    trace = _Trace()
    built = _built(_lm(trace))
    built.check = True
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert not _checks(caplog)
    # and SGLang's own forward did not run a second time
    assert [c[0] for c in trace.calls].count("embed_tokens") == 1


def test_check_mode_is_off_in_the_runs_before_a_graph_is_recorded(monkeypatch, caplog):
    """SGLang runs a step twice before it records it in a CUDA graph, with its custom
    all-reduce returning zeros: its own forward is no reference for those runs. They
    are not held (the width's first one says so), and they are not counted: the
    first step held after them is the width's first."""
    warming = [True]
    monkeypatch.setattr(F, "_warming_up", lambda: warming[0])
    trace = _Trace()
    built = _built(_lm(trace))
    built.check = True
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert [r.getMessage() for r in _checks(caplog)] == [
        f"monokernel check: rank 0 does not hold the runs before a CUDA graph of {ROWS} "
        "rows is recorded to SGLang's own forward: its custom all-reduce returns "
        "zeros there"
    ]
    # SGLang's own forward did not run beside either step
    assert [c[0] for c in trace.calls].count("embed_tokens") == 2
    assert built._checked == {}
    caplog.clear()
    warming[0] = False
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert _checks(caplog)[-1].getMessage() == IS_THE_MODELS
    assert built._checked == {ROWS: 1}


def test_a_step_is_held_where_sglangs_groups_cannot_be_read(monkeypatch, caplog):
    """The read of SGLang's all-reduce state is a test hook's: where it fails (no TP
    group in this process) the step is held as any eager step."""

    def unreadable():
        raise AssertionError("the tensor model parallel group is not initialized")

    monkeypatch.setattr(F, "_warming_up", unreadable)
    built = _built(_lm(_Trace()))
    built.check = True
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert _checks(caplog)[-1].getMessage() == IS_THE_MODELS


class _KernelMlp:
    """A MoE stand-in on an SGLang that has moe.w4a16_experts_gfx942: its scheme holds
    what it prepared of the kernel for the layer, and the stand-in notes, call by
    call, which of the two the scheme would run. ``off``: how far one value of the
    kernel's output is from triton_kernels' (the kernel adds in another order)."""

    def __init__(self, mlp, off: int = 0):
        self.mlp, self.kernel, self.off = mlp, object(), off
        scheme = SimpleNamespace(**{F.EXPERTS_KERNEL: self.kernel})
        self.experts = SimpleNamespace(scheme=scheme)
        self.paths = []

    def __call__(self, x, forward_batch):
        prepared = getattr(self.experts.scheme, F.EXPERTS_KERNEL)
        self.paths.append("triton_kernels" if prepared is None else "the kernel")
        out = self.mlp(x, forward_batch)
        if prepared is not None and self.off:
            out = out.clone()
            out[5, 2] = out[5, 2] + self.off
        return out

    @property
    def prepared(self) -> bool:
        return getattr(self.experts.scheme, F.EXPERTS_KERNEL) is self.kernel


def _with_the_experts_kernel(built, off: int = 0) -> list:
    """The MoE stand-ins of ``built``, each behind a ``_KernelMlp``."""
    mlps = []
    for layer in built.model.layers:
        if layer.is_layer_sparse:
            layer.mlp = _KernelMlp(layer.mlp, off)
            mlps.append(layer.mlp)
    return mlps


HOLDS_THE_EXPERTS = (
    "monokernel check: rank 0 holds SGLang's routed experts to triton_kernels in the "
    "steps it checks (%d layers): this SGLang runs them in moe.w4a16_experts_gfx942 "
    "otherwise, which adds the same products in another order"
)


def test_check_mode_holds_sglangs_routed_experts_to_triton_kernels(caplog):
    """The launches reproduce SGLang's routed experts on triton_kernels. On an SGLang
    that runs a step's rows in moe.w4a16_experts_gfx942, a held step takes them on
    triton_kernels wherever SGLang's own modules run in it (its own forward twice,
    the hand-offs' passes, the step's own), and the scheme has its kernel back after
    the step."""
    built = _built(_lm(_Trace()))
    built.check = True
    mlps = _with_the_experts_kernel(built)
    assert len(mlps) == sum(SPARSE)
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    for mlp in mlps:
        # at least SGLang's own forward twice and the step's pass, in either step
        assert len(mlp.paths) >= 6 and set(mlp.paths) == {"triton_kernels"}
        assert mlp.prepared
    # the rank says so once, and the steps are held as they were
    said = [r.getMessage() for r in _checks(caplog)]
    assert [line for line in said if "routed experts" in line] == [
        HOLDS_THE_EXPERTS % len(mlps)
    ]
    assert said[0] == HOLDS_THE_EXPERTS % len(mlps)
    assert IS_THE_MODELS in said and _violations(caplog) == []
    assert built._checked == {ROWS: 2}


def test_the_experts_kernel_is_put_back_where_a_held_step_fails():
    class Failing(F.Built):
        def _backbone(self, *args):
            if self._in_handoffs:
                return super()._backbone(*args)
            raise RuntimeError("the step's own pass fails")

    built = _built(_lm(_Trace()), cls=Failing)
    built.check = True
    mlps = _with_the_experts_kernel(built)
    with pytest.raises(RuntimeError, match="the step's own pass fails"):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert all(mlp.paths and mlp.prepared for mlp in mlps)


@pytest.mark.parametrize("how", ["serving", "captured", "before a graph is recorded"])
def test_sglangs_routed_experts_are_left_alone_in_a_step_not_held(
    how, monkeypatch, caplog
):
    """Only a held step moves SGLang's routed experts: a serving step, a step
    captured in a CUDA graph and a run before one is recorded take them as SGLang
    runs them."""
    if how == "captured":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    if how == "before a graph is recorded":
        monkeypatch.setattr(F, "_warming_up", lambda: True)
    built = _built(_lm(_Trace()))
    built.check = how != "serving"
    mlps = _with_the_experts_kernel(built)
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert [mlp.paths for mlp in mlps] == [["the kernel"]] * len(mlps)
    assert all(mlp.prepared for mlp in mlps)
    assert not [r for r in _checks(caplog) if "routed experts" in r.getMessage()]


def test_a_scheme_that_prepared_no_kernel_is_left_as_it_is():
    """An SGLang before moe.w4a16_experts_gfx942 has no such name on its scheme, and
    one that keeps triton_kernels for a layer (deterministic inference) holds None
    there: neither is written, in the block or after it. A dense layer has no
    routed experts."""

    before = SimpleNamespace(w13_triton_weight="w13")
    unprepared = SimpleNamespace(**{F.EXPERTS_KERNEL: None})
    prepared = SimpleNamespace(**{F.EXPERTS_KERNEL: "the layer's kernel"})
    layers = [
        _plain_layer(0, lambda x, forward_batch: x),
        _moe_layer(1, before),
        _moe_layer(2, unprepared),
        _moe_layer(3, prepared),
        SimpleNamespace(index=4, module=SimpleNamespace()),
    ]
    with F._experts_on_triton_kernels(layers) as changed:
        # the one layer it changed, with what puts its experts back on the kernel
        assert changed == {3: (prepared, "the layer's kernel")}
        assert vars(before) == {"w13_triton_weight": "w13"}
        assert vars(unprepared) == {F.EXPERTS_KERNEL: None}
        assert vars(prepared) == {F.EXPERTS_KERNEL: None}
    assert vars(before) == {"w13_triton_weight": "w13"}
    assert vars(unprepared) == {F.EXPERTS_KERNEL: None}
    assert vars(prepared) == {F.EXPERTS_KERNEL: "the layer's kernel"}


def _plain_layer(index: int, mlp):
    return SimpleNamespace(index=index, module=SimpleNamespace(mlp=mlp))


def _moe_layer(index: int, scheme):
    experts = SimpleNamespace(scheme=scheme)
    return _plain_layer(index, SimpleNamespace(experts=experts))


def test_a_layer_that_cannot_be_read_leaves_no_kernel_set_aside():
    """A layer the walk fails on stops it; the layers before it have their kernels
    back, and no block ran."""

    class Unreadable:
        index = 2

        @property
        def module(self):
            raise RuntimeError("no module here")

    first = SimpleNamespace(**{F.EXPERTS_KERNEL: "the first layer's kernel"})
    last = SimpleNamespace(**{F.EXPERTS_KERNEL: "the last layer's kernel"})
    ran = []
    with pytest.raises(RuntimeError, match="no module here"):
        with F._experts_on_triton_kernels(
            [_moe_layer(1, first), Unreadable(), _moe_layer(3, last)]
        ):
            ran.append(True)
    assert not ran
    assert vars(first) == {F.EXPERTS_KERNEL: "the first layer's kernel"}
    assert vars(last) == {F.EXPERTS_KERNEL: "the last layer's kernel"}


class _SameFfn(F.StandInFfn):
    """A launch for the check: SGLang's own FFN as it is."""

    is_launch = True


STANDARD = " ffn, 8 rows, against SGLang's standard path: out "
MOE_LAYERS = [i for i, sparse in enumerate(SPARSE) if sparse]


def test_check_mode_holds_a_launched_ffn_to_sglangs_standard_path(monkeypatch, caplog):
    """On an SGLang that runs the routed experts in its kernel, check mode holds a
    launched FFN's output twice: to SGLang's own with the experts on triton_kernels,
    bit for bit, and to SGLang's standard path within what the spec declares against
    it. Here the kernel's output is off triton_kernels' in one value a layer."""
    built = _built(_lm(_Trace()))
    built.check = True
    built.launches["ffn"] = _SameFfn()
    mlps = _with_the_experts_kernel(built, off=1)
    loose = {"ffn.out.rel": 0.9, "ffn.out.cosine": 0.0}
    monkeypatch.setattr(F, "STANDARD_PATH_BOUNDS", loose)
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    said = [r.getMessage() for r in _checks(caplog)]
    standard = [r for r in _checks(caplog) if STANDARD in r.getMessage()]
    # one line a MoE layer and none for the dense one; within the bound: no warning
    assert [r.levelno for r in standard] == [logging.INFO] * len(MOE_LAYERS)
    for i, r in zip(MOE_LAYERS, standard):
        assert r.getMessage().startswith(
            f"monokernel check: rank 0, layer {i}{STANDARD}1 of 128 values differ, "
            "max |diff| "
        )
        assert ", least row cosine " in r.getMessage()
    # the launch is SGLang's bit for bit on the triton_kernels path, and so the step
    held = [line for line in said if " ffn, 8 rows: " in line]
    assert len(held) == len(SPARSE)
    assert all(line.endswith("out bitwise; residual bitwise") for line in held)
    assert IS_THE_MODELS in said and _violations(caplog) == []
    for mlp in mlps:
        # the kernel ran once, for the standard path's reference, and is back
        assert mlp.paths.count("the kernel") == 1 and mlp.prepared
    assert built._held == {}
    # a bound the kernel's output is outside of: a warning a MoE layer, each one a
    # violation; the launch's own lines and the step's are as they were
    caplog.clear()
    monkeypatch.setattr(F, "STANDARD_PATH_BOUNDS", {"ffn.out.rel": 1e-9})
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    standard = [r for r in _checks(caplog) if STANDARD in r.getMessage()]
    assert [r.levelno for r in standard] == [logging.WARNING] * len(MOE_LAYERS)
    assert _violations(caplog) == _as_violations(standard)
    assert all(mlp.paths.count("the kernel") == 2 and mlp.prepared for mlp in mlps)


def test_the_standard_path_is_not_held_where_it_is_the_references_own(caplog):
    """An SGLang that runs the routed experts on triton_kernels (one before the
    kernel, or under deterministic inference): the reference is the standard path,
    and no second line is logged."""
    built = _built(_lm(_Trace()))
    built.check = True
    built.launches["ffn"] = _SameFfn()
    for layer in built.model.layers[2:]:
        # a scheme that prepared no kernel, on some of the MoE layers
        layer.mlp = _KernelMlp(layer.mlp)
        setattr(layer.mlp.experts.scheme, F.EXPERTS_KERNEL, None)
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    said = [r.getMessage() for r in _checks(caplog)]
    assert not [line for line in said if "standard path" in line]
    assert not [line for line in said if "routed experts" in line]
    assert len([line for line in said if " ffn, 8 rows: " in line]) == len(SPARSE)
    assert IS_THE_MODELS in said and _violations(caplog) == []


def test_the_standard_path_is_held_on_the_rows_routed_as_sglangs(monkeypatch, caplog):
    """A row the launch routed to other experts than SGLang's differs by
    construction and has its warning: the standard path is held on the others."""
    monkeypatch.setattr(F, "STANDARD_PATH_BOUNDS", {"ffn.out.rel": 1e-9})
    built = _built(_lm(_Trace()))
    layer = built.view.layers[3]
    ref = torch.arange(32, dtype=torch.float32).reshape(4, 8).to(torch.bfloat16)
    out = ref.clone()
    out[1, 2] += 1
    same = torch.tensor([True, False, True, True])
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built._log_standard(layer, 4, out, ref, same)  # the row that differs is out
        built._log_standard(layer, 4, out, ref, None)  # every row is held
        built._log_standard(layer, 4, out, ref, torch.zeros(4, dtype=torch.bool))
    head = "monokernel check: rank 0, layer 3 ffn, 4 rows, against SGLang's standard "
    assert [(r.levelno, r.getMessage()) for r in _checks(caplog)] == [
        (logging.INFO, head + "path: out bitwise"),
        (logging.WARNING, head + "path: out " + F._against(out, ref)),
        (logging.INFO, head + "path: out not compared (no row has SGLang's experts)"),
    ]
    assert len(_violations(caplog)) == 1


def test_the_spec_states_the_standard_path_beside_the_launches_bounds(monkeypatch):
    """The spec's Numerics: the standard path's bounds and what the launches
    declare against check mode's reference, each under its own name."""
    assert F.bounds() == {} and F.numerics() == F.STANDARD_PATH_BOUNDS
    assert set(F.STANDARD_PATH_BOUNDS) == {"ffn.out.rel", "ffn.out.cosine"}
    monkeypatch.setattr(F, "bounds", lambda: {"front.q.rel": 1e-3})
    assert F.numerics() == {**F.STANDARD_PATH_BOUNDS, "front.q.rel": 1e-3}
    # one name, two references: not merged
    monkeypatch.setattr(F, "bounds", lambda: {"ffn.out.rel": 1e-3})
    with pytest.raises(ValueError, match="ffn.out.rel: declared by a launch and"):
        F.numerics()


def test_check_mode_names_a_difference(caplog):
    """The check's own check: one value of one layer's FFN input is another."""

    class Changed(F.Built):
        def _ffn(self, layer, projected, forward_batch):
            if layer.index == 3:
                projected = projected.clone()
                projected[5, 2] = (projected[5, 2] + 1) % PRIME
            return super()._ffn(layer, projected, forward_batch)

    built = _built(_lm(_Trace()), cls=Changed)
    built.check = True
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    checks = _checks(caplog)
    # the runs through the FFN hand-off do not take the changed path; the front's,
    # the select's and the core's alone and the step itself do
    assert [r.levelno for r in checks] == [
        logging.INFO,
        logging.WARNING,
        logging.WARNING,
        logging.WARNING,
        logging.INFO,
        logging.INFO,
        logging.INFO,
        logging.WARNING,
    ]
    message = checks[7].getMessage()
    assert message.startswith(
        "monokernel check: rank 0, step 1 of 8 rows: hidden: 1 of 128 values differ, "
        "max |diff| "
    )
    # the capture after layer 3 differs too; SGLang's two runs still agree
    assert "captured 1: " in message and "captured 0: " not in message
    assert message.endswith("SGLang's own forward repeats itself bit for bit")
    # each of the four once more, as the line a serving test greps
    assert len(_violations(caplog)) == 4
    assert _violations(caplog) == _as_violations(checks)


def test_check_mode_names_a_hand_off_that_is_not_the_models(caplog):
    """The check's own check on a hand-off: the residual before the attention
    written back in place of the one after it."""

    class Stale(F.StandInFfn):
        def __call__(self, layer, attn, residual, forward_batch):
            out, _ = super().__call__(layer, attn, residual.clone(), forward_batch)
            return out, residual

    built = _built(_lm(_Trace()))
    built.check = True
    built.standins["ffn"] = Stale()
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    checks = _checks(caplog)
    # the runs through the FFN hand-off differ (the whole hand-off's is over it);
    # the front's, the select's and the core's alone and the step itself (no
    # hand-off in use) are still SGLang's
    assert [r.levelno for r in checks] == [
        logging.WARNING,
        logging.INFO,
        logging.INFO,
        logging.INFO,
        logging.WARNING,
        logging.WARNING,
        logging.WARNING,
        logging.INFO,
    ]
    assert (
        checks[0]
        .getMessage()
        .startswith(HAND_OFF % "ffn" + "own modules: hidden: 128 of 128 values differ")
    )
    assert checks[4].getMessage().startswith(HAND_OFF % ALL_FOUR + "own modules")
    assert checks[5].getMessage().startswith(HAND_OFF % WHOLE_HAND_OFF)
    assert checks[6].getMessage().startswith(HAND_OFF % ENDS_HAND_OFF)
    assert len(_violations(caplog)) == 4
    assert _violations(caplog) == _as_violations(checks)
    assert built.launches == {}


class _Launch(F.StandInFfn):
    """A launch for the check: SGLang's own FFN, but one value of layer 3's output."""

    is_launch = True

    def __call__(self, layer, attn, residual, forward_batch):
        out, residual = super().__call__(layer, attn, residual, forward_batch)
        if layer.index == 3:
            out = out.clone()
            out[5, 2] = (out[5, 2] + 1) % PRIME
        return out, residual


def test_check_mode_holds_a_launch_to_sglangs_own_on_the_same_input(caplog):
    built = _built(_lm(_Trace()))
    built.check = True
    built.launches["ffn"] = _Launch()
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    # once a layer: the pass through the front hand-off does not hold the launch again
    records = [r for r in _checks(caplog) if " ffn, 8 rows: " in r.getMessage()]
    assert len(records) == len(SPARSE)
    # a launch that declares no bound is bitwise: its difference is a warning
    assert [r.levelno for r in records] == [
        logging.WARNING if i == 3 else logging.INFO for i in range(len(SPARSE))
    ]
    layers = [r.getMessage() for r in records]
    for i, message in enumerate(layers):
        assert message.startswith(f"monokernel check: rank 0, layer {i} ffn, 8 rows: ")
        if i == 3:
            assert "out 1 of 128 values differ, max |diff| " in message
            assert ", least row cosine " in message
            assert message.endswith("; residual bitwise")
        else:
            # a later layer starts from layer 3's output, and is still held to
            # SGLang's own on that input
            assert message.endswith("out bitwise; residual bitwise")
    # a launch that declares no bound: the step that is not the model's is a warning
    step = [r for r in _checks(caplog) if "step 1 of 8 rows: hidden" in r.getMessage()]
    assert [r.levelno for r in step] == [logging.WARNING]
    assert "hidden: 1 of 128 values differ" in step[0].getMessage()
    # the layer's line and the step's are violations; the layers that are SGLang's
    # on their input are not
    violations = [message for _, message in _violations(caplog)]
    assert VIOLATION + layers[3][len("monokernel check: ") :] in violations
    assert VIOLATION + step[0].getMessage()[len("monokernel check: ") :] in violations
    assert not [
        v for v in violations if ", layer 2 ffn, " in v or ", layer 4 ffn, " in v
    ]
    assert _violations(caplog) == _as_violations(_checks(caplog))


def test_check_mode_holds_a_launch_to_the_bounds_it_declares(caplog):
    built = _built(_lm(_Trace()))
    built.check = True
    built.launches["ffn"] = _Launch()
    # one value of 128 off by one in layer 3: within a loose bound, outside a tight one
    built.bounds = {"ffn.out.rel": 0.5, "ffn.residual.max_abs": 0.0}
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
        built.bounds = {"ffn.out.rel": 1e-6}
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    records = [
        r for r in _checks(caplog) if ", layer 3 ffn, 8 rows: " in r.getMessage()
    ]
    assert [r.levelno for r in records] == [logging.INFO, logging.WARNING]
    assert ", rel " in records[0].getMessage()
    # the step differs from the model's with a launch that may: said, not as an error
    steps = [r for r in _checks(caplog) if ", with launches: " in r.getMessage()]
    assert [r.levelno for r in steps] == [logging.INFO, logging.INFO]
    assert "hidden: 1 of 128 values differ" in steps[0].getMessage()
    # the hand-offs of the other segments are then held to this forward's own pass
    # (the launch in it, the same bits every time), not to SGLang's
    handoffs = [r for r in _checks(caplog) if ", hand-off " in r.getMessage()]
    assert [r.levelno for r in handoffs] == [logging.INFO] * 6
    assert {r.getMessage().split(", hand-off ")[1] for r in handoffs} == {
        f"{name} around SGLang's own modules: bit for bit this forward's own"
        for name in ("front", "select", "core")
    }


def test_an_output_is_within_what_its_segment_declares():
    ref = torch.arange(32, dtype=torch.float32).reshape(4, 8).to(torch.bfloat16)
    got = ref.clone()
    got[1, 2] += 1
    declared = {"ffn.out.rel": 0.1, "front.index_q.max_abs": 2.0}
    assert F._within({}, "ffn", "out", ref, ref.clone())
    assert not F._within({}, "ffn", "out", got, ref)  # nothing declared: its bits
    assert F._within(declared, "ffn", "out", got, ref)
    assert not F._within({"ffn.out.rel": 1e-4}, "ffn", "out", got, ref)
    assert not F._within(declared, "ffn", "residual", got, ref)  # another output
    assert F._within(declared, "front", "index q", got, ref)
    assert not F._within({"ffn.out.cosine": 0.99999}, "ffn", "out", -ref, ref)
    assert not F._within(declared, "ffn", "out", got[:2], ref)


def test_a_bound_holds_the_finite_values_and_the_others_sit_where_sglangs_do():
    ref = torch.arange(32, dtype=torch.float32).reshape(4, 8).to(torch.bfloat16)
    ref[0, 1], ref[2, 3], ref[3, 0] = float("nan"), float("inf"), float("-inf")
    got = ref.clone()
    got[1, 2] += 1
    declared = {"ffn.out.rel": 0.1}
    # the same NaN and Infs in the same places: the bound holds the rest
    assert F._within(declared, "ffn", "out", got, ref)
    assert not F._within({"ffn.out.rel": 1e-4}, "ffn", "out", got, ref)
    assert F._against(got, ref).startswith(
        "1 of 32 values differ, max |diff| 1 at max |ref| 31 (of the finite ones; 3 "
        "places hold a NaN or an Inf, as SGLang's are), rel "
    )
    # a NaN made finite, a finite value made a NaN, an Inf of the other sign, an Inf
    # for a NaN: none is within any bound
    for row, col, value in ((0, 1, 5.0), (1, 1, float("nan")), (2, 3, float("-inf"))):
        bad = ref.clone()
        bad[row, col] = value
        assert not F._within({"ffn.out.rel": 1e9}, "ffn", "out", bad, ref), (row, col)
        assert "NOT as SGLang's are" in F._against(bad, ref)
    bad = ref.clone()
    bad[0, 1] = float("inf")
    assert not F._within({"ffn.out.rel": 1e9}, "ffn", "out", bad, ref)
    # without any, the text is as before
    fine = torch.ones(2, 4, dtype=torch.bfloat16)
    assert F._difference(fine * 2, fine) == (
        "8 of 8 values differ, max |diff| 1 at max |ref| 1"
    )


def test_check_mode_logs_the_first_steps_state_on_rank_0(monkeypatch, caplog):
    """What the launches will read beside the weights: the batch's row tensors, the
    attention backend's caches and its position-to-slot table."""
    import sglang.srt.model_executor.forward_context as forward_context

    cache = torch.empty(64, 1, 128, dtype=torch.bfloat16)
    pool = SimpleNamespace(
        page_size=1,
        main_pool=SimpleNamespace(kv_cache_layout="nhd"),
        layer_router=SimpleNamespace(
            read=lambda layer: SimpleNamespace(kv=lambda: (cache, cache))
        ),
        get_index_k_buffer=lambda layer: cache,
    )
    sparse = SimpleNamespace(
        kv_pool=pool,
        req_to_token=torch.zeros(2, 32, dtype=torch.int32),
        block_size_k=128,
        topk_blocks=16,
        # a verify step's per-row lengths and requests, as the backend spreads them
        _linear_verify_meta=SimpleNamespace(
            seq_lens=torch.arange(ROWS), req_pool_indices=torch.zeros(ROWS).long()
        ),
    )
    monkeypatch.setattr(
        forward_context,
        "get_forward_context",
        lambda: SimpleNamespace(attn_backend=SimpleNamespace(sparse=sparse)),
    )
    built = _built(_lm(_Trace()))
    built.check = True
    batch = _batch()
    batch.positions, batch.out_cache_loc = POSITIONS, POSITIONS + 1
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, batch)
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    state = [
        r.getMessage().split("step of 8 rows: ", 1)[1]
        for r in caplog.records
        if "monokernel check, step of" in r.getMessage()
    ]
    # once: the first eager step of the width
    assert len([x for x in state if x.startswith("batch.positions: ")]) == 1
    assert any(
        x.startswith("batch.out_cache_loc: int64 (8,) contiguous") for x in state
    )
    assert "sparse.block_size_k = 128" in state and "sparse.max_kv_len = '?'" in state
    assert any(x.startswith("sparse.req_to_token: int32 (2, 32)") for x in state)
    for field in ("seq_lens", "req_pool_indices"):
        line = f"sparse._linear_verify_meta.{field}: int64 (8,) contiguous"
        assert any(x.startswith(line) for x in state)
    assert any(
        x.startswith("pool layer 0 (K, V).1: bfloat16 (64, 1, 128)") for x in state
    )
    assert any(
        x.startswith("pool layer 0 index K: bfloat16 (64, 1, 128)") for x in state
    )
    assert "pool.page_size = 1, main pool SimpleNamespace, layout 'nhd'" in state


def test_a_state_that_cannot_be_read_does_not_stop_the_step(monkeypatch, caplog):
    # the log says so and the step goes on
    def unreadable(forward_batch):
        raise RuntimeError("no such attribute")

    monkeypatch.setattr(F, "_step_state", unreadable)
    built = _built(_lm(_Trace()))
    built.check = True
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        out = built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert tuple(out.shape) == (ROWS, WIDTH)
    state = [
        r.getMessage()
        for r in caplog.records
        if "monokernel check, step of" in r.getMessage()
    ]
    assert len(state) == 1 and "could not be read: " in state[0]


def _build(monkeypatch, launch=None, widths=(8, 16), lm=None, view=None):
    """``forward.build`` as rank 0 of a server, over the stand-in model (or ``lm``,
    viewed by ``view``)."""
    import sglang.srt.distributed as distributed

    lm = lm or _lm(_Trace())
    monkeypatch.setattr(
        distributed, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    monkeypatch.setattr(W, "model_view", view or (lambda model: _built(model).view))
    # the segments this build runs as launches, in place of the served set
    monkeypatch.setattr(F, "LAUNCHES", tuple(launch.split(",")) if launch else ())
    ctx = SimpleNamespace(widths=widths, deadline_s=60.0, copies={})
    return F.build(lm, None, ctx)


def test_build_logs_what_this_rank_built(monkeypatch, caplog):
    monkeypatch.delenv("SGLANG_AMD_MONO_CHECK", raising=False)
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built = _build(monkeypatch)
    assert built.widths == (8, 16) and built.launches == {}
    assert [r.getMessage() for r in caplog.records] == [
        "monokernel minimax_m31 on gfx942: rank 0 built widths [8, 16]: no launch: "
        "every segment (entry, front, select, core, ffn, tail) of 60 layers runs SGLang's "
        "own modules"
    ]


def test_build_says_how_check_mode_logs(monkeypatch, caplog):
    monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", "1")
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built = _build(monkeypatch)
    assert built.check
    assert caplog.records[-1].getMessage() == (
        "monokernel check: rank 0 holds every eager step to SGLang's own forward; "
        "it logs a width's first 4 steps and its every 100th, and every step that "
        "differs"
    )


def _walkable(**changes):
    layer = SimpleNamespace(_norm_quant=None, _can_fuse_mega_moe_epilogue=lambda: False)
    lm = SimpleNamespace(
        pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
        model=SimpleNamespace(layers=[layer, layer]),
    )
    for name, value in changes.items():
        owner = lm.pp_group if name.startswith("is_") else layer
        setattr(owner, name, value)
    return lm


def test_the_walk_refuses_a_model_it_does_not_reproduce():
    assert F.walk_reasons(_walkable()) == []
    assert F.walk_reasons(_walkable(is_last_rank=False)) == [
        "the forward runs the whole layer stack on one pipeline rank"
    ]
    assert F.walk_reasons(_walkable(_norm_quant=object())) == [
        "the layers' norms quantize for the GEMMs (gfx950's path)"
    ]
    assert F.walk_reasons(_walkable(_can_fuse_mega_moe_epilogue=lambda: True)) == [
        "the layers fuse the next layer's norm into the MoE (MegaMoE)"
    ]


# ------------------------------------------------------------ whole requests only
@pytest.mark.parametrize(
    "served, launched",
    [
        ((8, 16, 24, 32), (8, 16, 24, 32)),  # a graph of every size, or no graph
        ((8, 16), (8, 16)),  # graphs of one and two requests
        ((8, 16, 32), (8, 16)),  # sizes 1 2 4: three requests pad into the graph of 4
        ((16, 32), ()),  # sizes 2 4: one request pads into the graph of 2
        ((8, 24, 32), (8,)),
    ],
)
def test_a_launch_takes_the_widths_no_step_pads_into(served, launched):
    assert F.whole_request_widths(served) == launched


def _step(rows: int):
    """A step of ``rows`` rows: (plan, input ids, positions)."""
    plan = SimpleNamespace(key=SimpleNamespace(rows=rows))
    return plan, torch.arange(rows) * 7 + 3, torch.arange(rows) + 100


def test_a_width_a_smaller_step_pads_into_runs_sglangs_own_modules():
    """The served widths are 16 and 32, as with graphs of two and four requests only:
    a step of one request replays in the graph of two, with a padded request."""
    plan, ids, positions = _step(16)
    their_trace = _Trace()
    theirs = minimax_m3_vl.MiniMaxM3SparseForConditionalGeneration.forward(
        _lm(their_trace), ids, positions, _batch()
    )
    trace = _Trace()
    built = _built(_lm(trace), widths=(16, 32))
    front, ffn = _Front(), _Ffn()
    built.launches.update(front=front, ffn=ffn)
    assert built.launch_widths == ()
    ours = built.forward(plan, ids, positions, _batch())
    assert trace.calls == their_trace.calls and _digest(ours) == _digest(theirs)
    assert front.ran == ffn.ran == []
    assert built.summary() == (
        "front: a launch's hand-off around SGLang's own modules (test hook) in 0 "
        "layers; ffn: a launch's hand-off around SGLang's own modules (test hook) in "
        "0 layers; SGLang's own modules for entry, select, core, tail; steps of [16, 32] rows "
        "run SGLang's own modules throughout (a step of fewer requests pads into "
        "their graphs)"
    )


def test_the_widths_below_a_gap_still_take_the_launch():
    built = _built(_lm(_Trace()), widths=(8, 16, 32))
    ffn = _Ffn()
    built.launches["ffn"] = ffn
    assert built.launch_widths == (8, 16)
    built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert ffn.ran == list(range(len(SPARSE)))
    assert built.summary().endswith(
        "; steps of [32] rows run SGLang's own modules throughout (a step of fewer "
        "requests pads into their graphs)"
    )


def test_check_mode_counts_the_steps_of_each_width(caplog):
    built = _built(_lm(_Trace()), widths=(8, 16))
    built.check = True
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        for rows in (8, 16, 8, 8, 8, 8, 16):
            plan, ids, positions = _step(rows)
            built.forward(plan, ids, positions, _batch())
    steps = [
        r.getMessage().split(": ", 2)[1]
        for r in _checks(caplog)
        if "the hidden states" in r.getMessage()
    ]
    # a width's first four steps are logged; its fifth is not (it would be, differing)
    assert steps == [
        "rank 0, step 1 of 8 rows",
        "rank 0, step 1 of 16 rows",
        "rank 0, step 2 of 8 rows",
        "rank 0, step 3 of 8 rows",
        "rank 0, step 4 of 8 rows",
        "rank 0, step 2 of 16 rows",
    ]
    assert built._checked == {8: 5, 16: 2}


# ------------------------------------------------------------ a launched front
class _FrontLaunch(F.StandInFront):
    """A launch for the check: SGLang's own front, with the cache rows it wrote (the
    stand-in attention writes none: three constant rows) and, where ``off`` names a
    layer, one value of that layer's q another."""

    is_launch = True

    def __init__(self, off=None):
        self.off = off

    def written(self, layer, forward_batch):
        return [torch.full((ROWS, 4), float(i)) for i in range(3)]

    def __call__(self, layer, value, residual, positions, forward_batch):
        out = super().__call__(layer, value, residual, positions, forward_batch)
        if layer.index != self.off:
            return out
        residual, q, idx_q = out
        q = q.clone()
        q[5, 2] = (q[5, 2] + 1) % PRIME
        return residual, q, idx_q


FRONT_BITWISE = (
    "residual bitwise; q bitwise; index q bitwise; K bitwise; V bitwise; index K "
    "bitwise"
)


def test_check_mode_holds_a_front_launch_to_sglangs_own_on_the_same_input(caplog):
    built = _built(_lm(_Trace()))
    built.check = True
    built.launches["front"] = _FrontLaunch()
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    records = [r for r in _checks(caplog) if " front, 8 rows: " in r.getMessage()]
    assert [r.getMessage() for r in records] == [
        f"monokernel check: rank 0, layer {i} front, 8 rows: {FRONT_BITWISE}"
        for i in range(len(SPARSE))
    ]
    # the step is still the model's, and the FFN hand-off behind the launch too
    rest = [r.getMessage() for r in _checks(caplog) if r not in records]
    assert rest == [
        HAND_OFF % "ffn" + "own modules: bit for bit SGLang's",
        HAND_OFF % "select" + "own modules: bit for bit SGLang's",
        HAND_OFF % "core" + "own modules: bit for bit SGLang's",
        IS_THE_MODELS,
    ]


def test_check_mode_names_the_output_a_front_launch_gets_wrong(caplog):
    built = _built(_lm(_Trace()))
    built.check = True
    built.launches["front"] = _FrontLaunch(off=2)
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    records = [r for r in _checks(caplog) if " front, 8 rows: " in r.getMessage()]
    assert [r.levelno for r in records] == [
        logging.WARNING if i == 2 else logging.INFO for i in range(len(SPARSE))
    ]
    message = records[2].getMessage()
    assert message.startswith(
        "monokernel check: rank 0, layer 2 front, 8 rows: residual bitwise; q 1 of "
        "128 values differ, max |diff| "
    )
    assert message.endswith("; index q bitwise; K bitwise; V bitwise; index K bitwise")
    # the layers after it start from its output and are held to SGLang's on that
    assert records[3].getMessage().endswith(FRONT_BITWISE)
    # the one layer's line is a violation, with what it names
    front = [v for v in _violations(caplog) if " front, 8 rows: " in v[1]]
    assert front == [(logging.ERROR, VIOLATION + message[len("monokernel check: ") :])]


class _BlankedFrontLaunch(_FrontLaunch):
    """A front launch with caches for the check: it notes the layers whose rows were
    blanked, and that each was before its launch."""

    def __init__(self):
        super().__init__()
        self.blanked, self.launched_blank = [], []

    def blank(self, layer, forward_batch):
        self.blanked.append(layer.index)

    def __call__(self, layer, value, residual, positions, forward_batch):
        self.launched_blank.append(layer.index in self.blanked)
        return super().__call__(layer, value, residual, positions, forward_batch)


def test_check_mode_blanks_a_front_launchs_cache_rows_before_the_pass(caplog):
    """A launch that wrote none of a step's cache rows would show the rows SGLang's
    own forward left there: check mode blanks every layer's before the pass the step
    returns, once, and not where it does not run."""
    built = _built(_lm(_Trace()))
    built.check = True
    launch = built.launches["front"] = _BlankedFrontLaunch()
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert launch.blanked == list(range(len(SPARSE)))
    # the hand-off passes behind the launch run it too, before the blank; the pass
    # the step returns is the last, after it
    earlier = len(launch.launched_blank) - len(SPARSE)
    assert earlier > 0 and earlier % len(SPARSE) == 0
    assert launch.launched_blank == [False] * earlier + [True] * len(SPARSE)
    # the step is still the model's
    assert IS_THE_MODELS in [r.getMessage() for r in _checks(caplog)]
    # no check mode: nothing is blanked
    built = _built(_lm(_Trace()))
    launch = built.launches["front"] = _BlankedFrontLaunch()
    built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert launch.blanked == [] and launch.launched_blank == [False] * len(SPARSE)
    # a launch without caches of its own to blank (a hand-off's stand-in): no call
    built = _built(_lm(_Trace()))
    built.check = True
    built.launches["front"] = _FrontLaunch()
    built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())


def test_a_quiet_step_logs_only_a_launch_that_differs(caplog):
    built = _built(_lm(_Trace()))
    built.check = True
    built.launches["front"] = _FrontLaunch(off=2)
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        for _ in range(5):
            built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    fifth = [r for r in _checks(caplog) if " front, 8 rows: " in r.getMessage()][
        4 * len(SPARSE) :
    ]
    assert [r.levelno for r in fifth] == [logging.WARNING]
    assert ", layer 2 front, " in fifth[0].getMessage()


# ------------------------------------------------------------ the front launch
FRONT_ARGS = (
    "x",
    "res",
    "res_out",
    "norm_w",
    "w",
    "ws",
    "q_w",
    "k_w",
    "iq_w",
    "ik_w",
    "rope",
    "positions",
    "locs",
    "q_out",
    "iq_out",
    "k_pool",
    "v_pool",
    "ik_pool",
    # the rows the RoPE table and the caches hold: numbers, the others are addresses
    "rope_rows",
    "slots",
)
FRONT_LAYERS = 3
POOL_SLOTS = 64
ROPE_POSITIONS = 64


class _Kernel:
    """A compiled launch that records what it was called with."""

    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def __call__(self, *args):
        self.calls.append((self.name, args))


def _host_scratch(nbytes, rank, device):
    """``forward._uncached`` without a card: (an owner that says what was asked of
    it, the bytes)."""
    owner = SimpleNamespace(nbytes=nbytes, rank=rank, device=device)
    return owner, torch.zeros(nbytes, dtype=torch.uint8)


def _front_launch(
    monkeypatch, widths=(8, 16), layout="nhd", pool_dtype=torch.bfloat16, rotary=None
):
    """``FrontLaunch`` over a view of tensors of the sizes a launch reads (their
    values are never read: the kernels record their arguments), a RoPE table of
    ``ROPE_POSITIONS`` positions and caches of ``POOL_SLOTS`` slots: (the launch, the
    view, the pools a layer, the calls, the copies). With ``rotary``, a stand-in for
    SGLang's rotary embedding, the table is its table and every layer's module
    holds it."""
    import sglang.srt.model_executor.forward_context as forward_context

    from sgl_amd_mono.common import arch

    monkeypatch.setattr(arch, "GFX942", True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "stream")
    # no card here: the scratch a launch asks the device's uncached memory for
    monkeypatch.setattr(F, "_uncached", _host_scratch)
    cos_sin = torch.arange(ROPE_POSITIONS * 64, dtype=torch.float32) / 7
    cos_sin = cos_sin.reshape(ROPE_POSITIONS, 64)
    if rotary is not None:
        cos_sin = rotary.cos_sin_cache

    def attention():
        head = lambda: torch.empty(W.KV_ROWS, dtype=torch.bfloat16)  # noqa: E731
        return W.Attention(
            norm=torch.empty(W.HIDDEN, dtype=torch.bfloat16),
            # the fused projection: 20 heads' rows of FP8, a scale a 128 x 128 block
            qkv=W.Fp8Linear(
                weight=torch.empty(20 * W.KV_ROWS, W.HIDDEN, dtype=torch.uint8),
                scale=torch.empty(20, W.HIDDEN // 128),
            ),
            q_norm=head(),
            k_norm=head(),
            index_q_norm=head(),
            index_k_norm=head(),
            cos_sin=cos_sin,
            o=W.Fp8Linear(weight=torch.empty(16), scale=torch.empty(16)),
        )

    def module(i):
        # SGLang numbers the caches by the attention's layer id
        attn = SimpleNamespace(attn=SimpleNamespace(layer_id=i))
        if rotary is not None:
            attn.rotary_emb = rotary
        return SimpleNamespace(self_attn=attn)

    layers = tuple(
        W.Layer(index=i, module=module(i), attention=attention(), ffn=None)
        for i in range(FRONT_LAYERS)
    )
    view = W.Model(
        layers=layers,
        embedding=torch.empty(4, 4, dtype=torch.bfloat16),
        final_norm=None,
        lm_head=None,
    )
    pools = {
        i: tuple(
            torch.arange(POOL_SLOTS * 128, dtype=torch.float32)
            .reshape(POOL_SLOTS, 1, 128)
            .add(1000 * (3 * i + part))
            .to(pool_dtype)
            for part in range(3)
        )
        for i in range(FRONT_LAYERS)
    }
    pool = SimpleNamespace(
        main_pool=SimpleNamespace(kv_cache_layout=layout),
        layer_router=SimpleNamespace(
            read=lambda i: SimpleNamespace(kv=lambda: pools[i][:2])
        ),
        get_index_k_buffer=lambda i: pools[i][2],
    )
    sparse = SimpleNamespace(
        kv_pool=pool, req_to_token=torch.zeros(3, 40, dtype=torch.int32)
    )
    monkeypatch.setattr(
        forward_context,
        "get_forward_context",
        lambda: SimpleNamespace(attn_backend=SimpleNamespace(sparse=sparse)),
    )
    calls, copies = [], {}
    budget = {"lds_bytes": 52224, "registers": 208, "accum_offset": 0, "stack": 0}
    launch = F.FrontLaunch(
        view,
        widths,
        60.0,
        copies,
        compile=lambda _, name: (_Kernel(name, calls), budget),
    )
    return launch, view, pools, calls, copies


def _front_step(rows=8):
    value = torch.zeros(rows, W.HIDDEN, dtype=torch.bfloat16)
    residual = torch.ones(rows, W.HIDDEN, dtype=torch.bfloat16)
    positions = torch.arange(rows) + 100
    batch = SimpleNamespace(out_cache_loc=torch.arange(rows) * 3 + 1)
    return value, residual, positions, batch


def test_the_front_launch_passes_the_kernel_its_arguments_in_order(monkeypatch):
    from sgl_amd_mono.common import guard
    from sgl_amd_mono.minimax_m31.gfx942.stages import front

    # the kernel's parameters, as this module orders its arguments
    assert front.FRONT_ARGS == FRONT_ARGS
    launch, view, pools, calls, copies = _front_launch(monkeypatch)
    value, residual, positions, batch = _front_step()
    layer = view.layers[1]
    out, q, index_q = launch(layer, value, residual, positions, batch)
    (name, args), a = calls[0], layer.attention
    assert name == front.front_name(front.FrontBuild(rows=8, add=True))
    # ... then the scratch, the guard block, the stream and the launch's salt
    assert len(args) == len(FRONT_ARGS) + 4 and args[-2] == "stream"
    assert args[-1] == layer.index == 1
    key = front.FrontBuild(rows=8, add=True)
    # every tensor holds the bytes the launch reads or writes of it
    assert front.front_bytes(key, ROPE_POSITIONS, POOL_SLOTS) == {
        name: nbytes
        for names, nbytes in (
            (("x", "res", "res_out"), 8 * W.HIDDEN * 2),
            (("norm_w",), W.HIDDEN * 2),
            (("w",), 2560 * W.HIDDEN),
            (("ws",), 20 * 48 * 4),
            (("q_w", "k_w", "iq_w", "ik_w"), 256),
            (("rope",), ROPE_POSITIONS * 128),
            (("positions", "locs"), 8 * 8),
            (("q_out",), 8 * W.Q_ROWS * 2),
            (("iq_out",), 8 * 256),
            (("k_pool", "v_pool", "ik_pool"), POOL_SLOTS * 256),
            (("scratch",), front.front_scratch_bytes(key)),
            (("epoch",), launch.guard.numel() * 4),
        )
        for name in names
    }
    named = dict(zip(FRONT_ARGS, args))
    expected = dict(
        x=value,
        res=residual,
        res_out=out,
        norm_w=a.norm,
        w=a.qkv.weight,
        ws=a.qkv.scale,
        q_w=a.q_norm,
        k_w=a.k_norm,
        iq_w=a.index_q_norm,
        ik_w=a.index_k_norm,
        rope=launch.rope,
        positions=positions,
        locs=batch.out_cache_loc,
        q_out=q,
        iq_out=index_q,
        k_pool=pools[1][0],
        v_pool=pools[1][1],
        ik_pool=pools[1][2],
    )
    assert named == {
        **{n: t.data_ptr() for n, t in expected.items()},
        "rope_rows": ROPE_POSITIONS,
        "slots": POOL_SLOTS,
    }
    # the guard block's epoch word is raised before a pass's first launch
    assert args[-3] == launch.guard.data_ptr() and int(launch.guard[0]) == 1
    assert args[-4] == launch._buffers[8].scratch.data_ptr()
    assert launch._buffers[8].scratch.numel() == front.front_scratch_bytes(key)
    ticks = guard.deadline_ticks(60.0)
    low, high = (int(x) for x in launch.guard[guard.GUARD_DEADLINE :][:2])
    assert (high << 32) | (low & 0xFFFFFFFF) == ticks
    # the outputs are the width's buffers, of the shapes SGLang's attention reads
    assert tuple(out.shape) == (8, W.HIDDEN) and out is not residual
    assert tuple(q.shape) == (8, W.Q_ROWS) and tuple(index_q.shape) == (8, W.KV_ROWS)
    assert out.dtype == q.dtype == index_q.dtype == torch.bfloat16
    # the RoPE table is SGLang's own conversion of its f32 one, copied once and said
    assert copies == {("rope_bf16", 0): launch.rope}
    cos_sin = view.layers[0].attention.cos_sin
    assert torch.equal(launch.rope, cos_sin.to(torch.bfloat16))
    assert launch.errors() == {"deadline": 0, "peer": 0, "fault": 0}


def test_the_front_launch_norms_the_embeddings_without_an_add(monkeypatch):
    launch, view, _, calls, _ = _front_launch(monkeypatch)
    value, _, positions, batch = _front_step()
    out, _, _ = launch(view.layers[0], value, None, positions, batch)
    # layer 0's residual is the embeddings themselves
    assert out is value
    from sgl_amd_mono.minimax_m31.gfx942.stages import front

    name, args = calls[0]
    assert name == front.front_name(front.FrontBuild(rows=8, add=False))
    assert args[0] == value.data_ptr()
    # the kernel without the add reads no residual and writes none: a spare buffer
    spare = launch._buffers[8].residual[0].data_ptr()
    assert args[1] == args[2] == spare


def test_the_front_launch_never_writes_the_residual_it_reads(monkeypatch):
    """SGLang's seam may update the stream's residual in place, so layer i's input
    residual can be the buffer layer i - 1's launch wrote."""
    launch, view, _, calls, _ = _front_launch(monkeypatch)
    value, residual, positions, batch = _front_step()
    for layer in view.layers[1:]:
        residual, _, _ = launch(layer, value, residual, positions, batch)
    for _, args in calls:
        assert args[1] != args[2]
    # one epoch for the pass, a salt a layer
    assert len(calls) == FRONT_LAYERS - 1 and int(launch.guard[0]) == 1
    assert [args[-1] for _, args in calls] == list(range(1, FRONT_LAYERS))
    # the next pass over the layers is the next epoch
    residual = None
    for layer in view.layers:
        residual, _, _ = launch(layer, value, residual, positions, batch)
    assert int(launch.guard[0]) == 2


def test_the_front_launch_builds_two_kernels_a_width(monkeypatch):
    launch, view, _, _, _ = _front_launch(monkeypatch, widths=(8, 16, 24))
    assert sorted(launch._kernels) == [
        (rows, add) for rows in (8, 16, 24) for add in (False, True)
    ]
    assert launch.describe() == (
        "6 kernels (widths [8, 16, 24], with and without the residual add), at most "
        "52224 B of LDS and 208 registers"
    )
    assert launch.covers(view.layers[0], 16) and not launch.covers(view.layers[0], 32)


def test_the_front_launch_keeps_its_scratch_in_uncached_memory(monkeypatch):
    """The workgroups of a launch hand rows on through the scratch: it is the
    device's uncached memory, a buffer a width, kept for as long as the launch."""
    from sgl_amd_mono.minimax_m31.gfx942.stages import front

    launch, view, _, _, _ = _front_launch(monkeypatch)
    for rows in (8, 16):
        buffers = launch._buffers[rows]
        nbytes = front.front_scratch_bytes(front.FrontBuild(rows=rows))
        owner = buffers.uncached
        assert (owner.nbytes, owner.rank) == (nbytes, 0)
        assert owner.device == view.embedding.device
        assert (
            buffers.scratch.dtype == torch.uint8 and buffers.scratch.numel() == nbytes
        )
        assert not buffers.scratch.any()
    # the rank whose memory it is
    monkeypatch.setattr(F, "_uncached", _host_scratch)
    other = F.FrontLaunch(view, (8,), 60.0, {}, compile=lambda *_: (None, {}), rank=3)
    assert other._buffers[8].uncached.rank == 3


def test_the_front_launch_reads_back_the_cache_rows_it_wrote(monkeypatch):
    launch, view, pools, _, _ = _front_launch(monkeypatch)
    _, _, _, batch = _front_step()
    rows = launch.written(view.layers[2], batch)
    assert len(rows) == 3
    for got, pool in zip(rows, pools[2]):
        assert torch.equal(got, pool[batch.out_cache_loc])
        assert got.data_ptr() != pool.data_ptr()


def test_the_front_launch_blanks_the_cache_rows_of_a_step(monkeypatch):
    """Check mode's blank: the step's slots of the layer's three caches and nothing
    else, so that what ``written`` reads back is the launch's own."""
    launch, view, pools, _, _ = _front_launch(monkeypatch)
    _, _, _, batch = _front_step()
    before = {i: [pool.clone() for pool in parts] for i, parts in pools.items()}
    launch.blank(view.layers[2], batch)
    locs = batch.out_cache_loc
    others = torch.ones(pools[2][0].shape[0], dtype=torch.bool)
    others[locs] = False
    for pool, was in zip(pools[2], before[2]):
        assert (pool[locs] == F.CHECK_BLANK).all()
        assert torch.equal(pool[others], was[others])
        assert not (was[locs] == F.CHECK_BLANK).any()
    for i, parts in pools.items():
        if i != 2:
            assert all(torch.equal(pool, was) for pool, was in zip(parts, before[i]))
    rows = launch.written(view.layers[2], batch)
    assert all((row == F.CHECK_BLANK).all() for row in rows)


@pytest.mark.parametrize(
    "change, said",
    [
        (dict(layout="hnd"), "layer 1's caches are 'hnd' torch.bfloat16 (64, 1, 128)"),
        (
            dict(pool_dtype=torch.float32),
            "layer 1's caches are 'nhd' torch.float32 (64, 1, 128)",
        ),
    ],
    ids=["layout", "dtype"],
)
def test_the_front_launch_refuses_caches_it_does_not_write(monkeypatch, change, said):
    launch, view, _, calls, _ = _front_launch(monkeypatch, **change)
    value, residual, positions, batch = _front_step()
    with pytest.raises(RuntimeError) as refused:
        launch(view.layers[1], value, residual, positions, batch)
    assert said in str(refused.value) and not calls


def test_the_front_launch_refuses_rows_it_cannot_address(monkeypatch):
    launch, view, _, calls, _ = _front_launch(monkeypatch)
    value, residual, positions, batch = _front_step()
    wide = torch.zeros(8, 2 * W.HIDDEN, dtype=torch.bfloat16)
    for bad in (
        (wide[:, ::2], residual, positions),  # not contiguous
        (value.float(), residual, positions),
        (value, residual[:4], positions),
        (value, residual, positions.int()),
    ):
        with pytest.raises(RuntimeError, match="the front launch of 8 rows takes"):
            launch(view.layers[1], *bad, batch)
    assert not calls


def _shorter(t):
    """The tensor without its last element: one too few of what a launch reads."""
    return t.reshape(-1)[:-1]


@pytest.mark.parametrize(
    "name", ["norm_w", "w", "ws", "q_w", "k_w", "iq_w", "ik_w", "q_out", "iq_out"]
)
def test_the_front_launch_refuses_a_tensor_shorter_than_it_reads(monkeypatch, name):
    """A launch reads and writes by its build's shapes: every tensor it is handed is
    held to those bytes on the host first (``front.front_args``)."""
    from sgl_amd_mono.minimax_m31.gfx942.stages import front

    launch, view, _, calls, _ = _front_launch(monkeypatch)
    value, residual, positions, batch = _front_step()
    key = front.FrontBuild(rows=8, add=True)
    need = front.front_bytes(key, ROPE_POSITIONS, POOL_SLOTS)[name]
    # a layer's weight, or one of the width's outputs
    weight = name in launch._weights[1]
    held = launch._weights[1] if weight else vars(launch._buffers[8])
    attr = name if weight else {"q_out": "q", "iq_out": "index_q"}[name]
    whole = held[attr]
    held[attr] = _shorter(whole)
    have = held[attr].numel() * held[attr].element_size()
    assert 0 < need - have <= 4
    with pytest.raises(RuntimeError) as refused:
        launch(view.layers[1], value, residual, positions, batch)
    assert str(refused.value).startswith(
        f"{F.NAME}: layer 1: {front.front_name(key)} reads or writes {need} bytes "
        f"of {name}, which holds {have} "
    )
    # nothing went out, and the pass's epoch did not move
    assert not calls and int(launch.guard[0]) == 0
    if weight:
        # another layer's weights are whole
        launch(view.layers[2], value, residual, positions, batch)
        assert len(calls) == 1
    held[attr] = whole
    launch(view.layers[1], value, residual, positions, batch)
    assert [args[-1] for _, args in calls] == ([2, 1] if weight else [1])


def test_the_front_launch_tells_the_kernel_the_rows_its_tables_hold(monkeypatch):
    """A position names a row of the RoPE table and a slot a row of the caches: the
    launch is told how many each holds (whole rows; of the three caches, the fewest),
    and reads or writes nothing outside them."""
    launch, view, pools, calls, _ = _front_launch(monkeypatch)
    value, residual, positions, batch = _front_step()
    k, v, index_k = pools[1]
    # a cache of a slot fewer, and of half a slot more than that
    launch._caches[1] = (k, v[: POOL_SLOTS - 1], index_k)
    launch(view.layers[1], value, residual, positions, batch)
    short = torch.zeros((POOL_SLOTS - 2) * 256 + 128, dtype=torch.uint8)
    launch._caches[1] = (k, v, short)
    launch(view.layers[1], value, residual, positions, batch)
    launch.rope = launch.rope[:40]
    launch(view.layers[2], value, residual, positions, batch)
    bounds = [args[len(FRONT_ARGS) - 2 :][:2] for _, args in calls]
    assert bounds == [
        (ROPE_POSITIONS, POOL_SLOTS - 1),
        (ROPE_POSITIONS, POOL_SLOTS - 2),
        (40, POOL_SLOTS),
    ]
    # no table and no cache at all is refused
    launch.rope = launch.rope[:0]
    with pytest.raises(RuntimeError, match="layer 2: the front launch takes a RoPE"):
        launch(view.layers[2], value, residual, positions, batch)
    assert len(calls) == 3


def test_the_front_launch_reads_one_rope_table(monkeypatch):
    launch, view, _, _, _ = _front_launch(monkeypatch)
    other = view.layers[2].attention
    layers = view.layers[:2] + (
        W.Layer(
            index=2,
            module=view.layers[2].module,
            attention=W.Attention(
                **{
                    f: getattr(other, f)
                    for f in other.__struct_fields__
                    if f != "cos_sin"
                },
                cos_sin=other.cos_sin.clone(),
            ),
            ffn=None,
        ),
    )
    view = W.Model(
        layers=layers, embedding=view.embedding, final_norm=None, lm_head=None
    )
    with pytest.raises(ValueError, match="layer 2: the launches read one RoPE table"):
        F.FrontLaunch(view, (8,), 60.0, {}, compile=lambda *_: (None, {}))


class _Rotary(torch.nn.Module):
    """SGLang's rotary embedding as the build reads it: a table of a row a position,
    and the method by which SGLang lengthens it, which puts a new tensor of a whole
    number of ``ALIGN`` rows in the table's place; a row is made of its position
    alone."""

    ALIGN = 128

    def __init__(self, positions: int):
        super().__init__()
        self.register_buffer("cos_sin_cache", self._rows(0, positions), False)

    @staticmethod
    def _rows(start: int, end: int) -> torch.Tensor:
        at = torch.arange(start, end, dtype=torch.float32)
        return torch.outer(at, torch.arange(1, 65, dtype=torch.float32) / 64)

    def _ensure_cos_sin_cache_length(self, needed_max_pos: int):
        held = self.cos_sin_cache.shape[0]
        if needed_max_pos < held:
            return
        new = (needed_max_pos + self.ALIGN) // self.ALIGN * self.ALIGN
        self.cos_sin_cache = torch.cat((self.cos_sin_cache, self._rows(held, new)))


# the positions SGLang's table holds as the model loads it, in the tests below
ROPE_LOADED = 256


def _rotary_model(rotary):
    """A model whose layers' attentions all hold ``rotary``, for the positions' heads
    and the index keys' alike: SGLang's layers share one rotary embedding."""
    lm = torch.nn.Module()
    lm.layers = torch.nn.ModuleList()
    for _ in range(FRONT_LAYERS):
        attn = torch.nn.Module()
        attn.rotary_emb = attn.index_rotary_emb = rotary
        layer = torch.nn.Module()
        layer.self_attn = attn
        lm.layers.append(layer)
    return lm


def test_the_launches_copy_the_rope_table_sglang_serves_with(monkeypatch):
    """SGLang lengthens its RoPE table after the build, into a new tensor. The build
    has SGLang's own method make those rows first: the launches' copy is of the
    table SGLang serves with, and a layer's first step holds SGLang's table to it."""
    rotary = _Rotary(ROPE_LOADED)
    loaded = rotary.cos_sin_cache
    W.settle_rope(_rotary_model(rotary))
    settled = rotary.cos_sin_cache
    # SGLang's method made the rows: a longer table in the loaded one's place, the
    # loaded rows first (the layers' one module, lengthened once)
    assert settled is not loaded and torch.equal(settled[:ROPE_LOADED], loaded)
    assert settled.shape[0] == ROPE_LOADED + W.ROPE_AHEAD
    launch, view, _, calls, copies = _front_launch(monkeypatch, rotary=rotary)
    assert launch.rope is copies["rope_bf16", 0]
    assert torch.equal(launch.rope, settled.to(torch.bfloat16))
    # SGLang's own call after the build, by its defaults 384 positions past the
    # loaded ones, leaves the table alone: the copy is of the table SGLang serves with
    rotary._ensure_cos_sin_cache_length(ROPE_LOADED + 384 - 1)
    assert rotary.cos_sin_cache is settled
    held = [W.rope_positions(layer) for layer in view.layers]
    assert held == [launch.rope.shape[0]] * FRONT_LAYERS
    # ... so a layer's first step finds SGLang's table no longer than the copy
    value, residual, positions, batch = _front_step()
    launch(view.layers[1], value, residual, positions, batch)
    assert len(calls) == 1
    # a table SGLang lengthened past the copy all the same stops the first step of
    # a layer: nothing is launched on rows SGLang reads and the copy does not hold
    rotary._ensure_cos_sin_cache_length(settled.shape[0])
    longer = rotary.cos_sin_cache.shape[0]
    assert longer > settled.shape[0]
    with pytest.raises(RuntimeError) as refused:
        launch(view.layers[2], value, residual, positions, batch)
    assert str(refused.value) == (
        f"{F.NAME}: layer 2: SGLang's RoPE table holds {longer} positions and the "
        f"launches' copy of it {settled.shape[0]}: SGLang lengthened the table "
        "after the build"
    )
    assert len(calls) == 1


def test_build_settles_the_rope_table_before_it_views_the_weights(monkeypatch):
    rotary = _Rotary(ROPE_LOADED)
    lm = _lm(_Trace())
    lm.modules = lambda: iter((rotary,))
    seen = []

    def view(model):
        # the positions a view made now takes of SGLang's table
        seen.append(rotary.cos_sin_cache.shape[0])
        return _built(model).view

    _build(monkeypatch, lm=lm, view=view)
    assert seen == [ROPE_LOADED + W.ROPE_AHEAD]


# ------------------------------------------------------------ the launches to try
class _Tried:
    is_launch = True

    def covers(self, layer, rows):
        return True

    def describe(self):
        return "two kernels a width"


def test_a_served_segment_builds_its_launch_at_load(monkeypatch, caplog):
    made = []

    def make(built, ctx):
        made.append((built.launch_widths, ctx.deadline_s))
        return _Tried()

    monkeypatch.setattr(F, "CANDIDATES", {"front": F.Launchable(make, {})})
    monkeypatch.delenv("SGLANG_AMD_MONO_CHECK", raising=False)
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built = _build(monkeypatch, launch="front", widths=(8, 16, 32))
    assert made == [((8, 16), 60.0)] and isinstance(built.launches["front"], _Tried)
    first, second = (r.getMessage() for r in caplog.records)
    assert first.startswith(
        "monokernel minimax_m31 on gfx942: rank 0 built the front launch in "
    )
    assert first.endswith(
        " s of it compiling and checking its kernels): two kernels a width"
    )
    assert second == (
        "monokernel minimax_m31 on gfx942: rank 0 built widths [8, 16, 32]: front: a "
        "launch in 5 layers; SGLang's own modules for entry, select, core, ffn, tail; steps "
        "of [32] rows run SGLang's own modules throughout (a step of fewer requests "
        "pads into their graphs)"
    )


def test_the_served_segments_are_launches_built_here(monkeypatch):
    assert set(F.CANDIDATES) == {"front", "select", "core", "ffn"}
    assert F.LAUNCHES == ("whole", "ends")
    assert set(F.LAUNCHES) <= {*F.CANDIDATES, *F.OPTIONS, F.WHOLE, F.ENDS}
    with pytest.raises(
        ValueError,
        match="built here are front, select, core, ffn, dense, whole",
    ):
        _build(monkeypatch, launch="front,tail")
    tried = F.Launchable(lambda built, ctx: _Tried(), {"front.q.rel": 1e-3})
    monkeypatch.setattr(F, "CANDIDATES", {"front": tried})
    assert _build(monkeypatch, launch="front").bounds == {"front.q.rel": 1e-3}


class _Checked(_Tried):
    """A launch that checks itself at load; ``reasons``: this rank's against it."""

    def __init__(self, reasons=()):
        self.reasons = list(reasons)

    def selfcheck(self):
        return self.reasons


def _self_checking(monkeypatch, ranks) -> list:
    """A front launch that checks itself, in a build on rank 0; ``ranks``: every
    rank's reasons, as the ranks exchange them. Returns what this rank handed on."""
    handed = []

    def every_rank(mine):
        handed.append(mine)
        return [mine] + [list(reasons) for reasons in ranks[1:]]

    monkeypatch.setattr(F, "_every_rank", every_rank)
    tried = F.Launchable(lambda built, ctx: _Checked(ranks[0]), {"front.q.rel": 1e-3})
    monkeypatch.setattr(F, "CANDIDATES", {"front": tried})
    monkeypatch.delenv("SGLANG_AMD_MONO_CHECK", raising=False)
    return handed


def test_a_launch_that_is_sglangs_op_on_every_rank_runs_its_segment(
    monkeypatch, caplog
):
    handed = _self_checking(monkeypatch, [[], [], [], []])
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built = _build(monkeypatch, launch="front")
    # (the ranks meet before the check too: the launch's name, then its reasons)
    assert handed == ["front", []]
    assert isinstance(built.launches["front"], _Checked)
    assert built.bounds == {"front.q.rel": 1e-3}
    messages = [r.getMessage() for r in caplog.records]
    assert messages[0] == (
        "monokernel minimax_m31 on gfx942: rank 0: the front launch is SGLang's own "
        "ops on its probe steps on every rank"
    )
    assert ": front: a launch in 5 layers; " in messages[-1]


def test_no_rank_checks_a_launch_before_every_rank_has_built_it(monkeypatch):
    """A rank's probe launches wait on the other ranks', within the launch's
    deadline: the ranks meet once the launch is built, before any of them checks
    it, and again with what each found."""
    order = []

    class Probing(_Tried):
        def selfcheck(self):
            order.append("the probe launches")
            return []

    def every_rank(mine):
        order.append(mine)
        return [mine] * 4

    monkeypatch.setattr(F, "_every_rank", every_rank)
    tried = F.Launchable(lambda built, ctx: Probing(), {"front.q.rel": 1e-3})
    monkeypatch.setattr(F, "CANDIDATES", {"front": tried})
    monkeypatch.delenv("SGLANG_AMD_MONO_CHECK", raising=False)
    built = _build(monkeypatch, launch="front")
    assert order == ["front", "the probe launches", []]
    assert isinstance(built.launches["front"], Probing)


def test_one_ranks_reason_hands_every_step_back_to_sglang_on_every_rank(
    monkeypatch, caplog
):
    # this rank's launch agrees with SGLang's op; rank 2's does not
    reason = "16 rows: 3 of 2048 scores differ"
    _self_checking(monkeypatch, [[], [], [reason], []])
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built = _build(monkeypatch, launch="front")
    assert built.launches == {} and built.bounds == {}
    refused = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert refused == [
        "monokernel minimax_m31 on gfx942: rank 0 does not run the front launch: "
        f"rank 2: {reason}",
        "monokernel minimax_m31 on gfx942: rank 0 runs no launch: SGLang's own "
        "forward runs every routed step",
    ]
    # no step mixes launches with SGLang's own modules: every routed step is the
    # model's own forward, and the build says so
    assert built.forward == built.stock
    assert caplog.records[-1].getMessage() == (
        "monokernel minimax_m31 on gfx942: rank 0 built widths [8, 16]: no launch: "
        "SGLang's own forward runs every routed step (a rank's reason against the "
        "front launch at load)"
    )


def test_nothing_is_built_after_a_launch_a_rank_has_a_reason_against(monkeypatch):
    made = []

    def tried(name, cls=_Tried):
        def make(built, ctx):
            made.append(name)
            return cls()

        return F.Launchable(make, {"front.q.rel": 1e-3})

    monkeypatch.setattr(F, "_every_rank", lambda mine: [mine, ["3 values differ"]])
    candidates = {s: tried(s) for s in F.SEGMENTS}
    candidates["select"] = tried("select", _Checked)
    monkeypatch.setattr(F, "CANDIDATES", candidates)
    monkeypatch.delenv("SGLANG_AMD_MONO_CHECK", raising=False)
    built = _build(monkeypatch, launch="front,select,core,ffn")
    assert made == ["front", "select"]
    assert built.launches == {} and built.bounds == {}
    assert built.forward == built.stock
    assert built.stock_why == "a rank's reason against the select launch at load"


def test_a_step_handed_back_is_the_models_own_forward():
    """``Built.stock`` calls the forward of the model's class, as SGLang calls it:
    the model's own ``forward`` attribute is the plugin's dispatch by then."""
    seen = []

    class Model:
        def forward(self, input_ids, positions, forward_batch, **more):
            seen.append((self, input_ids, positions, forward_batch, more))
            return "the model's logits"

    lm = Model()
    lm.forward = lambda *args, **kwargs: seen.append("the dispatch")
    built = F.Built.__new__(F.Built)
    built.lm = lm
    assert built.stock("plan", 1, 2, 3, get_embedding=True) == "the model's logits"
    assert seen == [(lm, 1, 2, 3, {"get_embedding": True})]


def test_the_ranks_exchange_their_reasons_over_the_cpu_group(monkeypatch):
    import sglang.srt.distributed as sgl_dist
    import torch.distributed as dist

    calls = []

    def gather(out, mine, group=None):
        calls.append((mine, group))
        out[:] = [mine, ["b"], [], ["d"]]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(
        sgl_dist, "get_tp_group", lambda: SimpleNamespace(cpu_group="the cpu group")
    )
    assert F._every_rank(["a"]) == [["a"], ["b"], [], ["d"]]
    assert calls == [(["a"], "the cpu group")]


# ------------------------------------------------------------ the FFN launch
FFN_WEIGHTS = (
    "norm_w",
    "wo",
    "wos",
    "router_w",
    "router_b",
    "w13",
    "s13",
    "w2",
    "s2",
    "sig",
)
FFN_SHARED_WEIGHTS = ("wsu", "wsus", "wsd", "wsds", "swt")


class _Runner:
    """``runner.LayerRunner`` as the forward uses it, recording what it is given."""

    def __init__(self, build, widths, deadline_s, device):
        self.build, self.widths, self.deadline_s = build, widths, deadline_s
        self.warmed, self.calls, self.tabled, self.short = [], [], [], None
        self.budget = {
            w: {
                "lds_bytes": 35000 + w,
                "registers": 216,
                "accum_offset": 216,
                "stack": 0,
            }
            for w in widths
        }

    def warm(self, table, units):
        self.warmed.append((table, units))

    def weight_table(self, named):
        """The runner's table of a layer's weights (it holds each to the bytes its
        launches read): here the addresses alone, of tensors too small for a
        launch."""
        from sgl_amd_mono.minimax_m31.gfx942 import runner

        self.tabled.append(named)
        if self.short is not None:
            raise ValueError(f"reads 16 bytes of {self.short}, which holds 8")
        return runner.weight_table(named, torch.device("cpu"), shared=True)

    def __call__(self, attn, residual, table, slots, shared_in=None):
        self.calls.append((attn, residual, table, slots, shared_in))
        return torch.full((attn.shape[0], W.HIDDEN), 3.0), residual + 1

    def errors(self):
        return {"deadline": 0, "peer": 0, "fault": 0}

    def region(self, rows, name):
        return self.regions[rows, name]

    def logits(self, rows):
        return self.scores[rows].clone()


class _FfnModule:
    """A layer's modules as the FFN launch's shared expert reads them: each records
    its call and the residual stream it ran on."""

    def __init__(self, seen):
        self.seen = seen

        def see(name, value):
            def run(x, forward_batch=None):
                stream = (
                    None if forward_batch is None else forward_batch.residual_stream
                )
                seen.append((name, x, stream))
                return value(x)

            return run

        self.self_attn = SimpleNamespace(
            o_proj=lambda attn: (see("o_proj", lambda x: x + 1)(attn), None)
        )
        self.attn_boundary = SimpleNamespace(finish=see("finish", lambda x: x + 2))
        self.ffn_boundary = SimpleNamespace(prepare=see("prepare", lambda x: x + 4))
        self.mlp = SimpleNamespace(
            _forward_shared_experts=see("shared", lambda x: (x + 8)[:, ::2]),
            # SGLang's scores of normed rows: f32 [rows, 128]
            _compute_router_logits=lambda x: x[:, : W.EXPERTS].float() * 2,
        )


def test_the_layer_runner_is_told_the_bytes_of_its_peer_buffer(monkeypatch):
    """The runner is handed the peer buffer's address alone: told the bytes the buffer
    holds, it holds them to what a rank's launches write of it."""
    import sglang.srt.distributed as distributed

    from sgl_amd_mono.common import peer as peers
    from sgl_amd_mono.minimax_m31.gfx942 import layout, runner

    made = {}

    class Peer:
        def __init__(self, nbytes, group, rank, tp, device):
            made["peer"] = (nbytes, group, rank, tp, device)
            self.local, self.addresses = 0x1000, torch.arange(tp)
            self.bytes = torch.zeros(nbytes, dtype=torch.uint8)

    class Runner:
        def __init__(self, *args, **kwargs):
            made["runner"] = (args, kwargs)

        def set_deadline(self, seconds):
            made["deadline"] = seconds

    group = SimpleNamespace(rank_in_group=2, cpu_group="the cpu group")
    monkeypatch.setattr(distributed, "get_tp_group", lambda: group)
    monkeypatch.setattr(peers, "PeerBuffer", Peer)
    monkeypatch.setattr(runner, "LayerRunner", Runner)
    built, peer = F._layer_runner(dict(oproj="stage"), [8, 16], 45.0, "device")
    nbytes = layout.peer_bytes(F.TP)
    assert made["peer"] == (nbytes, "the cpu group", 2, F.TP, "device")
    args, kwargs = made["runner"]
    assert args == (F.TP, 2, 0x1000, peer.addresses, "device", (8, 16))
    assert kwargs == dict(sym_bytes=nbytes, oproj="stage")
    assert isinstance(built, Runner) and made["deadline"] == 45.0


def _ffn_launch(monkeypatch, widths=(8, 16), short=None, dense=False):
    """``FfnLaunch`` over a view of a dense layer and two MoE layers of small tensors:
    (the launch, the view, the runner, the calls its layers' modules saw, copies).
    ``short``: a weight the runner finds smaller than its launches read. ``dense``:
    the launch takes the dense layer too (its runner is ``launch.dense``)."""
    from sgl_amd_mono.common import arch

    monkeypatch.setattr(arch, "GFX942", True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=304),
    )
    small = lambda: torch.empty(16, dtype=torch.bfloat16)  # noqa: E731
    fp8 = lambda: W.Fp8Linear(weight=torch.empty(16), scale=torch.empty(16))  # noqa: E731
    # the routed experts as SGLang holds them: transposed views of row-major bytes
    view_of = lambda: torch.empty(2, 4, 6, dtype=torch.uint8).transpose(1, 2)  # noqa: E731
    seen = []

    def layer(i):
        attention = W.Attention(
            norm=small(),
            qkv=fp8(),
            q_norm=small(),
            k_norm=small(),
            index_q_norm=small(),
            index_k_norm=small(),
            cos_sin=torch.empty(4, 64),
            o=fp8(),
        )
        if i == 0:
            ffn = W.Dense(norm=small(), gate_up=fp8(), down=fp8())
        else:
            ffn = W.Moe(
                norm=small(),
                router=small(),
                router_bias=torch.empty(16),
                shared_gate_up=fp8(),
                shared_down=fp8(),
                experts=W.RoutedExperts(
                    w13=view_of(), s13=view_of(), w2=view_of(), s2=view_of()
                ),
            )
        return W.Layer(index=i, module=_FfnModule(seen), attention=attention, ffn=ffn)

    view = W.Model(
        layers=tuple(layer(i) for i in range(3)),
        embedding=torch.empty(4, 4, dtype=torch.bfloat16),
        final_norm=None,
        lm_head=None,
    )
    made, copies = [], {}
    from sgl_amd_mono.minimax_m31.gfx942.stages import mlp

    # the shared expert's gate factor table is SGLang's compiled function's
    monkeypatch.setattr(mlp, "swiglu_table", lambda device: torch.arange(8.0))

    def make(build, widths, deadline_s, device):
        made.append(_Runner(build, widths, deadline_s, device))
        made[-1].short = short
        return made[-1], f"peer buffer {len(made)}"

    launch = F.FfnLaunch(view, widths, 60.0, copies, make=make, dense=dense)
    return launch, view, made[0], seen, copies


def test_the_ffn_launch_builds_the_layer_launch_serving_runs(monkeypatch):
    launch, view, runner, _, copies = _ffn_launch(monkeypatch)
    # o_proj, the router, the routed experts and the shared expert are stages
    assert runner.build == dict(oproj="stage", shared="stage", router=True, routed=True)
    assert runner.widths == (8, 16) and runner.deadline_s == 60.0
    assert launch.peer == "peer buffer 1" and launch.dense is None
    # every width is compiled and held to the card's compute units at load
    assert len(runner.warmed) == 1 and runner.warmed[0][1] == 304
    assert runner.warmed[0][0] is launch._tables[1]
    assert launch.covers(view.layers[1], 8) and launch.covers(view.layers[2], 16)
    assert not launch.covers(view.layers[0], 8)  # a dense layer
    assert not launch.covers(view.layers[1], 24)  # a width that was not built
    assert launch.describe() == (
        "2 kernels (widths [8, 16]) for 2 MoE layers, at most 35016 B of LDS and "
        "216 registers"
    )
    assert launch.errors() == {"deadline": 0, "peer": 0, "fault": 0}
    # the two tables the experts' SwiGLU reads are this build's copies
    assert copies == {
        ("sigmoid_table", 0): launch.sigmoid,
        ("swiglu_table", 0): launch.swiglu,
    }
    assert torch.equal(launch.swiglu, torch.arange(8.0))


def test_the_ffn_launch_takes_the_dense_layers_where_it_is_built_to(monkeypatch):
    launch, view, runner, _, _ = _ffn_launch(monkeypatch, dense=True)
    dense = launch.dense
    # a launch of its own for them, on a peer buffer of its own: the MLP runs in the
    # shared expert's stages, without a router or routed experts
    assert dense is not runner and dense.build == F.FfnLaunch.DENSE_BUILD
    assert dense.build == dict(oproj="stage", shared="stage", dense=True)
    assert (launch.peer, launch.dense_peer) == ("peer buffer 1", "peer buffer 2")
    assert dense.widths == (8, 16) and dense.deadline_s == 60.0
    assert sorted(launch._tables) == [0, 1, 2]
    # the layer's table, made by its runner: the MLP's weights where the shared
    # expert's stand, the norm under the names of what the launch does not read
    a, f = view.layers[0].attention, view.layers[0].ffn
    tensors = (
        f.norm,
        a.o.weight,
        a.o.scale,
        *([f.norm] * 7),
        f.gate_up.weight,
        f.gate_up.scale,
        f.down.weight,
        f.down.scale,
        launch.swiglu,
    )
    assert launch._tables[0].tolist() == [t.data_ptr() for t in tensors]
    assert [named.wsu for named in dense.tabled] == [f.gate_up.weight]
    assert len(runner.tabled) == 2
    # each runner's kernels are warmed on a layer of its own
    assert [(t is launch._tables[0], units) for t, units in dense.warmed] == [
        (True, 304)
    ]
    assert [(t is launch._tables[1], units) for t, units in runner.warmed] == [
        (True, 304)
    ]
    assert launch.covers(view.layers[0], 8) and launch.covers(view.layers[1], 8)
    assert not launch.covers(view.layers[0], 24)
    assert launch.describe() == (
        "2 kernels (widths [8, 16]) for 2 MoE layers and 2 for 1 dense layers, at "
        "most 35016 B of LDS and 216 registers"
    )
    # a step of the dense layer goes to its runner, and has no routing to show
    attn = torch.zeros(8, W.Q_ROWS, dtype=torch.bfloat16)
    residual = torch.ones(8, W.HIDDEN, dtype=torch.bfloat16)
    batch = SimpleNamespace(residual_stream=None, out_cache_loc=torch.arange(8) + 5)
    launch(view.layers[0], attn, residual, batch)
    ((_, _, table, slots, _),) = dense.calls
    assert table is launch._tables[0] and slots is batch.out_cache_loc
    assert not runner.calls
    assert launch.picked(8) is None and launch.shared_mid(8) is None
    launch(view.layers[2], attn, residual, batch)
    assert len(runner.calls) == 1 and len(dense.calls) == 1
    assert runner.calls[0][2] is launch._tables[2]
    # a failed wait of either is the launch's
    dense.errors = lambda: {"deadline": 0, "peer": 2, "fault": 0}
    assert launch.errors() == {"deadline": 0, "peer": 2, "fault": 0}


def test_the_dense_layers_are_an_option_of_the_ffn_launch(monkeypatch):
    seen = []

    class Tried(_Tried):
        def __init__(self, view, widths, deadline_s, copies, dense=False):
            seen.append(dense)

    monkeypatch.setattr(F, "FfnLaunch", Tried)
    assert set(F.OPTIONS) == {"dense"}
    built = _build(monkeypatch, launch="ffn,dense")
    assert seen == [True] and isinstance(built.launches["ffn"], Tried)
    # the launch declares nothing, with the dense layers or without: SGLang's bits
    assert built.bounds == {}
    assert F.CANDIDATES["ffn"].bounds == {} and F.OPTIONS["dense"][1].bounds == {}
    # the option alone names no launch to take it
    with pytest.raises(ValueError, match="dense is an option of the ffn launch"):
        _build(monkeypatch, launch="front,dense")


def test_the_ffn_launch_tables_a_layers_weights_where_sglang_holds_them(monkeypatch):
    from sgl_amd_mono.minimax_m31.gfx942.layer import SHARED_WEIGHTS, WEIGHTS

    # the table's entries, as this module names the view's tensors for them
    assert WEIGHTS == FFN_WEIGHTS and SHARED_WEIGHTS == FFN_SHARED_WEIGHTS
    launch, view, _, _, _ = _ffn_launch(monkeypatch)
    assert sorted(launch._tables) == [1, 2]
    for index in (1, 2):
        a, f = view.layers[index].attention, view.layers[index].ffn
        tensors = (
            f.norm,
            a.o.weight,
            a.o.scale,
            f.router,
            f.router_bias,
            f.experts.w13,
            f.experts.s13,
            f.experts.w2,
            f.experts.s2,
            launch.sigmoid,
            f.shared_gate_up.weight,
            f.shared_gate_up.scale,
            f.shared_down.weight,
            f.shared_down.scale,
            launch.swiglu,
        )
        table = launch._tables[index]
        assert table.dtype == torch.int64
        # ... made by the runner, which holds each weight to the bytes it reads
        assert launch.runner.tabled[index - 1].w13 is f.experts.w13
        # a routed-expert view's first byte in memory order is its storage's
        assert table.tolist() == [
            t.untyped_storage().data_ptr() + t.storage_offset() * t.element_size()
            for t in tensors
        ]
        assert not f.experts.w13.is_contiguous()


def test_the_views_weights_hold_the_bytes_the_layer_launches_read():
    """The view takes SGLang's weights by their exact shapes (``weights.py``) and
    the layer launch reads them by its key's: at every width, for a MoE layer and
    for a dense one, a weight the launch reads holds those bytes."""
    from sgl_amd_mono.minimax_m31.gfx942 import layout, runner

    def scales(rows, cols):  # an FP8 weight's f32 scale a 128 x 128 block
        return 4 * (rows // W.BLOCK) * (cols // W.BLOCK)

    table = 4 << 16  # an f32 of every bf16
    seam = {
        "norm_w": 2 * W.HIDDEN,
        "wo": W.HIDDEN * W.Q_ROWS,
        "wos": scales(W.HIDDEN, W.Q_ROWS),
    }
    moe = {
        **seam,
        "router_w": 2 * W.EXPERTS * W.HIDDEN,
        "router_b": 4 * W.EXPERTS,
        # MXFP4: two K a byte, a scale byte 32 K
        "w13": W.EXPERTS * (W.HIDDEN // 2) * 2 * W.INTER,
        "s13": W.EXPERTS * (W.HIDDEN // 32) * 2 * W.INTER,
        "w2": W.EXPERTS * (W.INTER // 2) * W.HIDDEN,
        "s2": W.EXPERTS * (W.INTER // 32) * W.HIDDEN,
        "sig": table,
        "wsu": 2 * W.INTER * W.HIDDEN,
        "wsus": scales(2 * W.INTER, W.HIDDEN),
        "wsd": W.HIDDEN * W.INTER,
        "wsds": scales(W.HIDDEN, W.INTER),
        "swt": table,
    }
    dense = {
        **seam,
        "wsu": 2 * W.DENSE_INTER * W.HIDDEN,
        "wsus": scales(2 * W.DENSE_INTER, W.HIDDEN),
        "wsd": W.HIDDEN * W.DENSE_INTER,
        "wsds": scales(W.HIDDEN, W.DENSE_INTER),
        "swt": table,
    }
    for rows in (8, 16, 24, 32):
        key = layout.LayerBuild(rows=rows, **F.FfnLaunch.BUILD)
        assert runner.weight_bytes(key) == moe
        key = layout.LayerBuild(rows=rows, oproj="stage", shared="stage", dense=True)
        assert runner.weight_bytes(key) == dense


def test_a_weight_of_fewer_bytes_than_the_launch_reads_is_refused_at_load(monkeypatch):
    with pytest.raises(ValueError, match="reads 16 bytes of w13, which holds 8"):
        _ffn_launch(monkeypatch, short="w13")


def test_the_ffn_launch_reads_torch_sigmoid_of_every_bf16(monkeypatch):
    launch, _, _, _, _ = _ffn_launch(monkeypatch)
    table = launch.sigmoid
    assert table.dtype == torch.float32 and tuple(table.shape) == (1 << 16,)
    assert table.is_contiguous()
    for value in (0.0, 1.0, -1.0, 7.0, -11.5):
        x = torch.tensor([value], dtype=torch.bfloat16)
        bits = int(x.view(torch.int16)) & 0xFFFF
        assert table[bits] == torch.sigmoid(x).float()


def test_the_ffn_launch_hands_the_runner_the_step(monkeypatch):
    launch, view, runner, seen, _ = _ffn_launch(monkeypatch)
    attn = torch.zeros(8, 2 * W.Q_ROWS, dtype=torch.bfloat16)[:, ::2]  # not contiguous
    residual = torch.ones(8, W.HIDDEN, dtype=torch.bfloat16)
    batch = SimpleNamespace(
        residual_stream="the step's", out_cache_loc=torch.arange(8) + 5
    )
    before = residual.clone()
    out, res_out = launch(view.layers[2], attn, residual, batch)
    ((got_attn, got_residual, table, slots, shared),) = runner.calls
    assert got_attn.is_contiguous() and torch.equal(got_attn, attn)
    assert got_residual is residual and torch.equal(residual, before)
    assert table is launch._tables[2] and slots is batch.out_cache_loc
    assert torch.equal(out, torch.full((8, W.HIDDEN), 3.0))
    assert torch.equal(res_out, before + 1)
    # the shared expert is the launch's own stage: nothing is handed in, and none
    # of SGLang's modules runs
    assert shared is None and seen == []
    assert batch.residual_stream == "the step's"


def test_the_ffn_launch_refuses_what_is_not_a_steps(monkeypatch):
    launch, view, runner, _, _ = _ffn_launch(monkeypatch)
    attn = torch.zeros(8, W.Q_ROWS, dtype=torch.bfloat16)
    residual = torch.ones(8, W.HIDDEN, dtype=torch.bfloat16)
    locs = torch.arange(8) + 5
    wrong = [
        (attn[:, :-1], residual, locs),
        (attn.float(), residual, locs),
        (attn, residual[:, : W.HIDDEN // 2], locs),
        (attn, residual[:4], locs),
        (attn, residual.float(), locs),
        (attn, residual, locs.int()),
        (attn, residual, locs[:4]),
        (attn, residual, None),
    ]
    for step in wrong:
        batch = SimpleNamespace(residual_stream="the step's", out_cache_loc=step[2])
        with pytest.raises(RuntimeError, match="the ffn launch of 8 rows takes bf16"):
            launch(view.layers[2], step[0], step[1], batch)
    # nothing was launched
    assert not runner.calls


def test_tapped_hands_on_what_a_method_returns_and_restores_it():
    class Module:
        def double(self, x):
            return 2 * x

    seen = []
    module = Module()
    with F._tapped(module, "double", seen.append):
        assert module.double(4) == 8
    assert seen == [8] and "double" not in vars(module)
    # an attribute the instance holds itself is put back
    holder = SimpleNamespace(run=lambda x: x + 1)
    own = holder.run
    with F._tapped(holder, "run", seen.append):
        assert holder.run(1) == 2
    assert seen == [8, 2] and holder.run is own


class _Moe:
    """A MoE module as check mode taps it: SGLang's method names over
    the stand-in arithmetic, and a top-k that hands on SGLang's (weights, ids,
    scores); ``unnamed``: as a plain tuple, which names no picks."""

    def __init__(self, name, unnamed=False):
        self.name, self.unnamed = name, unnamed
        self.topk = SimpleNamespace(forward=self._topk)
        # the shared expert's activation, as SGLang's MLP holds it
        self.shared_experts = SimpleNamespace(act_fn=lambda x: _mix(f"{name} mid", x))

    def _topk(self, x, scores):
        out = scores[:, :4], scores[:, :4].to(torch.int32), scores
        return out if self.unnamed else StandardTopKOutput(*out)

    def _compute_router_logits(self, x):
        return _mix(f"{self.name} scores", x).float()

    def _forward_shared_experts(self, x):
        self.shared_experts.act_fn(x)  # (on the way to the output below)
        return _mix(f"{self.name} shared", x)

    def _forward_router_experts(self, x):
        scores = self._compute_router_logits(x)
        weights, ids, _ = self.topk.forward(x, scores)
        # (the first pick's weight: a column the stand-in arithmetic can add)
        return _mix(f"{self.name} routed", x, weights[:, :1])

    def __call__(self, x, forward_batch):
        return self._forward_router_experts(x) + self._forward_shared_experts(x)


# ------------------------------------------------------------ the select hand-off
class _Select(F.StandInSelect):
    """The select stand-in, counting the layers it ran; where ``off`` names a layer,
    one of that layer's blocks is another."""

    def __init__(self, off=None, launch=False):
        self.ran, self.off, self.is_launch = [], off, launch

    def __call__(self, layer, idx_q, state, forward_batch):
        assert tuple(idx_q.shape) == (ROWS, WIDTH)
        self.ran.append(layer.index)
        blocks = super().__call__(layer, idx_q, state, forward_batch)
        assert blocks.dtype == torch.int32 and tuple(blocks.shape) == (ROWS, WIDTH)
        if layer.index == self.off:
            blocks = blocks.clone()
            blocks[5, 2] = (blocks[5, 2] + 1) % PRIME
        return blocks


def _without_the_stand_ins_attention(calls) -> list:
    """A step's calls less the attention the select's stand-in runs to learn SGLang's
    blocks: the core that the step's own repeats right after it."""
    kept = []
    for call in calls:
        if kept and call[0].endswith(".forward_core") and kept[-1] == call:
            continue
        kept.append(call)
    return kept


@pytest.mark.parametrize("others", [(), ("front", "ffn")], ids=["select", "all three"])
def test_the_select_hand_off_is_the_models_step(others):
    theirs, their_calls = _sglang()
    select = _Select()
    launches = {"select": select}
    if others:
        launches.update(front=_Front(), ffn=_Ffn())
    ours, our_calls = _ours(launches=launches)
    assert _digest(ours) == _digest(theirs)
    assert select.ran == list(range(len(SPARSE)))
    labels = [c[0] for c in our_calls]
    for i in range(len(SPARSE)):
        # SGLang selects once (the stand-in's run); the attention then takes those
        assert labels.count(f"layer {i} self_attn select") == 1
        assert labels.count(f"layer {i} self_attn.forward_core") == 2
    if not others:
        # (with the FFN hand-off o_proj is detached and leaves no call to tell by)
        assert _without_the_stand_ins_attention(our_calls) == their_calls


def test_the_select_hand_off_restores_the_backends_hook():
    _ours(launches={"select": _Select()})
    sparse = _backend()
    assert "_prepare_decode_topk_reuse" not in vars(sparse)
    assert sparse._prepare_decode_topk_reuse(8, 0, True, False) == (None, None)


def test_a_select_hand_off_that_hands_other_blocks_is_not_the_models():
    theirs, _ = _sglang()
    ours, _ = _ours(launches={"select": _Select(off=3)})
    assert _digest(ours) != _digest(theirs)


def test_check_mode_holds_a_select_launch_to_sglangs_own_blocks(caplog):
    built = _built(_lm(_Trace()))
    built.check = True
    built.launches["select"] = _Select(off=2, launch=True)
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    records = [r for r in _checks(caplog) if " select, 8 rows: " in r.getMessage()]
    assert [r.levelno for r in records] == [
        logging.WARNING if i == 2 else logging.INFO for i in range(len(SPARSE))
    ]
    assert records[0].getMessage() == (
        "monokernel check: rank 0, layer 0 select, 8 rows: blocks bitwise"
    )
    assert (
        records[2]
        .getMessage()
        .startswith(
            "monokernel check: rank 0, layer 2 select, 8 rows: blocks 1 of 128 values "
            "differ, max |diff| 1 at max |ref| "
        )
    )
    # the layers after it select on what it led to, and SGLang's own agree there
    assert records[3].getMessage().endswith(" select, 8 rows: blocks bitwise")
    # a select declares no bound: the step that is not the model's is a warning
    step = [r for r in _checks(caplog) if "step 1 of 8 rows: hidden" in r.getMessage()]
    assert [r.levelno for r in step] == [logging.WARNING]


def test_the_summary_names_the_select_and_the_core():
    built = _built(_lm(_Trace()))
    built.launches["select"] = _Select(launch=True)
    assert built.summary() == (
        "select: a launch in 5 layers; SGLang's own modules for entry, front, core, "
        "ffn, tail"
    )


# ------------------------------------------------------------ the select launch
SELECT_ARGS = (
    "idx_q",
    "idx_k",
    "r2t",
    "seq_lens",
    "req_pool_indices",
    "topk",
    "scratch",
    "step",
    "r2t_rows",
    "r2t_cols",
    "idx_k_stride",
    "slots",
    "layer",
    "stream",
)


def _select_launch(monkeypatch, widths=(8, 16), **env):
    """``SelectLaunch`` over the front launch's view and caches, with kernels that
    record their arguments: (the launch, the view, the caches a layer, the calls)."""
    _, view, pools, _, _ = _front_launch(monkeypatch, **env)
    calls = []
    budget = {"lds_bytes": 34816, "registers": 184, "accum_offset": 0, "stack": 0}
    launch = F.SelectLaunch(
        view, widths, 60.0, {}, compile=lambda _, name: (_Kernel(name, calls), budget)
    )
    return launch, view, pools, calls


def _select_step(rows=8):
    idx_q = torch.zeros(rows, W.KV_ROWS, dtype=torch.bfloat16)
    batch = SimpleNamespace(
        seq_lens=torch.arange(rows // 8) + 30,
        req_pool_indices=torch.arange(rows // 8) + 1,
    )
    return idx_q, batch


def test_the_select_launch_passes_the_kernel_its_arguments_in_order(monkeypatch):
    import inspect

    from sgl_amd_mono.minimax_m31.gfx942.stages import index

    launch, view, pools, calls = _select_launch(monkeypatch)
    # the kernel's parameters, as this module orders its arguments
    launcher = index.build_index(index.IndexBuild(rows=8))
    assert tuple(inspect.signature(launcher.func).parameters) == SELECT_ARGS
    idx_q, batch = _select_step(16)
    table = _backend().req_to_token
    blocks = launch(view.layers[1], idx_q, None, batch)
    ((name, args),) = calls
    assert name == index.kernel_name(index.IndexBuild(rows=16))
    assert len(args) == len(SELECT_ARGS)
    named = dict(zip(SELECT_ARGS, args))
    assert named == dict(
        idx_q=idx_q.data_ptr(),
        idx_k=pools[1][2].data_ptr(),
        r2t=table.data_ptr(),
        seq_lens=batch.seq_lens.data_ptr(),
        req_pool_indices=batch.req_pool_indices.data_ptr(),
        topk=blocks.data_ptr(),
        scratch=launch._buffers[16].scratch.data_ptr(),
        step=launch.guard.data_ptr(),
        r2t_rows=3,
        r2t_cols=40,
        idx_k_stride=64,  # a slot's 128 bf16 in 4-byte words
        slots=POOL_SLOTS,
        layer=1,
        stream="stream",
    )
    assert blocks.dtype == torch.int32 and tuple(blocks.shape) == (16, 16)
    key = index.IndexBuild(rows=16)
    assert launch._buffers[16].scratch.numel() == index.scratch_bytes(key)
    assert launch.covers(view.layers[0], 8) and not launch.covers(view.layers[0], 24)
    assert launch.describe() == (
        "2 kernels (widths [8, 16]), at most 34816 B of LDS and 184 registers"
    )
    assert launch.errors() == {"deadline": 0, "peer": 0, "fault": 0}


def test_the_select_launch_moves_the_step_on_once_a_pass(monkeypatch):
    """A step's launches tag by the step word and their layer: the word moves at the
    first launch of every pass over the layers."""
    launch, view, _, calls = _select_launch(monkeypatch)
    idx_q, batch = _select_step()
    steps = []
    for _ in range(2):
        for layer in view.layers:
            launch(layer, idx_q, None, batch)
            steps.append(int(launch.guard[0]))
    assert steps == [1, 1, 1, 2, 2, 2]
    assert [args[12] for _, args in calls] == [0, 1, 2, 0, 1, 2]
    # a pass that starts past layer 0 (the layers before run SGLang's) is a step too
    launch(view.layers[2], idx_q, None, batch)
    launch(view.layers[2], idx_q, None, batch)
    assert int(launch.guard[0]) == 4


def test_the_select_launch_refuses_what_it_cannot_read(monkeypatch):
    launch, view, _, calls = _select_launch(monkeypatch)
    idx_q, batch = _select_step()
    wide = torch.zeros(8, 2 * W.KV_ROWS, dtype=torch.bfloat16)
    for bad in (wide[:, ::2], idx_q.float(), idx_q[:4]):
        with pytest.raises(RuntimeError, match="the select launch of [48] rows takes"):
            launch(view.layers[1], bad, None, batch)
    batch.seq_lens = batch.seq_lens.int()
    with pytest.raises(RuntimeError, match="the select launch of 8 rows takes"):
        launch(view.layers[1], idx_q, None, batch)
    assert not calls
    launch, view, _, calls = _select_launch(monkeypatch, layout="hnd")
    idx_q, batch = _select_step()
    with pytest.raises(RuntimeError, match="layer 1's are 'hnd' torch.bfloat16"):
        launch(view.layers[1], idx_q, None, batch)
    assert not calls


def test_the_select_launch_holds_every_buffer_to_what_the_launch_reads(monkeypatch):
    """The launch addresses its buffers by the sizes it is told: the stage's
    ``check_launch`` holds every launch's to them on the host first, and refuses a
    cache the launch does not address."""
    from sgl_amd_mono.minimax_m31.gfx942.stages import index

    launch, view, pools, calls = _select_launch(monkeypatch)
    idx_q, batch = _select_step()
    table = _backend().req_to_token
    key = index.IndexBuild(rows=8)
    assert launch._keys == {rows: index.IndexBuild(rows=rows) for rows in (8, 16)}
    # what the step hands the launch is what a launch told these sizes reads
    assert index.launch_bytes(key, 3, 40, POOL_SLOTS, 64) == dict(
        idx_q=idx_q.numel() * 2,
        idx_k=pools[1][2].numel() * 2,
        r2t=table.numel() * 4,
        seq_lens=batch.seq_lens.numel() * 8,
        req_pool_indices=batch.req_pool_indices.numel() * 8,
        topk=launch._buffers[8].blocks.numel() * 4,
        scratch=launch._buffers[8].scratch.numel(),
        step=launch.guard.numel() * 4,
    )
    # an index-key cache a masked read would reach into (2 GiB)
    assert index.POOL_BYTES_MAX == 0x7FFFFFFF
    monkeypatch.setattr(index, "POOL_BYTES_MAX", POOL_SLOTS * 2 * W.KV_ROWS - 1)
    with pytest.raises(RuntimeError) as refused:
        launch(view.layers[1], idx_q, None, batch)
    assert str(refused.value) == (
        f"{F.NAME}: layer 1: {index.kernel_name(key)}: an index-K pool of 16384 "
        "bytes is past the 16383 that a slot's 32-bit offset and a masked read address"
    )
    monkeypatch.setattr(index, "POOL_BYTES_MAX", POOL_SLOTS * 2 * W.KV_ROWS)
    # a buffer of the launch's own that is a byte short
    whole = launch._buffers[8].scratch
    launch._buffers[8].scratch = whole[:-1]
    with pytest.raises(RuntimeError) as refused:
        launch(view.layers[1], idx_q, None, batch)
    assert str(refused.value) == (
        f"{F.NAME}: layer 1: {index.kernel_name(key)} reads {whole.numel()} bytes "
        f"of scratch, which holds {whole.numel() - 1}"
    )
    launch._buffers[8].scratch = whole
    # nothing went out, and the step did not move
    assert not calls and int(launch.guard[0]) == 0
    launch(view.layers[1], idx_q, None, batch)
    assert len(calls) == 1
    # a table that holds no request's verify rows
    launch._caches[1] = (pools[1][2], table[:, :4].contiguous())
    with pytest.raises(RuntimeError, match="a slot table of 3 x 4 holds no request's"):
        launch(view.layers[1], idx_q, None, batch)
    assert len(calls) == 1


def test_the_select_launch_tags_no_more_layers_than_a_steps_tags_tell_apart(
    monkeypatch,
):
    from sgl_amd_mono.minimax_m31.gfx942.stages import index

    monkeypatch.setattr(index, "LAYER_SLOTS", FRONT_LAYERS - 1)
    with pytest.raises(ValueError, match="tag by their layer, below 2: the model has"):
        _select_launch(monkeypatch)


# ------------------------------------------------------------ the core hand-off
class _Core(F.StandInCore):
    """The core stand-in, counting the layers it ran; where ``off`` names a layer,
    one value of that layer's rows is another."""

    def __init__(self, off=None, launch=False):
        self.ran, self.off, self.is_launch = [], off, launch

    def __call__(self, layer, q, blocks, state, forward_batch):
        assert tuple(q.shape) == (ROWS, WIDTH) and blocks.dtype == torch.int32
        assert tuple(blocks.shape) == (ROWS, WIDTH)
        self.ran.append(layer.index)
        rows = super().__call__(layer, q, blocks, state, forward_batch)
        if layer.index == self.off:
            rows = rows.clone()
            rows[5, 2] = (rows[5, 2] + 1) % PRIME
        return rows


@pytest.mark.parametrize(
    "others",
    [(), ("select",), ("ffn",), ("front", "select", "ffn")],
    ids=["core", "select and core", "core and ffn", "all four"],
)
def test_the_core_hand_off_is_the_models_step(others):
    theirs, their_calls = _sglang()
    core = _Core()
    stand_ins = dict(front=_Front, select=_Select, ffn=_Ffn)
    launches = {"core": core, **{name: stand_ins[name]() for name in others}}
    ours, our_calls = _ours(launches=launches)
    assert _digest(ours) == _digest(theirs)
    assert core.ran == list(range(len(SPARSE)))
    labels = [c[0] for c in our_calls]
    for i in range(len(SPARSE)):
        # SGLang selects once (the select's stand-in, the forward's own where the
        # select is not handed off); the core runs there and for the step
        assert labels.count(f"layer {i} self_attn select") == 1
        assert labels.count(f"layer {i} self_attn.forward_core") == 2
        # o_proj is applied once, on the core's rows (by the FFN segment's
        # stand-in where that takes it)
        assert labels.count(f"layer {i} o_proj") == 1


def test_the_core_hand_off_restores_o_proj_and_the_backends_hook():
    trace = _Trace()
    built = _built(_lm(trace))
    built.launches.update(core=_Core(), ffn=_Ffn())
    built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    for layer in built.view.layers:
        assert "forward" not in vars(layer.module.self_attn.o_proj)
    assert "_prepare_decode_topk_reuse" not in vars(_backend())


def test_o_proj_stays_detached_inside_an_outer_block():
    class Proj:
        def forward(self, x):
            return x + 1, None

    proj = Proj()
    with F._o_proj_input(proj):
        with F._o_proj_input(proj):
            assert proj.forward(1) == (1, None)
        # the inner block leaves the outer one's in place
        assert proj.forward(1) == (1, None)
    assert proj.forward(1) == (2, None) and "forward" not in vars(proj)


def test_a_core_hand_off_that_hands_other_rows_is_not_the_models():
    theirs, _ = _sglang()
    ours, _ = _ours(launches={"core": _Core(off=3)})
    assert _digest(ours) != _digest(theirs)


def test_check_mode_holds_a_core_launch_to_sglangs_own_on_the_same_blocks(caplog):
    built = _built(_lm(_Trace()))
    built.check = True
    built.launches.update(select=_Select(launch=True), core=_Core(off=2, launch=True))
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    records = [r for r in _checks(caplog) if " core, 8 rows: " in r.getMessage()]
    assert [r.levelno for r in records] == [
        logging.WARNING if i == 2 else logging.INFO for i in range(len(SPARSE))
    ]
    assert records[0].getMessage() == (
        "monokernel check: rank 0, layer 0 core, 8 rows: out bitwise"
    )
    assert (
        records[2]
        .getMessage()
        .startswith(
            "monokernel check: rank 0, layer 2 core, 8 rows: out 1 of 128 values differ"
        )
    )
    # the select launch before it is held to SGLang's blocks, a layer at a time
    selects = [r for r in _checks(caplog) if " select, 8 rows: " in r.getMessage()]
    assert [r.getMessage().rsplit(": ", 1)[1] for r in selects] == [
        "blocks bitwise"
    ] * len(SPARSE)
    assert built.summary() == (
        "select: a launch in 5 layers; core: a launch in 5 layers; SGLang's own "
        "modules for entry, front, ffn, tail"
    )


def test_check_mode_holds_a_core_launch_to_the_bound_it_declares(caplog):
    class Near(_Core):
        """... whose rows of layer 1 are a rounding off SGLang's, and of layer 3 far."""

        def __call__(self, layer, q, blocks, state, forward_batch):
            rows = super().__call__(layer, q, blocks, state, forward_batch)
            if layer.index in (1, 3):
                rows = rows.clone()
                rows[5, 2] += 1 if layer.index == 1 else 4096
            return rows

    built = _built(_lm(_Trace()))
    built.check = True
    built.bounds = {"core.out.rel": 2e-3}
    built.launches.update(core=Near(launch=True))
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    records = [r for r in _checks(caplog) if " core, 8 rows: " in r.getMessage()]
    # within the bound: logged as the others; outside it: a warning
    assert [r.levelno for r in records] == [
        logging.WARNING if i == 3 else logging.INFO for i in range(len(SPARSE))
    ]
    assert ": out 1 of 128 values differ, " in records[1].getMessage()
    assert ", rel " in records[1].getMessage()
    # the launch itself declares none: its rows are SGLang's
    assert F.CANDIDATES["core"].bounds == {}


# ------------------------------------------------------------ the core launch
CORE_ARGS = (
    "q",
    "k_cache",
    "v_cache",
    "topk",
    "out",
    "r2t",
    "seq_lens",
    "req_pool_indices",
    "scratch",
    "step",
    "r2t_rows",
    "r2t_cols",
    "slots",
    "layer",
    "stream",
)


def _core_launch(monkeypatch, widths=(8, 16), **env):
    """``CoreLaunch`` over the front launch's view and caches, with kernels that
    record their arguments: (the launch, the view, the caches a layer, the calls)."""
    _, view, pools, _, _ = _front_launch(monkeypatch, **env)
    calls = []
    budget = {"lds_bytes": 48384, "registers": 169, "accum_offset": 0, "stack": 0}
    launch = F.CoreLaunch(
        view, widths, 60.0, {}, compile=lambda _, name: (_Kernel(name, calls), budget)
    )
    return launch, view, pools, calls


def _core_step(rows=8):
    q = torch.zeros(rows, W.Q_ROWS, dtype=torch.bfloat16)
    blocks = torch.zeros(rows, 16, dtype=torch.int32)
    batch = SimpleNamespace(
        seq_lens=torch.arange(rows // 8) + 30,
        req_pool_indices=torch.arange(rows // 8) + 1,
    )
    return q, blocks, batch


def test_the_core_launch_passes_the_kernel_its_arguments_in_order(monkeypatch):
    import inspect

    from sgl_amd_mono.minimax_m31.gfx942.stages import sparse

    launch, view, pools, calls = _core_launch(monkeypatch)
    # the kernel's parameters, as this module orders its arguments
    launcher = sparse.build_sparse(sparse.SparseBuild(rows=8))
    assert tuple(inspect.signature(launcher.func).parameters) == CORE_ARGS
    q, blocks, batch = _core_step(16)
    table = _backend().req_to_token
    out = launch(view.layers[1], q, blocks, None, batch)
    ((name, args),) = calls
    assert name == sparse.kernel_name(sparse.SparseBuild(rows=16))
    assert len(args) == len(CORE_ARGS)
    assert dict(zip(CORE_ARGS, args)) == dict(
        q=q.data_ptr(),
        k_cache=pools[1][0].data_ptr(),
        v_cache=pools[1][1].data_ptr(),
        topk=blocks.data_ptr(),
        out=out.data_ptr(),
        r2t=table.data_ptr(),
        seq_lens=batch.seq_lens.data_ptr(),
        req_pool_indices=batch.req_pool_indices.data_ptr(),
        scratch=launch._buffers[16].scratch.data_ptr(),
        step=launch.guard.data_ptr(),
        r2t_rows=3,
        r2t_cols=40,
        slots=POOL_SLOTS,
        layer=1,
        stream="stream",
    )
    # o_proj's input, in the width's buffer
    assert out is launch._buffers[16].out
    assert out.dtype == torch.bfloat16 and tuple(out.shape) == (16, W.Q_ROWS)
    key = sparse.SparseBuild(rows=16)
    assert launch._buffers[16].scratch.numel() == sparse.scratch_bytes(key)
    assert launch.covers(view.layers[0], 8) and not launch.covers(view.layers[0], 24)
    assert launch.describe() == (
        "2 kernels (widths [8, 16]), at most 48384 B of LDS and 169 registers"
    )
    assert launch.errors() == {"deadline": 0, "peer": 0, "fault": 0}


def test_the_core_launch_moves_the_step_on_once_a_pass(monkeypatch):
    """A step's launches tag by the step word and their layer: the word moves at the
    first launch of every pass over the layers."""
    from sgl_amd_mono.minimax_m31.gfx942.stages import sparse

    launch, view, _, calls = _core_launch(monkeypatch)
    q, blocks, batch = _core_step()
    steps = []
    for _ in range(2):
        for layer in view.layers:
            launch(layer, q, blocks, None, batch)
            steps.append(int(launch.guard[0]))
    assert steps == [1, 1, 1, 2, 2, 2]
    assert [args[13] for _, args in calls] == [0, 1, 2, 0, 1, 2]
    # a pass that starts past layer 0 (the layers before run SGLang's) is a step too
    launch(view.layers[2], q, blocks, None, batch)
    launch(view.layers[2], q, blocks, None, batch)
    assert int(launch.guard[0]) == 4
    # a width's scratch and a layer's index: no two launches of a step alike
    taken = launch.salted()
    assert len(taken) == len(set(taken)) == 2 * FRONT_LAYERS
    assert {salt for _, salt in taken} == set(range(FRONT_LAYERS))
    assert launch.EPOCH == F.SelectLaunch.EPOCH
    F._salts({"core": launch})
    # a model of more layers than a step's tags tell apart
    monkeypatch.setattr(sparse, "LAYER_SLOTS", FRONT_LAYERS - 1)
    with pytest.raises(ValueError, match="tag by their layer, below 2: the model has"):
        _core_launch(monkeypatch)


def test_the_core_launch_refuses_what_it_cannot_read(monkeypatch):
    launch, view, _, calls = _core_launch(monkeypatch)
    q, blocks, batch = _core_step()
    wide = torch.zeros(8, 2 * W.Q_ROWS, dtype=torch.bfloat16)
    for bad in (wide[:, ::2], q.float(), q[:4]):
        with pytest.raises(RuntimeError, match="the core launch of [48] rows takes"):
            launch(view.layers[1], bad, blocks, None, batch)
    for bad in (blocks.long(), blocks[:, :8], torch.zeros(8, 32).int()[:, ::2]):
        with pytest.raises(RuntimeError, match="the core launch of 8 rows takes"):
            launch(view.layers[1], q, bad, None, batch)
    batch.seq_lens = batch.seq_lens.int()
    with pytest.raises(RuntimeError, match="the core launch of 8 rows takes"):
        launch(view.layers[1], q, blocks, None, batch)
    assert not calls
    for env in (dict(layout="hnd"), dict(pool_dtype=torch.float32)):
        launch, view, _, calls = _core_launch(monkeypatch, **env)
        q, blocks, batch = _core_step()
        with pytest.raises(RuntimeError, match="the core launch reads K and V as"):
            launch(view.layers[1], q, blocks, None, batch)
        assert not calls


def test_the_core_launch_holds_every_buffer_to_what_the_launch_reads(monkeypatch):
    """As the select launch: the stage's ``check_launch`` before every launch."""
    from sgl_amd_mono.minimax_m31.gfx942.stages import sparse

    launch, view, pools, calls = _core_launch(monkeypatch)
    q, blocks, batch = _core_step()
    table = _backend().req_to_token
    key = sparse.SparseBuild(rows=8)
    assert launch._keys == {rows: sparse.SparseBuild(rows=rows) for rows in (8, 16)}
    assert sparse.launch_bytes(key, 3, 40, POOL_SLOTS) == dict(
        q=q.numel() * 2,
        k_cache=pools[1][0].numel() * 2,
        v_cache=pools[1][1].numel() * 2,
        topk=blocks.numel() * 4,
        out=launch._buffers[8].out.numel() * 2,
        r2t=table.numel() * 4,
        seq_lens=batch.seq_lens.numel() * 8,
        req_pool_indices=batch.req_pool_indices.numel() * 8,
        scratch=launch._buffers[8].scratch.numel(),
        step=launch.guard.numel() * 4,
    )
    # a cache a masked read of the launch would reach into (2 GiB)
    assert sparse.POOL_BYTES_MAX == 0x7FFFFFFF
    monkeypatch.setattr(sparse, "POOL_BYTES_MAX", POOL_SLOTS * 2 * W.KV_ROWS - 1)
    with pytest.raises(RuntimeError) as refused:
        launch(view.layers[1], q, blocks, None, batch)
    assert str(refused.value) == (
        f"{F.NAME}: layer 1: {sparse.kernel_name(key)}: a K or V pool of 16384 "
        "bytes is past the 16383 that a slot's 32-bit offset and a masked read address"
    )
    monkeypatch.setattr(sparse, "POOL_BYTES_MAX", POOL_SLOTS * 2 * W.KV_ROWS)
    # the launch's own output, a row short
    whole = launch._buffers[8].out
    launch._buffers[8].out = whole[:-1]
    with pytest.raises(RuntimeError) as refused:
        launch(view.layers[1], q, blocks, None, batch)
    assert str(refused.value) == (
        f"{F.NAME}: layer 1: {sparse.kernel_name(key)} reads {whole.numel() * 2} "
        f"bytes of out, which holds {(whole.numel() - W.Q_ROWS) * 2}"
    )
    launch._buffers[8].out = whole
    # nothing went out, and the step did not move
    assert not calls and int(launch.guard[0]) == 0
    launch(view.layers[1], q, blocks, None, batch)
    assert len(calls) == 1
    # a launch on tensors of its own is held too (a probe step's): a V cache of a
    # slot fewer than the K cache
    monkeypatch.setattr(sparse, "POOL_BYTES_MAX", 0x7FFFFFFF)
    p = F._probe(8, 0, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="layer 0: .* bytes of v_cache, which holds"):
        launch._launch(
            8, 0, p.q, p.blocks, p.k, p.v[:-1], p.table, p.lengths, p.slots_of
        )
    assert len(calls) == 1


def test_a_hand_off_pass_that_fails_does_not_stop_the_step(caplog):
    """Check mode's extra passes are a test hook: one that raises is said, and the
    step and the other passes go on."""

    class Broken(F.StandInSelect):
        def __call__(self, layer, idx_q, state, forward_batch):
            raise ValueError("topk_out shape (1, 8, 16) does not match")

    built = _built(_lm(_Trace()))
    built.check = True
    built.standins["select"] = Broken()
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        out = built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert _digest(out) == _digest(_sglang()[0])
    failed = [r for r in caplog.records if "could not run" in r.getMessage()]
    # the select's alone, the core's (its stand-in learns SGLang's blocks from the
    # select's), all four and the two whole hand-offs over them
    assert [r.levelno for r in failed] == [logging.WARNING] * 5
    assert failed[0].getMessage() == (
        "monokernel check: rank 0, step of 8 rows, hand-off select around SGLang's "
        "own modules: could not run: ValueError: topk_out shape (1, 8, 16) does not "
        "match"
    )
    # the passes that do not take the select's hand-off still ran and are SGLang's
    ran = [r for r in _checks(caplog) if r not in failed]
    assert [r.getMessage() for r in ran] == [
        HAND_OFF % "ffn" + "own modules: bit for bit SGLang's",
        HAND_OFF % "front" + "own modules: bit for bit SGLang's",
        IS_THE_MODELS,
    ]
    # o_proj, the backend's hook and the forward's own segments are back in place
    assert built.launches == {} and not built._in_handoffs
    assert "_prepare_decode_topk_reuse" not in vars(_backend())
    for layer in built.view.layers:
        assert "forward" not in vars(layer.module.self_attn.o_proj)


def _picks(ids, weights) -> tuple:
    """A launch's routing: int32 ids and f32 weights, as its scratch holds them."""
    return (
        torch.tensor(ids, dtype=torch.int32),
        torch.tensor(weights, dtype=torch.float32),
    )


def test_a_launchs_experts_are_held_to_sglangs_a_row_at_a_time():
    ids = [[3, 1, 2, 0], [4, 5, 6, 7], [1, 2, 3, 4]]
    weights = [[0.5, 0.25, 0.125, 0.125]] * 3
    theirs = torch.tensor(ids), torch.tensor(weights)  # SGLang's ids are int64
    same, text, exact = F._experts(_picks(ids, weights), theirs, None, None)
    assert same.tolist() == [True] * 3 and text == "identical" and exact
    # the same experts in the same order, a weight's last bit off in one row
    off = [list(row) for row in weights]
    off[1][2] = torch.nextafter(torch.tensor(0.125), torch.tensor(1.0)).item()
    same, text, exact = F._experts(_picks(ids, off), theirs, None, None)
    assert same.tolist() == [True] * 3 and not exact
    assert text == (
        "SGLang's in every row, their weights bit for bit in 2 of 3 "
        "(max |diff| 1.49e-08)"
    )
    # a row routed to another expert, and one to the same experts in another order:
    # neither is SGLang's
    other = [list(row) for row in ids]
    other[0][3] = 9
    other[2][:2] = [2, 1]
    same, text, exact = F._experts(_picks(other, weights), theirs, None, None)
    assert same.tolist() == [False, True, False] and not exact
    assert text == (
        "SGLang's in 1 of 3 rows: row 0 routed to [3, 1, 2, 9] for SGLang's "
        "[3, 1, 2, 0], row 2 routed to [2, 1, 3, 4] for SGLang's [1, 2, 3, 4]"
    )
    # another shape is no row's
    same, text, exact = F._experts(
        _picks(ids, weights), (theirs[0][:2], theirs[1][:2]), 0, 0
    )
    assert same.tolist() == [False] * 3 and not exact
    assert text == "(3, 4) against SGLang's (2, 4)"


def test_a_row_routed_elsewhere_is_named_with_where_sglang_ranks_its_experts():
    scores = torch.full((3, 16), -1.0)
    scores[0, [3, 1, 2, 0, 9]] = torch.tensor([4.0, 3.0, 2.0, 1.0, 0.5])
    bias = torch.zeros(16)
    sigmoid = lambda x: torch.sigmoid(torch.tensor(x)).item()  # noqa: E731

    def scored(mine, x, other, y):
        a, b = sigmoid(x), sigmoid(y)
        return f"(it scores expert {mine} {a:.9g} and {other} {b:.9g}, {abs(a - b):.3g} apart)"

    text = F._ranked(0, [3, 1, 2, 9], [3, 1, 2, 0], scores, bias)
    assert text == (
        "row 0 routed to [3, 1, 2, 9] (SGLang ranks them [0, 1, 2, 4]) for SGLang's "
        f"[3, 1, 2, 0] {scored(0, 1.0, 9, 0.5)}"
    )
    # the correction bias ranks too: with it expert 12 is SGLang's fifth, not 9
    bias[12] = 1.0
    text = F._ranked(0, [3, 1, 2, 9], [3, 1, 2, 0], scores, bias)
    assert "(SGLang ranks them [0, 1, 2, 5])" in text
    # SGLang's own four lead in SGLang's order, whatever these scores make of two
    # that tie; of the others the lower expert leads a tie
    scores[2, [1, 2]] = 2.0
    text = F._ranked(2, [2, 1, 5, 4], [1, 2, 3, 4], scores, torch.zeros(16))
    assert "(SGLang ranks them [1, 0, 5, 3])" in text
    assert scored(1, 2.0, 2, 2.0) in text and text.endswith(", 0 apart)")
    # the row's step, where the caller knows it
    text = F._ranked(2, [2, 1, 5, 4], [1, 2, 3, 4], scores, torch.zeros(16), step=37)
    assert text.startswith("row 2 of step 37 routed to [2, 1, 5, 4] (SGLang ranks ")
    # a NaN ranks last, and an expert that is none (a padded row's -1) has no rank
    scores[1, 0] = float("nan")
    text = F._ranked(1, [0, 1, 2, -1], [1, 2, 3, 4], scores, torch.zeros(16))
    assert "(SGLang ranks them [15, 0, 1, '?'])" in text
    text = F._ranked(1, [-1, 1, 2, 3], [1, 2, 3, 4], scores, torch.zeros(16))
    assert text.endswith("for SGLang's [1, 2, 3, 4]")
    # without SGLang's scores, or the bias: the experts only
    assert F._ranked(4, [1, 2], [2, 1], None, bias) == (
        "row 4 routed to [1, 2] for SGLang's [2, 1]"
    )
    assert F._ranked(4, [1, 2], [2, 1], scores, None) == (
        "row 4 routed to [1, 2] for SGLang's [2, 1]"
    )


def test_rows_routed_elsewhere_are_named_up_to_a_few():
    ids = [[i, i + 1, i + 2, i + 3] for i in range(6)]
    weights = [[0.25] * 4] * 6
    theirs = torch.tensor(ids), torch.tensor(weights)
    other = [[row[0], row[1], row[2], 99] for row in ids]
    same, text, _ = F._experts(_picks(other, weights), theirs, None, None)
    assert same.tolist() == [False] * 6
    assert text.startswith("SGLang's in 0 of 6 rows: row 0 routed to [0, 1, 2, 99] ")
    assert text.count("row ") == F.CHECK_ROWS and text.endswith(", and 2 more rows")
    assert "; " not in text  # the log line splits its outputs there


def test_the_ffn_launch_reads_its_routing_from_the_launchs_scratch(monkeypatch):
    launch, _, runner, _, _ = _ffn_launch(monkeypatch)
    ids = (torch.arange(32, dtype=torch.int32).reshape(8, 4) * 37) % 128
    weights = torch.arange(32, dtype=torch.float32).reshape(8, 4) / 64
    # the route region: a row's four experts, then their four weights, each the
    # value word of a (value, tag) pair; the region runs on past them
    words = torch.cat([ids, weights.view(torch.int32)], dim=1)
    pairs = torch.stack([words, torch.full_like(words, 0x5A5A5A5A)], dim=-1)
    rest = torch.full((256,), 0xEE, dtype=torch.uint8)
    runner.regions = {
        (8, "route"): torch.cat([pairs.reshape(-1).view(torch.uint8), rest])
    }
    got_ids, got_weights = launch.picked(8)
    assert got_ids.dtype == torch.int32 and torch.equal(got_ids, ids)
    assert got_weights.dtype == torch.float32 and torch.equal(got_weights, weights)
    # a launch built without the router routes nothing
    monkeypatch.setattr(F.FfnLaunch, "BUILD", {**F.FfnLaunch.BUILD, "router": False})
    assert launch.picked(8) is None


class _Routing(F.StandInFfn):
    """A launch with a router, for the check: SGLang's own FFN, handing on the
    experts SGLang's top-k picked. ``swap`` (row, expert): but that row's last expert,
    and its output; ``off`` (row): but one value of that row's output."""

    is_launch = True

    def __init__(self, swap=None, off=None):
        self.swap, self.off, self.last = swap, off, None

    def __call__(self, layer, attn, residual, forward_batch):
        topk = getattr(layer.module.mlp, "topk", None)
        if topk is None:
            self.last = None
            return super().__call__(layer, attn, residual, forward_batch)
        seen = {}
        with F._tapped(topk, "forward", lambda out: seen.update(out=out)):
            out, residual = super().__call__(layer, attn, residual, forward_batch)
        weights, ids = seen["out"][0].clone().float(), seen["out"][1].clone()
        out = out.clone()
        if self.swap is not None:
            row, expert = self.swap
            ids[row, 3] = expert
            out[row] = out[row] + 1
        if self.off is not None:
            out[self.off, 2] = out[self.off, 2] + 1
        self.last = ids, weights
        return out, residual

    def picked(self, rows):
        return self.last


def _routing(launch, unnamed=False):
    """A forward in check mode whose layer 3 is a MoE with a top-k, its FFN segment
    run by ``launch``."""
    built = _built(_lm(_Trace()))
    built.check = True
    built.view.layers[3].module.mlp = _Moe("layer 3 moe", unnamed=unnamed)
    built.launches["ffn"] = launch
    return built


def _layer_3(caplog) -> list:
    return [r for r in _checks(caplog) if ", layer 3 ffn, 8 rows: " in r.getMessage()]


def test_check_mode_holds_a_launchs_routing_to_sglangs(caplog):
    built = _routing(_Routing())
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    records = [r for r in _checks(caplog) if " ffn, 8 rows: " in r.getMessage()]
    assert [r.levelno for r in records] == [logging.INFO] * len(SPARSE)
    for i, r in enumerate(records):
        # a layer whose launch routes says so first; the others have no router
        experts = "experts identical; " if i == 3 else ""
        assert r.getMessage() == (
            f"monokernel check: rank 0, layer {i} ffn, 8 rows: {experts}out bitwise; "
            "residual bitwise"
        )
    # the taps are gone: the module's own top-k and scores again
    mlp = built.view.layers[3].module.mlp
    assert mlp.topk.forward == mlp._topk
    assert "_compute_router_logits" not in vars(mlp)


def test_a_row_routed_elsewhere_is_a_warning_and_not_held_to_the_bound(caplog):
    import re

    built = _routing(_Routing(swap=(5, 99)))
    # the row's output differs by construction: no bound holds it
    built.bounds = {"ffn.out.rel": 1e-9, "ffn.residual.max_abs": 0.0}
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        for _ in range(F.CHECK_FIRST + 1):
            built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    records = _layer_3(caplog)
    # every step, the quiet one too
    assert [r.levelno for r in records] == [logging.WARNING] * (F.CHECK_FIRST + 1)
    assert re.fullmatch(
        r"monokernel check: rank 0, layer 3 ffn, 8 rows: experts SGLang's in 7 of 8 "
        r"rows: row 5 of step 1 routed to \[(\d+), (\d+), (\d+), 99\] for SGLang's "
        r"\[\1, \2, \3, \d+\]; out bitwise \(the 7 rows with SGLang's experts\); "
        r"residual bitwise",
        records[0].getMessage(),
    ), records[0].getMessage()
    # the same row every step, named with its step
    for step, r in enumerate(records, start=1):
        assert f"rows: row 5 of step {step} routed to [" in r.getMessage()
    # the quiet step logs no other layer
    quiet = [r for r in _checks(caplog) if " ffn, 8 rows: " in r.getMessage()]
    assert len(quiet) == F.CHECK_FIRST * len(SPARSE) + 1


def test_the_rows_with_sglangs_experts_are_held_to_the_bound(caplog):
    # row 5 is routed elsewhere and row 2's output is off: outside a tight bound
    built = _routing(_Routing(swap=(5, 99), off=2))
    built.bounds = {"ffn.out.rel": 1e-9}
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    message = _layer_3(caplog)[0].getMessage()
    assert "; out 1 of 112 values differ, " in message
    # and each of them on its own: row 2 is the third of the seven
    rels = message.split(" (the 7 rows with SGLang's experts); rows rel [")[1]
    rels, rest = rels.split("]; ")
    assert rest == "residual bitwise"
    rels = [float(v) for v in rels.split(", ")]
    assert len(rels) == 7 and rels[2] > 0 and sum(rels) == rels[2]
    # a launch whose every row is SGLang's is held on all of them
    caplog.clear()
    built = _routing(_Routing(off=2))
    built.bounds = {"ffn.out.rel": 0.5}
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
        built.bounds = {"ffn.out.rel": 1e-9}
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    records = _layer_3(caplog)
    assert [r.levelno for r in records] == [logging.INFO, logging.WARNING]
    for r in records:
        assert "rows: experts identical; out 1 of 128 values differ, " in r.getMessage()
        assert "; rows rel [0, 0, " in r.getMessage()


def test_a_launch_whose_every_row_is_routed_elsewhere_has_no_output_to_hold(caplog):
    class Elsewhere(_Routing):
        def picked(self, rows):
            if self.last is None:
                return None
            ids, weights = self.last
            return ids + 1, weights

    built = _routing(Elsewhere())
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    record = _layer_3(caplog)[0]
    assert record.levelno == logging.WARNING
    message = record.getMessage()
    assert (
        "rows: experts SGLang's in 0 of 8 rows: row 0 of step 1 routed to " in message
    )
    assert message.endswith(
        "; out not compared (no row has SGLang's experts); residual bitwise"
    )


def test_a_router_that_hands_on_no_picks_is_said_once(caplog):
    # SGLang's top-k names no picks: the launch's routing cannot be held to it
    built = _routing(_Routing(), unnamed=True)
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    records = _layer_3(caplog)
    assert [r.levelno for r in records] == [logging.INFO] * 2
    assert (
        records[0]
        .getMessage()
        .endswith(
            "rows: experts not held to SGLang's, whose router handed on none; out "
            "bitwise; residual bitwise"
        )
    )
    said = [
        r for r in _checks(caplog) if "could not read the experts" in r.getMessage()
    ]
    assert [r.levelno for r in said] == [logging.WARNING]
    assert said[0].getMessage() == (
        "monokernel check: rank 0 could not read the experts SGLang's router picks "
        "(layer 3): the launch's rows are held to its bounds, not their routing"
    )


def _group(name, method="ca", custom=object()):
    return SimpleNamespace(
        unique_name=name,
        ca_comm=custom,
        _resolve_outplace_all_reduce_method=lambda t: f"{method}" if method else None,
    )


def test_check_mode_logs_how_the_layer_boundaries_sums_run(monkeypatch, caplog):
    import sglang.srt.distributed.parallel_state as parallel_state
    import sglang.srt.layers.moe.utils as moe_utils

    tp = _group("tp:0")
    monkeypatch.setattr(parallel_state, "get_attn_tp_group", lambda: tp)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp)
    monkeypatch.setattr(moe_utils, "post_experts_reduction_group", lambda: tp)
    sample = torch.empty(16, W.HIDDEN, dtype=torch.bfloat16)
    assert SUMS(sample) == [
        "all-reduce of attn output: group tp:0, method ca, custom object, rows 16",
        "all-reduce of moe output: group tp:0, method ca, custom object, rows 16",
        "all-reduce of dense output: group tp:0, method ca, custom object, rows 16",
        "all-reduce: the three sums run over one group",
    ]
    # another group for the MoE's, without a custom all-reduce
    other = _group("moe_tp:0", method=None, custom=None)
    monkeypatch.setattr(moe_utils, "post_experts_reduction_group", lambda: other)
    lines = SUMS(sample)
    assert lines[1] == (
        "all-reduce of moe output: group moe_tp:0, method None, custom none, rows 16"
    )
    assert lines[3] == "all-reduce: the three sums run over OTHER groups"
    # every rank logs them at a width's first checked step, once
    monkeypatch.setattr(F, "_sums", SUMS)
    built = _built(_lm(_Trace()))
    built.check = True
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    logged = [r.getMessage() for r in _checks(caplog) if "all-reduce" in r.getMessage()]
    assert logged == [
        "monokernel check: rank 0 all-reduce of attn output: group tp:0, method ca, "
        "custom object, rows 8",
        "monokernel check: rank 0 all-reduce of moe output: group moe_tp:0, method "
        "None, custom none, rows 8",
        "monokernel check: rank 0 all-reduce of dense output: group tp:0, method ca, "
        "custom object, rows 8",
        "monokernel check: rank 0 all-reduce: the three sums run over OTHER groups",
    ]


def test_a_run_inside_a_custom_all_reduces_capture_is_one_before_the_recording(
    monkeypatch,
):
    """What ``_warming_up`` reads of SGLang: a group's custom all-reduce that is in
    use and inside its capture context returns zeros for the sums (the caller reads
    that the stream is not recording), so one such group makes the run one before
    the recording. A group without one, with a disabled one, or with one outside the
    context sums for real."""
    import sglang.srt.distributed.parallel_state as parallel_state
    import sglang.srt.layers.moe.utils as moe_utils

    def groups(attn, moe, dense):
        monkeypatch.setattr(parallel_state, "get_attn_tp_group", lambda: attn)
        monkeypatch.setattr(moe_utils, "post_experts_reduction_group", lambda: moe)
        monkeypatch.setattr(parallel_state, "get_tp_group", lambda: dense)

    def custom(capturing, disabled=False):
        return SimpleNamespace(_IS_CAPTURING=capturing, disabled=disabled)

    idle = _group("tp:0", custom=custom(False))
    groups(idle, idle, idle)
    assert not F._warming_up()
    inside = _group("tp:0", custom=custom(True))
    groups(inside, inside, inside)
    assert F._warming_up()
    # one of the three is enough: another group for the MoE's sums
    groups(idle, _group("moe_tp:0", custom=custom(True)), idle)
    assert F._warming_up()
    # no custom all-reduce, and a disabled one inside the context
    without = _group("tp:0", method=None, custom=None)
    groups(without, without, without)
    assert not F._warming_up()
    disabled = _group("tp:0", method=None, custom=custom(True, disabled=True))
    groups(disabled, disabled, disabled)
    assert not F._warming_up()
    # a communicator that does not say whether it is disabled is taken as SGLang's
    # group takes it: disabled
    unsaid = _group("tp:0", custom=SimpleNamespace(_IS_CAPTURING=True))
    groups(unsaid, unsaid, unsaid)
    assert not F._warming_up()


def test_sums_that_cannot_be_read_do_not_stop_the_step(monkeypatch, caplog):
    def unreadable(sample):
        raise RuntimeError("no TP group")

    monkeypatch.setattr(F, "_sums", unreadable)
    built = _built(_lm(_Trace()))
    built.check = True
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        out = built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert out is not None
    logged = [r.getMessage() for r in _checks(caplog) if "all-reduce" in r.getMessage()]
    assert logged == [
        "monokernel check: rank 0 all-reduce: could not be read: RuntimeError: no TP "
        "group"
    ]


def _bytes(t: torch.Tensor) -> bytes:
    return t.detach().contiguous().view(torch.uint8).numpy().tobytes()


def test_a_tap_hands_on_what_the_module_returned():
    out = torch.ones(2, 3)
    owner = SimpleNamespace(forward=lambda x: out)
    own = owner.forward
    # whatever the listener returns, the caller gets the module's own output
    with F._tapped(owner, "forward", lambda seen: "something else"):
        assert owner.forward(None) is out
    assert owner.forward is own

    class Module:
        def scores(self):
            return out

    module = Module()
    with F._tapped(module, "scores", lambda seen: seen.clone()):
        assert module.scores() is out
    assert "scores" not in vars(module)


def test_check_mode_changes_nothing_of_a_launched_step():
    # check mode taps SGLang's router in its reference of a launched FFN: the step
    # the launch runs is the step without check mode
    checked = _routing(_Routing(swap=(5, 99), off=2))
    plain = _routing(_Routing(swap=(5, 99), off=2))
    plain.check = False
    out = checked.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    want = plain.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert out.dtype == want.dtype and _bytes(out) == _bytes(want)


def test_a_steps_front_launches_take_a_scratch_and_a_salt_no_two_alike(monkeypatch):
    from sgl_amd_mono.minimax_m31.gfx942.stages import linear

    launch, view, _, _, _ = _front_launch(monkeypatch)
    taken = launch.salted()
    # a width's scratch, a layer's index
    assert len(taken) == len(set(taken)) == 2 * FRONT_LAYERS
    assert {salt for _, salt in taken} == set(range(FRONT_LAYERS))
    assert {where for where, _ in taken} == {
        launch._buffers[8].scratch.data_ptr(),
        launch._buffers[16].scratch.data_ptr(),
    }
    assert max(salt for _, salt in taken) < linear.SALTS
    assert launch.EPOCH == (
        "the forward steps its epoch once a pass over the layers, a salt a layer"
    )
    assert F.SelectLaunch.EPOCH == launch.EPOCH
    assert F.FfnLaunch.EPOCH == "the launch moves its own epoch"
    F._salts({"front": launch})
    # two launches that would read each other's flags are refused at load
    other = SimpleNamespace(salted=lambda: taken[:1])
    with pytest.raises(RuntimeError, match="two launches of a step would take salt 0"):
        F._salts({"front": launch, "select": other})
    # a model of more layers than a scratch has copies of its flags
    monkeypatch.setattr(linear, "SALTS", FRONT_LAYERS - 1)
    with pytest.raises(ValueError, match="take a salt each, of 2: the model has 3"):
        _front_launch(monkeypatch)


def test_the_front_launch_takes_the_guards_fault_injection(monkeypatch):
    from sgl_amd_mono.minimax_m31.gfx942.stages import front

    built = []
    own = front.build_front
    monkeypatch.setattr(front, "build_front", lambda key: built.append(key) or own(key))
    # this rank's (rank 0 here): its site and count go into every kernel's build
    monkeypatch.setenv("SGLANG_AMD_MONO_FAULT_INJECT", "0:2:17")
    _front_launch(monkeypatch)
    assert {(key.fault_site, key.fault_after, key.stop) for key in built} == {
        (2, 17, True)
    }
    # another rank's: none
    built.clear()
    monkeypatch.setenv("SGLANG_AMD_MONO_FAULT_INJECT", "1:2:17")
    _front_launch(monkeypatch)
    assert {(key.fault_site, key.fault_after) for key in built} == {(0, 0)}


class _FlyLaunch:
    """A FlyDSL launch as ``_compiled`` reads one: its function's parameters, and a
    call, which notes its arguments and whether FlyDSL would compile only."""

    def __init__(self, func, seen):
        self.func, self.seen = func, seen

    def __call__(self, *args, **kwargs):
        self.seen.append((args, kwargs, os.environ.get("COMPILE_ONLY")))


def _launches(seen):
    def old(x, scratch, epoch, stream=None):
        """A launch whose last argument is the stream."""

    def salted(x, scratch, epoch, stream=None, salt=0):
        """A launch that takes a salt after the stream."""

    return [_FlyLaunch(func, seen) for func in (old, salted)]


def test_a_launch_is_compiled_at_load_with_its_arguments_in_its_order(monkeypatch):
    """FlyDSL 0.5.1 hands a launch's compiled function out at load without running
    the launch: zeros in the launch's own order, the stream where it takes it. That
    function is what a step calls; the launch object is never called."""
    import flydsl.compiler as flyc

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "stream")
    asked, seen = [], []
    monkeypatch.setattr(
        flyc, "compile", lambda *args, **kwargs: asked.append((args, kwargs)) or "f"
    )
    launches = _launches(seen)
    assert [F._compiled(launch) for launch in launches] == ["f", "f"]
    assert asked == [
        ((launches[0], 0, 0, 0, "stream"), {"compile_only": True}),
        ((launches[1], 0, 0, 0, "stream", 0), {"compile_only": True}),
    ]
    assert seen == []


def test_a_flydsl_without_the_keyword_is_refused_where_a_segments_launch_is_built(
    monkeypatch,
):
    """FlyDSL before 0.5.1 takes no ``compile_only`` keyword, by which a segment's
    own launch gets its compiled function at load. Where such launches are built
    (check mode) the spec refuses the start; the whole-layer launches, which a
    serving process builds alone, take none of it."""
    import flydsl.compiler as flyc

    def old(launch, *args):
        """``flyc.compile`` without the keyword."""

    def new(launch, *args, compile_only=False):
        """``flyc.compile`` with it."""

    class Unreadable:
        """One whose signature cannot be read: taken for an older FlyDSL's."""

        __signature__ = 0

        def __call__(self, launch, *args, **kwargs):
            raise AssertionError("nothing is compiled to find this out")

    monkeypatch.setattr(F, "LAUNCHES", ("whole", "ends"))
    for check, compile, refused in (
        ("1", old, True),
        ("1", Unreadable(), True),
        ("1", new, False),
        ("0", old, False),
    ):
        monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", check)
        monkeypatch.setattr(flyc, "compile", compile)
        reasons = F.flydsl_reasons()
        assert len(reasons) == refused
        if refused:
            assert reasons[0].startswith("the four segments' own launches (SGLANG_AMD")
            assert reasons[0].endswith("which this FlyDSL does not have (0.5.1 on)")
    # it is one of the spec's reasons against the model, after the walk's
    monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", "1")
    monkeypatch.setattr(flyc, "compile", old)
    monkeypatch.setattr(W, "model_reasons", lambda lm, hf_config, copies: [])
    monkeypatch.setattr(F, "walk_reasons", lambda lm: ["the walk's"])
    assert F.model_reasons(None, None, {}) == ["the walk's", *F.flydsl_reasons()]
    assert len(F.model_reasons(None, None, {})) == 2


def test_a_launch_compiled_at_load_is_what_its_steps_call(monkeypatch):
    from sgl_amd_mono.minimax_m31.gfx942 import layer

    seen = []
    monkeypatch.setattr(F, "ensure_writable_flydsl_cache", lambda: None)
    monkeypatch.setattr(F, "_compiled", lambda launch: seen.append(launch) or "f")
    monkeypatch.setattr(layer, "assert_resident", lambda launch, name: {name: 1})
    launch = object()
    assert F._compile(launch, "a launch") == ("f", {"a launch": 1})
    assert seen == [launch]


class _WithShared(_Routing):
    """... whose shared expert is a stage: it also shows the SwiGLU output SGLang's
    shared expert computed (``mid_off``: but one value of it)."""

    def __init__(self, mid_off=False, **kwargs):
        super().__init__(**kwargs)
        self.mid_off, self.mid = mid_off, None

    def __call__(self, layer, attn, residual, forward_batch):
        shared = getattr(layer.module.mlp, "shared_experts", None)
        if shared is None:
            self.mid = None
            return super().__call__(layer, attn, residual, forward_batch)
        seen = {}
        with F._tapped(shared, "act_fn", lambda out: seen.update(mid=out.clone())):
            result = super().__call__(layer, attn, residual, forward_batch)
        self.mid = seen["mid"]
        if self.mid_off:
            self.mid[1, 3] = self.mid[1, 3] + 1
        return result

    def shared_mid(self, rows):
        return self.mid


def test_check_mode_holds_a_launchs_shared_expert_to_sglangs_bits(caplog):
    built = _routing(_WithShared())
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    record = _layer_3(caplog)[0]
    assert record.levelno == logging.INFO
    assert record.getMessage().endswith(
        "rows: experts identical; smid bitwise; out bitwise; residual bitwise"
    )
    # the taps are gone
    shared = built.view.layers[3].module.mlp.shared_experts
    assert shared.act_fn(torch.zeros(1, WIDTH)).shape == (1, WIDTH)
    # one value of it off: a warning whatever the output's bound, in a quiet step too
    caplog.clear()
    built = _routing(_WithShared(mid_off=True))
    built.bounds = {"ffn.out.rel": 0.5}
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        for _ in range(F.CHECK_FIRST + 1):
            built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    records = _layer_3(caplog)
    assert [r.levelno for r in records] == [logging.WARNING] * (F.CHECK_FIRST + 1)
    assert "; smid 1 of 128 values differ, " in records[0].getMessage()


def test_a_shared_expert_whose_activation_is_not_seen_is_said_once(caplog):
    class Shows(_Routing):
        def shared_mid(self, rows):
            return None if self.last is None else torch.zeros(rows, WIDTH)

    built = _routing(Shows())
    del built.view.layers[3].module.mlp.shared_experts
    built.view.layers[3].module.mlp._forward_shared_experts = lambda x: _mix(
        "layer 3 moe shared", x
    )
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    records = _layer_3(caplog)
    assert [r.levelno for r in records] == [logging.INFO] * 2
    assert all("smid" not in r.getMessage() for r in records)
    said = [r for r in _checks(caplog) if "SwiGLU output" in r.getMessage()]
    assert [r.levelno for r in said] == [logging.WARNING]
    assert said[0].getMessage() == (
        "monokernel check: rank 0 could not read the SwiGLU output of SGLang's shared "
        "expert (layer 3): the launch's is not held to it"
    )


def test_weights_a_rounding_off_sglangs_are_a_warning(caplog):
    class Rounded(_Routing):
        def picked(self, rows):
            if self.last is None:
                return None
            ids, weights = self.last
            weights = weights.clone()
            weights[2, 1] = torch.nextafter(weights[2, 1], weights[2, 1] + 1)
            return ids, weights

    built = _routing(Rounded())
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        for _ in range(F.CHECK_FIRST + 1):
            built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    records = _layer_3(caplog)
    # the experts and their order are SGLang's, a weight's last bit is not: every step
    assert [r.levelno for r in records] == [logging.WARNING] * (F.CHECK_FIRST + 1)
    assert (
        "rows: experts SGLang's in every row, their weights bit for bit in 7 of 8 "
        in records[0].getMessage()
    )
    assert records[0].getMessage().endswith("; out bitwise; residual bitwise")


# ------------------------------------------------------------ the whole hand-off
class _Whole(F.StandInWhole):
    """The whole-layer stand-in over stand-ins of its own, counting the layers it
    ran (from each to its next); ``skip``: layers it does not take; where ``off``
    names a layer, one value of the q it returns for the next layer is another."""

    def __init__(self, skip=(), off=None, launch=False):
        own = dict(
            front=F.StandInFront(),
            select=F.StandInSelect(),
            core=F.StandInCore(),
            ffn=F.StandInFfn(),
        )
        super().__init__(own)
        self.ran, self.skip, self.off, self.is_launch = [], skip, off, launch

    def covers(self, layer, rows):
        return layer.index not in self.skip

    def __call__(
        self, layer, after, q, blocks, state, residual, positions, forward_batch
    ):
        assert after.index == layer.index + 1
        assert tuple(q.shape) == (ROWS, WIDTH) and blocks.dtype == torch.int32
        assert tuple(blocks.shape) == tuple(residual.shape) == (ROWS, WIDTH)
        self.ran.append(layer.index)
        q, blocks, residual, idx_q = super().__call__(
            layer, after, q, blocks, state, residual, positions, forward_batch
        )
        if layer.index == self.off:
            q = q.clone()
            q[5, 2] = (q[5, 2] + 1) % PRIME
        return q, blocks, residual, idx_q


def _five(**whole):
    """The four segments' stand-ins and the whole hand-off's."""
    return dict(
        front=_Front(),
        select=_Select(),
        core=_Core(),
        ffn=_Ffn(),
        whole=_Whole(**whole),
    )


@pytest.mark.parametrize("buffered", [False, True], ids=["eager", "graph buffer"])
def test_the_whole_hand_off_is_the_models_step(buffered):
    """The whole-layer launch's hand-off with SGLang's own modules behind it: the
    first layer's front and select and the last layer's core and FFN through their
    own hand-offs, the layers between a hand-off each. The model's step: its
    segments in its order, grouped another way."""
    theirs, _ = _sglang(buffered)
    launches = _five()
    ours, our_calls = _ours(buffered, launches=launches)
    assert _digest(ours) == _digest(theirs)
    last = len(SPARSE) - 1
    assert launches["whole"].ran == list(range(last))
    assert launches["front"].ran == launches["select"].ran == [0]
    assert launches["core"].ran == launches["ffn"].ran == [last]
    labels = [c[0] for c in our_calls]
    for i in range(len(SPARSE)):
        # as with the four hand-offs: SGLang selects once, its attention runs for
        # the selection and for the step, and o_proj is applied once
        assert labels.count(f"layer {i} self_attn select") == 1
        assert labels.count(f"layer {i} self_attn.forward_core") == 2
        assert labels.count(f"layer {i} o_proj") == 1
        assert labels.count(f"layer {i} self_attn: cache write") == 1
        assert labels.count(f"layer {i} mlp") == 1
    # the draft's captures: the residual entering layer 2, and the last layer's
    assert _captures_layer_2(our_calls)
    # the same calls as the four hand-offs make, in the same order
    _, four_calls = _ours(buffered, launches={s: launches[s] for s in F.SEGMENTS})
    assert our_calls == four_calls


def test_the_whole_hand_off_leaves_the_layers_it_does_not_take_to_the_four():
    theirs, _ = _sglang()
    launches = _five(skip=(2,))
    ours, our_calls = _ours(launches=launches)
    assert _digest(ours) == _digest(theirs)
    assert launches["whole"].ran == [0, 1, 3]
    # layer 2's core and FFN and layer 3's front and select: the segments' own
    assert launches["front"].ran == launches["select"].ran == [0, 3]
    assert launches["core"].ran == launches["ffn"].ran == [2, 4]
    assert _captures_layer_2(our_calls)


@pytest.mark.parametrize("missing", F.SEGMENTS)
def test_the_whole_hand_off_is_over_all_four_segments_hand_offs(missing):
    """Where a segment runs SGLang's own modules, the layers run a segment at a
    time: the whole hand-off takes what the four hand-offs take and return."""
    theirs, _ = _sglang()
    launches = _five()
    del launches[missing]
    ours, _ = _ours(launches=launches)
    assert _digest(ours) == _digest(theirs)
    assert launches["whole"].ran == []
    trace = _Trace()
    built = _built(_lm(trace))
    built.launches.update(launches)
    assert "whole: not in use (a segment runs SGLang's own modules in some layer)" in (
        built.summary()
    )
    # an FFN hand-off that leaves the dense layer to SGLang's own modules, likewise
    launches = _five()
    launches["ffn"] = _Ffn(only_moe=True)
    ours, _ = _ours(launches=launches)
    assert _digest(ours) == _digest(theirs) and launches["whole"].ran == []


def test_a_whole_hand_off_that_hands_another_q_is_not_the_models():
    theirs, _ = _sglang()
    ours, _ = _ours(launches=_five(off=1))
    assert _digest(ours) != _digest(theirs)


def test_the_whole_hand_off_takes_no_width_a_smaller_step_pads_into():
    trace = _Trace()
    built = _built(_lm(trace), widths=(8, 24))
    launches = _five()
    built.launches.update(launches)
    assert built.launch_widths == (8,)
    assert built._whole(8) is launches["whole"] and built._whole(24) is None


def test_the_summary_names_the_layers_the_whole_hand_off_takes():
    built = _built(_lm(_Trace()))
    built.launches.update(_five(skip=(2,)))
    hook = "a launch's hand-off around SGLang's own modules (test hook)"
    assert built.summary() == (
        f"front: {hook} in 2 layers; select: {hook} in 2 layers; core: {hook} in 2 "
        f"layers; ffn: {hook} in 2 layers; whole: {hook} in 3 layers, from the "
        "layer's core to the next layer's select; SGLang's own modules for entry, "
        "tail"
    )


class _FfnLaunch(F.StandInFfn):
    is_launch = True


class _KeptWhole(_Whole):
    """A whole launch whose residuals stay through the step, as ``WholeLaunch``'s
    do: it notes the residual it handed on for every next layer."""

    KEEPS = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.handed = {}

    def __call__(
        self, layer, after, q, blocks, state, residual, positions, forward_batch
    ):
        out = super().__call__(
            layer, after, q, blocks, state, residual, positions, forward_batch
        )
        self.handed[after.index] = out[2]
        return out


@pytest.mark.parametrize("kept", [True, False])
def test_a_captured_residual_is_the_whole_launchs_buffer_or_a_copy(kept):
    """The draft reads the residual entering a captured layer. A whole launch keeps
    it in a buffer no other launch of the step writes: the capture is that tensor. A
    hand-off around SGLang's own modules hands SGLang's, which is copied as SGLang
    copies it."""
    built = _built(_lm(_Trace()))
    launches = _five()
    whole = launches["whole"] = _KeptWhole()
    if not kept:
        whole.KEEPS = False
    built.launches.update(launches)
    _, aux = built._backbone(PLAN, INPUT_IDS, POSITIONS, _batch())
    # the layers whose residual is captured as it enters them, then the last
    # layer's updated one (SGLang's final norm captures that)
    assert len(aux) == len(CAPTURED) + 1
    for captured, layer in zip(aux, CAPTURED):
        handed = whole.handed[layer]
        assert torch.equal(captured, handed)
        assert (captured is handed) == kept
        assert (captured.data_ptr() == handed.data_ptr()) == kept


@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "graph capture"])
def test_a_lone_captured_residual_is_a_copy_of_the_whole_launchs_buffer(
    monkeypatch, capturing
):
    """SGLang's logits processor concatenates two or more captured states, which
    copies them, and hands a lone one on as it is. A lone one out of a whole
    launch's buffer is a copy, as SGLang's own capture is: the width's next step
    writes the buffer again."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    built = _built(_lm(_Trace()))
    # the residual entering a layer alone: not the last layer's updated one
    built.model.layers_to_capture = list(CAPTURED)
    launches = _five()
    whole = launches["whole"] = _KeptWhole()
    built.launches.update(launches)
    _, aux = built._backbone(PLAN, INPUT_IDS, POSITIONS, _batch())
    (captured,) = aux
    handed = whole.handed[CAPTURED[0]]
    assert torch.equal(captured, handed)
    assert captured is not handed
    assert captured.data_ptr() != handed.data_ptr()


def test_a_step_that_captures_nothing_hands_the_logits_processor_none():
    built = _built(_lm(_Trace()))
    built.model.layers_to_capture = []
    for layer in built.model.layers:
        layer._is_layer_to_capture = False
    launches = _five()
    launches["whole"] = _KeptWhole()
    built.launches.update(launches)
    _, aux = built._backbone(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert aux is None


def _five_launches(**whole):
    """The four segments and the whole hand-off as launches for the check: SGLang's
    own modules, held as launches are."""
    return dict(
        front=_FrontLaunch(),
        select=_Select(launch=True),
        core=_Core(launch=True),
        ffn=_FfnLaunch(),
        whole=_Whole(launch=True, **whole),
    )


WHOLE_BITWISE = (
    "residual bitwise; q bitwise; blocks bitwise; K bitwise; V bitwise; index K "
    "bitwise (against the four launches' of their own)"
)


def test_check_mode_holds_a_whole_launch_to_the_four_launches_of_their_own(caplog):
    built = _built(_lm(_Trace()))
    built.check = True
    launches = _five_launches()
    built.launches.update(launches)
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    messages = [r.getMessage() for r in _checks(caplog)]
    assert all(r.levelno == logging.INFO for r in _checks(caplog))
    last = len(SPARSE) - 1
    whole = [m for m in messages if " whole, 8 rows: " in m]
    assert whole == [
        f"monokernel check: rank 0, layer {i} whole, 8 rows: {WHOLE_BITWISE}"
        for i in range(last)
    ]
    # the four launches run for the reference too, each held to SGLang's own on the
    # same input: a line a layer for each, as in a step of four launches a layer
    for segment in F.SEGMENTS:
        lines = [m for m in messages if f" {segment}, 8 rows: " in m]
        assert [m.split(",")[1] for m in lines] == [
            f" layer {i} {segment}" for i in range(len(SPARSE))
        ]
    assert launches["whole"].ran == list(range(last))
    # the step went on with the launch's outputs, and is the model's
    assert messages[-1] == IS_THE_MODELS
    # a launch's layer line comes after its reference's four
    at = messages.index(whole[1])
    assert [m.split(",")[1] for m in messages[at - 4 : at]] == [
        " layer 1 core",
        " layer 1 ffn",
        " layer 2 front",
        " layer 2 select",
    ]


def test_check_mode_names_what_a_whole_launch_gets_wrong(caplog):
    built = _built(_lm(_Trace()))
    built.check = True
    built.launches.update(_five_launches(off=1))
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    records = [r for r in _checks(caplog) if " whole, 8 rows: " in r.getMessage()]
    assert [r.levelno for r in records] == [
        logging.WARNING if i == 1 else logging.INFO for i in range(len(SPARSE) - 1)
    ]
    message = records[1].getMessage()
    assert message.startswith(
        "monokernel check: rank 0, layer 1 whole, 8 rows: residual bitwise; q 1 of "
        "128 values differ, max |diff| "
    )
    assert message.endswith(
        "; blocks bitwise; K bitwise; V bitwise; index K bitwise (against the four "
        "launches' of their own)"
    )
    # the layers after it start from the launch's output and are held on that
    assert records[2].getMessage().endswith(WHOLE_BITWISE)
    # the four launches are SGLang's own on what the launch handed on: no warning of
    # theirs, and the step that is not the model's is one
    others = [r for r in _checks(caplog) if r not in records]
    assert [r.levelno for r in others[:-1]] == [logging.INFO] * (len(others) - 1)
    assert others[-1].levelno == logging.WARNING
    assert "step 1 of 8 rows: hidden" in others[-1].getMessage()


def test_check_mode_does_not_hold_a_whole_stand_in(caplog):
    built = _built(_lm(_Trace()))
    built.check = True
    built.launches.update(_five())
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built.forward(PLAN, INPUT_IDS, POSITIONS, _batch())
    # stand-ins are not launches: no line a layer, and no hand-off left to run
    assert [r.getMessage() for r in _checks(caplog)] == [IS_THE_MODELS]


# ------------------------------------------------------------ the whole-layer launch
WHOLE_TABLE = (
    *FFN_WEIGHTS,
    *FFN_SHARED_WEIGHTS,
    # the next layer's front
    "norm2_w",
    "w_qkv",
    "s_qkv",
    "q_w",
    "k_w",
    "iq_w",
    "ik_w",
    # the buffers a launch hands the next
    "q",
    "topk",
    "res_in",
    "res_new",
    "q_out",
    "topk_out",
)
WHOLE_STEP = (
    "seq_lens",
    "req_pool_indices",
    "locs",
    "positions",
    "r2t",
    "k_cache",
    "v_cache",
    "k_pool",
    "v_pool",
    "ik_pool",
    "rope",
)


class _WholeRunner:
    """``whole_runner.WholeRunner`` as the forward uses it, recording what it is
    given; ``short``: a tensor it finds smaller than its launches read."""

    def __init__(self, build, widths, deadline_s, device):
        self.build, self.widths, self.deadline_s = build, widths, deadline_s
        self.tabled, self.calls, self.short = [], [], None
        # what a launch leaves on its scratch, by (rows, region); ``left(rows, table,
        # step)``: called at a launch (it may fill the regions)
        self.regions, self.left = {}, None
        self.budget = {
            w: {"lds_bytes": 56000 + w, "registers": 217, "accum_offset": 0, "stack": 0}
            for w in widths
        }

    def table(self, rows, named):
        self.tabled.append((rows, named))
        if self.short is not None:
            raise ValueError(f"reads 16 bytes of {self.short}, which holds 8")
        return SimpleNamespace(tensors=dict(named), addresses=None, nbytes={})

    def __call__(self, rows, table, **step):
        if self.short is not None:
            raise ValueError(f"reads 16 bytes of {self.short}, which holds 8")
        self.calls.append((rows, table, step))
        if self.left is not None:
            self.left(rows, table, step)

    def errors(self):
        return {"deadline": 0, "peer": 0, "fault": 0}

    def region(self, rows, name):
        return self.regions.get((rows, name), (self, rows, name))


def _whole_launch(monkeypatch, widths=(8, 16), ends=None, over=True, **env):
    """``WholeLaunch`` over a view of a dense layer and two MoE layers and the front
    and select launches of ``_front_launch``'s caches: (the launch, the view, the
    front, the select, the runners made, the caches a layer). ``ends``: the rank's
    shard of the vocabulary, for the step's two ends as launches. Not ``over``: the
    launch is built alone, without the front, select and FFN launches; the copies
    it then logs are its ``copies``."""
    from sgl_amd_mono.minimax_m31.gfx942.stages import mlp

    # the shared expert's gate factor table is SGLang's compiled function's
    monkeypatch.setattr(mlp, "swiglu_table", lambda device: torch.arange(8.0))
    front, small_view, pools, _, _ = _front_launch(monkeypatch, widths, **env)
    budget = {"lds_bytes": 34816, "registers": 184, "accum_offset": 0, "stack": 0}
    select = F.SelectLaunch(
        small_view, widths, 60.0, {}, compile=lambda *_: (None, budget)
    )
    tiny = lambda: torch.empty(16, dtype=torch.bfloat16)  # noqa: E731
    fp8 = lambda: W.Fp8Linear(weight=torch.empty(16), scale=torch.empty(16))  # noqa: E731
    # the routed experts as SGLang holds them: transposed views of row-major bytes
    view_of = lambda: torch.empty(2, 4, 6, dtype=torch.uint8).transpose(1, 2)  # noqa: E731

    def ffn(i):
        if i == 0:
            return W.Dense(norm=tiny(), gate_up=fp8(), down=fp8())
        return W.Moe(
            norm=tiny(),
            router=tiny(),
            router_bias=torch.empty(16),
            shared_gate_up=fp8(),
            shared_down=fp8(),
            experts=W.RoutedExperts(
                w13=view_of(), s13=view_of(), w2=view_of(), s2=view_of()
            ),
        )

    layers = tuple(
        W.Layer(index=i, module=x.module, attention=x.attention, ffn=ffn(i))
        for i, x in enumerate(small_view.layers)
    )
    view = W.Model(
        layers=layers,
        embedding=small_view.embedding,
        final_norm=torch.empty(W.HIDDEN, dtype=torch.bfloat16),
        lm_head=None,
    )
    tables = SimpleNamespace(sigmoid=torch.arange(4.0), swiglu=torch.arange(8.0))
    made = []

    def make(build, widths, deadline_s, device):
        made.append(_WholeRunner(build, widths, deadline_s, device))
        return made[-1], f"peer buffer {len(made)}"

    copies = {}
    over = (front, select, tables) if over else ()
    launch = F.WholeLaunch(view, widths, 60.0, copies, *over, make=make, ends=ends)
    launch.copies = copies
    return launch, view, front, select, made, pools


def _whole_step(launch, layer, rows=8):
    """A step's tensors of a launch of ``layer``: what its table names, and the
    batch."""
    held = launch._tables[layer.index, rows].tensors
    batch = SimpleNamespace(
        seq_lens=torch.arange(rows // 8) + 30,
        req_pool_indices=torch.arange(rows // 8) + 1,
        out_cache_loc=torch.arange(rows) * 3 + 1,
    )
    return held["q"], held["topk"], held["res_in"], torch.arange(rows) + 100, batch


def test_the_whole_launch_tables_every_layer_but_the_last_at_every_width(monkeypatch):
    launch, view, front, select, made, _ = _whole_launch(monkeypatch)
    moe, dense = made
    # a MoE layer's launches and a dense layer's, each on a peer buffer of its own
    assert (moe.build, dense.build) == ({}, {"dense": True})
    assert moe.widths == dense.widths == (8, 16) and moe.deadline_s == 60.0
    assert launch.runner is moe and launch.dense is dense
    assert (launch.peer, launch.dense_peer) == ("peer buffer 1", "peer buffer 2")
    # layer 0 (dense) and layer 1 (MoE) have a launch; the last layer has none
    assert [rows for rows, _ in dense.tabled] == [rows for rows, _ in moe.tabled]
    assert [rows for rows, _ in moe.tabled] == [8, 16]
    assert sorted(launch._tables) == [(0, 8), (0, 16), (1, 8), (1, 16)]
    assert launch.covers(view.layers[0], 8) and launch.covers(view.layers[1], 16)
    assert not launch.covers(view.layers[2], 8)
    assert not launch.covers(view.layers[0], 24)
    for rows in (8, 16):
        first = launch._tables[0, rows].tensors
        second = launch._tables[1, rows].tensors
        assert tuple(first) == tuple(second) == WHOLE_TABLE
        # the layer's own weights, as the FFN launch names them
        f0, f1 = view.layers[0].ffn, view.layers[1].ffn
        assert first["norm_w"] is f0.norm and first["wsu"] is f0.gate_up.weight
        assert first["wo"] is view.layers[0].attention.o.weight
        assert (
            second["router_w"] is f1.router and second["wsd"] is f1.shared_down.weight
        )
        # a routed-expert tensor is a transposed view of row-major bytes, which the
        # launch reads from their first byte on: the table holds the row-major one
        for name in ("w13", "s13", "w2", "s2"):
            sglangs, under = getattr(f1.experts, name), second[name]
            assert not sglangs.is_contiguous() and under.is_contiguous()
            assert under.data_ptr() == sglangs.data_ptr()
            assert tuple(under.shape) == (2, 4, 6) and under.numel() == sglangs.numel()
        assert second["sig"].tolist() == [0.0, 1.0, 2.0, 3.0]
        assert first["swt"] is second["swt"] and len(first["swt"]) == 8
        # the next layer's front
        for held, after in ((first, view.layers[1]), (second, view.layers[2])):
            a = after.attention
            assert held["norm2_w"] is a.norm
            assert held["w_qkv"] is a.qkv.weight and held["s_qkv"] is a.qkv.scale
            assert held["q_w"] is a.q_norm and held["k_w"] is a.k_norm
            assert held["iq_w"] is a.index_q_norm and held["ik_w"] is a.index_k_norm
        # the first launch reads the first front's q, the first select's blocks and
        # the launch's copy of the embeddings
        b = launch._buffers[rows]
        assert first["q"] is front._buffers[rows].q
        assert first["topk"] is select._buffers[rows].blocks
        assert first["res_in"] is b.entry
        # a launch reads what the launch before it wrote, and writes other buffers
        assert second["q"] is first["q_out"] and second["topk"] is first["topk_out"]
        assert second["res_in"] is first["res_new"]
        # the residual a launch hands on is in a buffer of the next layer's own: no
        # other launch writes it, so what captures it after the step need not copy
        assert launch.KEEPS and sorted(b.residual) == [1, 2]
        assert first["res_new"] is b.residual[1] and second["res_new"] is b.residual[2]
        assert first["res_new"].data_ptr() != second["res_new"].data_ptr()
        assert b.entry.data_ptr() not in {t.data_ptr() for t in b.residual.values()}
        for held in (first, second):
            taken = {held[n].data_ptr() for n in ("q", "topk", "res_in")}
            given = {held[n].data_ptr() for n in ("q_out", "topk_out", "res_new")}
            assert len(given) == 3 and not taken & given
            assert tuple(held["q_out"].shape) == (rows, W.Q_ROWS)
            assert tuple(held["res_new"].shape) == (rows, W.HIDDEN)
            assert tuple(held["topk_out"].shape) == (rows, 16)
            assert held["topk_out"].dtype == torch.int32
            assert held["q_out"].dtype == held["res_new"].dtype == torch.bfloat16
    assert launch.describe() == (
        "2 kernels (widths [8, 16]) for 1 MoE layers and 2 for 1 dense layers, at "
        "most 56016 B of LDS and 217 registers; 4 tables of a launch's addresses"
    )
    assert launch.is_launch and launch.EPOCH == F.FfnLaunch.EPOCH
    assert launch.errors() == {"deadline": 0, "peer": 0, "fault": 0}


def test_the_whole_launch_hands_the_runner_the_steps_tensors_by_name(monkeypatch):
    launch, view, front, _, (moe, dense), pools = _whole_launch(monkeypatch)
    layer, after = view.layers[1], view.layers[2]
    q, blocks, residual, positions, batch = _whole_step(launch, layer)
    got = launch(layer, after, q, blocks, None, residual, positions, batch)
    ((rows, table, step),) = moe.calls
    assert rows == 8 and table is launch._tables[1, 8] and not dense.calls
    assert tuple(step) == WHOLE_STEP
    named = dict(
        seq_lens=batch.seq_lens,
        req_pool_indices=batch.req_pool_indices,
        locs=batch.out_cache_loc,
        positions=positions,
        r2t=_backend().req_to_token,
        # the layer's caches, read; the next layer's, the step's rows written
        k_cache=pools[1][0],
        v_cache=pools[1][1],
        k_pool=pools[2][0],
        v_pool=pools[2][1],
        ik_pool=pools[2][2],
        rope=front.rope,
    )
    assert all(step[name] is named[name] for name in WHOLE_STEP)
    # the next layer's q, its blocks and the residual before its attention, where
    # the table says; a launch hands on no index q
    held = table.tensors
    assert got[0] is held["q_out"] and got[1] is held["topk_out"]
    assert got[2] is held["res_new"] and got[3] is None
    # the scratch of the latest launch, for the kernel tests
    assert launch.region(8, "core") == (moe, 8, "core")
    # a dense layer's launch is the dense runner's
    q, blocks, residual, positions, batch = _whole_step(launch, view.layers[0], 16)
    launch(view.layers[0], layer, q, blocks, None, residual, positions, batch)
    assert len(moe.calls) == 1 and [c[0] for c in dense.calls] == [16]
    assert dense.calls[0][1] is launch._tables[0, 16]
    assert dense.calls[0][2]["k_pool"] is pools[1][0]
    assert launch.region(16, "resm") == (dense, 16, "resm")


def test_the_whole_launch_reads_only_the_buffers_its_table_names(monkeypatch):
    """The launch's table holds the addresses of what it reads of the launch before
    it: a step that hands it another tensor is refused, and nothing goes out."""
    launch, view, _, _, (moe, _), _ = _whole_launch(monkeypatch)
    layer, after = view.layers[1], view.layers[2]
    q, blocks, residual, positions, batch = _whole_step(launch, layer)
    for name, other in (
        ("q", (q.clone(), blocks, residual)),
        ("topk", (q, blocks.clone(), residual)),
        ("res_in", (q, blocks, residual.clone())),
        ("res_in", (q, blocks, None)),
    ):
        with pytest.raises(RuntimeError) as refused:
            launch(layer, after, other[0], other[1], None, other[2], positions, batch)
        assert str(refused.value).startswith(
            f"{F.NAME}: the whole launch of layer 1 reads {name} where the launch "
            "before it wrote it; it was handed another tensor ("
        )
    # the launch of another layer's buffers
    other = _whole_step(launch, view.layers[0])
    with pytest.raises(RuntimeError, match="the whole launch of layer 1 reads q where"):
        launch(layer, after, other[0], blocks, None, residual, positions, batch)
    assert not moe.calls


def test_the_whole_launch_refuses_a_step_it_cannot_read(monkeypatch):
    launch, view, _, _, (moe, _), _ = _whole_launch(monkeypatch)
    layer, after = view.layers[1], view.layers[2]
    q, blocks, residual, positions, batch = _whole_step(launch, layer)
    with pytest.raises(RuntimeError, match="the whole launch of 8 rows takes contig"):
        launch(layer, after, q, blocks, None, residual, positions.int(), batch)
    batch.seq_lens = batch.seq_lens.int()
    with pytest.raises(RuntimeError, match="the whole launch of 8 rows takes contig"):
        launch(layer, after, q, blocks, None, residual, positions, batch)
    assert not moe.calls
    # what the runner refuses (a buffer smaller than the launch reads) is the step's
    q, blocks, residual, positions, batch = _whole_step(launch, layer)
    moe.short = "k_pool"
    with pytest.raises(RuntimeError) as refused:
        launch(layer, after, q, blocks, None, residual, positions, batch)
    assert str(refused.value) == (
        f"{F.NAME}: layer 1: reads 16 bytes of k_pool, which holds 8"
    )
    # caches in another layout
    launch, view, _, _, (moe, _), _ = _whole_launch(monkeypatch, layout="hnd")
    q, blocks, residual, positions, batch = _whole_step(launch, view.layers[1])
    with pytest.raises(RuntimeError, match="layer 1's are 'hnd' and 'hnd' torch.bfl"):
        launch(
            view.layers[1], view.layers[2], q, blocks, None, residual, positions, batch
        )
    assert not moe.calls


def test_a_weight_the_whole_launch_would_read_past_is_refused_at_load(monkeypatch):
    made = []

    def make(build, widths, deadline_s, device):
        made.append(_WholeRunner(build, widths, deadline_s, device))
        made[-1].short = "w_qkv"
        return made[-1], None

    _, view, front, select, _, _ = _whole_launch(monkeypatch)
    tables = SimpleNamespace(sigmoid=torch.arange(4.0), swiglu=torch.arange(8.0))
    with pytest.raises(ValueError, match="reads 16 bytes of w_qkv, which holds 8"):
        F.WholeLaunch(view, (8,), 60.0, {}, front, select, tables, make=make)


def test_a_weight_that_is_not_row_major_bytes_is_refused():
    whole = torch.empty(2, 4, 6, dtype=torch.uint8)
    assert F._row_major("w13", whole) is whole
    assert F._row_major("w13", whole.transpose(1, 2)).data_ptr() == whole.data_ptr()
    for other in (whole[:, ::2], whole.transpose(0, 2), whole.transpose(1, 2)[:, 1:]):
        with pytest.raises(ValueError, match="w13 is neither contiguous nor a transp"):
            F._row_major("w13", other)


def test_the_whole_launch_holds_sglangs_rope_table_to_its_copy(monkeypatch):
    """The whole launch of a layer runs the next layer's front, and the entry launch
    the first layer's: each holds SGLang's RoPE table of that layer to the launches'
    copy where it binds the layer, at its first step."""
    rotary = _Rotary(ROPE_LOADED)
    W.settle_rope(_rotary_model(rotary))
    copied = rotary.cos_sin_cache.shape[0]
    launch, view, _, _, (moe, dense, first, _), _ = _whole_launch(
        monkeypatch, ends=SHARD, rotary=rotary
    )
    assert launch.rope.shape[0] == copied
    # SGLang's table as the build left it: a layer's launch goes out
    q, blocks, residual, positions, batch = _whole_step(launch, view.layers[0])
    launch(view.layers[0], view.layers[1], q, blocks, None, residual, positions, batch)
    assert len(dense.calls) == 1
    # SGLang lengthens the table past the copy: the entry launch and the launch of a
    # layer not bound yet stop at their first steps, and nothing is launched
    rotary._ensure_cos_sin_cache_length(copied)
    longer = rotary.cos_sin_cache.shape[0]
    assert longer > copied
    said = f"SGLang's RoPE table holds {longer} positions and the launches' copy of it"
    ids = torch.arange(8) + 9
    with pytest.raises(RuntimeError, match=f"layer 0: {said} {copied}: "):
        launch.first(view.layers[0], ids, positions, batch)
    q, blocks, residual, positions, batch = _whole_step(launch, view.layers[1])
    with pytest.raises(RuntimeError, match=f"layer 2: {said} {copied}: "):
        launch(
            view.layers[1], view.layers[2], q, blocks, None, residual, positions, batch
        )
    assert not first.calls and not moe.calls and len(dense.calls) == 1


def test_the_whole_launch_copies_the_embeddings_to_a_buffer_of_its_own(monkeypatch):
    launch, _, _, _, _, _ = _whole_launch(monkeypatch)
    embeddings = (torch.arange(8 * W.HIDDEN) % PRIME).reshape(8, W.HIDDEN)
    embeddings = embeddings.to(torch.bfloat16)
    mine = launch.entry(8, embeddings)
    assert (
        mine is launch._buffers[8].entry
        and mine is launch._tables[0, 8].tensors["res_in"]
    )
    assert torch.equal(mine, embeddings) and mine.data_ptr() != embeddings.data_ptr()


def test_the_forward_hands_the_first_front_the_whole_launchs_embeddings():
    """A whole-layer launch reads the residual before the first layer's attention,
    which is the embeddings, in a buffer it was built on: the forward has the launch
    copy them before the first layer's front hands them on."""

    class Entered(_Whole):
        def entry(self, rows, embeddings):
            self.entered = (rows, embeddings.clone())
            return self.entered[1]

    theirs, _ = _sglang()
    launches = _five()
    launches["whole"] = whole = Entered()
    seen = []

    class First(_Front):
        def __call__(self, layer, value, residual, positions, forward_batch):
            seen.append((layer.index, value))
            return super().__call__(layer, value, residual, positions, forward_batch)

    launches["front"] = First()
    ours, _ = _ours(launches=launches)
    assert _digest(ours) == _digest(theirs)
    assert whole.entered[0] == ROWS and seen[0][0] == 0
    assert seen[0][1] is whole.entered[1]


def test_the_development_switch_builds_the_whole_launch_over_the_four(
    monkeypatch, caplog
):
    made = []

    def tried(name):
        def make(built, ctx):
            made.append((name, sorted(built.launches)))
            return _Tried()

        return F.Launchable(make, {})

    monkeypatch.setattr(F, "CANDIDATES", {s: tried(s) for s in F.SEGMENTS})
    monkeypatch.setattr(F, "OPTIONS", {"dense": ("ffn", tried("ffn with dense"))})
    monkeypatch.setattr(F, "WHOLE_LAUNCH", tried("whole"))
    monkeypatch.delenv("SGLANG_AMD_MONO_CHECK", raising=False)
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built = _build(monkeypatch, launch="whole")
    # the four in the layer's order, the FFN's over the dense layers too, then the
    # whole-layer launch, which finds them built
    assert made == [
        ("front", []),
        ("select", ["front"]),
        ("core", ["front", "select"]),
        ("ffn with dense", ["core", "front", "select"]),
        ("whole", ["core", "ffn", "front", "select"]),
    ]
    assert list(built.launches) == ["front", "select", "core", "ffn", "whole"]
    assert built._whole(8) is built.launches["whole"]
    assert caplog.records[-1].getMessage() == (
        "monokernel minimax_m31 on gfx942: rank 0 built widths [8, 16]: front: a "
        "launch in 1 layers; select: a launch in 1 layers; core: a launch in 1 "
        "layers; ffn: a launch in 1 layers; whole: a launch in 4 layers, from the "
        "layer's core to the next layer's select; SGLang's own modules for entry, "
        "tail"
    )
    # it is named alone
    with pytest.raises(ValueError, match="whole runs with the four segments' launch"):
        _build(monkeypatch, launch="whole,front")
    with pytest.raises(
        ValueError, match="built here are front, select, core, ffn, dense, whole"
    ):
        _build(monkeypatch, launch="whole,tail")


class _TriedEnds(_Tried):
    """A whole-layer launch with the step's two ends, as a build reads one."""

    ends = True
    widths = (8, 16)


def _tried_ends(monkeypatch, cls=_TriedEnds):
    """The launches a build may make, each noting what was built before it: the
    four segments' and the whole-layer launch with the step's two ends."""
    made = []

    def tried(name, cls=_Tried):
        def make(built, ctx):
            made.append((name, sorted(built.launches)))
            return cls()

        return F.Launchable(make, {})

    monkeypatch.setattr(F, "CANDIDATES", {s: tried(s) for s in F.SEGMENTS})
    monkeypatch.setattr(F, "OPTIONS", {"dense": ("ffn", tried("ffn with dense"))})
    monkeypatch.setattr(F, "WHOLE_ENDS_LAUNCH", tried("whole", cls))
    return made


def test_a_serving_build_makes_the_whole_launch_with_the_ends_alone(
    monkeypatch, caplog
):
    """With the step's two ends as launches the whole-layer launch runs every segment
    of every layer: a serving process builds no launch of a segment's own, and the
    four segments' places say that the whole-layer launch runs them."""
    made = _tried_ends(monkeypatch)
    monkeypatch.delenv("SGLANG_AMD_MONO_CHECK", raising=False)
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        built = _build(monkeypatch, launch="whole,ends")
    assert made == [("whole", [])]
    whole = built.launches["whole"]
    assert list(built.launches) == ["whole", "front", "select", "core", "ffn"]
    for segment in F.SEGMENTS:
        place = built.launches[segment]
        assert isinstance(place, F.InWhole) and not place.is_launch
        assert place.covers(built.view.layers[0], 8) and place.covers(None, 16)
        assert not place.covers(built.view.layers[0], 24)
    # the step is the whole-layer launch's at its widths, and SGLang's own modules'
    # at a width a smaller step pads into
    assert built._whole(8) is whole and built._whole(16) is whole
    assert built._whole(24) is None
    assert built.forward == F.Built.forward.__get__(built)
    assert caplog.records[-1].getMessage() == (
        "monokernel minimax_m31 on gfx942: rank 0 built widths [8, 16]: whole: a "
        "launch in 4 layers, from the layer's core to the next layer's select, and "
        "the step's two ends (the embeddings with the first layer's front and "
        "select; the last layer's core and ffn with the final norm); SGLang's own "
        "modules for the logits"
    )


def test_check_mode_builds_the_four_before_the_whole_launch_with_the_ends(
    monkeypatch,
):
    made = _tried_ends(monkeypatch)
    monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", "1")
    built = _build(monkeypatch, launch="whole,ends")
    assert made == [
        ("front", []),
        ("select", ["front"]),
        ("core", ["front", "select"]),
        ("ffn with dense", ["core", "front", "select"]),
        ("whole", ["core", "ffn", "front", "select"]),
    ]
    assert list(built.launches) == ["front", "select", "core", "ffn", "whole"]
    assert not any(isinstance(op, F.InWhole) for op in built.launches.values())
    assert built._whole(8) is built.launches["whole"]


def test_a_ranks_reason_against_the_whole_launch_hands_every_step_back(
    monkeypatch, caplog
):
    """The whole-layer launch checks itself at load. One rank's reason against it is
    every rank's: no launch serves, and every routed step is the model's own
    forward. The ranks say whose reason it is and what runs."""

    class Checked(_TriedEnds, _Checked):
        pass

    made = _tried_ends(monkeypatch, Checked)
    monkeypatch.setattr(F, "_every_rank", lambda mine: [mine, [], ["3 values differ"]])
    for check in ("0", "1"):
        made.clear()
        caplog.clear()
        monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", check)
        with caplog.at_level(logging.INFO, logger=F.logger.name):
            built = _build(monkeypatch, launch="whole,ends")
        assert made[-1][0] == "whole" and len(made) == (5 if check == "1" else 1)
        assert built.launches == {} and built.bounds == {}
        assert built._whole(8) is None and built.forward == built.stock
        said = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert said == [
            "monokernel minimax_m31 on gfx942: rank 0 does not run the whole launch: "
            "rank 2: 3 values differ",
            "monokernel minimax_m31 on gfx942: rank 0 runs no launch: SGLang's own "
            "forward runs every routed step",
        ]
        # (check mode has nothing to hold then, and does not say that it does)
        assert (
            caplog.records[-1]
            .getMessage()
            .endswith(
                "no launch: SGLang's own forward runs every routed step (a rank's reason "
                "against the whole launch at load)"
            )
        )


def test_what_the_whole_launch_is_handed_holds_the_bytes_a_launch_reads():
    """A launch addresses its buffers by its key's shapes and the sizes it is told.
    At every width, for a MoE layer and a dense one at the served TP size, what the
    adapter hands a launch (its six buffers, the step's tensors as SGLang hands
    them, the layer's weights and the next layer's front's by the view's shapes,
    the peer buffer) holds exactly the bytes the launch reads or writes of it."""
    wl = pytest.importorskip("sgl_amd_mono.minimax_m31.gfx942.whole_layer")
    from sgl_amd_mono.minimax_m31.gfx942 import layout, runner

    # (the table's last name is the last layer's launch's: the normed hidden states)
    assert wl.TABLE == (*WHOLE_TABLE, "hidden") and wl.STEP_ARGS == WHOLE_STEP
    slots, positions, table = 4096, 400000, (5, 1048592)
    for dense in (False, True):
        build = F.WholeLaunch.DENSE_BUILD if dense else F.WholeLaunch.BUILD
        ffn = F.FfnLaunch.DENSE_BUILD if dense else F.FfnLaunch.BUILD
        for rows in (8, 16, 24, 32):
            key = wl.WholeBuild(rows=rows, tp=F.TP, **build)
            need = wl.launch_bytes(key, *table, slots, positions)
            # the buffers a launch hands the next (``WholeLaunch._buffers``)
            mine = dict(
                q=rows * W.Q_ROWS * 2,
                topk=rows * 16 * 4,
                res_in=rows * W.HIDDEN * 2,
                res_new=rows * W.HIDDEN * 2,
                q_out=rows * W.Q_ROWS * 2,
                topk_out=rows * 16 * 4,
            )
            # the step's tensors: int64 a request or a row, SGLang's int32 table,
            # bf16 caches of 128 a slot, the front's bf16 RoPE table of 64 a position
            cache = slots * W.KV_ROWS * 2
            step = dict(
                seq_lens=rows // 8 * 8,
                req_pool_indices=rows // 8 * 8,
                locs=rows * 8,
                positions=rows * 8,
                r2t=table[0] * table[1] * 4,
                k_cache=cache,
                v_cache=cache,
                k_pool=cache,
                v_pool=cache,
                ik_pool=cache,
                rope=positions * 64 * 2,
            )
            # the layer's weights: the layer launch's of the same build, which the
            # view's shapes hold (the test of the FFN launch's above)
            own = runner.weight_bytes(layout.LayerBuild(rows=rows, tp=F.TP, **ffn))
            # the next layer's front: its norm, the fused projection of 20 heads and
            # its scale a 128 x 128 block, the four head norms
            ahead = dict(
                norm2_w=2 * W.HIDDEN,
                w_qkv=20 * W.KV_ROWS * W.HIDDEN,
                s_qkv=20 * (W.HIDDEN // 128) * 4,
                q_w=2 * W.KV_ROWS,
                k_w=2 * W.KV_ROWS,
                iq_w=2 * W.KV_ROWS,
                ik_w=2 * W.KV_ROWS,
            )
            for part in (mine, step, own, ahead):
                assert {name: need[name] for name in part} == part
            # the rest is the launch's own: its table, its scratch, the peer buffer
            # ``_whole_runner`` makes, the ranks' addresses and the epoch block
            rest = set(need) - set(mine) - set(step) - set(own) - set(ahead)
            assert rest == {"wtab", "scratch", "sym", "peers", "epoch"}
            assert need["wtab"] == len(wl.TABLE) * 8
            assert need["sym"] == layout.peer_bytes(F.TP) and need["peers"] == F.TP * 8
            assert need["scratch"] == wl.scratch_bytes(key)
    # the step's two ends, at every width
    row = lambda rows: rows * W.HIDDEN * 2  # noqa: E731
    front = dict(
        norm2_w=2 * W.HIDDEN,
        w_qkv=20 * W.KV_ROWS * W.HIDDEN,
        s_qkv=20 * (W.HIDDEN // 128) * 4,
        q_w=2 * W.KV_ROWS,
        k_w=2 * W.KV_ROWS,
        iq_w=2 * W.KV_ROWS,
        ik_w=2 * W.KV_ROWS,
    )
    cache = slots * W.KV_ROWS * 2
    own = {"wtab", "scratch", "sym", "peers", "epoch"}
    for rows in (8, 16, 24, 32):
        requests = dict(seq_lens=rows // 8 * 8, req_pool_indices=rows // 8 * 8)
        # the last layer's launch: the model's norm weight where the next layer's
        # is, the layer's own caches, no front
        key = wl.WholeBuild(rows=rows, tp=F.TP, **F.WholeLaunch.FINAL_BUILD)
        need = wl.launch_bytes(key, *table, slots, positions)
        layer = runner.weight_bytes(
            layout.LayerBuild(rows=rows, tp=F.TP, **F.FfnLaunch.BUILD)
        )
        handed = dict(
            layer,
            **requests,
            norm2_w=2 * W.HIDDEN,
            q=rows * W.Q_ROWS * 2,
            topk=rows * 16 * 4,
            res_in=row(rows),
            res_new=row(rows),
            hidden=row(rows),
            locs=rows * 8,
            r2t=table[0] * table[1] * 4,
            k_cache=cache,
            v_cache=cache,
        )
        assert {name: n for name, n in need.items() if name not in own} == handed
        assert set(wl.step_args(key)) == {
            "seq_lens",
            "req_pool_indices",
            "locs",
            "r2t",
            "k_cache",
            "v_cache",
        }
        # the entry launch of a rank's shard: its rows of the embedding
        key = wl.EntryBuild(
            rows=rows, tp=F.TP, vocab=50016, org_start=100032, org_end=150048
        )
        need = wl.launch_bytes(key, *table, slots, positions)
        handed = dict(
            front,
            **requests,
            input_ids=rows * 8,
            embed_w=50016 * W.HIDDEN * 2,
            res_new=row(rows),
            q_out=rows * W.Q_ROWS * 2,
            topk_out=rows * 16 * 4,
            locs=rows * 8,
            positions=rows * 8,
            r2t=table[0] * table[1] * 4,
            k_pool=cache,
            v_pool=cache,
            ik_pool=cache,
            rope=positions * 64 * 2,
        )
        assert {name: n for name, n in need.items() if name not in own} == handed
        assert wl.table_names(key) == WHOLE_ENTRY_TABLE


# ------------------------------------------------------------ the step's two ends
class _Ends(F.StandInEnds):
    """The whole-layer stand-in with the step's two ends, over stand-ins of its own,
    counting what it ran; ``off``: "first" or "last": one value of the q (of the
    hidden states) that end returns is another."""

    def __init__(self, model, off=None, launch=False):
        own = dict(
            front=F.StandInFront(),
            select=F.StandInSelect(),
            core=F.StandInCore(),
            ffn=F.StandInFfn(),
        )
        super().__init__(own, model)
        self.ran, self.firsts, self.lasts = [], 0, 0
        self.off, self.is_launch = off, launch

    def __call__(
        self, layer, after, q, blocks, state, residual, positions, forward_batch
    ):
        self.ran.append(layer.index)
        return super().__call__(
            layer, after, q, blocks, state, residual, positions, forward_batch
        )

    def first(self, layer, input_ids, positions, forward_batch):
        assert layer.index == 0 and tuple(input_ids.shape) == (ROWS,)
        self.firsts += 1
        q, blocks, residual, idx_q = super().first(
            layer, input_ids, positions, forward_batch
        )
        if self.off == "first":
            q = q.clone()
            q[5, 2] = (q[5, 2] + 1) % PRIME
        return q, blocks, residual, idx_q

    def last(self, layer, q, blocks, state, residual, forward_batch):
        assert layer.index == len(SPARSE) - 1
        self.lasts += 1
        hidden, residual = super().last(
            layer, q, blocks, state, residual, forward_batch
        )
        if self.off == "last":
            hidden = hidden.clone()
            hidden[5, 2] = (hidden[5, 2] + 1) % PRIME
        return hidden, residual


def _with_ends(buffered=False, launch=False, check=False, **ends):
    """A step with the whole hand-off over the step's ends too: (the output, the
    calls, the built forward, the four segments' hand-offs and the whole one)."""
    trace = _Trace()
    built = _built(_lm(trace))
    built.check = check
    if launch:
        launches = dict(
            front=_FrontLaunch(),
            select=_Select(launch=True),
            core=_Core(launch=True),
            ffn=_FfnLaunch(),
        )
    else:
        launches = dict(front=_Front(), select=_Select(), core=_Core(), ffn=_Ffn())
    launches["whole"] = _Ends(built.model, launch=launch, **ends)
    built.launches.update(launches)
    batch = _batch(buffered)
    out = built.forward(PLAN, INPUT_IDS, POSITIONS, batch)
    return out, trace.calls, built, launches, batch


class _KeptEnds(_Ends):
    """Ends whose residuals stay through the step, as ``WholeLaunch``'s do: it notes
    the residual a layer's hand-off handed on and the last one's updated residual."""

    KEEPS = True

    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self.handed, self.hidden, self.updated = {}, None, None

    def __call__(
        self, layer, after, q, blocks, state, residual, positions, forward_batch
    ):
        out = super().__call__(
            layer, after, q, blocks, state, residual, positions, forward_batch
        )
        self.handed[after.index] = out[2]
        return out

    def last(self, layer, q, blocks, state, residual, forward_batch):
        self.hidden, self.updated = super().last(
            layer, q, blocks, state, residual, forward_batch
        )
        return self.hidden, self.updated


@pytest.mark.parametrize("kept", [True, False])
def test_the_ends_captured_residuals_are_the_launchs_buffers_or_copies(kept):
    """With the step's two ends in the hand-off the draft's captures are a layer's
    residual from the whole hand-off and the last layer's updated residual from the
    last one: a launch's buffers as they are, a hand-off's copied."""
    built = _built(_lm(_Trace()))
    launches = dict(front=_Front(), select=_Select(), core=_Core(), ffn=_Ffn())
    ends = launches["whole"] = _KeptEnds(built.model)
    if not kept:
        ends.KEEPS = False
    built.launches.update(launches)
    _, aux = built._backbone(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert len(aux) == len(CAPTURED) + 1
    for captured, layer in zip(aux, CAPTURED):
        assert torch.equal(captured, ends.handed[layer])
        assert (captured is ends.handed[layer]) == kept
    assert torch.equal(aux[-1], ends.updated)
    assert (aux[-1] is ends.updated) == kept


def test_a_lone_captured_residual_of_the_ends_is_a_copy_of_the_launchs_buffer():
    built = _built(_lm(_Trace()))
    # the last layer's updated residual alone
    built.model.layers_to_capture = [len(SPARSE)]
    for layer in built.model.layers:
        layer._is_layer_to_capture = False
    launches = dict(front=_Front(), select=_Select(), core=_Core(), ffn=_Ffn())
    ends = launches["whole"] = _KeptEnds(built.model)
    built.launches.update(launches)
    _, aux = built._backbone(PLAN, INPUT_IDS, POSITIONS, _batch())
    (captured,) = aux
    assert torch.equal(captured, ends.updated)
    assert captured is not ends.updated
    assert captured.data_ptr() != ends.updated.data_ptr()


@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "graph capture"])
@pytest.mark.parametrize("kept", [True, False])
def test_the_last_launchs_hidden_states_leave_an_eager_step_as_a_copy(
    monkeypatch, kept, capturing
):
    """The last layer's launch writes the normed hidden states into a buffer the
    width's next step writes again; SGLang's final norm returns a tensor of the
    step's own, which the logits processor may hand on. Out of a CUDA graph the step
    returns a copy of the launch's buffer; captured into a graph it returns the
    buffer, as every tensor of the step is then the graph's static storage. A
    hand-off's are SGLang's own and are returned as they are."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    built = _built(_lm(_Trace()))
    launches = dict(front=_Front(), select=_Select(), core=_Core(), ffn=_Ffn())
    ends = launches["whole"] = _KeptEnds(built.model)
    if not kept:
        ends.KEEPS = False
    built.launches.update(launches)
    hidden, _ = built._backbone(PLAN, INPUT_IDS, POSITIONS, _batch())
    assert torch.equal(hidden, ends.hidden)
    assert (hidden is ends.hidden) == (capturing or not kept)


@pytest.mark.parametrize("buffered", [False, True], ids=["eager", "graph buffer"])
def test_the_hand_off_over_the_steps_ends_is_the_models_step(buffered):
    """The entry launch's hand-off (the embeddings, the first layer's front and its
    select) and the last launch's (the last layer's core and FFN, the final norm)
    with SGLang's own modules behind them, a whole hand-off a layer between: the
    model's step, its segments in its order."""
    theirs, _ = _sglang(buffered)
    ours, calls, built, launches, batch = _with_ends(buffered)
    assert _digest(ours) == _digest(theirs)
    ends, last = launches["whole"], len(SPARSE) - 1
    assert (ends.firsts, ends.ran, ends.lasts) == (1, list(range(last)), 1)
    # the four segments' own hand-offs take nothing of the step
    assert not any(launches[s].ran for s in ("front", "select", "core", "ffn"))
    labels = [c[0] for c in calls]
    assert labels.count("embed_tokens") == labels.count("norm") == 1
    for i in range(len(SPARSE)):
        assert labels.count(f"layer {i} self_attn select") == 1
        assert labels.count(f"layer {i} self_attn.forward_core") == 2
        assert labels.count(f"layer {i} o_proj") == 1
        assert labels.count(f"layer {i} self_attn: cache write") == 1
        assert labels.count(f"layer {i} mlp") == 1
    # the draft's captures: the residual entering layer 2, and the updated residual
    # the final norm leaves
    assert _captures_layer_2(calls)
    # the stream is cleared as SGLang's final norm clears it
    assert batch.residual_stream is None
    # the same calls as the hand-off without the ends makes, in the same order
    _, without = _ours(buffered, launches=_five())
    assert calls == without
    if buffered:
        # the batch's buffer (a CUDA graph's) holds the step's embeddings
        embeds = next(d for name, d, _ in calls if name == "layer 0 attn.prepare")
        assert _digest(batch.input_embeds) == embeds[0]


@pytest.mark.parametrize("end", ["first", "last"])
def test_a_hand_off_over_the_ends_that_hands_another_value_is_not_the_models(end):
    theirs, _ = _sglang()
    ours, _, _, _, _ = _with_ends(off=end)
    assert _digest(ours) != _digest(theirs)


def test_the_summary_names_the_steps_ends_the_whole_hand_off_takes():
    _, _, built, _, _ = _with_ends()
    hook = "a launch's hand-off around SGLang's own modules (test hook)"
    assert built.summary() == (
        f"front: {hook} in 0 layers; select: {hook} in 0 layers; core: {hook} in 0 "
        f"layers; ffn: {hook} in 0 layers; whole: {hook} in 4 layers, from the "
        "layer's core to the next layer's select, and the step's two ends (the "
        "embeddings with the first layer's front and select; the last layer's core "
        "and ffn with the final norm); SGLang's own modules for the logits"
    )


ENTRY_BITWISE = (
    "embeddings bitwise; q bitwise; blocks bitwise; K bitwise; V bitwise; index K "
    "bitwise (against SGLang's embedding and the first layer's front and select "
    "launches)"
)
TAIL_BITWISE = (
    "hidden bitwise; residual bitwise (against the layer's core and ffn launches "
    "and SGLang's final norm)"
)


def test_check_mode_holds_the_steps_ends_to_their_launches_and_sglangs(caplog):
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        _, _, _, launches, _ = _with_ends(launch=True, check=True)
    messages = [r.getMessage() for r in _checks(caplog)]
    assert all(r.levelno == logging.INFO for r in _checks(caplog))
    last = len(SPARSE) - 1
    assert [m for m in messages if " entry, 8 rows: " in m] == [
        f"monokernel check: rank 0, layer 0 entry, 8 rows: {ENTRY_BITWISE}"
    ]
    assert [m for m in messages if " tail, 8 rows: " in m] == [
        f"monokernel check: rank 0, layer {last} tail, 8 rows: {TAIL_BITWISE}"
    ]
    assert len([m for m in messages if " whole, 8 rows: " in m]) == last
    # the four segments' launches run for the references, each held to SGLang's
    # own: a line a layer for each, as in a step of four launches a layer
    for segment in F.SEGMENTS:
        lines = [m for m in messages if f" {segment}, 8 rows: " in m]
        assert [m.split(",")[1] for m in lines] == [
            f" layer {i} {segment}" for i in range(len(SPARSE))
        ]
    assert messages[-1] == IS_THE_MODELS
    ends = launches["whole"]
    assert (ends.firsts, ends.lasts) == (1, 1)


@pytest.mark.parametrize(
    "end, line, said",
    [
        ("first", " entry, 8 rows: ", "embeddings bitwise; q 1 of 128 values differ"),
        ("last", " tail, 8 rows: ", "hidden 1 of 128 values differ"),
    ],
)
def test_check_mode_names_what_an_end_launch_gets_wrong(caplog, end, line, said):
    with caplog.at_level(logging.INFO, logger=F.logger.name):
        _with_ends(launch=True, check=True, off=end)
    records = [r for r in _checks(caplog) if line in r.getMessage()]
    assert [r.levelno for r in records] == [logging.WARNING]
    assert said in records[0].getMessage()
    # the step that is not the model's is a warning too
    assert _checks(caplog)[-1].levelno == logging.WARNING


WHOLE_ENTRY_TABLE = (
    "embed_w",
    "norm2_w",
    "w_qkv",
    "s_qkv",
    "q_w",
    "k_w",
    "iq_w",
    "ik_w",
    "res_new",
    "q_out",
    "topk_out",
)
SHARD = dict(
    vocab=4, org_start=8, org_end=12, org_padding=0, added_start=0, added_end=0
)


def test_the_whole_launch_builds_the_steps_ends_on_runners_of_their_own(monkeypatch):
    launch, view, front, select, made, _ = _whole_launch(monkeypatch, ends=SHARD)
    moe, dense, first, final = made
    # the entry launch is built for the rank's shard of the vocabulary, the last
    # layer's with the model's norm as its tail
    assert first.build == SHARD and final.build == {"tail": "final"}
    assert launch.first_runner is first and launch.final is final and launch.ends
    assert (launch.first_peer, launch.final_peer) == ("peer buffer 3", "peer buffer 4")
    for rows in (8, 16):
        b = launch._buffers[rows]
        entry = launch._first_tables[rows].tensors
        assert tuple(entry) == WHOLE_ENTRY_TABLE
        a = view.layers[0].attention
        assert entry["embed_w"] is view.embedding and entry["norm2_w"] is a.norm
        assert entry["w_qkv"] is a.qkv.weight and entry["ik_w"] is a.index_k_norm
        # what the entry launch writes is what the first layer's launch reads
        span = launch._tables[0, rows].tensors
        assert entry["res_new"] is span["res_in"] is b.entry
        assert entry["q_out"] is span["q"] and entry["topk_out"] is span["topk"]
        assert span["q"] is not front._buffers[rows].q
        assert span["topk"] is not select._buffers[rows].blocks
        assert not {span[n].data_ptr() for n in ("q", "topk", "res_in")} & {
            span[n].data_ptr() for n in ("q_out", "topk_out", "res_new")
        }
        # the last layer's launch reads what the launch before it wrote, with the
        # layer's weights and the model's norm, and writes buffers of its own
        tail, before = launch._final_tables[rows].tensors, launch._tables[1, rows]
        assert tail["q"] is before.tensors["q_out"]
        assert tail["topk"] is before.tensors["topk_out"]
        assert tail["res_in"] is before.tensors["res_new"]
        assert tail["norm2_w"] is view.final_norm
        assert tail["router_w"] is view.layers[2].ffn.router
        assert tail["hidden"] is b.hidden and tuple(b.hidden.shape) == (rows, W.HIDDEN)
        assert tail["res_new"].data_ptr() != tail["res_in"].data_ptr()
        assert tail["hidden"].data_ptr() != tail["res_new"].data_ptr()
        # the updated residual, which the draft's capture takes as it is, and the
        # embeddings are in buffers no layer's launch writes
        assert tail["res_new"] is b.updated
        layers_own = {t.data_ptr() for t in b.residual.values()}
        assert b.updated.data_ptr() not in layers_own | {b.entry.data_ptr()}
        assert b.entry.data_ptr() not in layers_own
    assert launch.describe().endswith(
        "4 tables of a launch's addresses; the step's entry and the last layer with "
        "the model's norm are launches too (4 kernels)"
    )
    assert launch.errors() == {"deadline": 0, "peer": 0, "fault": 0}
    # without the shard there are no ends
    plain, _, _, _, runners, _ = _whole_launch(monkeypatch)
    assert not plain.ends and len(runners) == 2 and plain.first_runner is None


def test_the_whole_launchs_ends_hand_the_runners_the_steps_tensors(monkeypatch):
    launch, view, front, _, (moe, _, first, final), pools = _whole_launch(
        monkeypatch, ends=SHARD
    )
    rows = 8
    batch = SimpleNamespace(
        seq_lens=torch.arange(1) + 30,
        req_pool_indices=torch.arange(1) + 1,
        out_cache_loc=torch.arange(rows) * 3 + 1,
    )
    ids, positions = torch.arange(rows) + 9, torch.arange(rows) + 100
    got = launch.first(view.layers[0], ids, positions, batch)
    ((width, table, step),) = first.calls
    assert width == rows and table is launch._first_tables[rows]
    named = dict(
        seq_lens=batch.seq_lens,
        req_pool_indices=batch.req_pool_indices,
        locs=batch.out_cache_loc,
        positions=positions,
        input_ids=ids,
        r2t=_backend().req_to_token,
        # the first layer's caches, the step's rows written
        k_pool=pools[0][0],
        v_pool=pools[0][1],
        ik_pool=pools[0][2],
        rope=front.rope,
    )
    assert set(step) == set(named) and all(step[n] is named[n] for n in named)
    held = table.tensors
    assert got == (held["q_out"], held["topk_out"], held["res_new"], None)
    # the last layer's launch: no positions, no front, the layer's own caches
    tail = launch._final_tables[rows].tensors
    hidden, residual = launch.last(
        view.layers[2], tail["q"], tail["topk"], None, tail["res_in"], batch
    )
    ((width, table, step),) = final.calls
    assert width == rows and table is launch._final_tables[rows]
    named = dict(
        seq_lens=batch.seq_lens,
        req_pool_indices=batch.req_pool_indices,
        locs=batch.out_cache_loc,
        r2t=_backend().req_to_token,
        k_cache=pools[2][0],
        v_cache=pools[2][1],
    )
    assert set(step) == set(named) and all(step[n] is named[n] for n in named)
    assert hidden is tail["hidden"] and residual is tail["res_new"]
    assert launch.region(rows, "resm") == (final, rows, "resm")
    # tensors the table does not name, and tokens it cannot read
    with pytest.raises(RuntimeError, match="the whole launch of layer 2 reads q where"):
        launch.last(
            view.layers[2], tail["q"].clone(), tail["topk"], None, tail["res_in"], batch
        )
    with pytest.raises(RuntimeError, match="the entry launch takes the step's tokens"):
        launch.first(view.layers[0], ids.int(), positions, batch)
    assert len(first.calls) == len(final.calls) == 1 and not moe.calls


def test_the_last_layers_launch_ends_a_moe_layer(monkeypatch):
    launch, view, front, select, _, _ = _whole_launch(monkeypatch)
    dense_last = W.Model(
        layers=view.layers[1:] + view.layers[:1],
        embedding=view.embedding,
        final_norm=view.final_norm,
        lm_head=None,
    )
    tables = SimpleNamespace(sigmoid=torch.arange(4.0), swiglu=torch.arange(8.0))
    with pytest.raises(ValueError, match="ends a MoE layer with the model's norm"):
        F.WholeLaunch(
            dense_last, (8,), 60.0, {}, front, select, tables, make=None, ends=SHARD
        )


def test_the_entry_launch_is_built_for_the_ranks_shard_of_the_vocabulary():
    shard = SimpleNamespace(
        org_vocab_start_index=100032,
        org_vocab_end_index=150048,
        num_org_vocab_padding=0,
        added_vocab_start_index=200064,
        added_vocab_end_index=200064,
    )
    built = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=SimpleNamespace(shard_indices=shard)),
        view=SimpleNamespace(embedding=torch.empty(50016, 2)),
    )
    assert F._shard(built) == dict(
        vocab=50016,
        org_start=100032,
        org_end=150048,
        org_padding=0,
        added_start=200064,
        added_end=200064,
    )


def test_the_served_set_names_the_ends_beside_the_whole_launch(monkeypatch):
    monkeypatch.setattr(F, "LAUNCHES", ("whole", "ends"))
    monkeypatch.delenv("SGLANG_AMD_MONO_CHECK", raising=False)
    # a serving process builds the whole-layer launch alone ...
    assert F.launchables() == {"whole": F.WHOLE_ENDS_LAUNCH}
    assert F.launchables(check=False) == {"whole": F.WHOLE_ENDS_LAUNCH}
    # ... and check mode the four it holds it to, before it
    wanted = F.launchables(check=True)
    assert list(wanted) == ["front", "select", "core", "ffn", "whole"]
    assert wanted["whole"] is F.WHOLE_ENDS_LAUNCH
    assert wanted["ffn"] is F.OPTIONS["dense"][1]
    monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", "1")
    assert list(F.launchables()) == ["front", "select", "core", "ffn", "whole"]
    assert F.launchables(check=False) == {"whole": F.WHOLE_ENDS_LAUNCH}
    # without the ends it is built over the four, which run the step's ends
    monkeypatch.setattr(F, "LAUNCHES", ("whole",))
    for check in (False, True):
        wanted = F.launchables(check=check)
        assert list(wanted) == ["front", "select", "core", "ffn", "whole"]
        assert wanted["whole"] is F.WHOLE_LAUNCH
    monkeypatch.setattr(F, "LAUNCHES", ("front", "ends"))
    with pytest.raises(ValueError, match="ends is an option of the whole launch"):
        F.launchables()
    monkeypatch.setattr(F, "LAUNCHES", ("whole", "ends", "front"))
    with pytest.raises(ValueError, match="name it alone, or with ends"):
        F.launchables()


def test_the_whole_launch_with_the_steps_ends_is_built_alone(monkeypatch):
    """With the step's two ends as launches the whole-layer launch needs no launch
    of a segment's own: it makes the RoPE table and the experts' two tables it
    would take of the front and FFN launches, and logs them as weight copies."""
    launch, view, _, _, made, _ = _whole_launch(monkeypatch, ends=SHARD, over=False)
    moe, dense, first, final = made
    copies = launch.copies
    assert sorted(copies) == [
        ("rope_bf16", 0),
        ("sigmoid_table", 0),
        ("swiglu_table", 0),
    ]
    # the RoPE table as SGLang's own front reads it: its f32 table in bf16
    table = view.layers[0].attention.cos_sin
    assert launch.rope is copies["rope_bf16", 0]
    assert launch.rope.dtype == torch.bfloat16 and launch.rope.is_contiguous()
    assert torch.equal(launch.rope, table.to(torch.bfloat16))
    # torch.sigmoid of every bf16, by its bit pattern, and the gate factor's table
    sigmoid = copies["sigmoid_table", 0]
    assert sigmoid.dtype == torch.float32 and tuple(sigmoid.shape) == (1 << 16,)
    one = torch.tensor([1.0], dtype=torch.bfloat16)
    at = one.view(torch.int16).item() & 0xFFFF
    assert sigmoid[at] == torch.sigmoid(one).float()[0]
    assert torch.equal(copies["swiglu_table", 0], torch.arange(8.0))
    # every MoE layer's table of addresses names the two, the last layer's too
    for runner in (moe, final):
        for _, named in runner.tabled:
            assert named["sig"] is sigmoid
            assert named["swt"] is copies["swiglu_table", 0]
    # the first layer's launch reads what the entry launch wrote
    wrote = first.tabled[0][1]
    reads = dense.tabled[0][1]
    assert reads["q"] is wrote["q_out"] and reads["topk"] is wrote["topk_out"]
    assert reads["res_in"] is wrote["res_new"]
    # without the ends the first layer's launch reads the front's and the select's
    with pytest.raises(ValueError, match="built over the front and select launches"):
        _whole_launch(monkeypatch, over=False)


def _whole_probed(monkeypatch, off=None, scores_off=None):
    """A whole-layer launch built alone whose MoE layers' runner leaves on its
    scratch what SGLang's sparse attention returns for the step and what the
    model's router scores the launch's normed rows (stand-ins for all three: a
    pattern of the step's rows and of how many steps of that many rows came before;
    ``off``: a width one attention value of whose third probe step is another;
    ``scores_off``: a width one score of whose second is). Returns the launch, the
    view, the runner, SGLang's calls and what happened in order."""
    import sglang.kernels.ops.attention.minimax_sparse.decode.topk_sparse as attention

    launch, view, _, _, made, _ = _whole_launch(monkeypatch, ends=SHARD, over=False)
    runner, seen, events = made[0], [], []

    def attended(rows, nth):
        values = torch.arange(rows * W.Q_ROWS) % PRIME + nth
        return values.reshape(rows, W.Q_ROWS).to(torch.bfloat16)

    def normed(rows, nth):
        values = (torch.arange(rows * W.HIDDEN) + nth) % 13
        return values.reshape(rows, W.HIDDEN).to(torch.bfloat16)

    def scored(xn):
        return xn[:, : W.EXPERTS].float() * 2

    def region(t):
        # a region may be longer than what a width's rows take of it
        raw = t.reshape(-1).contiguous().view(torch.uint8)
        return torch.cat([raw, torch.zeros(64, dtype=torch.uint8)])

    def left(rows, table, step):
        nth = sum(other == rows for other, _, _ in runner.calls)
        held = table.tensors
        events.append(
            ("launch", rows, held["q"].clone(), held["topk"].clone(), held["res_in"])
        )
        core, xn = attended(rows, nth), normed(rows, nth)
        logits = scored(xn)
        if rows == off and nth == 3:
            core[5, 7] += 1
        if rows == scores_off and nth == 2:
            logits[3, 5] += 1
        runner.regions[rows, "core"] = region(core)
        runner.regions[rows, "xn"] = region(xn)
        runner.regions[rows, "logits"] = region(logits)

    runner.left = left

    def sglang(**call):
        seen.append(call)
        rows = call["q"].shape[0]
        events.append(("attention", rows))
        nth = sum(other["q"].shape[0] == rows for other in seen)
        return attended(rows, nth).view(rows, 16, 128)

    monkeypatch.setattr(attention, "flash_decode_with_gqa_share_sparse", sglang)

    def scores(xn):
        events.append(("scores", xn.shape[0]))
        return scored(xn)

    # the first MoE layer's router, as the model scores a step's normed rows
    view.layers[1].module.mlp = SimpleNamespace(_compute_router_logits=scores)
    return launch, view, runner, seen, events


def test_the_whole_launch_holds_probe_steps_to_sglangs_at_load(monkeypatch):
    launch, view, runner, seen, events = _whole_probed(monkeypatch)
    assert launch.selfcheck() == []
    steps = F.PROBE_STEPS
    # the probe steps of every width, on the first MoE layer's launch and weights ...
    assert [rows for rows, _, _ in runner.calls] == [8] * steps + [16] * steps
    assert all(table is launch._tables[1, rows] for rows, table, _ in runner.calls)
    # ... every launch before any call of SGLang's: no rank's launch waits on a
    # rank that is compiling SGLang's kernel
    kinds = [event[0] for event in events]
    assert kinds[: 2 * steps] == ["launch"] * (2 * steps)
    assert kinds[2 * steps :] == ["attention", "scores"] * (2 * steps)
    assert len(seen) == 2 * steps
    launched = [event for event in events if event[0] == "launch"]
    cpu = torch.device("cpu")
    for i, ((rows, _, step), call) in enumerate(zip(runner.calls, seen)):
        probe = F._probe(rows, i % steps, cpu)
        requests = rows // 8
        # the launch read the probe's q, blocks and residual where its table names
        # them, as in a step
        _, _, q, blocks, residual = launched[i]
        assert torch.equal(q, probe.q) and torch.equal(blocks, probe.blocks)
        assert residual is launch._tables[1, rows].tensors["res_in"]
        # the step's tensors are the probe's own: none of them SGLang's
        assert sorted(step) == sorted(
            "seq_lens req_pool_indices locs positions r2t k_cache v_cache k_pool "
            "v_pool ik_pool rope".split()
        )
        assert step["rope"] is launch.rope
        k, v, table = step["k_cache"], step["v_cache"], step["r2t"]
        assert torch.equal(k, probe.k) and torch.equal(v, probe.v)
        assert k.dtype == v.dtype == torch.bfloat16 and k.shape == v.shape
        assert tuple(k.shape[1:]) == (1, 128)
        for ahead in (step["k_pool"], step["v_pool"], step["ik_pool"]):
            assert ahead.dtype == torch.bfloat16 and ahead.shape == k.shape
            assert ahead.data_ptr() not in (k.data_ptr(), v.data_ptr())
        assert table.dtype == torch.int32 and torch.equal(table, probe.table)
        prefixes = step["seq_lens"].tolist()
        assert step["seq_lens"].dtype == torch.int64 and len(prefixes) == requests
        assert step["req_pool_indices"].tolist() == [r + 1 for r in range(requests)]
        # a row's position follows its request's prefix, and its slot is the table's
        positions, locs = step["positions"], step["locs"]
        assert positions.dtype == locs.dtype == torch.int64
        assert positions.tolist() == [p + j for p in prefixes for j in range(8)]
        assert locs.tolist() == [
            int(table[1 + row // 8, positions[row]]) for row in range(rows)
        ]
        assert len(set(locs.tolist())) == rows and 0 not in locs.tolist()
        # SGLang's op takes the tensors the launch took ...
        assert torch.equal(call["q"].reshape(rows, -1), q)
        assert tuple(call["q"].shape) == (rows, 16, 128)
        assert call["k_cache"] is not k and torch.equal(call["k_cache"], k)
        assert torch.equal(call["v_cache"], v)
        assert torch.equal(call["req_to_token"], table)
        assert torch.equal(call["topk_idx"], blocks.view(1, rows, 16))
        assert call["sink"] is None and call["block_size"] == 128
        assert call["page_size"] == 1
        # ... and its rows' own lengths and requests, where the launch takes the
        # requests': a row sees its request's prefix and the rows up to itself
        lengths, of = call["seq_lens"], call["slot_ids"]
        assert of.tolist() == [r + 1 for r in range(requests) for _ in range(8)]
        assert lengths.tolist() == [p + j + 1 for p in prefixes for j in range(8)]
        # a request's positions map to slots of its own, none to the padding slot
        used = table[1:].reshape(-1).tolist()
        assert sorted(used) == list(range(1, k.shape[0])) and not table[0].any()
        assert table.shape == (requests + 1, max(prefixes) + 8)
        # a row's blocks: ascending, the one it ends in among them, -1 after them
        for row in range(rows):
            mine = blocks[row].tolist()
            last = (int(lengths[row]) - 1) // 128
            chosen = [b for b in mine if b >= 0]
            assert chosen == sorted(set(chosen)) and chosen[-1] == last
            assert len(chosen) == min(last + 1, 16)
            assert mine[len(chosen) :] == [-1] * (16 - len(chosen))
    # among a width's steps: rows that see fewer blocks than they select, and more
    short = [bool((call["topk_idx"] < 0).any()) for call in seen]
    assert any(short[:steps]) and not all(short[:steps])
    assert any(short[steps:]) and not all(short[steps:])
    # the probe is the same at every load
    again, _, _, seen_again, _ = _whole_probed(monkeypatch)
    assert again.selfcheck() == []
    for one, other in zip(seen, seen_again):
        assert torch.equal(one["q"], other["q"])
        assert torch.equal(one["topk_idx"], other["topk_idx"])
        assert torch.equal(one["req_to_token"], other["req_to_token"])


def test_what_is_not_sglangs_on_a_probe_step_is_this_ranks_reason(monkeypatch):
    launch, _, _, _, _ = _whole_probed(monkeypatch, off=16)
    assert launch.selfcheck() == [
        "16 rows: 1 of the 262144 attention values of 8 probe steps are not SGLang's "
        "sparse attention's bit for bit"
    ]
    launch, _, _, _, _ = _whole_probed(monkeypatch, scores_off=8)
    assert launch.selfcheck() == [
        "8 rows: the router's scores are not SGLang's bit for bit (probe step 1: 1 "
        "of 1024 values differ, max |diff| 1 at max |ref| 24)"
    ]
    # both, each at its width
    launch, _, _, _, _ = _whole_probed(monkeypatch, off=8, scores_off=16)
    assert [reason.split(":")[0] for reason in launch.selfcheck()] == [
        "8 rows",
        "16 rows",
    ]
    # a wait that failed in a probe step is one too, and SGLang's are not asked
    launch, _, _, seen, _ = _whole_probed(monkeypatch)
    launch.errors = lambda: {"deadline": 3, "peer": 0, "fault": 0}
    assert launch.selfcheck() == ["a probe step's wait failed: {'deadline': 3}"]
    assert seen == []


def test_a_whole_launch_without_a_moe_layer_has_nothing_to_hold(monkeypatch):
    launch, _, _, _, _ = _whole_probed(monkeypatch)
    launch._probed = None
    assert launch.selfcheck() == []
