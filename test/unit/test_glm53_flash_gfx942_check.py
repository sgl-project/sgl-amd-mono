# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash's serving check (SGLANG_AMD_MONO_CHECK) on gfx942 (MI300X), on CPU:
the mixed verify step of ``test_glm53_flash_gfx942_spec.py`` with the check on, the
launches and SGLang's layers stand-ins.

gfx942's launches serve MTP verify steps only, so the check runs on those. Before
each launch SGLang's layer runs on the launch's input as the model's loop calls it;
what it wrote is put back (the verify scratch, and the committed conv state its
verify step rolls the draft tokens into), so the launch finds the layer's caches as
the step found them; a launch that moves the committed state is an error of its
own. The values are logged, a line a layer and a line of its rows, and judged against
their bounds; the verify scratch on every rank's own KDA heads, the worst of the
ranks reported by rank 0 (the ranks' collective is a stand-in here). The streams of
a KDA launch, on the rows it routes as SGLang's layer routes its own, and its FFN
input rows are held to bounds of gfx942's own besides. With
each distance of the streams comes the share of values
that differ as bf16. Where a layer's FFN output parts from SGLang's is told by two
values of a layer and of each of its rows: the launch's FFN input rows against the
rows SGLang's MLP or MoE is called with, and, of a MoE, the experts the launch
routed a row to (read from its scratch) against the ones SGLang's top-k picked, a
row's 8 as a set. SGLang's layer routes its own FFN input rows; what its gate and
top-k give for the LAUNCH's rows is asked of the layer's MoE a second time
(``gate_and_topk``, after the check's hooks are off), unless that call would not be
the forward's own or would leave a trace. The most of that router's 8 experts a row
leaves out is reported; judged is the most a row leaves out that one bf16 step of
one logit does not explain (the launch's router logit and SGLang's may be adjacent
bf16 values, which carries a key across a row's boundary where two keys lie closer
than that step moves one: most often the 9th expert for the 8th). Without the
router's answer, or where a row leaves one out and whether such a step explains it
cannot be told (the router returned no logits, or the keys the check makes of them
are not in the order of its picks), the judged value is not a number, which misses
its bound. Every rank asks that router with its own launch's rows, and rank 0
reports the worst of the ranks. The f32 MLP the dense launches are held against
reads its FP8 weights as gfx942 holds them (E4M3FNUZ)."""

import importlib
import math
import re
from types import SimpleNamespace

import pytest
import torch
from test_glm53_flash_gfx942_spec import (  # noqa: F401 (flash: the fixture)
    OWN,
    PACKAGE,
    _hc_post,
    _Launch,
    _verify_step,
    flash,
)

# a small KDA state: recurrent [.., HEADS, D, D], conv [.., 3, P3]
HEADS, D, P3 = 2, 4, 6
# the state pool's slots, the verify scratch's request rows
SLOTS, ROWS = 16, 4
LAUNCHED = [i for i in range(45) if i not in OWN]


class _Cache:
    """One KDA layer's state as SGLang's pool holds it: the committed conv and
    recurrent state by slot, and the verify scratch by request row, with what an
    earlier step left in it."""

    def __init__(self, seed: int):
        g = torch.Generator().manual_seed(seed)
        self.conv = [torch.randn(SLOTS, 3, P3, generator=g).bfloat16()]
        self.temporal = torch.randn(SLOTS, HEADS, D, D, generator=g)
        self.intermediate_ssm = torch.randn(ROWS, 6, HEADS, D, D, generator=g)
        self.intermediate_conv_window = [
            torch.randn(ROWS, 6, 3, P3, generator=g).bfloat16()
        ]

    def bits(self) -> list:
        tensors = (
            self.conv[0],
            self.temporal,
            self.intermediate_ssm,
            self.intermediate_conv_window[0],
        )
        return [t.clone().view(torch.uint8) for t in tensors]


def _scratch(i: int, requests: int):
    """What layer ``i`` writes of the verify scratch for a step's requests: the
    recurrent state after request r's draft token j is 1 + i + r + j / 8, its
    conv window 1 + i + r + j."""
    r = torch.arange(requests, dtype=torch.float32).view(-1, 1, 1, 1, 1)
    j = torch.arange(6, dtype=torch.float32).view(1, -1, 1, 1, 1)
    rec = (1 + i + r + j / 8).expand(requests, 6, HEADS, D, D)
    conv = (1 + i + r + j).view(requests, 6, 1, 1).expand(requests, 6, 3, P3)
    return rec.clone(), conv.bfloat16()


class _SglangLayer:
    """SGLang's decoder layer of a launched layer, as the check runs it: it takes
    the embedding rows (layer 0) or the batch's written residual stream, writes
    its own four streams at its exit (the last layer their mean) and, as a KDA
    layer in a verify step does, the verify scratch of the step's requests; and it
    rolls the draft tokens into the committed conv state of their slots, as SGLang's
    conv update does (here: plus 1). A stream comes out as it came in plus 1; in
    the layers ``off`` row s comes out 1 + s times that (``off`` a list: so many
    times that, row by row)."""

    hc_post = staticmethod(_hc_post)

    def __init__(self, i, cache, calls, slots, off=False):
        self.i, self.cache, self.calls = i, cache, calls
        self.slots, self.off = slots, off
        self.mlp = torch.nn.Identity()

    def __call__(
        self,
        positions,
        hidden_states,
        forward_batch,
        zero_allocator=None,
        gemm_output_zero_allocator=None,
        prev_topk_indices=None,
        capture_output=None,
    ):
        stream = forward_batch.residual_stream
        s = hidden_states.shape[0]
        if self.i == 0:
            # the embedding rows of a fresh stack: every stream a copy
            assert stream.residual is None and stream.pending is None
            streams = hidden_states.float().view(s, 1, -1).expand(s, 4, -1)
        else:
            assert stream.residual is hidden_states and stream.pending is None
            streams = hidden_states.float().view(s, 4, -1)
        self.fed = streams[:, 0].clone()
        self.mlp(streams[:, 0])  # the MLP's (or MoE's) input rows
        out = streams + 1
        if self.off is True:
            out = out * (1 + torch.arange(s, dtype=torch.float32)).view(s, 1, 1)
        elif self.off:
            out = out * torch.tensor(self.off, dtype=torch.float32).view(s, 1, 1)
        out = out.mean(1) if self.i == 44 else out.reshape(s, -1)
        out = out.to(hidden_states.dtype)
        requests = s // 6
        found = self.cache.bits()
        rec, conv = _scratch(self.i, requests)
        self.cache.intermediate_ssm[:requests] = rec
        self.cache.intermediate_conv_window[0][:requests] = conv
        self.cache.conv[0][self.slots[:requests].long()] += 1
        seen = dict(
            positions=positions,
            hidden=hidden_states.clone(),
            forward_batch=forward_batch,
            zero_allocator=zero_allocator,
            gemm_output_zero_allocator=gemm_output_zero_allocator,
            prev_topk_indices=prev_topk_indices,
            capture_output=capture_output,
            found=found,
            out=out,
        )
        self.calls.append((f"sglang {self.i}", seen))
        stream.write(out)
        # SGLang's layer may reuse the tensor it was handed as storage
        hidden_states.fill_(float("nan"))
        return out, None


class _CheckedLaunch(_Launch):
    """A launch of the checked step: ``_Launch``, which as a verify launch also
    writes the verify scratch of the step's requests, the recurrent state ``above``
    above SGLang's layer's; layer 0's writes the step's KDA slots. It keeps what it
    found in the layer's caches and what it returned. ``moves``: it also writes the
    committed state."""

    def __init__(self, i, calls, cache, moves=False, above=1 / 1024):
        super().__init__(i, calls)
        self.cache, self.moves, self.found, self.out = cache, moves, None, None
        self.above = above

    def launch(self, x, residual, post, comb, **kw):
        if kw.get("step") is not None:
            idx = kw["state_idx"]
            kw["step"]["slots"][: idx.shape[0]].copy_(idx)
        requests = int((kw["state_idx"] > 0).sum()) // 6
        self.found = self.cache.bits()
        rec, conv = _scratch(self.i, requests)
        self.cache.intermediate_ssm[:requests] = rec * (1 + self.above)
        self.cache.intermediate_conv_window[0][:requests] = conv
        if self.moves:
            self.cache.temporal[5] += 1
        self.out = super().launch(x, residual, post, comb, **kw)
        return self.out


def _checked_step(
    flash,
    monkeypatch,
    requests,
    off=(),
    moves=(),
    far=(),
    rank=0,
    others=(),
    missed=(),
    parts=None,
):
    """``_verify_step`` with the check on: every launched layer has SGLang's layer
    (``_SglangLayer``) and a state (``_Cache``); the tail's check, the launch's FFN
    input rows and the dense layers' f32 MLP (collective, on the launch's scratch)
    are stand-ins. As it is, every value of the step is inside its bound: a launch
    writes the recurrent state 1 / 1024 above SGLang's, and its FFN input rows and
    a dense layer's f32 MLP stand 1 / 128 above the rows SGLang's layer called its
    MLP with and the launch's MLP output. ``off``: the layers whose SGLang layer
    hands on other streams (``parts``: a layer -> how many times its streams each
    row of that layer's comes out); ``moves``: those whose launch writes the committed
    state; ``far``: those whose launch writes the recurrent state 1 / 64 above.
    ``rank``: the rank of the TP group the step runs as. ``others``: the group's
    other ranks, each as how many times this rank's distances of the verify scratch
    its own are: the stand-in of the ranks' collective (``_gather``) keeps what this
    rank brought to it (``gathered``) and hands it back with theirs behind it.
    ``missed``: the group's other ranks, each as the most of SGLang's router's 8
    experts a row of its step leaves out, none of it explained by one bf16 step of
    a logit (not a number: a rank without an answer); or as its two numbers: the
    most a row leaves out, and the most one that no such step explains. That is
    what they bring to the collective of a MoE layer's routing (``routed`` keeps
    what this rank brought to it)."""
    import sglang.srt.model_executor.forward_context as forward_context
    import sglang.srt.runtime_context as runtime_context

    check = importlib.import_module(f"{PACKAGE}.check")
    r = _verify_step(flash, monkeypatch, requests)
    r.check, r.caches, r.tails, r.embedded = check, {}, [], []
    linear = forward_context.get_attn_backend().linear_attn_backend
    linear.state_layer_cache = lambda i: r.caches[i]
    for i in LAUNCHED:
        L = r.built._layers[i]
        r.caches[i] = _Cache(i)
        slots = linear.forward_metadata.mamba_cache_indices
        parted = (parts or {}).get(i, i in off)
        L.module = _SglangLayer(i, r.caches[i], r.calls, slots, parted)
        above = 1 / 64 if i in far else 1 / 1024
        L.ops[r.W] = _CheckedLaunch(i, r.calls, r.caches[i], i in moves, above)
    r.before = {i: cache.bits() for i, cache in r.caches.items()}

    def embed_tokens(ids):
        # zero rows, as the stand-in launch of layer 0 has them
        r.embedded.append(ids)
        return torch.zeros(ids.shape[0], 4096, dtype=torch.bfloat16)

    r.lm.model.embed_tokens = embed_tokens
    r.built.check_layers = True
    monkeypatch.setattr(
        runtime_context, "get_parallel", lambda: SimpleNamespace(tp_rank=rank)
    )
    monkeypatch.setattr(check, "tail", lambda *args: r.tails.append(args))
    r.gathered, r.routed = [], []

    def gather(mine):
        if mine.dim() == 1:
            # a MoE layer's routing, two numbers a rank: the most of the router's 8 a
            # row leaves out, and the most one that no bf16 step of a logit explains
            r.routed.append(mine.clone())
            brought = [m if isinstance(m, tuple) else (m, m) for m in missed]
            parts = [torch.tensor(pair, dtype=torch.float32) for pair in brought]
            return torch.stack([mine, *parts])
        # a row a region of the scratch: cosine, rel, max_abs, then a rel a row of
        # the step. Another rank's distances are so many times this rank's
        r.gathered.append(mine.clone())
        parts = [mine]
        for times in others:
            part = mine.clone()
            part[:, 1:] *= times
            parts.append(part)
        return torch.stack(parts)

    monkeypatch.setattr(check, "_gather", gather)

    def dense_mlp_fp32(L, W, S):
        # the launch's MLP output, 1 / 128 above
        return L.ops[r.W].out[0][:S].float() * (1 + 1 / 128)

    def ffn_input(L, W, S):
        # the rows SGLang's layer called its MLP with, 1 / 128 above
        return L.module.fed[:S] * (1 + 1 / 128)

    monkeypatch.setattr(check, "dense_mlp_fp32", dense_mlp_fp32)
    monkeypatch.setattr(check, "ffn_input", ffn_input)
    return r


def _same(a: list, b: list) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b))


def _logged(caplog, pattern: str) -> dict:
    """The check's lines that match ``pattern`` (one group: the layer), by layer:
    name -> its value, or its values by row."""
    lines = {}
    for message in caplog.messages:
        found = re.match(pattern, message)
        if found:
            pairs = (pair.split("=") for pair in message.split(": ", 1)[1].split())
            lines[int(found.group(1))] = {
                name: [float(v) for v in value.split(",")] for name, value in pairs
            }
    return lines


LAYER = r"monokernel check layer (\d+) \((?:kda|dense), \d+ rows, positions"
BY_ROW = (
    r"monokernel check layer (\d+) by row \((?:kda|dense), \d+ rows of 6 a request\)"
)
VIOLATION = r"monokernel check violation: (layer \d+|tail) (\S+) = (\S+), bound (\S+)$"


def _violations(caplog) -> list:
    """The check's violation lines, as logged: (what, name, value, bound)."""
    found = [re.match(VIOLATION, message) for message in caplog.messages]
    return [(m[1], m[2], float(m[3]), float(m[4])) for m in found if m]


def test_the_other_isa_s_check_is_as_it_was(monkeypatch, caplog):
    # this process's own launches (gfx950's on the CPU runners and MI355X), before
    # the ``flash`` fixture stands gfx942's modules in: the check runs on decode
    # steps only, and a value past its bound is a violation
    from sgl_amd_mono.glm53_flash import target

    if target.GFX942:
        pytest.skip("this process's launches are gfx942's")
    from test_glm53_flash_spec import _built

    from sgl_amd_mono.glm53_flash import check

    monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", "1")
    assert _built(verify=1)[1].check_layers
    assert not _built(verify=6)[1].check_layers
    with caplog.at_level("INFO", logger="sgl_amd_mono.glm53_flash.check"):
        check._report(
            "layer 1 (dense, 2 rows, positions 5..6)", {"dense.x_vs_fp32.rel": 1.0}
        )
    assert [m for m in caplog.messages if "violation" in m] == [
        "monokernel check violation: layer 1 dense.x_vs_fp32.rel = 1, bound 0.012"
    ]
    # gfx942's own bounds are not this ISA's: its KDA streams are judged by their
    # cosine alone, as they were
    from sgl_amd_mono.glm53_flash.spec import NUMERICS

    assert "kda.streams.rel" not in NUMERICS.bounds
    assert "kda.streams_same_route.rel" not in NUMERICS.bounds
    assert "kda.mlp_in.rel" not in NUMERICS.bounds
    caplog.clear()
    with caplog.at_level("INFO", logger="sgl_amd_mono.glm53_flash.check"):
        check._report(
            "layer 4 (kda, 2 rows, positions 5..6)",
            {
                "kda.streams.cosine": 0.96,
                "kda.streams.rel": 1.0,
                "kda.streams_same_route.rel": 1.0,
            },
        )
    assert len(caplog.messages) == 1 and "violation" not in caplog.messages[0]


def test_the_check_runs_on_gfx942_s_verify_steps(flash, monkeypatch):
    from test_glm53_flash_gfx942_spec import _built

    monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", "1")
    assert _built(flash, verify=6)[1].check_layers
    monkeypatch.delenv("SGLANG_AMD_MONO_CHECK")
    assert not _built(flash, verify=6)[1].check_layers


@pytest.mark.parametrize("requests", [1, 2])
def test_sglang_s_layer_runs_before_each_launch_as_its_model_s_loop_calls_it(
    flash, monkeypatch, requests
):
    from sglang.srt.utils.common import BumpAllocator

    r = _checked_step(flash, monkeypatch, requests)
    S = 6 * requests
    out = r.forward()
    walk = []
    for i in range(45):
        walk += [f"own {i}"] if i in OWN else [f"sglang {i}", i]
    assert [c[0] for c in r.calls] == walk + ["head"]
    # the step's logits are the unchecked step's (check_verify_step)
    row = torch.arange(S, dtype=torch.float32)
    want = torch.stack([1 + 33 + 11 * 1 + row, 1 + 33 + 11 * 4 + row], dim=1)
    assert torch.equal(out, want)
    calls = dict(r.calls)
    zeros = []
    for i in LAUNCHED:
        seen, launched = calls[f"sglang {i}"], calls[i]
        assert seen["positions"] is r.pos and seen["forward_batch"] is r.fb
        # the model's two allocators, new for the layer: two zeros a layer of the
        # model; this model sizes no GEMM output allocator
        zero = seen["zero_allocator"]
        assert isinstance(zero, BumpAllocator) and len(zero._buffer) == 2 * 45
        zeros.append(zero)
        assert seen["gemm_output_zero_allocator"] is None
        assert seen["prev_topk_indices"] is None and seen["capture_output"] is None
        hidden = seen["hidden"]
        if i == 0:
            # the embedding of the step's tokens
            assert tuple(hidden.shape) == (S, 4096) and hidden.dtype == torch.bfloat16
            continue
        # the launch's own input with its owed post applied, SGLang's four streams
        x, residual, post, comb = (t[:S] for t in launched["ins"])
        assert hidden.dtype == torch.bfloat16
        assert torch.equal(hidden, _hc_post(x, residual.reshape(S, -1), comb, post))
    assert len({id(zero) for zero in zeros}) == len(LAUNCHED)
    assert len(r.embedded) == 1 and r.embedded[0].tolist() == r.ids.tolist()
    # the tail's check ran once, on the step's rows; the stream is released
    assert len(r.tails) == 1 and r.tails[0][-1] == S
    assert r.fb.residual_stream is None


def test_the_model_s_gemm_output_allocator_is_made_for_sglang_s_layer(
    flash, monkeypatch
):
    from sglang.srt.utils.common import BumpAllocator

    r = _checked_step(flash, monkeypatch, 1)
    r.lm.model.gemm_output_zero_allocator_size = 8
    r.forward()
    for name, seen in r.calls:
        if str(name).startswith("sglang"):
            gemm_out = seen["gemm_output_zero_allocator"]
            assert isinstance(gemm_out, BumpAllocator) and len(gemm_out._buffer) == 8


@pytest.mark.parametrize("requests", [1, 2])
def test_the_launch_finds_the_caches_as_the_step_found_them(
    flash, monkeypatch, requests
):
    r = _checked_step(flash, monkeypatch, requests)
    r.forward()
    calls = dict(r.calls)
    for i in LAUNCHED:
        cache, launch = r.caches[i], r.built._layers[i].ops[r.W]
        # SGLang's layer ran on the caches as they were, wrote the verify scratch
        # and rolled the committed conv state, and the launch found every byte back
        assert _same(calls[f"sglang {i}"]["found"], r.before[i])
        assert _same(launch.found, r.before[i])
        # the step leaves the launch's scratch rows, as an unchecked step would,
        # and the rows of no request and the committed state as they were
        rec, conv = _scratch(i, requests)
        assert torch.equal(cache.intermediate_ssm[:requests], rec * (1 + 1 / 1024))
        assert torch.equal(cache.intermediate_conv_window[0][:requests], conv)
        after = cache.bits()
        assert _same(after[:2], r.before[i][:2])
        assert all(
            torch.equal(now[requests:], was[requests:])
            for now, was in zip(after[2:], r.before[i][2:])
        )


def test_each_layer_is_logged_by_layer_and_by_row_and_judged(
    flash, monkeypatch, caplog
):
    # SGLang's layers 5 and 44 hand on row s of their streams 1 + s times the
    # launch's: far past the two bounds the KDA streams are held to. The launches of
    # layers 1 and 9 write the recurrent state 1 / 64 above SGLang's: past the
    # bound the verify scratch is held to
    far = (1, 9)
    r = _checked_step(flash, monkeypatch, 2, off=(5, 44), far=far)
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    lines, rows = _logged(caplog, LAYER), _logged(caplog, BY_ROW)
    assert sorted(lines) == sorted(rows) == LAUNCHED
    for i in LAUNCHED:
        kind = "dense" if i < 3 else "kda"
        got = {name: v[0] for name, v in lines[i].items()}
        # the verify scratch: the recurrent state 1 / 1024 (1 / 64 in the two layers)
        # above SGLang's, the conv window SGLang's; the committed state as it was
        above = 1 / 64 if i in far else 1 / 1024
        assert got[f"{kind}.inter_rec.rel"] == pytest.approx(above, rel=1e-5)
        assert got[f"{kind}.inter_conv.rel"] == 0
        assert got[f"{kind}.inter_conv.cosine"] == pytest.approx(1, abs=1e-3)
        assert got[f"{kind}.committed.max_abs"] == 0
        # a decode step's state rows are not a verify step's
        assert f"{kind}.conv.rel" not in got and f"{kind}.state.rel" not in got
        if kind == "dense":
            # the launch's MLP output against the stand-in f32 MLP, 1 / 128 above it:
            # 1 / 129 (1 / 128, were the launch's output the reference). The two
            # norms are f32 sums of the squares of many equal values, which round by
            # an amount that depends on the order of summation: hence the tolerance
            assert got["dense.x_vs_fp32.rel"] == pytest.approx(1 / 129, rel=1e-3)
            assert "dense.mlp_in.rel" in got
        by_row = rows[i]
        # what SGLang's layer hands its own write-back at its exit (its FFN output
        # after the ranks' sum, the residual it is written into) is not compared:
        # no module of the layer sees either
        assert not [
            name
            for name in list(got) + list(by_row)
            if name.split(".")[-2] in ("x", "residual")
        ]
        # the launch's FFN input rows (the stand-in: 1 / 128 above them) against the
        # rows SGLang's layer called its MLP with, of every launched layer; these
        # layers' MLP is no MoE: no routing to compare
        fed = r.built._layers[i].module.fed[:12].float()
        mine = fed * (1 + 1 / 128)
        assert got[f"{kind}.mlp_in.rel"] == pytest.approx(
            ((mine - fed).norm() / fed.norm().clamp_min(1e-30)).item(), rel=1e-5
        )
        assert got[f"{kind}.mlp_in.bf16_diff"] == pytest.approx(
            (mine.bfloat16() != fed.bfloat16()).float().mean().item(),
            rel=1e-5,
            abs=1e-9,
        )
        assert len(by_row["mlp_in.rel"]) == len(by_row["mlp_in.bf16_diff"]) == 12
        assert sum(by_row["mlp_in.bf16_diff"]) / 12 == pytest.approx(
            got[f"{kind}.mlp_in.bf16_diff"], rel=1e-4, abs=1e-6
        )
        assert not [name for name in list(got) + list(by_row) if "route" in name]
        # SGLang's layer rolled the committed conv state (the stand-in: plus 1)
        assert by_row["committed_by_sglang.max_abs"] == pytest.approx([1], rel=0.02)
        assert len(by_row["streams.rel"]) == 12
        assert by_row["inter_rec.rel"] == pytest.approx([above] * 12, rel=1e-5)
        assert by_row["inter_conv.rel"] == [0] * 12
        # and by rank (here the ranks' collective holds this rank alone)
        assert by_row["inter_rec.rel_by_rank"] == pytest.approx([above], rel=1e-5)
        assert by_row["inter_conv.rel_by_rank"] == [0]
        if i == 44:
            # the last layer's streams are contracted to one
            assert "stream.rel" not in by_row and "stream.bf16_diff" not in by_row
        else:
            assert len(by_row["stream.rel"]) == len(by_row["stream.cosine"]) == 4
            assert len(by_row["stream.bf16_diff"]) == 4
        if i in (5, 44):
            # the rows part, the later the further; row 0 does not
            assert by_row["streams.rel"][0] == 0
            assert by_row["streams.rel"][1:] == sorted(by_row["streams.rel"][1:])
            assert by_row["streams.rel"][11] > 0.1
            assert got["kda.streams.rel"] > 0.1
            # every value of the other rows is another bf16 value
            assert by_row["streams.bf16_diff"] == [0] + [1] * 11
            assert got["kda.streams.bf16_diff"] == pytest.approx(11 / 12)
            assert i == 44 or by_row["stream.bf16_diff"] == pytest.approx([11 / 12] * 4)
        else:
            assert by_row["streams.rel"] == [0] * 12
            assert by_row["streams.bf16_diff"] == [0] * 12
            assert got[f"{kind}.streams.bf16_diff"] == 0
            # (the cosine of two equal f32 vectors of 200,000 values is 1 to 1e-4)
            assert got[f"{kind}.streams.cosine"] == pytest.approx(1, abs=1e-3)
    # judged: each of the four layers violates the bounds of its values that are
    # past them, in the order of the layers; no other value of the step does, and
    # nothing else of the step is an error. The KDA streams are held to the cosine
    # of every ISA here: gfx942's own bound of them is on the rows a launch routes
    # as SGLang's layer routes its own, and no layer of this step has a router. The
    # whole step's relative distance is logged and has no bound
    bounds = flash.NUMERICS.bounds
    violations = _violations(caplog)
    assert [(what, name, bound) for what, name, _, bound in violations] == [
        ("layer 1", "dense.inter_rec.rel", bounds["dense.inter_rec.rel"]),
        ("layer 5", "kda.streams.cosine", bounds["kda.streams.cosine"]),
        ("layer 9", "kda.inter_rec.rel", bounds["kda.inter_rec.rel"]),
        ("layer 44", "kda.streams.cosine", bounds["kda.streams.cosine"]),
    ]
    values = [value for _, _, value, _ in violations]
    assert values[0] == pytest.approx(1 / 64, rel=1e-5)
    assert values[2] == pytest.approx(1 / 64, rel=1e-5)
    cosine = bounds["kda.streams.cosine"]
    assert values[1] == lines[5]["kda.streams.cosine"][0] < cosine
    assert values[3] == lines[44]["kda.streams.cosine"][0] < cosine
    assert "kda.streams.rel" not in bounds
    assert lines[5]["kda.streams.rel"][0] > 0.1
    assert lines[44]["kda.streams.rel"][0] > 0.1
    assert not [i for i in lines if "kda.streams_same_route.rel" in lines[i]]
    errors = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
    assert len(errors) == 4 and all(re.match(VIOLATION, m) for m in errors)


def test_a_step_inside_its_bounds_has_no_violation(flash, monkeypatch, caplog):
    r = _checked_step(flash, monkeypatch, 2)
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    lines = _logged(caplog, LAYER)
    assert sorted(lines) == LAUNCHED
    # the values of the step that have a bound: what a verify step's launch writes
    # (the streams, the verify scratch), what it must leave (the committed state)
    # and a dense layer's MLP; each is inside its bound. No layer of this step has
    # a router, so the KDA streams have their cosine alone: gfx942's own bound of
    # them is on the rows routed as SGLang's layer routes its own (the step of
    # ``test_a_moe_layer_s_routing_is_logged_by_layer_and_by_row`` has that value)
    bounds = flash.NUMERICS.bounds
    judged = {name for line in lines.values() for name in line if name in bounds}
    assert judged == {
        "dense.streams.rel",
        "dense.inter_rec.rel",
        "dense.inter_conv.rel",
        "dense.committed.max_abs",
        "dense.x_vs_fp32.rel",
        "dense.mlp_in.rel",
        "kda.streams.cosine",
        "kda.mlp_in.rel",
        "kda.inter_rec.rel",
        "kda.inter_conv.rel",
        "kda.committed.max_abs",
    }
    assert _violations(caplog) == []
    assert not [rec for rec in caplog.records if rec.levelname == "ERROR"]


def test_the_verify_scratch_is_judged_on_every_rank_s_heads(flash, monkeypatch, caplog):
    # a rank's verify scratch holds the KDA heads that rank holds, so rank 0 reports
    # the worst of the group's four ranks. Rank 2's recurrent state is four times as
    # far from SGLang's as the others': 1 / 256, past the scratch's bound, where
    # rank 0's own (1 / 1024) is inside it
    r = _checked_step(flash, monkeypatch, 2, others=(1, 4, 1))
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    lines, rows = _logged(caplog, LAYER), _logged(caplog, BY_ROW)
    assert sorted(lines) == sorted(rows) == LAUNCHED
    by_rank = [1 / 1024, 1 / 1024, 1 / 256, 1 / 1024]
    want = []
    for i in LAUNCHED:
        kind = "dense" if i < 3 else "kda"
        # the layer's line holds the worst of the ranks
        assert lines[i][f"{kind}.inter_rec.rel"] == pytest.approx([1 / 256], rel=1e-5)
        assert lines[i][f"{kind}.inter_conv.rel"] == [0]
        # by row: a row's largest over the ranks, then each rank's over the rows
        by_row = rows[i]
        assert by_row["inter_rec.rel"] == pytest.approx([1 / 256] * 12, rel=1e-5)
        assert by_row["inter_rec.rel_by_rank"] == pytest.approx(by_rank, rel=1e-5)
        assert by_row["inter_conv.rel"] == [0] * 12
        assert by_row["inter_conv.rel_by_rank"] == [0] * 4
        want.append((f"layer {i}", f"{kind}.inter_rec.rel"))
    # the worst is what is judged: each launched layer's is past its bound, and its
    # violation names the value of the layer's line; nothing else is an error
    violations = _violations(caplog)
    assert [(what, name) for what, name, _, _ in violations] == want
    for what, name, value, bound in violations:
        assert value == lines[int(what.split()[1])][name][0] > bound
    errors = [rec for rec in caplog.records if rec.levelname == "ERROR"]
    assert len(errors) == len(LAUNCHED)
    # the ranks met once a layer
    assert len(r.gathered) == len(LAUNCHED)


def test_a_rank_that_reports_nothing_still_compares_its_scratch(
    flash, monkeypatch, caplog
):
    # every rank of the group brings its own distances to the scratch's collective,
    # a layer; rank 0 alone writes the lines
    r = _checked_step(flash, monkeypatch, 1, rank=2)
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    assert len(r.gathered) == len(LAUNCHED)
    for mine in r.gathered:
        # the recurrent state and the conv window, each: cosine, rel, max_abs, then
        # a rel a row of the step. This rank's launch writes the recurrent state
        # 1 / 1024 above SGLang's and the conv window SGLang's
        assert mine.shape == (2, 3 + 6)
        assert mine[0, 1].item() == pytest.approx(1 / 1024, rel=1e-5)
        assert mine[0, 3:].tolist() == pytest.approx([1 / 1024] * 6, rel=1e-5)
        assert mine[1, 1:].tolist() == [0] * 8
    assert not [m for m in caplog.messages if m.startswith("monokernel check")]


def test_a_rank_whose_scratch_could_not_be_compared_is_the_worst(
    flash, monkeypatch, caplog
):
    # one rank's distances are not numbers: the layer's are not numbers either, which
    # is past their bounds, and the line by row shows which rank it is
    r = _checked_step(flash, monkeypatch, 1, others=(1, float("nan"), 1))
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    lines, rows = _logged(caplog, LAYER), _logged(caplog, BY_ROW)
    want = []
    for i in LAUNCHED:
        kind = "dense" if i < 3 else "kda"
        for name in ("inter_rec", "inter_conv"):
            assert math.isnan(lines[i][f"{kind}.{name}.rel"][0])
            assert all(math.isnan(v) for v in rows[i][f"{name}.rel"])
            by_rank = rows[i][f"{name}.rel_by_rank"]
            assert [math.isnan(v) for v in by_rank] == [False, False, True, False]
            want.append((f"layer {i}", f"{kind}.{name}.rel"))
    violations = _violations(caplog)
    assert [(what, name) for what, name, _, _ in violations] == want
    assert all(math.isnan(value) for _, _, value, _ in violations)


def test_the_worst_of_the_ranks_values(flash):
    check = importlib.import_module(f"{PACKAGE}.check")
    # of a distance the largest, of a cosine the smallest
    assert check._worst([0.25, 1.5, 0.5]) == 1.5
    assert check._worst([0.99, 0.5, 0.75], least=True) == 0.5
    assert check._worst([float("inf"), 1.0]) == float("inf")
    # a rank whose value is not a number is the worst, either way
    assert math.isnan(check._worst([0.25, float("nan"), 0.5]))
    assert math.isnan(check._worst([0.99, float("nan")], least=True))


def test_the_ranks_values_are_gathered_over_the_tp_group(flash, monkeypatch):
    # the collective itself, with torch's all-gather a stand-in: a part a rank of the
    # TP group, gathered over the group's device group, stacked in the ranks' order
    import sglang.srt.runtime_context as runtime_context

    check = importlib.import_module(f"{PACKAGE}.check")
    asked = []

    def all_gather(parts, mine, group=None):
        asked.append((len(parts), group))
        for rank, part in enumerate(parts):
            part.copy_(mine + rank)

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather, raising=False)
    group = SimpleNamespace(device_group="the TP group's device group")
    monkeypatch.setattr(
        runtime_context,
        "get_parallel",
        lambda: SimpleNamespace(tp_size=4, tp_group=group),
    )
    got = check._gather(torch.tensor([[1.0, 2.0]]))
    assert got.shape == (4, 1, 2)
    assert got[:, 0, 0].tolist() == [1, 2, 3, 4]
    assert got[:, 0, 1].tolist() == [2, 3, 4, 5]
    assert asked == [(4, "the TP group's device group")]


def test_what_a_verify_step_s_own_outputs_are_held_to(flash):
    # the verify scratch to the bounds of the dense launches' state on decode steps;
    # the committed state to none, and so what a row of the launch's own FFN input
    # rows leaves out of the router's 8 experts that one bf16 step of one logit does
    # not explain; the most a row leaves out is reported and has no bound
    bounds = flash.NUMERICS.bounds
    for kind in ("kda", "dense"):
        assert bounds[f"{kind}.inter_rec.rel"] == bounds["dense.state.rel"]
        assert bounds[f"{kind}.inter_conv.rel"] == bounds["dense.conv.rel"]
        assert bounds[f"{kind}.committed.max_abs"] == 0
    assert bounds["kda.route_same_input_unexplained.max_abs"] == 0
    assert "kda.route_same_input_missed.max_abs" not in bounds
    # the streams a KDA launch writes, on the rows it routes as SGLang's layer
    # routes its own, and the FFN input rows it routes: bounds of gfx942's own
    # (``gfx942/admission.py``), in the spec's table with the others. The whole
    # step's relative distance of the streams has none
    own = flash.admission.BOUNDS
    assert set(own) == {"kda.streams_same_route.rel", "kda.mlp_in.rel"}
    assert {name: bounds[name] for name in own} == own
    assert "kda.streams.rel" not in bounds
    assert all(0 < bound < 1 for bound in own.values()), own


def test_a_value_past_its_bound_is_a_violation(flash, caplog):
    # gfx942's values are judged against the spec's bounds, as gfx950's are
    check = importlib.import_module(f"{PACKAGE}.check")
    bounds = flash.NUMERICS.bounds
    kda, dense = "layer 4 (kda, 6 rows, positions 34..39)", "layer 1 (dense, 12 rows)"
    at_bound = (
        "streams.cosine",
        "streams_same_route.rel",
        "mlp_in.rel",
        "inter_rec.rel",
        "inter_conv.rel",
        "committed.max_abs",
        "route_same_input_unexplained.max_abs",
    )
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        # a value at its bound is inside it
        check._report(kda, {f"kda.{name}": bounds[f"kda.{name}"] for name in at_bound})
        check._report(dense, {"dense.committed.max_abs": 0.0, "dense.mlp_in.rel": 0.0})
        check._report("tail (6 rows)", {"head.logits.rel": bounds["head.logits.rel"]})
    assert len(caplog.messages) == 3 and _violations(caplog) == []
    caplog.clear()
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        check._report(
            kda,
            {
                "kda.streams.cosine": 0.94,
                "kda.inter_rec.rel": 0.0036,
                "kda.inter_conv.rel": 0.0031,
                # the committed state differs in a bit only (``_moved``)
                "kda.committed.max_abs": float("inf"),
                # one of the router's 8 experts left out of a row, which no bf16 step
                # of a logit explains
                "kda.route_same_input_unexplained.max_abs": 1.0,
                # gfx942's own bounds of a KDA launch
                "kda.streams_same_route.rel": 0.5,
                "kda.mlp_in.rel": 0.05,
                # values without a bound: logged only
                "kda.streams.rel": 0.5,
                "kda.streams.max_abs": 3.0,
                "kda.route.differ": 1.0,
                "kda.route_same_input_missed.max_abs": 1.0,
            },
        )
        check._report(
            dense,
            {"dense.committed.max_abs": 1e-9, "dense.inter_rec.rel": float("nan")},
        )
        check._report("tail (6 rows)", {"head.logits_vs_fp32.rel": 0.07})

    def said(what, name, value, bound):
        return f"monokernel check violation: {what} {name} = {value}, bound {bound}"

    violations = [m for m in caplog.messages if "violation" in m]
    assert sorted(violations) == sorted(
        [
            said("layer 4", "kda.streams.cosine", "0.94", "0.95"),
            said("layer 4", "kda.inter_rec.rel", "0.0036", "0.0035"),
            said("layer 4", "kda.inter_conv.rel", "0.0031", "0.003"),
            said("layer 4", "kda.committed.max_abs", "inf", "0"),
            said("layer 4", "kda.route_same_input_unexplained.max_abs", "1", "0"),
            said(
                "layer 4",
                "kda.streams_same_route.rel",
                "0.5",
                f"{bounds['kda.streams_same_route.rel']:g}",
            ),
            said("layer 4", "kda.mlp_in.rel", "0.05", f"{bounds['kda.mlp_in.rel']:g}"),
            said("layer 1", "dense.committed.max_abs", "1e-09", "0"),
            said("layer 1", "dense.inter_rec.rel", "nan", "0.0035"),
            said("tail", "head.logits_vs_fp32.rel", "0.07", "0.06"),
        ]
    )
    # each violation is an error, and the three lines of values are logged as before
    errors = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
    assert sorted(errors) == sorted(violations)
    assert len(caplog.messages) == 3 + len(violations)


def test_a_committed_state_the_launch_moved_is_an_error(flash, monkeypatch, caplog):
    r = _checked_step(flash, monkeypatch, 1, moves=(8,))
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    errors = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
    moved = (
        "monokernel check: layer 8: the launch changed the committed KDA state in a "
        "verify step (max_abs 1)"
    )
    # and rank 0's value of it is past its bound, which is 0
    judged = "monokernel check violation: layer 8 kda.committed.max_abs = 1, bound 0"
    assert errors == [moved, judged]
    # the check leaves what the launch did
    assert not _same(r.caches[8].bits()[1:2], r.before[8][1:2])
    assert _logged(caplog, LAYER)[8]["kda.committed.max_abs"] == [1]


def test_the_share_of_values_that_differ_as_bf16(flash):
    check = importlib.import_module(f"{PACKAGE}.check")
    a = torch.tensor([[1.0, 1.0], [2.0, 3.0]])
    # below bf16's step at 1 (2 ** -7); one step; the same; another value
    b = a + torch.tensor([[1e-4, 2.0**-7], [0.0, 0.5]])
    assert check._bf16_differ(a, b) == [0.5]
    assert check._bf16_differ(a, b, 2) == [0.5, 0.5]
    assert check._bf16_differ(a.bfloat16(), a) == [0.0]
    assert check._bf16_differ(a[:, :0], b[:, :0], 2) == [0.0, 0.0]


def test_a_decode_step_s_line_has_no_share_of_bf16_values(flash, monkeypatch, caplog):
    # the share of values that differ as bf16 is a verify step's: a decode step's
    # line, the other ISA's, names the streams' three distances as it did
    import sglang.srt.runtime_context as runtime_context

    check = importlib.import_module(f"{PACKAGE}.check")
    monkeypatch.setattr(
        runtime_context, "get_parallel", lambda: SimpleNamespace(tp_rank=0)
    )
    monkeypatch.setattr(check, "_regions", lambda *args: {})
    # (a stand-in layer: no module, no state rows to compare)
    L = SimpleNamespace(i=4, kind="kda", kda=False, module=None)
    streams = torch.arange(8.0).view(2, 4)
    ref, positions = {"streams": streams + 1}, torch.tensor([5, 6])
    names = {}
    for verify in (1, 2):
        caplog.clear()
        with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
            check.compare(L, ref, streams, None, positions, None, 2, None, verify)
        names[verify] = list(_logged(caplog, LAYER)[4])
    distances = ["kda.streams.cosine", "kda.streams.rel", "kda.streams.max_abs"]
    assert names[1] == distances
    assert names[2] == distances + ["kda.streams.bf16_diff"]


def test_a_committed_state_is_held_to_the_bit(flash):
    check = importlib.import_module(f"{PACKAGE}.check")
    state = torch.zeros(4, 2)
    held = [(state, torch.tensor([1, 3]), state[[1, 3]].clone())]
    assert check._moved(held) == 0
    state[3, 1] = -0.0  # the same value, another bit
    assert check._moved(held) == float("inf")
    state[1, 0] = 0.25
    assert check._moved(held) == 0.25
    state[0] = 7  # a row of another request
    assert check._moved(held) == 0.25


def _shuffled(w: torch.Tensor) -> torch.Tensor:
    """AITER's (16, 16) layout of a row-major FP8 weight [n, k]: tile t of 16 rows,
    then the k // 32 chunks of 32 columns in two halves, rows inside columns."""
    n, k = w.shape
    b = w.view(torch.uint8).reshape(n // 16, 16, k // 32, 2, 16)
    return b.permute(0, 2, 3, 1, 4).reshape(n, k).view(w.dtype)


def test_the_f32_mlp_reads_its_fp8_weights_as_gfx942_holds_them(flash):
    check = importlib.import_module(f"{PACKAGE}.check")
    FNUZ, OCP = torch.float8_e4m3fnuz, torch.float8_e4m3fn
    g = torch.Generator().manual_seed(0)
    w = torch.randn(256, 384, generator=g)
    # one scale a 128 x 128 block, as SGLang holds them for FNUZ bytes: a byte
    # stands for half its E4M3FN value, the scale is twice the checkpoint's
    scale = 2 * w.reshape(2, 128, 3, 128).abs().amax(dim=(1, 3)) / 448
    wide = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    q = (w / wide).to(FNUZ)
    got = check._dequant(q, scale, False)
    assert torch.equal(got, q.float() * wide)
    assert ((got - w).norm() / w.norm()).item() < 0.04
    # AITER's shuffled layout holds the same weight
    assert torch.equal(check._dequant(_shuffled(q), scale, True), got)
    # the bytes read as E4M3FN would be twice the weight
    as_ocp = q.view(torch.uint8).view(OCP).float() * wide
    assert ((as_ocp - 2 * w).norm() / w.norm()).item() < 0.08


def test_the_shuffled_layout_is_aiter_s(flash):
    shuffle = pytest.importorskip("aiter.ops.shuffle")
    check = importlib.import_module(f"{PACKAGE}.check")
    g = torch.Generator().manual_seed(1)
    q = torch.randint(0, 127, (128, 256), generator=g, dtype=torch.uint8)
    q = q.view(torch.float8_e4m3fnuz)
    packed = shuffle.shuffle_weight(q, (16, 16))
    assert torch.equal(packed.view(torch.uint8), _shuffled(q).view(torch.uint8))
    assert torch.equal(check._dequant(packed, torch.ones(1, 2), True), q.float())


def _logits(ids):
    """Router logits [rows, 288] that pick ``ids`` of each row in their order: 4, 3.5
    .. 0.5 for the 8 picks, 0 for expert 250 + row (the 9th), -20 for the rest. With
    a selection bias of 0 a row's 8th key is sigmoid(0.5), its 9th sigmoid(0)."""
    rows = ids.shape[0]
    logits = torch.full((rows, 288), -20.0)
    logits.scatter_(1, ids.long(), torch.arange(4.0, 0.0, -0.5).repeat(rows, 1))
    logits[torch.arange(rows), 250 + torch.arange(rows)] = 0.0
    return logits.bfloat16()


GAP89 = (torch.sigmoid(torch.tensor(0.5)) - 0.5).item()
# the two bf16 values next below 0.5, the logit of a row's 8th pick
ONE_BELOW, TWO_BELOW = 0.5 - 2.0**-9, 0.5 - 2.0**-8
# a step of f32 at a key between 1 / 2 and 1, where the stand-ins' boundary keys
# lie, and the eps the check holds such keys to the router's picks with, as it
# prints it
KEY_STEP = 2.0**-24
EPS = f"{4 * KEY_STEP:.9g}"
# what the check says where a row leaves out an expert and whether one bf16 step of
# a logit explains it cannot be told
UNTOLD = (
    "monokernel check: layer 8: a row leaves out one of the 8 experts SGLang's "
    "router picks for the launch's FFN input rows, and whether one bf16 step of a "
    "logit explains it is not told (route_same_input_unexplained): "
)
NO_LOGITS = UNTOLD + "the router returned no logits"
# the three ways the line of a row that leaves one out ends
WITHIN = ": within one bf16 step of a logit"
NOT_WITHIN = ": not within one bf16 step of a logit"
NOT_TOLD = ": whether within one bf16 step of a logit is not told"
# what such a line says in the place of a step where the two experts' keys are equal
EQUAL_KEYS = (
    "the two keys are equal as they are: another order of equal keys, not a step; "
)


def _key(logit: float) -> float:
    """An expert's key of ``logit`` at a selection bias of 0: its sigmoid, in f32."""
    return torch.sigmoid(torch.tensor(logit)).item()


def _placed(excursion: float = 0.0) -> str:
    """What the line of a row that leaves one out says of the step's keys against
    the router's picks, before its verdict: how far a key the router left out lies
    above one it picked (0: the keys are in the order of its picks), beside eps."""
    return f"the keys place the router's 8 within {excursion:.9g} (eps {EPS})"


def _misordered(row: int, excursion: float) -> str:
    """The check's line where the keys of ``row`` are not in the order of the
    router's picks, by ``excursion``: no row's step is told then."""
    return (
        f"{UNTOLD}the router's 8 experts of row {row} are not the row's 8 largest "
        f"keys: one it left out lies {excursion:.9g} above one it picked (eps {EPS})"
    )


# as a row's line has it where the step's keys are in the order of the router's picks
PLACED = "; " + _placed()


class _TopK(torch.nn.Module):
    """SGLang's MoE top-k: the experts of each row, their route weights and the
    logits it routed."""

    def __init__(self, ids, weights, packed=False):
        super().__init__()
        self.ids, self.weights, self.packed = ids, weights, packed
        self.logits = None if packed else _logits(ids)
        self.topk_config, self.waterfill_balancer = SimpleNamespace(), None

    def forward(self, hidden_states, router_logits, **kwargs):
        if self.packed:
            return SimpleNamespace(packed_ids=self.ids)
        n = hidden_states.shape[0]
        return SimpleNamespace(
            topk_weights=self.weights[:n],
            topk_ids=self.ids[:n],
            router_logits=self.logits[:n],
        )


class _MoE(torch.nn.Module):
    """SGLang's MoE as a layer calls it: its router's top-k (with ``called_with``,
    as a hash-routed MoE passes ids), then the experts (here: the rows as they came).
    It reuses what its top-k returned as storage. Its routing alone, as its forward
    calls it (``gate_and_topk``): for rows that are not its own it gives ``again``
    (ids, route weights and, as a third, the logits it routed or None for none; of
    two, the logits are the ones that pick the ids), and keeps how it was asked."""

    def __init__(self, ids, weights, packed=False, again=None, called_with=None):
        super().__init__()
        self.topk = _TopK(ids, weights, packed)
        self.gate = SimpleNamespace(e_score_correction_bias=torch.zeros(288))
        self.again, self.called_with, self.asked = again, called_with or {}, []

    def forward(self, hidden_states):
        out = self.topk(hidden_states, None, **self.called_with)
        if not self.topk.packed:
            out.topk_ids.fill_(-1)
            out.topk_weights.fill_(float("nan"))
            out.router_logits.fill_(float("nan"))
        return hidden_states

    def gate_and_topk(
        self, hidden_states, gemm_output_zero_allocator, input_ids_global, use_vision
    ):
        self.asked.append(
            dict(
                rows=hidden_states.clone(),
                rest=(gemm_output_zero_allocator, input_ids_global, use_vision),
                hooks=len(self.topk._forward_hooks) + len(self._forward_pre_hooks),
            )
        )
        ids, weights, *logits = self.again
        n = hidden_states.shape[0]
        logits = logits[0] if logits else _logits(ids)
        routed = None if logits is None else logits[:n]
        return SimpleNamespace(
            topk_weights=weights[:n], topk_ids=ids[:n], router_logits=routed
        )


def _routing():
    """SGLang's picks of twelve rows (row s: experts s, s + 10 .. s + 70, route
    weights 8 .. 1 over 36, times 2.5) and a launch's: the same experts in the other
    order, but row 3 with expert 200 for SGLang's last and row 7 with 201 and 202 for
    its first two."""
    ids = torch.arange(12).view(-1, 1) + 10 * torch.arange(8).view(1, -1)
    weights = (torch.arange(8, 0, -1) / 36 * 2.5).repeat(12, 1)
    mine, w_mine = ids.flip(1).clone(), weights.flip(1).clone()
    mine[3, 0] = 200
    mine[7, 6], mine[7, 7] = 201, 202
    return (ids.int(), weights), (mine.int(), w_mine)


def _no_recorder(monkeypatch, enabled=False):
    """SGLang's own answer to "would a second call be counted": the expert
    distribution recorder's hooks are off (or on)."""
    import sglang.srt.layers.moe.topk as sglang_topk

    monkeypatch.setattr(
        sglang_topk, "select_experts_hooks_enabled", lambda topk_config: enabled
    )


def test_a_moe_layer_s_routing_is_logged_by_layer_and_by_row(
    flash, monkeypatch, caplog
):
    r = _checked_step(flash, monkeypatch, 2)
    theirs, mine = _routing()
    # what SGLang's router gives for the LAUNCH's FFN input rows: the launch's own
    # picks, but in row 5 expert 203 for the launch's third
    again = (mine[0].clone(), mine[1].clone())
    again[0][5, 2] = 203
    mlp = _MoE(theirs[0].clone(), theirs[1].clone(), again=again)
    r.built._layers[8].module.mlp = mlp
    _no_recorder(monkeypatch)
    monkeypatch.setattr(r.check, "_NOT_AGAIN", set())
    asked = []

    def moe_slots(L, W, S):
        asked.append((L.i, W, S))
        return mine

    monkeypatch.setattr(r.check, "moe_slots", moe_slots)
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    # the launch's slots are read of the one layer whose MLP has a top-k
    assert asked == [(8, r.built._layers[8].ops[r.W].out[0].shape[0], 12)]
    lines, rows = _logged(caplog, LAYER), _logged(caplog, BY_ROW)
    got = {name: v[0] for name, v in lines[8].items()}
    # two rows of twelve are routed to other experts; the other ten to SGLang's,
    # in another order, with SGLang's route weights
    # (a logged value has six digits)
    assert got["kda.route.differ"] == pytest.approx(2 / 12, rel=1e-5)
    assert got["kda.route.rel"] == 0 and got["kda.route.max_abs"] == 0
    assert rows[8]["route.missed"] == [0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0]
    # with the routing comes the distance of the written streams on the ten rows
    # routed as SGLang's layer routed them, which gfx942 holds to a bound of its
    # own (here the launch wrote them as SGLang's layer did). These are the values
    # of a MoE layer's line that have a bound
    assert got["kda.streams_same_route.rel"] == 0
    bounds = flash.NUMERICS.bounds
    assert {name for name in got if name in bounds} == {
        "kda.streams.cosine",
        "kda.streams_same_route.rel",
        "kda.mlp_in.rel",
        "kda.inter_rec.rel",
        "kda.inter_conv.rel",
        "kda.committed.max_abs",
        "kda.route_same_input_unexplained.max_abs",
    }
    share = rows[8]["route.missed_weight"]
    assert share[3] == pytest.approx(1 / 36, rel=1e-5)
    assert share[7] == pytest.approx(15 / 36, rel=1e-5)
    assert [v for i, v in enumerate(share) if i not in (3, 7)] == [0] * 10
    # what SGLang's top-k returned was copied when it returned it (the MoE has
    # overwritten it since), and the hooks are gone
    assert not r.built._layers[8].module.mlp.topk._forward_hooks
    assert not r.built._layers[8].module.mlp._forward_pre_hooks
    assert "kda.mlp_in.rel" in got and len(rows[8]["mlp_in.rel"]) == 12
    # no other layer has a routing line, nor the streams of rows routed alike
    assert not [i for i in LAUNCHED if i != 8 and "kda.route.differ" in lines[i]]
    assert not [
        i for i in LAUNCHED if i != 8 and "kda.streams_same_route.rel" in lines[i]
    ]
    # the 8th and the 9th key of each row SGLang's layer routed (its own logits, as
    # they were when its top-k returned them: the MoE has overwritten them since)
    assert rows[8]["route.gap89"] == pytest.approx([GAP89] * 12, rel=1e-4)
    # SGLang's router was asked once more, for the launch's FFN input rows (the
    # stand-in: 1 / 128 above the rows SGLang's layer called its MoE with), as the
    # forward calls it for a text step, with the check's hooks off
    assert len(mlp.asked) == 1
    fed = r.built._layers[8].module.fed[:12] * (1 + 1 / 128)
    assert torch.equal(mlp.asked[0]["rows"], fed)
    assert mlp.asked[0]["rest"] == (None, None, False) and mlp.asked[0]["hooks"] == 0
    # on its own rows the launch routes as that router does in eleven rows of twelve
    assert got["kda.route_same_input.differ"] == pytest.approx(1 / 12, rel=1e-5)
    assert got["kda.route_same_input.rel"] == 0
    # the other row leaves out one of the router's 8 experts, its third, for one far
    # below its 9th: no bf16 step of a logit explains that, so the value that is
    # judged is 1 as well, the step's one value past its bound, which is none, and
    # its one error
    assert got["kda.route_same_input_missed.max_abs"] == 1
    assert got["kda.route_same_input_unexplained.max_abs"] == 1
    errors = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
    assert errors == [
        "monokernel check violation: layer 8 "
        "kda.route_same_input_unexplained.max_abs = 1, bound 0"
    ]
    assert rows[8]["route_same_input.missed"] == [0] * 5 + [1] + [0] * 6
    # and by rank (here the ranks' collective holds this rank alone, with its two
    # numbers: the most a row of its step leaves out, and the most one that no such
    # step explains)
    assert rows[8]["route_same_input.missed_by_rank"] == [1]
    assert rows[8]["route_same_input.unexplained_by_rank"] == [1]
    assert [mine.tolist() for mine in r.routed] == [[1.0, 1.0]]
    share = rows[8]["route_same_input.missed_weight"]
    assert share[5] == pytest.approx(3 / 36, rel=1e-5) and sum(share) == share[5]
    assert rows[8]["route_same_input.gap89"] == pytest.approx([GAP89] * 12, rel=1e-4)
    # the row that parts is printed with both sets and the two keys at its boundary;
    # then the nearer of the two steps, the key of the expert it leaves out with
    # its logit one bf16 value down beside the key of the one it takes (neither is
    # at the boundary), where the keys place the router's picks, and the verdict
    said = [m for m in caplog.messages if m.startswith("monokernel check layer 8 row")]
    assert len(said) == 1
    assert said[0].startswith(
        "monokernel check layer 8 row 5: on its own FFN input the launch routes to "
        f"{sorted(mine[0][5].tolist())}, SGLang's router to "
        f"{sorted(again[0][5].tolist())}; SGLang's keys at the boundary: 8th 0.62245"
    )
    boundary = f"(expert {int(again[0][5, 7])}), 9th 0.5 (expert 255); "
    step = "expert 203's key with its logit the next bf16 value down is 0.9518"
    assert boundary + step in said[0]
    assert ", not the 9th's but expert 55's 2.0611" in said[0]
    assert said[0].endswith(PLACED + NOT_WITHIN)


@pytest.mark.parametrize(
    "why",
    [
        "the layer called its top-k with input_ids",
        "a waterfill balancer expands the picks",
        "the expert distribution recorder would count the rows twice",
    ],
)
def test_sglang_s_router_is_not_asked_again_where_that_is_not_its_own_call(
    flash, monkeypatch, caplog, why
):
    r = _checked_step(flash, monkeypatch, 1)
    theirs, mine = _routing()
    mlp = _MoE(
        theirs[0].clone(),
        theirs[1].clone(),
        again=(mine[0], mine[1]),
        called_with={"input_ids": torch.zeros(6)} if "input_ids" in why else None,
    )
    if "waterfill" in why:
        mlp.topk.waterfill_balancer = object()
    r.built._layers[8].module.mlp = mlp
    _no_recorder(monkeypatch, enabled="recorder" in why)
    monkeypatch.setattr(r.check, "_NOT_AGAIN", set())
    monkeypatch.setattr(
        r.check, "moe_slots", lambda L, W, S: (mine[0][:S], mine[1][:S])
    )
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    lines, rows = _logged(caplog, LAYER), _logged(caplog, BY_ROW)
    # the layer's own picks are compared as before; its router is not asked again
    assert "kda.route.differ" in lines[8] and "route.missed" in rows[8]
    assert mlp.asked == []
    # so the value that is judged of that comparison is not a number, which is past
    # its bound: the bound is not skipped in silence. Nothing else of it is there but
    # the most a row leaves out, no number either, and the rank that brought none
    same_input = [n for n in list(lines[8]) + list(rows[8]) if "route_same_input" in n]
    assert same_input == [
        "kda.route_same_input_missed.max_abs",
        "kda.route_same_input_unexplained.max_abs",
        "route_same_input.missed_by_rank",
        "route_same_input.unexplained_by_rank",
    ]
    assert all(math.isnan(lines[8][name][0]) for name in same_input[:2])
    assert all(math.isnan(rows[8][name][0]) for name in same_input[2:])
    errors = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
    assert errors == [
        "monokernel check violation: layer 8 "
        "kda.route_same_input_unexplained.max_abs = nan, bound 0"
    ]
    # and why is said, once
    said = [m for m in caplog.messages if m.startswith("monokernel check: ")]
    assert said == [
        "monokernel check: SGLang's router is not run on the launch's FFN input "
        f"rows (route_same_input): {why}"
    ]


def test_a_router_that_raises_when_asked_again_is_an_error_of_its_own(
    flash, monkeypatch, caplog
):
    r = _checked_step(flash, monkeypatch, 2)
    theirs, mine = _routing()
    mlp = _MoE(theirs[0].clone(), theirs[1].clone())

    def gate_and_topk(*args):
        raise RuntimeError("no such kernel for 12 rows")

    mlp.gate_and_topk = gate_and_topk
    for i in (8, 9):
        r.built._layers[i].module.mlp = mlp if i == 8 else _MoE(theirs[0], theirs[1])
        r.built._layers[i].module.mlp.gate_and_topk = gate_and_topk
    _no_recorder(monkeypatch)
    monkeypatch.setattr(r.check, "_NOT_AGAIN", set())
    monkeypatch.setattr(r.check, "moe_slots", lambda L, W, S: mine)
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    lines, rows = _logged(caplog, LAYER), _logged(caplog, BY_ROW)
    # both layers' other values are there; of the comparison only the most a row
    # leaves out and the value that is judged, which are not numbers. The error is
    # said of each layer, and each layer's judged value is past its bound
    want = []
    for i in (8, 9):
        assert "kda.route.differ" in lines[i] and "kda.streams.rel" in lines[i]
        same_input = [n for n in list(lines[i]) + list(rows[i]) if "same_input" in n]
        assert same_input == [
            "kda.route_same_input_missed.max_abs",
            "kda.route_same_input_unexplained.max_abs",
            "route_same_input.missed_by_rank",
            "route_same_input.unexplained_by_rank",
        ]
        assert math.isnan(lines[i]["kda.route_same_input_missed.max_abs"][0])
        assert math.isnan(lines[i]["kda.route_same_input_unexplained.max_abs"][0])
        want += [
            f"monokernel check: layer {i}: SGLang's router could not be run on the "
            "launch's FFN input rows (route_same_input): its call raised "
            "RuntimeError: no such kernel for 12 rows",
            f"monokernel check violation: layer {i} "
            "kda.route_same_input_unexplained.max_abs = nan, bound 0",
        ]
    errors = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
    assert errors == want


def test_a_top_k_that_returns_no_ids_is_not_compared(flash, monkeypatch, caplog):
    r = _checked_step(flash, monkeypatch, 1)
    theirs, _ = _routing()
    r.built._layers[8].module.mlp = _MoE(theirs[0], theirs[1], packed=True)
    monkeypatch.setattr(r.check, "moe_slots", lambda L, W, S: pytest.fail("not read"))
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    # no routing is compared, which is said; the one value of it that has a bound is
    # not a number, past that bound, and neither is the most a row leaves out
    line = _logged(caplog, LAYER)[8]
    reported = "kda.route_same_input_missed.max_abs"
    judged = "kda.route_same_input_unexplained.max_abs"
    assert [name for name in line if "route" in name] == [reported, judged]
    assert math.isnan(line[reported][0]) and math.isnan(line[judged][0])
    by_row = _logged(caplog, BY_ROW)[8]
    by_rank = [
        "route_same_input.missed_by_rank",
        "route_same_input.unexplained_by_rank",
    ]
    assert [name for name in by_row if "route" in name] == by_rank
    assert all(math.isnan(by_row[name][0]) for name in by_rank)
    errors = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
    assert errors == [
        "monokernel check: layer 8: SGLang's layer left no picks of its top-k (no "
        "hook on it, no call of it, or a call that returned none): the launch's "
        "routing is not compared",
        f"monokernel check violation: layer 8 {judged} = nan, bound 0",
    ]


def test_a_routing_whose_ffn_input_rows_were_not_seen_is_not_judged_in_silence(
    flash, monkeypatch, caplog
):
    # the layer's own picks came back, the rows its MoE was called with did not: the
    # picks are compared, the router is not asked for the launch's rows, and the
    # value that is judged of that comparison is not a number
    import sglang.srt.runtime_context as runtime_context

    check = importlib.import_module(f"{PACKAGE}.check")
    monkeypatch.setattr(
        runtime_context, "get_parallel", lambda: SimpleNamespace(tp_rank=0)
    )
    monkeypatch.setattr(check, "_regions", lambda *args: {})
    # (the ranks' collective: this rank alone)
    monkeypatch.setattr(check, "_gather", lambda mine: mine[None])
    theirs, mine = _routing()
    monkeypatch.setattr(check, "moe_slots", lambda L, W, S: mine)
    # (a stand-in layer whose MoE has a router; no state rows to compare)
    module = SimpleNamespace(mlp=SimpleNamespace(topk=object()))
    L = SimpleNamespace(i=8, kind="kda", kda=False, module=module)
    streams = torch.arange(48.0).view(12, 4)
    ref = {"streams": streams + 1, "route": theirs}
    out, positions = (torch.zeros(12, 1),), torch.arange(12)
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        check.compare(L, ref, streams, out, positions, None, 12, None, 6)
    line = _logged(caplog, LAYER)[8]
    judged = "kda.route_same_input_unexplained.max_abs"
    assert "kda.route.differ" in line and math.isnan(line[judged][0])
    # the layer's own picks came back, so the rows routed alike are known and their
    # streams are judged as on any step; row 0 is one, 2 / sqrt(30) from SGLang's
    alike = "kda.streams_same_route.rel"
    errors = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
    assert errors == [
        "monokernel check: layer 8: the FFN input rows of SGLang's layer were not "
        "seen: its router is not asked for the launch's rows",
        f"monokernel check violation: layer 8 {judged} = nan, bound 0",
        f"monokernel check violation: layer 8 {alike} = 0.365148, "
        f"bound {flash.NUMERICS.bounds[alike]:g}",
    ]


def _routed_as_the_router_routes(flash, monkeypatch, **step):
    """A checked step of two requests whose layer 8 is a MoE: this rank's launch
    routes its own FFN input rows to the experts SGLang's router gives for them."""
    r = _checked_step(flash, monkeypatch, 2, **step)
    theirs, mine = _routing()
    again = (mine[0].clone(), mine[1].clone())
    r.mlp = _MoE(theirs[0].clone(), theirs[1].clone(), again=again)
    r.built._layers[8].module.mlp = r.mlp
    _no_recorder(monkeypatch)
    monkeypatch.setattr(r.check, "_NOT_AGAIN", set())
    monkeypatch.setattr(r.check, "moe_slots", lambda L, W, S: mine)
    r.mine, r.again = mine, again
    return r


def test_a_moe_layer_s_routing_is_judged_on_every_rank(flash, monkeypatch, caplog):
    # with expert parallel every rank routes for itself, so every rank asks SGLang's
    # router with its own launch's rows and rank 0 reports the most a row leaves out
    # on any rank. This rank's launch routes as the router does; rank 2's leaves out
    # two of a row's 8
    r = _routed_as_the_router_routes(flash, monkeypatch, missed=(0, 2, 0))
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    lines, rows = _logged(caplog, LAYER), _logged(caplog, BY_ROW)
    # this rank's own comparison: every row is routed as the router routes it
    assert lines[8]["kda.route_same_input.differ"] == [0]
    assert rows[8]["route_same_input.missed"] == [0] * 12
    # the layer's values are the worst of the ranks, and the line by row says whose.
    # No bf16 step of a logit explains rank 2's two, so they are judged as well
    assert lines[8]["kda.route_same_input_missed.max_abs"] == [2]
    assert lines[8]["kda.route_same_input_unexplained.max_abs"] == [2]
    assert rows[8]["route_same_input.missed_by_rank"] == [0, 0, 2, 0]
    assert rows[8]["route_same_input.unexplained_by_rank"] == [0, 0, 2, 0]
    errors = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
    assert errors == [
        "monokernel check violation: layer 8 "
        "kda.route_same_input_unexplained.max_abs = 2, bound 0"
    ]
    # the ranks met once for the layer's routing, this rank with its two numbers
    assert [mine.tolist() for mine in r.routed] == [[0.0, 0.0]]


# how many times its streams a row of SGLang's layer comes out (``parts`` of
# ``_checked_step``): such a row lies a third of its own length from the launch's
FAR = 1.5


def _layer_8(r, caplog) -> tuple:
    """The checked step ``r`` run: layer 8's line, its line by row, the step's
    violations."""
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    line = {name: v[0] for name, v in _logged(caplog, LAYER)[8].items()}
    return line, _logged(caplog, BY_ROW)[8], _violations(caplog)


def test_a_row_routed_elsewhere_is_left_out_of_the_streams_bound(
    flash, monkeypatch, caplog
):
    # SGLang's layer routed rows 3 and 7 to other experts than the launch
    # (``_routing``), and those two rows of its streams lie far from the launch's;
    # the ten rows routed alike are the launch's to the bit
    parts = [FAR if s in (3, 7) else 1 for s in range(12)]
    r = _routed_as_the_router_routes(flash, monkeypatch, parts={8: parts})
    line, rows, violations = _layer_8(r, caplog)
    assert rows["route.missed"] == [0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0]
    assert all(0.3 < rows["streams.rel"][s] < 0.37 for s in (3, 7))
    assert [v for s, v in enumerate(rows["streams.rel"]) if s not in (3, 7)] == [0] * 10
    # the step's distance takes the two rows in and has no bound; the value gfx942
    # holds to its bound is the largest of the rows routed alike
    assert line["kda.streams.rel"] > 0.1
    assert line["kda.streams_same_route.rel"] == 0
    assert violations == []
    assert not [rec for rec in caplog.records if rec.levelname == "ERROR"]


def test_a_row_routed_alike_that_lies_far_is_a_violation(flash, monkeypatch, caplog):
    # row 4, which the launch routed to SGLang's 8 experts, lies far from SGLang's;
    # the two rows routed elsewhere and the other nine are the launch's to the bit
    parts = [FAR if s == 4 else 1 for s in range(12)]
    r = _routed_as_the_router_routes(flash, monkeypatch, parts={8: parts})
    line, rows, violations = _layer_8(r, caplog)
    assert rows["route.missed"][4] == 0 and 0.3 < rows["streams.rel"][4] < 0.37
    assert line["kda.streams_same_route.rel"] == rows["streams.rel"][4]
    # the step's one value past its bound and its one error; the whole step's
    # cosine, which every ISA is held to, stays inside its own bound
    bounds = flash.NUMERICS.bounds
    assert violations == [
        (
            "layer 8",
            "kda.streams_same_route.rel",
            rows["streams.rel"][4],
            bounds["kda.streams_same_route.rel"],
        )
    ]
    assert line["kda.streams.cosine"] >= bounds["kda.streams.cosine"]
    errors = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
    assert len(errors) == 1 and re.match(VIOLATION, errors[0])


def test_a_step_without_a_row_routed_alike_is_a_violation(flash, monkeypatch, caplog):
    # the launch routes every row to eight experts SGLang's layer did not pick (and,
    # on its own FFN input rows, as SGLang's router does), and every row lies far
    r = _routed_as_the_router_routes(flash, monkeypatch, parts={8: [FAR] * 12})
    ids = 100 + torch.arange(12).view(-1, 1) + 10 * torch.arange(8).view(1, -1)
    other = (ids.int(), r.mine[1].clone())
    r.mlp.again = (other[0].clone(), other[1].clone())
    monkeypatch.setattr(r.check, "moe_slots", lambda L, W, S: other)
    line, rows, violations = _layer_8(r, caplog)
    assert line["kda.route.differ"] == 1 and rows["route.missed"] == [8] * 12
    assert line["kda.route_same_input.differ"] == 0
    # there is no row to hold to gfx942's bound of the streams: the value is not a
    # number, which is past the bound, so the step is not passed in silence. It is
    # the step's one violation and its one error; the step's own distance, which is
    # far, has no bound
    alike = "kda.streams_same_route.rel"
    bound = flash.NUMERICS.bounds[alike]
    assert math.isnan(line[alike]) and line["kda.streams.rel"] > 0.3
    assert [(what, name) for what, name, _, _ in violations] == [("layer 8", alike)]
    said = f"monokernel check violation: layer 8 {alike} = nan, bound {bound:g}"
    errors = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
    assert errors == [said]


def test_a_rank_that_reports_nothing_still_asks_the_router_with_its_own_rows(
    flash, monkeypatch, caplog
):
    # rank 2 of the group writes no line of values, but it asks SGLang's router with
    # its own launch's rows and brings the most a row leaves out, and the most one
    # that no bf16 step of a logit explains, to the ranks' collective. Its row 5
    # leaves out one of the router's 8, its third, unexplained: said with the rank
    r = _routed_as_the_router_routes(flash, monkeypatch, rank=2)
    r.again[0][5, 2] = 203
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    assert len(r.mlp.asked) == 1
    fed = r.built._layers[8].module.fed[:12] * (1 + 1 / 128)
    assert torch.equal(r.mlp.asked[0]["rows"], fed)
    assert [mine.tolist() for mine in r.routed] == [[1.0, 1.0]]
    said = [m for m in caplog.messages if m.startswith("monokernel check")]
    assert len(said) == 1
    assert said[0].startswith(
        "monokernel check layer 8 row 5 on rank 2: on its own FFN input the launch "
        f"routes to {sorted(r.mine[0][5].tolist())}, SGLang's router to "
        f"{sorted(r.again[0][5].tolist())}; SGLang's keys at the boundary: 8th "
    )
    assert said[0].endswith(PLACED + NOT_WITHIN)


def test_a_rank_whose_router_gave_no_answer_is_the_worst(flash, monkeypatch, caplog):
    # one rank brings no number (SGLang's router gave it no answer for its rows): the
    # layer's value is not a number either, which is past its bound, and the line by
    # row shows which rank it is
    r = _routed_as_the_router_routes(flash, monkeypatch, missed=(0, float("nan"), 0))
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    lines, rows = _logged(caplog, LAYER), _logged(caplog, BY_ROW)
    for name in ("missed", "unexplained"):
        assert math.isnan(lines[8][f"kda.route_same_input_{name}.max_abs"][0])
        by_rank = rows[8][f"route_same_input.{name}_by_rank"]
        assert [math.isnan(v) for v in by_rank] == [False, False, True, False]
    # this rank's own rows are compared as they are
    assert rows[8]["route_same_input.missed"] == [0] * 12
    errors = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
    assert errors == [
        "monokernel check violation: layer 8 "
        "kda.route_same_input_unexplained.max_abs = nan, bound 0"
    ]


def test_another_rank_s_row_one_bf16_step_explains_is_reported_and_not_judged(
    flash, monkeypatch, caplog
):
    # this rank's launch routes as the router does. Rank 2 brings a row that leaves
    # out one of the router's 8 experts, which one bf16 step of a logit explains: it
    # is reported, by rank, and nothing of it is judged
    r = _routed_as_the_router_routes(flash, monkeypatch, missed=(0, (1, 0), 0))
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    lines, rows = _logged(caplog, LAYER), _logged(caplog, BY_ROW)
    assert lines[8]["kda.route_same_input_missed.max_abs"] == [1]
    assert rows[8]["route_same_input.missed_by_rank"] == [0, 0, 1, 0]
    assert lines[8]["kda.route_same_input_unexplained.max_abs"] == [0]
    assert rows[8]["route_same_input.unexplained_by_rank"] == [0, 0, 0, 0]
    assert _violations(caplog) == []
    assert not [rec for rec in caplog.records if rec.levelname == "ERROR"]


def test_a_rank_that_could_not_tell_whether_a_step_explains_a_row_is_the_worst(
    flash, monkeypatch, caplog
):
    # this rank's launch routes as the router does. On rank 2 a row leaves out one
    # of the router's 8 experts and whether one bf16 step of a logit explains it
    # was not told: it brings the count, and no number for what is judged. The
    # layer's judged value is not a number either, which is past its bound
    other = (1, float("nan"))
    r = _routed_as_the_router_routes(flash, monkeypatch, missed=(0, other, 0))
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    lines, rows = _logged(caplog, LAYER), _logged(caplog, BY_ROW)
    assert lines[8]["kda.route_same_input_missed.max_abs"] == [1]
    assert rows[8]["route_same_input.missed_by_rank"] == [0, 0, 1, 0]
    assert math.isnan(lines[8]["kda.route_same_input_unexplained.max_abs"][0])
    by_rank = rows[8]["route_same_input.unexplained_by_rank"]
    assert [math.isnan(v) for v in by_rank] == [False, False, True, False]
    errors = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
    assert errors == [
        "monokernel check violation: layer 8 "
        "kda.route_same_input_unexplained.max_abs = nan, bound 0"
    ]


def _row_5_parts(flash, monkeypatch, slots, near=False, **step):
    """A checked step (``_routed_as_the_router_routes``, with its ``step``) whose
    launch routes row 5 to other experts in ``slots`` (slot: expert) than SGLang's
    router gives for the row: 75, 65 .. 5 with the logits 4, 3.5 .. 0.5, and expert
    255 its 9th, at 0. ``near``: the 9th's logit is the bf16 value next below the
    8th's and its selection bias a little above the 8th's, so the two keys lie
    closer than one bf16 step of either logit moves a key."""
    r = _routed_as_the_router_routes(flash, monkeypatch, **step)
    for slot, expert in slots.items():
        r.mine[0][5, slot] = expert
    if near:
        logits = _logits(r.again[0])
        logits[5, 255] = ONE_BELOW
        r.mlp.gate.e_score_correction_bias[255] = 2.0**-12
        r.mlp.again = (*r.again, logits)
    return r


def test_a_row_one_bf16_step_of_a_logit_explains_is_reported_and_not_judged(
    flash, monkeypatch, caplog
):
    # the launch's router logit is its own sum rounded to bf16 and SGLang's is its
    # GEMM's: the two may be adjacent bf16 values. Here the launch takes the router's
    # 9th expert of row 5 for its 8th, and their keys lie closer than one such step
    # of either logit moves a key
    r = _row_5_parts(flash, monkeypatch, {7: 255}, near=True)
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    lines, rows = _logged(caplog, LAYER), _logged(caplog, BY_ROW)
    # the row is reported, by row and by rank, and said with the keys at its boundary,
    # the key of the expert it takes with its logit one bf16 value up beside the
    # 8th's, where the keys place the router's picks, and that it is within a step
    differ = lines[8]["kda.route_same_input.differ"]
    assert differ == pytest.approx([1 / 12], rel=1e-5)
    assert rows[8]["route_same_input.missed"] == [0] * 5 + [1] + [0] * 6
    assert lines[8]["kda.route_same_input_missed.max_abs"] == [1]
    assert rows[8]["route_same_input.missed_by_rank"] == [1]
    said = [m for m in caplog.messages if m.startswith("monokernel check layer 8 row")]
    assert len(said) == 1
    ours, theirs = sorted(r.mine[0][5].tolist()), sorted(r.again[0][5].tolist())
    assert said[0].startswith(
        "monokernel check layer 8 row 5: on its own FFN input the launch routes to "
        f"{ours}, SGLang's router to {theirs}; SGLang's keys at the boundary: 8th "
        "0.62245"
    )
    step = "(expert 255); expert 255's key with its logit the next bf16 value up is "
    assert step + "0.6227" in said[0] and ", the 8th's 0.62245" in said[0]
    assert said[0].endswith(PLACED + WITHIN)
    # what is judged is what a row leaves out that no such step explains: nothing,
    # so the step has no violation and no error
    assert lines[8]["kda.route_same_input_unexplained.max_abs"] == [0]
    assert rows[8]["route_same_input.unexplained_by_rank"] == [0]
    assert [mine.tolist() for mine in r.routed] == [[1.0, 0.0]]
    assert _violations(caplog) == []
    assert not [rec for rec in caplog.records if rec.levelname == "ERROR"]


def test_a_rank_that_reports_nothing_brings_what_a_bf16_step_explains(
    flash, monkeypatch, caplog
):
    # the same row on rank 2 of the group, which writes no line of values: it brings
    # 1 for the most a row leaves out and 0 for what is judged to the ranks'
    # collective, and says the row with its rank
    r = _row_5_parts(flash, monkeypatch, {7: 255}, near=True, rank=2)
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    assert [mine.tolist() for mine in r.routed] == [[1.0, 0.0]]
    said = [m for m in caplog.messages if m.startswith("monokernel check")]
    assert len(said) == 1
    assert said[0].startswith("monokernel check layer 8 row 5 on rank 2: on its own ")
    assert said[0].endswith(PLACED + WITHIN)


@pytest.mark.parametrize(
    "slots, near, left_out",
    [
        # the router's 8th for its 9th, their keys far apart
        ({7: 255}, False, 1),
        # its third for its 9th, whether the 8th and the 9th key lie far apart or
        # closer than one bf16 step of a logit moves a key
        ({2: 255}, False, 1),
        ({2: 255}, True, 1),
        # two of its 8, the 8th for the 9th among them
        ({6: 256, 7: 255}, True, 2),
    ],
)
def test_a_row_no_bf16_step_of_a_logit_explains_is_a_violation(
    flash, monkeypatch, caplog, slots, near, left_out
):
    r = _row_5_parts(flash, monkeypatch, slots, near)
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    lines, rows = _logged(caplog, LAYER), _logged(caplog, BY_ROW)
    assert rows[8]["route_same_input.missed"] == [0] * 5 + [left_out] + [0] * 6
    # no bf16 step of one logit explains it: what the row leaves out is judged
    assert lines[8]["kda.route_same_input_missed.max_abs"] == [left_out]
    assert lines[8]["kda.route_same_input_unexplained.max_abs"] == [left_out]
    assert rows[8]["route_same_input.unexplained_by_rank"] == [left_out]
    errors = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
    assert errors == [
        "monokernel check violation: layer 8 "
        f"kda.route_same_input_unexplained.max_abs = {left_out}, bound 0"
    ]
    said = [m for m in caplog.messages if m.startswith("monokernel check layer 8 row")]
    assert len(said) == 1
    assert said[0].endswith(PLACED + NOT_WITHIN)


@pytest.mark.parametrize("why", ["no logits", "other keys"])
def test_a_row_whose_step_cannot_be_told_is_not_judged_in_silence(
    flash, monkeypatch, caplog, why
):
    # the launch takes the router's 9th expert of row 5 for its 8th, as one bf16 step
    # of a logit would have it. But the router returns no logits; or it does, and on
    # row 2 an expert it left out has a larger key than one it picked, by far: the
    # keys the check makes of the logits are not the router's scoring. Either way
    # whether a step explains the row cannot be told, and the value that is judged
    # is not a number
    r = _row_5_parts(flash, monkeypatch, {7: 255}, near=True)
    if why == "no logits":
        r.mlp.again = (*r.again, None)
        reason = NO_LOGITS
    else:
        r.mlp.again[2][2, 252] = 0.75
        # (up to the first digits of how far that key lies above)
        reason = _misordered(2, 0.0567).split(" above")[0]
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    lines, rows = _logged(caplog, LAYER), _logged(caplog, BY_ROW)
    # the row is reported as it is: the most a row leaves out carries the count
    assert lines[8]["kda.route_same_input_missed.max_abs"] == [1]
    assert rows[8]["route_same_input.missed_by_rank"] == [1]
    assert math.isnan(lines[8]["kda.route_same_input_unexplained.max_abs"][0])
    assert math.isnan(rows[8]["route_same_input.unexplained_by_rank"][0])
    errors = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
    assert len(errors) == 2 and errors[0].startswith(reason)
    assert errors[1:] == [
        "monokernel check violation: layer 8 "
        "kda.route_same_input_unexplained.max_abs = nan, bound 0"
    ]
    # without logits the row's keys are not there to be said; with them the row is
    # said, with how far the step's keys lie from the router's picks beside eps, and
    # that its step is not told
    said = [m for m in caplog.messages if m.startswith("monokernel check layer 8 row")]
    if why == "no logits":
        assert errors[0] == reason
        assert said == [] and "route_same_input.gap89" not in rows[8]
    else:
        assert errors[0].endswith(f" above one it picked (eps {EPS})")
        assert len(said) == 1 and said[0].endswith(f" (eps {EPS}){NOT_TOLD}")
        assert "; the keys place the router's 8 within 0.0567" in said[0]


@pytest.mark.parametrize("why", ["no logits", "other keys"])
def test_a_step_whose_rows_leave_out_none_is_not_asked_for_its_keys(
    flash, monkeypatch, caplog, why
):
    # the launch routes every row as the router does, so nothing is left out for a
    # step to explain: the value that is judged is 0 and nothing is an error, though
    # the router returns no logits, or the keys the check makes of them are not in
    # the order of its picks (on row 2 an expert it left out has a larger key than
    # one it picked, by far)
    r = _row_5_parts(flash, monkeypatch, {}, near=True)
    if why == "no logits":
        r.mlp.again = (*r.again, None)
    else:
        r.mlp.again[2][2, 252] = 0.75
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        r.forward()
    lines, rows = _logged(caplog, LAYER), _logged(caplog, BY_ROW)
    assert lines[8]["kda.route_same_input_missed.max_abs"] == [0]
    assert lines[8]["kda.route_same_input_unexplained.max_abs"] == [0]
    assert rows[8]["route_same_input.unexplained_by_rank"] == [0]
    assert [mine.tolist() for mine in r.routed] == [[0.0, 0.0]]
    assert _violations(caplog) == []
    assert not [rec for rec in caplog.records if rec.levelname == "ERROR"]
    assert not [m for m in caplog.messages if "monokernel check layer 8 row" in m]


def test_a_row_s_experts_are_compared_as_a_set(flash):
    check = importlib.import_module(f"{PACKAGE}.check")
    theirs, mine = _routing()
    values, rows = check._route(mine, theirs)
    assert values["differ"] == pytest.approx(2 / 12)
    assert values["rel"] == 0 and values["max_abs"] == 0
    assert rows["route.missed"] == [0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0]
    # the rows that pick alike: their route weights, expert by expert
    w = mine[1].clone()
    w[0, 7] += 0.25  # row 0's weight of expert 0 (the launch holds it last)
    values, _ = check._route((mine[0], w), theirs)
    alike = theirs[1][[i for i in range(12) if i not in (3, 7)]]
    assert values["max_abs"] == pytest.approx(0.25)
    assert values["rel"] == pytest.approx(0.25 / alike.norm().item(), rel=1e-5)
    # every row routed elsewhere: no weights to compare
    values, rows = check._route((mine[0] + 100, mine[1]), theirs)
    assert values == {"differ": 1}
    assert rows["route.missed"] == [8] * 12
    assert rows["route.missed_weight"] == pytest.approx([1] * 12)


def test_the_bf16_values_beside_a_value(flash):
    check = importlib.import_module(f"{PACKAGE}.check")
    # bf16 steps by 2 ** -7 between 1 and 2, by 2 ** -8 below 1 and by 2 ** -9 below
    # 1 / 2; beside a zero lie the smallest values of the two signs
    x = torch.tensor([1.0, -1.0, 0.5, 0.0, -0.0]).bfloat16()
    tiny = 2.0**-133
    above = [1 + 2.0**-7, -1 + 2.0**-8, 0.5 + 2.0**-8, tiny, tiny]
    below = [1 - 2.0**-8, -1 - 2.0**-7, 0.5 - 2.0**-9, -tiny, -tiny]
    assert check._bf16_beside(x, True).float().tolist() == above
    assert check._bf16_beside(x, False).float().tolist() == below
    assert check._bf16_beside(x, True).dtype == torch.bfloat16
    # beside the largest finite value lie the infinity and the value 2 ** 120 nearer
    # zero; an infinity and a value that is not a number have none beside them and
    # come back as they are
    inf, top = float("inf"), (2 - 2.0**-7) * 2.0**127
    x = torch.tensor([top, -top, inf, -inf, float("nan")]).bfloat16()
    above = check._bf16_beside(x, True).float().tolist()
    below = check._bf16_beside(x, False).float().tolist()
    assert above[:4] == [inf, -top + 2.0**120, inf, -inf] and math.isnan(above[4])
    assert below[:4] == [top - 2.0**120, -inf, inf, -inf] and math.isnan(below[4])


def _two_rows(check, slots, logit=None, bias=None, logits=True):
    """A stand-in layer and a step of two rows for ``_one_step``. SGLang's router
    picks experts s, s + 10 .. s + 70 for row s, by the logits ``_logits`` gives
    them (``logit``: other logits, by row and expert; ``logits`` False: it returns
    none) and a selection bias of 0 (``bias``: another, by expert). The launch
    routes row 0 as the router does and row 1 to other experts in ``slots`` (slot:
    expert): (the layer, the launch's routing, the comparison ``_same_input``
    makes of the two)."""
    theirs, _ = _routing()
    ids, weights = theirs[0][:2].clone(), theirs[1][:2].clone()
    mine = ids.clone()
    for slot, expert in slots.items():
        mine[1, slot] = expert
    gate = SimpleNamespace(e_score_correction_bias=torch.zeros(288))
    for expert, value in (bias or {}).items():
        gate.e_score_correction_bias[expert] = value
    routed = _logits(ids) if logits else None
    for (row, expert), value in (logit or {}).items():
        routed[row, expert] = value
    L = SimpleNamespace(i=8, module=SimpleNamespace(mlp=SimpleNamespace(gate=gate)))
    again = (ids, weights, routed)
    values, rows = check._route((mine, weights), again[:2])
    return L, (mine, weights), (again, values, rows)


# the keys of the router's 7th and 8th pick of a row at a selection bias of 0
K7, K8 = _key(1.0), _key(0.5)
# what a launch's row 1 does to the router's 8 experts 1, 11 .. 71 (the logits 4,
# 3.5 .. 0.5), whose 9th is expert 251, at 0 (``_two_rows``: the slots, the logits,
# the bias), and what is told of it: how what is said of the row starts (the key a
# step moves: the step that explains the row, else the nearer of the two), its
# verdict, and what the row leaves out that no step explains
PARTED = {
    # the 9th for the 8th; the 9th's logit is the bf16 value next below the 8th's:
    # either step makes the two keys equal, which counts
    "a gap equal to either step": (
        {7: 251},
        {(1, 251): ONE_BELOW},
        None,
        "expert 251's key with its logit the next bf16 value up is ",
        WITHIN,
        0,
    ),
    # the 9th's logit is above the 8th's and its bias as far below, less a little:
    # the 9th's key reaches the 8th's with its logit one bf16 value up (the 8th's
    # own step down is too short: its logit lies where bf16 steps half as far)
    "the 9th's step up": (
        {7: 251},
        {(1, 71): ONE_BELOW, (1, 251): 0.75},
        {251: _key(ONE_BELOW) - _key(0.75) - 6e-4},
        "expert 251's key with its logit the next bf16 value up is ",
        WITHIN,
        0,
    ),
    # the 9th's logit is far below and its bias as far above, less a little: the
    # 8th's key falls below the 9th's with its logit one bf16 value down (the 9th's
    # own step, from a logit of 0, moves its key by nothing)
    "the 8th's step down": (
        {7: 251},
        None,
        {251: GAP89 - 2e-4},
        "expert 71's key with its logit the next bf16 value down is ",
        WITHIN,
        0,
    ),
    # the 7th for the 9th: the 8th's key and the 9th's lie a little below the 7th's,
    # nearer than the 7th's falls with its logit one bf16 value down, which drops
    # it below both
    "the 7th's step down": (
        {6: 251},
        None,
        {71: K7 - K8 - 2e-4, 251: K7 - 0.5 - 4e-4},
        "expert 61's key with its logit the next bf16 value down is ",
        WITHIN,
        0,
    ),
    # the 8th for the 10th: the 9th's key and the 10th's lie a little below the
    # 8th's, nearer than the 10th's rises with its logit one bf16 value up, which
    # lifts it above both
    "the 10th's step up": (
        {7: 252},
        {(1, 252): 0.75},
        {251: GAP89 - 3e-4, 252: K8 - _key(0.75) - 6e-4},
        "expert 252's key with its logit the next bf16 value up is ",
        WITHIN,
        0,
    ),
    # the 9th for the 8th, the 9th's key further below than the 8th's falls with its
    # logit one bf16 value down: the nearer of the two steps (the 9th's own, from a
    # logit of 0, moves its key by nothing) does not close the gap
    "a gap wider than both steps": (
        {7: 251},
        None,
        {251: GAP89 - 6e-4},
        "expert 71's key with its logit the next bf16 value down is ",
        NOT_WITHIN,
        1,
    ),
    # or their logits two bf16 values apart: one step of either goes half the way
    "two bf16 values apart": (
        {7: 251},
        {(1, 251): TWO_BELOW},
        None,
        "expert ",
        NOT_WITHIN,
        1,
    ),
    # the 9th for the 8th, their keys equal: another order of equal keys, not a step,
    # which the row's line says in the place of a step
    "equal keys": (
        {7: 251},
        {(1, 251): 0.5},
        None,
        EQUAL_KEYS,
        NOT_WITHIN,
        1,
    ),
    # the 9th's key lies a step of f32 above the 8th's (keys the router may hold
    # equal, or in the other order by a last bit): the larger key taken is no step
    "the larger key taken": (
        {7: 251},
        {(1, 251): 0.5},
        {251: KEY_STEP},
        "expert 251's key with its logit the next bf16 value up is ",
        NOT_WITHIN,
        1,
    ),
    # the 9th for the 8th, the 9th's key a little below; but its logit is infinite
    # and has no value beside it, and the 8th's step down is too short
    "an infinite logit": (
        {7: 251},
        {(1, 251): float("inf")},
        {251: K8 - 1 - 6e-4},
        "expert 71's key with its logit the next bf16 value down is ",
        NOT_WITHIN,
        1,
    ),
    # the 8th and the 9th key within a step, but the row leaves out its third
    "the third for the 9th": (
        {2: 251},
        {(1, 251): ONE_BELOW},
        None,
        "expert 21's key with its logit the next bf16 value down is ",
        NOT_WITHIN,
        1,
    ),
    # or the 8th for an expert far below the 9th
    "the 8th for another": (
        {7: 200},
        {(1, 251): ONE_BELOW},
        None,
        "expert 200's key with its logit the next bf16 value up is ",
        NOT_WITHIN,
        1,
    ),
    # or the 8th for no other expert (the launch holds the router's 7th twice), or
    # two, each for an expert whose logit is the bf16 value next below its own: no
    # step is said of such a row
    "one for no other": (
        {7: 61},
        {(1, 251): ONE_BELOW},
        None,
        "the keys place ",
        NOT_WITHIN,
        1,
    ),
    "two left out": (
        {6: 252, 7: 251},
        {(1, 61): 0.5, (1, 251): ONE_BELOW, (1, 252): ONE_BELOW},
        None,
        "the keys place ",
        NOT_WITHIN,
        2,
    ),
}


@pytest.mark.parametrize("case", list(PARTED))
def test_one_bf16_step_of_one_logit_explains_a_row_or_does_not(flash, caplog, case):
    check = importlib.import_module(f"{PACKAGE}.check")
    slots, logit, bias, starts, verdict, unexplained = PARTED[case]
    L, mine, answer = _two_rows(check, slots, logit, bias)
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        number, said = check._one_step(L, mine, answer)
    # row 0 leaves out none: nothing is said of it. Of row 1: the key a step moves
    # beside the one it has to reach (the 8th's for a step up, the 9th's for one
    # down), where the keys place the router's picks (in their order, or a step of
    # f32 past it), and the verdict, which is what is judged
    assert said[0] is None and said[1].startswith(starts)
    if " up is " in starts:
        assert ", the 8th's " in said[1]
    if " down is " in starts:
        assert ", the 9th's " in said[1]
    excursion = KEY_STEP if case == "the larger key taken" else 0
    assert said[1].endswith(_placed(excursion) + verdict)
    assert number == unexplained and caplog.messages == []


def test_a_logit_that_is_not_a_number_leaves_its_row_s_step_untold(flash, caplog):
    check = importlib.import_module(f"{PACKAGE}.check")
    # row 1 takes the 9th for the 8th, and the router's logit of that 9th is not a
    # number: neither is its key, which can be held to no pick
    L, mine, answer = _two_rows(check, {7: 251}, {(1, 251): float("nan")})
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        number, said = check._one_step(L, mine, answer)
    assert math.isnan(number) and said[1].endswith(NOT_TOLD)
    assert len(caplog.messages) == 1
    assert caplog.messages[0].startswith(_misordered(1, 0).split(" lies ")[0])


@pytest.mark.parametrize("logits", [True, False])
def test_a_step_that_leaves_out_none_has_nothing_to_explain(flash, caplog, logits):
    check = importlib.import_module(f"{PACKAGE}.check")
    # the launch routes both rows as the router does. With logits, on row 0 an expert
    # the router left out has a larger key than one it picked, by far; without, there
    # are no keys. Either way nothing is left out for a step to explain: the keys
    # are not asked, and nothing is an error
    logit = {(0, 250): 0.75} if logits else None
    L, mine, answer = _two_rows(check, {}, logit, logits=logits)
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        number, said = check._one_step(L, mine, answer)
    assert number == 0 and said == [None, None] and caplog.messages == []


def test_a_row_s_step_is_not_told_without_the_router_s_logits(flash, caplog):
    check = importlib.import_module(f"{PACKAGE}.check")
    # row 1 leaves out one of the router's 8 experts, and the router returned no
    # logits: there are no keys to tell a step by
    L, mine, answer = _two_rows(check, {7: 251}, logits=False)
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        number, said = check._one_step(L, mine, answer)
    assert math.isnan(number) and said == [None, None]
    assert caplog.messages == [NO_LOGITS]


@pytest.mark.parametrize("steps, told", [(1, True), (4, True), (5, False)])
def test_the_keys_are_held_to_the_router_s_picks_to_a_few_steps_of_f32(
    flash, caplog, steps, told
):
    check = importlib.import_module(f"{PACKAGE}.check")
    assert check.KEY_STEPS == 4
    # row 1 takes the 9th for the 8th where either logit's step explains it. Row 0's
    # expert 250, which the router left out, has the logit of that row's 8th pick
    # and a selection bias of so many steps of f32 at their keys: its key lies that
    # far above the smallest the router picked of the row
    logit = {(0, 250): 0.5, (1, 251): ONE_BELOW}
    L, mine, answer = _two_rows(check, {7: 251}, logit, {250: steps * KEY_STEP})
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        number, said = check._one_step(L, mine, answer)
    placed = _placed(steps * KEY_STEP)
    if told:
        # a last bit of two keys: they are the router's scoring still, and row 1 is
        # within a step
        assert number == 0 and caplog.messages == []
        assert said[1].endswith(placed + WITHIN)
    else:
        # further: they are not, and whether a step explains row 1 is not told
        assert math.isnan(number) and said[1].endswith(placed + NOT_TOLD)
        assert caplog.messages == [_misordered(0, steps * KEY_STEP)]


def test_a_row_s_step_is_not_told_by_keys_that_are_not_the_router_s(flash, caplog):
    check = importlib.import_module(f"{PACKAGE}.check")
    # row 1 takes the 9th for the 8th where either logit's step would explain it,
    # but on row 0 an expert the router left out has a larger key than one it
    # picked, by far: the keys the check makes of the logits are not the router's
    # scoring, of no row
    logit = {(0, 250): 0.75, (1, 251): ONE_BELOW}
    L, mine, answer = _two_rows(check, {7: 251}, logit)
    with caplog.at_level("INFO", logger=f"{PACKAGE}.check"):
        number, said = check._one_step(L, mine, answer)
    assert math.isnan(number) and len(caplog.messages) == 1
    # (up to the first digits of how far that key lies above)
    assert caplog.messages[0].startswith(_misordered(0, 0.0567).split(" above")[0])
    assert caplog.messages[0].endswith(f" above one it picked (eps {EPS})")
    assert said[0] is None and said[1].endswith(f" (eps {EPS}){NOT_TOLD}")
    assert "; the keys place the router's 8 within 0.0567" in said[1]


def test_the_launch_s_routing_is_read_from_its_scratch(flash):
    check = importlib.import_module(f"{PACKAGE}.check")
    config = check.isa_module("config")
    slots, S = config.MOE_SLOTS, 3
    assert slots == 9
    # two regions of tagged pairs (value word, tag word), behind 64 bytes of others
    ids = torch.arange(S * slots, dtype=torch.int32).view(S, slots) + 1000
    weights = torch.arange(S * slots, dtype=torch.float32).view(S, slots) / 8
    words = torch.full((2, S * slots + 5, 2), -7, dtype=torch.int32)
    words[0, : S * slots, 0] = ids.reshape(-1)
    words[1, : S * slots, 0] = weights.view(torch.int32).reshape(-1)
    scratch = torch.cat(
        [torch.zeros(64, dtype=torch.uint8), words.view(torch.uint8).reshape(-1)]
    )
    region = (S * slots + 5) * 8
    rt = SimpleNamespace(scratch=scratch, sc={"sel": 64, "prob": 64 + region})
    L = SimpleNamespace(ops={6: SimpleNamespace(rt=rt)})
    got_ids, got_weights = check.moe_slots(L, 6, S)
    # a row's slot 0 is the shared expert's: the 8 routed ones follow
    assert torch.equal(got_ids, ids[:, 1:])
    assert got_weights.dtype == torch.float32
    assert torch.equal(got_weights, weights[:, 1:])
