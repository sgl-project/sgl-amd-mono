# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.4 gfx950 monokernel spec on CPU (RFC #43949): its registry entries, its
config and model refusal reasons, the widths and their options, the slots that hold
weights, and a routed step on fake launches: every pass in order, the loop's three edges
between them, each second-cycle pass on its partner's top-k list and its own window."""

import contextlib
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import triton_interpreter
from sglang.kernels.plugin_kernels.amd import spec as registry

import sgl_amd_mono
from sgl_amd_mono.glm53 import spec as glm53
from sgl_amd_mono.glm54 import draft as glm54_draft
from sgl_amd_mono.glm54 import spec as glm54
from sgl_amd_mono.glm54.config import TEXT_CONFIG

MXFP4 = {
    "dtype": "fp4",
    "qscheme": "per_group",
    "group_size": 32,
    "scale_format": "e8m0",
}
# OneNexus/GLM-5.4-MXFP4's config.json (the fields the spec reads)
TEXT = dict(
    TEXT_CONFIG,
    model_type="glm_loop_text",
    num_hidden_layers=78,
    rope_parameters={
        "mrope_section": [8, 12, 12],
        "rope_theta": 8000000,
        "rope_type": "default",
    },
)
QUANT = {
    "quant_method": "quark",
    "global_quant_config": {
        "weight": {**MXFP4, "is_dynamic": False},
        "input_tensors": {**MXFP4, "is_dynamic": True},
    },
}
# zai-org/GLM-5.4's
MXFP8 = {
    "quant_method": "mxfp8",
    "fmt": "e4m3",
    "scale_fmt": "ue8m0",
    "weight_block_size": [1, 32],
    "activation_scheme": "dynamic",
}
DENSE_AS_BLOCK_FP8 = "SGLANG_FORCE_MXFP8_BLOCK_CONVERT_DENSE"
CFG = dict(
    tp_size=4,
    page_size=None,
    enable_unified_memory=False,
    speculative_algorithm="EAGLE",
    speculative_eagle_topk=1,
    speculative_num_steps=3,
    speculative_num_draft_tokens=4,
)


def _hf(text=(), quant=QUANT):
    return SimpleNamespace(
        text_config=SimpleNamespace(**{**TEXT, **dict(text)}), quantization_config=quant
    )


def _reasons(cfg=(), **hf):
    return glm54._config_disable_reasons(
        SimpleNamespace(**{**CFG, **dict(cfg)}), _hf(**hf)
    )


@pytest.mark.parametrize(
    ("arch", "want"),
    [
        ("GlmLoopForConditionalGeneration", glm54.SPEC),
        ("GlmLoopForConditionalGenerationNextN", glm54_draft.SPEC),
    ],
)
def test_the_plugin_registers_the_specs(arch, want):
    sgl_amd_mono.register_specs()
    found, why = registry.find_spec(
        backend=sgl_amd_mono.BACKEND, architectures=[arch], isa="gfx950"
    )
    assert found is want, why
    limits = want.devices["gfx950"]
    assert tuple(limits.tp_sizes) == glm54.TP_SIZES


def test_the_checkpoint_s_config_is_served():
    assert _reasons() == []
    assert _reasons({"speculative_algorithm": None}) == []


def test_the_mxfp8_checkpoint_is_served_at_tp8(monkeypatch):
    monkeypatch.setenv(DENSE_AS_BLOCK_FP8, "1")
    assert _reasons({"tp_size": 8}, quant=MXFP8) == []
    (why,) = _reasons({"tp_size": 4}, quant=MXFP8)
    assert "MXFP8 checkpoint needs --tp-size 8" in why
    (why,) = _reasons({"tp_size": 8})
    assert "MXFP4 checkpoint needs --tp-size 4" in why
    (why,) = _reasons({"tp_size": 8}, quant={**MXFP8, "fmt": "e5m2"})
    assert "in E4M3, got 'e5m2'" in why
    monkeypatch.setenv(DENSE_AS_BLOCK_FP8, "0")
    (why,) = _reasons({"tp_size": 8}, quant=MXFP8)
    assert f"{DENSE_AS_BLOCK_FP8}=1" in why


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (dict(text={"loop_cycles": 3}), "loop_cycles = 2, got 3"),
        (dict(text={"loop_swa_window": 256}), "loop_swa_window = 128, got 256"),
        (dict(text={"hidden_size": 4096}), "hidden_size"),
        (dict(text={"rope_parameters": {"rope_type": "yarn"}}), "RoPE 'yarn'"),
        (dict(quant={"quant_method": "fp8"}), "MXFP8 checkpoint, got 'fp8'"),
        (dict(quant={}), "MXFP8 checkpoint, got None"),
        (dict(quant={"quant_method": "quark"}), "needs the MXFP4 checkpoint"),
        (dict(cfg={"page_size": 1}), "--page-size 1"),
        (dict(cfg={"enable_unified_memory": True}), "--enable-unified-memory"),
        (dict(cfg={"speculative_eagle_topk": 2}), "one draft chain"),
        (dict(cfg={"speculative_num_draft_tokens": 6}), "one draft chain"),
        (dict(cfg={"speculative_num_steps": None}), "one draft chain"),
    ],
)
def test_a_mismatch_is_named(change, named):
    reasons = _reasons(**change)
    assert len(reasons) == 1 and named in reasons[0], reasons


def test_every_width_has_a_build():
    from sgl_amd_mono.glm53.gfx950.runner import Glm53Build

    assert set(glm54.TUNED_MOE) == set(glm54.TP_SIZES)
    fields = set(Glm53Build.__struct_fields__)
    for tp, last in ((4, 12), (8, 16)):
        # a TP size's widths are the leading ones, as the draft's routing needs
        assert glm54.tp_widths(tp) == tuple(w for w in glm54.WIDTHS if w <= last)
        for options in glm54.TUNED_MOE[tp].values():
            assert set(options) <= fields
    assert [glm53._width(r, glm54.WIDTHS) for r in glm54.ROWS] == (
        [2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 16, 16, 16, 16]
    )


@pytest.mark.parametrize("tp", glm54.TP_SIZES)
def test_the_kernel_takes_every_width_s_options(monkeypatch, tp):
    # it refuses some options at some widths; nothing is compiled here
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    from sgl_amd_mono.common import peer
    from sgl_amd_mono.glm53.gfx950 import runner

    class Built(Exception):
        pass

    def stop(*_, **__):
        raise Built

    monkeypatch.setattr(peer, "PeerBuffer", stop)
    mxfp8 = tp == glm54.TP_OF["mxfp8"]
    for rows in glm54.tp_widths(tp):
        for indexer, window in ((False, 128), (False, 0), (True, 0)):
            key = runner.Glm53Build(
                rows=rows,
                tp=tp,
                launches_per_step=1,
                with_indexer=indexer,
                index_max_seq=1 << 17 if indexer else 0,
                fp8_shuffled=True,
                mxfp4=not mxfp8,
                native_fp4=not mxfp8,
                mxfp8=mxfp8,
                window=window,
                rope_rows=True,
                shared_terms=1 if mxfp8 else glm54.SHARED_TERMS,
                **glm54.moe_options(rows, tp),
            )
            with pytest.raises(Built):
                runner.Glm53Runtime(key, 0, None, "cpu")


def _layout():
    from sglang.srt.configs.glm_loop import resolve_glm_loop_layout

    return resolve_glm_loop_layout(SimpleNamespace(**TEXT))


def test_the_second_cycle_owns_no_weights():
    layout = _layout()
    assert layout.effective_layers == 106 and len(layout.alias_pairs) == 28
    assert glm54._owned(layout) == [*range(54), *range(82, 106)]


def _shared_expert(dtype=torch.bfloat16, inter=2048):
    from sgl_amd_mono.glm53.gfx950.config import HIDDEN

    def linear(rows, cols):
        return SimpleNamespace(weight=torch.empty(rows, cols, dtype=dtype))

    return SimpleNamespace(
        gate_up_proj=linear(2 * inter, HIDDEN), down_proj=linear(HIDDEN, inter)
    )


def test_the_shared_expert_must_be_bf16():
    from sgl_amd_mono.glm54.weights import shared_reason

    experts = SimpleNamespace(w13_weight=torch.empty(256, 2 * 2048, 1))
    moe = SimpleNamespace(experts=experts, shared_experts=_shared_expert())
    assert shared_reason(moe, 3, {}) is None
    moe.shared_experts = _shared_expert(torch.float8_e4m3fn)
    assert "gate_up_proj" in shared_reason(moe, 3, {})
    moe.shared_experts = None
    assert shared_reason(moe, 3, {}) == "no shared expert"


def test_unshuffled_mxfp8_experts_are_named():
    from sgl_amd_mono.glm53.gfx950.weights import N_EXPERTS, experts_reason

    w13 = torch.empty(N_EXPERTS, 512, 64, dtype=torch.float8_e4m3fn)
    scales = torch.empty(N_EXPERTS * 512, 2, dtype=torch.uint8)
    experts = SimpleNamespace(
        w13_weight=w13,
        w13_weight_scale_inv=scales,
        moe_runner_config=SimpleNamespace(activation="silu"),
        quant_method=SimpleNamespace(
            runner=SimpleNamespace(
                runner_backend=SimpleNamespace(is_aiter=lambda: True)
            )
        ),
    )
    moe = SimpleNamespace(experts=experts)
    assert "needs MXFP8 experts shuffled" in experts_reason(moe, N_EXPERTS)
    w13.is_shuffled = True
    assert experts_reason(moe, N_EXPERTS) is None
    assert "257 experts" in experts_reason(moe)  # the draft's shared one is apart too
    assert glm54_draft._Draft.experts == N_EXPERTS


def _mxfp8_tensors(g, experts: int, inter: int, hidden: int) -> dict:
    """Random MXFP8 experts as a checkpoint holds them, by (projection, kind)."""
    out = {}
    for proj in ("gate", "up", "down"):
        n, k = (hidden, inter) if proj == "down" else (inter, hidden)
        w = torch.randint(0, 256, (experts, n, k), dtype=torch.uint8, generator=g)
        s = torch.randint(0, 255, (experts, n, k // 32), dtype=torch.uint8, generator=g)
        out[proj, "weight"], out[proj, "weight_scale_inv"] = w, s
    return out


def _load_shared(copies, load, layer: int, full: dict, rank: int, tp: int):
    parallel = SimpleNamespace(tp_rank=rank, tp_size=tp)
    with mock.patch("sglang.srt.runtime_context.get_parallel", return_value=parallel):
        for (proj, kind), t in full.items():
            name = f"layers.{layer}.mlp.shared_experts.{proj}_proj.{kind}"
            load(copies, None, f"model.language_model.{name}", t[0])
            load(
                copies, None, f"model.language_model.layers.{layer}.mlp.gate.{kind}", t
            )


def test_the_load_hooks_keep_their_own_layers_shared_experts():
    full = _mxfp8_tensors(torch.Generator().manual_seed(1), 1, 512, 64)
    model = SimpleNamespace(loop_layout=_layout())

    def target(copies, _, name, t):
        glm54.SPEC.load_tensor(copies, model, name, t)

    for load, layer, other in (
        (target, 77, 78),
        (glm54_draft.SPEC.load_tensor, 78, 77),
    ):
        copies: dict = {}
        _load_shared(copies, load, other, full, 3, 8)
        assert not copies
        bf16 = {k: t.to(torch.bfloat16) for k, t in full.items()}
        _load_shared(copies, load, layer, bf16, 3, 8)
        assert not copies  # the MXFP4 checkpoint's shared expert
        _load_shared(copies, load, layer, full, 3, 8)
        assert {k[1] for k in copies} == {layer} and len(copies) == 6
        for (_, _, proj, kind), kept in copies.items():
            t = full[proj, kind][0]
            want = t.chunk(8, 1 if proj == "down" else 0)[3]
            assert torch.equal(kept, want), (proj, kind)


def test_an_mxfp8_shared_expert_joins_the_routed_ones_in_their_layout():
    shuffle = pytest.importorskip("aiter.ops.shuffle")
    from sgl_amd_mono.glm54 import weights

    inter, hidden, tp, rank = 512, 256, 2, 1
    full = _mxfp8_tensors(torch.Generator().manual_seed(2), 257, inter, hidden)
    mine = {
        (proj, kind): t.chunk(tp, 2 if proj == "down" else 1)[rank].contiguous()
        for (proj, kind), t in full.items()
    }

    def served(count):  # the first ``count`` experts as SGLang keeps them for AITER
        both = [torch.cat([mine["gate", k], mine["up", k]], 1)[:count] for k in KINDS]
        down = [mine["down", k][:count].contiguous() for k in KINDS]
        flat = both[1].reshape(-1, both[1].shape[-1])
        return (
            shuffle.shuffle_weight_a16w4(both[0].view(torch.float8_e4m3fn), 16, True),
            shuffle.shuffle_scale_a16w4(flat, count, True),
            shuffle.shuffle_weight_a16w4(down[0].view(torch.float8_e4m3fn), 16, False),
            shuffle.shuffle_scale(down[1].reshape(-1, down[1].shape[-1])),
        )

    KINDS = ("weight", "weight_scale_inv")
    experts = SimpleNamespace(
        **{
            name: torch.nn.Parameter(t, requires_grad=False)
            for name, t in zip(weights.MXFP8_NAMES, served(256))
        }
    )
    moe = SimpleNamespace(experts=experts, shared_experts=SimpleNamespace())
    copies: dict = {}
    assert "were not seen at load" in weights.shared_reason(moe, 5, copies)
    model = SimpleNamespace(loop_layout=_layout())
    shared = {k: t[256:] for k, t in full.items()}

    def load(c, _, name, t):
        glm54.SPEC.load_tensor(c, model, name, t)

    _load_shared(copies, load, 5, shared, rank, tp)
    assert weights.shared_reason(moe, 5, copies) is None
    fused = weights.fuse_shared_expert(moe, 5, copies, 1)
    assert {k[0] for k in copies} == {"shared expert as MXFP8"}  # the shards are freed
    for name, got, want, routed in zip(
        weights.MXFP8_NAMES, fused, served(257), served(256)
    ):
        got, want = got.view(torch.uint8).flatten(), want.view(torch.uint8).flatten()
        assert torch.equal(got, want), name
        at = getattr(experts, name)
        assert at.shape == routed.shape and at.data_ptr() == got.data_ptr(), name
        assert torch.equal(at.view(torch.uint8), routed.view(torch.uint8)), name


class _Op:
    """A pass's launch: records its input and tables, returns the input plus one (slot 0:
    its token ids as rows)."""

    rt = SimpleNamespace(kv_dtype=torch.float8_e4m3fn)

    def __init__(self, slot, calls):
        self.slot, self.calls = slot, calls

    def launch(self, h, caches, cos, sin, step):
        from sgl_amd_mono.glm53.gfx950.config import HIDDEN

        self.calls.append((self.slot, h.flatten()[0].item(), step))
        if h.dim() == 1:
            h = h.float()[:, None].expand(-1, HIDDEN)
        return (h + 1).bfloat16()


class _Head:
    def launch(self, x):
        self.x = x[:, 0].tolist()
        return x[:, :2].float(), (2 * x.float()).bfloat16()


def _interpreted_routed_step():
    """A decode step of three rows at width 4 (the tables and the edges under Triton's
    interpreter). The first damp gate gives 0.5, the second 1."""
    import sglang.srt.model_executor.forward_context as forward_context

    from sgl_amd_mono.glm53.gfx950.config import HIDDEN
    from sgl_amd_mono.glm54.tables import WINDOW, WindowLookup

    layout, calls, boundary = _layout(), [], []
    partner = dict(layout.alias_pairs)

    def kind(i):
        physical = layout.effective_to_physical[i]
        if i in partner:
            return "loop"
        if physical < 3:
            return "dense" if i else "embed"
        return "index" if physical % 4 == 2 else "shared"

    slots = []
    for i in range(layout.effective_layers):
        s = glm54._Slot(i, kind(i), None, None, partner.get(i))
        s.ops[4] = _Op(s, calls)
        slots.append(s)
    lists = sum(s.kind == "index" and layout.is_loop_slot(s.i) for s in slots)
    rotary = SimpleNamespace(
        cos_sin_cache=torch.randn(64, 64), axis_map=torch.zeros(32, dtype=torch.int64)
    )
    attn = SimpleNamespace(rotary_emb=rotary, attn_mqa=None)
    gates = [
        SimpleNamespace(
            weight=torch.zeros(1, HIDDEN, dtype=torch.bfloat16),
            bias=torch.full((1,), bias, dtype=torch.bfloat16),
        )
        for bias in (0.0, 40.0)
    ]
    layer = SimpleNamespace(self_attn=attn)
    processor = mock.Mock(side_effect=lambda ids, h, *_: h)
    lm = SimpleNamespace(
        model=SimpleNamespace(layers=[layer] * 106, loop_damp_gates=gates),
        loop_layout=layout,
        logits_processor=processor,
        lm_head=None,
    )
    rows = glm54._Rows(4, lists, "cpu")
    head, epochs = _Head(), mock.Mock()
    built = glm54._Built(
        lm, slots, {}, {4: head}, {4: epochs}, {4: rows}, "cpu", context_len=64
    )
    built.prewarm()  # leaves nothing a step reads
    S, positions = 3, torch.tensor([5, 9, 30])
    # request r's token t in the full pool: 64 (1 + r) + t, which the window's pool holds
    # at 64 (5 - r) + t
    table = 64 * (1 + torch.arange(S))[:, None] + torch.arange(64)
    fb = SimpleNamespace(
        out_cache_loc=table[torch.arange(S), positions],
        positions=positions,
        mrope_positions=positions.expand(3, S).contiguous(),
    )
    to_window = torch.full((64 * 6 + 1,), -1)
    to_window[table] = 64 * (5 - torch.arange(S))[:, None] + torch.arange(64)
    bank = WindowLookup(
        req_to_token=table.int(),
        req_rows=torch.arange(S),
        tokens_per_req=1,
        out_cache_loc=fb.out_cache_loc,
        positions=positions,
        to_window=to_window,
    )
    backend = SimpleNamespace(
        forward_metadata=SimpleNamespace(real_page_table=torch.zeros(S, 4))
    )
    modules = {
        "sglang.srt.layers.layer_boundary": SimpleNamespace(
            get_attn_tp_context=lambda: SimpleNamespace(
                maybe_input_scattered=lambda fb: contextlib.nullcontext()
            )
        ),
        "sglang.srt.layers.layer_boundary.residual.batch": SimpleNamespace(
            start=lambda fb: boundary.append("start"),
            clear=lambda fb: boundary.append("clear"),
        ),
    }
    key = registry.ShapeKey(forward_mode="decode", batch_size=S, tokens_per_request=1)
    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.object(forward_context, "get_attn_backend", lambda: backend),
        mock.patch.object(glm54, "_window_lookup", lambda *a: bank),
        mock.patch.object(
            glm54._Built, "_bind", staticmethod(lambda slot, dtype: None)
        ),
    ):
        out = built.forward(
            registry.Plan(key=key), torch.tensor([11, 20, 30]), positions, fb
        )
    seen = {s.i: step for s, _, step in calls}
    lists_of = {i: step.topk.data_ptr() for i, step in seen.items()}
    loop = seen[54]
    return {
        "order": [s.i for s, _, _ in calls],
        "inputs": {s.i: h for s, h, _ in calls},
        "tail": head.x,
        "out": [list(out.shape), out[:, 0].tolist()],
        "paired": all(lists_of[d] == lists_of[p] for d, p in layout.alias_pairs),
        "lists": [lists, len({lists_of[i] for i in range(26, 54)})],
        "outside": lists_of[25] == lists_of[0] == lists_of[105]
        and lists_of[0] not in {lists_of[i] for i in range(26, 54)},
        "windows": sorted(i for i, step in seen.items() if step.window is not None),
        "slots": [seen[0].slots.tolist(), loop.slots.tolist()],
        "first_keys": loop.window[:, :2].tolist(),
        "counts": loop.window[:, WINDOW].tolist(),
        "boundary": boundary,
        "epochs": epochs.advance.call_count,
        "reset": built._logits is None,
    }


def test_a_routed_step_runs_every_pass_and_the_edges():
    r = triton_interpreter.run(__file__, "_interpreted_routed_step")
    assert r["order"] == list(range(106))
    # row 0 is token 11 and a pass adds one. The first cycle starts from 11 + 26 = 37 and
    # ends at 65; the second from 37 + (65 - 37) / 2 = 51 and ends at 79; the coda, whose
    # factor is the second gate's, from 51 + (79 - 51) = 79
    got = {int(i): h for i, h in r["inputs"].items()}
    assert [got[i] for i in (0, 25, 26, 53, 54, 81, 82, 105)] == (
        [11, 36, 37, 64, 51, 78, 79, 102]
    )
    assert r["tail"] == [103, 112, 122, 91]  # the pad row's token id is -1
    assert r["out"] == [[3, 6144], [206, 224, 244]]


def test_the_second_cycle_reads_the_first_s_lists_and_its_own_window():
    r = triton_interpreter.run(__file__, "_interpreted_routed_step")
    # an indexer launch of the first cycle fills a list of its own, which its followers
    # and their partners read; the others share the step's
    assert r["paired"] and r["outside"]
    assert r["lists"] == [7, 7]
    assert r["windows"] == list(range(54, 82))
    # rows at positions 5, 9 and 30 of requests in pages 1, 2 and 3 of the full pool, which
    # the window's pool holds at 5, 4 and 3; then a pad row
    assert r["slots"] == [[69, 137, 222, -1], [325, 265, 222, -1]]
    assert r["first_keys"][:3] == [[325, 324], [265, 264], [222, 221]]
    assert r["counts"] == [6, 10, 31, 0]
    assert r["boundary"] == ["start", "clear"] and r["epochs"] == 1 and r["reset"]


def _served_backend():
    """A server's DSA backend on SGLang's hybrid pool, the later cycles in its window
    sub-pool."""
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    pool = object.__new__(SWAKVPool)
    pool.full_to_swa_index_mapping = torch.arange(100)
    return SimpleNamespace(
        kv_layers=SimpleNamespace(plays=lambda layer_id, role: layer_id >= 54),
        token_to_kv_pool=pool,
        req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros(4, 64)),
    )


def test_a_served_step_looks_its_windows_up():
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    backend, later = _served_backend(), SimpleNamespace(layer_id=54)
    fb = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=SimpleNamespace(draft_token_num=4),
        req_pool_indices=torch.arange(2),
        out_cache_loc=torch.arange(8),
        positions=torch.arange(8),
    )
    found = glm54._window_lookup(backend, later, fb)
    assert found.tokens_per_req == 4
    assert found.to_window is backend.token_to_kv_pool.full_to_swa_index_mapping
    # a pool without a window part: the table's slots are the bank's own
    whole = glm54._window_lookup(backend, SimpleNamespace(layer_id=0), fb)
    assert whole.to_window is None
    fb.forward_mode, fb.req_pool_indices = ForwardMode.DECODE, torch.arange(8)
    assert glm54._window_lookup(backend, later, fb).tokens_per_req == 1
    backend.token_to_kv_pool.full_to_swa_index_mapping = None
    with pytest.raises(RuntimeError, match="no slot map"):
        glm54._window_lookup(backend, later, fb)


def test_a_step_past_the_widths_runs_sglang_s_forward():
    calls = []

    class Lm:
        def forward(self, *args):
            calls.append(args)
            return "SGLang's"

    built = object.__new__(glm54._Built)
    built.lm, built.max_rows = Lm(), 12
    key = registry.ShapeKey(
        forward_mode="target_verify", batch_size=4, tokens_per_request=4
    )
    assert built.forward(registry.Plan(key=key), 1, 2, 3) == "SGLang's"
    assert calls == [(1, 2, 3, None, None)]
