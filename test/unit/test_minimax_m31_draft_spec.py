# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1-Flash's DSpark draft spec on gfx942 (``minimax_m31/gfx942/draft.py``), on CPU:
its admission and each refusal, the routed forward (the step's launches, or SGLang's
own forward and why), the binding of the launches' tables, the KV write's routing, and
the SGLang forwards the launches reproduce (pinned by source digest: review the SGLang
change, ``gfx942/draft.py`` and ``gfx942/draft_layer.py`` before repinning one)."""

import hashlib
import inspect
import os
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from sgl_amd_mono.minimax_m31.gfx942 import draft

FNUZ = torch.float8_e4m3fnuz


def _t(*shape, dtype=torch.bfloat16):
    return torch.empty(*shape, device="meta", dtype=dtype)


def _fp8(n, k):
    return NS(
        weight=_t(n, k, dtype=FNUZ),
        weight_scale_inv=_t(n // 128, k // 128, dtype=torch.float32),
        aiter_bpreshuffled=True,
    )


def _layer(i=0):
    a = NS(
        num_heads=16,
        num_kv_heads=1,
        head_dim=128,
        qkv_proj=_fp8(2304, 6144),
        o_proj=_fp8(6144, 2048),
        q_norm=NS(weight=_t(128)),
        k_norm=NS(weight=_t(128)),
        rotary_emb=NS(
            cos_sin_cache=_t(1024, 64, dtype=torch.float32), is_neox_style=True
        ),
        # a quantized checkpoint's layer: both KV scales, 1.0 where it stores none
        attn=NS(
            layer_id=i,
            k_scale=torch.tensor(1.0),
            v_scale=torch.tensor(1.0),
            k_scale_float=1.0,
            v_scale_float=1.0,
        ),
    )
    mlp = NS(
        gate_up_proj=_fp8(6144, 6144),
        down_proj=_fp8(6144, 3072),
        swiglu_limit=7.0,
        swiglu_alpha=1.702,
    )
    return NS(
        decoder_layer=NS(
            self_attn=a,
            mlp=mlp,
            is_layer_sparse=False,
            input_layernorm=NS(weight=_t(6144)),
            post_attention_layernorm=NS(weight=_t(6144)),
        )
    )


def _model():
    return NS(
        gamma=7,
        sample_from_anchor=True,
        layers=[_layer(i) for i in range(5)],
        hidden_norm=NS(weight=_t(6144)),
        norm=NS(weight=_t(6144)),
        config=NS(use_gemma_norm=True),
    )


@pytest.fixture
def served(monkeypatch):
    """A TP4 server of 8 verify tokens a request whose draft window is 4095."""
    state = NS(tp=4, window=4095, tokens=8)
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel", lambda: NS(tp_size=state.tp)
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_spec",
        lambda: NS(speculative_num_draft_tokens=state.tokens),
    )
    monkeypatch.setattr(
        "sglang.srt.speculative.dflash_utils.get_dflash_attention_sliding_window_size",
        lambda config: state.window,
    )
    return state


def test_spec(served):
    spec = draft.SPEC
    assert spec.widths("gfx942") == (7, 14, 21, 28)
    assert spec.devices["gfx942"].tp_sizes == (4,)
    # the DSpark worker's query_token_num: gamma, or gamma + 1 without the anchor
    assert spec.tokens_per_request(_model()) == 7
    assert spec.tokens_per_request(NS(gamma=7, sample_from_anchor=False)) == 8
    served.tokens = None  # the checkpoint's gamma
    assert spec.tokens_per_request(NS(gamma=5, sample_from_anchor=True)) == 5
    assert spec.numerics.bound("kv_write.pool.max_abs") == 0.0
    assert spec.numerics.kind.value == "bitwise"
    assert spec.numerics.bound("window.attn_out.max_abs") == 0.0


def test_admission(served):
    assert draft.SPEC.model_disable_reasons(_model(), None, {}) == []


# A server's lookups, in its order: the plugin's entry point, the target's spec (found
# on every rank before the draft model loads), the draft's. The model's modules pick
# their ISA once, at import, so each ISA is a process of its own.
_LOOKUPS = """
import sgl_amd_mono

try:
    from sglang.kernels.plugin_kernels.amd import spec as registry
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels import spec as registry

isa, backend = {isa!r}, sgl_amd_mono.BACKEND
draft = ["DSparkMiniMaxDraftModel"]
sgl_amd_mono.register_specs()
table = registry.spec_registered(backend=backend, architectures=draft)
target, why = registry.find_spec(
    backend=backend, architectures=["MiniMaxM3SparseForCausalLM"], isa=isa
)
assert target is not None, why
registered = registry.spec_registered(backend=backend, architectures=draft)
found, why = registry.find_spec(backend=backend, architectures=draft, isa=isa)
print("LOOKUPS", table, registered, None if found is None else found.name)
"""


@pytest.mark.parametrize(
    ("isa", "registered", "found"),
    [("gfx942", "True", draft.SPEC.name), ("gfx950", "False", "None")],
)
def test_the_draft_is_registered_with_the_target_on_gfx942_only(isa, registered, found):
    """SGLang installs a draft's forward from two lookups: with a registered spec
    that covers the ISA it builds the launches, with none registered the draft keeps
    its own forward, and with one registered that does not cover the ISA it refuses
    the server. So the spec is registered where its launches are, and nowhere else."""
    done = subprocess.run(
        [sys.executable, "-c", _LOOKUPS.format(isa=isa)],
        env={**os.environ, "SGLANG_AMD_MONO_ARCH": isa},
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("LOOKUPS ")]
    table, with_target, name = lines[-1].split()[1:]
    # the package's table, which every process registers before it knows its device
    assert table == "False"
    # once the target's spec is looked up
    assert (with_target, name) == (registered, found)


def _break(what):
    m = _model()
    a = m.layers[2].decoder_layer.self_attn
    if what == "no anchor":
        m.sample_from_anchor = False
    elif what == "layers":
        m.layers = m.layers[:4]
    elif what == "gemma":
        m.config.use_gemma_norm = False
    elif what == "hidden_norm":
        m.hidden_norm = None
    elif what == "moe":
        m.layers[2].decoder_layer.is_layer_sparse = True
    elif what == "heads":
        a.num_heads = 32
    elif what == "row-major":
        a.qkv_proj.aiter_bpreshuffled = False
    elif what == "fn":
        a.qkv_proj.weight = _t(2304, 6144, dtype=torch.float8_e4m3fn)
    elif what == "scales":
        a.qkv_proj.weight_scale_inv = _t(2304, 192, dtype=torch.float32)
    elif what == "k_norm":
        a.k_norm.weight = _t(128, dtype=torch.float32)
    elif what == "rope":
        a.rotary_emb.is_neox_style = False
    elif what == "rope table":
        a.rotary_emb.cos_sin_cache = _t(1024, 128, dtype=torch.float32)
    elif what == "final norm":
        m.norm.weight = _t(6144, dtype=torch.float32)
    elif what == "o_proj":
        a.o_proj.aiter_bpreshuffled = False
    elif what == "gate_up":
        m.layers[2].decoder_layer.mlp.gate_up_proj = _fp8(1536, 6144)
    elif what == "down":
        m.layers[2].decoder_layer.mlp.down_proj.weight = _t(6144, 3072)
    elif what == "swiglu":
        del m.layers[2].decoder_layer.mlp.swiglu_limit
    elif what == "q_norm":
        a.q_norm.weight = _t(64)
    elif what == "input norm":
        m.layers[2].decoder_layer.input_layernorm.weight = _t(6144, dtype=torch.float32)
    elif what == "post norm":
        m.layers[2].decoder_layer.post_attention_layernorm = None
    return m


@pytest.mark.parametrize(
    ("what", "said"),
    [
        ("no anchor", "draft steps of 8 rows a request"),
        ("layers", "4 draft layers"),
        ("gemma", "Gemma"),
        ("hidden_norm", "hidden_norm.weight"),
        ("moe", "an MoE layer"),
        ("heads", "32 / 1 heads"),
        ("row-major", "qkv_proj is not block FP8"),
        ("fn", "qkv_proj is not block FP8"),
        ("scales", "qkv_proj is not block FP8"),
        ("k_norm", "k_norm.weight"),
        ("rope", "NeoX RoPE"),
        ("rope table", "NeoX RoPE"),
        ("final norm", "norm.weight is not bf16"),
        ("o_proj", "o_proj is not block FP8"),
        ("gate_up", "mlp.gate_up_proj is not block FP8"),
        ("down", "mlp.down_proj is not block FP8"),
        ("swiglu", "SwiGLU-OAI"),
        ("q_norm", "q_norm.weight"),
        ("input norm", "input_layernorm.weight"),
        ("post norm", "post_attention_layernorm.weight"),
    ],
)
def test_refusals(served, what, said):
    reasons = draft.SPEC.model_disable_reasons(_break(what), None, {})
    assert len(reasons) == 1 and said in reasons[0], reasons


def test_refuses_another_tp_window_and_block(served):
    served.tp = 8
    assert "draft TP 8" in draft.SPEC.model_disable_reasons(_model(), None, {})[0]
    served.tp, served.window = 4, 2047
    assert "window left 2047" in draft.SPEC.model_disable_reasons(_model(), None, {})[0]
    served.window, served.tokens = 4095, 6
    assert (
        "draft steps of 5 rows a request"
        in draft.SPEC.model_disable_reasons(_model(), None, {})[0]
    )


# ---------------------------------------------------------------- the forward
class _Layers:
    """The step's launches without a GPU (``DraftLayerRunner``): the tables' bindings
    and the steps asked of it. ``writes``: what a step does to the caches' rows
    ``out_loc`` (the launches write the block's K / V there)."""

    widths = (7, 14, 21, 28)

    def __init__(self):
        from sgl_amd_mono.minimax_m31.gfx942.draft_runner import DraftLayerRunner

        self.step_refusal = DraftLayerRunner.step_refusal
        self.pool_refusal = DraftLayerRunner.pool_refusal
        self.rows, self.sizes, self.binds, self.steps = {}, {}, 0, []
        self.out = torch.zeros(7, 6144, dtype=torch.bfloat16)
        self.writes = None

    def bind(self, row, addresses):
        key = {
            n: (v.data_ptr() if isinstance(v, torch.Tensor) else int(v))
            for n, v in addresses.items()
        }
        sizes = {
            n: v.numel() * v.element_size()
            for n, v in addresses.items()
            if isinstance(v, torch.Tensor)
        }
        if self.rows.get(row) != key or self.sizes.get(row) != sizes:
            self.rows[row], self.sizes[row] = key, sizes
            self.binds += 1

    def bound(self, row, name):
        return self.rows.get(row, {}).get(name, 0)

    def held(self, row, name):
        return self.sizes.get(row, {}).get(name, 0)

    def step(self, x, positions, r2t, seq_lens, rpi, out_loc, slots, max_pos):
        self.steps.append((tuple(x.shape), slots, max_pos))
        if self.writes is not None:
            self.writes(out_loc)
        return self.out


def _served_step(monkeypatch, *, translated=False, seq_dtype=torch.int64, rows=7):
    """A model, its launches and a step as SGLang hands it over."""
    from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind

    model = _model()
    for layer in model.layers:
        dl = layer.decoder_layer
        a = dl.self_attn
        for lin in (a.qkv_proj, a.o_proj, dl.mlp.gate_up_proj, dl.mlp.down_proj):
            lin.weight = torch.zeros(1, dtype=torch.uint8)
            lin.weight_scale_inv = torch.zeros(1)
        for owner, name in (
            (dl, "input_layernorm"),
            (dl, "post_attention_layernorm"),
            (a, "q_norm"),
            (a, "k_norm"),
        ):
            getattr(owner, name).weight = torch.zeros(1, dtype=torch.bfloat16)
        a.rotary_emb.cos_sin_cache = torch.zeros(4096, 64)
    model.norm.weight = torch.zeros(1, dtype=torch.bfloat16)
    hid = torch.zeros(rows, 6144, dtype=torch.bfloat16)
    model.forward_embed = lambda ids: hid
    pools = [
        (
            torch.zeros(64, 1, 128, dtype=torch.bfloat16),
            torch.zeros(64, 1, 128, dtype=torch.bfloat16),
        )
        for _ in range(5)
    ]
    backend = NS(
        kv_layers=NS(
            read=lambda lid: NS(key=lambda: pools[lid][0], value=lambda: pools[lid][1])
        ),
        req_to_token=torch.zeros(4, 32, dtype=torch.int32),
        runner_ids=NS(reads_are_translated=translated),
        window_lengths={IdSpaceKind.FULL.value: 4095},
        dcp_size=1,
        token_to_kv_pool=object(),
        _use_dflash_draft_verify=True,
        verify_reads_window_kv_only=False,
    )
    batch = NS(
        seq_lens=torch.zeros(rows // 7, dtype=seq_dtype),
        req_pool_indices=torch.zeros(rows // 7, dtype=torch.int64),
        out_cache_loc=torch.arange(rows, dtype=torch.int64),
        spec_info=None,
    )
    monkeypatch.setattr(
        "sglang.srt.model_executor.forward_context.get_attn_backend", lambda: backend
    )
    # no device here: an eager step
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    stock = []
    layers = _Layers()

    def writes(out_loc):
        # the block's K / V of this stand-in: the zeros its SGLang forward leaves
        for pair in pools:
            for buf in pair:
                buf[out_loc] = 0

    layers.writes = writes
    built = draft._Draft(
        model, lambda *a, **kw: stock.append(a) or "stock", layers, NS()
    )
    built._sig = torch.zeros(1)  # the SwiGLU table, made on the GPU at a build
    built.bind()
    ids = torch.zeros(rows, dtype=torch.int64)
    positions = torch.zeros(rows, dtype=torch.int64)
    return NS(
        built=built,
        layers=layers,
        stock=stock,
        backend=backend,
        batch=batch,
        pools=pools,
        args=(NS(key=None), ids, positions, batch),
    )


def test_forward_runs_the_launches(monkeypatch, caplog):
    s = _served_step(monkeypatch)
    weights_bound = s.layers.binds
    assert weights_bound == 6  # the entry's table and the five layers'
    with caplog.at_level("INFO", logger=draft.logger.name):
        out = s.built.forward(*s.args)
    # the line a run's summary counts the launches of a step from
    assert "draft, 7 rows: 6 launches (the entry's and one a layer)" in caplog.text
    assert draft.STEP_LINE % (7, draft.STEP_LAUNCHES) in caplog.text
    assert out.next_token_logits is None and out.hidden_states is s.layers.out
    assert s.layers.steps == [((7, 6144), 64, 4096)] and s.stock == []
    # the first step bound the five layers' pools, a second one finds them bound
    assert s.layers.binds == weights_bound + 5
    assert s.layers.bound(3, "k_cache") == s.pools[2][0].data_ptr()
    assert s.layers.bound(3, "v_cache") == s.pools[2][1].data_ptr()
    s.built.forward(*s.args)
    assert s.layers.binds == weights_bound + 5 and len(s.layers.steps) == 2


def test_forward_binds_what_each_launch_reads(monkeypatch):
    s = _served_step(monkeypatch)
    s.built.forward(*s.args)
    dls = [layer.decoder_layer for layer in s.built.model.layers]
    rows = s.layers.rows
    # the entry reads layer 0's front, layer i's launch its own half and layer i + 1's
    # front, the last one the final norm
    assert set(rows[0]) == {"norm2_w", "w_qkv", "s_qkv", "q_w", "k_w", "rope"}
    assert rows[0]["norm2_w"] == dls[0].input_layernorm.weight.data_ptr()
    assert rows[2]["wo"] == dls[1].self_attn.o_proj.weight.data_ptr()
    assert rows[2]["norm_w"] == dls[1].post_attention_layernorm.weight.data_ptr()
    assert rows[2]["w_dn"] == dls[1].mlp.down_proj.weight.data_ptr()
    assert rows[2]["norm2_w"] == dls[2].input_layernorm.weight.data_ptr()
    assert rows[2]["w_qkv"] == dls[2].self_attn.qkv_proj.weight.data_ptr()
    assert rows[2]["q_w"] == dls[2].self_attn.q_norm.weight.data_ptr()
    assert rows[5]["norm2_w"] == s.built.model.norm.weight.data_ptr()
    assert "w_qkv" not in rows[5] and rows[5]["k_cache"] == s.pools[4][0].data_ptr()


@pytest.mark.parametrize(
    ("scales", "floats"),
    [
        # a checkpoint without a quantization config: no scales
        ((None, None), (None, None)),
        # one scale only: SGLang's attention reads with 1 and 1
        ((torch.tensor(2.0), None), (2.0, None)),
    ],
)
def test_forward_runs_the_launches_whatever_unit_kv_scales(monkeypatch, scales, floats):
    """The launches take a layer where SGLang's attention reads its cache with scales
    of 1 (``TritonAttnBackend.forward_extend``): the stand-in's both at 1.0, as a
    quantized checkpoint without stored scales loads, and these."""
    s = _served_step(monkeypatch)
    for layer in s.built.model.layers:
        attn = layer.decoder_layer.self_attn.attn
        attn.k_scale, attn.v_scale = scales
        attn.k_scale_float, attn.v_scale_float = floats
    out = s.built.forward(*s.args)
    assert out.hidden_states is s.layers.out and len(s.layers.steps) == 1
    assert s.stock == []


@pytest.mark.parametrize(
    ("why", "said"),
    [
        ("translated", "translates read ids"),
        ("seq_lens", "seq_lens"),
        ("rows", "35 rows"),
        ("out_cache_loc", "out_cache_loc None"),
        ("pool", "draft layer 1: K pool"),
        ("k_scale", "draft layer 3 reads its KV with scales (2.0, 1.0)"),
        ("mask", "a custom mask"),
        ("embeds", "input_embeds"),
    ],
)
def test_forward_keeps_sglang_forward(monkeypatch, caplog, why, said):
    """A step the launches cannot read as it is runs SGLang's own forward, with the
    step's arguments, and the log says why."""
    s = _served_step(
        monkeypatch,
        translated=why == "translated",
        seq_dtype=torch.int32 if why == "seq_lens" else torch.int64,
        rows=35 if why == "rows" else 7,
    )
    kw = {}
    if why == "out_cache_loc":
        s.batch.out_cache_loc = None
    elif why == "pool":
        s.pools[1] = (torch.zeros(64, 1, 128), s.pools[1][1])
    elif why == "k_scale":
        s.built.model.layers[3].decoder_layer.self_attn.attn.k_scale_float = 2.0
    elif why == "mask":
        s.batch.spec_info = NS(custom_mask=torch.zeros(1))
    elif why == "embeds":
        kw["input_embeds"] = torch.zeros(7, 6144)
    with caplog.at_level("INFO", logger=draft.logger.name):
        out = s.built.forward(*s.args, **kw)
    assert out == "stock" and s.layers.steps == [] and len(s.stock) == 1
    want = (*s.args[1:], kw.get("input_embeds"))
    assert len(s.stock[0]) == 4 and all(a is b for a, b in zip(s.stock[0], want))
    assert "7 rows: no launch: SGLang's forward (" in caplog.text.replace(
        "35 rows", "7 rows"
    )
    assert said in caplog.text


def test_the_lines_a_served_draft_logs():
    """The serving test finds the draft's steps and its KV write by these lines; it
    builds them from the names here."""
    assert draft.STEP_LINE % (14, draft.STEP_LAUNCHES) == (
        "monokernel: MiniMax-M3.1 draft, 14 rows: 6 launches (the entry's and one a "
        "layer)"
    )
    assert draft.STEP_LINE % (7, draft.STEP_STOCK % "input_embeds") == (
        "monokernel: MiniMax-M3.1 draft, 7 rows: no launch: SGLang's forward "
        "(input_embeds)"
    )
    assert draft.KV_LINE % draft.KV_LAUNCH == (
        "monokernel: MiniMax-M3.1 draft KV write: one launch after the fc gather"
    )
    assert draft.KV_LINE % (draft.KV_STOCK % "another rank disagrees") == (
        "monokernel: MiniMax-M3.1 draft KV write: SGLang's ops (another rank disagrees)"
    )


@pytest.mark.parametrize(
    "own, others, said",
    [
        (None, 1, "one launch after the fc gather"),
        ("row 3 of 8 differs", 1, "SGLang's ops (row 3 of 8 differs)"),
        (RuntimeError("no kernel"), 1, "SGLang's ops (RuntimeError: no kernel)"),
        (None, 0, "SGLang's ops (another rank disagrees)"),
    ],
)
def test_the_kv_write_is_the_launch_where_every_rank_agrees(
    monkeypatch, caplog, own, others, said
):
    """The first eager KV write holds the launch to SGLang's ops on this rank, and
    the ranks take the worst verdict: the launch is bound only where all agree, and
    the line says whose the write is."""
    s = _served_step(monkeypatch)
    rows = [(None, None, None, torch.zeros(64, 1, 128))] * 5
    monkeypatch.setattr(draft, "_layer_rows", lambda model, pool: (rows, None))

    def verdict(rows):
        if isinstance(own, Exception):
            raise own
        return own

    s.built._kv_disagrees = verdict
    # the other ranks' verdicts: the minimum over the group
    monkeypatch.setattr(
        "torch.distributed.all_reduce", lambda t, op=None, group=None: t.mul_(others)
    )
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel",
        lambda: NS(tp_group=NS(cpu_group=None)),
    )
    bound = []
    s.built.runner.bind_layers = bound.append
    with caplog.at_level("INFO", logger=draft.logger.name):
        agreed = s.built._kv_agrees(object())
    assert agreed == (own is None and others == 1)
    assert draft.KV_LINE % said in caplog.text
    if agreed:
        assert said == draft.KV_LAUNCH and bound == [rows]
        assert s.built._kv_rows is rows and s.built._kv_slots == 64
    else:
        assert bound == [] and s.built._kv_rows is None


def test_check_mode_compares_an_eager_step_with_sglangs_forward(monkeypatch, caplog):
    """SGLANG_AMD_MONO_CHECK=1: SGLang's forward runs first on the same step, the log
    says how many of the launches' hidden states are not its bytes; a capture runs
    the launches only."""
    monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", "1")
    s = _served_step(monkeypatch)
    assert s.built.check
    calls = []
    want = torch.ones(7, 6144, dtype=torch.bfloat16)

    def stock(*a, **kw):
        calls.append(len(s.layers.steps))  # the launches' steps so far
        return NS(hidden_states=want)

    s.built.stock = stock
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel", lambda: NS(tp_size=1)
    )
    # the stand-in's base logits: a row's first four hidden values
    s.built.model.compute_base_logits = lambda h: (h[:, :4], None)
    # SGLang's bytes: a line on rank 0, not a warning
    s.layers.out = want.clone()
    with caplog.at_level("INFO", logger=draft.logger.name):
        s.built.forward(*s.args)
    assert "draft step 1 of 7 rows against SGLang's own forward" in caplog.text
    assert "0 of 43008 values differ" in caplog.text
    assert "hidden states of norm 207.4 differ by 0.0000" in caplog.text
    assert "so far 0 values in 0 of 1 steps" in caplog.text
    # the block's K / V rows of the five layers' caches: 7 rows of 128, K and V
    assert "cache rows: 0 of 8960 values differ, so far 0" in caplog.text
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    assert "check violation" not in caplog.text
    calls.clear()
    caplog.clear()
    # one bf16 one step off: a warning that counts it
    off = want.clone()
    off.view(torch.int16)[2, 5] ^= 1
    s.layers.out = off
    with caplog.at_level("WARNING", logger=draft.logger.name):
        s.built.forward(*s.args)
    assert "draft step 2 of 7 rows" in caplog.text
    assert "1 of 43008 values differ" in caplog.text
    assert "so far 1 values in 1 of 2 steps" in caplog.text
    # and the line the other models' checks log, an error
    said = [r for r in caplog.records if "check violation" in r.getMessage()]
    assert [r.levelname for r in said] == ["ERROR"]
    assert (
        said[0]
        .getMessage()
        .startswith(
            "monokernel check violation: rank 0, draft step 2 of 7 rows: 1 of 43008 "
            "hidden-state values and 0 of 8960 cache-row values differ"
        )
    )
    calls.clear()
    caplog.clear()
    ours = want.float() * 1.5
    ours[3, 1] = 9.0  # row 3's most likely token is another one
    s.layers.out = ours.bfloat16()
    with caplog.at_level("INFO", logger=draft.logger.name):
        out = s.built.forward(*s.args)
    assert out.hidden_states is s.layers.out and calls == [2]  # SGLang's ran first
    assert "draft step 3 of 7 rows against SGLang's own forward" in caplog.text
    assert "43008 of 43008 values differ" in caplog.text
    assert "differ by 0.50" in caplog.text and "(request 0, position 3)" in caplog.text
    assert "base candidates the same in 6 of 7 rows, so far 20 of 21" in caplog.text
    # a value that is not finite where SGLang's is: a warning on any rank
    s.layers.out = s.layers.out.clone()
    s.layers.out[0, 0] = float("nan")
    caplog.clear()
    with caplog.at_level("WARNING", logger=draft.logger.name):
        s.built.forward(*s.args)
    assert "1 values finite in one only" in caplog.text
    # a capture does not run SGLang's forward
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    s.built.forward(*s.args)
    assert len(calls) == 2
    # base logits that cannot be had end the candidates' comparison, not the check
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    s.built.model.compute_base_logits = lambda h: 1 / 0
    caplog.clear()
    with caplog.at_level("INFO", logger=draft.logger.name):
        s.built.forward(*s.args)
    assert "the base candidates cannot be compared (ZeroDivisionError" in caplog.text
    assert "base candidates the same in ? of 7 rows" in caplog.text and s.built.check
    # SGLang's forward failing next to the launches is the step's failure: a rank that
    # dropped its checks alone would leave the others waiting in its all-reduces
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    s.built.stock = lambda *a, **kw: 1 / 0
    steps = len(s.layers.steps)
    with pytest.raises(ZeroDivisionError):
        s.built.forward(*s.args)
    assert s.built.check and len(s.layers.steps) == steps


def test_check_mode_holds_the_blocks_cache_rows(monkeypatch, caplog):
    """SGLang's forward writes the block's K / V rows first, so check mode fills them
    with other bytes before the launches: launches that leave a row alone, or write
    another value, are counted, and a row left alone gets SGLang's bytes back."""
    monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", "1")
    s = _served_step(monkeypatch)
    want = torch.ones(7, 6144, dtype=torch.bfloat16)
    s.built.stock = lambda *a, **kw: NS(hidden_states=want)
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel", lambda: NS(tp_size=1)
    )
    s.built.model.compute_base_logits = lambda h: (h[:, :4], None)
    s.layers.out = want.clone()
    # launches that leave the caches alone: every value of the block's rows differs
    writes, s.layers.writes = s.layers.writes, None
    with caplog.at_level("WARNING", logger=draft.logger.name):
        s.built.forward(*s.args)
    assert "draft step 1 of 7 rows" in caplog.text
    assert "0 of 43008 values differ" in caplog.text
    # 7 rows of K and of V in each of the five layers' caches
    assert (
        "cache rows: 8960 of 8960 values differ, 70 rows not written, SGLang's kept, "
        "so far 8960" in caplog.text
    )
    assert (
        "monokernel check violation: rank 0, draft step 1 of 7 rows: 0 of 43008 "
        "hidden-state values and 8960 of 8960 cache-row values differ" in caplog.text
    )
    assert all(not buf[:7].any() for pair in s.pools for buf in pair)
    caplog.clear()

    # one bf16 of one layer's K one step off
    def one_off(out_loc):
        writes(out_loc)
        s.pools[3][0].view(torch.int16)[4, 0, 9] ^= 1

    s.layers.writes = one_off
    with caplog.at_level("WARNING", logger=draft.logger.name):
        s.built.forward(*s.args)
    # a row the launches wrote keeps their bytes, as it would without the check
    assert "cache rows: 1 of 8960 values differ, so far 8961" in caplog.text
    assert int(s.pools[3][0].view(torch.int16)[4, 0, 9]) == 1
    s.pools[3][0].zero_()
    # hidden states of another shape than SGLang's: the rows the launches left alone
    # still get SGLang's bytes back
    s.layers.writes, out = None, s.layers.out
    s.layers.out = torch.zeros(7, 12, dtype=torch.bfloat16)
    caplog.clear()
    with caplog.at_level("WARNING", logger=draft.logger.name):
        s.built.forward(*s.args)
    assert "hidden states (7, 12), SGLang's (7, 6144); cache rows: 8960 of 8960" in (
        caplog.text
    )
    assert (
        "monokernel check violation: rank 0, draft step 3 of 7 rows: hidden states "
        "(7, 12), SGLang's (7, 6144)" in caplog.text
    )
    assert all(not buf[:7].any() for pair in s.pools for buf in pair)
    s.layers.out = out
    # a row outside the caches is not compared (the launches clamp it)
    s.layers.writes = None
    s.batch.out_cache_loc[0] = 64
    caplog.clear()
    with caplog.at_level("INFO", logger=draft.logger.name):
        s.built.forward(*s.args)
    # the step of another shape is one of the four, and one that differed: its
    # cache rows are in the total, its hidden states have no count
    assert "draft step 4 of 7 rows" in caplog.text
    assert "so far 0 values in 1 of 4 steps" in caplog.text
    assert "cache rows: 0 of 0 values differ, so far 17921" in caplog.text
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    assert "check violation" not in caplog.text


def test_check_mode_says_when_a_step_holds_nothing(monkeypatch, caplog):
    """The warm-up of a graph capture runs on zero embeddings: zero states on both
    sides. The line gives the norm of SGLang's states, and rows that are zero on both
    sides are the same rows."""
    monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", "1")
    s = _served_step(monkeypatch)
    want = torch.zeros(7, 6144, dtype=torch.bfloat16)
    s.built.stock = lambda *a, **kw: NS(hidden_states=want)
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel", lambda: NS(tp_size=1)
    )
    s.built.model.compute_base_logits = lambda h: (h[:, :4], None)
    s.layers.out = want.clone()
    with caplog.at_level("INFO", logger=draft.logger.name):
        s.built.forward(*s.args)
    assert "0 of 43008 values differ (hidden states of norm 0 differ" in caplog.text
    assert "smallest row cosine 1.000000" in caplog.text
    assert "cache rows: 0 of 8960 values differ" in caplog.text
    # a warm-up names one cache row for every row of the step: either forward's last
    # write of it may be any row's, so the rows are not compared
    s.batch.out_cache_loc.zero_()
    caplog.clear()
    with caplog.at_level("INFO", logger=draft.logger.name):
        s.built.forward(*s.args)
    assert "cache rows: 0 of 0 values differ" in caplog.text


def test_forward_does_not_bind_in_a_capture(monkeypatch):
    """A graph capture reads the tables; a pool that moved since they were bound sends
    the step to SGLang's forward instead of a host write the graph would replay."""
    s = _served_step(monkeypatch)
    s.built.forward(*s.args)
    binds = s.layers.binds
    s.pools[2] = (torch.zeros(64, 1, 128, dtype=torch.bfloat16), s.pools[2][1])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert s.built.forward(*s.args) == "stock" and s.layers.binds == binds
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert s.built.forward(*s.args) != "stock" and s.layers.binds == binds + 1


def test_kv_write_keeps_sglang_calls_it_does_not_take():
    """A prefill's injection (no commit lengths), projected hiddens and widths the
    launch is not built for go to SGLang's function, unchanged."""
    built = draft._Draft(NS(), None, NS(), NS(_kv={8: None, 16: None}))
    seen = []

    def orig(**kw):
        seen.append(sorted(kw))

    hidden = torch.zeros(8, 30720, dtype=torch.bfloat16)
    pos = torch.zeros(8, dtype=torch.int64)
    loc = torch.zeros(1, 8, dtype=torch.int64)
    commit = torch.zeros(1, dtype=torch.int32)
    base = dict(target_hidden=hidden, pool=None, positions=pos, cache_loc=loc.view(-1))
    built.write_target_hidden_kv(orig, **base)
    built.write_target_hidden_kv(
        orig,
        **base,
        cache_loc_2d=loc,
        commit_lens=commit,
        target_hidden_is_projected=True,
    )
    built.write_target_hidden_kv(
        orig,
        **{**base, "target_hidden": hidden[:5], "positions": pos[:5]},
        cache_loc_2d=loc,
        commit_lens=commit,
    )
    built.write_target_hidden_kv(
        orig, **base, cache_loc_2d=loc, commit_lens=commit.to(torch.int64)
    )
    assert len(seen) == 4 and built._kv_ok is None


def _kv_write(monkeypatch, check):
    """A draft whose KV write launch is bound to two layers' pools, a verify step's
    write of one request with 5 rows committed, and SGLang's own ops for it."""
    if check:
        monkeypatch.setenv("SGLANG_AMD_MONO_CHECK", "1")
    else:
        monkeypatch.delenv("SGLANG_AMD_MONO_CHECK", raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    pools = [
        tuple(torch.zeros(32, 1, 128, dtype=torch.bfloat16) for _ in range(2))
        for _ in range(2)
    ]
    attn = NS(rotary_emb=NS(cos_sin_cache=torch.zeros(64, 64)))
    model = NS(
        layers=[NS(decoder_layer=NS(self_attn=attn))],
        fc=lambda hidden: (hidden[:, :6144],),
        _fc_gatherer=lambda x: x,
        hidden_norm=NS(weight=torch.zeros(1, dtype=torch.bfloat16)),
    )
    s = NS(pools=pools, launches=0, stock=0, pool=object())
    s.loc = torch.tensor([[3, 9, 4, 7, 20, 0, 0, 0]])
    s.commit = torch.tensor([5], dtype=torch.int32)
    s.idx = s.loc[0, :5]

    def rows_of(layer, which):
        """SGLang's bytes of a layer's committed K (0) or V (1) rows."""
        base = torch.arange(5 * 128, dtype=torch.float32).view(5, 1, 128)
        return (base + 1000 * layer + 500 * which + 1).bfloat16()

    def orig(**kw):
        s.stock += 1
        for i, pair in enumerate(pools):
            for which, buf in enumerate(pair):
                buf[s.idx] = rows_of(i, which)

    def launch(*a):
        s.launches += 1
        s.write(pools)

    s.rows_of, s.orig = rows_of, orig
    s.built = draft._Draft(model, None, NS(), NS(_kv={8: None}, write_kv=launch))
    s.built._kv_ok, s.built._kv_pool, s.built._kv_slots = True, s.pool, 32
    s.built._kv_rows = [(None, None, None, k, v) for k, v in pools]
    s.kw = dict(
        target_hidden=torch.zeros(8, 30720, dtype=torch.bfloat16),
        pool=s.pool,
        positions=torch.zeros(8, dtype=torch.int64),
        cache_loc=s.loc.view(-1),
        cache_loc_2d=s.loc,
        commit_lens=s.commit,
    )
    return s


def test_check_mode_holds_a_kv_write_to_sglangs_rows(monkeypatch, caplog):
    """SGLANG_AMD_MONO_CHECK=1: SGLang's own ops run first, the rows the write commits
    are filled with other bytes, and the log says how many values the launch then
    writes otherwise; a row the launch leaves alone gets SGLang's bytes back."""
    s = _kv_write(monkeypatch, check=True)
    values = 2 * 2 * 5 * 128  # layers, K and V, committed rows, the head's width

    def as_sglang(pools):
        # what a launch that leaves a row alone would leave: not SGLang's bytes
        assert all(
            not torch.equal(buf[s.idx], s.rows_of(i, which))
            for i, pair in enumerate(pools)
            for which, buf in enumerate(pair)
        )
        for i, pair in enumerate(pools):
            for which, buf in enumerate(pair):
                buf[s.idx] = s.rows_of(i, which)

    s.write = as_sglang
    with caplog.at_level("INFO", logger=draft.logger.name):
        s.built.write_target_hidden_kv(s.orig, **s.kw)
    assert (s.stock, s.launches) == (1, 1)
    assert "draft KV write 1 of 8 rows, 5 committed, against SGLang's own ops" in (
        caplog.text
    )
    assert f"0 of {values} values differ (rows of norm " in caplog.text
    assert "rows of norm 0)" not in caplog.text
    assert "so far 0 values in 0 of 1 writes" in caplog.text
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    assert "check violation" not in caplog.text
    # the rows the write did not commit are as they were
    assert not s.pools[0][0][0].any() and not s.pools[1][1][0].any()
    caplog.clear()

    # a launch that writes nothing: every value differs, and the rows get SGLang's
    s.write = lambda pools: None
    with caplog.at_level("WARNING", logger=draft.logger.name):
        s.built.write_target_hidden_kv(s.orig, **s.kw)
    assert f"{values} of {values} values differ" in caplog.text
    # and the line the other models' checks log, an error
    said = [r for r in caplog.records if "check violation" in r.getMessage()]
    assert [r.levelname for r in said] == ["ERROR"]
    assert (
        said[0]
        .getMessage()
        .startswith(
            f"monokernel check violation: rank 0, draft KV write 2 of 8 rows: {values} "
            f"of {values} values of the committed rows differ"
        )
    )
    # 5 rows of K and of V in each of the two layers' pools
    assert "20 rows not written, SGLang's kept" in caplog.text
    assert f"so far {values} values in 1 of 2 writes" in caplog.text
    assert torch.equal(s.pools[1][1][s.idx], s.rows_of(1, 1))
    caplog.clear()

    # one bf16 of one layer's V one step off
    def one_off(pools):
        as_sglang(pools)
        pools[1][1].view(torch.int16)[7, 0, 5] ^= 1

    s.write = one_off
    with caplog.at_level("WARNING", logger=draft.logger.name):
        s.built.write_target_hidden_kv(s.orig, **s.kw)
    # a row the launch wrote keeps its bytes, as it would without the check
    assert f"1 of {values} values differ (rows of norm " in caplog.text
    assert f"draft KV write 3 of 8 rows: 1 of {values} values of the committed" in (
        caplog.text
    )
    assert "not written" not in caplog.text
    assert f"so far {values + 1} values in 2 of 3 writes" in caplog.text
    assert not torch.equal(s.pools[1][1][s.idx], s.rows_of(1, 1))
    caplog.clear()

    # a committed row named twice is not compared: either write may be the last
    s.write = lambda pools: None
    s.kw["cache_loc_2d"] = torch.tensor([[3, 9, 3, 7, 20, 0, 0, 0]])
    stock = s.stock
    with caplog.at_level("WARNING", logger=draft.logger.name):
        s.built.write_target_hidden_kv(s.orig, **s.kw)
    assert "named twice; this write is not compared" in caplog.text
    assert s.stock == stock and s.built.check
    s.kw["cache_loc_2d"] = s.loc
    caplog.clear()

    # a write that commits nothing holds nothing, and says so
    s.write = lambda pools: None
    s.kw["commit_lens"] = torch.zeros(1, dtype=torch.int32)
    with caplog.at_level("INFO", logger=draft.logger.name):
        s.built.write_target_hidden_kv(s.orig, **s.kw)
    assert "0 committed" in caplog.text and "0 of 0 values differ (rows of norm 0)" in (
        caplog.text
    )
    s.kw["commit_lens"] = s.commit
    caplog.clear()

    # a graph capture runs the launch only
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    s.write = lambda pools: None
    stock = s.stock
    s.built.write_target_hidden_kv(s.orig, **s.kw)
    assert s.stock == stock
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # SGLang's ops failing next to the launch are the write's failure: a rank that
    # dropped its checks alone would leave the others waiting in their gather
    def broken(**kw):
        raise ZeroDivisionError("x")

    launches = s.launches
    with pytest.raises(ZeroDivisionError):
        s.built.write_target_hidden_kv(broken, **s.kw)
    assert s.launches == launches and s.built.check


def test_a_kv_write_runs_the_launch_alone_without_check_mode(monkeypatch):
    s = _kv_write(monkeypatch, check=False)
    s.write = lambda pools: None
    s.built.write_target_hidden_kv(s.orig, **s.kw)
    assert (s.stock, s.launches) == (0, 1)


# ---------------------------------------------------------------- forward drift
# SGLang 7ee124b527 (the 20261219 ROCm image)
PINNED = {
    ("dspark_minimax", "MiniMaxDraftBackbone", "forward"): "3520c69312c43704",
    (
        "dspark_minimax",
        "MiniMaxDraftBackbone",
        "project_target_hidden",
    ): "6c0b552a9fb75af9",
    ("dspark_minimax", "DSparkMiniMaxLayer", "forward"): "ed1c679dd49fbace",
    ("dspark_minimax", "DSparkMiniMaxAttention", "kv_proj_only"): "790480eebd399bc8",
    ("minimax_m3", "MiniMaxM3DecoderLayer", "forward"): "0ed037c596a2bc88",
    ("minimax_m3", "MiniMaxM3Attention", "forward"): "9e3d5b85f208212e",
    ("minimax_m3", "MiniMaxM3Attention", "forward_core"): "0db6f62366fc71a3",
    ("minimax_m3", "MiniMaxM3Attention", "forward_prepare"): "d2711639380df95c",
    ("minimax_m3", "MiniMaxM3Attention", "_qk_norm_rope"): "a67722a4393c482d",
    ("minimax_m3", "MiniMaxM3MLP", "forward"): "757da13f6b47016f",
    ("dspark", "DSparkDraftMixin", "write_target_hidden_kv"): "d2a0cfb672b69d9a",
}


@pytest.mark.parametrize(("module", "cls", "method"), sorted(PINNED))
def test_served_forward(module, cls, method):
    import importlib

    mod = importlib.import_module(f"sglang.srt.models.{module}")
    code = inspect.getsource(getattr(getattr(mod, cls), method))
    digest = hashlib.sha256(code.encode()).hexdigest()[:16]
    assert digest == PINNED[module, cls, method], (
        f"{cls}.{method} changed to {digest}. Review minimax_m31/gfx942/draft.py's forward "
        "and its KV write against the SGLang change before repinning."
    )
