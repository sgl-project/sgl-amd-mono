"""The DeepSeek-V4.1 gfx1250 step kernel's host side on CPU: the checkpoint copies' layouts,
the page tables and lookback window it builds from SGLang's tensors, the FP4 index keys
it addresses (held to SGLang's own gfx1250 writer under Triton's interpreter), its
configuration refusals, and its spec's selection on gfx1250."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import triton_interpreter

from sgl_amd_mono.deepseek_v41.gfx1250 import (
    ckpt,
    config,
    iod_place,
    records,
    spec,
    tables,
)
from sgl_amd_mono.deepseek_v41.gfx1250 import weights as W
from sgl_amd_mono.deepseek_v41.gfx1250.inputs import StepPages, engram_lookback
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import dims as D
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import iod_layout

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- checkpoint copies
def test_gate_and_up_rows_alternate_after_padding():
    gate = torch.arange(16 * 3).view(16, 3).to(torch.uint8)
    up = (100 + torch.arange(16 * 3)).view(16, 3).to(torch.uint8)
    out = ckpt.interleave_gate_up(gate, up, 24, 7)
    assert out.shape == (48, 3)
    assert torch.equal(out[0:32:2], gate) and torch.equal(out[1:32:2], up)
    assert (out[32:] == 7).all()  # the padded rows of both halves


def test_the_16x16_shuffle_is_aiters_tile_order():
    n, kb = 32, 64
    w = torch.randint(0, 256, (n, kb), dtype=torch.uint8)
    out = ckpt.shuffle_16x16(w).view(-1)
    for r, c in [(0, 0), (5, 17), (16, 33), (31, 63), (7, 40)]:
        # [N / 16][Kb / 32][2][16 rows][16 B]
        at = (
            (((r // 16) * (kb // 32) + c // 32) * 2 + (c % 32) // 16) * 256
            + (r % 16) * 16
            + c % 16
        )
        assert out[at] == w[r, c]


def test_scales_go_n32k4():
    n, kc = 64, 8
    s = torch.randint(0, 256, (n, kc), dtype=torch.uint8)
    out = ckpt.scales_n32k4(s)
    assert out.shape == (n // 32, kc * 32)
    for r, k in [(0, 0), (33, 5), (63, 7), (17, 2)]:
        assert out[r // 32, (k // 4) * 128 + (r % 32) * 4 + k % 4] == s[r, k]


def test_an_experts_w13_and_w2_have_the_kernels_shapes_and_pads():
    I, H, PAD = D.MOE_I, D.HID, D.MOE_IPAD
    g = torch.randint(0, 256, (I, H // 2), dtype=torch.uint8)
    u = torch.randint(0, 256, (I, H // 2), dtype=torch.uint8)
    gs = torch.randint(0, 256, (I, H // 32), dtype=torch.uint8)
    us = torch.randint(0, 256, (I, H // 32), dtype=torch.uint8)
    w13, s13 = ckpt.routed_w13(g, u, gs, us)
    assert w13.shape == (2 * PAD, H // 2) and s13.shape == (2 * PAD // 32, H // 32 * 32)
    d = torch.randint(0, 256, (H, I // 2), dtype=torch.uint8)
    ds = torch.randint(0, 256, (H, I // 32), dtype=torch.uint8)
    w2, s2 = ckpt.routed_w2(d, ds)
    assert w2.shape == (H, PAD // 2) and s2.shape == (H // 32, PAD // 32 * 32)
    # the unshuffled down: the rank's K columns, then zeros; its scales, then the code of 1.0
    raw = (
        w2.view(H // 16, PAD // 64, 2, 16, 16)
        .permute(0, 3, 1, 2, 4)
        .reshape(H, PAD // 2)
    )
    assert torch.equal(raw[:, : I // 2], d) and (raw[:, I // 2 :] == 0).all()
    raws = s2.view(H // 32, PAD // 128, 32, 4).permute(0, 2, 1, 3).reshape(H, PAD // 32)
    assert (
        torch.equal(raws[:, : I // 32], ds)
        and (raws[:, I // 32 :] == ckpt.SCALE_PAD).all()
    )


def test_an_expert_stack_fills_in_any_order():
    # the stack's widths are the kernels' (dims at import: TP4, or overrides.TP)
    E, tp, rank = 2, D.TP, 1
    full = {
        "w1": (
            torch.randint(0, 256, (D.MOE_INTER, D.HID // 2), dtype=torch.uint8),
            torch.randint(0, 256, (D.MOE_INTER, D.HID // 32), dtype=torch.uint8),
        ),
        "w3": (
            torch.randint(0, 256, (D.MOE_INTER, D.HID // 2), dtype=torch.uint8),
            torch.randint(0, 256, (D.MOE_INTER, D.HID // 32), dtype=torch.uint8),
        ),
        "w2": (
            torch.randint(0, 256, (D.HID, D.MOE_INTER // 2), dtype=torch.uint8),
            torch.randint(0, 256, (D.HID, D.MOE_INTER // 32), dtype=torch.uint8),
        ),
    }
    copies, experts = {}, {"layers.3": E}
    names = [
        (e, w, k)
        for e in range(E)
        for w in ("w2", "w3", "w1")
        for k in ("scale", "weight")
    ]
    for e, w, kind in names[::-1]:
        t = full[w][0 if kind == "weight" else 1]
        ckpt.keep(
            copies, f"layers.3.ffn.experts.{e}.{w}.{kind}", t, rank, tp, "cpu", experts
        )
    stack = copies[(ckpt.EXPERTS_KIND, "layers.3")]
    assert stack.complete()
    I = D.MOE_I
    want13, codes13 = ckpt.routed_w13(
        full["w1"][0][rank * I : (rank + 1) * I],
        full["w3"][0][rank * I : (rank + 1) * I],
        full["w1"][1][rank * I : (rank + 1) * I],
        full["w3"][1][rank * I : (rank + 1) * I],
    )
    want2, codes2 = ckpt.routed_w2(
        full["w2"][0][:, rank * I // 2 : (rank + 1) * I // 2],
        full["w2"][1][:, rank * I // 32 : (rank + 1) * I // 32],
    )
    plain = {"mw13": want13, "ms13": codes13, "mw2": want2, "ms2": codes2}
    want = {k: torch.stack([v] * E) for k, v in plain.items()}
    if iod_layout.ON:  # TP4: the die-local layout, else the plain one
        want = iod_place.place(want)
    assert set(stack.tensors) == set(want)
    for k, v in want.items():
        assert torch.equal(stack.tensors[k], v), k


@pytest.mark.parametrize(
    "name, shape, want",
    [
        ("layers.0.attn.wq_b.weight", (32768, 1280), ("rows", 8192)),
        ("layers.0.attn.wq_b.scale", (1024, 40), ("rows", 256)),
        ("layers.0.attn.wo_a.weight", (8192, 4096), ("rows", 2048)),
        ("layers.0.attn.wo_b.weight", (5120, 8192), ("cols", 2048)),
        ("layers.0.attn.wo_b.scale", (160, 256), ("cols", 64)),
        ("layers.0.attn.attn_sink", (64,), ("rows", 16)),
        ("head.weight", (129280, 8), ("rows", 32320)),
        ("mtp.2.markov_head.head.weight", (129280, 8), ("rows", 32320)),
        ("layers.0.ffn.shared_experts.w1.weight", (2304, 5120), ("rows", 576)),
        ("layers.0.ffn.shared_experts.w2.scale", (160, 72), ("cols", 18)),
        ("layers.0.attn.wq_a.weight", (1280, 5120), None),
        ("mtp.2.markov_head.embed.weight", (129280, 8), None),
    ],
)
def test_the_rank_keeps_its_shard(name, shape, want):
    t = torch.arange(int(np.prod(shape))).view(shape)
    part = ckpt.shard(name, t, rank=2, tp=4)
    if want is None:
        assert part is t
    elif want[0] == "rows":
        assert torch.equal(part, t[2 * want[1] : 3 * want[1]])
    else:
        assert torch.equal(part, t[:, 2 * want[1] : 3 * want[1]])


@pytest.mark.parametrize(
    "name, shape, want",
    [
        ("layers.0.attn.wq_b.weight", (32768, 1280), ("rows", 4096)),
        ("layers.0.attn.wo_a.weight", (8192, 4096), ("rows", 1024)),
        ("layers.0.attn.wo_b.weight", (5120, 8192), ("cols", 1024)),
        ("layers.0.attn.attn_sink", (64,), ("rows", 8)),
        ("head.weight", (129280, 8), ("rows", 16160)),
        ("mtp.2.markov_head.head.weight", (129280, 8), ("rows", 16160)),
        ("layers.0.ffn.shared_experts.w1.weight", (2304, 5120), ("rows", 288)),
        ("layers.0.ffn.shared_experts.w2.scale", (160, 72), ("cols", 9)),
    ],
)
def test_a_tp8_rank_keeps_its_shard(name, shape, want):
    """Rank 6 of 8, on the second host of a two-host TP8 group."""
    t = torch.arange(int(np.prod(shape))).view(shape)
    part = ckpt.shard(name, t, rank=6, tp=8)
    if want[0] == "rows":
        assert torch.equal(part, t[6 * want[1] : 7 * want[1]])
    else:
        assert torch.equal(part, t[:, 6 * want[1] : 7 * want[1]])


@pytest.mark.parametrize(
    "name",
    [
        "vision.blocks.0.attn.wo.weight",
        "layers.0.ffn.gate.bias_vl",
        "mtp.2.confidence_head.proj.weight",
        "layers.1.engram.embed.weight",
        "aligner.w1.bias",
        "image_start",
    ],
)
def test_the_tensors_the_kernel_never_reads_are_not_kept(name):
    assert ckpt.shard(name, torch.zeros(2), 0, 4) is None


# ---------------------------------------------------------------- SGLang's caches
def test_a_v4_page_is_the_records_then_their_scales_padded_to_576():
    assert tables.page_bytes(64) == -(-64 * 584 // 576) * 576
    buf = torch.zeros(3, tables.page_bytes(64), dtype=torch.uint8)
    assert tables.page_view(buf, 64, "x") == (buf.data_ptr(), buf.stride(0))
    fp8 = buf.view(torch.float8_e4m3fn)  # SGLang's key buffer getter returns FP8
    assert tables.page_view(fp8, 64, "x") == (buf.data_ptr(), buf.stride(0))
    with pytest.raises(W.MonoUnsupported):
        tables.page_view(torch.zeros(3, 64 * 584, dtype=torch.uint8), 64, "x")


def test_the_rope_table_is_32_cos_then_32_sin():
    pos = torch.arange(tables.ILW, dtype=torch.float32)[:, None]
    f = torch.polar(
        torch.ones(tables.ILW, 32), pos * torch.linspace(0.01, 1.0, 32)[None]
    )
    t = tables.rope_table(f)
    assert t.shape == (tables.ILW, D.RCS) and t.dtype == torch.float32
    assert torch.allclose(t[123, :32], f[123].real) and torch.allclose(
        t[123, 32:], f[123].imag
    )
    with pytest.raises(W.MonoUnsupported):
        tables.rope_table(f[:1000])


def test_the_page_tables_follow_req_to_token_and_the_swa_mapping():
    P = 1 << D.WBLK_SH
    prefix, rows = 5 * P - 2, D.ROWS_PER_REQ
    full_pages = torch.tensor(
        [7, 3, 11, 2, 9, 4]
    )  # the request's full pages, in position order
    swa_pages = {7: 70, 3: 30, 11: 110, 2: 20, 9: 90, 4: 40}
    req_to_token = torch.zeros(len(full_pages) * P, dtype=torch.int32)
    mapping = torch.zeros(12 * P + 1, dtype=torch.int64)
    for j, page in enumerate(full_pages.tolist()):
        req_to_token[j * P : (j + 1) * P] = page * P + torch.arange(P)
        mapping[page * P : (page + 1) * P] = swa_pages[page] * P + torch.arange(P)
    positions = torch.arange(prefix, prefix + rows)
    locs = req_to_token[positions].to(torch.int64)
    req_to_token[prefix:] = 0  # the step's rows: not in req_to_token yet
    pages = StepPages(16, P, "cpu")
    pages.fill(req_to_token, prefix, positions, locs, mapping)
    assert pages.full[0, :6].tolist() == full_pages.tolist()
    assert pages.window[0, :6].tolist() == [swa_pages[p] for p in full_pages.tolist()]


def test_the_lookback_is_the_history_newest_first():
    history = torch.tensor([[1, 2, 3], [10, 20, 30]], dtype=torch.int32)
    out = torch.zeros(1, 3, dtype=torch.int32)
    engram_lookback(history, 1, out)
    assert out.tolist() == [[30, 20, 10]]


def _sglang_fp4_index_store(slots, page_size):
    """SGLang's FP4 index-K writer (Triton, interpreted) as it runs on gfx1250 (NATURAL)
    of keys whose bytes and codes name the slot, at ``slots``."""
    from sglang.kernels.ops.kvcache import dsv4_fp4_index_k_cache_hip as store

    n = len(slots)
    k = torch.tensor(
        [[(s * 7 + b) % 251 for b in range(64)] for s in slots], dtype=torch.uint8
    )
    sf = torch.tensor([s * 4 + 0x01010101 for s in slots], dtype=torch.int32)
    pages = max(slots) // page_size + 1
    payload = torch.zeros(pages, 1, 4, page_size, 16, dtype=torch.uint8)
    scale = torch.zeros(pages, 1, 4, page_size, dtype=torch.uint8)
    loc = torch.tensor(slots, dtype=torch.int64)
    store._store_fp4_index_k_split_kernel[(n,)](
        k.view(torch.int8),
        sf,
        payload,
        scale,
        loc,
        page_size=page_size,
        BLOCK=64,
        PAGE8=False,
        NATURAL=True,
    )
    return payload.view(-1).tolist(), scale.view(-1).tolist()


def test_the_kernels_fp4_index_addresses_are_sglangs_gfx1250_rows():
    if not spec.sglang_writes_natural_fp4_index():
        pytest.skip("this SGLang writes the gfx1250 FP4 index keys in the split layout")
    slots = [0, 5, 63, 64, 100, 130, 191]
    payload, scale = triton_interpreter.run(
        __file__, "_sglang_fp4_index_store", slots, records.SGL_INDEX_PAGE
    )
    payload, scale = np.array(payload, dtype=np.uint8), np.array(scale, dtype=np.uint8)
    for s in slots:
        po, so = records.sgl_fp4_index_offsets(s)
        assert payload[po].tolist() == [(s * 7 + b) % 251 for b in range(64)]
        code = s * 4 + 0x01010101
        assert scale[so].tolist() == [(code >> (8 * j)) & 0xFF for j in range(4)]


# ---------------------------------------------------------------- configuration
def _cfg(**kw):
    base = dict(page_size=64, context_length=1 << 20, disaggregation_mode=None)
    return SimpleNamespace(**{**base, **kw})


def test_check_and_serving_modes_are_admitted():
    assert config.config_reasons(_cfg(), {"SGLANG_AMD_MONO_CHECK": "1"}) == []
    assert config.config_reasons(_cfg(), {}) == []  # serving


@pytest.mark.parametrize(
    "kw, word",
    [
        (dict(page_size=48), "page size"),
        (dict(page_size=None), "page size"),
        (dict(context_length=(1 << 20) + 1), "context length"),
        (dict(disaggregation_mode="decode"), "PD"),
    ],
)
def test_a_deployment_the_step_cannot_address_is_refused(kw, word):
    reasons = config.config_reasons(_cfg(**kw), {"SGLANG_AMD_MONO_CHECK": "1"})
    assert len(reasons) == 1 and word in reasons[0]


def test_two_nodes_need_fabric_handles():
    """TP8 over two hosts: the ranks map each other's receive buffers through HIP
    fabric handles; a runtime without them is refused, one host never asks."""
    no = lambda: False  # noqa: E731
    assert config.config_reasons(_cfg(nnodes=2), {}, lambda: True) == []
    (why,) = config.config_reasons(_cfg(nnodes=2), {}, no)
    assert "2 nodes" in why and "fabric" in why
    assert config.config_reasons(_cfg(nnodes=1), {}, no) == []


def test_the_spec_admits_tp4_and_tp8_over_hosts():
    gfx1250 = spec.SPEC.devices["gfx1250"]
    assert gfx1250.tp_sizes == (4, 8) and config.TP in gfx1250.tp_sizes
    assert spec.Feature.MULTI_NODE_TP in spec.SPEC.features
    assert spec.DRAFT_SPEC.features == spec.SPEC.features


def test_a_build_laid_out_for_another_tp_is_refused(monkeypatch):
    """dims read the TP size at import; a TP group of another size stops the build."""
    import sglang.srt.runtime_context as rc

    other = 8 if config.TP == 4 else 4
    monkeypatch.setattr(
        rc, "get_parallel", lambda: SimpleNamespace(tp_size=other, tp_rank=0)
    )
    with pytest.raises(ValueError, match=f"laid out for TP{config.TP}"):
        spec._build(None, None, None)


def test_a_masked_device_is_refused():
    reasons = config.config_reasons(
        _cfg(), {"SGLANG_AMD_MONO_CHECK": "1", "HSA_CU_MASK": "0:0-127"}
    )
    assert "HSA_CU_MASK" in reasons[0]


def test_the_flash_checkpoint_is_the_one_the_kernels_are_built_for():
    cfg = json.loads(
        (ROOT / "test" / "unit" / "data" / "dsv41_flash_text_config.json").read_text()
    )
    assert config.model_refusal(SimpleNamespace(**cfg)) is None
    assert "hidden_size" in config.model_refusal(
        SimpleNamespace(**{**cfg, "hidden_size": 4096})
    )


def test_the_flash_layer_plans():
    cfg = json.loads(
        (ROOT / "test" / "unit" / "data" / "dsv41_flash_text_config.json").read_text()
    )
    plans = tables.layer_plans(
        cfg["compress_ratios"],
        cfg["kv_source_layer_ids"],
        cfg["index_source_layer_ids"],
        cfg["candidate_source_layer_id"],
        cfg["engram_layer_ids"],
    )
    assert [i for i, p in enumerate(plans) if p.compresses] == [2, 8, 14, 20]
    assert [i for i, p in enumerate(plans) if p.compresses and p.ratio == 2] == [
        2,
        8,
        14,
    ]
    assert plans[24].kv_owner == 20 and plans[24].scores_candidates
    assert plans[0].engram_next and plans[13].engram_next


def test_gfx1250_selects_the_step_kernels_spec():
    code = (
        "from sgl_amd_mono.deepseek_v41 import spec, draft\n"
        "print(spec.SPEC.name, draft.SPEC.name, sorted(spec.SPEC.devices))\n"
    )
    env = {
        **os.environ,
        "SGLANG_AMD_MONO_ARCH": "gfx1250",
        "SGLANG_AMD_MONO_BLOCKS": "256",
    }
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert out.stdout.split()[-3:] == [
        "deepseek_v41_gfx1250_step",
        "deepseek_v41_gfx1250_dspark_draft",
        "['gfx1250']",
    ]


def test_gfx950_keeps_its_spec():
    code = "from sgl_amd_mono.deepseek_v41 import spec\nprint(spec.SPEC.name)\n"
    env = {**os.environ, "SGLANG_AMD_MONO_ARCH": "gfx950"}
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert out.stdout.split()[-1] == "deepseek_v41_hip"
