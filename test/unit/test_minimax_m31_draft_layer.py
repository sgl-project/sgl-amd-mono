# SPDX-License-Identifier: Apache-2.0
"""The DSpark draft's layer and entry launches on gfx942 (``minimax_m31/gfx942/
draft_layer.py``), on CPU: where each stage's tasks run, the scratch regions, the
launchers' arguments, and that the smallest keys compile for gfx942 within a resident
workgroup's budget with a clean LLVM log.

Compile only, in a process of its own with no GPU visible (the target is read once, at
import). What the launches compute is the kernel tests' to say, on four cards.

Also the host's hold on every launch (``draft_runner``): a buffer that holds less than
the launch reads or writes of it raises before anything is launched.
"""

import importlib.util
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("flydsl", "aiter")),
    reason="needs FlyDSL and AITER",
)

REPO = Path(__file__).resolve().parents[2]
ARCH_ENV = ("SGLANG_AMD_MONO_ARCH", "FLYDSL_GPU_ARCH", "ARCH")
# what a resident workgroup may take: a stage's LDS, the registers' target
STAGE_LDS, REGISTERS = 56 << 10, 224

_COMPILE = r"""
import inspect, json, sys
from sgl_amd_mono.common.precompile import llvm_complaints
from sgl_amd_mono.minimax_m31.gfx942 import draft_layer as L

out = {}
for kind in sys.argv[1:]:
    if kind == "entry":
        key = L.DraftEntryBuild(rows=7)
        launch, name = L.build_draft_entry(key), L.entry_name(key)
    else:
        key = L.DraftLayerBuild(rows=7, tail=kind)
        launch, name = L.build_draft_layer(key), L.kernel_name(key)
    names = [n for n in inspect.signature(launch.func).parameters if n != "stream"]
    launch(*([0] * len(names)))
    out[kind] = L.assert_resident(launch, name)
print("BUDGETS " + json.dumps(out))
"""


@pytest.fixture(scope="module")
def layer():
    """The module, imported for gfx942 (its helpers emit the process's target)."""
    if not all(os.environ.get(v) == "gfx942" for v in ARCH_ENV[:1]):
        pytest.skip("the layout is read in a gfx942 process (SGLANG_AMD_MONO_ARCH)")
    from sgl_amd_mono.minimax_m31.gfx942 import draft_layer

    return draft_layer


def _keys(L):
    return [
        L.DraftLayerBuild(rows=rows, tail=tail) for rows in L.WIDTHS for tail in L.TAILS
    ]


def test_every_stage_fits_the_grid(layer):
    from sgl_amd_mono.common.plan import BLOCKS

    L = layer
    for key in _keys(L):
        order, bases = L.stage_order(key), L.stage_bases(key)
        names = [name for name, _ in order]
        assert set(bases) == set(names) and len(set(names)) == len(names)
        assert all(0 < tasks <= BLOCKS for _, tasks in order), order
        assert all(0 <= base < BLOCKS for base in bases.values())
        # the tail: the next layer's front, or nothing after the final norm
        assert ("qk" in names) == (key.tail == "front")
        assert names[-1] == ("qk" if key.tail == "front" else "norm2")
    for rows in L.WIDTHS:
        bases = L.entry_bases(rows)
        assert bases["qk"] + L.qk_tasks(rows) <= BLOCKS


def test_a_slice_has_two_workgroups_only_where_the_segments_leave_them(layer):
    from sgl_amd_mono.common.plan import BLOCKS
    from sgl_amd_mono.minimax_m31.gfx942.stages import window as W

    for rows in layer.WIDTHS:
        slices = W.requests(rows) * W.SLICES
        shares = W.segment_shares(rows)
        assert shares in (1, 2)
        assert W.segment_tasks(rows) == slices * shares <= BLOCKS
        # a slice's maxima are announced once, its partial by each of its workgroups
        assert dict(W.scratch_pairs(rows)) == {
            "xflag": slices,
            "wflag": slices * shares,
        }
        # a workgroup stores whole dim tiles of the slice's P V
        assert (W.D // 16) % shares == 0


def test_the_readers_of_quantized_rows_take_them_by_step(layer):
    from sgl_amd_mono.minimax_m31.gfx942 import fp8
    from sgl_amd_mono.minimax_m31.gfx942.stages import mlp

    L = layer
    # o_proj's plan, the projection's and the dense gate_up's: the package's layout
    assert L.OPROJ_Q.by_step == L.QKV_Q.by_step == fp8.ROWS_BY_STEP
    assert L.DENSE.by_step == L.DENSE.up_q.by_step == fp8.ROWS_BY_STEP
    # the draft's dense MLP has the sizes of the model's dense layers
    assert (L.DENSE.hidden, L.DENSE.inter) == (mlp.DENSE.hidden, mlp.DENSE.inter)
    assert L.DENSE.up_tasks == mlp.DENSE.up_tasks
    assert L.DENSE.down == mlp.DENSE.down


def test_the_next_layers_norm_parts_run_past_the_seams_workgroups(layer, monkeypatch):
    from sgl_amd_mono.common.plan import BLOCKS

    L = layer
    for rows in L.WIDTHS:
        parts = L.NORM_PARTS[rows]
        assert parts in (1, 2, 3)  # what norm_row's share takes, or the row whole
        front = L.DraftLayerBuild(rows=rows, tail="front")
        tasks = dict(L.stage_order(front))["norm2"]
        assert tasks == rows * parts
        # a part a workgroup, none of them one that ran a task of the seam before it
        assert L.stage_bases(front)["norm2"] == L.SEAM_TASKS
        assert L.SEAM_TASKS + tasks <= BLOCKS
        # the final norm's rows are the launch's output: a workgroup a row
        final = L.DraftLayerBuild(rows=rows, tail="final")
        assert dict(L.stage_order(final))["norm2"] == rows
        # a pair a part of a row; the post-attention norm and the entry's keep one
        layout = L.scratch_layout(rows)
        assert layout["xrdy2"][1] == parts * layout["xrdy"][1]
        assert L.entry_scratch_layout(rows)["xrdy2"][1] == layout["xrdy"][1]
    # the parts' pairs follow every other region, so the regions a launch with the
    # final tail reads are where they are with a pair a row
    split = {rows: L.scratch_layout(rows) for rows in L.WIDTHS}
    monkeypatch.setattr(L, "NORM_PARTS", {rows: 1 for rows in L.WIDTHS})
    for rows in L.WIDTHS:
        whole = L.scratch_layout(rows)
        assert set(whole) == set(split[rows])
        for name, span in whole.items():
            if name != "xrdy2":
                assert split[rows][name] == span, name


def test_scratch_regions_do_not_overlap(layer):
    L = layer
    for rows in L.WIDTHS:
        for layout in (L.scratch_layout(rows), L.entry_scratch_layout(rows)):
            spans = sorted(layout.values())
            assert all(off % 8 == 0 and n > 0 for off, n in spans)
            assert all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:]))
        end = max(o + n for o, n in L.scratch_layout(rows).values())
        assert L.scratch_bytes(rows) == end
        # what a launch's stages hand each other, by name
        assert {
            "core",
            "oxq",
            "oxs",
            "sres",
            "xq",
            "xs",
            "mid",
            "sres2",
            "xq2",
            "xs2",
            "fused",
        } <= set(L.scratch_layout(rows))
        # a row's quantized form: its bytes, and one scale a block of 128
        for layout in (L.scratch_layout(rows), L.entry_scratch_layout(rows)):
            assert layout["xq2"][1] == rows * L.HIDDEN
            assert layout["xs2"][1] == rows * (L.HIDDEN // 128) * 4
        # o_proj's rows: a head of the attention output is one of its K blocks
        layout = L.scratch_layout(rows)
        assert L.OPROJ_Q.k == L.QS == L.HQ * 128
        assert layout["oxq"][1] == rows * L.QS
        assert layout["oxs"][1] == rows * L.HQ * 4
        assert layout["core"][1] == 2 * layout["oxq"][1]


def test_a_masked_store_is_not_traced_without_a_size(layer):
    """A masked lane's store is not skipped: it goes to byte offset 0x7FFFFFFF, which
    only a descriptor whose size is at most that drops."""
    for nbytes in (None, 0, 1 << 31):
        with pytest.raises(AssertionError):
            layer.masked_store(0, nbytes)


def test_stage_lds_is_within_a_stages_share(layer):
    L = layer
    for key in _keys(L):
        need = L.stage_lds(key)
        assert max(need.values()) * 4 <= STAGE_LDS, need


def test_keys_name_their_kernels_apart(layer):
    L = layer
    keys = _keys(L) + [
        L.DraftLayerBuild(rows=7, tp=1),
        L.DraftLayerBuild(rows=7, stop=False),
        L.DraftLayerBuild(rows=7, fault_site=3, fault_after=2),
    ]
    names = [L.kernel_name(k) for k in keys]
    names += [L.entry_name(L.DraftEntryBuild(rows=r)) for r in L.WIDTHS]
    assert len(set(names)) == len(names)
    with pytest.raises(AssertionError):
        L.DraftLayerBuild(rows=8)
    with pytest.raises(AssertionError):
        L.DraftLayerBuild(rows=7, tail="head")


def test_launchers_take_the_arguments_the_runner_passes(layer):
    L = layer
    launch = L.build_draft_layer(L.DraftLayerBuild(rows=7))
    params = list(inspect.signature(launch.func).parameters)
    tail = ["wtab", "scratch", "sym", "peers", "rank", "epoch", "mode", "stream"]
    assert params == [*L.STEP_ARGS, *tail]
    entry = L.build_draft_entry(L.DraftEntryBuild(rows=7))
    assert list(inspect.signature(entry.func).parameters) == [
        "x",
        "out",
        "positions",
        "max_pos",
        "wtab",
        "scratch",
        "epoch",
        "mode",
        "stream",
    ]
    # a layer's table: what the entry and a "final" launch read are among its names
    front = {"norm2_w", "w_qkv", "s_qkv", "q_w", "k_w", "rope"}
    assert front <= set(L.WEIGHTS) and len(set(L.WEIGHTS)) == len(L.WEIGHTS)


def test_smallest_keys_compile_within_the_budget(tmp_path):
    env = dict(os.environ)
    env.update({v: "gfx942" for v in ARCH_ENV})
    env.update(
        COMPILE_ONLY="1",
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
        FLYDSL_RUNTIME_CACHE_DIR=str(tmp_path / "cache"),
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join(
            p for p in (str(REPO), os.environ.get("PYTHONPATH")) if p
        ),
    )
    for var in ("SGLANG_AMD_MONO_BLOCKS", "HSA_OVERRIDE_GFX_VERSION"):
        env.pop(var, None)
    kinds = ("front", "final", "entry")
    run = subprocess.run(
        [sys.executable, "-c", _COMPILE, *kinds],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    from sgl_amd_mono.common.precompile import llvm_complaints

    log = run.stdout + run.stderr
    assert run.returncode == 0, log[-3000:]
    assert not llvm_complaints(log), llvm_complaints(log)[:4]
    line = [ln for ln in run.stdout.splitlines() if ln.startswith("BUDGETS ")]
    assert line, log[-3000:]
    budgets = json.loads(line[-1][len("BUDGETS ") :])
    assert set(budgets) == set(kinds)
    for kind, b in budgets.items():
        assert b["stack"] == 0, (kind, b)
        assert b["lds_bytes"] <= STAGE_LDS + (8 << 10), (kind, b)
        assert b["registers"] <= REGISTERS, (kind, b)


# ---------------------------------------------------------------- the host's checks
@pytest.fixture
def runner(layer):
    from sgl_amd_mono.minimax_m31.gfx942 import draft_runner

    return draft_runner


def test_weight_bytes_are_the_shapes_the_launches_read(layer, runner):
    L, R = layer, runner
    front = R.weight_bytes(L.DraftLayerBuild(rows=7))
    assert front == {
        "wo": 6144 * 2048,
        "wos": 48 * 16 * 4,
        "norm_w": 6144 * 2,
        "w_gu": 6144 * 6144,
        "s_gu": 48 * 48 * 4,
        "w_dn": 6144 * 3072,
        "s_dn": 48 * 24 * 4,
        "sig": 65536 * 4,
        "norm2_w": 6144 * 2,
        "w_qkv": 2304 * 6144,
        "s_qkv": 18 * 48 * 4,
        "q_w": 256,
        "k_w": 256,
    }
    # a width changes no weight's size; the last layer's launch has no front
    assert R.weight_bytes(L.DraftLayerBuild(rows=28)) == front
    final = R.weight_bytes(L.DraftLayerBuild(rows=7, tail="final"))
    assert set(front) - set(final) == {"w_qkv", "s_qkv", "q_w", "k_w"}
    entry = R.weight_bytes(L.DraftEntryBuild(rows=7))
    assert set(entry) == {"norm2_w", "w_qkv", "s_qkv", "q_w", "k_w"}
    assert R.row_bytes(L.DraftLayerBuild(rows=7)) == {
        "k_cache": ("slots", 256),
        "v_cache": ("slots", 256),
        "rope": ("max_pos", 256),
    }
    assert set(R.row_bytes(L.DraftLayerBuild(rows=7, tail="final"))) == {
        "k_cache",
        "v_cache",
    }
    assert R.row_bytes(L.DraftEntryBuild(rows=7)) == {"rope": ("max_pos", 256)}
    # every name a launch reads is one of the table's
    for key in (*_keys(L), L.DraftEntryBuild(rows=7)):
        assert set(R.weight_bytes(key)) | set(R.row_bytes(key)) <= set(L.WEIGHTS)


def test_launch_bytes_name_every_buffer_of_a_launch(layer, runner):
    L, R = layer, runner
    key = L.DraftLayerBuild(rows=14)
    need = R.launch_bytes(key, slots=1000, max_pos=4096)
    args = set(inspect.signature(L.build_draft_layer(key).func).parameters)
    ints = {"r2t_rows", "r2t_cols", "slots", "max_pos", "rank", "mode", "stream"}
    assert args - ints <= set(need)  # every address the launcher takes
    assert set(L.WEIGHTS) <= set(need)  # and every address of its table
    assert need["qkv"] == 14 * 2304 * 2 and need["out"] == 14 * 2304 * 2
    assert need["res_in"] == need["res_out"] == 14 * 6144 * 2
    assert need["seq_lens"] == need["req_pool_indices"] == 2 * 8
    assert need["out_loc"] == need["positions"] == 14 * 8
    assert need["k_cache"] == need["v_cache"] == 1000 * 256
    assert need["rope"] == 4096 * 256
    assert need["scratch"] == L.scratch_bytes(14)
    assert need["epoch"] == L.EPOCH_WORDS * 4 and need["peers"] == 4 * 8
    final = R.launch_bytes(L.DraftLayerBuild(rows=14, tail="final"))
    assert final["out"] == 14 * 6144 * 2 and "rope" not in final
    ekey = L.DraftEntryBuild(rows=7)
    entry = R.launch_bytes(ekey, max_pos=10)
    eargs = set(inspect.signature(L.build_draft_entry(ekey).func).parameters)
    assert eargs - ints <= set(entry)
    assert entry["x"] == 7 * 6144 * 2 and entry["out"] == 7 * 2304 * 2
    assert entry["scratch"] == L.entry_scratch_bytes(7) and entry["rope"] == 2560


def test_a_table_is_held_to_what_its_launch_reads(layer, runner):
    L, R = layer, runner
    key = L.DraftLayerBuild(rows=7)
    held = dict(R.weight_bytes(key), k_cache=64 * 256, v_cache=64 * 256, rope=100 * 256)
    R.check_table(key, held, slots=64, max_pos=100)
    name = L.kernel_name(key)
    for short in ("wo", "s_gu", "sig", "q_w"):
        with pytest.raises(
            ValueError, match=f"{name} reads .* bytes of {short}, which"
        ):
            R.check_table(key, dict(held, **{short: held[short] - 1}), 64, 100)
    with pytest.raises(ValueError, match="bytes of w_dn, which is not bound"):
        R.check_table(key, {k: v for k, v in held.items() if k != "w_dn"}, 64, 100)
    # a call's counts past the pools or the rotary cache, and counts of no row
    with pytest.raises(ValueError, match=f"reads {65 * 256} bytes of k_cache"):
        R.check_table(key, held, slots=65, max_pos=100)
    with pytest.raises(ValueError, match="bytes of v_cache"):
        R.check_table(key, dict(held, v_cache=63 * 256), slots=64, max_pos=100)
    with pytest.raises(ValueError, match=f"reads {101 * 256} bytes of rope"):
        R.check_table(key, held, slots=64, max_pos=101)
    with pytest.raises(ValueError, match="slots is 0"):
        R.check_table(key, held, slots=0, max_pos=100)
    with pytest.raises(ValueError, match="max_pos is 0"):
        R.check_table(key, held, slots=64, max_pos=0)
    # a table the runner did not build tells nothing of its tensors
    with pytest.raises(ValueError, match="did not build"):
        R.check_table(key, None, 64, 100)
    # the last layer's launch reads no front: its table needs none
    final = L.DraftLayerBuild(rows=7, tail="final")
    for gone in ("w_qkv", "s_qkv", "q_w", "k_w", "rope"):
        held.pop(gone)
    R.check_table(final, held, slots=64, max_pos=1)


def _layer_runner(L, R, torch, calls):
    """A runner without its kernels: the tables, and launches that only count."""
    r = object.__new__(R.DraftLayerRunner)
    r.device, r.rank, r.sym = torch.device("cpu"), 0, 0
    r.tables = torch.zeros((1 + R.LAYERS, len(L.WEIGHTS)), dtype=torch.int64)
    r._bound, r._tables = {}, {}
    r.keys = {(7, t): L.DraftLayerBuild(rows=7, tail=t) for t in L.TAILS}
    r.entry_keys = {7: L.DraftEntryBuild(rows=7)}
    r._compiled = {k: (lambda *a: calls.append("layer")) for k in r.keys}
    r._entry = {7: lambda *a: calls.append("entry")}
    r._args = lambda *a: ()
    r._entry_args = lambda *a: ()
    return r


def _tensors(R, torch, key, slots=64, max_pos=100):
    """Tensors of the bytes a launch of ``key`` reads behind its table."""
    out = {n: torch.empty(b, dtype=torch.uint8) for n, b in R.weight_bytes(key).items()}
    counts = {"slots": slots, "max_pos": max_pos}
    for n, (count, row) in R.row_bytes(key).items():
        out[n] = torch.empty(counts[count] * row, dtype=torch.uint8)
    return out


def test_no_launch_without_its_buffers(layer, runner):
    import torch

    L, R, calls = layer, runner, []
    r = _layer_runner(L, R, torch, calls)
    key = r.keys[(7, "front")]
    bf, i64 = torch.bfloat16, torch.int64
    step = dict(
        qkv=torch.zeros(7, 2304, dtype=bf),
        res_in=torch.zeros(7, 6144, dtype=bf),
        res_out=torch.zeros(7, 6144, dtype=bf),
        out=torch.zeros(7, 2304, dtype=bf),
        r2t=torch.zeros(2, 300, dtype=torch.int32),
        seq_lens=torch.zeros(1, dtype=i64),
        rpi=torch.zeros(1, dtype=i64),
        out_loc=torch.zeros(7, dtype=i64),
        positions=torch.zeros(7, dtype=i64),
    )
    held = _tensors(R, torch, key)
    r.bind(1, held)
    assert r.held(1, "wo") == 6144 * 2048 and r.held(1, "rope") == 100 * 256
    assert r.held(2, "wo") == 0

    def call(wtab=None, slots=64, max_pos=100, **other):
        wtab = r.tables[1] if wtab is None else wtab
        r("front", *{**step, **other}.values(), slots, max_pos, wtab)

    call()
    assert calls == ["layer"]
    # a step tensor of another shape, dtype or layout
    for name, bad in (
        ("qkv", torch.zeros(7, 2303, dtype=bf)),
        ("res_out", torch.zeros(7, 6144, dtype=torch.float16)),
        ("out", torch.zeros(7, 6144, dtype=bf)),
        ("seq_lens", torch.zeros(1, dtype=torch.int32)),
        ("out_loc", torch.zeros(6, dtype=i64)),
        ("positions", torch.zeros(14, dtype=i64)[::2]),
        ("r2t", torch.zeros(0, 300, dtype=torch.int32)),
        ("r2t", torch.zeros(2, 300, dtype=i64)),
    ):
        with pytest.raises(ValueError, match=name if name != "r2t" else "req_to_token"):
            call(**{name: bad})
    with pytest.raises(ValueError, match="built for \\[7\\] rows"):
        call(qkv=torch.zeros(14, 2304, dtype=bf))
    # the table: one the runner did not build, a row never bound, counts past it
    with pytest.raises(ValueError, match="did not build"):
        call(wtab=R.layer_table(held, r.device))
    with pytest.raises(ValueError, match="did not build"):
        call(wtab=r.tables[2])
    with pytest.raises(ValueError, match="bytes of k_cache"):
        call(slots=65)
    with pytest.raises(ValueError, match="bytes of rope"):
        call(max_pos=101)
    assert calls == ["layer"]  # nothing of the above was launched
    # a table of the runner's own making, and a tensor that came back smaller
    call(wtab=r.table(held))
    assert calls == ["layer", "layer"]
    r.bind(1, dict(held, w_gu=torch.empty(6144 * 6144 - 1, dtype=torch.uint8)))
    with pytest.raises(ValueError, match="bytes of w_gu, which holds"):
        call()
    # the entry: its own table row, held to its own reads
    x = torch.zeros(7, 6144, dtype=bf)
    with pytest.raises(ValueError, match="did not build"):
        r.entry(x, step["out"], step["positions"], 100, r.tables[0])
    r.bind(0, _tensors(R, torch, r.entry_keys[7]))
    r.entry(x, step["out"], step["positions"], 100, r.tables[0])
    with pytest.raises(ValueError, match="bytes of rope"):
        r.entry(x, step["out"], step["positions"], 101, r.tables[0])
    with pytest.raises(ValueError, match="x is"):
        r.entry(
            x[:, :6000].contiguous(), step["out"], step["positions"], 100, r.tables[0]
        )
    assert calls == ["layer", "layer", "entry"]


def test_the_runner_refuses_short_peer_and_epoch_buffers(layer, runner):
    import torch

    from sgl_amd_mono.minimax_m31.gfx942.layout import peer_bytes

    L, R = layer, runner
    cpu = torch.device("cpu")
    peers = torch.zeros(4, dtype=torch.int64)
    with pytest.raises(ValueError, match="peer addresses"):
        R.DraftLayerRunner(4, 0, 0, peers[:3], cpu, widths=())
    with pytest.raises(ValueError, match="peer addresses"):
        R.DraftLayerRunner(4, 0, 0, peers.int(), cpu, widths=())
    with pytest.raises(ValueError, match="peer buffer holds"):
        R.DraftLayerRunner(4, 0, 0, peers, cpu, widths=(), sym_bytes=peer_bytes(4) - 1)
    with pytest.raises(ValueError, match="epoch block"):
        short = torch.zeros(L.EPOCH_WORDS - 1, dtype=torch.int32)
        R.DraftLayerRunner(4, 0, 0, peers, cpu, widths=(), epoch=short)


def test_the_kv_write_is_held_to_its_buffers(layer, runner):
    import torch

    from sgl_amd_mono.minimax_m31.gfx942 import draft_kv as K

    R = runner
    assert R.kv_layer_bytes() == {
        K.LT_W: 2304 * 6144,
        K.LT_WS: 18 * 48 * 4,
        K.LT_KNORM: 256,
    }
    bf, f32, i64 = torch.bfloat16, torch.float32, torch.int64

    def rows(w=2304 * 6144, ws=18 * 48, kn=128, pools=(64, 64, 64, 64, 48)):
        return [
            (
                torch.empty(w, dtype=torch.uint8),
                torch.empty(ws, dtype=f32),
                torch.empty(kn, dtype=bf),
                torch.empty(n, 1, 128, dtype=bf),
                torch.empty(n + 1, 1, 128, dtype=bf),
            )
            for n in pools
        ]

    assert R.check_kv_layers(rows()) == 48  # the smallest pool of any layer
    with pytest.raises(ValueError, match="layer 0's the qkv weight, which holds"):
        R.check_kv_layers(rows(w=2304 * 6144 - 1))
    with pytest.raises(ValueError, match="its scales"):
        R.check_kv_layers(rows(ws=18 * 48 - 1))
    with pytest.raises(ValueError, match="the K norm weight"):
        R.check_kv_layers(rows(kn=127))
    with pytest.raises(ValueError, match="5 tensors of each of 5 layers"):
        R.check_kv_layers(rows()[:4])
    built = {8: None, 16: None}
    ok = dict(
        x=torch.zeros(8, 6144, dtype=bf),
        hnorm_w=torch.zeros(6144, dtype=bf),
        cos_sin=torch.zeros(100, 64, dtype=f32),
        positions=torch.zeros(8, dtype=i64),
        locs=torch.zeros(1, 8, dtype=i64),
        commit_lens=torch.zeros(1, dtype=torch.int32),
    )

    def call(slots=48, pool_rows=48, **other):
        R.check_kv_call(built, *{**ok, **other}.values(), slots, pool_rows)

    call()
    for name, bad, said in (
        ("x", torch.zeros(24, 6144, dtype=bf), "built for"),
        ("x", torch.zeros(8, 6144, dtype=f32), "x is"),
        ("hnorm_w", torch.zeros(6143, dtype=bf), "hidden_norm"),
        ("cos_sin", torch.zeros(100, 32, dtype=f32), "rotary cache"),
        ("cos_sin", torch.zeros(0, 64, dtype=f32), "rotary cache"),
        ("positions", torch.zeros(8, dtype=torch.int32), "positions"),
        ("locs", torch.zeros(7, dtype=i64), "locs"),
        ("commit_lens", torch.zeros(1, dtype=i64), "commit_lens"),
    ):
        with pytest.raises(ValueError, match=said):
            call(**{name: bad})
    with pytest.raises(ValueError, match="pools hold 48"):
        call(slots=49)
    with pytest.raises(ValueError, match="pools hold 48"):
        call(slots=0)
    # the runner: nothing bound, then a pool smaller than the call's slots
    r = object.__new__(R.DraftRunner)
    r._bound, r._pool_rows, r._kv = None, 0, built
    with pytest.raises(ValueError, match="bind_layers first"):
        r.write_kv(*ok.values(), 48)
    r.ltab = torch.zeros((R.LAYERS, K.LT_COLS), dtype=i64)
    r.bind_layers(rows())
    assert r._pool_rows == 48
    with pytest.raises(ValueError, match="pools hold 48"):
        r.write_kv(*ok.values(), 64)
    with pytest.raises(ValueError, match="the qkv weight"):
        r.bind_layers(rows(w=100))
    assert r._pool_rows == 48  # a refused binding leaves the last one
