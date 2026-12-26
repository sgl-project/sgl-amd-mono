# SPDX-License-Identifier: Apache-2.0
"""The whole layer launch on gfx942 (``minimax_m31/gfx942/whole_layer.py``) and the
step's entry launch, on CPU: where each stage's tasks run, the scratch regions, the
launcher's arguments, what the host holds a launch's buffers to, and that the
smallest keys compile for gfx942 within a resident workgroup's budget with a clean
LLVM log.

Compile only, in a process of its own with no GPU visible (the target is read once, at
import). What the launch computes is the kernel tests' to say.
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
# the design's shares of a resident workgroup: a stage's LDS and what the launch
# keeps, the registers' target
STAGE_LDS, KEEP_LDS, REGISTERS = 56 << 10, 8 << 10, 224
# the sizes a MiniMax-M3.1-Flash server tells a launch
SERVED = dict(r2t_rows=5, r2t_cols=(1 << 20) + 16, slots=2039541, rope_rows=1 << 20)
# a TP4 rank's shard of a vocabulary: its window, padding rows, added tokens
SHARD = dict(
    vocab=50304,
    org_start=50176,
    org_end=100352,
    org_padding=64,
    added_start=200704,
    added_end=200768,
)

_COMPILE = r"""
import inspect, json, sys
from sgl_amd_mono.common import guard
from sgl_amd_mono.minimax_m31.gfx942 import layer
from sgl_amd_mono.minimax_m31.gfx942 import whole_layer as W
from sgl_amd_mono.minimax_m31.gfx942.whole_runner import cross_card_waits

# the waits as the guard numbers them while a kernel is traced, and which of them are
# asked from seam.sum_ranks (the waits for the other ranks' pairs)
seen, across = [0], []
number = guard.Guard.next_site


def next_site(self):
    site = number(self)
    seen[0] = site
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_name != "sum_ranks":
        frame = frame.f_back
    if frame is not None:
        across.append(site)
    return site


guard.Guard.next_site = next_site
out, sites = {}, {}
for kind in sys.argv[1:]:
    tail = "final" if kind == "final" else "front"
    key = W.WholeBuild(rows=8, dense=kind == "dense", tail=tail)
    if kind == "entry":
        key = W.EntryBuild(rows=8, vocab=50304, org_start=50176, org_end=100352)
    launch = W.build_launch(key)
    names = [n for n in inspect.signature(launch.func).parameters if n != "stream"]
    seen[0], across[:] = 0, []
    launch(*([0] * len(names)))
    out[kind] = layer.assert_resident(launch, W.kernel_name(key))
    named = list(cross_card_waits(key))
    sites[kind] = dict(traced=list(across), named=named, waits=seen[0])
print("BUDGETS " + json.dumps(out))
print("SITES " + json.dumps(sites))
"""


@pytest.fixture(scope="module")
def whole():
    """The module, imported for gfx942 (its helpers emit the process's target)."""
    if not all(os.environ.get(v) == "gfx942" for v in ARCH_ENV[:1]):
        pytest.skip("the layout is read in a gfx942 process (SGLANG_AMD_MONO_ARCH)")
    from sgl_amd_mono.minimax_m31.gfx942 import whole_layer

    return whole_layer


def _keys(W, tail="front"):
    from sgl_amd_mono.minimax_m31.gfx942.layout import WIDTHS

    return [
        W.WholeBuild(rows=rows, dense=dense, tp=tp, tail=tail)
        for rows in WIDTHS
        for dense in (False, True)
        for tp in (1, 4)
    ]


def test_every_stage_fits_the_grid(whole):
    W = whole
    for key in _keys(W):
        order, bases = W.stage_order(key), W.stage_bases(key)
        names = [name for name, _ in order]
        assert set(bases) == set(names) and len(set(names)) == len(names)
        # a task a CTA at most: a CTA's wait for a stage never waits for itself
        assert all(0 < tasks <= key.grid for _, tasks in order), order
        assert all(0 <= base < key.grid for base in bases.values())
        # the layer's attention first, the next layer's selection last
        assert names[:2] == ["blocks", "merge"]
        assert names[-4:] == ["norm2", "proj", "qk", "pick"]
        assert ("router" in names) == (not key.dense)
    for key in _keys(W, "final"):
        front = W.WholeBuild(rows=key.rows, dense=key.dense, tp=key.tp)
        # the last layer's launch: the same stages up to the norm after the MLP
        assert W.stage_order(key) == W.stage_order(front)[:-3]
        assert W.stage_order(key)[-1] == ("norm2", key.rows)
        assert W.stage_bases(key).items() <= W.stage_bases(front).items()


def test_scratch_regions_do_not_overlap(whole):
    W = whole
    for key in _keys(W) + [W.WholeBuild(rows=8, timeline=True)]:
        layout = W.scratch_layout(key)
        spans = sorted(layout.values())
        assert all(off % 8 == 0 and n > 0 for off, n in spans)
        assert all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:]))
        assert W.scratch_bytes(key) == max(o + n for o, n in spans)
        # what the launch's stages hand each other in it, by name
        own = {"mflag", "foflag", "fxqf", "pflag", "qkf", "core", "resm", "fo"}
        assert own | {"iqn", "ikn", "fused", "sflag", "spart", "scored"} <= set(layout)
        assert ("wtl" in layout) == key.timeline
    for key in _keys(W, "final"):
        layout = W.scratch_layout(key)
        spans = sorted(layout.values())
        assert all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:]))
        # the stages up to the MLP's sum hand each other the same regions; none of
        # the next layer's front or selection
        assert {"mflag", "foflag", "core", "resm", "fo", "xn", "xrdy"} <= set(layout)
        assert not {"fxqf", "pflag", "qkf", "fused", "iqn", "ikn"} & set(layout)
        front = W.WholeBuild(rows=key.rows, dense=key.dense, tp=key.tp)
        assert W.scratch_bytes(key) < W.scratch_bytes(front)


def test_stage_lds_is_within_a_stages_share(whole):
    W = whole
    for key in _keys(W):
        need = W.stage_lds(key)
        assert {"core", "proj", "select"} <= set(need)
        assert max(need.values()) * 4 <= STAGE_LDS, need
    for key in _keys(W, "final"):
        need = W.stage_lds(key)
        assert "core" in need and not {"proj", "select"} & set(need)
        assert max(need.values()) * 4 <= STAGE_LDS, need


def test_keys_name_their_kernels_apart(whole):
    W = whole
    keys = (
        _keys(W)
        + _keys(W, "final")
        + [
            W.WholeBuild(rows=8, timeline=True),
            W.WholeBuild(rows=8, stop=False),
            W.WholeBuild(rows=8, grid=256),
            W.WholeBuild(rows=8, fault_site=3, fault_after=2),
        ]
    )
    names = [W.kernel_name(k) for k in keys]
    assert len(set(names)) == len(names)


def test_launcher_takes_the_arguments_the_stages_load(whole):
    W = whole
    launch = W.build_whole_layer(W.WholeBuild(rows=8))
    params = list(inspect.signature(launch.func).parameters)
    tail = ["wtab", "scratch", "sym", "peers", "rank", "epoch", "mode", "stream"]
    assert params == [*W.STEP_ARGS, *W.NUMBERS, *tail]
    # a stage set loads its arguments at the offsets of the kernel's signature
    assert [name for name, _ in W.KERNEL_ARGS] == params[:-1]
    for names in W.STAGE_ARGS.values():
        assert set(names) <= set(params)
    # the table: ``layer``'s weights first, as its launch has them, and no name twice
    from sgl_amd_mono.minimax_m31.gfx942 import layer

    mine = layer.WEIGHTS + layer.SHARED_WEIGHTS
    assert W.TABLE[: len(mine)] == mine and len(set(W.TABLE)) == len(W.TABLE)
    assert not set(W.TABLE) & set(W.STEP_ARGS)


def test_a_launch_is_held_to_the_bytes_it_reads(whole):
    W = whole
    for key in (W.WholeBuild(rows=8), W.WholeBuild(rows=32, dense=True, tp=1)):
        need = W.launch_bytes(key, **SERVED)
        named = set(W.STEP_ARGS) | {"wtab", "scratch", "sym", "peers", "epoch"}
        assert named <= set(need) and set(need) <= named | set(W.TABLE)
        assert need["scratch"] == W.scratch_bytes(key)
        assert need["wtab"] == 8 * len(W.TABLE)
        assert need["q"] == need["q_out"] == key.rows * 2048 * 2
        assert need["k_pool"] == need["ik_pool"] == SERVED["slots"] * 256
        W.check_launch(key, dict(need), **SERVED)
        for name in need:
            short = {**need, name: need[name] - 1}
            with pytest.raises(ValueError, match=name):
                W.check_launch(key, short, **SERVED)
            gone = {k: v for k, v in need.items() if k != name}
            with pytest.raises(ValueError, match=name):
                W.check_launch(key, gone, **SERVED)
    # the last layer's launch: no next layer's caches, positions or rotary cache
    for key in (
        W.WholeBuild(rows=8, tail="final"),
        W.WholeBuild(rows=32, tail="final"),
    ):
        need = W.launch_bytes(key, **SERVED)
        front = W.launch_bytes(W.WholeBuild(rows=key.rows), **SERVED)
        gone = {"positions", "k_pool", "v_pool", "ik_pool", "rope"}
        assert W.step_args(key) == tuple(n for n in W.STEP_ARGS if n not in gone)
        assert set(front) - set(need) == gone | {
            "q_out", "topk_out", "w_qkv", "s_qkv", "q_w", "k_w", "iq_w", "ik_w"
        }  # fmt: skip
        assert set(need) - set(front) == {"hidden"}
        assert need["hidden"] == need["res_new"] == key.rows * 6144 * 2
        assert need["scratch"] == W.scratch_bytes(key) < front["scratch"]
        assert all(need[n] == front[n] for n in set(need) - {"hidden", "scratch"})
        W.check_launch(key, dict(need), **SERVED)
        for name in need:
            short = {**need, name: need[name] - 1}
            with pytest.raises(ValueError, match=name):
                W.check_launch(key, short, **SERVED)
    key = W.WholeBuild(rows=8)
    assert W.step_args(key) == W.STEP_ARGS
    need = W.launch_bytes(key, **SERVED)
    # caches past what a masked read addresses, a table wider than the ranked blocks
    with pytest.raises(ValueError, match="is past"):
        W.check_launch(key, dict(need), **{**SERVED, "slots": 1 << 23})
    with pytest.raises(ValueError, match="is past"):
        W.check_launch(key, dict(need), **{**SERVED, "r2t_cols": (1 << 21) + 1})
    assert not W.size_reasons(2049, (1 << 20) + 16, SERVED["slots"])


def _entry_keys(W):
    from sgl_amd_mono.minimax_m31.gfx942.layout import WIDTHS

    whole = dict(vocab=4096, org_start=0, org_end=4096)
    return [W.EntryBuild(rows=rows, tp=1, **whole) for rows in WIDTHS] + [
        W.EntryBuild(rows=rows, **SHARD) for rows in WIDTHS
    ]


def test_the_entry_launch_places_its_stages_and_regions(whole):
    W = whole
    for key in _entry_keys(W):
        assert W.is_entry(key) and not W.is_entry(W.WholeBuild(rows=key.rows))
        order, bases = W.stage_order(key), W.stage_bases(key)
        names = [name for name, _ in order]
        # the embeddings and their sum, then a layer launch's tail
        assert names == ["embed", "reduce", "norm2", "proj", "qk", "pick"]
        front = W.WholeBuild(rows=key.rows, tp=key.tp)
        assert order[2:] == W.stage_order(front)[-4:]
        tail = {n: b for n, b in W.stage_bases(front).items() if n in names[2:]}
        assert bases == {"embed": 0, "reduce": 0, **tail}
        assert all(0 < tasks <= key.grid for _, tasks in order), order
        layout = W.scratch_layout(key)
        spans = sorted(layout.values())
        assert all(off % 8 == 0 and n > 0 for off, n in spans)
        assert all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:]))
        assert W.scratch_bytes(key) == max(o + n for o, n in spans)
        want = {"arf", "fxqf", "pflag", "qkf", "ar", "fxq", "fxs", "fused", "iqn"}
        assert want | {"ikn", "scored", "score"} == set(layout)
        assert layout["ar"][1] == key.rows * 6144 * 2
        need = W.stage_lds(key)
        assert set(need) == {"norm", "proj", "select"}
        assert max(need.values()) * 4 <= STAGE_LDS, need
        assert key.shard.vocab == key.vocab
    timed = W.EntryBuild(rows=8, timeline=True, **SHARD)
    assert W.scratch_layout(timed)["wtl"][1] == timed.grid * 8 * (1 + len(W.ENTRY_TL))
    # a kernel a key: the shard is in the name, and no layer launch has it
    keys = _entry_keys(W) + [
        timed,
        W.EntryBuild(rows=8, stop=False, **SHARD),
        W.EntryBuild(rows=8, grid=256, **SHARD),
        W.EntryBuild(rows=8, fault_site=2, fault_after=1, **SHARD),
        W.EntryBuild(rows=8, **{**SHARD, "added_end": 200767}),
    ]
    names = [W.kernel_name(k) for k in keys + _keys(W) + _keys(W, "final")]
    assert len(set(names)) == len(names)


def test_the_entry_launcher_takes_the_arguments_its_stages_load(whole):
    W = whole
    launch = W.build_whole_entry(W.EntryBuild(rows=8, **SHARD))
    params = list(inspect.signature(launch.func).parameters)
    tail = ["wtab", "scratch", "sym", "peers", "rank", "epoch", "mode", "stream"]
    assert params == [*W.ENTRY_ARGS, *W.NUMBERS, *tail]
    assert [name for name, _ in W.ENTRY_KERNEL_ARGS] == params[:-1]
    assert W.kernel_args(W.EntryBuild(rows=8, **SHARD)) == W.ENTRY_KERNEL_ARGS
    assert W.kernel_args(W.WholeBuild(rows=8)) == W.KERNEL_ARGS
    for names in W.ENTRY_STAGE_ARGS.values():
        assert set(names) <= set(params)
    # the tokens in place of a layer's own caches; the table by a layer table's names
    assert set(W.ENTRY_ARGS) - set(W.STEP_ARGS) == {"input_ids"}
    assert set(W.STEP_ARGS) - set(W.ENTRY_ARGS) == {"k_cache", "v_cache"}
    assert len(set(W.ENTRY_TABLE)) == len(W.ENTRY_TABLE)
    assert set(W.ENTRY_TABLE) - set(W.TABLE) == {"embed_w"}
    assert not set(W.ENTRY_TABLE) & set(W.ENTRY_ARGS)
    assert W.table_names(W.EntryBuild(rows=8, **SHARD)) == W.ENTRY_TABLE
    assert W.table_names(W.WholeBuild(rows=8)) == W.TABLE


def test_the_entry_launch_is_held_to_the_bytes_it_reads(whole):
    W = whole
    for key in (W.EntryBuild(rows=8, **SHARD), W.EntryBuild(rows=32, tp=1, **SHARD)):
        need = W.launch_bytes(key, **SERVED)
        assert W.step_args(key) == W.ENTRY_ARGS
        named = set(W.ENTRY_ARGS) | {"wtab", "scratch", "sym", "peers", "epoch"}
        assert set(need) == named | set(W.ENTRY_TABLE)
        assert need["embed_w"] == SHARD["vocab"] * 6144 * 2
        assert need["input_ids"] == need["locs"] == key.rows * 8
        assert need["wtab"] == 8 * len(W.ENTRY_TABLE)
        assert need["scratch"] == W.scratch_bytes(key)
        # the front's and the selection's buffers as a layer launch has them
        layer = W.launch_bytes(W.WholeBuild(rows=key.rows, tp=key.tp), **SERVED)
        same = set(need) - {"input_ids", "embed_w", "wtab", "scratch"}
        assert all(need[n] == layer[n] for n in same)
        W.check_launch(key, dict(need), **SERVED)
        for name in need:
            short = {**need, name: need[name] - 1}
            with pytest.raises(ValueError, match=name):
                W.check_launch(key, short, **SERVED)
            gone = {k: v for k, v in need.items() if k != name}
            with pytest.raises(ValueError, match=name):
                W.check_launch(key, gone, **SERVED)
        with pytest.raises(ValueError, match="is past"):
            W.check_launch(key, dict(need), **{**SERVED, "slots": 1 << 23})


def test_a_table_takes_tensors_a_launch_reads_at_their_address(whole):
    torch = pytest.importorskip("torch")
    from sgl_amd_mono.minimax_m31.gfx942.whole_runner import in_memory_order

    rows = torch.zeros(4, 6, 10, dtype=torch.uint8)
    view = rows.transpose(1, 2)  # how SGLang holds the routed experts
    assert not view.is_contiguous() and view.data_ptr() == rows.data_ptr()
    for name in ("w13", "s13", "w2", "s2"):
        assert in_memory_order(name, rows) and in_memory_order(name, view)
        # views whose bytes are not the tensor's from its address on
        assert not in_memory_order(name, rows[:, :, ::2])
        assert not in_memory_order(name, rows[:, :1].expand(4, 6, 10))
        assert not in_memory_order(name, rows.transpose(0, 1))
        assert not in_memory_order(name, rows[0].t())
    for name in ("wo", "norm2_w", "q", "res_new"):
        assert in_memory_order(name, rows) and not in_memory_order(name, view)


def _step(W, torch, key, slots=16):
    """A step's tensors of ``key``, on the CPU: two requests, a 64-position table."""
    made = {}
    for name in W.step_args(key):
        if name == "r2t":
            made[name] = torch.zeros(2, 64, dtype=torch.int32)
        elif name == "rope":
            made[name] = torch.zeros(64, 64, dtype=torch.bfloat16)
        elif name in ("seq_lens", "req_pool_indices"):
            made[name] = torch.zeros(2, dtype=torch.int64)
        elif name in ("input_ids", "locs", "positions"):
            made[name] = torch.zeros(key.rows, dtype=torch.int64)
        else:  # a cache
            made[name] = torch.zeros(slots, 1, 128, dtype=torch.bfloat16)
    return made


def test_a_launch_takes_a_steps_tensors_on_its_device(whole, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from sgl_amd_mono.minimax_m31.gfx942.layer import EPOCH_WORDS
    from sgl_amd_mono.minimax_m31.gfx942.whole_runner import WholeRunner, step_numbers

    W = whole
    cpu = torch.device("cpu")
    keys = (
        W.WholeBuild(rows=8),
        W.WholeBuild(rows=32, dense=True, tail="final"),
        W.EntryBuild(rows=8, **SHARD),
    )
    for key in keys:
        made = _step(W, torch, key)
        rope_rows = 64 if "rope" in made else 0
        assert step_numbers(key, cpu, made) == (2, 64, 16, rope_rows)
        for name, t in made.items():
            # a tensor on another device: its address is not one of the launch's card
            # (the meta device stands for it where there is no card)
            away = {**made, name: t.to("meta")}
            with pytest.raises(ValueError, match=f": {name} is .* on meta"):
                step_numbers(key, cpu, away)
            other = torch.int32 if t.dtype == torch.int64 else torch.int64
            with pytest.raises(ValueError, match=f": {name} is "):
                step_numbers(key, cpu, {**made, name: t.to(other)})
            gone = {k: v for k, v in made.items() if k != name}
            with pytest.raises(ValueError, match="takes"):
                step_numbers(key, cpu, gone)
        # every tensor on the CPU and the launch on a card
        with pytest.raises(ValueError, match="on cpu.* on cuda:0"):
            step_numbers(key, torch.device("cuda", 0), made)
        # the caches are one pool's: a launch takes one number of slots
        last = [n for n in made if n.endswith(("_pool", "_cache"))][-1]
        longer = torch.zeros(17, 1, 128, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match=f": {last} is .* the caches bf16"):
            step_numbers(key, cpu, {**made, last: longer})
        with pytest.raises(ValueError, match="rows, columns"):
            step_numbers(key, cpu, {**made, "r2t": made["r2t"][0].contiguous()})
    # the runner's own two, refused before anything is allocated or compiled
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    peers = torch.zeros(4, dtype=torch.int64)
    epoch = torch.zeros(EPOCH_WORDS, dtype=torch.int32)
    with pytest.raises(ValueError, match="peers is .* on meta"):
        WholeRunner(4, 0, 0, peers.to("meta"), cpu)
    with pytest.raises(ValueError, match="peers is torch.int32"):
        WholeRunner(4, 0, 0, peers.to(torch.int32), cpu)
    with pytest.raises(ValueError, match="epoch is .* on meta"):
        WholeRunner(4, 0, 0, peers, cpu, epoch=epoch.to("meta"))
    with pytest.raises(ValueError, match="epoch is torch.int64"):
        WholeRunner(4, 0, 0, peers, cpu, epoch=epoch.to(torch.int64))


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
    kinds = ("moe", "dense", "final", "entry")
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
        assert b["lds_bytes"] <= STAGE_LDS + KEEP_LDS, (kind, b)
        assert b["registers"] <= REGISTERS, (kind, b)
    # the waits for the other ranks that ``cross_card_waits`` names are the traced
    # kernels': a stage that gains or loses a wait moves them, and fails here
    line = [ln for ln in run.stdout.splitlines() if ln.startswith("SITES ")]
    assert line, log[-3000:]
    sites = json.loads(line[-1][len("SITES ") :])
    assert set(sites) == set(kinds)
    for kind, got in sites.items():
        assert got["traced"] and got["named"] == got["traced"], (kind, got)
        assert got["traced"][-1] < got["waits"], (kind, got)
    assert len(sites["entry"]["traced"]) == 1
    assert all(len(sites[kind]["traced"]) == 2 for kind in ("moe", "dense", "final"))
