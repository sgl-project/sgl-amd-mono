# SPDX-License-Identifier: Apache-2.0
"""Every launch a step calls by itself is dispatched compiled (``deepseek_v4/compiled.py``).

FlyDSL traces a plain ``@flyc.jit`` call again on every call, so a launcher that a
host calls as it was built costs tenths of a second of Python at every step of a
server without decode graphs. The hosts below hold their launchers behind
``compiled.Launch``: the draft's boundary, tail and FFN launches, the Markov block,
the step's attention metadata, and of two requests a step the ``post`` launch and
the draft's one FFN launch. (The assembled span launches compile in their assembler.)

AITER's ``_run_compiled`` and the kernel modules are stood in for: a CPU job has
neither, and nothing is compiled or launched here.
"""

import importlib.util
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

import sgl_amd_mono
from sgl_amd_mono.deepseek_v4 import compiled

PACKAGE = Path(sgl_amd_mono.__file__).parent / "deepseek_v4"
BASE = "sgl_amd_mono.deepseek_v4"
SHIM = "aiter.ops.flydsl.kernels.tensor_shim"
STREAM = "the step's stream"


class Launcher:
    """A FlyDSL launcher's stand-in: the parameters ``compile_only`` reads, and a plain
    call that fails the test (FlyDSL would trace it again)."""

    def __init__(self, name="a launch"):
        self.name = name
        self.func = lambda a, b, stream=None: None

    def __call__(self, *args, **kwargs):
        pytest.fail(f"{self.name} was called as a plain launcher")


@pytest.fixture
def dispatched(monkeypatch):
    """AITER's ``_run_compiled`` stood in for: every (launcher, arguments, whether
    FlyDSL's compile-only mode was on) it was called with."""
    calls = []
    for name in ("aiter", "aiter.ops", "aiter.ops.flydsl", "aiter.ops.flydsl.kernels"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    shim = types.ModuleType(SHIM)
    shim._run_compiled = lambda exe, *args: calls.append(
        (exe, args, os.environ.get("COMPILE_ONLY") == "1")
    )
    monkeypatch.setitem(sys.modules, SHIM, shim)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: STREAM)
    return calls


def _load(monkeypatch, rel: str, name: str, fakes: dict):
    """The module at ``rel`` under the package, by its file and under ``name``, with
    the modules ``fakes`` names stood in for (each is put under its package, which is
    stood in for too: the real ones import AITER's kernels)."""
    for full, members in fakes.items():
        parent, _, child = full.rpartition(".")
        if not isinstance(sys.modules.get(parent), _Package):
            package = _Package(parent)
            package.__path__ = []
            monkeypatch.setitem(sys.modules, parent, package)
        module = types.ModuleType(full)
        vars(module).update(members)
        monkeypatch.setitem(sys.modules, full, module)
        setattr(sys.modules[parent], child, module)
    spec = importlib.util.spec_from_file_location(name, PACKAGE / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Package(types.ModuleType):
    pass


def _pointers(*tensors) -> tuple:
    return tuple(t.data_ptr() for t in tensors)


# ---------------------------------------------------------------------------------
# the dispatch itself
# ---------------------------------------------------------------------------------
def test_a_launch_goes_through_aiters_compiled_dispatch_with_the_stream_last(
    dispatched,
):
    launcher = Launcher()
    launch = compiled.Launch(launcher)
    assert launch(1, 2, 3, stream=STREAM) is None
    launch(4, 5, 6, stream="another stream")
    # the launcher itself is what AITER keeps the compiled function on: the same
    # object at every call, with that call's arguments and stream
    assert dispatched == [
        (launcher, (1, 2, 3, STREAM), False),
        (launcher, (4, 5, 6, "another stream"), False),
    ]


def test_a_launch_needs_its_stream():
    with pytest.raises(TypeError):
        compiled.Launch(Launcher())(1, 2)


def test_compile_only_compiles_a_wrapped_launch_and_launches_nothing(dispatched):
    """``common.precompile.compile_only`` reads the launcher's own parameters and
    calls the launch in FlyDSL's compile-only mode, where AITER's dispatch compiles
    without launching."""
    from sgl_amd_mono.common.precompile import compile_only

    launcher = Launcher()
    launch = compiled.Launch(launcher)
    assert launch.func is launcher.func
    assert "COMPILE_ONLY" not in os.environ
    compile_only(launch)
    assert dispatched == [(launcher, (0, 0, STREAM), True)]
    assert "COMPILE_ONLY" not in os.environ


# ---------------------------------------------------------------------------------
# the hosts: what each holds is the compiled launch
# ---------------------------------------------------------------------------------
def test_the_drafts_boundary_launch_is_compiled_once(monkeypatch, dispatched):
    built = []

    def build_mhc(rows, opts, role):
        built.append(Launcher(f"the boundary launch ({role})"))
        return built[-1]

    kernel = dict(
        HC=4,
        H=8,
        EPOCH_WORDS=8,
        EPOCH_WORD=0,
        NREC=1,
        NSTAMP=1,
        ROLE_SLICES="slices",
        ROLE_ROWS="rows",
        ROLE_BOTH="both",
        slices_of=lambda opts: 2,
        arm_epoch=lambda epoch, deadline_s: deadline_s,
        mbox_pairs=lambda rows, slices, opts: 4,
        build_mhc=build_mhc,
    )
    name = f"{BASE}.gfx950.stages.mhc_boundary"
    mb = _load(
        monkeypatch,
        "gfx950/stages/mhc_boundary.py",
        name,
        {f"{BASE}.gfx950.stages.mhc_boundary_kernel": kernel},
    )
    S, HC, H = 6, 4, 8
    bnd = mb.MhcBoundary(S, "cpu", deadline_s=1.0)
    (launch,) = bnd.kernels().values()
    assert isinstance(launch, compiled.Launch) and launch.launch is built[0]
    assert bnd.kernels() is bnd.kernels() and len(built) == 1  # built once

    bf16, f32 = torch.bfloat16, torch.float32
    w = tuple(torch.zeros(2, dtype=f32) for _ in range(4))
    outs = (
        torch.zeros(S, HC, H, dtype=bf16),
        torch.zeros(S, H, dtype=bf16),
        torch.zeros(S, HC, dtype=f32),
        torch.zeros(S, HC, HC, dtype=f32),
    )
    h = mb.MhcHandle({"A": w}, {"A": outs})
    x = torch.zeros(S, H, dtype=bf16)
    residual = torch.zeros(S, HC, H, dtype=bf16)
    post = torch.zeros(S, HC, dtype=f32)
    comb = torch.zeros(S, HC, HC, dtype=f32)
    for _ in range(2):  # two steps: the same compiled launch
        assert bnd.boundary(h, "A", x, residual, post, comb) == outs
    want = _pointers(
        x, residual, post, comb, *w, *outs, bnd.mbox, bnd.epoch, bnd.stamps
    )
    assert dispatched == [(built[0], (*want, STREAM), False)] * 2


def _draft_stage(monkeypatch, template="t1", fakes=None, **stages):
    """A template's ``draft_stage.py``, the stage modules ``stages`` names (and the
    modules of ``fakes``) stood in for."""
    fakes = dict(fakes or {})
    fakes.update({f"{BASE}.gfx950.stages.{name}": m for name, m in stages.items()})
    return _load(
        monkeypatch,
        f"gfx950/{template}/draft_stage.py",
        f"deepseek_v4_{template}_draft_stage_compiled",
        fakes,
    )


@pytest.mark.parametrize("template, rows", [("t1", 6), ("t2", 12)])
def test_the_drafts_tail_launch_is_compiled_once(
    monkeypatch, dispatched, template, rows
):
    launcher = Launcher("the tail launch")
    ints = lambda n=4: torch.zeros(n, dtype=torch.int32)  # noqa: E731
    state = NS(
        half=3,
        rank=5,
        peer=NS(local=77, addresses=ints()),
        mbox=ints(),
        epoch=ints(),
        stamps=ints(),
    )
    asked, exchanged = [], []

    def build_wob_mhc(rows, tp, half, opts):
        asked.append((rows, tp, half, opts))
        return launcher

    def peers(*args, **kwargs):
        exchanged.append((args, kwargs))
        return state

    ds = _draft_stage(
        monkeypatch,
        template,
        attn_back_mhc=dict(build_wob_mhc=build_wob_mhc),
        mhc_boundary_ar=dict(MhcArB=peers, ar_half_bytes=lambda rows, tp: 3),
    )
    assert ds.ROWS == rows
    # the launch is a rank's own work: built for the peer half its rows and TP fix,
    # before anything is exchanged
    tail = ds.DraftTail(rows, 8)
    assert asked == [(rows, 8, 3, None)] and not exchanged and tail.mb is None
    assert isinstance(tail.k, compiled.Launch) and tail.k.launch is launcher
    # ... its peer buffer and epoch are the exchange, a step of its own
    tail.exchange("cpu", 5, 8, "the group", 1.0)
    assert exchanged == [(("cpu", 5, 8, "the group", rows), {"deadline_s": 1.0})]
    assert tail.mb is state

    t = [torch.zeros(4) for _ in range(15)]
    o, wob, wob_s, residual, post, comb = t[:6]
    w, out = tuple(t[6:10]), tuple(t[10:15])
    tail.run(o, wob, wob_s, residual, post, comb, w, out)
    want = (
        *_pointers(o, wob, wob_s),
        77,
        state.peer.addresses.data_ptr(),
        5,
        *_pointers(residual, post, comb, *w, *out),
        *_pointers(state.mbox, state.epoch, state.stamps),
    )
    assert dispatched == [(launcher, (*want, STREAM), False)]


@pytest.mark.parametrize("template, rows", [("t1", 6), ("t2", 12)])
def test_the_drafts_tail_refuses_a_peer_buffer_of_another_half(
    monkeypatch, template, rows
):
    """The launch is built before its peer buffer exists, for the half that buffer
    will have: a buffer of another half is refused, not written past."""
    ds = _draft_stage(
        monkeypatch,
        template,
        attn_back_mhc=dict(build_wob_mhc=lambda *a: Launcher("the tail launch")),
        mhc_boundary_ar=dict(
            MhcArB=lambda *a, **kw: NS(half=4), ar_half_bytes=lambda rows, tp: 3
        ),
    )
    tail = ds.DraftTail(rows, 8)
    with pytest.raises(RuntimeError, match="a peer half of 3 B.*has 4 B"):
        tail.exchange("cpu", 5, 8, "the group", 1.0)


def test_a_draft_stages_ffn_handle_carries_compiled_launches(monkeypatch, dispatched):
    """``run_ffn`` (the layer's own, in a kernel module) calls the two launchers its
    handle carries: the draft's handles carry them compiled."""
    ds = _draft_stage(monkeypatch)
    route, down = Launcher("the router launch"), Launcher("the down launch")
    asked = []

    def prepare(state, meta):
        asked.append((state, meta))
        return NS(rug=(route, "the route's layout"), down=down, w13="untouched")

    hf = ds.ffn_handle(NS(prepare=prepare), {"a": 1}, {"b": 2})
    assert asked == [({"a": 1}, {"b": 2})] and hf.w13 == "untouched"
    launch, layout = hf.rug
    assert layout == "the route's layout"
    assert isinstance(launch, compiled.Launch) and launch.launch is route
    assert isinstance(hf.down, compiled.Launch) and hf.down.launch is down
    # called as ``run_ffn`` calls them
    launch(1, 2, stream=STREAM)
    hf.down(3, stream=STREAM)
    assert dispatched == [(route, (1, 2, STREAM), False), (down, (3, STREAM), False)]


def test_the_two_request_drafts_ffn_launch_is_compiled_once(monkeypatch, dispatched):
    """Two requests' draft stages run their FFN in one launch (``t2/draft_ffn.py``),
    which its runner calls as it was handed it: the stages hand it compiled."""
    built = []

    def build_dffn(*key):
        built.append((key, Launcher("the two-request draft FFN launch")))
        return built[-1][1]

    ds = _draft_stage(
        monkeypatch, "t2", {f"{BASE}.gfx950.t2.draft_ffn": dict(build_dffn=build_dffn)}
    )
    launch = ds.ffn_launch(8)
    ((key, launcher),) = built
    assert key == (12, False, True, 8)
    assert isinstance(launch, compiled.Launch) and launch.launch is launcher
    launch(1, 2, stream=STREAM)  # as ``DraftFfn.run`` calls it
    assert dispatched == [(launcher, (1, 2, STREAM), False)]


@pytest.mark.parametrize("template", ["t1", "t2"])
def test_the_draft_stages_compile_every_launch_a_rank_builds_alone(
    monkeypatch, template
):
    """``DraftStages.precompile`` compiles every launch the stages build without
    their peers -- the attention core, the boundary's kernels, the tail and, of two
    requests a step, the one FFN launch (one request's FFN layer compiles its own
    launches, the build's next call: test_deepseek_v4_ffn_precompile.py) -- so that
    none is left to compile at its first call, inside a step. That it runs before
    the stages' vote is test_deepseek_v4_check_collectives.py's, which stands it in."""
    from sgl_amd_mono.common import precompile

    done = []
    monkeypatch.setattr(precompile, "compile_only", done.append)
    ds = _draft_stage(monkeypatch, template)
    boundary = {"A": "boundary A's launch", "B": "boundary B's launch"}
    stages = NS(
        da=NS(compile_only=lambda: done.append("the attention core")),
        bnd=NS(kernels=lambda: boundary),
        tail=NS(k="the tail launch"),
        ffn_k="the FFN launch",  # two requests a step alone
    )
    ds.DraftStages.precompile(stages)
    want = ["the attention core", *boundary.values(), "the tail launch"]
    if template == "t2":
        want.append("the FFN launch")
    assert done == want


def test_the_two_request_post_launch_is_compiled_once(monkeypatch, dispatched):
    """Two requests' ``post`` is one launch written by hand behind the glue's host
    protocol: 60 calls a verify step (every layer but the model's first), each of
    them the compiled launch."""
    from sgl_amd_mono.deepseek_v4 import span_host

    built, asked = [], []

    def build_post2(hash_route, bias_bf16, tp):
        asked.append((hash_route, bias_bf16, tp))
        built.append(Launcher(f"the post launch (hash {hash_route})"))
        return built[-1], "the kernel"

    lh = _load(
        monkeypatch,
        "gfx950/t2/layer_host.py",
        f"{BASE}.gfx950.t2.layer_host",
        {
            f"{BASE}.gfx950.t2.binders": dict(BINDERS={}),
            f"{BASE}.gfx950.t2.fault": dict(sites=lambda name: {}),
            f"{BASE}.gfx950.t2.post_launch": dict(
                build_post2=build_post2, kernel_name=lambda *a: "dsv4_t2_post"
            ),
        },
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    key = NS(hash_route=False, span=("post",), batch=2, tp=8)
    host = lh.PostHost(key)
    assert isinstance(host.launch, compiled.Launch) and host.launch.launch is built[0]
    # built for the key's TP size (a gate-routed layer: the bias in bf16)
    assert asked == [(False, True, 8)]
    # one kernel a route, shared by the layers' hosts
    assert lh.PostHost(key).launch is host.launch and len(built) == 1
    host.compile()
    assert dispatched == [(built[0], (0, 0, STREAM), True)]

    ints = lambda n=4: torch.zeros(n, dtype=torch.int32)  # noqa: E731
    host.rt = NS(epoch=ints(), scratch=ints(), sym=11, peers=12, rank=3)
    names = (
        "woa woa_s wob wob_s hc_fn hc_scale hc_base norm_w B.residual B.x B.post "
        "B.comb gate_w bias route.ids route.weights w13 w13s w2 w2s ffn_out"
    ).split()
    static = {name: 100 + i for i, name in enumerate(names)}
    outs = {"ffn_out": torch.zeros(1)}
    handle = span_host.Handle(static=static, outs=outs, held=[])
    R, HC, H = lh.ROWS, lh.HC, lh.H
    ins = {
        "in.input_ids": torch.zeros(R, dtype=torch.int64),
        "xq": torch.zeros(R * 2 * 4096, dtype=torch.uint8),
        "xs": torch.zeros(R * 2 * 32, dtype=torch.uint8),
        "A.residual": torch.zeros(R, HC, H, dtype=torch.bfloat16),
        "A.post": torch.zeros(R, HC, dtype=torch.float32),
        "A.comb": torch.zeros(R, HC, HC, dtype=torch.float32),
    }
    for _ in range(2):  # two layers' calls: the same compiled launch
        assert host.run("post", handle, ins, {}) == outs
    for exe, args, compile_only in dispatched[1:]:
        assert exe is built[0] and not compile_only
        # the runtime's five, the launch's 28 tensors, the stream last
        assert args[2:5] == (11, 12, 3) and args[-1] == STREAM and len(args) == 34
    assert len(dispatched) == 3


def test_the_step_metadata_launch_is_compiled_once_a_layout(monkeypatch, dispatched):
    built = []

    def build(p, offs):
        built.append(Launcher(f"the metadata launch of {p}"))
        return built[-1]

    arenas = (torch.zeros(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int64))
    layout = dict(
        HIP="the backend's module",
        layout=lambda be, raw: raw.layout,
        offsets=lambda p: ({"a": (0, 4)}, None),
        alloc=lambda p, device: {"__arenas__": arenas},
        tree=lambda be, fb, raw, t: NS(tree=t),
    )
    host = _load(
        monkeypatch,
        "verify_meta/host.py",
        f"{BASE}.verify_meta.host",
        {
            f"{BASE}.verify_meta.kernel": dict(build=build),
            f"{BASE}.verify_meta.layout": layout,
        },
    )
    ints = lambda: torch.zeros(4, dtype=torch.int64)  # noqa: E731
    be = NS(req_to_token=ints(), token_to_kv_pool=NS(full_to_swa_index_mapping=ints()))
    fb = NS(out_cache_loc=ints())

    def step(name):
        raw = NS(
            layout=name,
            seq_lens=ints(),
            req_pool_indices=ints(),
            out_cache_loc=ints(),
        )
        md = host.build(be, fb, raw)
        assert md.tree == {"__arenas__": arenas} and md._md_arenas == arenas
        return _pointers(
            raw.seq_lens,
            raw.req_pool_indices,
            raw.out_cache_loc,
            fb.out_cache_loc,
            be.req_to_token,
            be.token_to_kv_pool.full_to_swa_index_mapping,
            *arenas,
        )

    verify = [step("a verify step") for _ in range(2)]
    draft = step("a draft step")
    # one launcher a layout, built once and dispatched compiled at every step
    assert [b.name for b in built] == [
        "the metadata launch of a verify step",
        "the metadata launch of a draft step",
    ]
    assert dispatched == [
        (built[0], (*verify[0], STREAM), False),
        (built[0], (*verify[1], STREAM), False),
        (built[1], (*draft, STREAM), False),
    ]


class Runner:
    """``draft_markov.MarkovRunner``'s shape: ``run`` and ``precompile`` call what
    ``kernel(b)`` hands them."""

    def __init__(self, *args):
        self.args, self.built = args, {}

    def kernel(self, b):
        if b not in self.built:
            self.built[b] = Launcher(f"the Markov launch of {b} requests")
        return self.built[b]

    def precompile(self, b):
        from sgl_amd_mono.common.precompile import compile_only

        compile_only(self.kernel(b))

    def run(self, b, *pointers):
        self.kernel(b)(*pointers, stream=torch.cuda.current_stream())


def test_the_markov_block_launch_is_compiled_once_a_batch(monkeypatch, dispatched):
    from sgl_amd_mono.deepseek_v4 import draft_sampler as sampler

    monkeypatch.setattr(sampler, "_markov", lambda t: NS(MarkovRunner=Runner))
    shard = NS(org_vocab_start=0, org_vocab_end=4)
    group = NS(rank_in_group=3, world_size=8, cpu_group="the CPU group")
    head = NS(
        _tp_shard=shard,
        _shard_group=group,
        markov_w1=NS(weight=torch.zeros(4, 2)),
        markov_w2=NS(weight=torch.zeros(4, 2)),
    )
    model = NS(markov_head=head, lm_head=NS(num_embeddings_per_partition=4))
    s = sampler._Sampler(model, 6, NS(key=9), None, None, None, ["t1"])
    assert s.runners == {}  # (a rank's own reads: no runner before the exchange)
    s.exchange(1.0)
    runner = s.runners["t1"]
    assert runner.args == (torch.device("cpu"), 3, 8, "the CPU group", 4, 1.0)

    for _ in range(2):  # the batch's one launcher behind it, whenever it is asked
        launch = runner.kernel(1)
        assert isinstance(launch, compiled.Launch)
        assert launch.launch is runner.built[1]
    s.precompile("t1", 1)
    runner.run(1, 11, 12)
    runner.run(1, 13, 14)
    assert dispatched == [
        (runner.built[1], (0, 0, STREAM), True),
        (runner.built[1], (11, 12, STREAM), False),
        (runner.built[1], (13, 14, STREAM), False),
    ]
