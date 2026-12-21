"""DeepSeek-V4.1's prebuild (deepseek_v41/prebuild.py) and the offline plan builder
(common/prebuild_plan.py) on CPU: the plan names exactly the launchers ``precompile``
compiles, in one order on every rank; a launcher that has an object is never called
with dummy arguments; a plan read back from JSON names the same objects; and a host
without GPUs builds a plan, or refuses one of another digest."""

import json
import os

import pytest

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from sgl_amd_mono.common import prebuild as pb  # noqa: E402
from sgl_amd_mono.common import prebuild_plan  # noqa: E402
from sgl_amd_mono.deepseek_v41 import prebuild  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx950 import runner as rmod  # noqa: E402

# the target's variants: K1 (fold, index, iq), K2 (compressed, index)
TARGET = dict(
    k1={
        (True, False, False),
        (False, False, False),
        (True, True, True),
        (False, True, True),
    },
    k2={(True, True), (True, False), (False, False)},
    k2i=True,
)


def _runner(tp=2, rank=0):
    """A runner without buffers: the build methods read only these fields."""
    r = rmod.DSV41MonoRunner.__new__(rmod.DSV41MonoRunner)
    r.tp, r.rank = tp, rank
    r.route = dict(experts=rmod.EXPERTS, topk=rmod.ROUTE_TOPK, swa_width=rmod.WINDOW)
    r.ug_groups = None
    r.timeline_on = False
    r.token_par_on = True
    r.shuffled = False
    r.fault_site, r.fault_after = 0, 0
    r._kernels = {}
    r._scratch = {}
    r.k2i = None
    return r


class _K2i:
    def kernel(self, rows):
        return prebuild.k2i_of(rows)


@pytest.fixture
def compiled(monkeypatch):
    """``precompile`` on CPU: no capture check, no scratch, compile_only recorded."""
    out = []
    monkeypatch.setattr(rmod, "no_capture", lambda what: None)
    monkeypatch.setattr(rmod, "compile_only", out.append)
    monkeypatch.setattr(rmod.DSV41MonoRunner, "scratch", lambda self, tokens: None)
    return out


def test_the_plan_names_the_launchers_precompile_compiles(compiled):
    r = _runner()
    r.k2i = _K2i()
    for m in (1, 6, 7, 8, 48):
        kw = dict(TARGET, tok_par=r.tok_par(m))
        before = len(compiled)
        r.precompile(m, **kw)
        resolved = [pb._resolve(b, k) for b, k in r.builds(m, **kw)]
        assert len(resolved) == len(compiled) - before
        assert all(a is b for a, b in zip(resolved, compiled[before:])), m


def test_the_draft_plan_names_its_launchers(compiled):
    from sgl_amd_mono.deepseek_v41 import draft

    r = _runner()
    r.route = dict(experts=draft.EXPERTS, topk=draft.TOPK, swa_width=draft.SWA_WIDTH)
    r.ug_groups = draft.UG_GROUPS
    kw = dict(k1={(False, False), (True, False)}, k2={(False, False)})
    r.precompile(5, **kw)
    assert [pb._resolve(b, k) for b, k in r.builds(5, **kw)] == compiled


def test_precompile_does_not_call_a_launcher_that_has_an_object(compiled):
    r = _runner()
    launch = r.k1_kernel(1, True, False)
    launch._cf = object()
    try:
        r.precompile(1, k1={(True, False, False)}, k2={(True, False)})
        assert launch not in compiled
        assert len(compiled) == 1  # K2 still compiles
    finally:
        del launch._cf  # the launcher is cached process-wide


def test_every_rank_lists_the_same_builds():
    plans = []
    for rank in range(4):
        r = _runner(tp=4, rank=rank)
        widths = {m: dict(TARGET, tok_par=r.tok_par(m)) for m in range(1, 49)}
        plans.append([e for m in widths for e in r.builds(m, **widths[m])])
    assert all(p == plans[0] for p in plans)
    assert len(plans[0]) == 48 * 8


def test_a_plan_read_back_from_json_names_the_same_objects(tmp_path):
    r = _runner()
    entries = [
        e for m in (1, 8, 48) for e in r.builds(m, **dict(TARGET, tok_par=r.tok_par(m)))
    ]
    p = prebuild_plan.write(str(tmp_path), "deepseek_v41", 2, entries)
    with open(p) as f:
        plan = json.load(f)
    assert plan["digest"] == pb._sources_digest()
    assert plan["env"] == {k: os.environ.get(k) for k in pb._CODEGEN_ENV}
    assert [pb.job_name(b, kw) for b, kw in plan["jobs"]] == [
        pb.job_name(b, kw) for b, kw in entries
    ]


def test_restore_env_sets_and_clears(monkeypatch):
    monkeypatch.setenv("HSA_XNACK", "1")
    monkeypatch.delenv("FLYDSL_GPU_ARCH", raising=False)
    prebuild_plan.restore_env({"env": {"HSA_XNACK": None, "FLYDSL_GPU_ARCH": "gfx950"}})
    assert "HSA_XNACK" not in os.environ
    assert os.environ["FLYDSL_GPU_ARCH"] == "gfx950"


def test_a_plan_of_another_digest_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(pb.DIR_ENV, str(tmp_path))
    plan = {
        "version": 1,
        "digest": "0" * 12,
        "env": {},
        "jobs": [[prebuild.K2I, {"tokens": 1}]],
    }
    with pytest.raises(SystemExit, match="nothing would load"):
        prebuild_plan.build(plan)
    assert os.listdir(tmp_path) == []


def test_a_host_without_gpus_builds_a_plan(tmp_path, monkeypatch):
    """One K1, K2 and K2i at one row, built by a worker that sees no GPU."""
    monkeypatch.setenv(pb.DIR_ENV, str(tmp_path))
    r = _runner()
    entries = r.builds(1, k1={(True, False, False)}, k2={(True, False)}, k2i=True)
    out = prebuild_plan.write(str(tmp_path), "deepseek_v41", 2, entries)
    with open(out) as f:
        plan = json.load(f)
    st = prebuild_plan.build(plan, workers=3, timeout=1800)
    assert st["failed"] == [], st
    if pb.aot_supported():
        assert st["built"] + st["cached"] == 3, st
        objs = [f for f in os.listdir(st["dir"]) if f.endswith(".o")]
        assert len(objs) == 3
    else:
        assert st["warmed"] == 3, st
