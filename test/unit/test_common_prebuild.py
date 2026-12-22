"""The prebuild worker pool (common/prebuild.py) on CPU: a build, its reuse from a
kept directory, and each failure path, which must leave the launcher to compile in
the serving process rather than stop it."""

import os
import sys
import textwrap
import time

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.common import prebuild as pb  # noqa: E402

# a small real build: Kimi-K3's K1 front at 6 rows (about a second to compile)
OK = "sgl_amd_mono.kimi_k3.gfx950.attention.kda:build"


def _ok_kwargs(nblocks=2):
    from sgl_amd_mono.kimi_k3.gfx950.attention.kda import KdaPreBuild

    key = KdaPreBuild(
        tokens=6, qlen=6, nblocks=nblocks, delta=False, state_len=8, ring=True
    )
    return {"key": key}


@pytest.fixture
def builders(tmp_path, monkeypatch):
    """A module of misbehaving builders, importable by the workers too."""
    mod = tmp_path / "mods"
    mod.mkdir()
    (mod / "pb_test_builders.py").write_text(
        textwrap.dedent(
            """
            import time

            def boom(**kw):
                raise ValueError("builder failed")

            def hang(**kw):
                time.sleep(600)
            """
        )
    )
    path = os.pathsep.join([str(mod), os.environ.get("PYTHONPATH", "")])
    monkeypatch.setenv("PYTHONPATH", path)
    monkeypatch.syspath_prepend(str(mod))
    return "pb_test_builders"


def _wait_started(pool, name, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        job = pool._known.get(name)
        if job is not None and job.get("started_at"):
            return
        time.sleep(0.1)
    raise AssertionError(f"{name} never started")


def test_a_build_and_its_reuse_from_a_kept_directory(tmp_path):
    out = str(tmp_path / "objs")
    os.makedirs(out)
    pool = pb.Pool(1, out_dir=out)
    try:
        name = pool.submit(OK, _ok_kwargs())
        r = pool.wait([name], timeout=600)[name]
        if not pb.aot_supported():
            # FlyDSL without load_module: the build went into FlyDSL's disk cache
            assert r and r.get("warmed") is True, r
            return
        assert r and "path" in r, r
        assert os.path.getsize(r["path"]) > 0
        # only the finished object is under its name: no temporary left behind
        assert not [f for f in os.listdir(out) if f.startswith(".")]
    finally:
        pool.shutdown()
    again = pb.Pool(1, out_dir=out)
    try:
        r = again.wait([again.submit(OK, _ok_kwargs())], timeout=5)
        assert list(r.values())[0].get("cached") is True
    finally:
        again.shutdown()


def test_a_builder_that_raises_is_compiled_in_place(builders):
    pool = pb.Pool(1)
    try:
        st = pb.build_and_attach(pool, [(f"{builders}:boom", {"x": 1})])
        assert st["attached"] == 0 and st["failed"] == 1
        name = pb.job_name(f"{builders}:boom", {"x": 1})
        assert "ValueError: builder failed" in pool.result(name)["error"]
    finally:
        pool.shutdown()
    # a temporary directory goes with the pool
    assert not os.path.exists(pool.dir)


def test_a_dropped_job_is_cancelled(builders):
    pool = pb.Pool(1)
    try:
        busy = pool.submit(f"{builders}:hang", {})
        _wait_started(pool, busy)
        queued = pool.submit(OK, _ok_kwargs())
        assert pool.keep_only([busy]) == 1
        assert pool.result(queued) == {"name": queued, "error": "cancelled"}
        # the wait does not block forever on the job that never ends
        assert pool.wait([busy], timeout=1)[busy] is None
    finally:
        pool.shutdown()


def test_a_killed_worker_fails_its_job_and_the_queue(builders):
    pool = pb.Pool(1)
    try:
        busy = pool.submit(f"{builders}:hang", {})
        _wait_started(pool, busy)
        queued = pool.submit(OK, _ok_kwargs(3))
        pool.workers[0].proc.kill()
        res = pool.wait([busy, queued], timeout=60)
        assert "worker 0" in res[busy]["error"]
        assert res[queued]["error"] == "no worker left"
        later = pool.submit(OK, _ok_kwargs(4))
        assert pool.result(later)["error"] == "no worker left"
    finally:
        pool.shutdown()


def test_an_object_that_does_not_load_leaves_the_launcher_alone(tmp_path):
    from types import SimpleNamespace

    bad = tmp_path / "bad.o"
    bad.write_bytes(b"not an object")
    launch = SimpleNamespace()
    assert pb.try_attach(launch, str(bad)) is False
    assert getattr(launch, "_cf", None) is None


def test_the_object_directory_names_the_target(monkeypatch):
    from sgl_amd_mono.common import arch

    monkeypatch.setattr(pb, "_SOURCES_DIGEST", None)
    a = pb._sources_digest()
    monkeypatch.setattr(pb, "_SOURCES_DIGEST", None)
    monkeypatch.setattr(arch, "BLOCKS", arch.BLOCKS // 2)
    b = pb._sources_digest()
    monkeypatch.setattr(pb, "_SOURCES_DIGEST", None)
    monkeypatch.setenv("HSA_XNACK", "1")
    c = pb._sources_digest()
    assert len({a, b, c}) == 3
    monkeypatch.setattr(pb, "_SOURCES_DIGEST", None)


def test_the_workers_follow_this_nodes_ranks(monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert pb.local_ranks(8) == 4
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    assert pb.local_ranks(4) == 4
    assert sys.modules["sgl_amd_mono.common.prebuild"] is pb


def test_shutdown_with_busy_workers_takes_one_grace_period(builders):
    pool = pb.Pool(3)
    names = [pool.submit(f"{builders}:hang", {"i": i}) for i in range(3)]
    for n in names:
        _wait_started(pool, n)
    t = time.time()
    pool.shutdown()
    assert time.time() - t < 10  # one 5 s grace period, not 5 s a worker
    assert all(w.proc.poll() is not None for w in pool.workers)


def test_a_worker_that_dies_before_it_is_ready_fails_fast(monkeypatch):
    # the worker command exits at once: its reader thread must find the pool's
    # worker list, and later jobs fail at once instead of waiting for the timeout
    monkeypatch.setattr(pb.sys, "executable", "/bin/false")
    pool = pb.Pool(2)
    try:
        end = time.time() + 30
        while pool.workers and time.time() < end:
            time.sleep(0.1)
        assert pool.workers == []
        name = pool.submit(OK, _ok_kwargs())
        assert pool.wait([name], timeout=5)[name]["error"] == "no worker left"
    finally:
        pool.shutdown()


def test_a_pool_that_cannot_start_leaves_the_builds_in_place(tmp_path, monkeypatch):
    blocked = tmp_path / "file"
    blocked.write_text("not a directory")
    monkeypatch.setenv(pb.DIR_ENV, str(blocked))
    monkeypatch.setattr(pb, "_SHARED", None)
    assert pb.shared_pool(1) is None


def test_a_constexpr_launcher_is_refused():
    from types import SimpleNamespace

    from flydsl.expr.typing import Constexpr, Int32, Int64

    def ok(a: Int64, b: Int32, stream=None): ...

    def bad(a: Int64, tile: Constexpr[int], stream=None): ...

    assert pb.runtime_params(SimpleNamespace(func=ok)) == ["a", "b"]
    with pytest.raises(TypeError, match="tile"):
        pb.runtime_params(SimpleNamespace(func=bad))


def test_an_object_that_fails_to_load_compiles_in_place(tmp_path):
    bad = tmp_path / "bad.o"
    bad.write_bytes(b"not an object")
    entries = [(OK, _ok_kwargs(5), "n0")]
    res = {"n0": {"name": "n0", "path": str(bad)}}
    if not pb.aot_supported():
        pytest.skip("this FlyDSL has no flyc.load_module")
    st = pb.load_agreed(None, entries, res)
    assert st == dict(attached=0, failed=1, warmed=0)
    assert getattr(pb._resolve(*entries[0][:2]), "_cf", None) is None
