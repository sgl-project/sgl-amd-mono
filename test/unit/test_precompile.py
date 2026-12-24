"""The parallel compile: each key once, and a failure leaves the launches to their first call."""

import os
import pickle
import subprocess
import sys
import time
import types

import pytest

from sgl_amd_mono.common import precompile


def build(key):
    raise AssertionError("compiled in the server's process")


@pytest.fixture
def runs(monkeypatch, tmp_path):
    """The keys of each process started; ``runs.fail`` makes the next ones fail."""
    out = types.SimpleNamespace(keys=[], fail=False)

    def run(job):
        out.keys.append(pickle.loads(job)[1])
        if out.fail:
            raise subprocess.CalledProcessError(1, "helper")

    monkeypatch.setitem(sys.modules, "flydsl", types.SimpleNamespace(__version__="0"))
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(precompile, "_run_helper", run)
    monkeypatch.setattr(precompile.torch.cuda, "current_device", lambda: 0)
    return out


def test_a_key_compiles_once_until_its_sources_change(runs):
    precompile.compile_parallel(build, [1, 2, 2, 3], "a")
    precompile.compile_parallel(build, [1, 2, 3], "a")
    assert runs.keys == [[1, 2, 3]]
    precompile.compile_parallel(build, [1, 2, 3], "b")
    assert runs.keys == [[1, 2, 3]] * 2


def test_a_failure_is_logged_and_tried_again(runs, caplog):
    runs.fail = True
    precompile.compile_parallel(build, [1, 2], "a")
    assert "failed" in caplog.text
    runs.fail = False
    precompile.compile_parallel(build, [1, 2], "a")
    assert runs.keys == [[1, 2]] * 2


def test_a_timeout_stops_the_workers_too(monkeypatch, tmp_path):
    pid = tmp_path / "pid"
    helper = tmp_path / "helper"
    helper.write_text(f"#!/bin/sh\nsleep 60 &\necho $! > {pid}\nwait\n")
    helper.chmod(0o755)
    monkeypatch.setattr(precompile.sys, "executable", str(helper))
    monkeypatch.setattr(precompile, "TIMEOUT_S", 1)
    with pytest.raises(subprocess.TimeoutExpired):
        precompile._run_helper(b"")
    for _ in range(50):  # the killed worker is reaped by init
        try:
            os.kill(int(pid.read_text()), 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise AssertionError("the worker outlived the helper")
