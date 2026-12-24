"""The parallel compile: each key once, and a failure leaves the launches to their first call."""

import os
import pickle
import signal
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

    def run(cmd, input, **kw):
        out.keys.append(pickle.loads(input)[1])
        if out.fail:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setitem(sys.modules, "flydsl", types.SimpleNamespace(__version__="0"))
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(precompile.subprocess, "run", run)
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


@pytest.mark.parametrize("gone, timeout", [(True, 60), (False, 0)])
def test_the_workers_stop_with_the_server_or_after_the_timeout(tmp_path, gone, timeout):
    alive = tmp_path / "alive"
    parent = 0 if gone else os.getpid()
    code = f"""
import subprocess
from sgl_amd_mono.common.precompile import _stop_group
subprocess.Popen(["sh", "-c", "sleep 2; touch {alive}"])
_stop_group({parent}, {timeout})
"""
    p = subprocess.run([sys.executable, "-c", code], start_new_session=True)
    assert p.returncode == -signal.SIGKILL
    time.sleep(2.5)
    assert not alive.exists(), "a worker outlived the helper"
