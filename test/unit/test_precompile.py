"""The parallel compile: each key once, and a failure leaves the launches to their first call."""

import pickle
import subprocess
import types

import pytest

from sgl_amd_mono.common import precompile


def build(key):
    raise AssertionError("compiled in the server's process")


@pytest.fixture
def runs(monkeypatch, tmp_path):
    """The keys of each process started; ``runs.fail`` makes the next ones fail."""
    out = types.SimpleNamespace(keys=[], fail=False)

    def run(cmd, input, check, timeout):
        out.keys.append(pickle.loads(input)[1])
        if out.fail:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setitem(
        precompile.sys.modules, "flydsl", types.SimpleNamespace(__version__="0")
    )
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
