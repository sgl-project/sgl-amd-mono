# SPDX-License-Identifier: Apache-2.0
"""scripts/ci/run_model.py: a model whose checkpoint the job could not download."""

import json
import os
import re
import sys
from argparse import Namespace
from pathlib import Path

import pytest

pytest.importorskip("requests")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ci"))
import run_model  # noqa: E402
from models import MODELS  # noqa: E402

CHECKS = "server-startup,server-tests,kernel-tests,kernel-speed"


def run(tmp_path, monkeypatch, model, mode, downloaded):
    """{check: its state} of a job whose node holds the repos ``downloaded``."""
    monkeypatch.setattr(run_model, "MODELS_READY", str(tmp_path / "ready"))
    monkeypatch.setattr(run_model, "versions", lambda *a: {})
    monkeypatch.setattr(run_model.Run, "sh", lambda *a, **k: 0)
    for check in ("server_startup", "server_tests", "kernel_tests", "kernel_speed"):
        state = lambda self, why: ("warn" if why else "pass", why or "")  # noqa: E731
        monkeypatch.setattr(run_model.Run, check, state)
    for name in MODELS[model]["paths"]:
        monkeypatch.setenv(name, "")
    for repo in downloaded:
        (tmp_path / "ready" / repo).mkdir(parents=True)
    out = tmp_path / "out"
    run_model.Run(
        Namespace(out=out, model=model, checks=CHECKS, mode=mode, pr="pr", base="base")
    ).run()
    checks = json.loads((out / "result.json").read_text())["checks"]
    return {name: c["state"] for name, c in checks.items()}


@pytest.mark.parametrize("mode", ["pr", "nightly"])
def test_a_missing_checkpoint_fails_the_server_checks(tmp_path, monkeypatch, mode):
    got = run(tmp_path, monkeypatch, "ergo", mode, ["Amazon-FMR/Ergo"])
    assert got["server-startup"] == "fail"
    if mode == "nightly":
        assert got["server-tests"] == "fail"
        assert "fail" not in (got["kernel-tests"], got["kernel-speed"])


def test_a_downloaded_checkpoint_is_served(tmp_path, monkeypatch):
    repos = MODELS["ergo"]["paths"]
    got = run(tmp_path, monkeypatch, "ergo", "pr", repos.values())
    assert set(got.values()) == {"pass"}
    for name, repo in repos.items():
        assert os.environ[name] == f"{tmp_path}/ready/{repo}"


def test_a_new_revision_has_no_monokernel_off_reference(tmp_path, monkeypatch):
    link = tmp_path / "ready"
    monkeypatch.setenv("QWEN35_FP8_MODEL_PATH", str(link))
    root = Path(__file__).resolve().parents[2]
    args = Namespace(out=tmp_path, model="qwen35_a17b_fp8", checks="", mode="pr")
    job = run_model.Run(Namespace(**vars(args), pr=root, cache=tmp_path))
    monkeypatch.setenv("QWEN35_FP8_MODEL_PATH", str(link))
    paths = []
    for revision in "abb":
        link.unlink(missing_ok=True)
        link.symlink_to(tmp_path / revision)
        paths.append(job.monokernel_off_ref_path("gsm8k"))
    assert paths[0] != paths[1] == paths[2]


def test_a_blocked_model_only_warns(tmp_path, monkeypatch):
    got = run(tmp_path, monkeypatch, "kimi_k3_quark", "nightly", [])
    assert got["server-startup"] == got["server-tests"] == "warn"


def test_paths_are_repo_ids():
    for key, m in MODELS.items():
        for repo in m.get("paths", {}).values():
            assert re.fullmatch(r"[\w.-]+/[\w.-]+", repo), (key, repo)
