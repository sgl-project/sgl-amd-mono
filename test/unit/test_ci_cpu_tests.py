# SPDX-License-Identifier: Apache-2.0
"""scripts/ci/{cpu_tests,run_model}.py: targeted merge-base re-runs and xdist workers."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import cpu_tests
import run_model


def _touch(root: Path, *rels: str) -> None:
    for rel in rels:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# test\n")


def test_base_targets_maps_functions_classes_and_collection_errors(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    _touch(
        pr,
        "test/unit/test_a.py",
        "test/unit/test_b.py",
        "test/unit/test_c.py",
        "test/unit/test_new.py",
    )
    _touch(base, "test/unit/test_a.py", "test/unit/test_b.py", "test/unit/test_c.py")

    targets = run_model.base_targets_for(
        pr,
        base,
        [
            "test.unit.test_a::test_fn[x]",
            "test.unit.test_b.TestSuite::test_method",
            "test/unit/test_c.py",
            "test.unit.test_new::test_added",
        ],
    )
    assert targets == [
        "test/unit/test_a.py",
        "test/unit/test_b.py",
        "test/unit/test_c.py",
    ]


def test_base_targets_empty_when_only_new_files_fail(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    _touch(pr, "test/unit/test_brand_new.py")
    base.mkdir()

    assert (
        run_model.base_targets_for(pr, base, ["test.unit.test_brand_new::test_one"])
        == []
    )


def test_base_targets_falls_back_to_full_suite_for_unmappable_id(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    _touch(pr, "test/unit/test_a.py")
    _touch(base, "test/unit/test_a.py")

    assert run_model.base_targets_for(
        pr, base, ["test.unit.test_a::test_ok", "unknown.plugin::error"]
    ) == ["test/unit"]


def test_main_skips_base_when_only_gpu_failures(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    out = tmp_path / "out"
    pr.mkdir()
    base.mkdir()

    calls = []

    def fake_run(src, xml, targets=None):
        calls.append((src, targets))
        return {
            "rc": 1,
            "passed": 100,
            "failed": 1,
            "skipped": 0,
            "failed_msgs": {"test.unit.test_gpu::test_x": "No module named 'aiter'"},
            "gpu_only": {"test.unit.test_gpu::test_x"},
        }

    argv = ["cpu_tests.py", "--pr", str(pr), "--base", str(base), "--out", str(out)]
    with patch.object(sys, "argv", argv), patch.object(cpu_tests, "run_unit", fake_run):
        assert cpu_tests.main() == 0
    assert calls == [(pr, None)]


def test_main_reruns_only_failing_files_on_base(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    out = tmp_path / "out"
    _touch(pr, "test/unit/test_known.py", "test/unit/test_new.py")
    _touch(base, "test/unit/test_known.py")

    calls = []

    def fake_run(src, xml, targets=None):
        calls.append((src, targets))
        if src == pr:
            return {
                "rc": 1,
                "passed": 100,
                "failed": 2,
                "skipped": 0,
                "failed_msgs": {
                    "test.unit.test_known::test_old": "AssertionError: boom",
                    "test.unit.test_new::test_added": "AssertionError: new",
                },
                "gpu_only": set(),
            }
        return {
            "rc": 1,
            "passed": 10,
            "failed": 1,
            "skipped": 0,
            "failed_msgs": {
                "test.unit.test_known::test_old": "AssertionError: boom",
            },
            "gpu_only": set(),
        }

    argv = ["cpu_tests.py", "--pr", str(pr), "--base", str(base), "--out", str(out)]
    with patch.object(sys, "argv", argv), patch.object(cpu_tests, "run_unit", fake_run):
        assert cpu_tests.main() == 1
    assert calls == [(pr, None), (base, ["test/unit/test_known.py"])]


def test_main_passes_when_targeted_base_matches_all_failures(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    out = tmp_path / "out"
    _touch(pr, "test/unit/test_known.py")
    _touch(base, "test/unit/test_known.py")

    calls = []

    def fake_run(src, xml, targets=None):
        calls.append((src, targets))
        return {
            "rc": 1,
            "passed": 50,
            "failed": 1,
            "skipped": 0,
            "failed_msgs": {"test.unit.test_known::test_old": "AssertionError: boom"},
            "gpu_only": set(),
        }

    argv = ["cpu_tests.py", "--pr", str(pr), "--base", str(base), "--out", str(out)]
    with patch.object(sys, "argv", argv), patch.object(cpu_tests, "run_unit", fake_run):
        assert cpu_tests.main() == 0
    assert calls == [(pr, None), (base, ["test/unit/test_known.py"])]


def test_main_skips_base_when_pr_aborted(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    out = tmp_path / "out"
    pr.mkdir()
    base.mkdir()

    calls = []

    def fake_run(src, xml, targets=None):
        calls.append((src, targets))
        return {
            "rc": 3,
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "failed_msgs": {},
            "gpu_only": set(),
        }

    argv = ["cpu_tests.py", "--pr", str(pr), "--base", str(base), "--out", str(out)]
    with patch.object(sys, "argv", argv), patch.object(cpu_tests, "run_unit", fake_run):
        assert cpu_tests.main() == 1
    assert calls == [(pr, None)]


def _make_run(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    out = tmp_path / "out"
    pr.mkdir(exist_ok=True)
    base.mkdir(exist_ok=True)
    args = SimpleNamespace(
        model="common",
        pr=str(pr),
        base=str(base),
        out=str(out),
        cache=str(tmp_path / "cache"),
        checks="unit-tests",
        mode="pr",
    )
    return run_model.Run(args), pr, base


def test_run_model_unit_tests_skips_base_when_pr_passes(tmp_path):
    run, pr, _ = _make_run(tmp_path)
    installed, pytest_calls = [], []

    def fake_install(src):
        installed.append(str(src))

    def fake_pytest(name, files, timeout, src=None, workers="", **_):
        pytest_calls.append((name, files, src, workers))
        run.result["tests"][name] = {
            "passed": 100,
            "failed": 0,
            "skipped": 0,
            "rc": 0,
            "ran": ["test.unit.test_a::test_ok"],
            "passed_ids": ["test.unit.test_a::test_ok"],
            "failed_ids": [],
            "failed_msgs": {},
        }

    with (
        patch.object(run, "install", fake_install),
        patch.object(run, "pytest", fake_pytest),
        patch.object(run, "_unit_workers", return_value=8),
    ):
        state, _ = run.unit_tests(None)
    assert state == "pass"
    assert installed == [str(pr)]
    assert pytest_calls == [("unit-tests", ["test/unit"], None, 8)]


def test_run_model_unit_tests_reruns_only_failing_files_on_base(tmp_path):
    run, pr, base = _make_run(tmp_path)
    _touch(pr, "test/unit/test_known.py", "test/unit/test_new.py")
    _touch(base, "test/unit/test_known.py")
    installed, pytest_calls = [], []

    def fake_install(src):
        installed.append(str(src))

    def fake_pytest(name, files, timeout, src=None, workers=0, **_):
        pytest_calls.append((name, files, src, workers))
        if name == "unit-tests":
            run.result["tests"][name] = {
                "passed": 98,
                "failed": 2,
                "skipped": 0,
                "rc": 1,
                "ran": [
                    "test.unit.test_known::test_old",
                    "test.unit.test_new::test_added",
                ],
                "passed_ids": [],
                "failed_ids": [
                    "test.unit.test_known::test_old",
                    "test.unit.test_new::test_added",
                ],
                "failed_msgs": {
                    "test.unit.test_known::test_old": "AssertionError: boom",
                    "test.unit.test_new::test_added": "AssertionError: new",
                },
            }
        else:
            run.result["tests"][name] = {
                "passed": 5,
                "failed": 1,
                "skipped": 0,
                "rc": 1,
                "ran": ["test.unit.test_known::test_old"],
                "passed_ids": [],
                "failed_ids": ["test.unit.test_known::test_old"],
                "failed_msgs": {
                    "test.unit.test_known::test_old": "AssertionError: boom",
                },
            }

    with (
        patch.object(run, "install", fake_install),
        patch.object(run, "pytest", fake_pytest),
        patch.object(run, "_unit_workers", return_value=8),
    ):
        state, _ = run.unit_tests(None)
    assert state == "fail"
    assert installed == [str(pr), str(base)]
    assert pytest_calls == [
        ("unit-tests", ["test/unit"], None, 8),
        ("unit-tests-base", ["test/unit/test_known.py"], str(base), 0),
    ]
    assert run.result["tests"]["unit-tests"]["known_on_base"] == [
        "test.unit.test_known::test_old"
    ]


def test_run_model_unit_tests_skips_base_when_only_new_file_fails(tmp_path):
    run, pr, _ = _make_run(tmp_path)
    _touch(pr, "test/unit/test_new_only.py")
    installed = []

    def fake_install(src):
        installed.append(str(src))

    def fake_pytest(name, files, timeout, src=None, workers=0, **_):
        run.result["tests"][name] = {
            "passed": 10,
            "failed": 1,
            "skipped": 0,
            "rc": 1,
            "ran": ["test.unit.test_new_only::test_boom"],
            "passed_ids": [],
            "failed_ids": ["test.unit.test_new_only::test_boom"],
            "failed_msgs": {"test.unit.test_new_only::test_boom": "AssertionError: x"},
        }

    with (
        patch.object(run, "install", fake_install),
        patch.object(run, "pytest", fake_pytest),
        patch.object(run, "_unit_workers", return_value=0),
    ):
        state, _ = run.unit_tests(None)
    assert state == "fail"
    # Failing file does not exist on base -> no base install or rerun.
    assert installed == [str(pr)]


def test_run_model_unit_tests_warns_when_all_failures_known_on_base(tmp_path):
    run, pr, base = _make_run(tmp_path)
    _touch(pr, "test/unit/test_known.py")
    _touch(base, "test/unit/test_known.py")
    installed = []

    def fake_install(src):
        installed.append(str(src))

    def fake_pytest(name, files, timeout, src=None, workers=0, **_):
        run.result["tests"][name] = {
            "passed": 10,
            "failed": 1,
            "skipped": 0,
            "rc": 1,
            "ran": ["test.unit.test_known::test_old"],
            "passed_ids": [],
            "failed_ids": ["test.unit.test_known::test_old"],
            "failed_msgs": {"test.unit.test_known::test_old": "AssertionError: boom"},
        }

    with (
        patch.object(run, "install", fake_install),
        patch.object(run, "pytest", fake_pytest),
        patch.object(run, "_unit_workers", return_value=8),
    ):
        state, _ = run.unit_tests(None)
    assert state == "warn"
    assert installed == [str(pr), str(base)]


def test_run_model_unit_workers_memoizes_offline_fallback_and_pytest_cli(tmp_path):
    run, pr, _ = _make_run(tmp_path)
    _touch(pr, "test/unit/test_a.py")
    cmds = []

    def fake_sh(cmd, name, cwd=None, timeout=None, **_):
        cmds.append((cmd, name, timeout))
        return 1

    with (
        patch.object(importlib.util, "find_spec", return_value=None),
        patch.object(run, "sh", fake_sh),
    ):
        assert run._unit_workers() == 0
        assert run._unit_workers() == 0
    # Failed install attempted only once with bounded timeout.
    assert len(cmds) == 1
    assert cmds[0][2] == 120

    cmds.clear()
    with patch.object(run, "sh", fake_sh):
        run.pytest("unit-tests", ["test/unit/test_a.py"], 600, workers=4)
    assert "-n 4 --dist worksteal " in cmds[0][0]
