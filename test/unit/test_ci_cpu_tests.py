# SPDX-License-Identifier: Apache-2.0
"""scripts/ci/{cpu_tests,run_model}.py: targeted merge-base re-runs and xdist workers."""

import fcntl
import importlib.util
import os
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


def _set_tree_mtime(path: Path, mtime: float) -> None:
    for root, dirs, files in os.walk(path, topdown=False, followlinks=False):
        for name in (*files, *dirs):
            os.utime(Path(root) / name, (mtime, mtime), follow_symlinks=False)
    os.utime(path, (mtime, mtime), follow_symlinks=False)


def _seed_image_dir(
    kernels_root: Path, name: str, mtime: float, payloads: dict[str, int] | None = None
) -> Path:
    d = kernels_root / name
    for sub in ("flydsl", "triton", "mono"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    for rel, nbytes in (payloads or {}).items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * nbytes)
    (d / ".last_used").touch()
    _set_tree_mtime(d, mtime)
    return d


def test_setup_kernel_cache_isolates_by_image_and_toolchain(tmp_path):
    img_a = "rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261230"
    img_b = "rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261231"
    tc_1 = {"ROCm": "10.0.0", "FlyDSL": "0.6.0", "triton": "3.9.0", "torch": "2.15.0"}
    tc_2 = {**tc_1, "FlyDSL": "0.6.1"}

    a1 = run_model.setup_kernel_cache(tmp_path, img_a, toolchain=tc_1)
    a1_again = run_model.setup_kernel_cache(tmp_path, img_a, toolchain=tc_1)
    a2 = run_model.setup_kernel_cache(tmp_path, img_a, toolchain=tc_2)
    b1 = run_model.setup_kernel_cache(tmp_path, img_b, toolchain=tc_1)

    assert a1 == a1_again
    assert a1["flydsl"].parent != a2["flydsl"].parent
    assert a1["flydsl"].parent != b1["flydsl"].parent
    assert (a1["flydsl"].parent / ".last_used").is_file()
    for sub in ("flydsl", "triton", "mono"):
        assert a1[sub].is_dir()


def test_setup_kernel_cache_prunes_excess_and_aged_dirs_while_protecting_recent(
    tmp_path,
):
    now = 1_800_000_000.0
    day = 86400.0
    kernels = tmp_path / "kernels"

    recent_inactive = _seed_image_dir(kernels, "recent-0001", now - 2 * 3600)
    kept_old = _seed_image_dir(kernels, "kept-0002", now - 3 * day)
    over_count = _seed_image_dir(kernels, "excess-0003", now - 5 * day)
    over_age = _seed_image_dir(kernels, "expired-0004", now - 20 * day)
    orphan = kernels / ".evict-999-stale"
    orphan.mkdir(parents=True)
    (orphan / "junk").write_bytes(b"123")

    caches = run_model.setup_kernel_cache(
        tmp_path,
        "rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261231",
        max_image_dirs=3,
        max_age_days=14,
        now=now,
    )
    active = caches["flydsl"].parent
    assert active.is_dir()
    assert recent_inactive.is_dir()
    assert kept_old.is_dir()
    assert not over_count.exists()
    assert not over_age.exists()
    assert not orphan.exists()


def test_setup_kernel_cache_enforces_size_cap_atomically_and_skips_locks(tmp_path):
    now = 1_800_000_000.0
    day = 86400.0
    kernels = tmp_path / "kernels"

    inactive = _seed_image_dir(
        kernels,
        "older-0001",
        now - 4 * day,
        payloads={
            "flydsl/entry_old/kernel.hsaco": 600,
            "flydsl/entry_old/meta.json": 100,
            "flydsl/entry_old.lock": 0,
            "mono/hip/ext_a/ext_a.so": 600,
            "mono/hip/ext_a/built": 1,
            "mono/hip/ext_a.lock": 0,
            "mono/py/gen_old.py": 400,
        },
    )
    # Seed the active image with an older entry and a fresh (<24h) entry.
    active_key = run_model._kernel_cache_key("rocm/sgl-dev:active")
    active = _seed_image_dir(
        kernels,
        active_key,
        now - 2 * day,
        payloads={
            "triton/old_k/k.hsaco": 500,
        },
    )
    fresh = active / "triton" / "fresh_k"
    fresh.mkdir(parents=True)
    (fresh / "k.hsaco").write_bytes(b"y" * 500)
    _set_tree_mtime(fresh, now - 60)

    # Cap at 1100 bytes: inactive units drain first, active's old unit stays or drains
    # only as needed, fresh (<24h) unit and *.lock files are never deleted.
    run_model.setup_kernel_cache(
        tmp_path,
        "rocm/sgl-dev:active",
        max_image_dirs=5,
        max_age_days=30,
        max_bytes=1100,
        now=now,
    )
    assert not (inactive / "flydsl" / "entry_old").exists()
    assert not (inactive / "mono" / "hip" / "ext_a").exists()
    assert (inactive / "flydsl" / "entry_old.lock").is_file()
    assert (inactive / "mono" / "hip" / "ext_a.lock").is_file()
    assert (active / "triton" / "old_k" / "k.hsaco").is_file()
    assert (fresh / "k.hsaco").is_file()


def test_setup_kernel_cache_skips_prune_when_lock_is_held(tmp_path):
    now = 1_800_000_000.0
    kernels = tmp_path / "kernels"
    expired = _seed_image_dir(kernels, "expired-0001", now - 30 * 86400)

    with open(kernels / ".prune.lock", "a+") as lock_fd:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            caches = run_model.setup_kernel_cache(
                tmp_path, "rocm/sgl-dev:active", max_age_days=14, now=now
            )
        finally:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)

    assert caches["flydsl"].is_dir()
    assert expired.is_dir()


def test_run_install_uses_persistent_mono_cache_while_image_baked_stays_isolated(
    tmp_path, monkeypatch
):
    run, pr, base = _make_run(tmp_path)
    caches = run_model.setup_kernel_cache(tmp_path / "cache", "rocm/sgl-dev:test")
    run.mono_cache_dir = caches["mono"]
    monkeypatch.delenv("SGLANG_AMD_MONO_CACHE_DIR", raising=False)

    with patch.object(run, "sh", return_value=0):
        run.install(pr)
        assert os.environ["SGLANG_AMD_MONO_CACHE_DIR"] == str(caches["mono"])
        run.install(base)
        assert os.environ["SGLANG_AMD_MONO_CACHE_DIR"] == str(caches["mono"])

    baked_src = tmp_path / "baked"
    (baked_src / "sgl_amd_mono").mkdir(parents=True)
    with patch.object(run_model, "IMAGE_BAKED_MONO_SRC", str(baked_src)):
        src, _ = run.image_baked_mono()
    assert src == baked_src
    assert (
        os.environ["SGLANG_AMD_MONO_CACHE_DIR"]
        == "/tmp/sgl-amd-mono-cache-image-baked-mono"
    )


def test_run_wires_persistent_kernel_cache_and_falls_back_on_oserror(
    tmp_path, monkeypatch
):
    run, pr, _ = _make_run(tmp_path)
    monkeypatch.setenv("CI_IMAGE", "rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261231")
    monkeypatch.delenv("FLYDSL_RUNTIME_CACHE_DIR", raising=False)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.delenv("SGLANG_AMD_MONO_CACHE_DIR", raising=False)
    monkeypatch.delenv("MONO_CI_QUICK_KERNELS", raising=False)

    with (
        patch.object(run, "trust_checkouts"),
        patch.object(run, "sh", return_value=0),
        patch.object(run_model, "versions", return_value={"ROCm": "10.0.0"}),
        patch.object(run, "unit_tests", return_value=("pass", "ok")),
    ):
        run.run()
    assert run.mono_cache_dir is not None
    assert os.environ["FLYDSL_RUNTIME_CACHE_DIR"] == str(
        run.mono_cache_dir.parent / "flydsl"
    )
    assert os.environ["TRITON_CACHE_DIR"] == str(run.mono_cache_dir.parent / "triton")

    # OSError during cache setup degrades cleanly to /tmp fallback without failing run().
    ro_dir = tmp_path / "ro"
    ro_dir.mkdir()
    run2, pr2, _ = _make_run(ro_dir)
    with (
        patch.object(run2, "trust_checkouts"),
        patch.object(run2, "sh", return_value=0),
        patch.object(run_model, "versions", return_value={}),
        patch.object(
            run_model, "setup_kernel_cache", side_effect=PermissionError("read-only")
        ),
        patch.object(run2, "unit_tests", return_value=("pass", "ok")),
    ):
        run2.run()
    assert run2.mono_cache_dir is None
    with patch.object(run2, "sh", return_value=0):
        run2.install(pr2)
    assert (
        os.environ["SGLANG_AMD_MONO_CACHE_DIR"] == f"/tmp/sgl-amd-mono-cache-{pr2.name}"
    )
