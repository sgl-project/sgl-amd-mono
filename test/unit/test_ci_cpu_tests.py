# SPDX-License-Identifier: Apache-2.0
"""scripts/ci/{cpu_tests,run_model}.py: targeted merge-base re-runs, xdist workers,
and persistent node-local kernel caches."""

import fcntl
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sgl_amd_mono.common.hip_ext import write_cached_text

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import cpu_tests
import report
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


def _make_run(
    tmp_path,
    *,
    model="common",
    checks="unit-tests",
    mode="pr",
    speed="with",
):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    out = tmp_path / "out"
    pr.mkdir(exist_ok=True)
    base.mkdir(exist_ok=True)
    args = SimpleNamespace(
        model=model,
        pr=str(pr),
        base=str(base),
        out=str(out),
        cache=str(tmp_path / "cache"),
        checks=checks,
        mode=mode,
        speed=speed,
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
    tc_1 = {
        "ROCm": "10.0.0",
        "FlyDSL": "0.6.0",
        "triton": "3.9.0",
        "torch": "2.15.0",
        "Python": "3.12.3",
        "AITER": "0.1.30",
    }
    tc_2 = {**tc_1, "FlyDSL": "0.6.1"}
    tc_3 = {**tc_1, "AITER": "0.1.31"}

    with (
        run_model.setup_kernel_cache(tmp_path, img_a, toolchain=tc_1) as a1,
        run_model.setup_kernel_cache(tmp_path, img_a, toolchain=tc_1) as a1_again,
        run_model.setup_kernel_cache(tmp_path, img_a, toolchain=tc_2) as a2,
        run_model.setup_kernel_cache(tmp_path, img_a, toolchain=tc_3) as a3,
        run_model.setup_kernel_cache(tmp_path, img_b, toolchain=tc_1) as b1,
    ):
        assert a1.root == a1_again.root
        assert a1.root != a2.root
        assert a1.root != a3.root
        assert a1.root != b1.root
        assert (a1.root / ".last_used").is_file()
        assert a1.flydsl.is_dir() and a1.triton.is_dir() and a1.mono.is_dir()


def test_setup_kernel_cache_prunes_by_count_and_age_while_protecting_grace(tmp_path):
    now = 1_800_000_000.0
    day = 86400.0
    kernels = tmp_path / "kernels"

    # Grace (<24h) overrides max_image_dirs=2 even at idx >= 2.
    recent_1 = _seed_image_dir(kernels, "recent-0001", now - 1 * 3600)
    recent_2 = _seed_image_dir(kernels, "recent-0002", now - 2 * 3600)
    over_count = _seed_image_dir(kernels, "excess-0003", now - 5 * day)
    orphan_dir = kernels / ".evict-999-stale"
    orphan_dir.mkdir(parents=True)
    (orphan_dir / "junk").write_bytes(b"123")
    orphan_file = kernels / ".evict-999-file"
    orphan_file.write_bytes(b"x")

    with run_model.setup_kernel_cache(
        tmp_path,
        "rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261231",
        max_image_dirs=2,
        max_age_days=14,
        now=now,
    ) as active:
        assert active.root.is_dir()
        assert recent_1.is_dir()
        assert recent_2.is_dir()
        assert not over_count.exists()
        assert not orphan_dir.exists()
        assert not orphan_file.exists()

    # Age (>14d) evicts independently even when idx < max_image_dirs.
    aged_dir = _seed_image_dir(kernels, "aged-0004", now - 20 * day)
    with run_model.setup_kernel_cache(
        tmp_path,
        "rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261231",
        max_image_dirs=10,
        max_age_days=14,
        now=now,
    ):
        assert not aged_dir.exists()


def test_setup_kernel_cache_enforces_size_cap_atomically_and_protects_fresh(tmp_path):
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
            "mono/py/pending.tmp": 50,
        },
    )
    active_key = run_model._kernel_cache_key("rocm/sgl-dev:active")
    active = _seed_image_dir(
        kernels,
        active_key,
        now - 2 * day,
        payloads={"triton/old_k/k.hsaco": 500},
    )
    fresh = active / "triton" / "fresh_k"
    fresh.mkdir(parents=True)
    (fresh / "k.hsaco").write_bytes(b"y" * 500)
    _set_tree_mtime(fresh, now - 60)

    # First pass (max_bytes=1100): drains inactive units first; active's old_k survives.
    with run_model.setup_kernel_cache(
        tmp_path,
        "rocm/sgl-dev:active",
        max_image_dirs=5,
        max_age_days=30,
        max_bytes=1100,
        now=now,
    ):
        assert not (inactive / "flydsl" / "entry_old").exists()
        assert not (inactive / "mono" / "hip" / "ext_a").exists()
        assert not (inactive / "mono" / "py" / "gen_old.py").exists()
        assert (inactive / "flydsl" / "entry_old.lock").is_file()
        assert (inactive / "mono" / "hip" / "ext_a.lock").is_file()
        assert (inactive / "mono" / "py" / "pending.tmp").is_file()
        assert (active / "triton" / "old_k" / "k.hsaco").is_file()
        assert (fresh / "k.hsaco").is_file()

    # Second pass (max_bytes=400): total after evicting old_k is 550 > 400, proving
    # <24h fresh_k survives specifically because of the grace check.
    with run_model.setup_kernel_cache(
        tmp_path,
        "rocm/sgl-dev:active",
        max_image_dirs=5,
        max_age_days=30,
        max_bytes=400,
        now=now,
    ):
        assert not (active / "triton" / "old_k").exists()
        assert (fresh / "k.hsaco").is_file()


def test_setup_kernel_cache_lease_protects_live_job_from_dir_and_size_eviction(
    tmp_path,
):
    now = 1_800_000_000.0
    day = 86400.0

    # Job 1 leases image_a (with >24h-old cached kernels) and stays alive.
    with run_model.setup_kernel_cache(
        tmp_path, "rocm/sgl-dev:image-a", now=now - 20 * day
    ) as lease_a:
        hip_unit = lease_a.mono / "hip" / "ext_live"
        hip_unit.mkdir(parents=True)
        (hip_unit / "ext_live.so").write_bytes(b"a" * 800)
        (hip_unit / "built").write_bytes(b"")
        _set_tree_mtime(hip_unit, now - 5 * day)
        os.utime(lease_a.root / ".last_used", (now - 20 * day, now - 20 * day))

        # Job 2 on image_b must not evict leased image_a (neither dir nor units).
        with run_model.setup_kernel_cache(
            tmp_path,
            "rocm/sgl-dev:image-b",
            max_image_dirs=1,
            max_age_days=14,
            max_bytes=100,
            now=now,
        ):
            assert lease_a.root.is_dir()
            assert (hip_unit / "ext_live.so").is_file()
            assert (hip_unit / "built").is_file()

        # Job 3 on the SAME image_a must also leave its >24h-old units untouched.
        with run_model.setup_kernel_cache(
            tmp_path,
            "rocm/sgl-dev:image-a",
            max_image_dirs=5,
            max_age_days=30,
            max_bytes=100,
            now=now,
        ):
            assert (hip_unit / "ext_live.so").is_file()
            assert (hip_unit / "built").is_file()

    # Once Job 1 releases its lease, image_a becomes eligible for eviction.
    os.utime(lease_a.root / ".last_used", (now - 20 * day, now - 20 * day))
    with run_model.setup_kernel_cache(
        tmp_path,
        "rocm/sgl-dev:image-b",
        max_image_dirs=1,
        max_age_days=14,
        now=now,
    ):
        assert not lease_a.root.exists()


def test_setup_kernel_cache_skips_prune_when_shared_lock_held_and_waits_on_exclusive(
    tmp_path,
):
    now = 1_800_000_000.0
    kernels = tmp_path / "kernels"
    expired = _seed_image_dir(kernels, "expired-0001", now - 30 * 86400)

    # Shared lock on .prune.lock -> skips pruning without blocking.
    with open(kernels / ".prune.lock", "a+") as lock_fd:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_SH)
        with run_model.setup_kernel_cache(
            tmp_path, "rocm/sgl-dev:active", max_age_days=14, now=now
        ) as cache:
            assert cache.flydsl.is_dir()
            assert expired.is_dir()

    # Exclusive lock on .prune.lock held briefly in another thread -> waits cleanly.
    released = threading.Event()
    acquired = threading.Event()

    def hold_exclusive():
        with open(kernels / ".prune.lock", "a+") as fd:
            fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
            acquired.set()
            time.sleep(0.05)
            released.set()

    t = threading.Thread(target=hold_exclusive)
    t.start()
    acquired.wait(timeout=5)
    try:
        with run_model.setup_kernel_cache(
            tmp_path, "rocm/sgl-dev:waited", max_age_days=14, now=now
        ) as cache:
            assert released.is_set()
            assert cache.flydsl.is_dir()
    finally:
        t.join(timeout=5)


def test_evict_entry_skips_in_place_delete_when_replace_fails(tmp_path):
    unit = tmp_path / "ext_a"
    unit.mkdir()
    (unit / "ext_a.so").write_bytes(b"binary")
    (unit / "built").write_bytes(b"")

    with patch.object(os, "replace", side_effect=OSError("EXDEV")):
        assert run_model._evict_entry(unit) is False
    assert (unit / "ext_a.so").is_file()
    assert (unit / "built").is_file()


def test_clean_evict_orphans_does_not_follow_symlinked_ancestors(tmp_path):
    outside = tmp_path / "outside"
    victim = outside / "hip" / ".evict-123-keep"
    victim.mkdir(parents=True)
    (victim / "data").write_bytes(b"important")

    kernels = tmp_path / "kernels"
    img = kernels / "img-0001"
    img.mkdir(parents=True)
    (img / "mono").symlink_to(outside)

    run_model._clean_evict_orphans(kernels)
    assert (victim / "data").is_file()


def test_setup_kernel_cache_survives_prune_oserror(tmp_path):
    logged: list[str] = []
    with (
        patch.object(
            run_model, "_prune_kernel_cache", side_effect=PermissionError("denied")
        ),
        run_model.setup_kernel_cache(
            tmp_path, "rocm/sgl-dev:ok", log=logged.append
        ) as cache,
    ):
        assert cache.flydsl.is_dir()
        assert cache.triton.is_dir()
        assert cache.mono.is_dir()
    assert any("prune skipped" in msg for msg in logged)


def test_write_cached_text_replaces_corrupt_file_and_leaves_no_tmp(tmp_path):
    target = tmp_path / "py" / "gen_abc.py"
    target.parent.mkdir(parents=True)
    for bad in (b"", b"\xff\xfe\x00corrupt"):
        target.write_bytes(bad)
        write_cached_text(target, "VALUE = 1\n")
        assert target.read_text(encoding="utf-8") == "VALUE = 1\n"
        assert [p.name for p in target.parent.iterdir()] == ["gen_abc.py"]


def test_run_install_uses_persistent_mono_cache_while_image_baked_stays_isolated(
    tmp_path,
):
    with patch.dict(os.environ):
        os.environ.pop("SGLANG_AMD_MONO_CACHE_DIR", None)
        run, pr, base = _make_run(tmp_path)
        with run_model.setup_kernel_cache(
            tmp_path / "cache", "rocm/sgl-dev:test"
        ) as cache:
            run.mono_cache_dir = cache.mono
            with patch.object(run, "sh", return_value=0):
                run.install(pr)
                assert os.environ["SGLANG_AMD_MONO_CACHE_DIR"] == str(cache.mono)
                run.install(base)
                assert os.environ["SGLANG_AMD_MONO_CACHE_DIR"] == str(cache.mono)

            baked_src = tmp_path / "baked"
            (baked_src / "sgl_amd_mono").mkdir(parents=True)
            with patch.object(run_model, "IMAGE_BAKED_MONO_SRC", str(baked_src)):
                src, _ = run.image_baked_mono()
            assert src == baked_src
            assert (
                os.environ["SGLANG_AMD_MONO_CACHE_DIR"]
                == "/tmp/sgl-amd-mono-cache-image-baked-mono"
            )


def test_run_wires_persistent_kernel_cache(tmp_path):
    with patch.dict(os.environ):
        os.environ["CI_IMAGE"] = "rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261231"
        for var in (
            "FLYDSL_RUNTIME_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "SGLANG_AMD_MONO_CACHE_DIR",
            "MONO_CI_QUICK_KERNELS",
        ):
            os.environ.pop(var, None)
        run, _, _ = _make_run(tmp_path)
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
        assert os.environ["TRITON_CACHE_DIR"] == str(
            run.mono_cache_dir.parent / "triton"
        )
        # Lease was released in Run.run()'s finally block.
        assert not run_model._is_dir_in_use(run.mono_cache_dir.parent)


def test_run_falls_back_to_tmp_on_kernel_cache_oserror(tmp_path):
    with patch.dict(os.environ):
        for var in (
            "FLYDSL_RUNTIME_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "SGLANG_AMD_MONO_CACHE_DIR",
            "MONO_CI_QUICK_KERNELS",
        ):
            os.environ.pop(var, None)
        run, pr, _ = _make_run(tmp_path)
        with (
            patch.object(run, "trust_checkouts"),
            patch.object(run, "sh", return_value=0),
            patch.object(run_model, "versions", return_value={}),
            patch.object(
                run_model, "setup_kernel_cache", side_effect=PermissionError("ro")
            ),
            patch.object(run, "unit_tests", return_value=("pass", "ok")),
        ):
            run.run()
        assert run.mono_cache_dir is None
        assert "FLYDSL_RUNTIME_CACHE_DIR" not in os.environ
        assert "TRITON_CACHE_DIR" not in os.environ
        with patch.object(run, "sh", return_value=0):
            run.install(pr)
        assert (
            os.environ["SGLANG_AMD_MONO_CACHE_DIR"]
            == f"/tmp/sgl-amd-mono-cache-{pr.name}"
        )


@pytest.mark.parametrize(
    "mode, ci_full, want_fast",
    [
        ("pr", None, "1"),
        ("pr", "", "1"),
        ("pr", "1", None),
        ("nightly", None, None),
        ("weekly", None, None),
    ],
    ids=["pr-unset", "pr-empty", "pr-full", "nightly", "weekly"],
)
def test_run_sets_pr_fast_only_for_non_full_pr_mode(tmp_path, mode, ci_full, want_fast):
    with patch.dict(os.environ):
        os.environ["MONO_CI_PR_FAST"] = "stale"
        if ci_full is None:
            os.environ.pop("CI_FULL", None)
        else:
            os.environ["CI_FULL"] = ci_full
        run, _, _ = _make_run(tmp_path)
        run.args.mode = mode
        seen: dict[str, str | None] = {}

        def record_unit_tests(_why):
            seen["MONO_CI_PR_FAST"] = os.environ.get("MONO_CI_PR_FAST")
            return ("pass", "ok")

        with (
            patch.object(run, "trust_checkouts"),
            patch.object(run, "sh", return_value=0),
            patch.object(run_model, "versions", return_value={}),
            patch.object(run, "unit_tests", record_unit_tests),
        ):
            run.run()
        assert seen["MONO_CI_PR_FAST"] == want_fast


def test_run_speed_later_defers_server_speed_with_exit_75_without_finished(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    out = tmp_path / "out"
    pr.mkdir()
    base.mkdir()
    ran: list[str] = []

    def fake_kernel_tests(self, _why):
        ran.append("kernel-tests")
        return ("pass", "ok")

    def fake_server_speed(self, _why):
        ran.append("server-speed")
        return ("pass", "ok")

    argv = [
        "run_model.py",
        "--model",
        "deepseek_v41",
        "--checks",
        "kernel-tests,server-speed",
        "--mode",
        "pr",
        "--speed",
        "later",
        "--pr",
        str(pr),
        "--base",
        str(base),
        "--out",
        str(out),
        "--cache",
        str(tmp_path / "cache"),
    ]
    with (
        patch.dict(os.environ),
        patch.object(sys, "argv", argv),
        patch.object(run_model.Run, "trust_checkouts"),
        patch.object(run_model.Run, "sh", return_value=0),
        patch.object(run_model, "versions", return_value={"ROCm": "10.0"}),
        patch.object(run_model.Run, "model_ready", return_value=None),
        patch.object(run_model.Run, "kernel_tests", fake_kernel_tests),
        patch.object(run_model.Run, "server_speed", fake_server_speed),
        pytest.raises(SystemExit) as exc,
    ):
        run_model.main()
    assert exc.value.code == run_model.SPEED_LATER
    assert ran == ["kernel-tests"]
    saved = json.loads((out / "result.json").read_text())
    assert saved["checks"]["kernel-tests"]["state"] == "pass"
    assert saved["checks"]["server-speed"]["state"] == run_model.NOT_RUN
    # Leaving "finished" unset ensures report.py flags a Stage-2 pre-start crash.
    assert "finished" not in saved


def test_run_speed_later_error_skips_stage2_and_stamps_finished(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    out = tmp_path / "out"
    pr.mkdir()
    base.mkdir()

    def crash_after_defer(self):
        self.speed_later = True
        raise RuntimeError("boom after defer")

    argv = [
        "run_model.py",
        "--model",
        "deepseek_v41",
        "--checks",
        "server-speed",
        "--mode",
        "pr",
        "--speed",
        "later",
        "--pr",
        str(pr),
        "--base",
        str(base),
        "--out",
        str(out),
        "--cache",
        str(tmp_path / "cache"),
    ]
    with (
        patch.dict(os.environ),
        patch.object(sys, "argv", argv),
        patch.object(run_model.Run, "run", crash_after_defer),
    ):
        run_model.main()  # exits 0 instead of SPEED_LATER
    saved = json.loads((out / "result.json").read_text())
    assert "RuntimeError: boom after defer" in saved["error"]
    assert "finished" in saved


@pytest.mark.parametrize(
    "model, checks, mode, kernel_state, why, expect_ran, expect_later, expect_speed_state",
    [
        (
            "deepseek_v41",
            "kernel-tests",
            "pr",
            "pass",
            None,
            ["kernel-tests"],
            False,
            None,
        ),
        (
            "deepseek_v41",
            "kernel-tests,server-speed",
            "pr",
            "fail",
            None,
            ["kernel-tests"],
            False,
            run_model.NOT_RUN,
        ),
        (
            "deepseek_v41",
            "kernel-tests,server-speed",
            "nightly",
            "fail",
            None,
            ["kernel-tests"],
            True,
            run_model.NOT_RUN,
        ),
        (
            "deepseek_v41",
            "server-speed",
            "pr",
            "pass",
            "checkpoint missing",
            ["server-speed"],
            False,
            "warn",
        ),
        (
            "muse_spark",
            "server-speed",
            "pr",
            "pass",
            None,
            ["server-speed"],
            False,
            "warn",
        ),
    ],
    ids=[
        "no-speed-check",
        "pr-prior-fail",
        "nightly-prior-fail",
        "model-unready",
        "no-concurrency",
    ],
)
def test_run_speed_later_edge_cases(
    tmp_path,
    model,
    checks,
    mode,
    kernel_state,
    why,
    expect_ran,
    expect_later,
    expect_speed_state,
):
    with patch.dict(os.environ):
        run, _, _ = _make_run(
            tmp_path, model=model, checks=checks, mode=mode, speed="later"
        )
        ran: list[str] = []

        def fake_kernel(_why):
            ran.append("kernel-tests")
            return (kernel_state, "detail")

        def fake_speed(_why):
            ran.append("server-speed")
            return ("warn", "skipped inline")

        with (
            patch.object(run, "trust_checkouts"),
            patch.object(run, "sh", return_value=0),
            patch.object(run_model, "versions", return_value={}),
            patch.object(run, "model_ready", return_value=why),
            patch.object(run, "kernel_tests", fake_kernel),
            patch.object(run, "server_speed", fake_speed),
        ):
            run.run()
        assert ran == expect_ran
        assert run.speed_later is expect_later
        if expect_speed_state is not None:
            assert run.result["checks"]["server-speed"]["state"] == expect_speed_state


def test_run_speed_only_main_preserves_stage1_provenance_and_stamps_finished(tmp_path):
    pr = tmp_path / "pr"
    base = tmp_path / "base"
    out = tmp_path / "out"
    pr.mkdir()
    base.mkdir()
    out.mkdir()
    stage1 = {
        "model": "deepseek_v41",
        "mode": "nightly",
        "checks": {
            "kernel-tests": {"state": "fail", "detail": "boom", "seconds": 42},
            "server-speed": {"state": run_model.NOT_RUN, "detail": "deferred"},
        },
        "name": "DeepSeek-V4.1",
        "image": "rocm/sgl-dev:test",
        "node": "crsuse2-m2m-v3-123",
        "versions": {"ROCm": "10.0-stage1"},
        "pr_sha": "aaa",
        "base_sha": "bbb",
        "tests": {"kernel-tests": {"passed": 9, "failed": 1}},
        "kernel_speed": {},
        "perf": {},
        "accuracy": {},
        "routing": {},
    }
    (out / "result.json").write_text(json.dumps(stage1))

    ran: list[str] = []

    def fail_if_called(self, _why):
        raise AssertionError("Stage-1 check must not re-run under --speed only")

    def fake_speed(self, _why):
        ran.append("server-speed")
        self.result["perf"]["pr"] = {"1": {"tok_s": 100.0}}
        return ("pass", "+2%")

    argv = [
        "run_model.py",
        "--model",
        "deepseek_v41",
        "--checks",
        "kernel-tests,server-speed",
        "--mode",
        "nightly",
        "--speed",
        "only",
        "--pr",
        str(pr),
        "--base",
        str(base),
        "--out",
        str(out),
        "--cache",
        str(tmp_path / "cache"),
    ]
    with (
        patch.dict(os.environ),
        patch.object(sys, "argv", argv),
        patch.object(run_model.Run, "trust_checkouts"),
        patch.object(run_model.Run, "sh", return_value=0),
        patch.object(run_model, "versions", return_value={"ROCm": "10.0-stage2"}),
        patch.object(run_model.Run, "model_ready", return_value=None),
        patch.object(run_model.Run, "kernel_tests", fail_if_called),
        patch.object(run_model.Run, "server_speed", fake_speed),
    ):
        run_model.main()

    saved = json.loads((out / "result.json").read_text())
    assert ran == ["server-speed"]
    assert saved["checks"]["kernel-tests"] == stage1["checks"]["kernel-tests"]
    assert saved["checks"]["server-speed"]["state"] == "pass"
    assert saved["tests"] == stage1["tests"]
    assert saved["perf"]["pr"] == {"1": {"tok_s": 100.0}}
    assert saved["node"] == "crsuse2-m2m-v3-123"
    assert saved["speed_node"] == os.uname().nodename
    assert saved["versions"] == {"ROCm": "10.0-stage1"}
    assert saved["speed_versions"] == {"ROCm": "10.0-stage2"}
    assert "finished" in saved

    # report.job_section displays both nodes when Stage 2 ran on a different host.
    saved["speed_node"] = "crsuse2-m2m-v3-060"
    section = report.job_section("deepseek_v41", saved)
    assert "node v3-123 (speed v3-060)" in section
