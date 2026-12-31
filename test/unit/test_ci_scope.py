# SPDX-License-Identifier: Apache-2.0
"""scripts/ci/scope.py: the models a PR that changes the spec registry runs."""

import ast
import difflib
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest
import yaml

import sgl_amd_mono

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import models  # noqa: E402
import scope  # noqa: E402

BEFORE = '''"""Specs — by architecture."""
SPECS = {
    ("ErgoForCausalLM", None): "sgl_amd_mono.ergo.spec:SPEC",
    # one entry over two lines
    (
        "Qwen3_5MoeForCausalLM",
        None,
    ): "sgl_amd_mono.qwen38_a95b_mxfp4.spec:SPEC",
}
IMPLEMENTATIONS: dict = {
    "tlx": {("ErgoForCausalLM", None): "sgl_amd_mono.ergo.tlx:SPEC"},
}
'''


def scope_of(tmp_path, after, *, run_speed=False, run_all=False, **change):
    """The scope of a PR whose only change turns the registry into ``after``."""
    diff = difflib.unified_diff(BEFORE.split("\n"), after.split("\n"), lineterm="")
    patch, data = list(diff)[2:], after.encode()
    file = {
        "filename": scope.REGISTRY,
        "sha": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(),
        "changes": sum(line[0] in "+-" for line in patch),
        "patch": "\n".join(patch),
    }
    (tmp_path / scope.REGISTRY).parent.mkdir(exist_ok=True)
    (tmp_path / scope.REGISTRY).write_bytes(data)
    return scope.models_for(
        [{**file, **change}], tmp_path, run_speed=run_speed, run_all=run_all
    )


def with_entry(arch, path="sgl_amd_mono.new.spec:SPEC"):
    return BEFORE.replace(
        "SPECS = {\n", f'SPECS = {{\n    ("{arch}", "x"): "{path}",\n'
    )


@pytest.mark.parametrize(
    "after, expected",
    [
        (with_entry("NewForCausalLM"), set()),
        (with_entry("DeepseekV4ForCausalLMDSpark"), {"deepseek_v41"}),
        # Kimi-K3.1's draft is one Muse-Spark registers
        (with_entry("DFlash2DraftModel"), {"kimi_k31", "muse_spark"}),
        (with_entry("NewForCausalLM", "sgl_amd_mono.ergo.new:SPEC"), {"ergo"}),
        (BEFORE.replace("ergo.spec", "ergo.new"), {"ergo"}),
        (BEFORE.replace("ergo.tlx", "ergo.new"), {"ergo"}),
    ],
)
def test_an_entry_runs_the_models_that_use_it(tmp_path, after, expected):
    assert set(scope_of(tmp_path, after)) == (expected or {"common"})


@pytest.mark.parametrize(
    "extra, change",
    [
        ("X = 1\n", {}),  # more than an entry
        ("", {"patch": None}),  # a large diff
        ("", {"changes": 99}),
        ("", {"sha": "0" * 40}),  # the PR's next push
    ],
)
def test_anything_else_runs_canaries_by_default_and_all_with_flag(
    tmp_path, extra, change
):
    models = scope_of(tmp_path, with_entry("NewForCausalLM") + extra, **change)
    assert set(models) == {*scope.CANARY_MODELS, "common"}
    all_models = scope_of(
        tmp_path, with_entry("NewForCausalLM") + extra, run_all=True, **change
    )
    assert set(all_models) == {*scope.PR_MODELS, "common"}


def test_a_model_left_out_of_the_pr_test_is_named(tmp_path):
    models = scope_of(tmp_path, BEFORE.replace("qwen38_a95b_mxfp4", "new"))
    assert models["common"][0].startswith("qwen38_a95b_mxfp4 not in the PR test")


def test_the_registry_reads_as_its_two_tables():
    specs, _ = scope.registry_entries((ROOT / scope.REGISTRY).read_text())
    tables = {"": sgl_amd_mono.SPECS, **sgl_amd_mono.IMPLEMENTATIONS}
    assert specs == {
        (n, *key): path for n, t in tables.items() for key, path in t.items()
    }
    for key, m in scope.MODELS.items():
        assert m["archs"][0] in {arch for _, arch, _ in specs}, key


@pytest.mark.parametrize(
    "path, expected",
    [
        ("test/unit/test_ergo_forward_drift.py", None),
        ("test/unit/test_kimi_k31_spec.py", None),
        ("test/kernels/test_ergo_kernels.py", "ergo"),
        ("test/kernels/glm53/time_layers.py", "glm53"),
        ("test/e2e/test_ergo_server.py", "ergo"),
        ("sgl_amd_mono/ergo/spec.py", "ergo"),
    ],
)
def test_package_of_excludes_unit_tests(path, expected):
    assert scope.package_of(path) == expected


def test_unit_test_only_pr_runs_common_only(tmp_path):
    files = [
        {"filename": "test/unit/test_ergo_forward_drift.py"},
        {"filename": "test/unit/test_kimi_k31_forward_drift.py"},
    ]
    models = scope.models_for(files, tmp_path)
    assert set(models) == {"common"}
    assert models["common"] == ("only unit tests changed", False, False)


def test_gpu_test_only_pr_still_runs_its_model(tmp_path):
    files = [{"filename": "test/kernels/test_ergo_kernels.py"}]
    models_out = scope.models_for(files, tmp_path)
    assert set(models_out) == {"ergo"}
    assert models_out["ergo"][1:] == (False, False)


def test_shared_e2e_helper_runs_consuming_suites(tmp_path):
    files = [{"filename": "test/e2e/e2e_utils.py"}]
    default_out = scope.models_for(files, ROOT)
    assert set(default_out) == {"deepseek_v41", "glm53"}
    for why, speed, acc in default_out.values():
        assert (speed, acc) == (False, False)
        assert "e2e_utils.py" in why

    all_out = scope.models_for(files, ROOT, run_all=True)
    assert set(all_out) == {
        "deepseek_v41",
        "glm53",
        "glm53_flash",
        "kimi_k31",
        "qwen38_flash_next",
    }

    prefill_out = scope.models_for([{"filename": "test/e2e/prefill_match.py"}], ROOT)
    assert set(prefill_out) == {"glm53", "glm53_flash"}

    # A retired model's own e2e test must not be misclassified as a shared helper.
    retired_out = scope.models_for(
        [{"filename": "test/e2e/test_qwen35_a17b_fp8_server.py"}], ROOT
    )
    assert set(retired_out) == {"common"}

    # An unimported test/e2e file (e.g. a brand-new model not yet in base MODELS)
    # must not trigger unrelated canary models once existing suites were inspected.
    new_model_out = scope.models_for(
        [
            {"filename": "test/e2e/new_model_server.py"},
            {"filename": "test/e2e/test_new_model_server.py"},
        ],
        ROOT,
    )
    assert set(new_model_out) == {"common"}

    # When the checkout lacks test/e2e files altogether, fall back to canary models.
    fallback_out = scope.models_for(files, tmp_path)
    assert set(fallback_out) == set(scope.CANARY_MODELS)


def test_shared_path_uses_canary_gate_and_keeps_touched_model(tmp_path):
    files = [
        {"filename": "sgl_amd_mono/common/cache.py"},
        {"filename": "sgl_amd_mono/kimi_k31/spec.py"},
    ]
    models = scope.models_for(files, tmp_path, run_speed=False, run_all=False)
    assert set(models) == {*scope.CANARY_MODELS, "kimi_k31", "common"}
    # Fast PR default skips server-accuracy on both touched models and canaries.
    assert models["kimi_k31"][1:] == (False, False)
    for k in scope.CANARY_MODELS:
        assert models[k][1:] == (False, False)

    with_acc = scope.models_for(
        files, tmp_path, run_speed=False, run_all=False, run_accuracy=True
    )
    assert with_acc["kimi_k31"][1:] == (False, True)
    for k in scope.CANARY_MODELS:
        assert with_acc[k][1:] == (False, True)

    all_models = scope.models_for(
        files, tmp_path, run_speed=True, run_all=True, run_accuracy=True
    )
    assert set(all_models) == {*scope.PR_MODELS, "common"}
    assert all_models["kimi_k31"][1:] == (True, True)
    assert all_models["deepseek_v41"][1:] == (True, True)


def test_shared_path_plus_unit_test_runs_only_canaries(tmp_path):
    files = [
        {"filename": "sgl_amd_mono/common/cache.py"},
        {"filename": "test/unit/test_ergo_forward_drift.py"},
    ]
    models = scope.models_for(files, tmp_path, run_speed=False, run_all=False)
    assert set(models) == {*scope.CANARY_MODELS, "common"}


def test_broad_refactor_over_max_packages_uses_canary_subset(tmp_path):
    # Four non-canary packages -> deterministic 2-model subset by default.
    files = [
        {"filename": "sgl_amd_mono/glm53_flash/spec.py"},
        {"filename": "sgl_amd_mono/kimi_k31/spec.py"},
        {"filename": "sgl_amd_mono/minimax_m31/spec.py"},
        {"filename": "sgl_amd_mono/muse_spark/spec.py"},
    ]
    models = scope.models_for(files, tmp_path, run_speed=False, run_all=False)
    assert set(models) == {"common", "glm53_flash", "kimi_k31"}
    assert models["glm53_flash"][1:] == (False, False)

    # When canaries are among the touched packages, prefer them.
    files_with_canaries = [
        *files,
        {"filename": "sgl_amd_mono/deepseek_v41/spec.py"},
        {"filename": "sgl_amd_mono/ergo/spec.py"},
    ]
    models_c = scope.models_for(files_with_canaries, tmp_path)
    assert set(models_c) == {"common", *scope.CANARY_MODELS}

    # run_all expands to all touched PR models.
    all_touched = scope.models_for(files, tmp_path, run_all=True)
    assert set(all_touched) == {
        "common",
        "glm53_flash",
        "kimi_k31",
        "minimax_m31",
        "muse_spark",
    }


def test_server_speed_gated_on_perf_title_or_flag(tmp_path):
    files = [{"filename": "sgl_amd_mono/ergo/spec.py"}]
    no_speed = scope.models_for(files, tmp_path, run_speed=False)
    assert no_speed["ergo"][1:] == (False, False)
    assert "server-speed" not in scope.checks_for("ergo", "pr", *no_speed["ergo"][1:])

    with_speed = scope.models_for(files, tmp_path, run_speed=True)
    assert with_speed["ergo"][1:] == (True, False)
    assert "server-speed" in scope.checks_for("ergo", "pr", *with_speed["ergo"][1:])


def test_fast_pr_gate_folds_startup_and_defers_accuracy_until_opted_in(tmp_path):
    # Served models with e2e_tests omit redundant server-startup on fast PRs,
    # keeping it on run-ci-full, nightly, weekly, and models without e2e_tests.
    for model in (
        "deepseek_v41",
        "ergo",
        "glm53",
        "glm53_flash",
        "kimi_k31",
        "qwen38_flash_next",
    ):
        fast = scope.checks_for(model, "pr", speed=False, accuracy=False, full=False)
        assert "server-startup" not in fast, model
        assert "server-tests" in fast, model
        assert "server-accuracy" not in fast, model

        full = scope.checks_for(model, "pr", speed=False, accuracy=True, full=True)
        assert "server-startup" in full, model
        assert "server-accuracy" in full, model

        nightly = scope.checks_for(model, "nightly")
        assert "server-startup" in nightly and "server-accuracy" in nightly, model

    # Models with no e2e_tests keep server-startup even on fast PRs.
    assert "server-startup" in scope.checks_for("muse_spark", "pr", full=False)
    assert "server-startup" in scope.checks_for("qwen4_35b_a3b", "pr", full=False)

    # CLI end-to-end: default vs --accuracy vs --full vs --models.
    files_json = tmp_path / "files.json"
    files_json.write_text(json.dumps([{"filename": "sgl_amd_mono/glm53/spec.py"}]))
    for extra_args, want_full, want_startup, want_acc, want_speed in (
        ([], False, False, False, False),
        (["--accuracy"], False, False, True, False),
        (["--full"], True, True, True, False),
        (["--models", "glm53"], True, True, True, True),
    ):
        out = tmp_path / f"scope_{len(extra_args)}_{want_full}_{want_acc}.json"
        gh_out = tmp_path / f"gh_{len(extra_args)}_{want_full}_{want_acc}.txt"
        gh_out.write_text("")
        env = {**os.environ, "GITHUB_OUTPUT": str(gh_out)}
        subprocess.check_call(
            [
                sys.executable,
                str(ROOT / "scripts/ci/scope.py"),
                "--files",
                str(files_json),
                "--title",
                "[Fix] glm53: test",
                "--pr-dir",
                str(ROOT),
                "--out",
                str(out),
                *extra_args,
            ],
            env=env,
        )
        scoped = json.loads(out.read_text())
        checks = scoped["models"]["glm53"]["checks"]
        assert scoped["full"] is want_full
        assert ("server-startup" in checks) is want_startup
        assert ("server-accuracy" in checks) is want_acc
        assert ("server-speed" in checks) is want_speed
        assert f"full={str(want_full).lower()}" in gh_out.read_text().splitlines()


def test_nightly_covers_all_active_served_agentx_models():
    nightly_raw = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts/ci/models.py"), "nightly"],
        text=True,
    )
    nightly_models = {row["model"] for row in json.loads(nightly_raw)}
    assert nightly_models == {
        "common",
        "deepseek_v41",
        "ergo",
        "glm53",
        "glm53_flash",
        "kimi_k31",
        "qwen38_flash_next",
    }

    weekly_raw = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts/ci/models.py"), "weekly"],
        text=True,
    )
    weekly_models = {row["model"] for row in json.loads(weekly_raw)}
    assert weekly_models == nightly_models | {
        "glm52_mxfp4",
        "glm53_mxfp4_tp2",
        "minimax_m31",
        "muse_spark",
    }


def test_pr_workflow_and_slurm_wire_accuracy_and_full_labels():
    wf_text = (ROOT / ".github/workflows/pr-test-amd.yml").read_text()
    wf = yaml.safe_load(wf_text)
    inputs = wf[True]["workflow_dispatch"]["inputs"]
    assert "accuracy" in inputs and "full" in inputs

    conc = wf["concurrency"]["group"]
    assert "run-ci-accuracy" in conc and "run-ci-full" in conc

    gate_run = wf["jobs"]["gate"]["steps"][0]["run"]
    assert "-accuracy|-full" in gate_run

    scope_step = next(s for s in wf["jobs"]["plan"]["steps"] if s.get("id") == "scope")[
        "run"
    ]
    assert "run-ci-accuracy" in scope_step
    assert "run-ci-full" in scope_step
    # run-ci-extra's own `if ... fi` block must pass --accuracy so GPQA actually runs.
    assert re.search(r"run-ci-extra(?:(?!\bfi\b).)*?--accuracy", scope_step, re.DOTALL)

    plan_outputs = wf["jobs"]["plan"]["outputs"]
    assert "steps.scope.outputs.extra" in plan_outputs["extra"]
    assert "steps.scope.outputs.full" in plan_outputs["full"]
    assert "full" in wf["jobs"]["test"]["env"]["TIME_LIMIT"]

    for job_name in ("common", "test"):
        assert "CI_FULL" in wf["jobs"][job_name]["env"]
    slurm_text = (ROOT / "scripts/ci/slurm_job.sh").read_text()
    assert "-e CI_FULL" in slurm_text


def test_every_fast_pr_e2e_suite_asserts_routing_and_gates_heavy_tests():
    # Every active served PR model whose server-startup is folded into server-tests
    # must run exactly 1 unskipped Test* class under MONO_CI_PR_FAST=1, with an
    # unskipped routing assertion and no unskipped GSM8K tests.
    expected_routing = {
        "deepseek_v41": "monokernel deepseek_v41_hip on gfx950 runs target_verify steps",
        "ergo": "monokernel ergo_hip on gfx950 runs target_verify steps",
        "glm53": "monokernel glm53_hip on gfx950 runs decode steps",
        "glm53_flash": "monokernel glm53_flash_hip on gfx950 runs decode steps",
        "kimi_k31": "monokernel kimi_k31_hip on gfx950 runs target_verify steps",
        "qwen38_flash_next": "monokernel qwen4_exp_family on gfx950 runs target_verify steps",
    }
    folded_served = {
        k
        for k, m in scope.PR_MODELS.items()
        if "server-startup" not in scope.checks_for(k, "pr")
        and m.get("paths")
        and not m.get("blocked")
        and models.GPU in m.get("gpus", [models.GPU])
    }
    assert set(expected_routing) == folded_served

    def _is_skipped_fast(node: ast.ClassDef | ast.FunctionDef) -> bool:
        return any("SKIP_PR_FAST" in ast.unparse(d) for d in node.decorator_list)

    def _string_constants(node: ast.AST) -> str:
        return " ".join(
            n.value
            for n in ast.walk(node)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        )

    for model, needle in expected_routing.items():
        e2e_path = ROOT / scope.MODELS[model]["e2e_tests"][0]
        src = e2e_path.read_text()
        tree = ast.parse(src, filename=str(e2e_path))
        classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        test_classes = [n for n in classes.values() if n.name.startswith("Test")]
        active_classes = [c for c in test_classes if not _is_skipped_fast(c)]
        assert len(active_classes) == 1, (
            f"{e2e_path}: expected 1 unskipped fast-PR Test* class, got "
            f"{[c.name for c in active_classes]}"
        )
        active_cls = active_classes[0]
        # Gather methods on active_cls and any local base mixin (e.g. _Serving).
        hierarchy = [active_cls]
        for base in active_cls.bases:
            if isinstance(base, ast.Name) and base.id in classes:
                hierarchy.append(classes[base.id])
        active_methods = [
            stmt
            for cls_node in hierarchy
            for stmt in cls_node.body
            if isinstance(stmt, ast.FunctionDef)
            and stmt.name.startswith("test_")
            and not _is_skipped_fast(stmt)
        ]
        assert active_methods, f"{e2e_path}:{active_cls.name} has no active tests"
        assert not any("gsm8k" in m.name.lower() for m in active_methods), (
            f"{e2e_path}: unskipped GSM8K in {[m.name for m in active_methods]}"
        )
        # Routing assertion must be referenced from an unskipped test method (via
        # inline string, class attribute like RUNS, or module-level constant/helper).
        module_consts = {
            stmt.targets[0].id: _string_constants(stmt.value)
            for stmt in tree.body
            if isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        }
        module_funcs = {
            stmt.name: stmt for stmt in tree.body if isinstance(stmt, ast.FunctionDef)
        }
        cls_text = _string_constants(active_cls)
        active_text_parts = []
        for method in active_methods:
            active_text_parts.append(_string_constants(method))
            for sub in ast.walk(method):
                if isinstance(sub, ast.Name):
                    if sub.id in module_consts:
                        active_text_parts.append(module_consts[sub.id])
                    if sub.id in module_funcs:
                        active_text_parts.append(
                            _string_constants(module_funcs[sub.id])
                        )
                elif isinstance(sub, ast.Attribute) and sub.attr == "RUNS":
                    active_text_parts.append(cls_text)
        for fn in module_funcs.values():
            if any(
                isinstance(sub, ast.Name) and sub.id == fn.name
                for m in active_methods
                for sub in ast.walk(m)
            ):
                for sub in ast.walk(fn):
                    if isinstance(sub, ast.Name) and sub.id in module_consts:
                        active_text_parts.append(module_consts[sub.id])
        assert needle in " ".join(active_text_parts), (
            f"{e2e_path}:{active_cls.name} missing unskipped routing check {needle!r}"
        )


def test_glm53_flash_routing_parser_accepts_live_wide_sizes_and_rejects_partial():
    # Live MI355X glm53_flash startup log includes wide MTP sizes (18..60) after 1..16.
    src = (ROOT / "test/e2e/test_glm53_flash_server.py").read_text()
    tree = ast.parse(src)
    needed = [
        n
        for n in tree.body
        if (
            isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "DECODE_ROUTING_RE"
                for t in n.targets
            )
        )
        or (isinstance(n, ast.FunctionDef) and n.name == "_routed_decode_sizes")
    ]
    ns: dict[str, object] = {"re": re}
    exec(compile(ast.Module(body=needed, type_ignores=[]), "glm53_flash", "exec"), ns)
    parse = ns["_routed_decode_sizes"]
    assert callable(parse)

    live_log = (
        "monokernel glm53_flash_hip on gfx950 runs decode steps of batch size "
        "[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 24, 30, "
        "36, 42, 48, 54, 60] (24 of 25 captured decode graphs); every other "
        "step runs the standard path"
    )
    assert set(range(1, 17)) <= parse(live_log)
    assert parse("no routing line here") == set()
    partial_log = (
        "monokernel glm53_flash_hip on gfx950 runs decode steps of batch size "
        "[1, 2] (2 of 25 captured decode graphs)"
    )
    assert not (set(range(1, 17)) <= parse(partial_log))


def test_kernel_test_width_selectors_honor_pr_fast_and_quick_modes():
    pytest.importorskip("sglang")

    test_pkg = ModuleType("sglang.test")
    test_utils = ModuleType("sglang.test.test_utils")
    test_utils.CustomTestCase = unittest.TestCase  # type: ignore[attr-defined]
    test_utils.terminate_and_kill_process_tree = lambda *a, **kw: None  # type: ignore[attr-defined]
    test_pkg.test_utils = test_utils  # type: ignore[attr-defined]
    stubs = {"sglang.test": test_pkg, "sglang.test.test_utils": test_utils}

    def _load(rel: str, name: str):
        spec = importlib.util.spec_from_file_location(name, ROOT / rel)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    with patch.dict(sys.modules, stubs), patch.dict(os.environ):
        for var in ("MONO_CI_PR_FAST", "MONO_CI_QUICK_KERNELS"):
            os.environ.pop(var, None)
        dsv41 = _load("test/kernels/test_deepseek_v41_kernels.py", "_test_dsv41_k")
        glm = _load("test/kernels/test_glm53_kernels.py", "_test_glm53_k")

        # Weekly (neither set): full widths and all TPs (not skipped for fast PR).
        assert dsv41._widths() == ()
        assert dsv41._tp_sizes() == (2, 4)
        assert glm._widths() == glm.WIDTHS
        assert "run-ci-full" not in getattr(
            glm.TestMonoGlm53Tp2WideKernels, "__unittest_skip_why__", ""
        )

        # Nightly / run-ci-full (QUICK only): 11 widths at TP2+TP4; GLM first/last all TPs.
        os.environ["MONO_CI_QUICK_KERNELS"] = "1"
        assert dsv41._widths() == ("--widths", dsv41.QUICK_WIDTHS)
        assert dsv41._tp_sizes() == (2, 4)
        assert set(glm._widths()) == {2, 4, 8}

        # Fast PR (PR_FAST + QUICK): boundary widths at served TP only, including NATIVE_FP4_ROWS.
        os.environ["MONO_CI_PR_FAST"] = "1"
        assert dsv41._widths() == ("--widths", dsv41.PR_FAST_WIDTHS)
        assert dsv41._tp_sizes() == (4,)
        assert glm._widths() == {8: "2,12,16"}
        case = glm.TestMonoGlm53Kernels()
        # Split-check with NATIVE_FP4_ROWS cap must still produce a TP8 width-12 job.
        native_jobs = case._jobs(
            "--mxfp4",
            "--native-fp4",
            min_rows=5,
            max_rows=glm.glm53.NATIVE_FP4_ROWS,
        )
        assert len(native_jobs) == 1
        assert native_jobs[0][0] == 8
        assert native_jobs[0][2][:2] == ["--rows", "12"]

        # Reload with MONO_CI_PR_FAST=1 to verify import-time TP2 wide skip decorator.
        glm_fast = _load("test/kernels/test_glm53_kernels.py", "_test_glm53_k_fast")
        assert getattr(glm_fast.TestMonoGlm53Tp2WideKernels, "__unittest_skip__", False)
        assert (
            "run-ci-full" in glm_fast.TestMonoGlm53Tp2WideKernels.__unittest_skip_why__
        )


def test_nightly_includes_one_sided_server_speed():
    assert "server-speed" in scope.checks_for("deepseek_v41", "nightly")
    assert "server-speed" not in scope.checks_for("common", "nightly")


@pytest.mark.parametrize(
    "model",
    ["qwen35_a17b_fp8", "qwen4_35b_a3b", "qwen38_a95b_mxfp4"],
)
def test_non_agentx_models_excluded_from_automatic_gpu_ci(tmp_path, model):
    entry = scope.MODELS[model]
    assert entry.get("pr") is False
    assert not entry.get("nightly") and not entry.get("weekly")
    assert model not in scope.PR_MODELS

    pkg = entry["packages"][0]
    models = scope.models_for([{"filename": f"sgl_amd_mono/{pkg}/spec.py"}], tmp_path)
    assert model not in models

    # `paths all` skips retired models, while explicit `paths <model>` still resolves.
    all_paths = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts/ci/models.py"), "paths", "all"],
        text=True,
    ).split()
    model_paths = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts/ci/models.py"), "paths", model],
        text=True,
    ).split()
    assert model_paths == sorted(set(entry["paths"].values()))
    for repo in model_paths:
        assert repo not in all_paths


def test_glm53_pr_runs_single_job_while_mxfp4_variants_stay_weekly(tmp_path):
    models = scope.models_for([{"filename": "sgl_amd_mono/glm53/spec.py"}], tmp_path)
    assert set(models) == {"glm53"}

    weekly_raw = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts/ci/models.py"), "weekly"],
        text=True,
    )
    weekly_models = {row["model"] for row in json.loads(weekly_raw)}
    all_paths = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts/ci/models.py"), "paths", "all"],
        text=True,
    ).split()
    for variant in ("glm52_mxfp4", "glm53_mxfp4_tp2"):
        assert scope.MODELS[variant].get("pr") is False
        assert scope.MODELS[variant].get("weekly") is True
        assert variant in weekly_models
        for repo in scope.MODELS[variant]["paths"].values():
            assert repo in all_paths


def test_job_gpus_matches_model_tp_and_explicit_overrides():
    expected = {
        "common": 4,
        "all": 8,
        "unknown_model": 8,
        "qwen38_flash_next": 1,
        "qwen4_35b_a3b": 1,
        "glm53_mxfp4_tp2": 2,
        "deepseek_v41": 4,
        "minimax_m31": 4,
        "glm53_flash": 8,
        "qwen35_a17b_fp8": 8,
        "ergo": 8,
        "glm53": 8,
        "kimi_k31": 8,
        "muse_spark": 8,
    }
    for key, gpus in expected.items():
        assert models.job_gpus(key) == gpus, key

    for key, entry in models.MODELS.items():
        gpus = models.job_gpus(key)
        assert entry["tp"] <= gpus <= 8, key

    for key in ("common", "deepseek_v41", "qwen38_flash_next", "glm53_flash", "all"):
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "scripts/ci/models.py"), "gpus", key],
            text=True,
        ).strip()
        assert int(out) == models.job_gpus(key)


def test_slurm_scripts_preserve_per_gpu_isolation_and_safety_flags():
    for rel in (
        "scripts/ci/slurm_job.sh",
        "scripts/ci/slurm_launch.sh",
        "scripts/ci/runner.sh",
    ):
        subprocess.check_call(["bash", "-n", str(ROOT / rel)])

    job_sh = (ROOT / "scripts/ci/slurm_job.sh").read_text()
    launch_sh = (ROOT / "scripts/ci/slurm_launch.sh").read_text()

    # Main test container runs on an isolated network and private IPC with per-job
    # renderD devices, while keeping coredump guards (#452) and CI_FULL (#458).
    main_run = job_sh.split('docker run -d --name "$NAME"', 1)[1].split(
        "sleep infinity", 1
    )[0]
    assert '--network "$NAME"' in main_run
    assert "--network host" not in main_run
    assert "--ipc host" not in main_run
    assert '"${DEVICES[@]/#/--device=}"' in main_run
    assert "--ulimit core=0" in main_run
    assert "HSA_DISABLE_COREDUMP_ON_EXCEPTION=1" in main_run
    assert "SGLANG_CUDA_COREDUMP_BEFORE_CRASH=0" in main_run
    assert "-e CI_FULL" in main_run

    # Symlink staging avoids deprecated tempfile.mktemp and stays outside ready/.
    assert "tempfile.mktemp" not in job_sh
    assert "/hf-models/.tmp" in job_sh
    assert "find . -type f -print0" in job_sh
    assert '--speed "$CI_SPEED"' in job_sh

    # Launcher splits 8-GPU exclusive vs per-GPU --gres and hands off exit 75.
    assert "WHOLE_NODE_ONLY=" in launch_sh
    assert '--exclusive --gres=gpu:8 --exclude="$SLURM_EXCLUDE"' in launch_sh
    assert '--gres="gpu:$CI_GPUS" --exclude="$exclude"' in launch_sh
    assert 'CI_SPEED_AFTER="$RUN_DIR/out.tgz"' in launch_sh
    assert '"$rc" == 75' in launch_sh
