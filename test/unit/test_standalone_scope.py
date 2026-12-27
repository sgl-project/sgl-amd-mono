# SPDX-License-Identifier: Apache-2.0
"""Changes shared by multiple operation consumers must reach their GPU jobs."""

from pathlib import Path

import pytest


@pytest.fixture
def scope(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/ci"))
    import scope

    return scope


@pytest.mark.parametrize("filename", ["cases.py", "reference.py"])
def test_reference_runs_all_consumers(scope, monkeypatch, tmp_path, filename):
    other = {"packages": ["other"], "standalone_ops": ["gemm/mxfp8"]}
    monkeypatch.setitem(scope.PR_MODELS, "other", other)
    jobs = scope.models_for(
        [{"filename": f"test/kernels/gemm/mxfp8/{filename}"}], tmp_path
    )
    assert set(jobs) == {"minimax_m31", "other"}
    assert all(not speed and not accuracy for _, speed, accuracy in jobs.values())
    jobs = scope.models_for(
        [{"filename": f"test/kernels/gemm/concat_bf16/{filename}"}], tmp_path
    )
    assert set(jobs) == {"minimax_m31"}


def test_shared_code_keeps_full_coverage(scope, tmp_path):
    jobs = scope.models_for(
        [{"filename": "sgl_amd_mono/common/gemm/mxfp8/linear.py"}], tmp_path
    )
    assert set(jobs) == {*scope.PR_MODELS, "common"}


def test_unclassified_reference_and_driver_reach_gpu(scope, tmp_path):
    for path in ("gemm/new_op/cases.py", "test_ops.py"):
        jobs = scope.models_for([{"filename": f"test/kernels/{path}"}], tmp_path)
        assert "minimax_m31" in jobs
        assert (
            "test/kernels/test_ops.py" in scope.PR_MODELS["minimax_m31"]["kernel_tests"]
        )
