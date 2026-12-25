# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the standalone operator boundary. No device or weights needed."""

import ast
import inspect
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path
from runpy import run_path

import pytest
import torch

from sgl_amd_mono.minimax_m31.ops import gemm

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "sgl_amd_mono"


def _imports(tree, package):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            yield from (f"{base}.{a.name}" for a in node.names)


def test_flat_operators_are_model_local():
    models = {p.parent.name for p in PACKAGE.glob("*/__init__.py")} - {"common"}
    for ops in PACKAGE.glob("*/ops"):
        model = ops.parent.name
        for path in ops.rglob("*.py"):
            assert path.parent == ops, path
            tree = ast.parse(path.read_text())
            for name in _imports(tree, f"sgl_amd_mono.{model}.ops"):
                package, _, module = name.partition(".")
                assert package not in {"sglang", "aiter"}, (path, name)
                if package == "sgl_amd_mono":
                    assert module.split(".")[0] not in models - {model}, (path, name)
            if not path.stem.startswith(("comm_", "common_")) and path.stem != "comm":
                _check_local(tree, path)


def _check_local(tree, path):
    forbidden = {
        "tp_size",
        "tp_rank",
        "world_size",
        "get_world_size",
        "get_tensor_model_parallel_world_size",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            assert node.arg not in forbidden, (path, node.lineno)
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden, (path, node.lineno)
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden, (path, node.lineno)


def test_operator_cases_and_ci_ownership_agree():
    kernels = ROOT / "test/kernels"
    models = run_path(str(ROOT / "scripts/ci/models.py"))["MODELS"]
    owned = {op for model in models.values() for op in model.get("standalone_ops", [])}
    cases = {str(p.parent.relative_to(kernels)) for p in kernels.glob("*/*/cases.py")}
    assert cases == owned
    for op in owned:
        ref = kernels / op / "reference.py"
        tree = ast.parse(ref.read_text(), filename=str(ref))
        imports = _imports(tree, op.replace("/", "."))
        assert not any(name.startswith("sgl_amd_mono.") for name in imports), ref


def test_schedule_inspection_does_not_load_unrelated_implementations():
    # A fresh interpreter avoids masking import regressions through sys.modules.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from sgl_amd_mono.minimax_m31.ops import comm, gemm_mxfp8
assert gemm_mxfp8.SHAPES
try:
    comm.for_world_size(2)
except ImportError:
    pass
else:
    raise AssertionError("unsupported peer count admitted")
from sgl_amd_mono.minimax_m31.ops import gemm
assert gemm.mxfp8_linear_shapes()
prefix = "sgl_amd_mono.minimax_m31.ops."
loaded = {k.removeprefix(prefix) for k in sys.modules if k.startswith(prefix)}
assert not (loaded - {"gemm", "comm", "gemm_mxfp8"}), loaded
""",
        ],
        check=True,
        cwd=ROOT,
    )


def test_linear_blocker_uses_metadata_and_matches_entry():
    def arguments(fn):
        return [
            (p.name, p.kind, p.default)
            for p in inspect.signature(fn).parameters.values()
        ]

    assert arguments(gemm.mxfp8_linear_blocker) == arguments(gemm.mxfp8_linear)
    x = torch.empty(3, 2048, dtype=torch.bfloat16, device="meta")
    w = torch.empty(6144, 2048, dtype=torch.float8_e4m3fn, device="meta")
    s = torch.empty(6144, 64, dtype=torch.uint8, device="meta")
    assert gemm.mxfp8_linear_blocker(x, w, s) is None
    assert "BF16" in gemm.mxfp8_linear_blocker(x.float(), w, s)
    assert "scales" in gemm.mxfp8_linear_blocker(x, w, s[:, :-1])
    assert "contiguous" in gemm.mxfp8_linear_blocker(x, w, s, out=x)
    with pytest.raises(ValueError, match="overlap"):
        gemm.mxfp8_linear(x, w, s, out=x)


def test_prepare_refusal_leaves_checkpoint_intact():
    w = torch.arange(256 * 128, dtype=torch.uint8).view(256, 128)
    s = torch.full((256, 4), 127, dtype=torch.uint8)
    before = w.clone(), s.clone()
    reason = gemm.prepare_mxfp8_linear(w.view(torch.float8_e4m3fn), s, max_rows=32)
    assert "coverage" in reason
    assert torch.equal(w, before[0]) and torch.equal(s, before[1])
