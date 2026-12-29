# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the standalone operator boundary. No device or weights needed."""

import ast
import inspect
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest
import torch

from sgl_amd_mono.minimax_m31.ops import mxfp8_linear as gemm

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "sgl_amd_mono"


def _imports(tree, package):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            yield from (f"{base}.{a.name}" for a in node.names)


def _at_import(tree):
    """The nodes that run when the module is imported."""
    todo = list(tree.body)
    while todo:
        node = todo.pop()
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node
            todo += ast.iter_child_nodes(node)


def _flydsl(node):
    if isinstance(node, ast.Import):
        return any(a.name.split(".")[0] == "flydsl" for a in node.names)
    return isinstance(node, ast.ImportFrom) and (node.module or "").startswith("flydsl")


def test_model_uses_the_local_factories():
    model = PACKAGE / "minimax_m31"
    ops = model / "ops"
    # Adding an implementation under an existing operator changes no SRT files.
    available = set()
    for root in (ops, ops / "comm"):
        for path in root.glob("*.py"):
            if path.stem == "__init__":
                continue
            functions = ast.parse(path.read_text()).body
            if any(
                isinstance(n, ast.FunctionDef) and n.name == "prepare"
                for n in functions
            ):
                assert path.stem not in available
                available.add(path.stem)
            else:
                assert root != ops, path
    used = set()
    for path in (model / "serving").glob("*.py"):
        tree = ast.parse(path.read_text())
        references = {
            node.value.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and node.attr == "prepare"
            and isinstance(node.value, ast.Name)
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.level == 2
                and node.module in ("ops", "ops.comm")
            ):
                used.update(
                    a.name for a in node.names if (a.asname or a.name) in references
                )
    assert used and used == available


def test_operator_boundaries():
    models = {p.parent.name for p in PACKAGE.glob("*/__init__.py")} - {"common"}
    for ops in PACKAGE.glob("*/ops"):
        model = ops.parent.name
        peer_imports = ("torch.distributed", f"sgl_amd_mono.{model}.ops.common.peers")
        for path in ops.rglob("*.py"):
            family, *inner = path.relative_to(ops).with_suffix("").parts
            flat = not inner
            device = len(inner) == 2 and inner[0] == "kernels"
            assert device or len(inner) <= 1, path
            tree = ast.parse(path.read_text())
            package = ".".join(path.parent.relative_to(ROOT).parts)
            local = family not in {"comm", "common"}
            for name in _imports(tree, package):
                top, _, module = name.partition(".")
                assert top != "sglang", (path, name)
                if top == "aiter":
                    primitive = module.startswith("ops.flydsl.kernels.")
                    assert flat and primitive, (path, name)
                if top == "sgl_amd_mono":
                    assert module.split(".")[0] not in models - {model}, (path, name)
                    if family != "comm":
                        peer = (module + ".").startswith(f"{model}.ops.comm.")
                        assert not peer, (path, name)
                if local:
                    assert not name.startswith(peer_imports), (path, name)
            if not flat and family != "common" and not device:
                assert not any(map(_flydsl, _at_import(tree))), f"{path}: device code"
            if local:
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


def test_references_do_not_import_the_operators():
    kernels = ROOT / "test/kernels"
    cases = sorted(kernels.glob("*/*/cases.py"))
    assert cases
    for path in cases:
        ref = path.with_name("reference.py")
        tree = ast.parse(ref.read_text(), filename=str(ref))
        package = ".".join(ref.parent.relative_to(kernels).parts)
        imports = _imports(tree, package)
        assert not any(name.startswith("sgl_amd_mono.") for name in imports), ref


def test_schedule_inspection_loads_no_kernels():
    # A fresh interpreter avoids masking import regressions through sys.modules.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from sgl_amd_mono.minimax_m31.ops import mxfp8_linear
from sgl_amd_mono.minimax_m31.ops.gemm import tables
assert tables.SHAPES
assert mxfp8_linear.mxfp8_linear_shapes()
prefix = "sgl_amd_mono.minimax_m31.ops."
loaded = {k.removeprefix(prefix) for k in sys.modules if k.startswith(prefix)}
assert {m.split(".")[0] for m in loaded} == {"common", "gemm", "mxfp8_linear"}, loaded
assert not any(".kernels" in m for m in loaded), loaded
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
    reason = gemm.prepare(w.view(torch.float8_e4m3fn), s, max_rows=32)
    assert "coverage" in reason
    assert torch.equal(w, before[0]) and torch.equal(s, before[1])
