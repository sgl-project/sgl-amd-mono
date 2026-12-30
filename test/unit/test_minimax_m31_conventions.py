# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the MiniMax M3.1 operator layout. No device or weights needed."""

import ast
import inspect
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest
import torch

from sgl_amd_mono.common.operators import Rows
from sgl_amd_mono.minimax_m31.gfx950 import mxfp8_linear, tables
from sgl_amd_mono.minimax_m31.serving.prepare import prepare

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "sgl_amd_mono"
GFX950 = PACKAGE / "minimax_m31/gfx950"


OPERATORS = set(
    """concat_gather concat_linear draft_block draft_commit draft_verify draft_walk
    experts lm_head mxfp8_linear prefill_exchange qkv_insert residual
    sparse_attention verify_index vocab_gather""".split()
)
SUPPORT = {"launch", "tables", "warm_up"}
STAGES = set(
    """add attention device draft_block draft_verify draft_walk expert_common
    expert_fused expert_gemm expert_sort index_topk lm_head mxfp8_gemm
    prefill_exchange pull qkv_insert residual router shared_expert
    sparse_attention verify_index""".split()
)


def _imports(tree, package):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            yield from (f"{base}.{a.name}" for a in node.names)


def test_an_operator_is_one_file_and_at_most_one_stage():
    found = {str(p.relative_to(GFX950)) for p in GFX950.rglob("*.py")}
    names = {"__init__", *OPERATORS, *SUPPORT, "stages/__init__"}
    assert found == {f"{n}.py" for n in names | {f"stages/{s}" for s in STAGES}}


def test_package_files_hold_a_docstring_only():
    for path in (PACKAGE / "minimax_m31").rglob("__init__.py"):
        (doc,) = ast.parse(path.read_text()).body
        assert isinstance(doc, ast.Expr) and isinstance(doc.value.value, str), path


def test_imports_go_one_way():
    # serving, then the operators, then stages/, then the tables and launch helpers
    package = "sgl_amd_mono.minimax_m31.gfx950"
    models = {p.parent.name for p in PACKAGE.glob("*/__init__.py")} - {"common"}

    def level(name):
        if not name.startswith(package + "."):
            return 0
        first = name.removeprefix(package + ".").split(".")[0]
        return 2 if first in OPERATORS else first == "stages"

    for path in GFX950.rglob("*.py"):
        parts = path.relative_to(ROOT).with_suffix("").parts
        own = level(".".join(parts))
        tree = ast.parse(path.read_text())
        for name in _imports(tree, ".".join(parts[:-1])):
            top, *rest = name.split(".")
            assert top != "sglang", (path, name)
            if top == "aiter":
                assert rest[:3] == ["ops", "flydsl", "kernels"], (path, name)
            if top == "sgl_amd_mono":
                assert not {*rest[:1]} & (models - {"minimax_m31"}), (path, name)
                assert rest[:2] != ["minimax_m31", "serving"], (path, name)
                assert level(name) <= own, (path, name)


def test_serving_prepares_every_operator():
    calls = {
        ast.unparse(node.args[0])
        for path in (PACKAGE / "minimax_m31/serving").glob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call) and node.args
    }
    for name in OPERATORS:
        assert f"{name}.prepare" in calls, name
        functions = {
            node.name: node
            for node in ast.parse((GFX950 / f"{name}.py").read_text()).body
            if isinstance(node, ast.FunctionDef)
        }
        assert ast.get_docstring(functions["prepare"]), name


def test_row_ranges_are_ordered_and_name_a_source():
    found = [
        t
        for t in vars(tables).values()
        if isinstance(t, tuple) and t and isinstance(t[0], Rows)
    ]
    assert found
    for table in found:
        assert all(r.first <= r.last and r.source for r in table)
        assert all(a.last < b.first for a, b in zip(table, table[1:]))


def test_every_operator_has_a_reference_of_its_own():
    # A reference that called the operator would agree with any bug in it.
    for name in OPERATORS:
        path = ROOT / f"test/kernels/test_minimax_m31_{name}.py"
        tree = ast.parse(path.read_text())
        imported = {
            alias.asname or alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import | ast.ImportFrom)
            for alias in node.names
            if "sgl_amd_mono" in (getattr(node, "module", None) or alias.name)
        }
        references = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("reference")
        ]
        assert imported and references, path
        for node in references:
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            used |= {n for n in _imports(node, "") if n.startswith("sgl_amd_mono")}
            assert not used & imported, (path, node.name)
            assert not any(n.startswith("sgl_amd_mono") for n in used), path


def test_tables_load_no_device_library():
    # A fresh interpreter: this one has imported torch already.
    code = """
import sys
import sgl_amd_mono.minimax_m31.gfx950.tables
heavy = {"torch", "flydsl", "aiter"} & set(sys.modules)
assert not heavy, heavy
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_linear_blocker_uses_metadata_and_matches_entry():
    def arguments(fn):
        return [
            (p.name, p.kind, p.default)
            for p in inspect.signature(fn).parameters.values()
        ]

    assert arguments(mxfp8_linear.mxfp8_linear_blocker) == arguments(
        mxfp8_linear.mxfp8_linear
    )
    x = torch.empty(3, 2048, dtype=torch.bfloat16, device="meta")
    w = torch.empty(6144, 2048, dtype=torch.float8_e4m3fn, device="meta")
    s = torch.empty(6144, 64, dtype=torch.uint8, device="meta")
    assert mxfp8_linear.mxfp8_linear_blocker(x, w, s) is None
    assert "BF16" in mxfp8_linear.mxfp8_linear_blocker(x.float(), w, s)
    assert "scales" in mxfp8_linear.mxfp8_linear_blocker(x, w, s[:, :-1])
    assert "contiguous" in mxfp8_linear.mxfp8_linear_blocker(x, w, s, out=x)
    with pytest.raises(ValueError, match="overlap"):
        mxfp8_linear.mxfp8_linear(x, w, s, out=x)


def test_prepare_refusal_leaves_checkpoint_intact():
    w = torch.arange(256 * 128, dtype=torch.uint8).view(256, 128)
    s = torch.full((256, 4), 127, dtype=torch.uint8)
    before = w.clone(), s.clone()
    reason = mxfp8_linear.prepare(w.view(torch.float8_e4m3fn), s, max_rows=32)
    assert "coverage" in reason
    assert torch.equal(w, before[0]) and torch.equal(s, before[1])


def test_a_refusal_names_the_operator():
    w = torch.empty(256, 128, dtype=torch.float8_e4m3fn)
    s = torch.empty(256, 4, dtype=torch.uint8)
    with pytest.raises(ValueError, match="^mxfp8_linear: "):
        prepare(mxfp8_linear.prepare, w, s, max_rows=0)
