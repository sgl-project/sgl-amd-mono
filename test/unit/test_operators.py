# SPDX-License-Identifier: Apache-2.0
"""The operator contract and the import rules of ``<model>/ops``. No device needed."""

import ast
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import sgl_amd_mono
from sgl_amd_mono.common.operators import API, Prepared, Rows, gap, lookup
from sgl_amd_mono.minimax_m31.ops.gemm import concat_linear
from sgl_amd_mono.minimax_m31.ops.gemm.concat_linear import prepare_concat_linear

ROOT = Path(__file__).resolve().parents[2]


def test_a_table_names_its_first_hole_or_overlap():
    def table(*ranges):
        return tuple(Rows(a, b, None, "") for a, b in ranges)

    assert gap(table((1, 16), (17, 64)), 64) is None
    assert gap(table((1, 16), (20, 64)), 64) == "rows 17..19 have no kernel"
    assert gap(table((1, 16), (16, 64)), 64) == "rows overlap at 16"
    assert gap(table((1, 16)), 64) == "rows from 17 have no kernel"
    assert lookup(table((1, 16), (20, 64)), 17) is None
    assert lookup(table((1, 16), (17, 64)), 17).first == 17


def test_every_registered_operator_loads_without_device_code():
    code = """
import sys
from importlib import import_module
from sgl_amd_mono import OPERATORS
for path, _ in OPERATORS.values():
    module, name = path.split(":")
    assert name.startswith("prepare_") and callable(getattr(import_module(module), name)), path
print([m for m in sys.modules if ".kernels" in m or m.split(".")[0] in ("flydsl", "aiter", "sglang")])
"""
    run = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True
    )
    assert run.stdout.strip() == "[]", run.stdout + run.stderr


def test_sglang_receives_every_operator(monkeypatch):
    seen = {}
    fake = SimpleNamespace(register=lambda *, name, **kw: seen.update({name: kw}))
    module = "sglang.kernels.plugin_kernels.amd.operators"
    monkeypatch.setitem(sys.modules, module, fake)
    sgl_amd_mono._register_operators()
    assert seen.keys() == sgl_amd_mono.OPERATORS.keys()
    for kw in seen.values():
        assert kw["api_version"] == API and "gfx950" in kw["devices"]
    monkeypatch.setitem(sys.modules, module, None)  # an SGLang without operators
    sgl_amd_mono._register_operators()


def test_operators_import_neither_sglang_nor_another_model():
    for path in ROOT.glob("sgl_amd_mono/*/ops/**/*.py"):
        model = path.relative_to(ROOT).parts[1]
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module]
            for name in names:
                assert name.split(".")[0] != "sglang", (path, name)
                if name.startswith("sgl_amd_mono."):
                    assert name.split(".")[1] in ("common", model), (path, name)


def test_references_do_not_import_the_package():
    references = list(ROOT.glob("test/kernels/*/*/*/reference.py"))
    assert references
    for path in references:
        assert "sgl_amd_mono" not in path.read_text(), path


def _taps(rows, **kw):
    return [torch.empty(rows, 6144, dtype=torch.bfloat16, **kw) for _ in range(5)]


def test_concat_linear_serves_every_row_count():
    assert gap(concat_linear.SCHEDULE, concat_linear.MAX_ROWS) is None


def test_concat_linear_refuses_a_weight_without_touching_it():
    weight = torch.ones(1536, 30720)
    assert "bf16" in prepare_concat_linear(weight)
    assert "30720" in prepare_concat_linear(weight[:, 1:].bfloat16())
    assert (weight == 1).all()


def test_concat_linear_says_why_a_call_cannot_run():
    op = prepare_concat_linear(
        torch.empty(1536, 30720, dtype=torch.bfloat16, device="meta")
    )
    assert isinstance(op, Prepared)
    taps = _taps(3, device="meta")
    out = torch.empty(3, 1536, dtype=torch.bfloat16, device="meta")
    assert op.blocker(taps) is None and op.blocker(taps, out) is None
    assert "4 taps" in op.blocker(taps[:4])
    assert "tap 4" in op.blocker(taps[:4] + _taps(2, device="meta")[:1])
    assert "strides" in op.blocker([x[:, :6144] for x in _wide(3, 6146)])
    assert "out is" in op.blocker(taps, out[:2])
    assert "contiguous" in op.blocker(taps, _wide(3, 6144)[0][:, :1536])
    with pytest.raises(ValueError, match="4 taps"):
        op(taps[:4])


def _wide(rows, width):
    return [
        torch.empty(rows, width, dtype=torch.bfloat16, device="meta") for _ in range(5)
    ]
