# SPDX-License-Identifier: Apache-2.0
"""The operator contract and the import rules of ``<model>/ops``. No device needed."""

import ast
import inspect
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest
import torch

from sgl_amd_mono.common.operators import Prepared, Rows, api_blocker, gap, lookup
from sgl_amd_mono.minimax_m31.ops.gemm import concat_linear, prepare_concat_linear

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = sorted(
    p.parent.relative_to(ROOT).as_posix().replace("/", ".")
    for p in ROOT.glob("sgl_amd_mono/*/ops/*/__init__.py")
)


def test_api_needs_the_same_major_and_at_least_the_minor():
    assert api_blocker((3, 0), built=(3, 0)) is None
    assert api_blocker((3, 0), built=(3, 4)) is None
    assert "3.2" in api_blocker((3, 2), built=(3, 1))
    assert api_blocker((3, 0), built=(4, 0))


def test_a_table_names_its_first_hole_or_overlap():
    def table(*ranges):
        return tuple(Rows(a, b, None, "") for a, b in ranges)

    assert gap(table((1, 16), (17, 64)), 64) is None
    assert gap(table((1, 16), (20, 64)), 64) == "rows 17..19 have no kernel"
    assert gap(table((1, 16), (16, 64)), 64) == "rows overlap at 16"
    assert gap(table((1, 16)), 64) == "rows from 17 have no kernel"
    assert lookup(table((1, 16), (20, 64)), 17) is None
    assert lookup(table((1, 16), (17, 64)), 17).first == 17


@pytest.mark.parametrize("family", FAMILIES)
def test_a_family_offers_sglang_only_prepare_functions(family):
    module = import_module(family)
    assert module.__all__
    for name in module.__all__:
        assert name.startswith("prepare_"), name
        assert inspect.isfunction(getattr(module, name)), name


def test_importing_every_family_loads_no_device_code():
    code = f"""
import sys
from importlib import import_module
for family in {FAMILIES}:
    import_module(family)
print([m for m in sys.modules if ".kernels" in m or m.split(".")[0] in ("flydsl", "aiter", "sglang")])
"""
    run = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True
    )
    assert run.stdout.strip() == "[]", run.stdout + run.stderr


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


def test_concat_linear_refuses_a_weight_without_touching_it(monkeypatch):
    weight = torch.ones(1536, 30720)
    assert "bf16" in prepare_concat_linear(weight)
    assert "30720" in prepare_concat_linear(weight[:, 1:].bfloat16())
    assert (weight == 1).all()
    monkeypatch.setattr(concat_linear, "ARCH", "gfx942")
    assert "gfx942" in prepare_concat_linear(weight.bfloat16())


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
