# SPDX-License-Identifier: Apache-2.0
"""The operator contract and the import rules of ``<model>/ops``. No device needed."""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import sgl_amd_mono as mono
from sgl_amd_mono.common.operators import API, Rows, gap, lookup

ROOT = Path(__file__).resolve().parents[2]


def test_a_table_names_its_first_hole_or_overlap():
    def table(*ranges):
        return tuple(Rows(a, b, None, "") for a, b in ranges)

    assert gap(table((1, 16), (17, 64)), 64) is None
    assert gap(table((1, 16), (20, 64)), 64) == "rows 17..19 have no kernel"
    assert gap(table((1, 16), (16, 64)), 64) == "rows overlap at 16"
    assert gap(table((1, 64), (64, 80)), 64) == "rows overlap at 64"
    assert gap(table((1, 16)), 64) == "rows from 17 have no kernel"
    assert lookup(table((1, 16), (20, 64)), 17) is None
    assert lookup(table((1, 16), (17, 64)), 17).first == 17


def test_plugin_registers_lazy_factories(monkeypatch):
    seen = {}
    module = "sglang.kernels.plugin_kernels.amd.operators"

    def register(*, name, **kw):
        seen[name] = kw

    monkeypatch.setitem(sys.modules, module, SimpleNamespace(register=register))
    mono._register_operators()
    assert seen.keys() == mono.OPERATORS.keys()
    for name, kw in seen.items():
        path, _, factory = kw["path"].partition(":")
        tree = ast.parse((ROOT / (path.replace(".", "/") + ".py")).read_text())
        assert factory in [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        assert kw["api_version"] == API and "gfx950" in kw["devices"], name

    monkeypatch.setitem(sys.modules, module, None)  # older SGLang
    mono._register_operators()


def test_operators_import_neither_sglang_nor_another_model():
    for path in ROOT.glob("sgl_amd_mono/*/ops/*.py"):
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
