# SPDX-License-Identifier: Apache-2.0
"""The whole-layer kernel, the operators and the serving code stay separate."""

import ast
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "sgl_amd_mono/minimax_m31"
PACKAGE = "sgl_amd_mono.minimax_m31"


def _imports(tree, package):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            yield from (f"{base}.{a.name}" for a in node.names)


def test_imports_go_one_way():
    whole_layer = {"gfx950", "spec", "check"}
    other_models = tuple(
        f"sgl_amd_mono.{p.name}."
        for p in MODEL.parent.iterdir()
        if p.is_dir() and p.name not in ("common", MODEL.name)
    )
    for path in MODEL.rglob("*.py"):
        parts = path.relative_to(MODEL).with_suffix("").parts
        own_package = ".".join([PACKAGE, *parts[:-1]])
        banned = {"ops", "serving"} if parts[0] in whole_layer else set(whole_layer)
        if parts[0] == "ops":
            banned.add("serving")
        for name in _imports(ast.parse(path.read_text()), own_package):
            assert parts[0] != "ops" or name.split(".")[0] != "sglang", (path, name)
            assert not f"{name}.".startswith(other_models), (path, name)
            if name.startswith(PACKAGE + "."):
                first = name.removeprefix(PACKAGE + ".").split(".")[0]
                assert first not in banned, (path, name)
