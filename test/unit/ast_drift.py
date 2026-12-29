# SPDX-License-Identifier: Apache-2.0
"""Normalized-AST source digests for SGLang forward-drift tests.

Hashes the parsed AST of a target function/method with docstrings, comments,
blank lines, formatting, and line numbers removed, using a Python-version-
independent serializer (identical across Python 3.10-3.14). No SGLang module
is imported.
"""

from __future__ import annotations

import ast
import copy
import hashlib
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path


def _sglang_root() -> Path:
    spec = find_spec("sglang")
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError("sglang is not installed")
    return Path(spec.origin).resolve().parent


def _strip_docstrings(node: ast.AST) -> ast.AST:
    cleaned = copy.deepcopy(node)
    for sub in ast.walk(cleaned):
        if isinstance(
            sub, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if (
                sub.body
                and isinstance(sub.body[0], ast.Expr)
                and isinstance(sub.body[0].value, ast.Constant)
                and isinstance(sub.body[0].value.value, str)
            ):
                sub.body = sub.body[1:]
    return cleaned


def _serialize(node: object) -> str:
    """Serialize an AST deterministically across Python 3.10-3.14."""
    if isinstance(node, ast.AST):
        parts = []
        for field, value in ast.iter_fields(node):
            if value is None or value == []:
                continue
            parts.append(f"{field}={_serialize(value)}")
        return f"{type(node).__name__}({', '.join(parts)})"
    if isinstance(node, list):
        return "[" + ", ".join(_serialize(item) for item in node) + "]"
    return repr(node)


def definitions_from_source(source: str) -> dict[str, str]:
    """Return ``{name: digest}`` for every top-level function and class method."""
    found: dict[str, str] = {}
    for node in ast.parse(source).body:
        owned = node.body if isinstance(node, ast.ClassDef) else [node]
        prefix = f"{node.name}." if isinstance(node, ast.ClassDef) else ""
        for fn in owned:
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                serialized = _serialize(_strip_docstrings(fn))
                found[prefix + fn.name] = hashlib.sha256(
                    serialized.encode("utf-8")
                ).hexdigest()[:16]
    return found


@lru_cache(maxsize=None)
def _file_definitions(root: Path, file: str) -> dict[str, str]:
    return definitions_from_source((root / file).read_text(encoding="utf-8"))


def ast_digest(file: str, name: str, *, root: Path | None = None) -> str:
    """Normalized-AST SHA-256 prefix (16 hex chars) of ``name`` in ``sglang/<file>``."""
    defs = _file_definitions(_sglang_root() if root is None else root, file)
    if name not in defs:
        raise KeyError(f"{file} has no definition {name!r}")
    return defs[name]
