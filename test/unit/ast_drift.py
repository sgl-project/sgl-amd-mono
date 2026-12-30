# SPDX-License-Identifier: Apache-2.0
"""Normalized-AST source digests for SGLang forward-drift tests.

Hashes each function or method AST with docstrings, comments, formatting, and
line numbers stripped using a serializer that produces identical output across
Python 3.10-3.14 without importing SGLang runtime modules.
"""

from __future__ import annotations

import ast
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
    for scope in ast.walk(node):
        if isinstance(
            scope, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if (
                scope.body
                and isinstance(scope.body[0], ast.Expr)
                and isinstance(scope.body[0].value, ast.Constant)
                and isinstance(scope.body[0].value.value, str)
            ):
                scope.body = scope.body[1:]
    return node


def _serialize(node: object) -> str:
    # Omit None/[] explicitly so Python 3.13+'s ast.dump(show_empty=False) does not shift hashes.
    if isinstance(node, ast.AST):
        parts = [
            f"{field}={_serialize(value)}"
            for field, value in ast.iter_fields(node)
            if value is not None and value != []
        ]
        return f"{type(node).__name__}({', '.join(parts)})"
    if isinstance(node, list):
        return "[" + ", ".join(_serialize(item) for item in node) + "]"
    return repr(node)


def _iter_targets(target: ast.AST):
    if isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            yield from _iter_targets(elt)
    else:
        yield target


def _collect_class_reassignments(
    cls_name: str, stmts: list[ast.stmt], reassigned: set[str], *, nested: bool = False
) -> None:
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if nested:
                reassigned.add(f"{cls_name}.{stmt.name}")
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            for raw in targets:
                for target in _iter_targets(raw):
                    if isinstance(target, ast.Name):
                        reassigned.add(f"{cls_name}.{target.id}")
        elif isinstance(stmt, (ast.If, ast.Try, ast.With, ast.For)):
            for attr in ("body", "orelse", "finalbody"):
                branch = getattr(stmt, attr, None)
                if isinstance(branch, list):
                    _collect_class_reassignments(
                        cls_name, branch, reassigned, nested=True
                    )
            if isinstance(stmt, ast.Try):
                for handler in stmt.handlers:
                    _collect_class_reassignments(
                        cls_name, handler.body, reassigned, nested=True
                    )


def _parse_definitions(
    source: str,
) -> tuple[dict[str, str], frozenset[str], frozenset[str]]:
    tree = ast.parse(source)
    digests: dict[str, str] = {}
    duplicates: set[str] = set()
    reassigned: set[str] = set()

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            _collect_class_reassignments(node.name, node.body, reassigned)
        members = node.body if isinstance(node, ast.ClassDef) else [node]
        prefix = f"{node.name}." if isinstance(node, ast.ClassDef) else ""
        for member in members:
            if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                full_name = prefix + member.name
                if full_name in digests:
                    duplicates.add(full_name)
                    continue
                serialized = _serialize(_strip_docstrings(member))
                digests[full_name] = hashlib.sha256(
                    serialized.encode("utf-8")
                ).hexdigest()[:16]

    # Catch Class.attr = ... / setattr(Class, "attr", ...) / top-level fn = ... rebindings.
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for raw in targets:
                for target in _iter_targets(raw):
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id not in ("self", "cls")
                    ):
                        reassigned.add(f"{target.value.id}.{target.attr}")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "setattr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id not in ("self", "cls")
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            reassigned.add(f"{node.args[0].id}.{node.args[1].value}")

    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for raw in targets:
                for target in _iter_targets(raw):
                    if isinstance(target, ast.Name):
                        reassigned.add(target.id)

    return digests, frozenset(duplicates), frozenset(reassigned)


def definitions_from_source(source: str) -> dict[str, str]:
    """Return ``{name: digest}`` for every top-level function and class method."""
    digests, _, _ = _parse_definitions(source)
    return digests


@lru_cache(maxsize=None)
def _file_definitions(
    root: Path, file: str
) -> tuple[dict[str, str], frozenset[str], frozenset[str]]:
    return _parse_definitions((root / file).read_text(encoding="utf-8"))


def ast_digest(file: str, name: str, *, root: Path | None = None) -> str:
    """Normalized-AST SHA-256 prefix (16 hex chars) of ``name`` in ``sglang/<file>``."""
    digests, duplicates, reassigned = _file_definitions(
        _sglang_root() if root is None else root, file
    )
    if name in duplicates:
        raise ValueError(f"{file} has multiple definitions named {name!r}")
    if name in reassigned:
        raise ValueError(
            f"{file} reassigns {name!r}; inspect runtime binding before pinning"
        )
    if name not in digests:
        raise KeyError(f"{file} has no definition {name!r}")
    return digests[name]
