# SPDX-License-Identifier: Apache-2.0
"""Verify every SGLang import and SGLANG_READS contract on CPU without importing SGLang.

Two static AST checks run against the installed SGLang source tree:

1. ``test_every_sglang_import_resolves``: checks every ``import sglang...`` and
   ``from sglang... import ...`` across ``sgl_amd_mono/`` directly against
   SGLang's module tree and module-level exports (supporting ``try/except
   ImportError|ModuleNotFoundError`` version-fallback blocks). Direct imports
   do not need to be duplicated in ``SGLANG_READS``.
2. ``test_sglang_provides_what_the_plugin_reads``: checks every explicit
   ``SGLANG_READS`` entry (non-import attribute reads, parameters ``f(p)`` /
   ``C.f(p)``, class-scoped attributes ``C.attr``, and string literals ``"x"``).
   Moved files are listed newest first as ``"new.py|old.py"``.
"""

from __future__ import annotations

import ast
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import pytest

import sgl_amd_mono

# Inspect SGLang's source without importing SGLang and its runtime dependencies.
ROOT = Path(find_spec("sglang").origin).resolve().parent
PACKAGE = Path(sgl_amd_mono.__file__).resolve().parent
EXCLUDED_PREFIXES = ("sgl_amd_mono/muse_spark/muse_tlx/kernels/",)

_LAZY_TABLES = frozenset({"__all__", "_LAZY_EXPORTS", "_LAZY_IMPORTS", "_EXPORTS"})


@lru_cache(maxsize=None)
def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _files(pattern: str, root: Path = ROOT) -> list[Path]:
    """The files a ``SGLANG_READS`` key names: its first alternative that exists."""
    for alternative in pattern.split("|"):
        files = sorted(root.glob(alternative))
        if files:
            return files
    return []


def _resolve_module_file(mod: str, root: Path = ROOT) -> Path | None:
    """Resolve ``sglang[.a.b]`` to ``<root>/a/b.py`` or ``<root>/a/b/__init__.py``."""
    if mod != "sglang" and not mod.startswith("sglang."):
        return None
    sub = mod[len("sglang.") :].replace(".", "/") if mod.startswith("sglang.") else ""
    candidates = (
        (root / f"{sub}.py", root / sub / "__init__.py")
        if sub
        else (root / "__init__.py",)
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=None)
def _module_exports(path: Path) -> tuple[frozenset[str], bool]:
    """Module-level exported names of ``path``, plus whether dynamic exports exist.

    Only collects module-scope definitions, assignments, imports, and explicit
    lazy-export tables (never local variables inside function bodies).
    """
    tree = _tree(path)
    names: set[str] = set()
    has_star = False
    has_getattr = False
    has_lazy_table = False

    def collect_stmts(stmts: list[ast.stmt]) -> None:
        nonlocal has_star, has_getattr, has_lazy_table
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
                if isinstance(node, ast.FunctionDef) and node.name == "__getattr__":
                    has_getattr = True
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            names.add(sub.value)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for target in targets:
                    if isinstance(target, ast.Name):
                        names.add(target.id)
                        if target.id in _LAZY_TABLES and node.value is not None:
                            has_lazy_table = True
                            for sub in ast.walk(node.value):
                                if isinstance(sub, ast.Constant) and isinstance(
                                    sub.value, str
                                ):
                                    names.add(sub.value)
                    elif isinstance(target, (ast.Tuple, ast.List)):
                        for elt in target.elts:
                            if isinstance(elt, ast.Name):
                                names.add(elt.id)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    names.add((alias.asname or alias.name).split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "*":
                        has_star = True
                    else:
                        names.add(alias.asname or alias.name)
            elif isinstance(node, (ast.If, ast.Try, ast.With, ast.For)):
                for attr in ("body", "orelse", "finalbody"):
                    sub_stmts = getattr(node, attr, None)
                    if isinstance(sub_stmts, list):
                        collect_stmts(sub_stmts)
                if isinstance(node, ast.Try):
                    for handler in node.handlers:
                        collect_stmts(handler.body)

    collect_stmts(tree.body)
    # A module with __getattr__ and no static lazy-export table resolves names dynamically.
    is_dynamic = has_star or (has_getattr and not has_lazy_table)
    return frozenset(names), is_dynamic


def _is_import_error_handler(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    if isinstance(handler.type, ast.Name):
        return handler.type.id in ("ImportError", "ModuleNotFoundError")
    if isinstance(handler.type, ast.Tuple):
        return any(
            isinstance(elt, ast.Name)
            and elt.id in ("ImportError", "ModuleNotFoundError")
            for elt in handler.type.elts
        )
    return False


def _sglang_import_nodes(stmts: list[ast.stmt]) -> list[ast.Import | ast.ImportFrom]:
    found: list[ast.Import | ast.ImportFrom] = []
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Import) and any(
                a.name == "sglang" or a.name.startswith("sglang.") for a in node.names
            ):
                found.append(node)
            elif (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and (
                    node.module == "sglang" or (node.module or "").startswith("sglang.")
                )
            ):
                found.append(node)
    return found


def _check_import_node(node: ast.Import | ast.ImportFrom, root: Path) -> list[str]:
    errors: list[str] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == "sglang" or alias.name.startswith("sglang."):
                if _resolve_module_file(alias.name, root) is None:
                    errors.append(f"missing module {alias.name!r}")
    elif (
        isinstance(node, ast.ImportFrom)
        and node.level == 0
        and node.module is not None
        and (node.module == "sglang" or node.module.startswith("sglang."))
    ):
        mod = node.module
        mod_file = _resolve_module_file(mod, root)
        if mod_file is None:
            return [f"missing module {mod!r}"]
        exports, is_dynamic = _module_exports(mod_file)
        for alias in node.names:
            if alias.name == "*":
                continue
            if _resolve_module_file(f"{mod}.{alias.name}", root) is not None:
                continue
            if alias.name not in exports and not is_dynamic:
                errors.append(f"{mod} does not export {alias.name!r}")
    return errors


def check_sglang_imports(path: Path, root: Path = ROOT) -> list[str]:
    """Verify every ``sglang`` import in ``path`` resolves under ``root``."""
    tree = _tree(path)

    def walk_stmts(stmts: list[ast.stmt]) -> list[str]:
        errors: list[str] = []
        for node in stmts:
            if isinstance(node, ast.Try) and any(
                _is_import_error_handler(h) for h in node.handlers
            ):
                try_imports = _sglang_import_nodes(node.body)
                if try_imports:
                    try_errs = [
                        e for imp in try_imports for e in _check_import_node(imp, root)
                    ]
                    if not try_errs:
                        continue
                    fb_handlers = [
                        h for h in node.handlers if _is_import_error_handler(h)
                    ]
                    fb_imports = [
                        imp for h in fb_handlers for imp in _sglang_import_nodes(h.body)
                    ]
                    if not fb_imports:
                        # Optional version probe (except ImportError: return/None).
                        continue
                    fb_errs = [
                        e for imp in fb_imports for e in _check_import_node(imp, root)
                    ]
                    if not fb_errs:
                        continue
                    errors.append(
                        f"line {node.lineno}: all import branches failed "
                        f"(try: {try_errs}; fallback: {fb_errs})"
                    )
                    continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for err in _check_import_node(node, root):
                    errors.append(f"line {node.lineno}: {err}")
            else:
                for attr in ("body", "orelse", "finalbody"):
                    sub = getattr(node, attr, None)
                    if isinstance(sub, list):
                        errors.extend(walk_stmts(sub))
                if isinstance(node, ast.Try):
                    for handler in node.handlers:
                        errors.extend(walk_stmts(handler.body))
        return errors

    return walk_stmts(tree.body)


@lru_cache(maxsize=None)
def _provided(path: Path) -> frozenset[str]:
    """What a source file provides: definitions, assignment targets, imported names,
    class-scoped attributes ``C.attr``, parameters ``f(p)`` / ``C.f(p)``, and
    string literals ``"x"``."""
    names: set[str] = set()
    for node in ast.walk(_tree(path)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            if not isinstance(node, ast.ClassDef):
                params = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                names.update(f"{node.name}({p.arg})" for p in params)
            else:
                cls_name = node.name
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        names.add(f"{cls_name}.{item.name}")
                        args = (
                            item.args.posonlyargs
                            + item.args.args
                            + item.args.kwonlyargs
                        )
                        names.update(f"{cls_name}.{item.name}({a.arg})" for a in args)
                        for sub in ast.walk(item):
                            if isinstance(
                                sub, (ast.Assign, ast.AnnAssign, ast.AugAssign)
                            ):
                                targets = (
                                    sub.targets
                                    if isinstance(sub, ast.Assign)
                                    else [sub.target]
                                )
                                for tgt in targets:
                                    if (
                                        isinstance(tgt, ast.Attribute)
                                        and isinstance(tgt.value, ast.Name)
                                        and tgt.value.id in ("self", "cls")
                                    ):
                                        names.add(f"{cls_name}.{tgt.attr}")
                    elif isinstance(item, (ast.Assign, ast.AnnAssign)):
                        targets = (
                            item.targets
                            if isinstance(item, ast.Assign)
                            else [item.target]
                        )
                        for tgt in targets:
                            if isinstance(tgt, ast.Name):
                                names.add(f"{cls_name}.{tgt.id}")
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for t in ast.walk(target):
                    if isinstance(t, ast.Name):
                        names.add(t.id)
                    elif isinstance(t, ast.Attribute):
                        names.add(t.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.add(f'"{node.value}"')
    return frozenset(names)


def _declared(path: Path) -> dict:
    """The module's ``SGLANG_READS``, or {} without one."""
    for node in _tree(path).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SGLANG_READS" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    return {}


def check_declared_reads(path: Path, root: Path = ROOT) -> list[str]:
    """Verify every entry in ``path``'s ``SGLANG_READS`` exists under ``root``."""
    missing: list[str] = []
    for pattern, names in _declared(path).items():
        files = _files(pattern, root)
        if not files:
            missing.append(f"no file matches {pattern}")
            continue
        provided = frozenset().union(*map(_provided, files))
        missing.extend(f"{pattern}: {n}" for n in names if n not in provided)
    return missing


def _iter_package_files() -> list[Path]:
    out = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(PACKAGE.parent).as_posix()
        if any(rel.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
            continue
        out.append(path)
    return out


IMPORTERS = [p for p in _iter_package_files() if _sglang_import_nodes(_tree(p).body)]
READERS = [p for p in _iter_package_files() if _declared(p)]


def _id(path: Path) -> str:
    return str(path.relative_to(PACKAGE.parent))


@pytest.mark.parametrize("path", IMPORTERS, ids=_id)
def test_every_sglang_import_resolves(path: Path):
    errors = check_sglang_imports(path)
    assert not errors, (
        f"SGLang import contract failed for {_id(path)}:\n  " + "\n  ".join(errors)
    )


@pytest.mark.parametrize("path", READERS, ids=_id)
def test_sglang_provides_what_the_plugin_reads(path: Path):
    missing = check_declared_reads(path)
    assert not missing, (
        f"SGLang no longer provides what {_id(path)} reads; repair it and its "
        "SGLANG_READS:\n  " + "\n  ".join(missing)
    )
