#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pre-commit lint enforcing sgl-amd-mono packaging, layout, ISA, and code hygiene.

Rules live in ``check_pyproject`` / ``scan_file`` (see ``_RULE_HELP``). Legacy
violations are pinned in ``scripts/lint/hygiene_baseline.json`` as a shrink-only
ratchet: new violations fail lint, and stale entries must be removed.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterator, Set
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = REPO_ROOT / "sgl_amd_mono"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
BASELINE_PATH = Path(__file__).resolve().with_name("hygiene_baseline.json")

EXCLUDED_PREFIXES = ("sgl_amd_mono/muse_spark/muse_tlx/kernels/",)
SUBSTRING_ISA_LITERALS = frozenset({"gfx95", "gfx12", "gfx125", "gfx94", "gfx90"})
HEAVY_CONFIG_IMPORTS = frozenset({"torch", "flydsl", "aiter", "triton", "sglang"})
ISA_DIRS = frozenset({"gfx942", "gfx950", "gfx1250"})
# What a file in each part of a model package may not import from that package
WHOLE_LAYER = ISA_DIRS | {"spec", "check"}
FORWARD_PARTS = frozenset({"ops", "serving"})
BANNED_PARTS = {
    "ops": WHOLE_LAYER | {"serving"},
    "serving": WHOLE_LAYER,
    **dict.fromkeys(WHOLE_LAYER, FORWARD_PARTS),
}


def _is_excluded(rel: str) -> bool:
    return any(rel.startswith(prefix) for prefix in EXCLUDED_PREFIXES)


def _iter_python_files(pkg_dir: Path, repo_root: Path) -> list[tuple[str, Path]]:
    files = []
    for path in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(repo_root).as_posix()
        if _is_excluded(rel):
            continue
        files.append((rel, path))
    return files


def check_pyproject(pyproject_path: Path = PYPROJECT_PATH) -> list[str]:
    """Ensure ``[project].dependencies`` in ``pyproject.toml`` is empty."""
    text = pyproject_path.read_text(encoding="utf-8")
    if tomllib is not None:
        data = tomllib.loads(text)
        deps = data.get("project", {}).get("dependencies", [])
    else:  # pragma: no cover - Python 3.10 fallback
        match = re.search(r"(?ms)^\[project\].*?^dependencies\s*=\s*(\[[^\]]*\])", text)
        deps = ast.literal_eval(match.group(1)) if match else []
    if deps:
        return [
            f"PYPROJECT_DEPS {pyproject_path.name}: dependencies={deps!r} must be [] "
            "(torch, aiter, and flydsl come from SGLang's ROCm image; see AGENTS.md)"
        ]
    return []


def _imports(tree: ast.Module, package: list[str]) -> Iterator[tuple[int, list[str]]]:
    """Yield the line and dotted parts of each absolute or relative import."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name.split(".")
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) + 1 - node.level] if node.level else []
            base += node.module.split(".") if node.module else []
            for alias in node.names:
                yield node.lineno, [*base, alias.name]


def _crosses_parts(name: list[str], parts: tuple[str, ...], models: Set[str]) -> bool:
    """Whether a file at ``<pkg>/<model>/<part>...`` may not import ``name``."""
    package, model, part = parts[0], parts[1], Path(parts[2]).stem
    if part == "ops" and name[0] == "sglang":
        return True
    if name[0] != package or len(name) < 2:
        return False
    if name[1] != model:
        return name[1] in models and not {part, *name[2:3]}.isdisjoint(FORWARD_PARTS)
    return len(name) > 2 and name[2] in BANNED_PARTS.get(part, ())


def _is_silent_body(body: list[ast.stmt]) -> bool:
    if len(body) != 1:
        return False
    stmt = body[0]
    if isinstance(stmt, ast.Pass):
        return True
    if (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
    ):
        return True
    if isinstance(stmt, ast.Return) and (
        stmt.value is None
        or (isinstance(stmt.value, ast.Constant) and stmt.value.value is None)
    ):
        return True
    return False


def scan_file(
    source: str, rel: str, models: Set[str] = frozenset()
) -> dict[str, list[int]]:
    """Return ``rule -> [linenos]`` for a single source file. ``models`` are the
    package's model directories."""
    findings: dict[str, list[int]] = defaultdict(list)

    first_lines = source.splitlines()[:3]
    if not any("SPDX-License-Identifier:" in ln for ln in first_lines):
        findings["missing_spdx"].append(1)

    tree = ast.parse(source, filename=rel)
    parts = Path(rel).parts

    if Path(rel).name == "__init__.py" and rel != "sgl_amd_mono/__init__.py":
        for idx, stmt in enumerate(tree.body):
            is_docstring = (
                idx == 0
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            )
            if not is_docstring:
                findings["non_empty_init"].append(stmt.lineno)
                break

    if Path(rel).name == "config.py":
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(
                    alias.name.split(".")[0] in HEAVY_CONFIG_IMPORTS
                    for alias in node.names
                ):
                    findings["heavy_config_import"].append(node.lineno)
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in HEAVY_CONFIG_IMPORTS:
                    findings["heavy_config_import"].append(node.lineno)

    may_hold_kernels = (
        parts[1:2] == ("common",) or parts[2:3] == ("ops",) or ISA_DIRS & set(parts)
    )
    if not may_hold_kernels:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for decorator in node.decorator_list:
                    target = (
                        decorator.func if isinstance(decorator, ast.Call) else decorator
                    )
                    if (
                        isinstance(target, ast.Attribute)
                        and target.attr == "kernel"
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "flyc"
                    ):
                        findings["flydsl_kernel_outside_isa"].append(node.lineno)

    if len(parts) > 2:
        for lineno, name in _imports(tree, list(parts[:-1])):
            if _crosses_parts(name, parts, models):
                findings["model_part_import"].append(lineno)

    own_isa = ISA_DIRS & set(parts)
    if own_isa:
        other_dirs = ISA_DIRS - own_isa
        other_consts = {isa.upper() for isa in other_dirs}

        def names_other_isa(dotted: str) -> bool:
            return not other_dirs.isdisjoint(dotted.split("."))

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if names_other_isa(node.module or "") or any(
                    a.name in other_consts or names_other_isa(a.name)
                    for a in node.names
                ):
                    findings["isa_isolation"].append(node.lineno)
            elif isinstance(node, ast.Import):
                if any(names_other_isa(a.name) for a in node.names):
                    findings["isa_isolation"].append(node.lineno)

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value in SUBSTRING_ISA_LITERALS
        ):
            findings["substring_isa"].append(node.lineno)
        elif isinstance(node, ast.ExceptHandler):
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name)
                and node.type.id in ("Exception", "BaseException")
            )
            if is_broad and _is_silent_body(node.body):
                findings["silent_broad_except"].append(node.lineno)
        elif isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            for idx, stmt in enumerate(node.body):
                if (
                    idx > 0
                    and isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                    and not isinstance(node.body[idx - 1], (ast.Assign, ast.AnnAssign))
                ):
                    findings["dead_string_stmt"].append(stmt.lineno)

    return findings


def scan_repo(
    pkg_dir: Path = PKG_DIR, repo_root: Path = REPO_ROOT
) -> dict[str, dict[str, list[int]]]:
    """Return ``rule -> {rel_path: [linenos]}`` across ``pkg_dir``."""
    results: dict[str, dict[str, list[int]]] = defaultdict(dict)
    models = {p.name for p in pkg_dir.iterdir() if p.is_dir()} - {"common"}
    for rel, path in _iter_python_files(pkg_dir, repo_root):
        source = path.read_text(encoding="utf-8")
        for rule, linenos in scan_file(source, rel, models).items():
            if linenos:
                results[rule][rel] = sorted(set(linenos))
    return results


_RULE_HELP = {
    "missing_spdx": "add `# SPDX-License-Identifier: Apache-2.0` at the top of the file",
    "isa_isolation": (
        "do not import another ISA's directory or constant from an ISA directory, "
        "e.g. gfx1250/GFX1250 from gfx950/ (AGENTS.md)"
    ),
    "model_part_import": (
        "`ops/` and `serving/` do not import `<isa>/`, `spec.py`, `check.py` or another "
        "model, nor do those import them; `ops/` imports neither `serving/` nor `sglang`"
    ),
    "substring_isa": "use exact ISA checks (`== 'gfx950'`, `== 'gfx1250'`), not substrings",
    "silent_broad_except": "do not swallow errors in broad `except Exception: pass/return None`",
    "dead_string_stmt": "remove duplicate docstring or stray string-literal statement",
    "non_empty_init": (
        "keep non-root `__init__.py` SPDX + docstring only; put constants/helpers "
        "in `config.py` or a submodule"
    ),
    "heavy_config_import": (
        "keep `config.py` pure Python (no torch/flydsl/aiter/triton/sglang imports)"
    ),
    "flydsl_kernel_outside_isa": (
        "place `@flyc.kernel` definitions under `<model>/<isa>/` "
        "(`gfx942/`, `gfx950/` or `gfx1250/`) or `<model>/ops/`"
    ),
}


def check_against_baseline(
    pkg_dir: Path = PKG_DIR,
    repo_root: Path = REPO_ROOT,
    pyproject_path: Path = PYPROJECT_PATH,
    baseline_path: Path = BASELINE_PATH,
) -> list[str]:
    """Run all checks and compare file-level debt against ``baseline_path``."""
    errors = check_pyproject(pyproject_path)
    baseline: dict[str, dict[str, int]] = json.loads(
        baseline_path.read_text(encoding="utf-8")
    )
    found = scan_repo(pkg_dir, repo_root)

    for rule, file_map in sorted(found.items()):
        allowed_counts = baseline.get(rule, {})
        help_msg = _RULE_HELP[rule]
        for rel, linenos in sorted(file_map.items()):
            budget = allowed_counts.get(rel, 0)
            if len(linenos) > budget:
                lines = ",".join(str(n) for n in linenos)
                errors.append(
                    f"NEW {rule.upper()} {rel}:{lines} "
                    f"(found {len(linenos)}, baseline allows {budget}; {help_msg})"
                )

    for rule, allowed_counts in sorted(baseline.items()):
        current_map = found.get(rule, {})
        for rel, budget in sorted(allowed_counts.items()):
            actual = len(current_map.get(rel, ()))
            if actual < budget:
                errors.append(
                    f"STALE BASELINE ({rule}) {rel}: baseline={budget}, actual={actual} "
                    f"(shrink or remove in {baseline_path.name})"
                )

    return errors


def dump_baseline(
    pkg_dir: Path = PKG_DIR, repo_root: Path = REPO_ROOT
) -> dict[str, dict[str, int]]:
    found = scan_repo(pkg_dir, repo_root)
    return {
        rule: {rel: len(lines) for rel, lines in sorted(file_map.items())}
        for rule, file_map in sorted(found.items())
    }


def main(argv: list[str]) -> int:
    if argv == ["--dump-baseline"]:
        print(json.dumps(dump_baseline(), indent=2, sort_keys=True))
        return 0
    if argv:
        print(f"Usage: {Path(__file__).name} [--dump-baseline]", file=sys.stderr)
        return 2

    errors = check_against_baseline()
    if errors:
        print("Repository hygiene check failed:")
        for err in errors:
            print(f"  {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
