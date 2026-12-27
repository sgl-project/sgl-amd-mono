# SPDX-License-Identifier: Apache-2.0
"""The contract between SGLang and standalone operators. Plain Python, no device imports.

SGLang prepares an operator once and calls the handle it gets back. It never imports a
kernel module, so a kernel can be replaced, merged or deleted without an SGLang change.
"""

from bisect import bisect_left
from operator import attrgetter
from pathlib import Path
from typing import Any, NamedTuple

# (major, minor). A changed or removed meaning raises the major, an addition the minor.
API = (3, 0)
ISAS = frozenset({"gfx950"})  # what every operator is built for


def register() -> None:
    """The plugin entry point (``pyproject.toml``): offer each ``<model>/ops/<op>.py`` to
    SGLang as ``<model>.<op>``. The file is imported when SGLang first asks for it."""
    try:
        from sglang.kernels.plugin_kernels.amd import operators
    except ImportError:  # SGLang before sgl-project/sglang#61095
        return
    for path in sorted(Path(__file__).parents[1].glob("*/ops/*.py")):
        model, op = path.parts[-3], path.stem
        operators.register(
            name=f"{model}.{op}",
            path=f"sgl_amd_mono.{model}.ops.{op}:prepare",
            devices=ISAS,
            api_version=API,
        )


class Prepared:
    """An operator bound to its packed weights, returned by its module's ``prepare``.

    ``prepare(weights)`` returns this handle, or a string saying why it cannot
    serve. When it refuses, it has not changed the weights.
    """

    def blocker(self, *args, **kwargs) -> str | None:
        """Why this call cannot run, or ``None``. Same arguments as the call; reads
        shapes, dtypes and strides only."""
        raise NotImplementedError

    def warm_up(self) -> None:
        """Compile every kernel the handle can pick, before any graph capture."""
        raise NotImplementedError

    def reload(self, *weights) -> None:
        """Repack new weights into the same storage, so captured graphs stay valid."""
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        """Run the operator. Raises where ``blocker`` gives a reason."""
        raise NotImplementedError


class Rows(NamedTuple):
    """Rows ``first..last`` (inclusive), the kernel configuration that serves them,
    and the measurement or constraint that chose it."""

    first: int
    last: int
    config: Any
    source: str


def lookup(table: tuple[Rows, ...], rows: int) -> Rows | None:
    i = bisect_left(table, rows, key=attrgetter("last"))
    return table[i] if i < len(table) and table[i].first <= rows else None


def gap(table: tuple[Rows, ...], max_rows: int) -> str | None:
    """The first row up to ``max_rows`` that no entry, or more than one, serves."""
    expected = 1
    for entry in table:
        if expected > max_rows:
            break
        if entry.last < entry.first or entry.first < expected:
            return f"rows overlap at {entry.first}"
        if entry.first > expected:
            return f"rows {expected}..{entry.first - 1} have no kernel"
        expected = entry.last + 1
    return None if expected > max_rows else f"rows from {expected} have no kernel"
