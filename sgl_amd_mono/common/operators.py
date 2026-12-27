# SPDX-License-Identifier: Apache-2.0
"""The contract between SGLang and standalone operators. Plain Python, no device imports.

SGLang prepares an operator once and calls the handle it gets back. It never imports a
kernel module, so a kernel can be replaced, merged or deleted without an SGLang change.
"""

from bisect import bisect_left
from operator import attrgetter
from typing import Any, NamedTuple

# (major, minor). A changed or removed meaning raises the major, an addition the minor.
API = (3, 0)


def api_blocker(needed: tuple[int, int], built: tuple[int, int] = API) -> str | None:
    """Why a caller written for ``needed`` cannot use this package, or ``None``."""
    if built[0] == needed[0] and built[1] >= needed[1]:
        return None
    return f"needs operator API {needed[0]}.{needed[1]}+, got {built[0]}.{built[1]}"


class Prepared:
    """An operator bound to its packed weights, returned by a ``prepare_<op>``.

    ``prepare_<op>(weights)`` returns this handle, or a string saying why it cannot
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
