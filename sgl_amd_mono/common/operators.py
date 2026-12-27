# SPDX-License-Identifier: Apache-2.0
"""The contract between SGLang and standalone operators. Plain Python, no device imports.

SGLang prepares an operator once and calls the handle it gets back. It never imports a
kernel module, so a kernel can be replaced, merged or deleted without an SGLang change.
"""

from bisect import bisect_left
from operator import attrgetter
from typing import Any, NamedTuple, Protocol

# A breaking change bumps the major version. Additions bump the minor.
API = (3, 0)


class Prepared(Protocol):
    """One local operator. A factory may return a reason only before any writes."""

    def blocker(self, *args, **kwargs) -> str | None:
        """Check call metadata without launching or reading device data."""
        ...

    def warm_up(self) -> None:
        """Compile the handle's variants before graph capture."""
        ...

    def __call__(self, *args, **kwargs):
        """Run the operation. Failures after preparation propagate."""
        ...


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
        if entry.last < entry.first or entry.first < expected:
            return f"rows overlap at {entry.first}"
        if expected > max_rows:
            break
        if entry.first > expected:
            return f"rows {expected}..{entry.first - 1} have no kernel"
        expected = entry.last + 1
    return None if expected > max_rows else f"rows from {expected} have no kernel"
