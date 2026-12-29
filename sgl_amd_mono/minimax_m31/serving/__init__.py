# SPDX-License-Identifier: Apache-2.0
"""MiniMax operator preparation. Only the selected model imports these factories."""

from __future__ import annotations


def prepare(factory, /, *args, **kwargs):
    """Reject an unavailable packed layout before serving its first request."""
    op = factory(*args, **kwargs)
    if isinstance(op, str):
        raise ValueError(f"{factory.__module__}: {op}")
    return op


def optional(factory, /, *args, **kwargs):
    """An optional fusion may decline while the ordinary layout is intact."""
    op = factory(*args, **kwargs)
    return None if isinstance(op, str) else op
