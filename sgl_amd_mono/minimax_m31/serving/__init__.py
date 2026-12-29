# SPDX-License-Identifier: Apache-2.0
"""MiniMax operator preparation. Only the selected model imports these factories."""

from __future__ import annotations

import functools
import logging

logger = logging.getLogger(__name__)


@functools.cache
def _log_once(message: str) -> None:
    """Every layer prepares the same operators."""
    logger.info(message)


def prepare(factory, /, *args, **kwargs):
    """Reject an unavailable packed layout before serving its first request."""
    op = factory(*args, **kwargs)
    if isinstance(op, str):
        raise ValueError(f"{factory.__name__}: {op}")
    _log_once(f"M3.1 {factory.__name__}: active")
    return op


def optional(factory, /, *args, **kwargs):
    """An optional fusion may decline while the ordinary layout is intact."""
    op = factory(*args, **kwargs)
    if isinstance(op, str):
        _log_once(f"M3.1 {factory.__name__}: off, {op}")
        return None
    _log_once(f"M3.1 {factory.__name__}: active")
    return op
