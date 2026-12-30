# SPDX-License-Identifier: Apache-2.0
"""Prepare an operator, or refuse, and log which ones run."""

from __future__ import annotations

import functools
import logging

logger = logging.getLogger(__name__)


@functools.cache
def _log_once(message: str) -> None:
    """Every layer prepares the same operators."""
    logger.info(message)


def _name(factory) -> str:
    """Every factory is called ``prepare``: its module names the operator."""
    return factory.__module__.rsplit(".", 1)[-1]


def prepare(factory, /, *args, **kwargs):
    """Reject an unavailable packed layout before serving its first request."""
    op = factory(*args, **kwargs)
    if isinstance(op, str):
        raise ValueError(f"{_name(factory)}: {op}")
    _log_once(f"M3.1 {_name(factory)}: active")
    return op


def optional(factory, /, *args, **kwargs):
    """An optional fusion may decline while the ordinary layout is intact."""
    op = factory(*args, **kwargs)
    if isinstance(op, str):
        _log_once(f"M3.1 {_name(factory)}: off, {op}")
        return None
    _log_once(f"M3.1 {_name(factory)}: active")
    return op
