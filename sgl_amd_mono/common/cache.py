# SPDX-License-Identifier: Apache-2.0
"""Shared FlyDSL runtime cache helpers."""

from __future__ import annotations

import os
from pathlib import Path


def ensure_writable_flydsl_cache() -> None:
    """Point FlyDSL at a writable cache (AITER sets a read-only one)."""
    cur = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cur and os.access(cur, os.W_OK):
        return
    path = Path.home() / ".flydsl" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)
