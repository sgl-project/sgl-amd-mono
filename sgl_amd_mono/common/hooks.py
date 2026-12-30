# SPDX-License-Identifier: Apache-2.0
"""Pure-Python accessors for the repository's shared debug and test hooks.

Kept free of ``torch``, ``flydsl``, and ``aiter`` imports so host specs, CPU
tests, and non-FlyDSL runners (such as TLX) share one parser without pulling in
device toolchains.
"""

from __future__ import annotations

import os

CHECK_ENV = "SGLANG_AMD_MONO_CHECK"
FAULT_INJECT_ENV = "SGLANG_AMD_MONO_FAULT_INJECT"
TIMELINE_ENV = "SGLANG_AMD_MONO_TIMELINE"

CLOCK_HZ = 100_000_000  # constant 100 MHz realtime clock
TICK_SHIFT = 8  # waits compare 32-bit time in 2**TICK_SHIFT ticks (2.56 us)
MAX_DEADLINE_TICKS = (1 << 31 << TICK_SHIFT) - 1


def check_enabled() -> bool:
    """Return whether check mode (``SGLANG_AMD_MONO_CHECK=1``) is enabled."""
    return os.environ.get(CHECK_ENV) == "1"


def timeline_enabled() -> bool:
    """Return whether timeline builds (``SGLANG_AMD_MONO_TIMELINE=1``) are enabled."""
    return os.environ.get(TIMELINE_ENV) == "1"


def parse_fault_injection() -> tuple[int, int, int] | None:
    """Parse ``SGLANG_AMD_MONO_FAULT_INJECT`` (``rank:site[:after]``) -> ``(rank, site, after)``."""
    spec = os.environ.get(FAULT_INJECT_ENV, "")
    if not spec:
        return None
    rank_s, site_s, after_s = (spec.split(":") + ["0", "0"])[:3]
    return int(rank_s), int(site_s or 0), int(after_s or 0)


def fault_injection(rank: int) -> tuple[int, int] | None:
    """Return ``(site, after)`` if ``SGLANG_AMD_MONO_FAULT_INJECT`` targets ``rank``, else None."""
    parsed = parse_fault_injection()
    if parsed is None or parsed[0] != rank:
        return None
    return parsed[1], parsed[2]


def deadline_ticks(seconds: float) -> int:
    """Convert a wait deadline in seconds to 100 MHz ticks, rejecting 32-bit wrap."""
    ticks = int(seconds * CLOCK_HZ)
    if ticks > MAX_DEADLINE_TICKS:
        raise ValueError(
            f"a {seconds} s wait deadline does not fit the wait's 32-bit check; "
            f"use at most {MAX_DEADLINE_TICKS // CLOCK_HZ} s"
        )
    return ticks
