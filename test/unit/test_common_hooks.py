# SPDX-License-Identifier: Apache-2.0
"""Unit tests for sgl_amd_mono.common.hooks."""

from __future__ import annotations

import os
import unittest

from sgl_amd_mono.common.hooks import (
    CHECK_ENV,
    CLOCK_HZ,
    FAULT_INJECT_ENV,
    MAX_DEADLINE_TICKS,
    TIMELINE_ENV,
    check_enabled,
    deadline_ticks,
    fault_injection,
    parse_fault_injection,
    timeline_enabled,
)


class TestCommonHooks(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = {
            k: os.environ.pop(k, None)
            for k in (CHECK_ENV, FAULT_INJECT_ENV, TIMELINE_ENV)
        }

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_check_and_timeline_require_exact_one(self):
        """Non-'1' values such as '0' or 'true' must not silently activate check or timeline mode."""
        self.assertFalse(check_enabled())
        self.assertFalse(timeline_enabled())
        for val, want in (("0", False), ("true", False), ("", False), ("1", True)):
            os.environ[CHECK_ENV] = val
            os.environ[TIMELINE_ENV] = val
            self.assertEqual(check_enabled(), want)
            self.assertEqual(timeline_enabled(), want)

    def test_parse_and_filter_fault_injection_by_rank(self):
        """Optional ``after`` defaults to 0 and only the targeted rank receives the fault."""
        self.assertIsNone(parse_fault_injection())
        self.assertIsNone(fault_injection(0))

        cases = (
            ("2:5", (2, 5, 0)),
            ("2:5:10", (2, 5, 10)),
            ("0:1:", (0, 1, 0)),
            ("3::4", (3, 0, 4)),
        )
        for raw, expected in cases:
            os.environ[FAULT_INJECT_ENV] = raw
            self.assertEqual(parse_fault_injection(), expected)
            rank, site, after = expected
            self.assertEqual(fault_injection(rank), (site, after))
            self.assertIsNone(fault_injection(rank + 1))

    def test_deadline_ticks_bounds_32bit_shifted_check(self):
        """Deadlines that would wrap the device's 32-bit shifted wait check must raise ValueError."""
        max_seconds = MAX_DEADLINE_TICKS // CLOCK_HZ
        self.assertEqual(deadline_ticks(5.0), 500_000_000)
        self.assertLessEqual(deadline_ticks(float(max_seconds)), MAX_DEADLINE_TICKS)
        with self.assertRaises(ValueError):
            deadline_ticks(float(max_seconds + 1))


if __name__ == "__main__":
    unittest.main()
