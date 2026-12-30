# SPDX-License-Identifier: Apache-2.0
"""Unit tests for sgl_amd_mono.common.stamps SQTT wire-format encoders."""

from __future__ import annotations

import unittest

from sgl_amd_mono.common.stamps import (
    SQTT_BEGIN,
    SQTT_END,
    SQTT_POINT,
    SQTT_PUBLISH,
    SQTT_WAIT_BEGIN,
    SQTT_WAIT_END,
    sqtt_handoff_base,
    sqtt_stage_word,
)


def _decode_stage(word: int) -> tuple[int, int, int, int | None]:
    """Mirror projects/tracer/tracer/decode.py:payload() bit contract."""
    assert 0 <= word <= 0xFFFFFFFF
    assert word >> 24 == 0xA7 and word >> 20 != 0xA72
    version = (word >> 20) & 0xF
    kind = (word >> 18) & 0x3
    scope = (word >> 16) & 0x3
    lane = (word >> 10) & 0x3F
    stage = word & 0x3FF
    assert version == 1 and kind in (0, 1, 2) and scope in (0, 1) and stage != 0
    if scope == 0:
        assert lane == 0
    return stage, kind, scope, lane if scope else None


def _decode_handoff(word: int) -> tuple[int, int, int]:
    """Mirror projects/tracer/tracer/decode.py:decode_payload() bit contract."""
    assert word >> 20 == 0xA72
    role = (word >> 18) & 0x3
    edge = (word >> 12) & 0x3F
    instance = word & 0xFFF
    assert edge != 0 and role in (0, 1, 2)
    return edge, instance, role


class TestSqttEncoders(unittest.TestCase):
    def test_stage_word_matches_tracer_contract(self):
        """Stage payloads must decode identically under projects/tracer's amd-tracer/stages-v1 bit layout."""
        self.assertEqual(sqtt_stage_word(1, SQTT_POINT), 0xA7100001)
        self.assertEqual(sqtt_stage_word(17, SQTT_BEGIN), 0xA7140011)
        self.assertEqual(sqtt_stage_word(17, SQTT_END), 0xA7180011)
        self.assertEqual(sqtt_stage_word(1023, SQTT_BEGIN, lane=0), 0xA71503FF)
        self.assertEqual(sqtt_stage_word(42, SQTT_END, lane=63), 0xA719FC2A)

        for stage in (1, 17, 101, 1023):
            for kind in (SQTT_POINT, SQTT_BEGIN, SQTT_END):
                w = sqtt_stage_word(stage, kind)
                self.assertEqual(_decode_stage(w), (stage, kind, 0, None))
                wl = sqtt_stage_word(stage, kind, lane=7)
                self.assertEqual(_decode_stage(wl), (stage, kind, 1, 7))

    def test_stage_word_rejects_invalid_inputs(self):
        """Out-of-range fields or booleans must raise ValueError instead of silently colliding with other bitfields."""
        for bad_stage in (0, -1, 1024, True):
            with self.assertRaises(ValueError):
                sqtt_stage_word(bad_stage)
        for bad_kind in (-1, 3, True):
            with self.assertRaises(ValueError):
                sqtt_stage_word(1, bad_kind)
        for bad_lane in (-1, 64, True):
            with self.assertRaises(ValueError):
                sqtt_stage_word(1, SQTT_POINT, lane=bad_lane)

    def test_handoff_base_matches_tracer_contract(self):
        """Handoff payloads must decode identically under projects/tracer's 0xA72... contract."""
        self.assertEqual(sqtt_handoff_base(SQTT_WAIT_BEGIN, edge=1), 0xA7201000)
        self.assertEqual(sqtt_handoff_base(SQTT_PUBLISH, edge=1), 0xA7241000)
        self.assertEqual(sqtt_handoff_base(SQTT_WAIT_END, edge=1), 0xA7281000)
        for edge in (1, 7, 63):
            for role in (SQTT_WAIT_BEGIN, SQTT_PUBLISH, SQTT_WAIT_END):
                word = sqtt_handoff_base(role, edge=edge) | 0x3A5
                self.assertEqual(_decode_handoff(word), (edge, 0x3A5, role))

    def test_handoff_base_rejects_invalid_inputs(self):
        """Out-of-range roles/edges or booleans must raise ValueError rather than corrupting edge IDs."""
        for bad_role in (-1, 3, True):
            with self.assertRaises(ValueError):
                sqtt_handoff_base(bad_role)
        for bad_edge in (0, -1, 64, True):
            with self.assertRaises(ValueError):
                sqtt_handoff_base(SQTT_PUBLISH, edge=bad_edge)


if __name__ == "__main__":
    unittest.main()
