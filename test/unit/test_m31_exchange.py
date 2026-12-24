# SPDX-License-Identifier: Apache-2.0
"""A deferred or failed SDMA copy must never be consumed or overwritten."""

from unittest.mock import Mock

import pytest

pytest.importorskip("flydsl")
from sgl_amd_mono.minimax_m31.ops.comm.sdma_push_ranks4 import transport


def test_slot_reuse_waits_for_zero_signal():
    wait = Mock(side_effect=[1, 2, 1, 0])
    transport._wait_for_copy(wait, object())
    assert wait.call_count == 4


def test_negative_signal_rejects_slot_reuse():
    with pytest.raises(RuntimeError, match="copy failed"):
        transport._wait_for_copy(Mock(return_value=-1), object())


def test_no_unbounded_wait_for_host_copy(monkeypatch):
    monkeypatch.setattr(transport.time, "monotonic", Mock(side_effect=[1.0, 3.51]))
    with pytest.raises(TimeoutError, match="SDMA ring slot"):
        transport._wait_for_copy(Mock(return_value=1), object())
