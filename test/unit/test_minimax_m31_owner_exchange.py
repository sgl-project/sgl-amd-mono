# SPDX-License-Identifier: Apache-2.0
"""Collective graph resets must preserve sticky IPC failure flags."""

from unittest.mock import Mock, call

import pytest

pytest.importorskip("flydsl")
from sgl_amd_mono.minimax_m31.ops import draft_walk_kernel
from sgl_amd_mono.minimax_m31.ops.draft_walk import MarkovTP4Walker


def test_reset_is_collective_and_excludes_failure_record(monkeypatch):
    events = Mock()
    obj = object.__new__(MarkovTP4Walker)
    obj.rank, obj.device, obj.group, obj.closed = 2, "cuda:2", "tp4", False
    obj.counter = events.counter
    obj.flags = [1024, 2048, 3072, 4096]

    def view(pointer, device):
        attrs = pointer.__cuda_array_interface__
        assert attrs["shape"] == (draft_walk_kernel.FLAG_BYTES,)
        assert attrs["data"][0] == 3072
        return events.flags

    monkeypatch.setattr(draft_walk_kernel.torch, "as_tensor", view)
    monkeypatch.setattr(draft_walk_kernel.torch.cuda, "synchronize", events.sync)
    monkeypatch.setattr(draft_walk_kernel.dist, "barrier", events.barrier)
    obj.reset_after_capture()
    assert events.mock_calls == [
        call.sync("cuda:2"),
        call.barrier(group="tp4"),
        call.counter.zero_(),
        call.flags.zero_(),
        call.sync("cuda:2"),
        call.barrier(group="tp4"),
    ]
    obj.closed = True
    with pytest.raises(RuntimeError, match="closed"):
        obj.reset_after_capture()
