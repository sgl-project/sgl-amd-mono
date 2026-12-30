# SPDX-License-Identifier: Apache-2.0
"""A failed or unfinished copy between GPUs is never read or overwritten."""

from unittest.mock import Mock

import pytest

pytest.importorskip("flydsl")
from sgl_amd_mono.minimax_m31.ops import peer, prefill_exchange


def test_slot_reuse_waits_for_zero_signal():
    wait = Mock(side_effect=[1, 2, 1, 0])
    prefill_exchange._wait_for_copy(wait, object())
    assert wait.call_count == 4


@pytest.mark.parametrize("phase,signals", [("data", [-1]), ("flag", [0, -1])])
def test_negative_signal_rejects_slot_reuse(phase, signals):
    slot = object.__new__(prefill_exchange._Slot)
    slot.trigger = object()
    slot.done, slot.fdone = {2: object()}, {2: object()}
    slot.region, slot.seq, slot.used = 7, 33, [2]
    with pytest.raises(
        RuntimeError, match=f"rank 1 to 2, {phase}, region 7, sequence 33"
    ):
        slot.wait(Mock(side_effect=signals), 1)


def test_no_unbounded_wait_for_host_copy(monkeypatch):
    monkeypatch.setattr(
        prefill_exchange.time, "monotonic", Mock(side_effect=[1.0, 3.51])
    )
    with pytest.raises(TimeoutError, match="SDMA ring slot"):
        prefill_exchange._wait_for_copy(Mock(return_value=1), object())


def test_copy_deadline_starts_when_stream_releases_trigger(monkeypatch):
    data, trigger = object(), object()
    clock = Mock(side_effect=[0.0, 4.0, 5.0, 7.51])
    monkeypatch.setattr(prefill_exchange.time, "monotonic", clock)
    # Two slow reads before issue. Once issued the copy itself is stuck.
    wait = Mock(side_effect=[1, 1, 1, 1, 1, 0, 1])
    with pytest.raises(TimeoutError, match="ring slot.*2.5"):
        prefill_exchange._wait_for_copy(wait, data, trigger)
    assert [c.args[0] for c in wait.call_args_list] == [data, trigger] * 3 + [data]


def test_stream_must_eventually_release_trigger(monkeypatch):
    monkeypatch.setattr(
        prefill_exchange.time, "monotonic", Mock(side_effect=[0.0, 30.01])
    )
    with pytest.raises(TimeoutError, match="stream trigger"):
        prefill_exchange._wait_for_copy(Mock(return_value=1), object(), object())


@pytest.mark.parametrize("step", ["allocate", "map"])
@pytest.mark.parametrize("failing", [1, 3])
def test_failed_sharing_raises_on_every_rank(monkeypatch, step, failing):
    """Rank 1 runs here. It, or rank 3, can't allocate or can't map."""
    import torch

    failed_here, steps = failing == 1, ["allocate", "handles", "map"]

    def exchange(obj, rank, group):
        now = steps.pop(0)
        if now == "handles":
            return [[b"handle"]] * 4
        assert (obj is not None) == (now == step and failed_here)
        return [None] * failing + ["out of memory" if now == step else None]

    def call(name):
        def run(*args, **kwargs):
            if step == name and failed_here:
                raise RuntimeError("out of memory")
            return 4096

        return run

    monkeypatch.setattr(peer, "exchange", exchange)
    monkeypatch.setattr(peer, "allocate", call("allocate"))
    monkeypatch.setattr(peer, "open_handle", call("map"))
    monkeypatch.setattr(peer, "export_handle", lambda ptr: b"handle")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    with pytest.raises(RuntimeError, match="out of memory"):
        peer.share(1, "gloo", 64)
