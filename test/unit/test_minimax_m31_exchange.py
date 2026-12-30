# SPDX-License-Identifier: Apache-2.0
"""A failed or unfinished copy between GPUs is never read or overwritten."""

from unittest.mock import Mock, call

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


def test_guarded_tables_preserve_base_and_close_peers_before_owner(monkeypatch):
    import torch
    import torch.distributed as dist

    hip = Mock()
    hip.hipIpcCloseMemHandle.return_value = 0
    hip.hipFree.return_value = 0
    monkeypatch.setattr(peer, "load_hip_runtime", lambda: hip)
    monkeypatch.setattr(torch.cuda, "synchronize", hip.wait)
    monkeypatch.setattr(dist, "barrier", hip.barrier)
    guarded = [n * 4096 + peer.PREFIX for n in range(1, 5)]
    raw = [n * 4096 for n in range(5, 9)]
    graph = {b"capture": 100}
    for _ in range(2):
        peer.release(1, "gloo", "cuda:1", raw, guarded=(guarded,), borrowed=graph)
    assert not guarded and not raw and not graph
    assert hip.mock_calls == [
        call.wait("cuda:1"),
        call.barrier(group="gloo"),
        call.hipIpcCloseMemHandle(100),
        *(call.hipIpcCloseMemHandle(n * 4096) for n in (5, 7, 8, 1, 3, 4)),
        call.barrier(group="gloo"),
        call.hipFree(6 * 4096),
        call.hipFree(2 * 4096),
    ]


@pytest.mark.parametrize("failing", [1, 3])
def test_failed_mapping_raises_on_every_rank_and_closes_the_rest(monkeypatch, failing):
    handles, base = [b"0", b"1", b"2", b"3"], 4096
    errors = [None] * 4
    errors[failing] = "hipIpcOpenMemHandle failed: 1"

    def exchange(obj, rank, group):
        # the handles first, then the outcome. Rank 1 runs here.
        if isinstance(obj, bytes):
            return handles
        assert (obj is not None) == (failing == 1)
        return errors

    def open_mem_handle(raw):
        if failing == 1 and raw == b"3":
            raise RuntimeError(errors[1])
        return (int(raw) + 1) * base

    hip = Mock()
    monkeypatch.setattr(peer, "exchange", exchange)
    monkeypatch.setattr(peer, "open_mem_handle", open_mem_handle)
    monkeypatch.setattr(peer, "load_hip_runtime", lambda: hip)
    with pytest.raises(RuntimeError, match="hipIpcOpenMemHandle failed"):
        peer.share((2 * base + peer.PREFIX, b"1"), 1, "gloo", peer.PREFIX)
    closed = [c.args[0].value for c in hip.hipIpcCloseMemHandle.call_args_list]
    assert closed == [base, 3 * base] + ([] if failing == 1 else [4 * base])
