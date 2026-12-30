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


@pytest.mark.parametrize("step", ["allocate", "map"])
@pytest.mark.parametrize("failing", [1, 3])
def test_failed_sharing_raises_on_every_rank_and_frees_it_all(
    monkeypatch, step, failing
):
    import torch
    import torch.distributed as dist

    # Rank 1 runs here and shares two buffers. Its second allocation or its third
    # mapping fails, or rank 3 reports that one of its own did.
    base, failed_here = 4096, failing == 1
    steps, allocated = ["allocate", "handles", "map"], []

    def exchange(obj, rank, group):
        now = steps.pop(0)
        if now == "handles":
            return [[b"%d%d" % (peer, i) for i in range(2)] for peer in range(4)]
        assert (obj is not None) == (now == step and failed_here)
        return [None] * failing + ["out of memory" if now == step else None]

    def allocate(size):
        if step == "allocate" and failed_here and allocated:
            raise RuntimeError("out of memory")
        allocated.append(size)
        return len(allocated) * base, b"own"

    def open_mem_handle(raw):
        if step == "map" and failed_here and raw == b"20":
            raise RuntimeError("out of memory")
        return (10 + int(raw)) * base

    hip = Mock()
    monkeypatch.setattr(peer, "exchange", exchange)
    monkeypatch.setattr(peer, "allocate_shared_buffer_and_handle", allocate)
    monkeypatch.setattr(peer, "open_mem_handle", open_mem_handle)
    monkeypatch.setattr(peer, "load_hip_runtime", lambda: hip)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(dist, "barrier", hip.barrier)
    with pytest.raises(RuntimeError, match="out of memory"):
        peer.share(1, "gloo", 64, guarded=[64])

    if step == "allocate":
        closed, freed = [], [1] if failed_here else [1, 2]
    else:
        # Handles 00 and 01, then 20 and 21, then 30 and 31.
        closed = [10, 11] if failed_here else [10, 11, 30, 31, 40, 41]
        freed = [1, 2]
    calls = [(c[0], c.args[0].value // base) for c in hip.mock_calls if c.args]
    assert calls == [("hipIpcCloseMemHandle", n) for n in closed] + [
        ("hipFree", n) for n in freed
    ]
    if step == "map":  # the peers close before this rank frees
        assert hip.mock_calls[len(closed)] == call.barrier(group="gloo")
