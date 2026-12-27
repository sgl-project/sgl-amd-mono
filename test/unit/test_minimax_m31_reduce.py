# SPDX-License-Identifier: Apache-2.0
"""Collective guard layout, unsupported shapes and IPC teardown order."""

from unittest.mock import Mock, call

import pytest

from sgl_amd_mono.minimax_m31.ops.comm import reduce_residual as ar
from sgl_amd_mono.minimax_m31.ops.common import hip_runtime, peers


@pytest.mark.parametrize(
    "ranks,hidden,expected", [(2, 6144, "4 ranks"), (4, 3072, "6144")]
)
def test_unsupported_shape(ranks, hidden, expected):
    assert expected in ar.unsupported_reason(ranks, hidden)


def test_guarded_tables_preserve_base_and_close_peers_before_owner(monkeypatch):
    import torch
    import torch.distributed as dist

    hip = Mock()
    hip.hipIpcCloseMemHandle.return_value = 0
    hip.hipFree.return_value = 0
    monkeypatch.setattr(hip_runtime, "load_hip_runtime", lambda: hip)
    monkeypatch.setattr(torch.cuda, "synchronize", hip.wait)
    monkeypatch.setattr(dist, "barrier", hip.barrier)
    guarded = [n * 4096 + peers.PREFIX for n in range(1, 5)]
    raw = [n * 4096 for n in range(5, 9)]
    graph = {b"capture": 100}
    for _ in range(2):
        peers.release(1, "gloo", "cuda:1", raw, guarded=(guarded,), borrowed=graph)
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


def test_guard_layout_does_not_shift_exported_handle(monkeypatch):
    reserve = Mock(return_value=(4096, b"token"))
    monkeypatch.setattr(hip_runtime, "allocate_shared_buffer_and_handle", reserve)
    monkeypatch.setattr(hip_runtime, "open_mem_handle", lambda handle: 8192)
    pointer, handle = peers.allocate_guarded(2048)
    reserve.assert_called_once_with(2048 + peers.PREFIX)
    assert pointer == 4096 + peers.PREFIX
    assert peers.open_guarded(handle) == 8192 + peers.PREFIX
    assert peers.PREFIX % 128 == 0 and peers.PREFIX >= peers.GUARD_BYTES


def test_ipc_export_is_binary_and_views_keep_their_base(monkeypatch):
    import ctypes

    raw = bytes(range(64))

    def address(base, _size, ptr):
        assert ptr == 4224
        base._obj.value = 4096
        return 0

    def export(handle, ptr):
        assert ptr.value == 4096
        ctypes.memmove(handle, raw, len(raw))
        return 0

    def attach(ptr, handle, lazy):
        assert bytes(handle) == raw and lazy == 1
        ptr._obj.value = 8192
        return 0

    hip = Mock(
        hipMemGetAddressRange=address,
        hipIpcGetMemHandle=export,
        hipIpcOpenMemHandle=attach,
    )
    monkeypatch.setattr(hip_runtime, "ipc_runtime", lambda: hip)
    base, handle = hip_runtime.allocation_handle(4224)
    assert (base, handle) == (4096, raw)
    assert hip_runtime.open_mem_handle(handle) == 8192
    for malformed in (raw[:-1], raw + b"\x00"):
        with pytest.raises(ValueError, match="64 IPC bytes"):
            hip_runtime.open_mem_handle(malformed)
