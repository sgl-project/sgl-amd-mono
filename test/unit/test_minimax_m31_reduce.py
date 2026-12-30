# SPDX-License-Identifier: Apache-2.0
"""Collective guard layout, unsupported shapes and IPC teardown order."""

from unittest.mock import Mock, call

import pytest

from sgl_amd_mono.minimax_m31.gfx950 import launch
from sgl_amd_mono.minimax_m31.ops.comm import residual


@pytest.mark.parametrize(
    "ranks,hidden,expected", [(2, 6144, "4 ranks"), (4, 3072, "6144")]
)
def test_unsupported_shape(ranks, hidden, expected):
    assert expected in residual.unsupported_reason(ranks, hidden)


def test_guarded_tables_preserve_base_and_close_peers_before_owner(monkeypatch):
    import torch
    import torch.distributed as dist

    hip = Mock()
    hip.hipIpcCloseMemHandle.return_value = 0
    hip.hipFree.return_value = 0
    monkeypatch.setattr(launch, "load_hip_runtime", lambda: hip)
    monkeypatch.setattr(torch.cuda, "synchronize", hip.wait)
    monkeypatch.setattr(dist, "barrier", hip.barrier)
    guarded = [n * 4096 + launch.PREFIX for n in range(1, 5)]
    raw = [n * 4096 for n in range(5, 9)]
    graph = {b"capture": 100}
    for _ in range(2):
        launch.release(1, "gloo", "cuda:1", raw, guarded=(guarded,), borrowed=graph)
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
    monkeypatch.setattr(launch, "allocate_shared_buffer_and_handle", reserve)
    monkeypatch.setattr(launch, "open_mem_handle", lambda handle: 8192)
    pointer, handle = launch.allocate_guarded(2048)
    reserve.assert_called_once_with(2048 + launch.PREFIX)
    assert pointer == 4096 + launch.PREFIX
    assert launch.open_guarded(handle) == 8192 + launch.PREFIX
    assert launch.PREFIX % 128 == 0 and launch.PREFIX >= launch.GUARD_BYTES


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
    monkeypatch.setattr(launch, "ipc_runtime", lambda: hip)
    base, handle = launch.allocation_handle(4224)
    assert (base, handle) == (4096, raw)
    assert launch.open_mem_handle(handle) == 8192
    for malformed in (raw[:-1], raw + b"\x00"):
        with pytest.raises(ValueError, match="64 IPC bytes"):
            launch.open_mem_handle(malformed)
