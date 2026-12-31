# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) pull request 4542 at
# c7217c23f, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.:
# tests/mono/test_hip_fabric.py
"""CPU checks of ``common.hip_fabric`` with a fake HIP library, and of the fabric path
of ``peer.PeerBuffer`` with fake collectives (no GPU)."""

import ctypes

import pytest

from sgl_amd_mono.common import hip_fabric as hf
from sgl_amd_mono.common import peer


class FakeHip:
    """Records calls, hands out increasing handles / addresses, can fail one named call."""

    def __init__(self, gran=2 << 20, fail=None):
        self.calls, self.gran, self.fail, self._h, self._va = (
            [],
            gran,
            fail,
            0x1000,
            0x7000_0000_0000,
        )
        self.exported = {}

    def _rec(self, name, *a):
        self.calls.append((name, a))
        return 1 if self.fail == name else 0

    def hipMemGetAllocationGranularity(self, gran, prop, opt):
        gran._obj.value = self.gran
        p = prop._obj
        assert (
            p.requestedHandleType == hf.HANDLE_TYPE_FABRIC
            and p.location.type == hf.LOCATION_DEVICE
        )
        return self._rec("gran", opt)

    def hipMemCreate(self, handle, size, prop, flags):
        self._h += 0x10
        handle._obj.value = self._h
        assert (
            size % self.gran == 0
            and prop._obj.requestedHandleType == hf.HANDLE_TYPE_FABRIC
        )
        return self._rec("create", size)

    def hipMemExportToShareableHandle(self, out, mh, htype, flags):
        assert htype == hf.HANDLE_TYPE_FABRIC
        ctypes.memmove(ctypes.addressof(out._obj), bytes(range(64)), 64)
        return self._rec("export", mh.value)

    def hipMemImportFromShareableHandle(self, handle, osh, htype):
        assert htype == hf.HANDLE_TYPE_FABRIC and bytes(
            bytearray(osh._obj.data)
        ) == bytes(range(64))
        self._h += 0x10
        handle._obj.value = self._h
        return self._rec("import")

    def hipMemAddressReserve(self, va, size, align, addr, flags):
        self._va += 0x100_0000
        va._obj.value = self._va
        assert align == self.gran
        return self._rec("reserve", size)

    def hipMemMap(self, va, size, off, mh, flags):
        return self._rec("map", size, mh.value)

    def hipMemSetAccess(self, va, size, desc, count):
        assert desc._obj.flags == hf.ACCESS_READ_WRITE and count == 1
        return self._rec("access", size)

    def hipMemUnmap(self, va, size):
        return self._rec("unmap", size)

    def hipMemAddressFree(self, va, size):
        return self._rec("free", size)

    def hipMemRelease(self, mh):
        return self._rec("release", getattr(mh, "value", mh))

    def hipMemset(self, va, v, size):
        return self._rec("memset", size)


def _rt(**kw):
    lib = FakeHip(**kw)
    rt = hf.FabricRuntime(library=lib, device=0)
    rt._configured = lib  # the fake takes plain arguments: skip ctypes argtypes
    return rt, lib


def test_choose_transport_keeps_single_host_ipc():
    assert hf.choose_transport(["a"] * 4) == "ipc"  # TP4 on one host: unchanged
    assert hf.choose_transport(["a"] * 8) == "ipc"
    assert hf.choose_transport(["a"] * 4 + ["b"] * 4) == "fabric"  # TP8 over two trays
    assert (
        hf.choose_transport(["a"] * 2, "fabric") == "fabric"
        and hf.choose_transport(["a", "b"], "ipc") == "ipc"
    )
    with pytest.raises(ValueError):
        hf.choose_transport(["a"] * 4, "rdma")


def test_allocate_rounds_to_granule_and_orders_calls():
    rt, lib = _rt()
    m = rt.allocate(3 << 20)
    assert m.size == 4 << 20 and m.va and m.mem_handle
    assert [c[0] for c in lib.calls] == [
        "gran",
        "create",
        "reserve",
        "map",
        "access",
        "memset",
    ]


def test_export_then_import_maps_the_peer():
    rt, lib = _rt()
    m = rt.allocate(1)
    assert m.size == 2 << 20
    h = rt.export_handle(m)
    assert h == bytes(range(64))
    pm = rt.open_handle(h, m.size)
    assert pm.va != m.va and pm.size == m.size
    assert [c[0] for c in lib.calls][-5:] == [
        "import",
        "gran",
        "reserve",
        "map",
        "access",
    ]


@pytest.mark.parametrize("fail", ["create", "map", "access", "reserve", "memset"])
def test_allocate_errors_raise_and_unwind(fail):
    rt, lib = _rt(fail=fail)
    with pytest.raises(RuntimeError, match="failed"):
        rt.allocate(1 << 20)
    names = [c[0] for c in lib.calls]
    if fail in ("map", "access", "memset"):
        assert "unmap" in names and "free" in names  # the reserved range is not leaked
    # the physical allocation is released once, and only when it was created
    assert names.count("release") == (fail != "create")


def test_open_handle_rejects_wrong_size_handle():
    rt, _ = _rt()
    with pytest.raises(ValueError):
        rt.open_handle(b"x" * 8, 1 << 20)
    with pytest.raises(ValueError):
        rt.allocate(0)


def _fake_hip(monkeypatch, lib):
    """The module's HIP library lookup returns `lib`, or raises it."""

    def library():
        if isinstance(lib, Exception):
            raise lib
        return lib

    monkeypatch.setattr(hf, "hip_library", library)


class _Lib:
    pass


_FABRIC_SYMS = (
    "hipMemCreate",
    "hipMemExportToShareableHandle",
    "hipMemImportFromShareableHandle",
    "hipMemAddressReserve",
    "hipMemMap",
    "hipMemSetAccess",
)


def test_fabric_supported_all_symbols(monkeypatch):
    lib = _Lib()
    for n in _FABRIC_SYMS:
        setattr(lib, n, lambda *a: 0)
    _fake_hip(monkeypatch, lib)
    assert hf.fabric_supported() is True


@pytest.mark.parametrize("missing", _FABRIC_SYMS)
def test_fabric_supported_missing_symbol(monkeypatch, missing):
    lib = _Lib()
    for n in _FABRIC_SYMS:
        if n != missing:
            setattr(lib, n, lambda *a: 0)
    _fake_hip(monkeypatch, lib)
    assert hf.fabric_supported() is False


def test_fabric_supported_no_library_is_not_an_error(monkeypatch):
    _fake_hip(monkeypatch, OSError("libamdhip64.so not found"))
    assert hf.fabric_supported() is False


# ---------------------------------------------------------------- PeerBuffer over fabric
class _FakeFabric:
    """A fabric runtime of one rank: allocations at increasing addresses, handles that
    name the exporting rank, and an optional failing step."""

    def __init__(self, rank, fail=None):
        self.rank, self.fail, self.opened = rank, fail, []

    def allocate(self, nbytes):
        if self.fail == "allocate":
            raise RuntimeError("hipMemCreate(fabric) failed: hipError(1)")
        return hf.FabricMapping(
            va=0x1000_0000 * (self.rank + 1), size=nbytes, mem_handle=7
        )

    def export_handle(self, mapping):
        return bytes([self.rank]) * hf.FABRIC_HANDLE_BYTES

    def open_handle(self, handle, size):
        if self.fail == "open":
            raise RuntimeError("hipMemImportFromShareableHandle(fabric) failed")
        self.opened.append((handle[0], size))
        return hf.FabricMapping(
            va=0x9000_0000 + handle[0] * 0x100_0000, size=size, mem_handle=9
        )


@pytest.fixture
def collectives(monkeypatch):
    """dist over ``npes`` ranks in one process: this rank's object and the peers'
    (as rank r would export them), and an agreement that ANDs ``peers_ok``."""
    state = {"peers_ok": True, "npes": 4}

    def all_gather_object(out, obj, group=None):
        for r in range(len(out)):
            out[r] = (
                obj
                if obj is not None and obj[0][0] == r
                else (
                    bytes([r]) * hf.FABRIC_HANDLE_BYTES,
                    obj[1] if obj is not None else 1 << 21,
                )
            )

    def all_reduce(t, op=None, group=None):
        t.mul_(int(state["peers_ok"]))

    monkeypatch.setattr(peer.dist, "all_gather_object", all_gather_object)
    monkeypatch.setattr(peer.dist, "all_reduce", all_reduce)
    monkeypatch.setattr(peer.torch, "as_tensor", lambda obj, device=None: obj)
    monkeypatch.setattr(peer, "_RETIRED", [])
    return state


def test_a_fabric_buffer_maps_every_peer(collectives):
    rank, fab = 2, _FakeFabric(2)
    buf = peer.PeerBuffer(
        3 << 20, None, rank, 4, "cpu", fine_grained=True, transport="fabric", fabric=fab
    )
    assert buf.transport == "fabric" and buf.local == 0x3000_0000
    assert buf.addresses.tolist() == [
        0x9000_0000,
        0x9100_0000,
        0x3000_0000,
        0x9300_0000,
    ]
    assert fab.opened == [(0, 3 << 20), (1, 3 << 20), (3, 3 << 20)]
    buf.close()
    assert peer._RETIRED == [(0x3000_0000, [0x9000_0000, 0x9100_0000, 0x9300_0000])]


@pytest.mark.parametrize("where", ["this", "another"])
@pytest.mark.parametrize("step", ["allocate", "open"])
def test_a_fabric_failure_on_any_rank_fails_every_rank(collectives, where, step):
    fab = _FakeFabric(0, fail=step if where == "this" else None)
    collectives["peers_ok"] = (
        where == "this"
    )  # another rank's failure: the agreement fails here
    with pytest.raises(
        peer.PeerMemoryError, match=f"fabric peer memory .* on {where} rank"
    ):
        peer.PeerBuffer(1 << 20, None, 0, 4, "cpu", transport="fabric", fabric=fab)


def test_the_group_picks_its_transport_from_its_hosts(monkeypatch, collectives):
    """8 ranks on two hosts: fabric (and the IPC path is never called); 8 ranks on one
    host or one rank: IPC."""
    hosts = ["a"] * 4 + ["b"] * 4
    gather = peer.dist.all_gather_object

    def all_gather_object(out, obj, group=None):
        if isinstance(obj, str):  # the host names
            out[:] = hosts
        elif obj is not None and isinstance(obj[1], bytes):  # the IPC handles
            out[:] = [obj] * len(out)
        else:
            gather(out, obj, group)

    monkeypatch.setattr(peer.dist, "all_gather_object", all_gather_object)
    monkeypatch.setattr(
        peer,
        "allocate",
        lambda *a, **k: pytest.fail("IPC path on a cross-host group"),
    )
    buf = peer.PeerBuffer(1 << 20, None, 0, 8, "cpu", fabric=_FakeFabric(0))
    assert buf.transport == "fabric" and len(buf.addresses.tolist()) == 8
    monkeypatch.setattr(peer, "allocate", lambda *a, **k: 0x5000)
    monkeypatch.setattr(peer, "export_handle", lambda ptr: b"h")
    monkeypatch.setattr(peer, "open_handle", lambda handle: 0x6000)
    hosts = ["a"] * 8
    same = peer.PeerBuffer(1 << 20, None, 0, 8, "cpu", fabric=_FakeFabric(0))
    assert (
        same.transport == "ipc" and same.addresses.tolist() == [0x5000] + [0x6000] * 7
    )
    one = peer.PeerBuffer(1 << 20, None, 0, 1, "cpu", fabric=_FakeFabric(0))
    assert one.transport == "ipc" and one.addresses.tolist() == [0x5000]
