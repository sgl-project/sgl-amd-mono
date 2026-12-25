"""``PeerBuffer.close()`` keeps the uncached memory under a closed buffer, on CPU.

Freeing it is what the fix removes: pages a kernel had used uncached, once freed and
reused by ordinary allocations, gave later kernels stale cache lines. The test builds a
buffer without HIP and checks that closing it frees nothing.
"""

import pytest

from sgl_amd_mono.common import peer


class _NoHip:
    """A HIP runtime that fails on any call."""

    def __getattr__(self, name):
        raise AssertionError(f"close() called {name}")


def _buffer(local: int, opened: list[int]) -> peer.PeerBuffer:
    buf = object.__new__(peer.PeerBuffer)
    buf.rank, buf.local, buf._opened, buf.bytes = 0, local, opened, object()
    return buf


@pytest.fixture
def retired(monkeypatch):
    monkeypatch.setattr(peer, "_RETIRED", [], raising=False)
    monkeypatch.setattr(peer, "hip_runtime", lambda: _NoHip())
    return peer._RETIRED


def test_close_keeps_the_buffer_and_its_peer_mappings(retired):
    buf = _buffer(0x1000, [0x2000, 0x3000])
    buf.close()
    assert retired == [(0x1000, [0x2000, 0x3000])]
    assert (buf.local, buf._opened, buf.bytes) == (0, [], None)


def test_close_is_idempotent(retired):
    buf = _buffer(0x1000, [])
    buf.close()
    buf.close()
    assert retired == [(0x1000, [])]


def _construct_rank(rank: int, port: int, fail_rank: int, stage: str, out) -> None:
    import torch
    import torch.distributed as dist

    def alloc(nbytes):
        if rank == fail_rank and stage == "alloc":
            raise RuntimeError("hipExtMallocWithFlags: out of memory")
        return 0x1000 * (rank + 1)

    def address_table(addresses, device):
        if rank == fail_rank and stage == "address_table":
            raise MemoryError("address table")
        return torch.tensor(addresses, dtype=torch.int64, device=device)

    peer.PeerBuffer._address_table = staticmethod(address_table)

    peer._alloc_uncached = alloc
    peer._handle = lambda ptr: ptr.to_bytes(peer._IPC_HANDLE_BYTES, "little")
    peer._open = lambda handle: int.from_bytes(handle, "little")
    peer._RETIRED = []
    as_tensor = torch.as_tensor
    torch.as_tensor = lambda data, device=None: (
        torch.empty(data.__cuda_array_interface__["shape"], dtype=torch.uint8)
        if isinstance(data, peer._DeviceBytes)
        else as_tensor(data, device=device)
    )
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2
    )
    try:
        peer.PeerBuffer(64, dist.group.WORLD, rank, 2, torch.device("cpu"))
        out.put((rank, "built"))
    except peer.PeerMemoryError as err:
        out.put((rank, f"refused: {err}"))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("stage", ["alloc", "address_table"])
@pytest.mark.parametrize("fail_rank", [0, 1])
def test_a_local_allocation_failure_refuses_on_every_rank(fail_rank, stage):
    """A rank whose allocation fails, before the handle exchange or after it while
    building its address table, still votes, so every rank refuses together instead
    of one waiting in a collective."""
    import multiprocessing as mp
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("fork")
    out = ctx.Queue()
    procs = [
        ctx.Process(target=_construct_rank, args=(r, port, fail_rank, stage, out))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
    hung = [p for p in procs if p.is_alive()]
    for p in hung:
        p.kill()
    assert not hung, "a rank hung in the peer handshake"
    results = dict(out.get(timeout=5) for _ in procs)
    assert results[fail_rank] == "refused: peer memory handshake failed on this rank"
    assert results[1 - fail_rank] == (
        "refused: peer memory handshake failed on another rank"
    )
