# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Peer SDMA copies for the four-rank sequence-parallel exchange.

The caller records the same order of pushes and waits on each rank. A stream
write releases the trigger for every outgoing copy. Each peer's flag copy
depends on its data copies, and a single GPU wave waits for the incoming
flags. The host checks completion only when recycling a slot or draining.

A source lives beyond its stream position. Keep it until the next
handshake proves that the remote rank consumed the previous push.
Reusing a receive region likewise needs a handshake after its last read.
"""

import ctypes
import logging
import time

import torch
import torch.distributed as dist

from ...gfx950 import launch
from ...gfx950.launch import run_compiled
from ...gfx950.stages.prefill_exchange import compile_wait3_u64_gte
from . import sdma_hsa_runtime

logger = logging.getLogger(__name__)

WORLD = 4
RING = 32  # pushes in flight per transport; a slot is reused only after its copies are done
FLAG_STRIDE = 64  # bytes per (region, writer) flag word
REGION_ALIGN = 4096
PREFERRED_ENGINES = (2, 4, 6)
_STREAM_TIMEOUT_S = 30.0
_COPY_TIMEOUT_S = 2.5
_SEQ_TABLE_LEN = (
    1 << 20
)  # 8 MB shared per device (~17,000 full 32K prefills before fallback)
_SEQ_TABLES: dict[int, torch.Tensor] = {}


def _seq_table(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    tbl = _SEQ_TABLES.get(idx)
    if tbl is None:
        with torch.cuda.device(idx):
            tbl = torch.arange(_SEQ_TABLE_LEN, dtype=torch.int64, device=device)
            torch.cuda.synchronize(idx)
        _SEQ_TABLES[idx] = tbl
    return tbl


def _round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def _wait_for_copy(wait, signal, trigger=None):
    """Reclaim only a completed copy. Give upstream stream work its own deadline.

    A queued prefill can spend seconds restoring KV before HIP writes zero
    to the trigger. Only inspect the trigger on a slow data wait. The flag
    follows the completed data, so it always uses the copy deadline.
    """
    deadline = None
    while True:
        status = wait(
            signal,
            sdma_hsa_runtime.HSA_SIGNAL_CONDITION_LT,
            1,
            1 << 20,
            sdma_hsa_runtime.HSA_WAIT_STATE_ACTIVE,
        )
        if status == 0:
            return
        if status < 0:
            raise RuntimeError(f"SDMA copy failed with signal {status}")
        if trigger is not None:
            pending = wait(
                trigger,
                sdma_hsa_runtime.HSA_SIGNAL_CONDITION_LT,
                1,
                1 << 20,
                sdma_hsa_runtime.HSA_WAIT_STATE_ACTIVE,
            )
            if pending < 0:
                raise RuntimeError(f"SDMA trigger failed with signal {pending}")
            if pending == 0:
                trigger = None
                deadline = None
        if deadline is None:
            timeout = _COPY_TIMEOUT_S if trigger is None else _STREAM_TIMEOUT_S
            deadline = time.monotonic() + timeout
        elif time.monotonic() >= deadline:
            phase = "ring slot" if trigger is None else "stream trigger"
            raise TimeoutError(f"SDMA {phase} was not released within {timeout:g} s")


class _Slot:
    __slots__ = (
        "trigger",
        "trigger_ptr",
        "trigger_arr",
        "done",
        "done_arr",
        "fdone",
        "word",
        "used",
        "region",
        "seq",
    )

    def __init__(self, word: int):
        self.trigger = sdma_hsa_runtime.signal()
        self.trigger_ptr = sdma_hsa_runtime.value_pointer(self.trigger)
        self.trigger_arr = (sdma_hsa_runtime.Signal * 1)(self.trigger)
        self.done = [sdma_hsa_runtime.signal() for _ in range(WORLD)]
        self.done_arr = [(sdma_hsa_runtime.Signal * 1)(d) for d in self.done]
        self.fdone = [sdma_hsa_runtime.signal() for _ in range(WORLD)]
        self.word = word
        self.used = []  # peers whose signals this slot's last push armed

    def wait(self, signal_wait, rank):
        for peer in self.used:
            signal = self.done[peer]
            try:
                _wait_for_copy(signal_wait, signal, self.trigger)
                signal = self.fdone[peer]
                _wait_for_copy(signal_wait, signal)
            except (TimeoutError, RuntimeError) as exc:
                phase = "data" if signal is self.done[peer] else "flag"
                raise type(exc)(
                    f"{exc} (rank {rank} to {peer}, {phase}, "
                    f"region {self.region}, sequence {self.seq})"
                ) from exc


class SdmaPush:
    """Receive regions of ``region_bytes[k]`` bytes on every rank, the flags, the SDMA engines and the signal ring.
    Collective: the four ranks of ``cpu_group`` (gloo) construct it at the same point."""

    def __init__(
        self,
        rank: int,
        cpu_group,
        device: torch.device,
        region_bytes,
        preferred_engines=None,
    ):
        device = torch.device(device)
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.rank, self.device = rank, device
        self.offsets, off = [], 0
        for n in region_bytes:
            self.offsets.append(off)
            off += _round_up(n, REGION_ALIGN)
        self.region_bytes = list(region_bytes)
        ptr, handle, self.pool = launch.allocate_pool(max(off, REGION_ALIGN), device)
        nflags = _round_up(len(self.offsets) * WORLD * FLAG_STRIDE, 4096)
        flag_ptr, flag_handle = launch.allocate_shared_buffer_and_handle(
            nflags + launch.GUARD_BYTES
        )
        # the sequence words the flag copies read (uncached: a stream write must reach HBM before an engine reads it)
        self.seq_words, _ = launch.allocate_shared_buffer_and_handle(RING * 8)
        peers = launch.exchange(
            (handle, flag_handle, sdma_hsa_runtime.pci_key(device)), rank, cpu_group
        )
        self.pool_ptrs = [
            ptr if r == rank else launch.open_pool(h, device)
            for r, (h, _, _) in enumerate(peers)
        ]
        self.flag_ptrs = [
            flag_ptr if r == rank else launch.open_mem_handle(h)
            for r, (_, h, _) in enumerate(peers)
        ]
        self.group = cpu_group
        launch.prepare(rank, self.flag_ptrs, device, nflags)
        self.guard = flag_ptr + nflags
        agents = sdma_hsa_runtime.gpu_agents()
        self.agents = [agents[key] for _, _, key in peers]
        self._preferred_engines = (
            tuple(preferred_engines)
            if preferred_engines is not None
            else PREFERRED_ENGINES
        )
        self.engines = self._pick_engines()
        self.ring = [_Slot(self.seq_words + i * 8) for i in range(RING)]
        self.pushes = 0
        self.seq = [0] * len(self.offsets)
        self._held: list[tuple] = []
        self._hip, self._hsa = sdma_hsa_runtime.hip(), sdma_hsa_runtime.hsa()
        self._seq_tbl = _seq_table(device)
        self._seq_tbl_ptr = self._seq_tbl.data_ptr()
        self._seq_tbl_len = _SEQ_TABLE_LEN
        self._other_peers = tuple(p for p in range(WORLD) if p != rank)
        nreg = len(self.offsets)
        self._dst_base = [
            [self.pool_ptrs[p] + self.offsets[k] for p in range(WORLD)]
            for k in range(nreg)
        ]
        self._send_flag = [
            [self.flag_ptrs[p] + self._flag_off(k, rank) for p in range(WORLD)]
            for k in range(nreg)
        ]
        self._recv_flag = [
            [self.flag_ptrs[rank] + self._flag_off(k, p) for p in range(WORLD)]
            for k in range(nreg)
        ]
        self._stream_write64 = self._hip.hipStreamWriteValue64
        self._async_copy = self._hsa.hsa_amd_memory_async_copy_on_engine
        self._sig_store = self._hsa.hsa_signal_store_screlease
        self._sig_wait = self._hsa.hsa_signal_wait_scacquire
        self._wait3_fn = compile_wait3_u64_gte()
        # Warm compile with already-satisfied local dummy flags (0 >= 0)
        z = torch.zeros(3, dtype=torch.int64, device=device)
        p0 = z.data_ptr()
        run_compiled(
            self._wait3_fn,
            p0,
            p0 + 8,
            p0 + 16,
            0,
            self.guard,
            torch.cuda.current_stream(device),
        )
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)
        logger.info("sdma_push_ranks4: rank %d, %d regions, %.0f MB, engines %s", rank, nreg,
                    off / 2**20, self.engines)  # fmt: skip

    def _pick_engines(self) -> list[int]:
        me, taken, out = self.agents[self.rank], set(), [0] * WORLD
        for p in range(WORLD):
            if p == self.rank:
                continue
            mask = ctypes.c_uint32()
            rc = sdma_hsa_runtime.hsa().hsa_amd_memory_copy_engine_status(
                self.agents[p], me, ctypes.byref(mask)
            )
            free = [e for e in range(32) if mask.value >> e & 1] if rc == 0 else []
            pick = next(
                (
                    e
                    for e in self._preferred_engines
                    if e not in taken and (not free or e in free)
                ),
                None,
            )
            if pick is None:
                pick = next(
                    (
                        e
                        for e in PREFERRED_ENGINES
                        if e not in taken and (not free or e in free)
                    ),
                    None,
                )
            if pick is None:
                pick = next(e for e in free if e not in taken)
            taken.add(pick)
            out[p] = 1 << pick
        return out

    def region(self, k: int) -> torch.Tensor:
        """This rank's receive region ``k`` (uint8)."""
        return self.pool[self.offsets[k] : self.offsets[k] + self.region_bytes[k]]

    def _flag_off(self, k: int, writer: int) -> int:
        return (k * WORLD + writer) * FLAG_STRIDE

    def push(self, k: int, items, stream=None, keep=()) -> int:
        """Copy ``items`` = [(peer, src address, byte offset in the peer's region k, bytes)] once the stream's
        preceding work is done; returns region k's sequence number for ``wait``."""
        stream = torch.cuda.current_stream(self.device) if stream is None else stream
        self.seq[k] += 1
        seq = self.seq[k]
        slot = self.ring[self.pushes % RING]
        self.pushes += 1
        slot.wait(self._sig_wait, self.rank)
        slot.region, slot.seq = k, seq
        by_peer: dict[int, list] = {}
        reg_bytes = self.region_bytes[k]
        my_rank = self.rank
        for p, src, off, n in items:
            if p not in self._other_peers or off < 0 or n <= 0 or off + n > reg_bytes:
                raise ValueError(
                    f"invalid SDMA copy to rank {p}, region {k}: {off=} {n=}"
                )
            by_peer.setdefault(p, []).append((src, off, n))
        use_table = seq < self._seq_tbl_len
        word = (self._seq_tbl_ptr + seq * 8) if use_table else slot.word
        sig_store = self._sig_store
        async_copy = self._async_copy
        sig_store(slot.trigger, 1)
        # Queue the release before touching the copy engines. A blocking
        # submission must never hold up its own dependency.
        s = ctypes.c_void_p(stream.cuda_stream)
        if not use_table:
            if self._stream_write64(s, word, seq, 0):
                raise RuntimeError("SDMA sequence write failed")
        if self._stream_write64(s, slot.trigger_ptr, 0, 0):
            raise RuntimeError("SDMA trigger write failed")
        trigger = slot.trigger_arr
        me = self.agents[my_rank]
        dst_base = self._dst_base[k]
        send_flag = self._send_flag[k]
        for p, copies in by_peer.items():
            done, fdone = slot.done[p], slot.fdone[p]
            sig_store(done, len(copies))
            sig_store(fdone, 1)
            dst = dst_base[p]
            peer_agent = self.agents[p]
            eng = self.engines[p]
            for src, off, n in copies:
                rc = async_copy(
                    dst + off, peer_agent, src, me, n, 1, trigger, done, eng, True
                )
                if rc:
                    raise RuntimeError(f"SDMA copy to rank {p} failed: {rc:#x}")
            rc = async_copy(
                send_flag[p],
                peer_agent,
                word,
                me,
                8,
                1,
                slot.done_arr[p],
                fdone,
                eng,
                True,
            )
            if rc:
                raise RuntimeError(f"SDMA flag copy to rank {p} failed: {rc:#x}")
        slot.used = list(by_peer)
        self._held.append(tuple(keep))
        return seq

    def wait(
        self, k: int, seq: int, peers=None, stream=None, release: bool = True
    ) -> None:
        """The stream waits for every peer's push ``seq`` into this rank's region k (or those of ``peers``)."""
        stream = torch.cuda.current_stream(self.device) if stream is None else stream
        recv_flag = self._recv_flag[k]
        selected = (
            self._other_peers
            if peers is None
            else tuple(dict.fromkeys(p for p in peers if p != self.rank))
        )
        if selected:
            if any(p not in self._other_peers for p in selected):
                raise ValueError("invalid SDMA peer")
            p0, p1, p2 = (selected * 3)[:3]
            run_compiled(
                self._wait3_fn,
                recv_flag[p0],
                recv_flag[p1],
                recv_flag[p2],
                seq,
                self.guard,
                stream,
            )
        if release:
            del self._held[:-1]

    def release_held(self) -> None:
        del self._held[:-1]

    def drain(self) -> None:
        """Host: wait until every push's copies are done, and drop the held sources."""
        for slot in self.ring:
            slot.wait(self._sig_wait, self.rank)
        self._held.clear()

    def close(self):
        if not self.pool_ptrs:
            return
        self.drain()
        self.pool = None
        launch.release(
            self.rank, self.group, self.device, self.pool_ptrs, self.flag_ptrs
        )
        destroy = self._hsa.hsa_signal_destroy
        destroy.argtypes = [sdma_hsa_runtime.Signal]
        failures = [
            rc
            for slot in self.ring
            for signal in (slot.trigger, *slot.done, *slot.fdone)
            if (rc := destroy(signal))
        ]
        self.ring.clear()
        hip = launch.load_hip_runtime()
        hip.hipFree.argtypes = [ctypes.c_void_p]
        rc = hip.hipFree(self.seq_words)
        if rc or failures:
            raise RuntimeError(
                f"SDMA teardown failed: hipFree={rc}, signals={failures}"
            )
