# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/collectives/sdma_push_ranks4/hsa_runtime.py
#   amd_kernels/collectives/pull_collectives_ranks4/all_gather_fence_h6144.py
#   amd_kernels/collectives/pull_collectives_ranks4/gather_host.py
#   amd_kernels/collectives/pull_collectives_ranks4/slots4_host.py
#   amd_kernels/collectives/seq_parallel_handoffs_h6144_q2048_ranks4/handoffs.py
#   amd_kernels/collectives/seq_parallel_handoffs_h6144_q2048_ranks4/handoffs_sdma.py
"""Sequence-parallel prefill over four ranks: one eager lane, or two staggered lanes with disjoint SDMA engines."""

import ctypes
import functools
import logging
import os
import struct
import time
from itertools import accumulate

import torch
import torch.distributed as dist

from . import launch
from .launch import exchange, load_hip_runtime, run_compiled
from .stages.prefill_exchange import (
    PUBLISH_WGS,
    ROW_BYTES,
    STAGE_PULL_FLAG_BYTES,
    Collectives,
    Pools,
    compile_byte_stage,
    compile_device_pull,
    compile_device_pull_multi,
    compile_slots4_direct_push_norm,
    compile_slots4_stage_pull_unroll4,
    compile_slots4_stage_rows,
    compile_stage_publish,
    compile_wait3_u64_gte,
    mxfp8_pack_q2048,
    warmup_qkv_peer_slab,
)
from .stages.pull import compile_fence_publish, compile_sum4
from .warm_up import entry

# ctypes binding to the HSA runtime HIP itself loaded (the SDMA copies), and to HIP's stream memory operations.
#
# The binding must reach the runtime that owns this process's device context: an image can ship several
# ``libhsa-runtime64.so`` copies, as it ships several HIP runtimes (``sgl_amd_mono.minimax_m31.gfx950.launch``), so the
# library is taken from the process's own mappings after torch has initialized HIP.

HSA_AGENT_INFO_DEVICE = 17
HSA_DEVICE_TYPE_GPU = 1
HSA_AMD_AGENT_INFO_BDFID = 0xA006
HSA_AMD_SIGNAL_AMD_GPU_ONLY = (
    1  # the value lives in device memory, where a HIP stream can write it
)
HSA_SIGNAL_CONDITION_LT = 2
HSA_WAIT_STATE_ACTIVE = 1


class Agent(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]


class Signal(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]


def _mapped(name: str) -> str | None:
    """The path of a shared library already mapped into this process."""
    with open("/proc/self/maps") as f:
        for line in f:
            path = line.split()[-1]
            if os.path.basename(path).startswith(name):
                return path
    return None


@functools.cache
def hsa() -> ctypes.CDLL:
    torch.cuda.init()
    lib = ctypes.CDLL(_mapped("libhsa-runtime64.so") or "libhsa-runtime64.so.1")
    rc = lib.hsa_init()  # reference counted: HIP has already initialized it
    assert rc == 0, f"hsa_init failed: {rc:#x}"
    visit = ctypes.CFUNCTYPE(ctypes.c_int, Agent, ctypes.c_void_p)
    lib.hsa_iterate_agents.argtypes = [visit, ctypes.c_void_p]
    lib.hsa_agent_get_info.argtypes = [Agent, ctypes.c_int, ctypes.c_void_p]
    lib.hsa_amd_signal_create.argtypes = [ctypes.c_int64, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64,
                                          ctypes.POINTER(Signal)]  # fmt: skip
    lib.hsa_signal_store_screlease.argtypes = [Signal, ctypes.c_int64]
    lib.hsa_signal_store_screlease.restype = None
    lib.hsa_signal_wait_scacquire.argtypes = [
        Signal,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int,
    ]
    lib.hsa_signal_wait_scacquire.restype = ctypes.c_int64
    lib.hsa_amd_signal_value_pointer.argtypes = [
        Signal,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.hsa_amd_memory_copy_engine_status.argtypes = [
        Agent,
        Agent,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.hsa_amd_memory_async_copy_on_engine.argtypes = [
        ctypes.c_void_p, Agent, ctypes.c_void_p, Agent, ctypes.c_size_t, ctypes.c_uint32, ctypes.POINTER(Signal),
        Signal, ctypes.c_uint32, ctypes.c_bool,
    ]  # fmt: skip
    lib._visit_type = visit
    return lib


@functools.cache
def hip() -> ctypes.CDLL:
    lib = load_hip_runtime()
    lib.hipStreamWriteValue64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint,
    ]
    lib.hipStreamWaitValue64.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint,
                                         ctypes.c_uint64]  # fmt: skip
    return lib


@functools.cache
def gpu_agents() -> dict[int, Agent]:
    """Every GPU agent of the process by its PCI bus / device id (the function bits cleared)."""
    lib, out = hsa(), {}

    def visit(agent, _):
        kind = ctypes.c_uint32()
        lib.hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, ctypes.byref(kind))
        if kind.value == HSA_DEVICE_TYPE_GPU:
            bdf = ctypes.c_uint32()
            lib.hsa_agent_get_info(agent, HSA_AMD_AGENT_INFO_BDFID, ctypes.byref(bdf))
            out[bdf.value & ~0x7] = Agent(agent.handle)
        return 0

    callback = lib._visit_type(visit)
    rc = lib.hsa_iterate_agents(callback, None)
    assert rc == 0, f"hsa_iterate_agents failed: {rc:#x}"
    return out


def pci_key(device: torch.device) -> int:
    """The key of ``gpu_agents`` for a torch device."""
    p = torch.cuda.get_device_properties(device)
    return (p.pci_bus_id << 8) | (p.pci_device_id << 3)


def signal(value: int = 1) -> Signal:
    s = Signal()
    rc = hsa().hsa_amd_signal_create(
        value, 0, None, HSA_AMD_SIGNAL_AMD_GPU_ONLY, ctypes.byref(s)
    )
    assert rc == 0, f"hsa_amd_signal_create failed: {rc:#x}"
    return s


def value_pointer(s: Signal) -> int:
    p = ctypes.c_void_p()
    rc = hsa().hsa_amd_signal_value_pointer(s, ctypes.byref(p))
    assert rc == 0, f"hsa_amd_signal_value_pointer failed: {rc:#x}"
    return p.value


# Peer SDMA copies for the four-rank sequence-parallel exchange.
#
# The caller records the same order of pushes and waits on each rank. A stream
# write releases the trigger for every outgoing copy. Each peer's flag copy
# depends on its data copies, and a single GPU wave waits for the incoming
# flags. The host checks completion only when recycling a slot or draining.
#
# A source lives beyond its stream position. Keep it until the next
# handshake proves that the remote rank consumed the previous push.
# Reusing a receive region likewise needs a handshake after its last read.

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
            HSA_SIGNAL_CONDITION_LT,
            1,
            1 << 20,
            HSA_WAIT_STATE_ACTIVE,
        )
        if status == 0:
            return
        if status < 0:
            raise RuntimeError(f"SDMA copy failed with signal {status}")
        if trigger is not None:
            pending = wait(
                trigger,
                HSA_SIGNAL_CONDITION_LT,
                1,
                1 << 20,
                HSA_WAIT_STATE_ACTIVE,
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
        self.trigger = signal()
        self.trigger_ptr = value_pointer(self.trigger)
        self.trigger_arr = (Signal * 1)(self.trigger)
        self.done = [signal() for _ in range(WORLD)]
        self.done_arr = [(Signal * 1)(d) for d in self.done]
        self.fdone = [signal() for _ in range(WORLD)]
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
        peers = launch.exchange((handle, flag_handle, pci_key(device)), rank, cpu_group)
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
        agents = gpu_agents()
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
        self._hip, self._hsa = hip(), hsa()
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
            rc = hsa().hsa_amd_memory_copy_engine_status(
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
        destroy.argtypes = [Signal]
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


# The sequence-parallel attention phase's unpacking all-to-all, as a per-phase-stream communicator: the packed
# 2048-code / 64-scale attention rows of every rank -> this rank's o_proj_full input, the scales in the GEMM's layout
# (``pull_unpack_q2048_shuffled``: the release / ticket / publish in the unpack launch up to ``FENCE_MAX_TOKENS``, a
# separate publication above). The payload never uses an atomic output add; only flags / tickets use atomics.


class FencedAllGatherComm:
    """Per-phase-stream communicator on the caller's ``Pools``, constructed before serving. Eager-only sequence
    state (the phase's ``Collectives``); no host synchronization."""

    def __init__(self, pools: Pools):
        self.p = pools

    def all_to_all_unpack_shuffled(self, coll: Collectives, packed: torch.Tensor):
        """Packed 2048-code / 64-scale attention rows ``[4 rows, 2112]`` -> o_proj_full's inputs: codes
        ``[rows, 8192]`` and shuffled E8M0 scales."""
        from .stages.prefill_exchange import all_to_all_unpack_q2048_shuffled

        return all_to_all_unpack_q2048_shuffled(coll, packed)

    def warm_up(self):
        """Compile both publication forms of the unpack before eager serving."""
        from .stages.prefill_exchange import FENCE_MAX_TOKENS

        stream = torch.cuda.current_stream(self.p.device)
        for rows in (32, FENCE_MAX_TOKENS // WORLD + 32):
            c = Collectives(self.p, 0).bind(stream)
            packed = c.alloc((WORLD * rows, 2112), torch.uint8)
            packed.zero_()
            self.all_to_all_unpack_shuffled(c, packed)
        torch.cuda.synchronize(self.p.device)


# Graph-safe, lossless gather of row-major tensor fields on four ranks.

# Joined TP4 gate: one staging/publication launch through 4096 compact shard rows.
STAGE_MAX_BYTES = 4096 * 7328


@functools.cache
def _gather_kernels():
    return (
        compile_byte_stage(),
        compile_fence_publish(device_counter=True),
        compile_device_pull(),
    )


class AllGatherComm:
    """Gather a list of contiguous tensor shards, preserving every byte.

    Construct collectively with the same slot capacity on all four ranks.
    Each field has a positive byte length divisible by 16 and 16-byte-aligned
    input/output addresses. Fields occupy
    256-byte-aligned regions. Outputs concatenate ranks along their first axis.
    One communicator per ordered stream/microbatch. Eager calls and graph replay
    can interleave; every rank must issue the same shapes and operation order.
    Inputs and outputs must not alias this communicator's IPC pool.
    """

    def __init__(self, rank, cpu_group, device, slot_bytes):
        assert 0 < slot_bytes < 2**31 and slot_bytes % 256 == 0
        self.device = torch.device(device)
        self.pools = Pools(rank, WORLD, cpu_group, self.device, slot_bytes, sets=1)
        self.counter = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.stage, self.publish, self.pull = _gather_kernels()
        self.multi = {
            n: (compile_stage_publish(n), compile_device_pull_multi(n)) for n in (4, 6)
        }

    def all_gather(self, outs, ins, between=None):
        """Stage inputs, publish once, run optional ``between()`` overlap, and pull each field in rank order."""
        assert len(outs) == len(ins) and len(ins) > 0
        p = self.pools
        offsets, offset = [], 0
        for out, x in zip(outs, ins):
            assert x.ndim > 0 and x.is_contiguous() and out.is_contiguous()
            assert x.data_ptr() % 16 == 0 and out.data_ptr() % 16 == 0
            assert (
                x.device == self.device
                and out.device == self.device
                and out.dtype == x.dtype
            )
            assert tuple(out.shape) == (WORLD * x.shape[0], *x.shape[1:])
            n = x.numel() * x.element_size()
            assert n > 0 and n % 16 == 0
            offset = (offset + 255) // 256 * 256
            assert offset + n <= p.slot_bytes
            for t in (x, out):
                assert not (
                    p.pool.data_ptr()
                    <= t.data_ptr()
                    < p.pool.data_ptr() + p.pool.numel()
                )
            offsets.append((offset, n))
            offset += n
        stream = torch.cuda.current_stream(self.device)
        fields = len(ins)
        pair = self.multi.get(fields)
        if pair is not None:
            # Fixed launch signature. Four-field kernels never read the last
            # two entries, including when captured for graph replay.
            pad = (0,) * (6 - fields)
            starts = tuple(off for off, _ in offsets)
            sizes = tuple(n for _, n in offsets)
            total = sum(sizes)
        if pair is not None and total <= STAGE_MAX_BYTES:
            # Each field gets one group plus its proportional share, with
            # any leftover groups assigned to the final field.
            bounds = accumulate(
                1 + n * (PUBLISH_WGS - fields) // total for n in sizes[:-1]
            )
            run_compiled(
                pair[0],
                *(x.data_ptr() for x in ins),
                *pad,
                *starts,
                *pad,
                *sizes,
                *pad,
                *bounds,
                *pad,
                p.pool_ptrs[p.rank],
                p.slot_bytes,
                self.counter,
                p.flag_ptrs[p.rank],
                stream,
            )
        else:
            for x, (off, n) in zip(ins, offsets):
                run_compiled(
                    self.stage,
                    x.data_ptr(),
                    p.pool_ptrs[p.rank] + off,
                    self.counter,
                    p.slot_bytes,
                    n,
                    stream,
                )
            run_compiled(self.publish, p.flag_ptrs[p.rank], self.counter, stream)
        if between is not None:
            between()
        if pair is not None:
            run_compiled(
                pair[1],
                *(o.data_ptr() for o in outs),
                *pad,
                *starts,
                *pad,
                *sizes,
                *pad,
                *p.pool_ptrs,
                *p.flag_ptrs,
                self.counter,
                p.slot_bytes,
                p.rank,
                stream,
            )
        else:
            for out, (off, n) in zip(outs, offsets):
                run_compiled(
                    self.pull,
                    out.data_ptr(),
                    *(ptr + off for ptr in p.pool_ptrs),
                    *p.flag_ptrs,
                    n,
                    0,
                    self.counter,
                    p.slot_bytes,
                    p.rank,
                    stream,
                )

    def warm_up(self):
        """Collective: compile the byte-count-independent transport before capture."""
        x = torch.zeros((1, 16), device=self.device, dtype=torch.uint8)
        out = torch.empty((WORLD, 16), device=self.device, dtype=torch.uint8)
        self.all_gather([out], [x])
        if self.pools.slot_bytes >= 1024:
            self.all_gather([torch.empty_like(out) for _ in range(4)], [x] * 4)
        if self.pools.slot_bytes >= 1536:
            self.all_gather([torch.empty_like(out) for _ in range(6)], [x] * 6)
        torch.cuda.synchronize(self.device)


# Graph-safe MoE combine and reduce-scatter on four gfx950 GPUs.
#
# One communicator per stream/microbatch. Construct collectively and warm up
# before graph capture. Buffers and counters live for the process lifetime, as
# in Pools. Neither inputs nor outputs may alias the communicator's pool.

H = 6144
SLOTS4_MAX_ROWS = 32768


@functools.cache
def _slots4_kernels():
    return (
        compile_slots4_stage_pull_unroll4(),
        compile_fence_publish(device_counter=True),
        compile_device_pull(),
    )


class SlotsReduceScatterComm:
    """Reduce rows in rank order, using one communicator per stream.

    The last layer pulls BF16 partials. Intermediate MoE layers push INT8
    partials and add the shared expert locally before normalization. All
    ranks must use the same shapes and issue calls in the same order.
    """

    def __init__(self, rank, cpu_group, device, max_rows=SLOTS4_MAX_ROWS):
        assert 4 <= max_rows <= SLOTS4_MAX_ROWS and max_rows % WORLD == 0
        self.device = torch.device(device)
        self.max_rows = max_rows
        self.pools = Pools(
            rank, WORLD, cpu_group, self.device, max_rows * H * 2, sets=1
        )
        self.counter = torch.zeros(1, dtype=torch.int32, device=self.device)
        # the stage + pull launch's per-chunk flags (uncached, zeroed, mapped by the peers)
        ptr, handle = launch.allocate_shared_buffer_and_handle(
            STAGE_PULL_FLAG_BYTES + launch.GUARD_BYTES
        )
        handles = exchange(handle, rank, cpu_group)
        self.chunk_flags = [
            ptr if r == rank else launch.open_mem_handle(h)
            for r, h in enumerate(handles)
        ]
        launch.prepare(rank, self.chunk_flags, self.device, STAGE_PULL_FLAG_BYTES)
        torch.cuda.synchronize(self.device)
        dist.barrier(group=cpu_group)
        self.stage_pull, self.publish, self.pull = _slots4_kernels()
        self.sum4 = compile_sum4()
        self.pull32 = compile_device_pull(32)
        self.direct_push_128 = _direct_push(128)
        self.direct_push_256 = _direct_push(256)

    def close(self):
        launch.release(self.pools.rank, self.pools.group, self.device, self.chunk_flags)
        self.pools.close()

    def _check_inputs(self, slots, shared):
        """Validate the slot layout and collective row range."""
        rows = slots.shape[0]
        assert 4 <= rows <= self.max_rows and rows % WORLD == 0
        assert slots.shape == (rows, 4, H) and shared.shape == (rows, H)
        for x in (slots, shared):
            assert (
                x.dtype == torch.bfloat16
                and x.is_contiguous()
                and x.device == self.device
            )
        return rows

    def _stage_slots(self, slots, shared):
        """Slot sum + shared into the pool, overlapped with the pull into staging (row-independent: warm-up uses tiny
        operands)."""
        rows = self._check_inputs(slots, shared)
        p = self.pools
        staging = torch.empty(rows * H * 2, dtype=torch.uint8, device=self.device)
        run_compiled(
            self.stage_pull,
            slots.data_ptr(),
            shared.data_ptr(),
            staging.data_ptr(),
            *p.pool_ptrs,
            *self.chunk_flags,
            self.counter,
            p.slot_bytes,
            rows,
            p.rank,
            torch.cuda.current_stream(self.device),
        )
        return staging

    def _pull_staged(self, rows):
        stream = torch.cuda.current_stream(self.device)
        p = self.pools
        run_compiled(self.publish, p.flag_ptrs[p.rank], self.counter, stream)
        n = rows * H * 2
        block = n // WORLD
        staging = torch.empty(n, dtype=torch.uint8, device=self.device)
        # Five-round sweep: 32 WGs wins by 3% at 4K/8K. At >=16K,
        # 16 WGs already fills the links and retains more compute capacity.
        pull = self.pull32 if 4096 <= rows <= 8192 else self.pull
        run_compiled(
            pull,
            staging.data_ptr(),
            *p.pool_ptrs,
            *p.flag_ptrs,
            block,
            p.rank * block,
            self.counter,
            p.slot_bytes,
            p.rank,
            stream,
        )
        return staging

    def _sum(self, staging, rows, out):
        if out is None:
            out = torch.empty(
                (rows // WORLD, H), dtype=torch.bfloat16, device=self.device
            )
        assert out.shape == (rows // WORLD, H) and out.dtype == torch.bfloat16
        assert out.is_contiguous() and out.device == self.device
        block = rows * H * 2 // WORLD
        srcs = [staging.data_ptr() + r * block for r in range(WORLD)]
        run_compiled(
            self.sum4,
            out.data_ptr(),
            *srcs,
            block,
            torch.cuda.current_stream(self.device),
        )
        return out

    def slots4_reduce_scatter(self, slots, shared, out=None):
        """Slot sum and shared add fused into BF16 reduce-scatter publication."""
        staging = self._stage_slots(slots, shared)
        return self._sum(staging, slots.shape[0], out)

    def reduce_scatter(self, x, out=None):
        """Dense BF16 RS, same transport, graph-safe device sequence counters."""
        rows = x.shape[0]
        assert 4 <= rows <= self.max_rows and rows % WORLD == 0
        assert x.shape == (rows, H) and x.dtype == torch.bfloat16
        assert x.is_contiguous() and x.device == self.device
        p = self.pools
        run_compiled(
            compile_byte_stage(),
            x.data_ptr(),
            p.pool_ptrs[p.rank],
            self.counter,
            p.slot_bytes,
            rows * H * 2,
            torch.cuda.current_stream(self.device),
        )
        return self._sum(self._pull_staged(rows), rows, out)

    def slots4_only_reduce_scatter_add_rmsnorm_mxfp8(
        self, slots, shared_local, residual, weight, eps
    ):
        """Direct-push INT8 reduce-scatter of the routed slots, then the local shared expert, residual, norm and quant."""
        tot_rows = slots.shape[0]
        assert 4 <= tot_rows <= self.max_rows and tot_rows % WORLD == 0
        assert (
            slots.shape == (tot_rows, 4, H)
            and slots.dtype == torch.bfloat16
            and slots.is_contiguous()
        )
        rows = tot_rows // WORLD
        assert (
            shared_local.shape == (rows, H)
            and shared_local.dtype == torch.bfloat16
            and shared_local.is_contiguous()
        )
        assert (
            residual.shape == (rows, H)
            and residual.dtype == torch.bfloat16
            and residual.is_contiguous()
        )
        assert (
            weight.shape == (H,)
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
        )
        exe = self.direct_push_256 if tot_rows >= 4096 else self.direct_push_128
        return self._run_direct(exe, slots, shared_local, residual, weight, eps)

    def _run_direct(self, exe, slots, shared_local, residual, weight, eps):
        tot_rows = slots.shape[0]
        rows = tot_rows // WORLD
        q = torch.empty((rows, H), dtype=torch.float8_e4m3fn, device=self.device)
        scale = torch.empty(
            ((rows + 31) // 32 * 32, H // 32), dtype=torch.uint8, device=self.device
        )
        res_out = torch.empty_like(residual)
        stream = torch.cuda.current_stream(self.device)
        p = self.pools
        run_compiled(
            exe,
            slots.data_ptr(),
            shared_local.data_ptr(),
            residual.data_ptr(),
            weight.data_ptr(),
            res_out.data_ptr(),
            q.data_ptr(),
            scale.data_ptr(),
            *p.pool_ptrs,
            *self.chunk_flags,
            self.counter,
            p.slot_bytes,
            q.numel(),
            scale.numel(),
            tot_rows,
            p.rank,
            struct.unpack("<i", struct.pack("<f", eps))[0],
            stream,
        )
        return q, scale, res_out

    def warm_up(self):
        """Collective: compile all row-independent variants before graph capture."""
        s = torch.zeros((4, 4, H), dtype=torch.bfloat16, device=self.device)
        self.slots4_reduce_scatter(s, s[:, 0].contiguous())
        self.reduce_scatter(s[:, 0].contiguous())
        r = torch.zeros((1, H), dtype=torch.bfloat16, device=self.device)
        # The 32-workgroup dense pull is reachable only when the pool supports 4096 rows.
        if self.max_rows >= 4096:
            self.reduce_scatter(
                torch.zeros((4096, H), dtype=torch.bfloat16, device=self.device)
            )
        # Use the normal launcher for both sizes with a single row per rank.
        self._run_direct(self.direct_push_128, s, r, r, r[0], 1e-6)
        if self.max_rows >= 4096:
            self._run_direct(self.direct_push_256, s, r, r, r[0], 1e-6)
        torch.cuda.synchronize(self.device)


@functools.cache
def _stage_rows():
    """The slot sum + shared stage alone (the SDMA hand-offs' reduce-scatter source)."""
    return compile_slots4_stage_rows()


@functools.cache
def _direct_push(nwg: int):
    return compile_slots4_direct_push_norm(nwg=nwg)


# Four-rank sequence-parallel prefill with a token-sharded residual.
#
# The first layer quantizes its local input and publishes projected QKV
# directly into peer slabs. Attention exchanges heads to form each rank's
# output projection. Dense layers gather normalized codes and scales.
# Expert layers gather the compact input for all routed experts.
#
# After each FFN, reduce-scatter into the residual shard, normalize, and
# project the next QKV. The final layer skips the projection. Only final
# hidden states and DSpark features need a full BF16 gather.
#
# These collectives use the caller's stream and a fixed order across ranks.
# Initialize and warm all communicators before the first eager prefill.

Q = 2048  # attention output per rank: 16 heads x 128
ROW_ALIGN = 32  # shard rows: whole 32-row scale groups (NormAllGatherComm, the GEMMs' scale layout)
# A full 32K prefill step splits into four shards of up to 8192 rows.
MAX_TOKENS = 32768
MAX_ROWS = MAX_TOKENS // WORLD
# Warm up all served local row counts from MIN_ROWS through MAX_ROWS.
MIN_TOKENS = 2048
MIN_ROWS = MIN_TOKENS // WORLD
_FP8 = torch.float8_e4m3fn

# local-shared routed-only gather payload: 3296 B/row (-55% vs _COMPACT's 7328 B/row)
_ROUTED = (
    (H // 2, torch.uint8),  # routed MXFP4 codes
    (H // 32, torch.uint8),  # routed MXFP4 scales
    (4, torch.float32),  # top-4 weights
    (4, torch.int32),  # top-4 ids
)

# MoeInputCompact's fields in gather order: (columns, dtype)
_COMPACT = (
    (H // 32, torch.uint8),  # routed (MXFP4) scales
    (4, torch.float32),  # top-4 weights (routed scale included)
    (4, torch.int32),  # top-4 ids
    (H, torch.uint8),  # shared-expert MXFP8 codes
    (H // 32, torch.uint8),  # their scales
    (H // 8, torch.uint8),  # one correction bit per value (exact MXFP4 codes)
)


def shard_rows(num_tokens: int) -> int:
    """Rows per rank of a ``num_tokens`` call (``ROW_ALIGN``-aligned, the last ranks' rows padded with zeros)."""
    return _round_up(-(-num_tokens // WORLD), ROW_ALIGN)


def shard(x: torch.Tensor, rank: int) -> torch.Tensor:
    """Rank ``rank``'s ``shard_rows`` rows of every token's ``x`` ``[t, ...]``, zero padded past ``t``."""
    rows = shard_rows(x.shape[0])
    start = rank * rows
    n = min(rows, max(0, x.shape[0] - start))
    if n == rows:
        return x[start : start + n].contiguous()
    out = x.new_zeros((rows, *x.shape[1:]))
    if n:
        out[:n].copy_(x[start : start + n])
    return out


# The shard compute of the phases (no collective): one registered entry, a mode per kind.


def _shard_compute(kind, x, scales=None, o_weight=None, o_scale=None, residual=None, norm_weight=None, eps=0.0,
                   moe_weights=None):  # fmt: skip
    """``input``: bf16 rows ``x`` -> MXFP8 codes + shuffled scales. ``dense``: o_proj_full of the unpacked codes ``x``
    + ``scales`` -> bf16. ``moe``: that o_proj, the bf16 add + Gemma RMSNorm with ``residual``, the MoE preparation ->
    (compact payload, new residual)."""
    from .mxfp8_linear import mxfp8_e4m3_quantize_aiter, mxfp8_gemm

    if kind == "input":
        return mxfp8_e4m3_quantize_aiter(x)
    h = mxfp8_gemm(x, scales, o_weight, o_scale, torch.bfloat16)
    if kind == "dense":
        return h
    from .experts import prepare_mxfp4_moe
    from .mxfp8_linear import gemma_add_rmsnorm

    y, r = gemma_add_rmsnorm(h, residual, norm_weight, eps)
    if kind == "moe_local_shared":
        return prepare_mxfp4_moe(y, moe_weights), r
    return prepare_mxfp4_moe(y, moe_weights).compact(), r


def _shard_mode(kind, *args, moe_weights=None, **kwargs):
    """What a call fixes about its kernels besides the row count (``sgl_amd_mono.minimax_m31.gfx950.warm_up``)."""
    if kind not in ("moe", "moe_local_shared"):
        return (kind,)
    return (
        kind,
        moe_weights.shared_weights is not None,
        moe_weights.router_weight_lines is not None,
    )


def _gemm_rows() -> tuple[int, ...]:
    """One row count per o_proj_full variant (``mxfp8_gemm``'s table row and its four-wave remainder plan) over the
    served rows: what ``warmup_mxfp8_gemm_weight`` walks, for this one shape and row-major codes."""
    from .mxfp8_linear import _FOURWAVE_KERNELS, _fourwave_plan, _select_config

    seen = {}
    for m in range(MIN_ROWS, MAX_ROWS + 1, ROW_ALIGN):
        config = _select_config(m, H, WORLD * Q, torch.bfloat16, False)
        key: tuple = (config,)
        if config.kernel in _FOURWAVE_KERNELS:
            key += tuple(tiles for tiles, _, _ in _fourwave_plan(m, H, config))
        seen.setdefault(key, m)
    return tuple(sorted(seen.values()))


def _shard_sizes(mode) -> tuple[int, ...]:
    return (MIN_ROWS, 1024) if mode[0] == "input" else _gemm_rows()


def _shard_inputs(mode, n, kind, x, scales=None, o_weight=None, o_scale=None, residual=None, norm_weight=None,
                  eps=0.0, moe_weights=None):  # fmt: skip
    """One warm-up call of the mode at ``n`` rows (zeros: the dispatch depends on shapes only)."""
    dev = x.device
    if kind == "input":
        return ("input", torch.zeros((n, H), dtype=torch.bfloat16, device=dev)), {}
    codes = torch.zeros((n, WORLD * Q), dtype=_FP8, device=dev)
    sc = torch.full(
        (_round_up(n, 32), WORLD * Q // 32), 127, dtype=torch.uint8, device=dev
    )
    if kind == "dense":
        return (kind, codes, sc, o_weight, o_scale), {}
    res = torch.zeros((n, H), dtype=torch.bfloat16, device=dev)
    return (kind, codes, sc, o_weight, o_scale, res, norm_weight, eps), {
        "moe_weights": moe_weights
    }


shard_compute = entry("collectives/seq_parallel_handoffs_h6144_q2048_ranks4", mode=_shard_mode, sizes=_shard_sizes,
                      inputs=_shard_inputs)(_shard_compute)  # fmt: skip


def _pack_mode(x, out=None, **kwargs):
    return tuple(sorted(kwargs.items()))


def _pack_inputs(mode, n, x, out=None, **kwargs):
    return (torch.zeros((n, Q), dtype=torch.bfloat16, device=x.device),), kwargs


# one variant (rows are a runtime argument)
pack = entry("collectives/seq_parallel_handoffs_h6144_q2048_ranks4:pack", mode=_pack_mode, sizes=lambda mode: (32,),
             inputs=_pack_inputs)(mxfp8_pack_q2048)  # fmt: skip


class SeqParallelHandoffs:
    """The four communicators of the phases, one of each per rank, sized for ``max_tokens`` tokens per call (a
    server's batch-token limit, clamped to ``MIN_TOKENS``..``MAX_TOKENS``). Collective: every rank of the four-rank
    ``cpu_group`` (gloo) constructs it at the same point; it compiles the transport kernels (``warm_up`` of each
    communicator, real collectives on zero payloads)."""

    def __init__(
        self, rank: int, cpu_group, device: torch.device, max_tokens: int = MAX_TOKENS
    ):
        from .stages.prefill_exchange import FENCE_MAX_TOKENS, NormAllGatherComm

        max_tokens = min(max(max_tokens, MIN_TOKENS), MAX_TOKENS)
        device = torch.device(device)
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.max_tokens = max_tokens
        self.rows = shard_rows(max_tokens)
        self.padded = WORLD * self.rows
        # the transport warm-up's larger unpack (FENCE_MAX_TOKENS // 4 + 32 rows per rank)
        a2a_tokens = max(self.padded, FENCE_MAX_TOKENS + WORLD * 32)
        self.pools = Pools(
            rank,
            WORLD,
            cpu_group,
            device,
            _round_up(a2a_tokens * ROW_BYTES, 256),
            sets=1,
        )
        self.a2a = FencedAllGatherComm(self.pools)
        # the widest field set: one bf16 [rows, H] (aux / final output); the MoE payload is 7328 B/row in six 256 B
        # aligned fields
        self.ag = AllGatherComm(
            rank, cpu_group, device, _round_up(self.rows * 2 * H + 6 * 256, 256)
        )
        self.rs = SlotsReduceScatterComm(rank, cpu_group, device, max_rows=self.padded)
        self.norm_gather = NormAllGatherComm(
            rank, cpu_group, device, max_rows=self.rows
        )
        for c in (self.a2a, self.ag, self.rs, self.norm_gather):
            c.warm_up()
        self._qkv_seq = 0
        self._qkv_pools = None
        self._qkv_pull_k = None
        self._ev_shared_start = torch.cuda.Event()
        self._ev_shared_done = torch.cuda.Event()
        self._shared_pending = False
        from .stages.prefill_exchange import compile_fence_pull_a2a_3peers

        self._qkv_pools = Pools(
            rank,
            WORLD,
            cpu_group,
            device,
            _round_up(self.rows * WORLD * 2560 * 2, 256),
            sets=1,
        )
        self._qkv_pull_k = compile_fence_pull_a2a_3peers()
        # collective: every rank warms the three-peer pull
        dummy = torch.zeros((WORLD, 16), dtype=torch.uint8, device=device)
        self._qkv_a2a_pull(dummy.data_ptr(), 16)
        torch.accelerator.synchronize()

    def close(self):
        self._qkv_pools.close()
        self.norm_gather.close()
        self.rs.close()
        self.ag.pools.close()
        self.pools.close()

    def _qkv_a2a_pull(self, dst_ptr: int, block_bytes: int):

        p = self._qkv_pools
        self._qkv_seq += 1
        slot_off = ((self._qkv_seq - 1) & 1) * p.slot_bytes
        run_compiled(
            self._qkv_pull_k,
            dst_ptr,
            *p.pool_ptrs,
            *p.flag_ptrs,
            block_bytes,
            slot_off,
            self._qkv_seq,
            p.rank,
            torch.cuda.current_stream(self.device),
        )

    def _qkv_gemm_and_a2a(
        self,
        rows: int,
        q: torch.Tensor,
        s: torch.Tensor,
        w_full: torch.Tensor,
        ws_full: torch.Tensor,
    ) -> torch.Tensor:
        from .stages.prefill_exchange import mxfp8_qkv_full_peer_slab

        p = self._qkv_pools
        next_slot_off = (self._qkv_seq & 1) * p.slot_bytes
        block = rows * 2560 * 2
        out = torch.empty(
            (WORLD * rows, 2560), dtype=torch.bfloat16, device=self.device
        )
        my_pool_slot = p.pool_ptrs[p.rank] + next_slot_off
        c_ptrs = [
            out.data_ptr() + p.rank * block if r == p.rank else my_pool_slot + r * block
            for r in range(WORLD)
        ]
        mxfp8_qkv_full_peer_slab(
            q, s, w_full, ws_full, c_ptrs, store_nt=True, plain_grid=False
        )
        self._qkv_a2a_pull(out.data_ptr(), block)
        return out

    def input_gather_qkv(
        self, x: torch.Tensor, w_full: torch.Tensor, ws_full: torch.Tensor
    ) -> torch.Tensor:
        rows = x.shape[0]
        q, s = shard_compute("input", x)
        return self._qkv_gemm_and_a2a(rows, q, s, w_full, ws_full)

    def ffn_norm_qkv_a2a(
        self, ffn_out, residual, norm_weight, eps, w_full, ws_full, shared_local=None
    ):
        rows = residual.shape[0]
        if isinstance(ffn_out, tuple):
            assert shared_local is not None
            if self._shared_pending:
                torch.cuda.current_stream(self.device).wait_event(self._ev_shared_done)
                self._shared_pending = False
            q, s, r = self.rs.slots4_only_reduce_scatter_add_rmsnorm_mxfp8(
                ffn_out[0], shared_local, residual, norm_weight, eps
            )

        else:
            from .mxfp8_linear import gemma_add_rmsnorm_mxfp8_row_major

            q, s, r = gemma_add_rmsnorm_mxfp8_row_major(
                self.rs.reduce_scatter(ffn_out), residual, norm_weight, eps
            )
        projected = self._qkv_gemm_and_a2a(rows, q, s, w_full, ws_full)
        return projected, r

    def supports(self, num_tokens: int) -> bool:
        """Whether a ``num_tokens`` call fits the communicators."""
        return 0 < num_tokens <= self.max_tokens

    def warm_up(
        self, o_weight: torch.Tensor, o_scale: torch.Tensor, moe_weights=None
    ) -> None:
        """Compile every compute variant the phases launch, before serving (module docstring): ``o_weight`` /
        ``o_scale`` a layer's preshuffled o_proj_full (``mxfp8_linear.py``), ``moe_weights`` a MoE layer's ``MoeWeights``
        (the dispatch depends on shapes only, so one layer serves all)."""
        dev = self.device
        x = torch.zeros((MIN_ROWS, H), dtype=torch.bfloat16, device=dev)
        shard_compute("input", x)
        codes = torch.zeros((MIN_ROWS, WORLD * Q), dtype=_FP8, device=dev)
        sc = torch.full((MIN_ROWS, WORLD * Q // 32), 127, dtype=torch.uint8, device=dev)
        shard_compute("dense", codes, sc, o_weight, o_scale)
        pack(torch.zeros((ROW_ALIGN, Q), dtype=torch.bfloat16, device=dev))
        if moe_weights is not None:
            from .experts import mxfp4_moe

            w = torch.zeros(H, dtype=torch.bfloat16, device=dev)
            compact, _ = shard_compute(
                "moe", codes, sc, o_weight, o_scale, x, w, 1e-6, moe_weights=moe_weights
            )
            # the consumer of the gathered payload: its compact partials mode
            mxfp4_moe(compact, moe_weights, return_partials=True)
            from .experts import MoeInput

            local_m, _ = shard_compute(
                "moe_local_shared",
                codes,
                sc,
                o_weight,
                o_scale,
                x,
                w,
                1e-6,
                moe_weights=moe_weights,
            )
            # Warm up routed-only MoeInput path (shared_codes=None) at gathered size (WORLD * MIN_ROWS = 2048 >= 513)
            mxfp4_moe(
                MoeInput(
                    local_m.routed_codes.repeat(WORLD, 1),
                    local_m.routed_scales.repeat(WORLD, 1),
                    local_m.topk_weights.repeat(WORLD, 1),
                    local_m.topk_ids.repeat(WORLD, 1),
                    None,
                    None,
                ),
                moe_weights,
                return_partials=True,
            )
        torch.accelerator.synchronize()

    def _gathered(self, rows: int, cols: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty((WORLD * rows, cols), dtype=dtype, device=self.device)

    def _unpacked(
        self, attn_output: torch.Tensor, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """This rank's heads of every token ``[t, Q]`` -> the o_proj input of this rank's rows: codes ``[rows, 4 Q]``,
        scales in o_proj_full's GEMM layout."""

        t, d = attn_output.shape
        padded = WORLD * rows
        assert d == Q and t <= padded, (attn_output.shape, rows)
        coll = Collectives(self.pools, 0)
        coll.bind(torch.cuda.current_stream(self.device))
        send = coll.alloc((padded, ROW_BYTES), torch.uint8)
        assert send is not None, (
            "the all-to-all slot is sized for every call up to max_tokens"
        )
        pack(attn_output, out=send[:t])
        send[t:].zero_()
        return self.a2a.all_to_all_unpack_shuffled(coll, send)

    def attention_moe(
        self,
        attn_output,
        o_weight,
        o_scale,
        residual,
        norm_weight,
        eps,
        moe_weights,
        shared_full=None,
    ):
        """The o_proj, the post-attention norm and the MoE input preparation of this rank's rows (``residual`` its
        ``[rows, H]`` residual shard) -> (``MoeInputCompact`` or routed-only ``MoeInput`` + ``shared_local``, new residual)."""
        from .experts import MoeInput, MoeInputCompact

        rows = residual.shape[0]
        xq, xs = self._unpacked(attn_output, rows)
        if shared_full is not None:
            from .experts import side_stream
            from .stages.shared_expert import shared_dense_full

            local, r = shard_compute(
                "moe_local_shared",
                xq,
                xs,
                o_weight,
                o_scale,
                residual,
                norm_weight,
                eps,
                moe_weights=moe_weights,
            )
            rfields = [
                local.routed_codes,
                local.routed_scales,
                local.topk_weights,
                local.topk_ids,
            ]
            outs = [self._gathered(rows, cols, dtype) for cols, dtype in _ROUTED]
            sh_box = [None]

            def _run_shared():
                cur = torch.cuda.current_stream(self.device)
                ss = side_stream(self.device)
                self._ev_shared_start.record(cur)
                ss.wait_event(self._ev_shared_start)
                sh_box[0] = shared_dense_full(
                    local.shared_codes, local.shared_scales, shared_full, stream=ss
                )
                self._ev_shared_done.record(ss)
                self._shared_pending = True

            self.ag.all_gather(outs, rfields, between=_run_shared)
            return MoeInput(*outs, shared_codes=None, shared_scales=None), r, sh_box[0]

        outs = [self._gathered(rows, cols, dtype) for cols, dtype in _COMPACT]
        local, r = shard_compute(
            "moe",
            xq,
            xs,
            o_weight,
            o_scale,
            residual,
            norm_weight,
            eps,
            moe_weights=moe_weights,
        )
        self.ag.all_gather(outs, list(local.tensors()))
        return MoeInputCompact(*outs), r

    def attention_dense(
        self, attn_output, o_weight, o_scale, residual, norm_weight, eps
    ):
        """The o_proj and the post-attention norm + MXFP8 quant of this rank's rows -> (codes ``[4 rows, H]``, scales,
        the new residual shard): the dense MLP's input of every token."""
        rows = residual.shape[0]
        codes, scales = (
            self._gathered(rows, H, _FP8),
            self._gathered(rows, H // 32, torch.uint8),
        )
        xq, xs = self._unpacked(attn_output, rows)
        h = shard_compute("dense", xq, xs, o_weight, o_scale)
        _, _, r = self.norm_gather.norm_all_gather(
            h, residual, norm_weight, eps, q_out=codes, scale_out=scales
        )
        return codes, scales, r

    def ffn_reduce_scatter(self, ffn_out) -> torch.Tensor:
        """Reduce the final FFN outputs to this rank's BF16 residual shard."""
        if isinstance(ffn_out, tuple):
            return self.rs.slots4_reduce_scatter(*ffn_out)
        return self.rs.reduce_scatter(ffn_out)

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's bf16 rows ``[rows, H]`` -> every token's ``[4 rows, H]``."""
        out = self._gathered(x.shape[0], x.shape[1], x.dtype)
        self.ag.all_gather([out], [x])
        return out


# Sequence-parallel prefill using SDMA for two overlapping microbatches.
#
# Each lane owns its buffers, copy engines and handoff sequence. An exchange
# arms the transfer, yields to the other microbatch, then waits before use.
# The dense path gathers packed codes. The expert path exchanges the compact
# routing payload and reduces the results into the next QKV projection.
#
# A region is safe to reuse after an intervening exchange with every peer.
# Final output and DSpark gathers can run consecutively, so they alternate
# between two dedicated regions separate from the last reduce-scatter.

A2A, COMPACT, RS, CODES, GATHER0, GATHER1 = range(6)
_UNPACK_WGS = 256
_READY = 0x7FFFFFFF  # the unpack's flag words: always at or past any sequence number


def _field_bytes(cols, dtype) -> int:
    return cols * torch.empty((), dtype=dtype).element_size()


def _compact_offsets(rows: int) -> list[int]:
    offs, off = [], 0
    for cols, dtype in _COMPACT:
        offs.append(off)
        off = _round_up(off + WORLD * rows * _field_bytes(cols, dtype), 256)
    return offs + [off]


def _routed_offsets(rows: int) -> list[int]:
    offs, off = [], 0
    for cols, dtype in _ROUTED:
        offs.append(off)
        off = _round_up(off + WORLD * rows * _field_bytes(cols, dtype), 256)
    return offs + [off]


def _codes_offsets(rows: int) -> tuple[int, int]:
    """(scales offset, total) of the codes region at ``rows``: codes [4 rows, H] e4m3, scales [4 rows, H / 32]."""
    s = _round_up(WORLD * rows * H, 256)
    return s, s + WORLD * rows * (H // 32)


def _noop():
    pass


_INT8_RS_ROWB = H + (H // 32) * 2  # 6528 B


@functools.cache
def _copy6_compact_kernel():
    from .stages.prefill_exchange import compile_copy6_compact

    return compile_copy6_compact()


@functools.cache
def _copy4_routed_kernel():
    from .stages.prefill_exchange import compile_copy4_routed

    return compile_copy4_routed()


@functools.cache
def _stage_rows_only_int8_kernel():
    from .stages.prefill_exchange import compile_slots4_only_stage_rows_int8

    return compile_slots4_only_stage_rows_int8()


@functools.cache
def _sum_norm_ptrs_int8_shared_kernel():
    from .stages.prefill_exchange import compile_sum4_ptrs_int8_add_shared_rmsnorm_mxfp8

    return compile_sum4_ptrs_int8_add_shared_rmsnorm_mxfp8()


class SdmaSeqParallelHandoffs:
    """The phases of ``SeqParallelHandoffs`` (same signatures, plus ``between``) on SDMA pushes, sized for
    ``max_tokens`` tokens per call. Collective: every rank of the four-rank ``cpu_group`` constructs it at the same
    point; it compiles the local kernels the transport adds (no collective in their warm-up)."""

    def __init__(
        self,
        rank: int,
        cpu_group,
        device: torch.device,
        max_tokens: int = MAX_TOKENS,
        preferred_engines=None,
    ):

        assert 0 < max_tokens <= MAX_TOKENS, max_tokens
        device = torch.device(device)
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device, self.rank = device, rank
        self.max_tokens = max_tokens
        self.rows = shard_rows(max_tokens)
        self.padded = WORLD * self.rows
        r = self.rows
        sizes = [0] * 6
        sizes[A2A] = WORLD * r * ROW_BYTES
        sizes[COMPACT] = _compact_offsets(r)[-1]
        sizes[RS] = WORLD * r * H * 2
        sizes[CODES] = _codes_offsets(r)[1]
        sizes[GATHER0] = sizes[GATHER1] = WORLD * r * H * 2
        self.t = SdmaPush(
            rank, cpu_group, device, sizes, preferred_engines=preferred_engines
        )
        self.ready = torch.full((64,), _READY, dtype=torch.int32, device=device)
        self.zero_counter = torch.zeros(1, dtype=torch.int32, device=device)
        self._gathers = 0
        self._warm_transport()
        torch.accelerator.synchronize()

    def supports(self, num_tokens: int) -> bool:
        return 0 < num_tokens <= self.max_tokens

    # -- local kernels -------------------------------------------------------------------------------------------

    @staticmethod
    def _kernels():
        from .stages.prefill_exchange import _unpack_kernel

        return _unpack_kernel(_UNPACK_WGS, False), _stage_rows(), compile_sum4()

    def _warm_transport(self) -> None:
        """Compile the local kernels the SDMA phases launch (zero payloads, no collective)."""
        from .mxfp8_linear import gemma_add_rmsnorm_mxfp8_row_major

        dev, rows = self.device, ROW_ALIGN
        send = torch.zeros((WORLD * rows, ROW_BYTES), dtype=torch.uint8, device=dev)
        self._unpack(
            [send[p * rows : (p + 1) * rows].data_ptr() for p in range(WORLD)], rows
        )
        slots = torch.zeros((WORLD * rows, 4, H), dtype=torch.bfloat16, device=dev)
        stage = self._stage(slots, slots[:, 0].contiguous())
        res = torch.zeros((rows, H), dtype=torch.bfloat16, device=dev)
        w = torch.zeros(H, dtype=torch.bfloat16, device=dev)
        q = torch.empty((rows, H), dtype=_FP8, device=dev)
        s = torch.empty((rows, H // 32), dtype=torch.uint8, device=dev)
        stage_o8 = self._stage_only_int8(slots)
        f = self.ready.data_ptr()
        self._sum_norm_ptrs_int8_shared(
            [stage_o8.data_ptr() + p * rows * _INT8_RS_ROWB for p in range(WORLD)],
            res,
            res,
            w,
            1e-6,
            q,
            s,
            wait_flags=(f, f, f),
            wait_seq=1,
        )
        out = self._sum4(
            [stage.data_ptr() + p * rows * H * 2 for p in range(WORLD)], rows
        )
        gemma_add_rmsnorm_mxfp8_row_major(out, res, w, 1e-6)

        dsrcs = [
            torch.zeros((rows, cols), dtype=dt, device=dev) for cols, dt in _COMPACT
        ]
        ddsts = [
            torch.empty((rows, cols), dtype=dt, device=dev) for cols, dt in _COMPACT
        ]
        args12 = []
        for s_t, d_t in zip(dsrcs, ddsts):
            args12.extend((s_t.data_ptr(), d_t.data_ptr()))
        run_compiled(
            _copy6_compact_kernel(), rows, *args12, torch.cuda.current_stream(dev)
        )
        rsrcs = [
            torch.zeros((rows, cols), dtype=dt, device=dev) for cols, dt in _ROUTED
        ]
        rdsts = [
            torch.empty((rows, cols), dtype=dt, device=dev) for cols, dt in _ROUTED
        ]
        args8 = []
        for s_t, d_t in zip(rsrcs, rdsts):
            args8.extend((s_t.data_ptr(), d_t.data_ptr()))
        run_compiled(
            _copy4_routed_kernel(), rows, *args8, torch.cuda.current_stream(dev)
        )

    def _unpack(
        self, srcs: list[int], rows: int, flags: list[int] | None = None, seq: int = 1
    ):
        """Codes ``[rows, 4 Q]`` + scales in o_proj_full's layout from the four ranks' packed blocks at ``srcs``."""

        unpack = self._kernels()[0]
        codes = torch.empty((rows, WORLD * Q), dtype=torch.uint8, device=self.device)
        scales = torch.empty(
            (_round_up(rows, 32), WORLD * Q // 32),
            dtype=torch.uint8,
            device=self.device,
        )
        if flags is None:
            f = self.ready.data_ptr()
            f0 = f1 = f2 = f3 = f
        else:
            f0, f1, f2, f3 = flags
        run_compiled(unpack, codes.data_ptr(), scales.data_ptr(), *srcs, f0, f1, f2, f3, 0, seq, self.rank, rows, self.t.guard,
                      torch.cuda.current_stream(self.device))  # fmt: skip
        return codes.view(_FP8), scales

    def _stage(self, slots, shared) -> torch.Tensor:
        """Slot sum + shared of every token -> a bf16 ``[4 rows, H]`` stage buffer (``slots4_stage_rows``)."""

        total = slots.shape[0]
        assert (
            slots.shape == (total, 4, H)
            and shared.shape == (total, H)
            and total % WORLD == 0
        )
        for x in (slots, shared):
            assert (
                x.dtype == torch.bfloat16
                and x.is_contiguous()
                and x.device == self.device
            )
        stage = torch.empty((total, H), dtype=torch.bfloat16, device=self.device)
        run_compiled(self._kernels()[1], slots.data_ptr(), shared.data_ptr(), stage.data_ptr(), self.zero_counter, 0,
                      total, torch.cuda.current_stream(self.device))  # fmt: skip
        return stage

    def _stage_only_int8(self, slots) -> torch.Tensor:
        """4-slot routed sum (no shared) + block-32 BF16-scale INT8 -> ``[4 rows, 6528]`` uint8."""

        total = slots.shape[0]
        assert slots.shape == (total, 4, H) and total % WORLD == 0
        assert (
            slots.dtype == torch.bfloat16
            and slots.is_contiguous()
            and slots.device == self.device
        )
        stage = torch.empty(
            (total, _INT8_RS_ROWB), dtype=torch.uint8, device=self.device
        )
        run_compiled(_stage_rows_only_int8_kernel(), slots.data_ptr(), stage.data_ptr(),
                      total, torch.cuda.current_stream(self.device))  # fmt: skip
        return stage

    def _sum_norm_ptrs_int8_shared(
        self,
        srcs: list[int],
        shared_local,
        residual,
        weight,
        eps,
        q,
        scale,
        wait_flags: tuple[int, int, int] | None = None,
        wait_seq: int = 0,
    ):
        """Persistent 6-wave ``sum4_ptrs_int8_add_shared_rmsnorm_mxfp8`` with optional fused 3-peer SDMA RS wait."""

        rows = residual.shape[0]
        assert (
            residual.shape == (rows, H)
            and residual.dtype == torch.bfloat16
            and residual.is_contiguous()
        )
        assert (
            shared_local.shape == (rows, H)
            and shared_local.dtype == torch.bfloat16
            and shared_local.is_contiguous()
        )
        assert weight.shape == (H,) and weight.dtype == torch.bfloat16
        res_out = torch.empty_like(residual)
        if wait_flags is None:
            f0 = f1 = f2 = self.ready.data_ptr()
            wseq = 0
        else:
            f0, f1, f2 = wait_flags
            wseq = int(wait_seq)
        run_compiled(_sum_norm_ptrs_int8_shared_kernel(), *srcs, shared_local.data_ptr(), residual.data_ptr(),
                      weight.data_ptr(), q.data_ptr(), scale.data_ptr(), res_out.data_ptr(), q.numel(), scale.numel(),
                      rows, H, H, struct.unpack("<i", struct.pack("<f", eps))[0],
                      f0, f1, f2, wseq, self.t.guard,
                      torch.cuda.current_stream(self.device))  # fmt: skip
        return res_out

    def _sum4(self, srcs: list[int], rows: int) -> torch.Tensor:
        """The fixed-order sum of four bf16 ``[rows, H]`` slabs at ``srcs`` (the reduce-scatter's ``sum4``)."""

        out = torch.empty((rows, H), dtype=torch.bfloat16, device=self.device)
        run_compiled(
            self._kernels()[2],
            out.data_ptr(),
            *srcs,
            rows * H * 2,
            torch.cuda.current_stream(self.device),
        )
        return out

    # -- pushes --------------------------------------------------------------------------------------------------

    def _region_view(self, k, off, shape, dtype) -> torch.Tensor:
        n = 1
        for d in shape:
            n *= d
        nbytes = n * _field_bytes(1, dtype)
        return self.t.region(k)[off : off + nbytes].view(dtype).view(shape)

    def _peers(self):
        return [p for p in range(WORLD) if p != self.rank]

    def _gather_push(self, k, fields, rows, between, keep=()):
        """Push this rank's ``fields`` = [(src address, field offset in region k, bytes per row)] to every peer's
        slot ``rank`` of each field, call ``between``, wait."""
        items = [
            (p, src, off + self.rank * rows * n, rows * n)
            for p in self._peers()
            for src, off, n in fields
        ]
        seq = self.t.push(k, items, keep=keep)
        between()
        self.t.wait(k, seq)

    def _codes_slot(self, rows):
        """This rank's slot of the codes region: (codes [rows, H], scales [rows, H / 32])."""
        s_off, _ = _codes_offsets(rows)
        me = slice(self.rank * rows, (self.rank + 1) * rows)
        codes = self._region_view(CODES, 0, (WORLD * rows, H), _FP8)
        scales = self._region_view(CODES, s_off, (WORLD * rows, H // 32), torch.uint8)
        return codes[me], scales[me]

    # -- phases --------------------------------------------------------------------------------------------------

    def _codes_gather_slot(self, rows, between):
        """Push the codes region's own slot, already written by a local kernel."""
        s_off, _ = _codes_offsets(rows)
        mine_c, mine_s = self._codes_slot(rows)
        self._gather_push(
            CODES,
            [(mine_c.data_ptr(), 0, H), (mine_s.data_ptr(), s_off, H // 32)],
            rows,
            between,
        )
        codes = self._region_view(CODES, 0, (WORLD * rows, H), _FP8)
        scales = self._region_view(CODES, s_off, (WORLD * rows, H // 32), torch.uint8)
        return codes, scales

    def _unpacked(self, attn_output, rows, between):
        t, d = attn_output.shape
        padded = WORLD * rows
        if attn_output.dtype == torch.uint8 and d == ROW_BYTES:
            assert t == padded and attn_output.is_contiguous(), (
                attn_output.shape,
                rows,
            )
            send = attn_output
        else:
            assert d == Q and t <= padded, (attn_output.shape, rows)
            send = torch.empty(
                (padded, ROW_BYTES), dtype=torch.uint8, device=self.device
            )
            pack(attn_output, out=send[:t])
            send[t:].zero_()
        block = rows * ROW_BYTES
        items = [
            (p, send.data_ptr() + p * block, self.rank * block, block)
            for p in self._peers()
        ]
        seq = self.t.push(A2A, items, keep=(send,))
        between()
        region = self.t.region(A2A).data_ptr()
        srcs = [
            send.data_ptr() + p * block if p == self.rank else region + p * block
            for p in range(WORLD)
        ]
        if seq < (1 << 30):
            rflags = self.t._recv_flag[A2A]
            fready = self.ready.data_ptr()
            flags = [fready if p == self.rank else rflags[p] for p in range(WORLD)]
            out = self._unpack(srcs, rows, flags=flags, seq=seq)
            self.t.release_held()
            return out
        self.t.wait(A2A, seq)
        return self._unpack(srcs, rows)

    def attention_moe(
        self,
        attn_output,
        o_weight,
        o_scale,
        residual,
        norm_weight,
        eps,
        moe_weights,
        between=_noop,
        shared_full=None,
    ):
        from .experts import MoeInput, MoeInputCompact

        rows = residual.shape[0]
        xq, xs = self._unpacked(attn_output, rows, between)
        if shared_full is not None:
            from .stages.shared_expert import shared_dense_full

            local, r = shard_compute(
                "moe_local_shared",
                xq,
                xs,
                o_weight,
                o_scale,
                residual,
                norm_weight,
                eps,
                moe_weights=moe_weights,
            )
            rfields = (
                local.routed_codes,
                local.routed_scales,
                local.topk_weights,
                local.topk_ids,
            )
            offs = _routed_offsets(rows)
            outs, items, args8 = [], [], []
            reg_base = self.t.region(COMPACT).data_ptr()
            for (cols, dtype), off, x in zip(_ROUTED, offs, rfields):
                assert (
                    x.shape == (rows, cols) and x.dtype == dtype and x.is_contiguous()
                ), (x.shape, x.dtype)
                out = self._region_view(COMPACT, off, (WORLD * rows, cols), dtype)
                fb = _field_bytes(cols, dtype)
                args8.extend((x.data_ptr(), reg_base + off + self.rank * rows * fb))
                outs.append(out)
                items.append((x.data_ptr(), off, fb))
            run_compiled(
                _copy4_routed_kernel(),
                rows,
                *args8,
                torch.cuda.current_stream(self.device),
            )
            # In 2-lane DBO (between is not _noop), run local TP1 shared_dense_full before arming
            # COMPACT SDMA push so P2_COMPACT does not collide on the same 3 xGMI links with the
            # other lane's in-flight P3_RS / P4_QKV transfers (-4.1 to -4.5 ms Dense FFN / -3.5 to -8.2 ms 32K prefill).
            push_items = [
                (p, src, off + self.rank * rows * n, rows * n)
                for p in self._peers()
                for src, off, n in items
            ]
            if between is not _noop:
                shared_local = shared_dense_full(
                    local.shared_codes, local.shared_scales, shared_full
                )
                seq = self.t.push(COMPACT, push_items, keep=rfields)
                between()
                self.t.wait(COMPACT, seq)
            else:
                seq = self.t.push(COMPACT, push_items, keep=rfields)
                shared_local = shared_dense_full(
                    local.shared_codes, local.shared_scales, shared_full
                )
                self.t.wait(COMPACT, seq)
            return (
                MoeInput(*outs, shared_codes=None, shared_scales=None),
                r,
                shared_local,
            )

        local, r = shard_compute(
            "moe",
            xq,
            xs,
            o_weight,
            o_scale,
            residual,
            norm_weight,
            eps,
            moe_weights=moe_weights,
        )
        fields = list(local.tensors())
        offs = _compact_offsets(rows)
        outs, items = [], []
        me = slice(self.rank * rows, (self.rank + 1) * rows)
        use_c6 = len(fields) == 6
        args12 = []
        reg_base = self.t.region(COMPACT).data_ptr()
        for (cols, dtype), off, x in zip(_COMPACT, offs, fields):
            assert x.shape == (rows, cols) and x.dtype == dtype and x.is_contiguous(), (
                x.shape,
                x.dtype,
            )
            out = self._region_view(COMPACT, off, (WORLD * rows, cols), dtype)
            fb = _field_bytes(cols, dtype)
            if use_c6:
                args12.extend((x.data_ptr(), reg_base + off + self.rank * rows * fb))
            else:
                out[me].copy_(x)
            outs.append(out)
            items.append((x.data_ptr(), off, fb))
        if use_c6:
            run_compiled(
                _copy6_compact_kernel(),
                rows,
                *args12,
                torch.cuda.current_stream(self.device),
            )
        self._gather_push(COMPACT, items, rows, between, keep=tuple(fields))
        return MoeInputCompact(*outs), r

    def attention_dense(
        self, attn_output, o_weight, o_scale, residual, norm_weight, eps, between=_noop
    ):
        from .mxfp8_linear import gemma_add_rmsnorm_mxfp8_row_major

        rows = residual.shape[0]
        xq, xs = self._unpacked(attn_output, rows, between)
        h = shard_compute("dense", xq, xs, o_weight, o_scale)
        q, s = self._codes_slot(rows)
        _, _, r = gemma_add_rmsnorm_mxfp8_row_major(
            h, residual, norm_weight, eps, q_out=q, scale_out=s
        )
        codes, scales = self._codes_gather_slot(rows, between)
        return codes, scales, r

    def _reduce_scatter_push_bytes(
        self, full: torch.Tensor, rows: int, row_bytes: int, between, wait: bool = True
    ):
        block = rows * row_bytes
        items = [
            (p, full.data_ptr() + p * block, self.rank * block, block)
            for p in self._peers()
        ]
        seq = self.t.push(RS, items, keep=(full,))
        between()
        region = self.t.region(RS).data_ptr()
        srcs = [
            full.data_ptr() + p * block if p == self.rank else region + p * block
            for p in range(WORLD)
        ]
        if wait:
            self.t.wait(RS, seq)
            return srcs
        return srcs, seq

    def _reduce_scatter_push(self, full: torch.Tensor, rows, between):
        """Block p of this rank's bf16 ``[4 rows, H]`` ``full`` -> slot ``rank`` of peer p's reduce-scatter region;
        returns the region's four slabs' addresses with this rank's own block read from ``full``."""
        return self._reduce_scatter_push_bytes(full, rows, H * 2, between)

    def _qkv_a2a(
        self,
        rows: int,
        q: torch.Tensor,
        s: torch.Tensor,
        w_full: torch.Tensor,
        ws_full: torch.Tensor,
        between,
    ) -> torch.Tensor:
        """Run the fused [rows, 10240] QKV-Full MXFP8 GEMM into 4 peer slabs (local slab directly into
        CODES region, 3 remote slabs into contiguous send buf), then SDMA-push 31.46 MB QKV A2A."""
        from .stages.prefill_exchange import mxfp8_qkv_full_peer_slab

        block = rows * 2560 * 2
        reg_ptr = self.t.region(CODES).data_ptr()
        send = torch.empty(
            (WORLD - 1, rows, 2560), dtype=torch.bfloat16, device=self.device
        )
        peers = self._peers()
        c_ptrs = [0] * WORLD
        c_ptrs[self.rank] = reg_ptr + self.rank * block
        items = []
        for idx, p in enumerate(peers):
            src_ptr = send.data_ptr() + idx * block
            c_ptrs[p] = src_ptr
            items.append((p, src_ptr, self.rank * block, block))
        mxfp8_qkv_full_peer_slab(
            q, s, w_full, ws_full, c_ptrs, store_nt=True, plain_grid=False
        )
        seq = self.t.push(CODES, items, keep=(send,))
        between()
        self.t.wait(CODES, seq)
        return self._region_view(CODES, 0, (WORLD * rows, 2560), torch.bfloat16)

    def input_gather_qkv(
        self,
        x: torch.Tensor,
        w_full: torch.Tensor,
        ws_full: torch.Tensor,
        between=_noop,
    ) -> torch.Tensor:
        rows = x.shape[0]
        q, s = shard_compute("input", x)
        return self._qkv_a2a(rows, q, s, w_full, ws_full, between)

    def ffn_norm_qkv_a2a(
        self,
        ffn_out,
        residual,
        norm_weight,
        eps,
        w_full,
        ws_full,
        between=_noop,
        shared_local=None,
    ):
        rows = residual.shape[0]
        q = torch.empty((rows, H), dtype=_FP8, device=self.device)
        s = torch.empty(
            (_round_up(rows, 32), H // 32), dtype=torch.uint8, device=self.device
        )
        if isinstance(ffn_out, tuple):
            assert shared_local is not None
            stage = self._stage_only_int8(ffn_out[0])
            srcs, seq = self._reduce_scatter_push_bytes(
                stage, rows, _INT8_RS_ROWB, between, wait=False
            )
            rflags = self.t._recv_flag[RS]
            p0, p1, p2 = self.t._other_peers
            r = self._sum_norm_ptrs_int8_shared(
                srcs,
                shared_local,
                residual,
                norm_weight,
                eps,
                q,
                s,
                wait_flags=(rflags[p0], rflags[p1], rflags[p2]),
                wait_seq=seq,
            )
            self.t.release_held()

        else:
            from .mxfp8_linear import gemma_add_rmsnorm_mxfp8_row_major

            assert (
                ffn_out.dtype == torch.bfloat16
                and ffn_out.is_contiguous()
                and ffn_out.shape == (WORLD * rows, H)
            )
            summed = self._sum4(self._reduce_scatter_push(ffn_out, rows, between), rows)
            _, _, r = gemma_add_rmsnorm_mxfp8_row_major(
                summed, residual, norm_weight, eps, q_out=q, scale_out=s
            )
        projected = self._qkv_a2a(rows, q, s, w_full, ws_full, between)
        return projected, r

    def ffn_reduce_scatter(self, ffn_out, between=_noop) -> torch.Tensor:
        if isinstance(ffn_out, tuple):
            full = self._stage(*ffn_out)
        else:
            full = ffn_out
            assert (
                full.dtype == torch.bfloat16
                and full.is_contiguous()
                and full.shape[1] == H
            )
        rows = full.shape[0] // WORLD
        return self._sum4(self._reduce_scatter_push(full, rows, between), rows)

    def gather(
        self, x: torch.Tensor, between=_noop, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        rows, cols = x.shape
        assert cols == H and x.dtype == torch.bfloat16 and x.is_contiguous()
        k = GATHER0 if self._gathers % 2 == 0 else GATHER1
        self._gathers += 1
        buf = self._region_view(k, 0, (WORLD * rows, H), torch.bfloat16)
        buf[self.rank * rows : (self.rank + 1) * rows].copy_(x)
        self._gather_push(k, [(x.data_ptr(), 0, H * 2)], rows, between, keep=(x,))
        if out is not None:
            n = out.shape[0]
            assert (
                out.shape == (n, H)
                and n <= WORLD * rows
                and out.dtype == torch.bfloat16
            )
            out.copy_(buf[:n])
            return out
        return buf.clone()

    def warm_up(self, o_weight, o_scale, moe_weights=None) -> None:
        """The compute variants (``SeqParallelHandoffs.warm_up``: the same registered entries)."""

        SeqParallelHandoffs.warm_up(self, o_weight, o_scale, moe_weights)

    def close(self):
        self.t.close()

    def drain(self) -> None:
        """Host: every push done; the held sources dropped."""
        self.t.drain()


# One eager prefill lane and an optional pair with disjoint SDMA engines.


def _runtime_error(group, device, paired):
    """Check all ranks before allocating shared buffers or waiting on peers."""
    import ctypes
    import os

    def address(symbol):
        return ctypes.cast(symbol, ctypes.c_void_p).value

    error = None
    try:
        torch_lib = ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)
        handles = [launch.ipc_runtime()]
        if paired:
            handles.append(hip())
            if address(hsa().hsa_init) != address(torch_lib.hsa_init):
                raise RuntimeError("SDMA and PyTorch selected different HSA runtimes")

        stream = torch.cuda.Stream(device=device)
        stream.synchronize()
        for lib in handles:
            # Ordinal alone can match even with the wrong runtime on device 0.
            if address(lib.hipGetDevice) != address(torch_lib.hipGetDevice):
                raise RuntimeError("IPC and PyTorch selected different HIP runtimes")
            ordinal = ctypes.c_int(-1)
            rc = lib.hipGetDevice(ctypes.byref(ordinal))
            stream_rc = lib.hipStreamQuery(ctypes.c_void_p(stream.cuda_stream))
            if rc or ordinal.value != device.index or stream_rc:
                raise RuntimeError(
                    f"HIP IPC verification failed {rc=} {stream_rc=} "
                    f"ordinal={ordinal.value} expected={device.index}"
                )
    except Exception as exc:
        error = repr(exc)
    errors = exchange(error, dist.get_rank(group), group)
    return next((error for error in errors if error), None)


class PrefillExchange:
    def __init__(self, group, projection, experts, max_rows, paired):
        self.rank = dist.get_rank(group)
        self.projection, self.experts = projection, experts
        self.args = (self.rank, group, projection.weight.device)
        self.max_rows, self.paired = max_rows, paired
        self.single = SeqParallelHandoffs(*self.args, max_rows)
        self.dual = []

    def warm_up(self):
        self.single.warm_up(
            self.projection.weight, self.projection.scales, self.experts
        )
        warmup_qkv_peer_slab(self.projection.weight.device)
        if self.paired and not self.dual:
            for engines in ((2, 4, 6), (3, 5, 7)):
                self.dual.append(
                    SdmaSeqParallelHandoffs(
                        *self.args, self.max_rows // 2, preferred_engines=engines
                    )
                )

    def blocker(self, x):
        if x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] != H:
            return f"expected a BF16 activation with {H} columns"
        if torch.cuda.is_current_stream_capturing():
            return "sequence-parallel handoffs require eager execution"
        return None

    def __call__(self, x):
        return shard(x, self.rank)

    def close(self):
        for lane in reversed(self.dual):
            lane.close()
        self.single.close()


def prepare(group, projection, experts, max_rows, *, paired, overlap):
    """Bind a four-rank prefill lane and optionally two staggered lanes.

    Pushes copy bytes. The slot reduction rounds to BF16 and then to MXFP8.
    test_minimax_m31_prefill_exchange.py checks both exactly."""
    from .experts import set_dbo_query

    device = projection.weight.device
    if dist.get_world_size(group) != WORLD:
        return f"sequence-parallel handoffs require {WORLD} peers"
    if error := _runtime_error(group, device, paired):
        return error
    set_dbo_query(overlap)
    return PrefillExchange(group, projection, experts, max_rows, paired)
