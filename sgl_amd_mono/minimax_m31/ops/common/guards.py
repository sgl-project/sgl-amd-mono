# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from the plugin's common/{ops,guard,sync}.py and ROCm/ATOM at
# 97359d6 (MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.).
"""Bounded standalone gfx950 waits with no serving runtime dependency.

The first poll has the caller's acquire semantics. The timeout starts only on
the slow path. The device-wide clock counts at 100 MHz. Its 32-bit difference
covers over 21 seconds, longer than either deadline. An expired producer
cannot safely be skipped because its output can be a pointer.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from . import buffer_ops as bo

# A rank restoring a large host cache can pause for several seconds before
# it signals its peers. Intra-grid producers have no such dependency.
PEER_DEADLINE_TICKS = 1_000_000_000
LOCAL_DEADLINE_TICKS = 250_000_000
# gfx950 SC1 | SC0 for the cross-rank failure flags.
_CM_SYS = 17


def _clock():
    return fx.Int32(
        fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))
    )


def _stop_launch():
    # The same fail-stop as the whole-layer guard. Deliberately fault the
    # queue before any CTA consumes uninitialized output from a lost producer.
    p = fx.inttoptr(
        fx.Pointer[fx.Int32, fx.AddressSpace.Global, 4].ir_type, fx.Int64(0)
    )
    fx.generic_store(p, fx.Int32(1), volatile=True)


def _uniform(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v)))


def _notify_peers(record):
    # Slots 8..15 hold IPC pointers as seen by this rank. Every writer
    # has a separate flag on every GPU, including its own.
    words = bo.create_buffer_resource_from_addr(record, num_records_bytes=80)
    rank = _uniform(bo.buffer_load(words, 7, vec_width=1, dtype=T.i32))
    for p in range_constexpr(4):
        peer = fx.Vector(bo.buffer_load(words, 8 + 2 * p, vec_width=2, dtype=T.i32))
        addr = (fx.Int64(_uniform(peer[1])) << 32) | fx.Int64(
            fx.Uint32(_uniform(peer[0]))
        )
        flags = bo.create_buffer_resource_from_addr(
            addr + fx.Int64(64), num_records_bytes=16
        )
        bo.buffer_store(fx.Int32(1), flags, rank, cache_modifier=_CM_SYS)
    rocdl.s_waitcnt(vmcnt=0)


def _failed(record):
    flags = bo.create_buffer_resource_from_addr(
        record + fx.Int64(64), num_records_bytes=16
    )
    v = fx.Vector(
        bo.buffer_load(flags, 0, vec_width=4, dtype=T.i32, cache_modifier=_CM_SYS)
    )
    return (v[0] | v[1] | v[2] | v[3]) != 0


def _first(load, first):
    return load() if first is None else first


@flyc.jit
def check_peer(record, polls, start):
    """Bound a caller's own ballot or workgroup-wide polling loop."""
    polls = _uniform(polls + 1)
    if (polls & 63) == 0:
        now = _clock()
        start = (polls == 64).select(now, start)
        if now - start > fx.Int32(PEER_DEADLINE_TICKS):
            _notify_peers(record)
            _stop_launch()
        if _failed(record):
            _stop_launch()
    return polls, start


@flyc.jit
def wait_peer(record, load, pending, first=None):
    """Abort on timeout or a peer failure. Recheck sticky flags every 64 polls."""
    v = _first(load, first)
    polls = fx.Int32(0)
    start = fx.Int32(0)
    while pending(v):
        rocdl.s_sleep(1)
        v = load()
        polls, start = check_peer(record, polls, start)
    return v


@flyc.jit
def wait_local(load, pending, first=None):
    """Intra-grid producer. No peer table, deadline buffer or status load."""
    v = _first(load, first)
    if pending(v):
        start = _clock()
        while pending(v):
            rocdl.s_sleep(1)
            v = load()
            if _clock() - start > fx.Int32(LOCAL_DEADLINE_TICKS):
                _stop_launch()
