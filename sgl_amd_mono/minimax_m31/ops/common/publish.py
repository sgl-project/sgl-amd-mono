# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Publish the next IPC slot once every producer's system stores retire."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm

from . import buffer_ops as bo
from .device import _global_i32_ptr

SYS_CM = 0x11  # sc0 sc1: system scope


def flag_add(addr_i64, v):
    """Atomic add at system scope on an uncached word; returns the old value."""
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.add,
            _global_i32_ptr(addr_i64).llvm_ptr,
            fx.Int32(v).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="",
            alignment=4,
        ).result
    )


@flyc.jit
def publish_after_stores(flag, counter, groups):
    # Each group contributes one ticket. The last group publishes the
    # device sequence so consumers can also find the slot on graph replay.
    fx.rocdl.s_waitcnt(vmcnt=0)
    fx.gpu.barrier()
    if fx.thread_idx.x == 0:
        ticket = flag_add(flag + 4, 1)
        if ticket == groups - 1:
            flag_add(flag + 4, -groups)
            seq = fx.Int32(counter[0]) + 1
            counter[0] = seq
            slot = bo.create_buffer_resource_from_addr(flag, num_records_bytes=64)
            bo.buffer_store(seq, slot, 0, cache_modifier=SYS_CM)
