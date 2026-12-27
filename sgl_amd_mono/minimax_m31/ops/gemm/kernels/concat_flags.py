# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""System-scope epoch flags, copied from the all-reduce family."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm

from ...common import peers
from ...common.device import _gptr


def _flag_store(addr, v):
    """An atomic exchange at system scope (write-through)."""
    _llvm.AtomicRMWOp(
        _llvm.AtomicBinOp.xchg,
        _gptr(addr).llvm_ptr,
        fx.Int32(v).ir_value(),
        _llvm.AtomicOrdering.release,
        syncscope="",
        alignment=4,
    )


def _flag_read(addr):
    """An atomic add of 0 at system scope (a spin on it is never hoisted)."""
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.add,
            _gptr(addr).llvm_ptr,
            fx.Int32(0).ir_value(),
            _llvm.AtomicOrdering.acquire,
            syncscope="",
            alignment=4,
        ).result
    )


def _spin(mine, a, e):
    def load():
        return _flag_read(a)

    def pending(value):
        # Epoch differences stay signed so wraparound is well defined.
        return (value - e) < 0

    peers.wait(mine + fx.Int64(16), load, pending)
