# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Workgroup rendezvous for one split vocabulary row on gfx950."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr.typing import T

from sgl_amd_mono.minimax_m31.ops.common.guards import wait_local

I = fx.Int32


def _gptr_i32(addr):
    return fx.inttoptr(
        fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4),
        addr,
    )


def _atomic(addr, op, value):
    return I(
        _llvm.AtomicRMWOp(
            op,
            _gptr_i32(addr).llvm_ptr,
            I(value).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        ).result
    )


def arrive_and_wait(addr, threshold):
    """Keep the atomic used for publication and bound the subsequent polling."""
    _atomic(addr, _llvm.AtomicBinOp.add, 1)

    def load():
        return _atomic(addr, _llvm.AtomicBinOp.add, 0)

    def pending(value):
        return value < threshold

    wait_local(load, pending)
