# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/norm/allreduce_gemma_bf16_mxfp8_h6144/common.py
"""Bf16 reduction arithmetic and per-batch epoch handshakes.

ARR(row,rank) means that rank's previous read is done and its new input is
ready. RED(row) means the owner has published the reduced batch. Epochs live
on device and advance in graph replays. Every flag uses a separate 128-byte
line. Payload sums use fp32 with AITER's flush-to-zero, then round to bf16.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm

from ...common.device import _gptr
from ...common.h6144_layout import H
from .shared import _flag_store, sel4

WORLD = 4
SYS = 0x11  # sc0 | sc1: system-coherent loads, write-through stores
MAX_ROWS = 2048
MAX_Q = MAX_ROWS // WORLD
LINE = 32  # flag words per row: each row's flags in their own 128-byte line
ARR = 0  # flag word b * LINE + s
RED = MAX_ROWS * LINE  # flag word RED + b * LINE
FLAG_BYTES = 2 * MAX_ROWS * LINE * 4
RED_OFF = FLAG_BYTES
P1_OFF = RED_OFF + MAX_Q * H * 2
P1_ROWB = 6656  # 6144 B int8 codes + 384 B bf16 scales + 128 B pad
ONESHOT_ROWS = 8
ONESHOT_WFLAG_OFF = P1_OFF + MAX_ROWS * P1_ROWB
ONESHOT_WFLAG_BYTES = (ONESHOT_ROWS * WORLD * 128 + 4095) // 4096 * 4096
BUF_BYTES = ONESHOT_WFLAG_OFF + ONESHOT_WFLAG_BYTES


def _flag_read(addr):
    """An atomic add of 0 at system scope (a spin on it is never hoisted)."""
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.add,
            _gptr(addr).llvm_ptr,
            fx.Int32(0).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="",
            alignment=4,
        ).result
    )


def _spin(mine, address, expected):
    from ...common import peers as ipc

    ipc.wait_until(
        mine - fx.Int64(ipc.PREFIX), address, _flag_read, expected, signed=True
    )


@flyc.jit
def arrive(b0, b1, b2, b3, c, me, b, e, puller):
    """A puller's lane 0 stores e into ARR (b, me) on the reducer c."""
    if puller & (fx.thread_idx.x == 0):
        _flag_store(sel4(c, b0, b1, b2, b3) + fx.Int64((ARR + b * LINE + me) * 4), e)


@flyc.jit
def wait_pullers(mine, me, b, e, reducer):
    """The reducer's lanes 0-2 spin until ARR (b, s) of the 3 pullers reach e; then
    the barrier. A poll waits for the wave's outstanding vector loads (vmcnt):
    issue none before it."""
    lane = fx.thread_idx.x
    if reducer & (lane < WORLD - 1):
        _spin(mine, mine + fx.Int64((ARR + b * LINE + (me + 1 + lane) % WORLD) * 4), e)
    fx.gpu.barrier()


@flyc.jit
def publish(b0, b1, b2, b3, me, b, e, reducer):
    """The reducer's lanes 0-2 store e into RED (b) on the 3 pullers."""
    lane = fx.thread_idx.x
    if reducer & (lane < WORLD - 1):
        p = (me + 1 + lane) % WORLD
        _flag_store(sel4(p, b0, b1, b2, b3) + fx.Int64((RED + b * LINE) * 4), e)


@flyc.jit
def wait_reduced(mine, b, e):
    """A puller's lane 0 spins until RED (b) reaches e; then the barrier."""
    if fx.thread_idx.x == 0:
        _spin(mine, mine + fx.Int64((RED + b * LINE) * 4), e)
    fx.gpu.barrier()
