# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/norm/allreduce_gemma_bf16_mxfp8_h6144/common.py
"""Bf16 reduction arithmetic and per-batch epoch handshakes.

ARR(row,rank) means that rank's previous read is done and its new input is
ready. RED(row) means the owner has published the reduced batch. Epochs live
on device and advance in graph replays. Every flag uses a separate 128-byte
line. Payload sums use fp32 with AITER's flush-to-zero, then round to bf16.
"""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm

from ...common.device import _gptr
from ...common.h6144_layout import H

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
