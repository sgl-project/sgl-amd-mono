# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/norm/gemma_add_rmsnorm_h6144/allreduce_add_rmsnorm/common.py
"""The all-reduce half of the fused TP4 all-reduce + add + Gemma RMSNorm kernels: AITER's ``cross_device_reduce_2stage``
bits (chunk c = rows [c q, (c + 1) q) summed by rank c in fp32 in the order c, c + 1, c + 2, c + 3, denormals flushed,
one bf16 rounding), and the flag protocol of ``ar_add_rmsnorm`` (rows % 4 == 0).

There a workgroup owns one row b. On the rank c that owns b's chunk (the reducer) it pulls row b of the 4 inputs, sums
it and publishes it in its buffer; on the 3 other ranks (the pullers) it pulls the reduced row from rank c. Every rank
owns one uncached buffer mapped by the peers: the flag words (a 128-byte line per row: polls on shared lines slowed the
flag stores), then its reduced rows (chunk ``me``). A flag holds the row's call count (kept on the device, the same on
every rank), so the handshake replays in graphs: ARR (b, s) on the reducer = row b's puller on rank s has started (its
previous read of the slot is done and rank s's input is complete), RED (b) on a puller = row b is published."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ...common.device import pk_bf16
from ...common.h6144_layout import H
from .shared import (
    _flag_read,
    _flag_store,
    sel4,
)

WORLD = 4
SYS = 0x11  # sc0 | sc1: system-coherent loads, write-through stores
MAX_ROWS = 1024
MAX_Q = MAX_ROWS // WORLD
LINE = 32  # flag words per row: each row's flags in their own 128-byte line
ARR = 0  # flag word b * LINE + s
RED = MAX_ROWS * LINE  # flag word RED + b * LINE
FLAG_BYTES = 2 * MAX_ROWS * LINE * 4
RED_OFF = FLAG_BYTES
BUF_BYTES = RED_OFF + MAX_Q * H * 2


def _spin(mine, address, expected, read=_flag_read):
    from ...common import peers as ipc

    ipc.wait_until(mine - fx.Int64(ipc.PREFIX), address, read, expected, signed=True)


@flyc.jit
def arrive(b0, b1, b2, b3, c, me, b, e, puller):
    """A puller's lane 0 stores e into ARR (b, me) on the reducer c."""
    if puller & (fx.thread_idx.x == 0):
        _flag_store(sel4(c, b0, b1, b2, b3) + fx.Int64((ARR + b * LINE + me) * 4), e)


@flyc.jit
def wait_pullers(mine, me, b, e, reducer, read=_flag_read):
    """The reducer's lanes 0-2 spin until ARR (b, s) of the 3 pullers reach e, then the barrier. A poll waits for the
    wave's outstanding vector loads (vmcnt): issue none before it."""
    lane = fx.thread_idx.x
    if reducer & (lane < WORLD - 1):
        _spin(
            mine,
            mine + fx.Int64((ARR + b * LINE + (me + 1 + lane) % WORLD) * 4),
            e,
            read,
        )
    fx.gpu.barrier()


@flyc.jit
def publish(b0, b1, b2, b3, me, b, e, reducer, red=RED):
    """The reducer's lanes 0-2 store e into RED (b) on the 3 pullers. ``red`` is the buffer layout's RED flag word."""
    lane = fx.thread_idx.x
    if reducer & (lane < WORLD - 1):
        p = (me + 1 + lane) % WORLD
        _flag_store(sel4(p, b0, b1, b2, b3) + fx.Int64((red + b * LINE) * 4), e)


@flyc.jit
def wait_reduced(mine, b, e, red=RED, read=_flag_read):
    """A puller's lane 0 spins until RED (b) reaches e; then the barrier."""
    if fx.thread_idx.x == 0:
        _spin(mine, mine + fx.Int64((red + b * LINE) * 4), e, read)
    fx.gpu.barrier()


def _enter_fp32_ftz(packs):
    """Save the wave's FP32 denormal mode and flush denormals (operands and sums) until the restore.

    Every source pack crosses this opaque identity asm, so LLVM cannot move a rank-sum op above the mode change."""
    n = len(packs)
    ty = ir.Type.parse(
        "!llvm.struct<(" + ", ".join(["vector<4xi32>"] * n + ["i32"]) + ")>"
    )
    asm = (
        f"s_getreg_b32 ${n}, hwreg(HW_REG_MODE,4,2)\n"
        "s_setreg_imm32_b32 hwreg(HW_REG_MODE,4,2), 0"
    )
    constraints = ",".join(["=v"] * n + ["=s"] + [str(i) for i in range(n)])
    result = _llvm.inline_asm(
        ty, [v.ir_value() for v in packs], asm, constraints, has_side_effects=True
    )
    values = [Vec(_llvm.extractvalue(T.vec(4, T.i32), result, [i])) for i in range(n)]
    return values, fx.Int32(_llvm.extractvalue(T.i32, result, [n]))


def _restore_fp32_denorm_mode(packs, mode):
    """Restore the saved mode after all rank sums: the sums cross this identity asm, so the residual add and the norm
    run in the restored mode."""
    n = len(packs)
    ty = ir.Type.parse("!llvm.struct<(" + ", ".join(["vector<4xi32>"] * n) + ")>")
    constraints = ",".join(["=v"] * n + ["s"] + [str(i) for i in range(n)])
    result = _llvm.inline_asm(
        ty,
        [mode.ir_value()] + [v.ir_value() for v in packs],
        f"s_setreg_b32 hwreg(HW_REG_MODE,4,2), ${n}",
        constraints,
        has_side_effects=True,
    )
    return [Vec(_llvm.extractvalue(T.vec(4, T.i32), result, [i])) for i in range(n)]


def _sum4_hardware_ftz(packs):
    """The fixed-order BF16 rank sum; hardware FP32 FTZ is active only here."""
    out = []
    for i in range_constexpr(4):
        ws = [fx.Int32(p[i]) for p in packs]
        lo = (ws[0] << 16).bitcast(fx.Float32)
        hi = (ws[0] & fx.Int32(-65536)).bitcast(fx.Float32)
        for r in range_constexpr(1, WORLD):
            lo = lo + (ws[r] << 16).bitcast(fx.Float32)
            hi = hi + (ws[r] & fx.Int32(-65536)).bitcast(fx.Float32)
        out.append(pk_bf16(lo, hi))
    return Vec.from_elements(out, fx.Int32)
