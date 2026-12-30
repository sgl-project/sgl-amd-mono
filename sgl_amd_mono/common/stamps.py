# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at a526f0d, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.: atom/mono/device/stamps.py
"""LDS-buffered CTA clock stamps and gfx950 SQTT hardware markers (debug/profiling only).

All calls compile away when disabled. Use ``stamp_begin``/``stamp``/``mark``/``stamp_flush``
for zero-``vmcnt`` LDS-buffered all-CTA tick matrices (feeds ``projects/tracer --stage-ticks``)
and ``sqtt_stage``/``sqtt_handoff`` for ``s_ttracedata`` ATT markers (``0xA71...`` /
``0xA72...``). New standalone gfx950 kernels should prefer FlyDSL 0.6 native ``fx.ktrace``.
"""

from __future__ import annotations

from typing import Any

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu
from flydsl.expr.typing import T

from sgl_amd_mono.common.arch import GFX1250, WAVE

TL_POINTS = 48  # default CTA stamp row width (models may define their own)

# projects/tracer amd-tracer/stages-v1 (0xA71...) stage marker kinds
SQTT_POINT = 0
SQTT_BEGIN = 1
SQTT_END = 2

# projects/tracer (0xA72...) producer/consumer handoff marker roles
SQTT_WAIT_BEGIN = 0
SQTT_PUBLISH = 1
SQTT_WAIT_END = 2


def _validate_lane(lane: int) -> int:
    if type(lane) is not int or not 0 <= lane <= 63:
        raise ValueError(f"lane must be an int in [0, 63], got {lane!r}")
    return lane


def sqtt_stage_word(
    stage: int, kind: int = SQTT_POINT, *, lane: int | None = None
) -> int:
    """Encode a 32-bit gfx950 SQTT stage marker (``0xA71...``)."""
    if type(stage) is not int or not 1 <= stage <= 1023:
        raise ValueError(f"stage must be an int in [1, 1023], got {stage!r}")
    if type(kind) is not int or kind not in (SQTT_POINT, SQTT_BEGIN, SQTT_END):
        raise ValueError(f"kind must be 0/1/2 (point/begin/end), got {kind!r}")
    if lane is None:
        scope, lane_id = 0, 0
    else:
        scope, lane_id = 1, _validate_lane(lane)
    return 0xA7100000 | (kind << 18) | (scope << 16) | (lane_id << 10) | stage


def sqtt_handoff_base(role: int, *, edge: int = 1) -> int:
    """Encode the upper 20 bits of a gfx950 SQTT handoff marker (``0xA72...``)."""
    if type(role) is not int or role not in (
        SQTT_WAIT_BEGIN,
        SQTT_PUBLISH,
        SQTT_WAIT_END,
    ):
        raise ValueError(
            f"role must be 0/1/2 (wait_begin/publish/wait_end), got {role!r}"
        )
    if type(edge) is not int or not 1 <= edge <= 63:
        raise ValueError(f"edge must be an int in [1, 63], got {edge!r}")
    return 0xA7200000 | (role << 18) | (edge << 12)


def _signed_i32(word: int) -> int:
    return word - (1 << 32) if word >= (1 << 31) else word


def _clock() -> Any:
    """Read the 100 MHz device-wide counter without importing AITER."""
    from flydsl._mlir.dialects import llvm

    if GFX1250:
        return fx.Int64(
            llvm.call_intrinsic(T.i64, "llvm.readsteadycounter", [], [], [])
        )
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


def _sqtt_emit(word: Any, *, lane: int | None = None) -> Any:
    """Emit one gfx950 ``s_ttracedata`` payload (masked-wave safe, preserves ``m0``)."""
    from flydsl._mlir.dialects import llvm

    if lane is None:
        asm = (
            "s_cbranch_execz 1f\n"
            "s_mov_b32 $0, m0\n"
            "s_mov_b32 m0, $1\n"
            "s_nop 0\n"
            "s_ttracedata\n"
            "s_mov_b32 m0, $0\n"
            "s_nop 0\n"
            "1:"
        )
        constraints = "=&s,s"
    else:
        _validate_lane(lane)
        asm = (
            f"s_bitcmp0_b64 exec, {lane}\n"
            "s_cbranch_scc1 1f\n"
            "s_mov_b32 $0, m0\n"
            "s_mov_b32 m0, $1\n"
            "s_nop 0\n"
            "s_ttracedata\n"
            "s_mov_b32 m0, $0\n"
            "s_nop 0\n"
            "1:"
        )
        constraints = "=&s,s,~{scc}"
    return llvm.inline_asm(
        T.i32,
        [fx.Int32(word).ir_value()],
        asm,
        constraints,
        has_side_effects=True,
    )


@flyc.jit
def sqtt_stage(
    on: Any, stage: int, kind: int = SQTT_POINT, *, lane: int | None = None
) -> None:
    """Compile-time-gated gfx950 SQTT stage marker (no-op when disabled or non-gfx950)."""
    if const_expr(bool(on) and not GFX1250):
        _sqtt_emit(
            fx.Int32(_signed_i32(sqtt_stage_word(stage, kind, lane=lane))), lane=lane
        )


@flyc.jit
def sqtt_handoff(on: Any, role: int, instance: Any, *, edge: int = 1) -> None:
    """Compile-time-gated gfx950 SQTT producer/consumer handoff marker (``0xA72...``)."""
    if const_expr(bool(on) and not GFX1250):
        from flydsl.expr import rocdl

        base = _signed_i32(sqtt_handoff_base(role, edge=edge))
        inst = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(instance))) & fx.Int32(
            0xFFF
        )
        _sqtt_emit(inst | fx.Int32(base))


@flyc.jit
def stamp_begin(on: Any, tls: Any, tid: Any, points: int, mark0: bool = True) -> None:
    """Zero this CTA's LDS stamp row and optionally record point 0."""
    if const_expr(bool(on)):
        if tid < points:
            fx.ptr_store(fx.Int64(0), tls + tid)
        if const_expr(points > WAVE):
            gpu.barrier()
    if const_expr(mark0):
        stamp(on, tls, tid, 0)


@flyc.jit
def stamp(on: Any, tls: Any, tid: Any, k: Any) -> None:
    """Record the 100 MHz clock at LDS slot ``k`` (and emit an SQTT point on gfx950)."""
    if const_expr(bool(on)):  # noqa: SIM102
        if tid == 0:
            fx.ptr_store(_clock(), tls + k)
            if const_expr(not GFX1250 and type(k) is int and 0 <= k < 1023):
                sqtt_stage(True, k + 1, SQTT_POINT)


@flyc.jit
def stamp_flush(
    on: Any,
    tls: Any,
    tl: Any,
    tid: Any,
    bid: Any,
    points: int,
    start: int = 0,
    stride: int | None = None,
) -> None:
    """Flush ``tls[start : start + points]`` to global ``tl[bid, start : start + points]``."""
    if const_expr(bool(on)):
        row_stride = points if stride is None else stride
        if const_expr(points > WAVE):
            gpu.barrier()
        if tid < points:
            fx.generic_store(
                fx.inttoptr(
                    fx.Pointer[fx.Int64, fx.AddressSpace.Global, 8].ir_type,
                    tl + fx.Int64((bid * row_stride + start + tid) * 8),
                ),
                fx.ptr_load(tls + (start + tid)),
            )


def mark(c: dict[str, Any], k: Any) -> None:
    """Record stage mark ``k`` into ``c['tls']`` when this build has a timeline."""
    tls = c.get("tls")
    if tls is not None:
        stamp(True, tls, c["tid"], k)
