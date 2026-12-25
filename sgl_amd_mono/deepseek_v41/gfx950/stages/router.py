# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/model_ops/deepseek_v41/router.py
"""V4.1's decode router GEMV tile in one fixed summation order."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import mfma_bf16, rsrc
from sgl_amd_mono.common.plan import THREADS, WAVES

HIDDEN = 5120
ROWS = 16  # a tile's rows: the MFMA's M
PARTS = 4  # contiguous K parts of a tile, summed in order


PER_WAVE = HIDDEN // 32 // WAVES // PARTS  # K steps a wave runs in a part
assert PER_WAVE * 32 * WAVES * PARTS == HIDDEN
# dwords a K step advances (32 bf16), and a lane's share of a K step (8 bf16)
K_STEP = 32 // 2
LANE_STEP = 8 // 2

# LDS staging of a tile: the MFMA's 4 lanes a row fetch 64 B half-lines; staging
# 8 lanes a 128 B chunk halves the line requests.  A row is one K part (1280 bf16).
PART_DWORDS = (HIDDEN // PARTS) // 2  # 640 dwords
CHUNK_DWORDS = 32  # 128 B = 64 bf16
CHUNKS = PART_DWORDS // CHUNK_DWORDS  # 20 chunks a row's part
CHUNK_LANES = 8  # 16 B lane loads a 128 B chunk
# 8 dwords of pad: an MFMA row read is row*162 + chunk (mod 8) -> 8 lanes a bank
# group, the wave64's 1 KiB read in 8 cycles
LDS_PAD = 8
LDS_ROW = PART_DWORDS + LDS_PAD  # 648 dwords a staged row


def router_stage_loads(src, row0, rows, limit, part, tid, cm):
    """Coalesced 128 B-chunk loads of ``rows`` rows of one K part (16 B a lane).

    Lane ``tid + THREADS*i`` loads 16 B of chunk ``flat // 8`` at ``flat % 8``: eight
    consecutive lanes cover one 128 B line.  A row past ``limit`` reads ``limit - 1``
    (a duplicate the MFMA discards), so every load stays inside the tensor."""
    r = rsrc(src)
    total = rows * CHUNKS * CHUNK_LANES
    out = []
    for i in range(-(-total // THREADS)):
        flat = fx.min(tid + THREADS * i, total - 1)
        chunk = flat // CHUNK_LANES
        row, col = chunk // CHUNKS, chunk % CHUNKS
        tok = fx.min(row0 + row, limit - 1)
        out.append(
            fx.Vector(
                bo.buffer_load(
                    r,
                    tok * (HIDDEN // 2)
                    + part * PART_DWORDS
                    + col * CHUNK_DWORDS
                    + flat % CHUNK_LANES * 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=cm,
                )
            )
        )
    return out


def router_stage_store(vs, rows, tid, lds):
    """Store ``router_stage_loads`` words into ``rows`` padded LDS rows at ``lds``."""
    rocdl.sched_barrier(0)  # every staged load issues before its LDS store waits on it
    total = rows * CHUNKS * CHUNK_LANES
    for i, v in enumerate(vs):
        flat = fx.min(tid + THREADS * i, total - 1)
        chunk = flat // CHUNK_LANES
        row, col = chunk // CHUNKS, chunk % CHUNKS
        fx.ptr_store(
            v, lds + row * LDS_ROW + col * CHUNK_DWORDS + flat % CHUNK_LANES * 4
        )


def router_lds_mfma(w_base, x_base, j0, n, lane, wave, red):
    """A tile's MFMAs from the staged rows, same K order as ``router_tile_mfma``."""
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    w_at = w_base + (lane % 16) * LDS_ROW + (lane // 16) * LANE_STEP
    x_at = x_base + (j0 + fx.min(lane % 16, n - 1)) * LDS_ROW + (lane // 16) * LANE_STEP
    for i in range_constexpr(PER_WAVE):
        at = (wave + WAVES * i) * K_STEP
        wv = fx.ptr_load(w_at + at, result_type=fx.Vector.make_type(4, fx.Int32))
        xv = fx.ptr_load(x_at + at, result_type=fx.Vector.make_type(4, fx.Int32))
        acc = mfma_bf16(wv.bitcast(fx.BFloat16), xv.bitcast(fx.BFloat16), acc)
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)


def router_lds_mfma_m2(w_base, x_base, n, lane, wave, red0, red1):
    """Two 16-row gate tiles against one staged x tile (``n`` tokens), one x read a K step.

    ``w_base`` holds 32 staged gate rows (tile 0 rows 0..15, tile 1 rows 16..31);
    ``x_base`` the group's staged x rows.  The accumulators land in ``red0`` / ``red1``.
    The next K step's three LDS operands go out before this step's MFMAs, so their
    latency overlaps the MFMA chain (the per-step form waited lgkmcnt(1)/lgkmcnt(0)
    on every step)."""
    acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
    acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
    w0_at = w_base + (lane % 16) * LDS_ROW + (lane // 16) * LANE_STEP
    w1_at = w0_at + 16 * LDS_ROW
    x_at = x_base + fx.min(lane % 16, n - 1) * LDS_ROW + (lane // 16) * LANE_STEP
    vt = fx.Vector.make_type(4, fx.Int32)
    at = wave * K_STEP
    xv = fx.ptr_load(x_at + at, result_type=vt)
    wv0 = fx.ptr_load(w0_at + at, result_type=vt)
    wv1 = fx.ptr_load(w1_at + at, result_type=vt)
    for i in range_constexpr(PER_WAVE):
        if const_expr(i + 1 < PER_WAVE):
            atn = (wave + WAVES * (i + 1)) * K_STEP
            xn = fx.ptr_load(x_at + atn, result_type=vt)
            w0n = fx.ptr_load(w0_at + atn, result_type=vt)
            w1n = fx.ptr_load(w1_at + atn, result_type=vt)
            rocdl.sched_barrier(0)
        acc0 = mfma_bf16(wv0.bitcast(fx.BFloat16), xv.bitcast(fx.BFloat16), acc0)
        acc1 = mfma_bf16(wv1.bitcast(fx.BFloat16), xv.bitcast(fx.BFloat16), acc1)
        if const_expr(i + 1 < PER_WAVE):
            xv, wv0, wv1 = xn, w0n, w1n
    fx.ptr_store(acc0, red0 + (wave * 64 + lane) * 4)
    fx.ptr_store(acc1, red1 + (wave * 64 + lane) * 4)


def _offsets(base, lane, part, wave):
    """This lane's 5 dword offsets: one buffer descriptor, constant K-step strides.

    Load i is at ``base + (part*PER_WAVE*WAVES + wave)*K_STEP + i*WAVES*K_STEP
    + (lane//16)*LANE_STEP``; the per-i term is a compile-time constant so the
    buffer instruction folds it into its immediate offset."""
    at = base + (part * (PER_WAVE * WAVES) + wave) * K_STEP + (lane // 16) * LANE_STEP
    return [at + (WAVES * K_STEP) * i for i in range(PER_WAVE)]


def router_weight_loads(w, task, part, lane, wave, w_cm=0):
    """Issue a router tile's weight loads (``w_cm``: their cache policy)."""
    row = task * ROWS + lane % 16
    r = rsrc(w)
    return [
        fx.Vector(bo.buffer_load(r, at, vec_width=4, dtype=T.i32, cache_modifier=w_cm))
        for at in _offsets(row * (HIDDEN // 2), lane, part, wave)
    ]


def router_x_loads(x, part, s, lane, wave, x_cm=0, t0=0):
    """Load a router tile's x operands for s tokens from ``t0`` (``x_cm``: their cache policy)."""
    tok = fx.min(lane % 16, s - 1)
    if const_expr(not isinstance(t0, int) or t0 != 0):
        tok = tok + t0
    r = rsrc(x)
    return [
        fx.Vector(bo.buffer_load(r, at, vec_width=4, dtype=T.i32, cache_modifier=x_cm))
        for at in _offsets(tok * (HIDDEN // 2), lane, part, wave)
    ]


def router_tile_mfma(wvs, xvs, lane, wave, red):
    """Run a router tile's MFMAs, K steps in order -> ``red[wave][lane]``."""
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range_constexpr(len(wvs)):
        acc = mfma_bf16(wvs[i].bitcast(fx.BFloat16), xvs[i].bitcast(fx.BFloat16), acc)
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
