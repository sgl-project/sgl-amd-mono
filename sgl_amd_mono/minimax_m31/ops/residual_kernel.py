# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/norm/gemma_add_rmsnorm_h6144/allreduce_add_rmsnorm/common.py
#   amd_kernels/norm/gemma_add_rmsnorm_h6144/allreduce_add_rmsnorm/ar_add_rmsnorm_register.py
#   amd_kernels/norm/gemma_add_rmsnorm_h6144/allreduce_add_rmsnorm/slots4_ar_add_rmsnorm_mxfp8.py
#   amd_kernels/norm/gemma_add_rmsnorm_h6144/allreduce_add_rmsnorm/ar_add_rmsnorm_stream.py
#   amd_kernels/norm/gemma_add_rmsnorm_h6144/allreduce_add_rmsnorm/ar_add_rmsnorm_oneshot.py
#   amd_kernels/norm/gemma_add_rmsnorm_h6144/allreduce_add_rmsnorm/ar_add_rmsnorm_mxfp8_oneshot.py
#   amd_kernels/norm/gemma_add_rmsnorm_h6144/allreduce_add_rmsnorm/slots4_ar_add_rmsnorm_mxfp8_oneshot.py
#   amd_kernels/norm/gemma_add_rmsnorm_h6144/allreduce_add_rmsnorm/slots4_ar_add_rmsnorm_mxfp8_stream.py
"""Four-rank reduction fused with the residual add and Gemma RMSNorm."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from .add_rmsnorm_kernel import NT as CODE_NT
from .add_rmsnorm_kernel import _block_sum8
from .compiled import PRELOAD_HINTS
from .device import (
    H,
    _block_sum,
    _code_off,
    _codes,
    _e8m0,
    _scale_off,
    _set_fp16_ovfl,
    bf16x8,
    max_dpp,
    maxnum,
    minnum,
    pk_bf16,
    rsqrt_rn,
    seq_sum_sq,
    swap_xor1,
    wave_sum_lane63,
    xcd_grid,
    xcd_row,
)
from .peer_kernel import (
    _block_sum6,
    _flag_read,
    _flag_store,
    load_ptrs,
    sel4,
    sub_rows,
    sum4,
    unrotate,
)

SOURCES = kernel_sources(__name__)


# The all-reduce half of the fused TP4 all-reduce + add + Gemma RMSNorm kernels: AITER's ``cross_device_reduce_2stage``
# bits (chunk c = rows [c q, (c + 1) q) summed by rank c in fp32 in the order c, c + 1, c + 2, c + 3, denormals flushed,
# one bf16 rounding), and the flag protocol of ``ar_add_rmsnorm`` (rows % 4 == 0).
#
# There a workgroup owns one row b. On the rank c that owns b's chunk (the reducer) it pulls row b of the 4 inputs, sums
# it and publishes it in its buffer; on the 3 other ranks (the pullers) it pulls the reduced row from rank c. Every rank
# owns one uncached buffer mapped by the peers: the flag words (a 128-byte line per row: polls on shared lines slowed the
# flag stores), then its reduced rows (chunk ``me``). A flag holds the row's call count (kept on the device, the same on
# every rank), so the handshake replays in graphs: ARR (b, s) on the reducer = row b's puller on rank s has started (its
# previous read of the slot is done and rank s's input is complete), RED (b) on a puller = row b is published.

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
    from . import device as dev
    from . import peer

    dev.wait_until(mine - fx.Int64(peer.PREFIX), address, read, expected, signed=True)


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


# INT8 wire format with one BF16 scale per 32 columns, for the TP4 all-reduce + norm kernels.
#
# It fits their existing 12288-byte row slots. All four ranks decode to the same bits. The reciprocal of the scale is
# the hardware ``rcp``, not an IEEE division.

ROWB = H * 2  # 12288 B existing IPC slot stride (zero reallocation)
Q_DW = H // 4  # 1536 dwords = 6144 B plane Q
_SCALE_STRIDE = 8  # 8 = 32B/vwave -> 384B (3 contiguous 128B lines)
MAGIC_RNE = 12582912.0  # 1.5 * 2^23: single-op RNE + two's complement int8 low byte
BIAS_I8 = 8388736.0  # 2^23 + 128.0: exact unsigned-shift-safe int8 -> fp32
SIGN_XOR = -2139062144  # 0x80808080
TINY_F32 = 1.17549435e-38


@flyc.jit
def _quantize(vals):
    """Adjacent lanes contribute eight or sixteen values each to one block."""
    width = len(vals)
    amax = fx.math.absf(vals[0])
    for i in range_constexpr(1, width):
        amax = maxnum(amax, fx.math.absf(vals[i]))
    amax = max_dpp(amax, 0xB1)
    if const_expr(width == 8):
        amax = max_dpp(amax, 0x4E)
    s_raw = amax * fx.Float32(1.0 / 126.5)
    s16 = pk_bf16(s_raw, fx.Float32(0.0)) & 0xFFFF
    scale = (s16 << 16).bitcast(fx.Float32)
    nz = scale > fx.Float32(TINY_F32)
    rcp_s = fx.Float32(
        _rocdl.rcp(T.f32, fx.as_ir_value(maxnum(scale, fx.Float32(TINY_F32))))
    )
    inv_scale = nz.select(rcp_s, fx.Float32(0.0))
    bs = []
    for i in range_constexpr(width):
        clamped = minnum(
            maxnum(vals[i] * inv_scale, fx.Float32(-127.0)), fx.Float32(127.0)
        )
        bs.append((clamped + fx.Float32(MAGIC_RNE)).bitcast(fx.Int32) & 0xFF)
    words = [
        bs[i] | (bs[i + 1] << 8) | (bs[i + 2] << 16) | (bs[i + 3] << 24)
        for i in range_constexpr(0, width, 4)
    ]
    return words, s16, scale


@flyc.jit
def _dequantize(words, scale):
    out = []
    for word in words:
        u = fx.Int32(word) ^ fx.Int32(SIGN_XOR)
        for i in range_constexpr(4):
            b = (u >> (8 * i)) & 0xFF
            kf = (fx.Int32(0x4B000000) | b).bitcast(fx.Float32) - fx.Float32(BIAS_I8)
            out.append(kf * scale)
    return out


@flyc.jit
def int8_b32_decode_f32(q0, q1, scale):
    return _dequantize((q0, q1), scale)


@flyc.jit
def int8_b32_store(bf16_pack, base, tid, mask):
    """Encode & write 1 virtual wave (512 B codes + 32 B coalesced aligned scales).
    Returns (q0, q1, scale) so reducer reconstructs bit-exact peer values in registers."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    lane, vwave = tid % 64, tid // 64
    words, s16, scale = _quantize(bf16x8(bf16_pack))
    q0, q1 = words
    rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
    bo.buffer_store(
        Vec.from_elements([q0, q1], fx.Int32),
        rs,
        tid * 2,
        mask=mask,
        cache_modifier=SYS,
    )
    l8 = lane & 7
    s_lo = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8) * 4, s16))
    s_hi = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8 + 4) * 4, s16))
    s_dw = (s_lo & 0xFFFF) | (s_hi << 16)
    bo.buffer_store(
        s_dw,
        rs,
        Q_DW + vwave * _SCALE_STRIDE + lane,
        mask=mask & (lane < 8),
        cache_modifier=SYS,
    )
    return q0, q1, scale


@flyc.jit
def int8_b32_fetch_wave(base, tid, mask):
    """Zero-LDS fetch (compatible with wave_handoffs=True). Returns (q0, q1, sdw)."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    lane, vwave = tid % 64, tid // 64
    rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
    qv = Vec(
        bo.buffer_load(
            rs, tid * 2, vec_width=2, dtype=fx.Int32, mask=mask, cache_modifier=SYS
        )
    )
    sdw = fx.Int32(
        bo.buffer_load(
            rs,
            Q_DW + vwave * _SCALE_STRIDE + lane,
            vec_width=1,
            dtype=fx.Int32,
            mask=mask & (lane < 8),
            cache_modifier=SYS,
        )
    )
    return fx.Int32(qv[0]), fx.Int32(qv[1]), sdw


@flyc.jit
def int8_b32_finish_wave(data, tid):
    """Decode wave fetch -> list[8] FP32."""
    lane = tid % 64
    q0, q1, sdw = data
    w = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (lane // 8) * 4, sdw))
    s16 = (((lane // 4) & 1) == 0).select(w & 0xFFFF, (w >> 16) & 0xFFFF)
    scale = (s16 << 16).bitcast(fx.Float32)
    return int8_b32_decode_f32(q0, q1, scale)


@flyc.jit
def _unrotate_peers(peers_data, rot):
    """Unrotate compact (q0, q1, sdw) tuples before decoding (-16 VGPRs, -30 selects)."""
    d0, d1, d2 = peers_data[0], peers_data[1], peers_data[2]
    r0, r1 = rot == 0, rot == 1
    c0 = tuple(r0.select(d0[k], r1.select(d2[k], d1[k])) for k in range_constexpr(3))
    c1 = tuple(r0.select(d1[k], r1.select(d0[k], d2[k])) for k in range_constexpr(3))
    c2 = tuple(r0.select(d2[k], r1.select(d1[k], d0[k])) for k in range_constexpr(3))
    return c0, c1, c2


@flyc.jit
def sum4_int8_to_f32(local_pack, peers_data, tid, rot):
    """Sum local BF16 pack + 3 rotated INT8-b32 peers in canonical FP32 order -> list[8] FP32."""
    c0, c1, c2 = _unrotate_peers(peers_data, rot)
    s = bf16x8(local_pack)
    p = int8_b32_finish_wave(c0, tid)
    s = [s[i] + p[i] for i in range_constexpr(8)]
    p = int8_b32_finish_wave(c1, tid)
    s = [s[i] + p[i] for i in range_constexpr(8)]
    p = int8_b32_finish_wave(c2, tid)
    return [s[i] + p[i] for i in range_constexpr(8)]


@flyc.jit
def int8_b32_encode16(bf16_pair):
    """2x bf16x8 (16 contiguous elems/thread; 2 adjacent lanes = 32-elem block) -> (qv Vec<4xi32>, s16, scale)."""
    vals = bf16x8(bf16_pair[0]) + bf16x8(bf16_pair[1])
    qs, s16, scale = _quantize(vals)
    return Vec.from_elements(qs, fx.Int32), s16, scale


@flyc.jit
def int8_b32_decode16_f32(qv, scale):
    return _dequantize((qv[0], qv[1], qv[2], qv[3]), scale)


@flyc.jit
def int8_b32_store16(bf16_pair, base, tx, lane, wave, mask):
    """Encode & write 16 contiguous cols via one 16B dwordx4 SYS store + 64B/wave contiguous scales."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    qv, s16, scale = int8_b32_encode16(bf16_pair)
    rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
    bo.buffer_store(qv, rs, tx * 4, mask=mask, cache_modifier=SYS)
    l16 = lane & 15
    s_lo = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l16 * 4) * 4, s16))
    s_hi = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l16 * 4 + 2) * 4, s16))
    s_dw = (s_lo & 0xFFFF) | (s_hi << 16)
    bo.buffer_store(
        s_dw, rs, Q_DW + wave * 16 + lane, mask=mask & (lane < 16), cache_modifier=SYS
    )
    return qv, scale


@flyc.jit
def int8_b32_store16_3peers(
    bf16_pair,
    b0,
    b1,
    b2,
    b3,
    me,
    slot_off_bytes,
    tx,
    lane,
    wave,
    rot,
    mask,
):
    """Encode ONCE and direct-push 16B dwordx4 + 64B/wave scales to all 3 peers' RED2 slots."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    qv, s16, scale = int8_b32_encode16(bf16_pair)
    l16 = lane & 15
    s_lo = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l16 * 4) * 4, s16))
    s_hi = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l16 * 4 + 2) * 4, s16))
    s_dw = (s_lo & 0xFFFF) | (s_hi << 16)
    smask = mask & (lane < 16)
    soff = Q_DW + wave * 16 + lane
    for t in range_constexpr(3):
        p = (me + 1 + (t + rot) % 3) % 4
        rs = bo.create_buffer_resource_from_addr(
            sel4(p, b0, b1, b2, b3) + slot_off_bytes, num_records_bytes=ROWB
        )
        bo.buffer_store(qv, rs, tx * 4, mask=mask, cache_modifier=SYS)
        bo.buffer_store(s_dw, rs, soff, mask=smask, cache_modifier=SYS)
    return qv, scale


@flyc.jit
def int8_b32_fetch16(base, tx, lane, wave, mask):
    """Single 16B dwordx4 SYS fetch + 1 scale dword fetch -> (q0, q1, q2, q3, sdw)."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
    qv = Vec(
        bo.buffer_load(
            rs, tx * 4, vec_width=4, dtype=fx.Int32, mask=mask, cache_modifier=SYS
        )
    )
    sdw = fx.Int32(
        bo.buffer_load(
            rs,
            Q_DW + wave * 16 + lane,
            vec_width=1,
            dtype=fx.Int32,
            mask=mask & (lane < 16),
            cache_modifier=SYS,
        )
    )
    return fx.Int32(qv[0]), fx.Int32(qv[1]), fx.Int32(qv[2]), fx.Int32(qv[3]), sdw


@flyc.jit
def int8_b32_finish16(data, lane):
    """Decode 16B fetch -> list[16] FP32."""
    q0, q1, q2, q3, sdw = data
    w = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (lane // 4) * 4, sdw))
    s16 = (((lane // 2) & 1) == 0).select(w & 0xFFFF, (w >> 16) & 0xFFFF)
    scale = (s16 << 16).bitcast(fx.Float32)
    return int8_b32_decode16_f32((q0, q1, q2, q3), scale)


@flyc.jit
def sum4_int8_16_to_f32(local_pair, peers_data, lane, rot):
    """Sum local 2x bf16x8 + 3 rotated 16B INT8-b32 peers in canonical FP32 order -> list[16] FP32."""
    d0, d1, d2 = peers_data[0], peers_data[1], peers_data[2]
    r0, r1 = rot == 0, rot == 1
    c0 = tuple(r0.select(d0[k], r1.select(d2[k], d1[k])) for k in range_constexpr(5))
    c1 = tuple(r0.select(d1[k], r1.select(d0[k], d2[k])) for k in range_constexpr(5))
    c2 = tuple(r0.select(d2[k], r1.select(d1[k], d0[k])) for k in range_constexpr(5))
    s = bf16x8(local_pair[0]) + bf16x8(local_pair[1])
    for c in (c0, c1, c2):
        p = int8_b32_finish16(c, lane)
        s = [s[i] + p[i] for i in range_constexpr(16)]
    return s


@flyc.jit
def norm_quant_rows(
    part_arr, s_list, wvf, i32_eps, lane, wave, odd, q4, *, six_waves: bool = False
):
    """RMSNorm and pack both halves of an INT8 exchange into MXFP8 rows.

    Keep the reference reduction order for each CTA width. The streaming
    caller owns the fence before its next reuse of the shared partials.
    """
    NW = 6 if const_expr(six_waves) else 8
    R = len(s_list)
    acc = [
        wave_sum_lane63(seq_sum_sq(s_list[r][0] + s_list[r][1]))
        for r in range_constexpr(R)
    ]
    for r in range_constexpr(R):
        if lane == 63:
            part_arr[r * NW + wave] = acc[r]
    fx.gpu.barrier()
    pieces, scs = [], []
    for r in range_constexpr(R):
        partials = [part_arr[r * NW + n] for n in range_constexpr(NW)]
        rstd = rsqrt_rn(
            _block_sum6(partials) if const_expr(six_waves) else _block_sum8(partials),
            i32_eps.bitcast(fx.Float32),
        )
        codes, sbs = [], []
        for h in range_constexpr(2):
            y = [
                (s_list[r][h][n] * rstd) * (wvf[h][n] + fx.Float32(1.0))
                for n in range_constexpr(8)
            ]
            sb, rescale = _e8m0(y)
            codes.append(_codes(y, rescale))
            sbs.append(fx.Int32(sb.to(fx.Int32)))
        recv = swap_xor1(
            [odd.select(codes[0][n], codes[1][n]) for n in range_constexpr(2)]
        )
        piece = Vec.from_elements(
            [
                odd.select(recv[0], codes[0][0]),
                odd.select(recv[1], codes[0][1]),
                odd.select(codes[1][0], recv[0]),
                odd.select(codes[1][1], recv[1]),
            ],
            fx.Int32,
        )
        swapped = swap_xor1([sbs[1] if odd else sbs[0]])[0]
        s0 = odd.select(swapped, sbs[0])
        s1 = odd.select(sbs[1], swapped)
        sc = (s0 if q4 == 0 else s1).to(fx.Uint8)
        pieces.append(piece)
        scs.append(sc)
    return pieces, scs


# Four-rank BF16 all-reduce, residual and Gemma RMSNorm.
#
# Read registered graph inputs directly. Eager calls stage each partial
# before arrival. Only the rank sum uses flush-to-zero arithmetic.

REG_MAX_ROWS = 1024
REG_LINE = 64  # 12 waves x 4 ranks, one flag domain shared by both output kinds
REG_RED = REG_MAX_ROWS * REG_LINE
REG_RED_OFF = 2 * REG_MAX_ROWS * REG_LINE * 4
REG_STG_OFF = REG_RED_OFF + (REG_MAX_ROWS // WORLD) * H * 2
REG_RED2_OFF = REG_STG_OFF + REG_MAX_ROWS * H * 2
REGISTER_BUF_BYTES = REG_RED2_OFF + REG_MAX_ROWS * H * 2


@flyc.jit
def register_arrive(b0, b1, b2, b3, c, me, b, v, e, puller):
    if puller & ((fx.thread_idx.x % 64) == 0):
        _flag_store(
            sel4(c, b0, b1, b2, b3)
            + fx.Int64((ARR + b * REG_LINE + v * WORLD + me) * 4),
            e,
        )


@flyc.jit
def register_wait_pullers(mine, me, b, v, e, reducer):
    lane = fx.thread_idx.x % 64
    if reducer & (lane < WORLD - 1):
        _spin(
            mine,
            mine
            + fx.Int64((ARR + b * REG_LINE + v * WORLD + (me + 1 + lane) % WORLD) * 4),
            e,
        )


@flyc.jit
def register_publish(b0, b1, b2, b3, me, b, v, e, reducer):
    lane = fx.thread_idx.x % 64
    if reducer & (lane < WORLD - 1):
        _flag_store(
            sel4((me + 1 + lane) % WORLD, b0, b1, b2, b3)
            + fx.Int64((REG_RED + b * REG_LINE + v) * 4),
            e,
        )


@flyc.jit
def register_wait_reduced(mine, b, v, e):
    if fx.thread_idx.x % 64 == 0:
        _spin(mine, mine + fx.Int64((REG_RED + b * REG_LINE + v) * 4), e)


NW12 = H // 8 // 64  # 12 waves of 8 columns per lane
NT12 = 64 * NW12  # 768 threads


def compile_ar_add_rmsnorm_register(
    wave_handoffs=False, scoped_ftz=True, *, registered=False
):
    assert not registered or scoped_ftz
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    stage_offset = 0 if registered else REG_STG_OFF
    name = (
        "allreduce_register_ranks4_gemma_add_rmsnorm_h6144"
        + ("_wave" if wave_handoffs else "_block")
        + ("_ftz" if scoped_ftz else "_soft")
    )

    if registered:
        name += "_peer"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 16]

    @flyc.kernel(name=name, known_block_size=[NT12, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,  # rows per chunk (rows / 4); grid = rows
        i32_me: fx.Int32,
        i32_sx: fx.Int32,
        i32_sr: fx.Int32,  # residual row stride (elements, a multiple of 8)
        arg_x: fx.Int64,  # int64[4]: the ranks' inputs [rows, H] bf16
        arg_b0: fx.Int64,  # the ranks' flag + reduced-row buffers
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,  # residual [rows, H] bf16
        arg_w: fx.Int64,  # norm weight [H] bf16
        arg_out: fx.Int64,  # [rows, H] bf16
        arg_res: fx.Int64,  # residual out [rows, H] bf16
        arg_cnt: fx.Int64,  # int32[MAX_ROWS] call counts
        i32_eps: fx.Int32,  # fp32 bits
    ):
        tx, b = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me, q = i32_me, i32_q
        # workgroups 0 .. q - 1 (dispatched first) reduce chunk me, the others pull chunks me + 1 .. me + 3;
        # row = c q + j
        reducer = b < q
        puller = b >= q
        k = b - q
        one, zero = fx.Int32(1), fx.Int32(0)
        i = (k >= q).select(one, zero) + (k >= 2 * q).select(one, zero)
        c = reducer.select(me, (me + 1 + i) % WORLD)
        j = reducer.select(b, k - i * q)  # the row's slot in its reducer's buffer
        rw = c * q + j
        if rw < i32_rows:
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            bs = (arg_b0, arg_b1, arg_b2, arg_b3)
            mine = sel4(me, *bs)
            cr = bo.create_buffer_resource_from_addr(
                arg_cnt, num_records_bytes=REG_MAX_ROWS * 4
            )
            e = (
                fx.Int32(
                    bo.buffer_load(cr, rw, vec_width=1, dtype=fx.Int32, is_scalar=True)
                )
                + 1
            )
            off = tx * 4
            rowoff = fx.Int64(rw) * ROWB

            def row(base, cm, m):
                rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                return Vec(
                    bo.buffer_load(
                        rs, off, vec_width=4, dtype=fx.Int32, mask=m, cache_modifier=cm
                    )
                )

            if const_expr(registered):
                xs = load_ptrs(arg_x)
                local = row(sel4(me, *xs) + rowoff, 0, reducer)
            else:
                xs = bs
                local = row(
                    arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2), 0, fx.Boolean(True)
                )
                stg = bo.create_buffer_resource_from_addr(
                    mine + REG_STG_OFF + rowoff, num_records_bytes=ROWB
                )
                bo.buffer_store(local, stg, off, mask=puller, cache_modifier=SYS)
                fx.rocdl.s_waitcnt(vmcnt=0)
            if const_expr(wave_handoffs):
                register_arrive(*bs, c, me, rw, wave, e, puller)
                register_wait_pullers(mine, me, rw, wave, e, reducer)
            else:
                if const_expr(not registered):
                    fx.gpu.barrier()
                register_arrive(*bs, c, me, rw, fx.Int32(0), e, puller & (wave == 0))
                register_wait_pullers(
                    mine, me, rw, fx.Int32(0), e, reducer & (wave == 0)
                )
                fx.gpu.barrier()
            # wave v issues its peer loads in the order me + 1 + (t + v) % 3: each CU's requests spread over the 3 links
            # (the sum keeps the order me, me + 1, ..)
            rot = wave % (WORLD - 1)
            peer = [
                row(
                    sel4((me + 1 + (t + rot) % (WORLD - 1)) % WORLD, *xs)
                    + stage_offset
                    + rowoff,
                    SYS,
                    reducer,
                )
                for t in range_constexpr(WORLD - 1)
            ]
            rr = bo.create_buffer_resource_from_addr(
                arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), num_records_bytes=ROWB
            )
            rvraw = Vec(bo.buffer_load(rr, off, vec_width=4, dtype=fx.Int32))
            wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=ROWB)
            wv = bf16x8(Vec(bo.buffer_load(wr, off, vec_width=4, dtype=fx.Int32)))
            if const_expr(scoped_ftz):
                packs, mode = _enter_fp32_ftz([local] + unrotate(rot, peer))
                reduced, rvpack = _restore_fp32_denorm_mode(
                    [_sum4_hardware_ftz(packs), rvraw], mode
                )
            else:
                reduced = sum4([local] + unrotate(rot, peer))
                rvpack = rvraw
            slot = bo.create_buffer_resource_from_addr(
                mine + REG_RED_OFF + fx.Int64(j) * ROWB, num_records_bytes=ROWB
            )
            bo.buffer_store(reduced, slot, off, mask=reducer, cache_modifier=SYS)
            fx.rocdl.s_waitcnt(vmcnt=0)
            if const_expr(wave_handoffs):
                register_publish(*bs, me, rw, wave, e, reducer)
            else:
                fx.gpu.barrier()
                register_publish(*bs, me, rw, fx.Int32(0), e, reducer & (wave == 0))
            # no vmcnt wait after publishing: the reducer's peer flag stores are acknowledged behind the link traffic
            x0 = fx.Int32(reduced[0])
            x1 = fx.Int32(reduced[1])
            x2 = fx.Int32(reduced[2])
            x3 = fx.Int32(reduced[3])
            if puller:
                if const_expr(wave_handoffs):
                    register_wait_reduced(mine, rw, wave, e)
                else:
                    register_wait_reduced(mine, rw, fx.Int32(0), e)
                    fx.gpu.barrier()
                pulled = row(
                    sel4(c, *bs) + REG_RED_OFF + fx.Int64(j) * ROWB, SYS, puller
                )
                x0 = fx.Int32(pulled[0])
                x1 = fx.Int32(pulled[1])
                x2 = fx.Int32(pulled[2])
                x3 = fx.Int32(pulled[3])
            x = bf16x8(Vec.from_elements([x0, x1, x2, x3], fx.Int32))
            rv = bf16x8(rvpack)
            s = [x[i] + rv[i] for i in range_constexpr(8)]
            res = [pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(4)]
            acc = wave_sum_lane63(seq_sum_sq(s))
            if lane == 63:
                part[wave] = acc
            resr = bo.create_buffer_resource_from_addr(
                arg_res + rowoff, num_records_bytes=ROWB
            )
            bo.buffer_store(Vec.from_elements(res, fx.Int32), resr, off)
            fx.gpu.barrier()
            rstd = rsqrt_rn(
                _block_sum([part[i] for i in range_constexpr(NW12)]),
                i32_eps.bitcast(fx.Float32),
            )
            y = [(s[i] * rstd) * (wv[i] + fx.Float32(1.0)) for i in range_constexpr(8)]
            out = [pk_bf16(y[2 * i], y[2 * i + 1]) for i in range_constexpr(4)]
            outr = bo.create_buffer_resource_from_addr(
                arg_out + rowoff, num_records_bytes=ROWB
            )
            bo.buffer_store(Vec.from_elements(out, fx.Int32), outr, off)
            bo.buffer_store(e, cr, rw, mask=tx == 0)

    @flyc.jit
    def launch_ar_add_rmsnorm_register(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sx: fx.Int32,
        i32_sr: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_out: fx.Int64,
        arg_res: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_rows,
            i32_q,
            i32_me,
            i32_sx,
            i32_sr,
            arg_x,
            arg_b0,
            arg_b1,
            arg_b2,
            arg_b3,
            arg_r,
            arg_w,
            arg_out,
            arg_res,
            arg_cnt,
            i32_eps,
        ).launch(
            grid=(fx.Int64(i32_q * WORLD), 1, 1), block=(NT12, 1, 1), stream=stream
        )

    launch_ar_add_rmsnorm_register.kernel_name = name
    launch_ar_add_rmsnorm_register.compile_hints = PRELOAD_HINTS
    return launch_ar_add_rmsnorm_register


# Shared TP reduction, Gemma residual RMSNorm and tiled MXFP8 output.
#
# Each workgroup reduces one row. Inputs are either four routed expert slots
# plus the shared expert, a local BF16 partial, or a captured table of peer
# pointers. Only the first two need to stage their partial before the handoff.
# The source selects the flag layout and the input ABI at compile time.
# The reduction order, BF16 rounding and quantization are identical.

NW = 8
NT = 64 * NW
SLOTS = 4
STG_OFF = BUF_BYTES  # the staged partials [MAX_ROWS, H] bf16, after common's buffer
SLOTS_BUF_BYTES = STG_OFF + MAX_ROWS * ROWB
assert NW * WORLD <= LINE  # per-wave flag words: ARR (b, v, s) and RED (b, v)


@flyc.jit
def arrive_wave(b0, b1, b2, b3, c, me, b, v, e, puller):
    """A puller wave v's lane 0 stores e into ARR (b, v, me) on the reducer c (after
    the wave's own ``vmcnt(0)``: its staged columns are stored)."""
    if puller & ((fx.thread_idx.x % 64) == 0):
        _flag_store(
            sel4(c, b0, b1, b2, b3) + fx.Int64((ARR + b * LINE + v * WORLD + me) * 4), e
        )


@flyc.jit
def wait_pullers_wave(mine, me, b, v, e, reducer):
    """The reducer wave v's lanes 0-2 spin until ARR (b, v, s) of the 3 pullers reach
    e; the wave's other lanes wait at the branch's join. A poll waits for the
    wave's outstanding vector loads (vmcnt): issue none before it."""
    lane = fx.thread_idx.x % 64
    if reducer & (lane < WORLD - 1):
        _spin(
            mine,
            mine + fx.Int64((ARR + b * LINE + v * WORLD + (me + 1 + lane) % WORLD) * 4),
            e,
        )


@flyc.jit
def publish_wave(b0, b1, b2, b3, me, b, v, e, reducer):
    """The reducer wave v's lanes 0-2 store e into RED (b, v) on the 3 pullers."""
    lane = fx.thread_idx.x % 64
    if reducer & (lane < WORLD - 1):
        p = (me + 1 + lane) % WORLD
        _flag_store(sel4(p, b0, b1, b2, b3) + fx.Int64((RED + b * LINE + v) * 4), e)


@flyc.jit
def wait_reduced_wave(mine, b, v, e):
    """A puller wave v's lane 0 spins until RED (b, v) reaches e."""
    if (fx.thread_idx.x % 64) == 0:
        _spin(mine, mine + fx.Int64((RED + b * LINE + v) * 4), e)


def local_sum(slots, shared):
    """bf16((((s0 + s1) + s2) + s3) + shared) of 16 B packs, fp32 adds."""
    vs = [bf16x8(p) for p in slots] + [bf16x8(shared)]
    acc = vs[0]
    for v in vs[1:]:
        acc = [acc[n] + v[n] for n in range_constexpr(8)]
    return Vec.from_elements(
        [pk_bf16(acc[2 * n], acc[2 * n + 1]) for n in range_constexpr(4)], fx.Int32
    )


def compile_ar_mxfp8(source, wave_handoffs, scoped_ftz, *, reducer_only=False):
    """Specialize the input and flag layout before graph capture."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    if source not in ("slots", "partial", "registered"):
        raise ValueError(f"unsupported reduction input {source!r}")
    slots = source == "slots"
    registered = source == "registered"
    assert not registered or scoped_ftz
    assert not reducer_only or (slots and wave_handoffs and scoped_ftz)
    # The first input is an expert pointer for slots and a row stride for
    # BF16 partials. Preserve each ABI, including scalar size and alignment.
    Input = fx.Int64 if slots else fx.Int32
    reduced_offset = RED_OFF if slots else REG_RED_OFF
    stage_offset = STG_OFF if slots else (0 if registered else REG_STG_OFF)
    signal = arrive_wave if slots else register_arrive
    wait_inputs = wait_pullers_wave if slots else register_wait_pullers
    signal_result = publish_wave if slots else register_publish
    wait_result = wait_reduced_wave if slots else register_wait_reduced
    R = 1
    name = (
        ("sum_slots4_shared_allreduce_" if slots else "allreduce_register_")
        + ("scoped_ftz_" if scoped_ftz else "")
        + "ranks4_gemma_add_rmsnorm_mxfp8_tiled_h6144"
        + ("_reducer" if reducer_only else "")
        + ("_wave_handoffs" if wave_handoffs else "")
        + ("_peer" if registered else "")
    )

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, NW * R]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,  # rows per chunk ceil(rows / 4); grid = 4 xcd_grid(ceil(q / R))
        i32_me: fx.Int32,
        i32_sr: fx.Int32,  # residual row stride (elements, a multiple of 8)
        arg_slots_or_stride: Input,
        arg_x: fx.Int64,  # shared expert, partial rows or peer table
        arg_b0: fx.Int64,  # the ranks' flag + reduced-row + staging buffers
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,  # residual [rows, H] bf16
        arg_w: fx.Int64,  # norm weight [H] bf16
        arg_res: fx.Int64,  # residual out [rows, H] bf16
        arg_q: fx.Int64,  # codes e4m3, (16, 16) tiles of 16 rows
        arg_s: fx.Int64,  # scales u8, AITER layout
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        arg_cnt: fx.Int64,  # int32[MAX_ROWS] call counts
        i32_eps: fx.Int32,  # fp32 bits
    ):
        _set_fp16_ovfl()
        tx, b = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me, q = i32_me, i32_q
        # the workgroup's rows: c q + j0 + r, r < R
        qg = (q + (R - 1)) // R
        qp = (qg + 7) // 8 * 8
        one, zero = fx.Int32(1), fx.Int32(0)
        grp = (
            (b >= qp).select(one, zero)
            + (b >= 2 * qp).select(one, zero)
            + (b >= 3 * qp).select(one, zero)
        )
        jg, inq = xcd_row(b - grp * qp, qg)
        c = (me + grp) % WORLD
        j0 = jg * R  # the first row's slot in its reducer's buffer
        rw0 = c * q + j0
        live = inq & (rw0 < i32_rows)
        reducer = (grp == 0) & live
        puller = (grp != 0) & live
        if live:
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            bs = (arg_b0, arg_b1, arg_b2, arg_b3)
            mine = sel4(me, *bs)
            cr = bo.create_buffer_resource_from_addr(
                arg_cnt, num_records_bytes=MAX_ROWS * 4
            )
            e = (
                fx.Int32(
                    bo.buffer_load(cr, rw0, vec_width=1, dtype=fx.Int32, is_scalar=True)
                )
                + 1
            )
            has1 = tx < 256  # second chunk (columns 4096 + 8 t) inside the row
            offs = [tx * 4, tx * 4 + 2048]
            always = fx.Boolean(True)
            rws = [rw0 + r for r in range_constexpr(R)]
            oks = [always] + [
                (j0 + r < q) & (rw0 + r < i32_rows) for r in range_constexpr(1, R)
            ]
            rowoffs = [fx.Int64(rws[r]) * ROWB for r in range_constexpr(R)]

            def row(base, cm, m):
                rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                return [
                    Vec(
                        bo.buffer_load(
                            rs,
                            offs[h],
                            vec_width=4,
                            dtype=fx.Int32,
                            mask=m if h == 0 else m & has1,
                            cache_modifier=cm,
                        )
                    )
                    for h in range_constexpr(2)
                ]

            def store_row(vs, base, m, cm):
                rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                for h in range_constexpr(2):
                    bo.buffer_store(
                        vs[h],
                        rs,
                        offs[h],
                        mask=m if h == 0 else m & has1,
                        cache_modifier=cm,
                    )

            if const_expr(registered):
                xs = load_ptrs(arg_x)
                local = [
                    row(sel4(me, *xs) + rowoffs[r], 0, reducer & oks[r])
                    for r in range_constexpr(R)
                ]
            else:
                xs = bs

                def local_row(r):
                    if const_expr(slots):
                        sbase = arg_slots_or_stride + fx.Int64(rws[r]) * (SLOTS * ROWB)
                        sl = [
                            row(sbase + k * ROWB, 0, oks[r])
                            for k in range_constexpr(SLOTS)
                        ]
                        sh = row(arg_x + rowoffs[r], 0, oks[r])
                        return [
                            local_sum([sl[k][h] for k in range_constexpr(SLOTS)], sh[h])
                            for h in range_constexpr(2)
                        ]
                    else:
                        return row(
                            arg_x
                            + fx.Int64(rws[r]) * fx.Int64(arg_slots_or_stride * 2),
                            0,
                            oks[r],
                        )

                local = [local_row(r) for r in range_constexpr(R)]
                for r in range_constexpr(R):
                    store_row(
                        local[r], mine + stage_offset + rowoffs[r], puller & oks[r], SYS
                    )
                fx.rocdl.s_waitcnt(vmcnt=0)
            if const_expr(wave_handoffs):
                signal(*bs, c, me, rw0, wave, e, puller)
                wait_inputs(mine, me, rw0, wave, e, reducer)
            else:
                if const_expr(not registered):
                    fx.gpu.barrier()
                if const_expr(slots):
                    arrive(*bs, c, me, rw0, e, puller)
                    wait_pullers(mine, me, rw0, e, reducer)
                else:
                    signal(*bs, c, me, rw0, fx.Int32(0), e, puller & (wave == 0))
                    wait_inputs(mine, me, rw0, fx.Int32(0), e, reducer & (wave == 0))
                    fx.gpu.barrier()

            def load_peers():
                # wave v loads the peers in the order me + 1 + (t + v) % 3: each CU's requests spread over the three links
                # (the sum keeps the rank order)
                rot = wave % (WORLD - 1)
                peer = [
                    [
                        row(
                            sel4((me + 1 + (t + rot) % (WORLD - 1)) % WORLD, *xs)
                            + stage_offset
                            + rowoffs[r],
                            SYS,
                            reducer & oks[r],
                        )
                        for t in range_constexpr(WORLD - 1)
                    ]
                    for r in range_constexpr(R)
                ]
                return rot, peer

            def load_norm_inputs():
                rv = [
                    row(arg_r + fx.Int64(rws[r]) * fx.Int64(i32_sr * 2), 0, oks[r])
                    for r in range_constexpr(R)
                ]
                wv = row(arg_w, 0, always)
                return rv, wv

            def reduce_and_publish(rot, peer):
                if const_expr(scoped_ftz):
                    # only the rank sum runs with hardware FP32 FTZ (AITER's flush): the slot sums before it and the norm
                    # after it keep denormals; every operand and sum crosses the mode-change asm, one region per row
                    reduced = []
                    for r in range_constexpr(R):
                        flat, mode = _enter_fp32_ftz(
                            [
                                pk
                                for h in range_constexpr(2)
                                for pk in [local[r][h]]
                                + unrotate(
                                    rot,
                                    [peer[r][t][h] for t in range_constexpr(WORLD - 1)],
                                )
                            ]
                        )
                        reduced.append(
                            _restore_fp32_denorm_mode(
                                [
                                    _sum4_hardware_ftz(flat[0:4]),
                                    _sum4_hardware_ftz(flat[4:8]),
                                ],
                                mode,
                            )
                        )
                else:
                    # keep this emission order: another took 67 VGPRs (64 here), and above 64 a CU holds 3 workgroups,
                    # too few for a 1024-workgroup grid whose ranks wait on each other
                    reduced = [
                        [
                            sum4(
                                [local[r][h]]
                                + unrotate(
                                    rot,
                                    [peer[r][t][h] for t in range_constexpr(WORLD - 1)],
                                )
                            )
                            for h in range_constexpr(2)
                        ]
                        for r in range_constexpr(R)
                    ]
                for r in range_constexpr(R):
                    store_row(
                        reduced[r],
                        mine + reduced_offset + fx.Int64(j0 + r) * ROWB,
                        reducer & oks[r],
                        SYS,
                    )
                fx.rocdl.s_waitcnt(vmcnt=0)
                if const_expr(wave_handoffs):
                    signal_result(*bs, me, rw0, wave, e, reducer)
                else:
                    fx.gpu.barrier()
                    if const_expr(slots):
                        publish(*bs, me, rw0, e, reducer)
                    else:
                        signal_result(
                            *bs, me, rw0, fx.Int32(0), e, reducer & (wave == 0)
                        )
                # no vmcnt wait after publishing: the peers acknowledge its flag stores only behind the bulk traffic
                return [
                    fx.Int32(reduced[r][h][i])
                    for r in range_constexpr(R)
                    for h in range_constexpr(2)
                    for i in range_constexpr(4)
                ]

            def pull_rows():
                pulled = [
                    row(
                        sel4(c, *bs) + reduced_offset + fx.Int64(j0 + r) * ROWB,
                        SYS,
                        puller & oks[r],
                    )
                    for r in range_constexpr(R)
                ]
                return [
                    fx.Int32(pulled[r][h][i])
                    for r in range_constexpr(R)
                    for h in range_constexpr(2)
                    for i in range_constexpr(4)
                ]

            if const_expr(reducer_only):
                rv, wv = load_norm_inputs()
                xw = [
                    fx.Int32(local[r][h][i])
                    for r in range_constexpr(R)
                    for h in range_constexpr(2)
                    for i in range_constexpr(4)
                ]
                if reducer:
                    rot, peer = load_peers()
                    xw = reduce_and_publish(rot, peer)
                if puller:
                    wait_result(mine, rw0, wave, e)
                    xw = pull_rows()
            else:
                rot, peer = load_peers()
                rv, wv = load_norm_inputs()
                xw = reduce_and_publish(rot, peer)
                if puller:
                    if const_expr(wave_handoffs):
                        wait_result(mine, rw0, wave, e)
                    else:
                        if const_expr(slots):
                            wait_reduced(mine, rw0, e)
                        else:
                            wait_result(mine, rw0, fx.Int32(0), e)
                            fx.gpu.barrier()
                    xw = pull_rows()
            wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
            s = [
                [
                    [
                        xv + rf
                        for xv, rf in zip(
                            bf16x8(
                                Vec.from_elements(
                                    xw[(r * 2 + h) * 4 : (r * 2 + h) * 4 + 4], fx.Int32
                                )
                            ),
                            bf16x8(rv[r][h]),
                        )
                    ]
                    for h in range_constexpr(2)
                ]
                for r in range_constexpr(R)
            ]
            acc = [
                wave_sum_lane63(seq_sum_sq(s[r][0] + s[r][1]))
                for r in range_constexpr(R)
            ]
            for r in range_constexpr(R):
                if lane == 63:
                    part[r * NW + wave] = acc[r]
            for r in range_constexpr(R):
                store_row(
                    [
                        Vec.from_elements(
                            [
                                pk_bf16(s[r][h][2 * n], s[r][h][2 * n + 1])
                                for n in range_constexpr(4)
                            ],
                            fx.Int32,
                        )
                        for h in range_constexpr(2)
                    ],
                    arg_res + rowoffs[r],
                    oks[r],
                    0,
                )
            fx.gpu.barrier()
            odd = (lane & 1) == 1
            p = tx // 2 + odd.select(fx.Int32(256), fx.Int32(0))  # 16-column piece
            qr = bo.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=i64_q_bytes
            )
            q4 = lane % 4
            g = tx // 4 + (q4 == 1).select(fx.Int32(128), fx.Int32(0))
            sr = bo.create_buffer_resource_from_addr(
                arg_s, num_records_bytes=i64_s_bytes
            )
            for r in range_constexpr(R):
                rstd = rsqrt_rn(
                    _block_sum8([part[r * NW + n] for n in range_constexpr(NW)]),
                    i32_eps.bitcast(fx.Float32),
                )
                codes, sbs = [], []
                for h in range_constexpr(2):
                    y = [
                        (s[r][h][n] * rstd) * (wvf[h][n] + fx.Float32(1.0))
                        for n in range_constexpr(8)
                    ]
                    sb, rescale = _e8m0(y)
                    codes.append(_codes(y, rescale))
                    sbs.append(fx.Int32(sb.to(fx.Int32)))
                # lane pairs: the even lane stores chunk 0's 16 columns, the odd chunk 1's
                recv = swap_xor1(
                    [odd.select(codes[0][n], codes[1][n]) for n in range_constexpr(2)]
                )
                piece = Vec.from_elements(
                    [
                        odd.select(recv[0], codes[0][0]),
                        odd.select(recv[1], codes[0][1]),
                        odd.select(codes[1][0], recv[0]),
                        odd.select(codes[1][1], recv[1]),
                    ],
                    fx.Int32,
                )
                bo.buffer_store(
                    piece,
                    qr,
                    _code_off(rws[r], p) // 4,
                    mask=(((lane & 1) == 0) | has1) & oks[r],
                    cache_modifier=CODE_NT,
                )
                # one lane per 32-column group stores its scale byte
                sb = (q4 == 1).select(sbs[1], sbs[0])
                bo.buffer_store(
                    sb.to(fx.Int8),
                    sr,
                    _scale_off(rws[r], g),
                    mask=((q4 == 0) | ((q4 == 1) & has1)) & oks[r],
                    offset_is_bytes=True,
                )
            bo.buffer_store(e, cr, rw0, mask=tx == 0)

    @flyc.jit
    def launch(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sr: fx.Int32,
        arg_slots_or_stride: Input,
        arg_x: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_rows,
            i32_q,
            i32_me,
            i32_sr,
            arg_slots_or_stride,
            arg_x,
            arg_b0,
            arg_b1,
            arg_b2,
            arg_b3,
            arg_r,
            arg_w,
            arg_res,
            arg_q,
            arg_s,
            i64_q_bytes,
            i64_s_bytes,
            arg_cnt,
            i32_eps,
        ).launch(
            grid=(fx.Int64(xcd_grid((i32_q + (R - 1)) // R) * WORLD), 1, 1),
            block=(NT, 1, 1),
            stream=stream,
        )

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


# The staged bf16 stream's buffer layout and batched two-stage handshake, shared by the streamed TP4 all-reduce + add +
# Gemma RMSNorm kernels (the coded staged stream, the registered stream and batch pulls, the MXFP8 streams).
#
# Grid: 4 groups of workgroups of R consecutive rows of a chunk (chunk c = rows [c q, (c + 1) q), q = ceil(rows / 4)).
# Group 0 (dispatched first) reduces chunk ``me``, groups 1-3 pull chunks me + 1 .. me + 3. A puller signals each
# sub-batch of ``sub_rows(R)`` rows; the reducer publishes the reduced batch (``publish``) and the pullers wait
# for it (``wait_reduced``), both with this layout's ``RED``.

STM_MAX_ROWS = 8192  # rows < MAX_ROWS (the buffer layout the kernels address; the communicator takes 1-4095)
STM_RED = (
    STM_MAX_ROWS * LINE
)  # flag word RED + b * LINE: row b's sub-batch is published
STM_RED_OFF = (
    2 * STM_MAX_ROWS * LINE * 4
)  # [MAX_ROWS / 4, H] bf16 reduced rows (chunk me)
STM_STG_OFF = (
    STM_RED_OFF + (STM_MAX_ROWS // WORLD) * ROWB
)  # [MAX_ROWS, H] bf16 staged partials
STM_RED2_OFF = (
    STM_STG_OFF + STM_MAX_ROWS * ROWB
)  # [MAX_ROWS, H] Phase-2 direct-pushed reduced rows
STM_BUF_BYTES = STM_RED2_OFF + STM_MAX_ROWS * ROWB


# TP reduction, Gemma residual RMSNorm and MXFP8 output.
#
# All ranks contribute INT8 blocks to the reducer. If the reducer owns the
# residual it returns lossless MXFP8 codes and scales. Capture layers need
# the full residual on every rank, so they exchange BF16 before quantizing.


def compile_ar_mxfp8_reg_int8(
    rpw: int = 1, owned_res: bool = True, *, slots: bool = False
):
    """One row group per workgroup. Experts push partials, dense layers pull them."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    R = rpw
    mode = "own" if owned_res else "fullres"
    # The first argument after the residual stride is either the four-slot
    # base pointer or the dense row stride. Keep the host ABI for each.
    Input = fx.Int64 if slots else fx.Int32
    reduced_offset = RED_OFF if slots else REG_RED_OFF
    signal = arrive_wave if slots else register_arrive
    wait_inputs = wait_pullers_wave if slots else register_wait_pullers
    signal_result = publish_wave if slots else register_publish
    wait_result = wait_reduced_wave if slots else register_wait_reduced
    if slots:
        assert R == 1
        name = f"slots4_int8_bf16s_{mode}_r{R}_wave_dp_hl_pe_h6144_ranks4"
    else:
        name = f"ar_mxfp8_reg_int8_bf16s_{mode}_r{R}_h6144_ranks4"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 32]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sr: fx.Int32,
        arg_slots_or_stride: Input,
        arg_x: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
    ):
        tx, b = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me, q = i32_me, i32_q
        g = (q + R - 1) // R
        reducer = b < g
        puller = b >= g
        k = b - g
        one, zero = fx.Int32(1), fx.Int32(0)
        ci = (k >= g).select(one, zero) + (k >= 2 * g).select(one, zero)
        c = reducer.select(me, (me + 1 + ci) % WORLD)
        j0 = reducer.select(b, k - ci * g) * R
        rw0 = c * q + j0
        if (j0 < q) & (rw0 < i32_rows):
            _set_fp16_ovfl()
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            bs = (arg_b0, arg_b1, arg_b2, arg_b3)
            mine = sel4(me, *bs)
            cr = bo.create_buffer_resource_from_addr(
                arg_cnt, num_records_bytes=MAX_ROWS * 4
            )
            e = (
                fx.Int32(
                    bo.buffer_load(
                        cr, rw0, vec_width=1, dtype=fx.Int32, cache_modifier=0x10
                    )
                )
                + 1
            )
            has1 = tx < 256
            always = fx.Boolean(True)
            rws = [rw0 + r for r in range_constexpr(R)]
            oks = [(j0 + r < q) & (rws[r] < i32_rows) for r in range_constexpr(R)]
            rowoffs = [fx.Int64(rws[r]) * ROWB for r in range_constexpr(R)]
            odd = (lane & 1) == 1
            p = tx // 2 + odd.select(fx.Int32(256), fx.Int32(0))
            m_q = ((lane & 1) == 0) | has1
            q4 = lane % 4
            g_col = tx // 4 + (q4 == 1).select(fx.Int32(128), fx.Int32(0))
            m_s = (q4 == 0) | ((q4 == 1) & has1)

            def row(base, cm, m):
                rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                return [
                    Vec(
                        bo.buffer_load(
                            rs,
                            (tx + 512 * h) * 4,
                            vec_width=4,
                            dtype=fx.Int32,
                            mask=m if h == 0 else m & has1,
                            cache_modifier=cm,
                        )
                    )
                    for h in range_constexpr(2)
                ]

            def store_row(vals, base, m, cm):
                rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                for h in range_constexpr(2):
                    bo.buffer_store(
                        vals[h],
                        rs,
                        (tx + 512 * h) * 4,
                        mask=m if h == 0 else m & has1,
                        cache_modifier=cm,
                    )

            if const_expr(slots):

                def local_row(r):
                    sbase = arg_slots_or_stride + fx.Int64(rws[r]) * (SLOTS * ROWB)
                    sl = [
                        row(sbase + k * ROWB, 0, oks[r]) for k in range_constexpr(SLOTS)
                    ]
                    sh = row(arg_x + rowoffs[r], 0, oks[r])
                    return [
                        local_sum([sl[k][h] for k in range_constexpr(SLOTS)], sh[h])
                        for h in range_constexpr(2)
                    ]

                local = [local_row(r) for r in range_constexpr(R)]
            else:
                local = [
                    row(
                        arg_x + fx.Int64(rws[r]) * fx.Int64(arg_slots_or_stride * 2),
                        0,
                        oks[r],
                    )
                    for r in range_constexpr(R)
                ]
            qr = bo.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=i64_q_bytes
            )
            sr = bo.create_buffer_resource_from_addr(
                arg_s, num_records_bytes=i64_s_bytes
            )

            if puller:
                for r in range_constexpr(R):
                    if const_expr(slots):
                        stg_dst = (
                            sel4(c, *bs)
                            + STG_OFF
                            + fx.Int64(me * MAX_Q + j0 + r) * ROWB
                        )
                    else:
                        stg_dst = mine + REG_STG_OFF + rowoffs[r]
                    for h in range_constexpr(2):
                        m_st = oks[r] if h == 0 else (oks[r] & has1)
                        int8_b32_store(local[r][h], stg_dst, tx + 512 * h, m_st)
                fx.rocdl.s_waitcnt(vmcnt=0)
                signal(*bs, c, me, rw0, wave, e, always)
                if const_expr(owned_res):
                    wait_result(mine, rw0, wave, e)
                    for r in range_constexpr(R):
                        src_rs = bo.create_buffer_resource_from_addr(
                            sel4(c, *bs) + reduced_offset + fx.Int64(j0 + r) * ROWB,
                            num_records_bytes=ROWB,
                        )
                        piece = Vec(
                            bo.buffer_load(
                                src_rs,
                                p * 4,
                                vec_width=4,
                                dtype=fx.Int32,
                                mask=m_q & oks[r],
                                cache_modifier=SYS,
                            )
                        )
                        if const_expr(slots):
                            # Pack four scale bytes per xGMI transaction.
                            m_pack = oks[r] & ((lane < 4) | ((lane < 8) & has1))
                            sdw = fx.Int32(
                                bo.buffer_load(
                                    src_rs,
                                    fx.Int32(1536) + wave * 32 + lane,
                                    vec_width=1,
                                    dtype=fx.Int32,
                                    mask=m_pack,
                                    cache_modifier=SYS,
                                )
                            )
                        else:
                            sc = bo.buffer_load(
                                src_rs,
                                fx.Int32(6144) + g_col,
                                vec_width=1,
                                dtype=fx.Uint8,
                                mask=m_s & oks[r],
                                cache_modifier=SYS,
                            )
                        bo.buffer_store(
                            piece,
                            qr,
                            _code_off(rws[r], p) // 4,
                            mask=m_q & oks[r],
                            cache_modifier=CODE_NT,
                        )
                        if const_expr(slots):
                            w_sc = fx.Int32(
                                fx.rocdl.ds_bpermute(
                                    T.i32, (q4 * 4 + (lane // 16)) * 4, sdw
                                )
                            )
                            sc = ((w_sc >> (((lane // 4) % 4) * 8)) & 0xFF).to(fx.Uint8)
                        bo.buffer_store(
                            sc,
                            sr,
                            _scale_off(rws[r], g_col),
                            mask=m_s & oks[r],
                            cache_modifier=CODE_NT,
                        )
                else:
                    wv = row(arg_w, 0, always)
                    wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
                    wait_result(mine, rw0, wave, e)
                    s_list = []
                    for r in range_constexpr(R):
                        res_pk = row(
                            sel4(c, *bs) + reduced_offset + fx.Int64(j0 + r) * ROWB,
                            SYS,
                            oks[r],
                        )
                        store_row(res_pk, arg_res + rowoffs[r], oks[r], 0)
                        s_list.append([bf16x8(res_pk[h]) for h in range_constexpr(2)])
                    pieces, scs = norm_quant_rows(
                        part, s_list, wvf, i32_eps, lane, wave, odd, q4
                    )
                    for r in range_constexpr(R):
                        bo.buffer_store(
                            pieces[r],
                            qr,
                            _code_off(rws[r], p) // 4,
                            mask=m_q & oks[r],
                            cache_modifier=CODE_NT,
                        )
                        bo.buffer_store(
                            scs[r],
                            sr,
                            _scale_off(rws[r], g_col),
                            mask=m_s & oks[r],
                            cache_modifier=CODE_NT,
                        )
                bo.buffer_store(e, cr, rw0, mask=tx == 0, cache_modifier=0x10)

            if reducer:
                rv = [
                    row(arg_r + fx.Int64(rws[r]) * fx.Int64(i32_sr * 2), 0, oks[r])
                    for r in range_constexpr(R)
                ]
                wv = row(arg_w, 0, always)
                wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
                wait_inputs(mine, me, rw0, wave, e, always)
                rot = wave % (WORLD - 1)

                def peer_row(t, r):
                    src = (me + 1 + (t + rot) % (WORLD - 1)) % WORLD
                    if const_expr(slots):
                        return mine + STG_OFF + fx.Int64(src * MAX_Q + j0 + r) * ROWB
                    else:
                        return sel4(src, *bs) + REG_STG_OFF + rowoffs[r]

                peers = [
                    [
                        [
                            int8_b32_fetch_wave(
                                peer_row(t, r),
                                tx + 512 * h,
                                oks[r] if h == 0 else (oks[r] & has1),
                            )
                            for t in range_constexpr(WORLD - 1)
                        ]
                        for h in range_constexpr(2)
                    ]
                    for r in range_constexpr(R)
                ]
                s_list, res_pks = [], []
                for r in range_constexpr(R):
                    sr_r, rp_r = [], []
                    for h in range_constexpr(2):
                        sf = sum4_int8_to_f32(
                            local[r][h], peers[r][h], tx + 512 * h, rot
                        )
                        rvf = bf16x8(rv[r][h])
                        sv = [sf[n] + rvf[n] for n in range_constexpr(8)]
                        sr_r.append(sv)
                        rp_r.append(
                            Vec.from_elements(
                                [
                                    pk_bf16(sv[2 * n], sv[2 * n + 1])
                                    for n in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                        )
                    s_list.append(sr_r)
                    res_pks.append(rp_r)
                if const_expr(owned_res):
                    pieces, scs = norm_quant_rows(
                        part, s_list, wvf, i32_eps, lane, wave, odd, q4
                    )
                    for r in range_constexpr(R):
                        dst_rs = bo.create_buffer_resource_from_addr(
                            mine + reduced_offset + fx.Int64(j0 + r) * ROWB,
                            num_records_bytes=ROWB,
                        )
                        bo.buffer_store(
                            pieces[r],
                            dst_rs,
                            p * 4,
                            mask=m_q & oks[r],
                            cache_modifier=SYS,
                        )
                        if const_expr(slots):
                            sc32 = scs[r].to(fx.Int32) & 0xFF
                            l4 = lane & 3
                            q_sel = (lane >= 4).select(fx.Int32(1), fx.Int32(0))
                            b0 = fx.Int32(
                                fx.rocdl.ds_bpermute(T.i32, (l4 * 16 + q_sel) * 4, sc32)
                            )
                            b1 = fx.Int32(
                                fx.rocdl.ds_bpermute(
                                    T.i32, (l4 * 16 + 4 + q_sel) * 4, sc32
                                )
                            )
                            b2 = fx.Int32(
                                fx.rocdl.ds_bpermute(
                                    T.i32, (l4 * 16 + 8 + q_sel) * 4, sc32
                                )
                            )
                            b3 = fx.Int32(
                                fx.rocdl.ds_bpermute(
                                    T.i32, (l4 * 16 + 12 + q_sel) * 4, sc32
                                )
                            )
                            sdw = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                            m_pack = oks[r] & ((lane < 4) | ((lane < 8) & has1))
                            bo.buffer_store(
                                sdw,
                                dst_rs,
                                fx.Int32(1536) + wave * 32 + lane,
                                mask=m_pack,
                                cache_modifier=SYS,
                            )
                        else:
                            bo.buffer_store(
                                scs[r],
                                dst_rs,
                                fx.Int32(6144) + g_col,
                                mask=m_s & oks[r],
                                cache_modifier=SYS,
                            )
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    signal_result(*bs, me, rw0, wave, e, always)
                    for r in range_constexpr(R):
                        store_row(res_pks[r], arg_res + rowoffs[r], oks[r], 0)
                        bo.buffer_store(
                            pieces[r],
                            qr,
                            _code_off(rws[r], p) // 4,
                            mask=m_q & oks[r],
                            cache_modifier=CODE_NT,
                        )
                        bo.buffer_store(
                            scs[r],
                            sr,
                            _scale_off(rws[r], g_col),
                            mask=m_s & oks[r],
                            cache_modifier=CODE_NT,
                        )
                else:
                    for r in range_constexpr(R):
                        store_row(
                            res_pks[r],
                            mine + reduced_offset + fx.Int64(j0 + r) * ROWB,
                            oks[r],
                            SYS,
                        )
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    signal_result(*bs, me, rw0, wave, e, always)
                    s_bf16 = [
                        [bf16x8(res_pks[r][h]) for h in range_constexpr(2)]
                        for r in range_constexpr(R)
                    ]
                    pieces, scs = norm_quant_rows(
                        part, s_bf16, wvf, i32_eps, lane, wave, odd, q4
                    )
                    for r in range_constexpr(R):
                        store_row(res_pks[r], arg_res + rowoffs[r], oks[r], 0)
                        bo.buffer_store(
                            pieces[r],
                            qr,
                            _code_off(rws[r], p) // 4,
                            mask=m_q & oks[r],
                            cache_modifier=CODE_NT,
                        )
                        bo.buffer_store(
                            scs[r],
                            sr,
                            _scale_off(rws[r], g_col),
                            mask=m_s & oks[r],
                            cache_modifier=CODE_NT,
                        )
                bo.buffer_store(e, cr, rw0, mask=tx == 0, cache_modifier=0x10)

    @flyc.jit
    def launch_ar_mxfp8_reg_int8(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sr: fx.Int32,
        arg_slots_or_stride: Input,
        arg_x: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        g = (i32_q + R - 1) // R
        kernel(
            i32_rows,
            i32_q,
            i32_me,
            i32_sr,
            arg_slots_or_stride,
            arg_x,
            arg_b0,
            arg_b1,
            arg_b2,
            arg_b3,
            arg_r,
            arg_w,
            arg_res,
            arg_q,
            arg_s,
            i64_q_bytes,
            i64_s_bytes,
            arg_cnt,
            i32_eps,
        ).launch(grid=(WORLD * g, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_ar_mxfp8_reg_int8.kernel_name = name
    launch_ar_mxfp8_reg_int8.compile_hints = PRELOAD_HINTS
    return launch_ar_mxfp8_reg_int8


def compile_ar_mxfp8_stream_int8(rpw: int = 2, owned_res: bool = True):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    R = rpw
    S = 3 if R == 3 else sub_rows(R)
    assert R % S == 0, (R, S)
    mode = "own" if owned_res else "fullres"
    name = f"ar_mxfp8_stream_int8_bf16s_{mode}_r{R}_h6144_ranks4"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, NW]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sr: fx.Int32,
        i32_sx: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
    ):
        _set_fp16_ovfl()
        tx, b = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me, q = i32_me, i32_q
        qg = (q + (R - 1)) // R
        qp = (qg + 7) // 8 * 8
        one, zero = fx.Int32(1), fx.Int32(0)
        grp = (
            (b >= qp).select(one, zero)
            + (b >= 2 * qp).select(one, zero)
            + (b >= 3 * qp).select(one, zero)
        )
        jg, inq = xcd_row(b - grp * qp, qg)
        c = (me + grp) % WORLD
        j0 = jg * R
        rw0 = c * q + j0
        live = inq & (rw0 < i32_rows)
        reducer = (grp == 0) & live
        puller = (grp != 0) & live
        if live:
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            bs = (arg_b0, arg_b1, arg_b2, arg_b3)
            mine = sel4(me, *bs)
            cr = bo.create_buffer_resource_from_addr(
                arg_cnt, num_records_bytes=STM_MAX_ROWS * 4
            )
            has1 = tx < 256
            offs = [tx * 4, tx * 4 + 2048]
            tids = [tx, tx + 512]
            always = fx.Boolean(True)
            odd = (lane & 1) == 1
            p = tx // 2 + odd.select(fx.Int32(256), fx.Int32(0))
            m_q = ((lane & 1) == 0) | has1
            q4 = lane % 4
            g_col = tx // 4 + (q4 == 1).select(fx.Int32(128), fx.Int32(0))
            m_s = (q4 == 0) | ((q4 == 1) & has1)

            def row(base, cm, m):
                rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                return [
                    Vec(
                        bo.buffer_load(
                            rs,
                            offs[h],
                            vec_width=4,
                            dtype=fx.Int32,
                            mask=m if h == 0 else m & has1,
                            cache_modifier=cm,
                        )
                    )
                    for h in range_constexpr(2)
                ]

            def store_row(vs, base, m, cm):
                rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                for h in range_constexpr(2):
                    bo.buffer_store(
                        vs[h],
                        rs,
                        offs[h],
                        mask=m if h == 0 else m & has1,
                        cache_modifier=cm,
                    )

            def count(j):
                return (
                    fx.Int32(
                        bo.buffer_load(
                            cr,
                            rw0 + j * S,
                            vec_width=1,
                            dtype=fx.Int32,
                            cache_modifier=0x10,
                        )
                    )
                    + 1
                )

            def sub_ok(j):
                return (j0 + j * S < q) & (rw0 + j * S < i32_rows)

            def _norm_quant_one(part_arr, vals, wvf):
                acc = wave_sum_lane63(seq_sum_sq(vals[0] + vals[1]))
                if lane == 63:
                    part_arr[wave] = acc
                fx.gpu.barrier()
                rstd = rsqrt_rn(
                    _block_sum8([part_arr[n] for n in range_constexpr(NW)]),
                    i32_eps.bitcast(fx.Float32),
                )
                codes, sbs = [], []
                for h in range_constexpr(2):
                    y = [
                        (vals[h][n] * rstd) * (wvf[h][n] + fx.Float32(1.0))
                        for n in range_constexpr(8)
                    ]
                    sb, rescale = _e8m0(y)
                    codes.append(_codes(y, rescale))
                    sbs.append(fx.Int32(sb.to(fx.Int32)))
                recv = swap_xor1(
                    [odd.select(codes[0][n], codes[1][n]) for n in range_constexpr(2)]
                )
                piece = Vec.from_elements(
                    [
                        odd.select(recv[0], codes[0][0]),
                        odd.select(recv[1], codes[0][1]),
                        odd.select(codes[1][0], recv[0]),
                        odd.select(codes[1][1], recv[1]),
                    ],
                    fx.Int32,
                )
                swapped = swap_xor1([sbs[1] if odd else sbs[0]])[0]
                s0 = odd.select(swapped, sbs[0])
                s1 = odd.select(sbs[1], swapped)
                sc = (s0 if q4 == 0 else s1).to(fx.Uint8)
                fx.gpu.barrier()
                return piece, sc

            rot = wave % (WORLD - 1)
            n_sub = fx.Int32(R // S)
            qr = bo.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=i64_q_bytes
            )
            sr = bo.create_buffer_resource_from_addr(
                arg_s, num_records_bytes=i64_s_bytes
            )

            if puller:
                for j in range(fx.Int32(0), n_sub, fx.Int32(1)):
                    for r in range(fx.Int32(0), fx.Int32(S), fx.Int32(1)):
                        ri = j * S + r
                        rw = rw0 + ri
                        ok = (j0 + ri < q) & (rw < i32_rows)
                        lv = row(arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2), 0, ok)
                        for h in range_constexpr(2):
                            int8_b32_store(
                                lv[h],
                                mine + STM_STG_OFF + fx.Int64(rw) * ROWB,
                                tids[h],
                                ok if h == 0 else ok & has1,
                            )
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.gpu.barrier()
                    arrive(*bs, c, me, rw0 + j * S, count(j), sub_ok(j))
                if const_expr(owned_res):
                    for j in range(fx.Int32(0), n_sub, fx.Int32(1)):
                        ej = count(j)
                        if sub_ok(j):
                            wait_reduced(mine, rw0 + j * S, ej, STM_RED)
                        for r in range(fx.Int32(0), fx.Int32(S), fx.Int32(1)):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            src_rs = bo.create_buffer_resource_from_addr(
                                sel4(c, *bs) + STM_RED_OFF + fx.Int64(j0 + ri) * ROWB,
                                num_records_bytes=ROWB,
                            )
                            piece = Vec(
                                bo.buffer_load(
                                    src_rs,
                                    p * 4,
                                    vec_width=4,
                                    dtype=fx.Int32,
                                    mask=m_q & ok,
                                    cache_modifier=SYS,
                                )
                            )
                            sc = bo.buffer_load(
                                src_rs,
                                fx.Int32(6144) + g_col,
                                vec_width=1,
                                dtype=fx.Uint8,
                                mask=m_s & ok,
                                cache_modifier=SYS,
                            )
                            bo.buffer_store(
                                piece,
                                qr,
                                _code_off(rw, p) // 4,
                                mask=m_q & ok,
                                cache_modifier=CODE_NT,
                            )
                            bo.buffer_store(
                                sc,
                                sr,
                                _scale_off(rw, g_col),
                                mask=m_s & ok,
                                cache_modifier=CODE_NT,
                            )
                        bo.buffer_store(
                            ej,
                            cr,
                            rw0 + j * S,
                            mask=(tx == 0) & sub_ok(j),
                            cache_modifier=0x10,
                        )
                else:
                    wv = row(arg_w, 0, always)
                    wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
                    for j in range(fx.Int32(0), n_sub, fx.Int32(1)):
                        ej = count(j)
                        if sub_ok(j):
                            wait_reduced(mine, rw0 + j * S, ej, STM_RED)
                        for r in range(fx.Int32(0), fx.Int32(S), fx.Int32(1)):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            res_pk = row(
                                sel4(c, *bs) + STM_RED_OFF + fx.Int64(j0 + ri) * ROWB,
                                SYS,
                                ok,
                            )
                            store_row(res_pk, arg_res + fx.Int64(rw) * ROWB, ok, 0)
                            piece, sc = _norm_quant_one(
                                part,
                                [bf16x8(res_pk[h]) for h in range_constexpr(2)],
                                wvf,
                            )
                            bo.buffer_store(
                                piece,
                                qr,
                                _code_off(rw, p) // 4,
                                mask=m_q & ok,
                                cache_modifier=CODE_NT,
                            )
                            bo.buffer_store(
                                sc,
                                sr,
                                _scale_off(rw, g_col),
                                mask=m_s & ok,
                                cache_modifier=CODE_NT,
                            )
                        bo.buffer_store(
                            ej,
                            cr,
                            rw0 + j * S,
                            mask=(tx == 0) & sub_ok(j),
                            cache_modifier=0x10,
                        )

            if reducer:
                wv = row(arg_w, 0, always)
                wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
                for j in range(fx.Int32(0), n_sub, fx.Int32(1)):
                    ej = count(j)
                    wait_pullers(mine, me, rw0 + j * S, ej, sub_ok(j))
                    if const_expr(owned_res):
                        res_pks, pieces, scs = [], [], []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            loc = row(
                                arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2), 0, ok
                            )
                            rv = row(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), 0, ok)
                            peer = [
                                [
                                    int8_b32_fetch_wave(
                                        sel4(
                                            (me + 1 + (t + rot) % (WORLD - 1)) % WORLD,
                                            *bs,
                                        )
                                        + STM_STG_OFF
                                        + fx.Int64(rw) * ROWB,
                                        tids[h],
                                        ok if h == 0 else ok & has1,
                                    )
                                    for h in range_constexpr(2)
                                ]
                                for t in range_constexpr(WORLD - 1)
                            ]
                            vals, rpk = [], []
                            for h in range_constexpr(2):
                                sf = sum4_int8_to_f32(
                                    loc[h],
                                    [peer[t][h] for t in range_constexpr(WORLD - 1)],
                                    tids[h],
                                    rot,
                                )
                                rvf = bf16x8(rv[h])
                                sv = [sf[n] + rvf[n] for n in range_constexpr(8)]
                                vals.append(sv)
                                rpk.append(
                                    Vec.from_elements(
                                        [
                                            pk_bf16(sv[2 * n], sv[2 * n + 1])
                                            for n in range_constexpr(4)
                                        ],
                                        fx.Int32,
                                    )
                                )
                            piece, sc = _norm_quant_one(part, vals, wvf)
                            dst_rs = bo.create_buffer_resource_from_addr(
                                mine + STM_RED_OFF + fx.Int64(j0 + ri) * ROWB,
                                num_records_bytes=ROWB,
                            )
                            bo.buffer_store(
                                piece, dst_rs, p * 4, mask=m_q & ok, cache_modifier=SYS
                            )
                            bo.buffer_store(
                                sc,
                                dst_rs,
                                fx.Int32(6144) + g_col,
                                mask=m_s & ok,
                                cache_modifier=SYS,
                            )
                            res_pks.append(rpk)
                            pieces.append(piece)
                            scs.append(sc)
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        fx.gpu.barrier()
                        publish(*bs, me, rw0 + j * S, ej, sub_ok(j), STM_RED)
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            store_row(res_pks[r], arg_res + fx.Int64(rw) * ROWB, ok, 0)
                            bo.buffer_store(
                                pieces[r],
                                qr,
                                _code_off(rw, p) // 4,
                                mask=m_q & ok,
                                cache_modifier=CODE_NT,
                            )
                            bo.buffer_store(
                                scs[r],
                                sr,
                                _scale_off(rw, g_col),
                                mask=m_s & ok,
                                cache_modifier=CODE_NT,
                            )
                    else:
                        res_pks = []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            loc = row(
                                arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2), 0, ok
                            )
                            rv = row(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), 0, ok)
                            peer = [
                                [
                                    int8_b32_fetch_wave(
                                        sel4(
                                            (me + 1 + (t + rot) % (WORLD - 1)) % WORLD,
                                            *bs,
                                        )
                                        + STM_STG_OFF
                                        + fx.Int64(rw) * ROWB,
                                        tids[h],
                                        ok if h == 0 else ok & has1,
                                    )
                                    for h in range_constexpr(2)
                                ]
                                for t in range_constexpr(WORLD - 1)
                            ]
                            rpk = []
                            for h in range_constexpr(2):
                                sf = sum4_int8_to_f32(
                                    loc[h],
                                    [peer[t][h] for t in range_constexpr(WORLD - 1)],
                                    tids[h],
                                    rot,
                                )
                                rvf = bf16x8(rv[h])
                                sv = [sf[n] + rvf[n] for n in range_constexpr(8)]
                                rpk.append(
                                    Vec.from_elements(
                                        [
                                            pk_bf16(sv[2 * n], sv[2 * n + 1])
                                            for n in range_constexpr(4)
                                        ],
                                        fx.Int32,
                                    )
                                )
                            store_row(
                                rpk,
                                mine + STM_RED_OFF + fx.Int64(j0 + ri) * ROWB,
                                ok,
                                SYS,
                            )
                            res_pks.append(rpk)
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        fx.gpu.barrier()
                        publish(*bs, me, rw0 + j * S, ej, sub_ok(j), STM_RED)
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            store_row(res_pks[r], arg_res + fx.Int64(rw) * ROWB, ok, 0)
                            piece, sc = _norm_quant_one(
                                part,
                                [bf16x8(res_pks[r][h]) for h in range_constexpr(2)],
                                wvf,
                            )
                            bo.buffer_store(
                                piece,
                                qr,
                                _code_off(rw, p) // 4,
                                mask=m_q & ok,
                                cache_modifier=CODE_NT,
                            )
                            bo.buffer_store(
                                sc,
                                sr,
                                _scale_off(rw, g_col),
                                mask=m_s & ok,
                                cache_modifier=CODE_NT,
                            )
                    bo.buffer_store(
                        ej,
                        cr,
                        rw0 + j * S,
                        mask=(tx == 0) & sub_ok(j),
                        cache_modifier=0x10,
                    )

    @flyc.jit
    def launch_ar_mxfp8_stream_int8(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sr: fx.Int32,
        i32_sx: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_rows,
            i32_q,
            i32_me,
            i32_sr,
            i32_sx,
            arg_x,
            arg_b0,
            arg_b1,
            arg_b2,
            arg_b3,
            arg_r,
            arg_w,
            arg_res,
            arg_q,
            arg_s,
            i64_q_bytes,
            i64_s_bytes,
            arg_cnt,
            i32_eps,
        ).launch(
            grid=(fx.Int64(xcd_grid((i32_q + (R - 1)) // R) * WORLD), 1, 1),
            block=(NT, 1, 1),
            stream=stream,
        )

    launch_ar_mxfp8_stream_int8.kernel_name = name
    launch_ar_mxfp8_stream_int8.compile_hints = PRELOAD_HINTS
    return launch_ar_mxfp8_stream_int8


# One-hop TP4 reduction, residual add and Gemma RMSNorm.
#
# Each workgroup owns one row. Eager calls stage the partial in a parity buffer.
# Captured inputs registered for peer reads can skip that copy. Those waves publish
# 2e for readiness and 2e + 1 after the sum. They must hear from every reader
# before returning. Both paths sum ranks in the row owner's order.

ONESHOT_ROWS = 32  # the staging buffer's rows per parity
ONESHOT_MAX_ROWS = (
    1 << 13
)  # the call-count array (shared with the other variants' rows)
STAGE_OFF = 0  # [2, ONESHOT_ROWS, H] bf16 staged partials
# signal word (b * NW + v) * WORLD + s: wave v of rank s staged its part of row b
WFLAG_OFF = STAGE_OFF + 2 * ONESHOT_ROWS * ROWB
# Give the wide flag protocol a separate region to prevent kernels from
# interpreting a narrow flag as a completion.
WIDE_FLAG_OFF = WFLAG_OFF + 8192
ONESHOT_BUF_BYTES = WIDE_FLAG_OFF + ONESHOT_ROWS * NW12 * 128


def compile_ar_add_rmsnorm_oneshot(
    owner_order=False, wide_flags=False, *, registered=False
):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    capacity = ONESHOT_ROWS
    # Words 4..7 of each 128-byte line are for the BF16 direct readers.
    wave_flag_off = WIDE_FLAG_OFF if registered or wide_flags else WFLAG_OFF
    stride = 128 if registered or wide_flags else WORLD * 4
    offset = 16 if registered else 0
    suffix = "_owner_order" if owner_order else ""
    if registered:
        suffix = "_pull_ack"
    elif wide_flags:
        suffix += "_flags128"
    name = f"allreduce_oneshot{suffix}_scoped_ftz_ranks4_gemma_add_rmsnorm_h6144"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 16]

    @flyc.kernel(name=name, known_block_size=[NT12, 1, 1])
    def kernel(
        i32_q: fx.Int32,  # ceil(rows / 4): row b's 2-stage chunk owner is b / q
        i32_me: fx.Int32,
        i32_sx: fx.Int32,  # partial row stride (elements, a multiple of 8)
        i32_sr: fx.Int32,  # residual row stride (elements, a multiple of 8)
        arg_x: fx.Int64,  # BF16 partial or four registered addresses
        arg_b0: fx.Int64,  # the ranks' buffers
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,  # residual [rows, H] bf16
        arg_w: fx.Int64,  # norm weight [H] bf16
        arg_out: fx.Int64,  # [rows, H] bf16
        arg_res: fx.Int64,  # residual out [rows, H] bf16
        arg_cnt: fx.Int64,  # int32[MAX_ROWS] call counts
        i32_eps: fx.Int32,  # fp32 bits
    ):
        tx, rw = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me = i32_me
        smem = fx.SharedAllocator().allocate(Shared).peek()
        part = smem.part.ptr
        bs = (arg_b0, arg_b1, arg_b2, arg_b3)
        mine = sel4(me, *bs)
        cr = bo.create_buffer_resource_from_addr(
            arg_cnt, num_records_bytes=ONESHOT_MAX_ROWS * 4
        )
        e = (
            fx.Int32(
                bo.buffer_load(cr, rw, vec_width=1, dtype=fx.Int32, is_scalar=True)
            )
            + 1
        )
        off = tx * 4
        rowoff = fx.Int64(rw) * ROWB

        def load(base, cm=0):
            rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
            return Vec(
                bo.buffer_load(rs, off, vec_width=4, dtype=fx.Int32, cache_modifier=cm)
            )

        if const_expr(registered):
            xs = load_ptrs(arg_x)
        else:
            mycopy = (
                fx.Int64(STAGE_OFF) + (fx.Int64(e & 1) * capacity + fx.Int64(rw)) * ROWB
            )
            local = load(arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2))
            stg = bo.create_buffer_resource_from_addr(
                mine + mycopy, num_records_bytes=ROWB
            )
            bo.buffer_store(local, stg, off, cache_modifier=SYS)
        rv = load(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2))
        wv = load(arg_w)
        if const_expr(not registered):
            fx.rocdl.s_waitcnt(vmcnt=0)
        pl = (me + 1 + lane) % WORLD
        wflag = fx.Int64(wave_flag_off) + fx.Int64((rw * NW12 + wave) * stride + offset)
        ready = e * 2 if const_expr(registered) else e
        if lane < WORLD - 1:
            _flag_store(sel4(pl, *bs) + wflag + fx.Int64(me * 4), ready)
            _spin(mine, mine + wflag + fx.Int64(pl * 4), ready)
        if const_expr(registered):
            owner = rw // i32_q
            d = (owner - me + WORLD) % WORLD
            my_v = load(sel4(me, *xs) + rowoff, 0)
            peers = [
                load(sel4((me + 1 + t) % WORLD, *xs) + rowoff, SYS)
                for t in range_constexpr(WORLD - 1)
            ]
            byk = [my_v] + peers
            ordered = [
                Vec.from_elements(
                    [
                        sel4(
                            d,
                            fx.Int32(byk[i % WORLD][n]),
                            fx.Int32(byk[(1 + i) % WORLD][n]),
                            fx.Int32(byk[(2 + i) % WORLD][n]),
                            fx.Int32(byk[(3 + i) % WORLD][n]),
                        )
                        for n in range_constexpr(4)
                    ],
                    fx.Int32,
                )
                for i in range_constexpr(WORLD)
            ]
            ordered, mode = _enter_fp32_ftz(ordered)
        elif const_expr(owner_order):
            owner = rw // i32_q
            ordered = [
                load(sel4((owner + t) % WORLD, *bs) + mycopy, SYS)
                for t in range_constexpr(WORLD)
            ]
            ordered, mode = _enter_fp32_ftz(ordered)
        else:
            peer = [
                load(sel4((me + 1 + t) % WORLD, *bs) + mycopy, SYS)
                for t in range_constexpr(WORLD - 1)
            ]
            # packs by rank me + k -> in the order c, c + 1, c + 2, c + 3
            d = (rw // i32_q - me + WORLD) % WORLD
            allv, mode = _enter_fp32_ftz([local] + peer)
            byk = allv
            ordered = [
                Vec.from_elements(
                    [
                        sel4(
                            d,
                            fx.Int32(byk[i % WORLD][n]),
                            fx.Int32(byk[(1 + i) % WORLD][n]),
                            fx.Int32(byk[(2 + i) % WORLD][n]),
                            fx.Int32(byk[(3 + i) % WORLD][n]),
                        )
                        for n in range_constexpr(4)
                    ],
                    fx.Int32,
                )
                for i in range_constexpr(WORLD)
            ]
            # the residual pack crosses the restore too (an inline asm needs 2+ outputs to return a struct): nothing of the
            # norm runs before the mode is restored
        reduced, rv = _restore_fp32_denorm_mode([_sum4_hardware_ftz(ordered), rv], mode)
        if const_expr(registered):
            if lane < WORLD - 1:
                _flag_store(sel4(pl, *bs) + wflag + fx.Int64(me * 4), ready + 1)
        xv = bf16x8(reduced)
        rvf = bf16x8(rv)
        wvf = bf16x8(wv)
        s = [xv[n] + rvf[n] for n in range_constexpr(8)]
        resr = bo.create_buffer_resource_from_addr(
            arg_res + rowoff, num_records_bytes=ROWB
        )
        res = [pk_bf16(s[2 * n], s[2 * n + 1]) for n in range_constexpr(4)]
        bo.buffer_store(Vec.from_elements(res, fx.Int32), resr, off)
        acc = wave_sum_lane63(seq_sum_sq(s))
        if lane == 63:
            part[wave] = acc
        fx.gpu.barrier()
        rstd = rsqrt_rn(
            _block_sum([part[n] for n in range_constexpr(NW12)]),
            i32_eps.bitcast(fx.Float32),
        )
        y = [(s[n] * rstd) * (wvf[n] + fx.Float32(1.0)) for n in range_constexpr(8)]
        out = [pk_bf16(y[2 * n], y[2 * n + 1]) for n in range_constexpr(4)]
        outr = bo.create_buffer_resource_from_addr(
            arg_out + rowoff, num_records_bytes=ROWB
        )
        bo.buffer_store(Vec.from_elements(out, fx.Int32), outr, off)
        if const_expr(registered):
            if lane < WORLD - 1:
                _spin(mine, mine + wflag + fx.Int64(pl * 4), ready + 1)
        bo.buffer_store(e, cr, rw, mask=tx == 0)

    @flyc.jit
    def launch_ar_add_rmsnorm_oneshot(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sx: fx.Int32,
        i32_sr: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_out: fx.Int64,
        arg_res: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_q,
            i32_me,
            i32_sx,
            i32_sr,
            arg_x,
            arg_b0,
            arg_b1,
            arg_b2,
            arg_b3,
            arg_r,
            arg_w,
            arg_out,
            arg_res,
            arg_cnt,
            i32_eps,
        ).launch(grid=(fx.Int64(i32_rows), 1, 1), block=(NT12, 1, 1), stream=stream)

    launch_ar_add_rmsnorm_oneshot.kernel_name = name
    launch_ar_add_rmsnorm_oneshot.compile_hints = PRELOAD_HINTS
    return launch_ar_add_rmsnorm_oneshot


# One-hop TP4 reduction, residual add and Gemma RMSNorm with MXFP8 output.
#
# Each workgroup owns one row. Eager calls stage the partial in a parity buffer.
# Captured inputs registered for peer reads can skip that copy. Those waves publish
# 2e for readiness and 2e + 1 after the sum. They must hear from every reader
# before returning. Both paths sum ranks in the row owner's order.

MXFP8_ONESHOT_ROWS = 32
MXFP8_ONESHOT_MAX_ROWS = 1 << 13  # the call-count array
MXFP8_ONE_OFF = 0  # [2, ONESHOT_ROWS, H] bf16 partials
# signal word (b * NW + v) * WORLD + s at WFLAG_OFF (one 4 KB page): wave v of rank s staged its part of row b
MXFP8_WFLAG_OFF = MXFP8_ONE_OFF + 2 * MXFP8_ONESHOT_ROWS * ROWB
MXFP8_WFLAG_BYTES = 4096
assert MXFP8_ONESHOT_ROWS * NW * WORLD * 4 <= MXFP8_WFLAG_BYTES
MXFP8_ONESHOT_BUF_BYTES = MXFP8_WFLAG_OFF + MXFP8_WFLAG_BYTES


def compile_ar_add_rmsnorm_mxfp8_oneshot(
    owner_order=False, *, registered=False, cached_local=False
):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    capacity = MXFP8_ONESHOT_ROWS
    # Words 8..11 of each 128-byte line are for the MXFP8 direct readers.
    wave_flag_off = WIDE_FLAG_OFF if registered else MXFP8_WFLAG_OFF
    stride = 128 if registered else WORLD * 4
    offset = 32 if registered else 0
    suffix = "_owner_order" if owner_order else ""
    if registered:
        suffix = "_pull_ack_cached_local" if cached_local else "_pull_ack"
    name = f"allreduce_oneshot{suffix}_scoped_ftz_ranks4_gemma_add_rmsnorm_mxfp8_tiled_h6144"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, NW]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        i32_rows: fx.Int32,  # grid = rows
        i32_q: fx.Int32,  # ceil(rows / 4): row b's 2-stage chunk owner is b / q
        i32_me: fx.Int32,
        i32_sr: fx.Int32,  # residual row stride (elements, a multiple of 8)
        i32_sx: fx.Int32,  # partial row stride (elements, a multiple of 8)
        arg_x: fx.Int64,  # BF16 partial or four registered addresses
        arg_b0: fx.Int64,  # the ranks' buffers
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,  # residual [rows, H] bf16
        arg_w: fx.Int64,  # norm weight [H] bf16
        arg_res: fx.Int64,  # residual out [rows, H] bf16
        arg_q: fx.Int64,  # codes e4m3, (16, 16) tiles of 16 rows
        arg_s: fx.Int64,  # scales u8, AITER layout
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        arg_cnt: fx.Int64,  # int32[MAX_ROWS] call counts
        i32_eps: fx.Int32,  # fp32 bits
    ):
        _set_fp16_ovfl()
        tx, rw = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me = i32_me
        smem = fx.SharedAllocator().allocate(Shared).peek()
        part = smem.part.ptr
        bs = (arg_b0, arg_b1, arg_b2, arg_b3)
        mine = sel4(me, *bs)
        cr = bo.create_buffer_resource_from_addr(
            arg_cnt, num_records_bytes=MXFP8_ONESHOT_MAX_ROWS * 4
        )
        e = (
            fx.Int32(
                bo.buffer_load(cr, rw, vec_width=1, dtype=fx.Int32, is_scalar=True)
            )
            + 1
        )
        has1 = tx < 256  # second chunk (columns 4096 + 8 t) inside the row
        offs = [tx * 4, tx * 4 + 2048]
        rowoff = fx.Int64(rw) * ROWB
        always = fx.Boolean(True)

        def row(base, cm, m):
            rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
            return [
                Vec(
                    bo.buffer_load(
                        rs,
                        offs[h],
                        vec_width=4,
                        dtype=fx.Int32,
                        mask=m if h == 0 else m & has1,
                        cache_modifier=cm,
                    )
                )
                for h in range_constexpr(2)
            ]

        if const_expr(registered):
            xs = load_ptrs(arg_x)
        else:
            mycopy = (
                fx.Int64(MXFP8_ONE_OFF)
                + (fx.Int64(e & 1) * capacity + fx.Int64(rw)) * ROWB
            )
            local = row(arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2), 0, always)
            stg = bo.create_buffer_resource_from_addr(
                mine + mycopy, num_records_bytes=ROWB
            )
            for h in range_constexpr(2):
                bo.buffer_store(
                    local[h],
                    stg,
                    offs[h],
                    mask=None if h == 0 else has1,
                    cache_modifier=SYS,
                )
            # the wave's own stores retire, then its lanes 0-2 signal peer me + 1 + lane for this wave's part and wait for
            # the same wave of that peer; the other lanes wait at the branch's join (no workgroup barrier)
            fx.rocdl.s_waitcnt(vmcnt=0)
        pl = (me + 1 + lane) % WORLD
        wflag = fx.Int64(wave_flag_off) + fx.Int64((rw * NW + wave) * stride + offset)
        ready = e * 2 if const_expr(registered) else e
        if lane < WORLD - 1:
            _flag_store(sel4(pl, *bs) + wflag + fx.Int64(me * 4), ready)
            _spin(mine, mine + wflag + fx.Int64(pl * 4), ready)
        if const_expr(registered or owner_order):
            owner = rw // i32_q
            if const_expr(registered):
                if const_expr(cached_local):
                    local = row(sel4(me, *xs) + rowoff, 0, always)
                    peers = [
                        row(
                            sel4((owner + t) % WORLD, *xs) + rowoff,
                            SYS,
                            (owner + t) % WORLD != me,
                        )
                        for t in range_constexpr(WORLD)
                    ]
                    ordered = [
                        [
                            Vec.from_elements(
                                [
                                    ((owner + t) % WORLD == me).select(
                                        fx.Int32(local[h][n]), fx.Int32(peers[t][h][n])
                                    )
                                    for n in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                            for h in range_constexpr(2)
                        ]
                        for t in range_constexpr(WORLD)
                    ]
                else:
                    ordered = [
                        row(sel4((owner + t) % WORLD, *xs) + rowoff, SYS, always)
                        for t in range_constexpr(WORLD)
                    ]
            else:
                ordered = [
                    row(sel4((owner + t) % WORLD, *bs) + mycopy, SYS, always)
                    for t in range_constexpr(WORLD)
                ]
            rv = row(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), 0, always)
            wv = row(arg_w, 0, always)
            allv, mode = _enter_fp32_ftz(
                [ordered[t][h] for t in range_constexpr(4) for h in range_constexpr(2)]
            )
            reduced = [
                _sum4_hardware_ftz([allv[t * 2 + h] for t in range_constexpr(4)])
                for h in range_constexpr(2)
            ]
        else:
            # fixed peer order: no per-wave rotation and unrotation (the larger two-stage kernels rotate)
            peer = [
                row(
                    sel4((me + 1 + t) % WORLD, *bs) + mycopy,
                    SYS,
                    always,
                )
                for t in range_constexpr(WORLD - 1)
            ]
            rv = row(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), 0, always)
            wv = row(arg_w, 0, always)
            # packs by rank me + k -> in the order c, c + 1, c + 2, c + 3
            d = (rw // i32_q - me + WORLD) % WORLD
            allv, mode = _enter_fp32_ftz(
                local
                + [peer[t][h] for t in range_constexpr(3) for h in range_constexpr(2)]
            )
            local = allv[:2]
            peer = [
                [allv[2 + t * 2 + h] for h in range_constexpr(2)]
                for t in range_constexpr(3)
            ]
            reduced = []
            for h in range_constexpr(2):
                byk = [local[h]] + [peer[t][h] for t in range_constexpr(WORLD - 1)]
                ordered = [
                    Vec.from_elements(
                        [
                            sel4(
                                d,
                                fx.Int32(byk[i % WORLD][n]),
                                fx.Int32(byk[(1 + i) % WORLD][n]),
                                fx.Int32(byk[(2 + i) % WORLD][n]),
                                fx.Int32(byk[(3 + i) % WORLD][n]),
                            )
                            for n in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    for i in range_constexpr(WORLD)
                ]
                reduced.append(_sum4_hardware_ftz(ordered))
        reduced = _restore_fp32_denorm_mode(reduced, mode)
        if const_expr(registered):
            if lane < WORLD - 1:
                _flag_store(sel4(pl, *bs) + wflag + fx.Int64(me * 4), ready + 1)
        xv = [bf16x8(reduced[h]) for h in range_constexpr(2)]
        rvf = [bf16x8(rv[h]) for h in range_constexpr(2)]
        wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
        s = [
            [xv[h][n] + rvf[h][n] for n in range_constexpr(8)]
            for h in range_constexpr(2)
        ]
        acc = wave_sum_lane63(seq_sum_sq(s[0] + s[1]))
        if lane == 63:
            part[wave] = acc
        resr = bo.create_buffer_resource_from_addr(
            arg_res + rowoff, num_records_bytes=ROWB
        )
        for h in range_constexpr(2):
            res = [pk_bf16(s[h][2 * n], s[h][2 * n + 1]) for n in range_constexpr(4)]
            bo.buffer_store(
                Vec.from_elements(res, fx.Int32),
                resr,
                offs[h],
                mask=None if h == 0 else has1,
            )
        fx.gpu.barrier()
        rstd = rsqrt_rn(
            _block_sum8([part[n] for n in range_constexpr(NW)]),
            i32_eps.bitcast(fx.Float32),
        )
        codes, sbs = [], []
        for h in range_constexpr(2):
            y = [
                (s[h][n] * rstd) * (wvf[h][n] + fx.Float32(1.0))
                for n in range_constexpr(8)
            ]
            sb, rescale = _e8m0(y)
            codes.append(_codes(y, rescale))
            sbs.append(fx.Int32(sb.to(fx.Int32)))
        # lane pairs: the even lane stores chunk 0's 16 columns, the odd chunk 1's
        odd = (lane & 1) == 1
        recv = swap_xor1(
            [odd.select(codes[0][n], codes[1][n]) for n in range_constexpr(2)]
        )
        piece = Vec.from_elements(
            [
                odd.select(recv[0], codes[0][0]),
                odd.select(recv[1], codes[0][1]),
                odd.select(codes[1][0], recv[0]),
                odd.select(codes[1][1], recv[1]),
            ],
            fx.Int32,
        )
        pc = tx // 2 + odd.select(fx.Int32(256), fx.Int32(0))  # 16-column piece
        qr = bo.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
        bo.buffer_store(
            piece,
            qr,
            _code_off(rw, pc) // 4,
            mask=((lane & 1) == 0) | has1,
            cache_modifier=CODE_NT,
        )
        # one lane per 32-column group stores its scale byte
        q4 = lane % 4
        g = tx // 4 + (q4 == 1).select(fx.Int32(128), fx.Int32(0))
        sb = (q4 == 1).select(sbs[1], sbs[0])
        sr = bo.create_buffer_resource_from_addr(arg_s, num_records_bytes=i64_s_bytes)
        bo.buffer_store(
            sb.to(fx.Int8),
            sr,
            _scale_off(rw, g),
            mask=(q4 == 0) | ((q4 == 1) & has1),
            offset_is_bytes=True,
        )
        if const_expr(registered):
            if lane < WORLD - 1:
                _spin(mine, mine + wflag + fx.Int64(pl * 4), ready + 1)
        bo.buffer_store(e, cr, rw, mask=tx == 0)

    @flyc.jit
    def launch_ar_add_rmsnorm_mxfp8_oneshot(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sr: fx.Int32,
        i32_sx: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_rows,
            i32_q,
            i32_me,
            i32_sr,
            i32_sx,
            arg_x,
            arg_b0,
            arg_b1,
            arg_b2,
            arg_b3,
            arg_r,
            arg_w,
            arg_res,
            arg_q,
            arg_s,
            i64_q_bytes,
            i64_s_bytes,
            arg_cnt,
            i32_eps,
        ).launch(grid=(fx.Int64(i32_rows), 1, 1), block=(NT, 1, 1), stream=stream)

    launch_ar_add_rmsnorm_mxfp8_oneshot.kernel_name = name
    launch_ar_add_rmsnorm_mxfp8_oneshot.compile_hints = PRELOAD_HINTS
    return launch_ar_add_rmsnorm_mxfp8_oneshot


# Post-attention all-reduce + residual + Gemma RMSNorm to BF16 with an INT8 wire, 128 to 384 rows.
#
# ``owned_res=True`` (the 60 post-attention layers): the reducer normalizes its M / 4 rows, publishes the INT8 result and
# stores its own output while the peers read. The pullers only decode. ``owned_res=False`` (the last layer's output):
# the reducer also broadcasts the exact BF16 residual, which the auxiliary hidden states need.


def compile_ar_add_rmsnorm_register_int8(owned_res=True):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    MAX_Q_SLOT = REG_MAX_ROWS // WORLD
    mode = "own" if owned_res else "fullres"
    name = f"ar_reg_int8_bf16s_{mode}_wave_dp_h6144_ranks4"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 16]

    @flyc.kernel(name=name, known_block_size=[NT12, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sx: fx.Int32,
        i32_sr: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_out: fx.Int64,
        arg_res: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
    ):
        tx, b = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me, q = i32_me, i32_q
        reducer = b < q
        puller = b >= q
        k = b - q
        one, zero = fx.Int32(1), fx.Int32(0)
        ci = (k >= q).select(one, zero) + (k >= 2 * q).select(one, zero)
        c = reducer.select(me, (me + 1 + ci) % WORLD)
        j = reducer.select(b, k - ci * q)
        rw = c * q + j
        if rw < i32_rows:
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            bs = (arg_b0, arg_b1, arg_b2, arg_b3)
            mine = sel4(me, *bs)
            cr = bo.create_buffer_resource_from_addr(
                arg_cnt, num_records_bytes=REG_MAX_ROWS * 4
            )
            e = (
                fx.Int32(
                    bo.buffer_load(
                        cr, rw, vec_width=1, dtype=fx.Int32, cache_modifier=0x10
                    )
                )
                + 1
            )
            off = tx * 4
            rowoff = fx.Int64(rw) * ROWB
            always = fx.Boolean(True)

            xr = bo.create_buffer_resource_from_addr(
                arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2), num_records_bytes=ROWB
            )
            local = Vec(bo.buffer_load(xr, off, vec_width=4, dtype=fx.Int32))

            def _norm_only(part_arr, s, wv):
                acc = wave_sum_lane63(seq_sum_sq(s))
                if lane == 63:
                    part_arr[wave] = acc
                fx.gpu.barrier()
                rstd = rsqrt_rn(
                    _block_sum([part_arr[i] for i in range_constexpr(NW12)]),
                    i32_eps.bitcast(fx.Float32),
                )
                y = [
                    (s[i] * rstd) * (wv[i] + fx.Float32(1.0))
                    for i in range_constexpr(8)
                ]
                return Vec.from_elements(
                    [pk_bf16(y[2 * i], y[2 * i + 1]) for i in range_constexpr(4)],
                    fx.Int32,
                )

            if puller:
                stg_dst = (
                    sel4(c, *bs) + REG_STG_OFF + fx.Int64(me * MAX_Q_SLOT + j) * ROWB
                )
                int8_b32_store(local, stg_dst, tx, always)
                fx.rocdl.s_waitcnt(vmcnt=0)
                register_arrive(*bs, c, me, rw, wave, e, always)
                if const_expr(owned_res):
                    register_wait_reduced(mine, rw, wave, e)
                    pulled = int8_b32_fetch_wave(
                        sel4(c, *bs) + REG_RED_OFF + fx.Int64(j) * ROWB,
                        tx,
                        always,
                    )
                    y_pul = int8_b32_finish_wave(pulled, tx)
                    ypk = Vec.from_elements(
                        [
                            pk_bf16(y_pul[2 * i], y_pul[2 * i + 1])
                            for i in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    outr = bo.create_buffer_resource_from_addr(
                        arg_out + rowoff, num_records_bytes=ROWB
                    )
                    bo.buffer_store(ypk, outr, off)
                else:
                    wr = bo.create_buffer_resource_from_addr(
                        arg_w, num_records_bytes=ROWB
                    )
                    wv = bf16x8(
                        Vec(bo.buffer_load(wr, off, vec_width=4, dtype=fx.Int32))
                    )
                    register_wait_reduced(mine, rw, wave, e)
                    src_rs = bo.create_buffer_resource_from_addr(
                        sel4(c, *bs) + REG_RED_OFF + fx.Int64(j) * ROWB,
                        num_records_bytes=ROWB,
                    )
                    res_pk = Vec(
                        bo.buffer_load(
                            src_rs, off, vec_width=4, dtype=fx.Int32, cache_modifier=SYS
                        )
                    )
                    resr = bo.create_buffer_resource_from_addr(
                        arg_res + rowoff, num_records_bytes=ROWB
                    )
                    bo.buffer_store(res_pk, resr, off)
                    ypk = _norm_only(part, bf16x8(res_pk), wv)
                    outr = bo.create_buffer_resource_from_addr(
                        arg_out + rowoff, num_records_bytes=ROWB
                    )
                    bo.buffer_store(ypk, outr, off)
                bo.buffer_store(e, cr, rw, mask=tx == 0, cache_modifier=0x10)

            if reducer:
                rr = bo.create_buffer_resource_from_addr(
                    arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), num_records_bytes=ROWB
                )
                rv = bf16x8(Vec(bo.buffer_load(rr, off, vec_width=4, dtype=fx.Int32)))
                wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=ROWB)
                wv = bf16x8(Vec(bo.buffer_load(wr, off, vec_width=4, dtype=fx.Int32)))
                register_wait_pullers(mine, me, rw, wave, e, always)
                rot = wave % (WORLD - 1)
                peers = [
                    int8_b32_fetch_wave(
                        mine
                        + REG_STG_OFF
                        + fx.Int64(
                            ((me + 1 + (t + rot) % (WORLD - 1)) % WORLD) * MAX_Q_SLOT
                            + j
                        )
                        * ROWB,
                        tx,
                        always,
                    )
                    for t in range_constexpr(WORLD - 1)
                ]
                sum_f32 = sum4_int8_to_f32(local, peers, tx, rot)
                s = [sum_f32[i] + rv[i] for i in range_constexpr(8)]
                res_pk = Vec.from_elements(
                    [pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(4)],
                    fx.Int32,
                )
                if const_expr(owned_res):
                    ypk = _norm_only(part, s, wv)
                    q0, q1, sc = int8_b32_store(
                        ypk, mine + REG_RED_OFF + fx.Int64(j) * ROWB, tx, always
                    )
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    register_publish(*bs, me, rw, wave, e, always)
                    # Hide local residual + exact decoded out stores behind pullers' xGMI reads
                    resr = bo.create_buffer_resource_from_addr(
                        arg_res + rowoff, num_records_bytes=ROWB
                    )
                    bo.buffer_store(res_pk, resr, off)
                    y_red = int8_b32_decode_f32(q0, q1, sc)
                    ypk_q = Vec.from_elements(
                        [
                            pk_bf16(y_red[2 * i], y_red[2 * i + 1])
                            for i in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    outr = bo.create_buffer_resource_from_addr(
                        arg_out + rowoff, num_records_bytes=ROWB
                    )
                    bo.buffer_store(ypk_q, outr, off)
                else:
                    dst_rs = bo.create_buffer_resource_from_addr(
                        mine + REG_RED_OFF + fx.Int64(j) * ROWB, num_records_bytes=ROWB
                    )
                    bo.buffer_store(res_pk, dst_rs, off, cache_modifier=SYS)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    register_publish(*bs, me, rw, wave, e, always)
                    resr = bo.create_buffer_resource_from_addr(
                        arg_res + rowoff, num_records_bytes=ROWB
                    )
                    bo.buffer_store(res_pk, resr, off)
                    ypk = _norm_only(part, bf16x8(res_pk), wv)
                    outr = bo.create_buffer_resource_from_addr(
                        arg_out + rowoff, num_records_bytes=ROWB
                    )
                    bo.buffer_store(ypk, outr, off)
                bo.buffer_store(e, cr, rw, mask=tx == 0, cache_modifier=0x10)

    @flyc.jit
    def launch_ar_reg_int8(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sx: fx.Int32,
        i32_sr: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_out: fx.Int64,
        arg_res: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_rows,
            i32_q,
            i32_me,
            i32_sx,
            i32_sr,
            arg_x,
            arg_b0,
            arg_b1,
            arg_b2,
            arg_b3,
            arg_r,
            arg_w,
            arg_out,
            arg_res,
            arg_cnt,
            i32_eps,
        ).launch(grid=(WORLD * i32_q, 1, 1), block=(NT12, 1, 1), stream=stream)

    launch_ar_reg_int8.kernel_name = name
    launch_ar_reg_int8.compile_hints = PRELOAD_HINTS
    return launch_ar_reg_int8


# MoE combine + TP4 one-shot all-reduce + residual add + Gemma RMSNorm + MXFP8 quant (tiled codes), the fewest rows,
# eager or in graphs.
#
# One workgroup per row: every rank stages its slot sum (``local_sum``) in one of two copies (call-count parity), signals
# the peers per wave and reads their 3 copies, then sums the 4 partials in the two-stage kernels' chunk order. Only the
# rank sum runs with hardware FP32 FTZ (``common._enter_fp32_ftz``: every operand crosses the mode-change asm, every sum
# the restore), so the slot sums and the norm keep denormals.

SLOTS4_ONESHOT_ROWS = 22
SLOTS4_ONE_OFF = SLOTS_BUF_BYTES  # [2, ONESHOT_ROWS, H] bf16 partials (two copies by call-count parity), after the 2-stage's
# 128-byte cache-line isolated wave flags: (b * NW12 + v) * 128 + s * 4 at WFLAG_OFF
SLOTS4_WFLAG_OFF = SLOTS4_ONE_OFF + 2 * SLOTS4_ONESHOT_ROWS * ROWB
SLOTS4_WFLAG_BYTES = (SLOTS4_ONESHOT_ROWS * NW12 * 128 + 4095) // 4096 * 4096
assert SLOTS4_ONESHOT_ROWS * NW * WORLD * 4 <= SLOTS4_WFLAG_BYTES
SLOTS4_ONESHOT_BUF_BYTES = SLOTS4_WFLAG_OFF + SLOTS4_WFLAG_BYTES


def compile_slots4_ar_add_rmsnorm_mxfp8_oneshot_nw12_pull():
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    capacity, wave_flag_off = SLOTS4_ONESHOT_ROWS, SLOTS4_WFLAG_OFF
    nt12 = 64 * NW12
    name = "sum_slots4_shared_allreduce_oneshot_nw12_pull_scoped_ftz_ranks4_gemma_add_rmsnorm_mxfp8_tiled_h6144"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 16]

    @flyc.kernel(name=name, known_block_size=[nt12, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sr: fx.Int32,
        arg_slots: fx.Int64,
        arg_sh: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
    ):
        _set_fp16_ovfl()
        tx, rw = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me = i32_me
        smem = fx.SharedAllocator().allocate(Shared).peek()
        part = smem.part.ptr
        bs = (arg_b0, arg_b1, arg_b2, arg_b3)
        mine = sel4(me, *bs)
        cr = bo.create_buffer_resource_from_addr(
            arg_cnt, num_records_bytes=MAX_ROWS * 4
        )
        e = (
            fx.Int32(
                bo.buffer_load(cr, rw, vec_width=1, dtype=fx.Int32, is_scalar=True)
            )
            + 1
        )
        off = tx * 4
        rowoff = fx.Int64(rw) * ROWB
        mycopy = (
            fx.Int64(SLOTS4_ONE_OFF)
            + (fx.Int64(e & 1) * capacity + fx.Int64(rw)) * ROWB
        )

        def load(base, cm=0):
            rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
            return Vec(
                bo.buffer_load(rs, off, vec_width=4, dtype=fx.Int32, cache_modifier=cm)
            )

        sbase = arg_slots + fx.Int64(rw) * (SLOTS * ROWB)
        sl = [load(sbase + k * ROWB, 0) for k in range_constexpr(SLOTS)]
        sh = load(arg_sh + rowoff, 0)
        local = local_sum(sl, sh)
        stg = bo.create_buffer_resource_from_addr(mine + mycopy, num_records_bytes=ROWB)
        bo.buffer_store(local, stg, off, cache_modifier=SYS)
        # Overlap local residual + weight loads while our 1-copy local stage retires
        rv = load(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), 0)
        wv = load(arg_w, 0)
        fx.rocdl.s_waitcnt(vmcnt=0)
        pl = (me + 1 + lane) % WORLD
        wflag = fx.Int64(wave_flag_off) + fx.Int64((rw * NW12 + wave) * 128)
        if lane < WORLD - 1:
            _flag_store(sel4(pl, *bs) + wflag + fx.Int64(me * 4), e)
            _spin(mine, mine + wflag + fx.Int64(pl * 4), e)
        peer = [
            load(sel4((me + 1 + t) % WORLD, *bs) + mycopy, SYS)
            for t in range_constexpr(WORLD - 1)
        ]
        d = (rw // i32_q - me + WORLD) % WORLD
        allv, mode = _enter_fp32_ftz([local, peer[0], peer[1], peer[2]])
        ordered = [
            Vec.from_elements(
                [
                    sel4(
                        d,
                        fx.Int32(allv[i % WORLD][n]),
                        fx.Int32(allv[(1 + i) % WORLD][n]),
                        fx.Int32(allv[(2 + i) % WORLD][n]),
                        fx.Int32(allv[(3 + i) % WORLD][n]),
                    )
                    for n in range_constexpr(4)
                ],
                fx.Int32,
            )
            for i in range_constexpr(WORLD)
        ]
        reduced, rv = _restore_fp32_denorm_mode([_sum4_hardware_ftz(ordered), rv], mode)
        xv = bf16x8(reduced)
        rvf = bf16x8(rv)
        wvf = bf16x8(wv)
        s = [xv[n] + rvf[n] for n in range_constexpr(8)]
        resr = bo.create_buffer_resource_from_addr(
            arg_res + rowoff, num_records_bytes=ROWB
        )
        res = [pk_bf16(s[2 * n], s[2 * n + 1]) for n in range_constexpr(4)]
        bo.buffer_store(Vec.from_elements(res, fx.Int32), resr, off)
        acc = wave_sum_lane63(seq_sum_sq(s))
        if lane == 63:
            part[wave] = acc
        fx.gpu.barrier()
        rstd = rsqrt_rn(
            _block_sum([part[n] for n in range_constexpr(NW12)]),
            i32_eps.bitcast(fx.Float32),
        )
        y = [(s[n] * rstd) * (wvf[n] + fx.Float32(1.0)) for n in range_constexpr(8)]
        sb, rescale = _e8m0(y)
        codes = _codes(y, rescale)
        recv = swap_xor1(codes)
        piece = Vec.from_elements([codes[0], codes[1], recv[0], recv[1]], fx.Int32)
        qr = bo.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
        bo.buffer_store(
            piece,
            qr,
            _code_off(rw, tx // 2) // 4,
            mask=(lane & 1) == 0,
            cache_modifier=CODE_NT,
        )
        sr = bo.create_buffer_resource_from_addr(arg_s, num_records_bytes=i64_s_bytes)
        bo.buffer_store(
            fx.Int32(sb.to(fx.Int32)).to(fx.Int8),
            sr,
            _scale_off(rw, tx // 4),
            mask=(lane % 4) == 0,
            offset_is_bytes=True,
        )
        bo.buffer_store(e, cr, rw, mask=tx == 0)

    @flyc.jit
    def launch_slots4_oneshot_nw12_pull(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sr: fx.Int32,
        arg_slots: fx.Int64,
        arg_sh: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_rows,
            i32_q,
            i32_me,
            i32_sr,
            arg_slots,
            arg_sh,
            arg_b0,
            arg_b1,
            arg_b2,
            arg_b3,
            arg_r,
            arg_w,
            arg_res,
            arg_q,
            arg_s,
            i64_q_bytes,
            i64_s_bytes,
            arg_cnt,
            i32_eps,
        ).launch(grid=(fx.Int64(i32_rows), 1, 1), block=(nt12, 1, 1), stream=stream)

    launch_slots4_oneshot_nw12_pull.kernel_name = name
    launch_slots4_oneshot_nw12_pull.compile_hints = PRELOAD_HINTS
    return launch_slots4_oneshot_nw12_pull


def compile_slots4_ar_add_rmsnorm_mxfp8_oneshot():
    return compile_slots4_ar_add_rmsnorm_mxfp8_oneshot_nw12_pull()


# Peer-buffer layout and synchronization for the streamed INT8 reduction.


def stream_layout(max_rows):
    """(RED flag word, reduced-row offset, staging offset, bytes) of a buffer for max_rows."""
    red_off = 2 * max_rows * LINE * 4
    stg_off = red_off + (max_rows // WORLD) * ROWB
    return max_rows * LINE, red_off, stg_off, stg_off + max_rows * ROWB


SLOTS4_STM_MAX_ROWS = 4096  # rows < MAX_ROWS
SLOTS4_STM_RED, SLOTS4_STM_RED_OFF, SLOTS4_STM_STG_OFF, _SLOTS4_STM_BASE_BYTES = (
    stream_layout(SLOTS4_STM_MAX_ROWS)
)
SLOTS4_STM_RED2_OFF = _SLOTS4_STM_BASE_BYTES
SLOTS4_STM_BUF_BYTES = SLOTS4_STM_RED2_OFF + SLOTS4_STM_MAX_ROWS * ROWB


# Stream INT8 expert partials and return MXFP8 or BF16 for 161 to 1024 rows.
#
# Rows are handed over wave by wave (``NW * WORLD = 32 = LINE``) and normalized in one batch, which leaves one reducer
# barrier and no puller barrier when ``R == S``.


@flyc.jit
def publish_wave_stream(b0, b1, b2, b3, me, b, v, e, reducer):
    lane = fx.thread_idx.x % 64
    if reducer & (lane < WORLD - 1):
        p = (me + 1 + lane) % WORLD
        _flag_store(
            sel4(p, b0, b1, b2, b3) + fx.Int64((SLOTS4_STM_RED + b * LINE + v) * 4), e
        )


@flyc.jit
def wait_reduced_wave_stream(mine, b, v, e):
    if (fx.thread_idx.x % 64) == 0:
        _spin(mine, mine + fx.Int64((SLOTS4_STM_RED + b * LINE + v) * 4), e)


def compile_slots4_ar_add_rmsnorm_mxfp8_stream_int8(
    rpw: int = 2,
    owned_res: bool = True,
    sub_s: int | None = None,
    p2_push: bool | None = None,
):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    R = rpw
    if sub_s is not None:
        S = int(sub_s)
    elif R == 3:
        S = 3
    elif R == 2:
        S = 2
    else:
        S = sub_rows(R)
    assert R % S == 0, (R, S)
    N_SUB = R // S
    wave_mode = S <= 4
    p2_push = False if p2_push is None else bool(p2_push)
    red_off, red2_off, stg_off = (
        SLOTS4_STM_RED_OFF,
        SLOTS4_STM_RED2_OFF,
        SLOTS4_STM_STG_OFF,
    )
    MAX_Q_SLOT = SLOTS4_STM_MAX_ROWS // WORLD
    mode = "own" if owned_res else "fullres"
    wtag = "wave" if wave_mode else "block"
    handoff = "_dp" + ("_p2p" if p2_push else "") + "_hl_pe"
    NT6 = 384
    NW6 = 6
    name = f"slots4_stream_int8_bf16s_{mode}_r{R}_s{S}_{wtag}{handoff}_w6_h6144_ranks4"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 48]

    @flyc.kernel(name=name, known_block_size=[NT6, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sr: fx.Int32,
        arg_slots: fx.Int64,
        arg_sh: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
    ):
        _set_fp16_ovfl()
        tx, b = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me, q = i32_me, i32_q
        qg = (q + (R - 1)) // R
        qp = (qg + 7) // 8 * 8
        one, zero = fx.Int32(1), fx.Int32(0)
        grp = (
            (b >= qp).select(one, zero)
            + (b >= 2 * qp).select(one, zero)
            + (b >= 3 * qp).select(one, zero)
        )
        jg, inq = xcd_row(b - grp * qp, qg)
        c = (me + grp) % WORLD
        j0 = jg * R
        rw0 = c * q + j0
        live = inq & (rw0 < i32_rows)
        reducer = (grp == 0) & live
        puller = (grp != 0) & live
        if live:
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            bs = (arg_b0, arg_b1, arg_b2, arg_b3)
            mine = sel4(me, *bs)
            cr = bo.create_buffer_resource_from_addr(
                arg_cnt, num_records_bytes=SLOTS4_STM_MAX_ROWS * 4
            )
            offs = [tx * 4, tx * 4 + 1536]
            tids = [tx, tx + 384]
            always = fx.Boolean(True)
            odd = (lane & 1) == 1
            p = tx // 2 + odd.select(fx.Int32(192), fx.Int32(0))
            m_q = always
            q4 = lane % 4
            g_col = tx // 4 + (q4 == 1).select(fx.Int32(96), fx.Int32(0))
            m_s = (q4 == 0) | (q4 == 1)

            def row(base, cm, m):
                rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                return [
                    Vec(
                        bo.buffer_load(
                            rs,
                            offs[h],
                            vec_width=4,
                            dtype=fx.Int32,
                            mask=m,
                            cache_modifier=cm,
                        )
                    )
                    for h in range_constexpr(2)
                ]

            def store_row(vs, base, m, cm):
                rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=ROWB)
                for h in range_constexpr(2):
                    bo.buffer_store(vs[h], rs, offs[h], mask=m, cache_modifier=cm)

            def count(j):
                return (
                    fx.Int32(
                        bo.buffer_load(
                            cr,
                            rw0 + j * S,
                            vec_width=1,
                            dtype=fx.Int32,
                            cache_modifier=0x10,
                        )
                    )
                    + 1
                )

            def sub_ok(j):
                return (j0 + j * S < q) & (rw0 + j * S < i32_rows)

            def _norm_quant_all(part_arr, vals_list, wvf):
                result = norm_quant_rows(
                    part_arr,
                    vals_list,
                    wvf,
                    i32_eps,
                    lane,
                    wave,
                    odd,
                    q4,
                    six_waves=True,
                )
                if const_expr(N_SUB > 1):
                    fx.gpu.barrier()
                return result

            rot = wave % (WORLD - 1)
            qr = bo.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=i64_q_bytes
            )
            sr = bo.create_buffer_resource_from_addr(
                arg_s, num_records_bytes=i64_s_bytes
            )
            e_list = [count(j) for j in range_constexpr(N_SUB)]

            if puller:
                for j in range_constexpr(N_SUB):
                    ej = e_list[j]
                    sok = sub_ok(j)
                    for r in range_constexpr(S):
                        ri = j * S + r
                        rw = rw0 + ri
                        ok = (j0 + ri < q) & (rw < i32_rows)
                        sl = [
                            row(
                                arg_slots + fx.Int64(rw) * (SLOTS * ROWB) + k * ROWB,
                                2,
                                ok,
                            )
                            for k in range_constexpr(SLOTS)
                        ]
                        sh = row(arg_sh + fx.Int64(rw) * ROWB, 2, ok)
                        lv = [
                            local_sum([sl[k][h] for k in range_constexpr(SLOTS)], sh[h])
                            for h in range_constexpr(2)
                        ]
                        stg_dst = (
                            sel4(c, *bs)
                            + stg_off
                            + fx.Int64(me * MAX_Q_SLOT + j0 + ri) * ROWB
                        )
                        for h in range_constexpr(2):
                            int8_b32_store(lv[h], stg_dst, tids[h], ok)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    if const_expr(wave_mode):
                        arrive_wave(*bs, c, me, rw0 + j * S, wave, ej, sok)
                    else:
                        fx.gpu.barrier()
                        arrive(*bs, c, me, rw0 + j * S, ej, sok)
                if const_expr(owned_res):
                    for j in range_constexpr(N_SUB):
                        ej = e_list[j]
                        sok = sub_ok(j)
                        if sok:
                            if const_expr(wave_mode):
                                wait_reduced_wave_stream(mine, rw0 + j * S, wave, ej)
                            else:
                                wait_reduced(mine, rw0 + j * S, ej, SLOTS4_STM_RED)
                        p_pieces, p_scs = [], []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            src_base = (
                                mine
                                + red2_off
                                + fx.Int64(c * MAX_Q_SLOT + j0 + ri) * ROWB
                                if const_expr(p2_push)
                                else sel4(c, *bs) + red_off + fx.Int64(j0 + ri) * ROWB
                            )
                            src_rs = bo.create_buffer_resource_from_addr(
                                src_base, num_records_bytes=ROWB
                            )
                            p_pieces.append(
                                Vec(
                                    bo.buffer_load(
                                        src_rs,
                                        p * 4,
                                        vec_width=4,
                                        dtype=fx.Int32,
                                        mask=m_q & ok,
                                        cache_modifier=SYS,
                                    )
                                )
                            )
                            m_pack = ok & (lane < 8)
                            sdw = fx.Int32(
                                bo.buffer_load(
                                    src_rs,
                                    fx.Int32(1536) + wave * 8 + lane,
                                    vec_width=1,
                                    dtype=fx.Int32,
                                    mask=m_pack,
                                    cache_modifier=SYS,
                                )
                            )
                            p_scs.append(sdw)
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            bo.buffer_store(
                                p_pieces[r],
                                qr,
                                _code_off(rw, p) // 4,
                                mask=m_q & ok,
                                cache_modifier=CODE_NT,
                            )
                            w_sc = fx.Int32(
                                fx.rocdl.ds_bpermute(
                                    T.i32, (q4 * 4 + (lane // 16)) * 4, p_scs[r]
                                )
                            )
                            sc_u8 = ((w_sc >> (((lane // 4) % 4) * 8)) & 0xFF).to(
                                fx.Uint8
                            )
                            bo.buffer_store(
                                sc_u8,
                                sr,
                                _scale_off(rw, g_col),
                                mask=m_s & ok,
                                cache_modifier=CODE_NT,
                            )
                        bo.buffer_store(
                            ej,
                            cr,
                            rw0 + j * S,
                            mask=(tx == 0) & sok,
                            cache_modifier=0x10,
                        )
                else:
                    wv = row(arg_w, 0, always)
                    wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
                    for j in range_constexpr(N_SUB):
                        ej = e_list[j]
                        sok = sub_ok(j)
                        if sok:
                            if const_expr(wave_mode):
                                wait_reduced_wave_stream(mine, rw0 + j * S, wave, ej)
                            else:
                                wait_reduced(mine, rw0 + j * S, ej, SLOTS4_STM_RED)
                        s_list = []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            res_pk = row(
                                sel4(c, *bs) + red_off + fx.Int64(j0 + ri) * ROWB,
                                SYS,
                                ok,
                            )
                            store_row(res_pk, arg_res + fx.Int64(rw) * ROWB, ok, 0)
                            s_list.append(
                                [bf16x8(res_pk[h]) for h in range_constexpr(2)]
                            )
                        pieces, scs = _norm_quant_all(part, s_list, wvf)
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            bo.buffer_store(
                                pieces[r],
                                qr,
                                _code_off(rw, p) // 4,
                                mask=m_q & ok,
                                cache_modifier=CODE_NT,
                            )
                            bo.buffer_store(
                                scs[r],
                                sr,
                                _scale_off(rw, g_col),
                                mask=m_s & ok,
                                cache_modifier=CODE_NT,
                            )
                        bo.buffer_store(
                            ej,
                            cr,
                            rw0 + j * S,
                            mask=(tx == 0) & sok,
                            cache_modifier=0x10,
                        )

            if reducer:
                wv = row(arg_w, 0, always)
                wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
                for j in range_constexpr(N_SUB):
                    ej = e_list[j]
                    sok = sub_ok(j)
                    locs_h, rvs_h = [], []
                    for r in range_constexpr(S):
                        ri = j * S + r
                        rw = rw0 + ri
                        ok = (j0 + ri < q) & (rw < i32_rows)
                        sl = [
                            row(
                                arg_slots + fx.Int64(rw) * (SLOTS * ROWB) + k * ROWB,
                                2,
                                ok,
                            )
                            for k in range_constexpr(SLOTS)
                        ]
                        sh = row(arg_sh + fx.Int64(rw) * ROWB, 2, ok)
                        rv = row(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2), 0, ok)
                        locs_h.append(
                            [
                                local_sum(
                                    [sl[k][h] for k in range_constexpr(SLOTS)], sh[h]
                                )
                                for h in range_constexpr(2)
                            ]
                        )
                        rvs_h.append(rv)
                    if const_expr(wave_mode):
                        wait_pullers_wave(mine, me, rw0 + j * S, wave, ej, sok)
                    else:
                        wait_pullers(mine, me, rw0 + j * S, ej, sok)
                    if const_expr(owned_res):
                        vals_list, res_pks = [], []
                        peers_all = []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            peer = [
                                [
                                    int8_b32_fetch_wave(
                                        mine
                                        + stg_off
                                        + fx.Int64(
                                            ((me + 1 + (t + rot) % (WORLD - 1)) % WORLD)
                                            * MAX_Q_SLOT
                                            + j0
                                            + ri
                                        )
                                        * ROWB,
                                        tids[h],
                                        ok,
                                    )
                                    for h in range_constexpr(2)
                                ]
                                for t in range_constexpr(WORLD - 1)
                            ]
                            peers_all.append(peer)
                        for r in range_constexpr(S):
                            peer = peers_all[r]
                            loc = locs_h[r]
                            rv = rvs_h[r]
                            vals, rpk = [], []
                            for h in range_constexpr(2):
                                sf = sum4_int8_to_f32(
                                    loc[h],
                                    [peer[t][h] for t in range_constexpr(WORLD - 1)],
                                    tids[h],
                                    rot,
                                )
                                rvf = bf16x8(rv[h])
                                sv = [sf[n] + rvf[n] for n in range_constexpr(8)]
                                vals.append(sv)
                                rpk.append(
                                    Vec.from_elements(
                                        [
                                            pk_bf16(sv[2 * n], sv[2 * n + 1])
                                            for n in range_constexpr(4)
                                        ],
                                        fx.Int32,
                                    )
                                )
                            vals_list.append(vals)
                            res_pks.append(rpk)
                        pieces, scs = _norm_quant_all(part, vals_list, wvf)
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            sc32 = scs[r].to(fx.Int32) & 0xFF
                            l4 = lane & 3
                            q_sel = (lane >= 4).select(fx.Int32(1), fx.Int32(0))
                            b0 = fx.Int32(
                                fx.rocdl.ds_bpermute(T.i32, (l4 * 16 + q_sel) * 4, sc32)
                            )
                            b1 = fx.Int32(
                                fx.rocdl.ds_bpermute(
                                    T.i32, (l4 * 16 + 4 + q_sel) * 4, sc32
                                )
                            )
                            b2 = fx.Int32(
                                fx.rocdl.ds_bpermute(
                                    T.i32, (l4 * 16 + 8 + q_sel) * 4, sc32
                                )
                            )
                            b3 = fx.Int32(
                                fx.rocdl.ds_bpermute(
                                    T.i32, (l4 * 16 + 12 + q_sel) * 4, sc32
                                )
                            )
                            sdw = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                            m_pack = ok & (lane < 8)
                            if const_expr(p2_push):
                                slot_off = (
                                    fx.Int64(red2_off)
                                    + fx.Int64(me * MAX_Q_SLOT + j0 + ri) * ROWB
                                )
                                for t in range_constexpr(WORLD - 1):
                                    pr = (me + 1 + (t + rot) % (WORLD - 1)) % WORLD
                                    dst_rs = bo.create_buffer_resource_from_addr(
                                        sel4(pr, *bs) + slot_off,
                                        num_records_bytes=ROWB,
                                    )
                                    bo.buffer_store(
                                        pieces[r],
                                        dst_rs,
                                        p * 4,
                                        mask=m_q & ok,
                                        cache_modifier=SYS,
                                    )
                                    bo.buffer_store(
                                        sdw,
                                        dst_rs,
                                        fx.Int32(1536) + wave * 8 + lane,
                                        mask=m_pack,
                                        cache_modifier=SYS,
                                    )
                            else:
                                dst_rs = bo.create_buffer_resource_from_addr(
                                    mine + red_off + fx.Int64(j0 + ri) * ROWB,
                                    num_records_bytes=ROWB,
                                )
                                bo.buffer_store(
                                    pieces[r],
                                    dst_rs,
                                    p * 4,
                                    mask=m_q & ok,
                                    cache_modifier=SYS,
                                )
                                bo.buffer_store(
                                    sdw,
                                    dst_rs,
                                    fx.Int32(1536) + wave * 8 + lane,
                                    mask=m_pack,
                                    cache_modifier=SYS,
                                )
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        if const_expr(wave_mode):
                            publish_wave_stream(*bs, me, rw0 + j * S, wave, ej, sok)
                        else:
                            fx.gpu.barrier()
                            publish(*bs, me, rw0 + j * S, ej, sok, SLOTS4_STM_RED)
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            store_row(res_pks[r], arg_res + fx.Int64(rw) * ROWB, ok, 0)
                            bo.buffer_store(
                                pieces[r],
                                qr,
                                _code_off(rw, p) // 4,
                                mask=m_q & ok,
                                cache_modifier=CODE_NT,
                            )
                            bo.buffer_store(
                                scs[r],
                                sr,
                                _scale_off(rw, g_col),
                                mask=m_s & ok,
                                cache_modifier=CODE_NT,
                            )
                    else:
                        res_pks = []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            loc = locs_h[r]
                            rv = rvs_h[r]
                            peer = [
                                [
                                    int8_b32_fetch_wave(
                                        mine
                                        + stg_off
                                        + fx.Int64(
                                            ((me + 1 + (t + rot) % (WORLD - 1)) % WORLD)
                                            * MAX_Q_SLOT
                                            + j0
                                            + ri
                                        )
                                        * ROWB,
                                        tids[h],
                                        ok,
                                    )
                                    for h in range_constexpr(2)
                                ]
                                for t in range_constexpr(WORLD - 1)
                            ]
                            rpk = []
                            for h in range_constexpr(2):
                                sf = sum4_int8_to_f32(
                                    loc[h],
                                    [peer[t][h] for t in range_constexpr(WORLD - 1)],
                                    tids[h],
                                    rot,
                                )
                                rvf = bf16x8(rv[h])
                                sv = [sf[n] + rvf[n] for n in range_constexpr(8)]
                                rpk.append(
                                    Vec.from_elements(
                                        [
                                            pk_bf16(sv[2 * n], sv[2 * n + 1])
                                            for n in range_constexpr(4)
                                        ],
                                        fx.Int32,
                                    )
                                )
                            store_row(
                                rpk, mine + red_off + fx.Int64(j0 + ri) * ROWB, ok, SYS
                            )
                            res_pks.append(rpk)
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        if const_expr(wave_mode):
                            publish_wave_stream(*bs, me, rw0 + j * S, wave, ej, sok)
                        else:
                            fx.gpu.barrier()
                            publish(*bs, me, rw0 + j * S, ej, sok, SLOTS4_STM_RED)
                        s_bf16 = [
                            [bf16x8(res_pks[r][h]) for h in range_constexpr(2)]
                            for r in range_constexpr(S)
                        ]
                        pieces, scs = _norm_quant_all(part, s_bf16, wvf)
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            store_row(res_pks[r], arg_res + fx.Int64(rw) * ROWB, ok, 0)
                            bo.buffer_store(
                                pieces[r],
                                qr,
                                _code_off(rw, p) // 4,
                                mask=m_q & ok,
                                cache_modifier=CODE_NT,
                            )
                            bo.buffer_store(
                                scs[r],
                                sr,
                                _scale_off(rw, g_col),
                                mask=m_s & ok,
                                cache_modifier=CODE_NT,
                            )
                    bo.buffer_store(
                        ej, cr, rw0 + j * S, mask=(tx == 0) & sok, cache_modifier=0x10
                    )

    @flyc.jit
    def launch_slots4_ar_stream_int8(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sr: fx.Int32,
        arg_slots: fx.Int64,
        arg_sh: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_rows,
            i32_q,
            i32_me,
            i32_sr,
            arg_slots,
            arg_sh,
            arg_b0,
            arg_b1,
            arg_b2,
            arg_b3,
            arg_r,
            arg_w,
            arg_res,
            arg_q,
            arg_s,
            i64_q_bytes,
            i64_s_bytes,
            arg_cnt,
            i32_eps,
        ).launch(
            grid=(fx.Int64(xcd_grid((i32_q + (R - 1)) // R) * WORLD), 1, 1),
            block=(NT6, 1, 1),
            stream=stream,
        )

    launch_slots4_ar_stream_int8.kernel_name = name
    launch_slots4_ar_stream_int8.compile_hints = PRELOAD_HINTS
    return launch_slots4_ar_stream_int8


# The streamed form of the registered INT8 reduction, 225 to 1024 rows.
#
# Six waves of 64 threads take 16 contiguous columns each, so a thread moves one 16-byte piece per row over xGMI. Rows
# are handed over wave by wave.


def compile_ar_add_rmsnorm_stream_int8(
    rpw: int = 2,
    owned_res: bool = True,
    sub_s: int | None = None,
    p2_push: bool | None = None,
):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    R = rpw
    if sub_s is not None:
        S = int(sub_s)
    elif R == 3:
        S = 3
    elif R == 2:
        S = 2
    else:
        S = sub_rows(R)
    assert R % S == 0, (R, S)
    N_SUB = R // S
    wave_mode = S <= 4
    p2_push = False if p2_push is None else bool(p2_push)
    BUF_MAX_ROWS = REG_MAX_ROWS if wave_mode else STM_MAX_ROWS
    BUF_RED_OFF = REG_RED_OFF if wave_mode else STM_RED_OFF
    BUF_RED2_OFF = REG_RED2_OFF if wave_mode else STM_RED2_OFF
    BUF_STG_OFF = REG_STG_OFF if wave_mode else STM_STG_OFF
    MAX_Q_SLOT = BUF_MAX_ROWS // WORLD
    mode = "own" if owned_res else "fullres"
    wtag = "wave" if wave_mode else "block"
    handoff = "_dp" + ("_p2p" if p2_push else "") + "_hl"
    NT6 = 384
    NW6 = 6
    name = f"ar_stream_int8_bf16s_{mode}_r{R}_s{S}_{wtag}{handoff}_w6dw4_h6144_ranks4"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 48]

    @flyc.kernel(name=name, known_block_size=[NT6, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sx: fx.Int32,
        i32_sr: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_out: fx.Int64,
        arg_res: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
    ):
        tx, b = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me, q = i32_me, i32_q
        qg = (q + (R - 1)) // R
        qp = (qg + 7) // 8 * 8
        one, zero = fx.Int32(1), fx.Int32(0)
        grp = (
            (b >= qp).select(one, zero)
            + (b >= 2 * qp).select(one, zero)
            + (b >= 3 * qp).select(one, zero)
        )
        jg, inq = xcd_row(b - grp * qp, qg)
        c = (me + grp) % WORLD
        j0 = jg * R
        rw0 = c * q + j0
        live = inq & (rw0 < i32_rows)
        reducer = (grp == 0) & live
        puller = (grp != 0) & live
        if live:
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            bs = (arg_b0, arg_b1, arg_b2, arg_b3)
            mine = sel4(me, *bs)
            cr = bo.create_buffer_resource_from_addr(
                arg_cnt, num_records_bytes=BUF_MAX_ROWS * 4
            )
            offs = [tx * 8, tx * 8 + 4]

            def count(j):
                return (
                    fx.Int32(
                        bo.buffer_load(
                            cr,
                            rw0 + j * S,
                            vec_width=1,
                            dtype=fx.Int32,
                            cache_modifier=0x10,
                        )
                    )
                    + 1
                )

            def sub_ok(j):
                return (j0 + j * S < q) & (rw0 + j * S < i32_rows)

            def _norm_all(part_arr, s_list, wv):
                accs = [
                    wave_sum_lane63(seq_sum_sq(s_list[r])) for r in range_constexpr(S)
                ]
                for r in range_constexpr(S):
                    if lane == 63:
                        part_arr[r * NW6 + wave] = accs[r]
                fx.gpu.barrier()
                ypks = []
                for r in range_constexpr(S):
                    rstd = rsqrt_rn(
                        _block_sum6(
                            [part_arr[r * NW6 + n] for n in range_constexpr(NW6)]
                        ),
                        i32_eps.bitcast(fx.Float32),
                    )
                    ys = [
                        (s_list[r][n] * rstd) * (wv[n] + fx.Float32(1.0))
                        for n in range_constexpr(16)
                    ]
                    y0 = Vec.from_elements(
                        [pk_bf16(ys[2 * n], ys[2 * n + 1]) for n in range_constexpr(4)],
                        fx.Int32,
                    )
                    y1 = Vec.from_elements(
                        [
                            pk_bf16(ys[8 + 2 * n], ys[8 + 2 * n + 1])
                            for n in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                    ypks.append([y0, y1])
                if const_expr(N_SUB > 1):
                    fx.gpu.barrier()
                return ypks

            rot = wave % (WORLD - 1)
            e_list = [count(j) for j in range_constexpr(N_SUB)]

            if puller:
                for j in range_constexpr(N_SUB):
                    ej = e_list[j]
                    sok = sub_ok(j)
                    for r in range_constexpr(S):
                        ri = j * S + r
                        rw = rw0 + ri
                        ok = (j0 + ri < q) & (rw < i32_rows)
                        xr = bo.create_buffer_resource_from_addr(
                            arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2),
                            num_records_bytes=ROWB,
                        )
                        stg_dst = (
                            sel4(c, *bs)
                            + BUF_STG_OFF
                            + fx.Int64(me * MAX_Q_SLOT + j0 + ri) * ROWB
                        )
                        lv = [
                            Vec(
                                bo.buffer_load(
                                    xr,
                                    offs[h],
                                    vec_width=4,
                                    dtype=fx.Int32,
                                    mask=ok,
                                    cache_modifier=2,
                                )
                            )
                            for h in range_constexpr(2)
                        ]
                        int8_b32_store16(lv, stg_dst, tx, lane, wave, ok)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    if const_expr(wave_mode):
                        register_arrive(*bs, c, me, rw0 + j * S, wave, ej, sok)
                    else:
                        fx.gpu.barrier()
                        arrive(*bs, c, me, rw0 + j * S, ej, sok)
                if const_expr(owned_res):
                    for j in range_constexpr(N_SUB):
                        ej = e_list[j]
                        sok = sub_ok(j)
                        if sok:
                            if const_expr(wave_mode):
                                register_wait_reduced(mine, rw0 + j * S, wave, ej)
                            else:
                                wait_reduced(mine, rw0 + j * S, ej, STM_RED)
                        fetches = []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            sb = (
                                mine
                                + BUF_RED2_OFF
                                + fx.Int64(c * MAX_Q_SLOT + j0 + ri) * ROWB
                                if const_expr(p2_push)
                                else sel4(c, *bs)
                                + BUF_RED_OFF
                                + fx.Int64(j0 + ri) * ROWB
                            )
                            fetches.append(int8_b32_fetch16(sb, tx, lane, wave, ok))
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            outr = bo.create_buffer_resource_from_addr(
                                arg_out + fx.Int64(rw) * ROWB, num_records_bytes=ROWB
                            )
                            y_pul = int8_b32_finish16(fetches[r], lane)
                            y0 = Vec.from_elements(
                                [
                                    pk_bf16(y_pul[2 * n], y_pul[2 * n + 1])
                                    for n in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                            y1 = Vec.from_elements(
                                [
                                    pk_bf16(y_pul[8 + 2 * n], y_pul[8 + 2 * n + 1])
                                    for n in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                            bo.buffer_store(y0, outr, offs[0], mask=ok)
                            bo.buffer_store(y1, outr, offs[1], mask=ok)
                        bo.buffer_store(
                            ej,
                            cr,
                            rw0 + j * S,
                            mask=(tx == 0) & sok,
                            cache_modifier=0x10,
                        )
                else:
                    wr = bo.create_buffer_resource_from_addr(
                        arg_w, num_records_bytes=ROWB
                    )
                    wv = bf16x8(
                        Vec(bo.buffer_load(wr, offs[0], vec_width=4, dtype=fx.Int32))
                    ) + bf16x8(
                        Vec(bo.buffer_load(wr, offs[1], vec_width=4, dtype=fx.Int32))
                    )
                    for j in range_constexpr(N_SUB):
                        ej = e_list[j]
                        sok = sub_ok(j)
                        if sok:
                            if const_expr(wave_mode):
                                register_wait_reduced(mine, rw0 + j * S, wave, ej)
                            else:
                                wait_reduced(mine, rw0 + j * S, ej, STM_RED)
                        s_list = []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            src_rs = bo.create_buffer_resource_from_addr(
                                sel4(c, *bs) + BUF_RED_OFF + fx.Int64(j0 + ri) * ROWB,
                                num_records_bytes=ROWB,
                            )
                            resr = bo.create_buffer_resource_from_addr(
                                arg_res + fx.Int64(rw) * ROWB, num_records_bytes=ROWB
                            )
                            p0 = Vec(
                                bo.buffer_load(
                                    src_rs,
                                    offs[0],
                                    vec_width=4,
                                    dtype=fx.Int32,
                                    mask=ok,
                                    cache_modifier=SYS,
                                )
                            )
                            p1 = Vec(
                                bo.buffer_load(
                                    src_rs,
                                    offs[1],
                                    vec_width=4,
                                    dtype=fx.Int32,
                                    mask=ok,
                                    cache_modifier=SYS,
                                )
                            )
                            bo.buffer_store(p0, resr, offs[0], mask=ok)
                            bo.buffer_store(p1, resr, offs[1], mask=ok)
                            s_list.append(bf16x8(p0) + bf16x8(p1))
                        ypks = _norm_all(part, s_list, wv)
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            outr = bo.create_buffer_resource_from_addr(
                                arg_out + fx.Int64(rw) * ROWB, num_records_bytes=ROWB
                            )
                            bo.buffer_store(ypks[r][0], outr, offs[0], mask=ok)
                            bo.buffer_store(ypks[r][1], outr, offs[1], mask=ok)
                        bo.buffer_store(
                            ej,
                            cr,
                            rw0 + j * S,
                            mask=(tx == 0) & sok,
                            cache_modifier=0x10,
                        )

            if reducer:
                wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=ROWB)
                wv = bf16x8(
                    Vec(bo.buffer_load(wr, offs[0], vec_width=4, dtype=fx.Int32))
                ) + bf16x8(
                    Vec(bo.buffer_load(wr, offs[1], vec_width=4, dtype=fx.Int32))
                )
                for j in range_constexpr(N_SUB):
                    ej = e_list[j]
                    sok = sub_ok(j)
                    locs_h, rvs_h = [], []
                    for r in range_constexpr(S):
                        ri = j * S + r
                        rw = rw0 + ri
                        ok = (j0 + ri < q) & (rw < i32_rows)
                        xr = bo.create_buffer_resource_from_addr(
                            arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2),
                            num_records_bytes=ROWB,
                        )
                        rr = bo.create_buffer_resource_from_addr(
                            arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2),
                            num_records_bytes=ROWB,
                        )
                        locs_h.append(
                            [
                                Vec(
                                    bo.buffer_load(
                                        xr,
                                        offs[h],
                                        vec_width=4,
                                        dtype=fx.Int32,
                                        mask=ok,
                                        cache_modifier=2,
                                    )
                                )
                                for h in range_constexpr(2)
                            ]
                        )
                        rvs_h.append(
                            bf16x8(
                                Vec(
                                    bo.buffer_load(
                                        rr,
                                        offs[0],
                                        vec_width=4,
                                        dtype=fx.Int32,
                                        mask=ok,
                                    )
                                )
                            )
                            + bf16x8(
                                Vec(
                                    bo.buffer_load(
                                        rr,
                                        offs[1],
                                        vec_width=4,
                                        dtype=fx.Int32,
                                        mask=ok,
                                    )
                                )
                            )
                        )
                    if const_expr(wave_mode):
                        register_wait_pullers(mine, me, rw0 + j * S, wave, ej, sok)
                    else:
                        wait_pullers(mine, me, rw0 + j * S, ej, sok)
                    if const_expr(owned_res):
                        s_list, res_pks, peers_all = [], [], []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            peers = [
                                int8_b32_fetch16(
                                    mine
                                    + BUF_STG_OFF
                                    + fx.Int64(
                                        ((me + 1 + (t + rot) % (WORLD - 1)) % WORLD)
                                        * MAX_Q_SLOT
                                        + j0
                                        + ri
                                    )
                                    * ROWB,
                                    tx,
                                    lane,
                                    wave,
                                    ok,
                                )
                                for t in range_constexpr(WORLD - 1)
                            ]
                            peers_all.append(peers)
                        for r in range_constexpr(S):
                            sum_f32 = sum4_int8_16_to_f32(
                                locs_h[r], peers_all[r], lane, rot
                            )
                            s = [sum_f32[n] + rvs_h[r][n] for n in range_constexpr(16)]
                            s_list.append(s)
                            res_pks.append(
                                [
                                    Vec.from_elements(
                                        [
                                            pk_bf16(s[2 * n], s[2 * n + 1])
                                            for n in range_constexpr(4)
                                        ],
                                        fx.Int32,
                                    ),
                                    Vec.from_elements(
                                        [
                                            pk_bf16(s[8 + 2 * n], s[8 + 2 * n + 1])
                                            for n in range_constexpr(4)
                                        ],
                                        fx.Int32,
                                    ),
                                ]
                            )
                        ypks = _norm_all(part, s_list, wv)
                        red_qs = []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            if const_expr(p2_push):
                                red_qs.append(
                                    int8_b32_store16_3peers(
                                        ypks[r],
                                        *bs,
                                        me,
                                        fx.Int64(BUF_RED2_OFF)
                                        + fx.Int64(me * MAX_Q_SLOT + j0 + ri) * ROWB,
                                        tx,
                                        lane,
                                        wave,
                                        rot,
                                        ok,
                                    )
                                )
                            else:
                                red_qs.append(
                                    int8_b32_store16(
                                        ypks[r],
                                        mine + BUF_RED_OFF + fx.Int64(j0 + ri) * ROWB,
                                        tx,
                                        lane,
                                        wave,
                                        ok,
                                    )
                                )
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        if const_expr(wave_mode):
                            register_publish(*bs, me, rw0 + j * S, wave, ej, sok)
                        else:
                            fx.gpu.barrier()
                            publish(*bs, me, rw0 + j * S, ej, sok, STM_RED)
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            resr = bo.create_buffer_resource_from_addr(
                                arg_res + fx.Int64(rw) * ROWB, num_records_bytes=ROWB
                            )
                            outr = bo.create_buffer_resource_from_addr(
                                arg_out + fx.Int64(rw) * ROWB, num_records_bytes=ROWB
                            )
                            bo.buffer_store(res_pks[r][0], resr, offs[0], mask=ok)
                            bo.buffer_store(res_pks[r][1], resr, offs[1], mask=ok)
                            y_red = int8_b32_decode16_f32(*red_qs[r])
                            y0 = Vec.from_elements(
                                [
                                    pk_bf16(y_red[2 * n], y_red[2 * n + 1])
                                    for n in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                            y1 = Vec.from_elements(
                                [
                                    pk_bf16(y_red[8 + 2 * n], y_red[8 + 2 * n + 1])
                                    for n in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                            bo.buffer_store(y0, outr, offs[0], mask=ok)
                            bo.buffer_store(y1, outr, offs[1], mask=ok)
                    else:
                        res_pks = []
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            loc, rv = locs_h[r], rvs_h[r]
                            peers = [
                                int8_b32_fetch16(
                                    mine
                                    + BUF_STG_OFF
                                    + fx.Int64(
                                        ((me + 1 + (t + rot) % (WORLD - 1)) % WORLD)
                                        * MAX_Q_SLOT
                                        + j0
                                        + ri
                                    )
                                    * ROWB,
                                    tx,
                                    lane,
                                    wave,
                                    ok,
                                )
                                for t in range_constexpr(WORLD - 1)
                            ]
                            dst_rs = bo.create_buffer_resource_from_addr(
                                mine + BUF_RED_OFF + fx.Int64(j0 + ri) * ROWB,
                                num_records_bytes=ROWB,
                            )
                            sum_f32 = sum4_int8_16_to_f32(loc, peers, lane, rot)
                            s = [sum_f32[n] + rv[n] for n in range_constexpr(16)]
                            rpk0 = Vec.from_elements(
                                [
                                    pk_bf16(s[2 * n], s[2 * n + 1])
                                    for n in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                            rpk1 = Vec.from_elements(
                                [
                                    pk_bf16(s[8 + 2 * n], s[8 + 2 * n + 1])
                                    for n in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                            bo.buffer_store(
                                rpk0, dst_rs, offs[0], mask=ok, cache_modifier=SYS
                            )
                            bo.buffer_store(
                                rpk1, dst_rs, offs[1], mask=ok, cache_modifier=SYS
                            )
                            res_pks.append([rpk0, rpk1])
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        if const_expr(wave_mode):
                            register_publish(*bs, me, rw0 + j * S, wave, ej, sok)
                        else:
                            fx.gpu.barrier()
                            publish(*bs, me, rw0 + j * S, ej, sok, STM_RED)
                        ypks = _norm_all(
                            part,
                            [
                                bf16x8(res_pks[r][0]) + bf16x8(res_pks[r][1])
                                for r in range_constexpr(S)
                            ],
                            wv,
                        )
                        for r in range_constexpr(S):
                            ri = j * S + r
                            rw = rw0 + ri
                            ok = (j0 + ri < q) & (rw < i32_rows)
                            resr = bo.create_buffer_resource_from_addr(
                                arg_res + fx.Int64(rw) * ROWB, num_records_bytes=ROWB
                            )
                            outr = bo.create_buffer_resource_from_addr(
                                arg_out + fx.Int64(rw) * ROWB, num_records_bytes=ROWB
                            )
                            bo.buffer_store(res_pks[r][0], resr, offs[0], mask=ok)
                            bo.buffer_store(res_pks[r][1], resr, offs[1], mask=ok)
                            bo.buffer_store(ypks[r][0], outr, offs[0], mask=ok)
                            bo.buffer_store(ypks[r][1], outr, offs[1], mask=ok)
                    bo.buffer_store(
                        ej, cr, rw0 + j * S, mask=(tx == 0) & sok, cache_modifier=0x10
                    )

    @flyc.jit
    def launch_ar_stream_int8(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sx: fx.Int32,
        i32_sr: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_out: fx.Int64,
        arg_res: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_rows,
            i32_q,
            i32_me,
            i32_sx,
            i32_sr,
            arg_x,
            arg_b0,
            arg_b1,
            arg_b2,
            arg_b3,
            arg_r,
            arg_w,
            arg_out,
            arg_res,
            arg_cnt,
            i32_eps,
        ).launch(
            grid=(fx.Int64(xcd_grid((i32_q + (R - 1)) // R) * WORLD), 1, 1),
            block=(NT6, 1, 1),
            stream=stream,
        )

    launch_ar_stream_int8.kernel_name = name
    launch_ar_stream_int8.compile_hints = PRELOAD_HINTS
    return launch_ar_stream_int8
