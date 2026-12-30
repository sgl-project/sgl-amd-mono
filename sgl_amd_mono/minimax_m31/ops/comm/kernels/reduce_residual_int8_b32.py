# SPDX-License-Identifier: Apache-2.0
"""INT8 wire format with one BF16 scale per 32 columns, for the TP4 all-reduce + norm kernels.

It fits their existing 12288-byte row slots. All four ranks decode to the same bits. The reciprocal of the scale is
the hardware ``rcp``, not an IEEE division."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ...common.device import (
    _codes,
    _e8m0,
    bf16x8,
    max_dpp,
    maxnum,
    minnum,
    pk_bf16,
    rsqrt_rn,
    seq_sum_sq,
    swap_xor1,
    wave_sum_lane63,
)
from ...common.h6144_layout import H
from ...norm.kernels.add_mxfp8 import _block_sum
from .reduce_residual_common import SYS
from .shared import _block_sum6, sel4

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
            _block_sum6(partials) if const_expr(six_waves) else _block_sum(partials),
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
