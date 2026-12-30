# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/attention/mxfp8_qkv_norm_rope_nvfp4_insert_n2560_k6144_rot64_p128/kernel.py
"""Epilogue shared by the three small-batch QKV launch schedules.

Each wave preloads the metadata for one or two pairs while the matrix
waves run. Once their split-K slabs are visible, apply normalization and
RoPE, then write the queries and row-major NVFP4 cache directly.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import BFloat16, Float32, T
from flydsl.expr.typing import Vector as Vec

from ...common.device import _bits, _f32, maxnum, minnum, pk_bf16
from .decode import _pk_fp8
from .qkv_nvfp4 import (
    BLK,
    F448,
    F448N,
    D,
    _bf16x4,
    _gptr,
    _quant4,
    _rsq,
    _xor_lane,
    _xsum,
)
from .qkv_quant import _quant4_table

NQ, NKV, NIQ, ROT = 16, 1, 1, 64
HALF = ROT // 2
SIDE = NKV * BLK * 72
NR = NQ + NKV + 1 + NIQ
ROW = (NR + NKV) * D
SC1 = 0x10


@flyc.jit
def tail_pre(
    i32_m,
    i32_cs_rows,
    arg_pos,
    arg_slot,
    arg_islot,
    arg_cs,
    arg_qw,
    arg_kw,
    arg_ks,
    arg_vs,
    arg_iqw,
    arg_ikw,
    lane,
    PRE_SCALES,
    s,
    pair,
):
    """Load the pair’s positions, RoPE coefficients, norm weights and cache slots."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    hl = lane % 32
    dim0 = hl * 4
    tok = pair * 2 + lane // 32
    live = tok < i32_m
    is_n = s < NR
    is_v = s >= NR
    is_q = s < NQ
    is_k = (s >= NQ) & (s < NQ + NKV)
    is_ik = s == NQ + NKV
    sl_r = bo.create_buffer_resource_from_addr(
        arg_slot, num_records_bytes=fx.Int64(i32_m) * 8
    )
    pos_r = bo.create_buffer_resource_from_addr(
        arg_pos, num_records_bytes=fx.Int64(i32_m) * 8
    )
    isl_r = bo.create_buffer_resource_from_addr(
        arg_islot, num_records_bytes=fx.Int64(i32_m) * 8
    )
    cs_r = bo.create_buffer_resource_from_addr(
        arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (ROT * 2)
    )
    w_addr = is_q.select(arg_qw, is_k.select(arg_kw, is_ik.select(arg_ikw, arg_iqw)))
    wr = bo.create_buffer_resource_from_addr(w_addr, num_records_bytes=D * 2)
    pos = fx.Int32(
        bo.buffer_load(pos_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live & is_n)
    )
    mslot = fx.Int32(
        bo.buffer_load(
            sl_r,
            tok * 2,
            vec_width=1,
            dtype=fx.Int32,
            mask=live & (is_k | is_v),
        )
    )
    islot = fx.Int32(
        bo.buffer_load(isl_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live & is_ik)
    )
    wv = Vec(bo.buffer_load(wr, hl * 2, vec_width=2, dtype=fx.Int32))
    first = dim0 < HALF
    in_rope = dim0 < ROT
    ib = first.select(dim0, dim0 - HALF)
    cs_off = (pos * ROT + ib) // 2
    cosv = Vec(
        bo.buffer_load(
            cs_r,
            cs_off,
            vec_width=2,
            dtype=fx.Int32,
            mask=live & in_rope & is_n,
        )
    )
    sinv = Vec(
        bo.buffer_load(
            cs_r,
            cs_off + HALF // 2,
            vec_width=2,
            dtype=fx.Int32,
            mask=live & in_rope & is_n,
        )
    )
    if const_expr(
        PRE_SCALES
    ):  # the global K / V scales, so the tail's quantizers do not wait for them
        ksb = fx.Float32(_gptr(arg_ks, T.f32, 4)[0]).bitcast(fx.Int32)
        vsb = fx.Float32(_gptr(arg_vs, T.f32, 4)[0]).bitcast(fx.Int32)
        return [mslot, islot, wv, cosv, sinv, ksb, vsb]
    return [mslot, islot, wv, cosv, sinv]


@flyc.jit
def tail_post(
    i32_m,
    i32_eps,
    i32_iq_st,
    i64_kv_st,
    i64_idx_st,
    arg_q,
    arg_iq,
    arg_kv,
    arg_idx,
    arg_ks,
    arg_vs,
    slab,
    lane,
    smem,
    KS,
    PRE_SCALES,
    USE_TABLE,
    row_end,
    s,
    pairs,
    pres,
):
    """Read the slabs in split order. Preserve the BF16 rounding before quantization."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    hl = lane % 32
    hi16 = (hl & 16) != 0
    dim0 = hl * 4
    toks = [pair * 2 + lane // 32 for pair in pairs]
    if const_expr(KS == 2):
        # In the two-split schedule, adjacent owners can share a slab.
        lives = [(tk < i32_m) & (tk < row_end) for tk in toks]
    else:
        lives = [tk < i32_m for tk in toks]
    eps = i32_eps.bitcast(fx.Float32)
    TP = len(pairs)

    def load4(tok, col_elem, live):
        return [
            Vec(
                bo.buffer_load(
                    slab,
                    (k * i32_m + tok) * ROW + col_elem + dim0,
                    vec_width=4,
                    dtype=Float32,
                    mask=live,
                    cache_modifier=SC1,
                )
            )
            for k in range_constexpr(KS)
        ]

    def sum4(frags):
        acc = Vec.filled(4, 0.0, Float32)
        for k in range_constexpr(KS):
            acc = acc + frags[k]
        e = acc.to(BFloat16).to(Float32)
        return [e[i] for i in range_constexpr(4)]

    if s < NR:
        is_q = s < NQ
        is_k = (s >= NQ) & (s < NQ + NKV)
        is_ik = s == NQ + NKV
        is_kq = is_k | is_ik
        col = (s <= NQ + NKV).select(
            is_ik.select(fx.Int32(NQ + 2 * NKV + NIQ), s),
            s - (NQ + NKV + 1) + (NQ + 2 * NKV),
        )
        frags = [load4(toks[t], col * D, lives[t]) for t in range_constexpr(TP)]
        first = dim0 < HALF
        in_rope = dim0 < ROT
        qvs, slots = [], []
        for t in range_constexpr(TP):
            mslot, islot, wv, cosv, sinv = pres[t][:5]
            e = sum4(frags[t])
            slots.append(is_k.select(mslot, islot))
            w = _bf16x4(wv)
            cos, sin = _bf16x4(cosv), _bf16x4(sinv)
            ss = e[0] * e[0] + e[1] * e[1]
            ss = ss + e[2] * e[2]
            ss = ss + e[3] * e[3]
            for m in (16, 8, 4, 2, 1):
                ss = _xsum(ss, m)
            r = _rsq(fx.math.fma(ss, fx.Float32(0.0078125), eps))
            nrm = [(e[i] * r) * (fx.Float32(1.0) + w[i]) for i in range_constexpr(4)]
            out = []
            for i in range_constexpr(4):
                pr = _xor_lane(_bits(nrm[i]), HALF // 4, hi16).bitcast(fx.Float32)
                ps = pr * sin[i]
                roped = fx.math.fma(nrm[i], cos[i], first.select(-ps, ps))
                out.append(in_rope.select(roped, nrm[i]))
            lo, hi = pk_bf16(out[0], out[1]), pk_bf16(out[2], out[3])
            qvs.append(Vec.from_elements([lo, hi], fx.Int32))
        if is_q:
            q_r = bo.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=fx.Int64(i32_m) * (NQ * D * 2)
            )
            for t in range_constexpr(TP):
                bo.buffer_store(
                    qvs[t],
                    q_r,
                    toks[t] * (NQ * D // 2) + s * (D // 2) + hl * 2,
                    mask=lives[t],
                )
        if s > NQ + NKV:
            iq_r = bo.create_buffer_resource_from_addr(
                arg_iq,
                num_records_bytes=fx.Int64(i32_m) * fx.Int64(i32_iq_st),
            )
            iq_col = (s - (NQ + NKV + 1)) * D
            for t in range_constexpr(TP):
                f = [
                    minnum(maxnum(x, _f32(F448N)), _f32(F448)) for x in _bf16x4(qvs[t])
                ]
                word = _pk_fp8(
                    f[2], f[3], _pk_fp8(f[0], f[1], fx.Int32(0), False), True
                )
                bo.buffer_store(
                    word,
                    iq_r,
                    toks[t] * i32_iq_st + iq_col + dim0,
                    mask=lives[t],
                    offset_is_bytes=True,
                )
        if is_kq:
            if const_expr(PRE_SCALES):
                ks = pres[0][5].bitcast(fx.Float32)
            else:
                ks = fx.Float32(_gptr(arg_ks, T.f32, 4)[0])
            gs = is_k.select(ks, fx.Float32(1.0))
            inv_gs = fx.Float32(1.0) / gs
            quants = [
                (
                    _quant4_table(_bf16x4(qvs[t]), smem.reciprocal.ptr)
                    if USE_TABLE
                    else _quant4(_bf16x4(qvs[t]), gs, inv_gs)
                )
                for t in range_constexpr(TP)
            ]
            h = s - NQ
            grp = hl // 4
            for t in range_constexpr(TP):
                slot = slots[t]
                tp_ = slot & (BLK - 1)
                page = is_k.select(
                    arg_kv + fx.Int64(slot >> 7) * i64_kv_st,
                    arg_idx + fx.Int64(slot >> 7) * i64_idx_st,
                )
                d_off = is_k.select(h * (BLK * 64), fx.Int32(0)) + tp_ * 64 + hl * 2
                s_off = is_k.select(
                    NKV * BLK * 64 + h * (BLK * 8) + tp_ * 8 + grp,
                    BLK * 64 + tp_ * 8 + grp,
                )
                min_slot = is_k.select(fx.Int32(1), fx.Int32(0))
                d_ptr = _gptr(page + fx.Int64(d_off), T.i16, 2)
                s_ptr = _gptr(page + fx.Int64(s_off), T.i8, 1)
                packed = quants[t][0].to(fx.Int16)
                sf8 = quants[t][1].to(fx.Int8)
                if lives[t] & (slot >= min_slot):
                    d_ptr[0] = packed
                    if hl % 4 == 0:
                        s_ptr[0] = sf8
    else:
        vh = 0
        vcol = (NQ + NKV + vh) * D
        if const_expr(PRE_SCALES):
            vs = pres[0][6].bitcast(fx.Float32)
        else:
            vs = fx.Float32(_gptr(arg_vs, T.f32, 4)[0])
        inv_vs = fx.Float32(1.0) / vs
        frags = [load4(toks[t], vcol, lives[t]) for t in range_constexpr(TP)]
        quants = [
            (
                _quant4_table(sum4(frags[t]), smem.reciprocal.ptr)
                if USE_TABLE
                else _quant4(sum4(frags[t]), vs, inv_vs)
            )
            for t in range_constexpr(TP)
        ]
        grp = hl // 4
        for t in range_constexpr(TP):
            slot = pres[t][0]
            tp_ = slot & (BLK - 1)
            v_side = arg_kv + fx.Int64(slot >> 7) * i64_kv_st + fx.Int64(SIDE)
            d_ptr = _gptr(v_side + fx.Int64(tp_ * 64 + hl * 2), T.i16, 2)
            s_ptr = _gptr(v_side + fx.Int64(NKV * BLK * 64 + tp_ * 8 + grp), T.i8, 1)
            if lives[t] & (slot > 0):
                d_ptr[0] = quants[t][0].to(fx.Int16)
                if hl % 4 == 0:
                    s_ptr[0] = quants[t][1].to(fx.Int8)
