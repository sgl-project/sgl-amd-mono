# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Reduce the deferred MXFP8 projection and insert NVFP4 K, V and index K.

One workgroup covers eight V rows. Separate waves handle Q, K, index Q
and index K with the same reduction and BF16 rounding as the projection.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import BFloat16, Float32, T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import buffer_ops
from ...common.device import _bits, _f32, _maxnum, _minnum, _pk_bf16
from ...common.launch import PRELOAD_HINTS
from ...common.warm_up import launcher
from .qkv_nvfp4 import (
    BLK,
    F448,
    F448N,
    D,
    _bf16x4,
    _gptr,
    _iq_fp8,
    _quant4,
    _rsq,
    _xor_lane,
    _xsum,
)

SOURCES = kernel_sources(__name__)

NW = 4  # slots (waves) per workgroup


@launcher
def compile_reduce_insert(tp: int, sk: int):
    """Each wave handles one or two token pairs across two or three splits."""
    keyed = key_tuple(locals(), SOURCES)
    nq, nkv, niq, rotary_dim = 16, 1, 1, 64
    assert tp in (1, 2) and sk in (2, 3)
    NR = nq + nkv + 1 + niq  # slots that norm + rope
    ROW = (nq + 2 * nkv + niq + 1) * D  # qkv row (elements)
    HALF = rotary_dim // 2
    SIDE = nkv * BLK * 72  # one side of a main page (bytes)
    TPW = 2 * tp  # tokens per wave
    SN = 20  # 19 normalized heads and a padding slot.
    name = f"m31_qkv_reduce_nvfp4_p{tp}_s{sk}"

    # the first loads' arguments lead: the first 56 bytes arrive preloaded in SGPRs
    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_n: fx.Int32,
        i32_cs_rows: fx.Int32,
        arg_slab: fx.Int64,  # [sk, n, ROW] fp32 partial sums of the QKV GEMM
        arg_pos: fx.Int64,  # positions [n] i64
        arg_slot: fx.Int64,  # main slots [n] i64, -1 skips
        arg_islot: fx.Int64,  # index slots [n] i64, -1 skips
        arg_cs: fx.Int64,  # cos_sin_cache [i32_cs_rows, rotary_dim] bf16
        arg_qw: fx.Int64,  # norm weights [128] bf16: q, k, index-q, index-k
        arg_kw: fx.Int64,
        arg_iqw: fx.Int64,
        arg_ikw: fx.Int64,
        arg_q: fx.Int64,  # q_out [n, nq * 128] bf16
        arg_iq: fx.Int64,  # index_q_out rows of niq * 128 e4m3, row stride i32_iq_st
        arg_kv: fx.Int64,  # main pages [blocks, 2 * nkv, 128, 72] u8, stride i64_kv_st
        arg_idx: fx.Int64,  # index pages [blocks, 128, 72] u8, stride i64_idx_st
        arg_ks: fx.Int64,  # k / v global scales, fp32 scalars
        arg_vs: fx.Int64,
        i64_kv_st: fx.Int64,  # bytes
        i64_idx_st: fx.Int64,  # bytes
        i32_iq_st: fx.Int32,  # bytes
        i32_eps: fx.Int32,  # fp32 bits
    ):
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        # V workgroups first (their run chain is the longest), the norm / RoPE workgroups after them
        n_v_wg = (i32_n + 7) // 8
        wid = (fx.Int32(bx) - n_v_wg) * NW + wave
        s = wid % SN
        hl = lane % 32
        hi16 = (hl & 16) != 0
        dim0 = hl * 4
        toks = [(wid // SN) * TPW + t * 2 + lane // 32 for t in range_constexpr(tp)]
        lives = [(tk < i32_n) & (s < NR) for tk in toks]

        slab = buffer_ops.create_buffer_resource_from_addr(
            arg_slab, num_records_bytes=fx.Int64(i32_n) * (sk * ROW * 4)
        )
        sl_r = buffer_ops.create_buffer_resource_from_addr(
            arg_slot, num_records_bytes=fx.Int64(i32_n) * 8
        )

        def load4(tok, col_elem, live):
            """This lane's 4 fp32 values of every split slab at (token, head-column
            element base)."""
            return [
                Vec(
                    buffer_ops.buffer_load(
                        slab,
                        (k * i32_n + tok) * ROW + col_elem + dim0,
                        vec_width=4,
                        dtype=Float32,
                        mask=live,
                    )
                )
                for k in range_constexpr(sk)
            ]

        def sum4(frags):
            """The split-K slabs summed in the reduce's order (0 + s0 + ... for
            sk > 1; bare for sk == 1, the no-split store), the reduce's RNE ->
            bf16 rounding, the insert's exact bf16 -> fp32 widening."""
            acc = Vec.filled(4, 0.0, Float32)
            for k in range_constexpr(sk):
                acc = frags[k] if sk == 1 else acc + frags[k]
            e = acc.to(BFloat16).to(Float32)
            return [e[i] for i in range_constexpr(4)]

        def row4(tok, col_elem, live):
            """This lane's 4 values at (token, head-column element base), fp32."""
            return sum4(load4(tok, col_elem, live))

        if fx.Int32(bx) >= n_v_wg:
            is_q = s < nq
            is_k = (s >= nq) & (s < nq + nkv)
            is_ik = s == nq + nkv
            is_kq = is_k | is_ik
            # the head's column (in heads) of the qkv row
            col = (s <= nq + nkv).select(
                is_ik.select(fx.Int32(nq + 2 * nkv + niq), s),
                s - (nq + nkv + 1) + (nq + 2 * nkv),
            )
            w_addr = is_q.select(
                arg_qw, is_k.select(arg_kw, is_ik.select(arg_ikw, arg_iqw))
            )
            wr = buffer_ops.create_buffer_resource_from_addr(
                w_addr, num_records_bytes=D * 2
            )
            pos_r = buffer_ops.create_buffer_resource_from_addr(
                arg_pos, num_records_bytes=fx.Int64(i32_n) * 8
            )
            isl_r = buffer_ops.create_buffer_resource_from_addr(
                arg_islot, num_records_bytes=fx.Int64(i32_n) * 8
            )
            cs_r = buffer_ops.create_buffer_resource_from_addr(
                arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (rotary_dim * 2)
            )
            es, poss, slots = [], [], []
            for t in range_constexpr(tp):
                if const_expr(sk == 3):
                    es.append(row4(toks[t], col * D, lives[t]))
                poss.append(
                    fx.Int32(
                        buffer_ops.buffer_load(
                            pos_r,
                            toks[t] * 2,
                            vec_width=1,
                            dtype=fx.Int32,
                            mask=lives[t],
                        )
                    )
                )
                slot_value = fx.Int32(-1)
                if const_expr(sk == 2):
                    # Most norm waves are q/index-q and need no slot loads or address arithmetic.
                    if is_kq:
                        kslot = fx.Int32(
                            buffer_ops.buffer_load(
                                sl_r,
                                toks[t] * 2,
                                vec_width=1,
                                dtype=fx.Int32,
                                mask=lives[t] & is_k,
                            )
                        )
                        islot = fx.Int32(
                            buffer_ops.buffer_load(
                                isl_r,
                                toks[t] * 2,
                                vec_width=1,
                                dtype=fx.Int32,
                                mask=lives[t] & is_ik,
                            )
                        )
                        slot_value = is_k.select(kslot, islot)
                else:
                    kslot = fx.Int32(
                        buffer_ops.buffer_load(
                            sl_r,
                            toks[t] * 2,
                            vec_width=1,
                            dtype=fx.Int32,
                            mask=lives[t] & is_k,
                        )
                    )
                    islot = fx.Int32(
                        buffer_ops.buffer_load(
                            isl_r,
                            toks[t] * 2,
                            vec_width=1,
                            dtype=fx.Int32,
                            mask=lives[t] & is_ik,
                        )
                    )
                    slot_value = is_k.select(kslot, islot)
                slots.append(slot_value)
            w = _bf16x4(
                Vec(buffer_ops.buffer_load(wr, hl * 2, vec_width=2, dtype=fx.Int32))
            )
            first = dim0 < HALF
            in_rope = dim0 < rotary_dim
            ib = first.select(dim0, dim0 - HALF)
            css = []
            for t in range_constexpr(tp):
                if const_expr(sk == 2):
                    # NeoX pairs (lanes h and h^8) share a cache row. Read cosine in one lane, sine in its
                    # partner, then exchange raw bf16 words; the arithmetic and its rounding remain unchanged.
                    raw = Vec(
                        buffer_ops.buffer_load(
                            cs_r,
                            (poss[t] * rotary_dim + dim0) // 2,
                            vec_width=2,
                            dtype=fx.Int32,
                            mask=lives[t] & in_rope,
                        )
                    )
                    other = [
                        _xor_lane(raw[i], HALF // 4, hi16) for i in range_constexpr(2)
                    ]
                    cosv = Vec.from_elements(
                        [first.select(raw[i], other[i]) for i in range_constexpr(2)],
                        fx.Int32,
                    )
                    sinv = Vec.from_elements(
                        [first.select(other[i], raw[i]) for i in range_constexpr(2)],
                        fx.Int32,
                    )
                    css.append((_bf16x4(cosv), _bf16x4(sinv)))
                else:
                    cs_off = (poss[t] * rotary_dim + ib) // 2
                    css.append(
                        (
                            _bf16x4(
                                Vec(
                                    buffer_ops.buffer_load(
                                        cs_r,
                                        cs_off,
                                        vec_width=2,
                                        dtype=fx.Int32,
                                        mask=lives[t] & in_rope,
                                    )
                                )
                            ),
                            _bf16x4(
                                Vec(
                                    buffer_ops.buffer_load(
                                        cs_r,
                                        cs_off + HALF // 2,
                                        vec_width=2,
                                        dtype=fx.Int32,
                                        mask=lives[t] & in_rope,
                                    )
                                )
                            ),
                        )
                    )
            if const_expr(sk == 2):
                # Issue position-dependent cache reads before the slab reads in this specialization.
                es = [row4(toks[t], col * D, lives[t]) for t in range_constexpr(tp)]
            eps = i32_eps.bitcast(fx.Float32)
            qvs = []  # every pair first, so the scheduler can interleave them
            for t in range_constexpr(tp):
                cos, sin = css[t]
                e = es[t]
                ss = e[0] * e[0] + e[1] * e[1]
                ss = ss + e[2] * e[2]
                ss = ss + e[3] * e[3]
                for m in (16, 8, 4, 2, 1):
                    ss = _xsum(ss, m)
                r = _rsq(fx.math.fma(ss, fx.Float32(0.0078125), eps))
                nrm = [
                    (e[i] * r) * (fx.Float32(1.0) + w[i]) for i in range_constexpr(4)
                ]
                out = []
                for i in range_constexpr(4):
                    pr = _xor_lane(_bits(nrm[i]), HALF // 4, hi16).bitcast(fx.Float32)
                    ps = pr * sin[i]
                    roped = fx.math.fma(nrm[i], cos[i], first.select(-ps, ps))
                    out.append(in_rope.select(roped, nrm[i]))
                lo, hi = _pk_bf16(out[0], out[1]), _pk_bf16(out[2], out[3])
                qvs.append(Vec.from_elements([lo, hi], fx.Int32))
            if is_q:
                q_r = buffer_ops.create_buffer_resource_from_addr(
                    arg_q, num_records_bytes=fx.Int64(i32_n) * (nq * D * 2)
                )
                for t in range_constexpr(tp):
                    buffer_ops.buffer_store(
                        qvs[t],
                        q_r,
                        toks[t] * (nq * D // 2) + s * (D // 2) + hl * 2,
                        mask=lives[t],
                    )
            if s > nq + nkv:
                iq_r = buffer_ops.create_buffer_resource_from_addr(
                    arg_iq, num_records_bytes=fx.Int64(i32_n) * fx.Int64(i32_iq_st)
                )
                iq_col = (s - (nq + nkv + 1)) * D
                for t in range_constexpr(tp):
                    f = [
                        _minnum(_maxnum(x, _f32(F448N)), _f32(F448))
                        for x in _bf16x4(qvs[t])
                    ]
                    word = _iq_fp8(
                        f[2], f[3], _iq_fp8(f[0], f[1], fx.Int32(0), False), True
                    )
                    buffer_ops.buffer_store(
                        word,
                        iq_r,
                        toks[t] * i32_iq_st + iq_col + dim0,
                        mask=lives[t],
                        offset_is_bytes=True,
                    )
            if is_kq:
                gs = is_k.select(
                    fx.Float32(_gptr(arg_ks, T.f32, 4)[0]), fx.Float32(1.0)
                )
                inv_gs = fx.Float32(1.0) / gs
                quants = [
                    _quant4(_bf16x4(qvs[t]), gs, inv_gs) for t in range_constexpr(tp)
                ]
                h = s - nq
                grp = hl // 4
                for t in range_constexpr(tp):
                    slot = slots[t]
                    tp_ = slot & (BLK - 1)
                    page = is_k.select(
                        arg_kv + fx.Int64(slot >> 7) * i64_kv_st,
                        arg_idx + fx.Int64(slot >> 7) * i64_idx_st,
                    )
                    d_off = is_k.select(h * (BLK * 64), fx.Int32(0)) + tp_ * 64 + hl * 2
                    s_off = is_k.select(
                        nkv * BLK * 64 + h * (BLK * 8) + tp_ * 8 + grp,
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
            vbase = fx.Int32(bx) * 8
            tok = vbase + wave * 2 + lane // 32
            live = tok < i32_n
            vcol = (nq + nkv) * D
            vs = fx.Float32(_gptr(arg_vs, T.f32, 4)[0])
            inv_vs = fx.Float32(1.0) / vs
            fr_own = load4(tok, vcol, live)
            slot = fx.Int32(
                buffer_ops.buffer_load(
                    sl_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live
                )
            )
            nib_o, sf_o = _quant4(sum4(fr_own), vs, inv_vs)
            tp_ = slot & (BLK - 1)
            grp = hl // 4
            v_side = arg_kv + fx.Int64(slot >> 7) * i64_kv_st + fx.Int64(SIDE)
            d_ptr = _gptr(v_side + fx.Int64(tp_ * 64 + hl * 2), T.i16, 2)
            s_ptr = _gptr(v_side + fx.Int64(nkv * BLK * 64 + tp_ * 8 + grp), T.i8, 1)
            if live & (slot > 0):
                d_ptr[0] = nib_o.to(fx.Int16)
                if hl % 4 == 0:
                    s_ptr[0] = sf_o.to(fx.Int8)

    @flyc.jit
    def launch_qkv_reduce_insert(
        arg_slab: fx.Int64,
        arg_q: fx.Int64,
        arg_iq: fx.Int64,
        arg_qw: fx.Int64,
        arg_kw: fx.Int64,
        arg_iqw: fx.Int64,
        arg_ikw: fx.Int64,
        arg_cs: fx.Int64,
        arg_pos: fx.Int64,
        arg_slot: fx.Int64,
        arg_islot: fx.Int64,
        arg_kv: fx.Int64,
        arg_idx: fx.Int64,
        arg_ks: fx.Int64,
        arg_vs: fx.Int64,
        i32_n: fx.Int32,
        i32_iq_st: fx.Int32,
        i64_kv_st: fx.Int64,
        i64_idx_st: fx.Int64,
        i32_cs_rows: fx.Int32,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        waves = (i32_n + (TPW - 1)) // TPW * SN
        kernel(
            i32_n,
            i32_cs_rows,
            arg_slab,
            arg_pos,
            arg_slot,
            arg_islot,
            arg_cs,
            arg_qw,
            arg_kw,
            arg_iqw,
            arg_ikw,
            arg_q,
            arg_iq,
            arg_kv,
            arg_idx,
            arg_ks,
            arg_vs,
            i64_kv_st,
            i64_idx_st,
            i32_iq_st,
            i32_eps,
        ).launch(
            grid=(fx.Int64((waves + (NW - 1)) // NW + (i32_n + 7) // 8), 1, 1),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    launch_qkv_reduce_insert.kernel_name = name
    launch_qkv_reduce_insert.compile_hints = PRELOAD_HINTS
    return launch_qkv_reduce_insert
