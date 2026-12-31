# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/attention/norm_rope_nvfp4_insert_d128_rot64_p128/kernel.py
#   amd_kernels/attention/mxfp8_qkv_norm_rope_nvfp4_insert_n2560_k6144_rot64_p128/quant.py
#   amd_kernels/attention/mxfp8_qkv_norm_rope_nvfp4_insert_n2560_k6144_rot64_p128/kernel.py
#   amd_kernels/attention/mxfp8_qkv_norm_rope_nvfp4_insert_n2560_k6144_rot64_p128/kernel_k_waves.py
#   amd_kernels/attention/mxfp8_qkv_norm_rope_nvfp4_insert_n2560_k6144_rot64_p128/reduce_insert.py
"""QKV projection, norm, rotation and the NVFP4 page writers."""

import functools
import struct
from contextlib import nullcontext

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import BFloat16, Float32, T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple
from sgl_amd_mono.common.precompile import run_compiled

from .attention_common import _atomic_add, _lds_ptr, _pk_fp8
from .compiled import PRELOAD_HINTS
from .device import _bits, _f32, _pack8, _raw, maxnum, minnum, pk_bf16, wait_local
from .mxfp8_gemm_kernel import W_CACHE_MOD, _mfma, _pin_accumulators, _swap16, _swap32
from .warm_up import launcher

SOURCES = kernel_sources(__name__)


# Shared BF16 normalization, FP8 index and NVFP4 page packing primitives.

D = 128
BLK = 128  # tokens per NVFP4 page
RCP6 = 0x3E2AAAAB  # RN(1 / 6), the Triton insert's constant
F448 = 0x43E00000  # 448.0
F448N = 0xC3E00000 - (1 << 32)  # -448.0


def _bf16x4(v):
    """4 fp32 of a dword pair of bf16 (low half first)."""
    w0, w1 = fx.Int32(v[0]), fx.Int32(v[1])
    return [
        (w0 << 16).bitcast(fx.Float32),
        (w0 & -65536).bitcast(fx.Float32),
        (w1 << 16).bitcast(fx.Float32),
        (w1 & -65536).bitcast(fx.Float32),
    ]


def _dpp(src, ctrl, old=None, bank_mask=0xF):
    """v_mov_b32_dpp of an i32 (lanes a bank mask leaves out keep ``old``; an undef
    ``old`` lets the move fold into its consumer)."""
    o = _llvm.mlir_undef(T.i32) if old is None else fx.as_ir_value(old)
    full = old is None and bank_mask == 0xF
    return fx.Int32(
        _rocdl_ops.update_dpp(T.i32, o, fx.as_ir_value(src), ctrl, 0xF, bank_mask, full)
    )


def _swap16_rows(v):
    """v_permlane16_swap of ``v`` with itself: (row 0 / 2 value, row 1 / 3 value)
    of each 32-lane half, i.e. (own, lane ^ 16) in rows 0 / 2 and swapped in 1 / 3."""
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = _rocdl_ops.permlane16_swap(
        pair_ty, fx.as_ir_value(v), fx.as_ir_value(v), False, False
    )
    return fx.Int32(_llvm.extractvalue(T.i32, res, [0])), fx.Int32(
        _llvm.extractvalue(T.i32, res, [1])
    )


def _xor_lane(v, m, hi16):
    """Lane ``l ^ m`` (m = 1, 2, 4, 8, 16) of the 32-lane half, as an i32. ``hi16``:
    this lane's bit 4."""
    if m == 1:
        return _dpp(v, 0xB1)  # quad_perm [1, 0, 3, 2]
    if m == 2:
        return _dpp(v, 0x4E)  # quad_perm [2, 3, 0, 1]
    if m == 4:  # row_shr:4 into banks 1, 3, then row_shl:4 into banks 0, 2
        return _dpp(v, 0x104, old=_dpp(v, 0x114, bank_mask=0xA), bank_mask=0x5)
    if m == 8:
        return _dpp(v, 0x128)  # row_ror:8
    assert m == 16
    a, b = _swap16_rows(v)
    return hi16.select(a, b)


def _xsum(x, m):
    """Adds lane l ^ m to ``x`` (a commutative fold: the xor-16 pair is unordered)."""
    if m == 16:
        a, b = _swap16_rows(_bits(x))
        return a.bitcast(fx.Float32) + b.bitcast(fx.Float32)
    return x + _xor_lane(_bits(x), m, None).bitcast(fx.Float32)


def _xmax(x, m):
    return maxnum(x, _xor_lane(_bits(x), m, None).bitcast(fx.Float32))


def _rsq(x):
    """The rsqrt of ocml (v_rsq_f32): its input scaling below 2^-126 never applies,
    as x = fma(sum of squares, 1/128, eps) >= eps >= 2^-126 (the host checks eps)."""
    return fx.Float32(_rocdl_ops.rsq(T.f32, fx.as_ir_value(x)))


def _e4m3_byte(x):
    """RNE e4m3 of ``x`` (v_cvt_scalef32_pk_fp8_f32, scale 1), as an i32 byte."""
    pk = _rocdl_ops.cvt_scalef32_pk_fp8_f32(
        T.vec(2, T.i16),
        fx.as_ir_value(Vec.filled(2, 0, fx.Int16)),
        fx.as_ir_value(x),
        fx.as_ir_value(x),
        fx.as_ir_value(fx.Float32(1.0)),
        False,
    )
    return Vec(pk).bitcast(fx.Int32)[0] & 0xFF


def _e4m3_value(byte):
    pk = _rocdl_ops.cvt_scalef32_pk_f32_fp8(
        T.vec(2, T.f32),
        fx.as_ir_value(fx.Int32(byte)),
        fx.as_ir_value(fx.Float32(1.0)),
        False,
    )
    return fx.Float32(Vec(pk)[0])


def _e2m1x2(a, b, old, sel):
    """E2M1 codes of ``a``, ``b`` (v_cvt_scalef32_pk_fp4_f32, scale 1) into byte ``sel``
    of ``old``, ``a`` the low nibble: bit for bit nvfp4_kv._f32_to_e2m1 on every fp32
    bit pattern."""
    return fx.Int32(
        _rocdl_ops.cvt_scalef32_pk_fp4_f32(
            T.i32,
            fx.as_ir_value(fx.Int32(old)),
            fx.as_ir_value(a),
            fx.as_ir_value(b),
            fx.as_ir_value(fx.Float32(1.0)),
            sel,
        )
    )


def _quant4(xs, gs, inv_gs):
    """E2M1 codes of this lane's 4 values (16 bits, xs[0] lowest) and the e4m3 byte
    of their 16-value group (lanes l ^ 0..3): nvfp4_kv._quantize_nvfp4."""
    a = [fx.math.absf(x) for x in xs]
    m = maxnum(maxnum(a[0], a[1]), maxnum(a[2], a[3]))
    m = _xmax(_xmax(m, 1), 2)
    sf = minnum((m * _f32(RCP6)) * inv_gs, _f32(F448))
    byte = _e4m3_byte(sf)
    sv = _e4m3_value(byte)
    quant = (sv != 0.0).select(fx.Float32(1.0) / (gs * sv), fx.Float32(0.0))
    # The paged NVFP4 encoding tests x < 0. Canonicalize exact negative
    # zero before the hardware pack, preserving negative nonzero inputs.
    y = [fx.math.fma(x, quant, fx.Float32(0.0)) for x in xs]
    return _e2m1x2(y[2], y[3], _e2m1x2(y[0], y[1], fx.Int32(0), 0), 1), byte


def _gptr(addr, ty, align):
    return fx.inttoptr(
        fx.PointerType.get(ty, address_space=fx.AddressSpace.Global, alignment=align),
        fx.Int64(addr),
    )


# Exact NVFP4 quantization with scale reciprocals staged in LDS during the GEMM.
#
# Entries 0-255 contain the same correctly rounded 1/(gs * decode_e4m3(byte)) as the standalone insert's quantizer
# (``_quant4``);
# zero scale encodings contain zero. Entry 256 contains the same correctly rounded 1/gs.
# No arithmetic, rounding or quantization threshold changes: only its scheduling and storage change.


def _quant4_table(xs, table):
    """``_quant4``'s four codes and group scale, using the current call's exact reciprocal table."""
    a = [fx.math.absf(x) for x in xs]
    m = maxnum(maxnum(a[0], a[1]), maxnum(a[2], a[3]))
    m = _xmax(_xmax(m, 1), 2)
    inv_gs = fx.Int32(table[256]).bitcast(fx.Float32)
    sf = minnum((m * _f32(RCP6)) * inv_gs, _f32(F448))
    byte = _e4m3_byte(sf)
    quant = fx.Int32(table[byte]).bitcast(fx.Float32)
    y = [x * quant for x in xs]
    return _e2m1x2(y[2], y[3], _e2m1x2(y[0], y[1], fx.Int32(0), 0), 1), byte


# Epilogue shared by the three small-batch QKV launch schedules.
#
# Each wave preloads the metadata for one or two pairs while the matrix
# waves run. Once their split-K slabs are visible, apply normalization and
# RoPE, then write the queries and row-major NVFP4 cache directly.

NQ, NKV, NIQ, ROT = 16, 1, 1, 64
HALF = ROT // 2
SIDE = NKV * BLK * 72  # 9216 bytes
NR = NQ + NKV + 1 + NIQ  # norm / RoPE slots: 19
ROW = (NR + NKV) * D
SC1 = 0x10  # agent-scope (cross-XCD) stores / loads of the slabs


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


# MXFP8 QKV projection with fused normalization, RoPE and NVFP4 insertion.
#
# The shortest tiles elect the last producer per head. Cooperative tiles
# divide the epilogue into row ranges. Only tiles above 128 rows need
# an LDS reduction across three K waves. All use the same FP32 split order.

N, K = 2560, 6144
HEADS = N // D  # 20
CNT_STRIDE = 32  # one counter per head, each on its own 128-byte line
EPOCH = 16  # what one call adds to each counter it uses (a power of 2 >= its producer count)


# Distribute adjacent pairs across different SIMDs.
WAVE_PAIR_8 = (5, 0, 4, 1, 6, 3, 7, 2)


@launcher
def compile_qkv_insert(n_tokens: int):
    """Specialize the wave assignment and prefetch distance for one tile."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    from sgl_amd_mono.common.ops import written_order

    small = n_tokens <= 16
    if small:
        assert n_tokens in (8, 16)
        RT, NI, KW, KS = 1, 2, 1, 3
        OWNERS, ROWS_PER_OWNER = 1, n_tokens
        # Keep the short tile below the register spill threshold.
        LA_W, LA_A, wcm = 5, 4, W_CACHE_MOD
    elif n_tokens in (32, 48, 64):
        RT = n_tokens // 16
        NI, KW, KS = 2, 1, 3
        OWNERS, ROWS_PER_OWNER = 2 * RT, 8
        LA_W, LA_A = {2: (4, 6), 3: (3, 6), 4: (2, 8)}[RT]
        wcm = W_CACHE_MOD
    else:
        assert n_tokens in (144, 192)
        RT = n_tokens // 48
        NI, KW, KS = 4, 3, 2
        OWNERS, ROWS_PER_OWNER = 4, RT * 4
        LA_W, LA_A, wcm = (1, 4, 0) if RT == 3 else (1, 2, W_CACHE_MOD)

    NB = N // (16 * NI)
    TILES_PER_HEAD = D // (16 * NI)
    WG_PER_HEAD = TILES_PER_HEAD * KS
    NWG = 8 if n_tokens == 16 else KW + 4
    PW = 1 if small else (ROWS_PER_OWNER + 7) // 8
    tail_pairs = 8 if n_tokens == 16 else 4 * PW
    PRE_SCALES = KW == 1 and n_tokens != 16
    USE_TABLE = KW == 1 and n_tokens != 8
    PRE_WORDS = 10 if PRE_SCALES else 8
    SW = K // (128 * KS * KW)
    SCB = K // 256
    NA = SW * RT
    name = f"m31_qkv_insert_{n_tokens}"
    schedule = written_order if KW == 1 and not small else nullcontext

    # The single-wave tile reuses the first LDS word for the arrival ticket.
    @fx.struct
    class Shared:
        gacc: fx.Array[fx.Int32, KW * RT * NI * 64 * 4 if KW > 1 else 4, 16]
        pre: fx.Array[fx.Int32, tail_pairs * PRE_WORDS * 64]
        reciprocal: fx.Array[fx.Int32, 260 if USE_TABLE else 4, 16]

    @flyc.kernel(name=name, known_block_size=[64 * NWG, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        a_scale_bytes: fx.Int32,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_as: fx.Int64,
        arg_a: fx.Int64,
        arg_slab: fx.Int64,  # [3, m, 2560] fp32 partials (workspace)
        arg_cnt: fx.Int64,  # [20 * CNT_STRIDE] i32 head counters, a multiple of EPOCH between calls
        i32_cs_rows: fx.Int32,
        arg_pos: fx.Int64,
        arg_slot: fx.Int64,
        arg_islot: fx.Int64,
        arg_cs: fx.Int64,
        arg_qw: fx.Int64,
        arg_kw: fx.Int64,
        arg_iqw: fx.Int64,
        arg_ikw: fx.Int64,
        arg_q: fx.Int64,
        arg_iq: fx.Int64,
        arg_kv: fx.Int64,
        arg_idx: fx.Int64,
        arg_ks: fx.Int64,
        arg_vs: fx.Int64,
        i64_kv_st: fx.Int64,
        i64_idx_st: fx.Int64,
        i32_iq_st: fx.Int32,
        i32_eps: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        l16, q16 = lane % 16, lane // 16
        if const_expr(KW == 1):
            mb, tile_row = fx.Int32(0), fx.Int32(0)
            kz = bx // NB
            k_group = kz
            rows_padded = RT * 16
        else:
            mb = bx // (KS * NB)
            tile_row = mb * (RT * 16)
            kz = bx // NB % KS
            k_group = kz * KW + wave
            rows_padded = (i32_m + RT * 16 - 1) // (RT * 16) * (RT * 16)
        k_base = k_group * (SW * 2048)
        nb = bx % NB
        head = nb // TILES_PER_HEAD
        if const_expr(small):
            row_base = fx.Int32(0)
        else:
            role = kz * TILES_PER_HEAD + nb % TILES_PER_HEAD
            owner = role >= WG_PER_HEAD - OWNERS
            row_base = tile_row + (role - (WG_PER_HEAD - OWNERS)) * ROWS_PER_OWNER
        lane_off = q16 * 256 + l16 * 16
        slab = bo.create_buffer_resource_from_addr(
            arg_slab, num_records_bytes=i32_m * (N * 4 * KS)
        )

        def gemm():
            a_rsrc = bo.create_buffer_resource_from_addr(
                arg_a,
                num_records_bytes=rows_padded * K,
            )
            w_rsrc = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=N * K)
            as_rsrc = bo.create_buffer_resource_from_addr(
                arg_as, num_records_bytes=a_scale_bytes
            )
            ws_rsrc = bo.create_buffer_resource_from_addr(
                arg_ws, num_records_bytes=(N // 32) * SCB * 256
            )
            n16 = [nb * NI + ni for ni in range_constexpr(NI)]
            w_dw = [
                (n16[ni] * (16 * K) + k_base + lane_off) // 4
                for ni in range_constexpr(NI)
            ]
            a_dw = [
                ((tile_row + mi * 16) * K + k_base + lane_off) // 4
                for mi in range_constexpr(RT)
            ]
            sc_lane = q16 * 16 + l16
            sc_k = k_group * (SW // 2 * 64)
            ws_dw = ((n16[0] // 2) * SCB) * 64 + sc_k + sc_lane
            as_dw = (mb * RT // 2 * SCB * 64) + sc_k + sc_lane

            # A rows past m are the producer's padding: an output row reads only its own A row and rows past m are
            # never stored, so their loads are masked off (half of A's bytes at 8 rows)

            def load_pair(rsrc, dw, s, nt, mi=0):
                kw = dict(vec_width=4, dtype=fx.Int32)
                if const_expr(nt):
                    kw["cache_modifier"] = wcm
                else:
                    kw["mask"] = tile_row + l16 + mi * 16 < i32_m
                return _pack8(
                    bo.buffer_load(rsrc, dw, soffset_bytes=s * 2048, **kw),
                    bo.buffer_load(rsrc, dw, soffset_bytes=s * 2048 + 1024, **kw),
                )

            def load_scale(rsrc, dw, s):
                return fx.Int32(
                    bo.buffer_load(
                        rsrc,
                        dw,
                        vec_width=1,
                        dtype=fx.Int32,
                        soffset_bytes=(s // 2) * 256,
                    )
                )

            def load_w_step(s):
                bb = [
                    load_pair(w_rsrc, w_dw[ni], s, True) for ni in range_constexpr(NI)
                ]
                if const_expr(s % 2 == 0):
                    sw = [
                        load_scale(ws_rsrc, ws_dw + cp * SCB * 64, s)
                        for cp in range_constexpr(NI // 2)
                    ]
                    raw = [
                        load_scale(as_rsrc, as_dw + rp * SCB * 64, s)
                        for rp in range_constexpr((RT + 1) // 2)
                    ]
                    if const_expr(KW > 1 and RT % 2):
                        odd = mb % 2 != 0
                        sa = []
                        for rp in range_constexpr((RT + 1) // 2):
                            nxt = raw[min(rp + 1, (RT + 1) // 2 - 1)]
                            fixed = ((raw[rp] >> 8) & 0x00FF00FF) | (
                                (nxt & 0x00FF00FF) << 8
                            )
                            sa.append(odd.select(fixed, raw[rp]))
                    else:
                        sa = raw
                    return bb, (sw, sa)
                return bb, None

            acc = [None] * (NI * RT)
            w_q = [None] * SW
            a_q = [None] * NA
            with schedule():
                for s in range_constexpr(LA_W):
                    w_q[s] = load_w_step(s)
                for t in range_constexpr(LA_A):
                    a_q[t] = load_pair(a_rsrc, a_dw[t % RT], t // RT, False, t % RT)
                if const_expr(small):
                    fx.rocdl.sched_barrier(8)
                if const_expr(KW > 1):
                    fx.rocdl.sched_barrier(0)
                sw = sa = None
                for s in range_constexpr(SW):
                    if const_expr(s + LA_W < SW):
                        w_q[s + LA_W] = load_w_step(s + LA_W)
                    bb, sc = w_q[s]
                    if const_expr(s % 2 == 0):
                        sw, sa = sc
                    for mi in range_constexpr(RT):
                        t = s * RT + mi
                        if const_expr(t + LA_A < NA):
                            p = t + LA_A
                            a_q[p] = load_pair(
                                a_rsrc, a_dw[p % RT], p // RT, False, p % RT
                            )
                        a_op = a_q[t]
                        a_q[t] = None
                        for ni in range_constexpr(NI):
                            ai = mi * NI + ni
                            acc[ai] = _mfma(
                                bb[ni],
                                a_op,
                                acc[ai],
                                sw[ni // 2],
                                sa[mi // 2],
                                ni % 2,
                                mi % 2,
                                s % 2,
                            )
                        if const_expr(small):
                            fx.rocdl.sched_barrier(8)
                        if const_expr(KW > 1):
                            fx.rocdl.sched_barrier(0)
                    w_q[s] = None
            flat = _pin_accumulators(acc)
            if const_expr(KW == 1):
                for mi in range_constexpr(RT):
                    row = l16 + mi * 16
                    for ni in range_constexpr(NI):
                        col = (nb * NI + ni) * 16 + q16 * 4
                        bo.buffer_store(
                            Vec(flat[mi * NI + ni]).bitcast(fx.Int32),
                            slab,
                            ((kz * i32_m + row) * N + col) * 4,
                            offset_is_bytes=True,
                            mask=row < i32_m,
                            cache_modifier=SC1,
                        )
            else:
                for i in range_constexpr(RT * NI):
                    _llvm.StoreOp(
                        fx.as_ir_value(Vec(flat[i]).bitcast(fx.Int32)),
                        _lds_ptr(
                            fx.Int32(fx.ptrtoint(smem.gacc.ptr))
                            + ((wave * RT * NI + i) * 64 + lane) * 16
                        ),
                        alignment=16,
                    )

        # head -> the reduce-insert's slot: q h, k 16, v 19, index-q 18, index-k 17
        slot_s = (head <= NQ).select(
            head,
            (head == NQ + 1).select(
                fx.Int32(NR),
                (head == NQ + 2).select(fx.Int32(NQ + NKV + 1), fx.Int32(NQ + NKV)),
            ),
        )
        cnt_addr = arg_cnt + fx.Int64(fx.Int32(mb) * HEADS + head) * (CNT_STRIDE * 4)
        if wave < KW:
            gemm()
            if const_expr(KW == 1):
                fx.rocdl.s_waitcnt(vmcnt=0)
        else:
            # Park the tail inputs in LDS while the matrix waves run.
            def preload(slot):
                pre0 = tail_pre(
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
                    slot_s,
                    row_base // 2 + slot,
                )
                words0 = [
                    pre0[0],
                    pre0[1],
                    *[Vec(pre0[k])[i] for k in (2, 3, 4) for i in range(2)],
                    *pre0[5:],
                ]
                for k in range_constexpr(PRE_WORDS):
                    smem.pre.ptr[(slot * PRE_WORDS + k) * 64 + lane] = fx.Int32(
                        words0[k]
                    )
                return pre0

            for p in range_constexpr(PW):
                pre0 = preload(PW * (wave - KW) + p)
            if const_expr(n_tokens == 16):
                # Seven preloading waves supply eight token pairs.
                if wave == NWG - 1:
                    preload(NWG - 1)
            if const_expr(USE_TABLE):
                # The first epilogue wave publishes reciprocals before the block barrier.
                if (wave == 1) & ((head == NQ) | (head == NQ + 1) | (head == NQ + 3)):
                    if const_expr(PRE_SCALES):
                        gs = (head == NQ).select(
                            fx.Int32(pre0[5]).bitcast(fx.Float32),
                            (head == NQ + 1).select(
                                fx.Int32(pre0[6]).bitcast(fx.Float32), fx.Float32(1.0)
                            ),
                        )
                    else:
                        gs = (head == NQ).select(
                            fx.Float32(_gptr(arg_ks, T.f32, 4)[0]),
                            (head == NQ + 1).select(
                                fx.Float32(_gptr(arg_vs, T.f32, 4)[0]), fx.Float32(1.0)
                            ),
                        )
                    for i in range_constexpr(4):
                        byte = lane + i * 64
                        sv = _e4m3_value(byte)
                        quant = (sv != 0.0).select(
                            fx.Float32(1.0) / (gs * sv), fx.Float32(0.0)
                        )
                        smem.reciprocal.ptr[byte] = quant.bitcast(fx.Int32)
                    if lane == 0:
                        smem.reciprocal.ptr[256] = (fx.Float32(1.0) / gs).bitcast(
                            fx.Int32
                        )
        if const_expr(KW > 1):
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            if wave < KW:
                for i in range_constexpr(RT * NI):
                    if wave == i % KW:
                        ps = [
                            Vec(
                                _llvm.load(
                                    T.vec(4, T.i32),
                                    _lds_ptr(
                                        fx.Int32(fx.ptrtoint(smem.gacc.ptr))
                                        + ((w * RT * NI + i) * 64 + lane) * 16
                                    ),
                                    alignment=16,
                                )
                            ).bitcast(fx.Float32)
                            for w in range_constexpr(KW)
                        ]
                        v = ps[0]
                        for w in range_constexpr(1, KW):
                            v = v + ps[w]
                        row = tile_row + l16 + (i // NI) * 16
                        col = (nb * NI + i % NI) * 16 + q16 * 4
                        bo.buffer_store(
                            v.bitcast(fx.Int32),
                            slab,
                            ((kz * i32_m + row) * N + col) * 4,
                            offset_is_bytes=True,
                            mask=row < i32_m,
                            cache_modifier=SC1,
                        )
                fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        # Each head advances one 16-ticket epoch. For 12 producers the four
        # from the first split contribute twice. For four each contributes four.
        if tx == 0:
            if const_expr(KW == 1):
                inc = (kz == 0).select(fx.Int32(2), fx.Int32(1))
            else:
                inc = fx.Int32(4)
            old0 = _atomic_add(cnt_addr, inc)
            if const_expr(small):
                smem.gacc.ptr[0] = (old0 & (EPOCH - 1)) + inc
            else:
                ebase = old0 - (old0 & (EPOCH - 1))
                if owner:
                    arrived = old0 + inc - ebase

                    def load():
                        return _atomic_add(cnt_addr, 0) - ebase

                    def pending(value):
                        return value < EPOCH

                    wait_local(load, pending, arrived)
        fx.gpu.barrier()
        pair = PW * (wave - KW)
        if const_expr(small):
            last = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(smem.gacc.ptr[0])))
            if const_expr(n_tokens == 16):
                pair = fx.Int32(WAVE_PAIR_8[0])
                for w in range_constexpr(1, NWG):
                    pair = (wave == w).select(fx.Int32(WAVE_PAIR_8[w]), pair)
            active = (last == EPOCH) & (wave >= NWG - tail_pairs)
        else:
            active = owner & (wave >= KW)
        if active:
            row_limit = i32_m
            if const_expr(KW > 1):
                row_limit = row_base + ROWS_PER_OWNER
            pres1 = []
            for p in range_constexpr(PW):
                got = [
                    fx.Int32(smem.pre.ptr[((pair + p) * PRE_WORDS + k) * 64 + lane])
                    for k in range_constexpr(PRE_WORDS)
                ]
                pres1.append(
                    [
                        got[0],
                        got[1],
                        Vec.from_elements(got[2:4], fx.Int32),
                        Vec.from_elements(got[4:6], fx.Int32),
                        Vec.from_elements(got[6:8], fx.Int32),
                        *got[8:],
                    ]
                )
            tail_post(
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
                row_limit,
                slot_s,
                [row_base // 2 + pair + p for p in range(PW)],
                pres1,
            )

    @flyc.jit
    def launch_qkv_insert(
        arg_a: fx.Int64,
        arg_w: fx.Int64,
        arg_as: fx.Int64,
        arg_ws: fx.Int64,
        arg_slab: fx.Int64,
        arg_cnt: fx.Int64,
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
        i32_m: fx.Int32,
        a_scale_bytes: fx.Int32,
        i32_iq_st: fx.Int32,
        i64_kv_st: fx.Int64,
        i64_idx_st: fx.Int64,
        i32_cs_rows: fx.Int32,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        blocks = KS * NB
        if const_expr(KW > 1):
            blocks = fx.Int64((i32_m + RT * 16 - 1) // (RT * 16) * KS * NB)
        kernel(
            i32_m,
            a_scale_bytes,
            arg_w,
            arg_ws,
            arg_as,
            arg_a,
            arg_slab,
            arg_cnt,
            i32_cs_rows,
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
            grid=(blocks, 1, 1),
            block=(64 * NWG, 1, 1),
            stream=stream,
        )

    launch_qkv_insert.kernel_name = name
    launch_qkv_insert.compile_hints = PRELOAD_HINTS
    return launch_qkv_insert


# Normalize and rotate BF16 QKV output into row-major NVFP4 pages.
#
# - Main KV: `[num_pages, 18432]` uint8 (`K pay 0..8192`, `K sc 8192..9216`, `V pay 9216..17408`, `V sc 17408..18432`)
# - Index K: `[num_pages, 9216]` uint8 (`IK pay 0..8192`, `IK sc 8192..9216`)
# - Unified backing buffer `[m * 2432]` bf16 -> `(q[m,2048], k[m,128], v[m,128], ik[m,128])` + `iq[m,128]` BF16 or E4M3
# - BF16 `cos_sin_cache`, `ordered` FP32 pre-RoPE FMA math, `[-448, 448]` FP8 clamp for heavy tails.

ROTARY_DIM = 64


def _exact_sglang_sum_sq(e, hl, hi16):
    """Match the pairwise reduction order used by the unfused BF16 write."""
    lower = (hl & 2) == 0
    ss_parts = []
    for i in range_constexpr(4):
        peer = _xor_lane(_bits(e[i]), 2, hi16).bitcast(fx.Float32)
        lo_val = lower.select(e[i], peer)
        hi_val = lower.select(peer, e[i])
        folded = fx.math.fma(hi_val, hi_val, lo_val * lo_val)
        ss_parts.append(_xsum(folded, 1))
    ss = (ss_parts[0] + ss_parts[2]) + (ss_parts[1] + ss_parts[3])
    for m in (4, 8, 16):
        ss = _xsum(ss, m)
    return ss


@functools.cache
@launcher
def compile_writer(fp8_index: bool):
    """One wave per workgroup. A query wave shares RoPE across four heads."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    q_hpw, nw = 4, 1
    q_waves_per_pair = NQ // q_hpw
    name = "m31_qkv_write_pages" if fp8_index else "m31_qkv_write_pages_bf16"

    @flyc.kernel(name=name, known_block_size=[64 * nw, 1, 1])
    def kernel(
        i32_n: fx.Int32,
        i32_cs_rows: fx.Int32,
        arg_slab: fx.Int64,
        arg_pos: fx.Int64,
        arg_slot: fx.Int64,
        arg_islot: fx.Int64,
        arg_cs: fx.Int64,
        arg_qw: fx.Int64,
        arg_kw: fx.Int64,
        arg_iqw: fx.Int64,
        arg_ikw: fx.Int64,
        arg_q: fx.Int64,
        arg_iq: fx.Int64,
        arg_kv: fx.Int64,
        arg_idx: fx.Int64,
        arg_ks: fx.Int64,
        arg_vs: fx.Int64,
        i64_kv_st: fx.Int64,
        i64_idx_st: fx.Int64,
        i32_iq_st: fx.Int32,
        i32_eps: fx.Int32,
    ):
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        hl = lane % 32
        hi16 = (hl & 16) != 0
        dim0 = hl * 4
        first = dim0 < HALF
        in_rope = dim0 < ROTARY_DIM
        eps = i32_eps.bitcast(fx.Float32)

        n_pairs = (i32_n + 1) // 2
        n_nonq_wgs = (n_pairs * 4 + (nw - 1)) // nw

        slab = bo.create_buffer_resource_from_addr(
            arg_slab, num_records_bytes=fx.Int64(i32_n) * (ROW * 2)
        )
        pos_r = bo.create_buffer_resource_from_addr(
            arg_pos, num_records_bytes=fx.Int64(i32_n) * 8
        )
        cs_r = bo.create_buffer_resource_from_addr(
            arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (ROTARY_DIM * 2)
        )

        def load_bf16x4(tok, col_elem, live):
            raw = Vec(
                bo.buffer_load(
                    slab,
                    (tok * ROW + col_elem + dim0) // 2,
                    vec_width=2,
                    dtype=fx.Int32,
                    mask=live,
                )
            )
            return _bf16x4(raw)

        def load_paired_cs(pos32, live):
            raw = Vec(
                bo.buffer_load(
                    cs_r,
                    (pos32 * ROTARY_DIM + dim0) // 2,
                    vec_width=2,
                    dtype=fx.Int32,
                    mask=live & in_rope,
                )
            )
            other = [_xor_lane(raw[i], HALF // 4, hi16) for i in range_constexpr(2)]
            cosv = Vec.from_elements(
                [first.select(raw[i], other[i]) for i in range_constexpr(2)], fx.Int32
            )
            sinv = Vec.from_elements(
                [first.select(other[i], raw[i]) for i in range_constexpr(2)], fx.Int32
            )
            return _bf16x4(cosv), _bf16x4(sinv)

        def norm_rope_bf16(e, w, cos, sin):
            ss = _exact_sglang_sum_sq(e, hl, hi16)
            r = _rsq(fx.math.fma(ss, fx.Float32(0.0078125), eps))
            nrm = [(e[i] * r) * (fx.Float32(1.0) + w[i]) for i in range_constexpr(4)]
            out = []
            for i in range_constexpr(4):
                pr = _xor_lane(_bits(nrm[i]), HALF // 4, hi16).bitcast(fx.Float32)
                ps = pr * sin[i]
                roped = fx.math.fma(nrm[i], cos[i], first.select(-ps, ps))
                out.append(in_rope.select(roped, nrm[i]))
            return Vec.from_elements(
                [pk_bf16(out[0], out[1]), pk_bf16(out[2], out[3])], fx.Int32
            )

        def store_nvfp4_page(page_base, tp_, codes_u32, sf8_u32, do_store):
            # Coalesce 4 lanes -> 8-byte i64 payload store (8 stores/row instead of 32 i16 stores)
            p_hi = _xor_lane(codes_u32, 1, hi16)
            dw = (codes_u32 & 0xFFFF) | ((p_hi & 0xFFFF) << 16)
            dw_hi = _xor_lane(dw, 2, hi16)
            qw_pay = (
                dw.to(fx.Uint32).to(fx.Uint64)
                | (dw_hi.to(fx.Uint32).to(fx.Uint64) << 32)
            ).bitcast(fx.Int64)
            # Coalesce all 8 scale bytes -> one 8-byte i64 scale store per token
            s0 = sf8_u32 & 0xFF
            s1 = _xor_lane(s0, 4, hi16) & 0xFF
            pair16 = s0 | (s1 << 8)
            p2 = _xor_lane(pair16, 8, hi16) & 0xFFFF
            sdw = pair16 | (p2 << 16)
            sdw_hi = _xor_lane(sdw, 16, hi16)
            qw_sc = (
                sdw.to(fx.Uint32).to(fx.Uint64)
                | (sdw_hi.to(fx.Uint32).to(fx.Uint64) << 32)
            ).bitcast(fx.Int64)
            if do_store:
                if (hl & 3) == 0:
                    dp = _gptr(page_base + fx.Int64(tp_ * 64 + (hl >> 2) * 8), T.i64, 8)
                    dp[0] = qw_pay
                if hl == 0:
                    sp = _gptr(page_base + fx.Int64(BLK * 64 + tp_ * 8), T.i64, 8)
                    sp[0] = qw_sc

        if fx.Int32(bx) < n_nonq_wgs:
            # One wave per V, K, index K or index Q head in each token pair.
            wid = fx.Int32(bx) * nw + wave
            pair_id = wid // 4
            role = wid % 4
            tok = pair_id * 2 + lane // 32
            live = tok < i32_n
            sl_r = bo.create_buffer_resource_from_addr(
                arg_slot, num_records_bytes=fx.Int64(i32_n) * 8
            )
            isl_r = bo.create_buffer_resource_from_addr(
                arg_islot, num_records_bytes=fx.Int64(i32_n) * 8
            )
            aux = bo.create_buffer_resource_from_addr(
                arg_q + fx.Int64(i32_n) * (2048 * 2),
                num_records_bytes=fx.Int64(i32_n) * (3 * D * 2),
            )
            if role == 0:
                # V head: no norm/RoPE, write BF16 to aux[1] and NVFP4 to main KV side 1 (skip slot <= 0)
                slot = fx.Int32(
                    bo.buffer_load(
                        sl_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live
                    )
                )
                vs = fx.Float32(_gptr(arg_vs, T.f32, 4)[0])
                xs = load_bf16x4(tok, (NQ + NKV) * D, live)
                vo = Vec.from_elements(
                    [pk_bf16(xs[0], xs[1]), pk_bf16(xs[2], xs[3])], fx.Int32
                )
                bo.buffer_store(vo, aux, (i32_n + tok) * (D // 2) + hl * 2, mask=live)
                codes, sf = _quant4(xs, vs, fx.Float32(1.0) / vs)
                page_v = arg_kv + fx.Int64(slot >> 7) * i64_kv_st + fx.Int64(SIDE)
                store_nvfp4_page(page_v, slot & (BLK - 1), codes, sf, live & (slot > 0))
            elif role == 3:
                # The prefill scorer can consume the BF16 result directly.
                pos32 = fx.Int32(
                    bo.buffer_load(
                        pos_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live
                    )
                )
                wr = bo.create_buffer_resource_from_addr(
                    arg_iqw, num_records_bytes=D * 2
                )
                w = _bf16x4(
                    Vec(bo.buffer_load(wr, hl * 2, vec_width=2, dtype=fx.Int32))
                )
                cos, sin = load_paired_cs(pos32, live)
                e = load_bf16x4(tok, (NQ + 2 * NKV) * D, live)
                qv = norm_rope_bf16(e, w, cos, sin)
                iq_r = bo.create_buffer_resource_from_addr(
                    arg_iq, num_records_bytes=fx.Int64(i32_n) * fx.Int64(i32_iq_st)
                )
                if const_expr(fp8_index):
                    f = [
                        minnum(maxnum(x, _f32(F448N)), _f32(F448)) for x in _bf16x4(qv)
                    ]
                    word = _pk_fp8(
                        f[2], f[3], _pk_fp8(f[0], f[1], fx.Int32(0), False), True
                    )
                    bo.buffer_store(
                        word,
                        iq_r,
                        tok * i32_iq_st + dim0,
                        mask=live,
                        offset_is_bytes=True,
                    )
                else:
                    bo.buffer_store(
                        qv,
                        iq_r,
                        tok * i32_iq_st + dim0 * 2,
                        mask=live,
                        offset_is_bytes=True,
                    )
            else:
                # K (role == 1) or IK (role == 2)
                is_k = role == 1
                pos32 = fx.Int32(
                    bo.buffer_load(
                        pos_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live
                    )
                )
                kslot = fx.Int32(
                    bo.buffer_load(
                        sl_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live & is_k
                    )
                )
                islot = fx.Int32(
                    bo.buffer_load(
                        isl_r,
                        tok * 2,
                        vec_width=1,
                        dtype=fx.Int32,
                        mask=live & (role == 2),
                    )
                )
                slot = is_k.select(kslot, islot)
                w_addr = is_k.select(arg_kw, arg_ikw)
                wr = bo.create_buffer_resource_from_addr(
                    w_addr, num_records_bytes=D * 2
                )
                w = _bf16x4(
                    Vec(bo.buffer_load(wr, hl * 2, vec_width=2, dtype=fx.Int32))
                )
                cos, sin = load_paired_cs(pos32, live)
                col_elem = is_k.select(
                    fx.Int32(NQ * D), fx.Int32((NQ + 2 * NKV + NIQ) * D)
                )
                e = load_bf16x4(tok, col_elem, live)
                qv = norm_rope_bf16(e, w, cos, sin)
                plane = is_k.select(fx.Int32(0), fx.Int32(2))
                bo.buffer_store(
                    qv, aux, (plane * i32_n + tok) * (D // 2) + hl * 2, mask=live
                )
                gs = is_k.select(
                    fx.Float32(_gptr(arg_ks, T.f32, 4)[0]), fx.Float32(1.0)
                )
                codes, sf = _quant4(_bf16x4(qv), gs, fx.Float32(1.0) / gs)
                page_k = is_k.select(
                    arg_kv + fx.Int64(slot >> 7) * i64_kv_st,
                    arg_idx + fx.Int64(slot >> 7) * i64_idx_st,
                )
                min_slot = is_k.select(fx.Int32(1), fx.Int32(0))
                store_nvfp4_page(
                    page_k, slot & (BLK - 1), codes, sf, live & (slot >= min_slot)
                )
        else:
            # Q wave: processes q_hpw consecutive Q heads for 1 token-pair sharing one pos, one cos/sin, one qw
            q_bx = fx.Int32(bx) - n_nonq_wgs
            wid = q_bx * nw + wave
            pair_id = wid // q_waves_per_pair
            h_grp = wid % q_waves_per_pair
            h0 = h_grp * q_hpw
            tok = pair_id * 2 + lane // 32
            live = tok < i32_n

            pos32 = fx.Int32(
                bo.buffer_load(pos_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live)
            )
            wr = bo.create_buffer_resource_from_addr(arg_qw, num_records_bytes=D * 2)
            w = _bf16x4(Vec(bo.buffer_load(wr, hl * 2, vec_width=2, dtype=fx.Int32)))
            cos, sin = load_paired_cs(pos32, live)
            # Issue all q_hpw BF16 loads back-to-back to maximize MLP
            es = [
                load_bf16x4(tok, (h0 + hi) * D, live) for hi in range_constexpr(q_hpw)
            ]
            q_r = bo.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=fx.Int64(i32_n) * (NQ * D * 2)
            )
            for hi in range_constexpr(q_hpw):
                qv = norm_rope_bf16(es[hi], w, cos, sin)
                bo.buffer_store(
                    qv,
                    q_r,
                    tok * (NQ * D // 2) + (h0 + hi) * (D // 2) + hl * 2,
                    mask=live,
                )

    @flyc.jit
    def launch(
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
        n_pairs = (i32_n + 1) // 2
        grid = (n_pairs * 4 + (nw - 1)) // nw + (
            n_pairs * q_waves_per_pair + (nw - 1)
        ) // nw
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
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(64 * nw, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


def run_writer(qkv, ins, eps, *, fp8_index=True):
    """Write NVFP4 pages and return Q, K, V, the requested index Q and BF16 index K."""
    qw, kw, iqw, ikw, cs, pos, slot, islot, kv, idx, ks, vs = ins
    m = qkv.shape[0]
    # The writer addresses three extra planes relative to the end of Q. Own
    # their storage here so no caller can accidentally pass a Q-only buffer.
    slab = qkv.new_empty(m * (NQ + 3) * D)
    q = slab[: m * NQ * D].view(m, NQ * D)
    k, v, ik = slab[m * NQ * D :].view(3, m, D).unbind(0)
    iq = qkv.new_empty(
        (m, D), dtype=torch.float8_e4m3fn if fp8_index else torch.bfloat16
    )
    run_compiled(
        compile_writer(fp8_index),
        qkv.data_ptr(),
        q.data_ptr(),
        iq.data_ptr(),
        qw.data_ptr(),
        kw.data_ptr(),
        iqw.data_ptr(),
        ikw.data_ptr(),
        cs.data_ptr(),
        pos.data_ptr(),
        slot.data_ptr(),
        islot.data_ptr(),
        kv.data_ptr(),
        idx.data_ptr(),
        ks.data_ptr(),
        vs.data_ptr(),
        m,
        iq.stride(0) * iq.element_size(),
        kv.stride(0),
        idx.stride(0),
        cs.shape[0],
        struct.unpack("<i", struct.pack("<f", eps))[0],
        torch.cuda.current_stream(qkv.device),
    )
    return q, k, v, iq, ik


# Reduce the deferred MXFP8 projection and insert NVFP4 K, V and index K.
#
# One workgroup covers eight V rows. Separate waves handle Q, K, index Q
# and index K with the same reduction and BF16 rounding as the projection.

NW = 4  # slots (waves) per workgroup


@launcher
def compile_reduce_insert(tp: int, sk: int):
    """Each wave handles one or two token pairs across two or three splits."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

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

        slab = bo.create_buffer_resource_from_addr(
            arg_slab, num_records_bytes=fx.Int64(i32_n) * (sk * ROW * 4)
        )
        sl_r = bo.create_buffer_resource_from_addr(
            arg_slot, num_records_bytes=fx.Int64(i32_n) * 8
        )

        def load4(tok, col_elem, live):
            """This lane's 4 fp32 values of every split slab at (token, head-column
            element base)."""
            return [
                Vec(
                    bo.buffer_load(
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
            wr = bo.create_buffer_resource_from_addr(w_addr, num_records_bytes=D * 2)
            pos_r = bo.create_buffer_resource_from_addr(
                arg_pos, num_records_bytes=fx.Int64(i32_n) * 8
            )
            isl_r = bo.create_buffer_resource_from_addr(
                arg_islot, num_records_bytes=fx.Int64(i32_n) * 8
            )
            cs_r = bo.create_buffer_resource_from_addr(
                arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (rotary_dim * 2)
            )
            es, poss, slots = [], [], []
            for t in range_constexpr(tp):
                if const_expr(sk == 3):
                    es.append(row4(toks[t], col * D, lives[t]))
                poss.append(
                    fx.Int32(
                        bo.buffer_load(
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
                            bo.buffer_load(
                                sl_r,
                                toks[t] * 2,
                                vec_width=1,
                                dtype=fx.Int32,
                                mask=lives[t] & is_k,
                            )
                        )
                        islot = fx.Int32(
                            bo.buffer_load(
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
                        bo.buffer_load(
                            sl_r,
                            toks[t] * 2,
                            vec_width=1,
                            dtype=fx.Int32,
                            mask=lives[t] & is_k,
                        )
                    )
                    islot = fx.Int32(
                        bo.buffer_load(
                            isl_r,
                            toks[t] * 2,
                            vec_width=1,
                            dtype=fx.Int32,
                            mask=lives[t] & is_ik,
                        )
                    )
                    slot_value = is_k.select(kslot, islot)
                slots.append(slot_value)
            w = _bf16x4(Vec(bo.buffer_load(wr, hl * 2, vec_width=2, dtype=fx.Int32)))
            first = dim0 < HALF
            in_rope = dim0 < rotary_dim
            ib = first.select(dim0, dim0 - HALF)
            css = []
            for t in range_constexpr(tp):
                if const_expr(sk == 2):
                    # NeoX pairs (lanes h and h^8) share a cache row. Read cosine in one lane, sine in its
                    # partner, then exchange raw bf16 words; the arithmetic and its rounding remain unchanged.
                    raw = Vec(
                        bo.buffer_load(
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
                                    bo.buffer_load(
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
                                    bo.buffer_load(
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
                lo, hi = pk_bf16(out[0], out[1]), pk_bf16(out[2], out[3])
                qvs.append(Vec.from_elements([lo, hi], fx.Int32))
            if is_q:
                q_r = bo.create_buffer_resource_from_addr(
                    arg_q, num_records_bytes=fx.Int64(i32_n) * (nq * D * 2)
                )
                for t in range_constexpr(tp):
                    bo.buffer_store(
                        qvs[t],
                        q_r,
                        toks[t] * (nq * D // 2) + s * (D // 2) + hl * 2,
                        mask=lives[t],
                    )
            if s > nq + nkv:
                iq_r = bo.create_buffer_resource_from_addr(
                    arg_iq, num_records_bytes=fx.Int64(i32_n) * fx.Int64(i32_iq_st)
                )
                iq_col = (s - (nq + nkv + 1)) * D
                for t in range_constexpr(tp):
                    f = [
                        minnum(maxnum(x, _f32(F448N)), _f32(F448))
                        for x in _bf16x4(qvs[t])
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
                bo.buffer_load(sl_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live)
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


# 1-launch, K-wave parallel fused QKV MXFP8 GEMM + Gemma RMSNorm + NeoX RoPE + NVFP4 row-major
# (SGLang layout) KV/index-K insert for M = 289..1152 (N=2560 = 20 heads x 128, K=6144).
#
# Each workgroup owns one exact head (tile_n = 128 = 8 x 16-col tiles) across RT * 16 rows with
# KW K-waves (KW in {3, 4}, SW = 48 // KW = 16 or 12 K-steps/wave).
# After the K-loop, K-waves park fp32 partial sums in LDS (owner-form: each wave w keeps its own
# row-tile mi=w in registers and parks only non-owned row-tiles, cutting LDS
# footprint and traffic by 25-33%), one workgroup barrier, then each wave w < RT reduces its 16 rows
# across all 8 x 16-col tiles = all 128 dims of that head:
#   - All 128 dims of each row live in 4 lanes q16=0..3 (same l16): RMSNorm and NVFP4 block-16 max
#     each need only 2 shuffles (permlane16_swap + permlane32_swap).
#   - NeoX RoPE partners (dim d and d+32, rot64) live in the SAME lane (ni 0<->2, 1<->3): 0 shuffles.
#   - Under SGLang row-major KV layout, K, V, and index-K write directly with 0 halos, 0 octets,
#     0 global slabs, and 0 atomics.

NI = 8  # 8 x 16 = 128 columns = 1 exact head
KSTEPS = K // 128  # 48
SCB = K // 256  # 24


def _lds_ptr_raw(addr):
    return _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(addr)))


def _reduce_sum_q16(x):
    """Sum fp32 scalar ``x`` across the 4 lanes q16=0..3 sharing l16 (2 instructions)."""
    a16, b16 = _swap16(_bits(x))
    s = a16.bitcast(fx.Float32) + b16.bitcast(fx.Float32)
    a32, b32 = _swap32(_bits(s))
    return a32.bitcast(fx.Float32) + b32.bitcast(fx.Float32)


def _reduce_max_q16(x):
    """Maxnum fp32 scalar ``x`` across the 4 lanes q16=0..3 sharing l16 (2 instructions)."""
    a16, b16 = _swap16(_bits(x))
    m = maxnum(a16.bitcast(fx.Float32), b16.bitcast(fx.Float32))
    a32, b32 = _swap32(_bits(m))
    return maxnum(a32.bitcast(fx.Float32), b32.bitcast(fx.Float32))


def _quant4_q16(xs, gs, inv_gs):
    """NVFP4 block-16 quantization of this lane's 4 fp32 values across q16=0..3 -> (packed i32 16-bit, scale byte)."""
    a = [fx.math.absf(x) for x in xs]
    m = maxnum(maxnum(a[0], a[1]), maxnum(a[2], a[3]))
    m = _reduce_max_q16(m)
    sf = minnum((m * _f32(RCP6)) * inv_gs, _f32(F448))
    byte = _e4m3_byte(sf)
    sv = _e4m3_value(byte)
    quant = (sv != 0.0).select(fx.Float32(1.0) / (gs * sv), fx.Float32(0.0))
    y = [x * quant for x in xs]
    return _e2m1x2(y[2], y[3], _e2m1x2(y[0], y[1], fx.Int32(0), 0), 1), byte


@launcher
def compile_qkv_fused_kw(rt: int, kw: int, sched_bar: bool):
    """Fuse projection, normalization, RoPE and KV writes for one head.

    Each of the kw waves processes part of K for rt tiles of 16 rows.
    Smaller tiles use a scheduling barrier between the two weight loads.
    """
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert 2 <= rt <= 6 and kw in (3, 4)
    TILE_M = rt * 16
    SW = KSTEPS // kw
    assert SW % 2 == 0 and KSTEPS == SW * kw
    RP = (rt + 1) // 2
    # The owner keeps its own partial in registers.
    lds_waves = kw - 1
    assert lds_waves * rt * NI * 1024 <= 163840, (
        f"LDS exceeds 160 KB: {lds_waves * rt * NI * 1024}"
    )
    name = f"m31_qkv_rt{rt}_kw{kw}_bar{int(sched_bar)}"

    @fx.struct
    class Shared:
        gacc: fx.Array[fx.Int32, lds_waves * rt * NI * 64 * 4, 16]

    @flyc.kernel(name=name, known_block_size=[64 * kw, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        a_scale_bytes: fx.Int32,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_as: fx.Int64,
        arg_a: fx.Int64,
        i32_cs_rows: fx.Int32,
        arg_pos: fx.Int64,
        arg_slot: fx.Int64,
        arg_islot: fx.Int64,
        arg_cs: fx.Int64,
        arg_qw: fx.Int64,
        arg_kw: fx.Int64,
        arg_iqw: fx.Int64,
        arg_ikw: fx.Int64,
        arg_q: fx.Int64,
        arg_iq: fx.Int64,
        arg_kv: fx.Int64,
        arg_idx: fx.Int64,
        arg_ks: fx.Int64,
        arg_vs: fx.Int64,
        i64_kv_st: fx.Int64,
        i64_idx_st: fx.Int64,
        i32_iq_st: fx.Int32,
        i32_eps: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        l16, q16 = lane % 16, lane // 16
        mb = fx.Int32(fx.rocdl.readfirstlane(T.i32, bx // HEADS))
        head = fx.Int32(fx.rocdl.readfirstlane(T.i32, bx % HEADS))

        tile_t16 = mb * rt
        tile_row0 = tile_t16 * 16
        lane_off = q16 * 256 + l16 * 16
        sc_lane = q16 * 16 + l16
        k_base = wave * (SW * 2048)
        sc_k = wave * (SW // 2 * 64)

        a_rows_pad = ((i32_m + 15) // 16) * 16
        a_rsrc = bo.create_buffer_resource_from_addr(
            arg_a, num_records_bytes=fx.Int64(a_rows_pad) * K
        )
        w_rsrc = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=N * K)
        as_rsrc = bo.create_buffer_resource_from_addr(
            arg_as, num_records_bytes=a_scale_bytes
        )
        ws_rsrc = bo.create_buffer_resource_from_addr(
            arg_ws, num_records_bytes=(N // 32) * SCB * 256
        )

        w_dw = [
            ((head * NI + ni) * (16 * K) + k_base + lane_off) // 4
            for ni in range_constexpr(NI)
        ]
        a_dw = [
            ((tile_t16 + mi) * (16 * K) + k_base + lane_off) // 4
            for mi in range_constexpr(rt)
        ]
        a_masks = [tile_row0 + mi * 16 + l16 < i32_m for mi in range_constexpr(rt)]
        ws_dw = [
            ((head * 4 + cp) * SCB) * 64 + sc_k + sc_lane for cp in range_constexpr(4)
        ]
        as_dw = [
            ((tile_t16 // 2 + rp) * SCB) * 64 + sc_k + sc_lane
            for rp in range_constexpr(RP)
        ]
        if const_expr(rt % 2 == 1):
            odd_mb = (mb & 1) != 0

        def load_a_tile(mi, s):
            return _pack8(
                bo.buffer_load(
                    a_rsrc,
                    a_dw[mi],
                    vec_width=4,
                    dtype=fx.Int32,
                    soffset_bytes=s * 2048,
                    mask=a_masks[mi],
                ),
                bo.buffer_load(
                    a_rsrc,
                    a_dw[mi],
                    vec_width=4,
                    dtype=fx.Int32,
                    soffset_bytes=s * 2048 + 1024,
                    mask=a_masks[mi],
                ),
            )

        def load_w_half(half_idx, s):
            base = half_idx * 4
            out = []
            for j in range_constexpr(4):
                dw = w_dw[base + j]
                out.append(
                    _pack8(
                        bo.buffer_load(
                            w_rsrc,
                            dw,
                            vec_width=4,
                            dtype=fx.Int32,
                            soffset_bytes=s * 2048,
                            cache_modifier=0,
                        ),
                        bo.buffer_load(
                            w_rsrc,
                            dw,
                            vec_width=4,
                            dtype=fx.Int32,
                            soffset_bytes=s * 2048 + 1024,
                            cache_modifier=0,
                        ),
                    )
                )
            return out

        def load_scales(s):
            sw = [
                fx.Int32(
                    bo.buffer_load(
                        ws_rsrc,
                        ws_dw[cp],
                        vec_width=1,
                        dtype=fx.Int32,
                        soffset_bytes=(s // 2) * 256,
                    )
                )
                for cp in range_constexpr(4)
            ]
            raw = [
                fx.Int32(
                    bo.buffer_load(
                        as_rsrc,
                        as_dw[rp],
                        vec_width=1,
                        dtype=fx.Int32,
                        soffset_bytes=(s // 2) * 256,
                    )
                )
                for rp in range_constexpr(RP)
            ]
            if const_expr(rt % 2 == 1):
                sa = []
                for rp in range_constexpr(RP):
                    nxt = raw[min(rp + 1, RP - 1)]
                    fixed = ((raw[rp] >> 8) & 0x00FF00FF) | ((nxt & 0x00FF00FF) << 8)
                    sa.append(odd_mb.select(fixed, raw[rp]))
            else:
                sa = raw
            return sw, sa

        acc = [None] * (rt * NI)
        a_cur = [load_a_tile(mi, 0) for mi in range_constexpr(rt)]
        w_cur0 = load_w_half(0, 0)
        w_cur1 = load_w_half(1, 0)
        sw_cur, sa_cur = load_scales(0)
        fx.rocdl.sched_barrier(0)

        for s in range_constexpr(SW):
            k2 = s % 2
            if const_expr(s + 1 < SW):
                a_nxt = [load_a_tile(mi, s + 1) for mi in range_constexpr(rt)]
                w_nxt0 = load_w_half(0, s + 1)
                if const_expr((s + 1) % 2 == 0):
                    sw_nxt, sa_nxt = load_scales(s + 1)
            for j in range_constexpr(4):
                ni = j
                for mi in range_constexpr(rt):
                    acc[mi * NI + ni] = _mfma(
                        w_cur0[j],
                        a_cur[mi],
                        acc[mi * NI + ni],
                        sw_cur[ni // 2],
                        sa_cur[mi // 2],
                        ni % 2,
                        mi % 2,
                        k2,
                    )
            if const_expr(sched_bar):
                fx.rocdl.sched_barrier(0)
            if const_expr(s + 1 < SW):
                w_nxt1 = load_w_half(1, s + 1)
            for j in range_constexpr(4):
                ni = 4 + j
                for mi in range_constexpr(rt):
                    acc[mi * NI + ni] = _mfma(
                        w_cur1[j],
                        a_cur[mi],
                        acc[mi * NI + ni],
                        sw_cur[ni // 2],
                        sa_cur[mi // 2],
                        ni % 2,
                        mi % 2,
                        k2,
                    )
            if const_expr(sched_bar):
                fx.rocdl.sched_barrier(0)
            if const_expr(s + 1 < SW):
                a_cur = a_nxt
                w_cur0 = w_nxt0
                w_cur1 = w_nxt1
                if const_expr((s + 1) % 2 == 0):
                    sw_cur, sa_cur = sw_nxt, sa_nxt

        # Pin AGPRs and park partials into LDS
        acc = _pin_accumulators(acc)
        park_base = fx.Int32(fx.ptrtoint(smem.gacc.ptr)) + lane * 16
        # Owner of row-tile mi is wave (mi % kw). Non-owner wave w stores into slot_w = w if w < owner else w - 1.
        for mi in range_constexpr(rt):
            owner = mi % kw
            if wave != owner:
                slot_w = (wave < owner).select(wave, wave - 1)
                for ni in range_constexpr(NI):
                    _llvm.StoreOp(
                        _raw(Vec(acc[mi * NI + ni]).bitcast(fx.Int32)),
                        _lds_ptr_raw(park_base + ((slot_w * rt + mi) * NI + ni) * 1024),
                        alignment=16,
                    )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()

        sl_r = bo.create_buffer_resource_from_addr(
            arg_slot, num_records_bytes=fx.Int64(i32_m) * 8
        )

        def load_reduced_head_const(mi_c):
            """Reduce kw K-wave partials for compile-time row-tile mi_c -> 8 x 4 bf16-rounded fp32."""
            es = []
            for ni in range_constexpr(NI):
                p0 = Vec(acc[mi_c * NI + ni])
                for sw_idx in range_constexpr(kw - 1):
                    pw = Vec(
                        _llvm.load(
                            T.vec(4, T.i32),
                            _lds_ptr_raw(
                                park_base + ((sw_idx * rt + mi_c) * NI + ni) * 1024
                            ),
                            alignment=16,
                        )
                    ).bitcast(fx.Float32)
                    p0 = p0 + pw
                b_lo = pk_bf16(p0[0], p0[1])
                b_hi = pk_bf16(p0[2], p0[3])
                es.append(_bf16x4(Vec.from_elements([b_lo, b_hi], fx.Int32)))
            return es

        if head == (NQ + 1):
            vs = fx.Float32(_gptr(arg_vs, T.f32, 4)[0])
            inv_vs = fx.Float32(1.0) / vs
            for mi_c in range_constexpr(rt):
                if wave == (mi_c % kw):
                    row = tile_row0 + mi_c * 16 + l16
                    live = row < i32_m
                    slot = fx.Int32(
                        bo.buffer_load(
                            sl_r, row * 2, vec_width=1, dtype=fx.Int32, mask=live
                        )
                    )
                    go = live & (slot > 0)
                    wslot = go.select(slot, fx.Int32(0))
                    tp_ = wslot & (BLK - 1)
                    v_side = arg_kv + fx.Int64(wslot >> 7) * i64_kv_st + fx.Int64(SIDE)
                    es = load_reduced_head_const(mi_c)
                    for ni in range_constexpr(NI):
                        nib, sf = _quant4_q16(es[ni], vs, inv_vs)
                        d_ptr = _gptr(
                            v_side + fx.Int64(tp_ * 64 + ni * 8 + q16 * 2), T.i16, 2
                        )
                        s_ptr = _gptr(
                            v_side + fx.Int64(BLK * 64 + tp_ * 8 + ni), T.i8, 1
                        )
                        if go:
                            d_ptr[0] = nib.to(fx.Int16)
                            if q16 == 0:
                                s_ptr[0] = sf.to(fx.Int8)
        else:
            is_q = head < NQ
            is_k = head == NQ
            is_iq = head == (NQ + 2)
            is_ik = head == (NQ + 3)
            w_addr = is_q.select(
                arg_qw, is_k.select(arg_kw, is_iq.select(arg_iqw, arg_ikw))
            )
            wr = bo.create_buffer_resource_from_addr(w_addr, num_records_bytes=D * 2)
            nw_vec = [
                _bf16x4(
                    Vec(
                        bo.buffer_load(
                            wr, ni * 8 + q16 * 2, vec_width=2, dtype=fx.Int32
                        )
                    )
                )
                for ni in range_constexpr(NI)
            ]
            pos_r = bo.create_buffer_resource_from_addr(
                arg_pos, num_records_bytes=fx.Int64(i32_m) * 8
            )
            cs_r = bo.create_buffer_resource_from_addr(
                arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (ROT * 2)
            )
            isl_r = bo.create_buffer_resource_from_addr(
                arg_islot, num_records_bytes=fx.Int64(i32_m) * 8
            )
            eps = i32_eps.bitcast(fx.Float32)
            q_r = bo.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=fx.Int64(i32_m) * (NQ * D * 2)
            )
            iq_r = bo.create_buffer_resource_from_addr(
                arg_iq, num_records_bytes=fx.Int64(i32_m) * fx.Int64(i32_iq_st)
            )
            ks = fx.Float32(_gptr(arg_ks, T.f32, 4)[0])
            gs = is_k.select(ks, fx.Float32(1.0))
            inv_gs = fx.Float32(1.0) / gs

            for mi_c in range_constexpr(rt):
                if wave == (mi_c % kw):
                    row = tile_row0 + mi_c * 16 + l16
                    live = row < i32_m
                    pos = fx.Int32(
                        bo.buffer_load(
                            pos_r, row * 2, vec_width=1, dtype=fx.Int32, mask=live
                        )
                    )
                    cs_off0 = pos * (ROT // 2) + q16 * 2
                    cos0 = _bf16x4(
                        Vec(
                            bo.buffer_load(
                                cs_r, cs_off0, vec_width=2, dtype=fx.Int32, mask=live
                            )
                        )
                    )
                    sin0 = _bf16x4(
                        Vec(
                            bo.buffer_load(
                                cs_r,
                                cs_off0 + 16,
                                vec_width=2,
                                dtype=fx.Int32,
                                mask=live,
                            )
                        )
                    )
                    cos1 = _bf16x4(
                        Vec(
                            bo.buffer_load(
                                cs_r,
                                cs_off0 + 8,
                                vec_width=2,
                                dtype=fx.Int32,
                                mask=live,
                            )
                        )
                    )
                    sin1 = _bf16x4(
                        Vec(
                            bo.buffer_load(
                                cs_r,
                                cs_off0 + 24,
                                vec_width=2,
                                dtype=fx.Int32,
                                mask=live,
                            )
                        )
                    )

                    es = load_reduced_head_const(mi_c)
                    ss = fx.Float32(0.0)
                    for ni in range_constexpr(NI):
                        e = es[ni]
                        ss = ss + (
                            (e[0] * e[0] + e[1] * e[1]) + (e[2] * e[2] + e[3] * e[3])
                        )
                    ss = _reduce_sum_q16(ss)
                    r_inv = _rsq(fx.math.fma(ss, fx.Float32(0.0078125), eps))

                    nrm = [
                        [
                            (es[ni][c] * r_inv) * (fx.Float32(1.0) + nw_vec[ni][c])
                            for c in range_constexpr(4)
                        ]
                        for ni in range_constexpr(NI)
                    ]
                    out0 = [
                        fx.math.fma(nrm[0][c], cos0[c], -(nrm[2][c] * sin0[c]))
                        for c in range_constexpr(4)
                    ]
                    out1 = [
                        fx.math.fma(nrm[1][c], cos1[c], -(nrm[3][c] * sin1[c]))
                        for c in range_constexpr(4)
                    ]
                    out2 = [
                        fx.math.fma(nrm[2][c], cos0[c], nrm[0][c] * sin0[c])
                        for c in range_constexpr(4)
                    ]
                    out3 = [
                        fx.math.fma(nrm[3][c], cos1[c], nrm[1][c] * sin1[c])
                        for c in range_constexpr(4)
                    ]
                    outs = [out0, out1, out2, out3, nrm[4], nrm[5], nrm[6], nrm[7]]
                    qvs = [
                        Vec.from_elements(
                            [
                                pk_bf16(outs[ni][0], outs[ni][1]),
                                pk_bf16(outs[ni][2], outs[ni][3]),
                            ],
                            fx.Int32,
                        )
                        for ni in range_constexpr(NI)
                    ]

                    if is_q:
                        q_row_base = row * (NQ * D // 2) + head * (D // 2) + q16 * 2
                        for ni in range_constexpr(NI):
                            bo.buffer_store(
                                qvs[ni],
                                q_r,
                                q_row_base + ni * 8,
                                mask=live,
                                cache_modifier=0,
                            )
                    if is_iq:
                        iq_row_base = row * i32_iq_st + q16 * 4
                        for ni in range_constexpr(NI):
                            f = [
                                minnum(maxnum(x, _f32(F448N)), _f32(F448))
                                for x in _bf16x4(qvs[ni])
                            ]
                            word = _pk_fp8(
                                f[2],
                                f[3],
                                _pk_fp8(f[0], f[1], fx.Int32(0), False),
                                True,
                            )
                            bo.buffer_store(
                                word,
                                iq_r,
                                iq_row_base + ni * 16,
                                mask=live,
                                offset_is_bytes=True,
                                cache_modifier=0,
                            )
                    if is_k | is_ik:
                        kslot = fx.Int32(
                            bo.buffer_load(
                                sl_r,
                                row * 2,
                                vec_width=1,
                                dtype=fx.Int32,
                                mask=live & is_k,
                            )
                        )
                        islot = fx.Int32(
                            bo.buffer_load(
                                isl_r,
                                row * 2,
                                vec_width=1,
                                dtype=fx.Int32,
                                mask=live & is_ik,
                            )
                        )
                        slot = is_k.select(kslot, islot)
                        min_slot = is_k.select(fx.Int32(1), fx.Int32(0))
                        go = live & (slot >= min_slot)
                        wslot = go.select(slot, fx.Int32(0))
                        tp_ = wslot & (BLK - 1)
                        page = is_k.select(
                            arg_kv + fx.Int64(wslot >> 7) * i64_kv_st,
                            arg_idx + fx.Int64(wslot >> 7) * i64_idx_st,
                        )
                        for ni in range_constexpr(NI):
                            nib, sf = _quant4_q16(_bf16x4(qvs[ni]), gs, inv_gs)
                            d_ptr = _gptr(
                                page + fx.Int64(tp_ * 64 + ni * 8 + q16 * 2), T.i16, 2
                            )
                            s_ptr = _gptr(
                                page + fx.Int64(BLK * 64 + tp_ * 8 + ni), T.i8, 1
                            )
                            if go:
                                d_ptr[0] = nib.to(fx.Int16)
                                if q16 == 0:
                                    s_ptr[0] = sf.to(fx.Int8)

    @flyc.jit
    def launch_qkv_fused_kw(
        arg_a: fx.Int64,
        arg_w: fx.Int64,
        arg_as: fx.Int64,
        arg_ws: fx.Int64,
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
        i32_m: fx.Int32,
        a_scale_bytes: fx.Int32,
        i32_iq_st: fx.Int32,
        i64_kv_st: fx.Int64,
        i64_idx_st: fx.Int64,
        i32_cs_rows: fx.Int32,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        nmb = (i32_m + (TILE_M - 1)) // TILE_M
        kernel(
            i32_m,
            a_scale_bytes,
            arg_w,
            arg_ws,
            arg_as,
            arg_a,
            i32_cs_rows,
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
            grid=(fx.Int64(nmb * HEADS), 1, 1),
            block=(64 * kw, 1, 1),
            stream=stream,
        )

    launch_qkv_fused_kw.kernel_name = name
    launch_qkv_fused_kw.compile_hints = PRELOAD_HINTS
    return launch_qkv_fused_kw
