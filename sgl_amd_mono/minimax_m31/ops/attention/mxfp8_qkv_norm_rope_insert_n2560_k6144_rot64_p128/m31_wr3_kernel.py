# SPDX-License-Identifier: Apache-2.0
"""Normalize and rotate BF16 QKV output into row-major NVFP4 pages.

- Main KV: `[num_pages, 18432]` uint8 (`K pay 0..8192`, `K sc 8192..9216`, `V pay 9216..17408`, `V sc 17408..18432`)
- Index K: `[num_pages, 9216]` uint8 (`IK pay 0..8192`, `IK sc 8192..9216`)
- Unified backing buffer `[m * 2432]` bf16 -> `(q[m,2048], k[m,128], v[m,128], ik[m,128])` + `iq[m,128]` float8_e4m3fn
- BF16 `cos_sin_cache`, `ordered` FP32 pre-RoPE FMA math, `[-448, 448]` FP8 clamp for heavy tails.
"""

import functools
import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple
from sgl_amd_mono.minimax_m31.ops.common import buffer_ops
from sgl_amd_mono.minimax_m31.ops.common.tensor_shim import _run_compiled
from sgl_amd_mono.minimax_m31.ops.common.warm_up import launcher

from .nvfp4 import (
    BLK,
    F448,
    F448N,
)
from .nvfp4 import PRELOAD_HINTS as NR_PRELOAD_HINTS
from .nvfp4 import (
    D,
    _bf16x4,
    _bits,
    _f32,
    _gptr,
    _iq_fp8,
    _maxnum,
    _minnum,
    _pk_bf16,
    _quant4,
    _rsq,
    _xor_lane,
    _xsum,
)

SOURCES = kernel_sources(__name__)

NQ, NKV, NIQ = 16, 1, 1
ROTARY_DIM = 64
HALF = ROTARY_DIM // 2
ROW = 2560
SIDE = NKV * BLK * 72  # 9216 bytes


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
def compile_writer(
    q_hpw: int = 4, nw: int = 4, vec_kv_store: bool = True, kv_first: bool = True
):
    """Exact zero-scratch, zero-LDS BF16-input target writer for real SGLang NVFP4 layouts.

    Parameters:
      q_hpw: Q heads per wave (2, 4, or 8; 16 % q_hpw == 0). Shares ONE pos, ONE cos/sin, ONE qw load across q_hpw heads!
      nw: waves per workgroup (2 or 4).
      vec_kv_store: if True, packs NVFP4 payload into 8x i64 coalesced stores and scales into 1x i64 store per token!
      kv_first: if True, launches KV/Index WGs (K, V, IK, IQ) at bx=0.. before Q WGs so slow scattered stores finish early.

    Grid geometry at M=256 (128 token-pairs):
      - Non-Q: 128 pairs x 4 heads (K, V, IK, IQ) = 512 waves -> 512 // nw WGs (no padded waves)
      - Q: 128 pairs x (16 // q_hpw) waves -> (128 * (16 // q_hpw)) // nw WGs
      - e.g. (q_hpw=4, nw=4): 128 non-Q WGs + 128 Q WGs = EXACTLY 256 WGs (1.0x MI350X CU wave!)
      - e.g. (q_hpw=2, nw=4): 128 non-Q WGs + 256 Q WGs = 384 WGs (1.5x CUs)
      - e.g. (q_hpw=4, nw=2): 256 non-Q WGs + 256 Q WGs = 512 WGs (2.0x CUs)
    """
    keyed = key_tuple(locals(), SOURCES)
    assert q_hpw in (1, 2, 4, 8) and (NQ % q_hpw == 0)
    assert nw in (2, 4)
    q_waves_per_pair = NQ // q_hpw
    name = (
        f"m31_ordered_bf16_qhpw{q_hpw}_nw{nw}_v{int(vec_kv_store)}_kvf{int(kv_first)}"
    )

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
        n_q_wgs = (n_pairs * q_waves_per_pair + (nw - 1)) // nw

        slab = buffer_ops.create_buffer_resource_from_addr(
            arg_slab, num_records_bytes=fx.Int64(i32_n) * (ROW * 2)
        )
        pos_r = buffer_ops.create_buffer_resource_from_addr(
            arg_pos, num_records_bytes=fx.Int64(i32_n) * 8
        )
        cs_r = buffer_ops.create_buffer_resource_from_addr(
            arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (ROTARY_DIM * 2)
        )

        def load_bf16x4(tok, col_elem, live):
            raw = Vec(
                buffer_ops.buffer_load(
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
                buffer_ops.buffer_load(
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
                [_pk_bf16(out[0], out[1]), _pk_bf16(out[2], out[3])], fx.Int32
            )

        def store_nvfp4_page(page_base, tp_, codes_u32, sf8_u32, do_store):
            if const_expr(vec_kv_store):
                # Coalesce 4 lanes -> 8-byte i64 payload store (8 stores/row instead of 32 i16 stores!)
                p_hi = _xor_lane(codes_u32, 1, hi16)
                dw = (codes_u32 & 0xFFFF) | ((p_hi & 0xFFFF) << 16)
                dw_hi = _xor_lane(dw, 2, hi16)
                qw_pay = (
                    dw.to(fx.Uint32).to(fx.Uint64)
                    | (dw_hi.to(fx.Uint32).to(fx.Uint64) << 32)
                ).bitcast(fx.Int64)
                # Coalesce all 8 scale bytes -> ONE 8-byte i64 scale store per token!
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
                        dp = _gptr(
                            page_base + fx.Int64(tp_ * 64 + (hl >> 2) * 8), T.i64, 8
                        )
                        dp[0] = qw_pay
                    if hl == 0:
                        sp = _gptr(page_base + fx.Int64(BLK * 64 + tp_ * 8), T.i64, 8)
                        sp[0] = qw_sc
            else:
                dp = _gptr(page_base + fx.Int64(tp_ * 64 + hl * 2), T.i16, 2)
                sp = _gptr(
                    page_base + fx.Int64(BLK * 64 + tp_ * 8 + (hl // 4)), T.i8, 1
                )
                if do_store:
                    dp[0] = codes_u32.to(fx.Int16)
                    if (hl & 3) == 0:
                        sp[0] = sf8_u32.to(fx.Int8)

        is_nonq_wg = (
            (fx.Int32(bx) < n_nonq_wgs)
            if const_expr(kv_first)
            else (fx.Int32(bx) >= n_q_wgs)
        )

        if is_nonq_wg:
            # Wave handles one of the 4 non-Q heads for a token pair: role 0=V, 1=K, 2=IK, 3=IQ
            nonq_bx = fx.Int32(bx) if const_expr(kv_first) else (fx.Int32(bx) - n_q_wgs)
            wid = nonq_bx * nw + wave
            pair_id = wid // 4
            role = wid % 4
            tok = pair_id * 2 + lane // 32
            live = tok < i32_n
            sl_r = buffer_ops.create_buffer_resource_from_addr(
                arg_slot, num_records_bytes=fx.Int64(i32_n) * 8
            )
            isl_r = buffer_ops.create_buffer_resource_from_addr(
                arg_islot, num_records_bytes=fx.Int64(i32_n) * 8
            )
            aux = buffer_ops.create_buffer_resource_from_addr(
                arg_q + fx.Int64(i32_n) * (2048 * 2),
                num_records_bytes=fx.Int64(i32_n) * (3 * D * 2),
            )
            if role == 0:
                # V head: no norm/RoPE, write BF16 to aux[1] and NVFP4 to main KV side 1 (skip slot <= 0)
                slot = fx.Int32(
                    buffer_ops.buffer_load(
                        sl_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live
                    )
                )
                vs = fx.Float32(_gptr(arg_vs, T.f32, 4)[0])
                xs = load_bf16x4(tok, (NQ + NKV) * D, live)
                vo = Vec.from_elements(
                    [_pk_bf16(xs[0], xs[1]), _pk_bf16(xs[2], xs[3])], fx.Int32
                )
                buffer_ops.buffer_store(
                    vo, aux, (i32_n + tok) * (D // 2) + hl * 2, mask=live
                )
                codes, sf = _quant4(xs, vs, fx.Float32(1.0) / vs)
                page_v = arg_kv + fx.Int64(slot >> 7) * i64_kv_st + fx.Int64(SIDE)
                store_nvfp4_page(page_v, slot & (BLK - 1), codes, sf, live & (slot > 0))
            elif role == 3:
                # Index-Q head: norm + RoPE + clamp[-448, 448] + E4M3 store
                pos32 = fx.Int32(
                    buffer_ops.buffer_load(
                        pos_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live
                    )
                )
                wr = buffer_ops.create_buffer_resource_from_addr(
                    arg_iqw, num_records_bytes=D * 2
                )
                w = _bf16x4(
                    Vec(buffer_ops.buffer_load(wr, hl * 2, vec_width=2, dtype=fx.Int32))
                )
                cos, sin = load_paired_cs(pos32, live)
                e = load_bf16x4(tok, (NQ + 2 * NKV) * D, live)
                qv = norm_rope_bf16(e, w, cos, sin)
                f = [_minnum(_maxnum(x, _f32(F448N)), _f32(F448)) for x in _bf16x4(qv)]
                word = _iq_fp8(
                    f[2], f[3], _iq_fp8(f[0], f[1], fx.Int32(0), False), True
                )
                iq_r = buffer_ops.create_buffer_resource_from_addr(
                    arg_iq, num_records_bytes=fx.Int64(i32_n) * fx.Int64(i32_iq_st)
                )
                buffer_ops.buffer_store(
                    word, iq_r, tok * i32_iq_st + dim0, mask=live, offset_is_bytes=True
                )
            else:
                # K (role == 1) or IK (role == 2)
                is_k = role == 1
                pos32 = fx.Int32(
                    buffer_ops.buffer_load(
                        pos_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live
                    )
                )
                kslot = fx.Int32(
                    buffer_ops.buffer_load(
                        sl_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live & is_k
                    )
                )
                islot = fx.Int32(
                    buffer_ops.buffer_load(
                        isl_r,
                        tok * 2,
                        vec_width=1,
                        dtype=fx.Int32,
                        mask=live & (role == 2),
                    )
                )
                slot = is_k.select(kslot, islot)
                w_addr = is_k.select(arg_kw, arg_ikw)
                wr = buffer_ops.create_buffer_resource_from_addr(
                    w_addr, num_records_bytes=D * 2
                )
                w = _bf16x4(
                    Vec(buffer_ops.buffer_load(wr, hl * 2, vec_width=2, dtype=fx.Int32))
                )
                cos, sin = load_paired_cs(pos32, live)
                col_elem = is_k.select(
                    fx.Int32(NQ * D), fx.Int32((NQ + 2 * NKV + NIQ) * D)
                )
                e = load_bf16x4(tok, col_elem, live)
                qv = norm_rope_bf16(e, w, cos, sin)
                plane = is_k.select(fx.Int32(0), fx.Int32(2))
                buffer_ops.buffer_store(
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
            # Q wave: processes q_hpw consecutive Q heads for 1 token-pair sharing ONE pos, ONE cos/sin, ONE qw!
            q_bx = (fx.Int32(bx) - n_nonq_wgs) if const_expr(kv_first) else fx.Int32(bx)
            wid = q_bx * nw + wave
            pair_id = wid // q_waves_per_pair
            h_grp = wid % q_waves_per_pair
            h0 = h_grp * q_hpw
            tok = pair_id * 2 + lane // 32
            live = tok < i32_n

            pos32 = fx.Int32(
                buffer_ops.buffer_load(
                    pos_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live
                )
            )
            wr = buffer_ops.create_buffer_resource_from_addr(
                arg_qw, num_records_bytes=D * 2
            )
            w = _bf16x4(
                Vec(buffer_ops.buffer_load(wr, hl * 2, vec_width=2, dtype=fx.Int32))
            )
            cos, sin = load_paired_cs(pos32, live)
            # Issue all q_hpw BF16 loads back-to-back to maximize MLP!
            es = [
                load_bf16x4(tok, (h0 + hi) * D, live) for hi in range_constexpr(q_hpw)
            ]
            q_r = buffer_ops.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=fx.Int64(i32_n) * (NQ * D * 2)
            )
            for hi in range_constexpr(q_hpw):
                qv = norm_rope_bf16(es[hi], w, cos, sin)
                buffer_ops.buffer_store(
                    qv,
                    q_r,
                    tok * (NQ * D // 2) + (h0 + hi) * (D // 2) + hl * 2,
                    mask=live,
                )

    @flyc.jit
    def launch_v3(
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

    launch_v3.kernel_name = name
    launch_v3.compile_hints = NR_PRELOAD_HINTS
    return launch_v3


def run_writer(qkv, ins, eps, *, q_hpw=4, nw=4, vec_kv_store=True, kv_first=True):
    """Write NVFP4 pages and return Q, K, V, FP8 index Q and BF16 index K."""
    qw, kw, iqw, ikw, cs, pos, slot, islot, kv, idx, ks, vs = ins
    m = qkv.shape[0]
    # The writer addresses three extra planes relative to the end of Q. Own
    # their storage here so no caller can accidentally pass a Q-only buffer.
    slab = qkv.new_empty(m * (NQ + 3) * D)
    q = slab[: m * NQ * D].view(m, NQ * D)
    k, v, ik = slab[m * NQ * D :].view(3, m, D).unbind(0)
    iq = qkv.new_empty((m, D), dtype=torch.float8_e4m3fn)
    _run_compiled(
        compile_writer(
            q_hpw=q_hpw, nw=nw, vec_kv_store=vec_kv_store, kv_first=kv_first
        ),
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
        iq.stride(0),
        kv.stride(0),
        idx.stride(0),
        cs.shape[0],
        struct.unpack("<i", struct.pack("<f", eps))[0],
        torch.cuda.current_stream(qkv.device),
    )
    return q, k, v, iq, ik
