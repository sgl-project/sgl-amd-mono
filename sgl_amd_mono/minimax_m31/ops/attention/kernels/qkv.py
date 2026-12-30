# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/attention/mxfp8_qkv_norm_rope_nvfp4_insert_n2560_k6144_rot64_p128/kernel_k_waves.py
"""MXFP8 QKV projection with fused normalization, RoPE and NVFP4 insertion.

The shortest tiles elect the last producer per head. Cooperative tiles
divide the epilogue into row ranges. Only tiles above 128 rows need
an LDS reduction across three K waves. All use the same FP32 split order.
"""

from contextlib import nullcontext

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.ops import written_order
from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common.device import _pack8
from ...common.guards import wait_local
from ...common.launch import PRELOAD_HINTS
from ...common.warm_up import launcher
from ...gemm.kernels.decode import W_CACHE_MOD
from ...gemm.kernels.shared import _mfma, _pin_accumulators
from .qkv_epilogue import tail_post, tail_pre
from .qkv_nvfp4 import D, _e4m3_value, _gptr
from .shared import _atomic_add, _lds_ptr

SOURCES = kernel_sources(__name__)

N, K = 2560, 6144
NQ, NKV, NIQ = 16, 1, 1
HEADS = N // D  # 20
SC1 = 0x10  # agent-scope (cross-XCD) stores / loads of the slabs
CNT_STRIDE = 32  # one counter per head, each on its own 128-byte line
EPOCH = 16  # what one call adds to each counter it uses (a power of 2 >= its producer count)
NR = NQ + NKV + 1 + NIQ  # norm / RoPE slots: 19


# Distribute adjacent pairs across different SIMDs.
WAVE_PAIR_8 = (5, 0, 4, 1, 6, 3, 7, 2)


@launcher
def compile_qkv_insert(n_tokens: int):
    """Specialize the wave assignment and prefetch distance for one tile."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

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
