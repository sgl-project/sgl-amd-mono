# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Fused 1–16 row QKV. The final producer of each head writes the normalized rows."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import buffer_ops
from ...common.device import _pack8
from ...common.launch import PRELOAD_HINTS
from ...common.warm_up import launcher
from ...gemm.kernels.decode import W_CACHE_MOD
from ...gemm.kernels.shared import _mfma, _pin_accumulators
from .qkv_epilogue import tail_post, tail_pre
from .qkv_nvfp4 import (
    D,
    _e4m3_value,
    _gptr,
)
from .shared import _atomic_add

SOURCES = kernel_sources(__name__)

N, K = 2560, 6144
NQ, NKV, NIQ, ROT = 16, 1, 1, 64
RT, NI, KW, KS = 1, 2, 1, 3  # the deferred 1-16-row GEMM row
NB = N // (16 * NI)  # 80 column tiles
HEADS = N // D  # 20
TILES_PER_HEAD = D // (16 * NI)  # 4
# The inherited 6x6 prefetch used 244 registers. The measured 5x4 window plus compiler scheduling barriers
# keeps the two small-row variants at 188 registers, with the same MFMA chains and no spill.
LOOKAHEAD_W, LOOKAHEAD_A = 5, 4
SC1 = 0x10  # agent-scope (cross-XCD) stores / loads of the slabs
CNT_STRIDE = 32  # one counter per head, each on its own 128-byte line
EPOCH = 16  # what one call adds to each counter it uses (a power of 2 >= its producer count)
NR = NQ + NKV + 1 + NIQ  # norm / RoPE slots: 19
# Spread adjacent pairs over the four SIMDs.
WAVE_PAIR_8 = (5, 0, 4, 1, 6, 3, 7, 2)


@launcher
def compile_qkv_insert(pairs: int):
    """``pairs``: the token pairs of the tail, one a tail wave (4: 1-8 rows, waves 1-4; 8: 9-16 rows, waves 0-7)."""
    keyed = key_tuple(locals(), SOURCES)
    assert pairs in (4, 8)
    # wave 0 the GEMM; 1-8 rows: waves 1-4 the tail; 9-16 rows: eight waves, all in the tail (``WAVE_PAIR_8``)
    NWG = 5 if pairs == 4 else 8
    TW = pairs  # tail waves
    # the global K / V scales ride with the preloads at 1-8 rows (-1.2..-1.3%); at 9-16 rows the quantizers use the
    # reciprocal table (wave 1 loads the head's scale for it)
    PRE_SCALES = pairs == 4
    PRE_WORDS = (
        10 if PRE_SCALES else 8
    )  # dwords per lane and pair of a tail wave's slab-independent loads
    KSTEPS = K // 128
    SW = KSTEPS // (KS * KW)  # 16 K steps per workgroup
    SCB = K // 256
    LA_W, LA_A = LOOKAHEAD_W, LOOKAHEAD_A
    NA = SW * RT
    USE_TABLE = pairs == 8
    name = f"m31_qkv_insert_p{pairs}"

    @fx.struct
    class Shared:
        ticket: fx.Array[fx.Int32, 4]
        pre: fx.Array[fx.Int32, pairs * PRE_WORDS * 64]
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
        kz, nb = bx // NB, bx % NB
        head = nb // TILES_PER_HEAD
        lane_off = q16 * 256 + l16 * 16
        k_base = kz * (SW * 2048)
        slab = buffer_ops.create_buffer_resource_from_addr(
            arg_slab, num_records_bytes=i32_m * (N * 4 * KS)
        )

        def gemm():
            a_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_a, num_records_bytes=16 * K
            )
            w_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_w, num_records_bytes=N * K
            )
            as_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_as, num_records_bytes=a_scale_bytes
            )
            ws_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_ws, num_records_bytes=(N // 32) * SCB * 256
            )
            n16 = [nb * NI + ni for ni in range_constexpr(NI)]
            w_dw = [
                (n16[ni] * (16 * K) + k_base + lane_off) // 4
                for ni in range_constexpr(NI)
            ]
            a_dw = (k_base + lane_off) // 4
            sc_lane = q16 * 16 + l16
            sc_k = kz * (SW // 2 * 64)
            ws_dw = ((n16[0] // 2) * SCB) * 64 + sc_k + sc_lane
            as_dw = sc_k + sc_lane

            # A rows past m are the producer's padding: an output row reads only its own A row and rows past m are
            # never stored, so their loads are masked off (half of A's bytes at 8 rows)
            a_live = l16 < i32_m

            def load_pair(rsrc, dw, s, nt):
                kw = dict(vec_width=4, dtype=fx.Int32)
                if const_expr(nt):
                    kw["cache_modifier"] = W_CACHE_MOD
                else:
                    kw["mask"] = a_live
                return _pack8(
                    buffer_ops.buffer_load(rsrc, dw, soffset_bytes=s * 2048, **kw),
                    buffer_ops.buffer_load(
                        rsrc, dw, soffset_bytes=s * 2048 + 1024, **kw
                    ),
                )

            def load_scale(rsrc, dw, s):
                return fx.Int32(
                    buffer_ops.buffer_load(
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
                    return bb, (
                        load_scale(ws_rsrc, ws_dw, s),
                        load_scale(as_rsrc, as_dw, s),
                    )
                return bb, None

            acc = [None] * NI
            w_q = [None] * SW
            a_q = [None] * NA
            for s in range_constexpr(LA_W):
                w_q[s] = load_w_step(s)
            for t in range_constexpr(LA_A):
                a_q[t] = load_pair(a_rsrc, a_dw, t, False)
            fx.rocdl.sched_barrier(
                8
            )  # allow MFMA scheduling, bound the outstanding memory operands
            sw = sa = None
            for s in range_constexpr(SW):
                if const_expr(s + LA_W < SW):
                    w_q[s + LA_W] = load_w_step(s + LA_W)
                bb, sc = w_q[s]
                if const_expr(s % 2 == 0):
                    sw, sa = sc
                if const_expr(s + LA_A < NA):
                    a_q[s + LA_A] = load_pair(a_rsrc, a_dw, s + LA_A, False)
                a_op = a_q[s]
                a_q[s] = None
                for ni in range_constexpr(NI):
                    acc[ni] = _mfma(bb[ni], a_op, acc[ni], sw, sa, ni % 2, 0, s % 2)
                fx.rocdl.sched_barrier(8)
                w_q[s] = None
            flat = _pin_accumulators(acc)
            valid = l16 < i32_m
            for ni in range_constexpr(NI):
                col = (nb * NI + ni) * 16 + q16 * 4
                buffer_ops.buffer_store(
                    Vec(flat[ni]).bitcast(fx.Int32),
                    slab,
                    ((kz * i32_m + l16) * N + col) * 4,
                    offset_is_bytes=True,
                    mask=valid,
                    cache_modifier=SC1,
                )

        # head -> the reduce-insert's slot: q h, k 16, v 19, index-q 18, index-k 17
        slot_s = (head <= NQ).select(
            head,
            (head == NQ + 1).select(
                fx.Int32(NR),
                (head == NQ + 2).select(fx.Int32(NQ + NKV + 1), fx.Int32(NQ + NKV)),
            ),
        )
        cnt_addr = arg_cnt + fx.Int64(head) * (CNT_STRIDE * 4)
        if wave == 0:
            gemm()
            # every slab store is acknowledged before the ticket is taken
            fx.rocdl.s_waitcnt(vmcnt=0)
        else:
            # the tail's slab-independent loads while wave 0 runs the GEMM, parked in the pair's LDS slot
            def preload(pair):
                pre = tail_pre(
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
                    pair,
                )
                words = [
                    pre[0],
                    pre[1],
                    *[Vec(pre[k])[i] for k in (2, 3, 4) for i in range(2)],
                    *pre[5:],
                ]
                for k in range_constexpr(PRE_WORDS):
                    smem.pre.ptr[(pair * PRE_WORDS + k) * 64 + lane] = fx.Int32(
                        words[k]
                    )
                return pre

            pre0 = preload(wave - 1)
            if const_expr(NWG == TW):
                if wave == NWG - 1:  # pair 7: eight pairs, seven preloading waves
                    preload(NWG - 1)
            if const_expr(USE_TABLE):
                # Wave 1 of the K, V and index-K heads' workgroups builds all e4m3 reciprocals for the head's
                # global scale while wave 0 runs the GEMM. The existing CTA barrier
                # publishes this table before any elected/owning tail can read it. Each call rebuilds it.
                if (wave == 1) & ((head == NQ) | (head == NQ + 1) | (head == NQ + 3)):
                    if const_expr(PRE_SCALES):
                        gs = fx.Int32(pre0[6]).bitcast(fx.Float32)
                    else:  # the head's global scale: K, V, index-K (1.0)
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
        fx.gpu.barrier()
        # Twelve positive producer contributions sum to EPOCH (16). The four producers in K split 0
        # add two; the other eight add one. Only the last can reach the epoch boundary, including i32 wrap.
        # No top-up, owner completion atomic or counter reset is needed.
        if tx == 0:
            inc = (kz == 0).select(fx.Int32(2), fx.Int32(1))
            old0 = _atomic_add(cnt_addr, inc)
            smem.ticket.ptr[0] = (old0 & (EPOCH - 1)) + inc
        fx.gpu.barrier()
        last = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(smem.ticket.ptr[0])))
        # 1-8 rows: wave w takes pair w - 1. 9-16 rows: all eight waves, ``WAVE_PAIR_8`` (V-run first pairs on
        # different SIMDs)
        pair = wave - 1
        if const_expr(NWG == TW):
            pair = fx.Int32(WAVE_PAIR_8[0])
            for w in range_constexpr(1, NWG):
                pair = (wave == w).select(fx.Int32(WAVE_PAIR_8[w]), pair)
        if (last == EPOCH) & (wave >= NWG - TW):
            got = [
                fx.Int32(smem.pre.ptr[(pair * PRE_WORDS + k) * 64 + lane])
                for k in range_constexpr(PRE_WORDS)
            ]
            pres1 = [
                [
                    got[0],
                    got[1],
                    Vec.from_elements(got[2:4], fx.Int32),
                    Vec.from_elements(got[4:6], fx.Int32),
                    Vec.from_elements(got[6:8], fx.Int32),
                    *got[8:],
                ]
            ]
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
                i32_m,
                slot_s,
                [pair],
                pres1,
            )

    @flyc.jit
    def launch_qkv_insert_satomic(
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
        ).launch(grid=(KS * NB, 1, 1), block=(64 * NWG, 1, 1), stream=stream)

    launch_qkv_insert_satomic.kernel_name = name
    launch_qkv_insert_satomic.compile_hints = PRELOAD_HINTS
    return launch_qkv_insert_satomic
