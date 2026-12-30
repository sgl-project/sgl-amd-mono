# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/attention/nvfp4_sparse_prefill_gqa16_d128_p128_top16/f16mfma_gqa16_d128_p128_top16_tq3_dsplit.py
"""Four-query sparse prefill on NVFP4 pages.

Each workgroup shares converted queries in LDS and walks the union of
the selected pages once. Four waves split the keys and combine their
outputs in wave order, one half of the head dimension at a time.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common.device import _global_i32_ptr, _maxf_nn, pk_bf16
from .prefill_flydsl_utils import (
    LAZY_LOG2,
    _dequant_f16,
    _load_page,
    _mfma_f16,
    _page_offsets,
    _pk_f16,
    _q_f16,
    _store_out,
    _xlane4,
)
from .shared import _exp2

SOURCES = kernel_sources(__name__)

BLK = 128  # tokens per page (one sparse block)
D = 128
HG = 16  # query heads per KV head = the MFMA N dimension
NW = 4  # waves per workgroup; wave w owns keys [KPW w, KPW w + KPW) of every page
KPW = BLK // NW
TOK_PER_WG = 4  # query tokens per workgroup
TOPK = 16  # selected pages per token
NDT = D // 16  # d-tiles of O^T
NKS = D // 32  # k-steps of S^T
RAW = 2 * 4 + 1 + 8 + 2  # NVFP4 dwords a lane loads per page
Q_ROW = D * 2 // 16 + 1  # 16 B LDS tiles per (token, head) row of Q^T, padded by one
M_FLOOR = -8.0e37


def compile_prefill(*, pack: bool):
    """Use FP16 matrix inputs, FP32 accumulation and lazy softmax rescaling."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    tpr = 2  # Four tokens times half of D.
    wpe = 2
    name = "m31_nvfp4_prefill_tq4" + ("_pack" if pack else "")

    @fx.struct
    class Shared:
        # 16 B tiles: Q^T during the page loop, then the partial O per (wave, token of the round, d-tile, lane);
        # (max, sum) per (wave, token, lane)
        o: fx.Array[fx.Int32, NW * tpr * NDT * 64 * 4, 16]
        ml: fx.Array[fx.Float32, NW * TOK_PER_WG * 2 * 64]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        arg_q: fx.Int64,  # [T, H, 128] bf16
        arg_cache: fx.Int64,  # [pages, 2 Hkv, 128, 72] uint8
        arg_topk: fx.Int64,  # [Hkv, T, 16] int32 logical blocks, -1 = none
        arg_bt: fx.Int64,  # [reqs, stride] int32
        arg_req: fx.Int64,  # [T] int32
        arg_pos: fx.Int64,  # [T] int32
        arg_out: fx.Int64,  # [T, H, 128] bf16
        arg_pack: fx.Int64,  # pack: [T, H * 132] uint8 packed rows (else unused)
        i32_T: fx.Int32,
        i32_H: fx.Int32,
        i32_hkv: fx.Int32,
        i32_topk_hs: fx.Int32,  # topk stride over KV heads (elements)
        i32_bt_s: fx.Int32,
        i32_page_byte: fx.Int32,  # cache page stride (bytes)
        f32_c: fx.Float32,  # sm_scale * log2(e)
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        raw_bidx, kvh = fx.block_idx.x, fx.block_idx.y
        n_wg = (i32_T + fx.Int32(TOK_PER_WG - 1)) // fx.Int32(TOK_PER_WG)
        per_xcd = (n_wg + fx.Int32(7)) // fx.Int32(8)
        bidx = (raw_bidx % fx.Int32(8)) * per_xcd + (raw_bidx // fx.Int32(8))
        lane = tx % 64
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        n, g = lane % 16, lane // 16
        topk = _global_i32_ptr(arg_topk)
        bt = _global_i32_ptr(arg_bt)
        req_p = _global_i32_ptr(arg_req)
        pos_p = _global_i32_ptr(arg_pos)
        c = f32_c
        neg_inf = fx.Float32(float("-inf"))
        topk_base = kvh * i32_topk_hs

        lds = fx.logical_divide(
            fx.make_view(
                fx.recast_iter(fx.Int32, smem.o.ptr),
                fx.make_layout(NW * tpr * NDT * 64 * 4, 1),
            ),
            fx.make_layout(4, 1),
        )
        lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        qr = bo.create_buffer_resource_from_addr(
            arg_q, num_records_bytes=fx.Int64(i32_T) * fx.Int64(i32_H) * (D * 2)
        )
        # every independent prologue load goes before the Q staging writes; the values are used below in serial order
        pre_tc, pre_pos, pre_req = [], [], []
        for t in range_constexpr(TOK_PER_WG):
            tok_t = bidx * TOK_PER_WG + t
            tc_t = (tok_t < i32_T).select(tok_t, fx.Int32(0))
            pre_tc.append(tc_t)
            pre_pos.append(fx.Int32(pos_p[tc_t]))
            pre_req.append(fx.Int32(req_p[tc_t]))
        # lane = (token lane // 16, slot lane % 16): the page it selected (-1: none)
        lane_tok = bidx * TOK_PER_WG + lane // TOPK
        lane_tok_ok = lane_tok < i32_T
        lane_tok_clamped = lane_tok_ok.select(lane_tok, fx.Int32(0))
        pre_blk = fx.Int32(topk[topk_base + lane_tok_clamped * TOPK + lane % TOPK])
        pre_lane_req = fx.Int32(req_p[lane_tok_clamped])
        # Q^T is staged through LDS as fp16, thread (token, head, quarter) stages 64 B
        tq, hq, qq = tx // 64, (tx // 4) % HG, tx % 4
        tok_q = bidx * TOK_PER_WG + tq
        tok_q = (tok_q < i32_T).select(tok_q, fx.Int32(0))
        q_src = (tok_q * i32_H + kvh * HG + hq) * (D // 2) + qq * 16
        pre_q4 = [
            bo.buffer_load(qr, q_src + 4 * i, vec_width=4, dtype=fx.Int32)
            for i in range_constexpr(4)
        ]
        # dependent page-table gathers (need the pos / req / topk values)
        pre_diag = [
            fx.Int32(bt[pre_req[t] * i32_bt_s + pre_pos[t] // BLK])
            for t in range_constexpr(TOK_PER_WG)
        ]
        lane_blk_ok = lane_tok_ok & (pre_blk >= 0)
        pre_lane_page = fx.Int32(
            bt[pre_lane_req * i32_bt_s + lane_blk_ok.select(pre_blk, fx.Int32(0))]
        )
        for i in range_constexpr(4):
            r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
            r.store(_q_f16(pre_q4[i]))
            q_tile = (tq * HG + hq) * Q_ROW + qq * 4 + i
            fx.copy(lds_atom, r, fx.slice(lds, (None, q_tile)))

        def q_lds(t):
            """Token t's Q^T from LDS: k-step ks's B operand (dims 32 g + 8 ks.. of head n)."""
            out = []
            for ks in range_constexpr(NKS):
                r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                q_tile = (t * HG + n) * Q_ROW + g * 4 + ks
                fx.copy(lds_atom, fx.slice(lds, (None, q_tile)), r)
                out.append(Vec(r.load()))
            return out

        # per token: its own block's page, the causal limit on this wave's key offsets
        diag, lim = [], []
        for t in range_constexpr(TOK_PER_WG):
            pos = fx.Int32(fx.rocdl.readfirstlane(T.i32, pre_pos[t]))
            diag.append(fx.Int32(fx.rocdl.readfirstlane(T.i32, pre_diag[t])))
            lim.append(pos % BLK - w * KPW)

        offs = _page_offsets(i32_hkv, kvh, w, n, g)

        def load_page(page):
            return _load_page(page, arg_cache, i32_page_byte, *offs)

        lane_page = lane_blk_ok.select(pre_lane_page, fx.Int32(-1))
        # the union's first page is the lowest valid lane's: load it before the dedup, which runs under its latency
        valid = fx.Int64(fx.rocdl.ballot(T.i64, lane_page >= 0))
        first = (valid != fx.Int64(0)).select(
            fx.Int32(fx.math.cttz(valid).to(fx.Int32)), fx.Int32(0)
        )

        def page_at(mask):
            """Page of the lowest union lane left in ``mask`` (the first page again when it is empty)."""
            idx = (mask != fx.Int64(0)).select(
                fx.Int32(fx.math.cttz(mask).to(fx.Int32)), first
            )
            pg = fx.Int32(fx.rocdl.readlane(T.i32, lane_page, idx))
            return (pg >= 0).select(pg, fx.Int32(0))

        # the lowest valid lane is always a first occurrence; its page is carried in the loop state
        page0 = page_at(valid)
        raw0 = load_page(page0)
        fx.rocdl.sched_barrier(0)
        umask = valid

        zero4 = Vec.filled(4, 0.0, fx.Float32)
        # page offset of S^T tile st, row 4 g + e within this wave's 32 keys
        key_off = [
            8 * g + 4 * st + e for st in range_constexpr(2) for e in range_constexpr(4)
        ]
        fx.gpu.barrier()  # Q^T staged
        # carry the current page with its prefetched bytes; removing every matching lane in the loop keeps the
        # first-occurrence order without a dedup pass before the first page
        # A finite initial maximum avoids NaNs for rows with no visible key.
        m_init = fx.Float32(M_FLOOR)
        init = [umask, page0]
        init += [m_init for _ in range_constexpr(TOK_PER_WG)] + [
            fx.Float32(0.0) for _ in range_constexpr(TOK_PER_WG)
        ]
        init += [zero4 for _ in range_constexpr(TOK_PER_WG * NDT)]
        init += raw0
        n_st = 2 + 2 * TOK_PER_WG + TOK_PER_WG * NDT
        results = init
        rem_test = umask
        while rem_test != fx.Int64(0):
            st_ = results
            rem = fx.Int64(st_[0])
            page = fx.Int32(st_[1])
            m = [fx.Float32(st_[2 + t]) for t in range_constexpr(TOK_PER_WG)]
            l_run = [
                fx.Float32(st_[2 + TOK_PER_WG + t]) for t in range_constexpr(TOK_PER_WG)
            ]
            o = [
                [
                    Vec(st_[2 + 2 * TOK_PER_WG + t * NDT + dt])
                    for dt in range_constexpr(NDT)
                ]
                for t in range_constexpr(TOK_PER_WG)
            ]
            raw = [fx.Int32(st_[n_st + i]) for i in range_constexpr(RAW)]
            hits = fx.Int64(fx.rocdl.ballot(T.i64, lane_page == page))
            rem = rem & ~hits
            page_next = page_at(rem)
            raw_next = load_page(page_next)
            kf, vf = _dequant_f16(raw)
            for t in range_constexpr(TOK_PER_WG):
                m_t, l_t, o_t = m[t], l_run[t], o[t]
                if (hits.shrui(fx.Int64(TOPK * t)) & fx.Int64(0xFFFF)) != fx.Int64(0):
                    qf = q_lds(t)
                    a = []
                    for st in range_constexpr(2):
                        acc = zero4
                        for ks in range_constexpr(NKS):
                            acc = _mfma_f16(kf[st][ks], qf[ks], acc)
                        a += [acc[e] for e in range_constexpr(4)]
                    if page == diag[t]:
                        a = [
                            (key_off[i] <= lim[t]).select(a[i], neg_inf)
                            for i in range_constexpr(8)
                        ]
                    mx = a[0]
                    for i in range_constexpr(1, 8):
                        mx = _maxf_nn(mx, a[i])
                    m_new = m_t
                    if fx.Int64(
                        fx.rocdl.ballot(T.i64, mx * c > m_t + fx.Float32(LAZY_LOG2))
                    ) != fx.Int64(0):
                        mc = _xlane4(mx, _maxf_nn) * c
                        m_new = (mc > m_t + fx.Float32(LAZY_LOG2)).select(mc, m_t)
                        alpha = _exp2(m_t - m_new)
                        av = Vec.filled(4, alpha, fx.Float32)
                        o_t = [x * av for x in o_t]
                        l_t = l_t * alpha
                    p = [_exp2(fx.math.fma(x, c, -m_new)) for x in a]
                    ps = p[0]
                    for i in range_constexpr(1, 8):
                        ps = ps + p[i]
                    l_t = l_t + ps
                    pf = Vec.from_elements(
                        [_pk_f16(p[2 * j], p[2 * j + 1]) for j in range_constexpr(4)],
                        fx.Int32,
                    )
                    o_t = [
                        _mfma_f16(vf[dt], pf, o_t[dt]) for dt in range_constexpr(NDT)
                    ]
                    m_t = m_new
                m[t], l_run[t], o[t] = m_t, l_t, o_t
            state = (
                [rem, page_next]
                + m
                + l_run
                + [x for output_tile in o for x in output_tile]
                + raw_next
            )
            results = [fx.as_ir_value(x) for x in state]
            rem_test = rem

        # the 64 KiB partial tile serves twice, once per half of D; each wave finalizes its own query
        ml = smem.ml.ptr
        for t in range_constexpr(TOK_PER_WG):
            ml[((w * TOK_PER_WG + t) * 2) * 64 + lane] = fx.Float32(results[2 + t])
            ml[((w * TOK_PER_WG + t) * 2 + 1) * 64 + lane] = fx.Float32(
                results[2 + TOK_PER_WG + t]
            )
        fx.gpu.barrier()  # ML ready and every wave past its Q reads
        t = w
        ms = [
            fx.Float32(ml[((ww * TOK_PER_WG + t) * 2) * 64 + lane])
            for ww in range_constexpr(NW)
        ]
        big = ms[0]
        for ww in range_constexpr(1, NW):
            big = _maxf_nn(big, ms[ww])
        big = (big == neg_inf).select(fx.Float32(0.0), big)
        wt = [fx.Float32(fx.math.exp2(ms[ww] - big)) for ww in range_constexpr(NW)]
        l_tot = fx.Float32(0.0)
        for ww in range_constexpr(NW):
            l_w = ml[((ww * TOK_PER_WG + t) * 2 + 1) * 64 + lane]
            l_tot = l_tot + fx.Float32(l_w) * wt[ww]
        l_tot = _xlane4(l_tot, lambda a, b: a + b)
        inv = (l_tot > fx.Float32(0.0)).select(fx.Float32(1.0) / l_tot, fx.Float32(0.0))
        acc = [zero4 for _ in range_constexpr(NDT)]
        for rnd in range_constexpr(2):
            for tt in range_constexpr(TOK_PER_WG):
                for dd in range_constexpr(NDT // 2):
                    dt = rnd * (NDT // 2) + dd
                    r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    ri = 2 + 2 * TOK_PER_WG + tt * NDT + dt
                    r.store(Vec(results[ri]).bitcast(fx.Int32))
                    fx.copy(
                        lds_atom,
                        r,
                        fx.slice(
                            lds,
                            (
                                None,
                                ((w * TOK_PER_WG + tt) * (NDT // 2) + dd) * 64 + lane,
                            ),
                        ),
                    )
            fx.gpu.barrier()
            for ww in range_constexpr(NW):
                wv = Vec.filled(4, wt[ww], fx.Float32)
                for dd in range_constexpr(NDT // 2):
                    dt = rnd * (NDT // 2) + dd
                    r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    o_tile = ((ww * TOK_PER_WG + t) * (NDT // 2) + dd) * 64 + lane
                    fx.copy(lds_atom, fx.slice(lds, (None, o_tile)), r)
                    acc[dt] = acc[dt] + Vec(r.load()).bitcast(fx.Float32) * wv
            if const_expr(rnd == 0):
                fx.gpu.barrier()  # all reads complete before overwriting the tile
        # lane (n, g) holds dims 8 (4 g + e) + dt of head n: dims [32 g, 32 g + 32) in order
        tok = bidx * TOK_PER_WG + t
        words = [
            [
                pk_bf16(acc[2 * j][e] * inv, acc[2 * j + 1][e] * inv)
                for j in range_constexpr(4)
            ]
            for e in range_constexpr(4)
        ]
        _store_out(words, tok, kvh, n, g, i32_T, i32_H, arg_out, arg_pack, pack)

    @flyc.jit
    def launch_f16mfma_tq4_dsplit(
        arg_q: fx.Int64,
        arg_cache: fx.Int64,
        arg_topk: fx.Int64,
        arg_bt: fx.Int64,
        arg_req: fx.Int64,
        arg_pos: fx.Int64,
        arg_out: fx.Int64,
        arg_pack: fx.Int64,
        i32_T: fx.Int32,
        i32_H: fx.Int32,
        i32_hkv: fx.Int32,
        i32_topk_hs: fx.Int32,
        i32_bt_s: fx.Int32,
        i32_page_b: fx.Int32,
        f32_c: fx.Float32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_q,
            arg_cache,
            arg_topk,
            arg_bt,
            arg_req,
            arg_pos,
            arg_out,
            arg_pack,
            i32_T,
            i32_H,
            i32_hkv,
            i32_topk_hs,
            i32_bt_s,
            i32_page_b,
            f32_c,
            # rounds 2: two workgroups per CU (256 registers, 72 KB of LDS)
            value_attrs={
                "rocdl.waves_per_eu": wpe,
                "rocdl.flat_work_group_size": "256,256",
            },
        ).launch(
            grid=(
                (((i32_T + TOK_PER_WG - 1) // TOK_PER_WG + 7) // 8) * 8,
                i32_hkv,
                1,
            ),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    launch_f16mfma_tq4_dsplit.kernel_name = name
    return launch_f16mfma_tq4_dsplit
