# SPDX-License-Identifier: Apache-2.0
"""TP reduction, Gemma residual RMSNorm and MXFP8 output.

All ranks contribute INT8 blocks to the reducer. If the reducer owns the
residual it returns lossless MXFP8 codes and scales. Capture layers need
the full residual on every rank, so they exchange BF16 before quantizing.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common.device import (
    _codes,
    _e8m0,
    _set_fp16_ovfl,
    bf16x8,
    pk_bf16,
    rsqrt_rn,
    seq_sum_sq,
    swap_xor1,
    wave_sum_lane63,
    xcd_grid,
    xcd_row,
)
from ...common.h6144_layout import H, _code_off, _scale_off
from ...common.launch import PRELOAD_HINTS
from ...norm.kernels.add_mxfp8 import NT as CODE_NT
from ...norm.kernels.add_mxfp8 import _block_sum
from .reduce_residual_common import (
    MAX_Q,
    MAX_ROWS,
    RED_OFF,
    SYS,
    WORLD,
    arrive,
    publish,
    wait_pullers,
    wait_reduced,
)
from .reduce_residual_int8_b32 import (
    int8_b32_fetch_wave,
    int8_b32_store,
    norm_quant_rows,
    sum4_int8_to_f32,
)
from .reduce_residual_mxfp8 import (
    SLOTS,
    STG_OFF,
    arrive_wave,
    local_sum,
    publish_wave,
    wait_pullers_wave,
    wait_reduced_wave,
)
from .reduce_residual_register import RED_OFF as REG_RED_OFF
from .reduce_residual_register import STG_OFF as REG_STG_OFF
from .reduce_residual_register import (
    register_arrive,
    register_publish,
    register_wait_pullers,
    register_wait_reduced,
)
from .reduce_residual_stream import MAX_ROWS as STM_MAX_ROWS
from .reduce_residual_stream import RED as STM_RED
from .reduce_residual_stream import RED_OFF as STM_RED_OFF
from .reduce_residual_stream import STG_OFF as STM_STG_OFF
from .shared import sel4, sub_rows

SOURCES = kernel_sources(__name__)

NW = 8
NT = 64 * NW
ROWB = H * 2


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
                    _block_sum([part_arr[n] for n in range_constexpr(NW)]),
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
