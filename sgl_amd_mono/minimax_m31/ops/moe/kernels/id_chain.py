# SPDX-License-Identifier: Apache-2.0
"""Expert GEMMs whose blocks build their rows from ``topk_ids``, with no sort launch, for 32 and 64 tokens.

``compile_id_gate_final``: the routing sort leaves early on short rows, and at 64 tokens two waves share the shared
expert's epilogue.
``compile_id_down_final``: the down GEMM transposes packed BF16 through LDS. The shared block and tile are (16, 128)
at 32 tokens and (32, 256) at 64."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import buffer_ops
from ...common.device import pk_bf16, swap_xor1
from ...common.launch import PRELOAD_HINTS
from ...common.warm_up import launcher
from .gemm1_a4w4_small import E, H, I
from .shared import _fp4
from .shared import _hold as _hold4
from .shared import _lds_ptr, _load8_cm
from .shared import _mfma as _mfma4
from .shared import _raw, _swiglu, _ubfe8
from .shared_gemm1_a8w8 import _hold as _hold8
from .shared_gemm1_a8w8 import _mfma as _mfma8
from .shared_quant import _e8m0_fp8, _fp8
from .utils import wave_incl_scan_i32

SOURCES = kernel_sources(__name__)

COOP_ROWS_OFF = 12288
COOP_LDS_BYTES = 12288 + (16 + 256) * 4  # 13,376 B


def _swiglu_quant_store_shared_cm(vals, row0, col, l16, q16, tok0, m, qr, ss, q_cm=1):
    y = [
        [
            _swiglu(fx.Float32(vals[ni * 2][v]), fx.Float32(vals[ni * 2 + 1][v]))
            for v in range_constexpr(4)
        ]
        for ni in range_constexpr(2)
    ]
    amax = fx.math.absf(y[0][0])
    for ni in range_constexpr(2):
        for v in range_constexpr(4):
            z = fx.math.absf(y[ni][v])
            amax = (amax > z).select(amax, z)
    for sh in range_constexpr(2):
        z = amax.shuffle_xor(16 << sh, 64)
        amax = (amax > z).select(amax, z)
    e = _e8m0_fp8(amax)
    scale = (e << 23).bitcast(fx.Float32)
    row = row0 + l16
    for ni in range_constexpr(2):
        pk = _fp8(fx.Int32(0), y[ni][0], y[ni][1], scale, False)
        pk = _fp8(pk, y[ni][2], y[ni][3], scale, True)
        off = row * I + col + ni * 16 + q16 * 4
        buffer_ops.buffer_store(pk, qr, off // 4, mask=tok0 < m, cache_modifier=q_cm)
    buffer_ops.buffer_store(
        e.to(fx.Int8),
        ss,
        row * (I // 32) + col // 32,
        offset_is_bytes=True,
        mask=(tok0 < m) & (q16 == 0),
        cache_modifier=q_cm,
    )


def _d4_pack_and_store_lds(
    base, flat_vec, w_rows, row_base_mi, wave, j, l16, q16, row_dw, has_weight=True
):
    odd = (l16 & 1) == 1
    v = Vec(flat_vec)
    if const_expr(has_weight):
        x = [fx.Float32(v[ii]) * w_rows[ii] for ii in range_constexpr(4)]
    else:
        x = [fx.Float32(v[ii]) for ii in range_constexpr(4)]
    s0 = odd.select(x[0], x[2]).bitcast(fx.Int32)
    s1 = odd.select(x[1], x[3]).bitcast(fx.Int32)
    r0_i, r1_i = swap_xor1([s0, s1])
    r0_f, r1_f = r0_i.bitcast(fx.Float32), r1_i.bitcast(fx.Float32)
    lo0 = odd.select(r0_f, x[0])
    hi0 = odd.select(x[2], r0_f)
    lo1 = odd.select(r1_f, x[1])
    hi1 = odd.select(x[3], r1_f)
    pk0 = pk_bf16(lo0, hi0)
    pk1 = pk_bf16(lo1, hi1)
    r_even = q16 * 4 + (l16 & 1) * 2
    swz = ((r_even >> 1) & 3) * 8
    col_dw = (wave * (row_dw // 4) + j * 8 + (l16 >> 1)) ^ swz
    off0 = ((row_base_mi + r_even) * row_dw + col_dw) * 4
    off1 = ((row_base_mi + r_even + 1) * row_dw + col_dw) * 4
    llvm.StoreOp(_raw(pk0), _lds_ptr(base, off0), alignment=4)
    llvm.StoreOp(_raw(pk1), _lds_ptr(base, off1), alignment=4)


@functools.cache
def compile_routed_down_d4(*, pf=3, id_rows=False):
    tn, bm, ni, n_sb, n_nb, row_dw = 256, 16, 4, 2, 24, 128

    @flyc.jit
    def routed_tile(base, rb, A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb = rb // n_nb
        nb_raw = rb % n_nb
        nb = (nb_raw % 8) * 3 + (nb_raw // 8)
        if const_expr(id_rows):
            record = fx.Int32(EIDS[mb])
            blocks = fx.Int32(EIDS[rows // 16])
            fx.rocdl.sched_barrier(0)
            active = mb < blocks
            expert = record & 127
        else:
            nr = fx.Int32(NV[0])
            active = mb * bm < nr
            expert = fx.Int32(EIDS[mb])

        if active:
            ar = buffer_ops.create_buffer_resource(
                A, max_size=False, num_records_bytes=rows * (I // 2)
            )
            sr = buffer_ops.create_buffer_resource(
                AS, max_size=False, num_records_bytes=rows * (I // 32)
            )
            wr = buffer_ops.create_buffer_resource(
                W,
                max_size=False,
                num_records_bytes=H * I // 2,
                base_byte_offset=fx.Int64(expert) * (H * I // 2),
            )
            sw = buffer_ops.create_buffer_resource(
                WS, max_size=False, num_records_bytes=E * H * (I // 32)
            )
            out = buffer_ops.create_buffer_resource(
                OUT, max_size=False, num_records_bytes=m * 4 * H * 2
            )
            ad = ((mb * bm + l16) * (I // 2) + q16 * 16) // 4
            sd = (mb * bm + l16) * (I // 32) // 4
            wd = [
                ((nb * 16 + wave * ni + j) * 6 * 1024 + q16 * 256 + l16 * 16) // 4
                for j in range_constexpr(ni)
            ]
            swd_u = [
                ((expert * (H // 32) + nb * 8 + wave * 2 + jp) * 3) * 64
                + q16 * 16
                + l16
                for jp in range_constexpr(n_sb)
            ]
            q16_8 = q16 * 8
            sa_v4 = Vec(
                buffer_ops.buffer_load(
                    sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=0
                )
            )
            sa_v2 = Vec(
                buffer_ops.buffer_load(
                    sr, sd, vec_width=2, dtype=fx.Int32, soffset_bytes=16
                )
            )
            sa_words = [sa_v4[0], sa_v4[1], sa_v4[2], sa_v4[3], sa_v2[0], sa_v2[1]]
            sb_all = [
                [
                    buffer_ops.buffer_load(
                        sw,
                        swd_u[jp],
                        vec_width=1,
                        dtype=fx.Int32,
                        soffset_bytes=c2 * 256,
                    )
                    for jp in range_constexpr(n_sb)
                ]
                for c2 in range_constexpr(3)
            ]

            def load(k):
                bb = [
                    buffer_ops.buffer_load(
                        wr,
                        wd[j],
                        vec_width=4,
                        dtype=fx.Int32,
                        soffset_bytes=k * 1024,
                        cache_modifier=2,
                    )
                    for j in range_constexpr(ni)
                ]
                aa = buffer_ops.buffer_load(
                    ar, ad, vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64
                )
                return aa, bb, sb_all[k // 2]

            acc = [None] * ni
            ring = [load(k) for k in range_constexpr(pf)]
            for k in range_constexpr(6):
                if const_expr(k + pf < 6):
                    ring.append(load(k + pf))
                aa, bb, sb_u = ring.pop(0)
                sa = _ubfe8(sa_words[k], q16_8)
                for j in range_constexpr(ni):
                    acc[j] = _mfma4(
                        aa, bb[j], acc[j], sa, sb_u[j // 2], (k % 2) * 2 + j % 2
                    )

            if const_expr(id_rows):
                # For id_rows (WT is unsorted topk_weights[m,4]), keep exact FP32 LDS transpose (no indirect WT loads before _hold)
                flat = _hold4([acc[j] for j in range(ni)])
                swz_w = (q16 & 1) * 16
                for j in range_constexpr(ni):
                    v = Vec(flat[j])
                    col_sw = (wave * 64 + j * 16 + l16) ^ swz_w
                    for ii in range_constexpr(4):
                        llvm.StoreOp(
                            _raw(v[ii]),
                            _lds_ptr(base, ((q16 * 4 + ii) * tn + col_sw) * 4),
                        )
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                row, t16 = tx // 16, tx % 16
                packed = fx.Int32(IDS[mb * bm + row])
                token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                pair = (token < m).select(token * 4 + slot, fx.Int32(0))
                weight = fx.Float32(WT[pair])
                swz_r = ((row // 4) & 1) * 16
                for c in range_constexpr(2):
                    col = t16 * 8 + c * 128
                    col_sw = col ^ swz_r
                    v0 = Vec(
                        llvm.load(
                            T.vec(4, T.f32),
                            _lds_ptr(base, (row * tn + col_sw) * 4),
                            alignment=16,
                        )
                    )
                    v1 = Vec(
                        llvm.load(
                            T.vec(4, T.f32),
                            _lds_ptr(base, (row * tn + col_sw + 4) * 4),
                            alignment=16,
                        )
                    )
                    p0, p1 = (
                        Vec((v0 * weight).to(fx.BFloat16).bitcast(fx.Int32)),
                        Vec((v1 * weight).to(fx.BFloat16).bitcast(fx.Int32)),
                    )
                    pk4 = Vec.from_elements([p0[0], p0[1], p1[0], p1[1]], fx.Int32)
                    buffer_ops.buffer_store(
                        pk4,
                        out,
                        ((token * 4 + slot) * H + nb * tn + col) // 2,
                        mask=token < m,
                        cache_modifier=1,
                    )
            else:
                # Sorted WT: 4 contiguous WT loads + DPP-packed BF16-in-LDS
                w_rows = [
                    fx.Float32(WT[mb * bm + q16 * 4 + ii]) for ii in range_constexpr(4)
                ]
                flat = _hold4([acc[j] for j in range(ni)])
                for j in range_constexpr(ni):
                    _d4_pack_and_store_lds(
                        base,
                        flat[j],
                        w_rows,
                        0,
                        wave,
                        j,
                        l16,
                        q16,
                        row_dw,
                        has_weight=True,
                    )
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                row, t16 = tx // 16, tx % 16
                packed = fx.Int32(IDS[mb * bm + row])
                token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                swz_r = ((row >> 1) & 3) * 8
                for c in range_constexpr(2):
                    col_dw = t16 * 4 + c * 64
                    col_sw = col_dw ^ swz_r
                    pk4 = Vec(
                        llvm.load(
                            T.vec(4, T.i32),
                            _lds_ptr(base, (row * row_dw + col_sw) * 4),
                            alignment=16,
                        )
                    )
                    buffer_ops.buffer_store(
                        pk4,
                        out,
                        ((token * 4 + slot) * H + nb * tn + t16 * 8 + c * 128) // 2,
                        mask=token < m,
                        cache_modifier=1,
                    )

    return routed_tile


@functools.cache
def compile_shared_down_d4(*, sh_bm=32, sh_tn=256):
    assert sh_bm in (16, 32, 64) and sh_tn in (128, 256)
    mr, ni = sh_bm // 16, sh_tn // 64
    n_sb = max(1, ni // 2)
    n_nb = H // sh_tn
    row_dw = sh_tn // 2

    @flyc.jit
    def tile(base, bid, A, AS, W, WS, OUT, m):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb = bid // n_nb
        nb_raw = bid % n_nb
        nb = (nb_raw % 8) * (n_nb // 8) + (nb_raw // 8)
        if mb * sh_bm < m:
            ar = buffer_ops.create_buffer_resource(
                A, max_size=False, num_records_bytes=m * I
            )
            sr = buffer_ops.create_buffer_resource(
                AS, max_size=False, num_records_bytes=m * (I // 32)
            )
            wr = buffer_ops.create_buffer_resource(
                W, max_size=False, num_records_bytes=H * I
            )
            sw = buffer_ops.create_buffer_resource(
                WS, max_size=False, num_records_bytes=H * (I // 32)
            )
            out = buffer_ops.create_buffer_resource(
                OUT, max_size=False, num_records_bytes=m * H * 2
            )
            ad = [
                ((mb * sh_bm + mi * 16 + l16) * I + q16 * 16) // 4
                for mi in range_constexpr(mr)
            ]
            sd = [
                (mb * sh_bm + mi * 16 + l16) * (I // 32) // 4
                for mi in range_constexpr(mr)
            ]
            wd = [
                ((nb * (sh_tn // 16) + wave * ni + j) * 6 * 2048 + q16 * 256 + l16 * 16)
                // 4
                for j in range_constexpr(ni)
            ]
            swd_u = [
                ((nb * (sh_tn // 32) + wave * n_sb + jp) * 3) * 64 + q16 * 16 + l16
                for jp in range_constexpr(n_sb)
            ]
            q16_8 = q16 * 8
            sa_v4 = [
                Vec(
                    buffer_ops.buffer_load(
                        sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0
                    )
                )
                for mi in range_constexpr(mr)
            ]
            sa_v2 = [
                Vec(
                    buffer_ops.buffer_load(
                        sr, sd[mi], vec_width=2, dtype=fx.Int32, soffset_bytes=16
                    )
                )
                for mi in range_constexpr(mr)
            ]
            sa_words = [
                [
                    sa_v4[mi][0],
                    sa_v4[mi][1],
                    sa_v4[mi][2],
                    sa_v4[mi][3],
                    sa_v2[mi][0],
                    sa_v2[mi][1],
                ]
                for mi in range_constexpr(mr)
            ]
            sb_all = [
                [
                    buffer_ops.buffer_load(
                        sw,
                        swd_u[jp],
                        vec_width=1,
                        dtype=fx.Int32,
                        soffset_bytes=c2 * 256,
                    )
                    for jp in range_constexpr(n_sb)
                ]
                for c2 in range_constexpr(3)
            ]
            acc = [[None] * ni for _ in range(mr)]
            if const_expr(mr == 1):

                def load1(k_idx):
                    bb = [
                        _load8_cm(wr, wd[j], k_idx * 2048, 256, 1)
                        for j in range_constexpr(ni)
                    ]
                    aa = _load8_cm(ar, ad[0], k_idx * 128, 16, 0)
                    return aa, bb

                ring = [load1(0), load1(1)]
                for k in range_constexpr(6):
                    if const_expr(k + 2 < 6):
                        ring.append(load1(k + 2))
                    aa_m, bb = ring.pop(0)
                    sb_cur = sb_all[k // 2]
                    sa_m = _ubfe8(sa_words[0][k], q16_8)
                    for j in range_constexpr(ni):
                        acc[0][j] = _mfma8(
                            aa_m,
                            bb[j],
                            acc[0][j],
                            sa_m,
                            sb_cur[j // 2],
                            (k % 2) * 2 + j % 2,
                        )
            else:
                for k in range_constexpr(6):
                    sb_cur = sb_all[k // 2]
                    bb = [
                        _load8_cm(wr, wd[j], k * 2048, 256, 1)
                        for j in range_constexpr(ni)
                    ]
                    aa_next = _load8_cm(ar, ad[0], k * 128, 16, 0)
                    for mi in range_constexpr(mr):
                        aa_m = aa_next
                        if const_expr(mi + 1 < mr):
                            aa_next = _load8_cm(ar, ad[mi + 1], k * 128, 16, 0)
                        sa_m = _ubfe8(sa_words[mi][k], q16_8)
                        for j in range_constexpr(ni):
                            acc[mi][j] = _mfma8(
                                aa_m,
                                bb[j],
                                acc[mi][j],
                                sa_m,
                                sb_cur[j // 2],
                                (k % 2) * 2 + j % 2,
                            )
            flat = _hold8([acc[mi][j] for mi in range(mr) for j in range(ni)])
            for mi in range_constexpr(mr):
                for j in range_constexpr(ni):
                    _d4_pack_and_store_lds(
                        base,
                        flat[mi * ni + j],
                        None,
                        mi * 16,
                        wave,
                        j,
                        l16,
                        q16,
                        row_dw,
                        has_weight=False,
                    )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            row, t16 = tx // 16, tx % 16
            swz_r = ((row >> 1) & 3) * 8
            n_c = sh_tn // 128
            for mi in range_constexpr(mr):
                token = mb * sh_bm + mi * 16 + row
                for c in range_constexpr(n_c):
                    col_dw = t16 * 4 + c * 64
                    col_sw = col_dw ^ swz_r
                    pk4 = Vec(
                        llvm.load(
                            T.vec(4, T.i32),
                            _lds_ptr(base, ((mi * 16 + row) * row_dw + col_sw) * 4),
                            alignment=16,
                        )
                    )
                    buffer_ops.buffer_store(
                        pk4,
                        out,
                        (token * H + nb * sh_tn + t16 * 8 + c * 128) // 2,
                        mask=token < m,
                        cache_modifier=1,
                    )

    return tile


# ===========================================================================
# 4. 32 & 64-Row ID-Rows Final (early-exit coop + bpre + par2 + D4 shared Down)
# ===========================================================================
@functools.cache
def compile_shared_gate_id_final(*, sh_bm=32, sh_pf=1, ep_mode="par2"):
    assert sh_bm in (16, 32)
    mr, kt, n_nb, tn = sh_bm // 16, 12, 24, 32

    @flyc.jit
    def tile(base, bid, A, AS, W, WS, Q, S, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        kk = wave
        mb = bid // n_nb
        nb_raw = bid % n_nb
        nb = (nb_raw % 8) * 3 + (nb_raw // 8)
        if mb * sh_bm < m:
            col = nb * tn
            ar = buffer_ops.create_buffer_resource(
                A, max_size=False, num_records_bytes=m * H
            )
            sr = buffer_ops.create_buffer_resource(
                AS, max_size=False, num_records_bytes=m * (H // 32)
            )
            wr = buffer_ops.create_buffer_resource(
                W, max_size=False, num_records_bytes=2 * I * H
            )
            ws = buffer_ops.create_buffer_resource(
                WS, max_size=False, num_records_bytes=I * (H // 16)
            )
            qr = buffer_ops.create_buffer_resource(
                Q, max_size=False, num_records_bytes=m * I
            )
            ss = buffer_ops.create_buffer_resource(
                S, max_size=False, num_records_bytes=m * (I // 32)
            )
            tok = [mb * sh_bm + mi * 16 + l16 for mi in range_constexpr(mr)]
            ad = [
                (tok[mi] * H + kk * (kt * 128) + q16 * 16) // 4
                for mi in range_constexpr(mr)
            ]
            sd = [tok[mi] * (H // 32) // 4 + kk * kt for mi in range_constexpr(mr)]
            wd = [
                [
                    ((col // 16 + ni + gu * 48) * 48 * 2048 + q16 * 256 + l16 * 16) // 4
                    + kk * kt * 512
                    for gu in range_constexpr(2)
                ]
                for ni in range_constexpr(2)
            ]
            swd = [
                ((col // 32 + gu * 24) * 24) * 64 + q16 * 16 + l16 + kk * (kt // 2) * 64
                for gu in range_constexpr(2)
            ]
            q16_8 = q16 * 8

            def load_bb(k_idx):
                return [
                    [
                        _load8_cm(wr, wd[ni][gu], k_idx * 2048, 256, cm=1)
                        for gu in range_constexpr(2)
                    ]
                    for ni in range_constexpr(2)
                ]

            def load_sb(c2):
                return [
                    buffer_ops.buffer_load(
                        ws, swd[gu], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256
                    )
                    for gu in range_constexpr(2)
                ]

            acc = [[[None] * 2 for _ in range(2)] for _ in range(mr)]
            if const_expr(mr == 1 and sh_pf == 2):
                bb0, bb1 = load_bb(0), load_bb(1)
                sb_cur = load_sb(0)
                aa_ring = [
                    _load8_cm(ar, ad[0], 0, 16, cm=0),
                    _load8_cm(ar, ad[0], 128, 16, cm=0),
                ]
                sa_v4 = Vec(
                    buffer_ops.buffer_load(
                        sr, sd[0], vec_width=4, dtype=fx.Int32, soffset_bytes=0
                    )
                )
                for k in range_constexpr(kt):
                    if const_expr(k > 0 and k % 4 == 0):
                        sa_v4 = Vec(
                            buffer_ops.buffer_load(
                                sr,
                                sd[0],
                                vec_width=4,
                                dtype=fx.Int32,
                                soffset_bytes=(k // 4) * 16,
                            )
                        )
                    bb, bb0 = bb0, bb1
                    if const_expr(k + 2 < kt):
                        bb1 = load_bb(k + 2)
                    sb = sb_cur
                    if const_expr(k % 2 == 1 and (k // 2) + 1 < 6):
                        sb_cur = load_sb((k // 2) + 1)
                    if const_expr(k + 2 < kt):
                        aa_ring.append(_load8_cm(ar, ad[0], (k + 2) * 128, 16, cm=0))
                    aa = aa_ring.pop(0)
                    sa = _ubfe8(sa_v4[k % 4], q16_8)
                    for ni in range_constexpr(2):
                        for gu in range_constexpr(2):
                            acc[0][ni][gu] = _mfma8(
                                aa,
                                bb[ni][gu],
                                acc[0][ni][gu],
                                sa,
                                sb[gu],
                                (k % 2) * 2 + ni,
                                True,
                            )
            else:
                bb_cur = load_bb(0)
                aa_next0 = _load8_cm(ar, ad[0], 0, 16, cm=0)
                sb_cur, sb_nxt = load_sb(0), load_sb(1)
                sa_v4 = [
                    Vec(
                        buffer_ops.buffer_load(
                            sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0
                        )
                    )
                    for mi in range_constexpr(mr)
                ]
                for k in range_constexpr(kt):
                    if const_expr(k > 0 and k % 4 == 0):
                        sa_v4 = [
                            Vec(
                                buffer_ops.buffer_load(
                                    sr,
                                    sd[mi],
                                    vec_width=4,
                                    dtype=fx.Int32,
                                    soffset_bytes=(k // 4) * 16,
                                )
                            )
                            for mi in range_constexpr(mr)
                        ]
                    bb = bb_cur
                    if const_expr(k + 1 < kt):
                        bb_cur = load_bb(k + 1)
                    if const_expr(k > 0 and k % 2 == 0):
                        sb_cur = sb_nxt
                        if const_expr((k // 2) + 1 < 6):
                            sb_nxt = load_sb((k // 2) + 1)
                    sb = sb_cur
                    aa_cur = aa_next0
                    for mi in range_constexpr(mr):
                        if const_expr(mi + 1 < mr):
                            aa_step = _load8_cm(ar, ad[mi + 1], k * 128, 16, cm=0)
                        elif const_expr(k + 1 < kt):
                            aa_next0 = _load8_cm(ar, ad[0], (k + 1) * 128, 16, cm=0)
                        sa = _ubfe8(sa_v4[mi][k % 4], q16_8)
                        for ni in range_constexpr(2):
                            for gu in range_constexpr(2):
                                acc[mi][ni][gu] = _mfma8(
                                    aa_cur,
                                    bb[ni][gu],
                                    acc[mi][ni][gu],
                                    sa,
                                    sb[gu],
                                    (k % 2) * 2 + ni,
                                    True,
                                )
                        if const_expr(mi + 1 < mr):
                            aa_cur = aa_step

            flat = _hold8(
                [
                    acc[mi][ni][gu]
                    for mi in range(mr)
                    for ni in range(2)
                    for gu in range(2)
                ]
            )
            if const_expr(mr == 2 and ep_mode == "par2"):
                if kk != 0:
                    s0 = kk - 1
                    for j in range_constexpr(4):
                        llvm.StoreOp(
                            _raw(flat[j]),
                            _lds_ptr(base, ((s0 * 4 + j) * 64 + lane) * 16),
                            alignment=16,
                        )
                if kk != 1:
                    s1 = 3 + (kk < 1).select(kk, kk - 1)
                    for j in range_constexpr(4):
                        llvm.StoreOp(
                            _raw(flat[4 + j]),
                            _lds_ptr(base, ((s1 * 4 + j) * 64 + lane) * 16),
                            alignment=16,
                        )
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                if kk == 0:
                    vals = [Vec(flat[j]) for j in range_constexpr(4)]
                    for k_w in range_constexpr(1, 4):
                        for j in range_constexpr(4):
                            other = Vec(
                                llvm.load(
                                    T.vec(4, T.f32),
                                    _lds_ptr(
                                        base, (((k_w - 1) * 4 + j) * 64 + lane) * 16
                                    ),
                                    alignment=16,
                                )
                            )
                            vals[j] = vals[j] + other
                    _swiglu_quant_store_shared_cm(
                        vals, mb * sh_bm, col, l16, q16, tok[0], m, qr, ss, q_cm=1
                    )
                if kk == 1:
                    vals = []
                    for j in range_constexpr(4):
                        t0 = Vec(
                            llvm.load(
                                T.vec(4, T.f32),
                                _lds_ptr(base, ((3 * 4 + j) * 64 + lane) * 16),
                                alignment=16,
                            )
                        )
                        t1 = Vec(flat[4 + j])
                        t2 = Vec(
                            llvm.load(
                                T.vec(4, T.f32),
                                _lds_ptr(base, ((4 * 4 + j) * 64 + lane) * 16),
                                alignment=16,
                            )
                        )
                        t3 = Vec(
                            llvm.load(
                                T.vec(4, T.f32),
                                _lds_ptr(base, ((5 * 4 + j) * 64 + lane) * 16),
                                alignment=16,
                            )
                        )
                        vals.append(((t0 + t1) + t2) + t3)
                    _swiglu_quant_store_shared_cm(
                        vals, mb * sh_bm + 16, col, l16, q16, tok[1], m, qr, ss, q_cm=1
                    )
            else:
                for mi in range_constexpr(mr):
                    if const_expr(mi > 0):
                        fx.gpu.barrier()
                    if kk != 0:
                        for j in range_constexpr(4):
                            llvm.StoreOp(
                                _raw(flat[mi * 4 + j]),
                                _lds_ptr(base, (((wave - 1) * 4 + j) * 64 + lane) * 16),
                                alignment=16,
                            )
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    if kk == 0:
                        vals = [Vec(flat[mi * 4 + j]) for j in range_constexpr(4)]
                        for k_w in range_constexpr(1, 4):
                            for j in range_constexpr(4):
                                other = Vec(
                                    llvm.load(
                                        T.vec(4, T.f32),
                                        _lds_ptr(
                                            base, (((k_w - 1) * 4 + j) * 64 + lane) * 16
                                        ),
                                        alignment=16,
                                    )
                                )
                                vals[j] = vals[j] + other
                        _swiglu_quant_store_shared_cm(
                            vals,
                            mb * sh_bm + mi * 16,
                            col,
                            l16,
                            q16,
                            tok[mi],
                            m,
                            qr,
                            ss,
                            q_cm=1,
                        )

    return tile


@functools.cache
def compile_routed_gate_id_final():
    n_nb, kt, pf = 24, 12, 3

    @flyc.jit
    def routed_tile(base, rb, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        kk = wave
        mb = rb // n_nb
        nb_raw = rb % n_nb
        nb = (nb_raw % 8) * 3 + (nb_raw // 8)
        n_pairs = m * 4
        ir_ = buffer_ops.create_buffer_resource(
            IDS, max_size=False, num_records_bytes=n_pairs * 4
        )
        v1 = fx.Int32(buffer_ops.buffer_load(ir_, tx, vec_width=1, dtype=fx.Int32))
        p_id = (tx < n_pairs).select(v1, fx.Int32(-1))
        if tx < 128:
            llvm.StoreOp(_raw(fx.Int32(0)), _lds_ptr(base, tx * 4), alignment=4)
        if tx < 16:
            llvm.StoreOp(_raw(m), _lds_ptr(base, COOP_ROWS_OFF + tx * 4), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        slot1 = (p_id >= 0).select(p_id, fx.Int32(128) + tx)
        llvm.AtomicRMWOp(
            llvm.AtomicBinOp.add,
            _lds_ptr(base, slot1 * 4),
            _raw(fx.Int32(1)),
            llvm.AtomicOrdering.monotonic,
            syncscope="workgroup",
            alignment=4,
        )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if wave == 0:
            cc = Vec(llvm.load(T.vec(2, T.i32), _lds_ptr(base, lane * 8), alignment=8))
            b0, b1 = (fx.Int32(cc[0]) + 15) >> 4, (fx.Int32(cc[1]) + 15) >> 4
            end = wave_incl_scan_i32(b0 + b1)
            start = end - b0 - b1
            total = fx.Int32(fx.rocdl.readlane(T.i32, end, fx.Int32(63)))
            has = (mb >= start) & (mb < end)
            mask = fx.Int64(fx.rocdl.ballot(T.i64, has))
            winner = (mask != fx.Int64(0)).select(
                fx.math.cttz(mask).to(fx.Int32), fx.Int32(0)
            )
            second = mb >= start + b0
            local_e = lane * 2 + second.select(fx.Int32(1), fx.Int32(0))
            local_s = second.select(start + b0, start)
            exp0 = fx.Int32(fx.rocdl.readlane(T.i32, local_e, winner))
            org0 = fx.Int32(fx.rocdl.readlane(T.i32, local_s, winner))
            if lane == 0:
                llvm.StoreOp(_raw(exp0), _lds_ptr(base, 1536), alignment=4)
                llvm.StoreOp(_raw((mb - org0) * 16), _lds_ptr(base, 1540), alignment=4)
                llvm.StoreOp(_raw(total), _lds_ptr(base, 1544), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        expert = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1536), alignment=4))
        first = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1540), alignment=4))
        blocks = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1544), alignment=4))

        if (tx == 0) & (nb == 0):
            if mb == 0:
                EIDS[rows // 16] = blocks
            if mb < blocks:
                EIDS[mb] = expert

        if mb < blocks:
            col = nb * 32
            ar = buffer_ops.create_buffer_resource(
                A, max_size=False, num_records_bytes=m * (H // 2)
            )
            sr = buffer_ops.create_buffer_resource(
                AS, max_size=False, num_records_bytes=m * (H // 32)
            )
            wr = buffer_ops.create_buffer_resource(
                W,
                max_size=False,
                num_records_bytes=I * H,
                base_byte_offset=fx.Int64(expert) * (I * H),
            )
            ws = buffer_ops.create_buffer_resource(
                WS, max_size=False, num_records_bytes=E * I * (H // 16)
            )
            qr = buffer_ops.create_buffer_resource(
                Q, max_size=False, num_records_bytes=rows * (I // 2)
            )
            ss = buffer_ops.create_buffer_resource(
                S, max_size=False, num_records_bytes=rows * (I // 32)
            )
            wd = [
                [
                    (((col // 16 + ni) * 2 + gu) * 48 * 1024 + q16 * 256 + l16 * 16)
                    // 4
                    + kk * kt * 256
                    for gu in range_constexpr(2)
                ]
                for ni in range_constexpr(2)
            ]
            swd = [
                ((expert * 48 + col // 16 + ni) * 24) * 64
                + q16 * 16
                + l16
                + kk * (kt // 2) * 64
                for ni in range_constexpr(2)
            ]
            q16_8 = q16 * 8
            bpre = [
                [
                    buffer_ops.buffer_load(
                        wr, wd[ni][gu], vec_width=4, dtype=fx.Int32, cache_modifier=2
                    )
                    for gu in range_constexpr(2)
                ]
                for ni in range_constexpr(2)
            ]
            spre = [
                buffer_ops.buffer_load(ws, swd[ni], vec_width=1, dtype=fx.Int32)
                for ni in range_constexpr(2)
            ]

            match = p_id == expert
            bal = rocdl.ballot(T.i64, _raw(match))
            lo = arith.trunci(T.i32, bal)
            hi = arith.trunci(T.i32, arith.shrui(bal, arith.constant(32, type=T.i64)))
            below = fx.Int32(
                rocdl.mbcnt_hi(T.i32, hi, rocdl.mbcnt_lo(T.i32, lo, _raw(fx.Int32(0))))
            )
            tot_w = fx.Int32(
                fx.rocdl.readlane(
                    T.i32, below + match.select(fx.Int32(1), fx.Int32(0)), fx.Int32(63)
                )
            )
            if lane == 0:
                llvm.StoreOp(_raw(tot_w), _lds_ptr(base, 1552 + wave * 4), alignment=4)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            p0 = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1552), alignment=4))
            p1 = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1556), alignment=4))
            p2 = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1560), alignment=4))
            w_off = (
                (wave > 0).select(p0, fx.Int32(0))
                + (wave > 1).select(p1, fx.Int32(0))
                + (wave > 2).select(p2, fx.Int32(0))
            )
            r_pos = w_off + below - first
            slot2 = (match & (r_pos >= 0) & (r_pos < 16)).select(
                r_pos, fx.Int32(16) + tx
            )
            llvm.StoreOp(
                _raw((tx >> 2) | ((tx & 3) << 24)),
                _lds_ptr(base, COOP_ROWS_OFF + slot2 * 4),
                alignment=4,
            )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            packed = fx.Int32(
                llvm.load(T.i32, _lds_ptr(base, COOP_ROWS_OFF + l16 * 4), alignment=4)
            )

            if (tx < 16) & (nb == 0):
                NV[mb * 16 + tx] = packed
            tok = packed & 0xFFFFFF
            ad = (tok * (H // 2) + kk * (kt * 64) + q16 * 16) // 4
            sd = tok * (H // 32) // 4 + kk * kt
            sa_all = [
                buffer_ops.buffer_load(
                    sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=c4 * 16
                )
                for c4 in range_constexpr(3)
            ]

            def load(k):
                bb = (
                    bpre
                    if k == 0
                    else [
                        [
                            buffer_ops.buffer_load(
                                wr,
                                wd[ni][gu],
                                vec_width=4,
                                dtype=fx.Int32,
                                soffset_bytes=k * 1024,
                                cache_modifier=2,
                            )
                            for gu in range_constexpr(2)
                        ]
                        for ni in range_constexpr(2)
                    ]
                )
                aa = buffer_ops.buffer_load(
                    ar, ad, vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64
                )
                sb = (
                    spre
                    if k == 0
                    else (
                        [
                            buffer_ops.buffer_load(
                                ws,
                                swd[ni],
                                vec_width=1,
                                dtype=fx.Int32,
                                soffset_bytes=(k // 2) * 256,
                            )
                            for ni in range_constexpr(2)
                        ]
                        if k % 2 == 0
                        else None
                    )
                )
                return aa, bb, sb

            acc = [[None] * 2 for _ in range(2)]
            ring = [load(k) for k in range_constexpr(pf)]
            sb_live = None
            for k in range_constexpr(kt):
                if const_expr(k + pf < kt):
                    ring.append(load(k + pf))
                aa, bb, sb = ring.pop(0)
                if const_expr(k % 2 == 0):
                    sb_live = sb
                sa = _ubfe8(Vec(sa_all[k // 4])[k % 4], q16_8)
                for ni in range_constexpr(2):
                    for gu in range_constexpr(2):
                        acc[ni][gu] = _mfma4(
                            aa,
                            bb[ni][gu],
                            acc[ni][gu],
                            sa,
                            sb_live[ni],
                            (k % 2) * 2 + gu,
                            True,
                        )

            flat = _hold4([acc[ni][gu] for ni in range(2) for gu in range(2)])
            if kk != 0:
                for j in range_constexpr(4):
                    llvm.StoreOp(
                        _raw(flat[j]),
                        _lds_ptr(base, (((wave - 1) * 4 + j) * 64 + lane) * 16),
                        alignment=16,
                    )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            if kk == 0:
                vals = [Vec(v) for v in flat]
                for k_w in range_constexpr(1, 4):
                    for j in range_constexpr(4):
                        other = Vec(
                            llvm.load(
                                T.vec(4, T.f32),
                                _lds_ptr(base, (((k_w - 1) * 4 + j) * 64 + lane) * 16),
                                alignment=16,
                            )
                        )
                        vals[j] = vals[j] + other
                y = [
                    [
                        _swiglu(
                            fx.Float32(vals[ni * 2][v]), fx.Float32(vals[ni * 2 + 1][v])
                        )
                        for v in range_constexpr(4)
                    ]
                    for ni in range_constexpr(2)
                ]
                amax = fx.math.absf(y[0][0])
                for ni in range_constexpr(2):
                    for v in range_constexpr(4):
                        z = fx.math.absf(y[ni][v])
                        amax = (amax > z).select(amax, z)
                for sh in range_constexpr(2):
                    z = amax.shuffle_xor(16 << sh, 64)
                    amax = (amax > z).select(amax, z)
                e = (amax.bitcast(fx.Int32) - fx.Int32(0xE00000)) >> 23
                e = (e > 1).select(e, fx.Int32(1))
                scale = (e << 23).bitcast(fx.Float32)
                row = mb * 16 + l16
                for ni in range_constexpr(2):
                    pk = _fp4(fx.Int32(0), y[ni][0], y[ni][1], scale, 0)
                    pk = _fp4(pk, y[ni][2], y[ni][3], scale, 1)
                    off = row * (I // 2) + col // 2 + ni * 8 + q16 * 2
                    buffer_ops.buffer_store(
                        pk.to(fx.Int16),
                        qr,
                        off,
                        offset_is_bytes=True,
                        mask=tok < m,
                        cache_modifier=1,
                    )
                buffer_ops.buffer_store(
                    e.to(fx.Int8),
                    ss,
                    row * (I // 32) + col // 32,
                    offset_is_bytes=True,
                    mask=(tok < m) & (q16 == 0),
                    cache_modifier=1,
                )

    return routed_tile


@functools.cache
@launcher
def compile_id_gate_final(*, sh_bm=32, sh_pf=1, ep_mode="par2"):
    keyed = key_tuple(locals(), SOURCES)
    bm = 16
    s_lds = 24576 if (sh_bm == 32 and ep_mode == "par2") else 12288
    lds = max(COOP_LDS_BYTES, s_lds)
    sh_tile = compile_shared_gate_id_final(sh_bm=sh_bm, sh_pf=sh_pf, ep_mode=ep_mode)
    routed_tile = compile_routed_gate_id_final()
    name = f"neon_id_g1_final_sh{sh_bm}_p{sh_pf}_{ep_mode}"

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        A: fx.Tensor,
        AS: fx.Tensor,
        W: fx.Tensor,
        WS: fx.Tensor,
        Q: fx.Tensor,
        S: fx.Tensor,
        IDS: fx.Tensor,
        EIDS: fx.Tensor,
        NV: fx.Tensor,
        A8: fx.Tensor,
        AS8: fx.Tensor,
        W8: fx.Tensor,
        WS8: fx.Tensor,
        Q8: fx.Tensor,
        S8: fx.Tensor,
        m: fx.Int32,
        rows: fx.Int32,
        nsh: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        if bid < nsh:
            sh_tile(base, bid, A8, AS8, W8, WS8, Q8, S8, m, m)
        if bid >= nsh:
            routed_tile(base, bid - nsh, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows)

    @flyc.jit
    def launch_fn(
        A: fx.Tensor,
        AS: fx.Tensor,
        W: fx.Tensor,
        WS: fx.Tensor,
        Q: fx.Tensor,
        S: fx.Tensor,
        IDS: fx.Tensor,
        EIDS: fx.Tensor,
        NV: fx.Tensor,
        A8: fx.Tensor,
        AS8: fx.Tensor,
        W8: fx.Tensor,
        WS8: fx.Tensor,
        Q8: fx.Tensor,
        S8: fx.Tensor,
        m: fx.Int32,
        rows: fx.Int32,
        nsh: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            A, AS, W, WS, Q, S, IDS, EIDS, NV, A8, AS8, W8, WS8, Q8, S8, m, rows, nsh
        ).launch(grid=(rows // bm * 24 + nsh, 1, 1), block=(256, 1, 1), stream=stream)

    launch_fn.kernel_name = name
    launch_fn.compile_hints = PRELOAD_HINTS
    return launch_fn


@functools.cache
@launcher
def compile_id_down_final(*, sh_bm=32, sh_tn=256, pf=3):
    keyed = key_tuple(locals(), SOURCES)
    bm = 16
    lds = max(
        16 * 256 * 4, sh_bm * sh_tn * 2
    )  # 16 KiB (routed FP32 LDS + 1-barrier BF16 shared LDS)
    sh_tile = compile_shared_down_d4(sh_bm=sh_bm, sh_tn=sh_tn)
    routed_tile = compile_routed_down_d4(pf=pf, id_rows=True)
    name = f"neon_id_d4_final_sh{sh_bm}_tn{sh_tn}_pf{pf}"

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        A: fx.Tensor,
        AS: fx.Tensor,
        W: fx.Tensor,
        WS: fx.Tensor,
        OUT: fx.Tensor,
        IDS: fx.Tensor,
        WT: fx.Tensor,
        EIDS: fx.Tensor,
        NV: fx.Tensor,
        A8: fx.Tensor,
        AS8: fx.Tensor,
        W8: fx.Tensor,
        WS8: fx.Tensor,
        OUT8: fx.Tensor,
        m: fx.Int32,
        rows: fx.Int32,
        nsh: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        if bid < nsh:
            sh_tile(base, bid, A8, AS8, W8, WS8, OUT8, m)
        if bid >= nsh:
            routed_tile(base, bid - nsh, A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m, rows)

    @flyc.jit
    def launch_fn(
        A: fx.Tensor,
        AS: fx.Tensor,
        W: fx.Tensor,
        WS: fx.Tensor,
        OUT: fx.Tensor,
        IDS: fx.Tensor,
        WT: fx.Tensor,
        EIDS: fx.Tensor,
        NV: fx.Tensor,
        A8: fx.Tensor,
        AS8: fx.Tensor,
        W8: fx.Tensor,
        WS8: fx.Tensor,
        OUT8: fx.Tensor,
        m: fx.Int32,
        rows: fx.Int32,
        nsh: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            A, AS, W, WS, OUT, IDS, WT, EIDS, NV, A8, AS8, W8, WS8, OUT8, m, rows, nsh
        ).launch(grid=(rows // bm * 24 + nsh, 1, 1), block=(256, 1, 1), stream=stream)

    launch_fn.kernel_name = name
    launch_fn.compile_hints = PRELOAD_HINTS
    return launch_fn
