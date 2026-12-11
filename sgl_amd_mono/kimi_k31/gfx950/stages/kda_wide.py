# SPDX-License-Identifier: Apache-2.0
"""KDA verify at wide rows: one task a (request, head), on the ReplaySSM ring.

The math, rounding and argument conventions of Kimi-K3's K1 KDA tasks
(sgl-project/sgl-amd-mono#13: conv + SiLU, f_b gate MFMA with the lower bound, q / k
l2norm, the gated delta-rule recurrence, gated RMSNorm), but K1 splits a head
into 8 tasks of 16 state rows and each recomputes the head's conv, gate and
l2norm, then exchanges partial norms. Here one CTA holds the whole head:

conv    thread < 384 owns channel (part, d) of the head: the carried window (the
        conv state, read only), the L new inputs (polled from the in_proj pairs),
        each token's window to SGLang's ``intermediate_conv_window``, ring k / v.
gates   f_a and beta polled once; wave w's MFMA gives gate rows 16 w .. for the
        L tokens (log-space gate to the ring, decay to LDS); q / k l2norm.
recur   thread -> 32 / KPT state rows x KPT K columns (a row's dot over 128 / KPT
        lanes): the 128 x 128 committed state in registers (ring: read only).
norm    wave j = token j: the head's 128 outputs, gated RMSNorm -> core_out.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    bf2_f32,
    bf16_pair,
    butterfly,
    hw_exp2,
    hw_rsq,
    ld_i32,
    mfma_bf16,
    rsrc,
    uniform,
)
from sgl_amd_mono.common.plan import BLOCKS, THREADS, WAVES, first_task
from sgl_amd_mono.kimi_k3.gfx950.attention.kda import (
    BETA_0,
    CONV_W,
    FA_0,
    G2_0,
    NPROJ,
    ld_bf,
    ld_f32,
    sigmoid,
)
from sgl_amd_mono.kimi_k3.gfx950.stages.dims import HD, LOG2E, NH, PROJ


def bf16r(v):
    return fx.Float32(fx.Float32(v).to(fx.BFloat16))


def f32_of(w):
    return w.bitcast(fx.Float32)


KPT = 32  # K columns a thread holds in the recurrence (4, 8, 16 or 32)


def _split(kpt):
    """(lanes a state row, rows a thread) for ``kpt`` K columns a thread."""
    lpr = HD // kpt
    return lpr, HD * HD // (THREADS * kpt)


def lds_floats(L):
    """f32 words of LDS a task uses: fa, q|k, decay, v, o (L x 128 each, q|k 2x), beta,
    plus the previous ring snapshot (k, decay, v, beta) for overlapped cross-step lazy-fold."""
    return 9 * L * HD + 32


HEAD_WORDS = (16, HD * HD // THREADS)  # i32 words of f_b, f32 words of state: ``head_issue``'s vectors


def head_issue(a, req, h, tid, kpt=KPT):
    """``kda_head``'s two large inputs that need no hand-off (ring builds with an f32 state, which the
    launch only reads), as it loads them: the thread's f_b rows (16 i32) and its 32 / KPT x KPT words of the
    state, each as one vector. A CTA that runs another task before its head issues them ahead of that task,
    so the head does not start on 96 KB of loads."""
    lane, wave = tid % 64, tid // 64
    acc_idx = uniform(ld_i32(a["num_acc"], req)) - 1
    slot0 = uniform(ld_i32(a["st_idx"], req * a["st_stride"] + acc_idx))
    fr = h * HD + wave * 16 + lane % 16
    fbw = (fr * HD + (lane // 16) * 32) // 2
    fb = []
    for q in range(4):
        v = fx.Vector(
            bo.buffer_load(rsrc(a["w_fb"]), fbw + 4 * q, vec_width=4, dtype=T.i32)
        )
        fb += [v[e] for e in range(4)]
    lpr, rpt = _split(kpt)
    grp = tid // lpr
    lt = tid % lpr
    base0 = rsrc(a["rstate"] + fx.Int64(fx.max(slot0, 0)) * fx.Int64(a["rs_seq"]) * 4)
    st = []
    for i in range(rpt):
        for q in range(kpt // 4):
            # Striped coalesced vec4 layout: consecutive lanes access contiguous 16B chunks (64B/128B sectors).
            idx = (h * HD + grp * rpt + i) * HD + q * (lpr * 4) + lt * 4
            v = fx.Vector(bo.buffer_load(base0, idx, vec_width=4, dtype=T.f32))
            st += [v[e] for e in range(4)]
    return (
        fx.Vector.from_elements(fb, fx.Int32),
        fx.Vector.from_elements(st, fx.Float32),
    )


@flyc.jit
def kda_head(c, req, h, lds, kpt=KPT, pre=None):
    """One (request, head) task; ``lds`` = ``lds_floats(L)`` f32 words. ``pre``: ``head_issue``'s two
    vectors of this (request, head), issued already."""
    L, tid = c["L"], c["tid"]
    state_bf16 = c["state_bf16"]
    ring = c["ring"]
    lane, wave = tid % 64, tid // 64
    a = c["args"]
    fa_l = lds
    qkl = lds + L * HD
    decay = lds + 3 * L * HD
    vloc = lds + 4 * L * HD
    ol = lds + 5 * L * HD
    beta = lds + 6 * L * HD
    # Dedicated prev-ring LDS slice so conv/gates/l2norm overlap the HBM state load
    # before the cross-step lazy-fold recurrence touches ``st``.
    qkl_p = lds + 6 * L * HD + 16
    decay_p = lds + 7 * L * HD + 16
    vloc_p = lds + 8 * L * HD + 16
    beta_p = lds + 9 * L * HD + 16
    acc_idx = uniform(ld_i32(a["num_acc"], req)) - 1
    st_idx, st_stride = a["st_idx"], a["st_stride"]
    if const_expr(ring):
        slot_c = uniform(ld_i32(st_idx, req * st_stride))
        slot0 = uniform(ld_i32(st_idx, req * st_stride + acc_idx))
        ring_k = rsrc(
            a["ring_k"] + fx.Int64(fx.max(slot_c, 0)) * fx.Int64(a["rk_seq"]) * 2
        )
        ring_v = rsrc(
            a["ring_v"] + fx.Int64(fx.max(slot_c, 0)) * fx.Int64(a["rv_seq"]) * 2
        )
        ring_g = rsrc(
            a["ring_g"] + fx.Int64(fx.max(slot_c, 0)) * fx.Int64(a["rg_seq"]) * 4
        )
        ring_b = rsrc(
            a["ring_b"] + fx.Int64(fx.max(slot_c, 0)) * fx.Int64(a["rb_seq"]) * 4
        )
        ring_len = a["ring_len"]
    else:
        slot_c = uniform(ld_i32(a["init_slot"], req))
        slot0 = slot_c
        ring_k = ring_v = ring_g = ring_b = ring_len = None
    live0 = slot0 >= 0
    has_c = slot_c >= 0

    # inputs that need no hand-off, issued first: f_b rows, constants, the state
    fr = h * HD + wave * 16 + lane % 16
    fbw = (fr * HD + (lane // 16) * 32) // 2
    assert pre is None or (ring and not state_bf16)
    if const_expr(pre is None):
        fb = [
            fx.Vector(
                bo.buffer_load(rsrc(a["w_fb"]), fbw + 4 * q, vec_width=4, dtype=T.i32)
            )
            for q in range(4)
        ]
    else:
        pfb, pst = pre
        fb = [
            fx.Vector.from_elements([pfb[4 * q + e] for e in range(4)], fx.Int32)
            for q in range(4)
        ]
    aa = hw_exp2(ld_f32(a["a_log"], h) * fx.Float32(LOG2E))
    dt_bias = a["dt_bias"]
    dtb = [ld_f32(dt_bias, h * HD + wave * 16 + 4 * (lane // 16) + i) for i in range(4)]
    lpr, rpt = _split(kpt)
    nq = kpt // 4
    offs = tuple(1 << b for b in reversed(range(lpr.bit_length() - 1)))
    grp = tid // lpr
    lt = tid % lpr

    def col_off(q):
        return q * (lpr * 4) + lt * 4

    rs_ptr = a["rstate"] if ring else a["rstate0"]
    rs_seq = a["rs_seq"] if ring else a["rs0_seq"]
    eb = 2 if state_bf16 else 4
    base0 = rsrc(rs_ptr + fx.Int64(fx.max(slot0, 0)) * fx.Int64(rs_seq) * eb)
    z4 = fx.Vector.filled(4, 0.0, fx.Float32)

    def _load_st_vec(ri, qi):
        idx = (h * HD + grp * rpt + ri) * HD + col_off(qi)
        if const_expr(state_bf16):
            v = fx.Vector(bo.buffer_load(base0, idx // 2, vec_width=2, dtype=T.i32))
            f0, f1 = bf2_f32(v[0])
            f2, f3 = bf2_f32(v[1])
            return fx.Vector.from_elements(
                [live0.select(x, fx.Float32(0.0)) for x in (f0, f1, f2, f3)],
                fx.Float32,
            )
        if const_expr(pre is None):
            v = fx.Vector(bo.buffer_load(base0, idx, vec_width=4, dtype=T.f32))
            return live0.select(v, z4)
        w0 = (ri * nq + qi) * 4
        return live0.select(
            fx.Vector.from_elements([pst[w0 + e] for e in range(4)], fx.Float32), z4
        )

    # Hold the 32 state floats as 8 vec4 SSA values (rpt * nq == 8 for all kpt).
    v0 = _load_st_vec(0 // nq, 0 % nq)
    v1 = _load_st_vec(1 // nq, 1 % nq)
    v2 = _load_st_vec(2 // nq, 2 % nq)
    v3 = _load_st_vec(3 // nq, 3 % nq)
    v4 = _load_st_vec(4 // nq, 4 % nq)
    v5 = _load_st_vec(5 // nq, 5 % nq)
    v6 = _load_st_vec(6 // nq, 6 % nq)
    v7 = _load_st_vec(7 // nq, 7 % nq)

    # Cross-step ReplaySSM lazy-fold (phase 1): while ``v0..v7`` and ``fb`` are in
    # flight from HBM, snapshot previous ring tokens 0 .. p_acc - 1 into the prev-ring
    # LDS slice BEFORE conv/gates overwrite the ring with this step's draft window.
    if const_expr(ring and not state_bf16):
        assert L <= WAVES, (L, WAVES)
        pa_ptr = a["pending_acc"]
        has_pa = pa_ptr != fx.Int64(0)
        pa_live = has_pa & live0
        pa_base = has_pa.select(pa_ptr, st_idx)
        pa_idx = pa_live.select(slot0, fx.Int32(0))
        p_raw = uniform(ld_i32(pa_base, pa_idx))
        p_acc = pa_live.select(fx.min(p_raw, fx.Int32(L)), fx.Int32(0))
        do_fold = p_acc > fx.Int32(0)
        if do_fold:
            if wave < p_acc:
                at_p = (h * ring_len + wave) * (HD // 2) + lane
                k_lo, k_hi = bf2_f32(
                    fx.Int32(bo.buffer_load(ring_k, at_p, vec_width=1, dtype=T.i32))
                )
                ss_p = butterfly(k_lo * k_lo + k_hi * k_hi, (32, 16, 8, 4, 2, 1))
                sc_p = hw_rsq(ss_p + fx.Float32(1e-6))
                fx.ptr_store(k_lo * sc_p, qkl_p + (wave * HD + 2 * lane))
                fx.ptr_store(k_hi * sc_p, qkl_p + (wave * HD + 2 * lane + 1))

                v_lo, v_hi = bf2_f32(
                    fx.Int32(bo.buffer_load(ring_v, at_p, vec_width=1, dtype=T.i32))
                )
                fx.ptr_store(v_lo, vloc_p + (wave * HD + 2 * lane))
                fx.ptr_store(v_hi, vloc_p + (wave * HD + 2 * lane + 1))

                g2 = fx.Vector(
                    bo.buffer_load(
                        ring_g,
                        (h * ring_len + wave) * HD + 2 * lane,
                        vec_width=2,
                        dtype=T.f32,
                    )
                )
                fx.ptr_store(
                    hw_exp2(fx.Float32(g2[0]) * fx.Float32(LOG2E)),
                    decay_p + (wave * HD + 2 * lane),
                )
                fx.ptr_store(
                    hw_exp2(fx.Float32(g2[1]) * fx.Float32(LOG2E)),
                    decay_p + (wave * HD + 2 * lane + 1),
                )
                if lane == 0:
                    fx.ptr_store(
                        fx.Float32(
                            bo.buffer_load(
                                ring_b, h * ring_len + wave, vec_width=1, dtype=T.f32
                            )
                        ),
                        beta_p + wave,
                    )
            gpu.barrier()

    # conv: channel (part, d); the conv state is read only, the verify windows go to SGLang's accept
    if tid < 3 * HD:
        part = tid // HD
        d = tid % HD
        chan = part * PROJ + h * HD + d
        cs = a["conv_st"] + fx.Int64(fx.max(slot_c, 0)) * fx.Int64(a["cs_seq"]) * 2
        co = chan * a["cs_dim"]
        cs_tok = a["cs_tok"]
        cw = fx.Vector(
            bo.buffer_load(rsrc(a["conv_w"]), chan * CONV_W, vec_width=4, dtype=T.f32)
        )
        win = [ld_bf(cs, co + (acc_idx + j) * cs_tok) for j in range(CONV_W - 1)]
        xs = c["poll"]([(c["proj"], (req * L + j) * NPROJ + chan, 1) for j in range(L)])
        xv = [f32_of(xs[j][0]) for j in range(L)]
        seq = win + xv
        w_row = uniform(ld_i32(a["win_row"], req))
        if has_c & (w_row >= 0):
            # token j's window: the CONV_W - 1 inputs up to and including token j
            wb = rsrc(
                a["conv_win"] + fx.Int64(fx.max(w_row, 0)) * fx.Int64(a["cw_seq"]) * 2
            )
            cw_tok, cw_q = a["cw_tok"], a["cw_q"]
            for j in range_constexpr(L):
                for q in range_constexpr(CONV_W - 1):
                    bo.buffer_store(
                        fx.Float32(seq[j + 1 + q]).to(fx.BFloat16),
                        wb,
                        j * cw_tok + q * cw_q + chan,
                    )
        for j in range_constexpr(L):
            acc = fx.Float32(0.0)
            for q in range_constexpr(CONV_W):
                acc = acc + cw[q] * seq[j + q]
            o = bf16r(acc * sigmoid(acc))
            if const_expr(ring):
                at = (h * ring_len + j) * HD + d
                if has_c & (part == 1):
                    bo.buffer_store(fx.Float32(o).to(fx.BFloat16), ring_k, at)
                if has_c & (part == 2):
                    bo.buffer_store(fx.Float32(o).to(fx.BFloat16), ring_v, at)
            if part < 2:
                fx.ptr_store(o, qkl + ((2 * j + part) * HD + d))
            if part == 2:
                fx.ptr_store(o, vloc + (j * HD + d))

    # gates: f_a [L][128] and beta
    n_fa = L * HD
    for i in range_constexpr((n_fa + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, n_fa - 1)
        got = c["poll"]([(c["proj"], (req * L + e // HD) * NPROJ + FA_0 + e % HD, 1)])
        if tid + THREADS * i < n_fa:
            fx.ptr_store(f32_of(got[0][0]), fa_l + e)
    if tid < L:
        b = sigmoid(
            f32_of(
                c["poll"]([(c["proj"], (req * L + tid) * NPROJ + BETA_0 + h, 1)])[0][0]
            )
        )
        fx.ptr_store(b, beta + tid)
        if const_expr(ring):
            if has_c:
                bo.buffer_store(b, ring_b, h * ring_len + tid)
    gpu.barrier()
    t = fx.min(lane % 16, L - 1)
    gacc = fx.Vector.filled(4, 0.0, fx.Float32)
    for q in range_constexpr(4):
        kb = (lane // 16) * 32 + 8 * q
        xb = fx.Vector.from_elements(
            [fx.ptr_load(fa_l + (t * HD + kb + e)) for e in range(8)], fx.Float32
        ).to(fx.BFloat16)
        gacc = mfma_bf16(fb[q].bitcast(fx.BFloat16), xb, gacc)
    for i in range_constexpr(4):
        kk = wave * 16 + 4 * (lane // 16) + i
        g = bf16r(gacc[i]) + dtb[i]
        gate = fx.Float32(c["lb"]) * sigmoid(aa * g)
        if lane % 16 < L:
            fx.ptr_store(hw_exp2(gate * fx.Float32(LOG2E)), decay + (t * HD + kk))
            if const_expr(ring):
                if has_c:
                    bo.buffer_store(gate, ring_g, (h * ring_len + t) * HD + kk)
    # l2norm: q / k row r (2 L rows of 128) on wave r % 8
    for rr in range_constexpr((2 * L + WAVES - 1) // WAVES):
        row = fx.min(wave + WAVES * rr, 2 * L - 1)
        x0 = fx.ptr_load(qkl + (row * HD + lane))
        x1 = fx.ptr_load(qkl + (row * HD + 64 + lane))
        ss = butterfly(x0 * x0 + x1 * x1, (32, 16, 8, 4, 2, 1))
        sc = hw_rsq(ss + fx.Float32(1e-6))
        sc = (row % 2 == 0).select(sc * fx.Float32(HD**-0.5), sc)
        if wave + WAVES * rr < 2 * L:
            fx.ptr_store(x0 * sc, qkl + (row * HD + lane))
            fx.ptr_store(x1 * sc, qkl + (row * HD + 64 + lane))
    gpu.barrier()

    # Cross-step ReplaySSM lazy-fold (phase 2): ``v0..v7`` have arrived while
    # conv/gates/l2norm ran and ``fb``/``dtb`` are now dead. Fold 0..p_acc-1 via
    # a dynamic loop (zero spills, zero p=0 cost) and stream-store (CM_NT) the
    # committed checkpoint while the main verify recurrence drains it to HBM.
    if const_expr(ring and not state_bf16):
        if do_fold:
            for j in range(p_acc):
                bj = fx.ptr_load(beta_p + j)
                kv_l = [
                    fx.Vector(
                        fx.ptr_load(
                            qkl_p + (j * HD + col_off(q)),
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                    )
                    for q in range(nq)
                ]
                dk_l = [
                    fx.Vector(
                        fx.ptr_load(
                            decay_p + (j * HD + col_off(q)),
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                    )
                    for q in range(nq)
                ]
                if const_expr(rpt == 1):
                    s0 = v0 * dk_l[0]
                    s1 = v1 * dk_l[1]
                    s2 = v2 * dk_l[2]
                    s3 = v3 * dk_l[3]
                    s4 = v4 * dk_l[4]
                    s5 = v5 * dk_l[5]
                    s6 = v6 * dk_l[6]
                    s7 = v7 * dk_l[7]
                    d_ = (
                        s0 * kv_l[0]
                        + s1 * kv_l[1]
                        + s2 * kv_l[2]
                        + s3 * kv_l[3]
                        + s4 * kv_l[4]
                        + s5 * kv_l[5]
                        + s6 * kv_l[6]
                        + s7 * kv_l[7]
                    )
                    pr = butterfly((d_[0] + d_[1]) + (d_[2] + d_[3]), offs)
                    vn4 = fx.Vector.filled(
                        4, (fx.ptr_load(vloc_p + (j * HD + grp)) - pr) * bj, fx.Float32
                    )
                    v0 = s0 + vn4 * kv_l[0]
                    v1 = s1 + vn4 * kv_l[1]
                    v2 = s2 + vn4 * kv_l[2]
                    v3 = s3 + vn4 * kv_l[3]
                    v4 = s4 + vn4 * kv_l[4]
                    v5 = s5 + vn4 * kv_l[5]
                    v6 = s6 + vn4 * kv_l[6]
                    v7 = s7 + vn4 * kv_l[7]
                elif const_expr(rpt == 2):
                    s0 = v0 * dk_l[0]
                    s1 = v1 * dk_l[1]
                    s2 = v2 * dk_l[2]
                    s3 = v3 * dk_l[3]
                    d0 = s0 * kv_l[0] + s1 * kv_l[1] + s2 * kv_l[2] + s3 * kv_l[3]
                    pr0 = butterfly((d0[0] + d0[1]) + (d0[2] + d0[3]), offs)
                    vn0 = fx.Vector.filled(
                        4,
                        (fx.ptr_load(vloc_p + (j * HD + grp * 2)) - pr0) * bj,
                        fx.Float32,
                    )
                    v0 = s0 + vn0 * kv_l[0]
                    v1 = s1 + vn0 * kv_l[1]
                    v2 = s2 + vn0 * kv_l[2]
                    v3 = s3 + vn0 * kv_l[3]
                    s4 = v4 * dk_l[0]
                    s5 = v5 * dk_l[1]
                    s6 = v6 * dk_l[2]
                    s7 = v7 * dk_l[3]
                    d1 = s4 * kv_l[0] + s5 * kv_l[1] + s6 * kv_l[2] + s7 * kv_l[3]
                    pr1 = butterfly((d1[0] + d1[1]) + (d1[2] + d1[3]), offs)
                    vn1 = fx.Vector.filled(
                        4,
                        (fx.ptr_load(vloc_p + (j * HD + grp * 2 + 1)) - pr1) * bj,
                        fx.Float32,
                    )
                    v4 = s4 + vn1 * kv_l[0]
                    v5 = s5 + vn1 * kv_l[1]
                    v6 = s6 + vn1 * kv_l[2]
                    v7 = s7 + vn1 * kv_l[3]
                else:
                    # Fallback for kpt in (4, 8): rpt in (8, 4), nq in (1, 2).
                    cur_v = [v0, v1, v2, v3, v4, v5, v6, v7]
                    nxt_v = []
                    for ri in range_constexpr(rpt):
                        r_p = grp * rpt + ri
                        sv_p = [cur_v[ri * nq + q] * dk_l[q] for q in range(nq)]
                        dp_p = sv_p[0] * kv_l[0]
                        for q in range_constexpr(1, nq):
                            dp_p = dp_p + sv_p[q] * kv_l[q]
                        pr_p = butterfly(
                            (dp_p[0] + dp_p[1]) + (dp_p[2] + dp_p[3]), offs
                        )
                        vn_p = fx.Vector.filled(
                            4,
                            (fx.ptr_load(vloc_p + (j * HD + r_p)) - pr_p) * bj,
                            fx.Float32,
                        )
                        for q in range_constexpr(nq):
                            nxt_v.append(sv_p[q] + vn_p * kv_l[q])
                    v0, v1, v2, v3, v4, v5, v6, v7 = nxt_v
            for kf, vv in enumerate((v0, v1, v2, v3, v4, v5, v6, v7)):
                idx = (h * HD + grp * rpt + kf // nq) * HD + col_off(kf % nq)
                bo.buffer_store(vv, base0, idx, cache_modifier=CM_NT)

    # recurrence: rows grp * rpt .., striped coalesced K columns
    vs = [v0, v1, v2, v3, v4, v5, v6, v7]
    for j in range_constexpr(L):
        qv = [
            fx.Vector(
                fx.ptr_load(
                    qkl + ((2 * j) * HD + col_off(q)),
                    result_type=fx.Vector.make_type(4, fx.Float32),
                )
            )
            for q in range(nq)
        ]
        kv = [
            fx.Vector(
                fx.ptr_load(
                    qkl + ((2 * j + 1) * HD + col_off(q)),
                    result_type=fx.Vector.make_type(4, fx.Float32),
                )
            )
            for q in range(nq)
        ]
        dk = [
            fx.Vector(
                fx.ptr_load(
                    decay + (j * HD + col_off(q)),
                    result_type=fx.Vector.make_type(4, fx.Float32),
                )
            )
            for q in range(nq)
        ]
        bj = fx.ptr_load(beta + j)
        if const_expr(not ring):
            dst_slot = uniform(ld_i32(st_idx, req * st_stride + j))
            live_d = dst_slot >= 0
            base_d = rsrc(
                a["rstate"] + fx.Int64(fx.max(dst_slot, 0)) * fx.Int64(a["rs_seq"]) * eb
            )
        for i in range_constexpr(rpt):
            r = grp * rpt + i
            sv = [vs[i * nq + q] * dk[q] for q in range(nq)]
            dp = sv[0] * kv[0]
            for q in range_constexpr(1, nq):
                dp = dp + sv[q] * kv[q]
            p = butterfly((dp[0] + dp[1]) + (dp[2] + dp[3]), offs)
            vn4 = fx.Vector.filled(
                4, (fx.ptr_load(vloc + (j * HD + r)) - p) * bj, fx.Float32
            )
            sv = [sv[q] + vn4 * kv[q] for q in range(nq)]
            do_v = sv[0] * qv[0]
            for q in range_constexpr(1, nq):
                do_v = do_v + sv[q] * qv[q]
            o = butterfly((do_v[0] + do_v[1]) + (do_v[2] + do_v[3]), offs)
            o = live0.select(bf16r(o), fx.Float32(0.0))
            for q in range_constexpr(nq):
                vs[i * nq + q] = sv[q]
            if const_expr(not ring):
                if live_d:
                    for q in range_constexpr(nq):
                        idx = (h * HD + r) * HD + col_off(q)
                        if const_expr(state_bf16):
                            pair = fx.Vector.from_elements(
                                [
                                    bf16_pair(sv[q][0], sv[q][1]).bitcast(fx.Int32),
                                    bf16_pair(sv[q][2], sv[q][3]).bitcast(fx.Int32),
                                ],
                                fx.Int32,
                            )
                            bo.buffer_store(pair, base_d, idx // 2)
                        else:
                            bo.buffer_store(sv[q], base_d, idx)
            if lane % lpr == 0:
                fx.ptr_store(o, ol + (j * HD + r))
    gpu.barrier()

    # gated RMSNorm: wave j = token j
    for jj in range_constexpr((L + WAVES - 1) // WAVES):
        j = fx.min(wave + WAVES * jj, L - 1)
        x0 = fx.ptr_load(ol + (j * HD + lane))
        x1 = fx.ptr_load(ol + (j * HD + 64 + lane))
        ss = butterfly(x0 * x0 + x1 * x1, (32, 16, 8, 4, 2, 1))
        rr_ = hw_rsq(ss * fx.Float32(1.0 / HD) + fx.Float32(c["onorm_eps"]))
        g2 = c["poll"](
            [
                (c["proj"], (req * L + j) * NPROJ + G2_0 + h * HD + lane + 64 * u, 1)
                for u in range(2)
            ]
        )
        if wave + WAVES * jj < L:
            on_w, core_out = a["on_w"], rsrc(a["core_out"])
            for u, x in ((0, x0), (1, x1)):
                e = lane + 64 * u
                y = x * rr_ * ld_bf(on_w, e) * sigmoid(f32_of(g2[u][0]))
                bo.buffer_store(
                    y.to(fx.BFloat16),
                    core_out,
                    (req * L + j) * PROJ + h * HD + e,
                    cache_modifier=CM_DEV,
                )
    if const_expr("kdone" in c):
        # o_proj in the same launch reads this head's core_out (possibly on another XCD)
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if tid == 0:
            c["put"](c["kdone"], req * NH + h, fx.Int32(1))
    gpu.barrier()


@flyc.jit
def kda_heads(c, lds, base=0, kpt=KPT, pre=None):
    """Every (request, head) task of the launch, task t on CTA (t + base) % BLOCKS. ``pre``: ``kda_head``'s,
    of the CTA's one task (at most BLOCKS tasks then)."""
    for task in range(first_task(c["bid"], base), (c["S"] // c["L"]) * NH, BLOCKS):
        kda_head(c, task // NH, task % NH, lds, kpt, pre)
