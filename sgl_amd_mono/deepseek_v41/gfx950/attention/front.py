# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run wqkv_a, the q / kv norms, RoPE, the V4 KV store and wq_b (K1's attention front)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.mx import clamp_fp8
from sgl_amd_mono.common.ops import (
    CM_NT,
    CM_SYS,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    fp8_pack4,
    fresh,
    hw_rsq,
    rsrc,
    xshfl,
)
from sgl_amd_mono.common.stamps import stamp
from sgl_amd_mono.common.sync import (
    POLL_MAX,
    Addr,
)
from sgl_amd_mono.common.sync import Mailbox as SharedMailbox
from sgl_amd_mono.common.sync import (
    Space,
    preg,
)
from sgl_amd_mono.deepseek_v41.gfx950.ops import first_task
from sgl_amd_mono.deepseek_v41.gfx950.stages.gemv import (
    ld_f32,
    lds_row,
    plus,
    tile_rows,
    token_tiles,
)
from sgl_amd_mono.deepseek_v41.gfx950.token_par import (
    KG_WORDS,
    QX_GROUPS,
)

from ..stages.seam import SLICES
from . import index_query
from .device import (
    BLOCKS,
    CM_DEV,
    THREADS,
    WAVES,
    ceil_exp,
    div_rn,
    fma,
    ld_i32,
    mx_code,
    mx_mul,
)
from .gemv import (
    RED,
    _step_load,
    _step_mfma,
    chain_loads,
    chain_mfmas,
    chain_slots,
    chain_store,
    chain_sum,
)
from .plan import (
    DATA,
    EPS,
    HALF,
    HEAD_DIM,
    HIDDEN,
    KEYS,
    KV_DIM,
    NOPE,
    Q_RANK,
    QKV_ROWS,
    ROPE,
    ROWS,
    TILE,
    TOPK,
    WINDOW,
    WQKV_KPARTS,
    WQKV_TASKS,
    Dims,
    front_scratch,
    wqkv_order,
)

X_WORDS = HIDDEN // 4
X_GROUPS = HIDDEN // 32
QX_WORDS = Q_RANK // 4
KSTEPS = HIDDEN // 128 // WQKV_KPARTS  # an X8 K half's 128-steps
KWORDS = KSTEPS * 32
KGROUPS = KSTEPS * 4


class FrontBuild(msgspec.Struct, frozen=True):
    tokens: int
    tp: int
    kt: bool = False  # also write K2's key table
    # a row's window index slots: the window, plus the block's keys for the DSpark draft
    swa_width: int = WINDOW
    shuffled: bool = False  # wqkv and wq_b in aiter's (16, 16) preshuffle


def _addr(base):
    """A mailbox base as an ``Addr``: a ``preg`` peer region keeps its space (system
    scope, coherent over XGMI); a plain scratch address is this GPU's (device scope)."""
    return base if isinstance(base, Addr) else Addr("scratch", Space.SCRATCH, base)


class Mailbox:
    """Tagged-pair hand-off between CTAs or GPUs, adapted to the attention code's raw
    bases (``Addr`` regions from ``preg`` keep their system scope)."""

    def __init__(self, tag):
        self.tag = tag
        self._mb = SharedMailbox(tag)

    def put(self, base, i, v):
        self._mb.put(_addr(base), i, v)

    def put_words(self, base, i, words):
        self._mb.put_words(_addr(base), i, words)

    def poll(self, specs, batch=POLL_MAX):
        """Poll the pairs in ``specs`` until every tag is current; return the values."""
        return self._mb.poll([(_addr(b), i, n) for b, i, n in specs], batch)

    def poll_masked(self, specs, gap=1, limit=POLL_MAX):
        """``poll`` re-reading only the specs still pending (a pending spec reads past
        the buffer: no traffic)."""
        return self._mb.poll_masked([(_addr(b), i, n) for b, i, n in specs], gap, limit)

    def poll_issue(self, specs):
        """Issue the first loads of ``poll(specs)`` (at most ``POLL_MAX``)."""
        return self._mb.poll_issue([(_addr(b), i, n) for b, i, n in specs])

    def poll_wait(self, specs, first):
        """Wait for ``poll_issue``'s words, re-polling until every tag is current."""
        return self._mb.poll_wait([(_addr(b), i, n) for b, i, n in specs], first)


def lds_barrier():
    """A workgroup barrier for an LDS hand-off only.

    ``gpu.barrier()`` lowers to a device-scope release/acquire fence around the
    barrier, and that release fence drains the wave's outstanding global loads and
    stores (``s_waitcnt vmcnt(0)``): in-flight wq_b weight streams, QX8 loads and
    peer pushes would be waited on there.  A workgroup-scoped fence orders the LDS
    hand-off and nothing else."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="workgroup")
    rocdl.s_barrier()
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="workgroup")


@flyc.jit
def publish(c, region, i):
    """This CTA's stores visible device-wide, then the flag pair (region, i)."""
    rocdl.s_waitcnt(vmcnt=0)
    lds_barrier()  # the stores are drained; this barrier syncs the CTA before the flag
    if c["tid"] == 0:
        c["mb"].put(region, i, fx.Int32(1))


def ld_i32_s(ptr, i):
    """A wave-uniform i32 load (``s.buffer.load``): the row's pos/slot are CTA-uniform
    (one token a CTA), and issued before the wave branches the scalar load keeps the
    SWA record's buffer descriptor uniform.  A vector slot load made
    ``rsrc(swa + sblock * stride)`` divergent and LLVM wrapped each fp8_ds_mla store
    in a waterfall loop (3 per K1 s6 kernel: the record word, the pad scale byte and
    the 64-dim leader scale byte; 2 in the tok-par build incl. the KG push)."""
    return fx.Int32(
        bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.i32, is_scalar=True)
    )


@flyc.jit
def await_flags(c, region, n, index, stride=1):
    """Thread u < n polls flag ``index(u)`` (pair ``stride * index(u)``); then the
    CTA proceeds.  qrdy is 16 pairs (128 B) a flag so the 256 polling CTAs do not
    serialize on one L2 line; xrdy stays compact (``layer.publish_x8`` writes it)."""
    tid = c["tid"]
    if tid < n:
        c["mb"].poll([(region, index(fx.min(tid, n - 1)) * stride, 1)])
    # CTA sync only: the polled flags are device-scope loads, and a device-scope
    # fence here would also drain any weight/record loads still in flight.
    lds_barrier()


# ---------------------------------------------------------------- kt


@flyc.jit
def stage_kt(c, t):
    """Token t's keys for K2: ``KT[t][k] = slot | 1 << 31`` for its top-k compressed
    rows (k < ntopk), its window slots for k in [ntopk, kv_len), -1 past them or
    for an invalid slot; KLEN[t] = kv_len (0 for a pad row), KLEN[S + t] = ntopk.
    ``dev``: device scope, for a table the same launch reads (K2's)."""
    tid = c["tid"]
    a = c["args"]
    cm = CM_DEV if const_expr(c.get("dev", False)) else 0
    sw = c.get("swa_width", WINDOW)
    # three scalar (SGPR) loads: the CTA-uniform table shape drives the branch below
    live = ld_i32_s(a["slot"], a["slot_words"] * t) >= 0
    nswa = live.select(fx.min(ld_i32_s(a["swa_lens"], t), fx.Int32(sw)), fx.Int32(0))
    ntopk = live.select(
        fx.min(ld_i32_s(a["topk_lens"], t), fx.Int32(TOPK)), fx.Int32(0)
    )
    kv_len = ntopk + nswa
    if const_expr(sw == WINDOW):
        # long context: every top-k slot and the whole window live -> the table is
        # TOPK + WINDOW entries, 4 a thread as one 16 B load/store (128 threads the
        # top-k keys, 32 the window), no per-key gather and no -1 fill
        if live & (ntopk == fx.Int32(TOPK)) & (nswa == fx.Int32(WINDOW)):
            if tid < TOPK // 4:
                lv = fx.Vector(
                    bo.buffer_load(
                        rsrc(a["topk"]), t * TOPK + 4 * tid, vec_width=4, dtype=T.i32
                    )
                )
                bo.buffer_store(
                    fx.Vector.from_elements(
                        [
                            (lv[i] >= 0).select(
                                lv[i] | fx.Int32(-2147483648), fx.Int32(-1)
                            )
                            for i in range_constexpr(4)
                        ],
                        fx.Int32,
                    ),
                    rsrc(a["kt"]),
                    t * KEYS + 4 * tid,
                    cache_modifier=cm,
                )
            elif tid < KEYS // 4:
                j = tid - TOPK // 4
                sv = fx.Vector(
                    bo.buffer_load(
                        rsrc(a["swa_idx"]), t * sw + 4 * j, vec_width=4, dtype=T.i32
                    )
                )
                bo.buffer_store(
                    fx.Vector.from_elements(
                        [
                            (sv[i] >= 0).select(sv[i], fx.Int32(-1))
                            for i in range_constexpr(4)
                        ],
                        fx.Int32,
                    ),
                    rsrc(a["kt"]),
                    t * KEYS + TOPK + 4 * j,
                    cache_modifier=cm,
                )
            if tid == 0:
                bo.buffer_store(kv_len, rsrc(a["klen"]), t, cache_modifier=cm)
                bo.buffer_store(ntopk, rsrc(a["klen"]), c["S"] + t, cache_modifier=cm)
        else:
            for i in range_constexpr((KEYS + THREADS - 1) // THREADS):
                k = fresh(tid) + THREADS * i
                sidx = fx.min(fx.max(k - ntopk, 0), sw - 1)
                s_slot = ld_i32(a["swa_idx"], t * sw + sidx)
                val = ((k < kv_len) & (s_slot >= 0)).select(s_slot, fx.Int32(-1))
                local = ld_i32(a["topk"], t * TOPK + fx.min(k, TOPK - 1))
                c_val = (local >= 0).select(local | fx.Int32(-2147483648), fx.Int32(-1))
                val = (k < ntopk).select(c_val, val)
                if k < KEYS:
                    bo.buffer_store(val, rsrc(a["kt"]), t * KEYS + k, cache_modifier=cm)
            if tid == 0:
                bo.buffer_store(kv_len, rsrc(a["klen"]), t, cache_modifier=cm)
                bo.buffer_store(ntopk, rsrc(a["klen"]), c["S"] + t, cache_modifier=cm)
    else:
        # a draft build's wider window: the general per-key path
        for i in range_constexpr((KEYS + THREADS - 1) // THREADS):
            k = fresh(tid) + THREADS * i
            sidx = fx.min(fx.max(k - ntopk, 0), sw - 1)
            s_slot = ld_i32(a["swa_idx"], t * sw + sidx)
            val = ((k < kv_len) & (s_slot >= 0)).select(s_slot, fx.Int32(-1))
            local = ld_i32(a["topk"], t * TOPK + fx.min(k, TOPK - 1))
            c_val = (local >= 0).select(local | fx.Int32(-2147483648), fx.Int32(-1))
            val = (k < ntopk).select(c_val, val)
            if k < KEYS:
                bo.buffer_store(val, rsrc(a["kt"]), t * KEYS + k, cache_modifier=cm)
        if tid == 0:
            bo.buffer_store(kv_len, rsrc(a["klen"]), t, cache_modifier=cm)
            bo.buffer_store(ntopk, rsrc(a["klen"]), c["S"] + t, cache_modifier=cm)


# ---------------------------------------------------------------- wqkv_a


def stage_wqkv(c, ops, slots, n, halves):
    """Run the wqkv chains against a token tile of n rows."""
    # wqkv_publish's own barrier orders the chain_store -> chain_sum hand-off
    return chain_mfmas(c, c["xl"], c["xsl"], ops, n, HIDDEN // 128, slots, halves)


@flyc.jit
def wqkv_publish(c, task, accs, slots, order, t0, n, live):
    """Sum wqkv rows 16 task .. for tokens t0 .. t0 + n in SGLang's order into fp32 QKVP."""
    tid, red = c["tid"], c["red"]
    chain_store(c, red, accs, slots)
    # LDS hand-off only: a device-scope fence would drain the in-flight weight/X8 streams
    lds_barrier()
    if (tid < ROWS * n) & live:
        r = tid % ROWS
        tl = tid // ROWS
        at = plus(t0, tl) * QKV_ROWS + task * ROWS + r
        total = chain_sum(red, r, tl, order)
        c["mb"].put(c["qkvp"], at, total)
    lds_barrier()


# ---------------------------------------------------------------- q / kv norms


@flyc.jit
def stage_qkv(c, t):
    """Token t: q_norm to QX8 (waves 0..2) and kv_norm + RoPE to the fp8_ds_mla record
    (waves 4..7), the two norms on separate waves with one shared reduction barrier:
    the q side polls only the q rows (a 32-group = 4 threads x 8 dims) and the kv side
    only the kv rows (a 64-block = 32 threads x 2 dims), and no wave mirrors another.
    The independent loads (norm weights, pos, slot, cos/sin) issue before the poll, as
    the values are carried across the barrier."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a = c["args"]
    # token parallel: t is this rank's row, tg the step's
    tok_par = c.get("tok_par", False)
    index = c.get("index", False)
    tg = plus(c["t0"], t) if const_expr(tok_par) else t
    # The row's pos / slot: CTA-uniform scalar (SGPR) loads issued before the wave
    # branches.  Defined outside every divergent branch, so LLVM keeps the SWA
    # record's buffer descriptor (``rsrc(swa + sblock * stride)``) uniform: a value
    # control-dependent on ``tid >= 256`` made the descriptor divergent and wrapped
    # each fp8_ds_mla store in a waterfall loop (3 per K1 s6 kernel).
    pos_kv = ld_i32_s(a["pos"], 2 * tg)
    slot_kv = ld_i32_s(a["slot"], a["slot_words"] * tg)
    # values carried across the reduction barrier
    qwv = fx.Vector.filled(4, 0, fx.Int32)
    kwv = fx.Int32(0)
    cs_kv = fx.Float32(0.0)
    sn_kv = fx.Float32(0.0)
    xq0 = fx.Vector.filled(4, 0.0, fx.Float32)
    xq1 = fx.Vector.filled(4, 0.0, fx.Float32)
    xk2 = fx.Vector.filled(2, 0.0, fx.Float32)
    ys0 = fx.Vector.filled(4, 0.0, fx.Float32)
    ys1 = fx.Vector.filled(4, 0.0, fx.Float32)

    # ---- poll the wqkv rows and reduce: q -> red[0..2], kv -> red[16..23]
    if tid < 192:
        # waves 0..2: 160 threads x 8 dims (threads 160..191 contribute 0); 4 x 16 B
        # two-pair mailbox loads a thread = the 1280 q rows exactly
        qrow = fx.min(tid * 8, Q_RANK - 8)
        qwv = fx.Vector(
            bo.buffer_load(rsrc(a["qn_w"]), qrow // 2, vec_width=4, dtype=T.i32)
        )
        got = c["mb"].poll_masked(
            [(c["qkvp"], t * QKV_ROWS + qrow + 2 * m, 2) for m in range(4)]
        )
        vals = [bf16_round(got[j // 2][j % 2].bitcast(fx.Float32)) for j in range(8)]
        xq = [
            ((tid * 8 + j) < Q_RANK).select(vals[j], fx.Float32(0.0)) for j in range(8)
        ]
        xq0 = fx.Vector.from_elements(xq[:4], fx.Float32)
        xq1 = fx.Vector.from_elements(xq[4:], fx.Float32)
        ssq = xq[0] * xq[0]
        for j in range_constexpr(1, 8):
            ssq = ssq + xq[j] * xq[j]
        ssq = butterfly(ssq, (32, 16, 8, 4, 2, 1))
        if (lane == 0) & (tid < Q_RANK // 8):
            fx.ptr_store(ssq, red + wave)
    if tid >= 256:
        # waves 4..7: 256 threads x 2 dims; one 16 B two-pair mailbox load a thread
        kvt = tid - 256
        kwv = fx.Int32(bo.buffer_load(rsrc(a["kvn_w"]), kvt, vec_width=1, dtype=T.i32))
        jr = kvt - NOPE // 2
        is_rope = jr >= 0
        jj = fx.max(jr, 0)
        cs_kv = is_rope.select(
            ld_f32(a["cos_sin"], pos_kv * ROPE + jj), fx.Float32(1.0)
        )
        sn_kv = is_rope.select(
            ld_f32(a["cos_sin"], pos_kv * ROPE + HALF + jj), fx.Float32(0.0)
        )
        got = c["mb"].poll_masked([(c["qkvp"], t * QKV_ROWS + Q_RANK + 2 * kvt, 2)])
        xk = [
            bf16_round(got[0][0].bitcast(fx.Float32)),
            bf16_round(got[0][1].bitcast(fx.Float32)),
        ]
        xk2 = fx.Vector.from_elements(xk, fx.Float32)
        # kv's sum of squares in the order of SGLang's K store (fused_k_norm_rope_flashmla)
        ssk = butterfly(fma(xk[0], xk[0], xk[1] * xk[1]), (16, 8, 4, 2, 1))
        if lane % 32 == 0:
            fx.ptr_store(ssk, red + 16 + kvt // 32)
    # the partials hand off through LDS only: a workgroup fence, not a device one
    lds_barrier()

    # ---- q: bf16 normed row, then vLLM's MXFP8 (a 32-group = 4 threads), QX8
    if tid < 160:
        tq = (fx.ptr_load(red + 0) + fx.ptr_load(red + 1)) + fx.ptr_load(red + 2)
        rq = hw_rsq(
            div_rn(tq, fx.Float32(float(Q_RANK)), fx.Float32(1.0 / Q_RANK))
            + fx.Float32(EPS)
        )
        qw = [
            bf_lo(qwv[j // 2]) if j % 2 == 0 else bf_hi(qwv[j // 2]) for j in range(8)
        ]
        xq = [xq0[j] for j in range(4)] + [xq1[j] for j in range(4)]
        ys = [bf16_round((xq[j] * rq) * qw[j]) for j in range(8)]
        ys0 = fx.Vector.from_elements(ys[:4], fx.Float32)
        ys1 = fx.Vector.from_elements(ys[4:], fx.Float32)
        amax = abs(ys[0])
        for y in ys[1:]:
            amax = fx.max(amax, abs(y))
        code = mx_code(butterfly(amax, (1, 2), fx.max))
        mul = mx_mul(code)
        w0 = fp8_pack4(*[clamp_fp8(ys[i] * mul) for i in range(4)])
        w1 = fp8_pack4(*[clamp_fp8(ys[4 + i] * mul) for i in range(4)])
        if const_expr(tok_par):
            # to every rank's QG / QGS, at the step's row: wq_b reads every row's
            for p in range_constexpr(c["d"].tp):
                words_dst, codes_dst = c["q_dsts"][p]
                c["mb"].put_words(words_dst, tg * QX_WORDS + 2 * tid, [w0, w1])
                if tid % 4 == 0:
                    c["mb"].put(codes_dst, tg * QX_GROUPS + tid // 4, code)
        else:
            bo.buffer_store(
                fx.Vector.from_elements([w0, w1], fx.Int32),
                rsrc(c["qx8"]),
                t * QX_WORDS + 2 * tid,
                cache_modifier=CM_DEV,
            )
            if tid % 4 == 0:
                bo.buffer_store(
                    code,
                    rsrc(c["qx8s"]),
                    t * (Q_RANK // 32) + tid // 4,
                    cache_modifier=CM_DEV,
                )
    # ---- QRDY once QX8 landed: the qr and KV record stores after it are read only
    # past this launch, and the publish's vmcnt(0) would wait on them too
    if const_expr(not tok_par):
        publish(c, c["qrdy"], t * 16)  # 16 pairs (128 B) a flag
    if const_expr(index):
        # the bf16 qr, SGLang's indexer's input (an index source's K1)
        if tid < 160:
            words = [
                fx.Vector.from_elements([ys0[2 * i], ys0[2 * i + 1]], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
                for i in range(2)
            ] + [
                fx.Vector.from_elements([ys1[2 * i], ys1[2 * i + 1]], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
                for i in range(2)
            ]
            bo.buffer_store(
                fx.Vector.from_elements(words, fx.Int32),
                rsrc(a["qr_out"]),
                tg * (Q_RANK // 2) + 4 * tid,
            )
            if const_expr(tok_par):
                # token parallel: the peer's row as plain bf16 words in QRG's first half
                # (no tag a pair: half the XGMI bytes); its flag pair follows below
                for p in range_constexpr(c["d"].tp):
                    if c["rank"] != p:
                        bo.buffer_store(
                            fx.Vector.from_elements(words, fx.Int32),
                            rsrc(c["qr_dsts"][p].value),
                            tg * (Q_RANK // 2) + 4 * tid,
                            cache_modifier=CM_SYS,
                        )
        if const_expr(tok_par):
            # the row is whole: drain this CTA's stores, then 8 copies of its flag pair
            # (128 B apart) in QRG's spare half (pairs s*Q_RANK//4 .. +8*s*16)
            rocdl.s_waitcnt(vmcnt=0)
            lds_barrier()
            if tid < 8:
                s_n = c["S"]
                for p in range_constexpr(c["d"].tp):
                    if c["rank"] != p:
                        c["mb"].put(
                            preg(c["qr_dsts"][p].value, 0, "qrg"),
                            s_n * (Q_RANK // 4) + tid * (s_n * 16) + tg * 16,
                            1,
                        )
    # ---- kv: this thread's pair (2 kvt, 2 kvt + 1), fp32 rounding as SGLang's V4 K store
    if tid >= 256:
        kvt = tid - 256
        pk = [fx.ptr_load(red + 16 + w) for w in range(8)]
        tk = ((pk[0] + pk[4]) + (pk[2] + pk[6])) + ((pk[1] + pk[5]) + (pk[3] + pk[7]))
        rk = hw_rsq(
            div_rn(tk, fx.Float32(float(KV_DIM)), fx.Float32(1.0 / KV_DIM))
            + fx.Float32(EPS)
        )
        kw = [bf_lo(kwv), bf_hi(kwv)]
        xk = [xk2[0], xk2[1]]
        jr = kvt - NOPE // 2
        is_rope = jr >= 0
        kn = [(xk[j] * rk) * kw[j] for j in range(2)]
        e0 = is_rope.select(fma(kn[0], cs_kv, -(kn[1] * sn_kv)), kn[0])
        e1 = is_rope.select(fma(kn[0], sn_kv, kn[1] * cs_kv), kn[1])
        # record quant of the nope dims: a 64-block = 32 threads (half a wave)
        amax = butterfly(fx.max(abs(e0), abs(e1)), (1, 2, 4, 8, 16), fx.max)
        rcode = ceil_exp(
            div_rn(
                fx.max(amax, fx.Float32(1e-4)),
                fx.Float32(448.0),
                fx.Float32(1.0 / 448.0),
            )
        )
        inv = mx_mul(rcode)
        q0 = clamp_fp8(e0 * inv)
        q1 = clamp_fp8(e1 * inv)
        n0 = xshfl(q0, 1)
        n1 = xshfl(q1, 1)
        word = fp8_pack4(q0, q1, n0, n1)
        rope_word = (
            fx.Vector.from_elements([e0, e1], fx.Float32)
            .to(fx.BFloat16)
            .bitcast(fx.Int32)[0]
        )
        blk = a["swa_block"]
        sblock = slot_kv // blk
        soff = slot_kv % blk
        base = a["swa"] + fx.Int64(sblock) * fx.Int64(a["swa_stride"])
        # one page buffer descriptor and 32-bit word offsets: the generic 64-bit stores
        # paid an address add each; the 8 scale bytes sit at blk * DATA + soff * 8
        rb = rsrc(base)
        wbase = (soff * DATA) // 4
        sc_at = blk * DATA + soff * 8
        if const_expr(not tok_par):
            # a 64-dim block's 32-thread leader writes its own scale byte (byte 7 is the
            # pad): no LDS pack and no CTA barrier for a token
            if slot_kv >= 0:
                if kvt < NOPE // 2:
                    if kvt % 2 == 0:
                        bo.buffer_store(word, rb, wbase + kvt // 2)
                else:
                    bo.buffer_store(
                        rope_word, rb, wbase + (NOPE + 4 * (kvt - NOPE // 2)) // 4
                    )
                if kvt % 32 == 0:
                    if kvt < NOPE // 2:
                        bo.buffer_store(fx.Int8(rcode & 0xFF), rb, sc_at + kvt // 32)
                    elif kvt == NOPE // 2:
                        bo.buffer_store(fx.Int8(0), rb, sc_at + 7)
        else:
            # token parallel: the peer KG push packs the 7 codes in LDS (``record_scales``)
            if (kvt % 32 == 0) & (kvt < NOPE // 2):
                fx.ptr_store(rcode.bitcast(fx.Float32), red + 8 + kvt // 32)
            if slot_kv >= 0:
                if kvt < NOPE // 2:
                    if kvt % 2 == 0:
                        bo.buffer_store(word, rb, wbase + kvt // 2)
                else:
                    bo.buffer_store(
                        rope_word, rb, wbase + (NOPE + 4 * (kvt - NOPE // 2)) // 4
                    )
            # the record to every other rank's KG (``record_from``), a pad row's too
            nope = kvt < NOPE // 2
            w = nope.select(word, rope_word)
            kat = nope.select(kvt // 2, DATA // 4 - ROPE // 2 + (kvt - NOPE // 2))
            if const_expr(c["d"].tp == 2):
                # TP2: the one peer is the other rank; a select, not a loop over p with
                # a runtime rank test
                d0, d1 = c["kv_dsts"][0], c["kv_dsts"][1]
                dst = Addr(
                    d0.region, d0.space, (c["rank"] == 0).select(d1.value, d0.value)
                )
                if (kvt % 2 == 0) | (kvt >= NOPE // 2):
                    c["mb"].put_words(dst, tg * KG_WORDS + kat, [w])
            else:
                for p in range_constexpr(c["d"].tp):
                    if c["rank"] != p:
                        if (kvt % 2 == 0) | (kvt >= NOPE // 2):
                            c["mb"].put_words(c["kv_dsts"][p], tg * KG_WORDS + kat, [w])
    # the record's two scale words, from the 7 codes ``stage_qkv`` put in ``red``
    if const_expr(tok_par):
        lds_barrier()
        if tid == 256:
            if const_expr(c["d"].tp == 2):
                d0, d1 = c["kv_dsts"][0], c["kv_dsts"][1]
                dst = Addr(
                    d0.region, d0.space, (c["rank"] == 0).select(d1.value, d0.value)
                )
                c["mb"].put_words(dst, tg * KG_WORDS + DATA // 4, record_scales(red))
            else:
                for p in range_constexpr(c["d"].tp):
                    if c["rank"] != p:
                        c["mb"].put_words(
                            c["kv_dsts"][p],
                            tg * KG_WORDS + DATA // 4,
                            record_scales(red),
                        )
            if slot_kv >= 0:
                blk = a["swa_block"]
                soff = slot_kv % blk
                base = a["swa"] + fx.Int64(slot_kv // blk) * fx.Int64(a["swa_stride"])
                bo.buffer_store(
                    fx.Vector.from_elements(record_scales(red), fx.Int32),
                    rsrc(base),
                    (blk * DATA + soff * 8) // 4,
                )


def record_scales(red):
    """The record's two scale words, from the 7 codes ``stage_qkv`` put in ``red``."""
    sb = [fx.ptr_load(red + 8 + b).bitcast(fx.Int32) for b in range(7)]
    w0 = sb[0] | (sb[1] << 8) | (sb[2] << 16) | (sb[3] << 24)
    w1 = sb[4] | (sb[5] << 8) | (sb[6] << 16)
    return [w0, w1]


@flyc.jit
def record_from(c, kg, t):
    """Row t, another rank's: its window record from KG -> its slot. Two tagged pairs
    (16 B) a poll and an 8 B store a thread: 72 data chunks, then the two scale words.
    The slot load is issued before the peer poll, so the two cold round trips overlap."""
    tid = c["tid"]
    a = c["args"]
    nq = KG_WORDS // 2  # 73 two-pair chunks
    # the row's slot: uniform scalar load outside the branch, so the record's
    # descriptor stays an SGPR (see stage_qkv)
    slot = ld_i32_s(a["slot"], a["slot_words"] * t)
    if tid < nq:
        (w0, w1) = c["mb"].poll([(kg, t * KG_WORDS + 2 * tid, 2)])[0]
        if slot >= 0:
            blk = a["swa_block"]
            sblock = slot // blk
            soff = slot % blk
            base = a["swa"] + fx.Int64(sblock) * fx.Int64(a["swa_stride"])
            data = tid < DATA // 8  # the 72 data chunks; the last chunk is the scales
            off = data.select(soff * DATA + 8 * tid, blk * DATA + soff * 8)
            bo.buffer_store(
                fx.Vector.from_elements([w0, w1], fx.Int32),
                rsrc(base),
                off // 4,
            )


@flyc.jit
def qr_from(c, qrg, t):
    """Row t, another rank's: its bf16 qr from QRG -> ``qr_out``.  The producer stores
    the row as plain bf16 words in QRG's first half and one flag pair per copy in its
    spare half: one thread polls the row's flag (copy ``bid % 8``), then 160 threads
    copy the row's 640 words (16 B each) in natural order."""
    tid = c["tid"]
    nq = Q_RANK // 2
    s_n = c["S"]
    if tid == 0:
        c["mb"].poll(
            [
                (
                    qrg,
                    s_n * (nq // 2) + (c["bid"] % 8) * (s_n * 16) + t * 16,
                    1,
                )
            ]
        )
    lds_barrier()
    if tid < nq // 4:
        bo.buffer_store(
            fx.Vector(
                bo.buffer_load(
                    rsrc(qrg.value),
                    t * nq + 4 * tid,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_SYS,
                )
            ),
            rsrc(c["args"]["qr_out"]),
            t * nq + 4 * tid,
        )


def token_par_context(c, own, t0, rank, bases, sym, pl):
    """Point the front at token parallel (``token_par``): its rows t0 .. t0 + own,
    the peers' gather regions it pushes to, and QG / QGS, where wq_b reads every
    row's q latent."""
    c |= {
        "tok_par": True,
        "own": own,
        "t0": t0,
        "rank": rank,
        "poll": c["mb"].poll,
        "q_dsts": [(preg(b, pl["qg"], "qg"), preg(b, pl["qgs"], "qgs")) for b in bases],
        "kv_dsts": [preg(b, pl["kg"], "kg") for b in bases],
        "qr_dsts": [preg(b, pl["qrg"], "qrg") for b in bases],
        "qg": preg(sym, pl["qg"], "qg"),
        "qgs": preg(sym, pl["qgs"], "qgs"),
    }


# ---------------------------------------------------------------- wq_b


def wqb_rope(c, task0, pos_t, n, nt):
    """Return (cos, sin) of this thread's rope pair for ``stage_wqb``'s epilogue."""
    a = c["args"]
    pt = nt * (ROWS // 2)  # row pairs a token across the CTA's tasks
    q = c["tid"] % (n * pt) % pt
    k = q // (ROWS // 2)
    rp = q % (ROWS // 2)
    dim = ((nt * task0 + k) * ROWS + 2 * rp) % HEAD_DIM
    jj = fx.max((dim - NOPE) >> 1, 0)
    return ld_f32(a["cos_sin"], pos_t * ROPE + jj), ld_f32(
        a["cos_sin"], pos_t * ROPE + HALF + jj
    )


def wqb_pos(c, t0, n, nt):
    """Return this thread's token position for ``stage_wqb``'s epilogue."""
    pt = nt * (ROWS // 2)
    tl = fx.min((c["tid"] % (n * pt)) // pt, n - 1)
    return ld_i32(c["args"]["pos"], 2 * (t0 + tl))


WQB_STEPS = Q_RANK // 128


def wqb_loads(c, w, ws, task0, nt, pred=None, shuffled=False):
    """This wave's K steps of one wq_b task: ``WAVES // nt`` waves a task, each taking
    its own slice of K (no wave sums the whole K), so each weight step is read once
    instead of once per wave and every wave's chain is independent.  A CTA's ``nt``
    tasks are contiguous 16-row blocks, so its Q rows are contiguous in a token."""
    wave = c["wave"]
    nw = WAVES // nt
    task = nt * task0 + wave // nw
    part = wave % nw
    lo = (part * WQB_STEPS) // nw
    hi = ((part + 1) * WQB_STEPS) // nw
    maxs = -(-WQB_STEPS // nw)
    exact = WQB_STEPS % nw == 0
    if const_expr(pred is None):
        r_w, r_ws = rsrc(w), rsrc(ws)
        masked = False
    else:
        nb = pred.select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
        r_w, r_ws = rsrc(w, nb), rsrc(ws, nb)
        masked = True
    out = []
    for i in range_constexpr(maxs):
        st = fx.min(lo + i, WQB_STEPS - 1)
        if exact:
            rw, rws = r_w, r_ws
        else:
            valid = lo + i < hi
            if masked:
                valid = pred & valid
            nb = valid.select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
            rw, rws = rsrc(w, nb), rsrc(ws, nb)
        out.append(_step_load(c, rw, rws, Q_RANK, task * ROWS, st, shuffled=shuffled))
    return out


@flyc.jit
def stage_wqb(c, task0, ops, t0, n, rope, last=False):
    """Run the CTA's wq_b tasks: waves 2k and 2k+1 take the two K halves of task k,
    their partials summed in wave order, then bf16 and GPT-J RoPE of dims 448.., store
    q.  ``last``: the CTA's final tile, so nothing in this launch reads ``red`` / ``qxl``
    after it (no closing barrier)."""
    tid, lane, wave, red, d = c["tid"], c["lane"], c["wave"], c["red"], c["d"]
    a = c["args"]
    nt = d.wqb_tasks // BLOCKS
    nw = WAVES // nt
    part = wave % nw
    k_wave = wave // nw
    lo = (part * WQB_STEPS) // nw
    hi = ((part + 1) * WQB_STEPS) // nw
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for i, op in enumerate(ops):
        st = fx.min(lo + i, WQB_STEPS - 1)
        live = None if const_expr(WQB_STEPS % nw == 0) else (lo + i < hi)
        acc = _step_mfma(c, WQB_STEPS, c["qxl"], c["qxsl"], st, op, acc, live, n)
    fx.ptr_store(acc, red + ((k_wave * nw + part) * 64 + lane) * 4)
    # red is LDS: a workgroup barrier orders the hand-off; a device-scope release
    # fence would drain the wq_b weight streams and q stores still in flight
    lds_barrier()
    pt = nt * (ROWS // 2)  # row pairs a token across the CTA's tasks
    if tid < n * pt:
        tl = tid // pt
        q = tid % pt
        k = q // (ROWS // 2)
        rp = q % (ROWS // 2)
        t = plus(t0, tl)
        r0 = (nt * task0 + k) * ROWS + 2 * rp
        # rows 2 rp and 2 rp + 1 are one lane's adjacent accumulators: one 8 B load a
        # wave, summed in wave order p = 0 .. nw - 1
        rl = 16 * (rp // 2) + tl
        e = 2 * (rp % 2)
        v0 = fx.Float32(0.0)
        v1 = fx.Float32(0.0)
        for p in range_constexpr(nw):
            v = fx.ptr_load(
                red + (((k * nw + p) * 64 + rl) * 4 + e),
                result_type=fx.Vector.make_type(2, fx.Float32),
            )
            v0 = v0 + v[0]
            v1 = v1 + v[1]
        v0 = bf16_round(v0)
        v1 = bf16_round(v1)
        is_rope = r0 % HEAD_DIM >= NOPE
        cs, sn = rope
        e0 = is_rope.select(v0 * cs - v1 * sn, v0)
        e1 = is_rope.select(v0 * sn + v1 * cs, v1)
        word = (
            fx.Vector.from_elements([e0, e1], fx.Float32)
            .to(fx.BFloat16)
            .bitcast(fx.Int32)[0]
        )
        bo.buffer_store(word, rsrc(a["q"]), (t * d.q_rows + r0) // 2)
    if const_expr(not last):
        # the next tile reuses red (its LDS reads must be done)
        lds_barrier()


# ---------------------------------------------------------------- kernel


def front_lds(s: int, d: Dims):
    """K1's LDS (the attention front's stages)."""
    rows = tile_rows(s)
    wqb_per_cta = d.wqb_tasks // BLOCKS

    @fx.struct
    class FrontLds:
        red: fx.Array[fx.Float32, wqb_per_cta * RED + 16, 16]
        qxl: fx.Array[fx.Int32, rows * lds_row(QX_WORDS), 16]
        qxsl: fx.Array[fx.Int32, rows * lds_row(Q_RANK // 32), 16]
        xl: fx.Array[fx.Int32, rows * lds_row(X_WORDS), 128]
        xsl: fx.Array[fx.Int32, rows * lds_row(X_GROUPS), 128]

    return FrontLds


def front_context(key, lds, args: dict, scratch, tag, layout=None) -> dict:
    """Return the front stages' context: LDS views, mailbox, scratch regions and arguments."""
    s, d = key.tokens, Dims(key.tp)
    tid = fx.thread_idx.x
    c = {
        "S": s,
        "tid": tid,
        "bid": fx.block_idx.x,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": lds.red.ptr,
        "xl": lds.xl.ptr,
        "xsl": lds.xsl.ptr,
        "qxl": lds.qxl.ptr,
        "qxsl": lds.qxsl.ptr,
        "mb": Mailbox(tag),
        "d": d,
        "swa_width": key.swa_width,
        "shuffled": key.shuffled,
        "ldbf": lambda ptr, i: fx.Float32(
            fx.BFloat16(bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.bf16))
        ),
        "args": args,
    }
    for region, (off, _) in (layout or front_scratch(s, d)).items():
        c[region] = scratch + fx.Int64(off)
    return c


@flyc.jit
def qx8_regs(c, t0, n):
    """Issue loads of the q latent's MXFP8 rows t0 .. t0 + n as 16 B items: exactly
    n * (QX_WORDS / 4) word items and n * (Q_RANK / 32 / 4) code items. ``rows_loads``
    reads 32 KB for a 16-row tile (its clamped rows over-read row n - 1) where 22.5 KB
    is live; a thread past the items re-reads the last item, one address a wave."""
    tid = c["tid"]
    out = []
    for base, width in ((c["qx8"], QX_WORDS), (c["qx8s"], Q_RANK // 32)):
        w4 = width // 4
        items = n * w4
        r = rsrc(base)
        regs = []
        for i in range_constexpr(-(-items // THREADS)):
            u = fx.min(tid + THREADS * i, items - 1)
            regs.append(
                fx.Vector(
                    bo.buffer_load(
                        r,
                        (t0 + u // w4) * width + 4 * (u % w4),
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
            )
        out.append(regs)
    return out


@flyc.jit
def qx8_store(c, regs, n):
    """Store ``qx8_regs``' items into the LDS q rows 0 .. n, then the CTA barrier."""
    tid = c["tid"]
    for (dst, width, lrow), rlist in zip(
        (
            (c["qxl"], QX_WORDS, lds_row(QX_WORDS)),
            (c["qxsl"], Q_RANK // 32, lds_row(Q_RANK // 32)),
        ),
        regs,
    ):
        w4 = width // 4
        items = n * w4
        for i in range_constexpr(len(rlist)):
            u = tid + THREADS * i
            if u < items:
                fx.ptr_store(rlist[i], dst + (u // w4) * lrow + 4 * (u % w4))
    # LDS hand-off only (the next wq_b MFMA reads qxl / qxsl)
    lds_barrier()


@flyc.jit
def copy_qg_tile(c, t0, n):
    """Rows t0 .. t0 + n of the QG / QGS peer regions -> LDS qxl/qxsl, two tagged
    pairs (16 B) a poll: the producer's ``put_words([w0, w1])`` writes exactly those
    16 B chunks, so the copy issues half the loads and LDS stores of 8 B pairs (6
    poll specs a thread for a 16-row tile, one round), system scope (XGMI coherent)."""
    tid = fresh(c["tid"])
    nq = n * (QX_WORDS // 2)  # 2-word chunks of the tile
    ns = n * (QX_GROUPS // 2)
    kq = -(-nq // THREADS)
    ks = -(-ns // THREADS)
    specs = []
    for i in range_constexpr(kq):
        u = tid + THREADS * i
        specs.append((c["qg"], t0 * QX_WORDS + 2 * fx.min(u, nq - 1), 2))
    for i in range_constexpr(ks):
        u = tid + THREADS * i
        specs.append((c["qgs"], t0 * QX_GROUPS + 2 * fx.min(u, ns - 1), 2))
    got = c["mb"].poll_masked(specs)
    e = 0
    for i in range_constexpr(kq):
        u = tid + THREADS * i
        if u < nq:
            fx.ptr_store(
                fx.Vector.from_elements([got[e][0], got[e][1]], fx.Int32),
                c["qxl"]
                + (u // (QX_WORDS // 2)) * lds_row(QX_WORDS)
                + 2 * (u % (QX_WORDS // 2)),
            )
        e += 1
    for i in range_constexpr(ks):
        u = tid + THREADS * i
        if u < ns:
            fx.ptr_store(
                fx.Vector.from_elements([got[e][0], got[e][1]], fx.Int32),
                c["qxsl"]
                + (u // (QX_GROUPS // 2)) * lds_row(QX_GROUPS)
                + 2 * (u % (QX_GROUPS // 2)),
            )
        e += 1
    # LDS hand-off only: every row's copy is in place before wq_b reads
    lds_barrier()


@flyc.jit
def x8_dma(c, t0, n):
    """Stage tokens t0 .. t0 + n's X8 / X8S rows from L2 straight into the LDS xl / xsl
    rows with the CDNA4 global->LDS copy (``buffer_load_to_lds``): a wave writes its 64
    contiguous 16 B items at a wave-uniform 1 KiB-aligned LDS base, so the whole copy is
    one instruction a 16 B item (the LDS item index is ``u = 512 i + tid``), with no
    VGPR data path and no separate LDS store.  An ``xl`` row is 321 items (1284 words),
    an ``xsl`` row 41 (164 words)."""
    tid = c["tid"]
    for base, r, width, lrow in (
        (c["xl"], rsrc(c["x8"]), X_WORDS, lds_row(X_WORDS)),
        (c["xsl"], rsrc(c["x8s"]), X_GROUPS, lds_row(X_GROUPS)),
    ):
        items = lrow // 4  # 16 B items a row, pad included
        wq = width // 4  # the row's 16 B items in X8 / X8S
        for i in range_constexpr(-(-16 * items // THREADS)):
            # the wave's LDS base: item 64 wave + 512 i (the DMA adds lane * 16 B);
            # add_offset counts i32 elements, so 4 * item is the byte offset / 4
            at = fx.Int32(
                rocdl.readfirstlane(T.i32, fx.Int32(4 * (THREADS * i + 64 * c["wave"])))
            )
            lds_p = fx.to_llvm_ptr(fx.add_offset(base, at))
            u = tid + THREADS * i
            row = u // items
            rel = u - row * items
            if u < n * items:
                p = fx.min(rel, wq - 1)
                rocdl.buffer_load_to_lds(
                    r, lds_p, 4 * ((t0 + row) * width + 4 * p), size_bytes=16
                )


@flyc.jit
def run_front(
    c,
    key,
    bid,
    x8_given=False,
    before_wqkv=None,
    after_wqkv=None,
    before_wqb=None,
    qkv_first=0,
):
    """Run the front's stages on this CTA; the seam publishes X8 before them.
    ``qkv_first``: the first CTA of the q / kv norms."""
    s = key.tokens
    # the wqkv GEMV takes all of K from X8, which the seam publishes
    assert x8_given
    wqb_tasks = Dims(key.tp).wqb_tasks
    a = c["args"]
    tiles = token_tiles(s)
    # wqkv_a and qkv on this rank's rows (token parallel), wq_b on the step's
    own = c.get("own", s)
    # wqkv's token tiles: the fewest tiles of at most TILE tokens, balanced (24 tokens is
    # 2 x 12, not 16 + 8: the critical CTA loads 25% less X8 and publishes fewer rows)
    nt_w = -(-own // TILE)
    base_w, rem_w = divmod(own, nt_w)
    wtiles = [
        (i * base_w + min(i, rem_w), base_w + (1 if i < rem_w else 0))
        for i in range(nt_w)
    ]
    wqb_per_cta = wqb_tasks // BLOCKS
    assert wqb_tasks % BLOCKS == 0
    n_wqkv = WQKV_TASKS  # a row tile a CTA, all of K in SGLang's order
    QKV0 = qkv_first
    WQB0 = 0
    waves, halves, order = wqkv_order(s)
    chains = waves
    dead = -(-chains // WAVES) * WAVES - chains
    # the chains' partials, and a dead wave's, fit ``red``
    assert (chains + dead) * 64 * 4 <= wqb_per_cta * RED

    # loads complete in issue order: each CTA issues its latency-critical loads first
    wqb_task = first_task(bid, WQB0)
    if const_expr(len(wtiles) == 1):
        units = n_wqkv
        wqkv_unit = first_task(bid, 0)
        has_wqkv = wqkv_unit < units
        unit = fx.min(wqkv_unit, units - 1)
        task = unit % n_wqkv
        # the key table on the CTAs past the wqkv units (``k1_plan``)
        kt_from = n_wqkv
        kt_step = BLOCKS - kt_from
    else:
        # a row tile's token tiles on CTAs task, task + n_wqkv, .. (ROCm/ATOM), not one in
        # turn.  The unit rotation puts the CTAs outside the wqkv units on the seam norm
        # CTAs [SLICES, SLICES + own): they publish xrdy, and a wqkv unit's 80 KB weight
        # burst would sit in their publish's vmcnt(0) and hold the whole GEMV behind it
        u = first_task(bid, SLICES + own)
        task = u % n_wqkv
        group = u // n_wqkv
        ctas = (BLOCKS - 1 - task) // n_wqkv + 1
        has_wqkv = group < fx.min(ctas, len(wtiles))
        # the key table on the CTAs without a tile, else past the first round
        kt_from = n_wqkv * len(wtiles) if n_wqkv * len(wtiles) < BLOCKS else n_wqkv
        kt_step = BLOCKS - kt_from

    def wqb_weights(pred=None):
        # waves 2k and 2k+1 take task k's two K halves
        return wqb_loads(
            c,
            a["wqb"],
            a["wqb_s"],
            wqb_task,
            wqb_per_cta,
            pred=pred,
            shuffled=c["shuffled"],
        )

    if const_expr(before_wqkv is not None):
        before_wqkv()
    slots = chain_slots(c, HIDDEN // 128, waves, 0, chains)
    # a row task one token tile reads is nontemporal; with several token tiles the same
    # 16 x K weights are read by each tile's CTA, so keep them L2-cacheable (the slice-free
    # group-1 CTAs warm them under it)
    kops = chain_loads(
        c,
        a["wqkv"],
        a["wqkv_s"],
        HIDDEN,
        task * ROWS,
        slots,
        has_wqkv,
        c["shuffled"],
        cache=0 if len(wtiles) > 1 else CM_NT,
    )
    if const_expr(after_wqkv is not None):
        after_wqkv()
    # one token tile: the wq_b weights here on a CTA without a wqkv tile (the qkv stage's polls
    # behind them land by then); a wqkv CTA's past its GEMV, as its barriers wait on every load
    early_wqb = len(wtiles) == 1
    if const_expr(early_wqb):
        bops = wqb_weights(wqkv_unit >= units)
    if const_expr(key.kt):
        # K2's key table on CTAs past the wqkv units; K2 reads it a launch later
        kt_first = bid - kt_from
        for t in range((kt_first >= 0).select(kt_first, fx.Int32(s)), s, kt_step):
            stage_kt(c, t)
    stamp(c, 35)
    poss = [wqb_pos(c, t0, n, wqb_per_cta) for t0, n in tiles]
    # the wq_b epilogue's RoPE tables: issued with the wqkv weights so their cold
    # load hides under the GEMV instead of the q wait's epilogue
    ropes = [
        wqb_rope(c, wqb_task, poss[ti], tiles[ti][1], wqb_per_cta)
        for ti in range(len(tiles))
    ]

    def x_stage(t0, n):
        # global->LDS copy of the tile's X8 / X8S rows, then the DMA wait and the CTA
        # barrier before the MFMAs (no VGPR data path, no ds_write)
        x8_dma(c, t0, n)
        rocdl.s_waitcnt(vmcnt=0)
        lds_barrier()

    if const_expr(len(wtiles) == 1):
        # wqkv_a: one row tile a CTA, all of K in LDS.  A CTA without a weight task skips
        # the block (xrdy flag polls, X8 staging, MFMAs, publish): it would only poll
        # flags and feed zeros to the MFMAs; its wq_b burst is already out (early_wqb).
        t0, n = wtiles[0]
        if has_wqkv:
            # one flag a token: ``publish_x8`` waits ``vmcnt(0)`` for the whole X8 row
            # before it publishes either half's flag
            await_flags(c, c["xrdy"], own, lambda u: WQKV_KPARTS * u)
            x_stage(t0, n)
            accs = stage_wqkv(c, kops, slots, n, halves)
            wqkv_publish(c, task, accs, slots, order, t0, n, has_wqkv)
            bops = wqb_weights()
    else:
        # wqkv_a: this CTA's tiles of its row tile, each on its own tokens' flags
        for ti in range_constexpr(len(wtiles)):
            t0, n = wtiles[ti]
            if has_wqkv & (fx.Int32(ti) % ctas == group):
                # one flag a token (``publish_x8`` waits for the whole row before either)
                await_flags(c, c["xrdy"], n, lambda u: WQKV_KPARTS * (t0 + u))
                x_stage(t0, n)
                # nothing assigned in a traced branch: FlyDSL yields no None
                wqkv_publish(
                    c,
                    task,
                    stage_wqkv(c, kops, slots, n, halves),
                    slots,
                    order,
                    t0,
                    n,
                    has_wqkv,
                )
        # the wq_b weights in flight through the wait on q
        bops = wqb_weights()

    stamp(c, 36)
    for t in range(first_task(bid, QKV0), own, BLOCKS):
        stage_qkv(c, t)

    stamp(c, 37)

    # wq_b: every task's rows for one token tile at a time
    if const_expr(before_wqb is not None):
        # work that does not wait on q: it runs while the qkv stage finishes
        before_wqb()
    # an index source's index query (``index_query``): a wq_b task a CTA, on wq_b's q rows.
    # Its weight loads go out after the q/kv norms: ``stage_qkv``'s qrdy publish drains
    # the wave's vector memory ops, so an earlier issue made the q hand-off wait for them
    # (they still stream through the gate / q wait and the first copy).
    chains = c.get("iq_chains")
    iq_ops = None
    # index sources that pack the FP4 query in stage_iq (a 32-column quant group a
    # CTA: no bf16 IQ round trip, no iqrdy, no run_iquant)
    iq_fused = const_expr(index_query.fused_quant(s, c.get("tok_par", False)))
    # this CTA's fused index group (-1: none).  Non-token-parallel builds run the
    # 128 groups on the CTAs with no wqkv unit and no qkv norm (the 48 slice CTAs,
    # the norms/gates/iw and the free pool): they reach the qrdy wait by ~8.5 us so
    # their 40 KB/CTA weight burst streams under it, while the qkv CTAs publish
    # qrdy last (~12.5 us) and would expose their whole burst after it.
    iq_task = bid
    if const_expr(chains is not None and iq_fused):
        lo1, hi1 = WQKV_TASKS, QKV0
        lo2 = QKV0 + own
        n1 = max(0, hi1 - lo1)
        n2 = max(0, BLOCKS - lo2)
        if n1 + n2 >= index_query.IQ_GROUPS:
            n2 = index_query.IQ_GROUPS - n1
            live = ((bid >= lo1) & (bid < hi1)) | ((bid >= lo2) & (bid < lo2 + n2))
            gg = (bid < hi1).select(bid - lo1, n1 + (bid - lo2))
            iq_task = live.select(gg, fx.Int32(-1))
        else:
            iq_task = bid - index_query.IQ_GROUPS
    if const_expr(chains is not None):
        assert index_query.IQ_TASKS == BLOCKS
        iq_load = index_query.iq_weights(
            c, a["iq_w"], a["iq_ws"], iq_task, chains, iq_fused
        )

        def iq_batch(b0):
            return iq_ops[b0 // index_query.IQ_BATCH]

    def index_tile(ti, t0, n, last):
        if const_expr(chains is not None):
            index_query.stage_iq(
                c, iq_task, chains, iq_batch, c["qxl"], c["qxsl"], c["iq"], t0, n,
                iq_fused,
            )  # fmt: skip
            # no iqrdy publish: a token-parallel build reduces its LDS partials and
            # exchanges its half-amaxes in run_iquant after the tile loop; a fused
            # build packs the FP4 query in stage_iq and never had one

    if const_expr(c.get("tok_par", False)):
        if const_expr(chains is not None):
            # the index query's weight stream overlaps the QG/QGS hand-off wait: the
            # peer rows land about 3 us after the first poll, so the 20 KB/CTA burst
            # streams into registers under that wait instead of after it (its loads are
            # older than the copy's flag load, and the flag is not current until later)
            iq_ops = [
                iq_load(b0) for b0 in range(0, len(chains[0]), index_query.IQ_BATCH)
            ]
        # every row's q latent from QG / QGS, where its owner's qkv put it.  Rank 1
        # takes the tiles in reverse: each rank's first tile is then all its own rows
        # (whose flags are written locally), so the peer's XGMI flag latency overlaps
        # the local tile's copy and wq_b instead of stalling the first copy.
        T = len(tiles)

        def tile_step(k, ti):
            t0, n = tiles[ti]
            copy_qg_tile(c, t0, n)
            if const_expr(k == 0):
                stamp(c, 38)
            # wq_b consumes the weight stream before the index query's iqrdy publish
            # (its vmcnt(0) would otherwise wait on the whole wq_b weight burst)
            stage_wqb(
                c,
                wqb_task,
                bops,
                t0,
                n,
                ropes[ti],
                last=(k + 1 == T) and chains is None,
            )
            index_tile(ti, t0, n, k + 1 == T)

        if c["rank"] == 0:
            for k in range_constexpr(T):
                tile_step(k, k)
        else:
            for k in range_constexpr(T):
                tile_step(k, T - 1 - k)
    else:
        if const_expr(chains is not None):
            # the index query's weight stream needs only iq_w (no xrdy-gated row): issue
            # it at the CTA's own earliest point, ahead of the qrdy poll's re-read, so
            # the free pool's iq_w fills the slice/norm HBM window and the late CTAs of
            # h5/h6 do not pay a contended xrdy poll RTT on the 37->38 path
            tid = c["tid"]
            qspecs = [(c["qrdy"], fx.min(tid, s - 1) * 16, 1)]
            first = fx.Vector.filled(2, 0, fx.Int32)
            if tid < s:
                first = c["mb"].poll_issue(qspecs)
            iq_ops = [
                iq_load(b0) for b0 in range(0, len(chains[0]), index_query.IQ_BATCH)
            ]
            # keep the weight loads at their issue point (the machine scheduler sinks
            # a lone hoisted batch back down to stage_iq's MFMA)
            rocdl.sched_barrier(0)
            if tid < s:
                c["mb"].poll_wait(qspecs, first)
            lds_barrier()
        else:
            await_flags(c, c["qrdy"], s, lambda u: u, stride=16)
        stamp(c, 38)
        regs = qx8_regs(c, *tiles[0])
        for ti in range_constexpr(len(tiles)):
            t0, n = tiles[ti]
            qx8_store(c, regs, n)
            if const_expr(ti + 1 < len(tiles)):
                regs = qx8_regs(c, *tiles[ti + 1])
            # wq_b consumes the weight stream before the index query's iqrdy publish
            # (its vmcnt(0) would otherwise wait on the whole wq_b weight burst)
            stage_wqb(
                c,
                wqb_task,
                bops,
                t0,
                n,
                ropes[ti],
                last=(ti + 1 == len(tiles)) and chains is None,
            )
            index_tile(ti, t0, n, ti + 1 == len(tiles))
    if const_expr(chains is not None and not iq_fused):
        index_query.run_iquant(c, a, s)
    stamp(c, 39)
