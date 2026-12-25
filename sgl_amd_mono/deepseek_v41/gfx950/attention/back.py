# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K2 ``back``: one DeepSeek-V4.1 attention layer from the rotated query to the
rank's wo_b partial, adapted from vLLM's mono decode (``attention/back.py``).

One launch a layer and rank runs split (flash-decoding over a chunk of a token's
keys from K1's key table, every head of the rank), combine (the chunks merged with
the sink, inverse GPT-J RoPE -> bf16 XO), wo_a (-> MXFP8 X8B) and wo_b (-> the
caller's hook); the stages hand off device-scope data behind tagged flags.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from sgl_amd_mono.common.mx import clamp_fp8
from sgl_amd_mono.common.ops import (
    CM_DEV,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    fp8_pack4,
    fresh,
    global_load,
    hw_exp2,
    hw_rcp,
    lane_gather,
    mfma_bf16,
    row_sum,
    rsrc,
    xshfl,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
)
from sgl_amd_mono.common.stamps import stamp
from sgl_amd_mono.deepseek_v41.gfx950.ops import first_task
from sgl_amd_mono.deepseek_v41.gfx950.stages.gemv import (
    ld_f32,
    lds_row,
)

from .device import Mailbox, fp8x8_bf16, ld_i32, mx_code, mx_mul, pow2
from .gemv import (
    RED,
    bf16_gemv_loads,
    bf16_gemv_mfmas,
    gemv_loads,
    gemv_mfmas,
    rows_loads,
    rows_store,
    words_loads,
    words_store,
)
from .plan import (
    COPIES,
    DATA,
    HALF,
    HEAD_DIM,
    HEAD_TILE,
    KEYS,
    NOPE,
    ROPE,
    ROWS,
    WOA_ROWS,
    Dims,
    cdiv,
    comb_heads,
    flag_copy,
    flag_stride,
    split_geom,
    tile_rows,
    token_tiles,
    woa_units,
)

_STREAM = fx.Stream(None)
NEG = -3.4028234663852886e38
LOG2E = 1.4426950408889634
# a raw record row in LDS, bytes: 576 data bytes + 7 f32 dim-group scales,
# padded to 158 i32 words: the QK raw store stays conflict-free (4 words/lane,
# 16 rows) and an 8-key PV32 group (two g lanes 8 rows apart) shifts by 16 banks,
# so the fp8 PV raw loads hit distinct banks in each 32-lane half-wave; the PV
# no longer unpacks a byte + pow2 per key and key-tile.
REC = DATA + 56
# a q row in LDS, i32 words: 512 bf16 + 16 B of pad, so rows do not alias banks
Q_ROW = HEAD_DIM // 2 + 4
P_PAD = 4  # i32 words past a P row: 8 B P loads of 16 head rows hit distinct bank pairs
# wo_a's K order: waves 0..3 / 4..7 take the two 16-row tiles, a K range each, summed in wave order
WOA_SPLIT_K = WAVES * ROWS // WOA_ROWS


class BackBuild(msgspec.Struct, frozen=True):
    tokens: int
    tp: int
    ratio: int  # 0: window only; 1 / 2: top-k over a compressed cache
    timeline: bool = False
    shuffled: bool = False  # wo_b in aiter's (16, 16) preshuffle (wo_a stays row-major)


def plus(t0, v):
    return v if isinstance(t0, int) and t0 == 0 else v + t0


def split_groups(d: Dims, s: int, ratio: int) -> int:
    """Head groups a (token, chunk) is split over (see ``split_geom``)."""
    return split_geom(d, s, ratio)[2]


def chunk_keys(d: Dims, s: int) -> int:
    """A split unit's keys at most: a 16-key tile a wave."""
    return 16 * WAVES


def p_row(ck: int) -> int:
    """A P row (one head's chunk of bf16 p) in LDS, i32 words."""
    return ck // 2 + P_PAD


@flyc.jit
def publish(c, region, i, stride=None):
    """This CTA's stores visible device-wide, then the flag pair (region, i); with
    ``stride``: each of its ``COPIES`` 128 B-spaced copies, a thread each, so
    the CTAs polling one handoff do not serialize on a single line."""
    rocdl.s_waitcnt(vmcnt=0)
    lds_barrier()  # the stores are drained; this barrier syncs the CTA before the flag
    if const_expr(stride is not None):
        if c["tid"] < COPIES:
            c["mb"].put(region, c["tid"] * stride + i, fx.Int32(1))
    elif c["tid"] == 0:
        c["mb"].put(region, i, fx.Int32(1))


@flyc.jit
def await_flags(c, region, n, index, first=None):
    """Thread u < n polls flag ``index(u)``; then the CTA proceeds."""
    tid = c["tid"]
    if tid < n:
        i = index(fx.min(tid, n - 1))
        if const_expr(first is None):
            c["mb"].poll([(region, i, 1)])
        else:
            c["mb"].poll_tag_wait(region, i, first)
    # CTA sync only: the polled flags are device-scope loads, and the data they
    # publish is read past a first-touch L1 miss; a device-scope fence here would
    # also drain the weight streams in flight
    lds_barrier()


@flyc.jit
def await_pairs(c, region, npairs, index):
    """Wait for ``npairs`` (even) consecutive flag pairs: thread u < npairs/2 polls
    two pairs (16 B) at ``index(u)``; then the CTA proceeds."""
    tid = c["tid"]
    n = npairs // 2
    if tid < n:
        c["mb"].poll([(region, index(fx.min(tid, n - 1)), 2)])
    lds_barrier()


def lds_barrier():
    """A barrier for an LDS hand-off only.

    ``gpu.barrier()`` lowers to a device-scope release/acquire fence around the
    barrier and so drains the wave's outstanding global loads and stores
    (``s_waitcnt vmcnt(0)``): a wo weight stream in flight would be waited on
    there.  A workgroup-scoped fence orders the LDS hand-off and nothing else."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="workgroup")
    rocdl.s_barrier()
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="workgroup")


# ---------------------------------------------------------------- keys


def kt_entry(c, t, k):
    """Token t's key k entry in K1's key table: slot | 1 << 31 for a compressed row,
    a window slot otherwise, -1 for none."""
    a = c["args"]
    # a table this launch wrote (``krdy``: an index source's) is read past the CU's cache
    cm = CM_DEV if const_expr("krdy" in c) else 0
    # every caller passes a key in [0, KEYS): chunks tile the table exactly
    return ld_i32(a["kt"], t * KEYS + k, cm)


def key_rec(c, t, k, val=None):
    """(data address, scale address, valid) of token t's key k from K1's key
    table (``val``: its entry, when the caller issued that load ahead of the Q
    burst): -1 reads a zero record (its scores are masked, its values zeros)."""
    a, ratio = c["args"], c["ratio"]
    if val is None:
        val = kt_entry(c, t, k)
    ok = val != fx.Int32(-1)
    slot = ok.select(val & fx.Int32(0x7FFFFFFF), fx.Int32(0))
    if const_expr(ratio > 0):
        is_c = ok & (val < 0)
        # a per-lane select of the two page-block args becomes an address-select +
        # global load (a vmcnt(0) stall behind the Q burst); pass both args through
        # an opaque move so they are loaded as scalars and selected in registers
        cb = fresh(a["comp_block"])
        sb = fresh(a["swa_block"])
        blk = is_c.select(cb, sb)
        stride = is_c.select(a["comp_stride"], a["swa_stride"])
        base = is_c.select(a["comp"], a["swa"])
    else:
        blk, stride, base = a["swa_block"], a["swa_stride"], a["swa"]
    b = slot // blk
    off = slot % blk
    page = base + fx.Int64(b) * stride
    z = a["zrec"]
    data = ok.select(page + fx.Int64(off * DATA), z)
    sc = ok.select(page + fx.Int64(blk * DATA + off * 8), z + fx.Int64(DATA))
    return data, sc, ok


def _scale_byte(scw, blk64):
    return (scw[blk64 // 4] >> (blk64 % 4 * 8)) & 0xFF


def _fp8_pair_f32(word, scale, hi):
    v = rocdl.cvt_scalef32_pk_f32_fp8(
        fx.Vector.make_type(2, fx.Float32),
        as_ir_value(fx.Int32(word)),
        as_ir_value(fx.Float32(scale)),
        hi,
    )
    v = fx.Vector(v)
    return [v[0], v[1]]


def _fp8x4_bf16(word, scale):
    """Four E4M3 of one dword times an f32 ``scale`` -> the two bf16x2 words
    (dims 0,1 and dims 2,3); exact for a power-of-two scale in range."""
    return tuple(
        fx.Vector(
            rocdl.cvt_scalef32_pk_bf16_fp8(
                T.bf16x2,
                as_ir_value(fx.Int32(word)),
                as_ir_value(fx.Float32(scale)),
                hi,
            )
        ).bitcast(fx.Int32)[0]
        for hi in (False, True)
    )


def pv_fp8(c, nkt, nht, dbase, wave, g, r16, prow):
    """PV over a unit's keys: wave ``wave`` dims 64 wave + 4 perm(r16) + dt, lane g
    keys 8 g + j of a 32-key tile, P from LDS.  The raw fp8 records are widened
    straight to bf16 with the key's 64-dim E8M0 scale (f32 in the ``sc`` LDS array,
    two 16 B loads for the lane's 8 keys) and transposed to the MFMA K order by
    v_perm_b32.

    K = 32 keys an MFMA (16x16x32, the QK's shape): 8 keys a lane, half the PV MFMAs
    and P loads of the 16-key shape.  The raw dim group ``perm(r16)`` is chosen so
    the MFMA output rows 4 g + e (A row r16 = 4 g + e) land at the dims the lane's
    natural 16-value order and the coalesced 16 B partial stores want: e = 0, 1 ->
    dims 8 g .. +7, e = 2, 3 -> dims 32 + 8 g .. +7 (no lane_gather)."""
    sl = c["sl"]
    ck = nkt * 16  # keys a chunk (the ``sc`` array's row)
    # row r16 = 4 g + e supplies output dims 32 (e // 2) + 8 g + 4 (e % 2) + dt
    perm = ((r16 >> 1) & 1) * 8 + (r16 >> 2) * 2 + (r16 & 1)
    accs = [
        [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)] for _ in range(nht)
    ]
    for kt32 in range_constexpr(nkt // 2):
        rb0 = sl["raw"] + (kt32 * 32 + 8 * g) * (REC // 4)
        # the lane's 8 keys (32 kt32 + 8 g .. +7) are contiguous in ``sc``
        scb = sl["sc"] + wave * ck + kt32 * 32 + 8 * g
        s4a = fx.ptr_load(scb, result_type=fx.Vector.make_type(4, fx.Float32))
        s4b = fx.ptr_load(scb + 4, result_type=fx.Vector.make_type(4, fx.Float32))
        scls = [
            s4a[0],
            s4a[1],
            s4a[2],
            s4a[3],
            s4b[0],
            s4b[1],
            s4b[2],
            s4b[3],
        ]
        bv = []
        for j in range_constexpr(8):
            rb = rb0 + j * (REC // 4)
            w = fx.ptr_load(rb + 16 * wave + perm)
            bv.append(_fp8x4_bf16(w, scls[j]))
        avs = []
        for dt in range_constexpr(4):
            hw = dt // 2
            sel = fx.Int32(0x07060302 if dt % 2 else 0x05040100)
            avs.append(
                fx.Vector.from_elements(
                    [
                        fx.Int32(rocdl.perm_b32(bv[2 * q + 1][hw], bv[2 * q][hw], sel))
                        for q in range(4)
                    ],
                    fx.Int32,
                ).bitcast(fx.BFloat16)
            )
        for ht2 in range_constexpr(nht):
            # 8 keys (8 g .. 8 g + 7) of head ht2 16 + r16, contiguous in the P row
            pb = fx.ptr_load(
                sl["p"] + (ht2 * HEAD_TILE + r16) * prow + (kt32 * 32 + 8 * g) // 2,
                result_type=fx.Vector.make_type(4, fx.Int32),
            ).bitcast(fx.BFloat16)
            for dt in range_constexpr(4):
                accs[ht2][dt] = fx.Vector(
                    rocdl.mfma_f32_16x16x32_bf16(
                        T.vec(4, T.f32), [avs[dt], pb, accs[ht2][dt]]
                    )
                )
    return accs


def pv_rope(c, nkt, nht, g, r16, prow):
    """PV over the rope dims (wave WAVES-1), V read back as bf16 from the raw rows.

    32 keys an MFMA (16x16x32, matching pv_fp8): 8 keys a lane, half the rope PV
    MFMAs and P loads; the same ``perm(r16)`` row mapping (dims 448 + 4 perm + dt)."""
    sl = c["sl"]
    perm = ((r16 >> 1) & 1) * 8 + (r16 >> 2) * 2 + (r16 & 1)
    accs = [
        [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)] for _ in range(nht)
    ]
    for kt32 in range_constexpr(nkt // 2):
        rb0 = sl["raw"] + (kt32 * 32 + 8 * g) * (REC // 4)
        bv = []
        for j in range_constexpr(8):
            bv.append(
                fx.ptr_load(
                    rb0 + j * (REC // 4) + NOPE // 4 + 2 * perm,
                    result_type=fx.Vector.make_type(2, fx.Int32),
                )
            )
        avs = []
        for dt in range_constexpr(4):
            hw = dt // 2
            sel = fx.Int32(0x07060302 if dt % 2 else 0x05040100)
            avs.append(
                fx.Vector.from_elements(
                    [
                        fx.Int32(rocdl.perm_b32(bv[2 * q + 1][hw], bv[2 * q][hw], sel))
                        for q in range(4)
                    ],
                    fx.Int32,
                ).bitcast(fx.BFloat16)
            )
        for ht2 in range_constexpr(nht):
            pb = fx.ptr_load(
                sl["p"] + (ht2 * HEAD_TILE + r16) * prow + (kt32 * 32 + 8 * g) // 2,
                result_type=fx.Vector.make_type(4, fx.Int32),
            ).bitcast(fx.BFloat16)
            for dt in range_constexpr(4):
                accs[ht2][dt] = fx.Vector(
                    rocdl.mfma_f32_16x16x32_bf16(
                        T.vec(4, T.f32), [avs[dt], pb, accs[ht2][dt]]
                    )
                )
    return accs


# ---------------------------------------------------------------- split


@flyc.jit
def stage_split(c, unit):
    """Flash-decoding over chunk ``(unit // ngrp) % nchunk``, head group
    ``unit % ngrp``, of token ``unit // (nchunk * ngrp)`` -> the unit's partial
    and (max, sum) per head.

    Wave ``kt`` takes keys 16 kt .. of the chunk, loaded and dequantized once,
    against the unit's head tiles; then wave ``w`` takes dims 64 w .. of the PV
    over every key and head of the unit."""
    tid, lane, wave, d, s = c["tid"], c["lane"], c["wave"], c["d"], c["S"]
    a, sl = c["args"], c["sl"]
    nchunk = c["nchunk"]
    ck, nchunk_g, ngrp = split_geom(
        d, s, c["ratio"]
    )  # head groups a unit is split over
    assert nchunk_g == nchunk
    t = unit // (nchunk * ngrp)
    ch = (unit // ngrp) % nchunk
    hg = unit % ngrp
    nkt = WAVES  # 16-key tiles a chunk, one a wave
    nht = d.head_tiles // ngrp  # head tiles this unit owns
    h0 = hg * nht * HEAD_TILE  # the unit's first head
    kt = wave
    g = lane // 16
    r16 = lane % 16
    k0 = ch * ck
    # q does not depend on the key table: in flight before an index source's wait
    qrow = nht * HEAD_TILE * HEAD_DIM // 8
    qbase = (t * d.q_rows + h0 * HEAD_DIM) // 2
    nq = cdiv(qrow, THREADS)
    assert qrow % THREADS == 0
    # the key table entry gates the record loads; a chunk past kv_len holds -1
    # entries, which read the zero record (scores masked to NEG, values zero).
    # The table load goes out ahead of the Q burst (a table this launch wrote, krdy,
    # is waited for first): loads retire in issue order, so waiting on the entry no
    # longer drains the Q loads, and the record burst follows the table math while
    # the Q rows are still in flight.
    key = k0 + kt * 16 + r16
    kval = None if const_expr("krdy" in c) else kt_entry(c, t, key)
    qv = []
    for i in range_constexpr(nq):
        qv.append(
            fx.Vector(
                bo.buffer_load(
                    rsrc(a["q"]),
                    qbase + (fresh(tid) + THREADS * i) * 4,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
        )
    if const_expr("krdy" in c):
        # an index source's table: this launch builds it after the indexer ran
        await_flags(c, c["krdy"], 1, lambda u: t)
        kval = kt_entry(c, t, key)
    data, sc, _okv = key_rec(c, t, key, kval)
    # lane g's 16 B slices: e4m3 dims 64 c + 16 g .., bf16 rope dims 32 c + 8 g ..
    # (an absent key past kv_len reads the zero record: -1 in the key table, and
    # every unit runs its body, so a dead chunk masks every key and writes its own
    # (unused) partial/pstat/srdy slots -- the combine folds (NEG, 0) and zeros as
    # the identity, so no unit has to wait on kv_len to know whether to skip)
    # The records are issued before the Q stores: the Q store's waitcnt only needs
    # the Q loads (the sched_barrier keeps the records behind it in issue order but
    # out of its wait), so their latency overlaps the Q store + barrier.
    scw = global_load(sc, words=2)
    nope = [
        global_load(data + fx.Int64(64 * c4 + 16 * g), words=4)
        for c4 in range(NOPE // 64)
    ]
    rope = [
        global_load(data + fx.Int64(NOPE + (cc * 32 + 8 * g) * 2), words=4)
        for cc in range(ROPE // 32)
    ]
    rocdl.sched_barrier(0)
    # 16 B Q chunk u = tid + 512 i at head (u // 64) + 8 i, words (u % 64) * 4
    for i in range_constexpr(nq):
        fx.ptr_store(
            qv[i],
            sl["q"] + ((tid >> 6) + 8 * i) * Q_ROW + (tid & 63) * 4,
        )
    lds_barrier()
    stamp(c, 5)
    # QK: MFMA K chunk 2 c + h is nope dims 64 c + 16 g + 8 h .., q read in the same order
    scale = a["qk_scale"].bitcast(fx.Float32)
    st = sl["st"]
    rawb = sl["raw"] + (kt * 16 + r16) * (REC // 4)
    zero4 = fx.Vector.filled(4, 0.0, fx.Float32)
    # two K-half accumulator chains (the two h2 halves, rope 0/1), summed once at
    # the end: one serial 16-MFMA dependency chain per head tile otherwise
    accs0 = [zero4 for _ in range(nht)]
    accs1 = [zero4 for _ in range(nht)]
    for c4 in range_constexpr(NOPE // 64):
        ksc = pow2(_scale_byte(scw, c4))
        if g == 0:
            fx.ptr_store(ksc, sl["sc"] + c4 * ck + kt * 16 + r16)
        # one 32 B LDS read per head tile: both h2 halves of this c4 are adjacent
        # in the Q row (dims 64 c4 + 16 g .. 16 words), halving the Q operand loads
        q8 = [
            fx.ptr_load(
                sl["q"] + (ht * HEAD_TILE + r16) * Q_ROW + 32 * c4 + 8 * g,
                result_type=fx.Vector.make_type(8, fx.Int32),
            )
            for ht in range_constexpr(nht)
        ]
        for h2 in range_constexpr(2):
            kw = fp8x8_bf16(nope[c4][2 * h2], nope[c4][2 * h2 + 1], ksc).bitcast(
                fx.BFloat16
            )
            accs = accs0 if h2 == 0 else accs1
            for ht in range_constexpr(nht):
                qw = fx.Vector.from_elements(
                    [q8[ht][4 * h2 + i] for i in range(4)], fx.Int32
                )
                accs[ht] = mfma_bf16(kw, qw.bitcast(fx.BFloat16), accs[ht])
        # the raw row slice to LDS for the PV as soon as the QK has consumed it:
        # it drains under the remaining QK MFMAs instead of after them
        fx.ptr_store(nope[c4], rawb + (64 * c4 + 16 * g) // 4)
    for cc in range_constexpr(ROPE // 32):
        kw = rope[cc].bitcast(fx.BFloat16)
        accs = accs0 if cc == 0 else accs1
        for ht in range_constexpr(nht):
            qb = sl["q"] + (ht * HEAD_TILE + r16) * Q_ROW
            qw = fx.ptr_load(
                qb + (NOPE + cc * 32 + 8 * g) // 2,
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
            accs[ht] = mfma_bf16(kw, qw.bitcast(fx.BFloat16), accs[ht])
        fx.ptr_store(rope[cc], rawb + (NOPE + (cc * 32 + 8 * g) * 2) // 4)
    accs = [accs0[ht] + accs1[ht] for ht in range_constexpr(nht)]
    # scores of keys 4 g + i (C rows), head r16 of a tile (C column): the four key
    # table entries (16 B, aligned) are this lane's rows' validity, no gather
    cm_kt = CM_DEV if const_expr("krdy" in c) else 0
    kt4 = fx.Vector(
        bo.buffer_load(
            rsrc(a["kt"]),
            t * KEYS + k0 + kt * 16 + 4 * g,
            vec_width=4,
            dtype=T.i32,
            cache_modifier=cm_kt,
        )
    )
    valid = [kt4[i] != fx.Int32(-1) for i in range(4)]
    svs = []
    for ht in range_constexpr(nht):
        sv = [valid[i].select(accs[ht][i] * scale, fx.Float32(NEG)) for i in range(4)]
        mw = butterfly(
            fx.max(fx.max(sv[0], sv[1]), fx.max(sv[2], sv[3])), (32, 16), fx.max
        )
        if g == 0:
            fx.ptr_store(mw, st + (ht * nkt + kt) * HEAD_TILE + r16)
        svs.append(sv)
    # LDS-only hand-off of the QK scores (a device fence would drain loads in flight)
    lds_barrier()
    lst = st + nht * HEAD_TILE * nkt
    for ht in range_constexpr(nht):
        # the four g lanes each read nkt/4 of the waves' maxes and the butterfly
        # folds them: every lane gets the chunk max with a quarter of the LDS reads
        mq = nkt // 4
        mv = [
            fx.ptr_load(st + (ht * nkt + g * mq + j) * HEAD_TILE + r16)
            for j in range_constexpr(mq)
        ]
        m = mv[0]
        for j in range_constexpr(1, mq):
            m = fx.max(m, mv[j])
        m = butterfly(m, (32, 16), fx.max)
        sv = svs[ht]
        p = [valid[i].select(hw_exp2(sv[i] - m), fx.Float32(0.0)) for i in range(4)]
        lw = (p[0] + p[2]) + (p[1] + p[3])
        lw = lw + xshfl(lw, 32)
        lw = lw + xshfl(lw, 16)
        pw = fx.Vector.from_elements(p, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
        pbase = sl["p"] + (ht * HEAD_TILE + r16) * p_row(ck) + (kt * 16 + 4 * g) // 2
        fx.ptr_store(fx.Vector.from_elements([pw[0], pw[1]], fx.Int32), pbase)
        if g == 0:
            fx.ptr_store(lw, lst + (ht * nkt + kt) * HEAD_TILE + r16)
    lds_barrier()
    # PV: wave w dims 64 w + 4 r16 + dt (an LDS word holds a key's four), lane g keys 4 g + j
    is_rope = wave == WAVES - 1
    dbase = 64 * wave
    prow = p_row(ck)
    zero4 = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
    pv_accs = [[v for v in zero4] for _ in range(nht)]
    if is_rope:
        pv_accs = pv_rope(c, nkt, nht, g, r16, prow)
    else:
        pv_accs = pv_fp8(c, nkt, nht, dbase, wave, g, r16, prow)
    stamp(c, 6)
    # the (max, sum) reduction after the PV: wave 0 no longer delays every wave's
    # PV start behind its 16/32-thread st/lst reduction; the publish waitcnt below
    # drains this store with the partials
    if tid < nht * HEAD_TILE:
        hts = tid // HEAD_TILE
        hr = tid % HEAD_TILE
        mv = [fx.ptr_load(st + (hts * nkt + j) * HEAD_TILE + hr) for j in range(nkt)]
        lv = [fx.ptr_load(lst + (hts * nkt + j) * HEAD_TILE + hr) for j in range(nkt)]
        mm = mv[0]
        ll = lv[0]
        for j in range_constexpr(1, nkt):
            mm = fx.max(mm, mv[j])
            ll = ll + lv[j]
        bo.buffer_store(
            fx.Vector.from_elements([mm, ll], fx.Float32),
            rsrc(c["pstat"]),
            ((t * nchunk + ch) * d.heads + h0 + tid) * 2,
            cache_modifier=CM_DEV,
        )
    # partial[t][ch][head][dim] bf16, natural dim order: the PV dim permutation makes
    # lane (g, r16)'s 16 accumulator values dims 8 g .. +7 (i = 0, 1) and
    # 32 + 8 g .. +7 (i = 2, 3), so the four g lanes write 64 contiguous B a store
    # (whole 32 B sectors) with no lane_gather
    for ht2 in range_constexpr(nht):
        hh = h0 + ht2 * HEAD_TILE + r16
        words = []
        for i in range_constexpr(4):
            v4 = fx.Vector.from_elements(
                [pv_accs[ht2][dt][i] for dt in range(4)], fx.Float32
            )
            w2 = v4.to(fx.BFloat16).bitcast(fx.Int32)
            words += [w2[0], w2[1]]
        off = (((t * nchunk + ch) * d.heads + hh) * HEAD_DIM + dbase) // 2
        bo.buffer_store(
            fx.Vector.from_elements(words[0:4], fx.Int32),
            rsrc(c["part"]),
            off + 4 * g,
            cache_modifier=CM_DEV,
        )
        bo.buffer_store(
            fx.Vector.from_elements(words[4:8], fx.Int32),
            rsrc(c["part"]),
            off + 16 + 4 * g,
            cache_modifier=CM_DEV,
        )
    publish(c, c["srdy"], unit, c["srdy_stride"])
    stamp(c, 7)


@flyc.jit
def stage_split_ck(c, unit, ck):
    """``stage_split`` with a smaller chunk (``ck`` 64 for compressed S<=12, 96 for
    window-only builds): waves 0..nkt-1 take its ``nkt = ck/16`` 16-key tiles
    (records loaded and dequantized once, QK, softmax), all eight waves the PV
    (dims 64 w ..).  The unit loads fewer keys and runs less QK/PV than a 128-key
    unit, so more units fit the grid (see ``split_geom``).

    The Q rows are stored behind their own barrier before the key records are
    loaded, so the records' latency overlaps the QK (the Q store would otherwise
    wait for every record load in flight, as it shares the wave's load counter)."""
    tid, lane, wave, d, s = c["tid"], c["lane"], c["wave"], c["d"], c["S"]
    a, sl = c["args"], c["sl"]
    nchunk = c["nchunk"]
    ck_g, nchunk_g, ngrp = split_geom(d, s, c["ratio"])
    assert ck == ck_g and ck in (64, 96) and nchunk_g == nchunk
    t = unit // (nchunk * ngrp)
    ch = (unit // ngrp) % nchunk
    hg = unit % ngrp
    nkt = ck // 16  # 16-key tiles a chunk: 4 (64 keys) or 6 (96 keys)
    nht = d.head_tiles // ngrp  # head tiles this unit owns (one: two head groups)
    assert nht == 1
    h0 = hg * HEAD_TILE  # the unit's first head
    kt = wave
    g = lane // 16
    r16 = lane % 16
    k0 = ch * ck
    # q does not depend on the key table: in flight before an index source's wait
    qrow = nht * HEAD_TILE * HEAD_DIM // 8
    qbase = (t * d.q_rows + h0 * HEAD_DIM) // 2
    nq = cdiv(qrow, THREADS)
    assert qrow % THREADS == 0
    # waves 0..nkt-1 compute the QK/softmax, the rest only the PV.  Every wave
    # loads its records BEFORE the Q stores, so the Q store's waitcnt leaves them in
    # flight and the QK overlaps their arrival; a wave past nkt reads the zero
    # record (one line, no key-table load of its own).  The table entry is loaded
    # ahead of the Q burst (loads retire in issue order) so its wait does not drain
    # the Q loads.
    active = kt < nkt
    ktq = fx.min(kt, nkt - 1)
    key = k0 + ktq * 16 + r16
    kval = None if const_expr("krdy" in c) else kt_entry(c, t, key)
    qv = []
    for i in range_constexpr(nq):
        qv.append(
            fx.Vector(
                bo.buffer_load(
                    rsrc(a["q"]),
                    qbase + (fresh(tid) + THREADS * i) * 4,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
        )
    if const_expr("krdy" in c):
        await_flags(c, c["krdy"], 1, lambda u: t)
        kval = kt_entry(c, t, key)
    data, sc, _okv = key_rec(c, t, key, kval)
    data = active.select(data, a["zrec"])
    sc = active.select(sc, a["zrec"] + fx.Int64(DATA))
    scw = global_load(sc, words=2)
    nope = [
        global_load(data + fx.Int64(64 * c4 + 16 * g), words=4)
        for c4 in range(NOPE // 64)
    ]
    rope = [
        global_load(data + fx.Int64(NOPE + (cc * 32 + 8 * g) * 2), words=4)
        for cc in range(ROPE // 32)
    ]
    rocdl.sched_barrier(0)
    # 16 B Q chunk u = tid + 512 i at head (u // 64) + 8 i, words (u % 64) * 4
    for i in range_constexpr(nq):
        fx.ptr_store(
            qv[i],
            sl["q"] + ((tid >> 6) + 8 * i) * Q_ROW + (tid & 63) * 4,
        )
    # LDS-only hand-off for the Q rows
    lds_barrier()
    stamp(c, 5)
    scale = a["qk_scale"].bitcast(fx.Float32)
    st = sl["st"]
    sv0 = sv1 = sv2 = sv3 = fx.Float32(NEG)
    v0 = v1 = v2 = v3 = fx.Int32(0) != fx.Int32(0)
    if active:
        zero4 = fx.Vector.filled(4, 0.0, fx.Float32)
        accs0 = [zero4 for _ in range(nht)]
        accs1 = [zero4 for _ in range(nht)]
        rawb = sl["raw"] + (kt * 16 + r16) * (REC // 4)
        for c4 in range_constexpr(NOPE // 64):
            ksc = pow2(_scale_byte(scw, c4))
            if g == 0:
                fx.ptr_store(ksc, sl["sc"] + c4 * ck + kt * 16 + r16)
            q8 = [
                fx.ptr_load(
                    sl["q"] + (ht * HEAD_TILE + r16) * Q_ROW + 32 * c4 + 8 * g,
                    result_type=fx.Vector.make_type(8, fx.Int32),
                )
                for ht in range_constexpr(nht)
            ]
            for h2 in range_constexpr(2):
                kw = fp8x8_bf16(nope[c4][2 * h2], nope[c4][2 * h2 + 1], ksc).bitcast(
                    fx.BFloat16
                )
                accs = accs0 if h2 == 0 else accs1
                for ht in range_constexpr(nht):
                    qw = fx.Vector.from_elements(
                        [q8[ht][4 * h2 + i] for i in range(4)], fx.Int32
                    )
                    accs[ht] = mfma_bf16(kw, qw.bitcast(fx.BFloat16), accs[ht])
            fx.ptr_store(nope[c4], rawb + (64 * c4 + 16 * g) // 4)
        for cc in range_constexpr(ROPE // 32):
            kw = rope[cc].bitcast(fx.BFloat16)
            accs = accs0 if cc == 0 else accs1
            for ht in range_constexpr(nht):
                qb = sl["q"] + (ht * HEAD_TILE + r16) * Q_ROW
                qw = fx.ptr_load(
                    qb + (NOPE + cc * 32 + 8 * g) // 2,
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
                accs[ht] = mfma_bf16(kw, qw.bitcast(fx.BFloat16), accs[ht])
            fx.ptr_store(rope[cc], rawb + (NOPE + (cc * 32 + 8 * g) * 2) // 4)
        accs = [accs0[ht] + accs1[ht] for ht in range_constexpr(nht)]
        # scores of keys 4 g + i (C rows), head r16 of the tile (C column): the four
        # key-table entries (16 B, aligned) are this lane's rows' validity
        cm_kt = CM_DEV if const_expr("krdy" in c) else 0
        kt4 = fx.Vector(
            bo.buffer_load(
                rsrc(a["kt"]),
                t * KEYS + k0 + kt * 16 + 4 * g,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=cm_kt,
            )
        )
        valid1 = [kt4[i] != fx.Int32(-1) for i in range(4)]
        v0, v1, v2, v3 = valid1
        sva = [valid1[i].select(accs[0][i] * scale, fx.Float32(NEG)) for i in range(4)]
        mwa = butterfly(
            fx.max(fx.max(sva[0], sva[1]), fx.max(sva[2], sva[3])), (32, 16), fx.max
        )
        if g == 0:
            fx.ptr_store(mwa, st + kt * HEAD_TILE + r16)
        sv0, sv1, sv2, sv3 = sva
    # LDS-only hand-off of the QK scores
    lds_barrier()
    lst = st + HEAD_TILE * nkt
    if active:
        valid2 = [v0, v1, v2, v3]
        svb = [sv0, sv1, sv2, sv3]
        # the four g lanes each read ceil(nkt/4) wave maxes and the butterfly folds
        # them: every lane gets the chunk max with a quarter of the LDS reads
        mq = cdiv(nkt, 4)
        mvb = [
            fx.ptr_load(st + fx.min(g * mq + j, nkt - 1) * HEAD_TILE + r16)
            for j in range_constexpr(mq)
        ]
        mb = mvb[0]
        for j in range_constexpr(1, mq):
            mb = fx.max(mb, mvb[j])
        mb = butterfly(mb, (32, 16), fx.max)
        pb = [valid2[i].select(hw_exp2(svb[i] - mb), fx.Float32(0.0)) for i in range(4)]
        lwb = (pb[0] + pb[2]) + (pb[1] + pb[3])
        lwb = lwb + xshfl(lwb, 32)
        lwb = lwb + xshfl(lwb, 16)
        pwb = fx.Vector.from_elements(pb, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
        pbase = sl["p"] + r16 * p_row(ck) + (kt * 16 + 4 * g) // 2
        fx.ptr_store(fx.Vector.from_elements([pwb[0], pwb[1]], fx.Int32), pbase)
        if g == 0:
            fx.ptr_store(lwb, lst + kt * HEAD_TILE + r16)
    lds_barrier()
    # PV: all eight waves, dims 64 wave .., over the chunk's key tiles
    is_rope = wave == WAVES - 1
    dbase = 64 * wave
    prow = p_row(ck)
    zero4 = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
    pv_accs = [[v for v in zero4] for _ in range(nht)]
    if is_rope:
        pv_accs = pv_rope(c, nkt, nht, g, r16, prow)
    else:
        pv_accs = pv_fp8(c, nkt, nht, dbase, wave, g, r16, prow)
    stamp(c, 6)
    # the (max, sum) reduction after the PV: wave 0 no longer delays every wave's
    # PV start behind its 16/32-thread st/lst reduction; the publish waitcnt below
    # drains this store with the partials
    if tid < nht * HEAD_TILE:
        hts = tid // HEAD_TILE
        hr = tid % HEAD_TILE
        mv = [fx.ptr_load(st + (hts * nkt + j) * HEAD_TILE + hr) for j in range(nkt)]
        lv = [fx.ptr_load(lst + (hts * nkt + j) * HEAD_TILE + hr) for j in range(nkt)]
        mm = mv[0]
        ll = lv[0]
        for j in range_constexpr(1, nkt):
            mm = fx.max(mm, mv[j])
            ll = ll + lv[j]
        bo.buffer_store(
            fx.Vector.from_elements([mm, ll], fx.Float32),
            rsrc(c["pstat"]),
            ((t * nchunk + ch) * d.heads + h0 + tid) * 2,
            cache_modifier=CM_DEV,
        )
    # partial[t][ch][head][dim] bf16, natural dim order: the PV dim permutation makes
    # lane (g, r16)'s 16 accumulator values dims 8 g .. +7 (i = 0, 1) and
    # 32 + 8 g .. +7 (i = 2, 3), so the four g lanes write 64 contiguous B a store
    # (whole 32 B sectors) with no lane_gather
    for ht2 in range_constexpr(nht):
        hh = h0 + ht2 * HEAD_TILE + r16
        words = []
        for i in range_constexpr(4):
            v4 = fx.Vector.from_elements(
                [pv_accs[ht2][dt][i] for dt in range(4)], fx.Float32
            )
            w2 = v4.to(fx.BFloat16).bitcast(fx.Int32)
            words += [w2[0], w2[1]]
        off = (((t * nchunk + ch) * d.heads + hh) * HEAD_DIM + dbase) // 2
        bo.buffer_store(
            fx.Vector.from_elements(words[0:4], fx.Int32),
            rsrc(c["part"]),
            off + 4 * g,
            cache_modifier=CM_DEV,
        )
        bo.buffer_store(
            fx.Vector.from_elements(words[4:8], fx.Int32),
            rsrc(c["part"]),
            off + 16 + 4 * g,
            cache_modifier=CM_DEV,
        )
    publish(c, c["srdy"], unit, c["srdy_stride"])
    stamp(c, 7)


# ---------------------------------------------------------------- combine

COMB_HEADS = WAVES  # heads a combine unit when the 4-head split does not fit


@flyc.jit
def combine_dims(c, t, h, d0, pos, sink, cs, sn, nchunk, nd):
    """Head ``h`` of token ``t``, dims ``d0`` .. + ``nd``-1 a lane: the chunk
    partials + stats merged with the sink folded in, bf16, inverse RoPE, bf16 ->
    XO (the normal path's wo_a reads it unquantized).

    The nchunk chunk loads are issued together, then folded in two passes (max,
    then weights): one exp2 a chunk and one final rescale, and no per-chunk row
    array, so the loads are not split into batches by register pressure.

    ``nd`` = 8 (a 64-lane wave covers 512 dims; 4 RoPE pairs), 4 (two waves a
    head, each 256 dims; 2 pairs) or 2 (four waves a head, each 128 dims; 1 pair)."""
    d = c["d"]
    nw = nd // 2  # i32 words a lane (bf16 pairs)
    stvs, pvs = [], []
    for cc in range_constexpr(nchunk):
        stvs.append(
            fx.Vector(
                bo.buffer_load(
                    rsrc(c["pstat"]),
                    ((t * nchunk + cc) * d.heads + h) * 2,
                    vec_width=2,
                    dtype=T.f32,
                )
            )
        )
        pv = bo.buffer_load(
            rsrc(c["part"]),
            (((t * nchunk + cc) * d.heads + h) * HEAD_DIM + d0) // 2,
            vec_width=nw,
            dtype=T.i32,
        )
        pvs.append([fx.Int32(pv)] if nw == 1 else fx.Vector(pv))
    m = fx.Float32(NEG)
    for cc in range_constexpr(nchunk):
        m = fx.max(m, stvs[cc][0])
    m_final = fx.max(m, sink)
    lsum = hw_exp2(sink - m_final)
    tot = [fx.Float32(0.0)] * nd
    for cc in range_constexpr(nchunk):
        wgt = hw_exp2(stvs[cc][0] - m_final)
        lsum = lsum + stvs[cc][1] * wgt
        vals = []
        for e in range_constexpr(nw):
            vals += [bf_lo(pvs[cc][e]), bf_hi(pvs[cc][e])]
        tot = [tot[e] + vals[e] * wgt for e in range(nd)]
    inv = hw_rcp(lsum)
    o = [bf16_round(tot[e] * inv) for e in range(nd)]
    # inverse GPT-J RoPE of each pair: e' = e cos + o sin, o' = o cos - e sin
    y = []
    for i in range_constexpr(nd // 2):
        e, od = o[2 * i], o[2 * i + 1]
        y += [e * cs[i] + od * sn[i], od * cs[i] - e * sn[i]]
    words = [
        fx.Vector.from_elements([y[2 * i], y[2 * i + 1]], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
        for i in range(nw)
    ]
    bo.buffer_store(
        words[0] if nw == 1 else fx.Vector.from_elements(words, fx.Int32),
        rsrc(c["xo"]),
        t * (d.q_rows // 2) + (h * HEAD_DIM + d0) // 2,
        cache_modifier=CM_DEV,
    )


@flyc.jit
def stage_combine(c, unit):
    """(token, 4 or 8 heads) ``unit``: the chunks merged with the sink folded in,
    bf16, inverse RoPE, bf16 -> XO (the normal path's wo_a reads it unquantized),
    published (a flag a (token, head group)).

    ``comb_heads`` picks 4-head units where they and the wo_a units fit the grid
    without overlap: a CTA reads half the chunk partials (the merge is bound by a
    CTA's load path) with twice as many CTAs reading them.  An 8-head unit is a
    wave a head; a 4-head unit uses all eight waves as two a head (wave 0..3 dims
    0..255, wave 4..7 dims 256..511, 4 dims a lane) instead of leaving waves 4..7
    idle, so both carry 2 waves a SIMD through the chunk loop."""
    lane, wave, d, s = c["lane"], c["wave"], c["d"], c["S"]
    a = c["args"]
    ch = comb_heads(d, s)
    hg_n = d.heads // ch
    t = unit // hg_n
    hg = unit % hg_n
    nchunk = c["nchunk"]
    ngrp = split_geom(d, s, c["ratio"])[2]
    # the 16-head split group this unit's partials come from (one group when ngrp==1)
    fgrp = (hg * ch) // HEAD_TILE if ngrp == 2 else 0
    if const_expr(ch == WAVES):
        h = hg * ch + wave
        d0 = lane * 8
        nd = 8
    elif const_expr(ch == 4):
        h = hg * ch + (wave % ch)
        d0 = (wave // ch) * (HEAD_DIM // 2) + lane * 4
        nd = 4
    else:
        # two heads a unit: four waves a head, 2 dims a lane (64 lanes x 2 = 128 dims
        # a wave, four waves cover a 512-dim head)
        h = hg * ch + (wave % ch)
        d0 = (wave // ch) * (HEAD_DIM // 4) + lane * 2
        nd = 2
    pos = ld_i32(a["pos"], 2 * t)
    sink = ld_f32(a["sink"], h) * fx.Float32(LOG2E)
    rope_lane = d0 >= NOPE
    jj = fx.max((d0 - NOPE) // 2, 0)  # nd/2 pairs from here
    cs = [
        rope_lane.select(ld_f32(a["cos_sin"], pos * ROPE + jj + i), fx.Float32(1.0))
        for i in range_constexpr(nd // 2)
    ]
    sn = [
        rope_lane.select(
            ld_f32(a["cos_sin"], pos * ROPE + HALF + jj + i), fx.Float32(0.0)
        )
        for i in range_constexpr(nd // 2)
    ]
    # Every chunk has a split unit that publishes its slot (a chunk past kv_len
    # writes (NEG, 0) and zero partials, the identity of the merge), so the wait
    # needs no kv_len: all nchunk flags are polled while pos/sink/RoPE are in
    # flight, and the merge folds every chunk with no live mask (a dead chunk's
    # exp2(NEG - m) weight is 0).
    await_flags(
        c,
        c["srdy"],
        nchunk,
        lambda u: c["srdy_copy"] + (t * nchunk + u) * ngrp + fgrp,
    )
    combine_dims(c, t, h, d0, pos, sink, cs, sn, nchunk, nd)
    publish(c, c["crdy"], t * hg_n + hg, c["crdy_stride"])


# ---------------------------------------------------------------- wo_a / wo_b


@flyc.jit
def stage_woa(c, task, acc, t0, n):
    """Rows 32 task .. of wo_a from the waves' accumulators (``bf16_gemv_mfmas``)
    -> bf16 -> vLLM's MXFP8 of the 32 -> X8B, wo_b's input."""
    tid, red, d, lane = c["tid"], c["red"], c["d"], c["lane"]
    split = WOA_SPLIT_K
    fx.ptr_store(acc, red + (c["wave"] * 64 + lane) * 4)
    lds_barrier()
    mine = tid < WOA_ROWS * n
    tl = fx.min(tid // WOA_ROWS, n - 1)
    t = plus(t0, tl)
    row = tid % WOA_ROWS
    tile = row // ROWS
    y = bf16_round(
        row_sum(red, row % ROWS, tl, [tile * split + w for w in range(split)])
    )
    amax = butterfly(abs(y), (1, 2, 4, 8, 16), fx.max)
    code = mx_code(amax)
    q = clamp_fp8(y * mx_mul(code))
    w = fp8_pack4(
        q,
        *[
            lane_gather(q.bitcast(fx.Int32), fx.min(lane + k, 63)).bitcast(fx.Float32)
            for k in (1, 2, 3)
        ],
    )
    if mine & (row % 4 == 0):
        bo.buffer_store(
            w,
            rsrc(c["x8b"]),
            t * (d.o_rows // 4) + (task * WOA_ROWS + row) // 4,
            cache_modifier=CM_DEV,
        )
    if mine & (row == 0):
        bo.buffer_store(
            code, rsrc(c["x8bs"]), t * (d.o_rows // 32) + task, cache_modifier=CM_DEV
        )
    lds_barrier()


def wob_loads(c, task, pred=None):
    a = c["args"]
    return gemv_loads(
        c,
        a["wob"],
        a["wob_s"],
        c["d"].o_rows,
        task * ROWS,
        pred=pred,
        shuffled=c["shuffled"],
    )


def _wob_store(a, t, col, v0, v1):
    word = (
        fx.Vector.from_elements([v0, v1], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
    )
    bo.buffer_store(word, rsrc(a["out"]), (t * a["out_stride"] + col) // 2)


@flyc.jit
def stage_wob(c, task, ops, task2, ops2, has2, t0, n, mark=False):
    """Rows 16 task .. (and 16 task2 .., ``has2``) of wo_b -> bf16 -> out, or
    (``c["wob_out"]``, the mono layer) the caller's hook with each bf16 pair."""
    tid, red = c["tid"], c["red"]
    o_rows = c["d"].o_rows
    a = c["args"]
    gemv_mfmas(c, o_rows, c["xl"], c["xsl"], red, ops, rows=n)
    gemv_mfmas(c, o_rows, c["xl"], c["xsl"], red + RED, ops2, rows=n)
    lds_barrier()
    if const_expr(mark):
        stamp(c, 15)
    per = ROWS * n // 2  # bf16 pairs a task
    k = tid // per
    emit = c.get("wob_out") or (lambda t, col, v0, v1: _wob_store(a, t, col, v0, v1))
    if (tid < 2 * per) & ((k == 0) | has2):
        u = tid % per
        rp = u % (ROWS // 2)
        tl = u // (ROWS // 2)
        t = plus(t0, tl)
        rk = red + k * RED
        col = (k == 0).select(task, task2) * ROWS + 2 * rp
        v0 = row_sum(rk, 2 * rp, tl)
        v1 = row_sum(rk, 2 * rp + 1, tl)
        emit(t, col, v0, v1)
    lds_barrier()


# ---------------------------------------------------------------- kernel


def back_plan(key):
    """(nchunk, n_split, n_comb, COMB0, WOA0, WOB0, early_wob) of a build."""
    s, d = key.tokens, Dims(key.tp)
    # a window-only build (ratio 0) sees at most 192 keys (the draft's window; the
    # target's is 128); split_geom covers it with 128- or 64-key chunks
    _, nchunk, ngrp = split_geom(d, s, key.ratio)
    n_split = s * nchunk * ngrp
    n_comb = s * (d.heads // comb_heads(d, s))
    assert d.woa_tasks <= BLOCKS
    assert BLOCKS < d.wob_tasks <= 2 * BLOCKS
    woa_n = woa_units(s, d)
    if max(n_split, n_comb) + woa_n <= BLOCKS:
        # the split and combine units share CTAs (a combine unit's srdy wait ends when
        # the split finishes, so riding on its CTA costs nothing), leaving the wo_a
        # units CTAs with no attention unit to delay their weight stream and crdy poll
        COMB0 = 0
        WOA0 = max(n_split, n_comb) % BLOCKS
    else:
        COMB0 = n_split % BLOCKS
        # GEMV units past the attention units, so CTAs without attention load weights first
        WOA0 = (n_split + n_comb) % BLOCKS
    # loads complete in issue order, so wo_b's weights go early only if wo_a CTAs do no
    # attention; a single-tile build's wo_b is one or two tasks a CTA, small enough to
    # stream before the combine even when the wo_a units share the grid (their weight
    # load hides under the crdy wait)
    early_wob = n_split + n_comb + woa_n <= BLOCKS or (
        len(token_tiles(s)) == 1 and n_split + n_comb <= BLOCKS
    )
    # A single-token-tile build whose wo_b burst goes early puts its two-task wo_b
    # slots on the wo_a CTAs (units 0 .. 63 of WOA0), not on the split+combine band:
    # those CTAs are idle from K2 start and their wo_a+wo_b burst already drains before
    # the combine publishes crdy (the crdy poll still returns at the publish), while
    # the split+combine CTAs' burst (issued at the end of their combine) sat on the
    # wo_a X8B store acks and pushed the ardy publish out by ~2 us (h1 profile: wo_a
    # published 26.53 -> 28.53, gather 2.0 us).
    WOB0 = WOA0 if len(token_tiles(s)) == 1 and early_wob else (WOA0 + woa_n) % BLOCKS
    return nchunk, n_split, n_comb, COMB0, WOA0, WOB0, early_wob


def back_lds_members(s: int, d: Dims) -> dict:
    """K2's attention LDS structs: the split stage's and the GEMVs' (a union's
    members: one at a time)."""
    rows = tile_rows(s)
    ck = chunk_keys(d, s)

    @fx.struct
    class SplitLds:
        q: fx.Array[fx.Int32, d.heads * Q_ROW, 16]
        raw: fx.Array[fx.Int32, ck * REC // 4, 16]
        p: fx.Array[fx.Int32, d.heads * p_row(ck), 16]
        st: fx.Array[fx.Float32, 2 * d.heads * WAVES, 16]
        # a key's f32 dim-group scale a (64-dim) wave, NOPE // 64 = 7 groups: the PV
        # loads its 8 keys' scales as two 16 B vectors instead of 8 scalar loads
        sc: fx.Array[fx.Float32, (NOPE // 64) * ck, 16]

    @fx.struct
    class GemvLds:
        red: fx.Array[fx.Float32, 2 * RED, 16]
        xl: fx.Array[fx.Int32, rows * lds_row(d.group_k // 4), 16]
        xsl: fx.Array[fx.Int32, rows * lds_row(d.group_k // 32), 16]

    return {"split": SplitLds, "gemv": GemvLds}


def back_lds(s: int, d: Dims):
    """K2's attention LDS: the union of ``back_lds_members``."""
    m = back_lds_members(s, d)
    SplitLds, GemvLds = m["split"], m["gemv"]

    @fx.union
    class BackLds:
        split: SplitLds  # type: ignore[valid-type]
        gemv: GemvLds  # type: ignore[valid-type]

    return BackLds


def back_context(key, lds, args: dict, scratch, tag, layout: dict) -> dict:
    """The attention back's context: LDS views (``lds``: an allocated
    ``back_lds``, or a dict of the members' views), mailbox (tag ``tag``),
    scratch regions, arguments by name."""
    s, d = key.tokens, Dims(key.tp)
    tid = fx.thread_idx.x
    nchunk = back_plan(key)[0]
    srdy_stride = flag_stride(s * nchunk * split_geom(d, s, key.ratio)[2])
    crdy_stride = flag_stride(s * (d.heads // comb_heads(d, s)))
    ardy_stride = flag_stride(d.woa_tasks * cdiv(s, ROWS))
    if isinstance(lds, dict):
        spl, gml = lds["split"], lds["gemv"]
    else:
        spl, gml = lds.split.peek(), lds.gemv.peek()
    c = {
        "S": s,
        "tid": tid,
        "bid": fx.block_idx.x,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": gml.red.ptr,
        "xl": gml.xl.ptr,
        "xsl": gml.xsl.ptr,
        "d": d,
        "ratio": key.ratio,
        "shuffled": key.shuffled,
        "srdy_stride": srdy_stride,
        "srdy_copy": flag_copy(fx.block_idx.x, srdy_stride),
        "crdy_stride": crdy_stride,
        "crdy_copy": flag_copy(fx.block_idx.x, crdy_stride),
        "ardy_stride": ardy_stride,
        "ardy_copy": flag_copy(fx.block_idx.x, ardy_stride),
        "mb": Mailbox(tag),
        "nchunk": nchunk,
        "sl": {
            "q": spl.q.ptr,
            "raw": spl.raw.ptr,
            "p": spl.p.ptr,
            "st": spl.st.ptr,
            "sc": spl.sc.ptr,
        },
        "args": args,
    }
    for region, (off, _) in layout.items():
        c[region] = scratch + fx.Int64(off)
    return c


@flyc.jit
def run_back(c, key, bid):
    """The attention back's stages on this CTA: split, combine, wo_a, wo_b."""
    s = key.tokens
    dd = Dims(key.tp)
    # plain ints: a Python object read inside traced control flow is carried
    woa_tasks, groups, heads, group_k = dd.woa_tasks, dd.groups, dd.heads, dd.group_k
    q_rows, o_rows, wob_tasks = dd.q_rows, dd.o_rows, dd.wob_tasks
    a = c["args"]
    tiles = token_tiles(s)
    _, n_split, n_comb, COMB0, WOA0, WOB0, early_wob = back_plan(key)
    ck = split_geom(dd, s, key.ratio)[0]
    stamp(c, 0)
    for unit in range(first_task(bid, 0), n_split, BLOCKS):
        if const_expr(ck == 128):
            stage_split(c, unit)
        else:
            stage_split_ck(c, unit, ck)
    stamp(c, 1)
    for unit in range(first_task(bid, COMB0), n_comb, BLOCKS):
        stage_combine(c, unit)
    # each combine unit ends with its publish (vmcnt(0) + LDS barrier); no device
    # fence is needed here before the GEMV weight issue below
    stamp(c, 2)
    # the GEMV weights right after the attention work: the wo_a unit's (if any), then wo_b's
    nt = len(tiles)
    units = woa_units(s, dd)
    woa_spread = units > woa_tasks
    woa_unit = first_task(bid, WOA0)
    has_woa = woa_unit < units
    woa_t = fx.min(woa_unit % woa_tasks, woa_tasks - 1)
    ops = bf16_gemv_loads(
        c, a["woa"], a["woa_s"], group_k, woa_t * WOA_ROWS, WOA_SPLIT_K, pred=has_woa
    )
    wob_unit = first_task(bid, WOB0)
    if const_expr(nt == 1):
        # one or two wo_b tasks a CTA, every one on the step's rows
        wob_tile = 0
        wob_ts = [wob_unit, wob_unit + BLOCKS]
    else:
        # a tile a CTA (ROCm/ATOM's tile tasks): rows read once, every task's weights in flight
        wob_tile = wob_unit % nt
        per_tile = (BLOCKS - wob_tile + nt - 1) // nt
        most = -(-wob_tasks // (BLOCKS // nt))
        wob_ts = [wob_unit // nt + k * per_tile for k in range(most)]

    def wob_weights():
        # one tile: the first task is every CTA's (BLOCKS < wob_tasks), unmasked
        return [
            wob_loads(c, t)
            if nt == 1 and k == 0
            else wob_loads(c, fx.min(t, wob_tasks - 1), pred=t < wob_tasks)
            for k, t in enumerate(wob_ts)
        ]

    if const_expr(early_wob):
        wops = wob_weights()
    if const_expr(c.get("tl") is not None):
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
    stamp(c, 8)
    half_w = group_k // 4

    def woa_tile(ti, n_tokens):
        # wo_a on token tile ``ti`` (its first ``n_tokens`` rows' flags awaited)
        t0, n = tiles[ti]
        grp = woa_t // (woa_tasks // groups)
        # a wo_a group is 8 heads: with 4-head combine units it waits on both halves
        cheads = comb_heads(dd, s)
        per = WAVES // cheads
        await_flags(
            c,
            c["crdy"],
            n_tokens * per,
            lambda u: (
                c["crdy_copy"]
                + (t0 + u // per) * (heads // cheads)
                + per * grp
                + u % per
            ),
        )
        stamp(c, 9)
        # the group's XO rows a K half at a time, the next half's loads in flight
        off = [(grp * group_k + h * group_k // 2) // 2 for h in range(2)]
        regs = words_loads(c, c["xo"], q_rows // 2, off[0], half_w, t0, n)
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for h in range_constexpr(2):
            words_store(c, regs, half_w, c["xl"], n)
            if const_expr(h == 0):
                regs = words_loads(c, c["xo"], q_rows // 2, off[1], half_w, t0, n)
            acc = bf16_gemv_mfmas(c, group_k, c["xl"], ops, acc, h, n)
            lds_barrier()  # the next half's rows overwrite the LDS
        stage_woa(c, woa_t, acc, t0, n)

    if has_woa:
        if const_expr(woa_spread):
            # this unit's tile of its task
            for ti in range_constexpr(nt):
                if woa_unit // woa_tasks == ti:
                    woa_tile(ti, tiles[ti][1])
            stamp(c, 10)
            publish(c, c["ardy"], woa_unit, c["ardy_stride"])
        else:
            # every token tile in turn, the first waiting on every row's flags
            for ti in range_constexpr(nt):
                woa_tile(ti, s if ti == 0 else 0)
            stamp(c, 10)
            publish(c, c["ardy"], woa_t, c["ardy_stride"])
    stamp(c, 3)
    if const_expr(not early_wob):
        wops = wob_weights()
    stamp(c, 11)
    if const_expr(woa_spread):
        # this tile's wo_a units: two consecutive flag pairs a 16 B load
        await_pairs(
            c,
            c["ardy"],
            woa_tasks,
            lambda u: c["ardy_copy"] + wob_tile * woa_tasks + 2 * u,
        )
    else:
        await_pairs(c, c["ardy"], woa_tasks, lambda u: c["ardy_copy"] + 2 * u)
    stamp(c, 12)
    x8b = (
        c["x8b"],
        c["x8bs"],
        o_rows // 4,
        0,
        o_rows // 4,
        o_rows // 32,
        0,
        o_rows // 32,
    )

    def wob_tile_run(ti):
        # every wo_b task of this CTA on token tile ``ti``, two at a time
        t0, n = tiles[ti]
        rows_store(
            c,
            rows_loads(c, *x8b, t0, n),
            o_rows // 4,
            o_rows // 32,
            c["xl"],
            c["xsl"],
            n,
        )
        stamp(c, 14)
        for k in range_constexpr(0, len(wob_ts), 2):
            k2 = min(k + 1, len(wob_ts) - 1)
            # an odd last task runs alone: its pair is itself, masked off
            has2 = wob_ts[k2] < (wob_tasks if k2 > k else 0)
            run = (
                c,
                wob_ts[k],
                wops[k],
                fx.min(wob_ts[k2], wob_tasks - 1),
                wops[k2],
                has2,
                t0,
                n,
            )
            if const_expr(nt == 1 and k == 0):
                stage_wob(*run, mark=True)
            else:
                if wob_ts[k] < wob_tasks:
                    stage_wob(*run, mark=k == 0)
        stamp(c, 13)

    for ti in range_constexpr(nt):
        if wob_tile == ti:
            wob_tile_run(ti)
    stamp(c, 4)
