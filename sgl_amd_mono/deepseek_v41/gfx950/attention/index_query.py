# SPDX-License-Identifier: Apache-2.0
"""An index source's indexer query in K1, bit for bit SGLang's decode chain.

It replaces the four launches of ``spec._index_query``: qr's MXFP8 quant and
aiter's group-32 GEMM with the index wq_b (``iq``, on the bytes K1 already quantized
for its own wq_b, the same as ``mxfp8_operand``'s), the head weights (``iw``:
``rocm_router_gemv_split_k``) and ``_index_q_pack_weights_kernel`` (``iquant``:
RoPE, the FP4 fake-quant, the FP4 query in the MQA-logits layout). The indexer
is replicated: every rank computes every head."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import numpy as np
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    bf16_round,
    butterfly,
    div_rn,
    mfma_bf16,
    row_sum,
    rsrc,
    uniform,
)
from sgl_amd_mono.deepseek_v41.gfx950.stages.gemv import ld_f32, plus

from .device import BLOCKS, WAVES, ld_i32
from .gemv import _step_mfma
from .plan import HIDDEN, Q_RANK, ROPE, ROWS, TILE, WQKV_TASKS, wqkv_split

HEADS = 32
DIM = 128
IQ_ROWS = HEADS * DIM  # 4096
IQ_TASKS = IQ_ROWS // ROWS  # 256: 16 output columns a task (the iqrdy flag space)
IQ_GROUPS = IQ_ROWS // 32  # 128: one FP4 quant group (32 columns) a task
IQ_STEPS = Q_RANK // 128  # 10
IQ_BATCH = 5  # a chain's weight steps in flight together (registers)
IW_SPLIT = 512
IW_SPLITS = HIDDEN // IW_SPLIT  # 10: 16 32-K steps a split
IW_SLOT = 16 * 16  # a split partial's f32 [row][head]
FP4_AMAX_FLOOR = 6 * 2.0**-126
INV6 = float(np.float32(1.0 / 6.0))  # Triton's fp32 constant
E2M1_EDGES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
QS_ROW = 4 * 16 * 4  # a token's q_scale bytes: [1, 4, 16, 4]

# token-parallel index query: one token tile's per-wave MFMA partials live in the
# free X8 LDS (``xl``): three token tiles' worth at most (48 rows)
IQ_PART_WORDS = WAVES * 64 * 4  # 2048 i32 words a token tile


def lds_barrier():
    """A workgroup barrier for an LDS hand-off only.

    ``gpu.barrier()`` lowers to a device-scope release/acquire fence around the
    barrier, which drains the wave's outstanding global loads and stores; an LDS
    hand-off inside a CTA is ordered by a workgroup-scoped fence alone."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="workgroup")
    rocdl.s_barrier()
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="workgroup")


def iq_chains(s: int):
    """Each index wq_b output's K chains at s rows, as aiter's group-32 GEMM runs
    them (its gfx950 config for N=4096, K=1280): 128-K steps in chain order, the
    chains then summed in order. A panel's steps past K add zero, so they are left
    out: a chain may be shorter than the ones before it. None for s <= 4: K_PACK=4
    sums its four panels across a lane quad, not reproduced."""
    if s <= 4:
        return None
    if s <= 8:  # packed, K_PACK 2, 256-K panels
        return [[0, 1, 4, 5, 8, 9], [2, 3, 6, 7]]
    if s <= 16:  # packed, K_PACK 2, 512-K panels
        return [[0, 1, 2, 3, 8, 9], [4, 5, 6, 7]]
    return [list(range(IQ_STEPS))]  # K_PACK 1 / unpacked: one chain


def fused(s: int, tok_par: bool = False) -> bool:
    """Whether an s-row K1 computes its index query (else SGLang's chain does)."""
    return iq_chains(s) is not None


def fused_quant(s: int, tok_par: bool = False) -> bool:
    """Whether the index query packs its FP4 query straight out of ``stage_iq`` (a
    32-column quant group a CTA, no bf16 IQ round trip, no iqrdy/iquant).  Token
    parallel keeps the 256-task path: its 3 token tiles re-read the weights per
    CTA, so the wider per-CTA load measured slower there."""
    return iq_chains(s) is not None and not tok_par


def _iq_wave(c, chains, fused):
    """This wave's (16-row tile, chain, busy): a fused build runs its two tiles'
    chains on waves ``tile * nch + chain``, a token-parallel build its one tile's
    on waves 0 .. nch - 1. An idle wave's tile and chain stay in range (its loads
    are masked)."""
    wave = uniform(c["wave"])
    nch = len(chains)
    if not fused:
        return fx.Int32(0), wave, wave < nch
    if nch == 1:
        return fx.min(wave, 1), fx.Int32(0), wave < 2
    return fx.min(wave // nch, 1), wave % nch, wave < 2 * nch


def _iq_live(chains, i):
    """How many chains have a step ``i``: chains 0 .. n - 1 (a shorter chain follows
    the longer ones in ``iq_chains``)."""
    n = sum(1 for chain in chains if i < len(chain))
    assert all(i < len(chain) for chain in chains[:n]), chains
    return n


def _iq_step(chains, ch, i):
    """Chain ``ch``'s 128-K step ``i`` (0 past the chain's end)."""
    st = fx.Int32(chains[-1][i] if i < len(chains[-1]) else 0)
    for k in range(len(chains) - 2, -1, -1):
        st = (ch == k).select(fx.Int32(chains[k][i] if i < len(chains[k]) else 0), st)
    return st


# ---------------------------------------------------------------- iw


def iw_pool(s: int, tp: int, tok_par: bool, iw0: int):
    """The CTAs with no slice / norm / gate / q-kv norm / wqkv work before their
    ``run_iw`` call (mirrors ``layer.k1_plan`` and ``run_front``'s grid), as sorted
    disjoint [lo, hi) ranges.  A pool too small for one reduce CTA a (token tile,
    16-head tile) task falls back to the whole grid."""
    own = s // tp if tok_par else s
    tiles = -(-own // 16)
    split = wqkv_split(s, own)
    norm0 = 2 * WQKV_TASKS if split else HIDDEN // 32
    gate0 = norm0 + own
    iw = 2 * tiles
    iw_plan = (gate0 + own) % BLOCKS
    qkv0 = iw_plan + iw if gate0 + 2 * own + iw <= BLOCKS else 0
    assert iw0 == iw_plan, (iw0, iw_plan, s, tp, tok_par)
    if tok_par and own >= 2 * tiles:
        # token parallel: the norm CTAs finish first (their stage_norm is before the
        # wqkv block, and the multi-tile unit rotation starts past them), and the 8
        # slice-only CTAs just below them are free from the slice: 32 CTAs own the 40
        # 512-K splits (8 two-split, 24 one-split) instead of 24 CTAs with 16 two-split
        return [(max(0, norm0 - 8), norm0 + own)]
    busy = set(range(min(BLOCKS, HIDDEN // 32)))  # the seam slices
    busy |= set(range(norm0, min(BLOCKS, norm0 + own)))  # the norms
    busy |= set(range(gate0, min(BLOCKS, gate0 + own)))  # the gates
    busy |= set(range(qkv0, min(BLOCKS, qkv0 + own)))  # the q / kv norms
    # the wqkv units, as run_front assigns them
    if tiles == 1:
        units = 2 * WQKV_TASKS if split else WQKV_TASKS
        busy |= set(range(min(BLOCKS, units)))
    else:
        for b in range(BLOCKS):
            task, group = b % WQKV_TASKS, b // WQKV_TASKS
            ctas = (BLOCKS - 1 - task) // WQKV_TASKS + 1
            if group < min(ctas, tiles):
                busy.add(b)
    pool = [b for b in range(BLOCKS) if b not in busy]
    out, lo = [], None
    for b in pool:
        if lo is None:
            lo = prev = b
        elif b == prev + 1:
            prev = b
        else:
            out.append((lo, prev + 1))
            lo = prev = b
    if lo is not None:
        out.append((lo, prev + 1))
    if sum(hi - lo for lo, hi in out) < 2 * tiles:
        # too few free CTAs for one reducer a task: spread over the whole grid
        return [(0, BLOCKS)]
    return out


@flyc.jit
def iw_publish(c, region, i):
    """This CTA's stores visible device-wide, then the flag pair (region, i)."""
    rocdl.s_waitcnt(vmcnt=0)
    lds_barrier()  # the stores are drained; this barrier syncs the CTA before the flag
    if c["tid"] == 0:
        c["mb"].put(region, i, fx.Int32(1))


@flyc.jit
def iw_publish2(c, region, i0, i1, valid1):
    """Two split partials' stores visible device-wide, then their ``iwrdy`` flags."""
    rocdl.s_waitcnt(vmcnt=0)
    lds_barrier()
    if c["tid"] == 0:
        c["mb"].put(region, i0, fx.Int32(1))
        if valid1:
            c["mb"].put(region, i1, fx.Int32(1))


@flyc.jit
def iq_publish(c, n_tiles, task):
    """This CTA's IQ stores visible device-wide, then its ``n_tiles`` iqrdy flags
    (one vmcnt/barrier for all the step's token tiles).  A fused build packs the FP4
    query in ``stage_iq`` and never calls this."""
    rocdl.s_waitcnt(vmcnt=0)
    lds_barrier()  # the stores are drained; this barrier syncs the CTA before the flags
    if c["tid"] == 0:
        for ti in range_constexpr(n_tiles):
            c["mb"].put(c["iqrdy"], ti * IQ_TASKS + task, fx.Int32(1))


def _iw_chain(c, x, w, iwp, t0, n, ht, sp, slot):
    """One 512-K split's head-weight partial on this wave, as
    ``rocm_router_gemv_split_k`` runs it: rows t0 .. t0 + n of x [T, HIDDEN] bf16
    against heads 16 ht .. of w [HEADS, HIDDEN], the split's 16 32-K MFMA steps in K
    order on one accumulator -> ``iwp``[slot][row][head] f32."""
    lane = c["lane"]
    row = lane % 16
    k8 = 8 * (lane // 16)
    live = row < n
    t = plus(t0, fx.min(row, n - 1))
    xr, wr = rsrc(x), rsrc(w)
    zero = fx.Vector.filled(4, 0, fx.Int32)
    ops = []
    for st in range_constexpr(IW_SPLIT // 32):
        k = sp * IW_SPLIT + st * 32 + k8
        xv = fx.Vector(
            bo.buffer_load(
                xr, (t * HIDDEN + k) // 2, vec_width=4, dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )  # fmt: skip
        ops.append(
            (
                live.select(xv, zero),
                fx.Vector(
                    bo.buffer_load(
                        wr,
                        ((16 * ht + row) * HIDDEN + k) // 2,
                        vec_width=4,
                        dtype=T.i32,
                    )
                ),  # fmt: skip
            )
        )
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for xv, wv in ops:
        acc = mfma_bf16(xv.bitcast(fx.BFloat16), wv.bitcast(fx.BFloat16), acc)
    # D[row 4 (lane / 16) + q][head lane % 16]
    ri = rsrc(iwp)
    for q in range_constexpr(4):
        bo.buffer_store(
            acc[q],
            ri,
            slot * IW_SLOT + (4 * (lane // 16) + q) * 16 + lane % 16,
            cache_modifier=CM_DEV,
        )


@flyc.jit
def stage_iw_split(c, x, w, iwp, t0, n, ht, sp, slot):
    """One 512-K split of a 16-head tile: its chain (``_iw_chain``) on wave 0."""
    wave = uniform(c["wave"])
    if wave == 0:
        _iw_chain(c, x, w, iwp, t0, n, ht, sp, slot)


@flyc.jit
def stage_iw_split2(
    c, x, w, iwp, row0, t0a, na, hta, spa, ua, t0b, nb, htb, spb, ub, validb
):
    """Two 512-K splits of head-weight tiles concurrently: split ``ua``'s chain
    (``_iw_chain``) on wave 0 and split ``ub``'s on wave 1 (skipped when not
    ``validb``)."""
    wave = uniform(c["wave"])
    if wave == 0:
        _iw_chain(c, x, w, iwp, plus(row0, t0a), na, hta, spa, ua)
    if (wave == 1) & validb:
        _iw_chain(c, x, w, iwp, plus(row0, t0b), nb, htb, spb, ub)


@flyc.jit
def stage_iw_reduce(c, iwp, iwrdy, out, scale, t0, n, ht, base, push=None):
    """Sum a task's ten split partials in split order -> ``out`` [T, HEADS] bf16
    (and push each head pair in token parallel)."""
    tid = c["tid"]
    if tid < IW_SPLITS:
        c["mb"].poll([(iwrdy, base + tid, 1)])
    lds_barrier()
    if tid < n * 8:
        r, h = tid // 8, 2 * (tid % 8)
        at = r * 16 + h
        ri = rsrc(iwp)
        # the two adjacent heads are one 8 B-aligned f32 pair: one load a split
        # (every split's load issued before the first add), same split-order adds
        got = [
            fx.Vector(
                bo.buffer_load(
                    ri,
                    (base + sp) * IW_SLOT + at,
                    vec_width=2,
                    dtype=T.f32,
                    cache_modifier=CM_DEV,
                )
            )  # fmt: skip
            for sp in range_constexpr(IW_SPLITS)
        ]
        ws = []
        for d in range_constexpr(2):
            acc = got[0][d]
            for sp in range_constexpr(1, IW_SPLITS):
                acc = acc + got[sp][d]
            ws.append(bf16_round(bf16_round(acc) * scale))
        word = (
            fx.Vector.from_elements(ws, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]
        )
        row = plus(t0, r)
        bo.buffer_store(word, rsrc(out), (row * HEADS + 16 * ht + h) // 2)
        if const_expr(push is not None):
            push(row, 16 * ht + h, ws[0], ws[1])


# ---------------------------------------------------------------- iq


def _iq_step_load(c, r_w, r_ws, k, row0, st, shuffled=False, scale=None):
    """Load step ``st``'s weight operand of rows row0 .. +16 and its E8M0 byte.

    ``cache_modifier`` 0 (L1) for the row-major layout, where the lo and hi 16 B
    loads of one 128 B line then hit L1; NT for the (16, 16) preshuffle, where
    every 16 B load is a distinct read-once chunk.  The second weight word is a
    constant offset past the first (64 B row-major, 1024 B preshuffled), so it
    rides the buffer instruction's offset field instead of a second address.
    ``scale``: an already loaded E8M0 byte of this 32-row block and step (a
    32-column group's two 16-row tiles share one block).

    Every offset here is a shift/mask: ``>> s`` / ``& (2**s - 1)`` are floor
    division / remainder by 2**s for every int32 (bit-identical, no signed-division
    fixup sequence ahead of the load)."""
    lane = c["lane"]
    j = lane >> 4
    row = row0 + (lane & 15)
    col = 128 * st + 16 * j
    if const_expr(shuffled):
        cm, hi_off = CM_NT, 1024
        # aiter's (16, 16) preshuffle: [N / 16, k / 32, 2, 16 rows, 16 B]
        q = col >> 4
        lo_at = (row >> 4) * (16 * k) + (q >> 1) * 512 + (q & 1) * 256 + (row & 15) * 16
    else:
        cm, hi_off = 0, 64
        lo_at = row * k + col
    lo = fx.Vector(
        bo.buffer_load(r_w, lo_at >> 2, vec_width=4, dtype=T.i32, cache_modifier=cm)
    )
    hi = fx.Vector(
        bo.buffer_load(
            r_w, lo_at >> 2, vec_width=4, dtype=T.i32, cache_modifier=cm,
            soffset_bytes=hi_off,
        )
    )  # fmt: skip
    kg = k // 32
    wsi = (row0 >> 5) * kg + st * 4 + j
    if const_expr(scale is not None):
        sa = scale
    else:
        # the E8M0 scales are 5 KB read by every lane and every CTA: keep them cached
        word = fx.Int32(bo.buffer_load(r_ws, wsi >> 2, vec_width=1, dtype=T.i32))
        sa = (word >> ((wsi & 3) * 8)) & 0xFF
    return lo, hi, sa


def iq_weights(c, w, ws, task, chains, fused=False):
    """This wave's chain's weight operands, a batch of IQ_BATCH steps at a time
    (a step past its chain, an idle wave and an inactive CTA read through a
    zero-size buffer), in the layout of K1's other weights (``shuffled``).  The
    wave is uniform, so the buffer resources stay SGPRs (a wave-dependent bound is
    a divergent descriptor and wraps every load in an LLVM waterfall loop)."""
    tile, ch, busy = _iq_wave(c, chains, fused)
    # non-token-parallel: ``task`` is this CTA's FP4 quant group (32 columns = one
    # 32-dim scale group of a head, two 16-row tiles) or -1 for a CTA with no
    # group: run_front picks the CTAs that reach the qrdy wait first so the 40 KB/CTA
    # weight burst streams under it.  An inactive CTA reads through a zero-size
    # descriptor (no traffic) and stage_iq skips its group.
    live_cta = task >= 0 if fused else fx.Int32(0) == 0
    row0 = fx.max(task, 0) * 32 + ROWS * tile if fused else task * ROWS

    def batch(b0):
        out = []
        for i in range(b0, min(b0 + IQ_BATCH, len(chains[0]))):
            mine = live_cta & busy & (ch < _iq_live(chains, i))
            nb = mine.select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
            out.append(
                _iq_step_load(
                    c, rsrc(w, nb), rsrc(ws, nb), Q_RANK, row0,
                    _iq_step(chains, ch, i), c["shuffled"],
                )
            )  # fmt: skip
        return out

    return batch


@flyc.jit
def stage_iq(c, task, chains, batch, xl, xsl, iq, t0, n, fused=False):
    """Index wq_b rows 16 task .. for tokens t0 .. t0 + n (MXFP8 rows in LDS) ->
    bf16 IQ [T][IQ_ROWS]: the chains of ``chains`` (a wave each, ``_iq_wave``)
    summed in chain order.  A ``fused`` build packs a 32-column quant group's FP4
    query straight to ``iq_out`` / ``iqs_out`` (two 16-row MFMA tiles, RoPE,
    fake-quant, E2M1) and skips the bf16 IQ round trip, ``iqrdy`` and
    ``run_iquant``."""
    if const_expr(fused):
        gg = task
        if gg >= 0:
            tid, lane, red = c["tid"], c["lane"], c["red"]
            stage = c["xl"]  # K1's X8 LDS: free once the wqkv GEMV is done
            wave = uniform(c["wave"])
            nch, steps = len(chains), len(chains[0])
            # the group's RoPE tables first: these loads overlap the MFMA chains and
            # LDS hand-offs instead of sitting on the quant's critical path
            a = c["args"]
            h, gq = gg // 4, gg % 4
            tail = gq >= 2  # RoPE on dims 64 .. 127 (groups 2, 3)
            j = fx.max(16 * (gq - 2), 0) + lane % 16
            tl = wave * 4 + lane // 16
            tq = plus(t0, fx.min(tl, n - 1))
            pos = ld_i32(a["pos"], 2 * tq)
            pos = ((pos >= 0) & (pos < a["num_pos"])).select(pos, fx.Int32(0))
            # one cos_sin descriptor for both tables (the second load rides its offset)
            r_cs = rsrc(a["cos_sin"])
            cs = fx.Float32(
                bo.buffer_load(r_cs, pos * ROPE + j, vec_width=1, dtype=T.f32)
            )
            sn = fx.Float32(
                bo.buffer_load(
                    r_cs, pos * ROPE + j, vec_width=1, dtype=T.f32,
                    soffset_bytes=ROPE // 2 * 4,
                )
            )  # fmt: skip
            _, ch, busy = _iq_wave(c, chains, True)
            acc = fx.Vector.filled(4, 0.0, fx.Float32)
            for b0 in range_constexpr(0, steps, IQ_BATCH):
                ops = batch(b0)
                for i in range_constexpr(b0, min(b0 + IQ_BATCH, steps)):
                    st = _iq_step(chains, ch, i)
                    # only the waves whose chain has a step i: a uniform branch
                    if busy & (ch < _iq_live(chains, i)):
                        acc = _step_mfma(
                            c, IQ_STEPS, xl, xsl, st, ops[i - b0], acc, None, n
                        )
            # both 16-row tiles' chain sums in one LDS write/barrier/read round:
            # tile k's chains are waves k nch .. k nch + nch - 1
            fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
            lds_barrier()
            if tid < ROWS * n:
                rb, tb = tid % ROWS, tid // ROWS
                v = row_sum(red, rb, tb, list(range(nch)))
                fx.ptr_store(bf16_round(v).bitcast(fx.Int32), stage + tb * 32 + rb)
            elif tid < 2 * ROWS * n:
                u = tid - ROWS * n
                rb, tb = u % ROWS, u // ROWS
                v = row_sum(red, rb, tb, list(range(nch, 2 * nch)))
                fx.ptr_store(
                    bf16_round(v).bitcast(fx.Int32), stage + tb * 32 + ROWS + rb
                )
            lds_barrier()
            # one 32-column group a token: up to 4 tokens a wave, 16 lanes a group
            if tl < n:
                t = plus(t0, tl)
                v0 = fx.ptr_load(stage + tl * 32 + 2 * (lane % 16)).bitcast(fx.Float32)
                v1 = fx.ptr_load(stage + tl * 32 + 2 * (lane % 16) + 1).bitcast(
                    fx.Float32
                )
                re = bf16_round(v0 * cs - v1 * sn)
                im = bf16_round(v0 * sn + v1 * cs)
                v0 = tail.select(re, v0)
                v1 = tail.select(im, v1)
                # rope_tail_fake_quant_fp4_row: a 32-group = 16 lanes
                amax = butterfly(fx.max(abs(v0), abs(v1)), (1, 2, 4, 8), fx.max)
                a6 = fx.max(amax, fx.Float32(FP4_AMAX_FLOOR)) * fx.Float32(INV6)
                bits = a6.bitcast(fx.Int32)
                e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(
                    fx.Int32(1), fx.Int32(0)
                )
                scale, inv = _pow2_bits(e), _pow2_bits(254 - e)

                def fake(v):
                    s = fx.min(fx.max(v * inv, fx.Float32(-6.0)), fx.Float32(6.0))
                    mag = abs(s)
                    step = (mag < 2.0).select(
                        fx.Float32(0.5),
                        (mag < 4.0).select(fx.Float32(1.0), fx.Float32(2.0)),
                    )
                    istep = (mag < 2.0).select(
                        fx.Float32(2.0),
                        (mag < 4.0).select(fx.Float32(1.0), fx.Float32(0.5)),
                    )
                    sgn = (s > 0.0).select(
                        fx.Float32(1.0),
                        (s < 0.0).select(fx.Float32(-1.0), fx.Float32(0.0)),
                    )
                    q = fx.Float32(fmath.roundeven(mag * istep)) * step * sgn
                    return bf16_round(q * scale)

                v0, v1 = fake(v0), fake(v1)
                # quantize_fp4_indexer_row (RNE)
                amax = butterfly(fx.max(abs(v0), abs(v1)), (1, 2, 4, 8), fx.max)
                sf = fx.max(
                    div_rn(amax, fx.Float32(6.0), fx.Float32(INV6)),
                    fx.Float32(1.0e-4),
                )
                sbits = sf.bitcast(fx.Int32)
                se = ((sbits >> 23) & 0xFF) + ((sbits & 0x7FFFFF) != 0).select(
                    fx.Int32(1), fx.Int32(0)
                )
                se = fx.min(fx.max(se, fx.Int32(1)), fx.Int32(254))
                sinv = _pow2_bits(254 - se)
                byte = _e2m1_code(v0 * sinv) | (_e2m1_code(v1 * sinv) << 4)
                bo.buffer_store(
                    fx.Int8(byte),
                    rsrc(a["iq_out"]),
                    (t * HEADS + h) * (DIM // 2) + 16 * gq + lane % 16,
                )
                # the scale byte of 32-group gq at [t, 0, gq, h % 16, h // 16]
                if lane % 16 == 0:
                    bo.buffer_store(
                        fx.Int8(se),
                        rsrc(a["iqs_out"]),
                        t * QS_ROW + gq * 64 + (h % 16) * 4 + h // 16,
                    )
            lds_barrier()
    else:
        # token-parallel index query: each tile's per-wave MFMA partials go to the free
        # X8 LDS (``xl``) at the tile's logical index; ``run_iquant`` sums all tiles and
        # FP4-packs them once after the tile loop (no bf16 IQ round trip, no public
        # iqrdy)
        lane = c["lane"]
        wave = uniform(c["wave"])  # one K-chain a wave: an SGPR, not a VGPR descriptor
        steps = len(chains[0])
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for b0 in range_constexpr(0, steps, IQ_BATCH):
            ops = batch(b0)
            for i in range_constexpr(b0, min(b0 + IQ_BATCH, steps)):
                st = _iq_step(chains, wave, i)
                # only the waves whose chain has a step i: a uniform branch, so the
                # masked tail step and the idle waves cost the chains nothing
                if wave < _iq_live(chains, i):
                    acc = _step_mfma(
                        c, IQ_STEPS, xl, xsl, st, ops[i - b0], acc, None, n
                    )
        ti = t0 // TILE
        fx.ptr_store(
            acc.bitcast(fx.Int32),
            c["xl"] + ti * IQ_PART_WORDS + wave * 256 + lane * 4,
        )
        # the chain waves read qxl / qxsl up to here, and the next tile's
        # copy_qg_tile overwrites them without a barrier of its own
        lds_barrier()


# ---------------------------------------------------------------- iquant


def _e2m1_code(x):
    """quantize_fp4_indexer_row's RNE E2M1 code of x (already at its group scale).

    The E2M1 grid is uniform on [0, 2) (step 0.5), [2, 4) (step 1) and [4, 6]
    (step 2), so the code is base + roundeven(|x| * istep): one multiply, one
    round-even and a 2-way select for the plateau, instead of a threshold sweep.
    Bit-identical to the edge sweep (checked over every finite bf16 pattern)."""
    ax = fx.min(abs(x), fx.Float32(6.0))
    lo = ax < fx.Float32(2.0)
    hi = ax >= fx.Float32(4.0)
    istep = lo.select(fx.Float32(2.0), hi.select(fx.Float32(0.5), fx.Float32(1.0)))
    base = lo.select(fx.Int32(0), hi.select(fx.Int32(4), fx.Int32(2)))
    idx = fx.Int32(fmath.roundeven(ax * istep)) + base
    sign = (x < fx.Float32(0.0)) & (idx != 0)
    return idx | sign.select(fx.Int32(8), fx.Int32(0))


def _pow2_bits(e):
    """2^(e - 127) for a biased exponent e in [1, 254]."""
    return (e << 23).bitcast(fx.Float32)


@flyc.jit
def stage_iquant(c, a, iq, t, h, cs, sn):
    """Token t, head h on this wave: lane l takes elements 2l, 2l + 1.

    ``cs`` / ``sn`` are this lane's RoPE cos/sin for token t, loaded by
    ``run_iquant`` before its iqrdy wait (the same for every head of the token)."""
    lane = c["lane"]
    w = fx.Int32(
        bo.buffer_load(
            rsrc(iq), (t * IQ_ROWS + h * DIM) // 2 + lane, vec_width=1, dtype=T.i32,
            cache_modifier=CM_DEV,
        )
    )  # fmt: skip
    v0 = (w << 16).bitcast(fx.Float32)
    v1 = (w & fx.Int32(-65536)).bitcast(fx.Float32)
    # RoPE (GPT-J pairs) on dims 64 ..
    tail = lane >= DIM // 4
    # separate products and sums, as the Triton kernel compiles
    re = bf16_round(v0 * cs - v1 * sn)
    im = bf16_round(v0 * sn + v1 * cs)
    v0 = tail.select(re, v0)
    v1 = tail.select(im, v1)
    # rope_tail_fake_quant_fp4_row: a 32-group = 16 lanes
    amax = butterfly(fx.max(abs(v0), abs(v1)), (1, 2, 4, 8), fx.max)
    a6 = fx.max(amax, fx.Float32(FP4_AMAX_FLOOR)) * fx.Float32(INV6)
    bits = a6.bitcast(fx.Int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(
        fx.Int32(1), fx.Int32(0)
    )
    scale, inv = _pow2_bits(e), _pow2_bits(254 - e)

    def fake(v):
        s = fx.min(fx.max(v * inv, fx.Float32(-6.0)), fx.Float32(6.0))
        mag = abs(s)
        step = (mag < 2.0).select(
            fx.Float32(0.5), (mag < 4.0).select(fx.Float32(1.0), fx.Float32(2.0))
        )
        istep = (mag < 2.0).select(
            fx.Float32(2.0), (mag < 4.0).select(fx.Float32(1.0), fx.Float32(0.5))
        )
        sgn = (s > 0.0).select(
            fx.Float32(1.0), (s < 0.0).select(fx.Float32(-1.0), fx.Float32(0.0))
        )
        q = fx.Float32(fmath.roundeven(mag * istep)) * step * sgn
        return bf16_round(q * scale)

    v0, v1 = fake(v0), fake(v1)
    # quantize_fp4_indexer_row (RNE)
    amax = butterfly(fx.max(abs(v0), abs(v1)), (1, 2, 4, 8), fx.max)
    sf = fx.max(div_rn(amax, fx.Float32(6.0), fx.Float32(INV6)), fx.Float32(1.0e-4))
    sbits = sf.bitcast(fx.Int32)
    se = ((sbits >> 23) & 0xFF) + ((sbits & 0x7FFFFF) != 0).select(
        fx.Int32(1), fx.Int32(0)
    )
    se = fx.min(fx.max(se, fx.Int32(1)), fx.Int32(254))
    sinv = _pow2_bits(254 - se)
    byte = _e2m1_code(v0 * sinv) | (_e2m1_code(v1 * sinv) << 4)
    bo.buffer_store(
        fx.Int8(byte), rsrc(a["iq_out"]), (t * HEADS + h) * (DIM // 2) + lane
    )
    # the scale byte of 32-group g at [t, 0, g, h % 16, h // 16]; the pad bytes
    # 2..3 of the dword stay zero from the buffer's allocation
    if lane % 16 == 0:
        g = lane // 16
        at = t * QS_ROW + g * 64 + (h % 16) * 4
        bo.buffer_store(fx.Int8(se), rsrc(a["iqs_out"]), at + h // 16)


# ---------------------------------------------------------------- drivers


@flyc.jit
def run_iw(c, a, rows, iw0, lds, row0=0, push=None):
    """The head weights of rows row0 .. row0 + rows (the step's, or token
    parallel this rank's) once its rows' norms published them (``xrdy``: two flags
    a row, at its local index).  The (token tile, 16-head tile) tasks' ten 512-K
    splits run one a pool CTA (the CTAs with no other K1 stage), each split's 16
    steps chained on one wave (two splits concurrent on waves 0 and 1 when a CTA
    has two); a task's first split CTA sums its ten partials in split order."""
    tid = c["tid"]
    tiles = -(-rows // 16)
    nsplit = 2 * tiles * IW_SPLITS
    pool = iw_pool(c["S"], c["d"].tp, c.get("tok_par", False), iw0)
    npool = sum(hi - lo for lo, hi in pool)
    bid = c["bid"]
    pidx = fx.Int32(0)
    hit = fx.Int32(0)
    for lo, hi in pool:
        pidx = pidx + fx.min(fx.max(bid - lo, 0), hi - lo)
        hit = hit | ((bid >= lo) & (bid < hi)).select(fx.Int32(1), fx.Int32(0))
    if hit == 1:
        # only the CTAs that own a split read the normed rows: poll their xrdy flags
        # there (the idle pool CTAs poll nothing, so the one xrdy line is not
        # hammered by every free CTA; an index CTA polls xrdy before its iq burst)
        if pidx < nsplit:
            if tid < 2 * rows:
                c["mb"].poll([(c["xrdy"], fx.min(tid, 2 * rows - 1), 1)])
            lds_barrier()

        def params(u):
            task = u // IW_SPLITS
            t0 = (task // 2) * 16
            return t0, fx.min(fx.Int32(16), rows - t0), task % 2, u % IW_SPLITS

        # two splits a CTA a round when the pool needs rounds (waves 0 / 1)
        span = 2 * npool
        rounds = (nsplit + span - 1) // span
        for i in range_constexpr(rounds):
            u0 = pidx + i * span
            rem = nsplit - i * span
            if const_expr(rem <= npool):
                if u0 < nsplit:
                    t0, n, ht, sp = params(u0)
                    stage_iw_split(
                        c, a["normed_out"], a["iw_w"], c["iwp"],
                        plus(row0, t0), n, ht, sp, u0,
                    )  # fmt: skip
                    iw_publish(c, c["iwrdy"], u0)
            else:
                u1 = u0 + npool
                valid1 = u1 < nsplit
                t0a, na, hta, spa = params(u0)
                # an invalid second split (a CTA with one split) is skipped; its
                # parameters are clamped to the last real split's
                t0b, nb_, htb, spb = params(fx.min(u1, fx.Int32(nsplit - 1)))
                stage_iw_split2(
                    c, a["normed_out"], a["iw_w"], c["iwp"], row0,
                    t0a, na, hta, spa, u0, t0b, nb_, htb, spb, u1, valid1,
                )  # fmt: skip
                iw_publish2(c, c["iwrdy"], u0, u1, valid1)
        # one pool CTA a (token tile, 16-head tile) task reduces its ten splits in
        # split order, after the CTA's own splits are published
        if pidx < 2 * tiles:
            t0 = (pidx // 2) * 16
            n = fx.min(fx.Int32(16), rows - t0)
            stage_iw_reduce(
                c, c["iwp"], c["iwrdy"], a["iw_out"], a["iw_scale"],
                plus(row0, t0), n, pidx % 2, pidx * IW_SPLITS, push,
            )  # fmt: skip


@flyc.jit
def run_iquant(c, a, s):
    """Token-parallel index query epilogue: sum every token tile's chain partials
    (``stage_iq``: chain k on wave k) in chain order, RoPE, FP4 fake-quant and E2M1
    pack a 16-column task a CTA.

    A 32-dim FP4 quant group spans two partner CTAs (tasks 2g and 2g + 1): each
    computes its 16-dim half-amax, exchanges that one float through a tagged pair
    in the K1-internal ``iq`` region, and derives the group's post-fake-quant amax
    analytically from the group amax (the fake-quant grid is monotone in |v|), so
    one exchange replaces ``iq_publish`` plus ``run_iquant``'s iqrdy poll and load."""
    tid, lane = c["tid"], c["lane"]
    xl = c["xl"]
    nch = len(iq_chains(s))
    task = c["bid"]
    h = task // 8
    sub = task % 8
    g = sub // 2
    tail = sub >= 4
    p = lane % 8
    t = c["wave"] * 8 + lane // 8
    # this lane's RoPE position/cos/sin, issued before the LDS reduction so their
    # latency hides under it; dead lanes clamp to the last token
    tcl = fx.min(t, s - 1)
    pos = ld_i32(a["pos"], 2 * tcl)
    pos = ((pos >= 0) & (pos < a["num_pos"])).select(pos, fx.Int32(0))
    j = fx.max(8 * (sub - 4) + p, 0)
    cs = ld_f32(a["cos_sin"], pos * ROPE + j)
    sn = ld_f32(a["cos_sin"], pos * ROPE + ROPE // 2 + j)
    # 8 lanes a token (2 columns each), 8 tokens a wave: sum the chain partials of
    # this lane's two columns in chain order -> bf16 (the old row_sum + bf16 IQ
    # store/load, with no second barrier and no LDS staging)
    lds_barrier()
    if t < s:
        ti = t // TILE
        tl = t % TILE
        at = xl + ti * IQ_PART_WORDS + (16 * (p // 2) + tl) * 4 + 2 * (p % 2)
        acc = fx.Vector.filled(2, 0.0, fx.Float32)
        for w in range_constexpr(nch):
            acc = acc + fx.ptr_load(
                at + w * 256, result_type=fx.Vector.make_type(2, fx.Float32)
            )
        v0 = bf16_round(acc[0])
        v1 = bf16_round(acc[1])
        re = bf16_round(v0 * cs - v1 * sn)
        im = bf16_round(v0 * sn + v1 * cs)
        v0 = tail.select(re, v0)
        v1 = tail.select(im, v1)
        # the 16-dim half's amax over its 8 lanes
        half = butterfly(fx.max(abs(v0), abs(v1)), (1, 2, 4), fx.max)
        base = c["iq"]
        if p == 0:
            c["mb"].put(base, task * s + t, half)
        pv = c["mb"].poll([(base, (task ^ 1) * s + t, 1)])[0][0]
        amax = fx.max(half, pv.bitcast(fx.Float32))
        a6 = fx.max(amax, fx.Float32(FP4_AMAX_FLOOR)) * fx.Float32(INV6)
        bits = a6.bitcast(fx.Int32)
        e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(
            fx.Int32(1), fx.Int32(0)
        )
        scale, inv = _pow2_bits(e), _pow2_bits(254 - e)

        def fake(v):
            s_ = fx.min(fx.max(v * inv, fx.Float32(-6.0)), fx.Float32(6.0))
            mag = abs(s_)
            step = (mag < 2.0).select(
                fx.Float32(0.5),
                (mag < 4.0).select(fx.Float32(1.0), fx.Float32(2.0)),
            )
            istep = (mag < 2.0).select(
                fx.Float32(2.0),
                (mag < 4.0).select(fx.Float32(1.0), fx.Float32(0.5)),
            )
            sgn = (s_ > 0.0).select(
                fx.Float32(1.0),
                (s_ < 0.0).select(fx.Float32(-1.0), fx.Float32(0.0)),
            )
            q = fx.Float32(fmath.roundeven(mag * istep)) * step * sgn
            return bf16_round(q * scale)

        v0, v1 = fake(v0), fake(v1)
        # the group's post-fake amax is the fake of its pre-fake amax (the grid is
        # monotone in |v|), so no second exchange is needed
        amax2 = fake(amax)
        sf = fx.max(
            div_rn(amax2, fx.Float32(6.0), fx.Float32(INV6)),
            fx.Float32(1.0e-4),
        )
        sbits = sf.bitcast(fx.Int32)
        se = ((sbits >> 23) & 0xFF) + ((sbits & 0x7FFFFF) != 0).select(
            fx.Int32(1), fx.Int32(0)
        )
        se = fx.min(fx.max(se, fx.Int32(1)), fx.Int32(254))
        sinv = _pow2_bits(254 - se)
        byte = _e2m1_code(v0 * sinv) | (_e2m1_code(v1 * sinv) << 4)
        bo.buffer_store(
            fx.Int8(byte),
            rsrc(a["iq_out"]),
            (t * HEADS + h) * (DIM // 2) + 8 * sub + p,
        )
        if p == 0:
            if (sub & 1) == 0:
                bo.buffer_store(
                    fx.Int8(se),
                    rsrc(a["iqs_out"]),
                    t * QS_ROW + g * 64 + (h % 16) * 4 + h // 16,
                )


@flyc.jit
def iw_from(c, iwg, t):
    """Row t, another rank's: its head weights from IWG (bf16 pairs) -> ``iw_out``,
    two pair slots (16 B) a thread and one 8 B store."""
    tid = c["tid"]
    if tid < HEADS // 4:
        (w0, w1) = c["mb"].poll([(iwg, t * (HEADS // 2) + 2 * tid, 2)])[0]
        bo.buffer_store(
            fx.Vector.from_elements([w0, w1], fx.Int32),
            rsrc(c["args"]["iw_out"]),
            t * (HEADS // 2) + 2 * tid,
        )
