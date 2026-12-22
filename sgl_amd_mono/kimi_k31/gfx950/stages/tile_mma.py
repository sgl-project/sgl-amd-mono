# SPDX-License-Identifier: Apache-2.0
"""bf16 MFMA tile GEMM stage through LDS (the wide-row launch's dense GEMMs).

A task is a [bm token rows x bn weight rows] output tile over one K slice:
out[m0 .., n0 ..] = x[m0 .., k0 ..] @ W[n0 .., k0 ..]^T. The 8 waves form a
wm x wn grid of (bm / wm) x (bn / wn) sub-tiles, so no wave shares another's
output and nothing is reduced across waves. K walks in BK = 64 steps: the CTA
loads the step's x and W tiles (16 B a thread a piece) DEPTH steps ahead into
registers, writes them into one of two LDS buffers, and the waves read their
MFMA operands from LDS. LDS rows are padded to 72 bf16 (36 words): 16 rows of
one ds_read_b128 then start on 16 distinct 4-bank groups.

K is split across CTAs (``ks``) because a full-K 128 x 128 tile leaves most
CUs idle at these widths; with ks > 1 a task leaves f32 partials for the
consumer to sum (``tile.f32_emit``).
"""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int64, T

from sgl_amd_mono.common.ops import CM_NT, fp8_to_bf16x8, mfma_bf16, rsrc
from sgl_amd_mono.common.plan import THREADS, WAVES, kernel_sources, key_tuple
from sgl_amd_mono.kimi_k3.gfx950.stages.wfmt import BF16, fp8_tile_byte
from sgl_amd_mono.kimi_k31.gfx950.stages.tile import (
    atomic_emit,
    atomic_lin,
    bf16_emit,
    f32_emit,
)

SOURCES = kernel_sources(__name__)

BK = 64
RW = (BK + 8) // 2  # i32 words an LDS row
PIECES = BK // 8  # 16 B pieces a row a step
DEPTH = 3  # K steps of loads in flight


def lds_words(bm, bn):
    """i32 words of LDS a (bm, bn) task uses: two buffers of x and W rows (the
    shuffled epilogue's f32 tile reuses them)."""
    return max(2 * (bm + bn) * RW, bm * (bn + 4))


def _shuffle(tid, lane, wave, acc, cl, bm, bn, tm, tn, wy, wx, m0, lin):
    """Accumulators -> the f32 [bm, bn + 4] tile in LDS ``cl`` -> ``lin`` = (e,
    add): consecutive lanes add consecutive e-element runs of a row."""
    e, add = lin
    gpu.barrier()
    for t in range_constexpr(len(acc)):
        for b in range_constexpr(len(acc[0])):
            row = wy * tm + t * 16 + lane % 16
            col = wx * tn + b * 16 + 4 * (lane // 16)
            fx.ptr_store(acc[t][b], cl + row * (bn + 4) + col)
    gpu.barrier()
    per = 64 * e
    # the adds cover the tile once: whole runs of ``per`` elements a wave, e elements a lane inside a row
    assert bm * bn % (per * WAVES) == 0 and bn % e == 0
    for i in range_constexpr(bm * bn // (per * WAVES)):
        idx = (i * WAVES + wave) * per + lane * e
        row, col = idx // bn, idx % bn
        p = cl + row * (bn + 4) + col
        if const_expr(e == 8):
            v0 = fx.Vector(
                fx.ptr_load(p, result_type=fx.Vector.make_type(4, fx.Float32))
            )
            v1 = fx.Vector(
                fx.ptr_load(p + 4, result_type=fx.Vector.make_type(4, fx.Float32))
            )
            add(m0 + row, col, [v0[d] for d in range(4)] + [v1[d] for d in range(4)])
        elif const_expr(e > 1):
            v = fx.Vector(
                fx.ptr_load(p, result_type=fx.Vector.make_type(e, fx.Float32))
            )
            add(m0 + row, col, [v[d] for d in range(e)])
        else:
            add(m0 + row, col, [fx.ptr_load(p)])


def _loads(
    tid,
    xr,
    ldx,
    m,
    m0,
    wr,
    ldw,
    n,
    n0,
    k0,
    bm,
    bn,
    xcm=0,
    wrow=None,
    wfmt=BF16,
    part="xw",
    pad_skip=False,
):
    """One K step's pieces: x rows m0 .. + bm, W rows n0 .. + bn (clamped; ``wrow`` maps a
    W row to the row it is stored at; ``wfmt`` selects bf16 or FP8/FP8-shuffled W loads).
    ``part``: "x" or "w" issues only that operand's pieces."""
    rows_per_i = THREADS // PIECES
    tail = (m % bm) if (pad_skip and m % bm != 0) else bm
    multi_m = m > bm
    out = []
    for is_w, rows, base, r, ld, lim, cm, rmap in (
        ((False, bm, m0, xr, ldx, m, xcm, None),) if "x" in part else ()
    ) + (((True, bn, n0, wr, ldw, n, CM_NT, wrow),) if "w" in part else ()):
        tot = rows * PIECES
        for i in range_constexpr((tot + THREADS - 1) // THREADS):
            e = (
                fx.min(tid + THREADS * i, tot - 1)
                if tot % THREADS
                else tid + THREADS * i
            )
            # an x row past m reads past the descriptor's bound: zeros with no memory request
            # (its output row is masked; x's descriptor holds m rows)
            row = fx.min(base + e // PIECES, lim - 1) if is_w else base + e // PIECES
            if const_expr(rmap is not None):
                row = rmap(row)
            r_lo = i * rows_per_i
            r_hi = min((i + 1) * rows_per_i, bm)
            if const_expr(is_w and wfmt != BF16):
                byte = fp8_tile_byte(wfmt, row, k0 + (e % PIECES) * 8, ld)
                v = fx.Vector(
                    bo.buffer_load(
                        r, byte // 4, vec_width=2, dtype=T.i32, cache_modifier=cm
                    )
                )
            elif const_expr(pad_skip and not is_w and i >= 1 and r_hi > tail):
                if const_expr(r_lo >= tail):
                    if const_expr(not multi_m):
                        v = None
                    else:
                        v = _x_piece(
                            m0 + bm <= m,
                            r,
                            (row * ld + k0 + (e % PIECES) * 8) // 2,
                            cm,
                        )
                else:
                    v = _x_piece(
                        row < m, r, (row * ld + k0 + (e % PIECES) * 8) // 2, cm
                    )
            else:
                word = (row * ld + k0 + (e % PIECES) * 8) // 2
                v = fx.Vector(
                    bo.buffer_load(r, word, vec_width=4, dtype=T.i32, cache_modifier=cm)
                )
            out.append((e, v))
    return out


@flyc.jit
def _x_piece(live, r, word, cm):
    """An x piece of a row below m (``live``); a row past m: zeros, no load (``pad_skip``)."""
    v = fx.Vector.filled(4, 0, fx.Int32)
    if live:
        v = fx.Vector(bo.buffer_load(r, word, vec_width=4, dtype=T.i32, cache_modifier=cm))
    return v


@flyc.jit
def _x_store(live, v, p):
    """An x piece into LDS when its row is below m (``live``; ``_x_zero`` cleared the rows past m)."""
    if live:
        fx.ptr_store(v, p)


@flyc.jit
def _x_zero(tid, xs, bm, d0, rem_pad):
    """``pad_skip``: clear the ``rem_pad`` (< 16) x rows ``d0 .. d0 + rem_pad`` in both LDS
    buffers once a task (power-of-2 bit indexing: 16 rows x 2 buffers x 16 lanes = 512 threads)."""
    r_off = tid // 32
    sub = tid % 32
    buf = sub // 16
    w4 = sub % 16
    zr = d0 + r_off
    if (r_off < rem_pad) & (w4 < RW // 4) & (zr < bm):
        fx.ptr_store(
            fx.Vector.filled(4, 0, fx.Int32),
            xs + buf * bm * RW + zr * RW + w4 * 4,
        )


def _store(
    pieces, xs, ws, buf, bm, bn, wfmt=BF16, live_rows=None, tail=None
):
    """Write a step's pieces into LDS buffer ``buf`` (a clamped duplicate rewrites
    the same words with the same data). ``live_rows`` (``pad_skip``): x rows of the tile below m; past a
    thread's first x piece the pieces of the other rows are not stored."""
    nx = len(pieces) - (bn * PIECES + THREADS - 1) // THREADS
    rows_per_i = THREADS // PIECES
    t_lim = bm if tail is None else tail
    for j, (e, v) in enumerate(pieces):
        if const_expr(j < nx):
            if const_expr(v is None):
                continue
            r_lo = j * rows_per_i
            r_hi = min((j + 1) * rows_per_i, bm)
            if const_expr(live_rows is not None and j >= 1 and r_hi > t_lim):
                _x_store(
                    (live_rows >= bm) if const_expr(r_lo >= t_lim) else (e // PIECES < live_rows),
                    v,
                    xs + buf * bm * RW + (e // PIECES) * RW + (e % PIECES) * 4,
                )
                continue
            lds, rows = xs, bm
        else:
            lds, rows = ws, bn
            if const_expr(wfmt != BF16):
                v = fp8_to_bf16x8(v[0], v[1]).bitcast(fx.Int32)
        fx.ptr_store(v, lds + buf * rows * RW + (e // PIECES) * RW + (e % PIECES) * 4)


def _frag(lds, buf, rows, row, kk, lane):
    return fx.Vector(
        fx.ptr_load(
            lds + buf * rows * RW + row * RW + kk * 16 + (lane // 16) * 4,
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
    )


def pad_units(m, bm):
    """Whether ``mma_tile``'s ``pad_skip`` is for a stage of m rows on bm-row tiles:
    - one row tile (``m <= bm``): holds a 16-row MFMA unit with no row below m, or any row
      past m among the x pieces a thread loads past its first (``bm > THREADS / PIECES``);
    - multiple row tiles (``m > bm``): the tail row tile holds at least two whole 16-row
      MFMA units wholly past m (``rem = m % bm != 0`` and ``bm - rem >= 32``) on tiles
      without 4-chunk tail-clamped register pressure (``bm <= 160 or bm % 64 == 0``).
      Always-live units and x chunks stay unbranched.
    """
    rem = m % bm
    if rem == 0:
        return False
    if m <= bm:
        return bm - rem >= 16 or bm * PIECES > THREADS
    return bm - rem >= 32 and (bm <= 160 or bm % 64 == 0)


@flyc.jit
def _unit_mma(live, acc_t, a, xs, buf, bm, row, kk, lane):
    """One 16-row unit's MFMAs of a K half step (``mma_tile``'s, ``pad_skip``): made only when the unit holds
    a row below m (``live``, uniform across the wave); its accumulators stay 0 otherwise."""
    if live:
        xb = _frag(xs, buf, bm, row, kk, lane).bitcast(fx.BFloat16)
        acc_t = [
            mfma_bf16(a[b].bitcast(fx.BFloat16), xb, acc_t[b]) for b in range(len(a))
        ]
    return acc_t


def mma_tile(
    tid,
    x,
    ldx,
    m,
    m0,
    w,
    ldw,
    n,
    n0,
    k0,
    kt,
    bm,
    bn,
    wm,
    wn,
    xs,
    ws,
    emit,
    depth=DEPTH,
    lin=None,
    cl=None,
    xcm=0,
    wrow=None,
    wfmt=BF16,
    w_scale=None,
    wn_lim=None,
    wn0=None,
    wpre=None,
    pad_skip=False,
):
    """One task: K columns k0 .. k0 + kt of the [bm, bn] tile at (m0, n0);
    ``emit(row, col, v, live)`` gets 4 output columns n0 + col .. of token
    row ``row`` (absolute; the emit masks row >= m and columns >= n). With ``lin``
    (``tile.atomic_lin``) the tile is shuffled through the f32 LDS ``cl`` (aliasing
    xs / ws) into lane-contiguous adds instead. ``xcm``: x's load cache policy
    (CM_DEV when another XCD's CTA wrote x in this launch). ``wrow``: W row -> the row it
    is stored at (W rows gathered from slices of one buffer). ``wfmt`` + ``w_scale``:
    read FP8 / FP8-shuffled W, widen into LDS, and apply the fp32 per-row scale to the
    accumulators before emit/shuffle. ``wn_lim`` / ``wn0``: row limit and base inside
    ``w`` when ``w`` is a sub-table of the global ``[0, n)`` output rows. ``wpre``: the
    first K steps' W pieces already issued (``w_preload``, before the task's x wait). ``pad_skip``: a wave makes
    no MFMA for a 16-row unit wholly past row m (zero x rows, masked outputs: the same sums everywhere else)."""
    assert wm * wn == WAVES and kt % BK == 0
    lane, wave = tid % 64, tid // 64
    tm, tn = bm // wm, bn // wn
    mt, nt = tm // 16, tn // 16
    assert mt * 16 == tm and nt * 16 == tn
    wy, wx = wave // wn, wave % wn
    xr, wr = rsrc(x, m * ldx * 2), rsrc(w)
    w_lim = n if wn_lim is None else wn_lim
    w_base = n0 if wn0 is None else wn0
    steps = kt // BK
    acc = [[fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(nt)] for _ in range(mt)]

    pad_skip = bool(pad_skip) and (m % bm != 0)
    tail = (m % bm) if pad_skip else bm
    multi_m = m > bm

    def loads(j, part="xw"):
        return _loads(
            tid,
            xr,
            ldx,
            m,
            m0,
            wr,
            ldw,
            w_lim,
            w_base,
            k0 + j * BK,
            bm,
            bn,
            xcm,
            wrow,
            wfmt,
            part,
            pad_skip,
        )

    # pad_skip: a thread's x pieces past its first (tile rows THREADS / PIECES ..) are loaded and stored only
    # for rows below m on chunks past tail (always-live chunks stay unbranched, wholly-tail chunks check m0+bm<=m)
    live_rows = None
    if const_expr(pad_skip and bm * PIECES > THREADS):
        live_rows = m - m0
        if const_expr(tail >= THREADS // PIECES and tail % 16 != 0):
            _x_zero(tid, xs, bm, live_rows, 16 - (tail % 16))
    if const_expr(wpre is not None):
        assert len(wpre) == min(depth, steps)
        pend = [loads(j, "x") + wpre[j] for j in range(min(depth, steps))]
    else:
        pend = [loads(j) for j in range(min(depth, steps))]
    rocdl.sched_barrier(0)
    _store(pend.pop(0), xs, ws, 0, bm, bn, wfmt, live_rows, tail)
    if depth < steps:
        pend.append(loads(depth))
    gpu.barrier()
    pipe = os.environ.get("K31_MMA_PIPE", "1") != "0" and bm <= 128 and m <= bm
    for j in range_constexpr(steps):
        buf = j % 2
        if const_expr(pipe):
            if j + 1 < steps and j + 1 + depth < steps:
                pend.append(loads(j + 1 + depth))
        for kk in range_constexpr(BK // 32):
            a = [
                _frag(ws, buf, bn, wx * tn + b * 16 + lane % 16, kk, lane)
                for b in range(nt)
            ]
            for t in range_constexpr(mt):
                if const_expr(pad_skip):
                    d = tail - t * 16
                    lim = 0 if d <= 0 else min(wm, (d + tm - 1) // tm)
                    if const_expr(lim == 0 and not multi_m):
                        continue
                    if const_expr(lim < wm):
                        live_t = (
                            (m0 + bm <= m)
                            if const_expr(lim == 0)
                            else (m0 + wy * tm + t * 16 < m)
                        )
                        acc[t] = _unit_mma(
                            live_t,
                            acc[t],
                            a,
                            xs,
                            buf,
                            bm,
                            wy * tm + t * 16 + lane % 16,
                            kk,
                            lane,
                        )
                        continue
                xb = _frag(
                    xs, buf, bm, wy * tm + t * 16 + lane % 16, kk, lane
                ).bitcast(fx.BFloat16)
                for b in range_constexpr(nt):
                    acc[t][b] = mfma_bf16(a[b].bitcast(fx.BFloat16), xb, acc[t][b])
            if const_expr(pipe and kk == 0):
                if j + 1 < steps:
                    rocdl.sched_barrier(0)
                    _store(pend.pop(0), xs, ws, 1 - buf, bm, bn, wfmt, live_rows, tail)
                    rocdl.sched_barrier(0)
        rocdl.sched_barrier(0)
        if j + 1 < steps:
            if const_expr(not pipe):
                _store(pend.pop(0), xs, ws, 1 - buf, bm, bn, wfmt, live_rows, tail)
                if j + 1 + depth < steps:
                    pend.append(loads(j + 1 + depth))
                rocdl.sched_barrier(0)
            gpu.barrier()
    if const_expr(wfmt != BF16):
        r_sc = rsrc(w_scale)
        for b in range_constexpr(nt):
            col = wx * tn + b * 16 + 4 * (lane // 16)
            sc = fx.Vector(
                bo.buffer_load(r_sc, fx.min(n0 + col, n - 4), vec_width=4, dtype=T.f32)
            )
            for t in range_constexpr(mt):
                acc[t][b] = fx.Vector.from_elements(
                    [acc[t][b][e] * sc[e] for e in range(4)], fx.Float32
                )
    if const_expr(lin is not None):
        _shuffle(tid, lane, wave, acc, cl, bm, bn, tm, tn, wy, wx, m0, lin)
        return
    for t in range_constexpr(mt):
        for b in range_constexpr(nt):
            row = m0 + wy * tm + t * 16 + lane % 16
            col = wx * tn + b * 16 + 4 * (lane // 16)
            emit(row, col, acc[t][b], None)


def w_preload(
    tid,
    w,
    ldw,
    n,
    n0,
    k0,
    kt,
    bm,
    bn,
    depth=DEPTH,
    wrow=None,
    wfmt=BF16,
    wn_lim=None,
    wn0=None,
):
    """The W pieces of a task's first ``depth`` K steps (``mma_tile``'s ``wpre``): the
    weights need no hand-off, so a CTA issues them before it waits for its x."""
    wr = rsrc(w)
    w_lim = n if wn_lim is None else wn_lim
    w_base = n0 if wn0 is None else wn0
    return [
        _loads(
            tid,
            None,
            0,
            0,
            0,
            wr,
            ldw,
            w_lim,
            w_base,
            k0 + j * BK,
            bm,
            bn,
            0,
            wrow,
            wfmt,
            "w",
        )
        for j in range(min(depth, kt // BK))
    ]


_BUILDS: dict = {}


def standalone(
    m, n, k, bm=128, bn=128, wm=2, wn=4, ks=1, depth=DEPTH, mode="part", pre=False
):
    """Grid (n tiles, ks, m tiles): bf16 out[m, n] at ks = 1; with ks > 1 by
    ``mode``: "part" f32 partials out[ks, m, n] that the consumer sums, "atom"
    f32 adds into a zeroed out[m, n], "atombf" packed bf16x2 adds into a zeroed
    bf16 out[m, n]; "lin" / "linbf" the same adds after an LDS shuffle, lane
    contiguous."""
    keyed = key_tuple(locals(), SOURCES)
    key = (m, n, k, bm, bn, wm, wn, ks, depth, mode, pre)
    if key in _BUILDS:
        return _BUILDS[key]
    kt = k // ks
    assert k % ks == 0 and kt % BK == 0
    tn_, tm_ = (n + bn - 1) // bn, (m + bm - 1) // bm

    @fx.struct
    class AbLds:
        xs: fx.Array[fx.Int32, 2 * bm * RW, 16]
        ws: fx.Array[fx.Int32, 2 * bn * RW, 16]

    @fx.struct
    class CLds:
        c: fx.Array[fx.Float32, bm * (bn + 4), 16]

    @fx.union
    class Smem:
        ab: AbLds
        c: CLds

    name = f"k31_mma_m{m}_n{n}_k{k}_t{bm}x{bn}_w{wm}x{wn}_ks{ks}_d{depth}_{mode}" + (
        "_pre" if pre else ""
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def mma_kernel(x: Int64, w: Int64, out: Int64):
        tid = fx.thread_idx.x
        n0 = fx.block_idx.x * bn
        sk = fx.block_idx.y
        m0 = fx.block_idx.z * bm
        st = fx.SharedAllocator().allocate(Smem)
        lds, cl = st.ab.peek(), st.c.peek().c.ptr
        lin = None
        if const_expr(ks == 1):
            emit = bf16_emit(out, n, n0, m, n)
        elif const_expr(mode == "part"):
            emit = f32_emit(out + fx.Int64(sk) * (m * n * 4), n, n0, m, n)
        elif const_expr(mode in ("atom", "atombf")):
            emit = atomic_emit(out, n, n0, m, n, mode == "atombf")
        else:
            emit = None
            lin = atomic_lin(out, n, n0, m, n, mode == "linbf")
        wpre = (
            w_preload(tid, w, k, n, n0, sk * kt, kt, bm, bn, depth) if pre else None
        )
        mma_tile(
            tid,
            x,
            k,
            m,
            m0,
            w,
            k,
            n,
            n0,
            sk * kt,
            kt,
            bm,
            bn,
            wm,
            wn,
            lds.xs.ptr,
            lds.ws.ptr,
            emit,
            depth,
            lin,
            cl,
            wpre=wpre,
        )

    @flyc.jit
    def launch(x: Int64, w: Int64, out: Int64, stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        _ = keyed
        mma_kernel(x, w, out).launch(
            grid=(tn_, ks, tm_), block=(THREADS,), stream=stream
        )

    _BUILDS[key] = launch
    return launch
