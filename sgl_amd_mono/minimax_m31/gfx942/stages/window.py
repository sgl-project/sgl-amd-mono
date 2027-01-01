# SPDX-License-Identifier: Apache-2.0
"""Window attention of the DSpark draft on gfx942 (MI300X), TP4: SGLang's bits.

What SGLang's ``extend_attention_fwd`` computes for a draft block
(``DSparkMiniMaxAttention``: non-causal, sliding window): a request has ``QPR`` query
rows of ``HQ`` heads; row j sees the last ``min(prefix, WINDOW)`` committed keys of
its request whose window index n holds ``window + j <= n + WINDOW``, and the QPR keys
of its own block. One KV head a rank, bf16 K / V ``[slots, 1, D]`` a layer.

SGLang's kernel (``_fwd_kernel``; on gfx942 a program a (request, head), 64 keys a
block) walks a row's keys in slices of ``SLICE``: the window's from its first key
on, then the block's own as the last slice. With e the largest score so far (-inf),
deno = 0 and acc[d] = 0, a slice does

    qk[n]  = dot(q, k_n) * D ** -0.5 where the row sees key n, else -inf
    e2     = max(max_n qk[n], e)             (NO_KEY for a slice with no key seen)
    rs     = exp(e - e2);  p[n] = exp(qk[n] - e2)
    deno   = fma(deno, rs, sum_n p[n])
    acc[d] = fma(acc[d], rs, sum_n bf16(p[n]) v_n[d])
    e      = e2

(the block's slice: the MFMAs of its sum start from acc[d] * rs instead), and the
row's output is bf16(acc / deno). Every value here is computed by the operations the
kernel's code does, in its order: the dot over D as ``ops.mfma_bf16`` sums it, exp
as ``_exp``, a slice's sum of p as ``_slice_sum``, P V as four K 16 MFMAs a slice
over the keys in order. What runs in another order is only the maximum: a slice's e
is the largest of the slices' maxima before it and its own, taken as they arrive.
A maximum of floats does not depend on its order (``v_max_f32``: of a NaN and a
number the number, +0 above -0), so e, and with it every p, rs, deno and acc, is
the kernel's, and the output its bytes.

Two stages, a task a workgroup:

    segment  (request, slice, share): the slice's ``SLICE`` window keys. The
             workgroup loads the keys' K rows into LDS, each of QPR waves takes one
             query row (its HQ heads the columns of an MFMA tile): the scores, the
             slice's maximum of every (row, head) -> scratch (``wmax``), their flag
             (``xflag``). V transposed into the same LDS; then, the flags of the
             slices before it seen, their maxima, the slice's e, rs, p and sum p,
             and P V from zero -> scratch (``wrl``, ``wpv``; the window's last e:
             ``wtop``), its flag (``wflag``). Where a slice has two workgroups
             (``SEGMENT_SHARES``) each does all of this and stores its half of the
             P V's dim tiles; the first stores what the slice has once.
    fold     (request, row, 4 heads): the block's scores against the row; then,
             the request's segments' flags seen, a thread a (head, dim): deno and
             acc over the window's slices in order, every slice's P V of its dim
             loaded at once and (rs, sum p) passed through LDS; then a wave a
             16-dim tile for the block's slice: its MFMAs from acc * rs, the
             division, bf16 -> ``out``; where the launch has an FP8 linear read
             these rows (``c["oquant"]``), each head also as that linear quantizes
             it: a head's 128 dims are one of its K blocks, FP8 and the block's
             scale (``fp8.quant_words``). A row's first task also stores the row's
             K / V into the pool (``c["store_block"]``), as SGLang's attention
             backend does before it attends (``_set_kv_buffer``: the bytes it is
             given, padded rows included).

A segment's stores are what bounds the stage (a workgroup stores so many bytes a
microsecond, whatever the others do), so a slice has a workgroup of its own, and two
where the step's segments leave as many free (one and two requests); where the
segments take every workgroup (two and four requests), the fold tasks follow on
theirs.

A request's slices, their keys and every operation are fixed by its own prefix
length, as in SGLang's kernel: its rows do not depend on the step's other requests.

The hand-offs are ``sync``'s: what a segment hands on (its maxima, later its
partial) is stored at device scope and its flag published after the workgroup's
stores are complete; a segment acquires the flags of the slices before it, a fold
task those of the segments it reads. A waiting thread polls one flag, and what the
flags announce is loaded once, after them: a wait does not re-load data.
In a layer launch (``draft_layer``) the fold's rows go to
the launch's scratch and each task announces them (``c["mflag"]``).
"""

import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import arith as farith
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.ops import (
    CM_DEV,
    bf16_pair,
    fresh,
    global_load,
    global_ptr,
    hw_exp2,
    mfma_bf16,
    rsrc,
    uniform,
    xshfl,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    first_task,
    kernel_sources,
    key_tuple,
    pair_layout,
)
from sgl_amd_mono.common.sync import Space, sreg

from ..fp8 import block_key, quant_words, row_place, rows_written
from ..sync import Mailbox, cta_sync, flag_after_stores

SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

D = 128  # head dim
HQ = 16  # query heads a rank (TP4)
QPR = 7  # query rows a request: the DSpark block
WINDOW = 4095  # committed keys a row sees at most: config sliding_window - 1
# keys of a slice, a segment task's: the kernel's BLOCK_N at head dim 128 on gfx942
SLICE = 64
SLICES = 64  # window slices a request: 64 * 64 >= WINDOW
QROWS = QPR * HQ  # (row, head) pairs of a request
KV_ROW = D * 2  # bytes of a key's K or V row in the pool
# LDS words of a row of the K tile (a key's D bf16) and of the transposed V tile (a
# dim's SLICE bf16), each 16 bytes off the banks, as ergo's; the tiles share the LDS
TILE_ROW = D // 2 + 4
VTILE_ROW = SLICE // 2 + 4
TILE_WORDS = max(SLICE * TILE_ROW, D * VTILE_ROW)
FOLD_HEADS = 4  # heads of a fold task: THREADS / D, a thread a (head, dim)
FOLD_TASKS = QPR * HQ // FOLD_HEADS  # a request's
# LDS words of a fold task: (rs, sum p) of its heads' slices, then a head's acc
# (a word a dim) with its deno behind it
FOLD_RL = 0
FOLD_ACC = FOLD_HEADS * SLICES * 2
FOLD_ACC_ROW = D + 4
# then a word a (head, wave): the key (``fp8.block_key``) of the head's 16 dims the wave
# holds, where the task quantizes its rows
FOLD_KEYS = FOLD_ACC + FOLD_HEADS * FOLD_ACC_ROW
assert FOLD_KEYS + FOLD_HEADS * 8 <= TILE_WORDS
# the scratch regions the stages name in c["args"]
DATA = ("wmax", "wrl", "wtop", "wpv")


def _f32(x: float) -> float:
    """``x`` rounded to an f32: the kernel holds its constants as f32."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


SCALE = _f32(D**-0.5)  # sm_scale, times a layer's k_scale: 1.0 (``draft._kv_descale``)
LOG2E = _f32(1.4426950408889634)
NEG_INF = float("-inf")
NO_KEY = -1e20  # the kernel's maximum of a slice in which a row sees no key


def traced(fn):
    """FlyDSL's AST rewriting on a helper, so its ``if`` over traced values lowers to
    control flow (a kernel rewrites only its own body)."""
    return ASTRewriter.transform(fn)


def _vrow(group, low):
    """The tile row of V's dim ``8 group + low`` in the transposed tile: an 8-dim
    group's rows rotated by the group's number. One LDS store of the transpose is 32
    threads a key group writing rows that are a multiple of 4 dims apart, and 8 rows
    are 8 VTILE_ROW = 0 words modulo the 32 banks: unrotated they would meet in a
    few banks."""
    return group * 8 + (low + group) % 8


class WindowBuild(msgspec.Struct, frozen=True):
    """The window attention launch of one width; every field is a scalar of the JIT
    cache key (``plan.key_tuple``)."""

    rows: int  # QPR x the step's requests
    launches: int = 5  # launches a step that tag from this epoch (the draft's layers)


def requests(rows: int) -> int:
    if rows % QPR or not 1 <= rows // QPR <= 4:
        raise ValueError(f"window attention takes 7, 14, 21 or 28 rows, not {rows}")
    return rows // QPR


# Workgroups a slice's segment is given to, by the step's rows: two while the step's
# segments then fit the launch's workgroups. Each computes the slice whole; the first
# stores its maxima, (rs, sum p) and the window's last e, each the P V of its share of
# the D / 16 dim tiles (their stores are the segment's longest part).
SEGMENT_SHARES = {7: 2, 14: 2, 21: 1, 28: 1}


def segment_shares(rows: int) -> int:
    requests(rows)
    return SEGMENT_SHARES[rows]


def segment_tasks(rows: int) -> int:
    """A task a (request, slice, share): (request x SLICES + slice) x shares + share."""
    return requests(rows) * SLICES * segment_shares(rows)


def fold_tasks(rows: int) -> int:
    """A task a (row, FOLD_HEADS heads); its flag (``c["mflag"]``) is theirs."""
    return requests(rows) * FOLD_TASKS


def scratch_pairs(rows: int) -> list[tuple[str, int]]:
    """The stages' tagged pairs, (name, count), a segment's two flags: its maxima
    are stored (``xflag``, a slice's), its partial is (``wflag``, a task's)."""
    n = requests(rows)
    return [("xflag", n * SLICES), ("wflag", segment_tasks(rows))]


def scratch_data(rows: int) -> list[tuple[str, int]]:
    """The stages' data regions, (name, bytes), all f32:

    wmax [request][row][head][slice]       the slice's maximum
    wrl  [request][row][head][slice][2]    (rs, sum p) of the slice
    wtop [request][row][head]              e after the window's last slice
    wpv  [request][slice][row][head][D]    the slice's P V
    """
    n = requests(rows)
    return [
        ("wmax", n * QROWS * SLICES * 4),
        ("wrl", n * QROWS * SLICES * 8),
        ("wtop", n * QROWS * 4),
        ("wpv", n * SLICES * QROWS * D * 4),
    ]


def scratch_layout(rows: int) -> dict[str, tuple[int, int]]:
    """Scratch regions of the stage as a launch of its own, name -> (byte offset,
    bytes): the pairs, then the data."""
    out = pair_layout(scratch_pairs(rows), align=256)
    off = -(-max(o + b for o, b in out.values()) // 256) * 256
    for name, nbytes in scratch_data(rows):
        out[name] = (off, nbytes)
        off += -(-nbytes // 256) * 256
    return out


def scratch_bytes(rows: int) -> int:
    return max(o + b for o, b in scratch_layout(rows).values())


def data_args(layout: dict, scratch) -> dict:
    """The data regions' entries of ``c["args"]``: each one's address and bytes."""
    out = {}
    for name in DATA:
        off, nbytes = layout[name]
        out[name] = scratch + fx.Int64(off)
        out[name + "_bytes"] = nbytes
    return out


# ---------------------------------------------------------------- access
def _ld(addr, i, n=1, dtype=fx.Int32, cm=0, nbytes=None, mask=None):
    """``n`` (1, 2, 4) elements of ``dtype`` at element ``i`` of the wave-uniform
    address ``addr``; with ``mask`` (and ``nbytes`` bounding the buffer) a lane whose
    mask is false reads zeros without a memory request."""
    # a masked access goes to the offset past every bounded buffer
    assert mask is None or nbytes is not None
    v = bo.buffer_load(
        rsrc(addr, nbytes),
        fx.Int32(i),
        vec_width=n,
        dtype=dtype,
        cache_modifier=cm,
        mask=mask,
    )
    return fx.Vector(v) if n > 1 else dtype(v)


def _st(addr, i, value, cm=0, mask=None, nbytes=None):
    """``value`` at element ``i`` of ``addr``; a lane whose ``mask`` is false stores
    nothing (``nbytes`` bounds the buffer)."""
    assert mask is None or nbytes is not None
    bo.buffer_store(
        fx.Vector(value).ir_value() if isinstance(value, fx.Vector) else value,
        rsrc(addr, nbytes),
        fx.Int32(i),
        cache_modifier=cm,
        mask=mask,
    )


def _gld2(addr):
    """Two i32 at a lane's own 64-bit address."""
    return fx.Vector(global_load(addr, 2))


def _gld4(addr):
    """Four i32 at a lane's own 64-bit address (a pool row: past a descriptor's
    base)."""
    return fx.Vector(global_load(addr, 4))


def _gst4(addr, words):
    """Four i32 to a lane's own 64-bit address."""
    fx.generic_store(global_ptr(addr, 4), words)


def _i64(v):
    return fx.Int64(v)


def _f(v):
    return fx.Float32(v)


def _half(word, hi: int):
    """The low or the high bf16 of a dword, in bits 0 .. 15."""
    return (word >> 16) & 0xFFFF if hi else word & 0xFFFF


def _zeros4():
    return fx.Vector.from_elements([fx.Float32(0.0)] * 4, fx.Float32)


def _mfma16(a, b, c):
    """c + the 16x16x16 bf16 product: a, b = 2 dwords a lane (4 bf16: lane % 16 = M
    or N, K 4 (lane // 16) .. + 4), c = 4 fp32 a lane (M 4 (lane // 16) .. + 4 of
    N lane % 16)."""
    a16 = fx.Vector(a).bitcast(fx.Int16)
    b16 = fx.Vector(b).bitcast(fx.Int16)
    return fx.Vector(
        fx.rocdl.mfma_f32_16x16x16bf16_1k(T.vec(4, T.f32), [a16, b16, c, 0, 0, 0])
    )


def _and(mask, lead):
    """``mask`` in the workgroup that stores what a slice has once (``lead``; None:
    the slice has one workgroup)."""
    return mask if lead is None else mask & lead


def _request(c, r):
    """Request ``r``'s (pool row of ``req_to_token``, window keys, first window
    position), each wave-uniform. A padded request of a graph replay carries a fill
    length: every index stays inside the table row."""
    a = c["args"]
    seq = uniform(_ld(a["seq_lens"], r * 2))
    seq = fx.min(fx.max(seq, fx.Int32(0)), a["r2t_cols"])
    rpi = uniform(_ld(a["req_pool_indices"], r * 2))
    rpi = fx.min(fx.max(rpi, fx.Int32(0)), a["r2t_rows"] - 1)
    wl = fx.min(seq, fx.Int32(WINDOW))
    return rpi, wl, seq - wl


# ---------------------------------------------------------------- the kernel's arithmetic
def _fmax(a, b):
    """The maximum as the kernel takes it (``v_max_f32``): of a NaN and a number,
    the number."""
    return fx.Float32(farith.maxnumf(a, b))


def _fma(a, b, c):
    return fx.Float32(fmath.fma(a, b, c))


def _exp(x, fused: bool):
    """``exp`` of an f32 as the kernel's code computes it: exp2 of x log2(e), a
    result below 2 ** -126 through a shift of 64. ``fused``: the product and the
    shift in one FMA (the code of a row's rs), not rounded apart (the code of P)."""
    log2e = _f(LOG2E)
    prod = x * log2e
    small = prod < _f(-126.0)
    shift = small.select(_f(64.0), _f(0.0))
    y = hw_exp2(_fma(x, log2e, shift) if fused else prod + shift)
    return small.select(y * _f(2.0**-64), y)


def _tree(xs):
    """The sum of ``xs`` by adjacent pairs, level by level."""
    xs = list(xs)
    while len(xs) > 1:
        xs = [xs[i] + xs[i + 1] for i in range(0, len(xs), 2)]
    return xs[0]


def _slice_max(qk):
    """A slice's maximum of a (row, head) from a lane's scores of the slice: with
    the wave's other key groups'; NO_KEY when the row sees none of its keys."""
    m = qk[0]
    for x in qk[1:]:
        m = _fmax(m, x)
    m = _fmax(m, xshfl(m, 32))
    m = _fmax(m, xshfl(m, 16))
    return (m == _f(NEG_INF)).select(_f(NO_KEY), m)


def _slice_sum(p):
    """A slice's sum of P of a (row, head) in the kernel's order, from a lane's 16
    values of it (key 16 t + 4 g + e at 4 t + e): the even and the odd ones by
    pairs, then the wave's key groups 0 + 2 and 1 + 3."""
    assert len(p) == SLICE // 4
    s = _tree(p[0::2]) + _tree(p[1::2])
    s = s + xshfl(s, 32)
    return s + xshfl(s, 16)


def _p_words(p4):
    """Four P of a lane -> their MFMA operand: bf16, two dwords."""
    return fx.Vector.from_elements(
        [
            bf16_pair(p4[0], p4[1]).bitcast(fx.Int32),
            bf16_pair(p4[2], p4[3]).bitcast(fx.Int32),
        ],
        fx.Int32,
    )


def _bf16_word(a, b):
    """(bf16(a), bf16(b)) in a dword, a NaN as the kernel's code writes it."""
    w = bf16_pair(a, b).bitcast(fx.Int32)
    lo = (a != a).select(fx.Int32(0x7FFF), w & 0xFFFF)
    hi = (b != b).select(fx.Int32(0x7FFF), (w >> 16) & 0xFFFF)
    return lo | (hi << 16)


def _prefix_max(c, base, g, upto, live):
    """The largest of ``wmax``'s elements ``base`` .. ``base + upto``, the maxima of a
    (row, head)'s slices before slice ``upto`` (-inf for none), once their flags
    are seen. A lane loads the 16 of its key group, the wave's four groups all
    ``SLICES``; what is not before ``upto`` is not loaded."""
    a = c["args"]
    span = SLICES // 4
    e = _f(NEG_INF)
    for i in range(span // 4):
        first = span * g + 4 * i
        v = _ld(
            a["wmax"],
            base + first,
            4,
            fx.Float32,
            cm=CM_DEV,
            nbytes=a["wmax_bytes"],
            mask=live & (first < upto),
        )
        for x in range(4):
            e = _fmax(e, ((first + x) < upto).select(fx.Float32(v[x]), _f(NEG_INF)))
    e = _fmax(e, xshfl(e, 32))
    return _fmax(e, xshfl(e, 16))


# ---------------------------------------------------------------- segment
@traced
def stage_segment(c, task):
    """Segment task ``task`` = request x SLICES + slice: the slice's maximum of
    every (row, head) and their flag, then its (rs, sum p) and P V and their flag.
    A slice the window does not have stores nothing."""
    a = c["args"]
    tid, lane, wave, tile = c["tid"], c["lane"], c["wave"], c["tile"]
    # task = (request x SLICES + slice) x shares + share; ``lead``: the share that
    # stores what the slice has once (None: the slice has this workgroup alone)
    shares = c["shares"]
    slot = task // shares if shares > 1 else task
    r = slot // SLICES
    sp = slot % SLICES
    share = task % shares if shares > 1 else None
    lead = (share == 0) if shares > 1 else None
    rpi, wl, off = _request(c, r)
    k0 = sp * SLICE
    n_valid = fx.max(fx.min(wl - k0, fx.Int32(SLICE)), fx.Int32(0))
    if n_valid > 0:
        table = a["r2t"] + fx.Int64(rpi) * fx.Int64(a["r2t_cols"]) * fx.Int64(4)
        # a thread's four keys: the V rows it transposes (dims 4 (tid % 32) .. + 4),
        # one of them its K row (dims 16 (tid % 8) .. + 16)
        vg = tid // 32
        vd = tid % 32
        bases, oks = [], []
        for jj in range_constexpr(4):
            key = vg * 4 + jj
            kn = fx.min(key, n_valid - 1)
            tok = _ld(table, fx.min(off + k0 + kn, a["r2t_cols"] - 1))
            tok = fx.Int64(fx.min(fx.max(tok, fx.Int32(0)), a["slots"] - 1))
            bases.append(tok * fx.Int64(KV_ROW))
            oks.append(key < n_valid)
        kj = (tid % 32) // 8
        kq = tid % 8
        kbase = bases[3]
        for jj in range_constexpr(3):
            kbase = _i64((kj == jj).select(bases[jj], kbase))
        kok = (tid // 8) < n_valid
        kw = [
            _gld4(a["k_cache"] + kbase + fx.Int64(kq * 32 + 16 * hh)) for hh in range(2)
        ]
        vw = [_gld2(a["v_cache"] + bases[jj] + fx.Int64(vd * 8)) for jj in range(4)]

        # this wave's query row, its heads the tile's columns
        h = lane % 16
        g = lane // 16
        j = fx.min(wave, fx.Int32(QPR - 1))
        live = wave < QPR
        qbase = (
            a["q"]
            + fx.Int64(r * QPR + j) * fx.Int64(a["q_stride"])
            + fx.Int64(h * KV_ROW)
        )
        qv = [_gld4(qbase + fx.Int64((32 * kc + 8 * g) * 2)) for kc in range(4)]

        zero = fx.Int32(0)
        key = tid // 8
        for hh in range_constexpr(2):
            fx.ptr_store(
                fx.Vector.from_elements(
                    [kok.select(kw[hh][e], zero) for e in range(4)], fx.Int32
                ),
                tile + (key * TILE_ROW + kq * 8 + hh * 4),
            )
        gpu.barrier()

        # scores: lane (head h, group g) holds keys 16 t + 4 g .. + 4 of every tile t
        v4 = fx.Vector.make_type(4, fx.Int32)
        qk = []
        for t in range_constexpr(SLICE // 16):
            acc = _zeros4()
            for kc in range_constexpr(4):
                ka = fx.Vector(
                    fx.ptr_load(
                        tile + ((16 * t + h) * TILE_ROW + kc * 16 + g * 4),
                        result_type=v4,
                    )
                )
                acc = mfma_bf16(
                    ka.bitcast(fx.BFloat16), qv[kc].bitcast(fx.BFloat16), acc
                )
            for e in range_constexpr(4):
                n = 16 * t + 4 * g + e
                seen = (n < n_valid) & (wl + j <= k0 + n + WINDOW)
                qk.append(seen.select(fx.Float32(acc[e]) * _f(SCALE), _f(NEG_INF)))
        mx = _slice_max(qk)
        qrow = j * HQ + h
        xbase = (r * QROWS + qrow) * SLICES
        first = live & (g == 0)
        _st(
            a["wmax"],
            xbase + sp,
            mx.bitcast(fx.Int32),
            cm=CM_DEV,
            mask=_and(first, lead),
            nbytes=a["wmax_bytes"],
        )
        # the maxima's flag; its barrier is the one the tile needs between the
        # scores and V
        flag_after_stores(c, c["xflag"], slot, _and(tid == 0, lead))

        # V transposed over the K tile: a row a dim (``_vrow``), 4 keys a 2-dword group
        for x in range_constexpr(4):
            w, hi = x // 2, x % 2
            parts = [_half(oks[jj].select(vw[jj][w], zero), hi) for jj in range(4)]
            fx.ptr_store(
                fx.Vector.from_elements(
                    [parts[0] | (parts[1] << 16), parts[2] | (parts[3] << 16)],
                    fx.Int32,
                ),
                tile + (_vrow(vd // 2, 4 * (vd % 2) + x) * VTILE_ROW + vg * 2),
            )

        # e after the slice, from the maxima of the slices before it: a thread a
        # flag of theirs; the barrier after them is also the V tile's
        if tid < sp:
            c["mb"].poll([(c["xflag"], r * SLICES + tid, 1)])
            c["mb"].acquire(Space.SCRATCH)
        cta_sync()
        e0 = _prefix_max(c, xbase, g, sp, live)
        e2 = _fmax(mx, e0)
        rs = _exp(e0 - e2, True)
        p = [_exp(qk[x] - e2, False) for x in range(SLICE // 4)]
        lsum = _slice_sum(p)
        pw = [_p_words(p[4 * t : 4 * t + 4]) for t in range(SLICE // 16)]

        # P V: lane (head h, group g) gets dims 16 dt + 4 g .. + 4 of every tile dt;
        # as the A operand its row is dim 16 dt + lane % 16
        v2 = fx.Vector.make_type(2, fx.Int32)
        for dt in range_constexpr(D // 16):
            vrow = _vrow(2 * dt + h // 8, h % 8)
            acc = _zeros4()
            for t in range_constexpr(SLICE // 16):
                va = fx.Vector(
                    fx.ptr_load(
                        tile + (vrow * VTILE_ROW + t * 8 + g * 2),
                        result_type=v2,
                    )
                )
                acc = _mfma16(va, pw[t], acc)
            _st(
                a["wpv"],
                ((r * SLICES + sp) * QROWS + qrow) * D + dt * 16 + g * 4,
                acc,
                cm=CM_DEV,
                # this workgroup's share of the dim tiles
                mask=live
                if shares == 1
                else live & (share == dt * shares // (D // 16)),
                nbytes=a["wpv_bytes"],
            )
        _st(
            a["wrl"],
            ((r * QROWS + qrow) * SLICES + sp) * 2,
            fx.Vector.from_elements([rs, lsum], fx.Float32),
            cm=CM_DEV,
            mask=_and(first, lead),
            nbytes=a["wrl_bytes"],
        )
        n_slices = (wl + (SLICE - 1)) // SLICE
        _st(
            a["wtop"],
            r * QROWS + qrow,
            e2.bitcast(fx.Int32),
            cm=CM_DEV,
            mask=_and(first, lead) & (sp == n_slices - 1),
            nbytes=a["wtop_bytes"],
        )
        flag_after_stores(c, c["wflag"], task, tid == 0)


# ---------------------------------------------------------------- fold
@traced
def _store_row(c, row):
    """The block row's K and V -> its pool row (``out_loc``, int64 a row), as
    loaded: threads 0 .. 15 its K, 16 .. 31 its V, 16 bytes each."""
    a = c["args"]
    tid = c["tid"]
    if tid < 32:
        loc = _ld(a["out_loc"], row * 2)
        slot = fx.Int64(fx.min(fx.max(loc, fx.Int32(0)), a["slots"] - 1))
        isk = tid < 16
        at = fx.Int64((tid % 16) * 16)
        src = _i64(
            isk.select(
                a["k_new"] + fx.Int64(row) * fx.Int64(a["k_stride"]),
                a["v_new"] + fx.Int64(row) * fx.Int64(a["v_stride"]),
            )
        )
        dst = _i64(isk.select(a["k_cache"], a["v_cache"])) + slot * fx.Int64(KV_ROW)
        _gst4(dst + at, _gld4(src + at))


def _block_scores(c, r, row, head, g, n):
    """A lane's four scores of the block's keys 4 g .. + 4 against ``head`` of
    ``row`` (as the A operand the lane's row is the block's key ``n``): -inf past
    the block's QPR keys."""
    a = c["args"]
    key = fx.min(n, fx.Int32(QPR - 1))
    kok = n < QPR
    kbase = a["k_new"] + fx.Int64(r * QPR + key) * fx.Int64(a["k_stride"])
    qbase = a["q"] + fx.Int64(row) * fx.Int64(a["q_stride"]) + fx.Int64(head * KV_ROW)
    zero = fx.Int32(0)
    acc = _zeros4()
    for kc in range(4):
        kw = _gld4(kbase + fx.Int64((32 * kc + 8 * g) * 2))
        ka = fx.Vector.from_elements(
            [kok.select(kw[e], zero) for e in range(4)], fx.Int32
        )
        qv = _gld4(qbase + fx.Int64((32 * kc + 8 * g) * 2))
        acc = mfma_bf16(ka.bitcast(fx.BFloat16), qv.bitcast(fx.BFloat16), acc)
    return [
        ((4 * g + e) < QPR).select(fx.Float32(acc[e]) * _f(SCALE), _f(NEG_INF))
        for e in range(4)
    ]


def _block_v(c, r, dt, g, m):
    """The block's V as the A operand of dims 16 dt .. + 16: a lane (key group g,
    dim 16 dt + m) holds that dim of the block's keys 4 g .. + 4, zero past QPR."""
    a = c["args"]
    zero = fx.Int32(0)
    parts = []
    for e in range(4):
        key = 4 * g + e
        kn = fx.min(key, fx.Int32(QPR - 1))
        w = _ld(a["v_new"], ((r * QPR + kn) * a["v_stride"]) // 4 + 8 * dt + m // 2)
        parts.append((key < QPR).select((w >> ((m % 2) * 16)) & 0xFFFF, zero))
    return fx.Vector.from_elements(
        [parts[0] | (parts[1] << 16), parts[2] | (parts[3] << 16)], fx.Int32
    )


def _minus_zero():
    return fx.Int32(-(1 << 31)).bitcast(fx.Float32)


@traced
def _rl_to_lds(c, r, qrow, hh, x, n_slices):
    """Thread (head ``hh``, ``x`` < SLICES / 2): (rs, sum p) of its head's slices
    2 x and 2 x + 1 -> LDS. A slice the window does not have gets (1, -0): folded,
    it leaves deno and acc as they are."""
    a = c["args"]
    if x < SLICES // 2:
        rl = _ld(
            a["wrl"],
            ((r * QROWS + qrow) * SLICES + 2 * x) * 2,
            4,
            fx.Float32,
            cm=CM_DEV,
            nbytes=a["wrl_bytes"],
            mask=(2 * x) < n_slices,
        )
        one_a = (2 * x) < n_slices
        one_b = (2 * x + 1) < n_slices
        fx.ptr_store(
            fx.Vector.from_elements(
                [
                    one_a.select(fx.Float32(rl[0]), _f(1.0)),
                    one_a.select(fx.Float32(rl[1]), _minus_zero()),
                    one_b.select(fx.Float32(rl[2]), _f(1.0)),
                    one_b.select(fx.Float32(rl[3]), _minus_zero()),
                ],
                fx.Float32,
            ),
            c["tile"] + (FOLD_RL + (hh * (SLICES // 2) + x) * 4),
        )


def _fold_window(c, r, qrow, hh, d, n_slices):
    """(deno, acc of dim ``d``) of (row, head) ``qrow`` after the window's slices,
    folded in slice order. Every slice's P V of the dim is loaded at once (a
    register a slice); (rs, sum p) come from LDS (``_rl_to_lds``). The slice
    counts the loads and the fold compare with are opaque copies, so a compare's
    result is not kept from a load to its fold."""
    a = c["args"]
    _rl_to_lds(c, r, qrow, hh, d, n_slices)
    at_load = fresh(n_slices)
    pv = [
        _ld(
            a["wpv"],
            ((r * SLICES + t) * QROWS + qrow) * D + d,
            1,
            fx.Float32,
            cm=CM_DEV,
            nbytes=a["wpv_bytes"],
            mask=fx.Int32(t) < at_load,
        )
        for t in range(SLICES)
    ]
    gpu.barrier()
    at_fold = fresh(n_slices)
    v4 = fx.Vector.make_type(4, fx.Float32)
    deno = _f(0.0)
    acc = _f(0.0)
    for x in range(SLICES // 2):
        rl = fx.Vector(
            fx.ptr_load(
                c["tile"] + (FOLD_RL + (hh * (SLICES // 2) + x) * 4), result_type=v4
            )
        )
        for i in range(2):
            t = 2 * x + i
            rs = fx.Float32(rl[2 * i])
            deno = _fma(deno, rs, fx.Float32(rl[2 * i + 1]))
            acc = fx.Float32((fx.Int32(t) < at_fold).select(_fma(acc, rs, pv[t]), acc))
    return deno, acc


@traced
def stage_fold(c, task):
    """Fold task ``task`` = (request x QPR + row) x 4 + head group: the row's
    attention output of FOLD_HEADS heads -> ``out`` (bf16), then its flag.

    ``c["oquant"]`` (absent or None: nothing more): (OXQ, OXS, rows), scratch regions
    of the launch. The task also stores its heads of the row as the FP8 linear that
    reads the rows quantizes them from the stored bf16: a head is K block ``head`` of
    the row, FP8 -> OXQ and its scale -> OXS, laid out by K step (``fp8``), which the
    task says for the launch being traced (``fp8.rows_written``)."""
    a = c["args"]
    tid, lane, wave, tile = c["tid"], c["lane"], c["wave"], c["tile"]
    r = task // FOLD_TASKS
    j = (task // (HQ // FOLD_HEADS)) % QPR
    hq = task % (HQ // FOLD_HEADS)
    _, wl, _ = _request(c, r)
    n_slices = (wl + (SLICE - 1)) // SLICE
    row = r * QPR + j
    if const_expr(c["store_block"]):
        if hq == 0:
            _store_row(c, row)
    # the block's slice, as the MFMAs see the task: a wave a 16-dim tile, a lane
    # (key group g, column n), the column's head 4 hq + n % 4 (every head four
    # times); its scores need nothing of the window
    g = lane // 16
    n = lane % 16
    hn = n % FOLD_HEADS
    head = hq * FOLD_HEADS + hn
    qk = _block_scores(c, r, row, head, g, n)
    mx = _slice_max(qk)
    vb = _block_v(c, r, wave, g, n)
    # a flag a (slice, share) of the request
    shares = c["shares"]
    if tid < (n_slices * shares if shares > 1 else n_slices):
        c["mb"].poll([(c["wflag"], r * (SLICES * shares) + tid, 1)])
        c["mb"].acquire(Space.SCRATCH)
    cta_sync()

    has = n_slices > 0
    e0 = _ld(
        a["wtop"],
        r * QROWS + j * HQ + head,
        1,
        fx.Float32,
        cm=CM_DEV,
        nbytes=a["wtop_bytes"],
        mask=has,
    )
    e0 = fx.Float32(has.select(e0, _f(NEG_INF)))
    # the window's slices, a thread a (head, dim) of the task
    hh = tid // D
    d = tid % D
    deno, acc = _fold_window(c, r, j * HQ + hq * FOLD_HEADS + hh, hh, d, n_slices)
    fx.ptr_store(acc, tile + (FOLD_ACC + hh * FOLD_ACC_ROW + d))
    if d < 4:
        fx.ptr_store(deno, tile + (FOLD_ACC + hh * FOLD_ACC_ROW + D + d))
    gpu.barrier()

    v4 = fx.Vector.make_type(4, fx.Float32)
    mine = FOLD_ACC + hn * FOLD_ACC_ROW
    acc4 = fx.Vector(fx.ptr_load(tile + (mine + 16 * wave + 4 * g), result_type=v4))
    deno = fx.Float32(fx.Vector(fx.ptr_load(tile + (mine + D), result_type=v4))[0])
    e2 = _fmax(mx, e0)
    rs = _exp(e0 - e2, True)
    p = [_exp(qk[x] - e2, False) for x in range(4)]
    # the slice's other 60 keys are not the block's: their p is exp(-inf) = 0
    deno = _fma(deno, rs, _slice_sum(p + [_f(0.0)] * (SLICE // 4 - 4)))
    out = fx.Vector.from_elements(
        [fx.Float32(acc4[x]) * rs for x in range(4)], fx.Float32
    )
    out = _mfma16(vb, _p_words(p), out)
    none = fx.Vector.from_elements([fx.Int32(0)] * 2, fx.Int32)
    for t in range_constexpr(SLICE // 16 - 1):
        out = _mfma16(none, none, out)
    safe = (deno == _f(0.0)).select(_f(1.0), deno)
    words = fx.Vector.from_elements(
        [
            _bf16_word(fx.Float32(out[0]) / safe, fx.Float32(out[1]) / safe),
            _bf16_word(fx.Float32(out[2]) / safe, fx.Float32(out[3]) / safe),
        ],
        fx.Int32,
    )
    _st(
        a["out"],
        (row * HQ + head) * (D // 2) + 8 * wave + 2 * g,
        words,
        cm=c["out_cm"],
        mask=n < FOLD_HEADS,
        nbytes=a["out_bytes"],
    )
    if const_expr(c.get("oquant") is not None):
        oxq, oxs, nrows = c["oquant"]
        rows_written(c, oxq, True)
        # a lane holds 4 dims of its head (2 dwords), the wave's four key groups 16,
        # the head's eight waves the block: they hand each other their keys through
        # LDS (stored and loaded as Int32 words, whatever the launch's pool is)
        w2 = [fx.Int32(words[0]), fx.Int32(words[1])]
        key = block_key(w2, (16, 32))
        if (g == 0) & (n < FOLD_HEADS):
            fx.ptr_store(key, tile + (FOLD_KEYS + hn * 8 + wave))
        gpu.barrier()
        v4i = fx.Vector.make_type(4, fx.Int32)
        for i in range_constexpr(2):
            k4 = fx.Vector(
                fx.ptr_load(tile + (FOLD_KEYS + hn * 8 + 4 * i), result_type=v4i)
            )
            for e in range(4):
                key = fx.max(key, fx.Int32(k4[e]))
        q, scale = quant_words(w2, key)
        # by K step: a batch of 16 rows as [64-wide K step][row][64 bytes], its
        # scales as [K block][row]; the lane's dims are 16 wave + 4 g .. + 3
        batch, cnt, slot = row_place(row, nrows)
        dim = 16 * wave + 4 * g
        _st(
            oxq.value,
            batch * (4 * HQ * D)
            + ((head * 2 + dim // 64) * cnt + slot) * 16
            + (dim % 64) // 4,
            q[0],
            cm=CM_DEV,
            mask=n < FOLD_HEADS,
            nbytes=nrows * HQ * D,
        )
        _st(
            oxs.value,
            batch * (HQ * 16) + head * cnt + slot,
            scale.bitcast(fx.Int32),
            cm=CM_DEV,
            mask=(n < FOLD_HEADS) & (wave == 0) & (g == 0),
            nbytes=nrows * HQ * 4,
        )
    if const_expr(c["mflag"] is not None):
        flag_after_stores(c, c["mflag"], task, tid == 0)


# ---------------------------------------------------------------- the launch
def kernel_name(key: WindowBuild) -> str:
    return f"minimax_m31_gfx942_window_r{key.rows}"


def build_window(key: WindowBuild):
    """The window attention as a launch of its own: ``launch(q, k_new, v_new,
    k_stride, v_stride, out, k_cache, v_cache, slots, r2t, r2t_rows, r2t_cols,
    seq_lens, req_pool_indices, out_loc, scratch, epoch, ordinal, stream)``.

    q, out: bf16 [rows, HQ, D], contiguous. k_new, v_new: the block's bf16 K / V
    rows [rows, D], a row every ``k_stride`` / ``v_stride`` bytes (multiples of 4).
    k_cache, v_cache: the layer's pool, bf16 [slots, 1, D]. r2t: SGLang's int32
    req_to_token [r2t_rows, r2t_cols]; seq_lens, req_pool_indices: int64 a request
    (the committed prefix length, the table row). out_loc: int64 a row, the pool row
    its K / V are stored to. scratch: ``scratch_bytes(rows)`` bytes. epoch: the guard
    block (``common.guard``), word 0 the step; ``ordinal``: this launch among the
    step's ``key.launches``.
    """
    rows = key.rows
    n_seg, n_fold = segment_tasks(rows), fold_tasks(rows)
    # the fold tasks follow the segments' CTAs, from CTA 0 on once all are taken
    grid = min(n_seg + n_fold, BLOCKS)
    layout = scratch_layout(rows)
    keyed = key_tuple(key, SOURCES)

    @fx.struct
    class Lds:
        tile: fx.Array[fx.Int32, TILE_WORDS, 16]

    @flyc.kernel(name=kernel_name(key), known_block_size=[THREADS, 1, 1])
    def kwindow(
        q: Int64,
        k_new: Int64,
        v_new: Int64,
        k_stride: Int32,
        v_stride: Int32,
        out: Int64,
        k_cache: Int64,
        v_cache: Int64,
        slots: Int32,
        r2t: Int64,
        r2t_rows: Int32,
        r2t_cols: Int32,
        seq_lens: Int64,
        req_pool_indices: Int64,
        out_loc: Int64,
        scratch: Int64,
        epoch: Int64,
        ordinal: Int32,
    ):
        _ = keyed
        with guard.scope(guard.Guard(epoch)):
            bid = fx.block_idx.x
            tid = fx.thread_idx.x
            lds = fx.SharedAllocator().allocate(Lds).peek()
            step = uniform(_ld(epoch, 0, cm=CM_DEV))
            tag = step * key.launches + ordinal + 1
            c = {
                "tid": tid,
                "lane": tid % 64,
                "wave": tid // 64,
                "tile": lds.tile.ptr,
                "mb": Mailbox(tag),
                "xflag": sreg(scratch, layout["xflag"][0], "xflag"),
                "wflag": sreg(scratch, layout["wflag"][0], "wflag"),
                "mflag": None,
                "shares": segment_shares(rows),
                "out_cm": 0,
                "store_block": True,
                "args": {
                    "q": q,
                    "q_stride": HQ * KV_ROW,
                    "k_new": k_new,
                    "v_new": v_new,
                    "k_stride": k_stride,
                    "v_stride": v_stride,
                    "out": out,
                    "out_bytes": rows * HQ * D * 2,
                    "k_cache": k_cache,
                    "v_cache": v_cache,
                    "slots": slots,
                    "r2t": r2t,
                    "r2t_rows": r2t_rows,
                    "r2t_cols": r2t_cols,
                    "seq_lens": seq_lens,
                    "req_pool_indices": req_pool_indices,
                    "out_loc": out_loc,
                    **data_args(layout, scratch),
                },
            }
            if bid < n_seg:
                stage_segment(c, bid)
            fold = first_task(bid, n_seg)
            if fold < n_fold:
                stage_fold(c, fold)

    @flyc.jit
    def launch(
        q: Int64,
        k_new: Int64,
        v_new: Int64,
        k_stride: Int32,
        v_stride: Int32,
        out: Int64,
        k_cache: Int64,
        v_cache: Int64,
        slots: Int32,
        r2t: Int64,
        r2t_rows: Int32,
        r2t_cols: Int32,
        seq_lens: Int64,
        req_pool_indices: Int64,
        out_loc: Int64,
        scratch: Int64,
        epoch: Int64,
        ordinal: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kwindow(
            q,
            k_new,
            v_new,
            k_stride,
            v_stride,
            out,
            k_cache,
            v_cache,
            slots,
            r2t,
            r2t_rows,
            r2t_cols,
            seq_lens,
            req_pool_indices,
            out_loc,
            scratch,
            epoch,
            ordinal,
        ).launch(grid=(grid,), block=(THREADS,), stream=stream)

    return launch
