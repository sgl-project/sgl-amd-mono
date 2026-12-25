# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 68506823, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/index_score_fp4.py, by way of
# sgl-project/sglang#43984 at 134919476c (``_keys`` reads SGLang's page-64 FP4 index
# plane through virtual 8-row pages)
"""K2a's indexer logits on SGLang's FP4 index plane, bit for bit with aiter's row-group kernel.

    kv  SGLang's [pages64, 4 (K chunk), 64 (key), 16 B] E2M1, read as virtual 8-row pages
    ks  SGLang's [pages64, 4 (K chunk), 64 (key % 16 * 4 + key // 16)] E8M0, one per 32 dims
    iq  [S, HEADS, DIM / 2] E2M1, iqs [S, 4 (K chunk), 16 (head % 16), 4 (head // 16, padded)]
        E8M0, iw [S, HEADS] bf16 (widening to f32 is exact)

Lane (g, l) of tile nt holds key 4 l + nt, so a step's page is one lookup and its four tiles'
scales one dword. The logits match aiter ``pa_mqa_logits_fp4_rowgroup`` only in its arithmetic
order: relu as x + |x| against half the weight, the lane's heads in one fma chain, then the
permlane swaps that leave lane (g, l) key 4 l + g's logit.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int32, T, as_ir_value

from sgl_amd_mono.common.mx import FP4, mfma_scaled
from sgl_amd_mono.common.ops import (
    CM_DEV,
    global_load,
    ld_i32,
    permlane_swap,
    rsrc,
    uniform,
    uniform64,
)
from sgl_amd_mono.common.plan import BLOCKS, WAVES

from . import index_plan as ip

PAGE = ip.BLOCK_ROWS
PAGE_BYTES = PAGE * ip.DIM // 2
PAGE_SCALES = PAGE * ip.DIM // 32
# SGLang's FP4 index plane (``deepseek_v4_memory_pool``): 64-row pages, payload and scales apart
PLANE_ROWS = 64
PLANE_CHUNK_BYTES = PLANE_ROWS * 16
PLANE_PAGE_BYTES = PLANE_ROWS * ip.DIM // 2
PLANE_PAGE_SCALES = PLANE_ROWS * ip.DIM // 32
M_TILES = ip.HEADS // 16
#: Weight convention of the `rows` tuple that `_rows` returns and `_step` consumes: 1.0 means
#: bf16 weights widened to f32 as-is (`_step` applies one ReLU, not base's 2*ReLU that a 0.5
#: weight scale cancelled).  Direct row builders (ratio2.py) read this to match.
W_SCALE = 1.0
# LDS (words): each row's E2M1 query and E8M0 scales, then the paired weights, then the
# rows' bounds
Q_WORDS, QS_WORDS = ip.HEADS * ip.DIM // 8, ip.HEADS * 2
ROW_WORDS = Q_WORDS + QS_WORDS
#: the weights' LDS word: [row pair p][head h][row parity], so the two rows the epilogue
#: packs into one f32x2 are one 64-bit VGPR pair (3 pairs x 32 heads x 2 rows = 192)
W_AT = ip.WALK_ROWS * ROW_WORDS
BOUNDS_AT = W_AT + (ip.WALK_ROWS // 2) * 64
ROWS_LDS_WORDS = BOUNDS_AT + ip.WALK_ROWS
# a row's staged 4-word units: its query, its scales, and its weights
STAGE_UNITS = ROW_WORDS // 4 + ip.HEADS // 4
# waves whose threads hold the rows' words
ROW_WAVES = -(-STAGE_UNITS // 64)
DEPTH = 2  # steps of keys a wave has in flight
OLDER_SHARE = 55  # percent of a SIMD pair's steps the older wave walks
N_KV = 5  # a step's key buffer: four tiles and their scales
# a REINDEX task's fewest chunks: a step a wave
REINDEX_TASK_CHUNKS = WAVES * ip.STEP // ip.CHUNK


def _vop(asm, *args):
    """One unpacked f32 op in asm: the SLP vectorizer would pair it into a
    packed op, which does not co-issue in an MFMA's shadow."""
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [fx.Float32(x).ir_value() for x in args],
            asm,
            "=v" + ",v" * len(args),
            has_side_effects=False,
        )
    )


def _vadd_i32(x, imm):
    """One integer VALU add by an inline immediate (keeps the result opaque to folding)."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [fx.Int32(x).ir_value()],
            f"v_add_u32 $0, $1, {imm}",
            "=v,v",
            has_side_effects=False,
        )
    )


def _relu(x):
    """ReLU as one 4-byte VOP2 ``v_max_f32`` (nnan: the FP4 score inputs are finite)."""
    return fx.maximumf(x, fx.Float32(0.0), fastmath="nnan")


def _q_unit(u):
    """LDS 16 B unit of query chunk ``u`` after the gfx950 64-bank swizzle.

    Query units are 128 consecutive 16 B chunks (32 heads x 4 K chunks).  A lane
    (g, l) reads unit ``(mi * 16 + l) * 4 + g``: without the swizzle the 16 lanes
    of a phase differ only in ``l``, and ``4 l + g`` takes 4 values modulo 16, so
    every query read is 4-way conflicted on gfx950's 64 banks.  XOR-ing bits 2..5
    into the bank-group bits makes (fixed g, l = 0..15) take all 16 groups once;
    it is a bijection within [0, 128) and leaves the QS/weight sectors alone."""
    return u ^ ((u >> 2) & 15)


def _sload4(addr):
    """Four words at a wave-uniform address as a scalar load (the constant address space).

    The scalar cache's round trip is shorter than the vector memory's."""
    ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<4>"), as_ir_value(addr)).result
    v = fx.Vector(llvm.LoadOp(T.vec(4, T.i32), ptr, alignment=16).result)
    return [v[k] for k in range(4)]


def _sload_i32(addr):
    """One wave-uniform i32 at device byte address ``addr`` (scalar cache load).

    The address goes through readfirstlane: a scalar load inside a wave-uniform branch
    otherwise lowers as divergent. Its wait is a scalar (lgcmcnt) one, so it never drains
    the vector key loads in flight."""
    ptr = llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<4>"), as_ir_value(uniform64(fx.Int64(addr)))
    ).result
    return fx.Int32(llvm.LoadOp(T.i32, ptr, alignment=4).result)


def _read_all(args):
    """Read every kernel argument up front.

    LLVM loads one where it is first used, so the walk's first reads would wait on a scalar load."""
    vals = [as_ir_value(v) for v in args if not isinstance(v, int)]
    llvm.inline_asm(
        T.i32, vals, "s_mov_b32 $0, 0", "=s" + ",s" * len(vals),
        has_side_effects=True,
    )  # fmt: skip


def _swap_add(off, x, y):
    a, b = permlane_swap(off, x.bitcast(Int32), y.bitcast(Int32))
    return _vop("v_add_f32 $0, $1, $2", a.bitcast(fx.Float32), b.bitcast(fx.Float32))


def _swap_add2(off, x, y):
    """``_swap_add`` on two rows at once: two permlanes and one packed add."""
    a0, b0 = permlane_swap(off, x[0].bitcast(Int32), y[0].bitcast(Int32))
    a1, b1 = permlane_swap(off, x[1].bitcast(Int32), y[1].bitcast(Int32))
    return fx.Vector.from_elements(
        [a0.bitcast(fx.Float32), a1.bitcast(fx.Float32)], fx.Float32
    ) + fx.Vector.from_elements(
        [b0.bitcast(fx.Float32), b1.bitcast(fx.Float32)], fx.Float32
    )


def _lds_barrier():
    """A barrier for an LDS hand-off only: ``gpu.barrier`` would also wait on
    the walk's first reads, issued ahead of it to overlap it."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="workgroup")
    rocdl.s_barrier()
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="workgroup")


@flyc.jit
def _stage_rows(c, lead, span, first_keys=None, bounds=None):
    """Stage the piece's rows and bounds (0 past the span) into LDS, once a CTA, from ROW_WAVES.

    Per-wave copies put the CTA's waves on the same lines at once and queue ahead of their key
    reads.  ``bounds``: the piece's row bounds already loaded by the caller (the one-request
    FULL path), which skips the global bound load.  ``first_keys``: the walk's first DEPTH key
    buffers, issued in common code after the row loads and before their LDS stores, so the key
    loads' latency overlaps the stores and the barrier: a store waits only on its own (older)
    read, not on the newer key loads."""
    a, tid = c["args"], c["tid"]
    lds = c["rows_lds"]
    q_units, qs_units = ip.HEADS * ip.DIM // 32, ip.HEADS * 2 // 4
    w_units = q_units + qs_units  # from here, a unit holds 4 heads' f32 weights
    # the branch's result needs a value of its type before it (only when no hook supplies it:
    # building it unconditionally emitted its zero-v_movs even when first_keys overwrites it)
    if const_expr(first_keys is None):
        zero4 = fx.Vector.filled(4, 0, fx.Int32)
        init = ([zero4] * 4 + [fx.Int32(0)]) * DEPTH + [fx.Int32(0)] * DEPTH
    # issue the bound word's load with the rows' loads and store it after them: a store (or
    # the select feeding it) waits on its read, so consuming it first stalls wave 0's six
    # row loads behind the bound's line.  ``bounds`` (already in SGPRs) needs no load: its
    # select chain is deferred to the store below so it never waits ahead of the row loads.
    bound = fx.Int32(0)
    if tid < ip.WALK_ROWS:
        if const_expr(bounds is None):
            bound = ld_i32(a["ibound"], lead + fx.min(tid, span - 1))
    # read only under the same tid guard as the loads below: an undef edge (no zero v_movs)
    undef4 = fx.Vector(llvm.mlir_undef(fx.Vector.make_type(4, fx.Int32)))
    got = (undef4,) * ip.WALK_ROWS
    # the one-request single build stages with exactly STAGE_UNITS threads (tid = unit):
    # the 40 extra threads of wave 2 otherwise duplicate unit 151's six loads and stores
    single_stage = const_expr(isinstance(c["args"]["iplan"], int))
    stage_n = STAGE_UNITS if single_stage else ROW_WAVES * 64
    if tid < stage_n:
        u = tid if single_stage else fx.min(tid, STAGE_UNITS - 1)
        # bf16 weights: two units read one 16 B line of 8 heads, each widening its half (exact)
        wu = fx.max(u - w_units, 0)
        is_w = u >= w_units
        # the unit's base and row stride once per thread; each row only adds tok * stride
        is_q = u < q_units
        base = is_q.select(
            a["iq"] + fx.Int64(u * 16),
            is_w.select(
                a["iw"] + fx.Int64((wu // 2) * 16),
                a["iqs"] + fx.Int64((u - q_units) * 16),
            ),
        )
        stride = is_q.select(
            fx.Int64(q_units * 16),
            is_w.select(fx.Int64(ip.HEADS * 2), fx.Int64(qs_units * 16)),
        )
        loads = []
        for r in range_constexpr(ip.WALK_ROWS):
            tok = lead + fx.min(fx.Int32(r), span - 1)
            byte = base + fx.Int64(tok) * stride
            loads.append(
                fx.ptr_load(
                    fx.inttoptr(
                        fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16), byte
                    ),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
        got = tuple(loads)
    if const_expr(first_keys is not None):
        init = first_keys()
    if tid < stage_n:
        u = tid if single_stage else fx.min(tid, STAGE_UNITS - 1)
        wu = fx.max(u - w_units, 0)
        is_w, low_half = u >= w_units, (wu % 2) == 0
        is_q = u < q_units
        u_dst = is_q.select(_q_unit(u), u)
        # only the 8 weight units (of 152) widen bf16 -> f32; the rest store as loaded.
        # Weights land paired across rows 2 p / 2 p + 1 ([pair p][head h][row parity])
        # so the epilogue's f32x2 halves read straight out of one 16 B LDS load.
        if is_w:
            for r in range_constexpr(ip.WALK_ROWS):
                v = got[r]
                wa = low_half.select(v[0], v[2])
                wb = low_half.select(v[1], v[3])
                wide = (wa << 16, wa & -65536, wb << 16, wb & -65536)
                wbase = W_AT + (r // 2) * 64 + wu * 8 + (r % 2)
                for e in range_constexpr(4):
                    fx.ptr_store(wide[e], lds + (wbase + e * 2))
        else:
            for r in range_constexpr(ip.WALK_ROWS):
                fx.ptr_store(got[r], lds + (r * ROW_WORDS + u_dst * 4))
    if tid < ip.WALK_ROWS:
        if const_expr(bounds is not None):
            # lane r < span takes the caller's bound r, 0 past the span
            b = fx.Int32(0)
            for bi in range_constexpr(len(bounds)):
                b = (tid == bi).select(bounds[bi], b)
            fx.ptr_store(b, lds + (BOUNDS_AT + tid))
        else:
            fx.ptr_store(
                (tid < span).select(bound, fx.Int32(0)), lds + (BOUNDS_AT + tid)
            )
    return init


def _rows(c, rows):
    """The piece's first ``rows`` rows from LDS: (bound, query [mi], scale dword, weights).

    Rows past the span repeat its last with bound 0, so they write nothing.  The weights
    are laid out paired across rows 2 p and 2 p + 1 ([pair p][head h][row parity]), so
    each 16 B LDS load is two ready-made VGPR pairs for the epilogue's f32x2 halves."""
    lane, lds = c["lane"], c["rows_lds"]
    l, g = lane % 16, lane // 16
    v4 = fx.Vector.make_type(4, fx.Int32)
    # hoist the swizzled query unit offsets out of the row loop.  For FULL rows the
    # swizzle satisfies (u>>2)&15 == l, so with u0 = 4 l + g: q0 = (u0 ^ l) units and
    # the mi=1 swizzle is q0 + 64 units; keep the second base opaque so LLVM schedules
    # the two q-load streams separately.  REINDEX (rows==1) keeps the direct form.
    if const_expr(rows == 1):
        q_off = [_q_unit((mi * 16 + l) * 4 + g) * 4 for mi in range(M_TILES)]
    else:
        q0u = ((l << 2) | g) ^ l
        q_off = [q0u * 4, _vadd_i32(q0u, 64) * 4]
    # the one-request single build folds the bound into a per-lane store mask (not a scalar
    # rsrc), so its LDS broadcast bound can stay in a VGPR instead of moving to an SGPR
    single = isinstance(c["args"]["iplan"], int)
    out = [
        [None, None, None, [[None] * 4 for _ in range(M_TILES)]] for _ in range(rows)
    ]
    if const_expr(single):
        # weights first: they are consumed throughout the epilogue, so making them the
        # oldest LDS loads lets the later q/qs loads carry the MFMA's waitcnt (fewer drains)
        for p in range_constexpr((rows + 1) // 2):
            r0, r1 = 2 * p, 2 * p + 1
            for mi in range_constexpr(M_TILES):
                base = W_AT + p * 64 + mi * 32 + g * 8
                for half in range_constexpr(2):
                    v = fx.ptr_load(lds + (base + 4 * half), result_type=v4).bitcast(
                        fx.Float32
                    )
                    for e in range_constexpr(2):
                        out[r0][3][mi][2 * half + e] = v[2 * e]
                        if r1 < rows:
                            out[r1][3][mi][2 * half + e] = v[2 * e + 1]
    for r in range_constexpr(rows):
        row = lds + r * ROW_WORDS
        bound = fx.ptr_load(lds + (BOUNDS_AT + r))
        if not single:
            bound = uniform(bound)
        q = [fx.ptr_load(row + q_off[mi], result_type=v4) for mi in range(M_TILES)]
        qs = fx.ptr_load(row + (Q_WORDS + g * 16 + l))
        out[r][0], out[r][1], out[r][2] = bound, q, qs
    if const_expr(not single):
        for p in range_constexpr((rows + 1) // 2):
            r0, r1 = 2 * p, 2 * p + 1
            for mi in range_constexpr(M_TILES):
                base = W_AT + p * 64 + mi * 32 + g * 8
                for half in range_constexpr(2):
                    v = fx.ptr_load(lds + (base + 4 * half), result_type=v4).bitcast(
                        fx.Float32
                    )
                    for e in range_constexpr(2):
                        out[r0][3][mi][2 * half + e] = v[2 * e]
                        if r1 < rows:
                            out[r1][3][mi][2 * half + e] = v[2 * e + 1]
    return [tuple(r) for r in out]


def _page_entry(c, trow, st, full):
    """The page table's word of step ``st`` (64 keys), kept raw until the step that expands it.

    A FULL step is one 64-row plane page, so every lane reads the same word, clamped to the
    table's length; a REINDEX token's word is its virtual 8-row page (``ishift`` 0), composed
    here."""
    a, l = c["args"], c["lane"] % 16
    if const_expr(full):
        # FULL: every caller passes a non-negative step index (a clamped table word is
        # always inside the row); hoist the row base so the 4 prologue entries in
        # stage_full4 / the 2 in stage_single4 share it and zero-extend the index byte
        # offset (an i32 needs no sign fill).
        row = a["itab"] + fx.Int64(trow * a["itab_stride"]) * 4
        return _page_entry_row(c, row, st)
    shift = a["ishift"]
    blk = fx.max(
        fx.min(st * (ip.STEP // PAGE) + l // 2, (a["itab_len"] << shift) - 1), 0
    )
    entry = ld_i32(a["itab"], trow * a["itab_stride"] + (blk >> shift))
    return (entry << shift) | (blk & ((fx.Int32(1) << shift) - 1))


def _sload_i32_off(base, off):
    """One wave-uniform i32 at ``base + off`` bytes, the offset kept as a 32-bit addend
    so the backend folds it into the scalar load's SGPR offset operand
    (``s_load_dword s, s[base:base+1], s_off``) instead of a 64-bit add with carry."""
    addr = fx.Int64(base) + fx.Int64(fx.Uint32(off))
    ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<4>"), as_ir_value(addr)).result
    return fx.Int32(llvm.LoadOp(T.i32, ptr, alignment=4).result)


def _page_entry_row(c, row_addr, st):
    """The page-table word of step ``st`` from a wave's precomputed table-row address.

    ``st`` is a non-negative step index, so only the upper clamp to the table's length is
    needed; the row base is hoisted out of the walk loop.  The byte offset is kept as a
    32-bit addend so the backend folds it into the scalar load's SGPR offset operand."""
    a = c["args"]
    idx = fx.min(st, fx.max(a["itab_len"] - 1, 0))
    return _sload_i32_off(row_addr, fx.Uint32(idx) << 2)


def _page_entry_trow(c, trow, st):
    """The page-table word of step ``st`` for table row ``trow`` (the walk build).

    The whole index ``trow * itab_stride + min(st, itab_len - 1)`` is a 32-bit word
    offset from the raw ``itab`` base, so the backend folds it into the scalar load's
    offset operand instead of adding it to a 64-bit precomputed row base with carry."""
    a = c["args"]
    row = trow * a["itab_stride"]
    idx = fx.min(row + st, row + fx.max(a["itab_len"] - 1, 0))
    return _sload_i32_off(a["itab"], fx.Uint32(idx) << 2)


def _u64(v):
    """Zero-extend a non-negative page or step index to 64 bits (an i32 needs no sign fill)."""
    return fx.Int64(fx.Uint32(v)) if isinstance(v, fx.Int32) else fx.Int64(v)


#: FULL page / chunk / scale sizes in 32-bit words (the plane and scale pools are well
#: under the 4 GiB 32-bit buffer offset: max 8 requests x 2050 pages = 67 MB)
PLANE_PAGE_WORDS = PLANE_PAGE_BYTES // 4
PLANE_CHUNK_WORDS = PLANE_CHUNK_BYTES // 4
PLANE_SCALE_WORDS = PLANE_PAGE_SCALES // 4


def _full_scale(c, entry):
    """The E8M0 scale dword of a FULL 64-row page (lane (g, l)'s four tile bytes):
    a 32-bit word offset into one buffer descriptor for the scale pool."""
    a, lane = c["args"], c["lane"]
    return fx.Int32(
        bo.buffer_load(
            rsrc(a["pscale"]),
            fx.Int32(entry) * PLANE_SCALE_WORDS + lane,
            vec_width=1,
            dtype=T.i32,
        )
    )


def _full_tile(c, entry, t):
    """Tile ``t`` (16 contiguous keys) of a FULL 64-row page as 16 B a lane: a 32-bit
    word offset into one buffer descriptor for the plane (no 64-bit address adds)."""
    a, lane = c["args"], c["lane"]
    l, g = lane & 15, lane >> 4
    off = fx.Int32(entry) * PLANE_PAGE_WORDS + g * PLANE_CHUNK_WORDS + l * 4 + t * 64
    return fx.Vector(bo.buffer_load(rsrc(a["plane"]), off, vec_width=4, dtype=T.i32))


def _per_tile_cb(fn):
    """True for a FULL-walk refill callback that wants every tile, not just tile 0."""
    return bool(getattr(fn, "per_tile", False))


def _keys(c, entry, full):
    """A step's four key tiles (16 B a lane each) and their E8M0 scales (a dword).

    A FULL step is one 64-row plane page, tiled into four contiguous 16-key runs: tile t is
    keys 16 t + l, so a payload load t covers 4 chunks x 256 B (16 whole 64 B lines, no line
    overfetch) and the four scale bytes of lane (g, l) are one dword at chunk g, offset 4 l --
    the whole 64-byte scale block in one coalesced 4 B load, no bit extraction. A REINDEX
    token's eight 8-row candidate pages are gathered straight into the strided fragment order
    (keys 4 l + t) its own page table names."""
    a, lane = c["args"], c["lane"]
    l, g = lane & 15, lane >> 4
    if const_expr(full):
        # Issue the scale dword and tile 0 first: the first MFMA tile consumes only those
        # two loads, so tiles 1..3 can land under its MFMAs.
        kvs = _full_scale(c, entry)
        kv = [_full_tile(c, entry, t) for t in range(4)]
        return kv, kvs
    # ``entry`` is virtual: 8 x SGLang's 64-row page + the 8-row sub page
    sub = entry & 7
    phys = fx.Int64(entry >> 3)
    # payload [chunk][slot][16 B]: the lane's keys (slots 8 sub + 4 (l % 2) + t) are 64 B
    base = (
        a["plane"]
        + phys * PLANE_PAGE_BYTES
        + fx.Int64(g * PLANE_CHUNK_BYTES + (sub * 8 + (l % 2) * 4) * 16)
    )
    kv = [global_load(base + t * 16, 4) for t in range(4)]
    # scales [chunk][(slot % 16) * 4 + slot // 16]: key t's byte is 4 t + sub // 2 of one line
    line = global_load(
        a["pscale"]
        + phys * PLANE_PAGE_SCALES
        + fx.Int64(g * 64 + (sub % 2) * 32 + (l % 2) * 16),
        4,
    )
    shift = (sub >> 1) * 8
    kvs = fx.Int32(0)
    for t in range_constexpr(4):
        kvs = kvs | (((line[t] >> shift) & 0xFF) << (8 * t))
    return kv, kvs


def _first_keys(c, entries, full):
    """The first DEPTH steps' keys, then the next DEPTH's page entries: a walk's ``init``."""
    init = []
    for first in range_constexpr(DEPTH):
        first_kv, first_kvs = _keys(c, entries[first], full)
        init += first_kv + [first_kvs]
    return init + entries[DEPTH:]


@flyc.jit
def _step(c, rows, ilog, row_off, kv, kvs, st, after_mfmas):
    """Step st's logits of every row; ``after_mfmas()`` after each tile's MFMAs for a
    per-tile FULL refill, else once after tile 0's MFMAs (main's short-path contract).

    Two rows share each f32x2 accumulator, with the weights paired across the rows, so the
    weighted head sum has no intra-pair fold: the combine's three adds are one packed add
    per row pair (33 fewer VALU instructions a step than folding each row's pair)."""
    lane = c["lane"]
    l, g = lane & 15, lane >> 4
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    n_pairs = len(rows) // 2
    odd = len(rows) % 2 == 1
    # The one-request single build (k2i sets iplan=0 at trace time) is latency-bound
    # (1-2 steps a wave): leaving its MFMA bursts to LLVM lets tile nt+1's MFMAs overlap
    # tile nt's epilogue (18-w3: +0.5..1% h5/h6 over the sched_barrier form).  The h7
    # walk loop needs s_setprio (25.5 vs 25.9 us) and plan-tail/REINDEX keep their
    # barriers (identical SASS to main).
    single = isinstance(c["args"]["iplan"], int)
    # only the per-tile walk loop needs the burst priority boost (w3: h7 25.5 vs 25.9 us
    # with sched_barrier)
    use_prio = _per_tile_cb(after_mfmas)
    per_tile = []
    for nt in range_constexpr(4):
        # raised while a tile's MFMAs issue, so the SIMD's other wave does not interleave
        if const_expr(use_prio):
            rocdl.s_setprio(1)
        elif const_expr(not single):
            rocdl.sched_barrier(0)
        accs = [
            [
                mfma_scaled(q[mi], kv[nt], zero, qs, kvs, FP4, FP4, mi, nt)
                for _, q, qs, _ in rows
            ]
            for mi in range_constexpr(M_TILES)
        ]
        if const_expr(use_prio):
            if const_expr(_per_tile_cb(after_mfmas)):
                # keep the burst priority through the refill loads so they issue ahead of
                # the other wave's work instead of behind a prior release
                after_mfmas()
            rocdl.s_setprio(0)
        elif const_expr(not single):
            rocdl.sched_barrier(0)
        if const_expr(_per_tile_cb(after_mfmas)):
            if const_expr(not use_prio):
                after_mfmas()
        elif const_expr(nt == 0):
            if const_expr(not single):
                rocdl.sched_barrier(0)
            after_mfmas()
            if const_expr(not single):
                rocdl.sched_barrier(0)
        # row pair rp's accumulator holds row 2 rp in its low half and row 2 rp + 1 in its
        # high half; the 8 (head, element) terms interleave across the pairs so the fma
        # chains have independent work between them
        totals = [None] * n_pairs
        if const_expr(n_pairs > 0):
            for j in range_constexpr(M_TILES * 4):
                mi, e = j // 4, j % 4
                for rp in range_constexpr(n_pairs):
                    r0, r1 = 2 * rp, 2 * rp + 1
                    t2 = fx.Vector.from_elements(
                        [_relu(accs[mi][r0][e]), _relu(accs[mi][r1][e])],
                        fx.Float32,
                    )
                    w2 = fx.Vector.from_elements(
                        [rows[r0][3][mi][e], rows[r1][3][mi][e]], fx.Float32
                    )
                    totals[rp] = t2 * w2 if j == 0 else fx.fma(t2, w2, totals[rp])
        odd_total = None
        if const_expr(odd):
            r = 2 * n_pairs
            t_odd = None
            for p in range_constexpr(2):
                for mi in range_constexpr(M_TILES):
                    t2 = fx.Vector.from_elements(
                        [
                            _relu(accs[mi][r][2 * p]),
                            _relu(accs[mi][r][2 * p + 1]),
                        ],
                        fx.Float32,
                    )
                    w2 = fx.Vector.from_elements(
                        [rows[r][3][mi][2 * p], rows[r][3][mi][2 * p + 1]],
                        fx.Float32,
                    )
                    t_odd = t2 * w2 if (p == 0 and mi == 0) else fx.fma(t2, w2, t_odd)
            odd_total = _vop("v_add_f32 $0, $1, $2", t_odd[0], t_odd[1])
        per_tile.append((totals, odd_total))
    # a FULL piece's tile g is keys 16 g + l (contiguous runs); a REINDEX token's 4 l + g
    key = st * ip.STEP + (lane if const_expr(len(rows) > 1) else l * 4 + g)
    # The one-request single build (k2i sets iplan=0 at trace time) runs a step per wave:
    # its caller's 1 GiB descriptor + store mask is fewer instructions (s6 1469 vs 1483,
    # SGPR 40 vs 45) than six per-row descriptors.  The walk/REINDEX builds keep per-row
    # descriptors, whose hardware bound removes the 18 masked-store VALU instructions from
    # the h7 loop (863 -> 823 instr/2 steps).
    if const_expr(single):
        # the row base is the store's scalar soffset (bytes), so the per-lane offset is
        # just key*4 and the per-row v_add_lshl_u32 disappears (one 1 GiB descriptor).
        # The invalid offset is 0x40800000 (the inline float 4.0f): 1 GiB + 8 MiB, i.e.
        # past the 1 GiB bound even after the <= 5 MiB row soffset, and it avoids the
        # v_bfrev materialization bo.buffer_store's 0x7FFFFFFF mask would emit.
        key4 = key * 4
        invalid = fx.Int32(0x40800000)
        # compute every row pair's two permlane32 reductions before any permlane16:
        # independent lo/hi chains hide the permlane32 result latency (4 fewer s_nop)
        # the offsets are independent of the combine: compute them first to fill the
        # permlane/combine latency and leave no s_nop inside the step
        offs = [
            fx.Boolean(key < rows[r][0]).select(key4, invalid)
            for r in range_constexpr(len(rows))
        ]
        outs = [None] * len(rows)
        los = [None] * n_pairs
        his = [None] * n_pairs
        for rp in range_constexpr(n_pairs):
            p = [per_tile[nt][0][rp] for nt in range(4)]
            los[rp] = _swap_add2(32, p[0], p[2])
            his[rp] = _swap_add2(32, p[1], p[3])
        for rp in range_constexpr(n_pairs):
            res = _swap_add2(16, los[rp], his[rp])
            for j in range_constexpr(2):
                outs[2 * rp + j] = res[j]
        if const_expr(odd):
            r = 2 * n_pairs
            p = [per_tile[nt][1] for nt in range(4)]
            lo = _swap_add(32, p[0], p[2])
            hi = _swap_add(32, p[1], p[3])
            outs[r] = _swap_add(16, lo, hi)
        for r in range_constexpr(len(rows)):
            bo.buffer_store(
                outs[r],
                ilog,
                offs[r],
                soffset_bytes=fx.Int32(row_off[r] * 4),
                cache_modifier=CM_DEV,
                offset_is_bytes=True,
            )
    else:
        # one uniform descriptor per row: its bound is the row's valid byte span, so the
        # hardware drops a store past the bound without a compare/select per store
        base = c["args"]["ilog"]
        descs = [
            rsrc(base + row_off[r] * 4, rows[r][0] * 4)
            for r in range_constexpr(len(rows))
        ]
        # every row pair's two permlane32 reductions before any permlane16 (as in the
        # single build): independent lo/hi chains hide the permlane32 latency
        outs = [None] * len(rows)
        los = [None] * n_pairs
        his = [None] * n_pairs
        for rp in range_constexpr(n_pairs):
            p = [per_tile[nt][0][rp] for nt in range(4)]
            los[rp] = _swap_add2(32, p[0], p[2])
            his[rp] = _swap_add2(32, p[1], p[3])
        for rp in range_constexpr(n_pairs):
            res = _swap_add2(16, los[rp], his[rp])
            for j in range_constexpr(2):
                outs[2 * rp + j] = res[j]
        if const_expr(odd):
            r = 2 * n_pairs
            p = [per_tile[nt][1] for nt in range(4)]
            lo = _swap_add(32, p[0], p[2])
            hi = _swap_add(32, p[1], p[3])
            outs[r] = _swap_add(16, lo, hi)
        for r in range_constexpr(len(rows)):
            bo.buffer_store(outs[r], descs[r], key, cache_modifier=CM_DEV)


@flyc.jit
def _walk(c, lead, trow, count, step_of, init, rows_n):
    """This wave's ``count`` steps ``step_of(k)`` of the piece's first ``rows_n`` rows.

    DEPTH key buffers start from ``init``; each refills with the keys DEPTH steps on right after
    its step's MFMAs, and page-table words are read a trip further ahead (kept raw in the state
    until the step that issues its keys, so the refill never waits on them)."""
    a = c["args"]
    full = rows_n > 1
    rows = _rows(c, rows_n)
    # Drain the rows' LDS hand-off once here: LLVM cannot prove the reads are
    # loop-invariant, so without this it re-emits their s_waitcnt lgkmcnt in the
    # 2-step loop (splitting the first 12-MFMA burst) on every trip.
    if const_expr(full):
        rocdl.s_waitcnt(lgkmcnt=0)
    # one uniform descriptor for the logits buffer: its 1 GiB bound drops the masked
    # 0x7FFFFFFF offset while every valid row offset is under 100 MB (48 rows x 524288)
    ilog = rsrc(a["ilog"], 1 << 30)
    row_off = [fx.Int64(lead + r) * fx.Int64(a["lstride"]) for r in range(rows_n)]
    # names bound out here must not be rebound in the loop, or the rewriter carries them as state
    trips = count // DEPTH
    for j, state in range(0, fx.Int64(trips), 1, init=init):
        k0 = fx.Int32(j) * DEPTH
        entries = [state[DEPTH * N_KV + i] for i in range(DEPTH)]
        bufs = []
        for i in range_constexpr(DEPTH):
            k = k0 + i
            page = (k + DEPTH < count).select(entries[i], fx.Int32(0))

            if const_expr(full):
                # Per-tile refill: each tile's load reuses the registers of the tile just
                # consumed, so the next step's keys need no copies and tile 0's MFMA waits
                # only on the scale + tile 0 loads.  The next trip's page-table word goes
                # out right after this step's first MFMA burst: the loop-top lgkmcnt(0)
                # (the _rows LDS reads' wait) drains scalar loads issued before it, so
                # issuing the lookahead here keeps its RT off the loop top.
                new = [None] * (N_KV + 1)
                tile = [0]

                def refill_tile(page=page, new=new, tile=tile, i=i):
                    nt = tile[0]
                    if nt == 0:
                        new[4] = _full_scale(c, page)
                        new[N_KV] = _page_entry_trow(
                            c, trow, step_of(k0 + 2 * DEPTH + i)
                        )
                    new[nt] = _full_tile(c, page, nt)
                    tile[0] += 1

                refill_tile.per_tile = True
                mine = [state[i * N_KV + e] for e in range(N_KV)]
                _step(
                    c, rows, ilog, row_off, mine[:4], mine[4], step_of(k), refill_tile
                )
                bufs.append(new)
            else:

                def refill(i=i, k=k, entries=entries, bufs=bufs):
                    page = (k + DEPTH < count).select(entries[i], fx.Int32(0))
                    kv, kvs = _keys(c, page, full)
                    bufs.append(
                        kv + [kvs, _page_entry(c, trow, step_of(k + 2 * DEPTH), full)]
                    )

                mine = [state[i * N_KV + e] for e in range(N_KV)]
                _step(c, rows, ilog, row_off, mine[:4], mine[4], step_of(k), refill)
        out, next_entries = [], []
        for b in bufs:
            out += b[:N_KV]
            next_entries.append(b[N_KV])
        carried = yield out + next_entries

    tail = count - trips * DEPTH
    for i in range_constexpr(DEPTH - 1):
        if fx.Int32(i) < tail:
            mine = [carried[i * N_KV + e] for e in range(N_KV)]
            _step(
                c, rows, ilog, row_off, mine[:4], mine[4],
                step_of(trips * DEPTH + i), lambda: None,
            )  # fmt: skip


@flyc.jit
def stage_iscore4(c, lead, span, ch0, ch1, rows):
    """Chunks [ch0, ch1) of the piece of ``span`` tokens from ``lead``, a wave holding ``rows``.

    A WALK_ROWS piece issues its first keys after the rows' barrier, since before it each SIMD
    pair's younger wave waits behind the older one's; a REINDEX token (``rows`` 1) issues before."""
    wave = uniform(c["wave"])
    s_lo = ch0 * (ip.CHUNK // ip.STEP)

    # SIMD pair w, w + WAVES / 2 splits its steps, the older taking more as issue goes to it first
    pair, older = wave % (WAVES // 2), wave < WAVES // 2
    n_pair = ch1 * (ip.CHUNK // ip.STEP) - s_lo - pair
    n_pair = (n_pair > 0).select((n_pair + WAVES // 2 - 1) // (WAVES // 2), 0)
    split = n_pair * OLDER_SHARE // 100
    first = older.select(fx.Int32(0), split)

    def step_of(k):
        return s_lo + pair + (first + k) * (WAVES // 2)

    # the table row: a REINDEX token's own, a FULL piece's request's
    if const_expr(rows > 1):
        trow = fx.max(_sload_i32(c["args"]["ibatch"] + fx.Int64(lead) * 4), 0)
    else:
        trow = lead
    entries = [
        _page_entry(c, trow, step_of(fx.Int32(k)), rows > 1) for k in range(2 * DEPTH)
    ]
    if const_expr(rows > 1):
        _stage_rows(c, lead, span)
        _lds_barrier()
        init = _first_keys(c, entries, True)
    else:
        init = _stage_rows(c, lead, span, lambda: _first_keys(c, entries, False))
        _lds_barrier()
    lds = c["rows_lds"]
    bounds = [fx.ptr_load(lds + (BOUNDS_AT + r)) for r in range(ip.WALK_ROWS)]
    # steps up to the rows' last scored chunk: the first reads went out on the chunks alone
    top = ip.score_chunks(bounds[0])
    for r in range_constexpr(1, ip.WALK_ROWS):
        top = fx.max(top, ip.score_chunks(bounds[r]))
    rem = fx.min(ch1, top) * (ip.CHUNK // ip.STEP) - s_lo - pair
    steps = (rem > 0).select((rem + WAVES // 2 - 1) // (WAVES // 2), fx.Int32(0))
    count = older.select(fx.min(split, steps), fx.max(steps - split, 0))
    if count > 0:
        _walk(c, lead, trow, count, step_of, init, rows)


@flyc.jit
def run_scores4(c, s, bid):
    """The FP4 score stage: this CTA's task, if any.

    A FULL layer's is its ``iplan`` row (lead, span, ch0, ch1; span 0 for none); a REINDEX
    layer's comes from the CTA index alone (``index_plan.reindex_split``) and stops at the
    token's bound, read with the first keys."""
    a = c["args"]
    _read_all(a.values())
    if a["reindex"] != 0:
        per = ip.reindex_split(s, BLOCKS, REINDEX_TASK_CHUNKS)
        if bid < s * per:
            ch0, ch1 = ip.reindex_chunks(bid % per, per)
            stage_iscore4(c, bid // per, fx.Int32(1), ch0, ch1, 1)
    else:
        task = _sload4(a["iplan"] + fx.Int64(bid) * 16)
        if task[1] > 0:
            stage_iscore4(c, task[0], task[1], task[2], task[3], ip.WALK_ROWS)
