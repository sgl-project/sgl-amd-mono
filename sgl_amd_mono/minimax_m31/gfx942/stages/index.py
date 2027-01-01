# SPDX-License-Identifier: Apache-2.0
# Adapted from sgl-project/sgl-amd-mono#138 at 4985c78 (sgl_amd_mono/minimax_m31/index.py),
# which is not merged, in part: the score-then-select layout and the select stage (rank
# key, 64-lane bitonic sort, threshold-and-pack top 16).
"""MiniMax-M3.1 verify indexer on gfx942 (MI300X): the index Q of a verify step's
rows to every row's top-k context blocks, over SGLang's bf16 index-K pool.

SGLang runs it as ``_verify_score_kernel`` (a row's score of a 128-token block: the
largest q . k of its tokens, scaled) and the radix block top-k. Two stages:

    score   (every workgroup, a wave a block): a request's ``DRAFT`` rows are the M
            of one MFMA tile, so a block's keys are read once for all of them; the
            rows' scores of the block go to scratch, then the workgroup's flag
    select  (a workgroup a row): once every workgroup's flag is in, the row's top
            ``TOPK`` blocks by SGLang's key (the score, then the lower block id; the
            row's last block at SGLang's forced score), written in ascending block
            order, -1 past the blocks of a row that sees at most TOPK. The waves
            share the row's ``UNIT``-block units: of a unit a wave packs the keys
            that reach a threshold TOPK of its keys are known to reach (the
            TOPK-th best of its 64 lanes' bests; a lane holds four neighbouring
            blocks) and sorts them with its running top TOPK; wave 0 merges the
            waves' top TOPKs

The score of a block is SGLang's bit for bit, which makes the selection SGLang's: the
same K 16 bf16 MFMA on the same 16 dims (``16 c ..`` of chunk ``c``, K ``4 (lane //
16) + e``), the chunks chained in order on one accumulator from zero, the largest of
the block's 128 sums, times ``SCORE_SCALE``, a negative zero made positive. A sum
that is a NaN is passed over as SGLang's reduction passes it over: a block scores a
NaN only where every sum is one, and a NaN ranks as -Inf. SGLang masks a row's score
of a block by the row's length, which only reaches the row's last block, and that
block's score is the forced one: no mask is needed.

A row's blocks depend on its request's keys and its own Q and length alone: the same
bytes whatever the step's other requests are and wherever the request stands.

The stages take the layer launch's context ``c`` (``gfx942/layer.py``): ``c["mb"]``
the launch's mailbox, ``c["args"]`` its arguments by name, ``c["grid"]`` its
workgroups, ``c["S"]`` its rows, the scratch regions ``c["score"]`` and
``c["scored"]`` (``scratch_layout``) and ``c["pool"]``, ``lds_words`` words of LDS.
``build_index`` is the two stages as a launch of their own.
"""

import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import arith as farith
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import arch, guard
from sgl_amd_mono.common.ops import (
    CM_DEV,
    ballot,
    lane_gather,
    lanes_below,
    ld_i32,
    popcount,
    rsrc,
    uniform,
    xshfl,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    kernel_sources,
    key_tuple,
    pair_layout,
)

from ..sync import (
    Mailbox,
    Space,
    cta_sync,
    flag_after_stores,
    load_dev,
    sreg,
    store_dev,
)

SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

HEAD = 128  # the index head's width
BLOCK = 128  # tokens a block
TOPK = 16
DRAFT = 8  # verify rows a request
MAX_REQS = 4
MAX_BLOCKS = 16384  # SGLang's radix top-k bound (2M tokens)
TILES = BLOCK // 16  # 16-token MFMA tiles a block
CHUNKS = HEAD // 16  # K 16 MFMAs a dot product
ROW_DWORDS = HEAD // 2  # a bf16 row of the index head
# SGLang's fp32 score scale: f32(f32(128 ** -0.5) * f32(1.4426950409)), its
# sm_scale * log2(e) in the kernel's own fp32 arithmetic.
SCORE_SCALE = struct.unpack("<f", struct.pack("<I", 0x3E0293EE))[0]
FORCED_BITS = 0x6FA18F08  # fp32 1e29: SGLang's score of a row's last block
NEG_INF_BITS = -(1 << 23)  # fp32 -inf as an int32
I64_MIN = -(1 << 63)
assert DRAFT == WAVES, "select runs a row a wave"

# a 16-token tile in LDS: dwords of a token's row, 16 bytes more than its 64 so that
# the rows' equal offsets fall on different banks
TILE_ROW = ROW_DWORDS + 4

# the select: a unit is the blocks of one load of a row's scores (4 a lane); a wave's
# LDS holds a unit's packed keys (2 dwords a key), and after them the waves' top-k
# for the merge
UNIT = 256
SLOT_WORDS = 2 * UNIT
MERGE_WORDS = 2 * WAVES * TOPK
I32_MIN = -(1 << 31)  # the order of no block (``order_key`` never gives it)

# a launch's tag is step * LAYER_SLOTS + layer + 1: the host moves the step word on
# once a decode step, the layer tells a step's launches apart
LAYER_SLOTS = 64


class IndexBuild(msgspec.Struct, frozen=True):
    """One width of the indexer; every field is a scalar of the JIT cache key."""

    rows: int  # requests x DRAFT
    grid: int = BLOCKS  # the launch's workgroups
    # task ``t`` on wave ``t / grid`` of workgroup ``t % grid``, so a short context
    # reads on every compute unit; else workgroup-major
    spread: bool = True
    # a wave reads a block 1 KiB a load (4 tokens' whole rows, 16 bytes a lane) and
    # puts a tile's rows on the MFMA's lanes through its LDS; else 8 bytes a lane
    # straight onto them (two loads a cache line)
    staged: bool = True
    # False: a failed wait leaves its error words and the launch runs on (tests)
    stop: bool = True
    # the step's index Q and its rows' index keys were written in this launch (the
    # layer launch's front stage): they are read at device scope, the keys from
    # ``c["args"]["idx_k_new"]`` (bf16 ``[rows, HEAD]``) and not from the pool
    fresh: bool = False
    # the deal of a layer launch's score tasks (``deal``): the first ``mid``
    # workgroups get to their scores late and are dealt ``mid_d`` blocks fewer than
    # the others, the ``late`` workgroups after them ``late_d`` fewer. 0, 0: every
    # workgroup alike (``spread``)
    mid: int = 0
    mid_d: int = 0
    late: int = 0
    late_d: int = 0
    # ``late_pre`` > 0: a ``late`` workgroup is dealt ``late_pre`` blocks ahead of its
    # wait, in the rounds ``late_s ..`` (its waves ``0 .. late_pre - 1``: their keys
    # go out before its q/k task, ``issue_keys_late``); its other waves' blocks come
    # from round ``late_d`` on and are read as a wave's later blocks are
    late_s: int = 0
    late_pre: int = 0

    def __post_init__(self):
        reqs = self.rows // DRAFT
        assert self.rows % DRAFT == 0 and 1 <= reqs <= MAX_REQS, self
        # a select workgroup a row; a select thread polls a workgroup's flag
        assert self.rows <= self.grid <= THREADS, self
        assert min(self.mid, self.late, self.mid_d, self.late_d) >= 0, self
        assert self.mid + self.late <= self.grid, self
        assert not (self.mid_d or self.late_d) or (self.fresh and self.spread), self
        assert max(self.mid_d, self.late_d) <= WAVES, self
        assert self.late_s >= 0 and 0 <= self.late_pre <= WAVES, self
        # the early rounds end before the wait does; from the wait's end on every
        # class is in every round (a wave's passes are then ``grid WAVES`` apart)
        assert not self.late_pre or (
            self.late_s + self.late_pre <= self.late_d and self.mid_d <= self.late_d
        ), self


def kernel_name(key: IndexBuild) -> str:
    name = f"minimax_m31_gfx942_index_s{key.rows}_g{key.grid}"
    name += f"_p{int(key.spread)}_t{int(key.staged)}"
    if key.fresh:
        name += "_fresh"
    if not key.stop:
        name += "_nostop"
    return name


def scratch_layout(key: IndexBuild) -> dict[str, tuple[int, int]]:
    """Region -> (byte offset, bytes) of the stages' scratch.

    scored  [workgroup]                its blocks' scores are stored (tagged pairs)
    score   f32 [row][MAX_BLOCKS]      a row's scores of its blocks
    """
    out = pair_layout([("scored", key.grid)], align=256)
    off = -(-max(o + n for o, n in out.values()) // 256) * 256
    data = [("score", 4 * key.rows * MAX_BLOCKS)]
    for name, nbytes in data:
        out[name] = (off, nbytes)
        off += -(-nbytes // 256) * 256
    return out


def scratch_bytes(key: IndexBuild) -> int:
    return max(o + n for o, n in scratch_layout(key).values())


# A pool is read through a buffer: a slot's byte offset is 32 bits, and a masked
# lane's (AITER's ``buffer_load`` gives it 0x7FFFFFFF) has to lie past the pool for
# the lane to read zeros without a memory request.
POOL_BYTES_MAX = 0x7FFFFFFF


def size_reasons(
    r2t_rows: int, r2t_cols: int, slots: int, idx_k_stride: int
) -> list[str]:
    """Why the indexer does not address a slot table of int32 ``[r2t_rows,
    r2t_cols]`` or an index-K pool of ``slots`` slots ``idx_k_stride`` dwords apart
    (the numbers a launch is told); empty where it does."""
    reasons = []
    if r2t_rows < 1 or r2t_cols < DRAFT:
        reasons.append(
            f"a slot table of {r2t_rows} x {r2t_cols} holds no request's verify rows"
        )
    if r2t_cols > MAX_BLOCKS * BLOCK:
        reasons.append(
            f"a slot table of {r2t_cols} positions is past the {MAX_BLOCKS} blocks "
            f"of {BLOCK} tokens a row's selection ranks"
        )
    pool = slots * idx_k_stride * 4
    if slots < 1 or idx_k_stride < ROW_DWORDS:
        reasons.append(
            f"an index-K pool of {slots} slots {idx_k_stride * 4} bytes apart holds "
            f"no bf16 key of {HEAD} a slot"
        )
    elif pool > POOL_BYTES_MAX:
        reasons.append(
            f"an index-K pool of {pool} bytes is past the {POOL_BYTES_MAX} that a "
            f"slot's 32-bit offset and a masked read address"
        )
    return reasons


def launch_bytes(
    key: IndexBuild, r2t_rows: int, r2t_cols: int, slots: int, idx_k_stride: int
) -> dict[str, int]:
    """The bytes a launch of ``key`` reads or writes of each buffer it is given, by
    the launch's argument names, when it is told these table and pool sizes. A
    launch addresses its buffers by these numbers, not by the tensors' shapes: the
    host holds every tensor to them before it launches (``check_launch``)."""
    reqs = key.rows // DRAFT
    need = {
        "idx_q": key.rows * HEAD * 2,
        "idx_k": (slots - 1) * idx_k_stride * 4 + HEAD * 2,
        "r2t": r2t_rows * r2t_cols * 4,
        "seq_lens": reqs * 8,
        "req_pool_indices": reqs * 8,
        "topk": key.rows * TOPK * 4,
        "scratch": scratch_bytes(key),
        "step": guard.GUARD_WORDS * 4,
    }
    if key.fresh:
        need["idx_k_new"] = key.rows * HEAD * 2
    return need


def check_launch(
    key: IndexBuild,
    have: dict[str, int],
    r2t_rows: int,
    r2t_cols: int,
    slots: int,
    idx_k_stride: int,
    layer: int = 0,
) -> None:
    """Raise ValueError unless a launch of ``key`` that is told these sizes and
    ``layer`` stays inside its buffers. ``have``: the bytes each of them holds, by
    the launch's argument names (``launch_bytes``)."""
    name = kernel_name(key)
    reasons = size_reasons(r2t_rows, r2t_cols, slots, idx_k_stride)
    if not 0 <= layer < LAYER_SLOTS:
        reasons.append(f"layer {layer} is not one of a step's {LAYER_SLOTS} launches")
    if reasons:
        raise ValueError(f"{name}: " + "; ".join(reasons))
    need = launch_bytes(key, r2t_rows, r2t_cols, slots, idx_k_stride)
    for arg, nbytes in need.items():
        if arg not in have:
            raise ValueError(f"{name}: no size given for {arg}")
        if have[arg] < nbytes:
            raise ValueError(
                f"{name} reads {nbytes} bytes of {arg}, which holds {have[arg]}"
            )


def lds_words(key: IndexBuild) -> int:
    """The stages' LDS in 4-byte words (they use it in turn): every wave's tile of
    the score; every wave's packed keys of a unit of the select and the waves'
    top-k."""
    score = WAVES * 16 * TILE_ROW if key.staged else 0
    return max(score, WAVES * SLOT_WORDS + MERGE_WORDS)


def issue_inputs(c):
    """The loads of the requests' inputs, for ``issue_plan``: a layer launch can send
    them out at its start, long before a workgroup gets to its scores (``_request``
    takes a request's pair)."""
    a = c["args"]
    return [
        (
            ld_i32(a["seq_lens"], fx.Int32(r) * 2),
            ld_i32(a["req_pool_indices"], fx.Int32(r) * 2),
        )
        for r in range(c["S"] // DRAFT)
    ]


def _request(c, r, raw=None):
    """Request ``r``'s slot table row, prefix length and scored blocks (wave-uniform).

    Its last row sees ``n = ceil((prefix + DRAFT) / BLOCK)`` blocks; no row reads the
    score of block ``n - 1`` (every row's last block is forced), and with at most
    TOPK blocks no row selects, so blocks ``0 .. n - 2`` are scored when ``n`` is
    past TOPK."""
    a = c["args"]
    # int64 a request, as the graph's buffers hold them: the low dwords
    if raw is None:
        p = uniform(ld_i32(a["seq_lens"], fx.Int32(r) * 2))
        sid = uniform(ld_i32(a["req_pool_indices"], fx.Int32(r) * 2))
    else:  # ``issue_inputs``' loads of the request
        p, sid = uniform(raw[0]), uniform(raw[1])
    # an input outside the slot table (a padded or stale request) reads inside it,
    # and no row sees more than MAX_BLOCKS blocks
    p = fx.min(p, fx.Int32(MAX_BLOCKS * BLOCK - DRAFT))
    p = fx.max(fx.min(p, a["r2t_cols"] - DRAFT), fx.Int32(0))
    sid = fx.max(fx.min(sid, a["r2t_rows"] - 1), fx.Int32(0))
    n = (p + (DRAFT + BLOCK - 1)) >> 7
    scored = (n > TOPK).select(n - 1, fx.Int32(0))
    return sid, p, scored


def _mfma16(qa, kb, acc):
    return fx.Vector(
        rocdl.mfma_f32_16x16x16bf16_1k(T.vec(4, T.f32), [qa, kb, acc, 0, 0, 0])
    )


def _fmax(a, b):
    """The larger of two f32, a NaN passed over (SGLang's ``tl.max``; fx.max hands a
    NaN on)."""
    return fx.Float32(farith.maxnumf(a, b))


def _q_rows(c, r, lane):
    """The request's rows as the MFMA's A, a chunk an entry: lane ``l`` holds row
    ``l % 16`` (rows past DRAFT repeat a row: their sums are C elements nobody
    reads), K ``4 (l // 16) ..``."""
    g, n16 = lane // 16, lane % 16
    qrow = (r * DRAFT + (n16 & (DRAFT - 1))) * ROW_DWORDS + 2 * g
    cm = CM_DEV if c["index"].fresh else 0
    return [
        fx.Vector(
            bo.buffer_load(
                rsrc(c["args"]["idx_q"]),
                qrow + 8 * ch,
                vec_width=2,
                dtype=T.i32,
                cache_modifier=cm,
            )
        ).bitcast(fx.Int16)
        for ch in range(CHUNKS)
    ]


def _slot(c, s):
    """A slot of the slot table held inside the pool."""
    return fx.max(fx.min(s, c["args"]["slots"] - 1), fx.Int32(0))


def _table(c, sid):
    """Slot table row ``sid`` (wave-uniform) as a buffer of its own: (its address,
    its bytes). SGLang's table is (running requests + 1) x (context + 16) int32,
    and a request's row can lie past the 4 GiB that a buffer's 32-bit byte offset
    reaches from the table's start: the row is addressed in 64 bits, a position in
    it is the offset."""
    a = c["args"]
    row_bytes = fx.Int64(a["r2t_cols"]) * fx.Int64(4)
    return a["r2t"] + fx.Int64(sid) * row_bytes, row_bytes


def _keys_direct(c, sid, blk, lane):
    """The block's keys as the MFMA's B, ``[tile][chunk]``: lane ``l`` loads token
    ``l % 16`` of the tile, K ``4 (l // 16) ..`` of the chunk (8 bytes), every
    token's slot through the slot table, as SGLang's kernel gathers them."""
    a = c["args"]
    g, n16 = lane // 16, lane % 16
    table, _ = _table(c, sid)
    at = blk * BLOCK + n16
    slots = [_slot(c, ld_i32(table, at + 16 * t)) for t in range(TILES)]
    rk = rsrc(a["idx_k"])
    return [
        [
            fx.Vector(
                bo.buffer_load(
                    rk,
                    slots[t] * a["idx_k_stride"] + 8 * ch + 2 * g,
                    vec_width=2,
                    dtype=T.i32,
                )
            ).bitcast(fx.Int16)
            for ch in range(CHUNKS)
        ]
        for t in range(TILES)
    ]


def _keys_rows(c, r, sid, p, blk, lane):
    """The block's keys as they lie in the pool, 32 loads of 4 tokens' rows: in load
    ``u`` lane ``l`` holds bytes ``16 (l % 16) ..`` of token ``4 u + l // 16``. The
    slots as ``_keys_direct`` gathers them: the table's 128 entries in two loads, a
    lane's token's taken from the lane that holds it.

    A ``fresh`` build takes the keys of the request's verify rows (the positions
    from its prefix ``p`` on) from ``idx_k_new`` and reads the pool's first row in
    their place. A scored block holds such positions only where the request's rows
    cross into another block, and then they are among its last DRAFT - 1 tokens."""
    a = c["args"]
    tok, piece = lane // 16, lane % 16
    row, _ = _table(c, sid)
    at = blk * BLOCK + lane
    table = [ld_i32(row, at), ld_i32(row, at + 64)]
    rk = rsrc(a["idx_k"])
    rows = []
    for u in range(BLOCK // 4):
        slot = _slot(c, lane_gather(table[u // 16], 4 * (u % 16) + tok))
        new = None
        if c["index"].fresh and 4 * u + 3 > BLOCK - DRAFT:
            pos = blk * BLOCK + 4 * u + tok
            new = pos >= p
            slot = new.select(fx.Int32(0), slot)
        row = fx.Vector(
            bo.buffer_load(
                rk,
                slot * a["idx_k_stride"] + 4 * piece,
                vec_width=4,
                dtype=T.i32,
            )
        )
        if new is not None:
            # row r DRAFT + (pos - p) of the step: the verify row at this position
            nrow = fx.max(fx.min(r * DRAFT + pos - p, fx.Int32(c["S"] - 1)), 0)
            got = fx.Vector(
                bo.buffer_load(
                    _bounded(a["idx_k_new"], c["S"] * ROW_DWORDS * 4),
                    nrow * ROW_DWORDS + 4 * piece,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                    mask=new,
                )
            )
            row = fx.Vector.from_elements(
                [new.select(got[e], row[e]) for e in range(4)], fx.Int32
            )
        rows.append(row)
    return rows


def _bounded(addr, nbytes):
    """The descriptor of the ``nbytes`` bytes at ``addr``, for a load that takes a
    ``mask``. AITER masks a lane off by moving its offset to 0x7FFFFFFF and leaves
    the drop to the descriptor's bound: under a descriptor of no stated size, or of
    2^31 bytes or more, that lane would read ``addr + 0x7FFFFFFF``."""
    assert nbytes is not None, "a masked load needs the buffer's size"
    assert not isinstance(nbytes, int) or 0 < nbytes < 1 << 31, nbytes
    return rsrc(addr, nbytes)


def _ld(addr, i, n, nbytes, mask, cm=0):
    """``n`` dwords at dword ``i`` of ``addr``, a buffer of ``nbytes`` bytes; a lane
    whose ``mask`` is false reads zeros without a memory request (the bound is what
    keeps that lane's address out of the buffer)."""
    v = bo.buffer_load(
        _bounded(addr, nbytes),
        fx.Int32(i),
        vec_width=n,
        dtype=T.i32,
        cache_modifier=cm,
        mask=mask,
    )
    return fx.Vector(v) if n > 1 else fx.Int32(v)


def _slots(c, sid, blk, lane, has):
    """The slot table's 128 entries of block ``blk`` in two loads (``_keys_rows``'),
    by the lanes of a wave that ``has`` the block: the others read nothing."""
    row, row_bytes = _table(c, sid)
    at = blk * BLOCK + lane
    return [
        _ld(row, at, 1, row_bytes, has),
        _ld(row, at + 64, 1, row_bytes, has),
    ]


def _keys_pool(c, table, p, blk, lane, has):
    """``_keys_rows``' loads from the pool for a ``fresh`` build, on the slots of
    ``_slots``: what of a block's keys does not wait for the launch's front. The
    verify rows' positions read the pool's first row; ``_keys_new`` puts their keys
    in."""
    a = c["args"]
    tok, piece = lane // 16, lane % 16
    pool_bytes = fx.Int64(a["slots"]) * fx.Int64(a["idx_k_stride"]) * fx.Int64(4)
    rows = []
    for u in range(BLOCK // 4):
        slot = _slot(c, lane_gather(table[u // 16], 4 * (u % 16) + tok))
        if 4 * u + 3 > BLOCK - DRAFT:
            slot = (blk * BLOCK + 4 * u + tok >= p).select(fx.Int32(0), slot)
        rows.append(
            _ld(a["idx_k"], slot * a["idx_k_stride"] + 4 * piece, 4, pool_bytes, has)
        )
    return rows


def _keys_new(c, r, p, blk, lane, rows):
    """``rows`` of ``_keys_pool`` with the verify rows' keys from ``idx_k_new``: the
    keys ``_keys_rows`` gives a ``fresh`` build."""
    a = c["args"]
    tok, piece = lane // 16, lane % 16
    out = list(rows)
    for u in range(BLOCK // 4):
        if 4 * u + 3 > BLOCK - DRAFT:
            pos = blk * BLOCK + 4 * u + tok
            new = pos >= p
            nrow = fx.max(fx.min(r * DRAFT + pos - p, fx.Int32(c["S"] - 1)), 0)
            got = _ld(
                a["idx_k_new"],
                nrow * ROW_DWORDS + 4 * piece,
                4,
                c["S"] * ROW_DWORDS * 4,
                new,
                CM_DEV,
            )
            out[u] = fx.Vector.from_elements(
                [new.select(got[e], rows[u][e]) for e in range(4)], fx.Int32
            )
    return out


def _keys_pool_direct(c, table, p, blk, lane, has):
    """``_keys_pool``'s loads in the MFMA's layout (``_keys_direct``'s), as dwords
    ``[tile][chunk]``: lane ``l`` loads token ``l % 16`` of the tile, K
    ``4 (l // 16) ..`` of the chunk (8 bytes), its slot from ``_slots``' entries. The
    verify rows' positions (they can only be in the last tile) read the pool's first
    row; ``_keys_new_direct`` puts their keys in."""
    a = c["args"]
    g, n16 = lane // 16, lane % 16
    pool_bytes = fx.Int64(a["slots"]) * fx.Int64(a["idx_k_stride"]) * fx.Int64(4)
    keys = []
    for t in range(TILES):
        slot = _slot(c, lane_gather(table[t // 4], 16 * (t % 4) + n16))
        if 16 * t + 15 > BLOCK - DRAFT:
            slot = (blk * BLOCK + 16 * t + n16 >= p).select(fx.Int32(0), slot)
        keys.append(
            [
                _ld(
                    a["idx_k"],
                    slot * a["idx_k_stride"] + 8 * ch + 2 * g,
                    2,
                    pool_bytes,
                    has,
                )
                for ch in range(CHUNKS)
            ]
        )
    return keys


def _keys_new_direct(c, r, p, blk, lane, keys):
    """``keys`` of ``_keys_pool_direct`` with the verify rows' keys from
    ``idx_k_new`` (``_keys_new``'s rows), as the MFMA's operands."""
    a = c["args"]
    g, n16 = lane // 16, lane % 16
    out = [list(tile) for tile in keys]
    for t in range(TILES):
        if 16 * t + 15 > BLOCK - DRAFT:
            pos = blk * BLOCK + 16 * t + n16
            new = pos >= p
            nrow = fx.max(fx.min(r * DRAFT + pos - p, fx.Int32(c["S"] - 1)), 0)
            for ch in range(CHUNKS):
                got = _ld(
                    a["idx_k_new"],
                    nrow * ROW_DWORDS + 8 * ch + 2 * g,
                    2,
                    c["S"] * ROW_DWORDS * 4,
                    new,
                    CM_DEV,
                )
                out[t][ch] = fx.Vector.from_elements(
                    [new.select(got[e], keys[t][ch][e]) for e in range(2)], fx.Int32
                )
    return [[v.bitcast(fx.Int16) for v in tile] for tile in out]


def _tile_keys(rows, t, lane, tile):
    """Tile ``t`` of ``_keys_rows``' loads through the wave's LDS ``tile`` onto the
    MFMA's lanes, a chunk an entry (``_keys_direct``'s layout)."""
    g, n16 = lane // 16, lane % 16
    tok, piece = lane // 16, lane % 16
    for q in range(4):
        fx.ptr_store(rows[4 * t + q], tile + ((4 * q + tok) * TILE_ROW + 4 * piece))
    v2 = fx.Vector.make_type(2, fx.Int32)
    return [
        fx.Vector(
            fx.ptr_load(tile + (n16 * TILE_ROW + 8 * ch + 2 * g), result_type=v2)
        ).bitcast(fx.Int16)
        for ch in range(CHUNKS)
    ]


def score_block(c, r, sid, p, blk, lane, tile):
    """Block ``blk`` of request ``r`` (slot table row ``sid``, prefix ``p``): its
    DRAFT rows' scores. One wave: lane ``l`` is token ``l % 16`` of a tile (the MFMA's N) and K
    ``4 (l // 16) ..`` of a chunk; the rows are the MFMA's M, so C element ``i`` of
    lane ``l`` is row ``4 (l // 16) + i`` against token ``l % 16``. Returns the four
    rows' score bits a lane holds, the same in a 16-lane group's lanes."""
    staged = c["index"].staged
    qa = _q_rows(c, r, lane)
    assert staged or not c["index"].fresh, "a fresh build reads its keys staged"
    keys = (
        _keys_rows(c, r, sid, p, blk, lane)
        if staged
        else _keys_direct(c, sid, blk, lane)
    )
    return _score_keys(qa, keys, lane, tile, staged)


def _score_keys(qa, keys, lane, tile, staged):
    """``score_block`` once the block's loads are out: ``qa`` of ``_q_rows``,
    ``keys`` of ``_keys_rows`` (``staged``) or of ``_keys_direct``."""
    # every load of the block goes out before its first product: left alone, LLVM's
    # scheduler moves a load down to its first use, behind the products before it
    rocdl.sched_barrier(0)
    best = None
    for t in range(TILES):
        kb = _tile_keys(keys, t, lane, tile) if staged else keys[t]
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for ch in range(CHUNKS):
            acc = _mfma16(qa[ch], kb[ch], acc)
        if best is None:
            best = [acc[i] for i in range(4)]
        else:
            best = [_fmax(best[i], acc[i]) for i in range(4)]
    for off in (8, 4, 2, 1):
        best = [_fmax(v, xshfl(v, off)) for v in best]
    words = []
    for v in best:
        w = (v * fx.Float32(SCORE_SCALE)).bitcast(fx.Int32)
        # SGLang adds the product to +0.0: a negative zero comes out positive
        words.append((w == fx.Int32(-(1 << 31))).select(fx.Int32(0), w))
    return words


@flyc.jit
def stage_score(c, first):
    """The score tasks of the workgroup that is ``first`` among the stage's: a task
    is a block (the requests' scored blocks in request order), a wave takes one at a
    time; then the workgroup's flag ``scored[first]``."""
    key, grid = c["index"], c["grid"]
    reqs = c["S"] // DRAFT
    tid, lane = c["tid"], c["lane"]
    wave = uniform(c["wave"])
    plan = [_request(c, r) for r in range(reqs)]
    starts = [fx.Int32(0)]
    for r in range_constexpr(reqs):
        starts.append(starts[r] + plan[r][2])
    total = starts[reqs]
    mine = wave * grid + first if key.spread else first * WAVES + wave
    tile = fx.recast_iter(fx.Int32, c["pool"]) + wave * (16 * TILE_ROW)
    for task in range(mine, total, grid * WAVES):
        r, sid, pre, start = fx.Int32(0), plan[0][0], plan[0][1], starts[0]
        for i in range_constexpr(1, reqs):
            past = task >= starts[i]
            r = past.select(fx.Int32(i), r)
            sid = past.select(plan[i][0], sid)
            pre = past.select(plan[i][1], pre)
            start = past.select(starts[i], start)
        blk = task - start
        words = score_block(c, r, sid, pre, blk, lane, tile)
        # a 16-lane group's lanes all hold its four rows: lanes 0 .. 3 store rows
        # 0 .. 3, lanes 16 .. 19 rows 4 .. 7, each into its row's scores
        n16 = lane % 16
        if (n16 < 4) & (lane < 32):
            word = words[3]
            for i in range_constexpr(3):
                word = (n16 == i).select(words[i], word)
            row = r * DRAFT + (lane // 16) * 4 + n16
            store_dev(c["score"].value, row * MAX_BLOCKS + blk, [word])
    flag_after_stores(c, c["scored"], first, tid == 0)


def _task(st, task):
    """Score task ``task`` of the plan ``st``: its request (number, slot table row,
    prefix) and block."""
    plan, starts = st["plan"], st["starts"]
    r, sid, pre, start = fx.Int32(0), plan[0][0], plan[0][1], starts[0]
    for i in range(1, len(plan)):
        past = task >= starts[i]
        r = past.select(fx.Int32(i), r)
        sid = past.select(plan[i][0], sid)
        pre = past.select(plan[i][1], pre)
        start = past.select(starts[i], start)
    return r, sid, pre, task - start


def deal(key: IndexBuild) -> tuple[list[list[int]], list[list[int]]]:
    """The order the score tasks are dealt in, over (workgroup, wave, pass): per class
    of workgroup (the ``mid``, the ``late``, the others) the rank of its first
    workgroup's wave ``w`` in the wave's first pass and in its second, ``[class][w]``
    each; a class's later workgroups follow it, and a wave's passes from the second
    on are ``grid WAVES`` apart.

    The deal goes in rounds. A class that waits ``d`` rounds takes a block a
    workgroup in every round from ``d`` on, its wave ``(j - d) % WAVES`` in round
    ``j``; a round deals the others first, then the ``mid``, then the ``late``. So a
    workgroup of a class that waits ``d`` rounds holds ``d`` blocks fewer than one
    that waits none, whatever the number of tasks, and every task has one wave. From
    round WAVES on every class is in (no wait is longer) and a round is ``grid``
    tasks.

    ``late_pre`` > 0: the ``late`` are also in the rounds ``late_s .. late_s +
    late_pre - 1`` (a workgroup's waves ``0 .. late_pre - 1``, a block each); its
    waves ``late_pre ..`` take the rounds from ``late_d`` on. Those waves' first
    blocks are then ``grid WAVES`` before their second ones."""
    count = (key.mid, key.late, key.grid - key.mid - key.late)
    wait = (key.mid_d, key.late_d, 0)
    early = (0, key.late_pre, 0)  # a class's blocks ahead of its wait
    start = (0, key.late_s, 0)  # the round of the first of them
    turn = (2, 0, 1)  # a round's order of the classes

    def at(cls, k):
        """The round of a workgroup's ``k``-th block."""
        return start[cls] + k if k < early[cls] else wait[cls] + k - early[cls]

    def size(cls, j):
        mine = j >= wait[cls] or start[cls] <= j < start[cls] + early[cls]
        return count[cls] if mine else 0

    def rank(cls, w, p):
        j = at(cls, w + WAVES * p)
        before = sum(size(o, i) for i in range(j) for o in range(3))
        return before + sum(size(o, j) for o in turn[: turn.index(cls)])

    first = [[rank(cls, w, 0) for w in range(WAVES)] for cls in range(3)]
    second = [[rank(cls, w, 1) for w in range(WAVES)] for cls in range(3)]
    assert all(
        rank(cls, w, 2) - second[cls][w] == key.grid * WAVES
        for cls in range(3)
        for w in range(WAVES)
    )
    assert all(
        second[1][w] - first[1][w] == key.grid * WAVES
        for w in range(key.late_pre, WAVES)
        if key.late_pre
    )
    return first, second


def _mine(c, first, wave):
    """The first score task of wave ``wave`` (wave-uniform) of the workgroup that is
    ``first`` among the stage's, and its second where the deal gives it (None: its
    later tasks follow the first ``grid WAVES`` apart, as they do the second)."""
    key, grid = c["index"], c["grid"]
    if not (key.mid_d or key.late_d):
        return (wave * grid + first if key.spread else first * WAVES + wave), None
    one, two = deal(key)

    def of(row):
        v = fx.Int32(row[WAVES - 1])
        for w in range(WAVES - 1):
            v = (wave == w).select(fx.Int32(row[w]), v)
        return v

    in_mid = first < key.mid
    in_late = (first >= key.mid) & (first < key.mid + key.late)

    def rank(tab):
        return in_mid.select(
            of(tab[0]) + first,
            in_late.select(
                of(tab[1]) + (first - key.mid),
                of(tab[2]) + (first - (key.mid + key.late)),
            ),
        )

    return rank(one), rank(two)


def _later(st, grid):
    """A wave's first task after its first block's."""
    return st["mine"] + grid * WAVES if st["next"] is None else st["next"]


def issue_plan(c, first, inputs, live=None):
    """What of ``stage_score`` a layer launch (a ``fresh`` build) can send out ahead
    of its scores, on the requests' inputs it loaded at its start (``inputs`` of
    ``issue_inputs``): of each wave's first block, its tokens' slots (a load that
    waits for the inputs). For ``issue_keys``. ``live`` (wave-uniform): whether this
    workgroup is one of the ``c["grid"]`` that score, ``first`` among them; one that
    is not reads nothing, and ``run_rest`` leaves it without a block and without a
    flag."""
    key, grid = c["index"], c["grid"]
    assert key.fresh and key.staged, key
    reqs = c["S"] // DRAFT
    lane, wave = c["lane"], uniform(c["wave"])
    plan = [_request(c, r, inputs[r]) for r in range(reqs)]
    starts = [fx.Int32(0)]
    for r in range(reqs):
        starts.append(starts[r] + plan[r][2])
    mine, later = _mine(c, first, wave)
    if key.late_pre:
        # a late workgroup's waves past its early blocks hold no first block: the
        # block the deal gives them first is read after the q/k task, as a later one
        skip = (
            (first >= key.mid) & (first < key.mid + key.late) & (wave >= key.late_pre)
        )
        later = skip.select(mine, later)
        mine = skip.select(starts[reqs], mine)  # past the last task
    if live is not None:
        mine = live.select(mine, starts[reqs])  # past the last task
        if later is not None:
            later = live.select(later, starts[reqs])
    st = {"plan": plan, "starts": starts, "mine": mine, "has": mine < starts[reqs]}
    st["next"] = later
    st["live"] = live
    r, sid, pre, blk = _task(st, mine)
    st.update(r=r, pre=pre, blk=blk, table=_slots(c, sid, blk, lane, st["has"]))
    return st


def issue_keys(c, st):
    """Each wave's first block of ``issue_plan``: its keys from the pool. They wait
    for nothing of this launch (the slots have long arrived), so a workgroup sends
    them out when it has no earlier stage's task left, and the read of a block is
    under way while it waits for the front. For ``run_first``."""
    st["rows"] = _keys_pool(c, st["table"], st["pre"], st["blk"], c["lane"], st["has"])
    return st


def issue_keys_late(c, st, first):
    """``issue_keys``' loads for the ``late`` workgroups alone (``late_pre``): their
    early blocks' keys, which go out before the workgroup's q/k task: it waits for
    the projection then, and the loads are in by the time it runs. The other
    workgroups' lanes read nothing here. Returns the rows (``run_first``'s
    ``st["rows"]`` of a late workgroup)."""
    key = c["index"]
    only = st["has"] & (first >= key.mid) & (first < key.mid + key.late)
    return _keys_pool(c, st["table"], st["pre"], st["blk"], c["lane"], only)


def issue_keys_direct(c, st):
    """``issue_keys`` in the MFMA's layout: 64 loads of 8 bytes a lane in place of 32
    of 16, no LDS between them and the products. For a workgroup that is neither
    ``mid`` nor ``late``: it gets to its scores long before the step's rows, and
    its first block's loads are in by then whichever way they went out. For
    ``run_first``."""
    st["keys"] = _keys_pool_direct(
        c, st["table"], st["pre"], st["blk"], c["lane"], st["has"]
    )
    return st


def _first_words(c, st, lane, tile, direct):
    """The scores of a wave's first block, on the keys it has loaded."""
    qa = _q_rows(c, st["r"], lane)
    if direct:
        keys = _keys_new_direct(c, st["r"], st["pre"], st["blk"], lane, st["keys"])
        return _score_keys(qa, keys, lane, tile, False)
    keys = _keys_new(c, st["r"], st["pre"], st["blk"], lane, st["rows"])
    return _score_keys(qa, keys, lane, tile, True)


@flyc.jit
def run_first(c, st, direct):
    """The score tasks of ``issue_plan``, once the step's index Q and index keys are
    in the launch's buffers, in two parts. The first: each wave's first block, on
    the keys of ``issue_keys`` or (``direct``) of ``issue_keys_direct``. ``run_rest``
    follows. The scores are ``stage_score``'s."""
    lane = c["lane"]
    wave = uniform(c["wave"])
    tile = fx.recast_iter(fx.Int32, c["pool"]) + wave * (16 * TILE_ROW)
    n16 = lane % 16
    if st["has"]:
        words0 = _first_words(c, st, lane, tile, direct)
        if (n16 < 4) & (lane < 32):
            word0 = words0[3]
            for i in range_constexpr(3):
                word0 = (n16 == i).select(words0[i], word0)
            row0 = st["r"] * DRAFT + (lane // 16) * 4 + n16
            store_dev(c["score"].value, row0 * MAX_BLOCKS + st["blk"], [word0])


@flyc.jit
def run_rest(c, st, first):
    """The second part of ``run_first``'s tasks: each wave's later blocks, as
    ``stage_score`` runs them; then the workgroup's flag ``scored[first]``."""
    grid = c["grid"]
    tid, lane = c["tid"], c["lane"]
    wave = uniform(c["wave"])
    tile = fx.recast_iter(fx.Int32, c["pool"]) + wave * (16 * TILE_ROW)
    n16 = lane % 16
    for task in range(_later(st, grid), st["starts"][-1], grid * WAVES):
        r, sid, pre, blk = _task(st, task)
        words = score_block(c, r, sid, pre, blk, lane, tile)
        if (n16 < 4) & (lane < 32):
            word = words[3]
            for i in range_constexpr(3):
                word = (n16 == i).select(words[i], word)
            row = r * DRAFT + (lane // 16) * 4 + n16
            store_dev(c["score"].value, row * MAX_BLOCKS + blk, [word])
    who = tid == 0 if st["live"] is None else st["live"] & (tid == 0)
    flag_after_stores(c, c["scored"], first, who)


def order_key(bits):
    """An fp32's bits as an int32 that orders (signed) as SGLang's top-k key does:
    a NaN as -inf, then the IEEE order with +0.0 above -0.0."""
    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    b = nan.select(fx.Int32(NEG_INF_BITS), bits)
    # a negative float's magnitude bits flipped (an Int32's >> is a logical shift)
    return (b < 0).select(b ^ 0x7FFFFFFF, b)


def key_block(k):
    """The block of a rank key. A block's rank is one int64 (signed compare; unique
    a block): its order in the high dword and ``MAX_BLOCKS - 1 - block`` in the low,
    so the higher score comes first, then the lower block id."""
    return MAX_BLOCKS - 1 - fx.Int32(k & 0xFFFFFFFF)


def _i64(lo, hi):
    return (fx.Int64(hi) << 32) | fx.Int64(fx.Uint32(lo))


def xshfl64(v, off):
    return _i64(xshfl(fx.Int32(v), off), xshfl(fx.Int32(v >> 32), off))


def _lane_i32(v, j):
    """Lane j's v, in every lane."""
    return fx.Int32(rocdl.readlane(T.i32, fx.Int32(v), fx.Int32(j)))


def sort_rounds(k, lane, rounds=(2, 4, 8, 16, 32, 64), width=64):
    """Rounds of the bitonic sort of the wave's 64 rank keys, best first (all six:
    the sort). A round of size s merges runs of s / 2: the run of a lane with
    ``lane & s == 0`` best first, the other worst first (the last round: all best
    first). Equal keys are the empty ones: whichever lane of a pair takes one, both
    hold it. ``width``: the lanes sorted together; with 32 and the rounds up to 32
    the wave's first 32 lanes are sorted and its last 32 by themselves."""
    for s in rounds:
        j = s // 2
        while j >= 1:
            p = xshfl64(k, j)
            desc = (lane & s) == 0 if s < width else lane >= 0
            lower = (lane & j) == 0
            take = (p > k) == (lower == desc)
            k = take.select(p, k)
            j //= 2
    return k


def sort16_asc(k, lane):
    """Bitonic sort of the int32 keys of lanes 0 .. 15, lowest first (a 16-lane row
    sorts by itself: the other rows hold nothing anyone reads)."""
    for s in (2, 4, 8, 16):
        j = s // 2
        while j >= 1:
            p = xshfl(k, j)
            asc = (lane & s) == 0 if s < 16 else lane >= 0
            lower = (lane & j) == 0
            k = (lower == asc).select(fx.min(k, p), fx.max(k, p))
            j //= 2
    return k


def sort64_desc(k, lane):
    """Bitonic sort of the wave's 64 int32, largest first (``sort_rounds``' network
    on plain values)."""
    for s in (2, 4, 8, 16, 32, 64):
        j = s // 2
        while j >= 1:
            p = xshfl(k, j)
            desc = (lane & s) == 0 if s < 64 else lane >= 0
            lower = (lane & j) == 0
            k = (lower == desc).select(fx.max(k, p), fx.min(k, p))
            j //= 2
    return k


def lds_wait():
    """The wave's LDS accesses so far are done: its lanes' writes reach later reads
    (a wave issues LDS operations in order)."""
    rocdl.s_waitcnt(lgkmcnt=0)
    rocdl.sched_barrier(0)


def _slot_key(at, q):
    """The rank key at 2-dword slot ``q`` of the LDS words ``at``."""
    return _i64(fx.ptr_load(at + 2 * q), fx.ptr_load(at + 2 * q + 1))


@flyc.jit
def pick_row(c, row, n, lane, wave, slots, merge):
    """Row ``row``, which sees ``n`` > TOPK blocks (its workgroup): its top TOPK
    blocks -> ``topk``.

    Wave w takes the row's units w, w + WAVES, ...; of a unit lane l holds blocks
    ``4 l .. + 4``. The unit's threshold is on the order alone: the TOPK-th best of
    the 64 lanes' best orders (a sort of 64 int32), so that TOPK of the unit's keys
    reach it (with fewer than TOPK lanes that hold a block the threshold is none's
    and every key is kept), and at least the order of the wave's running TOPK-th
    key. Neighbouring blocks score alike and a lane's four are neighbours: the keys
    that reach the threshold lie in TOPK lanes, 64 at most (more reach it only
    among equal bests). They are packed into LDS ``slots`` and sorted with the
    running top TOPK, 48 at a time (the wave's first unit: its first 64 in one
    sort); a sort that takes at most TOPK new keys is of the wave's first 32 lanes.
    With more than a unit the waves' top TOPKs meet in LDS ``merge``, an odd wave's
    reversed, and wave 0 merges them: two rounds of the sort a four waves, one more
    for the two results. Wave 0 then sorts the TOPK block ids ascending."""
    at0 = row * MAX_BLOCKS
    none = fx.Int64(I64_MIN)
    units = (n + (UNIT - 1)) >> 8
    run = none  # lanes below TOPK: the wave's running top-k, best first
    for u in range(wave, units, WAVES):
        blk = u * UNIT + 4 * lane
        w4 = load_dev(c["score"].value, at0 + blk, 4)
        orders = []
        for e in range_constexpr(4):
            # SGLang's forced score for the row's last block, whatever its keys are
            o = (blk + e == n - 1).select(
                fx.Int32(FORCED_BITS), order_key(fx.Int32(w4[e]))
            )
            orders.append((blk + e < n).select(o, fx.Int32(I32_MIN)))
        t = fx.max(fx.max(orders[0], orders[1]), fx.max(orders[2], orders[3]))
        # the TOPK-th best of the lanes' bests: TOPK lanes' bests reach it, so no key
        # below it is among the row's best TOPK
        t = _lane_i32(sort64_desc(t, lane), TOPK - 1)
        thr = fx.max(t, _lane_i32(fx.Int32(run >> 32), TOPK - 1))
        # pack the keys that reach it, in (e, lane) order
        base = fx.Int32(0)
        for e in range_constexpr(4):
            keep = (orders[e] >= thr) & (orders[e] != fx.Int32(I32_MIN))
            bal = ballot(keep)
            at = base + lanes_below(bal, lane)
            if keep:
                fx.ptr_store(fx.Int32(MAX_BLOCKS - 1) - (blk + e), slots + 2 * at)
                fx.ptr_store(orders[e], slots + 2 * at + 1)
            base = base + popcount(bal)
        lds_wait()
        first = u == wave
        if first:
            # nothing to keep yet: the first TOPK packed keys stand in for the run
            # (unsorted: the sort that follows is a whole one, and always runs)
            run = ((lane < TOPK) & (lane < base)).select(
                _slot_key(slots, fx.min(lane, fx.Int32(TOPK - 1))), none
            )
        start = first.select(fx.Int32(TOPK), fx.Int32(0))
        end = first.select(fx.max(base, fx.Int32(TOPK + 1)), base)
        for b0 in range(start, end, 64 - TOPK):
            q = b0 + lane - TOPK
            inb = (lane >= TOPK) & (q < base)
            qk = _slot_key(slots, fx.max(fx.min(q, base - 1), 0))
            mix = (lane < TOPK).select(run, inb.select(qk, none))
            # at most TOPK new keys (the usual case with this threshold): they and
            # the run are in the first 32 lanes, and five rounds sort those
            if base - b0 <= TOPK:
                run = sort_rounds(mix, lane, (2, 4, 8, 16, 32), 32)
            else:
                run = sort_rounds(mix, lane)
        lds_wait()
    if units > 1:
        if lane < TOPK:
            i = wave * TOPK + ((wave & 1) == 1).select(TOPK - 1 - lane, lane)
            fx.ptr_store(fx.Int32(run), merge + 2 * i)
            fx.ptr_store(fx.Int32(run >> 32), merge + 2 * i + 1)
        cta_sync()
        if wave == 0:
            run = sort_rounds(_slot_key(merge, lane), lane, (32, 64))
            if units > 4:
                b = sort_rounds(_slot_key(merge, 64 + lane), lane, (32, 64))
                # its top-k reversed onto lanes TOPK .. 2 TOPK - 1
                src = (fx.Int32(2 * TOPK - 1) - lane) & 63
                b = _i64(
                    lane_gather(fx.Int32(b), src), lane_gather(fx.Int32(b >> 32), src)
                )
                both = (lane < TOPK).select(run, (lane < 2 * TOPK).select(b, none))
                run = sort_rounds(both, lane, (32,))
    if wave == 0:
        # ascending block order, -1 last
        key = ((lane < TOPK) & (run != none)).select(
            key_block(run), fx.Int32(MAX_BLOCKS)
        )
        key = sort16_asc(key, lane)
        if lane < TOPK:
            bo.buffer_store(
                (key == MAX_BLOCKS).select(fx.Int32(-1), key),
                rsrc(c["args"]["topk"]),
                row * TOPK + lane,
            )


@flyc.jit
def stage_select(c, row):
    """Row ``row``'s blocks -> ``topk``; a row that sees more than TOPK blocks once
    every workgroup of the launch published that it scored (``scored``)."""
    grid = c["grid"]
    tid, lane = c["tid"], c["lane"]
    wave = uniform(c["wave"])
    _, p, _ = _request(c, row // DRAFT)
    n = (p + row % DRAFT + BLOCK) >> 7  # ceil((prefix + row + 1) / BLOCK)
    if n <= TOPK:
        if tid < TOPK:
            bo.buffer_store(
                (tid < n).select(tid, fx.Int32(-1)),
                rsrc(c["args"]["topk"]),
                row * TOPK + tid,
            )
    else:
        if tid < grid:
            c["mb"].poll([(c["scored"], tid, 1)])
            c["mb"].acquire(Space.SCRATCH)
        cta_sync()
        pool = fx.recast_iter(fx.Int32, c["pool"])
        pick_row(
            c, row, n, lane, wave, pool + wave * SLOT_WORDS, pool + WAVES * SLOT_WORDS
        )


def build_index(key: IndexBuild):
    """``launch(idx_q, idx_k, r2t, seq_lens, req_pool_indices, topk, scratch, step,
    r2t_rows, r2t_cols, idx_k_stride, slots, layer, stream)``: the indexer as a
    launch of its own.

    ``idx_q``: index Q, bf16 ``[rows, HEAD]``. ``idx_k``: the layer's index-K pool,
    bf16, slot ``s`` at dword ``s idx_k_stride``, ``slots`` slots, within 2 GiB (a
    slot's byte offset is 32 bits, and a masked lane's, 0x7FFFFFFF, has to lie past
    the pool). ``r2t``: SGLang's slot table, int32 ``[r2t_rows, r2t_cols]``, of any
    size (a request's row is addressed in 64 bits). ``seq_lens`` /
    ``req_pool_indices``: int64 a request, its committed prefix length (the verify
    rows come after it) and its slot table row. ``topk``: int32 ``[rows, TOPK]``. ``scratch``:
    ``scratch_bytes(key)``. ``step``: the guard block (``common.guard``), word 0 the
    step counter the host moves on once a step; ``layer``: which of the step's
    launches this is (below ``LAYER_SLOTS``). The launch addresses every buffer by
    the numbers it is told: ``check_launch`` holds the tensors to them first."""
    assert arch.GFX942, arch.ARCH
    assert not key.fresh, "the launch of its own reads the pool: no stage wrote it"
    grid = key.grid
    arch.check_lds(4 * lds_words(key))
    keyed = key_tuple(key, SOURCES)
    layout = scratch_layout(key)

    @fx.struct
    class Lds:
        pool: fx.Array[fx.Float32, lds_words(key), 16]

    @flyc.kernel(name=kernel_name(key), known_block_size=[THREADS, 1, 1])
    def kindex(
        idx_q: Int64,
        idx_k: Int64,
        r2t: Int64,
        seq_lens: Int64,
        req_pool_indices: Int64,
        topk: Int64,
        scratch: Int64,
        step: Int64,
        r2t_rows: Int32,
        r2t_cols: Int32,
        idx_k_stride: Int32,
        slots: Int32,
        layer: Int32,
    ):
        _ = keyed
        with guard.scope(guard.Guard(step, stop=key.stop)):
            bid, tid = fx.block_idx.x, fx.thread_idx.x
            lds = fx.SharedAllocator().allocate(Lds).peek()
            step_value = uniform(ld_i32(step, 0))
            c = {
                "index": key,
                "S": key.rows,
                "grid": grid,
                "tid": tid,
                "lane": tid % 64,
                "wave": tid // 64,
                "mb": Mailbox(step_value * LAYER_SLOTS + layer + 1),
                "pool": lds.pool.ptr,
                "args": {
                    "idx_q": idx_q,
                    "idx_k": idx_k,
                    "r2t": r2t,
                    "seq_lens": seq_lens,
                    "req_pool_indices": req_pool_indices,
                    "topk": topk,
                    "r2t_rows": r2t_rows,
                    "r2t_cols": r2t_cols,
                    "idx_k_stride": idx_k_stride,
                    "slots": slots,
                },
            }
            for region, (off, _) in layout.items():
                c[region] = sreg(scratch, off, region)
            stage_score(c, bid)
            if bid < key.rows:
                stage_select(c, bid)

    @flyc.jit
    def launch(
        idx_q: Int64,
        idx_k: Int64,
        r2t: Int64,
        seq_lens: Int64,
        req_pool_indices: Int64,
        topk: Int64,
        scratch: Int64,
        step: Int64,
        r2t_rows: Int32,
        r2t_cols: Int32,
        idx_k_stride: Int32,
        slots: Int32,
        layer: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kindex(
            idx_q,
            idx_k,
            r2t,
            seq_lens,
            req_pool_indices,
            topk,
            scratch,
            step,
            r2t_rows,
            r2t_cols,
            idx_k_stride,
            slots,
            layer,
        ).launch(grid=(grid,), block=(THREADS,), stream=stream)

    return launch
