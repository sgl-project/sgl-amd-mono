# SPDX-License-Identifier: Apache-2.0
# Adapted from sgl-project/sgl-amd-mono#138 at 4985c78 (sgl_amd_mono/minimax_m31/sparse.py),
# which is not merged: the file layout follows it; the kernel is written anew.
"""MiniMax-M3.1 verify sparse attention on gfx942 (MI300X), TP4: a verify step's Q and
every row's selected blocks to the attention output, over SGLang's bf16 K / V pool.
The output is SGLang's, bit for bit.

SGLang runs it as two Triton kernels. ``_gqa_share_sparse_decode_kernel``: a program
takes a row's ``Geo.size`` consecutive entries of its selection (its split follows
the step's rows: ``Geo.chunks`` programs a row) and runs an online softmax over
their blocks, the 16 heads together; its part is rounded to bf16.
``_merge_topk_attn_out_kernel``: a row's parts, weighted by their log sums. The
order of every sum, and where a product is fused into the sum, are those of the code
Triton and LLVM make of the two kernels for this target, and are kept:

    block  (a row's block, 128 keys; h a head, n a key, d a dim)
           dot[h][n]   8 K 16 bf16 MFMAs chained from zero, the dims ``16 c ..`` a
                       chunk in order
           qk          fma(SCALE, dot, 0 or -Inf for a key past the row's length)
           m'          max(m, the block's largest qk)
           p           exp(qk - m')
           l           the sum of p: of the keys ``16 t + 4 g + r`` first r = 0 and
                       2 (and r = 1 and 3), then the tiles t pairwise (a balanced
                       tree), the two trees added, then (g0 + g2) + (g1 + g3)
           pv[h][d]    8 K 16 MFMAs chained from zero over the keys in order, P one
                       bf16
           acc         fma(acc, exp(m - m'), pv)
           lse         m' + log(exp(lse - m') + l);  m = m'
    part   bf16(acc exp(m - lse)) and lse, after the program's last block
    merge  (a row's head) M the largest lse; w = exp(lse - M); t = w / sum w, the sum
           a butterfly over the parts (xor C / 2, .., 1), the division IEEE's; the
           parts added in the pairs LLVM left: ``_pairs``; bf16.

exp and log are LLVM's expansions on the hardware's exp2 and log2 (``_exp``,
``_log``), which do not round to nearest: no other instruction gives their bits.

A compute unit reads K and V no faster than some 13 GB/s, so the work is spread: a
workgroup takes one program (a row's one or two blocks), and its eight waves share a
block: a wave reads K and V of 16 of its keys (a tile t), and an eighth of the row's Q
into LDS (every wave scores against all of Q). The waves' maxima, the pair sums of p,
P and V transposed (its rows turned so that a store's lanes do not share an LDS bank)
meet in LDS; then a wave takes 16 of the D dims of pv. The merge is a task a (row,
head), or two heads where that would give a workgroup two merges, a thread a (head,
dim).

A row's result depends on its own Q, selection and length, its request's keys and
the split, which is the step's row count's: the same bits wherever the row stands
among steps of 8 and 16 rows, and among those of 24 and 32.
What is not a number is what the same operations make of it in SGLang's kernels: a
key the row does not see is read as zeros, as SGLang's masked loads read it.

The stages take the layer launch's context ``c`` (``gfx942/layer.py``): ``c["mb"]``
the launch's mailbox, ``c["args"]`` its arguments by name, ``c["grid"]`` its
workgroups, ``c["sparse"]`` the build and ``c["geo"]`` its ``Geo``, the scratch
regions of ``scratch_layout`` and ``c["tile"]``, ``lds_words`` words of LDS.
``build_sparse`` is the two stages as a launch of their own.
"""

import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import arith as farith
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import arch, guard
from sgl_amd_mono.common.ops import (
    CM_DEV,
    ballot,
    hw_exp2,
    lane_gather,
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

from ..fp8 import lanes_key, quant_lanes, row_place, rows_written
from ..sync import LAG_SPARSE, Mailbox, Space, cta_sync, lag, lagging, sreg

SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)


def _f32(bits: int) -> float:
    """The fp32 of these bits."""
    return struct.unpack("<f", struct.pack("<I", bits))[0]


D = 128  # head dim
HQ = 16  # query heads a rank (TP4), one KV head
RPR = 8  # verify rows a request
TOPK = 16  # blocks a row selects at most
SEG = 128  # keys of a block
TILE = 16  # keys of a tile of a block: a wave's
KV_DWORDS = D // 2  # a key's K or V row
INF = float("inf")
SGLANG_GRID = 256  # the programs SGLang's attention kernel aims at (its TARGET_GRID)
SCALE = _f32(0x3DB504F3)  # SGLang's sm_scale x k_scale: fp32(D ** -0.5) x 1.0
LOG2E = _f32(0x3FB8AA3B)
# ln 2 in the two terms of LLVM's log
LN2_HI = _f32(0x3F317217)
LN2_LO = _f32(0x3377D1CF)
# a launch's tag is step * LAYER_SLOTS + layer + 1 (as the indexer's)
LAYER_SLOTS = 64
assert THREADS == WAVES * 64 and D == WAVES * 16 and SEG == WAVES * TILE


class SparseBuild(msgspec.Struct, frozen=True):
    """One width of the sparse attention; every field is a scalar of the JIT cache
    key."""

    rows: int  # requests x RPR
    grid: int = BLOCKS  # the launch's workgroups
    # False: a failed wait leaves its error words and the launch runs on (tests)
    stop: bool = True

    def __post_init__(self):
        assert self.rows % RPR == 0 and 1 <= self.rows // RPR <= 4, self


class Geo:
    """What follows from a build: SGLang's split, the tasks, the LDS."""

    def __init__(self, key: SparseBuild):
        # SGLang's programs a row (its NUM_TOPK_CHUNKS: the largest power of two
        # the grid it aims at leaves a row) and the entries of the selection a
        # program takes. SGLang's deterministic inference fixes the split instead
        self.chunks = 1 << (min(TOPK, SGLANG_GRID // key.rows).bit_length() - 1)
        self.size = TOPK // self.chunks
        self.block_tasks = key.rows * self.chunks  # a task a program
        # heads a merge task: one while that leaves a workgroup a merge, else two
        self.mh = 1 if key.rows * HQ <= key.grid else 2
        self.merge_tasks = key.rows * HQ // self.mh
        # block tasks a workgroup, one after the other
        self.depth = -(-self.block_tasks // key.grid)
        # LDS, 4-byte words. A row of V transposed (a dim) or of P (a head): 2 words
        # a 4-key group, and 16 bytes more so that the rows' equal offsets fall on
        # different banks
        self.kg = SEG // 4
        self.row = 2 * self.kg + 4
        self.vt = 0  # V transposed: [D][kg][2]
        self.ph = self.vt + D * self.row  # P as bf16: [HQ][kg][2]
        self.redm = self.ph + HQ * self.row  # f32 [wave][HQ]: the waves' maxima
        # f32 [g][HQ][wave][2]: a tile's two pair sums of p, a word more a row for
        # the banks
        self.sums = self.redm + WAVES * HQ
        self.srow = 2 * WAVES + 1
        self.qrow = D // 2 + 4  # a head's row of Q, 16 bytes off the banks
        self.q = self.sums + 64 * self.srow  # Q of the task's row: [HQ][qrow]
        self.lds_words = self.q + HQ * self.qrow


def kernel_name(key: SparseBuild) -> str:
    name = f"minimax_m31_gfx942_sparse_s{key.rows}_g{key.grid}"
    if not key.stop:
        name += "_nostop"
    return name


def lds_words(key: SparseBuild) -> int:
    """The stages' LDS in 4-byte words."""
    return Geo(key).lds_words


def scratch_layout(key: SparseBuild) -> dict[str, tuple[int, int]]:
    """Region -> (byte offset, bytes) of the stages' scratch, a part a block task.

    sflag  [part]                     the part is stored (tagged pairs)
    sml    f32 [part][HQ]             the part's log sum of a head
    spart  bf16 [part][HQ][D]         the part's output of a head
    """
    parts = Geo(key).block_tasks
    out = pair_layout([("sflag", parts)], align=256)
    off = -(-max(o + n for o, n in out.values()) // 256) * 256
    data = [("sml", parts * HQ * 4), ("spart", parts * HQ * D * 2)]
    for name, nbytes in data:
        out[name] = (off, nbytes)
        off += -(-nbytes // 256) * 256
    return out


def scratch_bytes(key: SparseBuild) -> int:
    return max(o + n for o, n in scratch_layout(key).values())


# A pool is read through a buffer: a slot's byte offset is 32 bits, and a masked
# lane's (AITER's ``buffer_load`` gives it 0x7FFFFFFF) has to lie past the pool for
# the lane to read zeros without a memory request.
POOL_BYTES_MAX = 0x7FFFFFFF


def size_reasons(r2t_rows: int, r2t_cols: int, slots: int) -> list[str]:
    """Why the sparse attention does not address a slot table of int32 ``[r2t_rows,
    r2t_cols]`` or K and V pools of ``slots`` slots (the numbers a launch is told);
    empty where it does."""
    reasons = []
    if r2t_rows < 1 or r2t_cols < RPR:
        reasons.append(
            f"a slot table of {r2t_rows} x {r2t_cols} holds no request's verify rows"
        )
    if r2t_cols * 4 > POOL_BYTES_MAX:
        reasons.append(
            f"a slot table row of {r2t_cols * 4} bytes is past the {POOL_BYTES_MAX} "
            f"that a position's 32-bit offset addresses"
        )
    pool = slots * D * 2
    if slots < 1:
        reasons.append(f"K and V pools of {slots} slots hold no key")
    elif pool > POOL_BYTES_MAX:
        reasons.append(
            f"a K or V pool of {pool} bytes is past the {POOL_BYTES_MAX} that a "
            f"slot's 32-bit offset and a masked read address"
        )
    return reasons


def launch_bytes(
    key: SparseBuild, r2t_rows: int, r2t_cols: int, slots: int
) -> dict[str, int]:
    """The bytes a launch of ``key`` reads or writes of each buffer it is given, by
    the launch's argument names, when it is told these table and pool sizes. A
    launch addresses its buffers by these numbers, not by the tensors' shapes: the
    host holds every tensor to them before it launches (``check_launch``)."""
    reqs = key.rows // RPR
    return {
        "q": key.rows * HQ * D * 2,
        "k_cache": slots * D * 2,
        "v_cache": slots * D * 2,
        "topk": key.rows * TOPK * 4,
        "out": key.rows * HQ * D * 2,
        "r2t": r2t_rows * r2t_cols * 4,
        "seq_lens": reqs * 8,
        "req_pool_indices": reqs * 8,
        "scratch": scratch_bytes(key),
        "step": guard.GUARD_WORDS * 4,
    }


def check_launch(
    key: SparseBuild,
    have: dict[str, int],
    r2t_rows: int,
    r2t_cols: int,
    slots: int,
    layer: int = 0,
) -> None:
    """Raise ValueError unless a launch of ``key`` that is told these sizes and
    ``layer`` stays inside its buffers. ``have``: the bytes each of them holds, by
    the launch's argument names (``launch_bytes``)."""
    name = kernel_name(key)
    reasons = size_reasons(r2t_rows, r2t_cols, slots)
    if not 0 <= layer < LAYER_SLOTS:
        reasons.append(f"layer {layer} is not one of a step's {LAYER_SLOTS} launches")
    if reasons:
        raise ValueError(f"{name}: " + "; ".join(reasons))
    need = launch_bytes(key, r2t_rows, r2t_cols, slots)
    for arg, nbytes in need.items():
        if arg not in have:
            raise ValueError(f"{name}: no size given for {arg}")
        if have[arg] < nbytes:
            raise ValueError(
                f"{name} reads {nbytes} bytes of {arg}, which holds {have[arg]}"
            )


# ---------------------------------------------------------------- access
def _ld(addr, i, n=1, dtype=fx.Int32, cm=0, nbytes=None, mask=None):
    """``n`` (1, 2, 4) elements of ``dtype`` at element ``i`` of the wave-uniform
    address ``addr``; with ``mask`` (and ``nbytes`` bounding the buffer) a lane whose
    mask is false reads zeros without a memory request."""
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


def _half(word, hi: int):
    """The low or the high bf16 of a dword, in bits 0 .. 15."""
    return (word >> 16) & 0xFFFF if hi else word & 0xFFFF


def _zeros4():
    return fx.Vector.from_elements([fx.Float32(0.0)] * 4, fx.Float32)


def _mfma16(a, b, acc):
    """acc + the 16x16x16 bf16 product: a, b = 2 dwords a lane (4 bf16: lane % 16 = M
    or N, K 4 (lane // 16) .. + 4), acc = 4 fp32 a lane (M 4 (lane // 16) .. + 4 of
    N lane % 16)."""
    a16 = fx.Vector(a).bitcast(fx.Int16)
    b16 = fx.Vector(b).bitcast(fx.Int16)
    return fx.Vector(
        fx.rocdl.mfma_f32_16x16x16bf16_1k(T.vec(4, T.f32), [a16, b16, acc, 0, 0, 0])
    )


def _vt_row(dim):
    """The row of V transposed that holds dim ``dim``: the dims of an 8 turned by
    the 8's number. A store's 16 lanes write dims 8 apart and a read's 16 lanes
    consecutive dims: either way the rows then fall on different LDS banks (with
    the dims in order the 16 lanes of a store would share one)."""
    return (dim & ~7) + ((dim + (dim >> 3)) & 7)


def _pair(lds, at):
    """The 2 dwords at word ``at`` of the LDS."""
    return fx.Vector(
        fx.ptr_load(lds + at, result_type=fx.Vector.make_type(2, fx.Int32))
    )


def _lane_f32(v, j: int):
    """Lane j's f32 v, in every lane."""
    return fx.Int32(rocdl.readlane(T.i32, v.bitcast(fx.Int32), fx.Int32(j))).bitcast(
        fx.Float32
    )


# ---------------------------------------------------------------- SGLang's arithmetic
def _fmax(a, b):
    """The larger of two f32, a NaN passed over: Triton's ``tl.max`` (fx.max hands a
    NaN on)."""
    return fx.Float32(farith.maxnumf(a, b))


def _fma(a, b, c):
    """a b + c, rounded once."""
    return fx.Float32(fmath.fma(fx.Float32(a), fx.Float32(b), fx.Float32(c)))


def _exp(x, fused: bool):
    """Triton's ``tl.exp`` as LLVM expands it: the hardware's exp2 of x log2(e); a
    product below -126 is lifted by 64 and the result taken down again (it keeps a
    subnormal result). ``fused``: the product is fused into the lift's add, as LLVM
    does for the scalars (the maxima and log sums); a vector's (P) is not."""
    k = fx.Float32(LOG2E)
    prod = x * k
    low = prod < fx.Float32(-126.0)
    lift = low.select(fx.Float32(64.0), fx.Float32(0.0))
    arg = _fma(x, k, lift) if fused else prod + lift
    return hw_exp2(arg) * low.select(fx.Float32(2.0**-64), fx.Float32(1.0))


def _log(x):
    """Triton's ``tl.log`` as LLVM expands it, for x not subnormal: the hardware's
    log2 times ln 2 in two terms."""
    y = fx.Float32(rocdl.log(T.f32, fx.Float32(x).ir_value()))
    hi, lo = fx.Float32(LN2_HI), fx.Float32(LN2_LO)
    t = _fma(y, hi, -(y * hi))
    t = _fma(y, lo, t)
    t = _fma(y, hi, t)
    return (fx.Float32(fmath.absf(y)) < fx.Float32(INF)).select(t, y)


def _bf16(v):
    """An f32 as bf16 bits (0 .. 15), to nearest even, a NaN 0x7FFF: Triton's cast."""
    b = v.bitcast(fx.Int32)
    r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF
    return ((b & 0x7FFFFFFF) > 0x7F800000).select(fx.Int32(0x7FFF), r)


def _tree8(v):
    return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]))


def _pairs(chunks: int, t, o):
    """A (head, dim) of a row from its parts' weights ``t`` and outputs ``o``, as
    SGLang's merge adds them: a part's product t o is rounded where it is the
    addend of its partner's fused t o + (.), then (R0 + R2) + (R1 + R3)."""
    if chunks == 16:
        r = [
            _fma(t[4 * k + 2], o[4 * k + 2], t[4 * k] * o[4 * k])
            + _fma(t[4 * k + 3], o[4 * k + 3], t[4 * k + 1] * o[4 * k + 1])
            for k in range(4)
        ]
    else:
        assert chunks == 8, chunks
        r = [_fma(t[2 * k + 1], o[2 * k + 1], t[2 * k] * o[2 * k]) for k in range(4)]
    return (r[0] + r[2]) + (r[1] + r[3])


# ---------------------------------------------------------------- block
def _issue_head(c, task):
    """Block task ``task`` = row x chunks + program: the loads of its block ids, of
    its request's inputs (int64 each: the low dwords) and of the wave's part of its
    row's Q (wave w: heads 2 w and 2 w + 1, 8 bytes a lane)."""
    a, geo = c["args"], c["geo"]
    lane, wave = c["lane"], uniform(c["wave"])
    # a workgroup's later task may be past the last: it reads the last one's
    exists = task < geo.block_tasks
    task = fx.min(task, fx.Int32(geo.block_tasks - 1))
    row = task // geo.chunks
    entry = (task % geo.chunks) * geo.size
    return {
        "part": task,
        "exists": exists,
        "row": row,
        "q": _ld(
            a["q"],
            (row * HQ + 2 * wave + lane // 32) * KV_DWORDS + 2 * (lane % 32),
            2,
        ),
        "blk_v": [_ld(a["topk"], row * TOPK + entry + j) for j in range(geo.size)],
        "seq_v": _ld(a["seq_lens"], (row // RPR) * 2),
        "rpi_v": _ld(a["req_pool_indices"], (row // RPR) * 2),
    }


def _slot(c, table, pos):
    """The slot of position ``pos`` of the request whose slot table row is at
    ``table``; a position or a slot outside the tables reads inside them."""
    a = c["args"]
    s = _ld(table, fx.min(fx.max(pos, fx.Int32(0)), a["r2t_cols"] - 1))
    return fx.min(fx.max(s, fx.Int32(0)), a["slots"] - 1)


def _issue_data(c, st, j: int):
    """The loads of K and V of the task's ``j``-th block. Lane l = (g, x) = (l // 16,
    l % 16) of wave w reads, of the wave's tile (keys ``16 w ..`` of the block):
      K   key x, its dims ``16 c + 4 g .. + 4`` of chunk c: the MFMA's A
      V   keys ``4 g .. + 4``, bytes ``16 x .. + 16`` of each row
    The keys' slots come in one load, the slot of the tile's key ``l % 16`` a lane.
    A key the row does not see is not read: it is zeros, as in SGLang's kernel."""
    a = c["args"]
    lane, wave = c["lane"], uniform(c["wave"])
    g, x = lane // 16, lane % 16
    blk = st["exists"].select(uniform(st["blk_v"][j]), fx.Int32(-1))
    # an input outside the slot table (a padded or stale request) reads inside it
    prefix = fx.min(fx.max(uniform(st["seq_v"]), fx.Int32(0)), a["r2t_cols"] - RPR)
    rpi = fx.min(fx.max(uniform(st["rpi_v"]), fx.Int32(0)), a["r2t_rows"] - 1)
    table = a["r2t"] + fx.Int64(rpi) * fx.Int64(a["r2t_cols"]) * fx.Int64(4)
    seq = prefix + st["row"] % RPR + 1  # the row's length
    pos0 = blk * SEG + wave * TILE  # the position of the tile's first key
    live = blk >= 0
    pool = fx.Int64(a["slots"]) * fx.Int64(4 * KV_DWORDS)  # a pool's bytes

    slots = _slot(c, table, pos0 + x)
    kok = live & (pos0 + x < seq)
    kat = slots * KV_DWORDS + 2 * g
    kv = [_ld(a["k_cache"], kat + 8 * ch, 2, mask=kok, nbytes=pool) for ch in range(8)]
    vw, seen = [], []
    for jj in range(4):
        ok = live & (pos0 + 4 * g + jj < seq)
        slot = lane_gather(slots, 4 * g + jj)
        vw.append(_ld(a["v_cache"], slot * KV_DWORDS + 4 * x, 4, mask=ok, nbytes=pool))
        seen.append(ok)
    return {"blk": blk, "kv": kv, "vw": vw, "seen": seen}


@flyc.jit
def _run_task(c, st, blocks):
    """A block task whose loads are out (``_issue_data``): SGLang's program over its
    blocks, its part and its flag. Nothing for a program without a block."""
    geo = c["geo"]
    tid, lane = c["tid"], c["lane"]
    wave = uniform(c["wave"])
    lds = c["tile"]
    redm = fx.recast_iter(fx.Float32, lds) + geo.redm
    sums = fx.recast_iter(fx.Float32, lds) + geo.sums
    g, x = lane // 16, lane % 16
    part = st["part"]
    # of head x: the running maximum and log sum; O of the wave's dims 4 g .. + 4
    m = fx.Float32(-INF)
    lse = fx.Float32(-INF)
    o0 = fx.Float32(0.0)
    o1 = fx.Float32(0.0)
    o2 = fx.Float32(0.0)
    o3 = fx.Float32(0.0)
    late = lagging(c, LAG_SPARSE)  # tests: a build whose last wave reads late
    for j in range_constexpr(geo.size):
        if blocks[j]["blk"] >= 0:
            if const_expr(j > 0 and late < 2):
                # the block before reads V transposed after its last barrier, and this
                # one stores its own before its first: every wave is past those reads
                gpu.barrier()
            # scores: C element i of lane (g, x) is the tile's key 4 g + i against
            # head x; as the B operand the lane holds head x's dims 16 ch + 4 g ..
            qat = geo.q + x * geo.qrow + 2 * g
            dot = _zeros4()
            for ch in range_constexpr(8):
                dot = _mfma16(blocks[j]["kv"][ch], _pair(lds, qat + 8 * ch), dot)
            qk = [
                _fma(
                    fx.Float32(SCALE),
                    dot[i],
                    blocks[j]["seen"][i].select(fx.Float32(0.0), fx.Float32(-INF)),
                )
                for i in range(4)
            ]
            top = _fmax(_fmax(qk[0], qk[1]), _fmax(qk[2], qk[3]))
            top = _fmax(top, xshfl(top, 16))
            top = _fmax(top, xshfl(top, 32))
            if g == 0:
                fx.ptr_store(top, redm + (wave * HQ + x))
            # V transposed: row = dim, a 2-dword group = 4 keys
            for xx in range_constexpr(8):
                h4 = [_half(blocks[j]["vw"][jj][xx // 2], xx % 2) for jj in range(4)]
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [h4[0] | (h4[1] << 16), h4[2] | (h4[3] << 16)], fx.Int32
                    ),
                    lds + (geo.vt + _vt_row(8 * x + xx) * geo.row + 2 * (4 * wave + g)),
                )
            gpu.barrier()

            # the block's largest score of head x, and the running maximum
            big = fx.ptr_load(redm + x)
            for w in range_constexpr(1, WAVES):
                big = _fmax(big, fx.ptr_load(redm + (w * HQ + x)))
            m2 = _fmax(m, big)
            p = [_exp(qk[i] - m2, False) for i in range(4)]
            # the tile's pair sums of head x's p of the keys 4 g + (0, 2) and (1, 3)
            fx.ptr_store(
                fx.Vector.from_elements([p[0] + p[2], p[1] + p[3]], fx.Float32),
                sums + ((g * 16 + x) * geo.srow + 2 * wave),
            )
            pb = [_bf16(p[i]) for i in range(4)]
            fx.ptr_store(
                fx.Vector.from_elements(
                    [pb[0] | (pb[1] << 16), pb[2] | (pb[3] << 16)], fx.Int32
                ),
                lds + (geo.ph + x * geo.row + 2 * (4 * wave + g)),
            )
            gpu.barrier()
            # tests: of a block with one after it the last wave reads late, while the
            # others go on to the next block's stores
            if const_expr(late > 0 and j + 1 < geo.size):  # noqa: SIM102
                if wave == WAVES - 1:
                    lag()

            # pv: C element i of lane (g, x) is dim 16 wave + 4 g + i of head x; as
            # the A operand the lane's row is dim 16 wave + x
            vrow = geo.vt + _vt_row(16 * wave + x) * geo.row
            pv = _zeros4()
            for ck in range_constexpr(SEG // 16):
                pv = _mfma16(
                    _pair(lds, vrow + 2 * (4 * ck + g)),
                    _pair(lds, geo.ph + x * geo.row + 2 * (4 * ck + g)),
                    pv,
                )
            # l of head x: the tiles' pair sums of this lane's keys as two trees,
            # then the four lane groups
            quads = [
                fx.Vector(
                    fx.ptr_load(
                        sums + ((g * 16 + x) * geo.srow + 4 * qd),
                        result_type=fx.Vector.make_type(4, fx.Float32),
                    )
                )
                for qd in range(4)
            ]
            even = _tree8([quads[t // 2][2 * (t % 2)] for t in range(WAVES)])
            odd = _tree8([quads[t // 2][2 * (t % 2) + 1] for t in range(WAVES)])
            lsum = even + odd
            lsum = lsum + xshfl(lsum, 32)
            lsum = lsum + xshfl(lsum, 16)

            keep = _exp(m - m2, True)
            o0 = _fma(o0, keep, pv[0])
            o1 = _fma(o1, keep, pv[1])
            o2 = _fma(o2, keep, pv[2])
            o3 = _fma(o3, keep, pv[3])
            lse = m2 + _log(_exp(lse - m2, True) + lsum)
            m = m2
    if blocks[0]["blk"] >= 0:
        norm = (lse > fx.Float32(-INF)).select(_exp(m - lse, True), fx.Float32(0.0))
        ob = [_bf16(v * norm) for v in (o0, o1, o2, o3)]
        _st(
            c["spart"].value,
            (part * HQ + x) * (D // 2) + 8 * wave + 2 * g,
            fx.Vector.from_elements(
                [ob[0] | (ob[1] << 16), ob[2] | (ob[3] << 16)], fx.Int32
            ),
            cm=CM_DEV,
        )
        _st(
            c["sml"].value,
            part * HQ + x,
            lse,
            cm=CM_DEV,
            mask=tid < HQ,
            nbytes=c["sml_bytes"],
        )
        cta_sync(drain=True)
        if tid == 0:
            c["mb"].publish(c["sflag"], part, fx.Int32(1))


def issue_blocks(c, first):
    """The first loads of the block tasks of the workgroup that is ``first`` among
    the stage's (tasks ``first``, ``first + grid``, ...), for ``run_blocks``: they
    wait for nothing, so a launch sends them out with its own first loads."""
    return [_issue_head(c, first + i * c["grid"]) for i in range(c["geo"].depth)]


def run_blocks(c, sts):
    """The block tasks of ``issue_blocks``, one after the other: the waves' parts of
    the row's Q meet in LDS, the loads of the task's blocks go out together, then
    its blocks run in turn, each on what has arrived by then."""
    geo, lane, wave = c["geo"], c["lane"], uniform(c["wave"])
    for st in sts:
        # left alone, LLVM's scheduler moves a load down to its first use, behind
        # the wait of the one before it
        rocdl.sched_barrier(0)
        at = (2 * wave + lane // 32) * geo.qrow + 2 * (lane % 32)
        fx.ptr_store(st["q"], c["tile"] + (geo.q + at))
        # a barrier waits for a wave's loads: this one only for the first ones,
        # which the task waits for anyway
        gpu.barrier()
        blocks = [_issue_data(c, st, j) for j in range(geo.size)]
        rocdl.sched_barrier(0)
        _run_task(c, st, blocks)


def stage_blocks(c, first):
    """The workgroup's block tasks (``issue_blocks``, ``run_blocks``)."""
    run_blocks(c, issue_blocks(c, first))


# ---------------------------------------------------------------- merge
@flyc.jit
def stage_merge(c, task, out_cm=0, quant=None):
    """Merge task ``task`` = (row x HQ + head) / ``mh``: the row's attention output
    of ``mh`` heads -> ``out`` (bf16), a thread a (head, dim) (the first mh x D
    threads: a wave is of one head). Lane l holds the row's part l % chunks.
    ``out_cm``: the store's cache modifier (``CM_DEV`` where a later stage of the
    same launch reads ``out``).

    ``quant``: (OXQ, OXS, the step's rows) where a later stage of the same launch
    multiplies the rows by an FP8 weight of K ``HQ D`` (a layer launch's o_proj),
    OXQ and OXS two regions of its scratch. The task then also stores its heads as
    that product takes them: a head is a K block, quantized from the bf16 it has
    just stored as ``fp8.quant_block`` quantizes a block, its FP8 bytes -> OXQ (u8
    ``[rows][HQ D]``) and its scale -> OXS (f32 ``[rows][HQ]``), both laid out by
    step (``fp8.rows_written``)."""
    a, geo = c["args"], c["geo"]
    tid, lane = c["tid"], c["lane"]
    row = task // (HQ // geo.mh)
    h = (task % (HQ // geo.mh)) * geo.mh + tid // D
    d = tid % D
    parts = geo.chunks
    ps = lane % parts
    # a program without a block stores nothing: its part is 0 and its log sum -Inf
    used = _ld(a["topk"], row * TOPK + ps * geo.size) >= 0
    usedbits = fx.Int32(ballot(used))
    if tid < parts:
        if used:
            c["mb"].poll([(c["sflag"], row * parts + tid, 1)])
            c["mb"].acquire(Space.SCRATCH)
    cta_sync()
    val = fx.Int32(0)  # (a thread past the task's heads has no value)
    if tid < geo.mh * D:
        lse = _ld(
            c["sml"].value,
            (row * parts + ps) * HQ + h,
            1,
            fx.Float32,
            cm=CM_DEV,
            nbytes=c["sml_bytes"],
            mask=used,
        )
        words = [
            _ld(
                c["spart"].value,
                ((row * parts + s) * HQ + h) * (D // 2) + d // 2,
                1,
                fx.Int32,
                cm=CM_DEV,
                nbytes=c["spart_bytes"],
                mask=(usedbits & (1 << s)) != 0,
            )
            for s in range(parts)
        ]
        # every load of the merge goes out before the first is used
        rocdl.sched_barrier(0)
        lse = used.select(lse, fx.Float32(-INF))
        steps = [off for off in (8, 4, 2, 1) if off < parts]
        big = lse
        for off in steps:
            big = _fmax(big, xshfl(big, off))
        wgt = _exp(lse - big, True)
        tot = wgt
        for off in steps:
            tot = tot + xshfl(tot, off)
        wgt = wgt / tot
        # this thread's dim of the parts: the bf16 of its half of the dword
        upper = (d & 1) == 1
        o = [
            upper.select(w & fx.Int32(-65536), w << 16).bitcast(fx.Float32)
            for w in words
        ]
        val = _bf16(_pairs(parts, [_lane_f32(wgt, s) for s in range(parts)], o))
        _st(
            a["out"],
            (row * HQ + h) * (D // 2) + d // 2,
            val | (xshfl(val, 1) << 16),
            cm=out_cm,
            mask=(d % 2) == 0,
            nbytes=c["out_bytes"],
        )
    if const_expr(quant is not None):
        # the head as a K block: its two waves hand each other the key of their
        # largest magnitude through LDS (the merge keeps nothing there: a word a
        # wave), then each quantizes its 64 values, four of them a dword
        oxq, oxs, rows = quant
        rows_written(c, oxq, True)
        wave = tid // 64
        key = lanes_key(val)
        if lane == 0:
            fx.ptr_store(key, c["tile"] + wave)
        gpu.barrier()
        other = fx.Int32(fx.ptr_load(c["tile"] + (wave ^ 1)))
        q, scale = quant_lanes(val, fx.max(key, other))
        # by step: a batch of 16 rows as [K block][64-wide K step][row][64 bytes],
        # its scales as [K block][row] (``fp8.quant_row`` with a ``place``)
        batch, cnt, slot = row_place(row, rows)
        live = tid < geo.mh * D
        _st(
            oxq.value,
            batch * (4 * HQ * D)
            + ((h * 2 + d // 64) * cnt + slot) * 16
            + (d % 64) // 4,
            q,
            cm=CM_DEV,
            mask=live & ((d % 4) == 0),
            nbytes=rows * HQ * D,
        )
        _st(
            oxs.value,
            batch * (HQ * 16) + h * cnt + slot,
            scale.bitcast(fx.Int32),
            cm=CM_DEV,
            mask=live & (d == 0),
            nbytes=rows * HQ * 4,
        )


# ---------------------------------------------------------------- the launch
def build_sparse(key: SparseBuild):
    """``launch(q, k_cache, v_cache, topk, out, r2t, seq_lens, req_pool_indices,
    scratch, step, r2t_rows, r2t_cols, slots, layer, stream)``: the sparse attention
    as a launch of its own.

    ``q``, ``out``: bf16 ``[rows, HQ, D]``. ``k_cache``, ``v_cache``: the layer's
    pool, bf16 ``[slots, 1, D]``, contiguous, each within 2 GiB (a slot's byte
    offset is 32 bits, and a masked lane's, 0x7FFFFFFF, has to lie past the pool).
    ``topk``: int32 ``[rows, TOPK]``, a row's selected blocks, -1 after them. ``r2t``: SGLang's slot table, int32 ``[r2t_rows, r2t_cols]``, of
    any size (a request's row is addressed in 64 bits); ``seq_lens`` /
    ``req_pool_indices``: int64 a request (its committed prefix length, its table
    row). ``scratch``:
    ``scratch_bytes(key)``. ``step``: the guard block (``common.guard``), word 0 the
    step counter the host moves on once a step; ``layer``: which of the step's
    launches this is (below ``LAYER_SLOTS``). The launch addresses every buffer by
    the numbers it is told: ``check_launch`` holds the tensors to them first."""
    assert arch.GFX942, arch.ARCH
    rows, grid = key.rows, key.grid
    geo = Geo(key)
    arch.check_lds(4 * geo.lds_words)
    layout = scratch_layout(key)
    keyed = key_tuple(key, SOURCES)

    @fx.struct
    class Lds:
        tile: fx.Array[fx.Int32, geo.lds_words, 16]

    @flyc.kernel(name=kernel_name(key), known_block_size=[THREADS, 1, 1])
    def ksparse(
        q: Int64,
        k_cache: Int64,
        v_cache: Int64,
        topk: Int64,
        out: Int64,
        r2t: Int64,
        seq_lens: Int64,
        req_pool_indices: Int64,
        scratch: Int64,
        step: Int64,
        r2t_rows: Int32,
        r2t_cols: Int32,
        slots: Int32,
        layer: Int32,
    ):
        _ = keyed
        with guard.scope(guard.Guard(step, stop=key.stop)):
            bid = fx.block_idx.x
            tid = fx.thread_idx.x
            lds = fx.SharedAllocator().allocate(Lds).peek()
            step_value = _ld(step, 0)
            c = {
                "sparse": key,
                "geo": geo,
                "grid": grid,
                "tid": tid,
                "lane": tid % 64,
                "wave": tid // 64,
                "tile": lds.tile.ptr,
                "out_bytes": rows * HQ * D * 2,
                "args": {
                    "q": q,
                    "k_cache": k_cache,
                    "v_cache": v_cache,
                    "topk": topk,
                    "out": out,
                    "r2t": r2t,
                    "seq_lens": seq_lens,
                    "req_pool_indices": req_pool_indices,
                    "r2t_rows": r2t_rows,
                    "r2t_cols": r2t_cols,
                    "slots": slots,
                },
            }
            for region, (off, nbytes) in layout.items():
                c[region] = sreg(scratch, off, region)
                c[region + "_bytes"] = nbytes
            # the block tasks' first loads go out with the step word's
            sts = issue_blocks(c, bid)
            rocdl.sched_barrier(0)
            c["mb"] = Mailbox(uniform(step_value) * LAYER_SLOTS + layer + 1)
            run_blocks(c, sts)
            # the merges follow the block tasks' workgroups
            first = (bid - geo.block_tasks % grid + grid) % grid
            for task in range(first, geo.merge_tasks, grid):
                stage_merge(c, task)

    @flyc.jit
    def launch(
        q: Int64,
        k_cache: Int64,
        v_cache: Int64,
        topk: Int64,
        out: Int64,
        r2t: Int64,
        seq_lens: Int64,
        req_pool_indices: Int64,
        scratch: Int64,
        step: Int64,
        r2t_rows: Int32,
        r2t_cols: Int32,
        slots: Int32,
        layer: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        ksparse(
            q,
            k_cache,
            v_cache,
            topk,
            out,
            r2t,
            seq_lens,
            req_pool_indices,
            scratch,
            step,
            r2t_rows,
            r2t_cols,
            slots,
            layer,
        ).launch(grid=(grid,), block=(THREADS,), stream=stream)

    return launch
