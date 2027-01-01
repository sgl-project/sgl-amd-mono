# SPDX-License-Identifier: Apache-2.0
"""FP8 block-scale linears of one TP rank on gfx942 (MI300X), as SGLang runs them there.

SGLang's linear on gfx942 is AITER's ``per_1x128`` activation quant followed by CK's
``gemm_a8w8_blockscale_bpreshuffle`` (SGLang's ``smallm_fp8_blockscale_gfx942`` kernel
has their bits in one launch, and its source states the order). ``linear_cols`` is
that arithmetic as a stage of a persistent launch, operation for operation:

- x, bf16 ``[rows, K]``: every 128 K of a row (a block) has the scale ``max(amax,
  1e-10) * f32(1 / 240)``, amax the largest magnitude of the block that is not a NaN.
  A value is stored as ``fp8(med3(x * (1 / scale), -240, 240))``: FNUZ bytes, nearest
  even, the reciprocal rounded as IEEE's division.
- W, e4m3fnuz ``[N, K]`` in AITER's ``shuffle_weight(W, (16, 16))`` order (a 16-row
  tile is ``[K / 64 steps][4 chunks][16 rows][16 bytes]``), with f32 128 x 128 block
  scales ``[ceil(N / 128), K / 128]``.
- A block's product is four K 32 FP8 MFMAs chained from zero, x their A operand: per
  64-wide step the low 8 bytes of every 16-byte chunk, then the high 8.
- ``out = bf16(acc)``, ``acc = fma(product, x scale * w scale, acc)`` over the blocks
  in K order from zero; the bf16 to nearest even, any NaN 0x7fc0.

A row's sums are its own: they do not depend on the step's other rows, on the row's
place among them, or on how the output columns are split into tasks.

A task (``linear_cols``) is ``nt`` 16-column tiles of the output for every row, on one
workgroup: wave ``w`` takes the K blocks ``w * per_wave ..``, quantizes its rows' x in
registers and leaves every block's product tile in LDS; then a thread an output element
folds the blocks in order. Rows past 16 go 16 at a time, the weights staying in
registers.
"""

import weakref

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Int64, T, as_ir_value

from sgl_amd_mono.common import arch
from sgl_amd_mono.common.arch import BLOCKS
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    FNUZ_MAX,
    bf_hi,
    bf_lo,
    butterfly,
    fp8_pack4,
    fresh,
    hw_rcp,
    mfma_fp8_k128,
    rsrc,
    uniform,
    xshfl,
)
from sgl_amd_mono.common.plan import THREADS, WAVES, kernel_sources, key_tuple

from .sync import lag

SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

BLOCK = 128  # K of an activation scale group and of a weight scale block
TILE = 16  # rows of an MFMA tile: token rows, or weight rows (output columns)
ACT_FLOOR = 1e-10  # AITER's floor of a block's amax
X_AHEAD = 1  # K blocks of a row's x in flight ahead of the one quantized (K 6144)
X_AT_ONCE = 3  # up to this many K blocks a wave, a batch's x goes out in one burst
FOLD_BATCH = 8  # K blocks whose LDS reads the fold issues together; arbitrary
_INF = 0x7F800000


class Fp8Shape(msgspec.Struct, frozen=True):
    """An ``[n, k]`` FP8 block-scale weight and the ``nt`` 16-row tiles of it a task
    takes. The tiles of a task share one row of weight scales, so ``nt`` divides 8."""

    n: int
    k: int
    nt: int = 1

    def __post_init__(self):
        assert self.nt in (1, 2, 4, 8), self.nt
        assert self.n % (TILE * self.nt) == 0 and self.k % BLOCK == 0, (self.n, self.k)
        assert self.blocks % self.per_wave == 0, (self.k, self.per_wave)
        arch.check_lds(4 * self.lds_words)

    @property
    def blocks(self) -> int:
        return self.k // BLOCK

    @property
    def per_wave(self) -> int:
        """K blocks a wave takes."""
        return -(-self.blocks // WAVES)

    @property
    def waves(self) -> int:
        """Waves with K blocks to take (the first ones)."""
        return self.blocks // self.per_wave

    @property
    def tasks(self) -> int:
        return self.n // (TILE * self.nt)

    @property
    def p_words(self) -> int:
        """f32 words of the product tiles: [block][tile][4][64 lanes]."""
        return self.blocks * self.nt * 256

    @property
    def lds_words(self) -> int:
        """f32 words of LDS a task needs: the product tiles, then [block][16 rows]
        of x scale * w scale."""
        return self.p_words + self.blocks * TILE


class Bounded:
    """A buffer resource of a stated size (``bounded``)."""

    __slots__ = ("rsrc",)

    def __init__(self, resource):
        self.rsrc = resource


def bounded(addr, nbytes) -> Bounded:
    """The resource of the ``nbytes`` bytes at ``addr``, for ``masked_load`` and
    ``masked_store``. AITER masks a lane off by moving its offset to 0x7FFFFFFF and
    leaves the drop to the resource's bound: under a resource of no stated size, or
    of 2^31 bytes or more, that lane would access ``addr + 0x7FFFFFFF``."""
    assert nbytes is not None, "a masked access needs the buffer's size"
    assert not isinstance(nbytes, int) or 0 < nbytes < 1 << 31, nbytes
    return Bounded(rsrc(addr, nbytes))


def masked_load(res, offset, **how):
    """``bo.buffer_load`` that may take a ``mask``: from a ``bounded`` resource, so a
    lane whose mask is false reads zeros."""
    assert isinstance(res, Bounded), "a masked access needs the buffer's size"
    return bo.buffer_load(res.rsrc, offset, **how)


def masked_store(value, res, offset, **how):
    """``bo.buffer_store`` that may take a ``mask``: to a ``bounded`` resource, so a
    lane whose mask is false stores nothing."""
    assert isinstance(res, Bounded), "a masked access needs the buffer's size"
    bo.buffer_store(value, res.rsrc, offset, **how)


def global_rows(addr, ldk, cm=0):
    """``xrow`` of ``linear_cols`` for bf16 rows ``ldk`` elements apart at ``addr``
    (16-byte aligned), loaded with cache policy ``cm``."""
    assert ldk % 8 == 0, ldk
    r_x = rsrc(addr)

    def xrow(row, dword):
        return fx.Vector(
            bo.buffer_load(
                r_x,
                row * (ldk // 2) + dword,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=cm,
            )
        )

    return xrow


def bf16_bits(v, nan=0x7FC0):
    """The bf16 of an f32 in the low half of an Int32: nearest even, any NaN the bits
    ``nan`` (CK's ``bf16_convert_rtn`` writes 0x7fc0)."""
    u = fx.Float32(v).bitcast(fx.Int32)
    is_nan = (u & 0x7FFFFFFF) > _INF
    near = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
    return fx.Int32(is_nan.select(fx.Int32(nan), near))


def recip(d):
    """1 / d for a positive d, rounded as IEEE's division: the steps LLVM lowers an
    f32 division to (a refined reciprocal, the quotient corrected twice), without
    its rescaling of operands far apart; 1 / inf = 0."""
    one = fx.Float32(1.0)
    r = hw_rcp(d)
    r1 = fmath.fma(fmath.fma(-d, r, one), r, r)
    q = fmath.fma(fmath.fma(-d, r1, one), r1, r1)
    q = fmath.fma(fmath.fma(-d, q, one), r1, q)
    return fx.Float32((r == 0.0).select(r, q))


def _clamp(v):
    """v_med3_f32(v, -240, 240): a NaN becomes -240."""
    return fx.Float32(
        rocdl.fmed3(
            T.f32,
            as_ir_value(fx.Float32(v)),
            as_ir_value(fx.Float32(-FNUZ_MAX)),
            as_ir_value(fx.Float32(FNUZ_MAX)),
        )
    )


def _amax_key(words):
    """The largest of the lane's bf16 magnitudes that is not a NaN, as a key in the
    top half of an Int32 (``_key_bits`` turns it back). A magnitude m becomes (m +
    0x7f) mod 2^15: every value up to Inf (0x7f80) keeps its order, and a NaN, above
    Inf, wraps below them all. A dword's two keys are made at once; the running
    maximum of the dwords compares their high keys, that of the dwords shifted up
    their low keys."""
    hi, lo = fx.Int32(0), fx.Int32(0)
    for w in words:
        t = ((fx.Int32(w) & 0x7FFF7FFF) + 0x007F007F) & 0x7FFF7FFF
        hi = fx.max(hi, t)
        lo = fx.max(lo, t << 16)
    return fx.Int32(fx.max(hi, lo))


def _key_bits(key):
    """``_amax_key``'s key as the bits of the nonnegative f32 it stands for; 0 when
    every value was a NaN."""
    return fx.Int32(fx.max((fx.Int32(key) >> 16) - 0x7F, fx.Int32(0))) << 16


def block_key(words, others=(16, 32)):
    """The key (``_amax_key``) of the part of a K block that a wave holds: the lane's
    dwords ``words`` of the block and those of the lanes the xor offsets ``others``
    away. A block that takes several waves has the largest of their keys (an
    ``fx.max``), which its stage hands between them."""
    return butterfly(_amax_key(words), others, fx.max)


def _block_scale(key):
    """(a K block's scale, its reciprocal) from the block's key."""
    amax = fx.max(_key_bits(key).bitcast(fx.Float32), fx.Float32(ACT_FLOOR))
    scale = amax * fx.Float32(1.0 / FNUZ_MAX)
    return scale, recip(scale)


def quant_words(words, key):
    """The lane's dwords ``words`` of a K block whose key is ``key`` -> (their FP8, a
    dword a two of them; the block's scale)."""
    scale, inv = _block_scale(key)
    q = []
    for g in range(len(words) // 2):
        vals = []
        for w in words[2 * g : 2 * g + 2]:
            w = fx.Int32(w)
            vals += [_clamp(bf_lo(w) * inv), _clamp(bf_hi(w) * inv)]
        q.append(fp8_pack4(*vals))
    return q, scale


def quant_block(words, others=(16, 32)):
    """One K block of the lane's row, the lane's dwords ``words`` of it -> (their FP8,
    a dword a two of them; the block's scale). The lanes that hold the rest of the
    block are the xor offsets ``others`` away: by default a lane is (row, chunk) with
    K 16 chunk .. + 16 of each 64-wide step (16 dwords, step 0 first, the 8 dwords of
    FP8 its four MFMAs take), the row's other chunks 16, 32 and 48 lanes away."""
    return quant_words(words, block_key(words, others))


def lanes_key(val):
    """``block_key`` of a wave whose 64 lanes hold one bf16 each of a K block
    (``val``: the lane's, in the low half of an Int32 whose high half is zero)."""
    return block_key([val], (1, 2, 4, 8, 16, 32))


def quant_lanes(val, key):
    """``quant_words`` for a K block held one bf16 a lane: ``val`` the lane's (as
    ``lanes_key`` takes it), ``key`` the block's key -> (the FP8 of the lanes ``lane
    .. lane + 3``, a dword, on the lanes with ``lane % 4 == 0``; the block's
    scale)."""
    scale, inv = _block_scale(key)
    v = _clamp(bf_lo(fx.Int32(val)) * inv)
    v1 = xshfl(v, 1)
    return fp8_pack4(v, v1, xshfl(v, 2), xshfl(v1, 2)), scale


def _weight_loads(r_w, sh, nb, kb0, lane):
    """[tile][block][step]: the lane's 16 bytes of each 64-wide K step of the wave's
    blocks ``kb0 ..``, for the 16-row tiles ``nb ..`` (lane = (row, chunk))."""
    return [
        [
            [
                fx.Vector(
                    bo.buffer_load(
                        r_w,
                        (nb + t) * (4 * sh.k) + ((kb0 + i) * 2 + s) * 256 + lane * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )
                for s in range(2)
            ]
            for i in range(sh.per_wave)
        ]
        for t in range(sh.nt)
    ]


def x_loads(xrow, xr, kb, kc):
    """The lane's 16 dwords of token row ``xr`` in K block ``kb``: K 16 kc .. + 16
    of each 64-wide step, step 0 first (``quant_block``'s ``words``)."""
    words = []
    for j in range(4):
        v = xrow(xr, kb * (BLOCK // 2) + kc * 8 + j * 4 + (j // 2) * 24)
        words += [v[d] for d in range(4)]
    return words


def fold(tid, sh, lds):
    """Thread (t, m, n) = (tid / 256, tid / 16 % 16, tid % 16) folds element (token row
    m of the tile, column n) of the task's tile t from the product tiles and scales in
    ``lds``: an MFMA's C holds it in lane 16 (m / 4) + n, word m % 4. Returns (t, m,
    n, the bf16 bits); a thread past the task's tiles folds its last tile again."""
    t = fx.min(tid // 256, sh.nt - 1)
    m, n = (tid // TILE) % TILE, tid % TILE
    slot = t * 256 + (m % 4) * 64 + (m // 4) * TILE + n
    v = fx.Float32(0.0)
    for kb in range_constexpr(sh.blocks):
        if const_expr(kb > 0 and kb % FOLD_BATCH == 0):
            # the LDS reads go out a batch at a time: all at once they hold two
            # registers a K block until the chain reaches them
            rocdl.sched_barrier(0)
        v = fmath.fma(
            fx.ptr_load(lds + (kb * sh.nt * 256 + slot)),
            fx.ptr_load(lds + (sh.p_words + kb * TILE + m)),
            v,
        )
    return t, m, n, bf16_bits(v)


def linear_weights(tid, sh, w, ws, nb):
    """This wave's weights of the tiles ``nb ..`` of the linear ``sh``: ([tile][block]
    [step] the lane's 16 bytes of each 64-wide K step, [block] the block scale), the
    first loads of ``linear_cols``. They do not depend on the rows: a stage may issue
    them before it waits for its rows and hand them to ``linear_cols`` as ``pre``."""
    lane, wave = tid % 64, tid // 64
    per, kbt = sh.per_wave, sh.blocks
    kb0 = wave * per
    r_w, r_ws = rsrc(w), rsrc(ws)
    if sh.waves < WAVES:
        # a wave past the K blocks reads nothing of the weight and stores nothing
        live = wave < sh.waves
        size = fx.Int64(uniform(live.select(fx.Int32(-1), fx.Int32(0))))
        r_w, r_ws = rsrc(w, size), rsrc(ws, size)
        kb0 = fx.Int32(live.select(kb0, fx.Int32(0)))
    wv = _weight_loads(r_w, sh, nb, kb0, lane)
    wsv = [
        fx.Float32(
            bo.buffer_load(r_ws, (nb >> 3) * kbt + kb0 + i, vec_width=1, dtype=T.f32)
        )
        for i in range(per)
    ]
    return wv, wsv


@flyc.jit
def linear_cols(tid, sh, rows, xrow, w, ws, nb, lds, emit, pre=None, late=0):
    """Columns ``16 nb .. 16 (nb + sh.nt)`` of the linear ``sh`` for token rows
    ``0 .. rows - 1``, on one workgroup (every thread calls it; ``nb`` a multiple of
    ``sh.nt``, the same for the workgroup).

    ``xrow(row, dword)``: 4 dwords (8 bf16) of token row ``row`` from its dword
    ``dword`` (``global_rows``). ``w``, ``ws``: addresses of the weight and of its
    block scales. ``lds``: ``sh.lds_words`` f32 of LDS, free between the barrier
    before the call and the one that ends it. ``emit(row, col, word)``: called
    under the mask of the threads that hold a result, ``word`` = bf16 of columns
    ``col`` (even) and ``col + 1`` of token row ``row``. ``pre``: ``linear_weights``
    of the same tiles, loaded ahead of a wait for the rows. ``late``: tests alone
    (``sync.lagging``): 1 has wave 0 fold a batch late where another follows, 2 also
    leaves out the barrier between that fold and the next batch's stores."""
    lane, wave = tid % 64, tid // 64
    row, kc = lane % TILE, lane // TILE
    per, nt = sh.per_wave, sh.nt
    kb0 = wave * per
    if const_expr(sh.waves < WAVES):
        kb0 = fx.Int32((wave < sh.waves).select(kb0, fx.Int32(0)))
    if const_expr(pre is None):
        wv, wsv = linear_weights(tid, sh, w, ws, nb)
    else:
        wv, wsv = pre
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    ntm = (rows + TILE - 1) // TILE
    # a wave with few K blocks sends a batch's x in one burst, and the next batch's
    # during the fold; with many (K 6144) the raw x would not fit the registers
    burst = per <= X_AT_ONCE
    ahead = per if burst else min(X_AHEAD, per)
    xw = [x_loads(xrow, fx.min(row, rows - 1), kb0 + i, kc) for i in range(ahead)]
    for tm in range_constexpr(ntm):
        cnt = min(TILE, rows - tm * TILE)
        xr = fx.min(tm * TILE + row, rows - 1)
        if const_expr(tm > 0 and not burst):
            xw = [x_loads(xrow, xr, kb0 + i, kc) for i in range(ahead)]
        for i in range_constexpr(per):
            kb = kb0 + i
            if const_expr(i + ahead < per):
                xw.append(x_loads(xrow, xr, kb + ahead, kc))
                # holds the loads here: moved up to the first block, the raw x of a
                # wave's six blocks (K 6144) takes 96 registers at once
                rocdl.sched_barrier(0)
            q, scale = quant_block(xw[i])
            for t in range_constexpr(nt):
                b = [wv[t][i][s][d] for s in range(2) for d in range(4)]
                p = mfma_fp8_k128(q, b, zero)
                at = (kb * nt + t) * 256 + lane
                if const_expr(sh.waves < WAVES):
                    if wave < sh.waves:
                        for r in range_constexpr(4):
                            fx.ptr_store(p[r], lds + (at + r * 64))
                else:
                    for r in range_constexpr(4):
                        fx.ptr_store(p[r], lds + (at + r * 64))
            # lanes 0 .. 15 are chunk 0 of rows 0 .. 15
            if const_expr(sh.waves < WAVES):
                if (lane < TILE) & (wave < sh.waves):
                    fx.ptr_store(scale * wsv[i], lds + (sh.p_words + kb * TILE + row))
            else:
                if lane < TILE:
                    fx.ptr_store(scale * wsv[i], lds + (sh.p_words + kb * TILE + row))
        if const_expr(burst and tm + 1 < ntm):
            # held below this batch's MFMAs: with them, two batches of raw x are in
            # registers at once
            rocdl.sched_barrier(0)
            xn = fx.min((tm + 1) * TILE + row, rows - 1)
            xw = [x_loads(xrow, xn, kb0 + i, kc) for i in range(per)]
        gpu.barrier()
        if const_expr(late and tm + 1 < ntm):
            if wave == 0:
                lag()
        t, m, n, h = fold(tid, sh, lds)
        word = h | (xshfl(h, 1) << 16)
        if (tid < nt * 256) & (m < cnt) & (n % 2 == 0):
            emit(tm * TILE + m, (nb + t) * TILE + n, word)
        # every wave has folded this batch before the LDS is written again: the next
        # batch's products, or what follows the call
        if const_expr(late < 2 or tm + 1 == ntm):
            gpu.barrier()


# ---------------------------------------------------------------- quantized once
# The stages above quantize x in every task. Where a row feeds many tasks (K 6144: the
# rows a norm wrote), it is quantized once into the GPU's scratch (``quant_row``, or
# the norm itself: ``stages.front.norm_row``) and ``gemm_rounds`` multiplies from
# there: the same bytes and scales, the same MFMAs and the same fold, so the same
# output bits. A task then loads, a 16-row batch at a time, its weights (before it
# waits for the rows: ``gemm_weights``) and the rows' FP8, all at once.
#
# The quantized rows of a step are laid out in one of two ways, the writer's and the
# reader's alike (``GemmPlan.by_step``):
#   by row    a row's FP8 bytes [k], then the next row's; its scales [k / 128] too;
#   by step   the step's rows 16 at a time, a batch as [K block][64-wide K step][row]
#             [64 bytes] and its scales as [K block][row], the last batch with the
#             rows it has: the same bytes of memory in all.
# A load of ``gemm_rounds`` is 16 bytes a lane, a lane a (row, quarter of a K step):
# by step its 64 lanes read their batch's rows of one K step in one run of memory, as
# a weight load does; by row a cache line of each of 16 rows. Either way a lane gets
# the bytes of its row, so the products do not depend on the layout.
#
# The two layouts take the same bytes of a region, so nothing on the host can tell a
# writer of one from a reader of the other: the stage that writes a region's rows
# says how (``rows_written``: its caller tells it, by row unless told otherwise) and
# a stage that reads them holds its plan to that (``rows_read``) as the launch is
# traced. A launch whose two sides disagree is not built. The two sides are stages
# of one launch: rows one launch would quantize for another are not covered by
# this, and the host would have to hold the two launches' keys to one layout.
QUANT_LANES = 8  # lanes of a K block in ``quant_row``: 16 values a lane
# the layout of the layer launches' plan that reads a norm's rows quantized once,
# the fused projection (``stages.front.QKV``). The stages that write its rows are
# told it at their call sites (``whole_layer.stage_norm2`` and ``stage_norm0``).
# A MoE layer's shared expert (``stages.mlp.SHARED``) reads its rows by row.
ROWS_BY_STEP = True
# a launch's mailbox (one a trace) -> {scratch region: its rows are written by step}
_ROWS_LAYOUT = weakref.WeakKeyDictionary()


def rows_written(c, xq, by_step) -> None:
    """A stage of the launch being traced (``c``: its context) writes the quantized
    rows of the scratch region ``xq`` by step, or by row. Every stage that writes
    the region has to say the same. What is said holds for this launch's trace: the
    stages that read the region are the same launch's."""
    said = _ROWS_LAYOUT.setdefault(c["mb"], {}).setdefault(xq.region, bool(by_step))
    assert said == bool(by_step), f"{xq.region}: its rows are written both ways"


def rows_read(c, xq, g) -> None:
    """A stage of the launch being traced reads the quantized rows of the scratch
    region ``xq`` with the plan ``g``: they have to be written the way the plan
    takes them (by row where no stage of the launch said: the stage that writes
    them is traced before this one, in the same launch). Read the other way, a lane
    would get another row's bytes, inside the region."""
    wrote = _ROWS_LAYOUT.get(c["mb"], {}).get(xq.region, False)
    assert wrote == g.by_step, (
        f"{xq.region}: its rows are written by {'step' if wrote else 'row'} and "
        f"read by {'step' if g.by_step else 'row'}"
    )


def row_place(r, rows):
    """Token row ``r`` of a step of ``rows`` rows laid out by step: (its batch, the
    batch's rows, its place among them)."""
    batch = fx.Int32(r) // TILE
    return batch, fx.min(fx.Int32(TILE), rows - batch * TILE), fx.Int32(r) % TILE


def row_words(addr, k, cm=0):
    """``src`` of ``quant_row`` for a row of ``k`` bf16 at the wave-uniform address
    ``addr``, loaded with cache policy ``cm``."""
    r_x = rsrc(addr, 2 * k)

    def src(dword):
        return fx.Vector(
            bo.buffer_load(r_x, dword, vec_width=4, dtype=T.i32, cache_modifier=cm)
        )

    return src


def quant_row(tid, k, src, xq, xs, cm=CM_DEV, place=None):
    """One token row of ``k`` bf16 on a workgroup (every thread calls it): its FP8
    bytes ``[k]`` to the address ``xq`` and its f32 block scales ``[k / 128]`` to
    ``xs``, stored with cache policy ``cm``. ``src(dword)``: 4 dwords of the row
    (``row_words``). Lane ``l`` of wave ``w`` takes 16 values of K block ``8 w +
    l / 8``.

    ``place``: (the row's index, the step's rows) for rows laid out by step; ``xq``
    and ``xs`` are then the addresses of the step's FP8 bytes ``[rows, k]`` and
    scales ``[rows, k / 128]``, not of the row's."""
    lane, wave = tid % 64, tid // 64
    blocks = k // BLOCK
    block, part = wave * (64 // QUANT_LANES) + lane // QUANT_LANES, lane % QUANT_LANES
    live = block < blocks
    block = fx.min(block, blocks - 1)
    at = block * (BLOCK // 2) + part * 8
    words = [w[d] for w in (src(at), src(at + 4)) for d in range(4)]
    q, scale = quant_block(words, (4, 2, 1))
    to = None  # by step: (the bytes' resource, their dword; the scales', the scale's)
    if place is not None:
        # the lane's 16 bytes are a quarter of a K step: 4 lanes a (row, step)
        rows = place[1]
        batch, cnt, slot = row_place(*place)
        step = block * 2 + part // 4
        to = (
            bounded(xq, rows * k),
            batch * (4 * k) + (step * cnt + slot) * 16 + (part % 4) * 4,
            bounded(xs, 4 * blocks * rows),
            batch * (blocks * TILE) + block * cnt + slot,
        )
    masked_store(
        fx.Vector.from_elements(q, fx.Int32).ir_value(),
        bounded(xq, k) if to is None else to[0],
        block * (BLOCK // 4) + part * 4 if to is None else to[1],
        cache_modifier=cm,
        mask=live,
    )
    masked_store(
        scale.bitcast(fx.Int32),
        bounded(xs, 4 * blocks) if to is None else to[2],
        block if to is None else to[3],
        cache_modifier=cm,
        mask=live & (part == 0),
    )


class GemmPlan(msgspec.Struct, frozen=True):
    """A K ``k`` FP8 weight against quantized rows, ``nt`` 16-row tiles of it a task,
    the K blocks in ``rounds`` consecutive runs: a run's product tiles are in LDS at
    once, and every wave takes ``per`` blocks of it. ``by_step``: the rows are laid
    out by step (the comment above ``QUANT_LANES``), as whatever wrote them did."""

    k: int
    nt: int = 1
    rounds: int = 1
    by_step: bool = False

    def __post_init__(self):
        assert self.k % BLOCK == 0 and self.nt in (1, 2), (self.k, self.nt)
        assert self.blocks % (self.rounds * WAVES) == 0, (self.k, self.rounds)
        arch.check_lds(4 * self.lds_words)

    @property
    def blocks(self) -> int:
        return self.k // BLOCK

    @property
    def run(self) -> int:
        """K blocks of a round."""
        return self.blocks // self.rounds

    @property
    def per(self) -> int:
        return self.run // WAVES

    @property
    def p_words(self) -> int:
        return self.run * self.nt * 256

    @property
    def lds_words(self) -> int:
        """f32 words of LDS a task needs: a round's product tiles [block][tile][4][64
        lanes], then [block][tile][16 rows] of x scale * w scale."""
        return self.p_words + self.run * self.nt * TILE


def gemm_weights(tid, g, w, ws, tiles, rnd=0):
    """This wave's weights of round ``rnd`` for the 16-row tiles ``tiles``: ([tile]
    [block][step] the lane's 16 bytes of each 64-wide K step, [tile][block] the block
    scale). They do not depend on the rows: a stage may load them before it waits."""
    lane, wave = tid % 64, tid // 64
    nt, per, kbt = g.nt, g.per, g.blocks
    kb0 = rnd * g.run + wave * per
    r_w, r_ws = rsrc(w), rsrc(ws)
    wv = [
        [
            [
                fx.Vector(
                    bo.buffer_load(
                        r_w,
                        tiles[t] * (4 * g.k) + ((kb0 + i) * 2 + s) * 256 + lane * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )
                for s in range(2)
            ]
            for i in range(per)
        ]
        for t in range(nt)
    ]
    wsv = [
        [
            fx.Float32(
                bo.buffer_load(
                    r_ws, (tiles[t] >> 3) * kbt + kb0 + i, vec_width=1, dtype=T.f32
                )
            )
            for i in range(per)
        ]
        for t in range(nt)
    ]
    return wv, wsv


def _row_loads(r_q, r_s, g, xr, kb0, kc):
    """Token row ``xr`` for the wave's K blocks ``kb0 ..`` of rows ``quant_row`` wrote:
    ([block] the lane's 8 dwords of FP8, K 16 kc .. + 16 of each 64-wide step;
    [block] the row's scale). All of them go out at once: a block at a time, each
    would wait for the one before."""
    qv, xsc = [], []
    for i in range(g.per):
        kb = kb0 + i
        at = xr * (g.k // 4) + kb * (BLOCK // 4) + kc * 4
        qv.append(
            [
                v[d]
                for v in (
                    fx.Vector(
                        bo.buffer_load(
                            r_q,
                            at + 16 * s,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                    for s in range(2)
                )
                for d in range(4)
            ]
        )
        xsc.append(
            fx.Float32(
                bo.buffer_load(
                    r_s,
                    xr * g.blocks + kb,
                    vec_width=1,
                    dtype=T.f32,
                    cache_modifier=CM_DEV,
                )
            )
        )
    return qv, xsc


def _batch_loads(r_q, r_s, g, rows, tm, row, kb0, kc):
    """``_row_loads`` for the lane's row of the step's batch ``tm`` (rows ``16 tm ..``;
    a lane past the step's rows takes the last one), from rows laid out as ``g``
    says. By step, the batch's ``cnt`` rows of a K step are ``64 cnt`` bytes in a
    run and the block's scales ``cnt`` f32 in a run."""
    if not g.by_step:
        xr = row if tm == 0 else tm * TILE + row
        return _row_loads(r_q, r_s, g, fx.min(xr, rows - 1), kb0, kc)
    cnt = min(TILE, rows - tm * TILE)
    slot = fx.min(row, cnt - 1)
    qv, xsc = [], []
    for i in range(g.per):
        kb = kb0 + i
        qv.append(
            [
                v[d]
                for v in (
                    fx.Vector(
                        bo.buffer_load(
                            r_q,
                            tm * (4 * g.k) + ((kb * 2 + s) * cnt + slot) * 16 + kc * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                    for s in range(2)
                )
                for d in range(4)
            ]
        )
        xsc.append(
            fx.Float32(
                bo.buffer_load(
                    r_s,
                    tm * (g.blocks * TILE) + kb * cnt + slot,
                    vec_width=1,
                    dtype=T.f32,
                    cache_modifier=CM_DEV,
                )
            )
        )
    return qv, xsc


def _fold_chain(g, lds, t, slot, m, v):
    """``v`` after a round's K blocks of tile ``t``: ``fma(product, x scale * w scale,
    v)`` in K order, from the round's product tiles and scales in ``lds``."""
    for kb in range(g.run):
        if kb > 0 and kb % FOLD_BATCH == 0:
            rocdl.sched_barrier(0)
        v = fmath.fma(
            fx.ptr_load(lds + ((kb * g.nt + t) * 256 + slot)),
            fx.ptr_load(lds + (g.p_words + (kb * g.nt + t) * TILE + m)),
            v,
        )
    # an opaque move: the chain ends here, not where the caller rounds it
    return fresh(v.bitcast(fx.Int32)).bitcast(fx.Float32)


@flyc.jit
def gemm_rounds(tid, g, rows, xq, xs, w, ws, tiles, lds, pre=None, late=0):
    """The fold of ``linear_cols`` for the 16-row tiles ``tiles`` (``g.nt`` tile
    indices of the weight) from rows ``quant_row`` wrote: ``xq`` the address of their
    FP8 bytes ``[rows, g.k]``, ``xs`` of their scales ``[rows, g.k / 128]`` (this
    GPU's scratch; laid out by row or by step, ``g.by_step``). Returns the f32 before
    the bf16 rounding, ``acc[batch of 16 rows]``: thread (t, m, n) = (tid / 256,
    tid / 16 % 16, tid % 16) holds element (token row m of the batch, column n) of
    tile ``tiles[t]``; a thread past the task's tiles holds nothing and skips the
    fold. ``pre``: the weights of the first rounds (a ``gemm_weights`` each), loaded
    ahead of a wait for the rows. ``late``: tests alone (``sync.lagging``): 1 has wave
    0 fold late where another batch or round follows, 2 also leaves out the barrier
    between that fold and the next stores."""
    lane, wave = tid % 64, tid // 64
    row, kc = lane % TILE, lane // TILE
    nt, per = g.nt, g.per
    ntm = (rows + TILE - 1) // TILE
    m, n = (tid // TILE) % TILE, tid % TILE
    t_own = fx.min(tid // 256, nt - 1)
    slot = (m % 4) * 64 + (m // 4) * TILE + n
    r_q, r_s = rsrc(xq), rsrc(xs)
    zero = fx.Vector.filled(4, 0.0, fx.Float32)
    acc = [fx.Float32(0.0) for _ in range(ntm)]
    for rnd in range_constexpr(g.rounds):
        kb0 = rnd * g.run + wave * per
        if const_expr(pre is not None and rnd < len(pre)):
            wv, wsv = pre[rnd]
        else:
            # a round's weight loads stay below the fold before it
            rocdl.sched_barrier(0)
            wv, wsv = gemm_weights(tid, g, w, ws, tiles, rnd)
        ahead = _batch_loads(r_q, r_s, g, rows, 0, row, kb0, kc)
        for tm in range_constexpr(ntm):
            qv, xsc = ahead
            for i in range_constexpr(per):
                for t in range_constexpr(nt):
                    b = [wv[t][i][s][d] for s in range(2) for d in range(4)]
                    p = mfma_fp8_k128(qv[i], b, zero)
                    at = (wave * per + i) * nt + t
                    for r in range_constexpr(4):
                        fx.ptr_store(p[r], lds + (at * 256 + r * 64 + lane))
                    # a row's four lanes hold the same product of scales: all store it
                    fx.ptr_store(
                        xsc[i] * wsv[t][i], lds + (g.p_words + at * TILE + row)
                    )
            if const_expr(tm + 1 < ntm):
                # the next 16 rows are in flight during the fold of these; held below
                # these rows' MFMAs, or two batches of rows are in registers at once
                rocdl.sched_barrier(0)
                ahead = _batch_loads(r_q, r_s, g, rows, tm + 1, row, kb0, kc)
            gpu.barrier()
            if const_expr(late and (rnd + 1 < g.rounds or tm + 1 < ntm)):
                if wave == 0:
                    lag()
            v = acc[tm]
            if const_expr(nt * 256 < THREADS):
                if tid < nt * 256:
                    v = _fold_chain(g, lds, t_own, slot, m, v)
            else:
                v = _fold_chain(g, lds, t_own, slot, m, v)
            acc[tm] = v
            # every wave has folded this batch of this round before the LDS is written
            # again: the next batch's or round's products, or what follows the call
            if const_expr(late < 2 or (rnd + 1 == g.rounds and tm + 1 == ntm)):
                gpu.barrier()
    return acc


@flyc.jit
def gemm_cols(tid, g, rows, xq, xs, w, ws, nb, lds, emit, pre=None, late=0):
    """``linear_cols`` from rows ``quant_row`` wrote (``gemm_rounds``): columns ``16 nb
    .. 16 (nb + g.nt)`` of every row, ``emit`` as there. ``pre`` (for the tiles
    ``nb ..``) and ``late``: as ``gemm_rounds``."""
    tiles = [nb + t for t in range(g.nt)]
    acc = gemm_rounds(tid, g, rows, xq, xs, w, ws, tiles, lds, pre, late)
    t = fx.min(tid // 256, g.nt - 1)
    m, n = (tid // TILE) % TILE, tid % TILE
    for tm in range_constexpr(len(acc)):
        cnt = min(TILE, rows - tm * TILE)
        h = bf16_bits(acc[tm])
        word = h | (xshfl(h, 1) << 16)
        if (tid < g.nt * 256) & (m < cnt) & (n % 2 == 0):
            emit(tm * TILE + m, (nb + t) * TILE + n, word)


# ---------------------------------------------------------------- a launch of its own
class LinearBuild(msgspec.Struct, frozen=True):
    """One linear as a launch of its own: ``rows`` bf16 rows ``[rows, k]`` -> bf16
    ``[rows, n]``."""

    n: int
    k: int
    rows: int
    nt: int = 1
    blocks: int = BLOCKS


def kernel_name(key: LinearBuild) -> str:
    return (
        f"minimax_m31_gfx942_fp8_linear_n{key.n}_k{key.k}_s{key.rows}"
        f"_t{key.nt}_g{key.blocks}"
    )


def held(what: str, need: dict[str, int], tensors) -> None:
    """The host's check before a launch: every tensor ``need`` names (``tensors``: by
    name) is contiguous and holds the bytes the launch reads or writes of it, and they
    are on one device. A launch reads and writes by its key's shapes, not by the
    tensors': a smaller tensor would be read or written past its end on the card, and
    the address of a tensor left on another device (the CPU) is not one of the card's.
    Raises ``ValueError``."""
    first = None
    for name, nbytes in need.items():
        t = tensors[name]
        have = t.numel() * t.element_size()
        if have < nbytes or not t.is_contiguous():
            raise ValueError(
                f"{what} reads or writes {nbytes} bytes of {name}, which holds {have} "
                f"({tuple(t.shape)}, {t.dtype}"
                f"{'' if t.is_contiguous() else ', not contiguous'})"
            )
        if first is None:
            first = name
        elif t.device != tensors[first].device:
            raise ValueError(
                f"{what} takes its tensors on one device: {name} is on {t.device}, "
                f"{first} on {tensors[first].device}"
            )


def weight_bytes(n: int, k: int) -> tuple[int, int]:
    """The bytes a linear ``[n, k]`` reads of its weight and of its block scales."""
    return n * k, -(-n // BLOCK) * (k // BLOCK) * 4


LINEAR_ARGS = ("x", "w", "ws", "out")


def linear_bytes(key: LinearBuild) -> dict[str, int]:
    """The bytes ``build_linear``'s launch reads or writes of each of its tensors."""
    w, ws = weight_bytes(key.n, key.k)
    return {"x": key.rows * key.k * 2, "w": w, "ws": ws, "out": key.rows * key.n * 2}


def linear_args(key: LinearBuild, t) -> tuple:
    """``build_linear``'s launch arguments but the stream, from the host's tensors (by
    the names of ``LINEAR_ARGS``), each held to ``linear_bytes``."""
    held(kernel_name(key), linear_bytes(key), t)
    return tuple(t[n].data_ptr() for n in LINEAR_ARGS)


def row_store(out, n):
    """``emit`` of ``linear_cols`` that writes the bf16 ``[rows, n]`` at ``out``."""
    r_out = rsrc(out)

    def emit(row, col, word):
        bo.buffer_store(word, r_out, row * (n // 2) + col // 2)

    return emit


@flyc.jit
def _run_linear(tid, bid, sh, key, x, w, ws, out, lds):
    xrow = global_rows(x, key.k)
    emit = row_store(out, key.n)
    for task in range(bid, sh.tasks, key.blocks):
        linear_cols(tid, sh, key.rows, xrow, w, ws, task * sh.nt, lds, emit)


def build_linear(key: LinearBuild):
    """``launch(x, w, ws, out, stream)``: addresses of the bf16 ``[rows, k]`` input,
    the preshuffled e4m3fnuz ``[n, k]`` weight, its f32 block scales and the bf16
    ``[rows, n]`` output (``linear_args`` gives them from the host's tensors). Task
    ``t`` runs on workgroup ``t % blocks``."""
    assert arch.GFX942, arch.ARCH
    assert key.rows >= 1
    sh = Fp8Shape(n=key.n, k=key.k, nt=key.nt)
    keyed = key_tuple(key, SOURCES)

    @fx.struct
    class Lds:
        pool: fx.Array[fx.Float32, sh.lds_words, 16]

    @flyc.kernel(name=kernel_name(key), known_block_size=[THREADS, 1, 1])
    def klinear(x: Int64, w: Int64, ws: Int64, out: Int64):
        _ = keyed
        lds = fx.SharedAllocator().allocate(Lds).peek()
        _run_linear(
            fx.thread_idx.x, fx.block_idx.x, sh, key, x, w, ws, out, lds.pool.ptr
        )

    @flyc.jit
    def launch(x: Int64, w: Int64, ws: Int64, out: Int64, stream: fx.Stream = _STREAM):
        _ = keyed
        klinear(x, w, ws, out).launch(
            grid=(key.blocks,), block=(THREADS,), stream=stream
        )

    return launch
