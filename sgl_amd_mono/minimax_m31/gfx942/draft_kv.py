# SPDX-License-Identifier: Apache-2.0
"""The DSpark draft's KV write after a verify step on gfx942 (MI300X), TP4: one launch
from the gathered ``fc`` projection of the target's hidden states to the K / V rows in
the draft's pool, for every draft layer.

It replaces, of ``DSparkDraftMixin.write_target_hidden_kv`` as gfx942 runs it (the
per-layer path: an FP8 ``qkv_proj`` cannot be sliced), everything after the gather:

    norm    (a row): ``hidden_norm``, SGLang's ``_gemma_rmsnorm_kernel`` over 6144
            columns -> X (bf16), read by every layer.
    proj    (layer, 16 columns): the K and V columns (2048 .. 2303) of the layer's
            ``qkv_proj`` for every row (``fp8.linear_cols``; a column's sums do not
            depend on which columns a task takes, so these are the whole GEMM's).
    store   (row, layer), a wave: the K head norm (``_gemma_rmsnorm_kernel`` over 128
            columns), RoPE (``sgl_kernel.rotary_embedding`` on bf16 with the bf16 copy
            of the cos / sin cache), then K and V into the pool rows of the request's
            committed rows (``set_kv_buffer_prefix_valid_tiled``: row j of a request is
            written iff j < its commit length).

``fc`` itself (a bf16 GEMM of hipBLASLt over 94 MB of weight a rank) and its gather stay
SGLang's: their sums cannot be reproduced bit for bit, and the pool must hold the same
bytes whichever path wrote a row.

Every stage is SGLang's arithmetic operation for operation, so the pool bytes are its
own. The order of a norm's sum of squares is what Triton emits for the kernel: at
6144 columns a thread of 8 consecutive values ((e0 + e2) + (e4 + e6)) + ((e1 + e3) +
(e5 + e7)), 64 threads a wave folded by xor 8, 4, 2, 1, 16, 32, the 16 waves by xor
8, 4, 2, 1; at 128 columns two waves of 64 values folded the same way, then added. The
squares of bf16 values are exact in f32, so only the order of the additions matters.
Then ``rstd = 1 / v_sqrt_f32(eps + sum / n)`` with IEEE divisions and ``bf16((rstd *
x) * (w + 1))``.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import Int32, Int64, T, as_ir_value

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.ops import (
    CM_DEV,
    bf_hi,
    bf_lo,
    butterfly,
    load_ptr64,
    rsrc,
    uniform,
    wait_vmem,
    xshfl,
)
from sgl_amd_mono.common.plan import (
    THREADS,
    WAVES,
    kernel_sources,
    key_tuple,
    pair_layout,
)
from sgl_amd_mono.common.sync import Mailbox, sreg
from sgl_amd_mono.minimax_m31.gfx942 import fp8

SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

HIDDEN = 6144
D = 128  # head dim: a rank's K and V are one head each
QS = 2048  # a rank's q columns of qkv_proj: K follows, then V
QKV = QS + 2 * D
LAYERS = 5
VPR = 8  # verify rows a request
ROT = 64  # rotary dims of a head: cos [32] then sin [32] a position, f32
EPS = 1e-6
KV_ROW = D * 2  # bytes of a pool row
# the per-layer address table (int64 [LAYERS, LT_COLS]): qkv weight, its block
# scales, the K norm weight (bf16 [D]), the pool's K rows, its V rows
LT_W, LT_WS, LT_KNORM, LT_KPOOL, LT_VPOOL, LT_COLS = 0, 1, 2, 3, 4, 5
SH = fp8.Fp8Shape(n=QKV, k=HIDDEN, nt=1)
PROJ_TILES = 2 * D // fp8.TILE  # 16-column tiles of K and V a layer
PROJ_TASKS = LAYERS * PROJ_TILES
# Triton's reduction of a wave of 64 partial sums (DPP row shifts, then the rows)
WAVE_FOLD = (8, 4, 2, 1, 16, 32)
NAN_TRITON = 0x7FFF  # the bf16 Triton's fptrunc stores for a NaN
NAN_C10 = 0x7FC0  # c10::BFloat16's (sgl_kernel's rotary embedding)
_INF = 0x7F800000


def traced(fn):
    """FlyDSL's AST rewriting on a helper, so its ``if`` over traced values lowers to
    control flow (a kernel rewrites only its own body)."""
    return ASTRewriter.transform(fn)


class DraftKvBuild(msgspec.Struct, frozen=True):
    """The draft KV write of one width; every field is a scalar of the JIT cache key
    (``plan.key_tuple``)."""

    rows: int  # VPR x the step's requests
    launches: int = 1  # launches a step that tag from this epoch


def requests(rows: int) -> int:
    if rows % VPR or not 1 <= rows // VPR <= 4:
        raise ValueError(f"the draft KV write takes 8, 16, 24 or 32 rows, not {rows}")
    return rows // VPR


def store_tasks(rows: int) -> int:
    """Workgroups of the store stage: a wave a (row, layer)."""
    return -(-rows * LAYERS // WAVES)


def scratch_layout(rows: int) -> dict[str, tuple[int, int]]:
    """Scratch regions, name -> (byte offset, bytes): the norm's and the projection's
    flags (tagged pairs), X (bf16 [rows, HIDDEN]) and the K | V columns (bf16 [rows,
    LAYERS, 2 D])."""
    requests(rows)
    out = pair_layout([("nflag", rows), ("pflag", PROJ_TASKS)], align=256)
    off = -(-max(o + b for o, b in out.values()) // 256) * 256
    for name, nbytes in (("xn", rows * HIDDEN * 2), ("kv", rows * LAYERS * 2 * D * 2)):
        out[name] = (off, nbytes)
        off += -(-nbytes // 256) * 256
    return out


def scratch_bytes(rows: int) -> int:
    return max(o + b for o, b in scratch_layout(rows).values())


# ---------------------------------------------------------------- arithmetic
def _ld(addr, i, n=1, dtype=fx.Int32, cm=0, nbytes=None, mask=None):
    """``n`` (1, 2, 4) elements of ``dtype`` at element ``i`` of the wave-uniform
    address ``addr``; a lane whose ``mask`` is false reads zeros (``nbytes`` bounds the
    buffer)."""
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


def _hw_sqrt(x):
    """v_sqrt_f32, the instruction Triton's ``tl.sqrt`` is on this target."""
    return fx.Float32(rocdl.sqrt(T.f32, as_ir_value(fx.Float32(x))))


def _bf16_bits(v, nan):
    """The bf16 of an f32 in the low half of an Int32: nearest even, a NaN ``nan``."""
    u = fx.Float32(v).bitcast(fx.Int32)
    near = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
    return fx.Int32(((u & 0x7FFFFFFF) > _INF).select(fx.Int32(nan), near))


def _f32_of(bits):
    """The f32 of a bf16 held in the low half of an Int32."""
    return (fx.Int32(bits) << 16).bitcast(fx.Float32)


def _rstd(ssq, n: int):
    """1 / sqrt(eps + ssq / n), as ``_gemma_rmsnorm_kernel`` computes it."""
    var = ssq / fx.Float32(float(n))
    return fx.Float32(1.0) / _hw_sqrt(fx.Float32(EPS) + var)


def _normed(x, rstd, w):
    return (rstd * x) * (w + fx.Float32(1.0))


def _thread_ssq(words):
    """A Triton thread's 8 consecutive bf16 (4 dwords): the sum of their squares in
    the order Triton emits, ((e0 + e2) + (e4 + e6)) + ((e1 + e3) + (e5 + e7))."""
    lo = [bf_lo(fx.Int32(w)) for w in words]
    hi = [bf_hi(fx.Int32(w)) for w in words]
    even = (lo[0] * lo[0] + lo[1] * lo[1]) + (lo[2] * lo[2] + lo[3] * lo[3])
    odd = (hi[0] * hi[0] + hi[1] * hi[1]) + (hi[2] * hi[2] + hi[3] * hi[3])
    return even + odd


def _norm_words(words, rstd, wwords):
    """4 dwords of x and of the norm weight -> the 4 dwords of the normed bf16."""
    out = []
    for xw, ww in zip(words, wwords):
        xw, ww = fx.Int32(xw), fx.Int32(ww)
        a = _bf16_bits(_normed(bf_lo(xw), rstd, bf_lo(ww)), NAN_TRITON)
        b = _bf16_bits(_normed(bf_hi(xw), rstd, bf_hi(ww)), NAN_TRITON)
        out.append(a | (b << 16))
    return fx.Vector.from_elements(out, fx.Int32)


def _words(v):
    return [v[e] for e in range(4)]


def _half_f32(word, half):
    """The bf16 ``half`` (0 low, 1 high; a lane value) of a dword, as f32."""
    word = fx.Int32(word)
    return _f32_of((half == 0).select(word & 0xFFFF, (word >> 16) & 0xFFFF))


def _r16(v, nan):
    """An f32 rounded to bf16, as f32."""
    return _f32_of(_bf16_bits(v, nan))


def _emit_kv(kv, layer):
    """``emit`` of ``fp8.linear_cols`` for a layer's K | V columns: bf16 [rows,
    LAYERS, 2 D] at ``kv``, read by the store stage."""

    def emit(row, col, word):
        _st(kv, (row * LAYERS + layer) * D + (col - QS) // 2, word, cm=CM_DEV)

    return emit


# ---------------------------------------------------------------- hidden_norm
@traced
def stage_norm(c, r):
    """Row ``r``: X = hidden_norm(row) -> scratch, then the row's flag. A thread is
    Triton's threads ``tid`` and ``tid + 512`` (16 waves of 64 there)."""
    a = c["args"]
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    row_bytes = HIDDEN * 2
    xr = a["x"] + fx.Int64(r) * fx.Int64(row_bytes)
    upper = tid < (HIDDEN // 8 - THREADS)
    x0 = _ld(xr, 4 * tid, 4)
    x1 = _ld(xr, 4 * (tid + THREADS), 4, nbytes=row_bytes, mask=upper)
    w0 = _ld(a["hnorm_w"], 4 * tid, 4)
    w1 = _ld(a["hnorm_w"], 4 * (tid + THREADS), 4, nbytes=row_bytes, mask=upper)
    # Triton's waves ``wave`` and ``wave + 8``, then the xor 8 step of its 16 waves
    s0 = butterfly(_thread_ssq(_words(x0)), WAVE_FOLD)
    s1 = butterfly(_thread_ssq(_words(x1)), WAVE_FOLD)
    part = s0 + s1
    if lane == 0:
        fx.ptr_store(part, red + wave)
    gpu.barrier()
    p = [fx.ptr_load(red + v) for v in range(WAVES)]
    ssq = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]))
    rstd = _rstd(ssq, HIDDEN)
    xn = c["xn"] + fx.Int64(r) * fx.Int64(row_bytes)
    _st(xn, 4 * tid, _norm_words(_words(x0), rstd, _words(w0)), cm=CM_DEV)
    _st(
        xn,
        4 * (tid + THREADS),
        _norm_words(_words(x1), rstd, _words(w1)),
        cm=CM_DEV,
        mask=upper,
        nbytes=row_bytes,
    )
    wait_vmem()
    gpu.barrier()
    if tid == 0:
        c["mb"].put(c["nflag"], r, fx.Int32(1))


# ---------------------------------------------------------------- K / V columns
@traced
def stage_proj(c, task):
    """Task ``task`` = layer x PROJ_TILES + tile: 16 of the layer's K | V columns of
    every row -> scratch, then the task's flag."""
    a = c["args"]
    tid, rows = c["tid"], c["rows"]
    layer = task // PROJ_TILES
    tile = task % PROJ_TILES
    if tid < rows:
        c["mb"].poll([(c["nflag"], tid, 1)])
    gpu.barrier()
    w = load_ptr64(a["ltab"], layer * LT_COLS + LT_W)
    ws = load_ptr64(a["ltab"], layer * LT_COLS + LT_WS)
    fp8.linear_cols(
        tid,
        SH,
        rows,
        fp8.global_rows(c["xn"], HIDDEN, cm=CM_DEV),
        w,
        ws,
        QS // fp8.TILE + tile,
        c["pool"],
        _emit_kv(c["kv"], layer),
    )
    wait_vmem()
    gpu.barrier()
    if tid == 0:
        c["mb"].put(c["pflag"], task, fx.Int32(1))


# ---------------------------------------------------------------- norm, RoPE, store
@traced
def stage_store(c, task):
    """A wave a (row, layer): wave ``w`` of task ``task`` takes pair ``task x 8 + w``
    = row x LAYERS + layer. Lane i holds K dims i and 64 + i."""
    a = c["args"]
    lane, wave, rows = c["lane"], c["wave"], c["rows"]
    pair = uniform(task * WAVES + wave)
    live = pair < rows * LAYERS
    pair = fx.min(pair, fx.Int32(rows * LAYERS - 1))
    row = pair // LAYERS
    layer = pair % LAYERS
    c["mb"].poll([(c["pflag"], layer * PROJ_TILES + t, 1) for t in range(PROJ_TILES)])

    commit = uniform(_ld(a["commit_lens"], row // VPR))
    write = live & ((row % VPR) < commit)
    slot = uniform(_ld(a["locs"], row * 2))
    slot = fx.min(fx.max(slot, fx.Int32(0)), a["slots"] - 1)
    pos = uniform(_ld(a["positions"], row * 2))
    pos = fx.min(fx.max(pos, fx.Int32(0)), a["max_pos"] - 1)
    kpool = load_ptr64(a["ltab"], layer * LT_COLS + LT_KPOOL) + fx.Int64(
        slot
    ) * fx.Int64(KV_ROW)
    vpool = load_ptr64(a["ltab"], layer * LT_COLS + LT_VPOOL) + fx.Int64(
        slot
    ) * fx.Int64(KV_ROW)
    knorm = load_ptr64(a["ltab"], layer * LT_COLS + LT_KNORM)
    kvrow = c["kv"] + fx.Int64(pair) * fx.Int64(2 * D * 2)
    cs = a["cos_sin"] + fx.Int64(pos) * fx.Int64(ROT * 4)

    half = lane % 2
    d2 = lane // 2
    k_lo = _half_f32(_ld(kvrow, d2, cm=CM_DEV), half)
    k_hi = _half_f32(_ld(kvrow, D // 4 + d2, cm=CM_DEV), half)
    g_lo = _half_f32(_ld(knorm, d2), half)
    g_hi = _half_f32(_ld(knorm, D // 4 + d2), half)
    ssq = butterfly(k_lo * k_lo, WAVE_FOLD) + butterfly(k_hi * k_hi, WAVE_FOLD)
    rstd = _rstd(ssq, D)
    n_lo = _f32_of(_bf16_bits(_normed(k_lo, rstd, g_lo), NAN_TRITON))
    hi_bits = _bf16_bits(_normed(k_hi, rstd, g_hi), NAN_TRITON)

    # RoPE over dims 0 .. 63: lane i < 32 holds x of pair i, lane 32 + i its y
    is_x = lane < ROT // 2
    other = xshfl(n_lo, 32)
    x = is_x.select(n_lo, other)
    y = is_x.select(other, n_lo)
    cosv = _r16(_ld(cs, lane % 32, dtype=fx.Float32), NAN_C10)
    sinv = _r16(_ld(cs, 32 + lane % 32, dtype=fx.Float32), NAN_C10)
    rot = is_x.select(
        _r16(x * cosv, NAN_C10) - _r16(y * sinv, NAN_C10),
        _r16(y * cosv, NAN_C10) + _r16(x * sinv, NAN_C10),
    )
    lo_bits = _bf16_bits(rot, NAN_C10)

    even = write & (half == 0)
    _st(kpool, d2, lo_bits | (xshfl(lo_bits, 1) << 16), mask=even, nbytes=KV_ROW)
    _st(
        kpool,
        D // 4 + d2,
        hi_bits | (xshfl(hi_bits, 1) << 16),
        mask=even,
        nbytes=KV_ROW,
    )
    _st(vpool, lane, _ld(kvrow, D // 2 + lane, cm=CM_DEV), mask=write, nbytes=KV_ROW)


# ---------------------------------------------------------------- the launch
def kernel_name(key: DraftKvBuild) -> str:
    return f"minimax_m31_gfx942_draft_kv_r{key.rows}"


def build_draft_kv(key: DraftKvBuild):
    """``launch(x, hnorm_w, ltab, cos_sin, max_pos, positions, locs, commit_lens,
    slots, scratch, epoch, ordinal, stream)``.

    x: bf16 [rows, HIDDEN], the gathered ``fc`` projection (``hidden_norm``'s input).
    hnorm_w: ``hidden_norm.weight``, bf16 [HIDDEN]. ltab: int64 [LAYERS, LT_COLS]
    addresses a layer (``LT_*``): the qkv weight as SGLang loaded it (e4m3fnuz [QKV,
    HIDDEN], (16, 16) preshuffled), its f32 block scales, ``k_norm.weight`` (bf16
    [D]) and the layer's K and V pool rows (bf16 [slots, 1, D]). cos_sin: the rotary
    cache, f32 [max_pos, ROT]. positions, locs: int64 a row (its position, its pool
    row); commit_lens: int32 a request. scratch: ``scratch_bytes(rows)`` bytes.
    epoch: the guard block (``common.guard``), word 0 the step; ``ordinal``: this
    launch among the step's ``key.launches``.
    """
    rows = key.rows
    n_norm, n_store = rows, store_tasks(rows)
    grid = n_norm + PROJ_TASKS + n_store
    layout = scratch_layout(rows)
    keyed = key_tuple(key, SOURCES)

    @fx.struct
    class Lds:
        pool: fx.Array[fx.Float32, SH.lds_words, 16]

    @flyc.kernel(name=kernel_name(key), known_block_size=[THREADS, 1, 1])
    def kdraftkv(
        x: Int64,
        hnorm_w: Int64,
        ltab: Int64,
        cos_sin: Int64,
        max_pos: Int32,
        positions: Int64,
        locs: Int64,
        commit_lens: Int64,
        slots: Int32,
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
                "rows": rows,
                "tid": tid,
                "lane": tid % 64,
                "wave": tid // 64,
                "pool": lds.pool.ptr,
                "red": lds.pool.ptr,
                "mb": Mailbox(tag),
                "nflag": sreg(scratch, layout["nflag"][0], "nflag"),
                "pflag": sreg(scratch, layout["pflag"][0], "pflag"),
                "xn": scratch + fx.Int64(layout["xn"][0]),
                "kv": scratch + fx.Int64(layout["kv"][0]),
                "args": {
                    "x": x,
                    "hnorm_w": hnorm_w,
                    "ltab": ltab,
                    "cos_sin": cos_sin,
                    "max_pos": max_pos,
                    "positions": positions,
                    "locs": locs,
                    "commit_lens": commit_lens,
                    "slots": slots,
                },
            }
            if bid < n_norm:
                stage_norm(c, bid)
            if (bid >= n_norm) & (bid < n_norm + PROJ_TASKS):
                stage_proj(c, bid - n_norm)
            if bid >= n_norm + PROJ_TASKS:
                stage_store(c, bid - (n_norm + PROJ_TASKS))

    @flyc.jit
    def launch(
        x: Int64,
        hnorm_w: Int64,
        ltab: Int64,
        cos_sin: Int64,
        max_pos: Int32,
        positions: Int64,
        locs: Int64,
        commit_lens: Int64,
        slots: Int32,
        scratch: Int64,
        epoch: Int64,
        ordinal: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kdraftkv(
            x,
            hnorm_w,
            ltab,
            cos_sin,
            max_pos,
            positions,
            locs,
            commit_lens,
            slots,
            scratch,
            epoch,
            ordinal,
        ).launch(grid=(grid,), block=(THREADS,), stream=stream)

    return launch
