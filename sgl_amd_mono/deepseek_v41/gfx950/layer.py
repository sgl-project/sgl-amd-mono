# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build K1 (attention seam and front), K2 (attention back, seam, MoE and TP
all-reduces) and the FFN launch (seam, MoE and TP all-reduce)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.math import fma
from flydsl.expr.typing import Int32, Int64, T, as_ir_value

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.epoch import (
    EPOCH_MARKS,
    epoch_begin,
    epoch_end,
    gstore,
    kernel_symbol,
)
from sgl_amd_mono.common.mx import FP8_MAX, clamp_fp8, code_ceil
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_SYS,
    batched_rounds,
    bf2_f32,
    bf16_pair,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    first_rounds,
    fp8_pack4,
    mfma_bf16,
    peer_bases,
    rsrc,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    first_task,
    kernel_sources,
    key_tuple,
)
from sgl_amd_mono.common.stamps import TL_POINTS, stamp, timeline_row
from sgl_amd_mono.common.sync import (
    Mailbox,
    poll_sent,
    preg,
    publish,
    put_sent,
    sent_ix,
    sent_sum,
    sent_word,
    sreg,
)

from .attention import back as mb_back
from .attention import front as mb_front
from .attention import index_query
from .attention.plan import (
    COPIES,
    Q_RANK,
    ROWS,
    WINDOW,
    WQKV_TASKS,
    Dims,
    back_scratch,
    front_scratch,
    wqkv_split,
)
from .stages import moe, seam
from .stages.dims import Dims as StageDims
from .stages.gemv import ld_bf, plus, token_tiles
from .stages.moe_shape import EXPERTS, SORT_NETS, TOPK, MoeBuild, route_shape
from .stages.router import PARTS as ROUTER_PARTS
from .stages.router import ROWS as ROUTER_ROWS
from .stages.router import _k0s as router_k0s
from .token_par import (
    own_view,
    peer_layout,
    peer_offsets,
)

SOURCES = kernel_sources(__name__)

_STREAM = fx.Stream(None)
MAX_TOKENS = 48
HIDDEN = seam.HIDDEN
X_WORDS = HIDDEN // 4
X_GROUPS = HIDDEN // 32
SLICES = seam.SLICES
# K1 and the MoE share the MXFP8 x region (plain words in both); other names get one region each
SHARED_REGIONS = ("x8", "x8s")
COUNTER_WORDS = 2 * 256  # the MoE's ug queue and down counts, a word a slot
COUNTERS = ("ugq", "dq")
# epoch buffer words: the epoch, one mark per CTA, then the MoE counters on their own lines
EPOCH_COUNTERS = -(-(EPOCH_MARKS + BLOCKS) // 64) * 64
EPOCH_WORDS = EPOCH_COUNTERS + COUNTER_WORDS


class MonoBuild(msgspec.Struct, frozen=True):
    tokens: int
    tp: int
    kt: bool = False  # K1 also writes K2's key table
    # K1 folds the owed post into the residual; off on the first layer and after an Engram write
    fold: bool = True
    # an index source: K1 hands normed and qr to SGLang's indexer, K2 builds the key table
    index: bool = False
    # K2's keys include top-k compressed rows (compress ratio 1 or 2), not only the window
    compressed: bool = True
    # SGLANG_AMD_MONO_FAULT_INJECT: the wait to stall at (0: none) after fault_after launches
    fault_site: int = 0
    fault_after: int = 0
    # the route and window: the target's, or the DSpark draft's (``DSV41MonoRunner``)
    experts: int = EXPERTS
    topk: int = TOPK
    ug_groups: int = 2
    swa_width: int = WINDOW
    # SGLANG_AMD_MONO_TIMELINE: each CTA marks its stages in a scratch timeline
    timeline: bool = False
    # token parallel (``token_par``): each rank's seam, norm and qkv on its own rows
    tok_par: bool = False
    # K1 also computes an index source's index query, where ``index_query.fused``
    iq: bool = False
    # wqkv, wq_b and wo_b in SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE's (16, 16) layout; wo_a row-major
    shuffled: bool = False
    # K2 pushes wo_b's partials to the ATTN region as tagged pairs (the FFN launch's form), where
    # check_k2 reads them back, not as sentinel words to ATTNS (consumed by K2's own FFN seam)
    tagged_attn: bool = False


ROUTE = ("experts", "topk", "ug_groups", "swa_width")


def route_of(key: MonoBuild) -> dict:
    return {f: getattr(key, f) for f in ROUTE}


def _variant(key: MonoBuild) -> dict:
    """A kernel name's route parameters, where they are not the target's."""
    base = MonoBuild(key.tokens, key.tp)
    short = {"experts": "e", "topk": "k", "ug_groups": "u", "swa_width": "w"}
    out = {short[f]: v for f, v in route_of(key).items() if v != getattr(base, f)}
    return (
        out
        | ({"tl": 1} if key.timeline else {})
        | ({"p": 1} if key.tok_par else {})
        | ({"sh": 1} if key.shuffled else {})
    )


def _moe_key(key: MonoBuild) -> MoeBuild:
    return MoeBuild(key.tokens, key.tp, key.experts, key.topk, key.ug_groups)


def _front_key(key: MonoBuild):
    return mb_front.FrontBuild(
        key.tokens, key.tp, key.kt, key.swa_width, shuffled=key.shuffled
    )


def _back_key(key: MonoBuild):
    # 0: the window only (compress ratio 0); 1: also top-k compressed rows
    return mb_back.BackBuild(
        key.tokens,
        key.tp,
        1 if key.compressed else 0,
        shuffled=key.shuffled,
        window=key.swa_width,
    )


def scratch_layout(s: int, tp: int, timeline: bool = False, **route) -> dict:
    """Return each scratch region of width s -> (byte offset, bytes), without overlap."""
    d = Dims(tp)
    out: dict = {}
    off = 0

    def place(regions):
        nonlocal off
        base = off
        for name, (o, n) in regions.items():
            assert name not in out or name in SHARED_REGIONS, name
            out[name] = (base + o, n)
        off = max(off, base + max(o + n for o, n in regions.values()))
        off = -(-off // 256) * 256

    place(front_scratch(s, d))
    place(seam.scratch_layout(s))
    place(back_scratch(s, d, start=0))
    regions = moe.scratch_layout(_moe_key(MonoBuild(s, tp, **route))).items()
    mr = {n: v for n, v in regions if n not in COUNTERS}
    lo = min(o for o, _ in mr.values())
    place({n: (o - lo, n_) for n, (o, n_) in mr.items()})
    place({"normed": (0, s * HIDDEN * 2), "xrdy_moe": (s * HIDDEN * 2 + 256, s * 8)})
    place(
        {"iwp": (0, -(-s // 16) * IWP_PAIRS * 8)}
    )  # an index source's late head weights
    if timeline:
        place({"timeline": (0, BLOCKS * TL_POINTS * 8)})
    return out


def scratch_bytes(
    s: int = MAX_TOKENS, tp: int = 2, timeline: bool = False, **route
) -> int:
    return max(o + n for o, n in scratch_layout(s, tp, timeline, **route).values())


def peer_half_bytes(tp: int) -> int:
    """One parity's peer regions (``token_par.peer_layout``)."""
    return max(o + n for o, n in peer_layout(MAX_TOKENS, tp).values())


def _epoch(epoch):
    return fx.Int32(bo.buffer_load(rsrc(epoch), 0, vec_width=1, dtype=T.i32))


# ---------------------------------------------------------------- K1


@flyc.jit
def store_x8(c, t, col, ys, live):
    """Store the seam's norm output at ``col`` as MXFP8 X8 / X8S for the front."""
    amax = abs(ys[0])
    for y in ys[1:]:
        amax = fx.max(amax, abs(y))
    code = moe.vllm_mx_code(butterfly(amax, (1, 2), fx.max))
    mul = ((254 - code) << 23).bitcast(fx.Float32)
    w0 = fp8_pack4(*[clamp_fp8(ys[i] * mul) for i in range(4)])
    w1 = fp8_pack4(*[clamp_fp8(ys[4 + i] * mul) for i in range(4)])
    if live:
        bo.buffer_store(
            fx.Vector.from_elements([w0, w1], fx.Int32),
            rsrc(c["x8"]),
            t * X_WORDS + col // 4,
            cache_modifier=CM_DEV,
        )
        if c["tid"] % 4 == 0:
            bo.buffer_store(
                code, rsrc(c["x8s"]), t * X_GROUPS + col // 32, cache_modifier=CM_DEV
            )


@flyc.jit
def publish_x8(c, t):
    """Token t's two XRDY flags (one a wqkv K half), in each of their copies, once
    its X8 / X8S landed."""
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if c["tid"] < 2 * COPIES:
        c["mb"].put(
            c["xrdy"],
            (c["tid"] // 2) * c["xrdy_stride"] + 2 * t + c["tid"] % 2,
            fx.Int32(1),
        )
    gpu.barrier()


# the head weights: a row tile's head tile on one CTA, its splits but the last IW_SPLITS -
# WAVES a wave each, and the last ones' chains (both head tiles) on a third CTA, which
# hands its partials over in IWP. A wave issues its chain's weights before the wait on
# the rows, then all of its row loads: one round trip after the rows land.
IW_TASKS = 3  # CTAs a row tile
ROUTER_TOUCH = True
IW_LATE = index_query.IW_SPLITS - WAVES  # the splits on the third CTA
IWP_PAIRS = (
    2 * IW_LATE * 16 * 16
)  # a row tile's late partials: (head tile, split, head, row)


def _iw_chain(c, x, w, t0, n, split, ht, wait):
    """``index_query._iw_chains`` of one split, bit for bit, with every load issued
    before its MFMAs (there each MFMA waited on its own loads), the weights before
    ``wait()`` (the CTA's wait on the rows): the partial, D[row 4 (lane / 16) + q][head
    lane % 16]."""
    lane = c["lane"]
    row = lane % 16
    k8 = 8 * (lane // 16)
    live = row < n
    t = plus(t0, fx.min(row, n - 1))
    rx, rw = rsrc(x), rsrc(w)
    ks = [
        split * index_query.IW_SPLIT + st * 32 + k8
        for st in range(index_query.IW_STEPS)
    ]
    wvs = [
        fx.Vector(
            bo.buffer_load(
                rw, ((16 * ht + row) * HIDDEN + k) // 2, vec_width=4, dtype=T.i32
            )
        )
        for k in ks
    ]
    wait()
    xvs = [
        fx.Vector(
            bo.buffer_load(
                rx,
                (t * HIDDEN + k) // 2,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        for k in ks
    ]
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for xv, wv in zip(xvs, wvs):
        xv = live.select(xv, fx.Vector.filled(4, 0, fx.Int32))
        acc = mfma_bf16(xv.bitcast(fx.BFloat16), wv.bitcast(fx.BFloat16), acc)
    return acc


@flyc.jit
def stage_iw_late(c, x, w, t0, n, tile, wait):
    """The row tile's late splits of both head tiles into IWP, a wave each (the other
    waves repeat them, so every wave reaches ``wait``'s barrier)."""
    lane, wave = c["lane"], c["wave"]
    u = wave % (2 * IW_LATE)
    ht, j = u // IW_LATE, u % IW_LATE
    acc = _iw_chain(c, x, w, t0, n, WAVES + j, ht, wait)
    if wave < 2 * IW_LATE:
        # pairs (head, row 4 (lane / 16) ..): the lane's 4 in two 16 B stores
        at = ((tile * 2 + ht) * IW_LATE + j) * 256 + (lane % 16) * 16 + 4 * (lane // 16)
        for q in range_constexpr(0, 4, 2):
            words = [acc[q].bitcast(fx.Int32), acc[q + 1].bitcast(fx.Int32)]
            c["mb"].put_words(c["iwp"], at + q, words)


@flyc.jit
def stage_iw(c, x, w, out, scale, t0, n, ht, tile, lds, wait, push=None):
    """``index_query.stage_iw``, bit for bit: split ``wave`` here, the late ones from
    IWP, summed in split order into ``out``."""
    tid, lane, wave = c["tid"], c["lane"], c["wave"]
    heads, splits = index_query.HEADS, index_query.IW_SPLITS
    part = _iw_chain(c, x, w, t0, n, wave, ht, wait)
    for q in range_constexpr(4):
        r = 4 * (lane // 16) + q
        fx.ptr_store(
            part[q].bitcast(fx.Int32), lds + ((wave * 16 + r) * 16 + lane % 16)
        )
    # a thread a late partial: (split, head, row) -> lds [split][row][head]
    j, h, r = tid // 256, (tid // 16) % 16, tid % 16
    (v,) = c["mb"].poll([(c["iwp"], ((tile * 2 + ht) * IW_LATE) * 256 + tid, 1)])
    fx.ptr_store(v[0], lds + (((WAVES + j) * 16 + r) * 16 + h))
    gpu.barrier()
    if tid < n * 8:
        r, h = tid // 8, 2 * (tid % 8)
        ws = []
        for d in range_constexpr(2):
            acc = fx.ptr_load(lds + (r * 16 + h + d)).bitcast(fx.Float32)
            for sp in range_constexpr(1, splits):
                at = (sp * 16 + r) * 16 + h + d
                acc = acc + fx.ptr_load(lds + at).bitcast(fx.Float32)
            ws.append(bf16_round(bf16_round(acc) * scale))
        word = (
            fx.Vector.from_elements(ws, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]
        )
        row = plus(t0, r)
        bo.buffer_store(word, rsrc(out), (row * heads + 16 * ht + h) // 2)
        if const_expr(push is not None):
            push(row, 16 * ht + h, ws[0], ws[1])
    gpu.barrier()


def wqb_touch(c, wqb, tp):
    """Load this CTA's wq_b weight rows (``front.run_front``'s tasks bid + BLOCKS i, 16 rows
    of Q_RANK bytes each, in both layouts) so they sit in the caches when its wq_b loads
    issue, late on a CTA whose head weights ran first; ``wqb_sink`` keeps the loads."""
    per = Dims(tp).wqb_tasks // BLOCKS
    task_bytes = ROWS * Q_RANK
    lines = task_bytes // 16
    r = rsrc(wqb)
    out = []
    for i in range_constexpr(per):
        base = (c["bid"] + BLOCKS * i) * task_bytes
        for k in range_constexpr(-(-lines // THREADS)):
            u = fx.min(c["tid"] + THREADS * k, lines - 1)
            out.append(
                fx.Vector(
                    bo.buffer_load(r, (base + u * 16) // 4, vec_width=4, dtype=T.i32)
                )
            )
    return out


def wqb_sink(words):
    """Fold ``wqb_touch``'s words into one an empty asm statement takes, so the loads stay."""
    acc = fx.Int32(0)
    for v in words:
        for e in range_constexpr(4):
            acc = acc | v[e]
    llvm.inline_asm(None, [as_ir_value(acc)], "", "v", has_side_effects=True)


@flyc.jit
def run_iw(c, a, rows, iw0, lds, row0=0, push=None):
    """``index_query.run_iw``'s head weights on IW_TASKS CTAs a row tile from CTA ``iw0``."""
    assert IWP_PAIRS == 2 * THREADS
    tiles = -(-rows // 16)
    for task in range(first_task(c["bid"], iw0), IW_TASKS * tiles, BLOCKS):
        tile = task // IW_TASKS
        role = task % IW_TASKS
        t0 = tile * 16
        n = fx.min(fx.Int32(16), rows - t0)

        def wait(t0=t0, n=n):
            # the rows' norms published them (``xrdy``: two flags a row)
            if c["tid"] < 2 * n:
                c["mb"].poll([(c["xrdy"], 2 * t0 + fx.min(c["tid"], 2 * n - 1), 1)])
            gpu.barrier()

        x, w = a["normed_out"], a["iw_w"]
        if role == 2:
            stage_iw_late(c, x, w, plus(row0, t0), n, tile, wait)
        else:
            stage_iw(
                c, x, w, a["iw_out"], a["iw_scale"], plus(row0, t0), n, role, tile,
                lds, wait, push,
            )  # fmt: skip


# ---------------------------------------------------------------- the seam's slice
# ``seam.stage_slice``'s outputs, value for value, from fewer and wider memory operations:
# a thread a (token, column pair), its four streams' rows, comb row, post and pre mixes in
# one batch of loads, R_new stored as bf16 pairs and the layer input summed in registers
# (``seam.slice_input`` reread every value from LDS and the pre mix from memory after the
# barrier); the sums of squares and the mix projection are ``seam.stage_slice``'s.
SLICE_PAIRS = seam.COLS // 2  # a slice's column pairs a token
# LDS row strides of a slice's R_new (``rl``) and mix weights (``fl``): two words past KT,
# so the mix's 16 rows a read fall in 16 banks (KT words apart, they shared one)
RL_ROW = seam.KT + 2


def _i32(addr, i, width=1):
    """``width`` words at word ``i`` of buffer ``addr`` (one load)."""
    v = bo.buffer_load(rsrc(addr), i, vec_width=width, dtype=T.i32)
    return fx.Vector(v) if width > 1 else fx.Int32(v)


def slice_item_loads(c, c0, item):
    """Item ``item`` (token item / 16, column pair item % 16) of a slice at column c0:
    its loads that wait on nothing (rows, comb, post, pre)."""
    a = c["args"]
    t, col = item // SLICE_PAIRS, c0 + 2 * (item % SLICE_PAIRS)
    rows = [
        _i32(a["res_in"], ((t * seam.HC + h) * HIDDEN + col) // 2)
        for h in range(seam.HC)
    ]
    pre = _i32(a["pre_in"], t * seam.HC, 4)
    if const_expr(not c.get("fold", True)):
        return rows, None, None, None, pre
    comb = [
        _i32(a["comb_in"], t * seam.HC * seam.HC + 4 * k, 4) for k in range(seam.HC)
    ]
    post = _i32(a["post_in"], t * seam.HC, 4)
    # the owed sublayer output: K1's from memory, the FFN seam's from LDS (``stage_reduce``)
    pend = None
    if const_expr(c.get("pend_lds") is None):
        pend = _i32(a["pend"], (t * HIDDEN + col) // 2)
    return rows, comb, post, pend, pre


def slice_items_first(c, task):
    """The first batch of ``slice_items``' loads and the slice's mix weights, issued
    ahead of a wait they do not depend on (``seam.slice_prefetch``'s place)."""
    n = c["S"] * SLICE_PAIRS
    first = first_rounds(
        c["tid"], n, lambda i: slice_item_loads(c, task * seam.COLS, i)
    )
    return first, seam.slice_fn_loads(c, task)


@flyc.jit
def slice_item(c, task, item, got):
    """R_new of item ``item``'s two columns in its four streams, as ``seam.slice_row``,
    then its layer input pair as ``seam.slice_input``."""
    s, a, rl = c["S"], c["args"], c["rl"]
    c0 = task * seam.COLS
    t, cc = item // SLICE_PAIRS, 2 * (item % SLICE_PAIRS)
    col = c0 + cc
    rows, comb, post, pend_w, pre = got
    r = [bf2_f32(w) for w in rows]  # r[h][d]
    vs = []  # vs[o][d]
    for o in range_constexpr(seam.HC):
        pair = []
        for d in range_constexpr(2):
            if const_expr(not c.get("fold", True)):
                v = r[o][d]
            else:
                cm = [comb[h][o].bitcast(fx.Float32) for h in range(seam.HC)]
                if const_expr(pend_w is None):
                    pend = seam.pend_value(c, t, col + d, cc + d)
                else:
                    pend = bf2_f32(pend_w)[d]
                v = post[o].bitcast(fx.Float32) * pend + (r[0][d] * cm[0])
                for h in range_constexpr(1, seam.HC - 1):
                    v = v + cm[h] * r[h][d]
                if const_expr(c.get("sgl", False)):
                    v = bf16_round(v + cm[seam.HC - 1] * r[seam.HC - 1][d])
                else:
                    v = bf16_round(fma(cm[seam.HC - 1], r[seam.HC - 1][d], v))
            pair.append(v)
        vs.append(pair)
        bo.buffer_store(
            fx.Vector.from_elements(pair, fx.Float32)
            .to(fx.BFloat16)
            .bitcast(fx.Int32)[0],
            rsrc(a["res_out"]),
            ((t * seam.HC + o) * HIDDEN + col) // 2,
        )
        fx.ptr_store(
            fx.Vector.from_elements(pair, fx.Float32),
            rl + (t * RL_ROW + o * seam.COLS + cc),
        )
    # the layer input: bf16 R_new times pre, summed in stream order (``seam.slice_input``)
    outs, means = [], []
    for d in range_constexpr(2):
        acc = fx.Float32(0.0)
        total = fx.Float32(0.0)
        for h in range_constexpr(seam.HC):
            acc = acc + pre[h].bitcast(fx.Float32) * vs[h][d]
            total = vs[h][d] if h == 0 else total + vs[h][d]
        outs.append(acc)
        means.append(total * fx.Float32(1.0 / seam.HC))
    c["put_bf"](c["lin"], t * HIDDEN + col, outs)
    aux_on = c.get("aux_on")
    if const_expr(aux_on is not None):
        if aux_on:
            for k in range_constexpr(2):
                bo.buffer_store(
                    means[k].to(fx.BFloat16),
                    rsrc(a["aux_out"]),
                    t * a["aux_stride"] + col + k,
                )


def seam_lds(tokens: int, ffn: bool):
    """``seam.k1_lds`` / ``seam.ffn_lds`` with ``red`` holding every token tile's mix
    partials at once (``slice_mix``)."""
    red_words = WAVES * 2 * 64 * 4 * len(token_tiles(tokens))

    if ffn:

        @fx.struct
        class SeamLds:
            red: fx.Array[fx.Float32, red_words, 16]
            rl: fx.Array[fx.Float32, tokens * RL_ROW, 16]
            fl: fx.Array[fx.Float32, seam.MIX * RL_ROW, 16]
            pl: fx.Array[fx.Float32, tokens * seam.COLS, 16]

    else:

        @fx.struct
        class SeamLds:
            red: fx.Array[fx.Float32, red_words, 16]
            rl: fx.Array[fx.Float32, tokens * RL_ROW, 16]
            fl: fx.Array[fx.Float32, seam.MIX * RL_ROW, 16]

    return SeamLds


@flyc.jit
def slice_mix(c, task):
    """``seam.slice_mix`` of every token tile at once: the tiles' MFMAs, one barrier,
    then each (token, mix) summed over the waves in wave order."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rl, fl, red = c["rl"], c["fl"], c["red"]
    kw = seam.KT // WAVES
    tiles = token_tiles(s)
    tile_words = WAVES * 2 * 64 * 4
    for ti in range_constexpr(len(tiles)):
        t0, n = tiles[ti]
        tok = plus(t0, fx.min(lane % 16, n - 1))
        cs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
        for kk in range_constexpr(kw // 4):
            colk = wave * kw + lane // 16 + 4 * kk
            b = fx.ptr_load(rl + (tok * RL_ROW + colk))
            for h in range_constexpr(2):
                row = h * 16 + lane % 16
                av = fx.ptr_load(fl + (fx.min(row, seam.MIX - 1) * RL_ROW + colk))
                av = (row < seam.MIX).select(av, fx.Float32(0.0))
                ops = rocdl._split_mfma_operands([av, b, cs[h], 0, 0, 0])
                cs[h] = fx.Vector(
                    rocdl.mfma_f32_16x16x4f32(T.vec(4, T.f32), *ops).result
                )
        for h in range_constexpr(2):
            fx.ptr_store(
                cs[h], red + (ti * tile_words + ((wave * 2 + h) * 64 + lane) * 4)
            )
    gpu.barrier()
    for pas in range_constexpr(0, seam.MIX * s, THREADS):
        idx = plus(pas, tid)
        if idx < seam.MIX * s:
            # consecutive threads, consecutive tokens of one mix: their partials 4 words
            # apart (a token's mixes sat in 4 banks)
            j = idx // s
            t = idx % s
            ti = t // 16
            tl = t % 16
            h = j // 16
            ln = 16 * ((j % 16) // 4) + tl
            tot = fx.Float32(0.0)
            for w in range_constexpr(WAVES):
                at = ti * tile_words + ((w * 2 + h) * 64 + ln) * 4 + j % 4
                tot = tot + fx.ptr_load(red + at)
            c["put"](c["pmix"], (task * s + t) * seam.PART + j, tot)
    gpu.barrier()


@flyc.jit
def stage_slice(c, task, pre=None):
    """``seam.stage_slice`` on ``slice_item`` (``pre``: ``slice_items_first``)."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rl, fl = c["rl"], c["fl"]
    first, fn = (None, seam.slice_fn_loads(c, task)) if pre is None else pre
    batched_rounds(
        tid,
        s * SLICE_PAIRS,
        lambda i: slice_item_loads(c, task * seam.COLS, i),
        lambda i, got: slice_item(c, task, i, got),
        first=first,
    )
    for i in range_constexpr(len(fn)):
        e = tid + THREADS * i
        if e < seam.MIX * seam.KT:
            fx.ptr_store(fn[i], fl + (e // seam.KT * RL_ROW + e % seam.KT))
    gpu.barrier()
    # sum of squares: token t on wave t % WAVES, two columns a lane, a wave's tokens
    # loaded together and reduced side by side
    rounds = -(-s // WAVES)
    xs = []
    for k in range_constexpr(rounds):
        t = fx.min(wave + WAVES * k, s - 1)
        pair = fx.ptr_load(
            rl + (t * RL_ROW + 2 * lane), result_type=fx.Vector.make_type(2, fx.Float32)
        )
        xs.append((pair[0], pair[1]))
    sqs = [butterfly(x0 * x0 + x1 * x1, (32, 16, 8, 4, 2, 1)) for x0, x1 in xs]
    for k in range_constexpr(rounds):
        t = wave + WAVES * k
        if (lane == 0) & (t < s):
            c["put"](c["pmix"], (task * s + t) * seam.PART + seam.MIX, sqs[k])
    slice_mix(c, task)


@flyc.jit
def norm_rows(c, t):
    """``seam.stage_norm`` of token t, value for value, returning each chunk's (column,
    8 values, live) instead of handing them to a store: the caller stores them, publishes,
    and only then pushes them to the other ranks (a publish waits on every store before)."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a = c["args"]
    tt = fx.min(tid, 255)
    mine = tid < 256
    cols = [tt * 8 + 2048 * ch for ch in range(3)]
    at = [fx.min(cols[ch], HIDDEN - 8) for ch in range(3)]
    wts = [[ld_bf(a["norm_w"], at[ch] + j) for j in range(8)] for ch in range(3)]
    words = c["poll"](
        [
            (c["lin"], (t * HIDDEN + at[ch]) // 2 + k, 1)
            for ch in range(3)
            for k in range(4)
        ]
    )
    xs = []
    for ch in range_constexpr(3):
        v = []
        for k in range_constexpr(4):
            v += [bf_lo(words[4 * ch + k][0]), bf_hi(words[4 * ch + k][0])]
        xs.append([(cols[ch] < HIDDEN).select(x, fx.Float32(0.0)) for x in v])
    assert c.get("sgl", False)
    # SGLang's rmsnorm_fake_quant_row reduction tree, step for step
    e = [
        fma(xs[2][j], xs[2][j], fma(xs[0][j], xs[0][j], xs[1][j] * xs[1][j]))
        for j in range(8)
    ]
    acc = ((e[0] + e[2]) + (e[4] + e[6])) + ((e[1] + e[3]) + (e[5] + e[7]))
    acc = butterfly(acc, (8, 4, 2, 1, 16, 32))
    if (lane == 0) & mine:
        fx.ptr_store(acc, red + wave)
    gpu.barrier()
    # rstd = 1 / sqrt_rn(sum / K + eps), IEEE division and sqrt
    tot = butterfly(fx.ptr_load(red + lane % 4), (2, 1))
    var = tot / fx.Float32(float(HIDDEN)) + fx.Float32(seam.EPS)
    r = fx.Float32(1.0) / fmath.sqrt(var)
    out = []
    for ch in range_constexpr(3):
        ys = [bf16_round((xs[ch][j] * r) * wts[ch][j]) for j in range(8)]
        out.append((at[ch], ys, mine & (cols[ch] < HIDDEN)))
    gpu.barrier()
    return out


def k1_plan(key: MonoBuild):
    """K1's CTAs: this rank's rows and the first task of the norms, the gates, the index
    head weights and the qkv, and whether the head weights run before the wqkv."""
    plan = _k1_plan(key, past_wqkv=True)
    if key.iq and not plan[5]:
        # no room left for the head weights before the wqkv: the norms after the slices
        late = _k1_plan(key, past_wqkv=False)
        plan = late if late[5] else plan
    return plan


# the gates a CTA free of the slices, the wqkv, the norms and the head weights takes early
# (a token after another, from the norms on): at most this many, so its wq_b weights,
# issued after them, still land before q
EARLY_GATES = 3


def _k1_plan(key: MonoBuild, past_wqkv: bool):
    """``k1_plan``: (own_n, NORM0, GATE0, IW0, QKV0, early_iw, GATE_CTAS, early_gates):
    the gates on GATE_CTAS CTAs from GATE0 (BLOCKS: one a CTA), early (after the norms)
    or in the wait on q."""
    s, tp = key.tokens, key.tp
    # token parallel: the seam, wqkv and qkv on this rank's rows
    own_n = s // tp if key.tok_par else s
    split = wqkv_split(s, own_n)
    # front.run_front's CTAs of a wqkv unit: a split row tile's halves on two CTAs, else a
    # row tile's token tiles on CTAs task, task + WQKV_TASKS, ..
    wqkv_ctas = min(
        2 * WQKV_TASKS if split else WQKV_TASKS * len(token_tiles(own_n)), BLOCKS
    )
    iw = IW_TASKS * -(-own_n // 16) if key.iq else 0
    if (
        not split
        and past_wqkv
        and wqkv_ctas + own_n + iw <= BLOCKS
        and wqkv_ctas > SLICES
    ):
        # past one token tile the wqkv units take more CTAs than the slices: a wqkv CTA
        # issues its weights before the norm and its wq_b weights before the qkv, whose
        # waits then return behind them, so the norms and the qkv go past the wqkv's
        # CTAs, the head weights after them, and the gates on the CTAs left, early, where
        # there are enough, else past the slices in the wait on q
        NORM0 = QKV0 = wqkv_ctas
        IW0 = NORM0 + own_n
        free = BLOCKS - (IW0 + iw)
        if free * EARLY_GATES >= own_n:
            return own_n, NORM0, IW0 + iw, IW0, QKV0, bool(iw), free, True
        return own_n, NORM0, SLICES, IW0, QKV0, bool(iw), BLOCKS, False
    # the norms past the slices' CTAs (the wqkv waits on them), and past a split wqkv's
    NORM0 = 2 * WQKV_TASKS if split else SLICES
    GATE0 = NORM0 + own_n
    assert GATE0 + own_n <= BLOCKS
    # early: on CTAs with no slice, norm, gate or wqkv unit, the head weights wait only on
    # the norms, before the wqkv
    first_free = max(SLICES, GATE0 + own_n, wqkv_ctas)
    early_iw = bool(iw) and first_free + iw <= BLOCKS
    IW0 = first_free if early_iw else (GATE0 + own_n) % BLOCKS
    if early_iw:
        QKV0 = IW0 + iw if IW0 + iw + own_n <= BLOCKS else GATE0 + own_n
    else:
        QKV0 = IW0 + iw if GATE0 + 2 * own_n + iw <= BLOCKS else 0
    return own_n, NORM0, GATE0, IW0, QKV0, early_iw, BLOCKS, False


def build_mono_k1(key: MonoBuild):
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS
    layout = scratch_layout(s, tp, key.timeline, **route_of(key))
    fkey = _front_key(key)
    FrontLds = mb_front.front_lds(s, Dims(tp))
    own_n, NORM0, GATE0, IW0, QKV0, early_iw, GATE_CTAS, early_gates = k1_plan(key)
    iw_ctas = IW_TASKS * -(-own_n // 16)
    SeamLds = seam_lds(s, False)

    @fx.union
    class K1Lds:
        seam: SeamLds  # type: ignore[valid-type]
        front: FrontLds  # type: ignore[valid-type]

    # the index query here (``index_query``) only where it is reproduced
    assert not key.iq or (key.index and index_query.fused(s, key.tok_par)), key
    name = kernel_symbol(
        "dsv41_mono_k1",
        s=s,
        tp=tp,
        kt=key.kt,
        f=key.fold,
        i=key.index,
        **({"q": 1} if key.iq else {}),
        **_variant(key),
    )
    keyed = key_tuple(key, SOURCES)
    half = peer_half_bytes(tp)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k1(
        res_in: Int64,
        pend: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        attn_w: Int64,
        res_out: Int64,
        aux_out: Int64,
        aux_stride: Int32,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        wqkv: Int64,
        wqkv_s: Int64,
        qn_w: Int64,
        kvn_w: Int64,
        wqb: Int64,
        wqb_s: Int64,
        cos_sin: Int64,
        pos: Int64,
        slot: Int64,
        slot_words: Int32,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        swa_idx: Int64,
        swa_lens: Int64,
        topk: Int64,
        topk_lens: Int64,
        kt: Int64,
        klen: Int64,
        q: Int64,
        normed_out: Int64,
        qr_out: Int64,
        iq_w: Int64,
        iq_ws: Int64,
        iw_w: Int64,
        iw_scale: Int32,
        num_pos: Int32,
        iq_out: Int64,
        iqs_out: Int64,
        iw_out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
    ):
        _ = keyed
        # every wait runs under the guard, so a timeout flags every peer and stops the launch
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=tp,
                flags_offset=2 * half,
                fault_site=key.fault_site or None,
                fault_after=key.fault_after,
            )
        ):
            bid = fx.block_idx.x
            lds = fx.SharedAllocator().allocate(K1Lds)
            sl = lds.seam.peek()
            ep = _epoch(epoch)
            tag = (ep << 1) + 1
            fargs = {
                "x": 0,
                "x_stride": 0,
                "wqkv": wqkv,
                "wqkv_s": wqkv_s,
                "qn_w": qn_w,
                "kvn_w": kvn_w,
                "wqb": wqb,
                "wqb_s": wqb_s,
                "cos_sin": cos_sin,
                "pos": pos,
                "slot": slot,
                "slot_words": slot_words,
                "swa": swa,
                "swa_stride": swa_stride,
                "swa_block": swa_block,
                "swa_idx": swa_idx,
                "swa_lens": swa_lens,
                "topk": topk,
                "topk_lens": topk_lens,
                "kt": kt,
                "klen": klen,
                "q": q,
                "qr_out": qr_out,
                "normed_out": normed_out,
                "iq_w": iq_w,
                "iq_ws": iq_ws,
                "iw_w": iw_w,
                "iw_scale": iw_scale.bitcast(fx.Float32),
                "num_pos": num_pos,
                "iq_out": iq_out,
                "iqs_out": iqs_out,
                "iw_out": iw_out,
            }
            flayout = {n: layout[n] for n in front_scratch(s, Dims(tp))}
            c = mb_front.front_context(
                fkey, lds.front.peek(), fargs, scratch, tag, flayout
            )
            c["index"] = key.index
            if const_expr(key.iq):
                c["iq_chains"] = index_query.iq_chains(s)
                c["iwp"] = sreg(scratch, layout["iwp"][0], "iwp")
            if const_expr(key.timeline):
                c["tl"] = timeline_row(scratch, layout["timeline"][0], bid)
            amb = Mailbox(tag)
            tid = fx.thread_idx.x
            ca = {
                "S": s,
                "tid": tid,
                "bid": bid,
                "lane": tid % 64,
                "wave": tid // 64,
                "rl": sl.rl.ptr,
                "fl": sl.fl.ptr,
                "red": sl.red.ptr,
                "put": amb.put,
                "put_bf": amb.put_bf,
                "put_words": amb.put_words,
                "poll": amb.poll,
                "poll_masked": amb.poll_masked,
                "args": {
                    "res_in": res_in,
                    "pend": pend,
                    "post_in": post_in,
                    "comb_in": comb_in,
                    "pre_in": pre_in,
                    "hc_fn": hc_fn,
                    "hc_scale": hc_scale,
                    "hc_base": hc_base,
                    "norm_w": attn_w,
                    "res_out": res_out,
                    "post_out": post_out,
                    "comb_out": comb_out,
                    "pre_out": pre_out,
                    # DSpark's capture of this layer: its streams' mean (0: none), rows
                    # ``aux_stride`` elements apart (a column block of the packed captures)
                    "aux_out": aux_out,
                    "aux_stride": aux_stride,
                },
                "d": StageDims(tp),
                # SGLang's Triton boundary + rmsnorm arithmetic (seam.slice_row, stage_norm)
                "sgl": True,
                "fold": key.fold,
                # before own_view moves the row arguments
                "aux_on": aux_out != 0,
            }
            for region in ("lin", "pmix"):
                ca[region] = sreg(scratch, layout[region][0], region)
            t0 = 0
            if const_expr(key.tok_par):
                t0 = rank * own_n
                ca = own_view(ca, t0, own_n)
                ca["rank"] = rank
                par = fx.Int64(ep & 1) * fx.Int64(half)
                bases = [b + par for b in peer_bases(peers, tp)]
                pl = peer_offsets(s, tp)
                mb_front.token_par_context(c, own_n, t0, rank, bases, sym + par, pl)

            def head_weights():
                push = None
                if const_expr(key.tok_par):
                    cp = {"put_bf": amb.put_bf, "rank": rank, "d": ca["d"]}
                    push = lambda row, h, w0, w1: push_head_pair(  # noqa: E731
                        cp, bases, pl["iwg"], row, h, [w0, w1]
                    )
                run_iw(c, c["args"], own_n, IW0, c["xl"], t0, push)

            def early_head_weights():
                if first_task(bid, IW0) < iw_ctas:
                    touched = wqb_touch(c, wqb, tp)
                    head_weights()
                    wqb_sink(touched)

            def seam_slice():
                stamp(c, 32)
                for task in range(first_task(bid, 0), SLICES, BLOCKS):
                    stage_slice(ca, task)
                gpu.barrier()
                stamp(c, 33)
                if const_expr(key.iq and early_iw):
                    # CTAs with no slice, norm or wqkv unit: the head weights wait only on
                    # the norms, ahead of the wqkv's weights (none here) and wq_b's
                    early_head_weights()

            def store(t, col, ys, live):
                store_x8(c, t, col, ys, live)
                if const_expr(key.index):
                    # the normed input, SGLang's compressor and indexer's input
                    store_normed(normed_out, plus(t0, t), col, ys, live)

            def gates():
                first = first_task(bid, GATE0)
                if first < GATE_CTAS:
                    for t in range(first, own_n, GATE_CTAS):
                        seam.stage_gate(ca, t)

            def seam_norm():
                if const_expr(not key.iq and wqkv_split(s, own_n)):
                    # a wqkv CTA past the slices waits on x from here: it reads its wq_b
                    # rows meanwhile, so its wq_b loads (issued after its wqkv) hit its L2
                    if (bid >= SLICES) & (bid < 2 * WQKV_TASKS):
                        wqb_sink(wqb_touch(c, wqb, tp))
                for t in range(first_task(bid, NORM0), own_n, BLOCKS):
                    if const_expr(key.index and key.tok_par):
                        # the pushes to the other ranks after the publish, whose wait on
                        # this CTA's stores would otherwise wait on the link
                        rows = norm_rows(ca, t)
                        for col, ys, live in rows:
                            store_x8(c, t, col, ys, live)
                            store_normed(normed_out, plus(t0, t), col, ys, live)
                        publish_x8(c, t)
                        for col, ys, live in rows:
                            push_bf_sent(
                                ca, bases, pl["nbgs"], plus(t0, t), col, ys, live
                            )
                    else:
                        seam.stage_norm(ca, t, store)
                        publish_x8(c, t)
                gpu.barrier()
                if const_expr(early_gates):
                    # CTAs with no wqkv unit: their LDS is free until the qkv
                    gates()
                stamp(c, 34)

            def seam_gate():
                # only K2 reads the mixes, so they fill q's wait; the gate's LDS aliases the front's
                gpu.barrier()
                if const_expr(not early_gates):
                    gates()
                if const_expr(key.iq and not early_iw):
                    # the head weights fill the same wait: the wqkv's LDS is free by now
                    head_weights()

            mb_front.run_front(
                c,
                fkey,
                bid,
                x8_given=True,
                before_wqkv=seam_slice,
                after_wqkv=seam_norm,
                before_wqb=seam_gate,
                # past the slices, norms and gates where the grid has room: a slice CTA
                # issues its weights after its slice, and the norms' publish (vmcnt(0))
                # waited for them to land
                qkv_first=QKV0,
            )
            if const_expr(key.tok_par):
                # K1's outputs hold every row: copy in the rows the other ranks computed
                own = sym + par
                for t in range(first_task(bid, 0), s, BLOCKS):
                    if t // own_n != rank:
                        mb_front.record_from(c, preg(own, pl["kg"], "kg"), t)
                        if const_expr(key.index):
                            gather_sent(
                                ca, preg(own, pl["nbgs"], "nbgs"), t, normed_out
                            )
                            mb_front.qr_from(c, preg(own, pl["qrg"], "qrg"), t)
                        if const_expr(key.iq):
                            index_query.iw_from(c, preg(own, pl["iwg"], "iwg"), t)
            stamp(c, 40)

    @flyc.jit
    def launch(
        res_in: Int64,
        pend: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        attn_w: Int64,
        res_out: Int64,
        aux_out: Int64,
        aux_stride: Int32,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        wqkv: Int64,
        wqkv_s: Int64,
        qn_w: Int64,
        kvn_w: Int64,
        wqb: Int64,
        wqb_s: Int64,
        cos_sin: Int64,
        pos: Int64,
        slot: Int64,
        slot_words: Int32,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        swa_idx: Int64,
        swa_lens: Int64,
        topk: Int64,
        topk_lens: Int64,
        kt: Int64,
        klen: Int64,
        q: Int64,
        normed_out: Int64,
        qr_out: Int64,
        iq_w: Int64,
        iq_ws: Int64,
        iw_w: Int64,
        iw_scale: Int32,
        num_pos: Int32,
        iq_out: Int64,
        iqs_out: Int64,
        iw_out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k1(
            res_in,
            pend,
            post_in,
            comb_in,
            pre_in,
            hc_fn,
            hc_scale,
            hc_base,
            attn_w,
            res_out,
            aux_out,
            aux_stride,
            post_out,
            comb_out,
            pre_out,
            wqkv,
            wqkv_s,
            qn_w,
            kvn_w,
            wqb,
            wqb_s,
            cos_sin,
            pos,
            slot,
            slot_words,
            swa,
            swa_stride,
            swa_block,
            swa_idx,
            swa_lens,
            topk,
            topk_lens,
            kt,
            klen,
            q,
            normed_out,
            qr_out,
            iq_w,
            iq_ws,
            iw_w,
            iw_scale,
            num_pos,
            iq_out,
            iqs_out,
            iw_out,
            scratch,
            sym,
            peers,
            rank,
            epoch,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


# ---------------------------------------------------------------- the FFN launch


@flyc.jit
def store_normed(normed, t, col, ys, live):
    """Store the FFN seam's norm output as the MoE input row (bf16, device scope), the 8
    values in one 16 B store: as 8 stores of 2 B they held the norm's publish back."""
    words = [
        fx.Vector.from_elements([ys[2 * i], ys[2 * i + 1]], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
        for i in range(4)
    ]
    if live:
        bo.buffer_store(
            fx.Vector.from_elements(words, fx.Int32),
            rsrc(normed),
            (t * HIDDEN + col) // 2,
            cache_modifier=CM_DEV,
        )


@flyc.jit
def push_attn_pair(c, bases, own, s, t, col, vs):
    """Push this rank's wo_b partial pair of row t at ``col`` to every rank's ATTN region.

    The pairs are ``seam.stage_push``'s; token parallel (``own`` rows a rank), only the
    row's owner gets it, at its row there."""
    for p in range_constexpr(len(bases)):
        dst = preg(bases[p], 0, "attn")
        if const_expr(own is None):
            c["put_bf"](dst, 2 * seam.attn_region_pair(c["rank"], t, s, col), vs)
        else:
            if t // own == p:
                pair = seam.attn_region_pair(c["rank"], t - p * own, own, col)
                c["put_bf"](dst, 2 * pair, vs)


@flyc.jit
def store_x8_pair(c, t, col, ys, live):
    """The norm's 8 bf16 values at (t, col) as the MoE's two MXFP8 planes: the routed
    experts' (X8R, ATOM's ceil code with a 1e-10 amax floor) and the shared expert's
    (X8, vLLM's mxfp8_e4m3_quantize), the 32-value group's code from a four-thread
    butterfly and its first thread: ``stage_xq`` of the same values, without the
    round trip through the normed row it reads back."""
    amax = abs(ys[0])
    for y in ys[1:]:
        amax = fx.max(amax, abs(y))
    amax = butterfly(amax, (1, 2), fx.max)
    code = code_ceil(fx.max(amax, fx.Float32(1e-10)) * fx.Float32(1.0 / FP8_MAX))
    inv = ((254 - code) << 23).bitcast(fx.Float32)
    vcode = moe.vllm_mx_code(amax)
    vinv = ((254 - vcode) << 23).bitcast(fx.Float32)
    r0 = fp8_pack4(*[clamp_fp8(ys[i] * inv) for i in range(4)])
    r1 = fp8_pack4(*[clamp_fp8(ys[4 + i] * inv) for i in range(4)])
    v0 = fp8_pack4(*[clamp_fp8(ys[i] * vinv) for i in range(4)])
    v1 = fp8_pack4(*[clamp_fp8(ys[4 + i] * vinv) for i in range(4)])
    if live:
        at = t * X_WORDS + col // 4
        bo.buffer_store(
            fx.Vector.from_elements([r0, r1], fx.Int32),
            rsrc(c["x8r"].value),
            at,
            cache_modifier=CM_DEV,
        )
        bo.buffer_store(
            fx.Vector.from_elements([v0, v1], fx.Int32),
            rsrc(c["x8"].value),
            at,
            cache_modifier=CM_DEV,
        )
        if c["tid"] % 4 == 0:
            cat = t * X_GROUPS + col // 32
            bo.buffer_store(code, rsrc(c["x8rs"].value), cat, cache_modifier=CM_DEV)
            bo.buffer_store(vcode, rsrc(c["x8s"].value), cat, cache_modifier=CM_DEV)


@flyc.jit
def push_attn_sent(c, bases, off, own, s, t, col, vs):
    """Push this rank's wo_b partial pair of row t at ``col`` into every rank's sentinel
    ATTNS region at ``off`` (a word a pair: half a tagged pair's bytes over XGMI);
    token parallel (``own`` rows a rank), only to the row's owner, at its row there."""
    word = sent_word(bf16_pair(vs[0], vs[1]))
    for p in range_constexpr(len(bases)):
        dst = preg(bases[p], off, "attns")
        if const_expr(own is None):
            put_sent(dst, sent_ix(c["rank"], col, t, s, HIDDEN), word)
        else:
            if t // own == p:
                put_sent(dst, sent_ix(c["rank"], col, t - p * own, own, HIDDEN), word)


@flyc.jit
def stage_reduce_sent(c, task, own_attns):
    """``seam.stage_reduce`` from the sentinel ATTNS region: the ranks' words of each
    (token, column pair) of this slice, summed in rank order into ``pend_lds``."""
    s, tid = c["S"], c["tid"]
    c0 = task * seam.COLS
    n = s * seam.COLS // 2
    for pas in range_constexpr(0, n, THREADS):
        idx = plus(pas, tid)
        if idx < n:
            # [16-column block][token][8 pairs]: consecutive threads, consecutive words
            blk, r = idx // (8 * s), idx % (8 * s)
            t, col = r // 8, c0 + 16 * blk + 2 * (r % 8)
            acc0, acc1 = sent_sum(own_attns, col, t, s, HIDDEN, c["d"].tp)
            lds = c["pend_lds"] + (t * seam.COLS + col - c0)
            fx.ptr_store(bf16_round(acc0), lds)
            fx.ptr_store(bf16_round(acc1), lds + 1)
    gpu.barrier()


@flyc.jit
def push_head_pair(c, bases, off, t, h, vs):
    """Row t's index head weights h, h + 1 to every other rank's IWG."""
    for p in range_constexpr(c["d"].tp):
        if c["rank"] != p:
            c["put_bf"](preg(bases[p], off, "iwg"), t * index_query.HEADS + h, vs)


@flyc.jit
def push_bf_sent(c, bases, off, t, col, ys, live):
    """Row t's 8 bf16 values at ``col`` to every other rank's sentinel region ``off``
    [row][hidden / 2]: 4 words in one 16 B store (a tagged pair's half the bytes)."""
    if live:
        words = [sent_word(bf16_pair(ys[2 * k], ys[2 * k + 1])) for k in range(4)]
        for p in range_constexpr(c["d"].tp):
            if c["rank"] != p:
                dst = preg(bases[p], off, "gather")
                bo.buffer_store(
                    fx.Vector.from_elements(words, fx.Int32),
                    rsrc(dst.value),
                    (t * HIDDEN + col) // 2,
                    cache_modifier=CM_SYS,
                )


@flyc.jit
def gather_sent(c, src, t, dst):
    """Row t of a bf16 [row][hidden / 2] sentinel region ``src``, once none of its words
    is SENT (re-armed), -> ``dst`` (device scope)."""
    tid = c["tid"]
    words = HIDDEN // 2
    assert words % THREADS == 0
    idxs = [t * words + tid + THREADS * k for k in range(words // THREADS)]
    got = poll_sent(src, idxs)
    for k in range_constexpr(len(idxs)):
        bo.buffer_store(got[k], rsrc(dst), idxs[k], cache_modifier=CM_DEV)


def ffn_plan(s: int, own_n: int, tok_par: bool):
    """The FFN seam's CTAs: the first task of the gates, the norms and (token parallel) the gathers."""
    GATE0 = SLICES
    NORM0 = SLICES + own_n
    GATHER0 = NORM0 + own_n  # the other ranks' MoE input rows (token parallel)
    assert not tok_par or GATHER0 + s <= BLOCKS
    return GATE0, NORM0, GATHER0


@flyc.jit
def run_ffn(key: MonoBuild, lds, a: dict, amb, bases, own, rank, ep, part=None):
    """Run the FFN seam, the MoE, its all-reduce into ``a["out"]``, and the epoch update."""
    s, tp = key.tokens, key.tp
    layout = scratch_layout(s, tp, key.timeline, **route_of(key))
    mkey = _moe_key(key)
    rs = route_shape(mkey)
    # token parallel: the seam, norm and gates on this rank's rows
    own_n = s // tp if const_expr(key.tok_par) else s
    GATE0, NORM0, GATHER0 = ffn_plan(s, own_n, key.tok_par)
    bid = fx.block_idx.x
    tid = fx.thread_idx.x
    sl = lds.seam.peek()
    scratch = a["scratch"]
    seam_args = (
        "res_in",
        "post_in",
        "comb_in",
        "pre_in",
        "hc_fn",
        "hc_scale",
        "hc_base",
        "res_out",
        "post_out",
        "comb_out",
        "pre_out",
    )
    ca = {
        "S": s,
        "tid": tid,
        "bid": bid,
        "lane": tid % 64,
        "wave": tid // 64,
        "rl": sl.rl.ptr,
        "fl": sl.fl.ptr,
        "red": sl.red.ptr,
        "pend_lds": sl.pl.ptr,
        "put": amb.put,
        "put_bf": amb.put_bf,
        "put_words": amb.put_words,
        "poll": amb.poll,
        "poll_masked": amb.poll_masked,
        "peer_addr": lambda p: bases[p],
        "rank": rank,
        "sym": own,
        "args": {n: a[n] for n in seam_args} | {"norm_w": a["ffn_w"]},
        "d": StageDims(tp),
        # SGLang's Triton boundary + rmsnorm arithmetic (seam.slice_row, stage_norm)
        "sgl": True,
    }
    if const_expr(key.timeline):
        ca["tl"] = timeline_row(scratch, layout["timeline"][0], bid)
    stamp(ca, 16)
    t0 = 0
    if const_expr(key.tok_par):
        t0 = rank * own_n
        ca = own_view(ca, t0, own_n)
        xg = peer_offsets(s, tp)["xgs"]
    attns = peer_offsets(s, tp)["attns"]
    normed = scratch + fx.Int64(layout["normed"][0])
    for region in ("lin", "pmix"):
        ca[region] = sreg(scratch, layout[region][0], region)
    if const_expr(not key.tok_par):
        # the norm also writes the MoE's MXFP8 rows (``store_x8_pair``): no xq stage
        for region in ("x8", "x8s", "x8r", "x8rs"):
            ca[region] = sreg(scratch, layout[region][0], region)
    mlayout = {n: layout[n] for n in moe.scratch_layout(mkey) if n not in COUNTERS}
    mlayout["xrdy"] = layout["xrdy_moe"]
    margs = moe.moe_args(
        normed,
        a["gate_w"],
        a["bias"],
        a["w13"],
        a["w13_s"],
        a["w2"],
        a["w2_s"],
        a["sgu"],
        a["sgu_s"],
        a["sw2"],
        a["sw2_s"],
        a["out"],
    )
    cb = moe.moe_context(
        s, rs, lds.moe.peek(), amb, bases, mlayout, scratch, margs, rank, own
    )
    cb["tag"] = ep & 255
    # the FFN norm wrote the MoE's MXFP8 rows (``store_x8_pair``): no xq stage
    cb["xq_fused"] = not key.tok_par
    if const_expr(key.timeline):
        cb["tl"] = ca["tl"]
    for i, region in enumerate(COUNTERS):
        cb[region] = sreg(a["epoch"], 4 * (EPOCH_COUNTERS + i * moe.TAGS), region)
    if const_expr(key.tok_par):
        # the down sums reduce-scattered: each rank sums its own rows into ``out``
        cb["own"] = own_n
        out_own = a["out"] + fx.Int64(t0) * fx.Int64(HIDDEN * 2)
        cb["own_view"] = {**cb, "S": own_n, "args": {**margs, "out": out_own}}
    for task in range(first_task(bid, 0), SLICES, BLOCKS):
        # the slice's own loads go out ahead of the wait on the ranks' partials
        pre = slice_items_first(ca, task)
        if const_expr(part is not None):
            # the FFN launch: its partials arrive whole, as tagged pairs
            seam.stage_push(ca, task, part)
            seam.stage_reduce(ca, task)
        elif const_expr(key.tagged_attn):
            seam.stage_reduce(ca, task)
        else:
            stage_reduce_sent(ca, task, preg(own, attns, "attns"))
        stage_slice(ca, task, pre)
    stamp(ca, 17)
    router_touch = None
    if const_expr(ROUTER_TOUCH and s < moe.ROUTER_EARLY_FROM):
        # narrow, the router loads its gate rows after the wait on x: a router CTA reads
        # them once now, so they come from its L2 then (masked off elsewhere: no traffic)
        per_group = rs.experts // ROUTER_ROWS * ROUTER_PARTS
        rtask = first_task(bid, rs.router0)
        live = rtask < rs.router_tasks
        rt = fx.min(rtask, rs.router_tasks - 1)
        tile, rpart = rt % per_group // ROUTER_PARTS, rt % ROUTER_PARTS
        nb = live.select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
        row = tile * ROUTER_ROWS + ca["lane"] % 16
        router_touch = [
            fx.Vector(
                bo.buffer_load(
                    rsrc(a["gate_w"], nb),
                    (row * HIDDEN + k0) // 2,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
            for k0 in router_k0s(rpart, ca["lane"], ca["wave"])
        ]

    def store(t, col, ys, live):
        store_normed(normed, plus(t0, t), col, ys, live)

    for t in range(first_task(bid, NORM0), own_n, BLOCKS):
        if const_expr(key.tok_par):
            # the row for every other rank's MoE (``gather_sent``), pushed after the
            # publish, whose wait on this CTA's stores would otherwise wait on the link
            rows = norm_rows(ca, t)
            for col, ys, live in rows:
                store(t, col, ys, live)
            publish(cb["put"], cb["xrdy"], plus(t0, t), 1, tid == 0)
            for col, ys, live in rows:
                push_bf_sent(ca, bases, xg, plus(t0, t), col, ys, live)
        else:
            chunks = seam.stage_norm(ca, t, store)
            # the router reads the normed row: raise its flag before the MXFP8 copies
            # (the shared and ug stages' rows) so they cost it nothing
            publish(cb["put"], cb["xrdy"], plus(t0, t), 1, tid == 0)
            if const_expr(not key.tok_par):
                for at_ch, ys, live in chunks:
                    store_x8_pair(ca, plus(t0, t), at_ch, ys, live)
                publish(cb["put"], cb["x8rdy"], plus(t0, t), 1, tid == 0)
    if const_expr(key.tok_par):
        for t in range(first_task(bid, GATHER0), s, BLOCKS):
            if t // own_n != rank:
                gather_sent(ca, preg(own, xg, "xgs"), t, normed)
                publish(cb["put"], cb["xrdy"], t, 1, tid == 0)
    gpu.barrier()
    stamp(ca, 18)

    def gates():
        # only the next launch reads the mixes; later MoE stages reload the LDS the gate clobbers
        gpu.barrier()
        for t in range(first_task(bid, GATE0), own_n, BLOCKS):
            seam.stage_gate(ca, t)
        stamp(ca, 23)

    if const_expr(router_touch is not None):
        wqb_sink(router_touch)
    moe.run_moe(cb, mkey, bid, before_ug=gates)
    stamp(ca, 27)

    def reset():
        # the MoE counter slot 128 launch pairs ahead: its last use is long done
        slot = (ep + 128) & 255
        for region in COUNTERS:
            gstore(cb[region].value + fx.Int64(slot * 4), fx.Int32(0), words=1)

    epoch_end({"bid": bid, "tid": tid}, a["epoch"], ep, reset)


def build_mono_ffn(key: MonoBuild):
    """Build the FFN launch: push this rank's wo_b partial, then ``run_ffn``."""
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS
    assert not key.tok_par, "the FFN launch's partials arrive whole"
    rs = route_shape(_moe_key(key))
    assert rs.experts // 64 in SORT_NETS
    MoeLds = moe.moe_smem(s, rs)
    half = peer_half_bytes(tp)
    assert SLICES + 2 * s <= BLOCKS
    SeamLds = seam_lds(s, True)

    @fx.union
    class FfnLds:
        seam: SeamLds  # type: ignore[valid-type]
        moe: MoeLds  # type: ignore[valid-type]

    name = kernel_symbol("dsv41_mono_ffn", s=s, tp=tp, **_variant(key))
    keyed = key_tuple(key, SOURCES)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kffn(
        part: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
    ):
        _ = keyed
        # every wait runs under the guard, so a timeout flags every peer and stops the launch
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=tp,
                flags_offset=2 * half,
                fault_site=key.fault_site or None,
                fault_after=key.fault_after,
            )
        ):
            lds = fx.SharedAllocator().allocate(FfnLds)
            ep = _epoch(epoch)
            par = fx.Int64(ep & 1) * fx.Int64(half)
            bases = [b + par for b in peer_bases(peers, tp)]
            epoch_begin({"bid": fx.block_idx.x, "tid": fx.thread_idx.x}, epoch, ep)
            a = dict(
                res_in=res_in,
                post_in=post_in,
                comb_in=comb_in,
                pre_in=pre_in,
                hc_fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                ffn_w=ffn_w,
                res_out=res_out,
                post_out=post_out,
                comb_out=comb_out,
                pre_out=pre_out,
                gate_w=gate_w,
                bias=bias,
                w13=w13,
                w13_s=w13_s,
                w2=w2,
                w2_s=w2_s,
                sgu=sgu,
                sgu_s=sgu_s,
                sw2=sw2,
                sw2_s=sw2_s,
                out=out,
                scratch=scratch,
                epoch=epoch,
            )
            amb = Mailbox((ep << 1) + 2)
            run_ffn(key, lds, a, amb, bases, sym + par, rank, ep, part=part)

    @flyc.jit
    def launch(
        part: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kffn(
            part,
            res_in,
            post_in,
            comb_in,
            pre_in,
            hc_fn,
            hc_scale,
            hc_base,
            ffn_w,
            res_out,
            post_out,
            comb_out,
            pre_out,
            gate_w,
            bias,
            w13,
            w13_s,
            w2,
            w2_s,
            sgu,
            sgu_s,
            sw2,
            sw2_s,
            out,
            scratch,
            sym,
            peers,
            rank,
            epoch,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


# ---------------------------------------------------------------- K2


def build_mono_k2(key: MonoBuild):
    """Build K2: the attention back on K1's q, its wo_b partial pushed to every rank,
    then ``run_ffn``."""
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS
    layout = scratch_layout(s, tp, key.timeline, **route_of(key))
    bkey = _back_key(key)
    rs = route_shape(_moe_key(key))
    assert rs.experts // 64 in SORT_NETS
    back_m = mb_back.back_lds_members(s, Dims(tp))
    SplitLds, GemvLds = back_m["split"], back_m["gemv"]
    MoeLds = moe.moe_smem(s, rs)
    half = peer_half_bytes(tp)
    assert SLICES + 2 * s <= BLOCKS
    SeamLds = seam_lds(s, True)

    @fx.union
    class K2Lds:
        split: SplitLds  # type: ignore[valid-type]
        gemv: GemvLds  # type: ignore[valid-type]
        seam: SeamLds  # type: ignore[valid-type]
        moe: MoeLds  # type: ignore[valid-type]

    name = kernel_symbol(
        "dsv41_mono_k2", s=s, tp=tp, c=key.compressed, i=key.index, **_variant(key)
    )
    keyed = key_tuple(key, SOURCES)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k2(
        q: Int64,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        comp: Int64,
        comp_stride: Int64,
        comp_block: Int32,
        kt: Int64,
        klen: Int64,
        slot: Int64,
        slot_words: Int32,
        swa_idx: Int64,
        swa_lens: Int64,
        topk: Int64,
        topk_lens: Int64,
        pos: Int64,
        sink: Int64,
        qk_scale: Int32,
        cos_sin: Int64,
        woa: Int64,
        woa_s: Int64,
        wob: Int64,
        wob_s: Int64,
        zrec: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
    ):
        _ = keyed
        # every wait runs under the guard, so a timeout flags every peer and stops the launch
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=tp,
                flags_offset=2 * half,
                fault_site=key.fault_site or None,
                fault_after=key.fault_after,
            )
        ):
            bid = fx.block_idx.x
            lds = fx.SharedAllocator().allocate(K2Lds)
            ep = _epoch(epoch)
            tag = (ep << 1) + 2
            par = fx.Int64(ep & 1) * fx.Int64(half)
            bases = [b + par for b in peer_bases(peers, tp)]
            own = sym + par
            bargs = {
                "q": q,
                "swa": swa,
                "swa_stride": swa_stride,
                "swa_block": swa_block,
                "comp": comp,
                "comp_stride": comp_stride,
                "comp_block": comp_block,
                "kt": kt,
                "klen": klen,
                "pos": pos,
                "sink": sink,
                "qk_scale": qk_scale,
                "cos_sin": cos_sin,
                "woa": woa,
                "woa_s": woa_s,
                "wob": wob,
                "wob_s": wob_s,
                "zrec": zrec,
                # an index source resolves its keys from the step's own inputs: its
                # top-k came after K1, so K2 no longer builds a key table first
                "slot": slot,
                "slot_words": slot_words,
                "swa_idx": swa_idx,
                "swa_lens": swa_lens,
                "topk": topk,
                "topk_lens": topk_lens,
            }
            blayout = {n: layout[n] for n in back_scratch(s, Dims(tp))}
            views = {"split": lds.split.peek(), "gemv": lds.gemv.peek()}
            c = mb_back.back_context(bkey, views, bargs, scratch, tag, blayout)
            if const_expr(key.timeline):
                c["tl"] = timeline_row(scratch, layout["timeline"][0], bid)
            amb = Mailbox(tag)

            cp = {"put_bf": amb.put_bf, "rank": rank}
            own_rows = s // tp if key.tok_par else None
            if const_expr(key.tagged_attn):
                c["wob_out"] = lambda t, col, v0, v1: push_attn_pair(
                    cp, bases, own_rows, s, t, col, [v0, v1]
                )
            else:
                attns = peer_offsets(s, tp)["attns"]
                c["wob_out"] = lambda t, col, v0, v1: push_attn_sent(
                    cp, bases, attns, own_rows, s, t, col, [v0, v1]
                )
            epoch_begin({"bid": bid, "tid": fx.thread_idx.x}, epoch, ep)
            if const_expr(key.index):
                # an index source: the split resolves each key from the step's top-k
                # and window inputs (``back.raw_key``), so no table is built here and
                # the K1 -> K2 gap pays no prologue
                c["raw_keys"] = True
            mb_back.run_back(c, bkey, bid)
            gpu.barrier()
            a = dict(
                res_in=res_in,
                post_in=post_in,
                comb_in=comb_in,
                pre_in=pre_in,
                hc_fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                ffn_w=ffn_w,
                res_out=res_out,
                post_out=post_out,
                comb_out=comb_out,
                pre_out=pre_out,
                gate_w=gate_w,
                bias=bias,
                w13=w13,
                w13_s=w13_s,
                w2=w2,
                w2_s=w2_s,
                sgu=sgu,
                sgu_s=sgu_s,
                sw2=sw2,
                sw2_s=sw2_s,
                out=out,
                scratch=scratch,
                epoch=epoch,
            )
            run_ffn(key, lds, a, amb, bases, own, rank, ep)

    @flyc.jit
    def launch(
        q: Int64,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        comp: Int64,
        comp_stride: Int64,
        comp_block: Int32,
        kt: Int64,
        klen: Int64,
        slot: Int64,
        slot_words: Int32,
        swa_idx: Int64,
        swa_lens: Int64,
        topk: Int64,
        topk_lens: Int64,
        pos: Int64,
        sink: Int64,
        qk_scale: Int32,
        cos_sin: Int64,
        woa: Int64,
        woa_s: Int64,
        wob: Int64,
        wob_s: Int64,
        zrec: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k2(
            q,
            swa,
            swa_stride,
            swa_block,
            comp,
            comp_stride,
            comp_block,
            kt,
            klen,
            slot,
            slot_words,
            swa_idx,
            swa_lens,
            topk,
            topk_lens,
            pos,
            sink,
            qk_scale,
            cos_sin,
            woa,
            woa_s,
            wob,
            wob_s,
            zrec,
            res_in,
            post_in,
            comb_in,
            pre_in,
            hc_fn,
            hc_scale,
            hc_base,
            ffn_w,
            res_out,
            post_out,
            comb_out,
            pre_out,
            gate_w,
            bias,
            w13,
            w13_s,
            w2,
            w2_s,
            sgu,
            sgu_s,
            sw2,
            sw2_s,
            out,
            scratch,
            sym,
            peers,
            rank,
            epoch,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch
