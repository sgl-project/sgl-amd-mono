# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build K1 (attention seam and front), K2 (attention back, seam, MoE and TP
all-reduces) and the FFN launch (seam, MoE and TP all-reduce)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.epoch import (
    EPOCH_MARKS,
    epoch_begin,
    epoch_end,
    gstore,
    kernel_symbol,
)
from sgl_amd_mono.common.mx import clamp_fp8
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_SYS,
    KernArgs,
    bf16_pair,
    butterfly,
    fp8_pack4,
    rsrc,
    uniform,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    kernel_sources,
    key_tuple,
)
from sgl_amd_mono.common.stamps import TL_POINTS, stamp, timeline_row
from sgl_amd_mono.common.sync import (
    Mailbox,
    preg,
    put_sent,
    sent_ix,
    sent_word,
    sreg,
)

from .attention import back as mb_back
from .attention import front as mb_front
from .attention import index_query
from .attention.plan import (
    WINDOW,
    WQKV_TASKS,
    Dims,
    back_scratch,
    front_scratch,
    wqkv_split,
)
from .ops import first_task, lds_barrier, peer_bases
from .stages import moe, seam
from .stages.dims import Dims as StageDims
from .stages.gemv import plus
from .stages.moe_shape import EXPERTS, SORT_NETS, TOPK, MoeBuild, route_shape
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
    # SGLANG_AMD_MONO_ATTN_DUMP (kernel checks only): a TP2 K2 also leaves the wo_b partials
    # its TP sum consumed in the tagged ATTN region, as a TP4 K2 leaves its pushes there
    attn_dump: bool = False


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
        | ({"ad": 1} if key.attn_dump else {})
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
        key.tokens, key.tp, 1 if key.compressed else 0, shuffled=key.shuffled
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
    place({"krdy": (0, s * 8)})  # an index source's key table, a flag a token
    # K2's own wo_b partials (a plain 4 B sentinel word a column pair, device scope):
    # the peer buffer is uncached, so the self half of the attention TP sum stays local
    place({"attn_self": (0, s * (HIDDEN // 2) * 4)})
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


def _epoch_raw(epoch):
    """The launch epoch as an unwritten vmcnt load: the wait (``uniform``) is emitted at
    the first consumer so the load overlaps the stage's own loads instead of stalling the
    kernel entry."""
    return fx.Int32(
        bo.buffer_load(rsrc(epoch), 0, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV)
    )


def _epoch(epoch):
    """This launch's epoch, loaded through vmcnt (``uniform`` keeps the parity an SGPR so
    the peer-buffer bases need no waterfall loop): a scalar buffer load serializes with
    the kernarg loads at the kernel entry, while this load's wait is counted separately."""
    return uniform(_epoch_raw(epoch))


def _set_mailbox_tag(amb, c, tag):
    """Set both K1 mailboxes' launch tags (the seam's ``amb`` and the front's wrapper)."""
    amb.tag = tag
    mb = c["mb"]
    mb.tag = tag
    inner = getattr(mb, "_mb", None)
    if inner is not None:
        inner.tag = tag


def _set_tp_ctx(ctx, par, bases, pl):
    ctx["par"] = par
    ctx["bases"] = bases
    ctx["pl"] = pl


def _k1_slice_prefetch(c, task):
    """K1's slice loads issued ahead of the epoch wait.  Unlike the FFN seam's
    ``seam.slice_prefetch`` (where the owed post is in LDS and can load after the wait),
    K1's ``pend`` is global bf16, so the first batch must include it in the same batch."""
    c0 = task * seam.COLS
    nitem, vec = seam.slice_items(c["S"])
    first = seam.first_rounds(
        c["tid"], nitem, lambda v: seam.slice_loads(c, c0, v, vec)
    )
    return first, seam.slice_fn_loads(c, task)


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
    """Token t's two XRDY flags (one a wqkv K half) once its X8 / X8S landed.

    The stores drained here are local X8 / X8S (and, on an index source, normed_out)
    device-scope stores; ``s_waitcnt(vmcnt=0)`` completes them before the flag pair, and
    the CTA hand-off needs only a workgroup barrier (a device fence would also drain the
    weight streams in flight)."""
    rocdl.s_waitcnt(vmcnt=0)
    lds_barrier()
    if c["tid"] < 2:
        c["mb"].put(c["xrdy"], 2 * t + c["tid"], fx.Int32(1))
    lds_barrier()


def k1_plan(key: MonoBuild):
    """K1's CTAs: this rank's rows and the first task of the norms, the gates, the index head weights and the qkv."""
    s, tp = key.tokens, key.tp
    # token parallel: the seam, wqkv and qkv on this rank's rows
    own_n = s // tp if key.tok_par else s
    # the norms past the slices' CTAs (the wqkv waits on them), and past a split wqkv's
    NORM0 = 2 * WQKV_TASKS if wqkv_split(s, own_n) else SLICES
    # the gate band past the norms (index_query.iw_pool mirrors this formula)
    GATE_TAIL = NORM0 + own_n
    assert GATE_TAIL + own_n <= BLOCKS
    # multi-token-tile builds: the seam gate runs on the wqkv-free norm band.  The band
    # past the norms is a wqkv group-0 holder whose 80 KB wq_b weight burst drains in
    # front of its gate and its first QG copy (the K1 tail); the norm CTAs have no wqkv
    # GEMV and no slice, so their gate fills the QG-flag wait instead.
    multi_tile = -(-own_n // 16) > 1
    GATE0 = NORM0 if multi_tile else GATE_TAIL
    IW0 = (GATE_TAIL + own_n) % BLOCKS  # the head weights' CTAs, past the gates'
    iw = 2 * -(-own_n // 16) if key.iq else 0
    QKV0 = IW0 + iw if GATE_TAIL + 2 * own_n + iw <= BLOCKS else 0
    return own_n, NORM0, GATE0, IW0, QKV0


def build_mono_k1(key: MonoBuild):
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS
    layout = scratch_layout(s, tp, key.timeline, **route_of(key))
    fkey = _front_key(key)
    FrontLds = mb_front.front_lds(s, Dims(tp))
    own_n, NORM0, GATE0, IW0, QKV0 = k1_plan(key)
    SeamLds = seam.k1_lds(s)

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
            # the epoch load is issued here unwatied; seam_slice resolves it after its
            # prefetched slice loads are in flight (no entry stall before the first load)
            ep_raw = _epoch_raw(epoch)
            tag = fx.Int32(0)  # placeholder; resolved in seam_slice before any use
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
            tp_ctx = {}
            if const_expr(key.tok_par):
                t0 = rank * own_n
                ca = own_view(ca, t0, own_n)
                ca["rank"] = rank
                # run_front needs own before before_wqkv; the peer bases (par) wait for
                # the epoch that seam_slice resolves behind its prefetched slice loads
                c["own"] = own_n

            def seam_slice():
                stamp(c, 32)
                for task in range(first_task(bid, 0), SLICES, BLOCKS):
                    # issue the slice's loads first; the epoch wait then covers both the
                    # epoch load and the slice loads that were going to wait anyway
                    pre = _k1_slice_prefetch(ca, task)
                    ep = uniform(ep_raw)
                    tg = (ep << 1) + 1
                    _set_mailbox_tag(amb, c, tg)
                    seam.stage_slice(ca, task, pre=pre)
                # a dominating copy for the rest of the kernel (a no-op wait when the
                # loop ran; a CTA without a slice task resolves the epoch here)
                ep = uniform(ep_raw)
                tg = (ep << 1) + 1
                _set_mailbox_tag(amb, c, tg)
                if const_expr(key.tok_par):
                    par = fx.Int64(ep & 1) * fx.Int64(half)
                    bases = [b + par for b in peer_bases(peers, tp)]
                    pl = peer_offsets(s, tp)
                    _set_tp_ctx(tp_ctx, par, bases, pl)
                    mb_front.token_par_context(c, own_n, t0, rank, bases, sym + par, pl)
                # the front reuses the seam's LDS: an LDS hand-off, not a global fence
                lds_barrier()
                stamp(c, 33)

            def store_x8_normed(c, t, col, ys, live, deferred):
                # the local X8 / X8S and normed row must land before xrdy (run_iw reads
                # normed_out after its xrdy poll); the peer nbg copy is pushed after xrdy
                store_x8(c, t, col, ys, live)
                if const_expr(key.index):
                    # the normed input, SGLang's compressor and indexer's input
                    store_normed(normed_out, plus(t0, t), col, ys, live)
                    if const_expr(key.tok_par):
                        deferred.append((col, ys, live))

            def seam_norm():
                for t in range(first_task(bid, NORM0), own_n, BLOCKS):
                    deferred = []
                    seam.stage_norm(
                        ca,
                        t,
                        lambda tt, col, ys, live: store_x8_normed(
                            c, tt, col, ys, live, deferred
                        ),
                    )
                    publish_x8(c, t)
                    if const_expr(key.index and key.tok_par):
                        # the row's normed copy on the peer is whole: push it after xrdy so
                        # its XGMI drain is off the wqkv GEMV's path, then flag it for the
                        # peer's gather_row (128 B a row, published after the stores drain)
                        bases = tp_ctx["bases"]
                        pl = tp_ctx["pl"]
                        for col, ys, live in deferred:
                            push_bf_row(
                                ca, bases, pl["nbg"], plus(t0, t), col, ys, live
                            )
                        rocdl.s_waitcnt(vmcnt=0)
                        lds_barrier()
                        if tid == 0:
                            for p in range_constexpr(tp):
                                if rank != p:
                                    ca["put"](
                                        preg(bases[p], pl["nbgr"], "nbg"),
                                        GATHER_FLAG_STRIDE * plus(t0, t),
                                        1,
                                    )
                # the front reuses the seam's LDS: an LDS hand-off, not a global fence
                lds_barrier()
                stamp(c, 34)

            def seam_gate():
                # only K2 reads the mixes, so they fill q's wait; the gate's LDS aliases the front's
                lds_barrier()
                bases = tp_ctx.get("bases")
                pl = tp_ctx.get("pl")
                par = tp_ctx.get("par")
                for t in range(first_task(bid, GATE0), own_n, BLOCKS):
                    seam.stage_gate(ca, t)
                if const_expr(key.iq):
                    # the head weights fill the same wait: the wqkv's LDS is free by now
                    push = None
                    if const_expr(key.tok_par):
                        cp = {"put_bf": amb.put_bf, "rank": rank, "d": ca["d"]}
                        push = lambda row, h, w0, w1: push_head_pair(  # noqa: E731
                            cp, bases, pl["iwg"], row, h, [w0, w1]
                        )
                    index_query.run_iw(c, c["args"], own_n, IW0, c["xl"], t0, push)
                if const_expr(key.tok_par):
                    # K1's outputs hold every row: copy in the rows the other ranks computed.
                    # The regions gather on disjoint CTA ranges (s <= 48, 4 s <= BLOCKS) and
                    # run here, before the tok-par QG/QGS wait, so their peer round trips
                    # overlap that wait instead of adding to the K1 tail.  No QKV/IW pool
                    # CTA is in a gather range (QKV0 >= 184, ranges < 4 s <= 192), so the
                    # producer CTAs have already published qrg/iwg/kg (stage_qkv) and nbg
                    # (seam_norm) by the time their own before_wqb runs: no cycle.
                    own = sym + par
                    for t in range(first_task(bid, 0), s, BLOCKS):
                        if t // own_n != rank:
                            mb_front.record_from(c, preg(own, pl["kg"], "kg"), t)
                    if const_expr(key.index):
                        for t in range(first_task(bid, s), s, BLOCKS):
                            if t // own_n != rank:
                                gather_row(
                                    ca,
                                    preg(own, pl["nbg"], "nbg"),
                                    preg(own, pl["nbgr"], "nbg"),
                                    t,
                                    normed_out,
                                )
                        for t in range(first_task(bid, 2 * s), s, BLOCKS):
                            if t // own_n != rank:
                                mb_front.qr_from(c, preg(own, pl["qrg"], "qrg"), t)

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
            if const_expr(key.tok_par and key.iq):
                # the index head weights are published by the peer's run_iw (after its
                # stage_qkv), so their gather stays in the tail instead of blocking the
                # QG/QGS wait the wq_b GEMV needs
                own = sym + tp_ctx["par"]
                pl = tp_ctx["pl"]
                for t in range(first_task(bid, 3 * s), s, BLOCKS):
                    if t // own_n != rank:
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
    row's owner gets it, at its row there. This rank's own row goes to the local
    ``attn_self`` scratch (device scope, L2) when the K2 build provides it: the peer
    buffer is uncached memory, and the self partial is half the region's traffic."""
    self_dst = c.get("attn_self")
    if const_expr(c.get("sent", False)):
        # TP2 K2: plain 4 B sentinel words (half the peer bytes, no tags); the consumer
        # re-arms each word after reading it (common.sync.SENT). One peer at TP2.
        assert len(bases) == 2
        w = sent_word(bf16_pair(vs[0], vs[1]))
        rank = c["rank"]
        other = (rank == 0).select(bases[1], bases[0])
        if const_expr(own is None):
            put_sent(self_dst, seam.attn_self_pair(t, col), w)
            put_sent(preg(other, 0, "atts"), sent_ix(rank, col, t, s, HIDDEN), w)
        else:
            # token parallel: every rank computes every row's wo_b partial; only the
            # row's owner reduces it, at its local row t - owner * own
            if t // own == rank:
                put_sent(self_dst, seam.attn_self_pair(t - rank * own, col), w)
            else:
                put_sent(
                    preg(other, 0, "atts"),
                    sent_ix(rank, col, t - (1 - rank) * own, own, HIDDEN),
                    w,
                )
        return
    attn_off = c.get("attn_off", 0)
    for p in range_constexpr(len(bases)):
        dst = preg(bases[p], attn_off, "attn")
        if const_expr(own is None):
            c["put_bf"](dst, 2 * seam.attn_region_pair(c["rank"], t, s, col), vs)
        else:
            if t // own == p:
                pair = seam.attn_region_pair(c["rank"], t - p * own, own, col)
                c["put_bf"](dst, 2 * pair, vs)


@flyc.jit
def push_head_pair(c, bases, off, t, h, vs):
    """Row t's index head weights h, h + 1 to every other rank's IWG."""
    for p in range_constexpr(c["d"].tp):
        if c["rank"] != p:
            c["put_bf"](preg(bases[p], off, "iwg"), t * index_query.HEADS + h, vs)


# a compact row's completion flag pairs sit one 128 B line each (the K1 nbg gather's)
GATHER_FLAG_STRIDE = 16


@flyc.jit
def push_bf_row(c, bases, off, t, col, ys, live, all_ranks=False):
    """Row t's 8 bf16 values at ``col`` into the plain bf16 region ``off``, as plain words
    (the row's flag follows once the row is whole; no tag a pair).  ``all_ranks``: this
    rank's region too (device scope), for the MoE input it reads in place."""
    if live:
        words = [
            fx.Vector.from_elements([ys[2 * i], ys[2 * i + 1]], fx.Float32)
            .to(fx.BFloat16)
            .bitcast(fx.Int32)[0]
            for i in range(4)
        ]
        at = t * (HIDDEN // 2) + col // 2
        v = fx.Vector.from_elements(words, fx.Int32)
        if const_expr(c["d"].tp == 2):
            # TP2: select the two bases once rather than test the rank per store
            self_b = (c["rank"] == 0).select(bases[0], bases[1])
            peer_b = (c["rank"] == 0).select(bases[1], bases[0])
            if const_expr(all_ranks):
                bo.buffer_store(
                    v, rsrc(self_b + fx.Int64(off)), at, cache_modifier=CM_DEV
                )
            bo.buffer_store(v, rsrc(peer_b + fx.Int64(off)), at, cache_modifier=CM_SYS)
        else:
            for p in range_constexpr(c["d"].tp):
                if const_expr(all_ranks):
                    if c["rank"] == p:
                        bo.buffer_store(
                            v, rsrc(bases[p] + fx.Int64(off)), at, cache_modifier=CM_DEV
                        )
                    else:
                        bo.buffer_store(
                            v, rsrc(bases[p] + fx.Int64(off)), at, cache_modifier=CM_SYS
                        )
                else:
                    if c["rank"] != p:
                        bo.buffer_store(
                            v, rsrc(bases[p] + fx.Int64(off)), at, cache_modifier=CM_SYS
                        )


@flyc.jit
def gather_row(c, src, flag, t, dst):
    """Row t of a plain bf16 [row][HIDDEN] peer region ``src`` -> ``dst`` (device scope) once
    its row flag ``flag`` is current: 16 B a load, a row's HIDDEN // 2 words in one pass."""
    tid = c["tid"]
    if tid == 0:
        c["poll"]([(flag, GATHER_FLAG_STRIDE * t, 1)])
    # CTA sync only: the polled flag is a system-scope load and the row is a plain
    # CM_SYS copy; a device-scope fence here would also drain this CTA's in-flight
    # wq_b weight stream (the gather runs in the before_wqb QG wait).
    lds_barrier()
    n = HIDDEN // 8  # 16 B chunks: 4 words = 8 bf16
    passes = -(-n // THREADS)
    got = [
        fx.Vector(
            bo.buffer_load(
                rsrc(src.value),
                t * (HIDDEN // 2) + 4 * fx.min(tid + THREADS * k, n - 1),
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_SYS,
            )
        )
        for k in range_constexpr(passes)
    ]
    for k in range_constexpr(passes):
        q = tid + THREADS * k
        if q < n:
            bo.buffer_store(
                got[k], rsrc(dst), t * (HIDDEN // 2) + 4 * q, cache_modifier=CM_DEV
            )


def ffn_plan(s: int, own_n: int, tok_par: bool):
    """The FFN seam's CTAs: the first task of the gates, the norms and (token parallel) the gathers."""
    GATE0 = SLICES
    NORM0 = SLICES + own_n
    GATHER0 = NORM0 + own_n  # the other ranks' MoE input rows (token parallel)
    assert not tok_par or GATHER0 + s <= BLOCKS
    return GATE0, NORM0, GATHER0


# The K2 launch signature in order (name, bytes); ``KernArgs`` re-reads any argument from
# the kernarg segment at the point of use. The FFN/MoE pointers (res_in .. epoch) are
# otherwise preloaded at the K2 entry and stay live in SGPRs across run_back (the whole
# attention) into run_ffn; ``ffn_args`` re-reads them at run_ffn's start, taking that
# live range out of the attention.
K2_PARAMS = (
    ("q", 8),
    ("swa", 8),
    ("swa_stride", 8),
    ("swa_block", 4),
    ("comp", 8),
    ("comp_stride", 8),
    ("comp_block", 4),
    ("kt", 8),
    ("klen", 8),
    ("slot", 8),
    ("slot_words", 4),
    ("swa_idx", 8),
    ("swa_lens", 8),
    ("topk", 8),
    ("topk_lens", 8),
    ("pos", 8),
    ("sink", 8),
    ("qk_scale", 4),
    ("cos_sin", 8),
    ("woa", 8),
    ("woa_s", 8),
    ("wob", 8),
    ("wob_s", 8),
    ("zrec", 8),
    ("res_in", 8),
    ("post_in", 8),
    ("comb_in", 8),
    ("pre_in", 8),
    ("hc_fn", 8),
    ("hc_scale", 8),
    ("hc_base", 8),
    ("ffn_w", 8),
    ("res_out", 8),
    ("post_out", 8),
    ("comb_out", 8),
    ("pre_out", 8),
    ("gate_w", 8),
    ("bias", 8),
    ("w13", 8),
    ("w13_s", 8),
    ("w2", 8),
    ("w2_s", 8),
    ("sgu", 8),
    ("sgu_s", 8),
    ("sw2", 8),
    ("sw2_s", 8),
    ("out", 8),
    ("scratch", 8),
    ("sym", 8),
    ("peers", 8),
    ("rank", 4),
    ("epoch", 8),
)
K2_KA = KernArgs(K2_PARAMS)

FFN_ARG_NAMES = (
    "res_in",
    "post_in",
    "comb_in",
    "pre_in",
    "hc_fn",
    "hc_scale",
    "hc_base",
    "ffn_w",
    "res_out",
    "post_out",
    "comb_out",
    "pre_out",
    "gate_w",
    "bias",
    "w13",
    "w13_s",
    "w2",
    "w2_s",
    "sgu",
    "sgu_s",
    "sw2",
    "sw2_s",
    "out",
    "scratch",
    "epoch",
)


def ffn_args() -> dict:
    """The FFN/MoE launch args, re-read from the kernarg segment at run_ffn's start.

    ``KernArgs`` makes an opaque per-call copy of the segment pointer, so the loads are
    neither merged with nor hoisted to the K2 entry's own uses: the FFN pointers' live
    range no longer spans the attention."""
    assert len(K2_PARAMS) == 52 and K2_KA.offs["epoch"] == (0x198, 8)
    assert K2_KA.offs["res_in"] == (0xC0, 8) and K2_KA.offs["w2"] == (0x140, 8)
    assert K2_KA.offs["sgu"] == (0x150, 8) and K2_KA.offs["out"] == (0x170, 8)
    assert K2_KA.offs["scratch"] == (0x178, 8)
    return vars(K2_KA(*FFN_ARG_NAMES))


@flyc.jit
def run_ffn(
    key: MonoBuild,
    lds,
    a: dict,
    amb,
    bases,
    own,
    rank,
    ep,
    part=None,
    peers=None,
    par=None,
):
    """Run the FFN seam, the MoE, its all-reduce into ``a["out"]``, and the epoch update.

    ``bases`` None (K2): the peer bases are read here, after ``run_back``, and their
    scalar load's wait lands on the first FFN use (the norm push / the MoE), not in
    the K1->K2 gap where a K2-entry load paid a cold HBM round trip before the first
    q load."""
    s, tp = key.tokens, key.tp
    if const_expr(part is None):
        # K2 launch: re-read the FFN/MoE args here instead of keeping the K2 entry's
        # preloaded pointers live across run_back (the FFN launch passes ``part``)
        a = ffn_args()
    if const_expr(bases is None):
        bases = [b + par for b in peer_bases(peers, tp)]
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
    if const_expr(part is None and tp == 2):
        # K2 pushes this rank's own wo_b partials here (``push_attn_pair``)
        ca["attn_self"] = sreg(scratch, layout["attn_self"][0], "attn_self")
        # TP2 K2: the attention TP-sum partials are plain 4 B sentinel words
        ca["sent_attn"] = True
        ca["atts"] = preg(own, peer_offsets(s, tp)["atts"], "atts")
        ca["attn_dump"] = key.attn_dump
    # the tagged ATTN region's offset (TP4 and the FFN launch); the TP2 K2 path above
    # uses the plain sentinel ``atts`` region instead
    ca["attn_off"] = peer_offsets(s, tp)["attn"]
    stamp(ca, 16)
    t0 = 0
    if const_expr(key.tok_par):
        t0 = rank * own_n
        ca = own_view(ca, t0, own_n)
        xg = peer_offsets(s, tp)["xg"]
        xgr = peer_offsets(s, tp)["xgr"]
    normed = scratch + fx.Int64(layout["normed"][0])
    for region in ("lin", "pmix"):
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
    if const_expr(key.timeline):
        cb["tl"] = ca["tl"]
    for i, region in enumerate(COUNTERS):
        cb[region] = sreg(a["epoch"], 4 * (EPOCH_COUNTERS + i * moe.TAGS), region)
    if const_expr(key.tok_par):
        # the MoE reads the plain bf16 xg region every rank holds in full (the norm pushes
        # its rows to all ranks) in place: no scratch normed copy and no gather, and the
        # row's xg flag is the MoE's xrdy flag
        margs["x"] = own + fx.Int64(xg)
        cb["args"] = margs
        cb["xrdy"] = preg(own, xgr, "xrdy")
        # the down sums reduce-scattered: each rank sums its own rows into ``out``
        cb["own"] = own_n
        out_own = a["out"] + fx.Int64(t0) * fx.Int64(HIDDEN * 2)
        cb["own_view"] = {**cb, "S": own_n, "args": {**margs, "out": out_own}}
    for task in range(first_task(bid, 0), SLICES, BLOCKS):
        # the slice's own loads go out ahead of the wait on the ranks' partials
        pre = seam.slice_prefetch(ca, task)
        if const_expr(part is not None):
            seam.stage_push(ca, task, part)
        seam.stage_reduce(ca, task)
        seam.stage_slice(ca, task, pre)
    stamp(ca, 17)

    def store(t, col, ys, live):
        if const_expr(key.tok_par):
            # every rank's MoE reads the row in its xg region (no scratch normed / gather)
            push_bf_row(ca, bases, xg, plus(t0, t), col, ys, live, all_ranks=True)
        else:
            store_normed(normed, plus(t0, t), col, ys, live)

    for t in range(first_task(bid, NORM0), own_n, BLOCKS):
        seam.stage_norm(ca, t, store)
        # The row's stores (normed / every rank's xg) are drained before its flags: a
        # workgroup barrier after vmcnt(0) orders the CTA's own stores ahead of tid 0's
        # flag stores without the generic publish's device fence, which would also wait
        # on the weight streams in flight.
        rocdl.s_waitcnt(vmcnt=0)
        lds_barrier()
        if tid == 0:
            cb["put"](cb["xrdy"], plus(t0, t), 1)
            if const_expr(key.tok_par):
                # the row landed in every rank's xg region: flag it for their MoE
                for p in range_constexpr(tp):
                    if rank != p:
                        cb["put"](preg(bases[p], xgr, "xg"), plus(t0, t), 1)
    # the MoE reuses the seam's LDS: an LDS hand-off, not a global fence
    lds_barrier()
    stamp(ca, 18)

    def gates():
        # only the next launch reads the mixes; later MoE stages reload the LDS the gate clobbers
        lds_barrier()
        for t in range(first_task(bid, GATE0), own_n, BLOCKS):
            seam.stage_gate(ca, t)
        stamp(ca, 23)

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
    SeamLds = seam.ffn_lds(s)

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
    SeamLds = seam.ffn_lds(s)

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
            own = sym + par
            # the peer bases are not materialised here: the cold peers-table read sat
            # before stamp(0) in the K1->K2 gap.  ``wob_out`` (the wo_b push) and
            # ``run_ffn`` each read the table at their first use instead.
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
            }
            blayout = {n: layout[n] for n in back_scratch(s, Dims(tp))}
            views = {"split": lds.split.peek(), "gemv": lds.gemv.peek()}
            c = mb_back.back_context(bkey, views, bargs, scratch, tag, blayout)
            if const_expr(key.timeline):
                c["tl"] = timeline_row(scratch, layout["timeline"][0], bid)
            amb = Mailbox(tag)

            cp = {
                "put_bf": amb.put_bf,
                "rank": rank,
                "attn_self": (
                    sreg(scratch, layout["attn_self"][0], "attn_self")
                    if tp == 2
                    else None
                ),
                "sent": tp == 2,
                "attn_off": peer_offsets(s, tp)["attn"],
            }
            c["wob_out"] = lambda t, col, v0, v1: push_attn_pair(
                cp,
                [b + par for b in peer_bases(peers, tp)],
                s // tp if key.tok_par else None,
                s,
                t,
                col,
                [v0, v1],
            )
            if const_expr(key.index):
                # the indexer's top-k came after K1; each split task waits on its token's krdy
                c["krdy"] = sreg(scratch, layout["krdy"][0], "krdy")
                ckt = {
                    "S": s,
                    "tid": c["tid"],
                    "dev": True,
                    "args": {
                        "slot": slot,
                        "slot_words": slot_words,
                        "swa_idx": swa_idx,
                        "swa_lens": swa_lens,
                        "topk": topk,
                        "topk_lens": topk_lens,
                        "kt": kt,
                        "klen": klen,
                    },
                }
                for t in range(first_task(bid, BLOCKS - s), s, BLOCKS):
                    mb_front.stage_kt(ckt, t)
                    mb_back.publish(c, c["krdy"], t)
            mb_back.run_back(c, bkey, bid)
            # the epoch mark after run_back: before it, the cold epoch load's wait (the
            # store's data) sat in front of stamp(0), i.e. in the K1->K2 gap; here it
            # lands on the first mailbox use inside stage_split, behind the attention's
            # first loads. Every CTA still marks before epoch_end (run_ffn's tail).
            epoch_begin({"bid": bid, "tid": fx.thread_idx.x}, epoch, ep)
            # the LDS union hand-off only (run_back's split/gemv -> run_ffn's seam):
            # the wo_b partials are tagged mailbox pairs that stage_reduce polls itself
            lds_barrier()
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
            run_ffn(key, lds, a, amb, None, own, rank, ep, peers=peers, par=par)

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
