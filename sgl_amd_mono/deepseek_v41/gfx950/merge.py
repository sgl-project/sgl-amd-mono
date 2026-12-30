# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K2 of layer l and K1 of layer l + 1 in one persistent launch (TP4 target, ``MERGE_TOKENS``).

The deferral model of vLLM #65461 / #71677, re-done here: the runner defers a layer's K2
(``DSV41MonoRunner.k2``) and the next K1 whose inputs are its outputs launches both
(``DSV41MonoRunner.k1``); ``flush`` launches a deferred K2 alone. Each CTA runs its K2
part (``layer.build_mono_k2``'s code, the epoch update at its end), drains its stores,
then its K1 part (``layer.build_mono_k1``'s code) at the next epoch, as the next launch
would: the same tags, peer halves and arithmetic, so the same bits.

Why K1's part needs no grid barrier: MoE reduce task j and K1's seam slice j both run on
CTA j (32 columns each), so the slice reads ``out`` and the FFN seam's residual where
this CTA wrote them; every other scratch region K1 writes is read by K2 only upstream of
the MoE reduce (a slice's reduce waits on every rank's down partials, those on every ug,
those on every FFN norm, those on every attention-back task). Only the gates' post / comb
/ pre come from other CTAs: in a merged launch they store at device scope and flag GRDY,
which every CTA waits on (bounded, same rank) ahead of its MoE reduce loop: a CTA with a
reduce task needs them for its K1 slice, and K1's slice loads are issued there too
(``slice_early``); the CTAs without a slice load another slice's words and never read them."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.epoch import epoch_begin, kernel_symbol
from sgl_amd_mono.common.ops import first_rounds, peer_bases, wait_vmem
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    first_task,
    kernel_sources,
    key_tuple,
)
from sgl_amd_mono.common.stamps import stamp, timeline_row
from sgl_amd_mono.common.sync import Mailbox, preg, sreg

from .attention import back as mb_back
from .attention import front as mb_front
from .attention import index_query
from .attention.plan import WQKV_TASKS, Dims, back_scratch, front_scratch, wqkv_split
from .layer import (
    MAX_TOKENS,
    SLICES,
    MonoBuild,
    _back_key,
    _epoch,
    _front_key,
    _moe_key,
    _seam_lds,
    _variant,
    gather_row,
    iw_help_at,
    peer_half_bytes,
    publish_x8,
    push_attn_pair,
    push_bf_row,
    push_head_pair,
    route_of,
    run_ffn,
    scratch_layout,
    store_normed,
    store_x8,
)
from .stages import moe, seam
from .stages.dims import Dims as StageDims
from .stages.gemv import plus
from .stages.moe_shape import SORT_NETS, route_shape
from .token_par import own_view, peer_offsets

SOURCES = kernel_sources(__name__)

_STREAM = fx.Stream(None)
# the widths whose K2 + next K1 launch as one: 6 rows, a one-request DSpark verify step
# (92-100% of TP4 decode steps at one to four requests)
MERGE_TOKENS = frozenset({6})


def slice_early(s, bid, res_in, comb_in, post_in, hc_fn, box):
    """K1(l + 1)'s seam slice loads issued in K2(l)'s drain: (mix weights, first rows).

    CTA j runs MoE reduce task j and K1's seam slice j. The slice's f32 mix weights
    (12 KB, cold) wait on nothing, so they go out ahead of the gates' GRDY poll; its first
    batch of rows (the residual K2's FFN seam slice j wrote on this CTA, and the gates'
    comb / post, device scope) behind that poll; both ahead of the reduce's wait. The
    values land in ``box["pre"]``, ``seam.stage_slice``'s ``pre``: the same loads at the
    same addresses as the slice would issue, the same arithmetic. A CTA without a slice
    (``bid >= SLICES``) loads slice SLICES - 1's and never reads them."""
    assert moe.RED_TASKS == SLICES and moe.RED0 == 0
    tid = fx.thread_idx.x
    task = fx.min(bid, SLICES - 1)
    kc = {
        "S": s,
        "tid": tid,
        "fold": True,
        "ld_in": seam.ld_f32_dev,
        "args": {
            "res_in": res_in,
            "comb_in": comb_in,
            "post_in": post_in,
            "hc_fn": hc_fn,
        },
    }

    def fn_loads():
        box["fn"] = seam.slice_fn_loads(kc, task)

    def row_loads():
        c0 = task * seam.COLS
        first = first_rounds(tid, s * seam.KT, lambda e: seam.slice_loads(kc, c0, e))
        box["pre"] = (first, box["fn"])

    return fn_loads, row_loads


def merges(k2: MonoBuild, k1: MonoBuild) -> bool:
    """Whether K2 build ``k2`` and the next layer's K1 build ``k1`` launch as one: TP4
    target builds (``MonoBuild.tuned_tp4``) of one width in ``MERGE_TOKENS``, not token
    parallel, K1 folding K2's post. TP2, TP8, the draft route, the FFN launch and
    ``generic=True`` never merge."""
    return (
        k2.tuned_tp4
        and k1.tuned_tp4
        and k1.fold
        and k2.tokens == k1.tokens
        and k2.tokens in MERGE_TOKENS
        and not k2.tok_par
        and not k1.tok_par
        and k2.timeline == k1.timeline
        and route_of(k2) == route_of(k1)
        and (k2.fault_site, k2.fault_after) == (k1.fault_site, k1.fault_after)
    )


def _k1_part(key: MonoBuild):
    """K1's code (``layer.build_mono_k1``) as a merged launch's second part: its LDS
    struct pair and ``part(bid, sl, fv, ep, ...)`` on the seam / front LDS views at epoch ep."""
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS
    layout = scratch_layout(s, tp, key.timeline, key.tuned, **route_of(key))
    half = peer_half_bytes(tp)
    fkey = _front_key(key)
    FrontLds = mb_front.front_lds(s, Dims(tp))
    # token parallel: the seam, wqkv and qkv on this rank's rows
    own_n = s // tp if key.tok_par else s
    # the norms past the slices' CTAs (the wqkv waits on them), and past a split wqkv's
    NORM0 = 2 * WQKV_TASKS if wqkv_split(s, own_n) else SLICES
    GATE0 = NORM0 + own_n
    assert GATE0 + own_n <= BLOCKS

    @fx.struct
    class SeamLds:
        red: fx.Array[fx.Float32, WAVES * 2 * 64 * 4, 16]
        rl: fx.Array[fx.Float32, s * seam.KT, 16]
        fl: fx.Array[fx.Float32, seam.MIX * seam.KT, 16]

    @fx.union
    class K1Lds:
        seam: SeamLds
        front: FrontLds  # type: ignore[valid-type]

    # the index query here (``index_query``) only where it is reproduced
    assert not key.iq or (key.index and index_query.fused(s, key.tok_par)), key
    IW0 = (GATE0 + own_n) % BLOCKS  # the head weights' CTAs, past the gates'
    iw = 2 * -(-own_n // 16) if key.iq else 0
    QKV0 = IW0 + iw if GATE0 + 2 * own_n + iw <= BLOCKS else 0
    # a TP4 index source of one token tile (``iw_help_at``): a head-weight CTA that reads
    # its ten K splits (160 KB) alone delays its q wait, wq_b and index query to the end
    # of K1. It keeps IW_KEEP splits; the rest run on the IW_HELPERS CTAs from IWH0, idle
    # from their x wait to their q wait, and come back as tagged pairs. Each split's MFMA
    # chain and the sum's split order are unchanged: the same bits
    IWH0 = BLOCKS - index_query.IW_HELPERS
    iw_help = iw_help_at(key)

    @flyc.jit
    def part(
        bid,
        sl,
        fv,
        ep,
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
        early,
    ):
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
        flayout = {n: layout[n] for n in front_scratch(s, Dims(tp), key.tuned)}
        if const_expr(fkey.copies):
            # the polled flags' COPIES copies, in their trailing regions
            flayout["xrdy"] = layout["xrdy_c"]
            flayout["qrdy"] = layout["qrdy_c"]
        c = mb_front.front_context(fkey, fv, fargs, scratch, tag, flayout)
        c["index"] = key.index
        if const_expr(key.iq):
            c["iq_chains"] = index_query.iq_chains(s)
        if const_expr(iw_help):
            # the helpers' and the head-weight CTAs' loads IW_AHEAD steps ahead
            c["iw_ahead"] = True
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
        # the gates that wrote post / comb / pre ran on other CTAs of this launch
        ca["ld_in"] = seam.ld_f32_dev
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

        # the slice's loads K2's part issued before its reduce (``slice_early``)
        slice_loads = early["pre"]

        def seam_slice():
            stamp(c, 32)
            for task in range(first_task(bid, 0), SLICES, BLOCKS):
                seam.stage_slice(ca, task, slice_loads)
            gpu.barrier()
            stamp(c, 33)

        def store(t, col, ys, live):
            store_x8(c, t, col, ys, live)
            if const_expr(key.index):
                # the normed input, SGLang's compressor and indexer's input
                store_normed(normed_out, plus(t0, t), col, ys, live)
                if const_expr(key.tok_par):
                    push_bf_row(ca, bases, pl["nbg"], plus(t0, t), col, ys, live)

        def seam_norm():
            for t in range(first_task(bid, NORM0), own_n, BLOCKS):
                seam.stage_norm(ca, t, store)
                publish_x8(c, t)
            gpu.barrier()
            stamp(c, 34)

        def seam_gate():
            # only K2 reads the mixes, so they fill q's wait; the gate's LDS aliases the front's
            gpu.barrier()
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
                help = None
                if const_expr(iw_help):
                    help = scratch + fx.Int64(layout["iwh"][0])
                    if bid >= IWH0:
                        index_query.run_iw_help(
                            c, c["args"], own_n, help, bid - IWH0, t0
                        )
                index_query.run_iw(c, c["args"], own_n, IW0, c["xl"], t0, push, help)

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
                        gather_row(ca, preg(own, pl["nbg"], "nbg"), t, normed_out)
                        mb_front.qr_from(c, preg(own, pl["qrg"], "qrg"), t)
                    if const_expr(key.iq):
                        index_query.iw_from(c, preg(own, pl["iwg"], "iwg"), t)
        stamp(c, 40)

    return part, SeamLds, FrontLds


def _k2_part(key: MonoBuild):
    """K2's code (``layer.build_mono_k2``: the attention back on K1's q, its wo_b partial
    pushed to every rank, then ``run_ffn``) as a merged launch's first part, its FFN half
    ``run_ffn(merged=True)``: ``part(bid, lds, ep, ...)``; its LDS members."""
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS
    layout = scratch_layout(s, tp, key.timeline, key.tuned, **route_of(key))
    bkey = _back_key(key)
    rs = route_shape(_moe_key(key))
    assert rs.experts // 64 in SORT_NETS
    back_m = mb_back.back_lds_members(s, Dims(tp))
    SplitLds, GemvLds = back_m["split"], back_m["gemv"]
    MoeLds = moe.moe_smem(s, rs)
    half = peer_half_bytes(tp)
    assert SLICES + 2 * s <= BLOCKS
    SeamLds = _seam_lds(s)

    @flyc.jit
    def part(
        bid,
        lds,
        ep,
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
        k1_pre,
    ):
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
        }
        blayout = {n: layout[n] for n in back_scratch(s, Dims(tp), tuned=key.tuned)}
        if const_expr(bkey.copies):
            # the polled flags' COPIES copies, in their trailing regions
            blayout["crdy"] = layout["crdy_c"]
            blayout["ardy"] = layout["ardy_c"]
        views = {"split": lds.split.peek(), "gemv": lds.gemv.peek()}
        c = mb_back.back_context(bkey, views, bargs, scratch, tag, blayout)
        if const_expr(key.timeline):
            c["tl"] = timeline_row(scratch, layout["timeline"][0], bid)
        amb = Mailbox(tag)

        cp = {"put_bf": amb.put_bf, "rank": rank}
        c["wob_out"] = lambda t, col, v0, v1: push_attn_pair(
            cp, bases, s // tp if key.tok_par else None, s, t, col, [v0, v1]
        )
        epoch_begin({"bid": bid, "tid": fx.thread_idx.x}, epoch, ep)
        if const_expr(key.index):
            # the indexer's top-k came after K1; each split task waits on its token's krdy
            c["krdy"] = scratch + fx.Int64(layout["krdy"][0])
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
        run_ffn(key, lds, a, amb, bases, own, rank, ep, merged=True, k1_pre=k1_pre)

    return part, (SplitLds, GemvLds, SeamLds, MoeLds)


def build_mono_k2k1(k2key: MonoBuild, k1key: MonoBuild):
    """Build K2 (``k2key``) of layer l and K1 (``k1key``) of layer l + 1 as one launch.

    Its arguments: K2's (``build_mono_k2``) up to ``out``, then K1's (``build_mono_k1``)
    up to ``iw_out`` prefixed ``f_``, then the scratch, peers, rank and epoch they share."""
    assert merges(k2key, k1key), (k2key, k1key)
    s, tp = k2key.tokens, k2key.tp
    half = peer_half_bytes(tp)
    k2part, (SplitLds, GemvLds, SeamLds, MoeLds) = _k2_part(k2key)
    k1part, K1SeamLds, FrontLds = _k1_part(k1key)

    @fx.union
    class MergedLds:
        split: SplitLds  # type: ignore[valid-type]
        gemv: GemvLds  # type: ignore[valid-type]
        seam: SeamLds  # type: ignore[valid-type]
        moe: MoeLds  # type: ignore[valid-type]
        k1seam: K1SeamLds  # type: ignore[valid-type]
        k1front: FrontLds  # type: ignore[valid-type]

    name = kernel_symbol(
        "dsv41_mono_k2k1",
        s=s,
        tp=tp,
        c=k2key.compressed,
        i=k2key.index,
        kt=k1key.kt,
        ki=k1key.index,
        **({"q": 1} if k1key.iq else {}),
        **_variant(k2key),
        **({"h4": 1} if iw_help_at(k1key) else {}),
        se=1,
    )
    keyed = (key_tuple(k2key, SOURCES), key_tuple(k1key, SOURCES))

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k2k1(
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
        f_res_in: Int64,
        f_pend: Int64,
        f_post_in: Int64,
        f_comb_in: Int64,
        f_pre_in: Int64,
        f_hc_fn: Int64,
        f_hc_scale: Int64,
        f_hc_base: Int64,
        f_attn_w: Int64,
        f_res_out: Int64,
        f_aux_out: Int64,
        f_aux_stride: Int32,
        f_post_out: Int64,
        f_comb_out: Int64,
        f_pre_out: Int64,
        f_wqkv: Int64,
        f_wqkv_s: Int64,
        f_qn_w: Int64,
        f_kvn_w: Int64,
        f_wqb: Int64,
        f_wqb_s: Int64,
        f_cos_sin: Int64,
        f_pos: Int64,
        f_slot: Int64,
        f_slot_words: Int32,
        f_swa: Int64,
        f_swa_stride: Int64,
        f_swa_block: Int32,
        f_swa_idx: Int64,
        f_swa_lens: Int64,
        f_topk: Int64,
        f_topk_lens: Int64,
        f_kt: Int64,
        f_klen: Int64,
        f_q: Int64,
        f_normed_out: Int64,
        f_qr_out: Int64,
        f_iq_w: Int64,
        f_iq_ws: Int64,
        f_iw_w: Int64,
        f_iw_scale: Int32,
        f_num_pos: Int32,
        f_iq_out: Int64,
        f_iqs_out: Int64,
        f_iw_out: Int64,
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
                fault_site=k2key.fault_site or None,
                fault_after=k2key.fault_after,
            )
        ):
            bid = fx.block_idx.x
            lds = fx.SharedAllocator().allocate(MergedLds)
            ep = _epoch(epoch)
            box = {}
            k1_pre = slice_early(s, bid, f_res_in, f_comb_in, f_post_in, f_hc_fn, box)
            k2part(
                bid,
                lds,
                ep,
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
                k1_pre,
            )
            # this CTA's MoE reduce stores (``out``) landed; its LDS is K1's from here
            wait_vmem()
            gpu.barrier()
            # K1 at the next epoch, as the next launch would read it (``epoch_end``)
            k1part(
                bid,
                lds.k1seam.peek(),
                lds.k1front.peek(),
                ep + 1,
                f_res_in,
                f_pend,
                f_post_in,
                f_comb_in,
                f_pre_in,
                f_hc_fn,
                f_hc_scale,
                f_hc_base,
                f_attn_w,
                f_res_out,
                f_aux_out,
                f_aux_stride,
                f_post_out,
                f_comb_out,
                f_pre_out,
                f_wqkv,
                f_wqkv_s,
                f_qn_w,
                f_kvn_w,
                f_wqb,
                f_wqb_s,
                f_cos_sin,
                f_pos,
                f_slot,
                f_slot_words,
                f_swa,
                f_swa_stride,
                f_swa_block,
                f_swa_idx,
                f_swa_lens,
                f_topk,
                f_topk_lens,
                f_kt,
                f_klen,
                f_q,
                f_normed_out,
                f_qr_out,
                f_iq_w,
                f_iq_ws,
                f_iw_w,
                f_iw_scale,
                f_num_pos,
                f_iq_out,
                f_iqs_out,
                f_iw_out,
                scratch,
                sym,
                peers,
                rank,
                epoch,
                box,
            )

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
        f_res_in: Int64,
        f_pend: Int64,
        f_post_in: Int64,
        f_comb_in: Int64,
        f_pre_in: Int64,
        f_hc_fn: Int64,
        f_hc_scale: Int64,
        f_hc_base: Int64,
        f_attn_w: Int64,
        f_res_out: Int64,
        f_aux_out: Int64,
        f_aux_stride: Int32,
        f_post_out: Int64,
        f_comb_out: Int64,
        f_pre_out: Int64,
        f_wqkv: Int64,
        f_wqkv_s: Int64,
        f_qn_w: Int64,
        f_kvn_w: Int64,
        f_wqb: Int64,
        f_wqb_s: Int64,
        f_cos_sin: Int64,
        f_pos: Int64,
        f_slot: Int64,
        f_slot_words: Int32,
        f_swa: Int64,
        f_swa_stride: Int64,
        f_swa_block: Int32,
        f_swa_idx: Int64,
        f_swa_lens: Int64,
        f_topk: Int64,
        f_topk_lens: Int64,
        f_kt: Int64,
        f_klen: Int64,
        f_q: Int64,
        f_normed_out: Int64,
        f_qr_out: Int64,
        f_iq_w: Int64,
        f_iq_ws: Int64,
        f_iw_w: Int64,
        f_iw_scale: Int32,
        f_num_pos: Int32,
        f_iq_out: Int64,
        f_iqs_out: Int64,
        f_iw_out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k2k1(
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
            f_res_in,
            f_pend,
            f_post_in,
            f_comb_in,
            f_pre_in,
            f_hc_fn,
            f_hc_scale,
            f_hc_base,
            f_attn_w,
            f_res_out,
            f_aux_out,
            f_aux_stride,
            f_post_out,
            f_comb_out,
            f_pre_out,
            f_wqkv,
            f_wqkv_s,
            f_qn_w,
            f_kvn_w,
            f_wqb,
            f_wqb_s,
            f_cos_sin,
            f_pos,
            f_slot,
            f_slot_words,
            f_swa,
            f_swa_stride,
            f_swa_block,
            f_swa_idx,
            f_swa_lens,
            f_topk,
            f_topk_lens,
            f_kt,
            f_klen,
            f_q,
            f_normed_out,
            f_qr_out,
            f_iq_w,
            f_iq_ws,
            f_iw_w,
            f_iw_scale,
            f_num_pos,
            f_iq_out,
            f_iqs_out,
            f_iw_out,
            scratch,
            sym,
            peers,
            rank,
            epoch,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch
