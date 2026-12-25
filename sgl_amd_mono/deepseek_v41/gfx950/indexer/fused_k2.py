# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K2 with the indexer's FULL K2i scoring phase hosted in its CTA tail.

This is ``layer.build_mono_k2``'s kernel body copied under ``indexer/`` so the index
side can host its scorer inside K2 without changing arch-owned files. The body is
identical except for the 15 K2i launch arguments, the tail call after ``run_ffn`` and
no key-table prologue: it is hosted only where the step's top-512 slots are inputs, so
K1 built the table; non-index and standalone launches keep ``layer.build_mono_k2``
untouched.

The host side (``indexer/runner.py``) stashes a FULL ``K2iRunner.score`` launch and
returns this build from ``DSV41MonoRunner.k2_kernel``, splicing the 15 K2i arguments
before the launch. K2i depends only on K1's index query (complete before K2 starts)
and writes disjoint ``ilog`` columns per CTA, so its CTA tail needs no cross-CTA
wait; a workgroup barrier hands the LDS union from ``run_ffn`` to the scorer.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.epoch import (
    epoch_begin,
    epoch_end,
    gstore,
    kernel_symbol,
)
from sgl_amd_mono.common.ops import lds_barrier, peer_bases
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    first_task,
    kernel_sources,
    key_tuple,
)
from sgl_amd_mono.common.stamps import stamp, timeline_row
from sgl_amd_mono.common.sync import Mailbox, preg, publish, sreg
from sgl_amd_mono.deepseek_v41.gfx950.attention import back as mb_back
from sgl_amd_mono.deepseek_v41.gfx950.attention.plan import (
    Dims,
    back_scratch,
)
from sgl_amd_mono.deepseek_v41.gfx950.stages import moe, seam
from sgl_amd_mono.deepseek_v41.gfx950.stages.dims import Dims as StageDims
from sgl_amd_mono.deepseek_v41.gfx950.stages.gemv import plus
from sgl_amd_mono.deepseek_v41.gfx950.stages.moe_shape import (
    SORT_NETS,
    route_shape,
)
from sgl_amd_mono.deepseek_v41.gfx950.token_par import (
    own_view,
    peer_offsets,
)

from ..layer import (
    COUNTERS,
    EPOCH_COUNTERS,
    HIDDEN,
    MAX_TOKENS,
    SLICES,
    MonoBuild,
    _back_key,
    _epoch,
    _moe_key,
    _variant,
    ffn_plan,
    peer_half_bytes,
    push_attn_pair,
    push_bf_row,
    route_of,
    run_ffn,
    scratch_layout,
    store_normed,
)
from . import k2i as _k2i

SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)


def _k2i_args(
    iq,
    iqs,
    iw,
    plane,
    pscale,
    iplan,
    itab,
    ibatch,
    ibound,
    ilog,
    itab_stride,
    itab_len,
    ishift,
    lstride,
    reindex,
    per_req,
):
    """The 16 K2i arguments by name, in ``k2i.build_k2i``'s order (i64s, then i32s)."""
    return {
        "iq": iq, "iqs": iqs, "iw": iw, "plane": plane, "pscale": pscale,
        "iplan": iplan, "itab": itab, "ibatch": ibatch, "ibound": ibound,
        "ilog": ilog, "itab_stride": itab_stride, "itab_len": itab_len,
        "ishift": ishift, "lstride": lstride, "reindex": reindex,
        "per_req": per_req,
    }  # fmt: skip


@flyc.jit
def run_ffn_k2i(
    key: MonoBuild, lds, a: dict, amb, bases, own, rank, ep, k2i_args, k2i_rows_lds
):
    """Run the FFN seam, the MoE, its all-reduce, the hosted K2i tail and the epoch update."""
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
    if const_expr(tp == 2):
        # K2 pushes this rank's own wo_b partials here (``push_attn_pair``)
        ca["attn_self"] = sreg(scratch, layout["attn_self"][0], "attn_self")
        # TP2 K2: the attention TP-sum partials are plain 4 B sentinel words
        ca["sent_attn"] = True
        ca["atts"] = preg(own, peer_offsets(s, tp)["atts"], "atts")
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
        publish(cb["put"], cb["xrdy"], plus(t0, t), 1, tid == 0)
        if const_expr(key.tok_par):
            # the row landed in every rank's xg region: flag it for their MoE
            if tid == 0:
                for p in range_constexpr(tp):
                    if rank != p:
                        cb["put"](preg(bases[p], xgr, "xg"), plus(t0, t), 1)
    # the K2i/MoE phases reuse the seam's LDS: an LDS hand-off, not a global fence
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
    # K2i in the CTA tail: every CTA takes ug tasks in moe.run_moe (the one-token
    # tile path), so the shared-expert CTAs have no slack before ug; the scorer
    # runs after the MoE on arrival-order tickets, hiding in the CTA-retirement
    # skew (the earliest CTAs claim the steps, the last ones skip).
    lds_barrier()
    _k2i.score_hosted_tail(ca, k2i_args, k2i_rows_lds, s, bid)

    def reset():
        # the MoE counter slot 128 launch pairs ahead: its last use is long done
        slot = (ep + 128) & 255
        for region in COUNTERS:
            gstore(cb[region].value + fx.Int64(slot * 4), fx.Int32(0), words=1)

    epoch_end({"bid": bid, "tid": tid}, a["epoch"], ep, reset)


def build_mono_k2_fused(key: MonoBuild):
    """Build K2 (attention back, seam, MoE, TP sum) with K2i's FULL scorer in its tail.

    ``key.index`` must be true: an index source's K2 is the just-after-K1 consumer of
    K1's FP4 index query (K1 wrote ``iq``/``iqs``/``iw`` before this launch starts),
    and of the key table K1 built from the step's given top-512 (``kt`` / ``klen``,
    read as a consumer layer's K2 reads them).  The 16 K2i arguments lead the kernel
    signature (so the K2 args keep one entry load block, 12.s2's spill fix).  A
    one-request s6 TP2 step (h5/h6) runs the scorer after ``moe.run_moe`` on
    arrival-order tickets (``score_hosted_tail``); every other index shape runs its
    own walk-plan row after ``run_ffn`` in the CTA tail.  Each step writes only its
    own logits columns."""
    assert key.index and key.compressed, key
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
        k2i: _k2i.RowsLds  # type: ignore[valid-type]

    name = kernel_symbol(
        "dsv41_mono_k2_fused",
        s=s,
        tp=tp,
        c=key.compressed,
        i=key.index,
        **_variant(key),
    )
    keyed = key_tuple(key, SOURCES)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k2(
        k2_iq: Int64,
        k2_iqs: Int64,
        k2_iw: Int64,
        k2_plane: Int64,
        k2_pscale: Int64,
        k2_iplan: Int64,
        k2_itab: Int64,
        k2_ibatch: Int64,
        k2_ibound: Int64,
        k2_ilog: Int64,
        k2_itab_stride: Int32,
        k2_itab_len: Int32,
        k2_ishift: Int32,
        k2_lstride: Int32,
        k2_reindex: Int32,
        k2_per_req: Int32,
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
                cp, bases, s // tp if key.tok_par else None, s, t, col, [v0, v1]
            )
            # K1 built the key table (hosted only where the step's top-512 slots are
            # inputs, indexer/runner.py): no stage_kt prologue and no krdy, K2 reads
            # kt / klen as a consumer layer's does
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
            k2i_args = _k2i_args(
                k2_iq,
                k2_iqs,
                k2_iw,
                k2_plane,
                k2_pscale,
                k2_iplan,
                k2_itab,
                k2_ibatch,
                k2_ibound,
                k2_ilog,
                k2_itab_stride,
                k2_itab_len,
                k2_ishift,
                k2_lstride,
                k2_reindex,
                k2_per_req,
            )
            # The one-request target shape (h5/h6, s6 TP2): the shared-expert CTAs
            # take no ug task and wait ~25 us for the routed experts before down, so
            # K2i's whole 256-row plan fits there (spread over the 72 shared CTAs).
            hosted = s == 6 and tp == 2 and not key.tok_par
            if const_expr(hosted):
                run_ffn_k2i(
                    key,
                    lds,
                    a,
                    amb,
                    bases,
                    own,
                    rank,
                    ep,
                    k2i_args,
                    lds.k2i.peek().rows.ptr,
                )
            else:
                run_ffn(key, lds, a, amb, bases, own, rank, ep)
                # K2i's FULL scoring in this launch's CTA tail: K1 (its only input) is
                # complete before K2 starts and the CTAs are independent, so no
                # cross-CTA wait. The LDS union is handed over by a workgroup barrier.
                lds_barrier()
                _k2i.score_plan_row(c, k2i_args, lds.k2i.peek().rows.ptr, s, bid)

    @flyc.jit
    def launch(
        k2_iq: Int64,
        k2_iqs: Int64,
        k2_iw: Int64,
        k2_plane: Int64,
        k2_pscale: Int64,
        k2_iplan: Int64,
        k2_itab: Int64,
        k2_ibatch: Int64,
        k2_ibound: Int64,
        k2_ilog: Int64,
        k2_itab_stride: Int32,
        k2_itab_len: Int32,
        k2_ishift: Int32,
        k2_lstride: Int32,
        k2_reindex: Int32,
        k2_per_req: Int32,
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
            k2_iq,
            k2_iqs,
            k2_iw,
            k2_plane,
            k2_pscale,
            k2_iplan,
            k2_itab,
            k2_ibatch,
            k2_ibound,
            k2_ilog,
            k2_itab_stride,
            k2_itab_len,
            k2_ishift,
            k2_lstride,
            k2_reindex,
            k2_per_req,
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
