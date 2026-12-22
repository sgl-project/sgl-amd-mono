# SPDX-License-Identifier: Apache-2.0
"""One wide-row DSA post-attention launch: T4 .. T6 + MoE front tail.

    o_proj -> RS + residual -> MLP AttnRes seam -> MoE front
    -> route (+ sort) / shared SiTU -> shared down

Reuses the post-attention half of ``gfx950/layer.py`` without T1..T3 or KDA for
DSA layers (whose attention stops at ``forward_pre_o_proj``). Uses its own peer
ring and scratch (``peers_dsa``, ``scratch_dsa``) while sharing the epoch ring,
sort buffer, and activation buffers with the KDA layer launches.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, rocdl
from flydsl.expr.typing import Int32, Int64

from sgl_amd_mono.common import fast_cache, guard
from sgl_amd_mono.common.ops import CM_DEV, CM_SYS, KernArgs, load_ptr64, sfresh64, sload64, uniform
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    first_task,
    kernel_sources,
    key_tuple,
)
from sgl_amd_mono.common.sync import sreg
from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt
from sgl_amd_mono.kimi_k3.gfx950.stamps import stamp, stamp_begin, stamp_flush
from sgl_amd_mono.kimi_k31.gfx950 import chain as post
from sgl_amd_mono.kimi_k31.gfx950.stages import coll
from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf
from sgl_amd_mono.kimi_k31.gfx950.stages.attnres import gc_pairs, red_words
from sgl_amd_mono.kimi_k31.gfx950.stages.gemm_coll import (
    _arrive_all,
    _push_band_flag,
    dev_emit,
)
from sgl_amd_mono.kimi_k31.gfx950.stages.tile import atomic_lin, bf16_emit, bf16_lin
from sgl_amd_mono.kimi_k31.gfx950.stages.tile_mma import (
    BK,
    DEPTH,
    RW,
    mma_tile,
    pad_units,
    w_preload,
)
from sgl_amd_mono.kimi_k31.opt import (
    OPT_GRAM_CACHE,
    OPT_PAD_SKIP,
    OPT_ROUTER_TILES,
    OPT_SDOWN_PLACE,
    OPT_SMALL_ROWS,
    OPT_TOPK_SLIM,
    OPT_TOPK_SLIM_WIDE,
)
from sgl_amd_mono.kimi_k31.plan import Plan

SOURCES = kernel_sources(__name__)

TP, H, SL, KO = coll.TP, post.H, post.H // coll.TP, post.KO
CNT_STRIDE = 32
ROUTER_CNT = 8  # counters(): front tiles an OPT_ROUTER_TILES build may add (up to tm == 2)
MARKS = (
    "start",
    "t4 oproj",
    "t5 rs",
    "t5 seam",
    "t6 front",
    "route",
    "situ",
    "sdown",
)
TL_POINTS = len(MARKS)

_BUILDS: dict = {}


def tail_groups(m, gf, gs, nf, sort, opt):
    """The build's tail, as the KDA layer launch's (``mf.tail_mode``: 0, 1 on group CTAs, 3 with the router
    tiles too); its plan is laid out for it."""
    n_s = ((m + gs.bm - 1) // gs.bm) * ((H + gs.bn - 1) // gs.bn)
    sort = ("sgl" if sort is True else sort) or None
    return mf.tail_mode(opt, m, sort, gf, nf, n_s)


def plan(
    m,
    go,
    gf,
    gs,
    nf,
    nvb_m,
    timeline=False,
    nbk=8,
    gram_cache=False,
    tail_groups=False,
):
    """Combined plan for ``dsa_post`` (post-attention chain + MoE front tail).

    Reserves ``o_xs`` for ``nbk`` blocks so every ``nvb_m`` sharing one peer ring
    places all mailbox regions at identical byte offsets.
    """
    assert 0 <= nvb_m <= nbk, (nvb_m, nbk)
    assert go.ks > 0 and go.bm % go.ks == 0 and SL % go.bn == 0, (go,)
    po = post.plan(m, go, gf, nf, nbk)
    p = Plan()
    for r in po.regions:
        p.region("o_" + r.name, r.nbytes, r.peer)
    for s in po.stages:
        p.stage(
            s.name if s.name != "seam" else "mseam",
            s.tasks,
            tuple(w if w != "seam" else "mseam" for w in s.waits_on),
            s.all_ranks,
        )
    assert gf.ks > 0 and gf.bm % gf.ks == 0, (gf.bm, gf.ks)
    nbf = (m + gf.bm // gf.ks - 1) // (gf.bm // gf.ks)
    # tail_groups: the build's ``tail_groups(...)`` (0 / False, 1 / True: group CTAs, 3: and the router tiles)
    rt = mf.router_tile(m, gf) if tail_groups == 3 else None
    ft = mf.front_tiles(gf.bn, rt[0] if rt is not None else None)
    tnf = ft["tnf"]
    p.region("rgat", m * mf.E * 4)
    p.region("lgat", m * mf.LAT * 2)
    p.region("fgf", TP * nbf * ft["ntg"] * 8)
    p.region("fbuf", m * nf * 4, peer=False)
    p.region("sgu", m * 2 * mf.SI * 2, peer=False)
    p.region("smark", nbf * tnf * 8, peer=False)
    p.region("hbuf", m * mf.SI * 2, peer=False)
    p.region("hmark", m * 8, peer=False)
    p.region("srtmk", 8, peer=False)
    p.stage("route", m, waits_on=("front",), all_ranks=True)
    p.stage("situ", m, waits_on=("front",))
    p.stage(
        "sdown",
        ((m + gs.bm - 1) // gs.bm) * ((H + gs.bn - 1) // gs.bn) * gs.ks,
        waits_on=("situ",),
    )
    if timeline:
        p.region("tl", int(timeline) * BLOCKS * TL_POINTS * 8, peer=False)
    if gram_cache:  # OPT_GRAM_CACHE, as in the KDA layer launch (this launch's own cache)
        p.region("gcache", m * gc_pairs(nbk) * 4, peer=False)
    if (
        tail_groups
    ):  # OPT_TAIL_GROUPS, as in the KDA layer launch (the build's ``tail_groups(...)``)
        p.region("ecnt", mf.E * (8 if m <= mf.SORT_MAX_ROWS else 4), peer=False)
        p.region("emark", 8, peer=False)
        p.region("rmark", m * 8, peer=False)
    return p.check(), po


def counters(m, go, gf, nf):
    """int32 tile counters a ``dsa_post`` build uses (o_proj + front + sort)."""
    assert go.ks > 0 and go.bm % go.ks == 0 and SL % go.bn == 0, (go,)
    return (
        ((m + go.bm - 1) // go.bm) * (H // go.bn)
        + ((m + gf.bm - 1) // gf.bm) * ((nf + gf.bn - 1) // gf.bn)
        + 2
        + ROUTER_CNT  # OPT_ROUTER_TILES builds: the front's tiles past the uniform ones
    ) * CNT_STRIDE


def dsa_post(
    m,
    go,
    gf,
    gs,
    nf,
    nvb_m=0,
    nbk=8,
    launches=1,
    eps=1e-5,
    half_bytes=0,
    timeline=False,
    front_rows=None,
    sort=False,
    o_fmt=wfmt.BF16,
    opt=0,
    gram_cached=None,
    pre_ld=H,
    write_logits=True,
    sh_out_remote=False,
):
    """Build the DSA post-attention launch; returns ``(launch, plan)``.

    ``prefix`` and ``prefix_out`` are this rank's columns of full-width ``[rows, H]``
    buffers (row stride ``H``, pointer at ``col0 = 2 * rank * SL``); ``pfx_bytes``
    bounds readable bytes from ``prefix`` so padded bucket rows read 0. ``opt``: the
    ``kimi_k31.opt`` bits (small buckets; the outputs are the same). ``gram_cached``
    (OPT_GRAM_CACHE builds; else ignored): the leading bank snapshots whose Gram entries
    the scratch region ``gcache`` holds for this step (an earlier launch on this scratch
    stored them: ``attnres.attnres_row``).
    """
    sort = ("sgl" if sort is True else sort) or None
    assert sort is None or sort in mf.SORT_KINDS, sort
    gram_cached = int(gram_cached or 0) if opt & OPT_GRAM_CACHE else None
    write_logits = bool(write_logits)
    sh_out_remote = bool(sh_out_remote)
    assert not sh_out_remote or SL % gs.bn == 0, (SL, gs.bn)
    if isinstance(front_rows, bool):
        has_front_rows = front_rows
    else:
        assert front_rows is None or len(front_rows) == 3, front_rows
        has_front_rows = front_rows is not None
    keyed = key_tuple({**locals(), "front_rows": has_front_rows}, SOURCES)
    key = (
        m,
        go.key(),
        gf.key(),
        gs.key(),
        nf,
        nvb_m,
        nbk,
        launches,
        eps,
        half_bytes,
        timeline,
        has_front_rows,
        sort,
        o_fmt,
        opt,
        gram_cached,
        pre_ld,
        write_logits,
        sh_out_remote,
    )
    if key in _BUILDS:
        return _BUILDS[key]
    assert pre_ld in (H, SL), pre_ld
    assert nf == mf.NF and gf.ks > 1 and gs.ks == 1 and KO % go.ks == 0
    assert go.ks > 0 and go.bm % go.ks == 0 and SL % go.bn == 0, (go,)
    assert (KO // go.ks) % BK == 0
    assert 0 <= nvb_m <= nbk, (nvb_m, nbk)
    assert not sort or m <= mf.sort_max_rows(sort), (sort, m)
    assert gram_cached is None or 0 <= gram_cached <= nvb_m, (gram_cached, nvb_m)
    # opt, as in the KDA layer launch: the front's column tiles (OPT_ROUTER_TILES: tail mode 3)
    tmode = tail_groups(m, gf, gs, nf, sort, opt)
    router = tmode == 3
    rbn, rwm, rwn = mf.router_tile(m, gf) if router else (0, 0, 0)
    ft = mf.front_tiles(gf.bn, rbn if router else None)
    pl, po = plan(
        m,
        go,
        gf,
        gs,
        nf,
        nvb_m,
        launches if timeline == "slots" else bool(timeline),
        nbk=nbk,
        gram_cache=gram_cached is not None,
        tail_groups=tmode,
    )
    offs, half = pl.peer_offsets
    assert half_bytes == 0 or half <= half_bytes, (half, half_bytes)
    half = max(half, half_bytes)
    soffs, _ = pl.scratch_offsets
    post_offs = {r.name: offs["o_" + r.name] for r in po.regions if r.peer}
    fo = 2 * half
    rb_o, ct_o = go.bm // go.ks, SL // go.bn
    assert H % gf.ks == 0, (H, gf.ks)
    kto, ktf = KO // go.ks, H // gf.ks
    assert ktf % BK == 0 and (ktf % SL == 0 or SL % ktf == 0), (gf.ks, ktf, SL)
    nown_f = max(ktf // SL, 1)
    tno, tmo = H // go.bn, (m + go.bm - 1) // go.bm
    tnf, tmf = ft["tnf"], (m + gf.bm - 1) // gf.bm
    n_o, n_f = tmo * tno * go.ks, tmf * tnf * gf.ks
    cnt_f = tmo * tno
    rbf = gf.bm // gf.ks
    nbf = (m + rbf - 1) // rbf
    cnt_end = cnt_f + tmf * tnf
    w_rt = cnt_end * CNT_STRIDE
    w_lc = (cnt_end + 1) * CNT_STRIDE
    lay_s = mf.sort_layout(m, sort) if sort else None
    sort_q = sort == "sgl"
    tns, tms = (H + gs.bn - 1) // gs.bn, (m + gs.bm - 1) // gs.bm
    n_s = tms * tns
    sort_post_situ = bool(
        sort == "aux16" and (m > mf.SORT_MAX_ROWS or BLOCKS - m - 1 < max(m, n_s))
    )
    sort_cta = (BLOCKS - 1) if sort_post_situ else (BLOCKS - m - 1)
    help0 = sort_cta - mf.SORT_HELPERS
    # opt, as in the KDA layer launch: the shared down tasks from CTA m on (off the route
    # rows' CTAs 0 .. m - 1) when they fit below the sort CTA and its helpers; a bit that
    # does not apply to the bucket is dropped (the kernel is the one built without it)
    sd_end = (help0 if sort_q else sort_cta) if sort else BLOCKS - m
    sd_base = (
        m
        if opt & OPT_SDOWN_PLACE
        and m <= OPT_SMALL_ROWS
        and not sort_post_situ
        and m + n_s <= sd_end
        else 0
    )
    topk_bit = OPT_TOPK_SLIM if m <= OPT_SMALL_ROWS else OPT_TOPK_SLIM_WIDE
    topk_slim = bool(opt & topk_bit)
    # opt, as in the KDA layer launch: the route rows and the sort on group CTAs 0 .. n_g - 1, the shared
    # down tasks on the CTAs after them
    n_g = mf.route_groups(m)
    tail_grp = bool(tmode)
    assert router or tail_grp == mf.groups_apply(
        opt & mf.groups_bit(m), m, sort, n_f, n_s
    )
    situ_r, n_situ = mf.situ_pack(m, tail_grp)
    sd_place = bool(sd_base)
    if tail_grp:
        # When n_g + n_situ > BLOCKS, situ_row runs an extra round on CTAs n_g .. n_g + n_situ - BLOCKS - 1;
        # place sdown on the highest CTAs (BLOCKS - n_s .. BLOCKS - 1) so it lands on fewer-round
        # situ_row CTAs while staying clear of route_group CTAs 0 .. n_g - 1.
        sd_base = (
            BLOCKS - n_s
            if n_g + n_situ > BLOCKS and n_s <= BLOCKS - n_g
            else n_g
        )
        sd_place, topk_slim = False, False
    # opt, as in the KDA layer launch: no MFMA for a tile's 16-row units wholly past row m
    ps_o, ps_f, ps_s = (
        bool(opt & OPT_PAD_SKIP) and pad_units(m, g.bm) for g in (go, gf, gs)
    )
    opt_tag = (
        (OPT_SDOWN_PLACE if sd_place else 0)
        | (topk_bit if topk_slim else 0)
        | (OPT_GRAM_CACHE if gram_cached is not None else 0)
        | (mf.groups_bit(m) if tail_grp else 0)
        | (OPT_PAD_SKIP if ps_o or ps_f or ps_s else 0)
        | (OPT_ROUTER_TILES if router else 0)
    )
    def _make_wrow_f(a6):
        n_r, n_l = mf.E_R, mf.L_R
        d_r = a6.fr_r
        d_l = a6.fr_l - fx.Int32(n_r)
        d_s = a6.fr_s - fx.Int32(n_r + n_l)

        def _wrow_f(row):
            return row + (row < n_r).select(
                d_r,
                (row < n_r + n_l).select(d_l, d_s),
            )

        return _wrow_f

    assert (
        not sort or sort_post_situ or BLOCKS - m - 1 - mf.SORT_HELPERS >= max(m, n_s)
    ), (m, n_s)
    gems = (go, gf, gs)
    bmx, bnx = max(g.bm for g in gems), max(g.bn for g in gems)
    cwords = max(g.bm * (g.bn + 4) for g in gems)

    @fx.struct
    class AbLds:
        xs: fx.Array[fx.Int32, 2 * bmx * RW, 16]
        ws: fx.Array[fx.Int32, 2 * bnx * RW, 16]

    @fx.struct
    class CLds:
        c: fx.Array[fx.Float32, cwords, 16]

    @fx.struct
    class SortLds:
        masks: fx.Array[fx.Int32, 2 * mf.E, 16]
        bb: fx.Array[fx.Int32, mf.E, 16]
        sa: fx.Array[fx.Int32, WAVES, 16]
        sb: fx.Array[fx.Int32, WAVES, 16]

    @fx.struct
    class GrpLds:
        hd: fx.Array[fx.Int32, mf.GROUP_ROWS * 64 * mf.HEAD_SLOTS * 2, 16]
        sg: fx.Array[fx.Int32, mf.GROUP_ROWS * mf.E, 16]
        bb: fx.Array[fx.Int32, mf.E, 16]
        sa: fx.Array[fx.Int32, WAVES, 16]

    if tail_grp:

        @fx.union
        class Smem:
            ab: AbLds
            c: CLds
            srt: SortLds
            grp: GrpLds

    else:

        @fx.union
        class Smem:
            ab: AbLds
            c: CLds
            srt: SortLds

    @fx.struct
    class Small:
        slot: fx.Array[fx.Int32, 4, 16]
        red: fx.Array[fx.Float32, red_words(nvb_m), 16]

    @fx.struct
    class Tls:
        v: fx.Array[fx.Int64, TL_POINTS, 16]

    cfg_tag = "_".join("x".join(map(str, g.key())) for g in gems)
    name = (
        f"k31_dsa_post_m{m}_{cfg_tag}_n{nf}_m{nvb_m}of{nbk}_l{launches}_hb{half}"
        + (("_tls" if timeline == "slots" else "_tl") if timeline else "")
        + ("_fr" if has_front_rows else "")
        + ({"sgl": "_srt", "aux16": "_srt16"}.get(sort, ""))
        + (f"_o{o_fmt}" if o_fmt != wfmt.BF16 else "")
        + (f"_opt{opt_tag}" if opt_tag else "")
        + (f"_gc{gram_cached}" if gram_cached is not None else "")
        + ("" if write_logits else "_nlg")
        + ("_sho" if sh_out_remote else "")
        + ("_pSL" if pre_ld == SL else "_pH")
    )

    def front_zone(env, sk, tile, m0, ct, n0, bn_, wm_, wn_, nlim):
        """A front task of an OPT_ROUTER_TILES build (tm <= 2 row tiles): K slice ``sk`` of
        tile ``tile = rm * tnf + ct`` (row base ``m0``, column tile ``ct``), whose columns
        ``n0 .. n0 + bn_`` end at ``nlim`` (a router tile: ``mf.L0``)."""
        tid = env["tid"]
        a6 = (
            ka("wf", "cnt", "scratch", "fr_r", "fr_l", "fr_s")
            if const_expr(has_front_rows)
            else ka("wf", "cnt", "scratch")
        )
        wrow_f = _make_wrow_f(a6) if const_expr(has_front_rows) else None
        wpre = w_preload(
            tid, a6.wf, H, nlim, n0, sk * ktf, ktf, gf.bm, bn_, DEPTH, wrow_f
        )
        post._front_wait(
            env["co"], m0, gf.bm, m, (sk * ktf) // SL, nown_f, False, None, False
        )
        fbuf = env["sp"](a6, "fbuf")
        mma_tile(
            tid,
            env["xm"],
            H,
            m,
            m0,
            a6.wf,
            H,
            nlim,
            n0,
            sk * ktf,
            ktf,
            gf.bm,
            bn_,
            wm_,
            wn_,
            env["xs"],
            env["ws"],
            None,
            DEPTH,
            atomic_lin(fbuf, nf, n0, m, nlim, False),
            env["cl"],
            wrow=wrow_f,
            wpre=wpre,
            pad_skip=ps_f,
        )
        _arrive_all(
            tid,
            a6.cnt + fx.Int64(4 * CNT_STRIDE * cnt_f),
            tile,
            gf.ks,
            env["slot"],
            CNT_STRIDE,
        )
        r0 = m0 + sk * rbf
        mf.finish_front(
            env["cf"],
            fbuf,
            env["sp"](a6, "sgu"),
            m,
            r0,
            rbf,
            n0,
            bn_,
            r0 // rbf,
            ct,
            nbf,
            env["sr"](a6, "smark"),
            tnf,
            ft["ntg"],
            nlim,
            ag_lds=env["cl"],
        )

    def dsa_post_body(
        core: Int64,
        wo: Int64,
        wo_s: Int64,
        prefix: Int64,
        prefix_out: Int64,
        bank: Int64,
        cw_m: Int64,
        w_ln: Int64,
        wf: Int64,
        acc_o: Int64,
        bias: Int64,
        lat_out: Int64,
        topk_ids: Int64,
        topk_w: Int64,
        w_sd: Int64,
        sh_out: Int64,
        moe_out: Int64,
        logits_out: Int64,
        cnt: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        slot_i: Int32,
        pfx_bytes: Int64,
        sort_buf: Int64,
        fr_r: Int32,
        fr_l: Int32,
        fr_s: Int32,
    ):
        own = load_ptr64(peers, rank)
        with guard.scope(
            guard.Guard(
                epoch, own=own, peers=peers, rank=rank, npes=TP, flags_offset=fo
            )
        ):
            tid, bid = fx.thread_idx.x, fx.block_idx.x
            alloc = fx.SharedAllocator()
            st = alloc.allocate(Smem)
            small = alloc.allocate(Small).peek()
            slot, red = small.slot.ptr, small.red.ptr
            tls = alloc.allocate(Tls).peek().v.ptr if timeline else None
            stamp_begin(timeline, tls, tid, TL_POINTS)
            lds, cl = st.ab.peek(), st.c.peek().c.ptr
            co = coll.region_context(
                peers, rank, epoch, slot_i, post_offs, half, tid, bid, launches
            )
            tail_offs = {k: offs[k] for k in ("rgat", "lgat", "fgf")}
            cf = coll.region_context(
                peers, rank, epoch, slot_i, tail_offs, half, tid, bid, launches
            )

            def sr(a, region):
                return sreg(a.scratch, soffs[region], region)

            def sp(a, region):
                return a.scratch + fx.Int64(soffs[region])

            # ---- T4: o_proj (core is already ready from forward_pre_o_proj)
            o0 = first_task(bid, max(BLOCKS - n_o, 0))
            for task in range(o0, n_o, BLOCKS):
                sk = task % go.ks
                tile = task // go.ks
                m0 = (tile // tno) * go.bm
                if const_expr(go.ks == 1):
                    nt_raw = tile % tno
                    owner = uniform((nt_raw // ct_o) ^ co["rank"])
                    col_tile = nt_raw % ct_o
                    n0 = (owner * ct_o + col_tile) * go.bn
                    a4 = (
                        ka("core", "wo", "wo_s")
                        if const_expr(o_fmt != wfmt.BF16)
                        else ka("core", "wo")
                    )
                    rs_dst = (
                        co["rs_of"](owner).value
                        + fx.Int64(co["rank"]) * fx.Int64(m * SL * 2)
                    )
                    mma_tile(
                        tid,
                        a4.core,
                        KO,
                        m,
                        m0,
                        a4.wo,
                        KO,
                        H,
                        n0,
                        0,
                        kto,
                        go.bm,
                        go.bn,
                        go.wm,
                        go.wn,
                        lds.xs.ptr,
                        lds.ws.ptr,
                        None,
                        DEPTH,
                        bf16_lin(
                            rs_dst,
                            SL,
                            col_tile * go.bn,
                            m,
                            SL,
                            e=8 if (go.bm * go.bn) % (8 * THREADS) == 0 else 4,
                            cm=CM_SYS,
                        ),
                        cl,
                        CM_DEV,
                        wfmt=o_fmt,
                        w_scale=a4.wo_s if const_expr(o_fmt != wfmt.BF16) else None,
                        pad_skip=ps_o,
                    )
                    rocdl.s_waitcnt(vmcnt=0)
                    gpu.barrier()
                    piece = (m0 // rb_o) * ct_o + col_tile
                    if (tid == 0) & (m0 < m):
                        co["put"](
                            co["fl_of"](owner),
                            co["rank"] * BLOCKS + piece,
                            fx.Int32(1),
                        )
                else:
                    n0 = (tile % tno) * go.bn
                    a4 = (
                        ka("core", "wo", "wo_s", "acc_o", "cnt")
                        if const_expr(o_fmt != wfmt.BF16)
                        else ka("core", "wo", "acc_o", "cnt")
                    )
                    mma_tile(
                        tid,
                        a4.core,
                        KO,
                        m,
                        m0,
                        a4.wo,
                        KO,
                        H,
                        n0,
                        sk * kto,
                        kto,
                        go.bm,
                        go.bn,
                        go.wm,
                        go.wn,
                        lds.xs.ptr,
                        lds.ws.ptr,
                        None,
                        DEPTH,
                        atomic_lin(a4.acc_o, H, n0, m, H, True),
                        cl,
                        CM_DEV,
                        wfmt=o_fmt,
                        w_scale=a4.wo_s if const_expr(o_fmt != wfmt.BF16) else None,
                        pad_skip=ps_o,
                    )
                    _arrive_all(
                        tid,
                        a4.cnt,
                        tile,
                        go.ks,
                        slot,
                        CNT_STRIDE,
                    )
                    piece = ((m0 + sk * rb_o) // rb_o) * ct_o + (n0 % SL) // go.bn
                    _push_band_flag(
                        co,
                        a4.acc_o,
                        m,
                        H,
                        m0 + sk * rb_o,
                        rb_o,
                        n0,
                        go.bn,
                        go.ks,
                        "linbf",
                        SL,
                        piece,
                    )
            stamp(timeline, tls, tid, 1)
            # ---- T5: RS + residual, MLP AttnRes seam
            for piece in range(bid, ((m + rb_o - 1) // rb_o) * ct_o, BLOCKS):
                a5 = ka("prefix", "prefix_out", "scratch", "pfx_bytes")
                post._rs_piece(
                    co,
                    piece,
                    m,
                    SL,
                    rb_o,
                    go.bn,
                    a5.prefix,
                    a5.prefix_out,
                    sr(a5, "o_pdone"),
                    False,
                    None,
                    False,
                    0,
                    H,
                    pre_ld,
                    a5.pfx_bytes,
                )
            stamp(timeline, tls, tid, 2)
            for row in range(bid, m, BLOCKS):
                a5r = ka("prefix_out", "bank", "cw_m", "w_ln", "scratch")
                post._seam_row(
                    co,
                    row,
                    m,
                    SL,
                    rb_o,
                    ct_o,
                    nvb_m,
                    nbk,
                    a5r.prefix_out,
                    a5r.bank,
                    a5r.cw_m,
                    a5r.w_ln,
                    eps,
                    sr(a5r, "o_pdone"),
                    red,
                    False,
                    False,
                    None,
                    False,
                    0,
                    H,
                    gcache=sp(a5r, "gcache") if const_expr(gram_cached is not None) else None,
                    nc=gram_cached if const_expr(gram_cached is not None) else 0,
                    ag_lds=cl,
                )
            stamp(timeline, tls, tid, 3)
            # ---- T6: MoE front
            xm = co["ag_own"].value
            g0 = first_task(bid, max(BLOCKS - n_f, 0))
            for task in range(g0, n_f, BLOCKS):
                if const_expr(router):
                    # the router tiles first, then the tiles from the first latent column on
                    fenv = dict(
                        tid=tid,
                        co=co,
                        cf=cf,
                        sp=sp,
                        sr=sr,
                        xm=xm,
                        xs=lds.xs.ptr,
                        ws=lds.ws.ptr,
                        cl=cl,
                        slot=slot,
                    )
                    rsk = task % gf.ks
                    rtile = task // gf.ks
                    if const_expr(tmf == 1):
                        rm0 = fx.Int32(0)
                        rct = rtile
                    else:
                        rm0 = (rtile // tnf) * gf.bm
                        rct = rtile % tnf
                    if rct < ft["ntr"]:
                        front_zone(
                            fenv, rsk, rtile, rm0, rct, rct * rbn, rbn, rwm, rwn, mf.L0
                        )
                    else:
                        front_zone(
                            fenv,
                            rsk,
                            rtile,
                            rm0,
                            rct,
                            mf.L0 + (rct - ft["ntr"]) * gf.bn,
                            gf.bn,
                            gf.wm,
                            gf.wn,
                            nf,
                        )
                else:
                    sk = task % gf.ks
                    tile = task // gf.ks
                    m0 = (tile // tnf) * gf.bm
                    n0 = (tile % tnf) * gf.bn
                    a6 = (
                        ka("wf", "cnt", "scratch", "fr_r", "fr_l", "fr_s")
                        if const_expr(has_front_rows)
                        else ka("wf", "cnt", "scratch")
                    )
                    wrow_f = _make_wrow_f(a6) if const_expr(has_front_rows) else None
                    wpre = w_preload(
                        tid, a6.wf, H, nf, n0, sk * ktf, ktf, gf.bm, gf.bn, DEPTH, wrow_f
                    )
                    post._front_wait(
                        co, m0, gf.bm, m, (sk * ktf) // SL, nown_f, False, None, False
                    )
                    fbuf = sp(a6, "fbuf")
                    mma_tile(
                        tid,
                        xm,
                        H,
                        m,
                        m0,
                        a6.wf,
                        H,
                        nf,
                        n0,
                        sk * ktf,
                        ktf,
                        gf.bm,
                        gf.bn,
                        gf.wm,
                        gf.wn,
                        lds.xs.ptr,
                        lds.ws.ptr,
                        None,
                        DEPTH,
                        atomic_lin(fbuf, nf, n0, m, nf, False),
                        cl,
                        wrow=wrow_f,
                        wpre=wpre,
                        pad_skip=ps_f,
                    )
                    _arrive_all(
                        tid,
                        a6.cnt + fx.Int64(4 * CNT_STRIDE * cnt_f),
                        tile,
                        gf.ks,
                        slot,
                        CNT_STRIDE,
                    )
                    r0 = m0 + sk * rbf
                    mf.finish_front(
                        cf,
                        fbuf,
                        sp(a6, "sgu"),
                        m,
                        r0,
                        rbf,
                        n0,
                        gf.bn,
                        r0 // rbf,
                        n0 // gf.bn,
                        nbf,
                        sr(a6, "smark"),
                        tnf,
                        ag_lds=cl,
                    )
            stamp(timeline, tls, tid, 4)
            # ---- T6 tail: routing + latent for the experts, shared SiTU + down
            if const_expr(tail_grp):
                gl = st.grp.peek()  # outside the dynamic branch, as the sort's below
                if bid < n_g:
                    a7 = ka(
                        "bias",
                        "lat_out",
                        "topk_ids",
                        "topk_w",
                        *(("logits_out",) if write_logits else ()),
                        "moe_out",
                        "sort_buf",
                        "scratch",
                    )
                    mf.route_group(
                        cf,
                        bid,
                        m,
                        rbf,
                        nbf,
                        gf.bn,
                        a7.bias,
                        a7.lat_out,
                        a7.topk_ids,
                        a7.topk_w,
                        a7.logits_out if const_expr(write_logits) else None,
                        a7.moe_out,
                        a7.sort_buf,
                        lay_s,
                        sp(a7, "ecnt"),
                        sr(a7, "emark"),
                        sr(a7, "rmark"),
                        gl.hd.ptr,
                        gl.sg.ptr,
                        gl.bb.ptr,
                        gl.sa.ptr,
                        nt=ft["ntg"] if router else None,
                        ntr=ft["ntr"] if router else None,
                    )
            # (group builds: no route row a CTA)
            for row in range(bid, 0 if tail_grp else m, BLOCKS):
                if const_expr(sort):
                    a7 = ka(
                        "bias",
                        "lat_out",
                        "topk_ids",
                        "topk_w",
                        *(("logits_out",) if write_logits else ()),
                        "moe_out",
                        "sort_buf",
                        "cnt",
                    )
                    mf.route_row(
                        cf,
                        row,
                        m,
                        rbf,
                        nbf,
                        gf.bn,
                        a7.bias,
                        a7.lat_out,
                        a7.topk_ids,
                        a7.topk_w,
                        a7.logits_out if const_expr(write_logits) else None,
                        qout=(
                            a7.sort_buf + fx.Int64(lay_s["offs"]["q"])
                            if sort_q
                            else None
                        ),
                        tscale=(
                            a7.sort_buf + fx.Int64(lay_s["offs"]["ts"])
                            if sort_q
                            else None
                        ),
                        moe_out=a7.moe_out,
                        cnt=a7.cnt,
                        cnt_word=w_rt,
                        slim=topk_slim,
                    )
                else:
                    a7 = ka(
                        "bias",
                        "lat_out",
                        "topk_ids",
                        "topk_w",
                        *(("logits_out",) if write_logits else ()),
                    )
                    mf.route_row(
                        cf,
                        row,
                        m,
                        rbf,
                        nbf,
                        gf.bn,
                        a7.bias,
                        a7.lat_out,
                        a7.topk_ids,
                        a7.topk_w,
                        a7.logits_out if const_expr(write_logits) else None,
                        slim=topk_slim,
                    )
            if const_expr(sort and not sort_post_situ and not tail_grp):
                sl = st.srt.peek()
                if bid == sort_cta:
                    a7s = ka("cnt", "topk_ids", "topk_w", "sort_buf", "scratch")
                    mf.sort_rows(
                        cf,
                        tid,
                        m,
                        a7s.cnt,
                        w_rt,
                        w_lc,
                        a7s.topk_ids,
                        a7s.topk_w,
                        a7s.sort_buf,
                        lay_s,
                        sr(a7s, "srtmk"),
                        sl.masks.ptr,
                        sl.bb.ptr,
                        sl.sa.ptr,
                        sl.sb.ptr,
                    )
                if const_expr(sort_q):
                    if (bid >= help0) & (bid < sort_cta):
                        a7h = ka("sort_buf", "scratch")
                        mf.place_codes(
                            cf,
                            tid,
                            bid - help0,
                            m,
                            a7h.sort_buf,
                            lay_s,
                            sr(a7h, "srtmk"),
                        )
            stamp(timeline, tls, tid, 5)
            if const_expr(tail_grp and n_g + n_situ > BLOCKS):
                if bid >= n_g:
                    for stask in range(bid - n_g, n_situ, BLOCKS - n_g):
                        a8 = ka("scratch")
                        mf.situ_row(
                            cf,
                            stask * situ_r,
                            m,
                            rbf,
                            tnf,
                            gf.bn,
                            sp(a8, "sgu"),
                            sr(a8, "smark"),
                            sp(a8, "hbuf"),
                            sr(a8, "hmark"),
                            t0=ft["t0"] if router else None,
                            nrows=situ_r,
                        )
            else:
                for stask in range(
                    first_task(bid, max(BLOCKS - n_situ, 0)), n_situ, BLOCKS
                ):
                    a8 = ka("scratch")
                    mf.situ_row(
                        cf,
                        stask * situ_r,
                        m,
                        rbf,
                        tnf,
                        gf.bn,
                        sp(a8, "sgu"),
                        sr(a8, "smark"),
                        sp(a8, "hbuf"),
                        sr(a8, "hmark"),
                        t0=ft["t0"] if router else None,
                        nrows=situ_r,
                    )
            if const_expr(sort_post_situ and not tail_grp):
                sl = st.srt.peek()
                if bid == sort_cta:
                    a7s = ka("cnt", "topk_ids", "topk_w", "sort_buf", "scratch")
                    mf.sort_rows(
                        cf,
                        tid,
                        m,
                        a7s.cnt,
                        w_rt,
                        w_lc,
                        a7s.topk_ids,
                        a7s.topk_w,
                        a7s.sort_buf,
                        lay_s,
                        sr(a7s, "srtmk"),
                        sl.masks.ptr,
                        sl.bb.ptr,
                        sl.sa.ptr,
                        sl.sb.ptr,
                    )
            stamp(timeline, tls, tid, 6)
            sd0 = bid
            if const_expr(sd_base > 0):
                sd0 = first_task(bid, sd_base)
            for task in range(sd0, n_s, BLOCKS):
                if const_expr(sh_out_remote):
                    a9 = ka("w_sd", "peers", "scratch", "rank")
                    hbuf, hmark = sp(a9, "hbuf"), sr(a9, "hmark")
                    c_per_peer = SL // gs.bn
                    m0 = (task // tns) * gs.bm
                    nt_raw = task % tns
                    owner = uniform((nt_raw // c_per_peer) ^ a9.rank)
                    col_tile = nt_raw % c_per_peer
                    n0 = (owner * c_per_peer + col_tile) * gs.bn
                    peer_dst = sload64(
                        sfresh64(a9.peers) + fx.Int64(fx.Int32(TP) + owner) * 8
                    ) + fx.Int64(a9.rank) * fx.Int64(m * SL * 2)
                    sd_e = 8 if (gs.bm * gs.bn) % 4096 == 0 else 4
                    emit_sd = None
                    lin_sd = bf16_lin(
                        peer_dst, SL, col_tile * gs.bn, m, SL, e=sd_e, cm=CM_SYS
                    )
                else:
                    a9 = ka("w_sd", "sh_out", "scratch")
                    hbuf, hmark = sp(a9, "hbuf"), sr(a9, "hmark")
                    m0 = (task // tns) * gs.bm
                    n0 = (task % tns) * gs.bn
                    emit_sd = bf16_emit(a9.sh_out, H, n0, m, H)
                    lin_sd = None
                rows = fx.min(m0 + gs.bm, m) - m0
                wpre = w_preload(
                    tid, a9.w_sd, mf.SI, H, n0, 0, mf.SI, gs.bm, gs.bn, DEPTH
                )
                if tid < rows:
                    cf["poll"]([(hmark, m0 + tid, 1)])
                gpu.barrier()
                mma_tile(
                    tid,
                    hbuf,
                    mf.SI,
                    m,
                    m0,
                    a9.w_sd,
                    mf.SI,
                    H,
                    n0,
                    0,
                    mf.SI,
                    gs.bm,
                    gs.bn,
                    gs.wm,
                    gs.wn,
                    lds.xs.ptr,
                    lds.ws.ptr,
                    emit_sd,
                    DEPTH,
                    lin_sd,
                    cl,
                    CM_DEV,
                    wpre=wpre,
                    pad_skip=ps_s,
                )
            stamp(timeline, tls, tid, 7)
            if const_expr(timeline):
                a = ka("scratch", "slot_i")
                # "slots": a record a launch slot (a live server's step keeps every layer's)
                tl_b = a.slot_i * BLOCKS + bid if const_expr(timeline == "slots") else bid
                stamp_flush(timeline, tls, sp(a, "tl"), tid, tl_b, TL_POINTS)

    ka = KernArgs(
        [
            (n, 8 if t is Int64 else 4)
            for n, t in dsa_post_body.__annotations__.items()
            if n != "return"
        ]
    )
    post_kernel = flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])(
        dsa_post_body
    )

    @flyc.jit
    def launch(
        core: Int64,
        wo: Int64,
        wo_s: Int64,
        prefix: Int64,
        prefix_out: Int64,
        bank: Int64,
        cw_m: Int64,
        w_ln: Int64,
        wf: Int64,
        acc_o: Int64,
        bias: Int64,
        lat_out: Int64,
        topk_ids: Int64,
        topk_w: Int64,
        w_sd: Int64,
        sh_out: Int64,
        moe_out: Int64,
        logits_out: Int64,
        cnt: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        slot_i: Int32,
        pfx_bytes: Int64,
        sort_buf: Int64,
        fr_r: Int32 = 0,
        fr_l: Int32 = 0,
        fr_s: Int32 = 0,
        stream: fx.Stream = fx.Stream(None),
    ):  # noqa: B008
        _ = keyed
        post_kernel(
            core,
            wo,
            wo_s,
            prefix,
            prefix_out,
            bank,
            cw_m,
            w_ln,
            wf,
            acc_o,
            bias,
            lat_out,
            topk_ids,
            topk_w,
            w_sd,
            sh_out,
            moe_out,
            logits_out,
            cnt,
            scratch,
            peers,
            rank,
            epoch,
            slot_i,
            pfx_bytes,
            sort_buf,
            fr_r,
            fr_l,
            fr_s,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    fast_cache.attach(launch, kind=f"{__name__}:dsa_post", keyed=keyed)
    _BUILDS[key] = (launch, pl)
    return launch, pl
