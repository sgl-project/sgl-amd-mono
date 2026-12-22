# SPDX-License-Identifier: Apache-2.0
"""One wide-row DSA pre-attention launch: T1 (MoE tail) -> T2 (AttnRes seam) -> Stage-1 GEMM.

    push -> lred -> up (+ shared + prefix -> mid) -> AttnRes seam -> merged Stage-1 GEMM

Eliminates the column-sharded exit (RCCL all-reduce + fused latent tail + RCCL all-gather +
AttnRes kernel + hipBLASLt Stage-1 GEMM) before every DSA layer in wide verify steps: the
previous layer's MoE partials (``lat_p``, ``sh_p``) and column-sharded ``prefix`` stay in
column-sharded state straight through all 24 DSA layers, writing ``mid`` [m, SL] for
``dsa_post`` and ``s1_out`` [m, nin] (``[fused_qkv_a | g_proj | wk | weights_proj]``) for
DSA attention.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import fast_cache, guard
from sgl_amd_mono.common.ops import CM_DEV, KernArgs, bf16_pair, load_ptr64, rsrc
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    first_task,
    kernel_sources,
    key_tuple,
)
from sgl_amd_mono.common.sync import sreg
from sgl_amd_mono.kimi_k3.gfx950.stamps import stamp, stamp_begin, stamp_flush
from sgl_amd_mono.kimi_k31.gfx950 import pre_attn as pre
from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm
from sgl_amd_mono.kimi_k31.gfx950.stages import coll
from sgl_amd_mono.kimi_k31.gfx950.stages.attnres import gc_pairs, red_words, scalars
from sgl_amd_mono.kimi_k31.gfx950.stages.gemm_coll import _arrive_all
from sgl_amd_mono.kimi_k31.gfx950.stages.tile import atomic_lin, bf16_emit
from sgl_amd_mono.kimi_k31.gfx950.stages.tile_mma import (
    BK,
    DEPTH,
    RW,
    mma_tile,
    pad_units,
    w_preload,
)
from sgl_amd_mono.kimi_k31.opt import OPT_GRAM_CACHE, OPT_PAD_SKIP
from sgl_amd_mono.kimi_k31.plan import Plan

SOURCES = kernel_sources(__name__)

TP, H, SL, LAT, LSL = coll.TP, pre.H, pre.SL, pre.LAT, pre.LSL
CNT_STRIDE = 32
S1_NIN = 3808  # fused_qkv_a (2112) + g_proj (1536) + indexer.wk (128) + weights_proj (32)
MARKS = (
    "start",
    "t1 push",
    "t1 up",
    "t2 seam",
    "t3 s1",
    "end",
)
TL_POINTS = len(MARKS)

# Stage-1 (K = 7168, N = 3808) tile configs across wide row buckets: every range
# fits in one BLOCKS = 256 round with bm % ks == 0 and bm * bn % 512 == 0.
S1_ROW_RANGES = (
    (1, 16, "16:128:1:8:8"),
    (17, 32, "32:64:2:4:4"),
    (33, 64, "64:64:2:4:4"),
    (65, 96, "96:64:2:4:4"),
    (97, 128, "128:64:4:2:4"),
    (129, 144, "160:64:2:4:4"),
    (145, 192, "96:128:2:4:4"),
    (193, 256, "128:128:2:4:4"),
    (257, 320, "160:128:2:4:4"),
    (321, 384, "192:128:4:2:4"),
    (385, 448, "224:128:2:4:4"),
    (449, 480, "256:128:4:2:4"),
)

_BUILDS: dict = {}


def s1_cfg(b: int) -> Gemm:
    """Stage-1 GEMM tile config for bucket ``b`` rows (``K = 7168, N <= 3808``)."""
    for lo, hi, cfg in S1_ROW_RANGES:
        if lo <= b <= hi:
            return Gemm(*(int(v) for v in cfg.split(":")))
    return Gemm(*(int(v) for v in S1_ROW_RANGES[-1][2].split(":")))


def plan(
    m,
    gu,
    gs1,
    nin=S1_NIN,
    nvb_a=0,
    timeline=False,
    nbk=8,
    gram_cache=False,
    sh_in_remote=False,
):
    """Peer and scratch plan for ``dsa_pre``.

    Always reserves ``xs`` for ``nbk`` blocks and ``cap``/``capf`` so every
    ``(nvb_a, capture)`` variant sharing ``peers_dsa_pre`` places all peer
    mailboxes at identical byte offsets.
    """
    assert 0 <= nvb_a <= nbk, (nvb_a, nbk)
    assert gu.ks > 1 and gu.bm % gu.ks == 0 and SL % gu.bn == 0, (gu,)
    assert gs1.ks > 0 and gs1.bm % gs1.ks == 0 and nin % 2 == 0, (gs1, nin)
    rb_u = gu.bm // gu.ks
    ct_u = SL // gu.bn
    nb_u = (m + rb_u - 1) // rb_u
    tasks_u = ((m + gu.bm - 1) // gu.bm) * ct_u * gu.ks
    tasks_s1 = (
        ((m + gs1.bm - 1) // gs1.bm) * ((nin + gs1.bn - 1) // gs1.bn) * gs1.ks
    )
    p = Plan()
    p.region("lrs", TP * m * LSL * 2)
    if not sh_in_remote:
        p.region("srs", TP * m * SL * 2)
    p.region("rsf", TP * m * 8)
    p.region("lag", m * LAT * 2)
    p.region("lss", TP * m * 8)
    p.region("lagf", TP * m * 8)
    p.region("xs", TP * m * scalars(nbk) * 8)
    p.region("ag", m * H * 2)
    p.region("agf", TP * m * 8)
    p.region("cap", m * H * 2)
    p.region("capf", TP * m * 8)
    p.region("shs", m * SL * 4, peer=False)
    p.region("pdone", nb_u * ct_u * 8, peer=False)
    p.region("s1buf", m * nin * 4, peer=False)
    p.stage("push", m * TP)
    p.stage("lred", m, waits_on=("push",), all_ranks=True)
    p.stage("up", tasks_u, waits_on=("lred", "up"), all_ranks=True)
    p.stage("seam", m, waits_on=("up", "seam"), all_ranks=True)
    p.stage("stage1", tasks_s1, waits_on=("seam",), all_ranks=True)
    p.stage("capture", m, waits_on=("seam",), all_ranks=True)
    if timeline:
        p.region("tl", int(timeline) * BLOCKS * TL_POINTS * 8, peer=False)
    if gram_cache:
        p.region("gcache", m * gc_pairs(nbk) * 4, peer=False)
    return p.check()


def counters(m, gu, gs1, nin=S1_NIN):
    """int32 tile counters a ``dsa_pre`` build uses (up + stage1)."""
    tmu, tnu = (m + gu.bm - 1) // gu.bm, SL // gu.bn
    tms1, tns1 = (m + gs1.bm - 1) // gs1.bm, (nin + gs1.bn - 1) // gs1.bn
    return (tmu * tnu + tms1 * tns1) * CNT_STRIDE


@flyc.jit
def _finish_s1(c, fbuf, out, m, nin, r0, rb, n0, bn, ks):
    """Rows r0 .. r0 + rb of a finished FP32 Stage-1 tile -> bf16 ``out``; zero ``fbuf``."""
    tid = c["tid"]
    q2 = bn // 2
    for it in range(tid, rb * q2, THREADS):
        row = r0 + it // q2
        col = n0 + 2 * (it % q2)
        if (row < m) & (col < nin):
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(fbuf),
                    row * nin + col,
                    vec_width=2,
                    dtype=T.f32,
                    cache_modifier=CM_DEV,
                )
            )
            w = bf16_pair(v[0], v[1]).bitcast(fx.Int32)
            bo.buffer_store(w, rsrc(out), (row * nin + col) // 2)
            if const_expr(ks > 1):
                bo.buffer_store(
                    fx.Vector.filled(2, 0.0, fx.Float32),
                    rsrc(fbuf),
                    row * nin + col,
                    cache_modifier=CM_DEV,
                )


def dsa_pre(
    m,
    gu,
    gs1,
    nin=S1_NIN,
    nvb_a=0,
    nbk=8,
    launches=1,
    eps=1e-5,
    eps_n=1e-5,
    capture=False,
    half_bytes=0,
    timeline=False,
    up_norm=True,
    opt=0,
    gram_cached=None,
    sh_in_remote=False,
):
    """Build the DSA pre-attention launch; returns ``(launch, plan)``."""
    capture = "attn_res" if capture is True else (capture or False)
    assert capture in (False, "attn_res", "prefix"), capture
    gram_cached = int(gram_cached or 0) if opt & OPT_GRAM_CACHE else None
    sh_in_remote = bool(sh_in_remote)
    keyed = key_tuple(locals(), SOURCES)
    key = (
        m,
        gu.key(),
        gs1.key(),
        nin,
        nvb_a,
        nbk,
        launches,
        eps,
        eps_n,
        capture,
        half_bytes,
        timeline,
        up_norm,
        opt,
        gram_cached,
        sh_in_remote,
    )
    if key in _BUILDS:
        return _BUILDS[key]
    assert gu.ks > 1 and gu.bm % gu.ks == 0 and SL % gu.bn == 0, (gu,)
    assert gs1.ks > 0 and gs1.bm % gs1.ks == 0 and nin % 2 == 0, (gs1, nin)
    assert 0 <= nvb_a <= nbk, (nvb_a, nbk)
    assert gram_cached is None or 0 <= gram_cached <= nvb_a, (gram_cached, nvb_a)
    ktu, kts1 = LAT // gu.ks, H // gs1.ks
    assert (
        LAT % gu.ks == 0
        and H % gs1.ks == 0
        and ktu % BK == 0
        and kts1 % BK == 0
        and (ktu % LSL == 0 or LSL % ktu == 0)
        and (kts1 % SL == 0 or SL % kts1 == 0)
    ), (gu, gs1)
    pl = plan(
        m,
        gu,
        gs1,
        nin,
        nvb_a,
        launches if timeline == "slots" else bool(timeline),
        nbk=nbk,
        gram_cache=gram_cached is not None,
        sh_in_remote=sh_in_remote,
    )
    offs, half = pl.peer_offsets
    assert half_bytes == 0 or half <= half_bytes, (half, half_bytes)
    half = max(half, half_bytes)
    soffs, _ = pl.scratch_offsets
    pre_offs = {r.name: offs[r.name] for r in pl.regions if r.peer}
    fo = 2 * half
    rb_u, ct_u = gu.bm // gu.ks, SL // gu.bn
    rb_s1 = gs1.bm // gs1.ks
    nown_u, nown_s1 = max(ktu // LSL, 1), max(kts1 // SL, 1)
    tnu, tmu = SL // gu.bn, (m + gu.bm - 1) // gu.bm
    tns1, tms1 = (nin + gs1.bn - 1) // gs1.bn, (m + gs1.bm - 1) // gs1.bm
    n_u, n_s1 = tmu * tnu * gu.ks, tms1 * tns1 * gs1.ks
    cnt_s1 = tmu * tnu
    ps_u = bool(opt & OPT_PAD_SKIP) and pad_units(m, gu.bm)
    ps_s1 = bool(opt & OPT_PAD_SKIP) and pad_units(m, gs1.bm)
    opt_tag = (OPT_GRAM_CACHE if gram_cached is not None else 0) | (
        OPT_PAD_SKIP if ps_u or ps_s1 else 0
    )
    gems = (gu, gs1)
    bmx, bnx = max(g.bm for g in gems), max(g.bn for g in gems)
    cwords = max(g.bm * (g.bn + 4) for g in gems)

    @fx.struct
    class AbLds:
        xs: fx.Array[fx.Int32, 2 * bmx * RW, 16]
        ws: fx.Array[fx.Int32, 2 * bnx * RW, 16]

    @fx.struct
    class CLds:
        c: fx.Array[fx.Float32, cwords, 16]

    @fx.union
    class Smem:
        ab: AbLds
        c: CLds

    @fx.struct
    class Small:
        slot: fx.Array[fx.Int32, 4, 16]
        rms: fx.Array[fx.Float32, gu.bm, 16]
        red: fx.Array[fx.Float32, red_words(nvb_a), 16]

    @fx.struct
    class Tls:
        v: fx.Array[fx.Int64, TL_POINTS, 16]

    cap_tag = {False: "0", "attn_res": "1", "prefix": "p"}[capture]
    cfg_tag = "_".join("x".join(map(str, g.key())) for g in gems)
    name = (
        f"k31_dsa_pre_m{m}_{cfg_tag}_n{nin}_a{nvb_a}of{nbk}_l{launches}_c{cap_tag}_hb{half}"
        + (("_tls" if timeline == "slots" else "_tl") if timeline else "")
        + ("_un" if up_norm else "")
        + (f"_opt{opt_tag}" if opt_tag else "")
        + (f"_gc{gram_cached}" if gram_cached is not None else "")
        + ("_shi" if sh_in_remote else "")
        + "_pH"
    )

    def dsa_pre_body(
        lat_p: Int64,
        sh_p: Int64,
        w_up: Int64,
        w_n: Int64,
        prefix: Int64,
        mid: Int64,
        bank: Int64,
        cw_a: Int64,
        w_in: Int64,
        w_s1: Int64,
        s1_out: Int64,
        acc_u: Int64,
        cap_out: Int64,
        cap_ld: Int32,
        cnt: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        slot_i: Int32,
        pfx_bytes: Int64,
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
            slot, rmsl, red = small.slot.ptr, small.rms.ptr, small.red.ptr
            tls = alloc.allocate(Tls).peek().v.ptr if timeline else None
            stamp_begin(timeline, tls, tid, TL_POINTS)
            lds, cl = st.ab.peek(), st.c.peek().c.ptr
            ca = coll.region_context(
                peers, rank, epoch, slot_i, pre_offs, half, tid, bid, launches
            )

            def sr(a, region):
                return sreg(a.scratch, soffs[region], region)

            def sp(a, region):
                return a.scratch + fx.Int64(soffs[region])

            # ---- T1: MoE tail (previous layer's routed latent + shared -> mid)
            a = ka(
                "lat_p",
                "sh_p",
                "w_up",
                "acc_u",
                "cnt",
                "prefix",
                "mid",
                "scratch",
                "pfx_bytes",
                *(("w_n",) if up_norm else ()),
            )
            shs, pd_a = sp(a, "shs"), sr(a, "pdone")
            if const_expr(sh_in_remote):
                pre._push_all_lat_only(ca, bid, m, a.lat_p)
            else:
                pre._push_all(ca, bid, m, a.lat_p, a.sh_p)
            for row in range(bid, m, BLOCKS):
                pre._lred(
                    ca,
                    row,
                    m,
                    shs,
                    a.w_n if up_norm else None,
                    a.sh_p if const_expr(sh_in_remote) else None,
                    ag_lds=cl,
                )
            stamp(timeline, tls, tid, 1)
            lagx = ca["lag_own"].value
            u0 = first_task(bid, max(BLOCKS - n_u, 0))
            for task in range(u0, n_u, BLOCKS):
                sk = task % gu.ks
                tile = task // gu.ks
                m0 = (tile // tnu) * gu.bm
                n0 = (tile % tnu) * gu.bn
                wpre = w_preload(
                    tid, a.w_up, LAT, SL, n0, sk * ktu, ktu, gu.bm, gu.bn, DEPTH
                )
                pre._rows_wait(ca, "lagf_own", m0, gu.bm, m, (sk * ktu) // LSL, nown_u)
                pre._row_rms(ca, m0, gu.bm, m, eps_n, rmsl)
                e_, add = atomic_lin(a.acc_u, SL, n0, m, SL, True)

                def scaled(row, col, vals, add=add, m0=m0):
                    s = fx.ptr_load(rmsl + fx.min(row - m0, gu.bm - 1))
                    add(row, col, [v * s for v in vals])

                mma_tile(
                    tid,
                    lagx,
                    LAT,
                    m,
                    m0,
                    a.w_up,
                    LAT,
                    SL,
                    n0,
                    sk * ktu,
                    ktu,
                    gu.bm,
                    gu.bn,
                    gu.wm,
                    gu.wn,
                    lds.xs.ptr,
                    lds.ws.ptr,
                    None,
                    DEPTH,
                    (e_, scaled),
                    cl,
                    wpre=wpre,
                    pad_skip=ps_u,
                )
                _arrive_all(tid, a.cnt, tile, gu.ks, slot, CNT_STRIDE)
                r0 = m0 + sk * rb_u
                pre._finish(
                    ca,
                    a.acc_u,
                    shs,
                    a.prefix,
                    a.mid,
                    m,
                    r0,
                    rb_u,
                    n0,
                    gu.bn,
                    gu.ks,
                    pd_a,
                    (r0 // rb_u) * ct_u + n0 // gu.bn,
                    H,
                    a.pfx_bytes,
                )
            stamp(timeline, tls, tid, 2)
            # ---- T2: attention AttnRes seam + input_layernorm -> xGMI gather ag_own
            for row in range(bid, m, BLOCKS):
                a2 = ka("mid", "bank", "cw_a", "w_in", "scratch")
                pre._seam(
                    ca,
                    row,
                    m,
                    rb_u,
                    ct_u,
                    nvb_a,
                    nbk,
                    a2.mid,
                    a2.bank,
                    a2.cw_a,
                    a2.w_in,
                    eps,
                    sr(a2, "pdone"),
                    red,
                    False,
                    capture,
                    True,
                    gcache=sp(a2, "gcache") if const_expr(gram_cached is not None) else None,
                    nc=gram_cached if const_expr(gram_cached is not None) else 0,
                    ag_lds=cl,
                )
            stamp(timeline, tls, tid, 3)
            # ---- T3: merged Stage-1 GEMM [fused_qkv_a | g_proj | wk | weights_proj]
            xa = ca["ag_own"].value
            f0 = first_task(bid, max(BLOCKS - n_s1, 0))
            for task in range(f0, n_s1, BLOCKS):
                sk = task % gs1.ks
                tile = task // gs1.ks
                m0 = (tile // tns1) * gs1.bm
                n0 = (tile % tns1) * gs1.bn
                a3 = ka("w_s1", "s1_out", "cnt", "scratch")
                wpre = w_preload(
                    tid, a3.w_s1, H, nin, n0, sk * kts1, kts1, gs1.bm, gs1.bn, DEPTH
                )
                pre._rows_wait(
                    ca, "agf_own", m0, gs1.bm, m, (sk * kts1) // SL, nown_s1
                )
                fbuf = sp(a3, "s1buf")
                mma_tile(
                    tid,
                    xa,
                    H,
                    m,
                    m0,
                    a3.w_s1,
                    H,
                    nin,
                    n0,
                    sk * kts1,
                    kts1,
                    gs1.bm,
                    gs1.bn,
                    gs1.wm,
                    gs1.wn,
                    lds.xs.ptr,
                    lds.ws.ptr,
                    bf16_emit(a3.s1_out, nin, n0, m, nin) if gs1.ks == 1 else None,
                    DEPTH,
                    None if gs1.ks == 1 else atomic_lin(fbuf, nin, n0, m, nin, False),
                    cl,
                    wpre=wpre,
                    pad_skip=ps_s1,
                )
                if const_expr(gs1.ks > 1):
                    _arrive_all(
                        tid,
                        a3.cnt + fx.Int64(4 * CNT_STRIDE * cnt_s1),
                        tile,
                        gs1.ks,
                        slot,
                        CNT_STRIDE,
                    )
                    _finish_s1(
                        ca,
                        fbuf,
                        a3.s1_out,
                        m,
                        nin,
                        m0 + sk * rb_s1,
                        rb_s1,
                        n0,
                        gs1.bn,
                        gs1.ks,
                    )
            stamp(timeline, tls, tid, 4)
            # ---- Optional DSpark capture of the previous layer (e.g. layer 91 at layer 92)
            if const_expr(bool(capture)):
                ac = ka("cap_out", "cap_ld")
                for row in range(bid, m, BLOCKS):
                    pre.capture_row(ca, row, m, ac.cap_out, ac.cap_ld)
            stamp(timeline, tls, tid, 5)
            if const_expr(timeline):
                at = ka("scratch", "slot_i")
                tl_b = (
                    at.slot_i * BLOCKS + bid if const_expr(timeline == "slots") else bid
                )
                stamp_flush(timeline, tls, sp(at, "tl"), tid, tl_b, TL_POINTS)

    ka = KernArgs(
        [
            (n, 8 if t is Int64 else 4)
            for n, t in dsa_pre_body.__annotations__.items()
            if n != "return"
        ]
    )
    pre_kernel = flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])(dsa_pre_body)

    @flyc.jit
    def launch(
        lat_p: Int64,
        sh_p: Int64,
        w_up: Int64,
        w_n: Int64,
        prefix: Int64,
        mid: Int64,
        bank: Int64,
        cw_a: Int64,
        w_in: Int64,
        w_s1: Int64,
        s1_out: Int64,
        acc_u: Int64,
        cap_out: Int64,
        cap_ld: Int32,
        cnt: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        slot_i: Int32,
        pfx_bytes: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):  # noqa: B008
        _ = keyed
        pre_kernel(
            lat_p,
            sh_p,
            w_up,
            w_n,
            prefix,
            mid,
            bank,
            cw_a,
            w_in,
            w_s1,
            s1_out,
            acc_u,
            cap_out,
            cap_ld,
            cnt,
            scratch,
            peers,
            rank,
            epoch,
            slot_i,
            pfx_bytes,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    fast_cache.attach(launch, kind=f"{__name__}:dsa_pre", keyed=keyed)
    _BUILDS[key] = (launch, pl)
    return launch, pl
