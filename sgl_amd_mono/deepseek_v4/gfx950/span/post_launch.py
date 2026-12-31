# SPDX-License-Identifier: Apache-2.0
"""Two requests a step (14 rows): the back half of a layer in ONE launch (post@2), written by hand.

    woa     256 tasks          wo_a of the attention's MXFP8 output -> o (scratch, CM_DEV)
    wob     224 + 14 tasks     slices: wait woa (all) -> wo_b + the attention's TP8 sum (the sentinel protocol) +
                               boundary B's slice stage; rows: boundary B's row stage -> B.residual / B.x / B.post /
                               B.comb (CM_DEV stores: B.x is read below)   [resident: red2 waits on every slice]
    ffn     256 tasks (u = bid) post_ffn_wide.py's FFN half: CTAs 0 .. 167 the gate GEMV (their first poll of B.x's marks
                               goes out before the gate rows; x with CM_DEV loads), 168 .. 181 the top-k / hash; every
                               CTA: the route table into LDS, its own wait on B.x's marks (first poll issued before the
                               table's poll), the experts (x with CM_DEV loads), the two-shot TP8 sum -> out
                               [resident: the experts' MID polls and the route table wait on any CTA]

One launch of 256 CTAs x 512 threads (resident rotation: one CTA a CU, every CTA walks the three segments); one
guard (the peer buffer: the boundary's region of the attention sum, then the all-reduce's region of the FFN sum, per
parity half, flags at 2 half); the epoch read once a CTA; a done mark per woa / wob task (vmcnt(0), CTA
barrier, thread 0 stores the tag with CM_DEV); a wait = every wave polls the marks (CM_DEV, guarded _spin), then a CTA
barrier; a CTA barrier before each segment (one LDS union); the arrival count moves the epoch on. The groups' bodies are
the stage launch's (woa, tail: ``post_attention.py``, as in the assembled post) and ``post_ffn_wide.py``'s (router, experts, sum).

Up to ``widths.NARROW_MAX`` rows the post launch is assembled from groups instead (``post_groups.py``).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common.ops import CM_DEV, rsrc, wait_vmem
from sgl_amd_mono.common.plan import kernel_sources
from sgl_amd_mono.common.sync import Mailbox, _spin, sreg

from ..stages import allreduce as A
from ..stages import mhc_boundary_ar as MA
from ..stages import mhc_boundary_kernel as KM
from ..stages import rank_epoch as XE
from ..stages import route as R
from ..stages.compat import traced
from . import experts_wide as F
from . import fault as FI
from . import post_attention as PB
from . import post_ffn_wide as F1

SOURCES = kernel_sources(__name__)

S = F1.S  # 14 rows: two requests x 7
BLOCKS = F.BLOCKS
THREADS = F.THREADS
EPOCH_WORD = F1.EPOCH_WORD
MARK_ALIGN = 64
REGION_ALIGN = 256
N = {"woa": PB.WOA_TASKS, "wob": PB.tail_tasks(S)}
ROWS0 = PB.TAIL_SLICES  # wob's row tasks: 224 .. 224 + S - 1 (they write B.x)


def _align(n, a):
    return -(-n // a) * a


def plan():
    """Marks, scratch regions (bytes from the scratch base) and the peer layout of one post@2 family."""
    marks = {"woa": 0, "wob": _align(N["woa"], MARK_ALIGN)}
    off = _align(4 * _align(marks["wob"] + N["wob"], MARK_ALIGN), REGION_ALIGN)
    sc = {}

    def put(name, nbytes):
        nonlocal off
        sc[name] = off
        off = _align(off + nbytes, REGION_ALIGN)

    topts = PB.tail_opts(S)
    put("o", S * 2048 * 2)
    put("bmbox", KM.mbox_pairs(S, PB.TAIL_SLICES, {**topts, "dist": 0}) * 8)
    slay, rlay, fbytes = F1.scratch_layout()
    put(
        "ffn", fbytes
    )  # post_ffn's own layout (MID pairs, the router's mailboxes) from this offset
    attn_bytes = MA.sent_bytes(S, 8)
    ffn_off = _align(attn_bytes, REGION_ALIGN)
    half = _align(ffn_off + A.sent_bytes(S, 8), REGION_ALIGN)
    return {
        "marks": marks,
        "scratch": sc,
        "scratch_bytes": off,
        "tail_opts": topts,
        "slay": slay,
        "rlay": rlay,
        "peer": {"attn_off": 0, "ffn_off": ffn_off, "half": half, "flags": 2 * half},
    }


# ---------------------------------------------------------------- runtime pieces (as post_groups.py's, every wave polls)
@traced
def mark(c, M, u):
    wait_vmem()
    gpu.barrier()
    if c["tid"] == 0:
        bo.buffer_store(c["tag"], rsrc(c["scratch"]), M + u, cache_modifier=CM_DEV)


def _poll(c, M, lo, n):
    """Lane l loads marks first .. first + 3 (first = min(4 l, n - 4)) and checks the ones it loaded (< n)."""
    lane, tag = c["lane"], c["tag"]
    base = rsrc(c["scratch"])
    first = fx.min(lane * 4, max(n - 4, 0))

    def load_all():
        return fx.Vector(
            bo.buffer_load(
                base, M + lo + first, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV
            )
        )

    def pending(v):
        bad = None
        for e in range_constexpr(4):
            b = (v[e] != tag) & (first + e < n)
            bad = b if bad is None else bad | b
        return bad

    return load_all, pending


def wait_issue(c, M, lo, n):
    """The first poll, issued now by every wave (then a scheduling barrier: it stays ahead of what follows)."""
    load_all, _ = _poll(c, M, lo, n)
    first = load_all()
    rocdl.sched_barrier(0)
    return first


def wait_done(c, M, lo, n, first):
    load_all, pending = _poll(c, M, lo, n)
    _ = _spin(load_all, pending, first=first)
    gpu.barrier()


# ---------------------------------------------------------------- the launch
def kernel_name(hash_route: bool, bias_bf16: bool) -> str:
    """The launch's kernel, by name: one a (routing, gate-bias dtype) variant; a fault-injection build's own."""
    return f"dsv4_span_post2_s{S}_h{int(hash_route)}_b{int(bias_bf16)}{FI.tag()}"


def build_post2(hash_route: bool, bias_bf16: bool, tp: int = 8, name=None):
    """launch(epoch, scratch, sym, peers, rank, xq, xs, woa_w, woa_s, wob_w, wob_s, ares, apost, acomb, hc_fn,
    hc_scale, hc_base, norm_w, bres, bx, bpost, bcomb, gate_w, bias, tid2eid, input_ids, ids_out, w_out, w13, w13s,
    w2, w2s, out, stream=...): the stage launch's shapes at S = 14 (xq [14, 2, 4096] fp8, xs [14, 2, 32] e8m0; A.* / B.* =
    residual [14, 4, 7168] bf16, x [14, 7168] bf16, post [14, 4] f32, comb [14, 4, 4] f32); ``out`` [14, 7168] bf16
    (the 8 ranks' sum); scratch = ``plan()["scratch_bytes"]`` (zeroed once); the peer buffer: ``plan()["peer"]``."""
    P = plan()
    M, sc, pl, topts = P["marks"], P["scratch"], P["peer"], P["tail_opts"]
    half = pl["half"]
    opts = F1.options()
    rc = R.RouteConfig(
        rows=S,
        hash_route=hash_route,
        bias_bf16=bias_bf16,
        ids64=True,
        out=True,
        copies=F1.COPIES,
        x_cm=CM_DEV,
    )
    lay, words = F.lds_layout(S)
    slay, rlay = P["slay"], P["rlay"]
    rred_words = R.red_words(S)
    assert rred_words + R.topk8_words(S) <= words - lay["stage"], (
        "the router's LDS overlays the expert stage's"
    )
    scale = F1.SCALE if hash_route else None
    keyed = (
        "span_post2",
        hash_route,
        bias_bf16,
        tp,
        tuple(sorted(opts.items())),
        name,
        SOURCES,
    ) + FI.key()
    WoaLds = PB.woa_lds(S)
    TailLds = PB.tail_lds(S)

    @fx.struct
    class FfnLds:
        w: fx.Array[fx.Int32, words, 16]
        ow: fx.Array[fx.Int32, S * 16, 16]

    @fx.union
    class Overlay:
        woa: WoaLds
        wob: TailLds
        ffn: FfnLds

    @fx.struct
    class Hdr:
        ep: fx.Array[fx.Int32, 8, 16]

    kname = name or kernel_name(hash_route, bias_bf16)

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def kpost2(
        epoch: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        xq: Int64,
        xs: Int64,
        woa_w: Int64,
        woa_s: Int64,
        wob_w: Int64,
        wob_s: Int64,
        ares: Int64,
        apost: Int64,
        acomb: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        norm_w: Int64,
        bres: Int64,
        bx: Int64,
        bpost: Int64,
        bcomb: Int64,
        gate_w: Int64,
        bias: Int64,
        tid2eid: Int64,
        input_ids: Int64,
        ids_out: Int64,
        w_out: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        out: Int64,
    ):
        _ = keyed
        PB.tail_set_numerics(topts)
        with FI.scope(
            kname,
            epoch,
            own=sym,
            peers=peers,
            rank=rank,
            npes=tp,
            flags_offset=pl["flags"],
        ):
            sa = fx.SharedAllocator()
            hdr = sa.allocate(Hdr).peek()
            ov = sa.allocate(Overlay)
            lv = {"woa": ov.woa.peek(), "wob": ov.wob.peek(), "ffn": ov.ffn.peek()}
            tid = fx.Int32(fx.thread_idx.x)
            bid = fx.Int32(fx.block_idx.x)
            ep = XE.read_epoch(
                lambda: fx.Int32(
                    bo.buffer_load(
                        rsrc(epoch),
                        EPOCH_WORD,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                ),
                tid,
                hdr.ep.ptr,
            )
            c = {
                "tid": tid,
                "lane": tid % 64,
                "wave": tid // 64,
                "bid": bid,
                "ep": ep,
                "tag": (ep << 1) | 1,
                "scratch": scratch,
            }
            o_addr = scratch + fx.Int64(sc["o"])
            # ---- woa: task bid (256 tasks, one a CTA)
            FI.at("woa")
            gpu.barrier()
            kc = PB.woa_ctx(
                S,
                tid,
                bid,
                lv["woa"],
                dict(xq=xq, xs=xs, woa=woa_w, woa_s=woa_s, o=o_addr),
                CM_DEV,
            )
            PB.woa_body(kc, bid)
            mark(c, M["woa"], bid)
            # ---- wob: task bid < 238 (resident: every task on its own CTA)
            FI.at("wob")
            run_wob(
                c,
                lv,
                dict(
                    o=o_addr,
                    wob=wob_w,
                    wob_s=wob_s,
                    res_in=ares,
                    post_in=apost,
                    comb_in=acomb,
                    hc_fn=hc_fn,
                    hc_scale=hc_scale,
                    hc_base=hc_base,
                    norm_w=norm_w,
                    res_out=bres,
                    x_out=bx,
                    post_out=bpost,
                    comb_out=bcomb,
                    attn_out=0,
                    mbox=scratch + fx.Int64(sc["bmbox"]),
                ),
                (sym, peers, rank, tp, half),
            )
            # ---- the FFN half (post_ffn_wide.py's flow; every CTA, task bid)
            FI.at("route")
            gpu.barrier()
            fbase = scratch + fx.Int64(sc["ffn"])
            fl = lv["ffn"]
            base = fl.w.ptr
            rcx = {
                "S": S,
                "tid": tid,
                "bid": bid,
                "lane": tid % 64,
                "wave": tid // 64,
                "red": fx.recast_iter(fx.Float32, base + lay["stage"]),
                "mb": Mailbox((ep << 1) + 2),
                "rc": rc,
                "args": dict(
                    x=bx,
                    gate_w=gate_w,
                    bias=bias,
                    tid2eid=tid2eid,
                    input_ids=input_ids,
                    ids_out=ids_out,
                    w_out=w_out,
                ),
            }
            for region, (off, _n) in rlay.items():
                rcx[region] = sreg(fbase, off, region)
            # the router's LDS (``red``: the GEMV's wave tiles, ``sel``: the top-k's scores) overlays the expert
            # stage's Int32 words: as Int32 pointers ``stage_logits`` summed the 8 waves' f32 partial logits with
            # v_add_u32 (bit patterns as integers) and ``stage_topk8`` compared scores as integers -> wrong logits,
            # wrong picks (0 / 14 rows = stock on real rows-14 cases), wrong hash weights. post_groups.py gives them f32 fields.
            route_part2(
                c, rcx, fx.recast_iter(fx.Float32, base + (lay["stage"] + rred_words))
            )
            L = {k: base + v for k, v in lay.items()}
            # B.x for the experts: this CTA's own wait on wob's row marks (the readers must need the writer), its
            # first poll issued before the route table's (one round trip for both)
            FI.at("ffn")
            hx = wait_issue(c, M["wob"], ROWS0, S)
            R.load_route_table(rcx, L["ids"], L["wts"], bid % F1.COPIES)
            FI.at("ffn", "wait B.x")
            wait_done(c, M["wob"], ROWS0, S, hx)
            FI.at("ffn")
            fc = dict(opts)
            fc.update(
                tid=tid,
                bid=bid,
                lane=tid % 64,
                wave=tid // 64,
                L=L,
                args=dict(
                    x=bx, ids=0, wts=0, w13=w13, w13s=w13s, w2=w2, w2s=w2s, out=out
                ),
                tag0=(ep << 1) | 1,
                DOWN_CTAS=F1.DOWN_CTAS,
                OW=fl.ow.ptr,
                x_cm=CM_DEV,
            )
            fc["h0"] = bid * 32
            fc["nrows"] = (bid < F1.DOWN_CTAS).select(fx.Int32(32), fx.Int32(0))
            fc["TD"] = 2
            fc["CS"] = 32
            fc["lay"] = lay
            fc["slay"] = slay
            fc["red"] = L["red"]
            fc["midl"] = L["midl"]
            fc["midsl"] = L["midsl"]
            fc["contrib"] = L["contrib"]
            for k, off in slay.items():
                fc[k] = fbase + fx.Int64(off)
            F.run_ffn_v5(fc)
            gpu.barrier()
            FI.at("sum")
            ac = {"S": S, "tid": tid, "bid": bid}
            A.bind(ac, sym, peers, rank, ep, half, pl["ffn_off"])
            F1.sum_tail(ac, fl.ow.ptr, out, scale)
            F1.arrive(tid, epoch, ep)

    @traced
    def run_wob(c, lv, a, pb):
        u = c["bid"]
        if u < N["wob"]:
            gpu.barrier()
            kc = PB.tail_ctx(
                S,
                c["tid"],
                c["bid"],
                lv["wob"],
                a,
                c["ep"],
                pb,
                topts,
                o_cm=CM_DEV,
                region_off=pl["attn_off"],
                grid=BLOCKS,
                in_cm=0,
                out_cm=CM_DEV,
            )
            if u < PB.TAIL_SLICES:
                # o: every wo_a unit. The first poll of their marks, then the slice's wo_b rows (nothing of this
                # launch's), then the wait, then o and the boundary's inputs (as post_groups.wob_gbody)
                first = wait_issue(c, M["woa"], 0, N["woa"])
                wts = PB.slice_wob_weights(kc, u)
                FI.at("wob", "wait o")
                wait_done(c, M["woa"], 0, N["woa"], first)
                FI.at("wob")
                PB.slice_wob_rest(kc, u, wts)
            else:
                PB.tail_row(kc, u - PB.TAIL_SLICES)
            mark(c, M["wob"], u)

    @traced
    def route_part2(c, rcx, sel):
        """draft_ffn.route_part with B.x's wait: a GEMV CTA issues its first poll of wob's row marks, then its gate rows,
        then waits (x, CM_DEV loads, after); the top-k / hash CTAs read no x."""
        bid = c["bid"]
        if bid < F1.GEMV:
            h = wait_issue(c, M["wob"], ROWS0, S)
            wops = R.logit_weight_loads(rcx, bid)
            FI.at("route", "wait B.x")
            wait_done(c, M["wob"], ROWS0, S, h)
            FI.at("route")
            R.stage_logits(rcx, bid, wops)
        else:
            t = bid - F1.TOPK0
            if t < S:
                if const_expr(rcx["rc"].hash_route):
                    R.stage_hash(rcx, t)
                else:
                    R.stage_topk8(rcx, t, sel)

    @flyc.jit
    def launch(
        epoch: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        xq: Int64,
        xs: Int64,
        woa_w: Int64,
        woa_s: Int64,
        wob_w: Int64,
        wob_s: Int64,
        ares: Int64,
        apost: Int64,
        acomb: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        norm_w: Int64,
        bres: Int64,
        bx: Int64,
        bpost: Int64,
        bcomb: Int64,
        gate_w: Int64,
        bias: Int64,
        tid2eid: Int64,
        input_ids: Int64,
        ids_out: Int64,
        w_out: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        out: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        _ = keyed
        kpost2(
            epoch,
            scratch,
            sym,
            peers,
            rank,
            xq,
            xs,
            woa_w,
            woa_s,
            wob_w,
            wob_s,
            ares,
            apost,
            acomb,
            hc_fn,
            hc_scale,
            hc_base,
            norm_w,
            bres,
            bx,
            bpost,
            bcomb,
            gate_w,
            bias,
            tid2eid,
            input_ids,
            ids_out,
            w_out,
            w13,
            w13s,
            w2,
            w2s,
            out,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch, P
