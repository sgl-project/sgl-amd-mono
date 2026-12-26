# SPDX-License-Identifier: Apache-2.0
"""t2 (two requests a step, 14 rows) phase groups: front A (x quant + wqkv_a) and front B (q_norm + quant + wq_b, CSA also the
indexer's wq_b = 5b, then step 4 by each head's last CTA), the stage launch's ``attn_front`` plan k3 + LASTC.

The bodies are the stage launch's ``stages/attn_front.build_front`` closures ``body_a`` / ``body_b`` moved to module level;
what they closed over (``cfg``) is read from ``c["cfg"]`` (the stage launch's ``_ctx`` puts it there). The helpers they call
are imported from ``stages/attn_front.py`` (the stage launch's file, read only).

Group contract (layer launch):
  - front A: ``n_cta`` 256, task u = the stage launch's ``bid`` (token group u // 128, wqkv_a tile u % 128); no wait;
    gives ``qkv_a`` (plain stores, ``cm_out`` 0). In a layer launch its readers (front B) are later phases: the
    hand-off is the layer's phase completion marks (device-scope stores + mark).
  - front B: ``n_cta`` 256, task u = the stage launch's ``bid`` (wq_b rows 32 u .. 32 u + 31, head u // 16); reads all of
    ``qkv_a`` (every front A task) -- needs front A complete; no wait of its own: each head's 16 tasks count in at
    a monotonic counter (``scratch`` word 64 + 16 h, +16 a launch, never reset) and the one that sees
    ``old % 16 == 15`` runs the head's step 4 (q re-read at device scope); task 255 - t's wave 7 writes token t's
    SWA ring row. Not resident (no wait).
"""

from dataclasses import dataclass

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import CM_DEV
from sgl_amd_mono.common.plan import kernel_sources
from sgl_amd_mono.deepseek_v4.gfx950.stages import attn_front as AF
from sgl_amd_mono.deepseek_v4.gfx950.stages.attn_front import (
    BLOCKS,
    FrontConfig,
    a_prefetch_b,
    a_prefetch_fold,
    a_prefetch_sink,
    a_scale_loads,
    a_weight_loads,
    a_weight_loads_tg,
    a_x_issue,
    a_x_issue16,
    a_x_issue_tg,
    b_dense_ct,
    b_qlora_loads,
    b_qnorm_w,
    b_scale_loads,
    b_weight_loads,
    bd_qlora_loads,
    bd_qnorm_w,
    bd_units,
    head_last,
    head_last_run,
    lastc_pos_issue,
    lds_layout,
    rope_pos_issue,
    rope_rows_issue,
    rope_table_store,
    run_a,
    run_a_tg,
    run_b,
    stamp,
    stamps_out_k3,
)

_STREAM = fx.Stream(None)
SOURCES = kernel_sources(__name__)

ARGS = (
    "x",
    "w1",
    "ws1",
    "qnw",
    "w2",
    "ws2",
    "kvw",
    "cos",
    "sin",
    "pos",
    "loc",
    "kv_pool",
    "kv_rope",
    "qkv",
    "q",
    "qln",
    "ql8",
    "qls",
    "q_out",
    "q_rope",
    "swa_rows",
    "scratch",
    "w2i",
    "ws2i",
    "idxq",
)  # the stage launch's kernel arguments, in its order (``build_front``'s ``names``)


def front_cfg(rows: int, ratio: int, max_pos: int = 1 << 20) -> FrontConfig:
    """The configuration the stage launch's glue builds (``AttnFront._launches``, plan k3, rows <= 14: A | B + step 4)."""
    return FrontConfig(
        rows=rows,
        plan="k3",
        max_pos=max_pos,
        eps_q=1e-6,
        eps_qk=1e-6,
        idx=(ratio == 4),
        prof=False,
        xfirst=False,
        prep4=False,
        now=False,
        xq16=True,
        bdense=True,
        noclamp=True,
        pfb=False,
        early=False,
        tg2=True,
        tg_cm=0,
        tg4=(rows >= 21) and rows >= 8,
        lastc=(rows <= 14),
        lastc_pf=False,
    )


def front_body_a(c):
    """The stage launch's ``body_a``: launch A (x quant + wqkv_a -> qkv_a) on task ``c["bid"]``."""
    cfg = c["cfg"]
    stamp(c, 0)
    if const_expr(cfg.tg2):
        xl = a_x_issue_tg(c)
        w1 = a_weight_loads_tg(c)
        run_a_tg(c, w1, xl)
        if const_expr(cfg.prof):
            gpu.barrier()
            stamp(c, 2)
            stamps_out_k3(c)
        return
    xl = a_x_issue16(c, 0) if cfg.xq16 else a_x_issue(c, 0)
    rp = rope_pos_issue(c) if cfg.early else None
    wsl = a_scale_loads(c) if cfg.early else None
    w1 = a_weight_loads(c)
    pf = a_prefetch_b(c) if cfg.pfb else None
    rr = []
    run_a(
        c,
        w1,
        xl,
        wsl=wsl,
        after_quant=(lambda: rr.append(rope_rows_issue(c, rp))) if cfg.early else None,
    )
    if const_expr(cfg.early):
        rope_table_store(c, rr[0])
    if const_expr(cfg.pfb):
        a_prefetch_sink(c, a_prefetch_fold(pf))
    if const_expr(cfg.prof):
        gpu.barrier()
        stamp(c, 2)
        stamps_out_k3(c)


def front_body_b(c):
    """The stage launch's ``body_b``: launch B (q_norm + quant + wq_b [+ 5b]) then, with ``lastc``, step 4 by each head's
    last CTA, on task ``c["bid"]``."""
    cfg = c["cfg"]
    poss = None
    if const_expr(cfg.lastc):
        c["cm_out"] = (
            CM_DEV  # q / idx.q device-coherent: the head's last CTA re-reads q
        )
        if const_expr(cfg.lastc_pf):
            poss = lastc_pos_issue(c)
    if const_expr(b_dense_ct(c, 0)):
        units = bd_units(c, 0)
        qv = bd_qlora_loads(c, 0, units)
        qw = bd_qnorm_w(c, units)
    else:
        qv = b_qlora_loads(c, 0)
        qw = b_qnorm_w(c)
    wsl = b_scale_loads(c) if cfg.early else None
    w2 = b_weight_loads(c)
    if const_expr(cfg.prof):
        c["stamps"] = {}
        stamp(c, 3)
    run_b(c, w2, qv, qw, wsl)
    if const_expr(cfg.lastc):
        ropes = head_last(c, poss)
        c["cm_in"] = CM_DEV
        head_last_run(c, ropes)
    if const_expr(cfg.prof):
        gpu.barrier()
        stamp(c, 5)
        stamps_out_k3(c)


BODIES = {"a": front_body_a, "bl": front_body_b}


def front_lds(cfg):
    """(layout: name -> word offset, words): the stage launch's ``lds_layout`` for the build."""
    return lds_layout(cfg.rows, cfg.idx, red_tiles=2 if (cfg.tg2 and cfg.tg4) else 1)


@dataclass(frozen=True)
class FrontGroup:
    """A front phase as a group of a layer launch (see the module docstring)."""

    name: str  # "front_a" | "front_b"
    tag: str  # "a" | "bl"
    n_cta: int
    lds_words: int
    resident: bool
    needs: tuple
    gives: tuple


def groups(cfg, qnw_f32=False, kvw_f32=False):
    lay, words = front_lds(cfg)
    need_b = ("qkv_a", "positions", "swa_loc")
    give_b = (
        "q_lora_norm",
        "q_lora_fp8",
        "q_lora_scale",
        "q",
        "q_out",
        "q_rope",
        "swa_ring_rows",
    ) + (("idx.q",) if cfg.idx else ())
    return (
        FrontGroup("front_a", "a", BLOCKS, words, False, ("A.x",), ("qkv_a",)),
        FrontGroup("front_b", "bl", BLOCKS, words, False, need_b, give_b),
    )


# ---------------------------------------------------------------- one group alone = the stage launch's launch


# ---------------------------------------------------------------- the groups of a layer launch
try:  # the assembler's runtime (the layer launch's groups below need it)
    from sgl_amd_mono.deepseek_v4.gfx950.t2 import span_runtime as LR  # noqa: F401
except ImportError:  # the single-launch builds above do not need it
    LR = None

from aiter.ops.flydsl.kernels import buffer_ops as _bo  # noqa: E402
from flydsl.expr import gpu as _gpu  # noqa: E402,F401

from sgl_amd_mono.deepseek_v4.gfx950.stages.attn_front import (  # noqa: E402
    CTR_HEAD,
    HEADS,
    ctiles,
    traced,
)
from sgl_amd_mono.deepseek_v4.gfx950.t2 import (  # noqa: E402  (the shared-argument tables)
    pre_boundary as PM,
)

# the norm weights the service hands the layer are bf16 (the stage launch's glue builds with qnw_f32 = kvw_f32 = False)
QNW_F32 = False
KVW_F32 = False


def front_ctx_k1(c, u, cfg, group):
    """The stage launch's ``_ctx`` from a layer launch's context ``c``: task u in place of the hardware CTA number,
    the group's arguments ``c["a"]``, its LDS struct view ``c["lds"]`` (one i32 array, the stage launch's word layout)."""
    lay, _words = front_lds(cfg)
    a = PM.local_args(group, c["a"], ARGS)
    cc = {
        "cfg": cfg,
        "S": cfg.rows,
        "CT": ctiles(cfg.rows),
        "tid": c["tid"],
        "bid": u,
        "lane": c["lane"],
        "wave": c["wave"],
        "cm_in": 0,
        "cm_out": 0,
        "cm_x": 0,
        "IDX": cfg.idx,
        "QNW_F32": QNW_F32,
        "KVW_F32": KVW_F32,
    }
    for n in ARGS:
        if n in a:
            cc[n] = fx.Int32(a[n]) if n == "swa_rows" else a[n]
        else:  # an argument of the other front group: never read on this group's path
            cc[n] = fx.Int64(0)
    cc["scratch"] = LR.buf(
        c, "frontb_ctr"
    )  # front A clears it, front B counts in it (the only scratch use)
    base = c["lds"].w.ptr
    for k, off in lay.items():
        cc[k] = base + off
    return cc


@traced
def _ctr_clear(tid, scratch, u):
    """Task u < 16 of front A: head u's counter := 0, an agent-scope atomic like front B's increments (the same
    coherence point; the CTA's done mark drains it: gfx9 counts atomics in vmcnt)."""
    if (u < HEADS) & (tid == 0):
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
            scratch + fx.Int64(4 * CTR_HEAD) + fx.Int64(u) * 64,
        )
        fx.llvm.atomic_xchg(ptr, fx.Int32(0), syncscope="agent")


@traced
def fronta_body(c, u):
    """Group ``fronta`` (order frontA): wait for A.x (bnda's row tasks), then the stage launch's launch A on task u, x read
    and qkv_a written at device scope (both are this launch's)."""
    cfg = front_cfg(c["S"], c["key"].ratio)
    from sgl_amd_mono.deepseek_v4.gfx950.t2 import pre_compressor as _PC

    _PC._STASH_C.clear()  # nothing from another kernel's trace reaches this one's compP
    cc = front_ctx_k1(c, u, cfg, "fronta")
    cc["cm_x"] = CM_DEV
    cc["cm_out"] = CM_DEV
    # (A/B at 14 rows, cold weights: the early loads win 1.0 us on HCA layers and lose 0.7-1.0 us on
    # CSA layers) front A with the early loads on HCA layers only; CSA keeps the plain body
    if const_expr(cfg.tg2 and not cfg.prof and c["key"].ratio == 128):
        # the wqkv_a tile's loads go out before the wait for A.x (MI355X timings below). A.x comes
        # from boundary A's 7 row tasks (~8 us into the launch); a CTA reaches front A ~5.5 us in (after its
        # boundary slice) and its weights (114 KB tile, 57 KB a CTA) were only requested after the wait, so the
        # HBM stream sat behind the hand-off (front A's part after A.x: 4.0 us). Same loads, same arithmetic and
        # summation order (the stage launch's run_a_tg on them), only issued earlier: the bits are the stage launch's.
        w1 = a_weight_loads_tg(cc)
        if const_expr(
            PM.in_launch(c, "frontb")
            and c["key"].ratio == 128
            and PM.in_launch(c, "bnda")
        ):
            # front B's task u runs on this CTA later (chained bases, every group 256 tasks, resident
            # rotation: each group's body is straight-line code, so a value made here dominates front B's body).
            # Its wq_b rows (CSA: and the indexer's) are read now, while the CTA waits for A.x with the HBM idle,
            # and front B uses these registers instead of loading them after its own wait.
            pa = PM.local_args("fronta", c["a"], ("pw2", "pw2i"))
            ccb = dict(cc)
            ccb["w2"], ccb["w2i"] = pa["pw2"], pa["pw2i"]
            _STASH.clear()  # nothing from another kernel's trace
            _STASH["w2"] = b_weight_loads(ccb)
        rocdl.sched_barrier(
            0
        )  # keep them ahead of the poll (a wave's loads complete in issue order)
        if const_expr(PM.in_launch(c, "bnda")):
            LR.wait(c, "bnda", u)
        xl = a_x_issue_tg(cc)
        if const_expr(
            PM.in_launch(c, "frontb")
            and c["key"].ratio == 128
            and not PM.in_launch(c, "bnda")
        ):
            # a span that starts at front A (A.x handed in, no wait to hide the loads behind): front B's
            # weights after front A's x, so front A's quantize does not queue behind them
            pa = PM.local_args("fronta", c["a"], ("pw2", "pw2i"))
            ccb = dict(cc)
            ccb["w2"], ccb["w2i"] = pa["pw2"], pa["pw2i"]
            _STASH.clear()
            _STASH["w2"] = b_weight_loads(ccb)
        run_a_tg(cc, w1, xl)
    else:
        # CSA -- compP's task u runs on this CTA right after this one
        # (fronta -> compp, chained bases, resident rotation); the first CPF_N of its weight loads go out here, before
        # the wait for A.x (the HBM idles while boundary A's row tasks finish), and compP uses these registers
        _stash_compp_a(c, u)
        # no boundary A in this span (the need is optional and was dropped): skip the wait (LR.wait
        # raises when every source of a wait was dropped)
        if const_expr(PM.in_launch(c, "bnda")):
            LR.wait(c, "bnda", u)
        front_body_a(cc)
    # front B's head counters start this launch at 0: task h < 16 clears head h's (device scope, before the
    # done mark front B waits for), so ``old % 16 == 15`` finds the head's last task with nothing kept from an
    # earlier launch (the stage launches kept a monotonic counter in a private buffer; a family's scratch is shared)
    _ctr_clear(c["tid"], cc["scratch"], u)


def _gst_dev(r, off, v, cm=0, mask=None):
    """``stages/attn_front.gst`` with device scope where the call gave the default policy."""
    _bo.buffer_store(v, r, off, mask=mask, cache_modifier=cm if cm else CM_DEV)


def swap_gst(fn):
    """Trace time: point attn_front's store helper at ``fn``; returns the previous one."""
    prev = AF.gst
    AF.gst = fn
    return prev


@traced
def frontb_body(c, u):
    """Group ``frontb`` (order frontB): wait for all of qkv_a, then the stage launch's launch B + step 4 (LASTC) on task u;
    q_lora read at device scope (q / idx.q are written at device scope by the stage launch's LASTC already)."""
    cfg = front_cfg(c["S"], c["key"].ratio)
    cc = front_ctx_k1(c, u, cfg, "frontb")
    cc["cm_in"] = CM_DEV
    # every store of front B at device scope: q_out / q_rope and this step's SWA ring rows are read by the sparse
    # attention in the same launch (attn_half / layer spans); q / idx.q are already (LASTC)
    prev = swap_gst(_gst_dev)
    # front B with the early loads on HCA layers only (see fronta_body)
    if const_expr(
        cfg.lastc
        and not cfg.lastc_pf
        and not cfg.early
        and not cfg.prof
        and b_dense_ct(cc, 0)
        and c["key"].ratio == 128
    ):
        # the stage launch's body_b with the wq_b (CSA: + the indexer's wq_b) loads issued before the wait for
        # front A (they do not depend on it); q_lora and q_norm's weight after it. The same loads and arithmetic
        # (the stage launch's run_b / head_last / head_last_run): the bits are the stage launch's.
        cc["cm_out"] = (
            CM_DEV  # q / idx.q device-coherent: the head's last CTA re-reads q (body_b's lastc)
        )
        w2 = _STASH.pop("w2", None)  # HCA: front A's task on this CTA read them
        if w2 is None:
            # CSA: issued here, ahead of the wait. (Polling first with the assembler's wait_issue / wait_done -- every
            # wave polls -- was 3.6 us slower on MI355X.)
            w2 = b_weight_loads(cc)
        rocdl.sched_barrier(0)  # keep them ahead of the poll
        LR.wait(c, "fronta", u)
        units = bd_units(cc, 0)
        qv = bd_qlora_loads(cc, 0, units)
        qw = bd_qnorm_w(cc, units)
        run_b(cc, w2, qv, qw, None)
        ropes = head_last(cc, None)
        cc["cm_in"] = CM_DEV
        head_last_run(cc, ropes)
    else:
        LR.wait(c, "fronta", u)
        front_body_b(cc)
    swap_gst(prev)


def front_lds_struct(cfg):
    _lay, words = front_lds(cfg)

    @fx.struct
    class FrontLds:
        w: fx.Array[fx.Int32, words, 16]

    return FrontLds


FRONT_ARGS_A = ("x", "w1", "ws1", "qkv")
# front A's own copies of the wq_b pointers (kernel parameters fronta_pw2 / fronta_pw2i, bound by the
# fronta binder wrapper registered below; pre_binders / SHARED untouched)
FRONT_ARGS_APF = FRONT_ARGS_A + ("pw2", "pw2i")
# values one group's trace hands a later group's trace on the same CTA (resident rotation: the groups' bodies are
# straight-line code of one CTA)
_STASH: dict = {}
# how many of compP's 18 weight loads a wave front A issues for it on CSA layers: all of them
CPF_N = 18
# front A's own pointers to compP's pre-shuffled weight copies (CSA; bound by the fronta binder wrapper)
FRONT_ARGS_APC = ("pcw0", "pcw1")


def _comp_stash_on_a(c):
    """Trace time: front A reads compP's weights for compP's task on this CTA -- CSA, compP and boundary A in this
    launch (t2's order: compP's task u follows front A's task u on the same CTA)."""
    return bool(
        c["key"].ratio == 4 and PM.in_launch(c, "compp") and PM.in_launch(c, "bnda")
    )


def _stash_compp_a(c, u):
    """compP's first CPF_N weight loads of task u (``pre_compressor.compp_weight_loads``: the same loads,
    addresses and cache policy compP makes, in its order), issued before front A waits for A.x; compP then uses
    these registers. The bits are the stage launch's (the same values reach the same MFMAs)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t2 import pre_compressor as PC

    PC._STASH_C.clear()  # nothing from another kernel's trace
    if const_expr(not _comp_stash_on_a(c)):
        return
    key = c["key"]
    K = PC.comp_consts(PC.comp_cfg(c["S"], key.ratio, key.tokens))
    pa = PM.local_args("fronta", c["a"], FRONT_ARGS_APC)
    rocdl.sched_barrier(0)
    PC._STASH_C["wc"] = PC.compp_weight_loads(
        u, c["wave"], c["lane"], [pa["pcw0"], pa["pcw1"]], K, n_first=CPF_N
    )
    rocdl.sched_barrier(0)  # ahead of the poll (a wave's loads complete in issue order)


FRONT_ARGS_B = tuple(n for n in ARGS if n not in ("scratch", "x", "w1", "ws1"))


def front_groups(key):
    """``fronta`` (256 tasks: token group u // 128, wqkv_a tile u % 128) and ``frontb`` (256 tasks: wq_b rows
    32 u .. 32 u + 31, head u // 16; step 4 by each head's last task). Neither is resident (no wait inside)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t2 import span_plan as LA

    S = key.batch * key.tokens
    cfg = front_cfg(S, key.ratio)
    lds = front_lds_struct(cfg)
    # front A's path reads x, w1, ws1, qkv (tg2: a_x_issue_tg, a_weight_loads_tg, a_mfma_tg, phase_a_store_tg);
    # front B's reads the rest (bdense + lastc: q_lora prep, wq_b (+ 5b), q / idx.q, step 4, the ring rows)
    args_a = PM.decl_args(
        "fronta",
        FRONT_ARGS_APF + (FRONT_ARGS_APC if key.ratio == 4 else ()),
    )
    args_b = PM.decl_args("frontb", FRONT_ARGS_B, i32=("swa_rows",))
    gives_b = [
        LA.Give("q_out", "buffer", nbytes=0, arg="q_out", readers=("attn",)),
        LA.Give("q_rope", "buffer", nbytes=0, arg="q_rope", readers=("attn",)),
        LA.Give("swa_ring", "pool", nbytes=0, arg="kv_pool", readers=("attn",)),
    ]
    if cfg.idx:
        gives_b.append(
            LA.Give("idx.q", "buffer", nbytes=0, arg="idxq", readers=("comp", "compt"))
        )
    return [
        LA.Group(
            name="fronta",
            order=LA.SEG["frontA"],
            n_cta=BLOCKS,
            lds=lds,
            args=args_a,
            body=fronta_body,
            # optional: a span that starts at front A (the next layer of a +nextA launch) has no
            # boundary A -- A.x is then an input written by the previous launch, the need is dropped, the wait a no-op
            needs=(LA.Need("bnda", PM.bnda_rows(key), label="A.x", optional=True),),
            gives=(
                LA.Give("qkv_a", "buffer", nbytes=0, arg="qkv", readers=("frontb",)),
                # front B's head counters (words 64 + 16 h), cleared here every launch, counted by front B
                LA.Give(
                    "frontb_ctr",
                    "buffer",
                    nbytes=4 * (CTR_HEAD + 16 * HEADS),
                    readers=("frontb",),
                ),
            ),
            resident=False,
        ),
        LA.Group(
            name="frontb",
            order=LA.SEG["frontB"],
            n_cta=BLOCKS,
            lds=lds,
            args=args_b,
            body=frontb_body,
            needs=(LA.Need("fronta", "all", label="qkv_a"),),
            gives=tuple(gives_b),
            resident=False,
        ),
    ]


def _comp_shuf(key, state):
    """compP's pre-shuffled weight copies of this layer (``stages/attn_comp_stage.CompStage.prepare``'s, looked up in
    the same per-tensor slot under the same layout key, made here if front A's binder runs first: one copy a layer).
    Returns (copies, bytes made here: 0 when the copy already existed). (t1's helper with t2's binders.)"""
    from sgl_amd_mono.deepseek_v4.gfx950.stages import attn_comp as AC
    from sgl_amd_mono.deepseek_v4.gfx950.stages import attn_comp_stage as ACS
    from sgl_amd_mono.deepseek_v4.gfx950.t2 import pre_binders

    st = pre_binders._comp_stage(key)
    ws = {"w0": state[ACS.W0].contiguous()}
    if st.ratio == 4:
        ws["w1"], ws["w2"] = state[ACS.W1].contiguous(), state[ACS.W2].contiguous()
    lay = ("split", st.cfg.comp, st.cfg.icomp)
    ptrs = tuple(int(w.data_ptr()) for w in ws.values())
    per = ACS._shuf_slot(ws["w0"])
    got = per.get((lay, ptrs))
    made = 0
    if got is None:
        got = AC.shuffle_split(st.cfg, ws)
        per[(lay, ptrs)] = got
        made = sum(t.numel() * t.element_size() for t in got)
    return got, made


class _FrontaPrefetchBinder:
    """Pre's fronta binder plus the wq_b pointers front A reads front B's rows from (``pw2`` / ``pw2i``:
    the same tensors front B's binder binds as w2 / w2i)."""

    def __init__(self, inner):
        self.inner = inner
        self.extra_bytes = getattr(inner, "extra_bytes", 0)

    def outputs(self, key):
        return self.inner.outputs(key)

    def static(self, key, state, meta):
        d = dict(self.inner.static(key, state, meta) or {})
        d["pw2"] = state["self_attn.wq_b.weight"]
        d["pw2i"] = (
            state["self_attn.indexer.wq_b.weight"]
            if key.ratio == 4
            else state["self_attn.wq_b.weight"]
        )
        made = 0
        if key.ratio == 4:
            sh, made = _comp_shuf(key, state)
            d["pcw0"], d["pcw1"] = sh[0], sh[1]
        # span_host adds a binder's extra_bytes after its static(): the copy is counted by whichever binder made it
        # (compP's CompStage.prepare then finds it and reports 0)
        self.extra_bytes = int(getattr(self.inner, "extra_bytes", 0) or 0) + made
        return d

    def step(self, key, ins, pools, outs):
        return self.inner.step(key, ins, pools, outs)


def register():
    """Register front A / front B with the assembler (``span_plan.register``)."""
    from sgl_amd_mono.deepseek_v4.gfx950.t2 import pre_binders

    pre_binders.register_binders()
    # t2's own registry: t2's span host binds t2's groups with t2/binders.py (t1's stay in span_host)
    from sgl_amd_mono.deepseek_v4.gfx950.t2 import binders as _t2_binders

    b = _t2_binders.BINDERS.get("fronta")
    if b is not None and not isinstance(b, _FrontaPrefetchBinder):
        _t2_binders.register_binder("fronta", _FrontaPrefetchBinder(b))
    from sgl_amd_mono.deepseek_v4.gfx950.t2 import span_plan as LA

    LA.register(LA.SEG["frontA"], LA.SEG["frontB"], front_groups)


__all__ = [
    "front_cfg",
    "front_body_a",
    "front_body_b",
    "front_lds",
    "groups",
    "AF",
]
