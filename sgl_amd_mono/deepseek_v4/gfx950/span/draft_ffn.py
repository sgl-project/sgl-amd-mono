# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4-Pro's DSpark draft FFN in ONE launch: the router, the experts and the TP8 sum for the ``S`` draft
rows of a step. The draft's stages run it from two requests a step (2 x 6 rows = 12; ``draft_stage.py``). It is
``post_ffn_wide.py`` (the target's FFN half of two requests, built for 14 rows) with the row count a build
parameter; the rest is post_ffn_wide's, unchanged:

1. router (``stages/route.py``): CTAs 0 .. 167 the gate GEMV tasks -> partial logits (tagged mailbox); CTAs
   168 .. 168 + S - 1 the top-k of row bid - 168 -> the route table (tagged mailbox, 4 copies), ``ids_out`` / ``w_out``.
2. every CTA reads the route table into LDS.
3. experts (``experts_wide.py``, imported: its default options as post_ffn_wide resolves them, for S rows).
4. the TP8 sum (the two-shot sentinel protocol, ``stages/allreduce.py``) of block ``bid`` -> ``out``.

Every wait is ``common.sync._spin`` under one guard (with the peers' flags); the epoch is read once a CTA
and moved on by the arrival count (nobody waits on it). What stock runs instead (the draft stage's ``_run_ffn`` at
12 rows): the gate GEMM, top-k gating, the shared pick, the expert sort, fused_moe's two stages, the all-reduce --
about 7 launches. Numerics as post_ffn_wide's (not bitwise: its gate at 14 rows, rel 0.0043 against stock's own
0.0034); the draft stage's first-step check gates the hidden states. ``DraftFfn``: the launch's runtime for the
draft's three stages (one family: the epoch, the scratch, the peer buffer, as ``post_host.py`` makes
post_ffn_wide's) and each stage's tensors (SGLang's, in place).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common.ops import CM_DEV, bf16_pair, bf16_round, bf_hi, bf_lo, rsrc
from sgl_amd_mono.common.plan import kernel_sources
from sgl_amd_mono.common.sync import Mailbox, sreg

from ..stages import allreduce as A
from ..stages import rank_epoch as XE
from ..stages import route as R
from ..stages.compat import traced
from . import experts_wide as F
from . import fault as FI

SOURCES = kernel_sources(__name__)

BLOCKS = F.BLOCKS
THREADS = F.THREADS
GEMV = R.LOGIT_TASKS  # 168
TOPK0 = GEMV  # the top-k CTAs: 168 .. 168 + S - 1
DOWN_CTAS = F.HIDDEN // 32  # 224: a 32-column block a CTA (the all-reduce's sum blocks)
EPOCH_WORD = 0
ARRIVE_WORD = 64
EPOCH_WORDS = 128
COPIES = R.ROUTE_COPIES
SCALE = 2.5  # V4-Pro's routed_scaling_factor (a hash layer: stock scales the experts' output)


def _cdiv(a, b):
    return -(-a // b)


def options(S):
    """The experts' build context at ``S`` rows (``post_ffn_wide.options`` at 14): the rows and the picks."""
    assert S <= 14, "the experts' code is written for at most 14 rows"
    return {"S": S, "P": S * F.PICKS}


def scratch_layout(S):
    """The experts' scratch (MID pairs, ...), then the router's mailbox regions: name -> byte offset; total bytes."""
    slay, off = F.scratch_layout(S)
    rlay = R.route_scratch(S, COPIES, start=_cdiv(off, 256) * 256)
    end = max(o + b for o, b in rlay.values())
    return slay, rlay, _cdiv(end, 256) * 256


def peer_geometry(S, tp=8):
    """(half, sent_off, flags_offset) of the launch's ``SentinelPeers(smax=S)``."""
    half = _cdiv(A.sent_bytes(S, tp), 256) * 256
    return half, 0, 2 * half


@traced
def route_part(rcx, bid, sel):
    """CTAs 0 .. 167: a gate GEMV task each (its gate rows issued first); CTAs 168 .. 181: row bid - 168's picks
    (they wait on the GEMV tasks' partial logits)."""
    if bid < GEMV:
        wops = R.logit_weight_loads(rcx, bid)
        R.stage_logits(rcx, bid, wops)
    else:
        t = bid - TOPK0
        if t < rcx["S"]:
            if const_expr(rcx["rc"].hash_route):
                R.stage_hash(rcx, t)
            else:
                R.stage_topk8(rcx, t, sel)


@traced
def sum_tail(c, ow, out, scale):
    """Block ``bid`` (< 224) of this rank's partial (LDS ``ow`` [t][16 words]) through the two-shot sum -> ``out``
    (threads 0 .. 4 S - 1: row tid // 4, oct tid % 4). ``scale`` (a hash layer): this rank's bf16 partial times it,
    rounded to bf16 again, before the sum (stock: the experts' bf16 output ``*= routed_scaling_factor`` on each
    rank, then the all-reduce; ``experts.down_out`` does the same at one request)."""
    tid, rank, bid, S = c["tid"], c["rank"], c["bid"], c["S"]
    if bid < DOWN_CTAS:
        if tid < 4 * S:
            t = tid // 4
            o = tid % 4
            v = fx.Vector(
                fx.ptr_load(
                    ow + (t * 16 + o * 4), result_type=fx.Vector.make_type(4, fx.Int32)
                )
            )
            ws = [v[e] for e in range(4)]
            if const_expr(scale is not None):
                sc = fx.Float32(scale)
                ws = [
                    bf16_pair(
                        bf16_round(bf_lo(w)) * sc, bf16_round(bf_hi(w)) * sc
                    ).bitcast(fx.Int32)
                    for w in ws
                ]
            A.rs_push_oct(c, bid, t, o, ws)
        if bid // A.SCHUNKS == rank:
            if tid < 4 * S:
                A.owner_reduce_oct(c, bid, tid // 4, tid % 4)
        if tid < 4 * S:
            t2 = tid // 4
            o2 = tid % 4
            got = A.gather_oct(c, bid, t2, o2)
            bo.buffer_store(
                fx.Vector.from_elements(got, fx.Int32),
                rsrc(out),
                t2 * (F.HIDDEN // 2) + 16 * bid + 4 * o2,
            )


@traced
def arrive(tid, epoch, ep):
    """The launch's last CTA to get here re-arms the count and moves the epoch on (nobody waits)."""
    if tid == 0:
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
            epoch + fx.Int64(4 * ARRIVE_WORD),
        )
        old = fx.llvm.atomic_add(ptr, fx.Int32(1), syncscope="agent")
        if fx.Int32(old) == BLOCKS - 1:
            bo.buffer_store(
                fx.Int32(0), rsrc(epoch), ARRIVE_WORD, cache_modifier=CM_DEV
            )
            bo.buffer_store(ep + 1, rsrc(epoch), EPOCH_WORD, cache_modifier=CM_DEV)


def kernel_name(S: int, hash_route: bool, bias_bf16: bool) -> str:
    """The launch's kernel, by name: one a (rows, routing, gate-bias dtype); a fault-injection build's own."""
    return f"dsv4_span_dffn_s{S}_h{int(hash_route)}_b{int(bias_bf16)}{FI.tag()}"


def build_dffn(S: int, hash_route: bool, bias_bf16: bool, tp: int = 8):
    """launch(x, gate_w, bias, tid2eid, input_ids, ids_out, w_out, w13, w13s, w2, w2s, out, scratch, sym, peers,
    rank, epoch, stream=...): x [S, 7168] bf16 (the FFN input), ids_out [S, 7] i32 / w_out [S, 7] f32 (the
    picks, for checking), out [S, 7168] bf16 (the 8 ranks' sum)."""
    assert TOPK0 + S <= BLOCKS and 1 <= S <= 14, S
    opts = options(S)
    rc = R.RouteConfig(
        rows=S,
        hash_route=hash_route,
        bias_bf16=bias_bf16,
        ids64=True,
        out=True,
        copies=COPIES,
    )
    lay, words = F.lds_layout(S)
    slay, rlay, _sbytes = scratch_layout(S)
    half, sent_off, flags_offset = peer_geometry(S, tp)
    rred_words = R.red_words(S)
    assert rred_words + R.topk8_words(S) <= words - lay["stage"], (
        "the router's LDS overlays the expert stage's"
    )
    scale = SCALE if hash_route else None
    keyed = (
        "span_draft_ffn",
        S,
        hash_route,
        bias_bf16,
        tp,
        tuple(sorted(opts.items())),
        SOURCES,
    ) + FI.key()

    @fx.struct
    class Lds:
        w: fx.Array[
            fx.Int32, words, 16
        ]  # the expert stage's layout; the router's LDS overlays its stage
        ow: fx.Array[fx.Int32, S * 16, 16]  # the block's partial words for the sum
        epl: fx.Array[fx.Int32, 4, 16]  # the epoch thread 0 read

    kname = kernel_name(S, hash_route, bias_bf16)

    @flyc.kernel(name=kname, known_block_size=[THREADS, 1, 1])
    def kffn1(
        x: Int64,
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
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
    ):
        _ = keyed
        with FI.scope(
            kname,
            epoch,
            own=sym,
            peers=peers,
            rank=rank,
            npes=tp,
            flags_offset=flags_offset,
        ):
            lds = fx.SharedAllocator().allocate(Lds).peek()
            base = lds.w.ptr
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
                lds.epl.ptr,
            )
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
                    x=x,
                    gate_w=gate_w,
                    bias=bias,
                    tid2eid=tid2eid,
                    input_ids=input_ids,
                    ids_out=ids_out,
                    w_out=w_out,
                ),
            }
            for region, (off, _n) in rlay.items():
                rcx[region] = sreg(scratch, off, region)
            # the router's LDS (``red``: the GEMV's wave tiles, ``sel``: the top-k's scores) overlays the expert
            # stage's Int32 words: as Int32 pointers ``stage_logits`` summed the 8 waves' f32 partial logits with
            # v_add_u32 (bit patterns as integers) and ``stage_topk8`` compared scores as integers -> wrong logits,
            # wrong picks (0 / 14 rows = stock on real rows-14 cases), wrong hash weights. post_groups.py gives them
            # f32 fields.
            FI.at("route")
            route_part(
                rcx, bid, fx.recast_iter(fx.Float32, base + (lay["stage"] + rred_words))
            )
            FI.at("ffn")
            L = {k: base + v for k, v in lay.items()}
            # the picks into the expert stage's LDS (ids / wts), polled from the table (copy bid % 4); a CTA barrier
            R.load_route_table(rcx, L["ids"], L["wts"], bid % COPIES)
            c = dict(opts)
            c.update(
                tid=tid,
                bid=bid,
                lane=tid % 64,
                wave=tid // 64,
                L=L,
                args=dict(
                    x=x, ids=0, wts=0, w13=w13, w13s=w13s, w2=w2, w2s=w2s, out=out
                ),
                tag0=(ep << 1) | 1,
                DOWN_CTAS=DOWN_CTAS,
                OW=lds.ow.ptr,
            )
            c["h0"] = bid * 32
            c["nrows"] = (bid < DOWN_CTAS).select(fx.Int32(32), fx.Int32(0))
            c["TD"] = 2
            c["CS"] = 32
            c["lay"] = lay
            c["slay"] = slay
            c["red"] = L["red"]
            c["midl"] = L["midl"]
            c["midsl"] = L["midsl"]
            c["contrib"] = L["contrib"]
            for k, off in slay.items():
                c[k] = scratch + fx.Int64(off)
            F.run_ffn_v5(c)
            gpu.barrier()
            FI.at("sum")
            ac = {"S": S, "tid": tid, "bid": bid}
            A.bind(ac, sym, peers, rank, ep, half, sent_off)
            sum_tail(ac, lds.ow.ptr, out, scale)
            arrive(tid, epoch, ep)

    @flyc.jit
    def launch(
        x: Int64,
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
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        _ = keyed
        kffn1(
            x,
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
            scratch,
            sym,
            peers,
            rank,
            epoch,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


# ---------------------------------------------------------------- host side
NARGS = 17  # the launch's kernel arguments (zeros for a compile-only call)
PICKS_OUT = 7  # 6 routed + the fused shared expert: ids_out / w_out columns


def stage_tensors(state: dict) -> dict:
    """One draft stage's MoE tensors for the launch, from ``layer_state.moe_state(stage.mlp)`` (SGLang's, in place),
    checked: a learned-routing layer (bf16 score bias), the gate [384, 7168] bf16, the experts contiguous."""
    import torch

    def get(name):
        t = state.get(name)
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"draft MoE: no {name}")
        if not t.is_contiguous():
            raise ValueError(f"draft MoE: {name} not contiguous")
        return t

    if "topk.tid2eid" in state:
        raise ValueError(
            "draft MoE: a hash layer (the launch is built for learned routing)"
        )
    bias = state.get("gate.e_score_correction_bias")
    if not (isinstance(bias, torch.Tensor) and bias.dtype == torch.bfloat16):
        raise ValueError(
            f"draft MoE: gate.e_score_correction_bias {None if bias is None else bias.dtype}: the launch reads bf16"
        )
    gate = get("gate.weight")
    if tuple(gate.shape) != (384, F.HIDDEN) or gate.dtype != torch.bfloat16:
        raise ValueError(
            f"draft MoE: gate.weight {tuple(gate.shape)} {gate.dtype}, want (384, {F.HIDDEN}) bf16"
        )
    return dict(
        gate_w=gate,
        bias=bias.contiguous(),
        w13=get("experts.w13_weight"),
        w13s=get("experts.w13_weight_scale_inv"),
        w2=get("experts.w2_weight"),
        w2s=get("experts.w2_weight_scale_inv"),
    )


class DraftFfn:
    """The launch for the draft's stages at ``rows`` rows on one rank: one family runtime -- the epoch (rank 0's
    random even value broadcast, the guard's deadline armed), the scratch of the launch's layout, a SentinelPeers
    armed SENT -- made as ``post_host._runtime`` makes the post family's (collective: every rank, one order), and
    the stages' tensors (``stage_tensors``; check them before building this: a refusing rank must not leave the
    others in the peer buffer's exchange). The stages run one after another on one stream, so one runtime serves
    them all (the epoch moves on once a launch)."""

    def __init__(
        self,
        tensors: list,
        device,
        rank: int,
        tp: int,
        group,
        deadline_s: float,
        rows: int,
        launch=None,
    ):
        import random

        import torch
        import torch.distributed as dist

        from sgl_amd_mono.common import guard

        from ..stages import allreduce as AR

        self.rows, self.rank, self.t = rows, rank, list(tensors)
        self.k = build_dffn(rows, False, True, tp) if launch is None else launch
        # a fault-injection build's guard sites, by their owners (the fail-stop test names its wait)
        self.sites = FI.sites(kernel_name(rows, False, True))
        dev = torch.device(device)
        self.epoch = torch.zeros(EPOCH_WORDS, dtype=torch.int32, device=dev)
        e0 = [random.randrange(1 << 20, 1 << 28) * 2 if rank == 0 else 0]
        if tp > 1:
            dist.broadcast_object_list(
                e0, src=dist.get_global_rank(group, 0), group=group
            )
        self.epoch[0] = e0[0]
        FI.arm(self.epoch, e0[0])
        ticks = guard.deadline_ticks(deadline_s)
        lo = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
        self.peer = AR.SentinelPeers(dev, rank, tp, group, smax=rows)
        got, want = (
            (self.peer.half, self.peer.sent_off, self.peer.flags_offset),
            peer_geometry(rows, tp),
        )
        if tuple(got) != tuple(want):
            raise RuntimeError(
                f"draft FFN: the peer buffer's geometry {got}, the launch's {want}"
            )
        self.scratch = torch.zeros(
            scratch_layout(rows)[2], dtype=torch.uint8, device=dev
        )
        self.out = [
            torch.zeros(rows, F.HIDDEN, dtype=torch.bfloat16, device=dev)
            for _ in self.t
        ]
        self.ids = torch.zeros(rows, PICKS_OUT, dtype=torch.int32, device=dev)
        self.w = torch.zeros(rows, PICKS_OUT, dtype=torch.float32, device=dev)

    def compile(self) -> None:
        """The launch compiled without running it (FlyDSL's compile-only mode), before any rank's first launch."""
        from sgl_amd_mono.common.precompile import compile_only

        compile_only(self.k)

    def args(self, i: int, x, input_ids) -> tuple:
        """Stage ``i``'s launch arguments (addresses / scalars, the kernel's order)."""
        t = self.t[i]

        def P(v):  # noqa: N802 (an address)
            return 0 if v is None else v.data_ptr()

        return (
            P(x),
            P(t["gate_w"]),
            P(t["bias"]),
            0,
            P(input_ids),
            P(self.ids),
            P(self.w),
            P(t["w13"]),
            P(t["w13s"]),
            P(t["w2"]),
            P(t["w2s"]),
            P(self.out[i]),
            P(self.scratch),
            self.peer.sym,
            self.peer.peers,
            self.rank,
            P(self.epoch),
        )

    def run(self, i: int, x, input_ids=None):
        """Stage ``i``'s FFN of ``x`` [rows, 7168] bf16 (contiguous: boundary B's x) -> [rows, 7168] bf16, the 8
        ranks' sum (the same bits on every rank)."""
        import torch

        assert (
            tuple(x.shape) == (self.rows, F.HIDDEN)
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        )
        self.k(*self.args(i, x, input_ids), stream=torch.cuda.current_stream())
        return self.out[i]

    def errors(self) -> list:
        """The guard's error words (deadline site + 1, peer, fault): all zero when clean."""
        return [int(v) for v in self.epoch[3:6].tolist()]
