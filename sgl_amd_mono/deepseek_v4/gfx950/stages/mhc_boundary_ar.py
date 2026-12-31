# SPDX-License-Identifier: Apache-2.0
"""The attention's TP8 all-reduce in front of the mHC boundary B, inside the boundary's launch.

Stock: ``tensor_model_parallel_all_reduce`` (aiter custom all-reduce, 1 launch) then
``aiter.ops.mhc.mhc_fused_post_pre`` (2 launches). Here one launch of NB + S CTAs sums and runs the boundary; its
callers (the tail launch of ``attn_back_mhc.py``, the layer launches) build it from the functions below:

slice b (columns 32 b .. 32 b + 31)
    pushes this rank's partial of its tile to the tile's owner rank; the owner sums the 8 sources in rank order
    (f32, one bf16 rounding: every rank gets the same bits) and pushes the sum to every rank; the slice reads its
    tile back -> attn_out of its columns, in LDS (and to ``attn_out`` for checking), the x of the boundary's
    slice stage.
row CTA t
    ``stage_row_ar_v2``: the row's inputs, x of its whole row from the summed tiles, the boundary's row stage.

``MhcArB`` is one rank's state for such a launch. Its peer buffer has two parity halves (the launch epoch's
parity): a rank is at most one launch ahead.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl

from sgl_amd_mono.common.ops import CM_SYS, bf16_pair, bf_hi, bf_lo
from sgl_amd_mono.common.plan import kernel_sources

from . import mhc_boundary_kernel as KM

WORDS = KM.H // 2  # bf16 pairs a row

# ---------------------------------------------------------------- two-shot sentinel all-reduce
# Borrowed from the FFN sum's ``stages/allreduce.py`` (the same functions:
# SENT, sent_bytes, s2_word, _unsent, push_oct, poll_octs, sum_octs, _owner_base, rs_push_oct,
# owner_reduce_oct, gather_oct). Every wait is the guard's (``KM.guarded_spin``), as there (bounded polls before).
# A sentinel word is SENT (all ones) until pushed; a pushed word never is; the reader re-arms it. 32-column
# tiles (= this boundary's slices): tile b is owned by rank b // 28. RS: every rank pushes its oct to the
# owner; the owner sums the 8 sources in rank order (f32, one bf16 rounding) and pushes the result to every
# rank's all-gather region (AG); every rank's slice b reads its tile from AG.
SENT = -1
SENT_NAN = -4128832  # 0xFFC0FFC0: what a pushed SENT word becomes
STILES = KM.H // 32  # 224
SCHUNKS = STILES // 8  # 28


def sent_bytes(s: int, tp: int) -> int:
    """One parity's sentinel regions: RS [src][chunk][row][16 words], then AG at half of this."""
    return tp * STILES * s * 16 * 4


def s2_word(src, chunk, t, s, o):
    return ((src * SCHUNKS + chunk) * s + t) * 16 + 4 * o


def _unsent(w):
    w = fx.Int32(w)
    return fx.Int32((w == fx.Int32(SENT)).select(fx.Int32(SENT_NAN), w))


def push_oct(base, word, ws):
    KM.st(
        base, word, fx.Vector.from_elements([_unsent(w) for w in ws], fx.Int32), CM_SYS
    )


def poll_octs(c, base, words, label="sent"):
    """The octs at ``words`` of this rank's region ``base`` once none of their words is SENT, then re-armed
    (the guard's spin; past the deadline the launch stops on every rank)."""

    def load_all():
        ws = []
        for w in words:
            v = KM.ld_i32(base, w, 4, CM_SYS)
            ws += [v[e] for e in range(4)]
        return fx.Vector.from_elements(ws, fx.Int32)

    def pending(v):
        bad = v[0] == fx.Int32(SENT)
        for e in range_constexpr(1, 4 * len(words)):
            bad = bad | (v[e] == fx.Int32(SENT))
        return bad

    v = KM.guarded_spin(load_all, pending, label)
    for w in words:
        KM.st(base, w, fx.Vector.from_elements([fx.Int32(SENT)] * 4, fx.Int32), CM_SYS)
    return [[v[4 * k + e] for e in range(4)] for k in range(len(words))]


def poll_octs_keep(c, base, words, live, label="ag"):
    """The octs at ``words`` once none of their words is SENT (threads with ``live``); not re-armed (the AG
    region has two readers, the slice and the row CTA; the next launch re-arms it, see ``rearm_other``).
    The wait is the guard's spin."""

    def load_all():
        ws = []
        for w in words:
            v = KM.ld_i32(base, w, 4, CM_SYS)
            ws += [v[e] for e in range(4)]
        return fx.Vector.from_elements(ws, fx.Int32)

    def pending(v):
        bad = v[0] == fx.Int32(SENT)
        for e in range_constexpr(1, 4 * len(words)):
            bad = bad | (v[e] == fx.Int32(SENT))
        return bad & live

    v = KM.guarded_spin(load_all, pending, label)
    return [[v[4 * k + e] for e in range(4)] for k in range(len(words))]


def sum_octs(octs):
    acc = []
    for e in range(4):
        acc += [bf_lo(octs[0][e]), bf_hi(octs[0][e])]
    for k in range(1, len(octs)):
        for e in range(4):
            acc[2 * e] = acc[2 * e] + bf_lo(octs[k][e])
            acc[2 * e + 1] = acc[2 * e + 1] + bf_hi(octs[k][e])
    return [bf16_pair(acc[2 * e], acc[2 * e + 1]).bitcast(fx.Int32) for e in range(4)]


def _owner_base(c, tile):
    owner = tile // SCHUNKS
    base = c["peer"][0]
    for p in range(1, c["tp"]):
        base = (owner == p).select(c["peer"][p], base)
    return base


def rs_push_oct(c, tile, t, o, words):
    push_oct(
        _owner_base(c, tile), s2_word(c["rank"], tile % SCHUNKS, t, c["S"], o), words
    )


def owner_reduce_oct(c, tile, t, o):
    s, tp = c["S"], c["tp"]
    ag = sent_bytes(s, tp) // 2
    octs = poll_octs(
        c,
        c["own"],
        [s2_word(src, tile % SCHUNKS, t, s, o) for src in range(tp)],
        label="rs (owner)",
    )
    red = sum_octs(octs)
    for p in range(tp):
        push_oct(
            c["peer"][p] + fx.Int64(ag),
            s2_word(c["rank"], tile % SCHUNKS, t, s, o),
            red,
        )


def gather_oct(c, tile, t, o):
    s, tp = c["S"], c["tp"]
    ag = c["own"] + fx.Int64(sent_bytes(s, tp) // 2)
    (got,) = poll_octs_keep(
        c,
        ag,
        [s2_word(tile // SCHUNKS, tile % SCHUNKS, t, s, o)],
        fx.Int32(1) == fx.Int32(1),
        label="ag (slice gather)",
    )
    return got


@flyc.jit
def rearm_other(c, b):
    """At the launch's start: slice b re-arms tile b's octs in the other parity's AG region (the previous
    launch's, read by then). Safe: the next launch with that parity gets AG pushes only once every rank, this one
    included, has pushed its RS for it, i.e. after this launch has ended."""
    s, tp, tid = c["S"], c["tp"], c["tid"]
    ag = c["own_o"] + fx.Int64(sent_bytes(s, tp) // 2)
    for k in range_constexpr((4 * s + KM.THREADS - 1) // KM.THREADS):
        if tid + KM.THREADS * k < 4 * s:
            i = tid + KM.THREADS * k
            KM.st(
                ag,
                s2_word(b // SCHUNKS, b % SCHUNKS, i // 4, s, i % 4),
                fx.Vector.from_elements([fx.Int32(SENT)] * 4, fx.Int32),
                CM_SYS,
            )


# ---------------------------------------------------------------- the stages of the fused launch
@flyc.jit
def ar_gather(c, b):
    """Slice b: its tile's S rows x 4 octs from the all-gather region -> LDS xl (and attn_out)."""
    S, tid = c["S"], c["tid"]
    for k in range_constexpr((4 * S + KM.THREADS - 1) // KM.THREADS):
        if tid + KM.THREADS * k < 4 * S:
            _gather_one(c, b, tid + KM.THREADS * k)


def _gather_one(c, b, idx):
    t = idx // 4
    o = idx % 4
    w = gather_oct(c, b, t, o)
    for e in range(4):
        fx.ptr_store(w[e], c["xl"] + (t * 16 + 4 * o + e))
    if c["write_ao"]:
        KM.st(
            c["attn_out"],
            t * WORDS + 16 * b + 4 * o,
            fx.Vector.from_elements(w, fx.Int32),
        )


def x_from_lds(c, b):
    def x_of(t, col0):
        tc = fx.min(t, c["S"] - 1)
        at = tc * 16 + (col0 - b * 32) // 2
        return fx.Vector.from_elements(
            [fx.ptr_load(c["xl"] + at), fx.ptr_load(c["xl"] + (at + 1))], fx.Int32
        )

    return x_of


# ---------------------------------------------------------------- every slice pushes its own tile
# Slice b's wave 7 pushes its tile's 4 S octs to the owner and, on the owner rank, sums them over the 8 sources and
# all-gathers them; wave 0 (threads < 4 S) reads tile b back from the all-gather region. All of wave 7's loads
# go out before its remote stores, so a later wait for them never waits on a remote store's ack (vmcnt counts
# stores with loads, in order).
@flyc.jit
def _push_tile(c, b, octs):
    S, lane = c["S"], c["lane"]
    for k in range_constexpr((4 * S + 63) // 64):
        if lane + 64 * k < 4 * S:
            rs_push_oct(c, b, (lane + 64 * k) // 4, (lane + 64 * k) % 4, octs[k])


@flyc.jit
def _owner_tile(c, b):
    S, lane = c["S"], c["lane"]
    for k in range_constexpr((4 * S + 63) // 64):
        if lane + 64 * k < 4 * S:
            owner_reduce_oct(c, b, (lane + 64 * k) // 4, (lane + 64 * k) % 4)


@flyc.jit
def _push_owner_split(c, b, octs):
    """S > 16 (4 S > 64 octs a tile): round k of the push and of the owner's sum on wave 7 - k, in parallel
    (one wave did them one after another)."""
    S, lane, wave = c["S"], c["lane"], c["wave"]
    for k in range_constexpr((4 * S + 63) // 64):
        if (wave == KM.WAVES - 1 - k) & (lane + 64 * k < 4 * S):
            rs_push_oct(c, b, (lane + 64 * k) // 4, (lane + 64 * k) % 4, octs[k])
    if b // SCHUNKS == c["rank"]:
        for k in range_constexpr((4 * S + 63) // 64):
            if (wave == KM.WAVES - 1 - k) & (lane + 64 * k < 4 * S):
                owner_reduce_oct(c, b, (lane + 64 * k) // 4, (lane + 64 * k) % 4)


# ---------------------------------------------------------------- y in the row CTAs
# The boundary's v2 split (row CTA t: phase A on its whole row, the summed mixes, y + RMSNorm, Sinkhorn) has one
# hand-off fewer after the slices' publish than v3 (slices' y): publish -> red2 sums -> row CTA. The row CTA needs
# x of its whole row: it reads row t of every tile from this rank's AG region (thread k < 448: tile k // 2, octs
# 2 (k % 2) + 0 / 1). The slices read those words too, so no reader re-arms them: the next launch does.
@flyc.jit
def stage_row_ar_v2(c, t):
    """Row CTA t: its row's inputs (issued first), x of the row from this rank's AG region, then the v2 row stage."""
    tid = c["tid"]
    a = c["args"]
    k = fx.min(tid, KM.ROW_THREADS - 1)
    w0 = k * 8
    rr = [
        [
            KM.ld_i32(a["res_in"], (t * KM.HC + j) * (KM.H // 2) + w0 + 4 * h, 4)
            for h in range(2)
        ]
        for j in range(KM.HC)
    ]
    pv = KM.ld_f32(a["post_in"], t * KM.HC, 4)
    cv = [KM.ld_f32(a["comb_in"], (t * KM.HC + j) * KM.HC, 4) for j in range(KM.HC)]
    wv = [KM.ld_i32(a["norm_w"], w0 + 4 * h, 4) for h in range(2)]
    if const_expr(c.get("prof", 0) and c.get("ps", 0)):
        rocdl.s_waitcnt(vmcnt=0)
        KM.stamp(c, 7)
    o0 = (k % 2) * 2
    # row t of every tile straight from this rank's AG region (thread k: tile k // 2, octs o0, o0 + 1)
    ag = c["own"] + fx.Int64(sent_bytes(c["S"], c["tp"]) // 2)
    tile = k // 2
    xv = poll_octs_keep(
        c,
        ag,
        [s2_word(tile // SCHUNKS, tile % SCHUNKS, t, c["S"], o0 + h) for h in range(2)],
        tid < KM.ROW_THREADS,
        label="ag (row CTA)",
    )
    KM.stamp(c, 6)
    KM.stage_row(c, t, pre=(rr, xv, pv, cv, wv))


def rd_of(S: int, opts) -> bool:
    """The row CTAs' reduction: rd (each row CTA sums its row's 224 records) from 21 rows, red2 (slice waves sum,
    one more hand-off) up to 14 rows: ar6 (8 GPUs), us 7 / 14 / 21 / 28 rows: red2 12.75 / 14.28 / 16.83 / 19.39,
    rd 14.14 / 14.84 / 16.53 / 16.18."""
    opts = opts or {}
    return bool(int(opts.get("rd", 1 if S >= 21 else 0)))


def ar_half_bytes(smax: int, tp: int) -> int:
    """One parity half of the peer buffer: the sentinel regions, 256 B aligned."""
    return -(-sent_bytes(smax, tp) // 256) * 256


SOURCES = kernel_sources(__name__)
_SRC = SOURCES


class MhcArB:
    """One rank's fused all-reduce + boundary B: the peer buffer (two parities), epoch, mailbox.
    ``group``: a gloo group of the ``tp`` ranks. The peer buffer is never closed (MI355X hands a freed
    uncached page back with stale data).

    ``deadline_s`` (the glue's attach, else 60 s) bounds every wait of
    the launch through ``common.guard``: a wait past it flags every rank and stops the launch (a GPU fault at 0x0
    naming the kernel); a launch never sums words that did not arrive. The peer buffer's last 256 B are the guard's
    flags (zero); the construction ends with a device sync and a barrier, so no rank pushes into a peer that has not
    armed its regions yet."""

    def __init__(
        self, device, rank: int, tp: int, group, rows: int, opts=None, deadline_s=None
    ):
        import random

        import torch.distributed as dist

        from sgl_amd_mono.common.peer import PeerBuffer

        self.dev = torch.device(device)
        self.rank, self.group = rank, group
        self.opts = dict(opts or {})
        self.half = ar_half_bytes(rows, tp)
        self.flags_offset = 2 * self.half
        self.peer = PeerBuffer(
            2 * self.half + KM._guard.FLAG_BYTES, group, rank, tp, self.dev
        )
        self.NB = KM.slices_of({"cols": 32})
        self.epoch = torch.zeros(KM.EPOCH_WORDS, dtype=torch.int32, device=self.dev)
        # a random first epoch, the same on every rank (stale tags in a reused uncached page never match)
        e0 = [random.randrange(1 << 20, 1 << 28) * 2 if rank == 0 else 0]
        if tp > 1:
            dist.broadcast_object_list(
                e0, src=dist.get_global_rank(group, 0), group=group
            )
        self.epoch[KM.EPOCH_WORD] = e0[0]
        self.deadline_s = KM.arm_epoch(self.epoch, deadline_s)
        mo = {**self.opts, "dist": 0}
        if rd_of(rows, self.opts):
            mo["red2"] = 0
        self.mbox = torch.zeros(
            KM.mbox_pairs(rows, self.NB, mo) * 2, dtype=torch.int32, device=self.dev
        )
        self.prof = bool(self.opts.get("prof", 0))
        n_st = KM.NREC * (self.NB + rows) * KM.NSTAMP * 2 if self.prof else 2
        self.stamps = torch.zeros(n_st, dtype=torch.int32, device=self.dev)
        self.rearm(barrier=tp > 1)

    def rearm(self, barrier: bool = True) -> None:
        """Every sentinel word of both parities SENT, the guard's flags 0, then a device sync and (``barrier``) a
        barrier over the group. At construction, and after a launch the guard stopped: every rank calls it with no
        launch in flight (the epochs stay as they are: the ranks' agree while every rank ran the same launches)."""
        import torch.distributed as dist

        self.peer.bytes[: self.flags_offset].fill_(255)
        self.peer.bytes[self.flags_offset :].zero_()
        for w in KM._guard.ERROR_WORDS:
            self.epoch[w] = 0
        self.epoch[KM.ARRIVE_WORD] = 0
        torch.cuda.synchronize(self.dev)
        if barrier:
            dist.barrier(group=self.group)

    def errors(self) -> int:
        """The guard's error words (1 + the site of the wait that timed out, a failure seen on a peer, the fault
        injection): 0 when every launch got its data. In serving a failed wait faults the launch, so a live process
        reads 0."""
        w = self.epoch[3:6].tolist()
        return int(w[0] or w[1] or w[2])
