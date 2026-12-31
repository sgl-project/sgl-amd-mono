# SPDX-License-Identifier: Apache-2.0
"""Two requests a step (14 rows): the FFN half layer in ONE launch: router + experts + the TP8 sum.

Stock runs the FFN half of a 14-row step as about 7 launches (gate GEMM, top-k gating, the shared pick, the
expert sort, stage 1, stage 2, the all-reduce). Here, 256 CTAs x 512
threads (all resident: the expert stage's tag polls and the route table need every CTA on a CU):

1. router (``stages/route.py``): CTAs 0 .. 167 the gate GEMV tasks (16 experts x 1024 columns, all 14 rows)
   -> partial logits (tagged mailbox); CTAs 168 .. 181 the top-k (``stage_topk8``) / hash picks of row
   bid - 168 -> the route table (tagged mailbox, 4 copies) and ``ids_out`` / ``w_out``.
2. every CTA reads the route table into LDS (the expert stage's ``ids`` / ``wts``).
3. experts (``experts_wide.py``, the default options for 14 rows: ``v5, slp, roll, xlds, xw=4, peel,
   dl, xloc``): the dedup of the 98 picks, x quantized into LDS by each CTA, the gate / up tasks round-robin,
   MID as (word, tag) pairs, the down of 32 hidden columns a CTA (CTAs < 224), each row's 7 picks in top-k order
   (stock's bf16 accumulate) -> the block's words in LDS.
4. the TP8 sum (the two-shot sentinel protocol, ``stages/allreduce.py``) of block ``bid`` -> ``out``: the same
   bits on every rank. A hash layer's output times routed_scaling_factor (stock applies it after the experts).

Every wait is ``common.sync._spin`` under one guard (with the peers' flags): the top-k's logits (GEMV CTAs), the
route table (top-k CTAs), the MID tag polls (gate / up CTAs), the sum's RS / AG words (the 8 ranks). The epoch is
read once a CTA and moved on by the arrival count (nobody waits on it).

The numerics are the experts' plus the router and the sum; the kernel check of the post launch at two
requests holds them against SGLang's (``test/kernels/deepseek_v4/check_span_post.py --batch 2``).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import CM_DEV, bf16_pair, bf16_round, bf_hi, bf_lo, rsrc
from sgl_amd_mono.common.plan import kernel_sources

from ..stages import allreduce as A
from ..stages import route as R
from . import experts_wide as F

SOURCES = kernel_sources(__name__)

S = 14  # two requests x 7 rows
P = S * F.PICKS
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
assert TOPK0 + S <= BLOCKS


def _cdiv(a, b):
    return -(-a // b)


def options():
    """The experts' build context at 14 rows: the rows and the picks."""
    return {"S": S, "P": P}


def scratch_layout():
    """The experts' scratch (MID pairs, ...), then the router's mailbox regions: name -> byte offset; total bytes."""
    slay, off = F.scratch_layout(S)
    rlay = R.route_scratch(S, COPIES, start=_cdiv(off, 256) * 256)
    end = max(o + b for o, b in rlay.values())
    return slay, rlay, _cdiv(end, 256) * 256


@flyc.jit
def sum_tail(c, ow, out, scale):
    """Block ``bid`` (< 224) of this rank's partial (LDS ``ow`` [t][16 words]) through the two-shot sum -> ``out``
    (threads 0 .. 4 S - 1: row tid // 4, oct tid % 4). ``scale`` (a hash layer): this rank's bf16 partial times it,
    rounded to bf16 again, before the sum (stock: the experts' bf16 output ``*= routed_scaling_factor`` on each
    rank, then the all-reduce; ``experts.down_out`` does the same at one request)."""
    tid, rank, bid = c["tid"], c["rank"], c["bid"]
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


@flyc.jit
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
