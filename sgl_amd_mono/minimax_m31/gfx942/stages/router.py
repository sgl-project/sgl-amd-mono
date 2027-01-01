# SPDX-License-Identifier: Apache-2.0
"""The MoE router: a row's logit of every expert, then its top-4 experts and their
weights.

Numerics, a row: SGLang's bits, the logits and the route.

- a logit (``stage_router``, then the first lines of ``stage_route``): the normed
  row's bf16 times the expert's bf16 weight row, summed in f32 in the order SGLang's
  ``torch.mm(x, W.t(), out_dtype=float32)`` sums them on an MI300X. That is
  hipBLASLt's kernel for these shapes, the same one at 8, 16, 24 and 32 rows, on the
  bf16 MFMA of K 16 used here. K is cut in ``ROUTER_PARTS`` segments of 1536. A
  segment has ``ROUTER_CHAINS`` chains, each one accumulator from +0.0, which take
  128 K each of every ``ROUTER_DEPTH`` in turn: chain w of segment g adds K ``1536 g
  + 512 i + 128 w + 32 q ..`` for i = 0 .. 2 and, within, q = 0 .. 3; a 32 K is two
  MFMAs, the lanes' first 4 bf16 and then their last 4, a lane group ``lane // 16``
  holding K ``8 (lane // 16) ..``. A segment is ``((c0 + c1) + c2) + c3`` of its
  chains, the logit ``((s0 + s1) + s2) + s3`` of the segments, added from +0.0 as
  the library ends on ``+ 0.0``.
  That order is the installed library's, not SGLang's code: the build holds a step's
  logits of every width (``LayerRunner.logits``) to SGLang's own before the launch
  serves. The weight is read where SGLang keeps it, as bf16.
- the route (``stage_route``): SGLang's ``_router_triton_kernel`` on that logit, op
  for op: ``sigmoid = 1 / (1 + exp2(logit * -log2 e))``; the experts ranked by sigmoid + bias (a
  NaN as -1e30, equal values to the lower expert); the top 4 in rank order; their
  weights ``sigmoid / sum * 2.0``, the sum of the four sigmoids a0 .. a3 in rank
  order added as ``(a0 + a2) + (a1 + a3)``, as that kernel's ``tl.sum`` adds them (1
  where it is not positive). A padded row routes nowhere: experts -1, weights 0.

A row's logits and route are its own: they do not depend on the width or on its
place.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import butterfly, mfma_bf16, rsrc, uniform
from sgl_amd_mono.common.sync import Space

from ..layout import (
    EXPERTS,
    HIDDEN,
    RED_WORDS,
    ROUTED_SCALE,
    ROUTER_CHAINS,
    ROUTER_DEPTH,
    ROUTER_K,
    ROUTER_PARTS,
    ROUTER_TILE,
    ROUTER_TILES,
    TOPK,
)
from ..sync import load_dev, store_dev
from .linear import row_parts
from .seam import row_valid

# K of a chain's bf16 MFMA pairs past its first, in its order: the turns, a turn's
# four K 32
CHAIN_K = tuple(
    ROUTER_DEPTH * i + 32 * q
    for i in range(ROUTER_K // ROUTER_DEPTH)
    for q in range(ROUTER_DEPTH // ROUTER_CHAINS // 32)
)
NAN_RANK = -1e30  # where SGLang's router ranks a NaN
LOG2E = 1.4426950408889634  # as f32: 0x3FB8AA3B
assert EXPERTS == 128 and ROUTER_PARTS == 4  # ``stage_route``'s thread layout
assert RED_WORDS == ROUTER_CHAINS * 256


@flyc.jit
def stage_router(c, task):
    """Experts 16 tile .. over K segment ``seg`` for the rows 16 group ..: wave w <
    ``ROUTER_CHAINS`` runs the segment's chain w, then the chains are added in order
    -> ``LOGIT[row][expert][seg]``. A lane is (expert or row, K 8 q ..): its 8 bf16
    of the expert's weights and of its row's X feed two K 16 MFMAs a call.

    The other waves only wait: a chain is one accumulator through 24 MFMAs, and a
    second wave on its SIMD would halve its rate. The weights are on their way while
    the wave waits for the rows."""
    s, tid, lane, red, a = c["S"], c["tid"], c["lane"], c["red"], c["args"]
    # a lane waits for one pair of XRDY, its row's: a norm that announced the row in
    # parts (``front.stage_norm``'s ``part``) would have it read a row not yet whole
    assert row_parts(c, c["xrdy"]) == 1, "stage_router waits for one XRDY pair a row"
    wave = uniform(tid // 64)
    seg = task % ROUTER_PARTS
    tile = (task // ROUTER_PARTS) % ROUTER_TILES
    first = (task // (ROUTER_PARTS * ROUTER_TILES)) * 16
    cnt = fx.min(fx.Int32(16), s - first)
    m, q = lane % 16, lane // 16
    if wave < ROUTER_CHAINS:
        tok = first + fx.min(m, cnt - 1)
        # the lane's K of the chain's first call, in bf16 pairs
        k0 = seg * (ROUTER_K // 2) + wave * (ROUTER_DEPTH // ROUTER_CHAINS // 2) + q * 4
        r_w = rsrc(a["router_w"], EXPERTS * HIDDEN * 2)
        wv = [
            fx.Vector(
                bo.buffer_load(
                    r_w,
                    (tile * ROUTER_TILE + m) * (HIDDEN // 2) + k0 + k // 2,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
            for k in CHAIN_K
        ]
        c["mb"].poll([(c["xrdy"], tok, 1)])
        c["mb"].acquire(Space.SCRATCH)
        xv = [
            load_dev(c["xn"].value, tok * (HIDDEN // 2) + k0 + k // 2, 4)
            for k in CHAIN_K
        ]
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for j in range_constexpr(len(CHAIN_K)):
            acc = mfma_bf16(wv[j].bitcast(fx.BFloat16), xv[j].bitcast(fx.BFloat16), acc)
        fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    # thread (t, r): row first + t, expert 16 tile + r; the MFMA's C holds it in
    # lane 16 (r / 4) + t, word r % 4
    r, t = tid % 16, tid // 16
    if (tid < 256) & (t < cnt):
        at = (16 * (r // 4) + t) * 4 + r % 4
        tot = fx.ptr_load(red + at)
        for w in range_constexpr(1, ROUTER_CHAINS):
            tot = tot + fx.ptr_load(red + (w * 256 + at))
        c["mb"].put(
            c["logit"],
            ((first + t) * EXPERTS + tile * ROUTER_TILE + r) * ROUTER_PARTS + seg,
            tot,
        )
    gpu.barrier()


def _sigmoid(x):
    """Triton's ``tl.sigmoid`` as it compiles for gfx942: 1 / (1 + exp2(x * -log2 e)),
    the product in f32, ``llvm.exp2``, an IEEE division."""
    one = fx.Float32(1.0)
    return one / (one + fx.Float32(fmath.exp2(x * fx.Float32(-LOG2E))))


@flyc.jit
def stage_route(c, t):
    """Row t: a thread brings one of an expert's K segments, wave 0 adds an expert's
    four in order (two experts a lane) -> ``LOGITS[t]``; the top-4 of sigmoid + bias
    and their weights -> ``ROUTE[t]``: the experts in rank order, then their
    weights."""
    tid, lane, wave, red, a = c["tid"], c["lane"], c["wave"], c["red"], c["args"]
    e, h = tid % EXPERTS, tid // EXPERTS
    got = c["mb"].poll([(c["logit"], (t * EXPERTS + e) * ROUTER_PARTS + h, 1)])
    fx.ptr_store(got[0][0].bitcast(fx.Float32), red + tid)
    gpu.barrier()
    if wave == 0:
        neg = fx.Float32(float("-inf"))
        act, val = [], []
        for i in range_constexpr(2):
            tot = fx.Float32(0.0)
            for hh in range_constexpr(ROUTER_PARTS):
                tot = tot + fx.ptr_load(red + (hh * EXPERTS + lane + 64 * i))
            store_dev(
                c["logits"].value,
                t * EXPERTS + lane + 64 * i,
                [tot.bitcast(fx.Int32)],
            )
            sg = _sigmoid(tot)
            bias = fx.Float32(
                bo.buffer_load(
                    rsrc(a["router_b"], EXPERTS * 4),
                    lane + 64 * i,
                    vec_width=1,
                    dtype=T.f32,
                )
            )
            v = sg + bias
            act.append(sg)
            val.append(fx.isnan(v).select(fx.Float32(NAN_RANK), v))
        taken = [fx.Int32(0), fx.Int32(0)]
        picked = []
        my_id, my_w = fx.Int32(0), fx.Float32(0.0)
        for k in range_constexpr(TOPK):
            v0 = (taken[0] == 0).select(val[0], neg)
            v1 = (taken[1] == 0).select(val[1], neg)
            pick1 = v1 > v0
            v = pick1.select(v1, v0)
            free = pick1.select(taken[1], taken[0]) == 0
            idx = pick1.select(fx.Int32(lane + 64), fx.Int32(lane))
            best = butterfly(v, (32, 16, 8, 4, 2, 1), fx.max)
            cand = (free & (v == best)).select(idx, fx.Int32(1 << 20))
            win = butterfly(cand, (32, 16, 8, 4, 2, 1), fx.min)
            mine0 = win == lane
            mine1 = win == lane + 64
            # the winner's sigmoid, on every lane: its bits, the other lanes zero
            bits = mine0.select(act[0], mine1.select(act[1], fx.Float32(0.0)))
            w = butterfly(bits.bitcast(fx.Int32), (32, 16, 8, 4, 2, 1), _or).bitcast(
                fx.Float32
            )
            taken[0] = mine0.select(fx.Int32(1), taken[0])
            taken[1] = mine1.select(fx.Int32(1), taken[1])
            picked.append(w)
            my_id = (lane == k).select(win, my_id)
            my_w = (lane == k).select(w, my_w)
        total = (picked[0] + picked[2]) + (picked[1] + picked[3])
        norm = (total > 0.0).select(total, fx.Float32(1.0))
        my_w = my_w / norm * fx.Float32(ROUTED_SCALE)
        live = row_valid(c, t)
        my_id = live.select(my_id, fx.Int32(-1))
        my_w = live.select(my_w, fx.Float32(0.0))
        if lane < TOPK:
            c["mb"].put(c["route"], t * 2 * TOPK + lane, my_id)
            c["mb"].put(c["route"], t * 2 * TOPK + TOPK + lane, my_w)
    gpu.barrier()


def _or(a, b):
    return a | b
