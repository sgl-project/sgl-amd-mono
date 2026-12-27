# SPDX-License-Identifier: Apache-2.0
"""Draw one token per selected row without materializing the row or random vector."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T, Vector

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import buffer_ops as buf
from ...common.warm_up import launcher
from ..top_p_constants import V

THREADS = 1024
WAVES = THREADS // 64
SOURCES = kernel_sources(__name__)


def _mix(x, key):
    # Preserve the serving sampler's 32-bit stream for each request and token.
    x = x ^ key
    x = (x ^ x.shrui(fx.Int32(16))) * fx.Int32(0x85EBCA6B)
    x = (x ^ x.shrui(fx.Int32(13))) * fx.Int32(0xC2B2AE35)
    return x ^ x.shrui(fx.Int32(16))


def _max_pair(score, token):
    for delta in (32, 16, 8, 4, 2, 1):
        other = score.shuffle_xor(fx.Int32(delta), 64)
        index = token.shuffle_xor(fx.Int32(delta), 64)
        take = other > score
        score = take.select(other, score)
        token = take.select(index, token)
    return score, token


def _load(addr, index, size):
    res = buf.create_buffer_resource_from_addr(addr, num_records_bytes=size)
    return fx.Int32(
        buf.buffer_load(res, index, vec_width=1, dtype=fx.Int32, is_scalar=True)
    )


@cache
@launcher
def compile_sample_rows():
    keyed = key_tuple(locals(), SOURCES)

    @fx.struct
    class Shared:
        scores: fx.Array[fx.Float32, WAVES]
        tokens: fx.Array[fx.Int32, WAVES]

    @flyc.kernel(name="sample_rows", known_block_size=[THREADS, 1, 1])
    def kernel(
        probs: fx.Int64,
        rows: fx.Int64,
        seed: fx.Int64,
        out: fx.Int64,
        n: fx.Int32,
        stride: fx.Int32,
        step: fx.Int32,
    ):
        b = fx.Int32(fx.block_idx.x)
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid // 64))
        shared = fx.SharedAllocator().allocate(Shared).peek()

        # Index the low word of an int64 row. A broadcast index has step zero.
        row = _load(rows, b * step * 2, ((n - 1) * step + 1) * 8)
        row = (row < fx.Int32(0)).select(fx.Int32(0), row)
        row = (row >= stride).select(stride - 1, row)
        addr = probs + fx.Int64(b * stride + row) * fx.Int64(V * 4)
        dist = buf.create_buffer_resource_from_addr(addr, num_records_bytes=V * 4)
        key = _mix(
            b * fx.Int32(0x9E3779B9) + fx.Int32(0x7F4A7C15), _load(seed, fx.Int32(0), 4)
        )

        # Exponential race: maximize p / -log2(U). Most top-p entries are zero.
        score, token = fx.Float32(-1.0), fx.Int32(0)
        i = tid * fx.Int32(4)
        while i < fx.Int32(V):
            v = Vector(buf.buffer_load(dist, i, vec_width=4, dtype=fx.Float32))
            if fx.Float32(v[0]) + fx.Float32(v[1]) + fx.Float32(v[2]) + fx.Float32(
                v[3]
            ) > fx.Float32(0):
                for j in range_constexpr(4):
                    p = fx.Float32(v[j])
                    if p > fx.Float32(0):
                        t = i + fx.Int32(j)
                        bits = _mix(t, key).shrui(fx.Int32(8))
                        u = (bits == fx.Int32(0)).select(fx.Int32(1), bits).to(
                            fx.Float32
                        ) * fx.Float32(2.0**-24)
                        value = p / (
                            fx.Float32(0)
                            - fx.math.log2(u, fastmath=fx.FastMathFlags.afn)
                        )
                        take = value > score
                        score = take.select(value, score)
                        token = take.select(t, token)
            i = i + fx.Int32(THREADS * 4)

        score, token = _max_pair(score, token)
        if lane == fx.Int32(0):
            shared.scores[wave] = score
            shared.tokens[wave] = token
        fx.gpu.barrier()
        if wave == fx.Int32(0):
            valid = lane < fx.Int32(WAVES)
            slot = valid.select(lane, fx.Int32(0))
            score = valid.select(fx.Float32(shared.scores[slot]), fx.Float32(-1))
            token = fx.Int32(shared.tokens[slot])
            score, token = _max_pair(score, token)
            if lane == fx.Int32(0):
                dst = buf.create_buffer_resource_from_addr(out, num_records_bytes=n * 8)
                buf.buffer_store(token, dst, b * 2)
                buf.buffer_store(fx.Int32(0), dst, b * 2 + 1)

    @flyc.jit
    def launch(
        probs: fx.Int64,
        rows: fx.Int64,
        seed: fx.Int64,
        out: fx.Int64,
        n: fx.Int32,
        stride: fx.Int32,
        step: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(probs, rows, seed, out, n, stride, step).launch(
            grid=(n, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    return launch
