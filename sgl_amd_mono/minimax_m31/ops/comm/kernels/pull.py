# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/collectives/pull_collectives_ranks4/kernel.py
"""FlyDSL collectives of the sequence-parallel prefill (TP4 on MI355X, gfx950): the shared flag helpers and constants,
and the launches every communicator builds on.

Every rank owns a data pool (coarse-grained device memory the peers map by IPC)
and, per microbatch, a flag word and a ticket counter in uncached memory. A
collective publishes with ``fence_publish`` (every workgroup writes its XCD's L2
back -- a coarse-grained buffer's dirty lines are not written back for the peers'
xGMI reads at a kernel boundary -- and the last arriver on the ticket stores the
sequence number into the flag), then a small persistent grid pulls: its
workgroups spin on their rank's flag, acquire, and stream that rank's block over
its xGMI link with system-coherent loads (``SC0 | SC1``, no stale lines from the
local L2) and plain stores. Few, long-lived workgroups matter: next to the compute
stream's kernels a CU slot is rare, and a one-shot grid of 1024 workgroups took
3-10x its idle time (16 persistent: 1.3x, RCCL's 1.25x); RCCL's channels are
persistent too. A reduce-scatter pulls the four blocks into local staging and
``sum4`` adds them in fp32 in rank order (fixed, no atomics; RCCL's bf16 ring
differs by up to 0.25).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common.device import _as_f32, _global_i32_ptr, pk_bf16
from .shared import _flag_add

SOURCES = kernel_sources(__name__)

WORLD = 4
NT = 256  # threads per workgroup
UNROLL = 8  # 16 B per thread per step
STEP = NT * 4 * UNROLL  # dwords per workgroup per loop step
SYS = 0x11  # sc0 | sc1: system-coherent loads / stores
# MI355X: workgroup w runs on XCD w % 8, each XCD has its own L2; 8 workgroups
# per XCD in case the dispatcher does not spread 8 single waves
FENCE_WGS = 64
# chunks per rank block (256 x 32 KB steps at 50 MB), and the persistent pull
# grid that loops over them: 4 workgroups per rank hold the link rate idle
# (0.87 ms vs RCCL 0.95 at 50 MB) and next to a GEMM loop match RCCL (1.16 vs
# 1.18 ms; 64 workgroups 1.45, the one-shot 1024 2.65 on a high-priority stream)
PER_PEER = 256
PULL_WGS = 16
SUM_WGS = 1024
# per microbatch set: the flag word, then the fence ticket counter (bytes)
FLAG_STRIDE = 128


def _flag_read(addr_i64):
    """The flag's current value: non-RMW monotonic load at system scope (never
    hoisted out of the spin loop, zero atomic RMW serialization on xGMI/MALL)."""
    return fx.Int32(
        _llvm.LoadOp(
            T.i32,
            _global_i32_ptr(addr_i64).llvm_ptr,
            alignment=4,
            ordering=_llvm.AtomicOrdering.monotonic,
            syncscope="",
        ).result
    )


@functools.cache
def compile_fence_publish(*, device_counter: bool = False):
    """Release each XCD's L2 and have the last workgroup publish completion.

    Graphs increment a device counter on every replay. Eager sends pass
    their sequence directly. Both paths use the same system-scope fence.
    """
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    Sequence = fx.Tensor if device_counter else fx.Int32
    name = (
        "pull_collectives_ranks4_device_fence_publish"
        if device_counter
        else "pull_collectives_ranks4_fence_publish"
    )

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(flag: fx.Int64, sequence: Sequence):
        if const_expr(device_counter):
            value = fx.Int32(sequence[0]) + 1
        else:
            value = sequence
        _llvm.FenceOp(_llvm.AtomicOrdering.release, syncscope="")
        if fx.thread_idx.x == 0:
            if _flag_add(flag + 4, 1) == FENCE_WGS - 1:
                _flag_add(flag + 4, -FENCE_WGS)
                dst = bo.create_buffer_resource_from_addr(flag, num_records_bytes=64)
                if const_expr(device_counter):
                    sequence[0] = value
                bo.buffer_store(value, dst, 0, cache_modifier=SYS)

    @flyc.jit
    def launch(flag: fx.Int64, sequence: Sequence, stream: fx.Stream):
        _ = keyed
        kernel(flag, sequence).launch(
            grid=(FENCE_WGS, 1, 1), block=(64, 1, 1), stream=stream
        )

    launch.kernel_name = name
    return launch


@functools.cache
def compile_sum4():
    """The reduce-scatter's second step after the pull into staging: out =
    bf16(sum in fp32, rank order 0..3, of the four local bf16 blocks)."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    @flyc.kernel(name="pull_collectives_ranks4_sum4", known_block_size=[NT, 1, 1])
    def kernel(
        arg_out: fx.Int64,
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        i64_block: fx.Int64,  # bytes per block (bf16, multiple of 16)
    ):
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        srcs = [
            bo.create_buffer_resource_from_addr(a, num_records_bytes=i64_block)
            for a in (arg_s0, arg_s1, arg_s2, arg_s3)
        ]
        out = bo.create_buffer_resource_from_addr(arg_out, num_records_bytes=i64_block)
        n_dw = fx.Int32(i64_block // 4)
        per_block = (n_dw + (SUM_WGS - 1)) // SUM_WGS
        per_block = (per_block + (STEP - 1)) // STEP * STEP
        start = bid * per_block
        end = start + per_block
        off = start + tx * 4
        while off < end:
            words = []
            for u in range_constexpr(UNROLL):
                o = off + u * NT * 4
                words.append(
                    [
                        Vec(
                            bo.buffer_load(
                                srcs[r],
                                o,
                                vec_width=4,
                                dtype=fx.Int32,
                                mask=o < n_dw,
                            )
                        )
                        for r in range_constexpr(WORLD)
                    ]
                )
            for u in range_constexpr(UNROLL):
                o = off + u * NT * 4
                packed = []
                for i in range_constexpr(4):
                    lo = fx.Float32(0.0)
                    hi = fx.Float32(0.0)
                    for r in range_constexpr(WORLD):
                        w = fx.Int32(words[u][r][i])
                        lo = lo + _as_f32(w << 16)
                        hi = hi + _as_f32(w & fx.Int32(-65536))
                    packed.append(pk_bf16(lo, hi))
                bo.buffer_store(
                    Vec.from_elements(packed, fx.Int32), out, o, mask=o < n_dw
                )
            off = off + STEP

    @flyc.jit
    def launch(
        arg_out: fx.Int64,
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        i64_block: fx.Int64,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(arg_out, arg_s0, arg_s1, arg_s2, arg_s3, i64_block).launch(
            grid=(SUM_WGS, 1, 1), block=(NT, 1, 1), stream=stream
        )

    launch.kernel_name = "pull_collectives_ranks4_sum4"
    return launch
