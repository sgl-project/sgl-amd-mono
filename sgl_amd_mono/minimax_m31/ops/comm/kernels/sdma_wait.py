# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/collectives/pull_collectives_ranks4/pull_unpack_q2048_shuffled.py
"""Single-wave FlyDSL 3-peer 64-bit flag wait replacing 3 sequential hipStreamWaitValue64 CP packets."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import peers as ipc
from .shared import _load_u64_sys

SOURCES = kernel_sources(__name__)


@functools.cache
def compile_wait3_u64_gte():
    """1-wave (64-thread) kernel: lanes 0, 1, 2 spin on f0, f1, f2 >= seq (non-RMW system load) + acquire fence."""
    keyed = key_tuple(locals(), SOURCES)

    @flyc.kernel(name="sdma_wait3_u64_gte", known_block_size=[64, 1, 1])
    def kernel(
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        i64_seq: fx.Int64,
        arg_guard: fx.Int64,
    ):
        lane = fx.thread_idx.x
        if lane < 3:
            fa = (lane == 0).select(arg_f0, (lane == 1).select(arg_f1, arg_f2))
            ipc.wait_until(arg_guard, fa, _load_u64_sys, i64_seq)
        _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="")

    @flyc.jit
    def launch_wait3_u64_gte(
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        i64_seq: fx.Int64,
        arg_guard: fx.Int64,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(arg_f0, arg_f1, arg_f2, i64_seq, arg_guard).launch(
            grid=(1, 1, 1),
            block=(64, 1, 1),
            stream=stream,
        )

    return launch_wait3_u64_gte
