# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/collectives/pull_collectives_ranks4/device_sequence.py
"""The QKV all-to-all of single-lane sequence-parallel prefill: publish this rank's slabs, then pull the three peers'.

``qkv`` has already written this rank's own [rows, 2560] BF16 slab into ``out`` and each peer's slab into this rank's
IPC pool. In one launch, all 64 workgroups release the XCD caches and take a ticket, and the last one publishes
``i32_seq`` to this rank's flag. Then 20 workgroups per remote peer wait for that peer's flag, acquire, and copy its
slab into ``out``."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import peers as ipc
from .pull import FENCE_WGS, NT, SYS, _flag_read
from .shared import _flag_add, sel4

SOURCES = kernel_sources(__name__)

UNROLL = 4
STEP = NT * 4 * UNROLL  # 4096 dwords = 16 KiB per WG step
PULL_PER_PEER = 20  # 3 remote peers x 20 WGs = 60 WGs <= FENCE_WGS (64)
PULL_ACTIVE = 3 * PULL_PER_PEER


def compile_fence_pull_a2a_3peers():
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    name = f"m31_fence_pull_a2a_3peers_w{PULL_ACTIVE}"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_dst: fx.Int64,
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        arg_f3: fx.Int64,
        i64_block: fx.Int64,
        i64_slot_off: fx.Int64,
        i32_seq: fx.Int32,
        i32_me: fx.Int32,
    ):
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        # 1. Release producer writes on all XCDs and publish i32_seq on last ticket.
        _llvm.FenceOp(_llvm.AtomicOrdering.release, syncscope="")
        own_flag = sel4(i32_me, arg_f0, arg_f1, arg_f2, arg_f3)
        if tx == 0:
            ticket = _flag_add(own_flag + 4, 1)
            if ticket == FENCE_WGS - 1:
                _flag_add(own_flag + 4, -FENCE_WGS)
                fr = bo.create_buffer_resource_from_addr(own_flag, num_records_bytes=64)
                bo.buffer_store(i32_seq, fr, 0, cache_modifier=SYS)
        # 2. 60 WGs pull only the 3 remote peers (20 WGs per peer).
        if bid < PULL_ACTIVE:
            k = bid % 3
            pb0 = bid // 3
            p = (k < i32_me).select(k, k + 1)
            if tx == 0:
                fa = sel4(p, arg_f0, arg_f1, arg_f2, arg_f3)
                ipc.wait_until(
                    sel4(i32_me, arg_f0, arg_f1, arg_f2, arg_f3) + fx.Int64(16),
                    fa,
                    _flag_read,
                    i32_seq,
                )
            fx.gpu.barrier()
            _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")
            src_addr = (
                sel4(p, arg_s0, arg_s1, arg_s2, arg_s3)
                + i64_slot_off
                + fx.Int64(i32_me) * i64_block
            )
            dst_addr = arg_dst + fx.Int64(p) * i64_block
            src = bo.create_buffer_resource_from_addr(
                src_addr, num_records_bytes=i64_block
            )
            dst = bo.create_buffer_resource_from_addr(
                dst_addr, num_records_bytes=i64_block
            )
            n_dw = fx.Int32(i64_block // 4)
            off = pb0 * STEP + tx * 4
            while off < n_dw:
                vals = []
                for u in range_constexpr(UNROLL):
                    o = off + u * NT * 4
                    vals.append(
                        Vec(
                            bo.buffer_load(
                                src,
                                o,
                                vec_width=4,
                                dtype=fx.Int32,
                                mask=o < n_dw,
                                cache_modifier=SYS,
                            )
                        )
                    )
                for u in range_constexpr(UNROLL):
                    o = off + u * NT * 4
                    bo.buffer_store(vals[u], dst, o, mask=o < n_dw)
                off = off + PULL_PER_PEER * STEP

    @flyc.jit
    def launch_fence_pull_a2a_3peers(
        arg_dst: fx.Int64,
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        arg_f3: fx.Int64,
        i64_block: fx.Int64,
        i64_slot_off: fx.Int64,
        i32_seq: fx.Int32,
        i32_me: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_dst,
            arg_s0,
            arg_s1,
            arg_s2,
            arg_s3,
            arg_f0,
            arg_f1,
            arg_f2,
            arg_f3,
            i64_block,
            i64_slot_off,
            i32_seq,
            i32_me,
        ).launch(grid=(FENCE_WGS, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_fence_pull_a2a_3peers.kernel_name = name
    return launch_fence_pull_a2a_3peers
