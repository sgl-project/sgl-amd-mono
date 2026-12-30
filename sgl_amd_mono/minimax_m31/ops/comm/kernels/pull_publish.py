# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Stage four or six expert fields and publish their completed IPC slot in one launch."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from .pull import SYS
from .shared import _flag_add

SOURCES = kernel_sources(__name__)

NT = 256
WGS = 64
UNROLL = 8
STEP = NT * 4 * UNROLL


def _field(bid, ends, values):
    """The boundaries are runtime values. The number of fields is static."""
    value = values[len(ends)]
    for i in reversed(range(len(ends))):
        value = (bid < ends[i]).select(values[i], value)
    return value


@cache
def compile_stage_publish(fields: int):
    assert fields in (4, 6)
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    name = f"stage{fields}_publish_leader_ranks4_wg{WGS}"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_s4: fx.Int64,
        arg_s5: fx.Int64,
        off0: fx.Int64,
        off1: fx.Int64,
        off2: fx.Int64,
        off3: fx.Int64,
        off4: fx.Int64,
        off5: fx.Int64,
        n0: fx.Int32,
        n1: fx.Int32,
        n2: fx.Int32,
        n3: fx.Int32,
        n4: fx.Int32,
        n5: fx.Int32,
        b1: fx.Int32,
        b2: fx.Int32,
        b3: fx.Int32,
        b4: fx.Int32,
        b5: fx.Int32,
        pool: fx.Int64,
        stride: fx.Int64,
        counter: fx.Tensor,
        flag: fx.Int64,
    ):
        tx, bid = fx.thread_idx.x, fx.block_idx.x
        seq = fx.Int32(counter[0])
        ends = (b1, b2, b3, b4, b5)[: fields - 1]
        src_addr = _field(bid, ends, (arg_s0, arg_s1, arg_s2, arg_s3, arg_s4, arg_s5))
        field_off = _field(bid, ends, (off0, off1, off2, off3, off4, off5))
        nbytes = _field(bid, ends, (n0, n1, n2, n3, n4, n5))
        first = _field(bid, ends, (fx.Int32(0), *ends))
        n_wg = _field(bid, ends, (*ends, fx.Int32(WGS))) - first
        src = bo.create_buffer_resource_from_addr(src_addr, num_records_bytes=nbytes)
        dst = bo.create_buffer_resource_from_addr(
            pool + fx.Int64(seq & 1) * stride + field_off, num_records_bytes=nbytes
        )
        off = (bid - first) * STEP + tx * 4
        while off < nbytes // 4:
            vals = []
            for u in range_constexpr(UNROLL):
                o = off + u * NT * 4
                vals.append(
                    Vec(
                        bo.buffer_load(
                            src, o, vec_width=4, dtype=fx.Int32, mask=o < nbytes // 4
                        )
                    )
                )
            for u in range_constexpr(UNROLL):
                o = off + u * NT * 4
                bo.buffer_store(vals[u], dst, o, mask=o < nbytes // 4)
            off = off + n_wg * STEP
        # gfx950 counts stores in vmcnt. All waves retire their writes before
        # lane 0 releases this workgroup's XCD and contributes its ticket.
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        if tx == 0:
            _llvm.FenceOp(_llvm.AtomicOrdering.release, syncscope="")
            ticket = _flag_add(flag + 4, 1)
            if ticket == WGS - 1:
                _flag_add(flag + 4, -WGS)
                fr = bo.create_buffer_resource_from_addr(flag, num_records_bytes=64)
                counter[0] = seq + 1
                bo.buffer_store(seq + 1, fr, 0, cache_modifier=SYS)

    @flyc.jit
    def launch_stage(
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_s4: fx.Int64,
        arg_s5: fx.Int64,
        off0: fx.Int64,
        off1: fx.Int64,
        off2: fx.Int64,
        off3: fx.Int64,
        off4: fx.Int64,
        off5: fx.Int64,
        n0: fx.Int32,
        n1: fx.Int32,
        n2: fx.Int32,
        n3: fx.Int32,
        n4: fx.Int32,
        n5: fx.Int32,
        b1: fx.Int32,
        b2: fx.Int32,
        b3: fx.Int32,
        b4: fx.Int32,
        b5: fx.Int32,
        pool: fx.Int64,
        stride: fx.Int64,
        counter: fx.Tensor,
        flag: fx.Int64,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_s0,
            arg_s1,
            arg_s2,
            arg_s3,
            arg_s4,
            arg_s5,
            off0,
            off1,
            off2,
            off3,
            off4,
            off5,
            n0,
            n1,
            n2,
            n3,
            n4,
            n5,
            b1,
            b2,
            b3,
            b4,
            b5,
            pool,
            stride,
            counter,
            flag,
        ).launch(grid=(WGS, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_stage.kernel_name = name
    return launch_stage
