# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The concat projection gathered from four BF16 column shards, for eager steps."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from . import launch
from .launch import exchange, run_compiled
from .stages import device as dev
from .stages.device import _gptr

SOURCES = kernel_sources(__name__)


# Gather four bf16 column shards into [rows,6144], with batched epoch handshakes.

LINE = 32
GROUPS = 256
DATA_OFF = LINE * GROUPS * 4
ROW_BYTES = 1536 * 2
SYS = 0x11


def _flag_store(addr, v):
    """An atomic exchange at system scope (write-through)."""
    _llvm.AtomicRMWOp(
        _llvm.AtomicBinOp.xchg,
        _gptr(addr).llvm_ptr,
        fx.Int32(v).ir_value(),
        _llvm.AtomicOrdering.release,
        syncscope="",
        alignment=4,
    )


def _flag_read(addr):
    """An atomic add of 0 at system scope (a spin on it is never hoisted)."""
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.add,
            _gptr(addr).llvm_ptr,
            fx.Int32(0).ir_value(),
            _llvm.AtomicOrdering.acquire,
            syncscope="",
            alignment=4,
        ).result
    )


def _spin(mine, a, e):
    def load():
        return _flag_read(a)

    def pending(value):
        # Epoch differences stay signed so wraparound is well defined.
        return (value - e) < 0

    dev.wait(mine + fx.Int64(16), load, pending)


@functools.cache
def compile_reduce_gather(rpw, split):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    R = rpw
    name = f"bf16_reduce_gather_ranks4_n6144_c1536_r{R}_sk{split}_sc1"

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        partials: fx.Tensor,
        b0: fx.Int64,
        b1: fx.Int64,
        b2: fx.Int64,
        b3: fx.Int64,
        counts: fx.Int64,
        out: fx.Tensor,
        rows: fx.Int32,
        me: fx.Int32,
        slot: fx.Int32,
        slot_bytes: fx.Int64,
    ):
        tx, g = fx.thread_idx.x, fx.block_idx.x
        bs = (b0, b1, b2, b3)
        mine = (me == 0).select(b0, (me == 1).select(b1, (me == 2).select(b2, b3)))
        cr = bo.create_buffer_resource_from_addr(counts, num_records_bytes=GROUPS * 4)
        epoch = (
            fx.Int32(
                bo.buffer_load(cr, g, vec_width=1, dtype=fx.Int32, cache_modifier=0x10)
            )
            + 1
        )
        # Each group owns the same rows on every rank. Finish the local
        # fixed-order fp32 slab sum into uncached staging before publication.
        pr = bo.create_buffer_resource(
            partials, num_records_bytes=fx.Int64(rows) * (1536 * split * 4)
        )
        for r in range(fx.Int32(0), fx.Int32(R), fx.Int32(1)):
            row = g * R + r
            live = (row < rows) & (tx < 192)
            sums = [fx.Float32(0.0) for _ in range_constexpr(8)]
            for slab in range_constexpr(split):
                a = Vec(
                    bo.buffer_load(
                        pr,
                        (slab * rows + row) * 1536 + tx * 8,
                        vec_width=4,
                        dtype=fx.Float32,
                        mask=live,
                    )
                )
                b = Vec(
                    bo.buffer_load(
                        pr,
                        (slab * rows + row) * 1536 + tx * 8 + 4,
                        vec_width=4,
                        dtype=fx.Float32,
                        mask=live,
                    )
                )
                sums = [
                    sums[j] + fx.Float32(a[j] if j < 4 else b[j - 4])
                    for j in range_constexpr(8)
                ]
            packed = [
                fx.Int32(
                    fx.rocdl.cvt_pk_bf16_f32(
                        fx.as_ir_value(sums[2 * j]), fx.as_ir_value(sums[2 * j + 1])
                    )
                )
                for j in range_constexpr(4)
            ]
            sr = bo.create_buffer_resource_from_addr(
                mine
                + DATA_OFF
                + fx.Int64(slot) * slot_bytes
                + fx.Int64(row) * ROW_BYTES,
                num_records_bytes=ROW_BYTES,
            )
            bo.buffer_store(Vec.from_elements(packed, fx.Int32), sr, tx * 4, mask=live)
        # A flag cannot pass any wave's data stores. The allocation is uncached,
        # so draining every wave plus a workgroup barrier publishes all rows.
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        if tx < 3:
            peer = (me + tx + 1) % 4
            ptr = (peer == 0).select(
                b0, (peer == 1).select(b1, (peer == 2).select(b2, b3))
            )
            _flag_store(ptr + fx.Int64((g * LINE + me) * 4), epoch)
            _spin(mine, mine + fx.Int64((g * LINE + peer) * 4), epoch)
        fx.gpu.barrier()
        dst = bo.create_buffer_resource(
            out, num_records_bytes=fx.Int64(rows) * (6144 * 2)
        )
        for r in range(fx.Int32(0), fx.Int32(R), fx.Int32(1)):
            row = g * R + r
            live = (row < rows) & (tx < 192)
            vals = []
            for src in range_constexpr(4):
                rr = bo.create_buffer_resource_from_addr(
                    bs[src]
                    + DATA_OFF
                    + fx.Int64(slot) * slot_bytes
                    + fx.Int64(row) * ROW_BYTES,
                    num_records_bytes=ROW_BYTES,
                )
                vals.append(
                    Vec(
                        bo.buffer_load(
                            rr,
                            tx * 4,
                            vec_width=4,
                            dtype=fx.Int32,
                            mask=live,
                            cache_modifier=SYS,
                        )
                    )
                )
            for src in range_constexpr(4):
                bo.buffer_store(
                    vals[src], dst, row * 3072 + src * 768 + tx * 4, mask=live
                )
        bo.buffer_store(epoch, cr, g, mask=tx == 0, cache_modifier=0x10)

    @flyc.jit
    def launch_bf16_reduce_gather_n6144_c1536(
        partials: fx.Tensor,
        b0: fx.Int64,
        b1: fx.Int64,
        b2: fx.Int64,
        b3: fx.Int64,
        counts: fx.Int64,
        out: fx.Tensor,
        rows: fx.Int32,
        me: fx.Int32,
        slot: fx.Int32,
        slot_bytes: fx.Int64,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            partials, b0, b1, b2, b3, counts, out, rows, me, slot, slot_bytes
        ).launch(
            grid=(fx.Int64((rows + R - 1) // R), 1, 1), block=(256, 1, 1), stream=stream
        )

    launch_bf16_reduce_gather_n6144_c1536.kernel_name = name
    return launch_bf16_reduce_gather_n6144_c1536


# Eager four-rank N-shard projection with a two-slot peer gather.


class ConcatLinearComm:
    def __init__(self, linear, rank, group):
        from .concat_linear import MAX_ROWS, OUT

        self.linear, self.rank, self.group = linear, rank, group
        self.device = linear._packed.device
        self.slot_bytes = MAX_ROWS * OUT * 2
        ptr, handle = launch.allocate_shared_buffer_and_handle(
            DATA_OFF + 2 * self.slot_bytes
        )
        every = exchange(handle, rank, group)
        self.bufs = [
            ptr if r == rank else launch.open_mem_handle(every[r]) for r in range(4)
        ]
        launch.prepare(rank, self.bufs, self.device, 16)
        self.counts = torch.zeros(256, dtype=torch.int32, device=self.device)
        self.call = 0
        torch.cuda.synchronize()
        dist.barrier(group=group)

    def blocker(self, taps, out=None):
        if reason := self.linear.blocker(taps):
            return reason
        if out is not None:
            from .concat_linear import HIDDEN, _check_output

            if reason := _check_output(taps, out, HIDDEN):
                return reason
        if torch.cuda.is_current_stream_capturing():
            return (
                "concat gather rotates peer buffers on the host and requires eager mode"
            )
        return None

    def __call__(self, taps, out=None):
        from .concat_linear import MAX_ROWS

        if reason := self.blocker(taps, out):
            raise ValueError(reason)
        if out is None:
            out = taps[0].new_empty(taps[0].shape)
        rows = out.size(0)
        if 0 < rows <= MAX_ROWS:
            self._gather(taps, out)
            return out
        for start in range(0, rows, MAX_ROWS):
            part = slice(start, start + MAX_ROWS)
            self._gather([x[part] for x in taps], out[part])
        return out

    def _gather(self, taps, out):
        from sgl_amd_mono.common.operators import lookup

        from .concat_linear import SCHEDULE

        rows = out.shape[0]
        tile = lookup(SCHEDULE, rows).config
        partials = self.linear._partials(tile, taps)
        slot = self.call % 2
        self.call += 1
        # One counter per workgroup, with at most 256 concurrent row groups.
        rpw = 1 << ((rows - 1) // 256).bit_length()
        run_compiled(
            compile_reduce_gather(rpw, tile.splits),
            partials,
            *self.bufs,
            self.counts.data_ptr(),
            out,
            rows,
            self.rank,
            slot,
            self.slot_bytes,
            torch.cuda.current_stream(),
        )

    def warm_up(self):
        from .concat_linear import HIDDEN, MAX_ROWS, TAPS

        tap = torch.zeros((MAX_ROWS, HIDDEN), dtype=torch.bfloat16, device=self.device)
        for rows in (8, 256, 512, 1024, MAX_ROWS):
            self([tap[:rows]] * TAPS)

    def close(self):
        launch.release(self.rank, self.group, self.device, self.bufs)


def prepare(linear, rank, group):
    """Gather four BF16 projection shards in rank order, eager only.

    Use the same FP32 partial sums and final rounding as concat_linear.
    The gather keeps every bit: test_minimax_m31_concat_gather.py is exact."""

    if dist.get_world_size(group) != 4 or dist.get_rank(group) != rank:
        return "concat gather requires four ranks and the group-local rank"
    return ConcatLinearComm(linear, rank, group)
