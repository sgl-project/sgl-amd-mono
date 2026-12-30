# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/collectives/pull_collectives_ranks4/host.py
#   amd_kernels/collectives/pull_collectives_ranks4/device_sequence.py
#   amd_kernels/collectives/pull_collectives_ranks4/byte_stage.py
#   amd_kernels/collectives/pull_collectives_ranks4/pull_bounded.py
#   amd_kernels/collectives/pull_collectives_ranks4/sum4_add_rmsnorm_mxfp8.py
#   amd_kernels/collectives/pull_collectives_ranks4/slots4_stage_pull_unroll4.py
#   amd_kernels/collectives/pull_collectives_ranks4/slots4_stage_rows.py
#   amd_kernels/collectives/pull_collectives_ranks4/pull_unpack_q2048_shuffled.py
#   amd_kernels/collectives/seq_parallel_handoffs_h6144_q2048_ranks4/mxfp8_pack_q2048.py
"""Prefill rows exchanged between ranks by shader pulls and SDMA copies."""

import functools
import logging
import math
import struct
from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from .. import launch
from ..launch import PRELOAD_HINTS, run_compiled
from ..warm_up import launcher
from . import device as dev
from . import pull
from .add import _block_sum8
from .device import (
    TINY,
    _amax_bf16,
    _codes,
    _cvt_pk_fp8,
    _e8m0,
    _e8m0_bf16,
    _f32,
    _global_i32_ptr,
    _quant_bf16,
    _raw,
    _scale_off,
    _set_fp16_ovfl,
    bf16x8,
    max_dpp,
    maxnum,
    minnum,
    pk_bf16,
    rsqrt_rn,
    seq_sum_sq,
    wave_sum_lane63,
)
from .mxfp8_gemm import _quad_max, compile_mxfp8_gemm_4w
from .pull import (
    FENCE_WGS,
    PER_PEER,
    PULL_WGS,
    SYS,
    _flag_add,
    _flag_load,
    _load_u64_sys,
    sel4,
)

SOURCES = kernel_sources(__name__)


# The pools and the phase slots the pull collectives read (``pull.py``).
#
# ``Pools`` is created once per rank (a collective: every rank of the group calls
# it): a data pool of ``sets x 2`` slots in coarse-grained device memory, mapped on
# the peers by IPC, and a flag word per set in uncached memory. A set belongs to a
# DBO microbatch (its collectives are issued on its own comm stream hand-offs, so
# each set keeps its own sequence); without DBO only set 0 is used.
#
# A phase takes one slot (alternating, ``Collectives``): its collectives copy their
# inputs into the slot, publish, wait for the peers and pull. Two slots per set
# suffice: a rank writes slot ``k`` for phase ``c + 2`` only after its phase
# ``c + 1`` completed, i.e. after every peer published phase ``c + 1``, which a peer
# does after its own pull of phase ``c`` (the previous use of slot ``k``) finished.

logger = logging.getLogger(__name__)
SLOTS = 2
_ALIGN = 256


class Pools:
    """One rank's pools and flags, with the peers' mapped. ``slot_bytes`` is the
    largest phase (the inputs of its collectives, 256 B aligned each)."""

    def __init__(
        self,
        rank: int,
        world: int,
        group,
        device: torch.device,
        slot_bytes: int,
        sets: int = 2,
    ):
        assert world == WORLD, world
        self.rank, self.world, self.device = rank, world, device
        self.group = group
        self.sets, self.slot_bytes = sets, slot_bytes
        nbytes = sets * SLOTS * slot_bytes
        ptr, handle, self.pool = launch.allocate_pool(nbytes, device)
        flag_ptr, flag_handle = launch.allocate_shared_buffer_and_handle(
            max(_ALIGN, sets * FLAG_STRIDE)
        )
        peers = launch.exchange((handle, flag_handle), rank, group)
        self.pool_ptrs = [
            ptr if r == rank else launch.open_pool(h, device)
            for r, (h, _) in enumerate(peers)
        ]
        self.flag_ptrs = [
            flag_ptr if r == rank else launch.open_mem_handle(h)
            for r, (_, h) in enumerate(peers)
        ]
        # per set: the sequence (the flag's next value) and the phase count
        self.seq = [0] * sets
        self.phase = [0] * sets
        self.fence_publish = pull.compile_fence_publish()
        # The allocator zeroed and synchronized the uncached flags and tickets
        # before publishing the IPC handle. Each guard starts 16 bytes later.
        for s in range(sets):
            launch.prepare(rank, self.flag_ptrs, device, s * FLAG_STRIDE + 16)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        logger.info(
            "pull_collectives_ranks4: %d sets x %d slots x %.0f MB pools",
            sets,
            SLOTS,
            slot_bytes / 2**20,
        )

    def close(self):
        self.pool = None
        launch.release(
            self.rank, self.group, self.device, self.pool_ptrs, self.flag_ptrs
        )

    def slot(self, set_id: int) -> tuple[int, int]:
        """Begin a phase of ``set_id``: (byte offset of its slot in every pool,
        the set's flag offset)."""
        k = self.phase[set_id] % SLOTS
        self.phase[set_id] += 1
        return (set_id * SLOTS + k) * self.slot_bytes, FLAG_STRIDE * set_id

    def next_seq(self, set_id: int) -> int:
        self.seq[set_id] += 1
        return self.seq[set_id]


class Collectives:
    """One phase in the next slot of ``set_id`` (the unpacking all-to-all of
    ``pull_unpack_q2048_shuffled`` reads it). Created before the compute that
    produces the phase's inputs: ``alloc`` hands the producers views of the slot,
    which the collective then reads in place; other inputs are copied in
    (``_stage``). Bound to the comm stream when the phase runs (``bind``)."""

    def __init__(self, pools: Pools, set_id: int):
        self.p = pools
        self.set_id = set_id
        self.base, self.flag_off = pools.slot(set_id)
        self.off = 0
        self.stream: torch.cuda.Stream | None = None

    def bind(self, stream: torch.cuda.Stream) -> "Collectives":
        self.stream = stream
        return self

    def alloc(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor | None:
        """A ``shape`` tensor of ``dtype`` in the slot for a producer to write
        (the collective it feeds reads it in place); None when it does not fit."""
        n = math.prod(shape) * dtype.itemsize
        off = self._take(n)
        if off is None:
            return None
        return self.p.pool[off : off + n].view(dtype).view(shape)

    def _take(self, nbytes: int) -> int | None:
        """Reserve ``nbytes`` of the slot (256 B aligned); None when it does not fit."""
        off = (self.off + _ALIGN - 1) // _ALIGN * _ALIGN
        if off + nbytes > self.p.slot_bytes:
            return None
        self.off = off + nbytes
        return self.base + off

    def _stage(self, x: torch.Tensor) -> int | None:
        """``x``'s byte offset in every pool: where it is when ``alloc`` placed it
        (the same offset on every rank: the producers allocate in one order),
        else after a copy into the slot; None when it does not fit."""
        n = x.numel() * x.element_size()
        start = self.p.pool.data_ptr() + self.base
        if start <= x.data_ptr() < start + self.p.slot_bytes:
            assert x.data_ptr() + n <= start + self.p.slot_bytes
            return x.data_ptr() - self.p.pool.data_ptr()
        off = self._take(n)
        if off is None:
            return None
        dst = self.p.pool[off : off + n].view(x.dtype).view(x.shape)
        dst.copy_(x)
        return off

    def _publish_wait(self) -> None:
        """Fence + publish this rank's slot; the pull that follows waits for the
        peers' flags itself."""
        p = self.p
        self.seq = p.next_seq(self.set_id)
        me_flag = p.flag_ptrs[p.rank] + self.flag_off
        run_compiled(p.fence_publish, me_flag, self.seq, self.stream)


# QKV projection of a full sequence-parallel row, written straight to the four ranks' slabs.
#
# C[p] [M, 2560] = A [M, 6144] @ W[2560 p : 2560 (p + 1), 6144]^T for p = 0..3, in one persistent four-wave launch
# (N = 10240 = 40 x 256 tiles, a multiple of both 256 and 2560). Each slab has its own pointer: this rank's is its
# receive slot, a peer's is the SDMA send buffer or the IPC pool slot, so nothing is staged. Exchanging the 31.5 MB of
# QKV output replaces gathering 38.9 MB of input codes. The BF16 output has the gathered path's bits.

WORLD = 4
PEER_N = 2560
FULL_N = WORLD * PEER_N
QKV_K = 6144


@functools.cache
def _qkv_launcher(tiles: tuple, store_nt: bool, grid_max: int):
    return compile_mxfp8_gemm_4w(
        K=QKV_K, peer_cols=PEER_N, store_nt=store_nt, tiles=tiles, grid_max=grid_max
    )


def _plan(m: int):
    parents = ((m + 255) // 256) * (FULL_N // 256)
    r = parents % 256
    if parents > 256 and 0 < r <= 128:
        tail = (2, 2) if r <= 64 else (2, 4)
        tail_split = (256 // (64 * tail[0])) * (256 // (64 * tail[1]))
        n_tail = ((r + 7) // 8) * 8 * tail_split
        return [((4, 4), 0, parents - r), (tail, parents - r, n_tail)]
    return [((4, 4), 0, parents)]


def mxfp8_qkv_full_peer_slab(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_full: torch.Tensor,
    weight_scale_full: torch.Tensor,
    c_ptrs: list[int],
    *,
    store_nt: bool = True,
    plain_grid: bool = False,
):
    """Run [M, 6144] @ [10240, 6144]^T -> four independent [M, 2560] BF16 peer slabs at c_ptrs[0..3]."""
    m, k = activation.shape
    assert k == QKV_K and weight_full.shape == (FULL_N, QKV_K) and len(c_ptrs) == WORLD
    i8 = lambda t: t.view(torch.int8).view(-1)
    u8 = lambda t: t.view(torch.uint8).view(-1)
    stream = torch.cuda.current_stream(activation.device)
    grid_max = 32768 if plain_grid else 256
    for tiles, tile_off, n_work in _plan(m):
        run_compiled(
            _qkv_launcher(tiles, store_nt, grid_max),
            i8(activation),
            i8(weight_full),
            int(c_ptrs[0]),
            int(c_ptrs[1]),
            int(c_ptrs[2]),
            int(c_ptrs[3]),
            u8(activation_scale),
            u8(weight_scale_full),
            m,
            tile_off,
            n_work,
            stream,
        )


def warmup_qkv_peer_slab(device: torch.device):
    """Compile all 4-wave peer-slab tile variants (4x4, 2x4, 2x2) for both persistent & plain grids."""
    a = torch.zeros((256, QKV_K), dtype=torch.float8_e4m3fn, device=device)
    as_ = torch.full((256, QKV_K // 32), 127, dtype=torch.uint8, device=device)
    w = torch.zeros((FULL_N, QKV_K), dtype=torch.float8_e4m3fn, device=device)
    ws = torch.full((FULL_N, QKV_K // 32), 127, dtype=torch.uint8, device=device)
    c = torch.empty((WORLD, 256, PEER_N), dtype=torch.bfloat16, device=device)
    ptrs = [c[p].data_ptr() for p in range(WORLD)]
    i8 = lambda t: t.view(torch.int8).view(-1)
    u8 = lambda t: t.view(torch.uint8).view(-1)
    stream = torch.cuda.current_stream(device)
    for gm in (256, 32768):
        for tiles in ((4, 4), (2, 4), (2, 2)):
            run_compiled(
                _qkv_launcher(tiles, True, gm),
                i8(a),
                i8(w),
                *ptrs,
                u8(as_),
                u8(ws),
                256,
                0,
                8,
                stream,
            )
    torch.cuda.synchronize(device)


# The QKV all-to-all of single-lane sequence-parallel prefill: publish this rank's slabs, then pull the three peers'.
#
# ``qkv`` has already written this rank's own [rows, 2560] BF16 slab into ``out`` and each peer's slab into this rank's
# IPC pool. In one launch, all 64 workgroups release the XCD caches and take a ticket, and the last one publishes
# ``i32_seq`` to this rank's flag. Then 20 workgroups per remote peer wait for that peer's flag, acquire, and copy its
# slab into ``out``.

UNROLL4 = 4

NT = 256  # 4 waves of 64; 256 * 8 = 2048 elems/piece -> 3 pieces/row
STEP4 = NT * 4 * UNROLL4  # 4096 dwords = 16 KiB per WG step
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
                dev.wait_until(
                    sel4(i32_me, arg_f0, arg_f1, arg_f2, arg_f3) + fx.Int64(16),
                    fa,
                    _flag_load,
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
            off = pb0 * STEP4 + tx * 4
            while off < n_dw:
                vals = []
                for u in range_constexpr(UNROLL4):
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
                for u in range_constexpr(UNROLL4):
                    o = off + u * NT * 4
                    bo.buffer_store(vals[u], dst, o, mask=o < n_dw)
                off = off + PULL_PER_PEER * STEP4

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


# 16-byte-aligned input staging into alternating IPC slots.

WGS = 256


@functools.cache
def compile_byte_stage():
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    @flyc.kernel(name="byte_stage_aligned16_ranks4", known_block_size=[NT, 1, 1])
    def kernel(
        arg_x: fx.Int64,
        arg_pool: fx.Int64,
        counter: fx.Tensor,
        i64_stride: fx.Int64,
        i32_bytes: fx.Int32,
    ):
        dst = bo.create_buffer_resource_from_addr(
            arg_pool + fx.Int64(fx.Int32(counter[0]) & 1) * i64_stride,
            num_records_bytes=i32_bytes,
        )
        src = bo.create_buffer_resource_from_addr(arg_x, num_records_bytes=i32_bytes)
        off = fx.block_idx.x * NT * 4 + fx.thread_idx.x * 4
        while off < i32_bytes // 4:
            val = Vec(bo.buffer_load(src, off, vec_width=4, dtype=fx.Int32))
            bo.buffer_store(val, dst, off)
            off = off + WGS * NT * 4

    @flyc.jit
    def launch_byte_stage_aligned16_ranks4(
        arg_x: fx.Int64,
        arg_pool: fx.Int64,
        counter: fx.Tensor,
        i64_stride: fx.Int64,
        i32_bytes: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(arg_x, arg_pool, counter, i64_stride, i32_bytes).launch(
            grid=(WGS, 1, 1), block=(NT, 1, 1), stream=stream
        )

    launch_byte_stage_aligned16_ranks4.kernel_name = "byte_stage_aligned16_ranks4"
    return launch_byte_stage_aligned16_ranks4


# Persistent pull using a device counter for graph replay.
#
# The stage reads counter c and writes slot c%2. The last fence workgroup
# increments the local counter and publishes c+1. The pull reads c+1, waits
# for every source, then reads slot c%2. A rank cannot reuse that slot until
# all peers have completed the intervening pull. One stream per communicator.


def compile_device_pull(pull_wgs: int = PULL_WGS):
    """Pull every peer's field into its block in the rank-ordered result.

    Every workgroup participates in the sequence handshake. Skip empty
    chunks only after the acquire so small fields need no separate kernel.
    """
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert pull_wgs > 0 and pull_wgs % WORLD == 0
    name = f"pull_collectives_ranks4_device_pull_persistent{pull_wgs}"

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
        i64_block: fx.Int64,  # bytes per rank block (multiple of 16)
        i64_src_off: fx.Int64,  # byte offset of the block inside a rank's region
        counter: fx.Tensor,
        i64_stride: fx.Int64,
        i32_me: fx.Int32,
    ):
        i32_seq = fx.Int32(counter[0])
        i64_src_off = i64_src_off + fx.Int64((i32_seq - 1) & 1) * i64_stride
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        p = bid % WORLD
        if (tx == 0) & (p != i32_me):
            fa = sel4(p, arg_f0, arg_f1, arg_f2, arg_f3)
            dev.wait_until(
                sel4(i32_me, arg_f0, arg_f1, arg_f2, arg_f3) + fx.Int64(16),
                fa,
                _flag_load,
                i32_seq,
            )
        fx.gpu.barrier()
        _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")
        src_a = sel4(p, arg_s0, arg_s1, arg_s2, arg_s3) + i64_src_off
        src = bo.create_buffer_resource_from_addr(src_a, num_records_bytes=i64_block)
        dst = bo.create_buffer_resource_from_addr(
            arg_dst + fx.Int64(p) * i64_block, num_records_bytes=i64_block
        )
        n_dw = fx.Int32(i64_block // 4)
        per_block = (n_dw + (PER_PEER - 1)) // PER_PEER
        per_block = (per_block + (STEP - 1)) // STEP * STEP
        pb = bid // WORLD
        while (pb < PER_PEER) & (pb * per_block < n_dw):
            start = pb * per_block
            end = start + per_block
            off = start + tx * 4
            while off < end:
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
                off = off + STEP
            pb = pb + (pull_wgs // WORLD)

    @flyc.jit
    def launch(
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
        i64_src_off: fx.Int64,
        counter: fx.Tensor,
        i64_stride: fx.Int64,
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
            i64_src_off,
            counter,
            i64_stride,
            i32_me,
        ).launch(grid=(pull_wgs, 1, 1), block=(NT, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch


# Pull several fields from every peer in one launch, for sequence-parallel prefill.
#
# One flag wait and one acquire cover all the fields, over a persistent grid of 64 workgroups (16 per
# rank). The expert payload has four or six fields.


@flyc.jit
def _copy_field(src, dst, n_dw, pb0, tx, stride_w, is_local):
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    off = pb0 * STEP4 + tx * 4
    if is_local:
        while off < n_dw:
            vals = []
            for u in range_constexpr(UNROLL4):
                o = off + u * NT * 4
                vals.append(
                    Vec(
                        bo.buffer_load(
                            src,
                            o,
                            vec_width=4,
                            dtype=fx.Int32,
                            mask=o < n_dw,
                            cache_modifier=0,
                        )
                    )
                )
            for u in range_constexpr(UNROLL4):
                o = off + u * NT * 4
                bo.buffer_store(vals[u], dst, o, mask=o < n_dw)
            off = off + stride_w * STEP4
    else:
        while off < n_dw:
            vals = []
            for u in range_constexpr(UNROLL4):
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
            for u in range_constexpr(UNROLL4):
                o = off + u * NT * 4
                bo.buffer_store(vals[u], dst, o, mask=o < n_dw)
            off = off + stride_w * STEP4


@cache
def compile_device_pull_multi(fields: int):
    assert fields in (4, 6)
    pull_wgs = 64
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    stride_w = pull_wgs // WORLD
    name = f"m31_device_pull{fields}_w{pull_wgs}"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_d0: fx.Int64,
        arg_d1: fx.Int64,
        arg_d2: fx.Int64,
        arg_d3: fx.Int64,
        arg_d4: fx.Int64,
        arg_d5: fx.Int64,
        arg_off0: fx.Int64,
        arg_off1: fx.Int64,
        arg_off2: fx.Int64,
        arg_off3: fx.Int64,
        arg_off4: fx.Int64,
        arg_off5: fx.Int64,
        arg_n0: fx.Int64,
        arg_n1: fx.Int64,
        arg_n2: fx.Int64,
        arg_n3: fx.Int64,
        arg_n4: fx.Int64,
        arg_n5: fx.Int64,
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        arg_f3: fx.Int64,
        counter: fx.Tensor,
        i64_stride: fx.Int64,
        i32_me: fx.Int32,
    ):
        i32_seq = fx.Int32(counter[0])
        slot_off = fx.Int64((i32_seq - 1) & 1) * i64_stride
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        p = bid % WORLD
        pb0 = bid // WORLD
        if (tx == 0) & (p != i32_me):
            fa = sel4(p, arg_f0, arg_f1, arg_f2, arg_f3)
            dev.wait_until(
                sel4(i32_me, arg_f0, arg_f1, arg_f2, arg_f3) + fx.Int64(16),
                fa,
                _flag_load,
                i32_seq,
            )
        fx.gpu.barrier()
        _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")
        src_base = sel4(p, arg_s0, arg_s1, arg_s2, arg_s3) + slot_off
        ds = (arg_d0, arg_d1, arg_d2, arg_d3, arg_d4, arg_d5)
        offs = (arg_off0, arg_off1, arg_off2, arg_off3, arg_off4, arg_off5)
        ns = (arg_n0, arg_n1, arg_n2, arg_n3, arg_n4, arg_n5)
        for fi in range_constexpr(fields):
            n_bytes = ns[fi]
            src = bo.create_buffer_resource_from_addr(
                src_base + offs[fi], num_records_bytes=n_bytes
            )
            dst = bo.create_buffer_resource_from_addr(
                ds[fi] + fx.Int64(p) * n_bytes, num_records_bytes=n_bytes
            )
            n_dw = fx.Int32(n_bytes // 4)
            _copy_field(src, dst, n_dw, pb0, tx, stride_w, p == i32_me)

    @flyc.jit
    def launch_pull(
        arg_d0: fx.Int64,
        arg_d1: fx.Int64,
        arg_d2: fx.Int64,
        arg_d3: fx.Int64,
        arg_d4: fx.Int64,
        arg_d5: fx.Int64,
        arg_off0: fx.Int64,
        arg_off1: fx.Int64,
        arg_off2: fx.Int64,
        arg_off3: fx.Int64,
        arg_off4: fx.Int64,
        arg_off5: fx.Int64,
        arg_n0: fx.Int64,
        arg_n1: fx.Int64,
        arg_n2: fx.Int64,
        arg_n3: fx.Int64,
        arg_n4: fx.Int64,
        arg_n5: fx.Int64,
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        arg_f3: fx.Int64,
        counter: fx.Tensor,
        i64_stride: fx.Int64,
        i32_me: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_d0,
            arg_d1,
            arg_d2,
            arg_d3,
            arg_d4,
            arg_d5,
            arg_off0,
            arg_off1,
            arg_off2,
            arg_off3,
            arg_off4,
            arg_off5,
            arg_n0,
            arg_n1,
            arg_n2,
            arg_n3,
            arg_n4,
            arg_n5,
            arg_s0,
            arg_s1,
            arg_s2,
            arg_s3,
            arg_f0,
            arg_f1,
            arg_f2,
            arg_f3,
            counter,
            i64_stride,
            i32_me,
        ).launch(grid=(pull_wgs, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_pull.kernel_name = name
    return launch_pull


# Dense Gemma add/RMSNorm/FP32 MXFP8 quant and chunk-ready all-gather.
#
# Eight-wave arithmetic is the dense tiled norm's at every row count. Code rows
# are row-major; each rank's scale block uses AITER's shuffled layout. Persistent
# stagers write through L2 before taking a chunk ticket. Pullers copy a chunk as
# soon as its ticket completes. Only tickets use atomic arithmetic.
#
# Each communicator owns two staging slots and a device generation. A peer can
# read slot c%2 until call c+1 publishes; call c+2 cannot start before that peer
# completed c. No peer reads the producer's input, only communicator staging.

NW = 8
GATHER_NT = NW * 64
PULLERS = 32  # 8 per source rank
STAGERS = 192
PARTS = 8  # chunks per owner block
FLAG_STRIDE = 128
MAX_PARTS = 32
GATHER_END = MAX_PARTS * FLAG_STRIDE
GATHER_FLAG_BYTES = GATHER_END + FLAG_STRIDE


def compile_norm_gather_h6144(pullers=PULLERS, stagers=STAGERS, parts=PARTS):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert 1 <= parts <= MAX_PARTS
    assert pullers % 4 == 0 and stagers % 8 == 0 and pullers + stagers <= 256
    step = GATHER_NT * 4 * 4
    name = f"gemma_add_rmsnorm_mxfp8_gather_ranks4_h6144_p{pullers}_n{stagers}_c{parts}"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, NW]

    @flyc.kernel(name=name, known_block_size=[GATHER_NT, 1, 1])
    def kernel(
        arg_x: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_p0: fx.Int64,
        arg_p1: fx.Int64,
        arg_p2: fx.Int64,
        arg_p3: fx.Int64,
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        arg_f3: fx.Int64,
        counter: fx.Tensor,
        i64_stride: fx.Int64,
        i64_scale_off: fx.Int64,
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
        i32_sr: fx.Int32,
        i32_eps: fx.Int32,
        i32_me: fx.Int32,
    ):
        tx, bid = fx.thread_idx.x, fx.block_idx.x
        seq = fx.Int32(counter[0]) + 1
        slot = fx.Int64((seq - 1) & 1) * i64_stride
        own = sel4(i32_me, arg_f0, arg_f1, arg_f2, arg_f3)
        if bid >= pullers:
            _set_fp16_ovfl()
            sid = bid - pullers
            lane = tx % 64
            wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            shared = fx.SharedAllocator().allocate(Shared).peek()
            part = shared.part.ptr
            pool = sel4(i32_me, arg_p0, arg_p1, arg_p2, arg_p3) + slot
            qr = bo.create_buffer_resource_from_addr(
                pool, num_records_bytes=fx.Int64(i32_m) * H
            )
            sr = bo.create_buffer_resource_from_addr(
                pool + i64_scale_off, num_records_bytes=fx.Int64(i32_m) * (H // 32)
            )
            wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=H * 2)
            has1 = tx < 256
            offs = [tx * 4, tx * 4 + 2048]
            masks = [None, has1]
            wv = [
                bf16x8(
                    Vec(
                        bo.buffer_load(
                            wr, offs[c], vec_width=4, dtype=fx.Int32, mask=masks[c]
                        )
                    )
                )
                for c in range_constexpr(2)
            ]
            k = fx.Int32(0)
            while k < parts:
                first = (k * (i32_m // 32) // parts) * 32
                last = ((k + 1) * (i32_m // 32) // parts) * 32
                row = first + sid
                while row < last:
                    xr = bo.create_buffer_resource_from_addr(
                        arg_x + fx.Int64(row) * fx.Int64(i32_sx * 2),
                        num_records_bytes=H * 2,
                    )
                    rr = bo.create_buffer_resource_from_addr(
                        arg_r + fx.Int64(row) * fx.Int64(i32_sr * 2),
                        num_records_bytes=H * 2,
                    )
                    resr = bo.create_buffer_resource_from_addr(
                        arg_res + fx.Int64(row) * (H * 2), num_records_bytes=H * 2
                    )
                    xv = [
                        bf16x8(
                            Vec(
                                bo.buffer_load(
                                    xr,
                                    offs[c],
                                    vec_width=4,
                                    dtype=fx.Int32,
                                    mask=masks[c],
                                )
                            )
                        )
                        for c in range_constexpr(2)
                    ]
                    rv = [
                        bf16x8(
                            Vec(
                                bo.buffer_load(
                                    rr,
                                    offs[c],
                                    vec_width=4,
                                    dtype=fx.Int32,
                                    mask=masks[c],
                                )
                            )
                        )
                        for c in range_constexpr(2)
                    ]
                    vals = [
                        [xv[c][i] + rv[c][i] for i in range_constexpr(8)]
                        for c in range_constexpr(2)
                    ]
                    for c in range_constexpr(2):
                        packed = Vec.from_elements(
                            [
                                pk_bf16(vals[c][2 * i], vals[c][2 * i + 1])
                                for i in range_constexpr(4)
                            ],
                            fx.Int32,
                        )
                        bo.buffer_store(packed, resr, offs[c], mask=masks[c])
                    acc = wave_sum_lane63(seq_sum_sq(vals[0] + vals[1]))
                    if lane == 63:
                        part[wave] = acc
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    inv = rsqrt_rn(
                        _block_sum8([part[i] for i in range_constexpr(NW)]),
                        i32_eps.bitcast(fx.Float32),
                    )
                    for c in range_constexpr(2):
                        y = [
                            (vals[c][i] * inv) * (wv[c][i] + fx.Float32(1.0))
                            for i in range_constexpr(8)
                        ]
                        sb, rescale = _e8m0(y)
                        words = _codes(y, rescale)
                        bo.buffer_store(
                            Vec.from_elements(words, fx.Int32),
                            qr,
                            row * (H // 4) + tx * 2 + c * 1024,
                            mask=masks[c],
                            cache_modifier=SYS,
                        )
                        bo.buffer_store(
                            sb.to(fx.Int32).to(fx.Int8),
                            sr,
                            _scale_off(row, tx // 4 + c * 128),
                            mask=((tx % 4) == 0) & ((tx < 256) if c else (tx < 512)),
                            offset_is_bytes=True,
                            cache_modifier=SYS,
                        )
                    # All waves must finish reading the previous row's LDS sums.
                    fx.gpu.barrier()
                    row = row + stagers
                fx.rocdl.s_waitcnt(vmcnt=0)
                fx.gpu.barrier()
                if tx == 0:
                    flag = own + fx.Int64(k * FLAG_STRIDE)
                    if _flag_add(flag + 4, 1) == stagers - 1:
                        _flag_add(flag + 4, -stagers)
                        fr = bo.create_buffer_resource_from_addr(
                            flag, num_records_bytes=4
                        )
                        bo.buffer_store(seq, fr, 0, cache_modifier=SYS)
                k = k + 1
        else:
            peer = bid % 4
            flags = sel4(peer, arg_f0, arg_f1, arg_f2, arg_f3)
            src = sel4(peer, arg_p0, arg_p1, arg_p2, arg_p3) + slot
            qsrc = bo.create_buffer_resource_from_addr(
                src, num_records_bytes=fx.Int64(i32_m) * H
            )
            ssrc = bo.create_buffer_resource_from_addr(
                src + i64_scale_off, num_records_bytes=fx.Int64(i32_m) * (H // 32)
            )
            qdst = bo.create_buffer_resource_from_addr(
                arg_q + fx.Int64(peer) * fx.Int64(i32_m) * H,
                num_records_bytes=fx.Int64(i32_m) * H,
            )
            sdst = bo.create_buffer_resource_from_addr(
                arg_s + fx.Int64(peer) * fx.Int64(i32_m) * (H // 32),
                num_records_bytes=fx.Int64(i32_m) * (H // 32),
            )
            j = fx.Int32(0)
            while j < parts:
                if tx == 0:
                    dev.wait_until(
                        own + fx.Int64(GATHER_FLAG_BYTES),
                        flags + fx.Int64(j * FLAG_STRIDE),
                        _flag_load,
                        seq,
                    )
                fx.gpu.barrier()
                _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")
                r0 = (j * (i32_m // 32) // parts) * 32
                r1 = ((j + 1) * (i32_m // 32) // parts) * 32
                off = r0 * (H // 4) + (bid // 4) * step + tx * 4
                while off < r1 * (H // 4):
                    qs = [
                        Vec(
                            bo.buffer_load(
                                qsrc,
                                off + u * GATHER_NT * 4,
                                vec_width=4,
                                dtype=fx.Int32,
                                mask=off + u * GATHER_NT * 4 < r1 * (H // 4),
                                cache_modifier=SYS,
                            )
                        )
                        for u in range_constexpr(4)
                    ]
                    for u in range_constexpr(4):
                        bo.buffer_store(
                            qs[u],
                            qdst,
                            off + u * GATHER_NT * 4,
                            mask=off + u * GATHER_NT * 4 < r1 * (H // 4),
                        )
                    off = off + step * (pullers // 4)
                soff = r0 * (H // 128) + (bid // 4) * GATHER_NT * 4 + tx * 4
                while soff < r1 * (H // 128):
                    sv = Vec(
                        bo.buffer_load(
                            ssrc,
                            soff,
                            vec_width=4,
                            dtype=fx.Int32,
                            mask=soff < r1 * (H // 128),
                            cache_modifier=SYS,
                        )
                    )
                    bo.buffer_store(sv, sdst, soff, mask=soff < r1 * (H // 128))
                    soff = soff + GATHER_NT * 4 * (pullers // 4)
                j = j + 1
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        if tx == 0:
            if _flag_add(own + GATHER_END, 1) == pullers + stagers - 1:
                _flag_add(own + GATHER_END, -(pullers + stagers))
                counter[0] = seq

    @flyc.jit
    def launch_norm_gather_h6144(
        arg_x: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_p0: fx.Int64,
        arg_p1: fx.Int64,
        arg_p2: fx.Int64,
        arg_p3: fx.Int64,
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        arg_f3: fx.Int64,
        counter: fx.Tensor,
        i64_stride: fx.Int64,
        i64_scale_off: fx.Int64,
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
        i32_sr: fx.Int32,
        i32_eps: fx.Int32,
        i32_me: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_x,
            arg_r,
            arg_w,
            arg_res,
            arg_q,
            arg_s,
            arg_p0,
            arg_p1,
            arg_p2,
            arg_p3,
            arg_f0,
            arg_f1,
            arg_f2,
            arg_f3,
            counter,
            i64_stride,
            i64_scale_off,
            i32_m,
            i32_sx,
            i32_sr,
            i32_eps,
            i32_me,
        ).launch(grid=(pullers + stagers, 1, 1), block=(GATHER_NT, 1, 1), stream=stream)

    launch_norm_gather_h6144.kernel_name = name
    launch_norm_gather_h6144.compile_hints = PRELOAD_HINTS
    return launch_norm_gather_h6144


@functools.cache
def _norm_gather_kernel(pullers, stagers, parts):
    return compile_norm_gather_h6144(pullers, stagers, parts)


class NormAllGatherComm:
    """One stream's dense tail, collectively constructed; 32-aligned shard rows.

    The quant source is the FP32 norm at every M. This matches the dense tiled
    norm; SP's row-major norm has a different sum-of-squares order (gate 2).
    Use one communicator per independently ordered stream / DBO microbatch.
    """

    def __init__(
        self,
        rank,
        group,
        device,
        max_rows=8192,
        pullers=PULLERS,
        stagers=STAGERS,
        parts=PARTS,
    ):
        assert 0 < max_rows <= 8192 and max_rows % 32 == 0
        device = torch.device(device)
        assert device.type == "cuda"
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.rank, self.device, self.max_rows = rank, device, max_rows
        self.pullers, self.stagers, self.parts = pullers, stagers, parts
        self.scale_off = max_rows * H
        self.stride = self.scale_off + max_rows * (H // 32)
        ptr, handle, self.pool = launch.allocate_pool(2 * self.stride, device)
        flag, fh = launch.allocate_shared_buffer_and_handle(
            GATHER_FLAG_BYTES + launch.GUARD_BYTES
        )
        peers = launch.exchange((handle, fh), rank, group)
        self.pointers = [
            ptr if r == rank else launch.open_pool(h, device)
            for r, (h, _) in enumerate(peers)
        ]
        self.flags = [
            flag if r == rank else launch.open_mem_handle(h)
            for r, (_, h) in enumerate(peers)
        ]
        self.counter = torch.zeros(1, dtype=torch.int32, device=device)
        self.group = group
        launch.prepare(rank, self.flags, device, GATHER_FLAG_BYTES)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def close(self):
        self.pool = None
        launch.release(self.rank, self.group, self.device, self.pointers, self.flags)

    def supports(self, rows):
        """Supported padded shard rows; a zero-row collective is a no-op."""
        return 0 <= rows <= self.max_rows and rows % 32 == 0

    def norm_all_gather(
        self, x, residual, weight, eps=1e-6, *, q_out=None, scale_out=None, res_out=None
    ):
        rows = x.shape[0]
        assert self.supports(rows) and x.shape == (rows, H)
        assert x.dtype == residual.dtype == weight.dtype == torch.bfloat16
        assert (
            residual.shape == x.shape
            and weight.shape == (H,)
            and weight.is_contiguous()
        )
        assert x.stride(1) == residual.stride(1) == 1
        assert x.device == residual.device == weight.device == self.device

        def output(t, shape, dtype):
            if t is None:
                return torch.empty(shape, dtype=dtype, device=self.device)
            assert t.shape == shape and t.dtype == dtype and t.is_contiguous()
            assert t.device == self.device
            return t

        q = output(q_out, (WORLD * rows, H), torch.float8_e4m3fn)
        s = output(scale_out, (WORLD * rows, H // 32), torch.uint8)
        r = output(res_out, (rows, H), torch.bfloat16)
        bits = struct.unpack("<i", struct.pack("<f", eps))[0]
        if rows:
            run_compiled(
                _norm_gather_kernel(
                    self.pullers, 128 if rows <= 1024 else self.stagers, self.parts
                ),
                x.data_ptr(),
                residual.data_ptr(),
                weight.data_ptr(),
                r.data_ptr(),
                q.data_ptr(),
                s.data_ptr(),
                *self.pointers,
                *self.flags,
                self.counter,
                self.stride,
                self.scale_off,
                rows,
                x.stride(0),
                residual.stride(0),
                bits,
                self.rank,
                torch.cuda.current_stream(self.device),
            )
        return q, s, r

    def warm_up(self):
        w = torch.zeros(H, dtype=torch.bfloat16, device=self.device)
        for rows in sorted({32, self.max_rows}):
            x = torch.zeros((rows, H), dtype=torch.bfloat16, device=self.device)
            self.norm_all_gather(x, x, w)
        torch.cuda.synchronize(self.device)


# Stage four or six expert fields and publish their completed IPC slot in one launch.

PUBLISH_WGS = 64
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

    name = f"stage{fields}_publish_leader_ranks4_wg{PUBLISH_WGS}"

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
        n_wg = _field(bid, ends, (*ends, fx.Int32(PUBLISH_WGS))) - first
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
            if ticket == PUBLISH_WGS - 1:
                _flag_add(flag + 4, -PUBLISH_WGS)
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
        ).launch(grid=(PUBLISH_WGS, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_stage.kernel_name = name
    return launch_stage


# Reduce four INT8 partials, add the shared expert and residual, and quantize to MXFP8.
#
# Each group of 32 input columns shares a scale. Accumulate the four ranks
# in order and keep the same packed sum-of-squares tree as the standalone
# RMSNorm. Output codes are row-major with AITER-shuffled scales.


def _e8m0_rowq(y):
    """(scale byte as fp32, 2^(127 - byte)) of a 32-column group whose 2 lanes hold 16 values each: the tiled
    variant's amax / log2 / ceil / clamp sequence."""
    a = fx.math.absf(y[0])
    for v in y[1:]:
        a = maxnum(a, fx.math.absf(v))
    a = maxnum(max_dpp(a, 0xB1), _f32(TINY))  # quad_perm [1, 0, 3, 2]
    d = a / fx.Float32(448.0)
    small = d < _f32(TINY)
    lg = fx.Float32(
        _rocdl_ops.log(T.f32, fx.as_ir_value(small.select(d * fx.Float32(2.0**32), d)))
    ) - small.select(fx.Float32(32.0), fx.Float32(0.0))
    sb = minnum(
        maxnum(fx.math.ceil(lg) + fx.Float32(127.0), fx.Float32(0.0)),
        fx.Float32(254.0),
    )
    rescale = fx.Float32(_rocdl_ops.exp2(T.f32, fx.as_ir_value(fx.Float32(127.0) - sb)))
    return sb, rescale


def _codes16(y, rescale):
    """16 e4m3 codes of y * rescale as 4 dwords (column order, low byte first)."""
    q = [v * rescale for v in y]
    return [
        _cvt_pk_fp8(
            _cvt_pk_fp8(fx.Int32(0), q[4 * d], q[4 * d + 1], False),
            q[4 * d + 2],
            q[4 * d + 3],
            True,
        )
        for d in range_constexpr(4)
    ]


def _tail_rowq(tx, row, lane, s, wv, rstd, has, qr, sr):
    """Row-major codes (one 16-byte piece per thread) + AITER scale bytes."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    y = [(s[i] * rstd) * (wv[i] + fx.Float32(1.0)) for i in range_constexpr(16)]
    sb, rescale = _e8m0_rowq(y)
    codes = _codes16(y, rescale)
    bo.buffer_store(
        Vec.from_elements(codes, fx.Int32),
        qr,
        row * (H // 4) + tx * 4,
        mask=has,
    )
    # the even lane of each pair stores group tx // 2's scale byte (both compute it)
    sbi = fx.Int32(sb.to(fx.Int32))
    bo.buffer_store(
        sbi.to(fx.Int8),
        sr,
        _scale_off(row, tx // 2),
        mask=has & ((tx & 1) == 0),
        offset_is_bytes=True,
    )


H = 6144


_INT8_ROWB = H + (H // 32) * 2  # 6528 B
_INT8_Q_DW = H // 4  # 1536 dwords
_INT8_SIGN_XOR = -2139062144  # 0x80808080
_INT8_BIAS = 8388736.0  # 2^23 + 128.0


_NW6 = 6


def _block_sum6(w):
    """Bit-exact with _block_sum when w[6] = w[7] = 0.0."""
    return ((w[0] + w[4]) + w[2]) + ((w[1] + w[5]) + w[3])


def _slab_acc_ptrs_int8_w6(tx, lane, wave, row, arg_srcs, slab_cm: int = 0):
    """Four INT8-b32 rank slabs (6528 B/row) at independent pointers -> FP32 sum in rank order (6 waves, 384T)."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    qvs, sdws = [], []
    row_off = fx.Int64(row) * _INT8_ROWB
    m_sc = lane < 16
    sc_off = fx.Int32(_INT8_Q_DW) + wave * 16 + lane
    for rank in range_constexpr(4):
        xr = bo.create_buffer_resource_from_addr(
            arg_srcs[rank] + row_off, num_records_bytes=_INT8_ROWB
        )
        qvs.append(
            Vec(
                bo.buffer_load(
                    xr, tx * 4, vec_width=4, dtype=fx.Int32, cache_modifier=slab_cm
                )
            )
        )
        sdws.append(
            fx.Int32(
                bo.buffer_load(
                    xr,
                    sc_off,
                    vec_width=1,
                    dtype=fx.Int32,
                    mask=m_sc,
                    cache_modifier=slab_cm,
                )
            )
        )
    acc = [fx.Float32(0.0)] * 16
    bperm_addr = (lane // 4) * 4
    even_grp = ((lane // 2) & 1) == 0
    for rank in range_constexpr(4):
        w_sc = fx.Int32(fx.rocdl.ds_bpermute(T.i32, bperm_addr, sdws[rank]))
        s16 = even_grp.select(w_sc & 0xFFFF, (w_sc >> 16) & 0xFFFF)
        scale = (s16 << 16).bitcast(fx.Float32)
        qv = qvs[rank]
        for d in range_constexpr(4):
            u = fx.Int32(qv[d]) ^ fx.Int32(_INT8_SIGN_XOR)
            for i in range_constexpr(4):
                b = (u >> (8 * i)) & 0xFF
                kf = (fx.Int32(0x4B000000) | b).bitcast(fx.Float32) - fx.Float32(
                    _INT8_BIAS
                )
                acc[d * 4 + i] = fx.Float32(fx.math.fma(kf, scale, acc[d * 4 + i]))
    return acc


def _tail_rowq_w6(tx, row, s, wv1, rstd, qr, sr):
    """Row-major codes (one 16-byte piece per thread, all 384 threads active) + AITER scale bytes."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    y = [(s[i] * rstd) * wv1[i] for i in range_constexpr(16)]
    sb, rescale = _e8m0_rowq(y)
    codes = _codes16(y, rescale)
    bo.buffer_store(
        Vec.from_elements(codes, fx.Int32),
        qr,
        row * (H // 4) + tx * 4,
    )
    sbi = fx.Int32(sb.to(fx.Int32))
    bo.buffer_store(
        sbi.to(fx.Int8),
        sr,
        _scale_off(row, tx // 2),
        mask=(tx & 1) == 0,
        offset_is_bytes=True,
    )


def _ld_bf16_w6(rs, tx, v):
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    return bf16x8(Vec(bo.buffer_load(rs, tx * 8 + v * 4, vec_width=4, dtype=fx.Int32)))


def _pre_row_int8_shared_w6(
    tx, lane, wave, row, rv, shv, arg_srcs, arg_res, i32_so, scm: int
):
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    nb = H * 2
    resr = bo.create_buffer_resource_from_addr(
        arg_res + fx.Int64(row) * fx.Int64(i32_so * 2), num_records_bytes=nb
    )
    acc = _slab_acc_ptrs_int8_w6(tx, lane, wave, row, arg_srcs, scm)
    packed = [
        pk_bf16(acc[2 * i] + shv[2 * i], acc[2 * i + 1] + shv[2 * i + 1])
        for i in range_constexpr(8)
    ]
    xv = bf16x8(packed[:4]) + bf16x8(packed[4:])
    s = [xv[i] + rv[i] for i in range_constexpr(16)]
    res = [pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(8)]
    for v in range_constexpr(2):
        bo.buffer_store(
            Vec.from_elements(res[v * 4 : v * 4 + 4], fx.Int32),
            resr,
            tx * 8 + v * 4,
        )
    fma = lambda a, b2: fx.Float32(fx.math.fma(a, a, b2 * b2))  # noqa: E731
    e = [fma(s[4 * i], s[4 * i + 2]) for i in range_constexpr(4)]
    o = [fma(s[4 * i + 1], s[4 * i + 3]) for i in range_constexpr(4)]
    ssq = ((e[0] + e[1]) + (e[2] + e[3])) + ((o[0] + o[1]) + (o[2] + o[3]))
    return wave_sum_lane63(ssq), s


def compile_sum4_ptrs_int8_add_shared_rmsnorm_mxfp8(
    slab_cm: int | None = None, max_wpx: int = 64
):
    """Persistent 6-wave (384T) sum4 INT8 routed slabs + local BF16 shared_expert + residual -> Gemma RMSNorm + MXFP8,
    with fused 3-peer SDMA RS u64 flag wait (SYS=0x11 slab loads + workgroup acquire fence, zero L2 flush) and norm weight VGPR reuse."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    if slab_cm is None:
        slab_cm = 0x11  # SYS (sc0 | sc1): system-coherent HBM loads for SDMA-written slabs without L2 buffer_inv
    SCM = slab_cm
    MAX_WPX = max_wpx
    name = f"sum4_ptrs_int8_cm{SCM}_w6p{MAX_WPX}_syswg_add_shared_rmsnorm_mxfp8_rowmajor_h6144_ranks4"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, _NW6]

    @flyc.kernel(name=name, known_block_size=[64 * _NW6, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        i32_sr: fx.Int32,
        i32_so: fx.Int32,
        i32_wpx: fx.Int32,
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_sh: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_eps: fx.Int32,
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        i64_seq: fx.Int64,
        arg_guard: fx.Int64,
    ):
        _set_fp16_ovfl()
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        xcd = bid % 8
        local_id = bid // 8
        base = i32_m // 8
        rem = i32_m % 8
        x_min = (xcd < rem).select(xcd, rem)
        x_start = xcd * base + x_min
        x_cnt = base + (xcd < rem).select(fx.Int32(1), fx.Int32(0))
        x_end = x_start + x_cnt
        row0 = x_start + local_id
        smem = fx.SharedAllocator().allocate(Shared).peek()
        part = smem.part.ptr
        if row0 < x_end:
            lane = tx % 64
            wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            nb = H * 2
            wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=nb)
            qr = bo.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=i64_q_bytes
            )
            sr = bo.create_buffer_resource_from_addr(
                arg_s, num_records_bytes=i64_s_bytes
            )
            arg_srcs = (arg_s0, arg_s1, arg_s2, arg_s3)

            # Issue norm weight (reused across all rows in this WG) + row0 local residual & shared loads before RS wait
            wv = _ld_bf16_w6(wr, tx, 0) + _ld_bf16_w6(wr, tx, 1)
            wv1 = [wv[i] + fx.Float32(1.0) for i in range_constexpr(16)]
            rr0 = bo.create_buffer_resource_from_addr(
                arg_r + fx.Int64(row0) * fx.Int64(i32_sr * 2), num_records_bytes=nb
            )
            shr0 = bo.create_buffer_resource_from_addr(
                arg_sh + fx.Int64(row0) * fx.Int64(nb), num_records_bytes=nb
            )
            rv0 = _ld_bf16_w6(rr0, tx, 0) + _ld_bf16_w6(rr0, tx, 1)
            shv0 = _ld_bf16_w6(shr0, tx, 0) + _ld_bf16_w6(shr0, tx, 1)

            # Fused 3-peer SDMA RS u64 flag wait (SYS=0x11 loads bypass L1+L2 to HBM -> workgroup fence only, zero L2 flush)
            if i64_seq > fx.Int64(0):
                if tx < 3:
                    fa = (tx == 0).select(arg_f0, (tx == 1).select(arg_f1, arg_f2))
                    dev.wait_until(arg_guard, fa, _load_u64_sys, i64_seq)
                fx.gpu.barrier()
                _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")

            acc0, s0 = _pre_row_int8_shared_w6(
                tx, lane, wave, row0, rv0, shv0, arg_srcs, arg_res, i32_so, SCM
            )
            if lane == 63:
                part[wave] = acc0
            fx.gpu.barrier()
            rstd0 = rsqrt_rn(
                _block_sum6([part[i] for i in range_constexpr(_NW6)]),
                i32_eps.bitcast(fx.Float32),
            )
            _tail_rowq_w6(tx, row0, s0, wv1, rstd0, qr, sr)

            row = row0 + i32_wpx
            while row < x_end:
                rr = bo.create_buffer_resource_from_addr(
                    arg_r + fx.Int64(row) * fx.Int64(i32_sr * 2), num_records_bytes=nb
                )
                shr = bo.create_buffer_resource_from_addr(
                    arg_sh + fx.Int64(row) * fx.Int64(nb), num_records_bytes=nb
                )
                rv = _ld_bf16_w6(rr, tx, 0) + _ld_bf16_w6(rr, tx, 1)
                shv = _ld_bf16_w6(shr, tx, 0) + _ld_bf16_w6(shr, tx, 1)
                acc2, s = _pre_row_int8_shared_w6(
                    tx, lane, wave, row, rv, shv, arg_srcs, arg_res, i32_so, SCM
                )
                fx.gpu.barrier()
                if lane == 63:
                    part[wave] = acc2
                fx.gpu.barrier()
                rstd = rsqrt_rn(
                    _block_sum6([part[i] for i in range_constexpr(_NW6)]),
                    i32_eps.bitcast(fx.Float32),
                )
                _tail_rowq_w6(tx, row, s, wv1, rstd, qr, sr)
                row = row + i32_wpx

    @flyc.jit
    def launch_sum4_ptrs_int8_add_shared_rmsnorm_mxfp8(
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_sh: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_res: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sr: fx.Int32,
        i32_so: fx.Int32,
        i32_eps: fx.Int32,
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        i64_seq: fx.Int64,
        arg_guard: fx.Int64,
        stream: fx.Stream,
    ):
        _ = keyed
        wpx_raw = (i32_m + fx.Int32(7)) // fx.Int32(8)
        i32_wpx = (wpx_raw < fx.Int32(MAX_WPX)).select(wpx_raw, fx.Int32(MAX_WPX))
        kernel(
            i32_m,
            i32_sr,
            i32_so,
            i32_wpx,
            arg_s0,
            arg_s1,
            arg_s2,
            arg_s3,
            arg_sh,
            arg_r,
            arg_w,
            arg_res,
            arg_q,
            arg_s,
            i64_q_bytes,
            i64_s_bytes,
            i32_eps,
            arg_f0,
            arg_f1,
            arg_f2,
            i64_seq,
            arg_guard,
        ).launch(
            grid=(fx.Int64(i32_wpx * fx.Int32(8)), 1, 1),
            block=(64 * _NW6, 1, 1),
            stream=stream,
        )

    launch_sum4_ptrs_int8_add_shared_rmsnorm_mxfp8.kernel_name = name
    launch_sum4_ptrs_int8_add_shared_rmsnorm_mxfp8.compile_hints = PRELOAD_HINTS
    return launch_sum4_ptrs_int8_add_shared_rmsnorm_mxfp8


# MoE combine, reduce-scatter, residual add, RMSNorm and MXFP8 quantization in one launch.
#
# Each rank sums its routed slots, encodes them as INT8 with one scale per 32 columns and pushes them straight into the
# owners' buffers, with no staging buffer and no separate pull workgroups. The owner combines its own rows while the
# peers' rows arrive, then adds its local shared expert, normalizes and quantizes.

Q_DW = H // 4  # 1536 dwords = 6144 B INT8 codes
INT8_ROWB = H + (H // 32) * 2  # 6528 B = 1632 dwords (16B & 128B aligned)
MAGIC_RNE = 12582912.0
TINY_F32 = 1.17549435e-38

NW_DP = 6  # 384 threads = exact 16 cols/thread across H=6144 (0 idle waves)
NT_DP = 64 * NW_DP
# Disjoint slice of chunk_flags (FLAG_BYTES=4096), never colliding with stage_pull [0..1027]:
DP_FLAGS_OFF = 2048  # 4x int32 peer arrival seqs [2048..2063]
DP_TICKET_OFF = 2112  # int32 Phase 1A completion counter
DP_READY_OFF = 2176  # int32 intra-GPU all-peers-ready broadcast
DP_END_OFF = 2240  # int32 kernel completion counter -> counter[0] = i32_seq


def _agent_flag_add(addr, val):
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4),
        fx.Int64(addr),
    )
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.add,
            ptr.llvm_ptr,
            fx.Int32(val).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        ).result
    )


def _flag_store_agent(addr, val):
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    fr = bo.create_buffer_resource_from_addr(addr, num_records_bytes=4)
    bo.buffer_store(fx.Int32(val), fr, fx.Int32(0), cache_modifier=SYS)


def _flag_read_agent(addr):
    return fx.Int32(
        _llvm.LoadOp(
            T.i32,
            _global_i32_ptr(addr).llvm_ptr,
            alignment=4,
            ordering=_llvm.AtomicOrdering.monotonic,
            syncscope="agent",
        ).result
    )


@flyc.jit
def _load_rank_slab(xr, tx, sc_off, m_sc, is_local):
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    qv = Vec.from_elements(
        [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)], fx.Int32
    )
    sdw = fx.Int32(0)
    if is_local:
        qv = Vec(
            bo.buffer_load(xr, tx * 4, vec_width=4, dtype=fx.Int32, cache_modifier=0)
        )
        sdw = fx.Int32(
            bo.buffer_load(
                xr, sc_off, vec_width=1, dtype=fx.Int32, mask=m_sc, cache_modifier=0
            )
        )
    else:
        qv = Vec(
            bo.buffer_load(xr, tx * 4, vec_width=4, dtype=fx.Int32, cache_modifier=SYS)
        )
        sdw = fx.Int32(
            bo.buffer_load(
                xr, sc_off, vec_width=1, dtype=fx.Int32, mask=m_sc, cache_modifier=SYS
            )
        )
    return qv, sdw


def _quant_push_row(
    arg_slots,
    dst_row_addr,
    row,
    tx,
    lane,
    wave,
    store_cm: int,
):
    """Combine 4 routed slots for one full H=6144 row, quantize INT8-b32, store 16B dwordx4 + scales."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    sr = bo.create_buffer_resource_from_addr(
        arg_slots + fx.Int64(row) * (4 * H * 2), num_records_bytes=4 * H * 2
    )
    col0 = tx * 8  # 16 bf16 = 8 dwords per thread
    acc = []
    for v in range_constexpr(2):
        c_v = col0 + v * 4
        v0 = bf16x8(
            Vec(
                bo.buffer_load(
                    sr,
                    c_v + 0 * (H // 2),
                    vec_width=4,
                    dtype=fx.Int32,
                    cache_modifier=2,
                )
            )
        )
        v1 = bf16x8(
            Vec(
                bo.buffer_load(
                    sr,
                    c_v + 1 * (H // 2),
                    vec_width=4,
                    dtype=fx.Int32,
                    cache_modifier=2,
                )
            )
        )
        v2 = bf16x8(
            Vec(
                bo.buffer_load(
                    sr,
                    c_v + 2 * (H // 2),
                    vec_width=4,
                    dtype=fx.Int32,
                    cache_modifier=2,
                )
            )
        )
        v3 = bf16x8(
            Vec(
                bo.buffer_load(
                    sr,
                    c_v + 3 * (H // 2),
                    vec_width=4,
                    dtype=fx.Int32,
                    cache_modifier=2,
                )
            )
        )
        for j in range_constexpr(8):
            acc.append(((v0[j] + v1[j]) + v2[j]) + v3[j])

    amax = fx.math.absf(acc[0])
    for j in range_constexpr(1, 16):
        amax = maxnum(amax, fx.math.absf(acc[j]))
    # Pair of adjacent lanes holds 32 elements = 1 INT8 scale block
    amax = max_dpp(amax, 0xB1)
    s_raw = amax * fx.Float32(1.0 / 126.5)
    s16 = pk_bf16(s_raw, fx.Float32(0.0)) & 0xFFFF
    scale = (s16 << 16).bitcast(fx.Float32)
    nz = scale > fx.Float32(TINY_F32)
    rcp_s = fx.Float32(
        _rocdl_ops.rcp(T.f32, fx.as_ir_value(maxnum(scale, fx.Float32(TINY_F32))))
    )
    inv_scale = nz.select(rcp_s, fx.Float32(0.0))

    bs = []
    for j in range_constexpr(16):
        clamped = minnum(
            maxnum(acc[j] * inv_scale, fx.Float32(-127.0)), fx.Float32(127.0)
        )
        bs.append((clamped + fx.Float32(MAGIC_RNE)).bitcast(fx.Int32) & 0xFF)
    qs = [
        bs[4 * d] | (bs[4 * d + 1] << 8) | (bs[4 * d + 2] << 16) | (bs[4 * d + 3] << 24)
        for d in range_constexpr(4)
    ]

    dst_r = bo.create_buffer_resource_from_addr(
        dst_row_addr, num_records_bytes=INT8_ROWB
    )
    bo.buffer_store(
        Vec.from_elements(qs, fx.Int32), dst_r, tx * 4, cache_modifier=store_cm
    )
    # 32 blocks per wave -> 16 dwords packed by lanes 0..15
    l_s = lane & 15
    s_lo = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l_s * 4) * 4, s16))
    s_hi = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l_s * 4 + 2) * 4, s16))
    s_dw = (s_lo & 0xFFFF) | (s_hi << 16)
    bo.buffer_store(
        s_dw,
        dst_r,
        fx.Int32(Q_DW) + wave * 16 + lane,
        mask=lane < 16,
        cache_modifier=store_cm,
    )


def compile_slots4_direct_push_norm(nwg: int = 224):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert 32 <= nwg <= 256
    name = f"m31_slots4_direct_push_norm_int8_sl_w{nwg}_h6144_ranks4"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, NW_DP]

    @flyc.kernel(name=name, known_block_size=[NT_DP, 1, 1])
    def kernel(
        arg_slots: fx.Int64,
        arg_shared: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_p0: fx.Int64,
        arg_p1: fx.Int64,
        arg_p2: fx.Int64,
        arg_p3: fx.Int64,
        arg_c0: fx.Int64,
        arg_c1: fx.Int64,
        arg_c2: fx.Int64,
        arg_c3: fx.Int64,
        counter: fx.Tensor,
        i64_stride: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_rows: fx.Int32,
        i32_me: fx.Int32,
        i32_eps: fx.Int32,
    ):
        _set_fp16_ovfl()
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))

        i32_seq = fx.Int32(counter[0]) + 1
        slot_off = fx.Int64((i32_seq - 1) & 1) * i64_stride
        br = i32_rows // 4
        block = fx.Int64(br) * INT8_ROWB
        my_pool = sel4(i32_me, arg_p0, arg_p1, arg_p2, arg_p3) + slot_off
        my_c = sel4(i32_me, arg_c0, arg_c1, arg_c2, arg_c3)
        # ---- Phase 1A: Direct-push remote destinations (all 3 xGMI links interleaved) ----
        remote_total = br * 3
        idx = bid
        while idx < remote_total:
            d_off = idx % 3
            lrow = idx // 3
            dest = (i32_me + 1 + d_off) % 4
            row = dest * br + lrow
            peer_pool = sel4(dest, arg_p0, arg_p1, arg_p2, arg_p3) + slot_off
            dst_addr = peer_pool + fx.Int64(i32_me) * block + fx.Int64(lrow) * INT8_ROWB
            _quant_push_row(
                arg_slots,
                dst_addr,
                row,
                tx,
                lane,
                wave,
                SYS,
            )
            idx = idx + nwg

        # Flush all xGMI SYS writes from this WG, then publish sequence to all 3 peers once all WGs finish.
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        if tx == 0:
            tk = my_c + DP_TICKET_OFF
            if _agent_flag_add(tk, 1) == nwg - 1:
                _agent_flag_add(tk, -nwg)
                for r_off in range_constexpr(1, 4):
                    peer = (i32_me + r_off) % 4
                    pc = sel4(peer, arg_c0, arg_c1, arg_c2, arg_c3) + DP_FLAGS_OFF
                    fr = bo.create_buffer_resource_from_addr(pc, num_records_bytes=16)
                    bo.buffer_store(i32_seq, fr, i32_me, cache_modifier=SYS)

        # ---- Phase 1B: Local rank combine (overlapped with remote peers' xGMI tail) ----
        my_local_pool = my_pool + fx.Int64(i32_me) * block
        lrow = bid
        while lrow < br:
            row = i32_me * br + lrow
            dst_addr = my_local_pool + fx.Int64(lrow) * INT8_ROWB
            _quant_push_row(
                arg_slots,
                dst_addr,
                row,
                tx,
                lane,
                wave,
                0,
            )
            lrow = lrow + nwg

        # ---- Single Cross-GPU Synchronization Barrier ----
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        if tx == 0:
            if bid == 0:
                for r_off in range_constexpr(1, 4):
                    peer = (i32_me + r_off) % 4
                    fw = my_c + DP_FLAGS_OFF + fx.Int64(peer * 4)
                    dev.wait_until(my_c + fx.Int64(4096), fw, _flag_load, i32_seq)
                _flag_store_agent(my_c + DP_READY_OFF, i32_seq)
            else:
                dev.wait_until(
                    my_c + fx.Int64(4096),
                    my_c + DP_READY_OFF,
                    _flag_read_agent,
                    i32_seq,
                )
        fx.gpu.barrier()
        _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")

        # ---- Phase 2: Fused Sum4-INT8 + Residual + Gemma RMSNorm + MXFP8 Quant ----
        smem = fx.SharedAllocator().allocate(Shared).peek()
        part = smem.part.ptr
        nb_row = H * 2
        wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=nb_row)
        wv = bf16x8(
            Vec(bo.buffer_load(wr, tx * 8, vec_width=4, dtype=fx.Int32))
        ) + bf16x8(Vec(bo.buffer_load(wr, tx * 8 + 4, vec_width=4, dtype=fx.Int32)))
        qr = bo.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
        sr_out = bo.create_buffer_resource_from_addr(
            arg_s, num_records_bytes=i64_s_bytes
        )
        srcs = (
            my_pool,
            my_pool + block,
            my_pool + fx.Int64(2) * block,
            my_pool + fx.Int64(3) * block,
        )
        m_sc = lane < 16
        sc_off = fx.Int32(_INT8_Q_DW) + wave * 16 + lane
        bperm_addr = (lane // 4) * 4
        even_grp = ((lane // 2) & 1) == 0
        always_true = tx < NT_DP

        lrow = bid
        while lrow < br:
            row_off = fx.Int64(lrow) * _INT8_ROWB
            rr = bo.create_buffer_resource_from_addr(
                arg_r + fx.Int64(lrow) * nb_row, num_records_bytes=nb_row
            )
            resr = bo.create_buffer_resource_from_addr(
                arg_res + fx.Int64(lrow) * nb_row, num_records_bytes=nb_row
            )
            rv = bf16x8(
                Vec(bo.buffer_load(rr, tx * 8, vec_width=4, dtype=fx.Int32))
            ) + bf16x8(Vec(bo.buffer_load(rr, tx * 8 + 4, vec_width=4, dtype=fx.Int32)))
            # Load all 4 rank slabs (cm=0 L1/L2 hit for local rank written by same WG in Ph1B; SYS for peer xGMI)
            qvs, sdws = [], []
            for rank in range_constexpr(4):
                xr = bo.create_buffer_resource_from_addr(
                    srcs[rank] + row_off, num_records_bytes=_INT8_ROWB
                )
                qv_r, sdw_r = _load_rank_slab(xr, tx, sc_off, m_sc, i32_me == rank)
                qvs.append(qv_r)
                sdws.append(sdw_r)
            acc = [fx.Float32(0.0)] * 16
            for rank in range_constexpr(4):
                w_sc = fx.Int32(fx.rocdl.ds_bpermute(T.i32, bperm_addr, sdws[rank]))
                s16 = even_grp.select(w_sc & 0xFFFF, (w_sc >> 16) & 0xFFFF)
                scale = (s16 << 16).bitcast(fx.Float32)
                qv = qvs[rank]
                for d in range_constexpr(4):
                    u = fx.Int32(qv[d]) ^ fx.Int32(_INT8_SIGN_XOR)
                    for i in range_constexpr(4):
                        b = (u >> (8 * i)) & 0xFF
                        kf = (fx.Int32(0x4B000000) | b).bitcast(
                            fx.Float32
                        ) - fx.Float32(_INT8_BIAS)
                        acc[d * 4 + i] = fx.Float32(
                            fx.math.fma(kf, scale, acc[d * 4 + i])
                        )
            packed = [pk_bf16(acc[2 * i], acc[2 * i + 1]) for i in range_constexpr(8)]
            xv = bf16x8(packed[:4]) + bf16x8(packed[4:])
            shr = bo.create_buffer_resource_from_addr(
                arg_shared + fx.Int64(lrow) * nb_row, num_records_bytes=nb_row
            )
            shv = bf16x8(
                Vec(bo.buffer_load(shr, tx * 8, vec_width=4, dtype=fx.Int32))
            ) + bf16x8(
                Vec(bo.buffer_load(shr, tx * 8 + 4, vec_width=4, dtype=fx.Int32))
            )
            s = [(xv[i] + shv[i]) + rv[i] for i in range_constexpr(16)]
            res = [pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(8)]
            for v in range_constexpr(2):
                bo.buffer_store(
                    Vec.from_elements(res[v * 4 : v * 4 + 4], fx.Int32),
                    resr,
                    tx * 8 + v * 4,
                )
            fma = lambda a, b2: fx.Float32(fx.math.fma(a, a, b2 * b2))  # noqa: E731
            e = [fma(s[4 * i], s[4 * i + 2]) for i in range_constexpr(4)]
            o = [fma(s[4 * i + 1], s[4 * i + 3]) for i in range_constexpr(4)]
            ssq = ((e[0] + e[1]) + (e[2] + e[3])) + ((o[0] + o[1]) + (o[2] + o[3]))
            acc2 = wave_sum_lane63(ssq)
            if lane == 63:
                part[wave] = acc2
            fx.gpu.barrier()
            p0 = fx.Float32(part[0])
            p1 = fx.Float32(part[1])
            p2 = fx.Float32(part[2])
            p3 = fx.Float32(part[3])
            p4 = fx.Float32(part[4])
            p5 = fx.Float32(part[5])
            # Exact _block_sum order ((w0+w4)+(w2+w6))+((w1+w5)+(w3+w7)) with w6=w7=0.0
            tot_ssq = ((p0 + p4) + p2) + ((p1 + p5) + p3)
            rstd = rsqrt_rn(tot_ssq, i32_eps.bitcast(fx.Float32))
            _tail_rowq(tx, lrow, lane, s, wv, rstd, always_true, qr, sr_out)
            fx.gpu.barrier()
            lrow = lrow + nwg

        if tx == 0:
            if _agent_flag_add(my_c + DP_END_OFF, 1) == nwg - 1:
                _agent_flag_add(my_c + DP_END_OFF, -nwg)
                counter[0] = i32_seq

    @flyc.jit
    def launch_slots4_direct_push_norm(
        arg_slots: fx.Int64,
        arg_shared: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_p0: fx.Int64,
        arg_p1: fx.Int64,
        arg_p2: fx.Int64,
        arg_p3: fx.Int64,
        arg_c0: fx.Int64,
        arg_c1: fx.Int64,
        arg_c2: fx.Int64,
        arg_c3: fx.Int64,
        counter: fx.Tensor,
        i64_stride: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_rows: fx.Int32,
        i32_me: fx.Int32,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_slots,
            arg_shared,
            arg_r,
            arg_w,
            arg_res,
            arg_q,
            arg_s,
            arg_p0,
            arg_p1,
            arg_p2,
            arg_p3,
            arg_c0,
            arg_c1,
            arg_c2,
            arg_c3,
            counter,
            i64_stride,
            i64_q_bytes,
            i64_s_bytes,
            i32_rows,
            i32_me,
            i32_eps,
        ).launch(grid=(nwg, 1, 1), block=(NT_DP, 1, 1), stream=stream)

    launch_slots4_direct_push_norm.kernel_name = name
    launch_slots4_direct_push_norm.compile_hints = PRELOAD_HINTS
    return launch_slots4_direct_push_norm


# Four-read pull batch: slot sum + shared add overlapped with the reduce-scatter pull, one launch.
#
# Workgroups 0..PULLERS-1 pull, the next STAGERS stage; PULLERS + STAGERS <= 256
# so no puller shares a CU with a stager (272 groups: +12% at 32768 rows).
#
# Stagers: the slot-order FP32 sum + shared output of slots4_stage_rows, rounded
# once to BF16, into the own pool slot (counter c -> slot c % 2), in chunks:
# chunk k = part k // 4 of owner block k % 4, so every owner's first part comes
# first. Stores are system-coherent (SC0 | SC1, through the L2). After a chunk
# every wave waits for its stores (vmcnt 0), the workgroup meets at a barrier and
# lane 0 takes a ticket; the last of the STAGERS stores c+1 into the chunk's flag
# word. No L2 writeback per chunk: a system-scope release per chunk and stager
# (buffer_wbl2) took the 32K tail from 1.86 to 2.32 ms.
#
# Pullers: workgroup w serves source rank w % 4. Per part j its lane 0 spins on
# that source's flag of chunk 4 j + me (the own rank too), the workgroup acquires,
# then copies the part of its block with system-coherent 16-byte loads into
# rank-major local staging (as device_pull). The last workgroup of the launch to
# finish stores c+1 into the device counter.
#
# Flag words: one uncached buffer per rank, mapped by the peers: flags at word k
# (k < 4 * PARTS), tickets at byte TICKETS + 4 k, the launch's end ticket at END.
# A rank rewrites slot c % 2 only in call c+2, after every peer finished the pull
# of call c (each peer's call c+1 launch started after it).

# Standalone TP4 4K..32K tail: 4 beats 1/2/8/16/32, including its consumer.
# Above 16K in the concurrent context the host keeps the eight-read batch.
STAGE_PULL_UNROLL = (
    4  # 16 B reads per thread in flight, private to this fused collective
)
TICKETS = 256  # byte offsets in the chunk-flag buffer
STAGE_PULL_END = 1024
STAGE_PULL_FLAG_BYTES = 4096


def compile_slots4_stage_pull_unroll4():
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    unroll = STAGE_PULL_UNROLL
    step = NT * 4 * unroll  # dwords per puller per loop step
    pps = PULLERS // 4
    nwg = PULLERS + STAGERS
    name = f"slots4_shared_stage_pull_unroll{unroll}_h6144_ranks4"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_slots: fx.Int64,
        arg_shared: fx.Int64,
        arg_dst: fx.Int64,
        arg_p0: fx.Int64,
        arg_p1: fx.Int64,
        arg_p2: fx.Int64,
        arg_p3: fx.Int64,
        arg_c0: fx.Int64,
        arg_c1: fx.Int64,
        arg_c2: fx.Int64,
        arg_c3: fx.Int64,
        counter: fx.Tensor,
        i64_stride: fx.Int64,
        i32_rows: fx.Int32,
        i32_me: fx.Int32,
    ):
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        i32_seq = fx.Int32(counter[0]) + 1
        slot_off = fx.Int64((i32_seq - 1) & 1) * i64_stride
        br = i32_rows // 4
        my_c = sel4(i32_me, arg_c0, arg_c1, arg_c2, arg_c3)
        if bid >= PULLERS:
            sid = bid - PULLERS
            dst = bo.create_buffer_resource_from_addr(
                sel4(i32_me, arg_p0, arg_p1, arg_p2, arg_p3) + slot_off,
                num_records_bytes=fx.Int64(i32_rows) * H * 2,
            )
            hr = bo.create_buffer_resource_from_addr(
                arg_shared, num_records_bytes=fx.Int64(i32_rows) * H * 2
            )
            k = fx.Int32(0)
            while k < 4 * PARTS:
                r0 = (k // 4) * br // PARTS
                r1 = (k // 4 + 1) * br // PARTS
                piece = sid
                while piece < (r1 - r0) * 3:
                    row = (k % 4) * br + r0 + piece // 3
                    col = (piece % 3) * (NT * 4) + tx * 4
                    off = row * (H // 2) + col
                    sr = bo.create_buffer_resource_from_addr(
                        arg_slots + fx.Int64(row) * (4 * H * 2),
                        num_records_bytes=4 * H * 2,
                    )
                    vals = [
                        bf16x8(
                            Vec(
                                bo.buffer_load(
                                    sr, col + q * (H // 2), vec_width=4, dtype=fx.Int32
                                )
                            )
                        )
                        for q in range_constexpr(4)
                    ]
                    shared = bf16x8(
                        Vec(bo.buffer_load(hr, off, vec_width=4, dtype=fx.Int32))
                    )
                    acc = [
                        (((vals[0][e] + vals[1][e]) + vals[2][e]) + vals[3][e])
                        + shared[e]
                        for e in range_constexpr(8)
                    ]
                    packed = [
                        pk_bf16(acc[2 * e], acc[2 * e + 1]) for e in range_constexpr(4)
                    ]
                    bo.buffer_store(
                        Vec.from_elements(packed, fx.Int32),
                        dst,
                        off,
                        cache_modifier=SYS,
                    )
                    piece = piece + STAGERS
                fx.rocdl.s_waitcnt(vmcnt=0)
                fx.gpu.barrier()
                if tx == 0:
                    tk = my_c + TICKETS + fx.Int64(k * 4)
                    if _flag_add(tk, 1) == STAGERS - 1:
                        _flag_add(tk, -STAGERS)
                        fr = bo.create_buffer_resource_from_addr(
                            my_c, num_records_bytes=TICKETS
                        )
                        bo.buffer_store(i32_seq, fr, k, cache_modifier=SYS)
                k = k + 1
        else:
            src = bid % 4
            fa = sel4(src, arg_c0, arg_c1, arg_c2, arg_c3)
            block = fx.Int64(br) * (H * 2)
            srs = bo.create_buffer_resource_from_addr(
                sel4(src, arg_p0, arg_p1, arg_p2, arg_p3)
                + slot_off
                + fx.Int64(i32_me * br) * (H * 2),
                num_records_bytes=block,
            )
            drs = bo.create_buffer_resource_from_addr(
                arg_dst + fx.Int64(src) * block, num_records_bytes=block
            )
            j = fx.Int32(0)
            while j < PARTS:
                if tx == 0:
                    fw = fa + fx.Int64((j * 4 + i32_me) * 4)
                    dev.wait_until(my_c + fx.Int64(4096), fw, _flag_load, i32_seq)
                fx.gpu.barrier()
                _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")
                d1 = ((j + 1) * br // PARTS) * (H // 2)
                off = (j * br // PARTS) * (H // 2) + (bid // 4) * step + tx * 4
                while off < d1:
                    vals = []
                    for u in range_constexpr(unroll):
                        o = off + u * NT * 4
                        vals.append(
                            Vec(
                                bo.buffer_load(
                                    srs,
                                    o,
                                    vec_width=4,
                                    dtype=fx.Int32,
                                    mask=o < d1,
                                    cache_modifier=SYS,
                                )
                            )
                        )
                    for u in range_constexpr(unroll):
                        o = off + u * NT * 4
                        bo.buffer_store(vals[u], drs, o, mask=o < d1)
                    off = off + step * pps
                j = j + 1
        fx.gpu.barrier()
        if tx == 0:
            if _flag_add(my_c + STAGE_PULL_END, 1) == nwg - 1:
                _flag_add(my_c + STAGE_PULL_END, -nwg)
                counter[0] = i32_seq

    @flyc.jit
    def launch_slots4_stage_pull_unroll4(
        arg_slots: fx.Int64,
        arg_shared: fx.Int64,
        arg_dst: fx.Int64,
        arg_p0: fx.Int64,
        arg_p1: fx.Int64,
        arg_p2: fx.Int64,
        arg_p3: fx.Int64,
        arg_c0: fx.Int64,
        arg_c1: fx.Int64,
        arg_c2: fx.Int64,
        arg_c3: fx.Int64,
        counter: fx.Tensor,
        i64_stride: fx.Int64,
        i32_rows: fx.Int32,
        i32_me: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_slots,
            arg_shared,
            arg_dst,
            arg_p0,
            arg_p1,
            arg_p2,
            arg_p3,
            arg_c0,
            arg_c1,
            arg_c2,
            arg_c3,
            counter,
            i64_stride,
            i32_rows,
            i32_me,
        ).launch(grid=(nwg, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_slots4_stage_pull_unroll4.kernel_name = name
    return launch_slots4_stage_pull_unroll4


# Slot-order FP32 sum + shared output directly into the RS publication pool.
#
# 256 threads x 8 BF16 values per thread, a grid-stride loop over 256 workgroups.
# The 16-byte pieces never cross a 6144-column row. The communicator's device
# counter selects one of two pool slots before the publish kernel increments it.

STAGE_ROWS_WGS = 256  # the winner of a 128/256/512/1024/2048 row-stage sweep


def compile_slots4_stage_rows():
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    name = "slots4_shared_stage_rows_h6144_ranks4"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_slots: fx.Int64,
        arg_shared: fx.Int64,
        arg_pool: fx.Int64,
        counter: fx.Tensor,
        i64_stride: fx.Int64,
        i32_rows: fx.Int32,
    ):
        call = fx.Int32(counter[0])
        dst = bo.create_buffer_resource_from_addr(
            arg_pool + fx.Int64(call & 1) * i64_stride,
            num_records_bytes=fx.Int64(i32_rows) * H * 2,
        )
        hr = bo.create_buffer_resource_from_addr(
            arg_shared, num_records_bytes=fx.Int64(i32_rows) * H * 2
        )
        piece = fx.block_idx.x
        while piece < i32_rows * 3:
            row = piece // 3
            col = (piece % 3) * (NT * 4) + fx.thread_idx.x * 4
            off = piece * (NT * 4) + fx.thread_idx.x * 4
            sr = bo.create_buffer_resource_from_addr(
                arg_slots + fx.Int64(row) * (4 * H * 2), num_records_bytes=4 * H * 2
            )
            vals = [
                bf16x8(
                    Vec(
                        bo.buffer_load(
                            sr, col + k * (H // 2), vec_width=4, dtype=fx.Int32
                        )
                    )
                )
                for k in range_constexpr(4)
            ]
            shared = bf16x8(Vec(bo.buffer_load(hr, off, vec_width=4, dtype=fx.Int32)))
            acc = [
                (((vals[0][j] + vals[1][j]) + vals[2][j]) + vals[3][j]) + shared[j]
                for j in range_constexpr(8)
            ]
            packed = [pk_bf16(acc[2 * j], acc[2 * j + 1]) for j in range_constexpr(4)]
            bo.buffer_store(Vec.from_elements(packed, fx.Int32), dst, off)
            piece = piece + STAGE_ROWS_WGS

    @flyc.jit
    def launch_slots4_stage_rows(
        arg_slots: fx.Int64,
        arg_shared: fx.Int64,
        arg_pool: fx.Int64,
        counter: fx.Tensor,
        i64_stride: fx.Int64,
        i32_rows: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(arg_slots, arg_shared, arg_pool, counter, i64_stride, i32_rows).launch(
            grid=(STAGE_ROWS_WGS, 1, 1), block=(NT, 1, 1), stream=stream
        )

    launch_slots4_stage_rows.kernel_name = name
    return launch_slots4_stage_rows


# Stage the four routed slots as INT8 with one BF16 scale per 32 columns.
# The receiving rank adds its local shared expert after the SDMA reduce-scatter.
#
# A row is 6528 bytes, a multiple of 128: 1536 dwords of signed codes for columns 0..6143, then 96 dwords holding 192
# BF16 scales, the even group in the low half. The ``int8_b32`` helpers in ``residual.py`` decode it.


def compile_slots4_only_stage_rows_int8(
    wgs: int | None = None, load_cm: int | None = None
):
    """The routed slots only: the shared expert is added after the reduce-scatter."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    if wgs is None:
        wgs = 512
    if load_cm is None:
        load_cm = 2
    WGS = wgs
    LCM = load_cm
    name = f"slots4_only_stage_rows_int8_w{WGS}_cm{LCM}_h6144_ranks4"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_slots: fx.Int64,
        arg_dst: fx.Int64,
        i32_rows: fx.Int32,
    ):
        tx = fx.thread_idx.x
        lane = tx % 64
        w_in_p = tx // 64
        l8 = lane & 7
        piece = fx.block_idx.x
        total_pieces = i32_rows * 3
        while piece < total_pieces:
            row = piece // 3
            p = piece % 3
            col = p * (NT * 4) + tx * 4
            sr = bo.create_buffer_resource_from_addr(
                arg_slots + fx.Int64(row) * (4 * H * 2), num_records_bytes=4 * H * 2
            )
            vals = [
                bf16x8(
                    Vec(
                        bo.buffer_load(
                            sr,
                            col + k * (H // 2),
                            vec_width=4,
                            dtype=fx.Int32,
                            cache_modifier=LCM,
                        )
                    )
                )
                for k in range_constexpr(4)
            ]
            acc = [
                ((vals[0][j] + vals[1][j]) + vals[2][j]) + vals[3][j]
                for j in range_constexpr(8)
            ]
            amax = fx.math.absf(acc[0])
            for j in range_constexpr(1, 8):
                amax = maxnum(amax, fx.math.absf(acc[j]))
            amax = max_dpp(amax, 0xB1)
            amax = max_dpp(amax, 0x4E)
            s_raw = amax * fx.Float32(1.0 / 126.5)
            s16 = pk_bf16(s_raw, fx.Float32(0.0)) & 0xFFFF
            scale = (s16 << 16).bitcast(fx.Float32)
            nz = scale > fx.Float32(TINY_F32)
            rcp_s = fx.Float32(
                _rocdl_ops.rcp(
                    T.f32, fx.as_ir_value(maxnum(scale, fx.Float32(TINY_F32)))
                )
            )
            inv_scale = nz.select(rcp_s, fx.Float32(0.0))
            bs = []
            for j in range_constexpr(8):
                clamped = minnum(
                    maxnum(acc[j] * inv_scale, fx.Float32(-127.0)), fx.Float32(127.0)
                )
                bs.append((clamped + fx.Float32(MAGIC_RNE)).bitcast(fx.Int32) & 0xFF)
            q0 = bs[0] | (bs[1] << 8) | (bs[2] << 16) | (bs[3] << 24)
            q1 = bs[4] | (bs[5] << 8) | (bs[6] << 16) | (bs[7] << 24)

            dst_row = bo.create_buffer_resource_from_addr(
                arg_dst + fx.Int64(row) * INT8_ROWB, num_records_bytes=INT8_ROWB
            )
            bo.buffer_store(
                Vec.from_elements([q0, q1], fx.Int32), dst_row, p * 512 + tx * 2
            )
            s_lo = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8) * 4, s16))
            s_hi = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8 + 4) * 4, s16))
            s_dw = (s_lo & 0xFFFF) | (s_hi << 16)
            vw = p * 4 + w_in_p
            bo.buffer_store(
                s_dw, dst_row, fx.Int32(Q_DW) + vw * 8 + lane, mask=lane < 8
            )
            piece = piece + WGS

    @flyc.jit
    def launch_slots4_only_stage_rows_int8(
        arg_slots: fx.Int64,
        arg_dst: fx.Int64,
        i32_rows: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(arg_slots, arg_dst, i32_rows).launch(
            grid=(WGS, 1, 1), block=(NT, 1, 1), stream=stream
        )

    launch_slots4_only_stage_rows_int8.kernel_name = name
    return launch_slots4_only_stage_rows_int8


# All-to-all unpack directly into the output projection layout.
#
# Each rank supplies 2048 consecutive E4M3 codes per row and their E8M0
# scales. Writing the scales in GEMM order avoids a separate shuffle.
#
# Scale layout (32-row groups m1, 32 groups k1 of 8 scales): byte
# ``((((m1 * 32 + k1) * 4 + klane) * 16 + mlane) * 2 + kpack) * 2 + mpack`` for row
# ``m1 * 32 + mpack * 16 + mlane`` and scale ``k1 * 8 + kpack * 4 + klane``. One
# task = (rows r and r + 16, source p, 16 scales): two 16-byte loads, eight dword
# stores. Padding rows of the last 32-row group get scale 127 (2^0), as the host
# shuffle pads. ``fence``: the release / ticket / publish (``kernel.fence_publish``)
# in the same launch (64 workgroups); else the caller published
# (``Collectives._publish_wait``) and ``wgs`` workgroups run.

D = 2048  # code bytes per packed row
ROW_UNITS = (D + D // 32) // 16  # 16-byte units per packed row: 128 codes + 4 scales
CODE_UNITS = D // 16
SCALE_UNITS = ROW_UNITS - CODE_UNITS
K1 = WORLD * D // 32 // 8  # 8-scale groups per gathered row (32)
UNPACK_WGS = 32  # pulling workgroups (8 per source rank)
PAD_SCALE = 0x7F7F7F7F


def compile_pull_unpack_q2048_shuffled(wgs: int = UNPACK_WGS, fence: bool = True):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert wgs in (16, 32, 64, 128, 256)
    per_src = wgs // WORLD
    name = f"pull_collectives_ranks4_{'fence_' if fence else ''}pull_unpack_q2048_shuffled_syswg_w{wgs}"
    grid = FENCE_WGS if fence else wgs
    # SYS (0x11, sc0 | sc1) reads SDMA-written local HBM slabs coherently without 256x L2 buffer_inv flushes
    # (-7.84 us @ 4K, -9.88 us @ 32K, 1.83-2.32x faster, bit-exact).
    src_cm = SYS

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_codes: fx.Int64,
        arg_scales: fx.Int64,
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        arg_f3: fx.Int64,
        i64_src_off: fx.Int64,
        i32_seq: fx.Int32,
        i32_me: fx.Int32,
        i32_rows: fx.Int32,
        arg_guard: fx.Int64,
    ):
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        if const_expr(fence):
            # Each XCD releases its dirty producer lines before any peer sees seq.
            _llvm.FenceOp(_llvm.AtomicOrdering.release, syncscope="")
            own_flag = sel4(i32_me, arg_f0, arg_f1, arg_f2, arg_f3)
            if tx == 0:
                ticket = _flag_add(own_flag + 4, 1)
                if ticket == FENCE_WGS - 1:
                    _flag_add(own_flag + 4, -FENCE_WGS)
                    fr = bo.create_buffer_resource_from_addr(
                        own_flag, num_records_bytes=64
                    )
                    bo.buffer_store(i32_seq, fr, 0, cache_modifier=SYS)
        if bid < wgs:
            p = bid % WORLD
            # The local block also waits (fence: for all XCD releases).
            if const_expr(fence):
                if tx == 0:
                    fa = sel4(p, arg_f0, arg_f1, arg_f2, arg_f3)
                    dev.wait_until(arg_guard, fa, _flag_load, i32_seq)
            else:
                if (tx == 0) & (p != i32_me):
                    fa = sel4(p, arg_f0, arg_f1, arg_f2, arg_f3)
                    dev.wait_until(arg_guard, fa, _flag_load, i32_seq)
            fx.gpu.barrier()
            _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")
            n_units = i32_rows * ROW_UNITS
            groups = (i32_rows + 31) // 32
            src_a = sel4(p, arg_s0, arg_s1, arg_s2, arg_s3) + i64_src_off
            src = bo.create_buffer_resource_from_addr(
                src_a, num_records_bytes=fx.Int64(n_units) * 16
            )
            codes = bo.create_buffer_resource_from_addr(
                arg_codes, num_records_bytes=fx.Int64(i32_rows) * (D * WORLD)
            )
            scales = bo.create_buffer_resource_from_addr(
                arg_scales, num_records_bytes=fx.Int64(groups) * (32 * K1 * 8)
            )
            # codes: the packed rows' first 128 units, 16-byte copies
            n_code = i32_rows * CODE_UNITS
            step = NT * UNROLL
            per_block = (n_code + (PER_PEER - 1)) // PER_PEER
            per_block = (per_block + (step - 1)) // step * step
            pb = bid // WORLD
            # In the fused-fence tier, chunks beyond the last code unit contain only
            # masked loads/stores. At 1024 shard rows only 64 of the original
            # 256 chunks are nonempty; at 2048 rows only 128 are nonempty.
            n_blocks = (n_code + per_block - 1) // per_block
            while pb < (n_blocks if const_expr(fence) else PER_PEER):
                start = pb * per_block
                end = start + per_block
                u0 = start + tx
                while u0 < end:
                    vals = []
                    for k in range_constexpr(UNROLL):
                        u = u0 + k * NT
                        row = u // CODE_UNITS
                        c = u - row * CODE_UNITS
                        vals.append(
                            Vec(
                                bo.buffer_load(
                                    src,
                                    (row * ROW_UNITS + c) * 4,
                                    vec_width=4,
                                    dtype=fx.Int32,
                                    mask=u < n_code,
                                    cache_modifier=src_cm,
                                )
                            )
                        )
                    for k in range_constexpr(UNROLL):
                        u = u0 + k * NT
                        row = u // CODE_UNITS
                        c = u - row * CODE_UNITS
                        off_c = (row * (D * WORLD) + p * D) // 4 + c * 4
                        bo.buffer_store(vals[k], codes, off_c, mask=u < n_code)
                    u0 = u0 + step
                pb = pb + per_src
            # scales: task = (32-row group, lane row 0..15, unit j 0..3)
            n_task = groups * (16 * SCALE_UNITS)
            t = (bid // WORLD) * NT + tx
            while t < n_task:
                m1 = t // (16 * SCALE_UNITS)
                rem = t - m1 * (16 * SCALE_UNITS)
                mlane = rem // SCALE_UNITS
                j = rem - mlane * SCALE_UNITS
                r0 = m1 * 32 + mlane
                r1 = r0 + 16
                ok0 = r0 < i32_rows
                ok1 = r1 < i32_rows
                la = Vec(
                    bo.buffer_load(
                        src,
                        (r0 * ROW_UNITS + CODE_UNITS + j) * 4,
                        vec_width=4,
                        dtype=fx.Int32,
                        mask=ok0,
                        cache_modifier=src_cm,
                    )
                )
                lb = Vec(
                    bo.buffer_load(
                        src,
                        (r1 * ROW_UNITS + CODE_UNITS + j) * 4,
                        vec_width=4,
                        dtype=fx.Int32,
                        mask=ok1,
                        cache_modifier=src_cm,
                    )
                )
                a = [ok0.select(la[q], fx.Int32(PAD_SCALE)) for q in range_constexpr(4)]
                b = [ok1.select(lb[q], fx.Int32(PAD_SCALE)) for q in range_constexpr(4)]
                for h in range_constexpr(2):
                    k1 = p * (D // 32 // 8) + j * 2 + h
                    for kl in range_constexpr(4):
                        sh = 8 * kl
                        w = ((a[2 * h] >> sh) & 0xFF) | (((b[2 * h] >> sh) & 0xFF) << 8)
                        w = (
                            w
                            | (((a[2 * h + 1] >> sh) & 0xFF) << 16)
                            | (((b[2 * h + 1] >> sh) & 0xFF) << 24)
                        )
                        off = ((m1 * K1 + k1) * 4 + kl) * 16 + mlane
                        bo.buffer_store(w, scales, off)
                t = t + per_src * NT

    @flyc.jit
    def launch_unpack_q2048_shuffled(
        arg_codes: fx.Int64,
        arg_scales: fx.Int64,
        arg_s0: fx.Int64,
        arg_s1: fx.Int64,
        arg_s2: fx.Int64,
        arg_s3: fx.Int64,
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        arg_f3: fx.Int64,
        i64_src_off: fx.Int64,
        i32_seq: fx.Int32,
        i32_me: fx.Int32,
        i32_rows: fx.Int32,
        arg_guard: fx.Int64,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_codes,
            arg_scales,
            arg_s0,
            arg_s1,
            arg_s2,
            arg_s3,
            arg_f0,
            arg_f1,
            arg_f2,
            arg_f3,
            i64_src_off,
            i32_seq,
            i32_me,
            i32_rows,
            arg_guard,
        ).launch(grid=(grid, 1, 1), block=(NT, 1, 1), stream=stream)

    launch_unpack_q2048_shuffled.kernel_name = name
    return launch_unpack_q2048_shuffled


@functools.cache
def _unpack_kernel(wgs: int, fence: bool):
    return compile_pull_unpack_q2048_shuffled(wgs, fence)


# packed rows (tokens) up to which the release/publish rides in the unpack launch
# (the measured split for the row-major unpack)
FENCE_MAX_TOKENS = 8192


def all_to_all_unpack_q2048_shuffled(
    coll: Collectives,
    x: torch.Tensor,
    wgs: int | None = None,
    fence: bool | None = None,
):
    """The all-to-all of packed rows ``x`` ``[4 rows, 2048 + 64]`` (row block r to rank r), unpacked
    (``reference.unpack_reference``), with the scales in o_proj_full's GEMM layout:
    (codes ``[rows, 8192]`` e4m3, scales ``[ceil(rows / 32) * 32, 256]`` u8, AITER's
    shuffle), or None when ``x`` does not fit the slot (the caller falls back).
    ``fence``: force the publication form (None: ``FENCE_MAX_TOKENS``). ``wgs``
    (None): all 64 fence workgroups pull in the fenced form, 32 pull after a separate
    publication (64 in the fenced form, 4096 tokens dense
    252.7 -> 250.0 us, MoE next to MFMA 338.3 -> 333.9; 64 separate pullers lose 3-9 us
    at 16384 / 32768 tokens)."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("SP unpack uses eager Collectives sequence state")
    x = x.contiguous()
    rows = x.shape[0] // WORLD
    assert (
        x.dtype == torch.uint8 and x.shape == (WORLD * rows, D + D // 32) and rows > 0
    )
    off = coll._stage(x)
    if off is None:
        return None
    p = coll.p
    if fence is None:
        fence = x.shape[0] <= FENCE_MAX_TOKENS
    if wgs is None:
        wgs = FENCE_WGS if fence else UNPACK_WGS
    if fence:
        coll.seq = p.next_seq(coll.set_id)
    else:
        coll._publish_wait()
    codes = torch.empty((rows, WORLD * D), dtype=torch.uint8, device=x.device)
    scales = torch.empty(
        ((rows + 31) // 32 * 32, WORLD * D // 32), dtype=torch.uint8, device=x.device
    )
    block = x.numel() // WORLD
    run_compiled(
        _unpack_kernel(wgs, fence),
        codes.data_ptr(),
        scales.data_ptr(),
        *[ptr + off for ptr in p.pool_ptrs],
        *[f + coll.flag_off for f in p.flag_ptrs],
        p.rank * block,
        coll.seq,
        p.rank,
        rows,
        p.flag_ptrs[p.rank] + coll.flag_off + 16,
        coll.stream,
    )
    return codes.view(torch.float8_e4m3fn), scales


# Single-wave FlyDSL 3-peer 64-bit flag wait replacing 3 sequential hipStreamWaitValue64 CP packets.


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
            dev.wait_until(arg_guard, fa, _load_u64_sys, i64_seq)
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


# 1-launch coalesced 16B-vectorized copy of all 6 MoeInputCompact fields for SdmaSeqParallelHandoffs.
#
# Field row sizes (from handoffs._COMPACT, all multiples of 16 B):
#   f0: 192 B (12 x 16B)  routed MXFP4 scales
#   f1:  16 B ( 1 x 16B)  top-4 weights
#   f2:  16 B ( 1 x 16B)  top-4 ids
#   f3: 6144 B (384 x 16B) shared-expert MXFP8 codes
#   f4: 192 B (12 x 16B)  shared-expert MXFP8 scales
#   f5: 768 B (48 x 16B)  correction bits
#
# One 256-thread workgroup per row copies all 6 fields in 2 vectorized 16B loads + 2 stores.


@functools.cache
def compile_copy6_compact():
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    @flyc.kernel(name="m31_copy6_compact", known_block_size=[NT, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        arg_s0: fx.Int64,
        arg_d0: fx.Int64,
        arg_s1: fx.Int64,
        arg_d1: fx.Int64,
        arg_s2: fx.Int64,
        arg_d2: fx.Int64,
        arg_s3: fx.Int64,
        arg_d3: fx.Int64,
        arg_s4: fx.Int64,
        arg_d4: fx.Int64,
        arg_s5: fx.Int64,
        arg_d5: fx.Int64,
    ):
        r = fx.block_idx.x
        tid = fx.thread_idx.x
        r64 = fx.Int64(r)

        # Pass 1: all 256 threads copy f3[0..4095] (256 x 16B)
        s3r = bo.create_buffer_resource_from_addr(
            arg_s3 + r64 * 6144, num_records_bytes=6144
        )
        d3r = bo.create_buffer_resource_from_addr(
            arg_d3 + r64 * 6144, num_records_bytes=6144
        )
        v3a = Vec(bo.buffer_load(s3r, tid * 4, vec_width=4, dtype=fx.Int32))
        bo.buffer_store(v3a, d3r, tid * 4)

        # Pass 2: waves 0-1 finish f3[4096..6143]; wave 2 copies f5, f0, f1, f2; wave 3 copies f4
        if tid < 128:
            off3b = (256 + tid) * 4
            v3b = Vec(bo.buffer_load(s3r, off3b, vec_width=4, dtype=fx.Int32))
            bo.buffer_store(v3b, d3r, off3b)
        if (tid >= 128) & (tid < 176):
            idx = (tid - 128) * 4
            s5r = bo.create_buffer_resource_from_addr(
                arg_s5 + r64 * 768, num_records_bytes=768
            )
            d5r = bo.create_buffer_resource_from_addr(
                arg_d5 + r64 * 768, num_records_bytes=768
            )
            v5 = Vec(bo.buffer_load(s5r, idx, vec_width=4, dtype=fx.Int32))
            bo.buffer_store(v5, d5r, idx)
        if (tid >= 176) & (tid < 188):
            idx = (tid - 176) * 4
            s0r = bo.create_buffer_resource_from_addr(
                arg_s0 + r64 * 192, num_records_bytes=192
            )
            d0r = bo.create_buffer_resource_from_addr(
                arg_d0 + r64 * 192, num_records_bytes=192
            )
            v0 = Vec(bo.buffer_load(s0r, idx, vec_width=4, dtype=fx.Int32))
            bo.buffer_store(v0, d0r, idx)
        if tid == 188:
            s1r = bo.create_buffer_resource_from_addr(
                arg_s1 + r64 * 16, num_records_bytes=16
            )
            d1r = bo.create_buffer_resource_from_addr(
                arg_d1 + r64 * 16, num_records_bytes=16
            )
            v1 = Vec(bo.buffer_load(s1r, 0, vec_width=4, dtype=fx.Int32))
            bo.buffer_store(v1, d1r, 0)
        if tid == 189:
            s2r = bo.create_buffer_resource_from_addr(
                arg_s2 + r64 * 16, num_records_bytes=16
            )
            d2r = bo.create_buffer_resource_from_addr(
                arg_d2 + r64 * 16, num_records_bytes=16
            )
            v2 = Vec(bo.buffer_load(s2r, 0, vec_width=4, dtype=fx.Int32))
            bo.buffer_store(v2, d2r, 0)
        if (tid >= 192) & (tid < 204):
            idx = (tid - 192) * 4
            s4r = bo.create_buffer_resource_from_addr(
                arg_s4 + r64 * 192, num_records_bytes=192
            )
            d4r = bo.create_buffer_resource_from_addr(
                arg_d4 + r64 * 192, num_records_bytes=192
            )
            v4 = Vec(bo.buffer_load(s4r, idx, vec_width=4, dtype=fx.Int32))
            bo.buffer_store(v4, d4r, idx)

    @flyc.jit
    def launch_copy6_compact(
        i32_rows: fx.Int32,
        arg_s0: fx.Int64,
        arg_d0: fx.Int64,
        arg_s1: fx.Int64,
        arg_d1: fx.Int64,
        arg_s2: fx.Int64,
        arg_d2: fx.Int64,
        arg_s3: fx.Int64,
        arg_d3: fx.Int64,
        arg_s4: fx.Int64,
        arg_d4: fx.Int64,
        arg_s5: fx.Int64,
        arg_d5: fx.Int64,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_rows,
            arg_s0,
            arg_d0,
            arg_s1,
            arg_d1,
            arg_s2,
            arg_d2,
            arg_s3,
            arg_d3,
            arg_s4,
            arg_d4,
            arg_s5,
            arg_d5,
        ).launch(grid=(fx.Int64(i32_rows), 1, 1), block=(NT, 1, 1), stream=stream)

    launch_copy6_compact.kernel_name = "m31_copy6_compact"
    return launch_copy6_compact


@functools.cache
def compile_copy4_routed():
    """Copy the 4 routed-only MoeInput fields (3296 B/row) in one 256-thread pass:
      f0: 3072 B (192 x 16B) routed MXFP4 codes
      f1:  192 B ( 12 x 16B) routed MXFP4 scales
      f2:   16 B (  1 x 16B) top-4 weights
      f3:   16 B (  1 x 16B) top-4 ids
    206 pieces of 16 B fit 256 threads: one load and one store per thread.
    """
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    @flyc.kernel(name="m31_copy4_routed", known_block_size=[NT, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        arg_s0: fx.Int64,
        arg_d0: fx.Int64,
        arg_s1: fx.Int64,
        arg_d1: fx.Int64,
        arg_s2: fx.Int64,
        arg_d2: fx.Int64,
        arg_s3: fx.Int64,
        arg_d3: fx.Int64,
    ):
        r = fx.block_idx.x
        tid = fx.thread_idx.x
        r64 = fx.Int64(r)
        if tid < 192:
            s0r = bo.create_buffer_resource_from_addr(
                arg_s0 + r64 * 3072, num_records_bytes=3072
            )
            d0r = bo.create_buffer_resource_from_addr(
                arg_d0 + r64 * 3072, num_records_bytes=3072
            )
            v0 = Vec(bo.buffer_load(s0r, tid * 4, vec_width=4, dtype=fx.Int32))
            bo.buffer_store(v0, d0r, tid * 4)
        if (tid >= 192) & (tid < 204):
            idx = (tid - 192) * 4
            s1r = bo.create_buffer_resource_from_addr(
                arg_s1 + r64 * 192, num_records_bytes=192
            )
            d1r = bo.create_buffer_resource_from_addr(
                arg_d1 + r64 * 192, num_records_bytes=192
            )
            v1 = Vec(bo.buffer_load(s1r, idx, vec_width=4, dtype=fx.Int32))
            bo.buffer_store(v1, d1r, idx)
        if tid == 204:
            s2r = bo.create_buffer_resource_from_addr(
                arg_s2 + r64 * 16, num_records_bytes=16
            )
            d2r = bo.create_buffer_resource_from_addr(
                arg_d2 + r64 * 16, num_records_bytes=16
            )
            v2 = Vec(bo.buffer_load(s2r, 0, vec_width=4, dtype=fx.Int32))
            bo.buffer_store(v2, d2r, 0)
        if tid == 205:
            s3r = bo.create_buffer_resource_from_addr(
                arg_s3 + r64 * 16, num_records_bytes=16
            )
            d3r = bo.create_buffer_resource_from_addr(
                arg_d3 + r64 * 16, num_records_bytes=16
            )
            v3 = Vec(bo.buffer_load(s3r, 0, vec_width=4, dtype=fx.Int32))
            bo.buffer_store(v3, d3r, 0)

    @flyc.jit
    def launch_copy4_routed(
        i32_rows: fx.Int32,
        arg_s0: fx.Int64,
        arg_d0: fx.Int64,
        arg_s1: fx.Int64,
        arg_d1: fx.Int64,
        arg_s2: fx.Int64,
        arg_d2: fx.Int64,
        arg_s3: fx.Int64,
        arg_d3: fx.Int64,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_rows,
            arg_s0,
            arg_d0,
            arg_s1,
            arg_d1,
            arg_s2,
            arg_d2,
            arg_s3,
            arg_d3,
        ).launch(grid=(fx.Int64(i32_rows), 1, 1), block=(NT, 1, 1), stream=stream)

    launch_copy4_routed.kernel_name = "m31_copy4_routed"
    return launch_copy4_routed


# MXFP8 pack of the attention output for the sequence-parallel all-to-all: bf16 ``[M, 2048]`` row-major ->
# uint8 ``[M, 2112]``, each row its 2048 e4m3 codes, then its 64 e8m0 scale bytes (row-major, one per 32 values). The
# layout ``pull_collectives_ranks4``'s unpacking all-to-alls read (``unpack_reference``).
#
# A wave per row pair (its whole 2048 values), 4 waves per workgroup: lanes 0-31 row 2j, 32-63 row 2j + 1, a lane one
# 16-byte piece (8 values) of each 512-byte block, all eight loads issued up front; per block the 32-value maximum on
# the packed bf16 patterns, completed over the quad with two DPP shuffles, the quantizer's scale byte from the bf16
# pattern of the maximum and 8 codes per lane from ``v_cvt_scalef32_pk_fp8_bf16`` (the arithmetic of
# the quantizer in ``mxfp8_gemm.py``),
# stored as 8 bytes per lane (non-temporal). One lane per group drops its scale byte into the wave's 128 LDS bytes; the
# wave then stores both rows' 64 scale bytes in one dword store (no barrier: only the wave reads its LDS bytes). Rows
# beyond M read zero and store nowhere (buffer resource bounds).

ROW_BYTES = D + D // 32  # 2048 codes + 64 scale bytes
KB = D // 256  # 256-K blocks per row
WAVES = 4  # one row pair each (its whole 2048 values): 8 rows per workgroup
# Non-temporal code stores (the peers pull the slot from memory); plain loads: the attention output is usually still
# in the caches (one-off timing, MI355X, graph replay, FlyDSL vs vLLM's Triton pack, us: 4096 / 8885 / 15745 /
# 32768 rows 3.2 / 8.6 / 15.4 / 30.0 vs 3.8 / 9.1 / 15.0 / 28.8; non-temporal loads 3.9 / 9.7 / 16.8 / 32.6)
NT_STORE = 2


@launcher
def compile_mxfp8_pack_q2048(waves: int = WAVES):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    name = f"seq_parallel_mxfp8_pack_d2048_w{waves}"

    @fx.struct
    class Shared:
        sc: fx.Array[fx.Uint8, 128 * waves, 16]

    @flyc.kernel(name=name, known_block_size=[64 * waves, 1, 1])
    def kernel(X: fx.Tensor, P: fx.Tensor, i32_m: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        half, piece = (
            lane // 32,
            lane % 32,
        )  # row of the pair, 16-byte piece of a 512-byte block
        group = piece // 4  # 32-value group of the 256-value block (0..7)
        x_rsrc = bo.create_buffer_resource(
            X, max_size=False, num_records_bytes=i32_m * (2 * D)
        )
        p_rsrc = bo.create_buffer_resource(
            P, max_size=False, num_records_bytes=i32_m * ROW_BYTES
        )
        row = (bx * waves + wave) * 2 + half
        x_dw = (row * (2 * D) + piece * 16) // 4
        raw = [
            bo.buffer_load(
                x_rsrc, x_dw, vec_width=4, dtype=fx.Int32, soffset_bytes=kb * 512
            )  # fmt: skip
            for kb in range_constexpr(KB)
        ]
        out = row * ROW_BYTES
        # this wave's two rows of scale bytes (64 each) in LDS: written and read by this wave only
        lds_wave = fx.Int32(fx.ptrtoint(smem.sc.ptr)) + wave * 128

        def lds_ptr(byte_off):
            return _llvm.inttoptr(
                ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(lds_wave + byte_off))
            )

        for kb in range_constexpr(KB):
            vals = [Vec(raw[kb])[i] for i in range(4)]
            sb, scale = _e8m0_bf16(_quad_max(_amax_bf16(vals)))
            bo.buffer_store(_quant_bf16(vals, scale), p_rsrc, out + piece * 8, offset_is_bytes=True,
                                    soffset_bytes=kb * 256, cache_modifier=NT_STORE)  # fmt: skip
            if piece % 4 == 0:
                _llvm.StoreOp(
                    _llvm.TruncOp(
                        T.i8, _raw(sb), _llvm.IntegerOverflowFlags.none
                    ).result,
                    lds_ptr(half * 64 + kb * 8 + group),
                )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        if (
            lane < 32
        ):  # lane l: scale dword l % 16 of the pair's row l // 16, both rows in one store
            s_val = fx.Int32(_llvm.load(T.i32, lds_ptr(lane * 4), alignment=4))
            s_row = (bx * waves + wave) * 2 + lane // 16
            bo.buffer_store(
                s_val,
                p_rsrc,
                s_row * ROW_BYTES + D + (lane % 16) * 4,
                offset_is_bytes=True,
            )

    @flyc.jit
    def launch_mxfp8_pack_q2048(
        X: fx.Tensor, P: fx.Tensor, i32_m: fx.Int32, grid: fx.Int32, stream: fx.Stream
    ):
        _ = keyed
        kernel(X, P, i32_m).launch(
            grid=(fx.Int64(grid), 1, 1), block=(64 * waves, 1, 1), stream=stream
        )

    launch_mxfp8_pack_q2048.kernel_name = name
    launch_mxfp8_pack_q2048.rows_per_wg = 2 * waves
    return launch_mxfp8_pack_q2048


@functools.cache
def _pack_launcher(waves: int = WAVES):
    return compile_mxfp8_pack_q2048(waves)


def mxfp8_pack_q2048(
    x: torch.Tensor, out: torch.Tensor | None = None, waves: int = WAVES
) -> torch.Tensor:
    """bf16 ``[M, 2048]`` contiguous -> uint8 ``[M, 2112]`` packed rows (module doc; ``reference.pack_reference``).
    ``out``: a contiguous ``[M, 2112]`` uint8 tensor to write (a pool slot's view), else a new one. One launch."""

    m, d = x.shape
    assert d == D and x.dtype == torch.bfloat16 and x.is_contiguous(), (
        x.shape,
        x.dtype,
    )
    if out is None:
        out = torch.empty((m, ROW_BYTES), dtype=torch.uint8, device=x.device)
    assert (
        out.shape == (m, ROW_BYTES) and out.dtype == torch.uint8 and out.is_contiguous()
    ), (out.shape, out.dtype)
    if m:
        exe = _pack_launcher(waves)
        grid = (m + exe.rows_per_wg - 1) // exe.rows_per_wg
        run_compiled(
            exe,
            x.view(torch.uint8).view(-1),
            out.view(-1),
            m,
            grid,
            torch.cuda.current_stream(),
        )
    return out
