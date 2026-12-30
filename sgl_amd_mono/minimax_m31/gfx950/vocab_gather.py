# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/embedding/vocab_gather_h6144/kernel.py
#   amd_kernels/embedding/vocab_gather_gemma_mxfp8_h6144/kernel.py
#   amd_kernels/embedding/vocab_gather_gemma_mxfp8_h6144/host.py
"""Token embeddings read from four vocabulary shards, optionally normalized and quantized in the same launch."""

import ctypes
import functools
import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from .launch import (
    PRELOAD_HINTS,
    allocation_handle,
    exchange,
    load_hip_runtime,
    open_mem_handle,
    run_compiled,
)
from .stages.device import (
    _block_sum,
    _code_off,
    _codes,
    _e8m0,
    _scale_off,
    _set_fp16_ovfl,
    bf16x8,
    pk_bf16,
    rsqrt_rn,
    swap_xor1,
    wave_sum_lane63,
    xcd_grid,
    xcd_row,
)
from .stages.pull import _load_clean, compile_fence_publish

SOURCES = kernel_sources(__name__)


# Read a vocabulary row directly from its owning rank's immutable bf16 weight.

H = 6144
THREADS = 256
PIECES = 3  # three contiguous 4096-byte pieces of each row


def compile_vocab_gather(id_bits):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    name = f"vocab_gather_ranks4_h6144_i{id_bits}"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        ids: fx.Tensor,
        peers: fx.Tensor,
        out: fx.Tensor,
        rows: fx.Int32,
        shard_vocab: fx.Int32,
    ):
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        row, piece = bx // PIECES, bx % PIECES
        token = fx.Int64(ids[row])
        valid = (token >= 0) & (token < fx.Int64(shard_vocab * 4))
        safe = valid.select(token, fx.Int64(0))
        owner = (safe // fx.Int64(shard_vocab)).to(fx.Int32)
        local = safe % fx.Int64(shard_vocab)
        base = fx.Int64(peers[owner]) + local * (H * 2)
        src = bo.create_buffer_resource_from_addr(base, num_records_bytes=H * 2)
        # Static weights need no system-coherent polling; the ordinary GPU
        # cache also serves repeated token rows in real decode batches.
        v = Vec(
            bo.buffer_load(
                src, piece * 1024 + tx * 4, vec_width=4, dtype=fx.Int32, mask=valid
            )
        )
        # AITER sums one nonzero owner with positive zeros. Its fp32 FTZ
        # turns bf16 subnormals and either signed zero into positive zero.
        clean = []
        for i in range_constexpr(4):
            word = fx.Int32(v[i])
            low = ((word & 0x7F80) == 0).select(fx.Int32(0), word & 0xFFFF)
            high = ((word & 0x7F800000) == 0).select(
                fx.Int32(0), word & fx.Int32(-65536)
            )
            clean.append(low | high)
        v = Vec.from_elements(clean, fx.Int32)
        dst = bo.create_buffer_resource(out, num_records_bytes=rows * H * 2)
        bo.buffer_store(v, dst, row * (H // 2) + piece * 1024 + tx * 4)

    @flyc.jit
    def launch_vocab_gather_h6144(
        ids: fx.Tensor,
        peers: fx.Tensor,
        out: fx.Tensor,
        rows: fx.Int32,
        shard_vocab: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(ids, peers, out, rows, shard_vocab).launch(
            grid=(fx.Int64(rows * PIECES), 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    launch_vocab_gather_h6144.kernel_name = name
    return launch_vocab_gather_h6144


# Gather, normalize and quantize embeddings in the original 12-wave reduction order.

WAVES = H // (8 * 64)


def _lookup_source(arg_ids, arg_peers, row, rows, shard_vocab, id_bits):
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    ir = bo.create_buffer_resource_from_addr(
        arg_ids, num_records_bytes=rows * (id_bits // 8)
    )
    if id_bits == 32:
        token = fx.Int64(
            bo.buffer_load(ir, row, vec_width=1, dtype=fx.Int32, is_scalar=True)
        )
    else:
        lo = fx.Int64(
            bo.buffer_load(ir, row * 2, vec_width=1, dtype=fx.Int32, is_scalar=True)
        )
        hi = fx.Int64(
            bo.buffer_load(ir, row * 2 + 1, vec_width=1, dtype=fx.Int32, is_scalar=True)
        )
        token = (lo & fx.Int64(0xFFFFFFFF)) | (hi << 32)
    valid = (token >= 0) & (token < fx.Int64(shard_vocab * 4))
    safe = valid.select(token, fx.Int64(0))
    owner = (safe // fx.Int64(shard_vocab)).to(fx.Int32)
    local = safe % fx.Int64(shard_vocab)
    pr = bo.create_buffer_resource_from_addr(arg_peers, num_records_bytes=32)
    # AITER's scalar buffer load returns raw i32 dwords regardless of dtype.
    lo = fx.Int64(
        bo.buffer_load(pr, owner * 2, vec_width=1, dtype=fx.Int32, is_scalar=True)
    )
    hi = fx.Int64(
        bo.buffer_load(pr, owner * 2 + 1, vec_width=1, dtype=fx.Int32, is_scalar=True)
    )
    base = (lo & fx.Int64(0xFFFFFFFF)) | (hi << 32)
    return bo.create_buffer_resource_from_addr(
        base + local * (H * 2), num_records_bytes=H * 2
    ), valid


def compile_vocab_gather_gemma_mxfp8(shuffled=False, id_bits=32, compact=False):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    # A physical wave can reduce one or three strided 512-column groups.
    groups = 3 if compact else 1
    waves = WAVES // groups
    threads = waves * 64
    name = (
        f"vocab_gather_gemma_mxfp8_{'tiled' if shuffled else 'rowmajor'}_h6144"
        + f"_i{id_bits}_w{waves}"
    )

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 16]

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        arg_ids: fx.Int64,
        arg_peers: fx.Int64,
        shard_vocab: fx.Int32,
        arg_w: fx.Int64,  # norm weight [H] bf16
        arg_q: fx.Int64,  # codes e4m3 (row-major [m, H] or (16, 16) tiles)
        arg_s: fx.Int64,  # scales u8, AITER layout
        arg_residual: fx.Int64,  # raw embedding residual [m, H] bf16
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_eps: fx.Int32,  # fp32 bits
    ):
        _set_fp16_ovfl()
        tx = fx.thread_idx.x
        row, live = xcd_row(fx.block_idx.x, i32_m)
        if live:
            lane = tx % 64
            wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            nb = H * 2
            xr, valid = _lookup_source(
                arg_ids, arg_peers, row, i32_m, shard_vocab, id_bits
            )
            wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=nb)
            qr = bo.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=i64_q_bytes
            )
            sr = bo.create_buffer_resource_from_addr(
                arg_s, num_records_bytes=i64_s_bytes
            )
            residual_rsrc = bo.create_buffer_resource_from_addr(
                arg_residual + fx.Int64(row) * nb, num_records_bytes=nb
            )
            xv = []
            wv = []
            for c in range_constexpr(groups):
                off = tx * 4 + c * (threads * 4)
                xv.append(bf16x8(_load_clean(xr, off, valid)))
                wv.append(
                    bf16x8(Vec(bo.buffer_load(wr, off, vec_width=4, dtype=fx.Int32)))
                )
            for c in range_constexpr(groups):
                v = xv[c]
                a0 = fx.math.fma(v[0], v[0], v[2] * v[2])
                a1 = fx.math.fma(v[1], v[1], v[3] * v[3])
                b0 = fx.math.fma(v[4], v[4], v[6] * v[6])
                b1 = fx.math.fma(v[5], v[5], v[7] * v[7])
                acc = wave_sum_lane63((a0 + b0) + (a1 + b1))
                if lane == 63:
                    part[wave + c * waves] = acc
            fx.gpu.barrier()
            rstd = rsqrt_rn(
                _block_sum([part[i] for i in range_constexpr(WAVES)]),
                i32_eps.bitcast(fx.Float32),
            )
            for c in range_constexpr(groups):
                y = [
                    (xv[c][i] * rstd) * (wv[c][i] + fx.Float32(1.0))
                    for i in range_constexpr(8)
                ]
                # the standalone quantizer reads the bf16-rounded normed value
                yb = bf16x8(
                    Vec.from_elements(
                        [pk_bf16(y[2 * i], y[2 * i + 1]) for i in range_constexpr(4)],
                        fx.Int32,
                    )
                )
                bo.buffer_store(
                    Vec.from_elements(
                        [
                            pk_bf16(xv[c][2 * i], xv[c][2 * i + 1])
                            for i in range_constexpr(4)
                        ],
                        fx.Int32,
                    ),
                    residual_rsrc,
                    tx * 4 + c * (threads * 4),
                )
                sb, rescale = _e8m0(yb)
                codes = _codes(yb, rescale)  # 2 dwords, column order
                if const_expr(shuffled):
                    # (16, 16) layout: even lanes store their piece's low 8 B plus
                    # the odd lane's high 8 B as one 16 B store; odd lanes idle
                    recv = swap_xor1(codes)
                    piece = Vec.from_elements(
                        [codes[0], codes[1], recv[0], recv[1]], fx.Int32
                    )
                    bo.buffer_store(
                        piece,
                        qr,
                        _code_off(row, tx // 2 + c * (threads // 2)) // 4,
                        mask=(tx % 2) == 0,
                    )
                else:
                    bo.buffer_store(
                        Vec.from_elements(codes, fx.Int32),
                        qr,
                        (row * (H // 4)) + tx * 2 + c * (threads * 2),
                    )
                if (tx % 4) == 0:
                    # one lane per 32-column group stores its scale byte
                    bo.buffer_store(
                        fx.Int32(sb.to(fx.Int32)).to(fx.Int8),
                        sr,
                        _scale_off(row, tx // 4 + c * (threads // 4)),
                        offset_is_bytes=True,
                    )

    @flyc.jit
    def launch(
        arg_ids: fx.Int64,
        arg_peers: fx.Int64,
        shard_vocab: fx.Int32,
        arg_w: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_residual: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_m,
            arg_ids,
            arg_peers,
            shard_vocab,
            arg_w,
            arg_q,
            arg_s,
            arg_residual,
            i64_q_bytes,
            i64_s_bytes,
            i32_eps,
        ).launch(
            grid=(fx.Int64(xcd_grid(i32_m)), 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


# Stateless fused lookup using an existing, published VocabGather mapping.

get_kernel = functools.cache(compile_vocab_gather_gemma_mxfp8)


def vocab_gather_gemma_mxfp8(ids, lookup, weight, eps=1e-6, code_tile_rows=16):
    """Return codes, shuffled scales and the raw BF16 residual.

    ``lookup`` is a live ``VocabGather``. Its immutable peer weight mappings
    remain alive through every eager call and graph replay using this function.
    Code rows use row-major layout at tile 0, or the standard 16x16 layout
    padded to ``code_tile_rows``. Padding rows remain unwritten.
    """
    assert (
        ids.ndim == 1
        and ids.is_contiguous()
        and ids.dtype in (torch.int32, torch.int64)
    )
    assert ids.device == lookup.weight.device == weight.device
    assert (
        weight.shape == (6144,)
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
    )
    assert code_tile_rows >= 0 and code_tile_rows % 16 == 0
    m = ids.numel()
    assert 0 <= m <= 2048
    tile = max(code_tile_rows, 1)
    rows = (m + tile - 1) // tile * tile
    q = torch.empty((rows, 6144), device=ids.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty(
        ((rows + 31) // 32 * 32, 192), device=ids.device, dtype=torch.uint8
    )
    residual = torch.empty((m, 6144), device=ids.device, dtype=torch.bfloat16)
    if m:
        run_compiled(
            get_kernel(
                code_tile_rows > 0, 32 if ids.dtype == torch.int32 else 64, m > 512
            ),
            ids.data_ptr(),
            lookup.peers.data_ptr(),
            lookup.shard_vocab,
            weight.data_ptr(),
            q.data_ptr(),
            scales.data_ptr(),
            residual.data_ptr(),
            q.numel(),
            scales.numel(),
            m,
            struct.unpack("<i", struct.pack("<f", eps))[0],
            torch.cuda.current_stream(),
        )
    return q, scales, residual


def warmup_vocab_gather_gemma_mxfp8(lookup, weight):
    """Compile both physical-wave variants, ID widths and code layouts."""
    for m in (16, 513):
        for dtype in (torch.int32, torch.int64):
            ids = torch.zeros(m, device=weight.device, dtype=dtype)
            for tile in (0, 16):
                vocab_gather_gemma_mxfp8(ids, lookup, weight, code_tile_rows=tile)


# A collective load-time mapping of the four vocabulary shards; no weight copy.


@functools.cache
def _kernel(dtype):
    return compile_vocab_gather(32 if dtype == torch.int32 else 64)


class VocabGather:
    """Keep the checkpoint's bf16 shard on its owner and read it directly.

    Construct once on each of four TP ranks after loading weights. Shards have
    the same vocabulary size, rank order, hidden 6144, and contiguous bf16 data.
    The weights remain alive and immutable until ``close()``. No GPU copy is
    retained. Eager and graph calls launch the same stateless FlyDSL kernel.
    """

    def __init__(self, weight, rank, group):
        assert dist.get_world_size(group) == 4
        assert (
            weight.ndim == 2
            and weight.shape[1] == H
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
        )
        if (
            torch.cuda.current_device() != weight.device.index
            or dist.get_rank(group) != rank
        ):
            raise ValueError("select this rank device before mapping weights")
        self.weight, self.rank, self.group = weight, rank, group
        self.shard_vocab = weight.shape[0]
        # A prior GPU load/preshuffle may leave dirty owner L2 lines. Publish
        # every XCD once before exposing these immutable weights to peers.
        # The arrival counter is local, only the weight allocation is exported.
        ready = torch.zeros(16, dtype=torch.int32, device=weight.device)
        run_compiled(
            compile_fence_publish(), ready.data_ptr(), 1, torch.cuda.current_stream()
        )
        base, handle = allocation_handle(weight.data_ptr())
        torch.cuda.synchronize(weight.device)
        every = exchange(
            (handle, weight.data_ptr() - base, self.shard_vocab), rank, group
        )
        if any(v[2] != self.shard_vocab for v in every):
            raise ValueError("unequal vocabulary shards")
        self.opened = {}
        pointers = []
        for r, (raw, offset, _) in enumerate(every):
            if r == rank:
                pointers.append(weight.data_ptr())
            else:
                if raw not in self.opened:
                    self.opened[raw] = open_mem_handle(raw)
                pointers.append(self.opened[raw] + offset)
        self.peers = torch.tensor(pointers, dtype=torch.int64, device=weight.device)
        torch.cuda.synchronize(weight.device)
        dist.barrier(group=group)

    def normalized(self, ids, weight, eps, projection):
        from .mxfp8_linear import prequant_code_tile_rows

        tile = prequant_code_tile_rows(ids.numel(), *projection.weight.shape)
        return vocab_gather_gemma_mxfp8(ids, self, weight, eps, tile)

    def warm_up_norm(self, weight):

        warmup_vocab_gather_gemma_mxfp8(self, weight)

    def blocker(self, ids):
        if not (
            ids.ndim == 1
            and ids.is_contiguous()
            and ids.dtype in (torch.int32, torch.int64)
            and ids.device == self.weight.device
        ):
            return "expected contiguous token IDs on the embedding device"
        return None

    def __call__(self, ids):
        if reason := self.blocker(ids):
            raise ValueError(reason)
        m = ids.numel()
        out = torch.empty((m, H), dtype=torch.bfloat16, device=ids.device)
        if m:
            run_compiled(
                _kernel(ids.dtype),
                ids,
                self.peers,
                out,
                m,
                self.shard_vocab,
                torch.cuda.current_stream(),
            )
        return out

    def warm_up(self):
        for dtype in (torch.int32, torch.int64):
            self(torch.zeros(1, dtype=dtype, device=self.weight.device))

    def close(self):
        torch.cuda.synchronize(self.weight.device)
        dist.barrier(group=self.group)
        hip = load_hip_runtime()
        hip.hipIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
        for p in self.opened.values():
            rc = hip.hipIpcCloseMemHandle(ctypes.c_void_p(p))
            assert rc == 0, rc
        self.opened.clear()


def prepare(group, weight):
    """Map four BF16 embedding shards without duplicating the weights.

    Gather rows in token order without arithmetic or rounding.
    test_minimax_m31_vocab_gather.py is exact across shard boundaries."""

    if dist.get_world_size(group) != 4:
        return "vocabulary gather requires four peers"
    rank = dist.get_rank(group)
    descriptor = None
    if (
        weight is not None
        and weight.ndim == 2
        and weight.shape[1] == H
        and weight.is_contiguous()
        and weight.dtype == torch.bfloat16
        and weight.device.index == torch.cuda.current_device()
    ):
        descriptor = tuple(weight.shape)
    shapes = exchange(descriptor, rank, group)
    if None in shapes or len(set(shapes)) != 1:
        return "expected identical local BF16 embedding shards on all peers"
    return VocabGather(weight, rank, group)
