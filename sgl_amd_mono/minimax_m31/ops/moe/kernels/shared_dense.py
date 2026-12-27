# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MXFP8 shared expert with a fused gate/up projection and a BF16 down projection."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import buffer_ops
from ...common.launch import run_compiled
from ...common.warm_up import launcher
from ...gemm.kernels.four_wave import compile_mxfp8_gemm_4w
from .shared_gate import compile_gate_up

SOURCES = kernel_sources(__name__)


@functools.cache
@launcher
def _shuffle_scales(k):
    """Row-major e8m0 scales [m, k / 32] -> AITER's shuffled layout (``_scale_off``), rows padded to 32."""
    keyed = key_tuple(locals(), SOURCES)
    sc = k // 32
    kt = k // 256

    @flyc.kernel(name=f"shared_scale_row_to_tiles_k{k}", known_block_size=[256, 1, 1])
    def kernel(S: fx.Tensor, O: fx.Tensor, m: fx.Int32):
        t = fx.thread_idx.x
        b = fx.block_idx.x
        row = (b // kt) * 32 + (t // 4) % 16 + (t % 2) * 16
        col = (b % kt) * 8 + (t // 64) + (t % 4 // 2) * 4
        sr = buffer_ops.create_buffer_resource(
            S, max_size=False, num_records_bytes=m * sc
        )
        out = buffer_ops.create_buffer_resource(
            O, max_size=False, num_records_bytes=((m + 31) // 32 * 32) * sc
        )
        v = buffer_ops.buffer_load(sr, row * sc + col, vec_width=1, dtype=fx.Int8)
        buffer_ops.buffer_store(v, out, b * 256 + t, offset_is_bytes=True)

    @flyc.jit
    def launch_shared_scales_to_tiles(
        S: fx.Tensor, O: fx.Tensor, m: fx.Int32, stream: fx.Stream
    ):
        _ = keyed
        kernel(S, O, m).launch(
            grid=(((m + 31) // 32) * kt, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch_shared_scales_to_tiles


@functools.cache
def _gemm1(tiles=(4, 4), *, schedule="deferred"):
    if tiles != (4, 4) and schedule != "write_through":
        schedule = "deferred"
    return compile_gate_up(tiles=tiles, schedule=schedule)


@functools.cache
@launcher
def _gemm2(tiles=(4, 4), *, nt=False):
    return compile_mxfp8_gemm_4w(K=768, tiles=tiles, store_nt=nt)


# nt bf16 output stores (same bits, kernel suffix _nt): entry -0.4..-1.0% at 4096-32768, -0.1..-0.5% at 1025-3072
SHARED_GEMM2_NT_FROM = 2048


def _gemm2_nt_for(m):
    return m >= SHARED_GEMM2_NT_FROM


def _gemm1_schedule_for(m):
    # six 256-column gate/up parent tiles per 256 rows: at most 252 tiles through 10752 rows, above that a
    # workgroup owns two
    return "single" if 1025 <= m <= 10752 else "early" if m > 10752 else "deferred"


def shared_dense(q, s, w, *, config=((4, 4), (4, 4)), scales_tiled=False, stream=None):
    """The shared expert's bf16 output [m, 6144] from ``shared_quant``'s codes ``q`` and scales ``s``.

    Args:
        scales_tiled: ``s`` is already in the shuffled layout (``_shuffle_scales``).
        stream: launch there; the buffers still come from the current stream's allocator pool and are recorded on
            ``stream`` (the shared expert's side stream).
    """
    m = q.shape[0]
    side = stream is not None and stream != torch.cuda.current_stream()
    if stream is None:
        stream = torch.cuda.current_stream()
    if scales_tiled:
        ss = s
    else:
        ss = torch.empty(((m + 31) // 32 * 32, 192), device=q.device, dtype=torch.uint8)
        if side:
            ss.record_stream(stream)
        run_compiled(_shuffle_scales(6144), s.view(-1), ss.view(-1), m, stream)
    hq = torch.empty((m, 768), device=q.device, dtype=torch.uint8)
    hs = torch.empty(((m + 31) // 32 * 32, 24), device=q.device, dtype=torch.uint8)
    out = torch.empty((m, 6144), device=q.device, dtype=torch.bfloat16)
    if side:
        for t in (hq, hs, out):
            t.record_stream(stream)
    i8 = lambda t: t.view(torch.int8).view(-1)
    g1, g2 = (
        _gemm1(config[0], schedule=_gemm1_schedule_for(m)),
        _gemm2(config[1], nt=_gemm2_nt_for(m)),
    )
    p1 = ((m + 255) // 256) * 6
    p2 = ((m + 255) // 256) * 24
    n1 = ((p1 + 7) // 8 * 8 if g1.sub_split > 1 else p1) * g1.sub_split
    n2 = ((p2 + 7) // 8 * 8 if g2.sub_split > 1 else p2) * g2.sub_split
    run_compiled(
        g1,
        i8(q),
        i8(w.w13),
        i8(hq),
        hs.view(-1),
        ss.view(-1),
        w.s13.view(-1),
        m,
        1536,
        0,
        n1,
        stream,
    )
    run_compiled(
        g2,
        i8(hq),
        i8(w.w2),
        out.view(-1),
        hs.view(-1),
        w.s2.view(-1),
        m,
        6144,
        0,
        n2,
        stream,
    )
    return out


# ---- the full shared expert on every rank (I=3072, H=6144) for local SP prefill ----

_I_FULL = 3072


class SharedFullWeights:
    """Replicated full TP1 shared expert weights (w13 [6144, 6144], w2 [6144, 3072]) in 4-wave layout."""

    __slots__ = ("w13", "s13", "w2", "s2")

    def __init__(self, w13, s13, w2, s2):
        self.w13, self.s13, self.w2, self.s2 = w13, s13, w2, s2

    @classmethod
    def from_row_major(cls, w13, s13, w2, s2):
        """From full row-major e4m3 w13 [6144, 6144] (3072 gate then 3072 up) and w2 [6144, 3072]."""
        assert w13.shape == (2 * _I_FULL, 6144) and w2.shape == (6144, _I_FULL), (
            w13.shape,
            w2.shape,
        )
        assert s13.shape == (2 * _I_FULL, 192) and s2.shape == (6144, _I_FULL // 32), (
            s13.shape,
            s2.shape,
        )
        v13 = (
            w13.view(torch.uint8)
            .reshape(384, 16, 96, 4, 16)
            .permute(0, 2, 3, 1, 4)
            .contiguous()
        )
        b13 = (
            s13.view(torch.uint8)
            .reshape(192, 2, 16, 24, 2, 4)
            .permute(0, 3, 5, 2, 4, 1)
            .contiguous()
        )
        v2 = (
            w2.view(torch.uint8)
            .reshape(384, 16, 48, 4, 16)
            .permute(0, 2, 3, 1, 4)
            .contiguous()
        )
        b2 = (
            s2.view(torch.uint8)
            .reshape(192, 2, 16, 12, 2, 4)
            .permute(0, 3, 5, 2, 4, 1)
            .contiguous()
        )
        return cls(v13, b13, v2, b2)


@functools.cache
def _gemm1_full(tiles=(4, 2)):
    return compile_gate_up(tiles=tiles, schedule="deferred")


@functools.cache
@launcher
def _gemm2_full(tiles=(4, 4), *, nt=True):
    return compile_mxfp8_gemm_4w(K=_I_FULL, tiles=tiles, store_nt=nt)


def shared_dense_full(q, s, w_full, *, scales_tiled=False, stream=None):
    """Run replicated TP1 shared expert locally on [m, 6144] MXFP8 codes/scales -> [m, 6144] bf16."""
    m = q.shape[0]
    cur = torch.cuda.current_stream(q.device)
    side = stream is not None and stream != cur
    if stream is None:
        stream = cur
    if scales_tiled:
        ss = s
    else:
        ss = torch.empty(((m + 31) // 32 * 32, 192), device=q.device, dtype=torch.uint8)
        if side:
            ss.record_stream(stream)
        run_compiled(_shuffle_scales(6144), s.view(-1), ss.view(-1), m, stream)
    hq = torch.empty((m, _I_FULL), device=q.device, dtype=torch.uint8)
    hs = torch.empty(
        ((m + 31) // 32 * 32, _I_FULL // 32), device=q.device, dtype=torch.uint8
    )
    out = torch.empty((m, 6144), device=q.device, dtype=torch.bfloat16)
    if side:
        for t in (q, s, hq, hs, out):
            t.record_stream(stream)
    i8 = lambda t: t.view(torch.int8).view(-1)
    g1 = _gemm1_full((4, 2))
    g2 = _gemm2_full((4, 2) if m <= 1024 else (4, 4), nt=True)
    p1 = ((m + 255) // 256) * (_I_FULL // 128)
    p2 = ((m + 255) // 256) * (6144 // 256)
    n1 = ((p1 + 7) // 8 * 8 if g1.sub_split > 1 else p1) * g1.sub_split
    n2 = ((p2 + 7) // 8 * 8 if g2.sub_split > 1 else p2) * g2.sub_split
    run_compiled(
        g1,
        i8(q),
        i8(w_full.w13),
        i8(hq),
        hs.view(-1),
        ss.view(-1),
        w_full.s13.view(-1),
        m,
        2 * _I_FULL,
        0,
        n1,
        stream,
    )
    run_compiled(
        g2,
        i8(hq),
        i8(w_full.w2),
        out.view(-1),
        hs.view(-1),
        w_full.s2.view(-1),
        m,
        6144,
        0,
        n2,
        stream,
    )
    return out


@functools.cache
def warm_up_shared_dense_full(device):
    """Compile the replicated shared-expert kernels once before serving."""
    dev = torch.device(device)
    stream = torch.cuda.current_stream(dev)
    w_dummy = SharedFullWeights(
        torch.zeros((384, 96, 4, 16, 16), dtype=torch.uint8, device=dev),
        torch.full((192, 24, 4, 16, 2, 2), 127, dtype=torch.uint8, device=dev),
        torch.zeros((384, 48, 4, 16, 16), dtype=torch.uint8, device=dev),
        torch.full((192, 12, 4, 16, 2, 2), 127, dtype=torch.uint8, device=dev),
    )
    for m in (1024, 2048):
        q = torch.zeros((m, 6144), dtype=torch.uint8, device=dev)
        s = torch.full((m, 192), 127, dtype=torch.uint8, device=dev)
        shared_dense_full(q, s, w_dummy, stream=stream)
    torch.cuda.synchronize(dev)
