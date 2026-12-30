# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/prefill_h6144_i768.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/experts_a4w4.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/experts_a4w4_bm128.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/shared_expert.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/prepared_input.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/router_gemm_topk_mxfp4_mxfp8_quant.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/chain.py
"""Routed MXFP4 experts (H6144, I768, E128, top 4) with the shared MXFP8 expert, dispatched by token count."""

import functools
import os
import struct
from dataclasses import dataclass

import torch

from sgl_amd_mono.common.operators import Prepared, lookup

from .launch import run_compiled
from .stages.expert_common import _NUM_XCDS
from .stages.expert_sort import max_sorted_rows, moe_sort_a16w4
from .stages.router import get_router, get_sorted, router_config
from .stages.shared_expert import (
    SharedFullWeights,
    shared_quant,
    warm_up_shared_dense_full,
)
from .tables import (
    ROUTER_QUANT_FROM,
    SHARED_DENSE,
    SHARED_DUAL_QUANT,
    SMALL_MAX,
    TOPK,
    router_quant_placement,
    variant_for,
)
from .warm_up import entry

# What the BM128 and BM256 expert hosts share (H 6144, I 768 per rank): ``Mxfp4PrefillScales``, the expert scales every
# host reads (the weights are the bytes of ``layout``, one copy per layer), and GEMM2's column chunks and grid.

H, I = 6144, 768  # noqa: E741

# GEMM2's column chunks per m-tile at every row count: 4 n-tiles of 256 columns each
GEMM2_N_SPLIT = 6


def gemm2_grid(num_m_blocks: int, n_split: int) -> int:
    """Workgroups to launch: every (m-tile, chunk) of the allocation rounded up to the 8 XCDs (the kernel drops the
    fully padded tail tiles at run time)."""
    return (num_m_blocks * n_split + _NUM_XCDS - 1) // _NUM_XCDS * _NUM_XCDS


@dataclass
class Mxfp4PrefillScales:
    """A layer's routed-expert e8m0 scales for the FP4 kernels: W13 gate / up interleaved and aiter-shuffled
    (``interleave_w13_scales``), W2 aiter-shuffled (``e8m0_shuffle``)."""

    w13: torch.Tensor
    w2: torch.Tensor

    @classmethod
    def from_row_major(
        cls, w13_scale: torch.Tensor, w2_scale: torch.Tensor
    ) -> "Mxfp4PrefillScales":
        """From the checkpoint's row-major e8m0 ``[E, 2I, H/32]`` (gate rows, then up rows) and ``[E, H, I/32]``."""
        from .launch import e8m0_shuffle
        from .stages.expert_common import interleave_w13_scales

        e = w13_scale.shape[0]
        w13 = e8m0_shuffle(w13_scale.reshape(e * 2 * I, -1)).view(e, 2 * I, -1)
        w2 = e8m0_shuffle(w2_scale.reshape(e * H, -1)).view(e, H, -1)
        return cls(interleave_w13_scales(w13.view(torch.uint8)), w2.view(torch.uint8))


# The W4A4 expert host on 256-row blocks (from 4097 tokens): the routing sort writes GEMM1's tile map
# (``moe_sort_count_all`` to ``SORT_COUNT_ALL_MAX_TOKENS``, ``moe_sort_tile_map`` above), the scale sort runs
# without tile-map CTAs, then the persistent GEMM1 + GEMM2 run in one launch or two.

BM256 = 256

# one-launch sort to here: sort + scale sort -1.7 us at 8192, +0.9 at 16384, +9.1 at 32768 vs the two-launch sort
SORT_COUNT_ALL_MAX_TOKENS = 8192


@functools.cache
def _gemm1(num_experts):
    from .stages.expert_gemm import compile_moe_gemm1_mxfp4_h6144_i768

    return compile_moe_gemm1_mxfp4_h6144_i768(E=num_experts, BLOCK_M=BM256)


@functools.cache
def _gemm2(num_experts, topk, n_split):
    from .stages.expert_gemm import compile_down

    return compile_down(E=num_experts, topk=topk, n_split=n_split)


# one launch (both GEMMs skip a 256-row tile's upper half at <= 128 routes) wins at 4097-8192, two above
BM256_GEMM12_TOKENS = (4097, 8192)
# its GEMM2 skips each wave's wholly padded 16-row epilogue groups to here: faster at 4097-7168, +0.4..0.6 us at 8192
GEMM12_EPILOGUE_GROUPS_MAX_TOKENS = 7424


def gemm12_for_bm256(n_tokens: int) -> bool:
    return BM256_GEMM12_TOKENS[0] <= n_tokens <= BM256_GEMM12_TOKENS[1]


@functools.cache
def _gemm12_bm256(num_experts, topk, n_split, epilogue_groups=False):
    from .stages.expert_gemm import compile_moe_gemm12_mxfp4_h6144_i768

    return compile_moe_gemm12_mxfp4_h6144_i768(
        E=num_experts,
        topk=topk,
        n_split=n_split,
        bm=256,
        epilogue_groups=epilogue_groups,
    )


def a4w4_experts_bm256(
    x_quant: tuple[torch.Tensor, torch.Tensor],
    w13: torch.Tensor,
    w2: torch.Tensor,
    scales: Mxfp4PrefillScales,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    between=None,
) -> torch.Tensor:
    """The slots ``topk_weights[:, k] * expert_{topk_ids[:, k]}(x)``, bf16 [n, topk, H], for the MXFP4 input ``x_quant``
    = (e2m1 codes [n, H/2], e8m0 [n, H/32], row-major); deterministic (no atomics into outputs)."""
    from .stages.expert_common import tile_map_grid
    from .stages.expert_sort import (
        SortBuffers,
        moe_sort_count_all,
        moe_sort_tile_map,
        scale_sort_tile_map,
    )

    xq, xs = x_quant
    n = xq.shape[0]
    num_experts = w13.shape[0]
    topk = topk_ids.shape[1]
    dev = xq.device
    stream = torch.cuda.current_stream()
    n_split = GEMM2_N_SPLIT
    b = SortBuffers.allocate(n, num_experts, topk, BM256, dev)
    ids32 = topk_ids.to(torch.int32).contiguous()
    w32 = topk_weights.to(torch.float32).contiguous()
    nmb = b.max_sorted // BM256
    rows = nmb * BM256
    grid1 = tile_map_grid(nmb, I)
    tile_map = torch.empty((grid1 + 1,), dtype=torch.int32, device=dev)
    one_launch = n <= SORT_COUNT_ALL_MAX_TOKENS
    if one_launch:
        moe_sort_count_all(b, ids32, w32, tile_map, grid1, n, E=num_experts, I=I)
    else:
        moe_sort_tile_map(b, ids32, w32, tile_map, grid1, n, E=num_experts)
    a_s = torch.empty(
        ((b.sorted_ids.shape[0] + 31) // 32 * 32, H // 32),
        dtype=torch.uint8,
        device=dev,
    )
    scale_sort_tile_map(
        xs,
        b.sorted_ids,
        b.sorted_expert_ids,
        b.num_valid_ids,
        a_s,
        tile_map,
        grid1,
        n,
        BM256,
        with_tile_map=False,
    )
    hq = torch.empty((rows, I // 2), dtype=torch.uint8, device=dev)
    hs = torch.empty((rows * (I // 32),), dtype=torch.uint8, device=dev)
    partials = torch.empty((n * topk, H), dtype=torch.bfloat16, device=dev)
    if between is None and gemm12_for_bm256(n):
        assert nmb <= _GEMM12_MAX_BLOCKS
        run_compiled(
            _gemm12_bm256(
                num_experts, topk, n_split, n <= GEMM12_EPILOGUE_GROUPS_MAX_TOKENS
            ),
            xq.view(-1),
            w13.view(torch.uint8).view(torch.int64).view(-1),
            hq.view(-1),
            a_s.view(-1),
            scales.w13.view(-1),
            hs,
            b.sorted_ids,
            b.sorted_expert_ids,
            n,
            nmb,
            int(a_s.numel()),
            tile_map,
            grid1,
            w2.view(torch.uint8).view(torch.int64).view(-1),
            partials.view(-1),
            scales.w2.view(-1),
            b.sorted_weights,
            b.num_valid_ids,
            gemm12_ready_counters(dev).data_ptr(),
            gemm2_grid(nmb, n_split),
            stream,
        )
        partials = partials.view(n, topk, H)
        return partials
    run_compiled(
        _gemm1(num_experts),
        xq.view(-1),
        w13.view(torch.uint8).view(torch.int64).view(-1),
        hq.view(-1),
        a_s.view(-1),
        scales.w13.view(-1),
        hs,
        b.sorted_ids,
        b.sorted_expert_ids,
        n,
        nmb,
        int(a_s.numel()),
        tile_map,
        grid1,
        stream,
    )
    if between is not None:
        between()
    run_compiled(
        _gemm2(num_experts, topk, n_split),
        hq.view(-1),
        w2.view(torch.uint8).view(torch.int64).view(-1),
        partials.view(-1),
        hs,
        scales.w2.view(-1),
        b.sorted_ids,
        b.sorted_expert_ids,
        b.sorted_weights,
        b.num_valid_ids,
        n,
        nmb,
        gemm2_grid(nmb, n_split),
        stream,
    )
    partials = partials.view(n, topk, H)
    return partials


# The W4A4 expert host on 128-row blocks (513-4096 tokens; 449-3583 with the shared expert): one routing-sort launch
# writes the tile map and, to ``SORT_SCALES_MAX_TOKENS``, the sorted scale tiles (``moe_sort_scales_all``), then
# GEMM1 + GEMM2 run in one launch, which can carry the shared expert too.

BM128 = 128


# the sort writes the scale tiles too (one launch): -1.1..-1.6 us at 513-2048, -0.7 at 4096; +1.4 at 8192 (BM256 host)
SORT_SCALES_MAX_TOKENS = 4096


def sort_writes_scales(n_tokens: int) -> bool:
    return n_tokens <= SORT_SCALES_MAX_TOKENS


# one launch at every row count of this host; not below 513: the fused launch is not deterministic at 1-17 tokens
BM128_GEMM12_TOKENS = (513, 4096)
# Above this point the routed block count determines CTA occupancy.
GEMM12_ADAPTIVE_FROM = 3584


def gemm12_for_bm128(n_tokens: int) -> bool:
    return BM128_GEMM12_TOKENS[0] <= n_tokens <= BM128_GEMM12_TOKENS[1]


@functools.cache
def _gemm12_bm128(num_experts, topk, n_split, n_tokens=2049, *, adaptive=False):
    from .stages.expert_gemm import compile_moe_gemm12_mxfp4_h6144_i768

    return compile_moe_gemm12_mxfp4_h6144_i768(
        E=num_experts,
        topk=topk,
        n_tokens=n_tokens,
        n_split=n_split,
        adaptive=adaptive,
    )


@functools.cache
def _gemm12_shared(n_tokens, adaptive, nt):
    from .stages.expert_gemm import compile_moe_gemm12_mxfp4_shared_mxfp8_h6144_i768

    return compile_moe_gemm12_mxfp4_shared_mxfp8_h6144_i768(
        n_tokens=n_tokens, adaptive=adaptive, shared_nt=nt
    )


# m-block counters of the fused GEMM1 + GEMM2 launch (ready + consumer count per block, 256 B apart), zeroed once per device; every call
# leaves them at zero
_GEMM12_MAX_BLOCKS = 2048  # 1494 BM256 blocks at 87381 tokens
_ready: dict = {}


def gemm12_ready_counters(device):
    from .stages.expert_common import READY_STRIDE

    key = torch.device(device).index
    if key not in _ready:
        _ready[key] = torch.zeros(
            (_GEMM12_MAX_BLOCKS * READY_STRIDE // 4,), dtype=torch.int32, device=device
        )
    return _ready[key]


def a4w4_experts_bm128(
    x_quant: tuple[torch.Tensor, torch.Tensor],
    w13: torch.Tensor,
    w2: torch.Tensor,
    scales: Mxfp4PrefillScales,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    shared=None,
) -> torch.Tensor:
    """The slots ``topk_weights[:, k] * expert_{topk_ids[:, k]}(x)``, bf16 [n, topk, H], for the MXFP4 input ``x_quant``
    = (e2m1 codes [n, H/2], e8m0 [n, H/32], row-major); deterministic (no atomics into outputs).

    With ``shared=(FP8 codes, tiled scales, SharedWeights)`` (449-3583 rows) it returns ``(partials, shared)`` from the
    combined persistent launch, which borrows the otherwise unused last ready-arena slot: the routed blocks stay below
    that slot and every call restores both shared metadata words to zero.
    """
    from .stages.expert_common import tile_map_grid
    from .stages.expert_sort import (
        SortBuffers,
        moe_sort_count_all,
        moe_sort_scales_all,
        scale_sort_tile_map,
    )

    xq, xs = x_quant
    n = xq.shape[0]
    num_experts = w13.shape[0]
    topk = topk_ids.shape[1]
    dev = xq.device
    stream = torch.cuda.current_stream()
    n_split = GEMM2_N_SPLIT
    # canonical rows dedupe the probe and padding-epilogue variants
    probe_rows = 513 if n <= 1536 else (1537 if n <= 2048 else 2049)
    b = SortBuffers.allocate(n, num_experts, topk, BM128, dev)
    nmb = b.max_sorted // BM128
    rows = nmb * BM128
    grid1 = tile_map_grid(nmb, I)
    tile_map = torch.empty((grid1 + 1,), dtype=torch.int32, device=dev)
    ids32 = topk_ids.to(torch.int32).contiguous()
    w32 = topk_weights.to(torch.float32).contiguous()
    a_s = torch.empty(
        ((b.sorted_ids.shape[0] + 31) // 32 * 32, H // 32),
        dtype=torch.uint8,
        device=dev,
    )
    if sort_writes_scales(n):
        moe_sort_scales_all(
            b, ids32, w32, xs, a_s, tile_map, grid1, n, E=num_experts, I=I
        )
    else:
        moe_sort_count_all(b, ids32, w32, tile_map, grid1, n, E=num_experts, I=I)
        scale_sort_tile_map(
            xs, b.sorted_ids, b.sorted_expert_ids, b.num_valid_ids,
            a_s, tile_map, grid1, n, BM128, with_tile_map=False,
        )  # fmt: skip
    hq = torch.empty((rows, I // 2), dtype=torch.uint8, device=dev)
    hs = torch.empty((rows * (I // 32),), dtype=torch.uint8, device=dev)
    partials = torch.empty((n * topk, H), dtype=torch.bfloat16, device=dev)
    shared_args = ()
    if shared is not None:
        assert (
            256 <= n <= 4096 and nmb < _GEMM12_MAX_BLOCKS
        )  # bit-equal with epilogue_groups from 256 rows
        q8, s8, sw = shared
        hq8 = torch.empty((n, 768), device=dev, dtype=torch.uint8)
        hs8 = torch.empty(((n + 31) // 32 * 32, 24), device=dev, dtype=torch.uint8)
        shared_out = torch.empty((n, 6144), device=dev, dtype=torch.bfloat16)
        p1 = ((n + 255) // 256) * 6
        if n <= 1536:
            p1 = ((p1 + 7) // 8 * 8) * 2
        shared_args = (
            q8.view(torch.int8).view(-1),
            s8.view(-1),
            sw.w13.view(torch.int8).view(-1),
            sw.s13.view(-1),
            hq8.view(-1),
            hs8.view(-1),
            sw.w2.view(torch.int8).view(-1),
            sw.s2.view(-1),
            shared_out.view(-1),
            gemm12_ready_counters(dev).data_ptr() + (_GEMM12_MAX_BLOCKS - 1) * 256,
            (p1 + 7) // 8 * 8,
            min(((n + 255) // 256) * 24, 256),
        )
    assert (gemm12_for_bm128(n) or shared is not None) and nmb <= _GEMM12_MAX_BLOCKS
    run_compiled(
        (
            _gemm12_bm128(
                num_experts,
                topk,
                n_split,
                probe_rows,
                adaptive=n >= GEMM12_ADAPTIVE_FROM,
            )
            if shared is None
            else _gemm12_shared(probe_rows, n >= GEMM12_ADAPTIVE_FROM, n >= 2048)
        ),
        xq.view(-1),
        w13.view(torch.uint8).view(torch.int64).view(-1),
        hq.view(-1),
        a_s.view(-1),
        scales.w13.view(-1),
        hs,
        b.sorted_ids,
        b.sorted_expert_ids,
        n,
        nmb,
        int(a_s.numel()),
        tile_map,
        grid1,
        w2.view(torch.uint8).view(torch.int64).view(-1),
        partials.view(-1),
        scales.w2.view(-1),
        b.sorted_weights,
        b.num_valid_ids,
        gemm12_ready_counters(dev).data_ptr(),
        *shared_args,
        gemm2_grid(nmb, n_split),
        stream,
    )
    partials = partials.view(n, topk, H)
    if shared is not None:
        return partials, shared_out
    return partials


# Fused routed and shared experts through 768 rows.


def a4w4_experts_small(
    x_quant, w13, w2, scales, topk_weights, topk_ids, *, shared, id_rows=False
):
    xq, xs = x_quant
    n = xq.shape[0]
    if not 1 <= n <= 768 or (id_rows and n not in (32, 64)):
        raise ValueError("invalid fused MoE row count")

    if n <= 16:
        rows = n * 4 * 16
        wt = topk_weights.view(-1)
    elif id_rows:
        rows = max_sorted_rows(n, 128, 4, 16)
        eids = torch.empty(rows // 16 + 1, device=xq.device, dtype=torch.int32)
        nv = torch.empty(rows, device=xq.device, dtype=torch.int32)
        ids, wt = topk_ids.view(-1), topk_weights.view(-1)
    else:
        ids, wt, eids, nv = moe_sort_a16w4(
            topk_ids, topk_weights, 128, 32, pair_meta=True
        )
        rows = ids.numel()
    q = torch.empty((rows, 384), device=xq.device, dtype=torch.uint8)
    s = torch.empty((rows, 24), device=xq.device, dtype=torch.uint8)
    out = torch.empty((n, 4, 6144), device=xq.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream()
    q8, s8, sw = shared
    hq = torch.empty((n, 768), device=xq.device, dtype=torch.uint8)
    hs = torch.empty((n, 24), device=xq.device, dtype=torch.uint8)
    sh_out = torch.empty((n, 6144), device=xq.device, dtype=torch.bfloat16)

    if n <= 16:
        from .stages.expert_fused import a4w4_experts_inline_fused

        return a4w4_experts_inline_fused(
            xq,
            xs,
            w13,
            w2,
            scales,
            topk_ids,
            wt,
            q8,
            s8,
            sw,
            rows=rows,
            q=q,
            s=s,
            out=out,
            hq=hq,
            hs=hs,
            sh_out=sh_out,
            stream=stream,
        )

    if id_rows:
        from .stages.expert_sort import compile_id_down, compile_id_gate

        _sh_bm = n // 2
        _id_sh_tn = 128 if n == 32 else 256
        _up = compile_id_gate(_sh_bm)
        _down = compile_id_down(_sh_bm, _id_sh_tn)
        run_compiled(
            _up,
            xq.view(-1),
            xs.view(torch.uint8).view(-1),
            w13.view(-1),
            scales.w13.view(-1),
            q.view(-1),
            s.view(-1),
            ids,
            eids,
            nv,
            q8.view(-1),
            s8.view(-1),
            sw.w13.view(-1),
            sw.s13.view(-1),
            hq.view(-1),
            hs.view(-1),
            n,
            rows,
            48,
            stream,
        )
        _nsh_down = (n + _sh_bm - 1) // _sh_bm * (6144 // _id_sh_tn)
        run_compiled(
            _down,
            q.view(-1),
            s.view(-1),
            w2.view(-1),
            scales.w2.view(-1),
            out.view(-1),
            nv,
            wt,
            eids,
            hq.view(-1),
            hs.view(-1),
            sw.w2.view(-1),
            sw.s2.view(-1),
            sh_out.view(-1),
            n,
            rows,
            _nsh_down,
            stream,
        )
        return out, sh_out

    from .stages.expert_fused import a4w4_experts_fused_kw

    _sh_kw = 4 if n <= 128 else (2 if n <= 224 else 1)
    _kw1 = 2 if 225 <= n <= 304 else 1
    return a4w4_experts_fused_kw(
        xq,
        xs,
        w13,
        w2,
        scales,
        ids,
        wt,
        eids,
        nv,
        q8,
        s8,
        sw,
        rows=rows,
        q=q,
        s=s,
        out=out,
        hq=hq,
        hs=hs,
        sh_out=sh_out,
        stream=stream,
        kw1=_kw1,
        tn2=512,
        w_cm=2,
        ws_cm=0,
        sh_cm=0,
        pf2_g1=False,
        pf2_g2=True,
        sh_kw=_sh_kw,
        sh_bm=32,
        sh_tn2=512,
        sh_spread=True,
    )


# Shared H6144 I768 expert: MXFP8 activations, weights and MFMA at every M.

# One side stream per device (``shared_parallel_for``), shared by every layer's SharedWeights: torch's caching
# allocator keeps one block pool per stream, and per-layer streams hold ~20 GiB of shared-expert outputs per rank
# under DBO until the allocator retries (sync + free every segment).
_SIDE_STREAMS = {}


def side_stream(device):
    """The shared expert's side stream of ``device`` (created on first use)."""
    device = torch.device(device)
    index = torch.cuda.current_device() if device.index is None else device.index
    stream = _SIDE_STREAMS.get(index)
    if stream is None:
        stream = _SIDE_STREAMS[index] = torch.cuda.Stream(
            device=torch.device("cuda", index)
        )
    return stream


# During overlap the shared expert stays on the stream chosen by the caller.
_dbo_query = None


def set_dbo_query(query) -> None:
    """``query()`` -> whether the current call runs inside a DBO microbatch; None disables overlap."""
    global _dbo_query
    _dbo_query = query


def _in_dbo() -> bool:
    return _dbo_query is not None and bool(_dbo_query())


@dataclass
class SharedWeights:
    """The shared expert's MXFP8 weights and scales in the kernels' layout, and the device's side stream."""

    w13: torch.Tensor
    s13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    stream: object

    @classmethod
    def from_row_major(cls, w13, s13, w2, s2):
        """From row-major e4m3 [N, K] weights and e8m0 [N, K / 32] scales (gate rows, then up rows in ``w13``)."""
        assert w13.shape == (1536, 6144) and w2.shape == (6144, 768)
        assert s13.shape == (1536, 192) and s2.shape == (6144, 24)
        # A bit-exact permutation. The returned object holds only these layouts.
        v13 = (
            w13.view(torch.uint8)
            .reshape(96, 16, 96, 4, 16)
            .permute(0, 2, 3, 1, 4)
            .contiguous()
        )
        b13 = (
            s13.view(torch.uint8)
            .reshape(48, 2, 16, 24, 2, 4)
            .permute(0, 3, 5, 2, 4, 1)
            .contiguous()
        )
        v2 = (
            w2.view(torch.uint8)
            .reshape(384, 16, 12, 4, 16)
            .permute(0, 2, 3, 1, 4)
            .contiguous()
        )
        b2 = (
            s2.view(torch.uint8)
            .reshape(192, 2, 16, 3, 2, 4)
            .permute(0, 3, 5, 2, 4, 1)
            .contiguous()
        )
        return cls(v13, b13, v2, b2, side_stream(w13.device))


def shared_expert(x, w, *, x_quant=None, scales_tiled=False, stream=None):
    """The shared expert of bf16 ``x`` [n, 6144] (``shared_dense``, from 96 rows) -> bf16 [n, 6144]; below 96 rows the
    shared tiles run folded into the routed small-tile launches.

    Args:
        x_quant: ``shared_quant(x)``'s (codes, scales) if already computed.
        stream: launch there instead of on the current stream; the buffers still come from the current stream's
            allocator pool and are recorded on ``stream`` (``shared_expert_parallel``).
    """
    n = x.shape[0]
    dense = lookup(SHARED_DENSE, n)
    if dense is None:
        raise ValueError(f"the standalone shared expert takes >= 96 rows, got {n}")
    q, s = shared_quant(x, stream=stream) if x_quant is None else x_quant
    from .stages.shared_expert import shared_dense

    return shared_dense(
        q,
        s,
        w,
        config=dense.config,
        scales_tiled=scales_tiled,
        stream=stream,
    )


def _record(stream, *tensors):
    """Records the current stream's ``tensors`` on ``stream``, so their blocks wait for its work before reuse."""
    if stream is not None and stream != torch.cuda.current_stream():
        for t in tensors:
            t.record_stream(stream)


def shared_expert_parallel(x, w, current, **kwargs):
    """``shared_expert`` on ``w.stream`` (the device's side stream) after the work queued on ``current`` so far.

    Every buffer comes from ``current``'s allocator pool (recorded on the side stream), so the allocator caches nothing
    under the side stream. The caller joins with ``current.wait_stream(w.stream)`` before it reads the result."""
    side = w.stream
    side.wait_stream(current)
    _record(side, x, *(kwargs.get("x_quant") or ()))
    return shared_expert(x, w, stream=side, **kwargs)


def shared_folded_for(n):
    """Whether the shared tiles lead both routed 16 / 32-row GEMM launches (through SMALL_MAX rows)."""
    return n <= SMALL_MAX


# second stream vs serial: -2.1..-6.6% at 16385-28672 rows, -0.5..-1.5% to 30720, noise at 31744 / 32768
SHARED_PARALLEL_MAX = 30720


def shared_parallel_for(n):
    """Whether the shared expert runs on the side stream (96..``SHARED_PARALLEL_MAX`` rows, not inside DBO)."""
    return 96 <= n <= SHARED_PARALLEL_MAX and not _in_dbo()


def shared_in_persistent_for(n):
    """Whether routed and shared GEMMs share one launch (the BM128 host) on BF16-entry rows. Below, the small-tile
    host folds the shared tiles in."""
    # the adaptive 3584-4096 tier did not pass the entry's noise gate
    return SMALL_MAX < n <= 3583


# The MoE entry's sequence-parallel input: ``prepare_mxfp4_moe`` quantizes and routes a local bf16 shard; the caller
# concatenates the row-major payloads of every rank in rank order (padding rows included) and builds the matching input
# type from them. Both formats quantize straight from the bf16 input; the compact one carries the FP4 scales and an exact
# correction mask instead of the FP4 codes.


@dataclass(frozen=True)
class MoeInput:
    """Quantized operands and routing, no bf16 activations or expert weights.

    ``tensors()`` returns the gather payload in constructor order, without copies. The scales are e8m0 bytes per 32
    values, the routing weights include the routed scaling factor; the shared payloads are the shared expert's MXFP8
    input.
    """

    routed_codes: torch.Tensor
    routed_scales: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    shared_codes: torch.Tensor | None = None
    shared_scales: torch.Tensor | None = None

    def tensors(self):
        return (
            self.routed_codes,
            self.routed_scales,
            self.topk_weights,
            self.topk_ids,
            self.shared_codes,
            self.shared_scales,
        )

    def compact(self):
        """The 7328 B/token payload (packing costs a launch); release this object's FP4 codes after packing."""
        from .stages.shared_expert import pack_mxfp4_sidecar

        if self.shared_codes is None or self.shared_scales is None:
            raise ValueError("compact input requires shared MXFP8 operands")
        if (
            not isinstance(self.routed_codes, torch.Tensor)
            or self.routed_codes.ndim != 2
        ):
            raise ValueError("expected routed codes [M,3072]")
        n = self.routed_codes.shape[0]
        compact = MoeInputCompact(
            self.routed_scales,
            self.topk_weights,
            self.topk_ids,
            self.shared_codes,
            self.shared_scales,
            None,
        )
        compact._validate(check_mask=False)
        if (
            self.routed_codes.shape != (n, 3072)
            or self.routed_codes.dtype != torch.uint8
            or not self.routed_codes.is_contiguous()
            or self.routed_codes.device != self.shared_codes.device
        ):
            raise ValueError("expected contiguous uint8 routed codes [M,3072]")
        mask = pack_mxfp4_sidecar(
            self.routed_codes, self.routed_scales, self.shared_codes, self.shared_scales
        )
        return MoeInputCompact(*compact.tensors()[:-1], mask)

    def validate(self, w):

        if (
            not isinstance(self.routed_codes, torch.Tensor)
            or self.routed_codes.ndim != 2
        ):
            raise ValueError("routed_codes must be row-major [M,3072]")
        n = self.routed_codes.shape[0]
        variant_for(n)
        fields = [
            (self.routed_codes, (n, H // 2), torch.uint8),
            (self.routed_scales, (n, H // 32), torch.uint8),
            (self.topk_weights, (n, TOPK), torch.float32),
            (self.topk_ids, (n, TOPK), torch.int32),
        ]
        if self.shared_codes is not None or self.shared_scales is not None:
            fields.extend(
                [
                    (self.shared_codes, (n, H), torch.uint8),
                    (self.shared_scales, (n, H // 32), torch.uint8),
                ]
            )
        device = w.router_weight.device
        for tensor, shape, dtype in fields:
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != shape
                or tensor.dtype != dtype
                or not tensor.is_contiguous()
                or tensor.device != device
            ):
                raise ValueError(f"expected contiguous {dtype} {shape} on {device}")


@dataclass(frozen=True)
class MoeInputCompact:
    """The lossless gather payload, in ``tensors()`` order, all row-major.

    The FP4 scales and one correction bit per value rebuild the direct FP4 codes from the shared FP8 ones (signed zero
    and the quantization kept): 2304 B/token less than ``MoeInput`` with a shared expert, at one launch to pack and one
    to rebuild.
    """

    routed_scales: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    shared_codes: torch.Tensor
    shared_scales: torch.Tensor
    correction_mask: torch.Tensor

    def tensors(self):
        return (
            self.routed_scales,
            self.topk_weights,
            self.topk_ids,
            self.shared_codes,
            self.shared_scales,
            self.correction_mask,
        )

    def _validate(self, *, check_mask=True):

        if (
            not isinstance(self.shared_codes, torch.Tensor)
            or self.shared_codes.ndim != 2
        ):
            raise ValueError("expected shared codes [M,6144]")
        n = self.shared_codes.shape[0]
        if self.shared_codes.device.type != "cuda":
            raise ValueError("compact input requires CUDA operands")
        variant_for(n)
        specs = (
            ((n, 192), torch.uint8),
            ((n, 4), torch.float32),
            ((n, 4), torch.int32),
            ((n, 6144), torch.uint8),
            ((n, 192), torch.uint8),
            ((n, 768), torch.uint8),
        )
        for t, (shape, dtype) in zip(
            self.tensors() if check_mask else self.tensors()[:-1], specs
        ):
            if (
                not isinstance(t, torch.Tensor)
                or t.shape != shape
                or t.dtype != dtype
                or not t.is_contiguous()
                or t.device != self.shared_codes.device
            ):
                raise ValueError(
                    f"expected contiguous {dtype} {shape} on {self.shared_codes.device}"
                )

    def expand(self):
        """Reconstruct FP4 codes bit for bit; keep routing, scales and shared codes."""
        from .stages.shared_expert import unpack_mxfp4_sidecar

        self._validate()
        q = unpack_mxfp4_sidecar(
            self.correction_mask,
            self.routed_scales,
            self.shared_codes,
            self.shared_scales,
        )
        return MoeInput(
            q,
            self.routed_scales,
            self.topk_weights,
            self.topk_ids,
            self.shared_codes,
            self.shared_scales,
        )


def prepare_mxfp4_moe(x, w):
    """One local bf16 [M, 6144] shard prepared before the caller's all-gather.

    The router MFMAs read bf16, the routed experts MXFP4 and the shared expert MXFP8, with the unsharded entry's
    quantizers at every M; both scales are row-major, even if M is not a multiple of 32. Returns only tensor payloads;
    the caller owns the gather and the fused tail after it.
    """

    if (
        not isinstance(x, torch.Tensor)
        or x.ndim != 2
        or x.shape[1] != H
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        raise ValueError("expected contiguous BF16 [M,6144]")
    n = x.shape[0]
    variant_for(n)
    _check_weights(w)
    if n < ROUTER_QUANT_FROM:
        (q, s), (q8, s8), wt, ids = _route_quant_small(x, w)
    else:
        from .stages.router import route_and_quantize

        (q, s), (q8, s8), parts = route_and_quantize(
            x, w.router_weight_lines, shared_scales="rows"
        )
        wt, ids = _route_parts(parts, w)
    return MoeInput(q, s.view(torch.uint8), wt, ids, q8, s8)


def _prepare_mode(x, w):
    """What a preparation fixes about its kernels besides the token count (``sgl_amd_mono.minimax_m31.gfx950.warm_up``)."""
    return w.shared_weights is not None, w.router_weight_lines is not None


def _prepare_sizes(mode):

    return WARM_UP_TOKENS


def _prepare_inputs(mode, n, x, w):
    """One warm-up call at ``n`` tokens (zeros: the dispatch depends on shapes only)."""

    return (
        torch.zeros((n, H), device=w.router_weight.device, dtype=torch.bfloat16),
        w,
    ), {}


prepare_mxfp4_moe = entry(
    "moe/mxfp4_h6144_i768_e128_top4:prepare",
    mode=_prepare_mode,
    sizes=_prepare_sizes,
    inputs=_prepare_inputs,
)(prepare_mxfp4_moe)


def _mxfp4_moe_prepared(x, w, *, return_partials, between=None):

    x.validate(w)
    q4 = (x.routed_codes, x.routed_scales)
    if x.shared_codes is None:
        parts = mxfp4_moe_experts(q4, x.topk_weights, x.topk_ids, w, between=between)
        if return_partials:
            return parts, None
        raise ValueError("routed-only MoeInput requires return_partials=True")

    n = x.routed_codes.shape[0]
    sw = w.shared_weights
    q8 = (x.shared_codes, x.shared_scales)
    # to 512 rows the shared tiles lead the routed small-tile launches (the row-major scales of the folded tier)
    folded = variant_for(n) == "a4w4_small"
    shared_persistent = not folded and between is None and 513 <= n <= 4096
    parallel = (
        shared_parallel_for(n)
        and not folded
        and not shared_persistent
        and between is None
    )
    current = torch.cuda.current_stream(x.routed_codes.device)
    if folded:
        parts, shared = a4w4_experts_small(
            q4, w.w13, w.w2, w.a4w4_scales, x.topk_weights, x.topk_ids, shared=(*q8, sw)
        )
        if between is not None:
            between()
    elif shared_persistent:
        from .stages.shared_expert import _shuffle_scales

        ss = torch.empty(
            ((n + 31) // 32 * 32, 192), device=x.shared_scales.device, dtype=torch.uint8
        )
        run_compiled(
            _shuffle_scales(6144), x.shared_scales.view(-1), ss.view(-1), n, current
        )
        parts, shared = a4w4_experts_bm128(
            q4,
            w.w13,
            w.w2,
            w.a4w4_scales,
            x.topk_weights,
            x.topk_ids,
            shared=(x.shared_codes, ss, sw),
        )
    elif between is not None:
        _shared_box = [None]

        def _mid():
            between()
            _shared_box[0] = shared_expert(x.shared_codes, sw, x_quant=q8)

        parts = mxfp4_moe_experts(q4, x.topk_weights, x.topk_ids, w, between=_mid)
        shared = _shared_box[0]
    else:
        if parallel:
            shared = shared_expert_parallel(x.shared_codes, sw, current, x_quant=q8)
        else:
            shared = shared_expert(x.shared_codes, sw, x_quant=q8)
        parts = mxfp4_moe_experts(q4, x.topk_weights, x.topk_ids, w)
        if parallel:
            current.wait_stream(sw.stream)
            shared.record_stream(current)
    if return_partials:
        return parts, shared
    from .stages.shared_expert import reduce_slots_shared

    return reduce_slots_shared(parts, shared)


# The router GEMM with the MXFP4 + MXFP8 input quant workgroups in its launch,
# then ``get_sorted``'s top-4: the chains, sum order, tie order and quantizers of the separate launches. The
# quant workgroups write disjoint outputs and need no synchronization.

E, K = 128, 4


def router_gemm_topk_mxfp4_mxfp8_quant(
    x, router_weight, correction_bias, routed_scaling_factor
):
    """-> ((MXFP4 codes, scales), (MXFP8 codes, scales), topk weights, topk ids, router partials [m, split, 128])."""
    m = x.shape[0]
    assert router_quant_placement(m)
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] == H
    if (
        router_weight.shape != (E, H)
        or router_weight.dtype != torch.float32
        or not router_weight.is_contiguous()
    ):
        raise ValueError("dual input quant requires the split-K router range")
    assert correction_bias.dtype == torch.float32 and correction_bias.is_contiguous()
    config = router_config(m)
    split = config[1]
    token_major = split == 48 or 65 <= m <= 128
    partials = torch.empty((split, m, E), dtype=torch.float32, device=x.device)
    ids = torch.empty((m, K), dtype=torch.int32, device=x.device)
    weights = torch.empty((m, K), dtype=torch.float32, device=x.device)
    q = torch.empty((m, H // 2), dtype=torch.uint8, device=x.device)
    s = torch.empty((m, H // 32), dtype=torch.uint8, device=x.device)
    q8 = torch.empty((m, H), dtype=torch.uint8, device=x.device)
    s8 = torch.empty((m, H // 32), dtype=torch.uint8, device=x.device)
    stream = torch.cuda.current_stream(x.device)
    run_compiled(
        get_router(config, quant=router_quant_placement(m), token_major=token_major),
        x.data_ptr(),
        router_weight.data_ptr(),
        partials.data_ptr(),
        m,
        x.stride(0),
        q.data_ptr(),
        s.data_ptr(),
        q8.data_ptr(),
        s8.data_ptr(),
        stream,
    )
    run_compiled(
        get_sorted(E, K, split, token_major),
        partials.data_ptr(),
        correction_bias.data_ptr(),
        weights.data_ptr(),
        ids.data_ptr(),
        partials.numel() * 4,
        m,
        split * E if token_major else E,
        E if token_major else m * E,
        K,
        struct.unpack("<i", struct.pack("<f", routed_scaling_factor))[0],
        stream,
    )
    return (
        (q, s),
        (q8, s8),
        weights,
        ids,
        partials.view(m, split, E) if token_major else partials.permute(1, 0, 2),
    )


# Routed MXFP4 H6144 I768 E128 top4: one entry, shape-based dispatch.


@dataclass
class MoeWeights:
    """The router (FP32 [E, H] row-major and its 3 MiB line layout), the bias FP32 [E] and the experts in the kernel
    layouts (gate / up interleaved MXFP4 values and e8m0 scales); built once by ``from_row_major`` before graph capture.
    """

    router_weight: torch.Tensor
    correction_bias: torch.Tensor
    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    a4w4_scales: object
    routed_scaling_factor: float = 2.0
    # the entry needs both (``from_row_major`` builds the gate's line layout; ``shared`` is the caller's)
    router_weight_lines: torch.Tensor | None = None
    shared_weights: object | None = None

    @classmethod
    def from_row_major(
        cls,
        router_weight,
        correction_bias,
        w13,
        w13_scale,
        w2,
        w2_scale,
        *,
        shared=None,
        routed_scaling_factor=2.0,
    ):
        """The checkpoint layout (row-major uint8 MXFP4 values / e8m0 scales, gate rows then up rows; a
        ``SharedWeights``, which ``mxfp4_moe`` needs) -> the entry's layouts, built once before graph capture."""
        from .stages.expert_common import router_line_layout, w2_layout, w13_layout

        scales = Mxfp4PrefillScales.from_row_major(w13_scale, w2_scale)
        return cls(
            router_weight,
            correction_bias,
            w13_layout(w13),
            scales.w13,
            w2_layout(w2),
            scales.w2,
            scales,
            float(routed_scaling_factor),
            router_weight_lines=router_line_layout(router_weight),
            shared_weights=shared,
        )


def _check_weights(w):
    if w.shared_weights is None or w.router_weight_lines is None:
        raise ValueError(
            "needs MoeWeights with the shared expert and the line-layout gate: "
            "MoeWeights.from_row_major(..., shared=SharedWeights...)"
        )


def _route_parts(parts, w):
    from .stages.router import splitk_biased_topk

    m = parts.shape[0]
    ids = torch.empty((m, TOPK), dtype=torch.int32, device=parts.device)
    wt = torch.empty((m, TOPK), dtype=torch.float32, device=parts.device)
    splitk_biased_topk(parts, w.correction_bias, wt, ids, w.routed_scaling_factor)
    return wt, ids


def _route_quant_small(x, w, *, s8_tiles=False):
    """Below ``ROUTER_QUANT_FROM`` rows: the split-K router, then the top-4 with the MXFP4 + MXFP8 input quant in one
    launch (at ``ROUTER_QUANT`` rows the quant workgroups join the router launch) -> ((q4, s4), (q8, s8),
    topk weights, topk ids); ``s8_tiles``: the FP8 scales in the shared GEMMs' tiled layout."""
    from .stages.router import (
        router_gemm_partials,
        splitk_biased_topk_mxfp4_mxfp8_quant,
    )

    n = x.shape[0]
    if router_quant_placement(n):
        q4, q8, wt, ids, _ = router_gemm_topk_mxfp4_mxfp8_quant(
            x, w.router_weight, w.correction_bias, w.routed_scaling_factor
        )
        return q4, q8, wt, ids
    parts = router_gemm_partials(x, w.router_weight, w.router_weight_lines)
    if parts is None:
        raise ValueError("dual input quant requires the split-K router range")
    ids = torch.empty((n, TOPK), dtype=torch.int32, device=x.device)
    wt = torch.empty((n, TOPK), dtype=torch.float32, device=x.device)
    q4, q8 = splitk_biased_topk_mxfp4_mxfp8_quant(
        parts, w.correction_bias, wt, ids, w.routed_scaling_factor, x, s8_tiles=s8_tiles
    )
    return q4, q8, wt, ids


def _prepare(x, w):
    """From ``ROUTER_QUANT_FROM`` rows, where the shared input quant runs apart: the fused router + MXFP4 input quant on
    the line-layout gate, then the split-K top-4 -> ((q4, s4), topk weights, topk ids)."""
    from .stages.router import route_and_quantize

    prepared, _, parts = route_and_quantize(x, w.router_weight_lines)
    wt, ids = _route_parts(parts, w)
    return prepared, wt, ids


def route(x, w):
    """The BF16 entry's routing (topk weights, topk ids), exposed for numerical checks."""
    if x.shape[0] < ROUTER_QUANT_FROM:
        return _route_quant_small(x, w)[2:]
    return _prepare(x, w)[1:]


def mxfp4_moe_experts(x_quant, topk_weights, topk_ids, w, *, between=None):
    """The routed experts from 769 rows on the MXFP4 input ``x_quant`` = (codes, scales), already routed
    (``topk_weights`` include the routed scale) -> the BF16 [M, 4, H] slots."""
    n = x_quant[0].shape[0]
    variant = variant_for(n)
    if variant == "a4w4_small":
        raise ValueError(
            "below 769 rows the routed experts run with the shared expert folded in"
        )
    if "bm128" in variant:
        out = a4w4_experts_bm128(
            x_quant, w.w13, w.w2, w.a4w4_scales, topk_weights, topk_ids
        )
        if between is not None:
            between()
        return out

    return a4w4_experts_bm256(
        x_quant, w.w13, w.w2, w.a4w4_scales, topk_weights, topk_ids, between=between
    )


def mxfp4_moe(x, w, *, return_partials=False, between=None):
    """Normed BF16 [M, 6144], or a ``MoeInput`` / ``MoeInputCompact`` (routed and quantized before a sequence-parallel
    gather) -> the routed experts plus the MXFP8 shared expert.

    Partials mode returns the slots BF16 [M, 4, H] and the shared output BF16 [M, H]; reduced mode sums slots 0..3,
    then the shared output, in FP32.
    """

    _check_weights(w)
    if isinstance(x, MoeInputCompact):
        x = x.expand()
    if isinstance(x, MoeInput):
        return _mxfp4_moe_prepared(
            x, w, return_partials=return_partials, between=between
        )
    variant_for(x.shape[0])
    if (
        x.ndim != 2
        or x.shape[1] != H
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        raise ValueError("expected contiguous BF16 [M,6144]")

    n = x.shape[0]
    sw = w.shared_weights
    current = torch.cuda.current_stream(x.device)
    shared_persistent = shared_in_persistent_for(n)
    quant = lookup(SHARED_DUAL_QUANT, n)
    dual = shared_persistent or (
        quant is not None and not (return_partials and quant.config == "reduced")
    )
    # the shared tiles join the routed 16-row launches; otherwise their own launches
    folded = (
        shared_folded_for(n)
        and dual
        and variant_for(n) == "a4w4_small"
        and not shared_persistent
    )
    parallel = shared_parallel_for(n) and not folded and not shared_persistent
    tiled_shared = n >= ROUTER_QUANT_FROM
    if dual:
        if tiled_shared:
            from .stages.router import route_and_quantize

            prepared, xq8, parts_router = route_and_quantize(
                x, w.router_weight_lines, shared_scales="tiles"
            )
            if n > 8192:
                wt, ids = _route_parts(parts_router, w)
        else:
            # the combined launch (449-1024) reads the shared scales tiled
            prepared, xq8, wt, ids = _route_quant_small(
                x, w, s8_tiles=shared_persistent
            )
        if folded or shared_persistent:
            shared = None
        elif parallel:
            shared = shared_expert_parallel(
                x, sw, current, x_quant=xq8, scales_tiled=tiled_shared
            )
        else:
            shared = shared_expert(x, sw, x_quant=xq8, scales_tiled=tiled_shared)
    elif parallel:
        shared = shared_expert_parallel(x, sw, current)
    else:
        shared = shared_expert(x, sw)
    if not dual:
        prepared, wt, ids = _prepare(x, w)
    elif tiled_shared and n <= 8192:
        # to 8192 rows the shared stream forks before the top-k, above after it (measured overlap)
        wt, ids = _route_parts(parts_router, w)
    if folded:
        # At 32 and 64 rows, build rows directly from the top-k IDs.
        parts, shared = a4w4_experts_small(
            prepared,
            w.w13,
            w.w2,
            w.a4w4_scales,
            wt,
            ids,
            shared=(*xq8, sw),
            id_rows=n in (32, 64),
        )
    elif shared_persistent:
        parts, shared = a4w4_experts_bm128(
            prepared, w.w13, w.w2, w.a4w4_scales, wt, ids, shared=(*xq8, sw)
        )
    else:
        parts = mxfp4_moe_experts(prepared, wt, ids, w)
    if parallel:
        current.wait_stream(sw.stream)
        shared.record_stream(current)
    if return_partials:
        return parts, shared
    from .stages.shared_expert import reduce_slots_shared

    return reduce_slots_shared(parts, shared)


# One shape per router wave/split tier, sort tier and expert GEMM variant (33: the router without
# quant tasks at 33-57; 64: the router with appended quant tasks at 58-64;
# the id-rows GEMMs of the BF16 entry with shared weights at 16-96: 16 / 17 / 33 their 64 / 128 /
# 256 pair slots, 65 their 512 slots; 16 and 17 the two shared down-tile widths).
WARM_UP_TOKENS = (
    2,
    8,
    9,
    12,
    15,
    16,
    17,
    32,
    33,
    64,
    65,
    128,
    129,
    192,
    193,
    256,
    257,
    384,
    385,
    512,
    513,
    640,
    641,
    768,
    769,
    1408,
    1536,
    1537,
    2048,
    2049,
    3584,
    3841,
    4096,
    4097,
    5377,
    7681,
    8192,
    8193,
    10881,
    16384,
    16385,
    32768,
)


def _mode(x, w, *, return_partials=False, between=None):
    """What a call fixes about its kernels besides the token count (``sgl_amd_mono.minimax_m31.gfx950.warm_up``)."""

    kind = (
        "compact"
        if isinstance(x, MoeInputCompact)
        else "prepared"
        if isinstance(x, MoeInput)
        else "bf16"
    )
    return (
        kind,
        w.shared_weights is not None,
        w.router_weight_lines is not None,
        bool(return_partials),
    )


def _inputs(mode, n, x, w, *, return_partials=False, between=None):
    """One warm-up call of the mode at ``n`` tokens (zeros: the dispatch depends on shapes only)."""

    xn = torch.zeros((n, H), device=w.router_weight.device, dtype=torch.bfloat16)
    if mode[0] != "bf16":
        xn = prepare_mxfp4_moe(xn, w)
        if mode[0] == "compact":
            xn = xn.compact()
    return (xn, w), {"return_partials": return_partials}


mxfp4_moe = entry(
    "moe/mxfp4_h6144_i768_e128_top4",
    mode=_mode,
    sizes=lambda mode: WARM_UP_TOKENS,
    inputs=_inputs,
)(mxfp4_moe)


_loaded: set = set()


def _node_workers() -> int:
    # every GPU of a node warms up at once: an eighth of this process's CPUs each
    return max(1, min(16, len(os.sched_getaffinity(0)) // 8))


def warm_up_mxfp4_moe(w, *, partials=False, workers=None):
    """Loads every variant of the BF16-input reduced mode, and of the partials mode with ``partials``, into this
    process before serving, once per mode and device: the first call compiles them all (``sgl_amd_mono.minimax_m31.gfx950.warm_up``,
    ``workers`` processes, default ``_node_workers()``; the count stays for the process), then one call per
    ``WARM_UP_TOKENS`` size; one layer's weights serve every layer."""
    from . import warm_up

    dev = w.router_weight.device
    todo = [
        (dev, _mode(None, w, return_partials=p))
        for p in ((False, True) if partials else (False,))
    ]
    todo = [key for key in todo if key not in _loaded]
    if not todo:
        return
    warm_up.set_workers(_node_workers() if workers is None else workers)
    with torch.inference_mode():
        for key in todo:
            for m in WARM_UP_TOKENS:
                mxfp4_moe(
                    torch.zeros((m, H), device=dev, dtype=torch.bfloat16),
                    w,
                    return_partials=key[1][3],
                )
            _loaded.add(key)
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()  # the warm-up's buffers back to the device before the caller sizes its caches


# MXFP4 routed MoE H6144 I768 E128 top4 with an optional MXFP8 shared expert, dispatched by token count.

SWIGLU_OAI = (1.702, 7.0, 1.0)  # alpha, limit, beta (up + beta)


def unsupported_reason(
    w13,
    w13_scale,
    w2,
    w2_scale,
    shared_w13,
    shared_s13,
    shared_w2,
    shared_s2,
    swiglu=SWIGLU_OAI,
) -> str | None:
    """None when ``MoeWeights.from_row_major`` (with ``SharedWeights``) takes these checkpoint-layout tensors:
    MXFP4 routed experts [E, 2I, H/2] / [E, H, I/2] + e8m0 scales, MXFP8 shared expert [2I, H] / [H, I] + scales,
    SwiGLU-OAI (alpha, limit, beta) as the kernels compute it."""
    if len(swiglu) != len(SWIGLU_OAI) or any(
        abs(a - b) > 1e-6 for a, b in zip(swiglu, SWIGLU_OAI)
    ):
        return (
            f"needs SwiGLU-OAI (alpha, limit, beta) {SWIGLU_OAI}, got {tuple(swiglu)}"
        )
    for name, t, shape, dtype in (
        ("w13", w13, (E, 2 * I, H // 2), torch.uint8),
        ("w13_scale", w13_scale, (E, 2 * I, H // 32), torch.uint8),
        ("w2", w2, (E, H, I // 2), torch.uint8),
        ("w2_scale", w2_scale, (E, H, I // 32), torch.uint8),
        ("shared w13", shared_w13, (2 * I, H), torch.float8_e4m3fn),
        ("shared w13 scale", shared_s13, (2 * I, H // 32), None),
        ("shared w2", shared_w2, (H, I), torch.float8_e4m3fn),
        ("shared w2 scale", shared_s2, (H, I // 32), None),
    ):
        if (
            t is None
            or tuple(t.shape) != shape
            or (dtype is not None and t.dtype != dtype)
        ):
            got = None if t is None else (tuple(t.shape), t.dtype)
            return f"{name}: needs {shape} {dtype or 'e8m0'}, got {got}"
    return None


@dataclass(frozen=True)
class Experts:
    weights: MoeWeights
    full: SharedFullWeights | None

    @property
    def routed_parameters(self):
        """Replace the router's four checkpoint buffers, preserving loader views."""
        w = self.weights
        return w.w13, w.w13_scale, w.w2, w.w2_scale

    def blocker(self, x, *, return_partials=False):
        if isinstance(x, (MoeInput, MoeInputCompact)):
            x = x.topk_ids
            if x.ndim != 2 or x.shape[1] != TOPK:
                return "expected one set of four routed expert IDs per token"
        elif (
            x.ndim != 2
            or x.shape[1] != H
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
        ):
            return f"expected contiguous BF16 [M,{H}]"
        if x.device != self.weights.w13.device:
            return "the activations and experts must share a device"
        if not 1 <= x.shape[0] <= 87381:
            return "unsupported number of routed tokens"
        return None

    def warm_up(self):
        warm_up_mxfp4_moe(self.weights)
        if self.full is not None:
            warm_up_shared_dense_full(self.weights.w13.device)

    def __call__(self, x, *, return_partials=False):
        return mxfp4_moe(x, self.weights, return_partials=return_partials)


def prepare(
    router,
    bias,
    *tensors,
    swiglu=(1.702, 7.0, 1.0),
    routed_scaling_factor=2.0,
    full=None,
) -> Prepared | str:
    """Bind local routed experts and the optional full prefill shared expert.

    Use MXFP4 for routed experts and MXFP8 for the shared expert.
    test_minimax_m31_experts.py checks the four chosen experts, their weights
    and the rounded sum for constant inputs exactly."""

    if reason := unsupported_reason(*tensors, swiglu=swiglu):
        return reason
    if router.shape != (E, H) or bias.shape != (E,):
        return f"expected router [{E},{H}] and bias [{E}]"
    if any(t.device != router.device for t in (*tensors, bias)):
        return "the router and experts must share a device"
    packed = [t.detach().view(torch.uint8) for t in tensors]
    weights = MoeWeights.from_row_major(
        router.detach().float(),
        bias.detach(),
        *packed[:4],
        shared=SharedWeights.from_row_major(*packed[4:]),
        routed_scaling_factor=routed_scaling_factor,
    )
    shared = None if full is None else SharedFullWeights.from_row_major(*full)
    return Experts(weights, shared)
