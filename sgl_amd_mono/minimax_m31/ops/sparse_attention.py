# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/topk/host.py
#   amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/score_prefill/host.py
#   amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/prefill_top16.py
#   amd_kernels/attention/nvfp4_sparse_prefill_gqa16_d128_p128_top16/host.py
"""Sparse prefill and per-step decode on a contiguous NVFP4 slab, with the page selection."""

import functools
import math

import numpy as np
import torch
import triton
import triton.language as tl

from . import attention_common, index_topk_kernel, sparse_attention_kernel
from .attention_common import _LOG2E, PART_F, is_contiguous_slab
from .compiled import current_stream as _current_stream
from .compiled import run_compiled
from .index_topk_kernel import IDX_BITS, PREFILL_STRIPS, compile_topk_prefill
from .mxfp8_linear import prequant_buffers
from .pages import (
    INDEX_DIM,
    INDEX_TOPK,
    PAGE_TOKENS,
    index_pages,
    main_slab,
    page_table,
    score_width,
)
from .sparse_attention_kernel import (
    _CNT_STRIDE_DW,
    _PART_STRIDE_DW,
    TOPK_QUAD,
    _get_owned_scratch,
    _schedule,
    compile_fused_sparse_decode,
    compile_prefill,
    compile_sglang_fp8_sparse_decode,
    compile_sglang_fp8_sparse_group,
    initialize_xcd_topology,
    maybe_alloc_fp8_scratch,
    nvfp4_e4m3_lut,
    stock_chunks_for,
)
from .warm_up import entry, launcher

# Select pages from ragged prefill and verification scores.


@functools.cache
@launcher
def _selector(strips: int):
    return compile_topk_prefill(strips)


def select_top16(
    score: torch.Tensor,
    topk_idx: torch.Tensor,
    num_valid_pages: torch.Tensor,
    *,
    max_seq_len: int | None = None,
    stream=None,
) -> None:
    """Use the live prefill width or the verification buffer's two-window width."""
    heads, rows, capacity = score.shape
    assert score.dtype == torch.float32 and score.stride(2) == 1
    assert topk_idx.dtype == torch.int32 and topk_idx.stride(2) == 1
    assert topk_idx.shape == (heads, rows, INDEX_TOPK)
    assert num_valid_pages.dtype == torch.int32
    assert num_valid_pages.is_contiguous() and num_valid_pages.numel() >= rows
    if rows == 0:
        return

    # Prefill can reuse a larger workspace. Verification pads the second
    # window separately, so rounding the full width up again can read past it.
    if max_seq_len is None:
        width = capacity
        max_seq_len = width * PAGE_TOKENS
    else:
        width = score_width(max_seq_len)
    assert 0 < width <= min(capacity, 1 << IDX_BITS) and width % 64 == 0
    strips = next(
        (s for s in PREFILL_STRIPS if max_seq_len <= s * PAGE_TOKENS * 64),
        PREFILL_STRIPS[-1],
    )
    run_compiled(
        _selector(strips),
        score.data_ptr(),
        score.stride(0),
        score.stride(1),
        width,
        num_valid_pages.data_ptr(),
        topk_idx.data_ptr(),
        topk_idx.stride(0),
        topk_idx.stride(1),
        rows,
        heads,
        stream if stream is not None else _current_stream(),
    )


# Compile cache + launch wrapper of the FlyDSL NVFP4 prefill index scorer.

# Workgroups to aim for: query tiles see causal windows of different lengths, so more, shorter segments (>= 4 blocks)
# balance the tail; 2048 was best of a 512..4096 sweep.
TARGET_WORKGROUPS = 2048
# segments are added until the last round of resident workgroups is this full (5 x 13K on 120K, 4 heads: -6.4%)
MIN_ROUND_FILL = 0.9
WORKGROUPS_PER_CU = 2
# Segments per query tile: small query counts on long contexts need many short segments to fill the GPU.
MAX_SEGMENTS = 1024


_INDEX_E4M3_LUT: dict[torch.device, torch.Tensor] = {}


def index_e4m3_lut(device: torch.device) -> torch.Tensor:
    """[256] int64: byte j of entry s is e4m3_rn_satfinite(m_j * e4m3(s)) for the E2M1 magnitudes m = 0, 0.5, 1,
    1.5, 2, 3, 4, 6: the fp8 key of code magnitude j under block scale byte s."""
    lut = _INDEX_E4M3_LUT.get(device)
    if lut is None:
        # device ops only (no host copy): a first call under graph capture is fine
        scales = torch.arange(256, dtype=torch.uint8, device=device)
        scales = scales.view(torch.float8_e4m3fn).float()
        code = torch.arange(8, device=device)
        exp, man = code // 2, (code % 2).float()
        mags = torch.where(
            exp == 0, man * 0.5, torch.exp2((exp - 1).float()) * (1.0 + man * 0.5)
        )
        # e2m1 * e4m3 is exact in fp32; saturate, then round once to E4M3.
        values = (scales[:, None] * mags[None, :]).clamp(-448.0, 448.0)
        lut = values.to(torch.float8_e4m3fn).view(torch.int64).reshape(256)
        _INDEX_E4M3_LUT[device] = lut
    return lut


@functools.cache
def _num_cus(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


@functools.cache
@launcher
def _get_kernel(heads: int, shared: bool):
    if shared:
        from .index_topk_kernel import compile_score_prefill_shared

        return compile_score_prefill_shared(heads)
    return index_topk_kernel.compile_score_prefill(heads)


SMALL_WORK = 4096
MID_WORK = 16384
SMALL_TARGET = 512


def nvfp4_index_score_prefill(
    q_idx: torch.Tensor,  # [total_q, H, 128] e4m3
    index_cache: torch.Tensor,  # NVFP4 index pages [num_blocks, 128, 72] uint8
    score: torch.Tensor,  # [H, total_q, >= cdiv(max_seq_len, 128)] fp32
    block_table: torch.Tensor,  # [batch, >= max_blocks] int32
    cu_seqlens_q: torch.Tensor,  # [batch + 1] int32
    seq_lens: torch.Tensor,  # [batch] int32
    init_blocks: int,
    local_blocks: int,
    max_query_len: int,
    max_seq_len: int,
    stream=None,
) -> None:
    """Score NVFP4 pages using FP8 query and key fragments."""
    batch = cu_seqlens_q.shape[0] - 1
    total_q, heads, _ = q_idx.shape
    assert _cdiv(max_seq_len, BLK) <= score.shape[2]
    exe, nseg, qt, grid, shared = _score_plan(
        heads,
        batch,
        max_query_len,
        max_seq_len,
        q_idx.device,
        total_q=total_q,
    )
    lut = () if shared else (index_e4m3_lut(q_idx.device).data_ptr(),)
    run_compiled(
        exe,
        q_idx.data_ptr(),
        index_cache.data_ptr(),
        *lut,
        score.data_ptr(),
        block_table.data_ptr(),
        cu_seqlens_q.data_ptr(),
        seq_lens.data_ptr(),
        int(index_cache.stride(0)),
        int(block_table.stride(0)),
        int(score.stride(1)),
        int(nseg),
        int(qt),
        int(total_q),
        int(batch),
        int(((batch - 1) * block_table.stride(0) + block_table.shape[1]) * 4),
        int(init_blocks),
        int(local_blocks),
        int(score.stride(0)),
        int(grid),
        stream if stream is not None else _current_stream(),
    )


def _score_plan(
    heads,
    batch,
    max_query_len,
    max_seq_len,
    device,
    total_q=None,
):
    """The scorer, segments, query tiles, grid and route of a call; shared by the standalone and gathered chains."""
    max_blocks = _cdiv(max_seq_len, BLK)
    work = max_blocks * _cdiv(max_query_len, 256) * batch * heads
    shared = max_query_len * heads <= 128 or work < SMALL_WORK
    target = TARGET_WORKGROUPS
    if shared and work < MID_WORK:
        target = SMALL_TARGET
    elif not shared and max_seq_len - max_query_len < 32768 and max_seq_len >= 16384:
        target = 1024
    tile_q = 128 if shared else index_topk_kernel.TILE_Q
    qt = _cdiv(max_query_len * heads, tile_q)
    # Use active query tiles (bounded by total_q) so ragged cached batches do not
    # let ghost tiles crush nseg down to 1-2 across long-prefix requests.
    active_qt = (
        min(qt * batch, _cdiv(total_q * heads, tile_q) + batch)
        if total_q is not None
        else qt * batch
    )
    # index_topk_kernel.py: segments of whole 4-block store groups; shared: single blocks
    min_seg = 1 if shared else index_topk_kernel.GROUP
    max_nseg = max(1, min(MAX_SEGMENTS, max_blocks // min_seg))
    nseg = max(1, min(max_nseg, target // max(1, active_qt)))
    slots = WORKGROUPS_PER_CU * _num_cus(device)
    while nseg < max_nseg:
        rounds = active_qt * nseg / slots
        if rounds / math.ceil(rounds) >= MIN_ROUND_FILL:
            break
        nseg += 1
    grid = _cdiv(qt * nseg * batch, 8) * 8
    exe = _get_kernel(heads, shared)
    return exe, nseg, qt, grid, shared


# Score NVFP4 pages and select the top 16 per ragged prefill row.

INDEX_HEADS = (1, 2, 4)
MAX_SEQ_LEN = 1 << 20  # the top-k's 8192 blocks
# Warm-up calls: one request of WARM_ROWS new rows per context, one context per top-k window tile (``PREFILL_STRIPS``
# x 64 blocks) and the longest (the last tile over several windows). Up to 212992 tokens that is small work (the
# scorer's 128-row tiles), at MAX_SEQ_LEN the 512-row tiles.
WARM_ROWS = 512
WARM_CONTEXTS = tuple(s * 64 * PAGE_TOKENS for s in PREFILL_STRIPS) + (MAX_SEQ_LEN,)


def index_prefill_top16(
    iq: torch.Tensor,  # [rows, H, 128] e4m3, rows contiguous
    index_cache: torch.Tensor,  # NVFP4 index pages [num_blocks, 128, 72] uint8
    block_table: torch.Tensor,  # [batch, >= cdiv(max_seq_len, 128)] int32
    cu_seqlens_q: torch.Tensor,  # [batch + 1] int32
    seq_lens: torch.Tensor,  # [batch] int32
    init_blocks: int,
    local_blocks: int,
    topk_idx: torch.Tensor,  # [H, rows, 16] int32, written
    *,
    max_query_len: int,
    max_seq_len: int,
    num_valid_pages: torch.Tensor,  # [>= rows] int32: row n's causal blocks
    score: torch.Tensor | None = None,
    stream=None,
) -> torch.Tensor:
    """The top-16 block ids of every prefill row (ragged requests, each request's rows after its cached prefix) into
    ``topk_idx``, -1 past a row's block count; returns ``topk_idx``.

    Args:
        score: the scores' workspace ``[H, rows, >= score_width(max_seq_len)]`` fp32 (default: allocated
            per call).
        stream: the launch stream (default the current one).
    """
    rows, heads, _ = iq.shape
    if rows == 0:
        return topk_idx
    if score is None:
        score = torch.empty(
            (heads, rows, score_width(max_seq_len)),
            dtype=torch.float32,
            device=iq.device,
        )
    if stream is None:
        stream = _current_stream()
    nvfp4_index_score_prefill(
        iq, index_cache, score, block_table, cu_seqlens_q, seq_lens, init_blocks, local_blocks,
        max_query_len, max_seq_len, stream=stream,
    )  # fmt: skip
    select_top16(
        score,
        topk_idx,
        max_seq_len=max_seq_len,
        num_valid_pages=num_valid_pages,
        stream=stream,
    )
    return topk_idx


def _mode(iq, *args, **kwargs):
    return iq.shape[1], iq.device.index


def _sizes(mode):
    return WARM_CONTEXTS


def _call(heads: int, n: int, device):
    """(args, kwargs) of one request of ``min(n, WARM_ROWS)`` new rows at context ``n`` (zeros: the dispatch reads
    the host lengths only; compile-only calls launch nothing)."""
    rows = min(n, WARM_ROWS)
    args = (
        torch.zeros(rows, heads, INDEX_DIM, dtype=torch.float8_e4m3fn, device=device),
        torch.zeros(2, PAGE_TOKENS, 72, dtype=torch.uint8, device=device),
        torch.zeros(1, -(-n // PAGE_TOKENS), dtype=torch.int32, device=device),
        torch.tensor([0, rows], dtype=torch.int32, device=device),
        torch.tensor([n], dtype=torch.int32, device=device),
        0,
        1,
        torch.empty(heads, rows, INDEX_TOPK, dtype=torch.int32, device=device),
    )
    nvp = torch.ones(rows, dtype=torch.int32, device=device)
    return args, dict(max_query_len=rows, max_seq_len=n, num_valid_pages=nvp)


def _inputs(mode, n, iq, *args, **kwargs):
    return _call(mode[0], n, iq.device)


index_prefill_top16 = entry(
    "indexer/index_prefill_top16_d128_p128", mode=_mode, sizes=_sizes, inputs=_inputs
)(index_prefill_top16)


def warm_up_index(device, num_index_heads: int) -> None:
    """Before serving: one small call, whose first-call warm-up compiles every variant of ``num_index_heads`` heads
    on ``device`` (``WARM_CONTEXTS``); nothing at a head count the entry does not serve."""
    if num_index_heads not in INDEX_HEADS:
        return
    with torch.inference_mode():
        args, kwargs = _call(num_index_heads, WARM_CONTEXTS[0], torch.device(device))
        index_prefill_top16(*args, **kwargs)


# Gather M3.1 NVFP4 token slots into kernel-ready 128-token attention pages.


@triton.jit
def _batch_pack(
    src,
    slots,
    request_ids,
    lengths,
    page_req,
    page_pos,
    dst_ptr,
    row_stride,
    capacity,
    R: tl.constexpr,
):
    pg = tl.program_id(0)
    t = tl.arange(0, R)
    request = tl.load(page_req + pg * 2)
    pool = tl.load(request_ids + request).to(tl.int64)
    length = tl.load(lengths + request)
    pos = tl.load(page_pos + pg * 2) * 64 + t
    valid = pos < length
    ids = tl.load(slots + pool * row_stride + pos, valid, other=0).to(tl.int64)
    # Negative slots are aliases in the circular token table.
    ids = (ids + capacity) % capacity
    p = (ids // 128) * 18432
    token = ids % 128
    col = tl.arange(0, 64)
    data = p + token * 64
    dst = dst_ptr + pg * 18432
    k = tl.load(src + data[:, None] + col[None, :], valid[:, None], other=0)
    tl.store(dst + t[:, None] * 64 + col[None, :], k)
    # Transpose V nibbles in groups of eight tokens. Each input byte is loaded once.
    v = tl.load(src + 9216 + data[:, None] + col[None, :], valid[:, None], other=0)
    x = tl.reshape(v, (R // 8, 4, 2, 64))
    x = tl.permute(x, (0, 3, 1, 2))
    first, second = tl.split(x)
    lo = (first & 15) | ((second & 15) << 4)
    hi = (first >> 4) | (second & 240)
    vals = tl.permute(tl.join(lo, hi), (0, 1, 3, 2))
    tl.store(dst + 9216 + tl.arange(0, R * 64), tl.reshape(vals, (R * 64,)))
    g = tl.arange(0, 8)
    scale = p + token * 8
    ks = tl.load(src + 8192 + scale[:, None] + g[None, :], valid[:, None], other=0)
    vs = tl.load(src + 17408 + scale[:, None] + g[None, :], valid[:, None], other=0)
    loc = 256 * (t // 32) + 16 * ((t // 8) % 4) + 4 * (t % 4) + 2 * ((t // 4) % 2)
    tl.store(dst + 8192 + loc[:, None] + 64 * (g[None, :] // 2) + g[None, :] % 2, ks)
    tl.store(dst + 17408 + t[:, None] + 128 * g[None, :], vs)


def pack_nvfp4_prefill(
    src: torch.Tensor,
    slots: torch.Tensor,
    request_ids: torch.Tensor,
    lengths: torch.Tensor,
    page_req: torch.Tensor,
    page_pos: torch.Tensor,
    *,
    out: torch.Tensor,
) -> None:
    """Pack K and transposed V with their scales, zeroing partial-page tails.

    Each source row contains K data, K scales, V data and V scales in that
    order. The metadata lists pairs of consecutive 64-token tiles per page.
    Positions are tile numbers within a request, not physical page numbers.
    """
    if (
        src.ndim != 2
        or src.shape[1] != 18432
        or not src.shape[0]
        or src.dtype != torch.uint8
        or not src.is_contiguous()
    ):
        raise ValueError("Expected packed 18432-byte NVFP4 source pages")
    if (
        slots.ndim != 2
        or slots.stride(1) != 1
        or request_ids.ndim != 1
        or request_ids.shape != lengths.shape
        or page_req.ndim != 1
        or page_req.shape != page_pos.shape
        or page_req.numel() % 2
        or any(
            x.dtype not in (torch.int32, torch.int64) or x.device != src.device
            for x in (slots, request_ids, lengths, page_req, page_pos)
        )
        or any(
            not x.is_contiguous() for x in (request_ids, lengths, page_req, page_pos)
        )
    ):
        raise ValueError(
            "Expected integer request IDs, lengths and pairs of 64-token tile IDs"
        )
    pages = page_req.numel() // 2
    if (
        out.shape != (pages, 2, 128, 72)
        or out.dtype != torch.uint8
        or out.device != src.device
        or not out.is_contiguous()
        or out.untyped_storage().data_ptr() == src.untyped_storage().data_ptr()
    ):
        raise ValueError(
            "Expected a separate contiguous uint8 output [pages, 2, 128, 72]"
        )
    if pages == 0:
        return
    _batch_pack[(pages,)](
        src,
        slots,
        request_ids,
        lengths,
        page_req,
        page_pos,
        out,
        slots.stride(0),
        src.size(0) * 128,
        128,
        num_warps=4,
    )


# NVFP4 sparse prefill for long query batches in the Quark recipe.

D, HG, BLK, TOPK = 128, 16, 128, 16
LOG2E_F32 = np.float32(1.4426950409)
MIN_ROWS, MAX_ROWS = 1537, 32768

_kernel = functools.cache(compile_prefill)


def nvfp4_sparse_prefill(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk: torch.Tensor,
    block_table: torch.Tensor,
    query_req_id: torch.Tensor,
    query_abs_pos: torch.Tensor,
    num_kv_heads: int,
    sm_scale: float,
    out: torch.Tensor,
    pack_out: torch.Tensor | None = None,
) -> None:
    """Attend over 16 selected 128-token pages with one KV head per TP rank.

    Write BF16 output to out or 2112-byte sequence-parallel MXFP8 rows to
    pack_out. In the latter mode out may alias q and is never written.
    """
    n, heads, dim = q.shape
    assert MIN_ROWS <= n <= MAX_ROWS
    assert (heads, dim) == (HG, D)
    assert out.dtype == q.dtype == torch.bfloat16
    assert out.shape == q.shape and q.is_contiguous() and out.is_contiguous()
    if pack_out is not None:
        assert pack_out.dtype == torch.uint8 and pack_out.is_contiguous()
        assert pack_out.shape == (n, HG * 132)
    assert kv_cache.dtype == torch.uint8 and kv_cache.shape[1:] == (2, BLK, 72)
    assert kv_cache.stride(1) == BLK * 72 and kv_cache.stride(3) == 1
    assert kv_cache.stride(0) < 2**31
    assert topk.dtype == torch.int32 and topk.shape == (1, n, TOPK)
    assert topk.stride(2) == 1 and topk.stride(1) == TOPK
    for t in (block_table, query_req_id, query_abs_pos):
        assert t.dtype == torch.int32 and t.stride(-1) == 1
    assert query_req_id.numel() >= n and query_abs_pos.numel() >= n
    exe = _kernel(pack=pack_out is not None)
    run_compiled(
        exe,
        q.data_ptr(),
        kv_cache.data_ptr(),
        topk.data_ptr(),
        block_table.data_ptr(),
        query_req_id.data_ptr(),
        query_abs_pos.data_ptr(),
        out.data_ptr(),
        0 if pack_out is None else pack_out.data_ptr(),
        n,
        HG,
        1,
        topk.stride(0),
        block_table.stride(0),
        kv_cache.stride(0),
        float(np.float32(sm_scale) * LOG2E_F32),
        torch.cuda.current_stream(q.device),
    )


def warm_up_prefill(dev):
    """Compile both output layouts with a valid page before graph capture."""
    n = MIN_ROWS
    q0 = torch.zeros((n, HG, D), dtype=torch.bfloat16, device=dev)
    kv = torch.zeros((2, 2, BLK, 72), dtype=torch.uint8, device=dev)
    idx = torch.full((1, n, TOPK), -1, dtype=torch.int32, device=dev)
    idx[..., 0] = 0
    zeros = torch.zeros(n, dtype=torch.int32, device=dev)
    table = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    out = torch.empty_like(q0)
    dst = torch.empty((n, HG * 132), dtype=torch.uint8, device=dev)
    for packed in (None, dst):
        nvfp4_sparse_prefill(
            q0, kv, idx, table, zeros, zeros, 1, D**-0.5, out, pack_out=packed
        )


# MiniMax M3.1 local attention operations.

# FP8 sparse decode for high-concurrency TP4 verification on gfx950.
#
# Contiguous NVFP4 slabs supply the keys and values. For a partial final
# wave of workgroups, split only the tail. Above 704 rows, neighboring
# queries can share page loads through a two-query workgroup on eight
# XCDs. Use the four-query mapping if the topology is unavailable.


@torch.no_grad()
def flash_decode_nvfp4_fp8(
    q: torch.Tensor,
    k_cache,
    v_cache,
    req_to_token: torch.Tensor,
    seq_lens: torch.Tensor,
    slot_ids: torch.Tensor,
    block_size: int,
    topk_idx: torch.Tensor,
    sm_scale: float,
    v_scale: float,
    out_quant: str = "",
    *,
    out_bufs=None,
    scratch_bufs=None,
):
    """Decode at least 257 rows from contiguous NVFP4 slabs on gfx950."""
    batch_size = q.shape[0]
    quant = out_quant == "mxfp8_o"
    if quant:
        if out_bufs is None:
            codes, scales, tile = prequant_buffers(batch_size, 6144, 2048, q.device)
            if not tile:
                codes = codes[:batch_size]
            codes = codes.view(torch.float8_e4m3fn)
        else:
            codes, scales, tile = out_bufs
        out = q
        tile_flag = 16 if tile else 0
    else:
        out = torch.empty_like(q) if out_bufs is None else out_bufs
        codes, scales, tile_flag = q, q, 0

    lut = nvfp4_e4m3_lut(q.device)
    stream = torch.cuda.current_stream()
    max_topk = topk_idx.shape[2]
    max_kv_len = req_to_token.shape[1]
    max_slots = k_cache.payload.shape[0] * k_cache.page_size

    xcds = initialize_xcd_topology()
    cus = torch.cuda.get_device_properties(q.device).multi_processor_count

    if (
        batch_size < 257
        or max_topk != TOPK_QUAD
        or not is_contiguous_slab(k_cache, v_cache)
    ):
        raise ValueError(
            "FP8 decode requires at least 257 rows, top-16 and a contiguous slab"
        )
    if batch_size >= 705:
        if xcds == 8:
            # Keep four two-query workgroups for the same request on one XCD.
            n_wg = (batch_size + 1) // 2
            per_xcd = ((n_wg + 31) // 32) * 4
            gx = 8 * per_xcd
        else:
            n_wg = gx = (batch_size + 3) // 4
            per_xcd = 0
        exe = compile_sglang_fp8_sparse_group(quant=quant, xcds=xcds)
        run_compiled(
            exe,
            batch_size,
            max_topk,
            max_kv_len,
            max_slots,
            k_cache.page_size,
            req_to_token.stride(0),
            topk_idx.stride(0),
            topk_idx.stride(1),
            q.stride(0),
            q.stride(1),
            out.stride(0),
            out.stride(1),
            tile_flag,
            float(sm_scale * _LOG2E),
            float(v_scale),
            q.data_ptr(),
            k_cache.payload.data_ptr(),
            req_to_token.data_ptr(),
            topk_idx.data_ptr(),
            seq_lens.data_ptr(),
            slot_ids.data_ptr(),
            lut.data_ptr(),
            out.data_ptr(),
            codes.data_ptr(),
            scales.data_ptr(),
            gx,
            n_wg,
            per_xcd,
            stream,
        )
        return (codes, scales, batch_size) if quant else out

    heavy, tpx, splits, gx = _schedule(batch_size, cus, xcds)
    use_tail = splits > 1
    if use_tail:
        if scratch_bufs is None:
            scratch_bufs = maybe_alloc_fp8_scratch(batch_size, q.device)
        part, cnt = scratch_bufs
        size = xcds * tpx
        if (
            part.dtype != torch.float32
            or cnt.dtype != torch.int32
            or part.numel() < size * splits * 64 * PART_F
            or cnt.numel() < size
            or not part.is_contiguous()
            or not cnt.is_contiguous()
            or part.device != q.device
            or cnt.device != q.device
        ):
            raise ValueError("Insufficient or incompatible FP8 tail scratch")
    else:
        part, cnt = q, q  # pointers are unused by the single-split kernel
    prefetch = (not use_tail) and (gx * splits <= cus)
    exe = compile_sglang_fp8_sparse_decode(
        splits=splits,
        xcds=xcds,
        quant=quant,
        tail=use_tail,
        prefetch=prefetch,
        xcd_group=8,
    )
    run_compiled(
        exe,
        batch_size,
        max_topk,
        max_kv_len,
        max_slots,
        k_cache.page_size,
        req_to_token.stride(0),
        topk_idx.stride(0),
        topk_idx.stride(1),
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        tile_flag,
        float(sm_scale * _LOG2E),
        float(v_scale),
        q.data_ptr(),
        k_cache.payload.data_ptr(),
        req_to_token.data_ptr(),
        topk_idx.data_ptr(),
        seq_lens.data_ptr(),
        slot_ids.data_ptr(),
        lut.data_ptr(),
        out.data_ptr(),
        part.data_ptr(),
        cnt.data_ptr(),
        codes.data_ptr(),
        scales.data_ptr(),
        part.numel() * 4,
        gx,
        heavy,
        tpx,
        stream,
    )
    return (codes, scales, batch_size) if quant else out


# Sparse NVFP4 decode with one, two, four or eight chunks per row.
#
# A single chunk streams consecutive pages directly. For multiple chunks
# the grid keeps a row on one XCD. Its last workgroup combines partial sums
# and resets the cache-line-aligned counter. Each graph owns its scratch.


@torch.no_grad()
def flash_decode_nvfp4_fused(
    q,
    k_cache,
    v_cache,
    req_to_token,
    seq_lens,
    slot_ids,
    block_size,
    topk_idx,
    sm_scale,
    v_scale,
    out_quant="",
    *,
    out_bufs=None,
    scratch_bufs=None,
    splits=None,
    index_score=None,
    final_seq_lens=None,
):
    batch_size = q.shape[0]
    max_topk = topk_idx.shape[2]
    quant = out_quant == "mxfp8_o"
    splits = stock_chunks_for(batch_size, max_topk) if splits is None else splits
    assert splits in (1, 2, 4, 8), (
        f"Unsupported splits={splits} for batch_size={batch_size}"
    )
    select16 = index_score is not None and max_topk == 16 and final_seq_lens is not None
    if select16:
        s_row = int(index_score.stride(1))
        width = index_score.shape[-1]
        s_ptr = int(index_score.data_ptr())
        fs_ptr = int(final_seq_lens.data_ptr())
    else:
        s_row, width, s_ptr, fs_ptr = 0, 0, 0, 0

    stream = torch.cuda.current_stream(q.device)
    if quant:
        if out_bufs is None:
            codes, scales, tile = prequant_buffers(batch_size, 6144, 2048, q.device)
            if not tile:
                codes = codes[:batch_size]
            codes = codes.view(torch.float8_e4m3fn)
        else:
            codes, scales, tile = out_bufs
        out = q
        tile_flag = 16 if tile else 0
    else:
        out = torch.empty_like(q) if out_bufs is None else out_bufs
        codes, scales, tile_flag = q, q, 0

    if splits > 1:
        if scratch_bufs is not None:
            part, cnt = scratch_bufs
            if (
                part.dtype != torch.int32
                or cnt.dtype != torch.int32
                or part.numel() < batch_size * splits * 64 * _PART_STRIDE_DW
                or cnt.numel() < batch_size * _CNT_STRIDE_DW
                or not part.is_contiguous()
                or not cnt.is_contiguous()
                or part.device != q.device
                or cnt.device != q.device
            ):
                raise ValueError("Insufficient or incompatible split decode scratch")
        else:
            part, cnt = _get_owned_scratch(batch_size, splits, q.device, stream)
    else:
        part, cnt = q, q

    pay_page, pay_head, _ = k_cache.payload_strides()
    sc_page, sc_head, _ = k_cache.scale_strides()
    _rpx = 1 if splits in (4, 8) else 8
    tile_r = 8 * _rpx
    gx = ((batch_size + tile_r - 1) // tile_r) * tile_r * splits
    single_slab = is_contiguous_slab(k_cache, v_cache)
    exe = compile_fused_sparse_decode(
        splits=splits,
        single_slab=single_slab,
        quant=quant,
        select16=select16,
    )
    run_compiled(
        exe,
        batch_size,
        max_topk,
        req_to_token.shape[1],
        k_cache.payload.shape[0] * k_cache.page_size,
        k_cache.page_size,
        req_to_token.stride(0),
        topk_idx.stride(0),
        topk_idx.stride(1),
        q.stride(0),
        q.stride(1),
        pay_page // 4,
        pay_head // 4,
        sc_page,
        sc_head,
        out.stride(0),
        out.stride(1),
        tile_flag,
        float(sm_scale * _LOG2E),
        float(v_scale),
        q.data_ptr(),
        k_cache.payload.data_ptr(),
        k_cache.scales.data_ptr(),
        v_cache.payload.data_ptr(),
        v_cache.scales.data_ptr(),
        req_to_token.data_ptr(),
        topk_idx.data_ptr(),
        seq_lens.data_ptr(),
        slot_ids.data_ptr(),
        out.data_ptr(),
        codes.data_ptr(),
        scales.data_ptr(),
        part.data_ptr(),
        cnt.data_ptr(),
        k_cache.payload.shape[0] * pay_page,
        k_cache.scales.shape[0] * sc_page,
        part.numel() * 4 if splits > 1 else 4,
        s_ptr,
        fs_ptr,
        s_row,
        width,
        gx,
        stream,
    )
    return (codes, scales, batch_size) if quant else out


class SparseDecodePlan:
    is_contiguous_slab = staticmethod(attention_common.is_contiguous_slab)
    can_use_sparse_decode = staticmethod(attention_common.can_use_sparse_decode)

    def __init__(self, rows: int):
        self.rows = rows
        self.chunks = sparse_attention_kernel.stock_chunks_for(rows)
        self.scratch = None

    @staticmethod
    def warmup(q, k, v, table, lengths, slots, ids, scores):
        for splits in (4, 8):
            for out_quant in ("", "mxfp8_o"):
                flash_decode_nvfp4_fused(
                    q,
                    k,
                    v,
                    table,
                    lengths,
                    slots,
                    128,
                    ids,
                    128**-0.5,
                    1.0,
                    out_quant,
                    splits=splits,
                    index_score=scores,
                    final_seq_lens=lengths[-1:],
                )

    def __call__(self, q, *metadata, index_score=None, final_lengths=None):
        rows = self.rows
        if q.size(0) != rows:
            raise ValueError("Sparse decode plan and query batch sizes differ")
        device = q.device
        if self.chunks == 1:
            # The FP8 path is tuned for the second half of a 256-row tile.
            if rows >= 257:
                if self.scratch is None:
                    self.scratch = sparse_attention_kernel.maybe_alloc_fp8_scratch(
                        rows, device
                    )
                return flash_decode_nvfp4_fp8(q, *metadata, scratch_bufs=self.scratch)
            return flash_decode_nvfp4_fused(q, *metadata, splits=1)

        splits = self.chunks
        if self.scratch is None:
            self.scratch = sparse_attention_kernel.alloc_fused_scratch(
                rows, splits, device
            )
        return flash_decode_nvfp4_fused(
            q,
            *metadata,
            scratch_bufs=self.scratch,
            splits=splits,
            index_score=index_score,
            final_seq_lens=final_lengths,
        )


# Sparse prefill and per-step decode on a contiguous NVFP4 slab.


def unit_scale(value):
    return 1.0 if value is None else value


class PrefillIndex:
    """Compute the causal page counts once per ragged prompt chunk."""

    def __init__(
        self,
        req_to_token,
        request_ids,
        cu_seqlens,
        seq_lens,
        prefix_lens,
        num_rows,
        max_query_len,
        max_seq_len,
    ):
        self.table = page_table(req_to_token, request_ids, max_seq_len)
        self.cu_seqlens = cu_seqlens.contiguous()
        self.seq_lens = seq_lens.contiguous()
        self.max_query_len = max_query_len
        self.max_seq_len = max_seq_len

        # A row sees its request's cached prefix and this chunk up to
        # and including itself. Empty requests have no query rows.
        rows = torch.arange(num_rows, device=req_to_token.device, dtype=torch.int32)
        req = torch.searchsorted(self.cu_seqlens[1:], rows, right=True)
        positions = rows + (prefix_lens - self.cu_seqlens[:-1])[req]
        self.num_valid_pages = (positions + 128) // 128
        width = score_width(max_seq_len)
        self.score = torch.empty(
            (1, num_rows, width), dtype=torch.float32, device=req_to_token.device
        )

    def __call__(
        self, q: torch.Tensor, cache, init_blocks: int, local_blocks: int
    ) -> torch.Tensor:
        out = torch.empty((1, q.size(0), 16), dtype=torch.int32, device=q.device)
        return index_prefill_top16(
            q.to(torch.float8_e4m3fn).contiguous(),
            index_pages(cache),
            self.table,
            self.cu_seqlens,
            self.seq_lens,
            init_blocks,
            local_blocks,
            out,
            max_query_len=self.max_query_len,
            max_seq_len=self.max_seq_len,
            num_valid_pages=self.num_valid_pages,
            score=self.score,
        )


class SparseDecode:
    """All layers of a captured forward share one mapping and one scratch pair."""

    def __init__(self, req_to_token, lengths, slot_ids):
        self.req_to_token = req_to_token
        self.lengths = lengths.int().contiguous()
        self.slot_ids = slot_ids.int().contiguous()
        self.plan = SparseDecodePlan(lengths.numel())

    def try_launch(
        self,
        q: torch.Tensor,
        k_cache,
        v_cache,
        top: torch.Tensor,
        out_quant: str,
        q_scale: float | None,
        k_scale: float | None,
        v_scale: float | None,
        *,
        index_score: torch.Tensor | None = None,
        final_lengths: torch.Tensor | None = None,
    ):
        rows = q.size(0)
        if not (
            self.req_to_token.dtype == top.dtype == torch.int32
            and self.req_to_token.stride(1) == 1
            and top.shape == (1, rows, 16)
            and self.lengths.numel() == self.slot_ids.numel() == rows
            and self.req_to_token.device
            == q.device
            == top.device
            == self.lengths.device
            == self.slot_ids.device
            and self.plan.is_contiguous_slab(k_cache, v_cache)
            and self.plan.can_use_sparse_decode(
                q, k_cache, v_cache, top, 128, out_quant
            )
        ):
            return None

        args = (
            q,
            k_cache,
            v_cache,
            self.req_to_token,
            self.lengths,
            self.slot_ids,
            128,
            top,
            128**-0.5 * unit_scale(q_scale) * unit_scale(k_scale),
            unit_scale(v_scale),
            out_quant,
        )
        return self.plan(*args, index_score=index_score, final_lengths=final_lengths)


def _warm_decode(device, cache_type) -> None:
    """Compile both local top-16 prologues before the first capture."""
    raw = torch.zeros((2, 18432), dtype=torch.uint8, device=device)

    def cache(offset):
        return cache_type(
            raw[:, offset : offset + 8192].view(2, 1, 128, 64),
            raw[:, offset + 8192 : offset + 9216].view(2, 1, 128, 8),
        )

    k, v = cache(0), cache(9216)
    q = torch.zeros((8, 16, 128), dtype=torch.bfloat16, device=device)
    table = torch.zeros((1, 128), dtype=torch.int32, device=device)
    lengths = torch.ones(8, dtype=torch.int32, device=device)
    slots = torch.zeros_like(lengths)
    ids = torch.zeros((1, 8, 16), dtype=torch.int32, device=device)
    scores = torch.zeros((1, 8, 64), dtype=torch.float32, device=device)
    SparseDecodePlan.warmup(q, k, v, table, lengths, slots, ids, scores)


class SparseAttention:
    """Device code is shared. Index scores and scratch belong to one batch."""

    decode = SparseDecode
    prefill_index = PrefillIndex

    def __init__(self, device, cache_type):
        self.device = device
        self.cache_type = cache_type

    def warm_up(self):
        _warm_decode(self.device, self.cache_type)
        warm_up_index(self.device, 1)
        warm_up_prefill(self.device)

    def blocker(self, q, k, v, top, slots, which, seq, workspace, scale, *, dst=None):
        return self._check(q, main_slab(k, v), top, slots, which, seq, workspace)

    @staticmethod
    def _check(q, source, top, slots, which, seq, workspace):
        if not MIN_ROWS <= q.size(0) <= MAX_ROWS:
            return "query count outside the long prefill kernel range"
        _, _, _, req, pos, span = workspace.meta
        if source is None or not (
            slots.dtype in (torch.int32, torch.int64)
            and slots.ndim == 2
            and slots.stride(1) == 1
            and seq.numel() >= 1
            and which.numel() == seq.numel()
            and all(
                t.is_contiguous()
                and t.dtype in (torch.int32, torch.int64)
                and t.device == q.device
                for t in (seq, which, req, pos)
            )
            and 0 < span <= 65536
            and span % 2 == 0
            and top.shape == (1, q.size(0), 16)
            and top.dtype == torch.int32
            and top.stride(2) == 1
            and top.stride(1) == 16
            and q.device == slots.device == top.device == source.device
        ):
            return "incompatible NVFP4 slab, metadata or top-16 layout"
        return None

    def __call__(self, q, k, v, top, slots, which, seq, workspace, scale, *, dst=None):
        source = main_slab(k, v)
        if self._check(q, source, top, slots, which, seq, workspace):
            return None
        ids, positions, start, req, pos, span = workspace.meta
        # The Gluon layout has two 64-token tiles per NVFP4 page.
        packed = torch.empty(
            (span // 2, 2, 128, 72), dtype=torch.uint8, device=q.device
        )
        pack_nvfp4_prefill(source, slots, which, seq, req, pos, out=packed)
        if workspace.table is None:
            pages = torch.arange(span // 2, dtype=torch.int32, device=start.device)
            workspace.table = start[:, None] // 2 + pages[None, :]

        if not (
            dst is not None
            and dst.dtype == torch.uint8
            and dst.shape == (q.size(0), 2112)
            and dst.is_contiguous()
            and dst.device == q.device
        ):
            dst = None
        out = torch.empty_like(q) if dst is None else q
        nvfp4_sparse_prefill(
            q,
            packed,
            top,
            workspace.table,
            ids,
            positions,
            1,
            scale,
            out,
            pack_out=dst,
        )
        return out if dst is None else dst


def prepare(device, cache_type):
    """Bind sparse attention using the caller's two-tensor NVFP4 cache type.

    Outputs round once to BF16. test_minimax_m31_sparse_attention.py checks
    the packed pages, the selected pages and unit outputs exactly."""

    return SparseAttention(torch.device(device), cache_type)
