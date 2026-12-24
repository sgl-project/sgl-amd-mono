# SPDX-License-Identifier: Apache-2.0
"""Gather M3.1 NVFP4 token slots into kernel-ready 128-token attention pages."""

import torch
import triton
import triton.language as tl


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
    HEADS: tl.constexpr,
):
    pg = tl.program_id(0)
    h = tl.program_id(1)
    side = 9216 * HEADS
    scales = 8192 * HEADS
    t = tl.arange(0, R)
    request = tl.load(page_req + pg * 2)
    pool = tl.load(request_ids + request).to(tl.int64)
    length = tl.load(lengths + request)
    pos = tl.load(page_pos + pg * 2) * 64 + t
    valid = pos < length
    ids = tl.load(slots + pool * row_stride + pos, valid, other=0).to(tl.int64)
    # Negative slots are aliases in the circular token table.
    ids = (ids + capacity) % capacity
    p = (ids // 128) * (2 * side)
    token = ids % 128
    col = tl.arange(0, 64)
    data = p + h * 8192 + token * 64
    dst = dst_ptr + pg * (2 * side) + h * 8192
    k = tl.load(src + data[:, None] + col[None, :], valid[:, None], other=0)
    tl.store(dst + t[:, None] * 64 + col[None, :], k)
    # Transpose V nibbles in groups of eight tokens. Each input byte is loaded once.
    v = tl.load(src + side + data[:, None] + col[None, :], valid[:, None], other=0)
    x = tl.reshape(v, (R // 8, 4, 2, 64))
    x = tl.permute(x, (0, 3, 1, 2))
    first, second = tl.split(x)
    lo = (first & 15) | ((second & 15) << 4)
    hi = (first >> 4) | (second & 240)
    vals = tl.permute(tl.join(lo, hi), (0, 1, 3, 2))
    tl.store(dst + side + tl.arange(0, R * 64), tl.reshape(vals, (R * 64,)))
    g = tl.arange(0, 8)
    scale = p + scales + h * 1024 + token * 8
    dst = dst_ptr + pg * (2 * side) + scales + h * 1024
    ks = tl.load(src + scale[:, None] + g[None, :], valid[:, None], other=0)
    vs = tl.load(src + side + scale[:, None] + g[None, :], valid[:, None], other=0)
    loc = 256 * (t // 32) + 16 * ((t // 8) % 4) + 4 * (t % 4) + 2 * ((t // 4) % 2)
    tl.store(dst + loc[:, None] + 64 * (g[None, :] // 2) + g[None, :] % 2, ks)
    tl.store(dst + side + t[:, None] + 128 * g[None, :], vs)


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
    order, each for all KV heads in turn. The metadata lists pairs of
    consecutive 64-token tiles per page. Positions are tile numbers within a
    request, not physical page numbers.
    """
    heads = out.shape[1] // 2 if out.ndim == 4 else 0
    if (
        src.ndim != 2
        or not heads
        or src.shape[1] != 18432 * heads
        or not src.shape[0]
        or src.dtype != torch.uint8
        or not src.is_contiguous()
    ):
        raise ValueError(
            "Expected packed NVFP4 source pages of 18432 bytes per KV head"
        )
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
        out.shape != (pages, 2 * heads, 128, 72)
        or out.dtype != torch.uint8
        or out.device != src.device
        or not out.is_contiguous()
        or out.untyped_storage().data_ptr() == src.untyped_storage().data_ptr()
    ):
        raise ValueError(
            "Expected a separate contiguous uint8 output [pages, 2 * heads, 128, 72]"
        )
    if pages == 0:
        return
    _batch_pack[(pages, heads)](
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
        heads,
        num_warps=4,
    )
