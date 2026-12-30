# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 local attention operations."""

import torch

from ...gfx950.launch import run_compiled
from ...gfx950.stages import attention, sparse_attention
from ...gfx950.stages.attention import _LOG2E, PART_F, is_contiguous_slab
from ...gfx950.stages.sparse_attention import (
    _CNT_STRIDE_DW,
    _PART_STRIDE_DW,
    TOPK_QUAD,
    _get_owned_scratch,
    _schedule,
    compile_fused_sparse_decode,
    compile_sglang_fp8_sparse_decode,
    compile_sglang_fp8_sparse_group,
    initialize_xcd_topology,
    maybe_alloc_fp8_scratch,
    nvfp4_e4m3_lut,
    stock_chunks_for,
)
from ..gemm.mxfp8_linear import prequant_buffers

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
    is_contiguous_slab = staticmethod(attention.is_contiguous_slab)
    can_use_sparse_decode = staticmethod(attention.can_use_sparse_decode)

    def __init__(self, rows: int):
        self.rows = rows
        self.chunks = sparse_attention.stock_chunks_for(rows)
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
                    self.scratch = sparse_attention.maybe_alloc_fp8_scratch(
                        rows, device
                    )
                return flash_decode_nvfp4_fp8(q, *metadata, scratch_bufs=self.scratch)
            return flash_decode_nvfp4_fused(q, *metadata, splits=1)

        splits = self.chunks
        if self.scratch is None:
            self.scratch = sparse_attention.alloc_fused_scratch(rows, splits, device)
        return flash_decode_nvfp4_fused(
            q,
            *metadata,
            scratch_bufs=self.scratch,
            splits=splits,
            index_score=index_score,
            final_seq_lens=final_lengths,
        )
