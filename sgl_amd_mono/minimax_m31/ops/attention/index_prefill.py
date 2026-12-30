# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/score_prefill/host.py
"""Compile cache + launch wrapper of the FlyDSL NVFP4 prefill index scorer."""

import functools
import math

import torch

from ...gfx950.launch import current_stream as _current_stream
from ...gfx950.launch import run_compiled
from ...gfx950.stages import index_topk
from ...gfx950.warm_up import launcher

# Workgroups to aim for: query tiles see causal windows of different lengths, so more, shorter segments (>= 4 blocks)
# balance the tail; 2048 was best of a 512..4096 sweep.
TARGET_WORKGROUPS = 2048
# segments are added until the last round of resident workgroups is this full (5 x 13K on 120K, 4 heads: -6.4%)
MIN_ROUND_FILL = 0.9
WORKGROUPS_PER_CU = 2
# Segments per query tile: small query counts on long contexts need many short segments to fill the GPU.
MAX_SEGMENTS = 1024


_NVFP4_E4M3_LUT: dict[torch.device, torch.Tensor] = {}


def nvfp4_e4m3_lut(device: torch.device) -> torch.Tensor:
    """[256] int64: byte j of entry s is e4m3_rn_satfinite(m_j * e4m3(s)) for the E2M1 magnitudes m = 0, 0.5, 1,
    1.5, 2, 3, 4, 6: the fp8 key of code magnitude j under block scale byte s."""
    lut = _NVFP4_E4M3_LUT.get(device)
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
        _NVFP4_E4M3_LUT[device] = lut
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
        from ...gfx950.stages.index_topk import compile_score_prefill_shared

        return compile_score_prefill_shared(heads)
    return index_topk.compile_score_prefill(heads)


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
    assert _cdiv(max_seq_len, index_topk.BLK) <= score.shape[2]
    exe, nseg, qt, grid, shared = _score_plan(
        heads,
        batch,
        max_query_len,
        max_seq_len,
        q_idx.device,
        total_q=total_q,
    )
    lut = () if shared else (nvfp4_e4m3_lut(q_idx.device).data_ptr(),)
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
    max_blocks = _cdiv(max_seq_len, index_topk.BLK)
    work = max_blocks * _cdiv(max_query_len, 256) * batch * heads
    shared = max_query_len * heads <= 128 or work < SMALL_WORK
    target = TARGET_WORKGROUPS
    if shared and work < MID_WORK:
        target = SMALL_TARGET
    elif not shared and max_seq_len - max_query_len < 32768 and max_seq_len >= 16384:
        target = 1024
    tile_q = 128 if shared else index_topk.TILE_Q
    qt = _cdiv(max_query_len * heads, tile_q)
    # Use active query tiles (bounded by total_q) so ragged cached batches do not
    # let ghost tiles crush nseg down to 1-2 across long-prefix requests.
    active_qt = (
        min(qt * batch, _cdiv(total_q * heads, tile_q) + batch)
        if total_q is not None
        else qt * batch
    )
    # stages/index_topk.py: segments of whole 4-block store groups; shared: single blocks
    min_seg = 1 if shared else index_topk.GROUP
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
