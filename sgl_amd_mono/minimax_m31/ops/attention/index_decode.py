# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Local index scoring for one or two DSpark requests. Larger batches use context parallelism."""

import torch

from ..common.host_stream import current_stream as _current_stream
from ..common.launch import run_compiled
from .index_prefill import nvfp4_e4m3_lut

TARGET_WAVES = 3072


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _end_bytes(t: torch.Tensor) -> int:
    """Bytes from the data pointer to the end of the last element."""
    return (
        sum((n - 1) * s for n, s in zip(t.shape, t.stride())) + 1
    ) * t.element_size()


def score_local(query, pages, score, table, lengths, bound):
    """Score one head and eight verify rows per request on the local rank."""
    from .kernels.index_decode_score_firstpage_d128_p128_h1 import (
        compile_score_first_page,
    )
    from .kernels.index_decode_score_page_d128_p128_h1 import compile_score_page

    reqs = lengths.numel()
    if reqs not in (1, 2) or query.shape != (reqs * 8, 128):
        raise ValueError("Local scoring requires one or two eight-row requests")
    # One request uses two waves per page. Two requests use one wave each.
    max_blocks = _cdiv(bound, 128)
    splits = min(TARGET_WAVES // 2, max_blocks)
    exe = compile_score_page(8) if reqs == 1 else compile_score_first_page(8, True)
    run_compiled(
        exe,
        query.data_ptr(),
        pages.data_ptr(),
        nvfp4_e4m3_lut(query.device).data_ptr(),
        score.data_ptr(),
        table.data_ptr(),
        lengths.data_ptr(),
        int(pages.stride(0)),
        int(query.stride(0)),
        int(score.stride(1)),
        _end_bytes(score),
        _end_bytes(table),
        max_blocks,
        splits,
        reqs,
        int(table.stride(0)),
        0,
        1,
        _current_stream(),
    )


def select_local(score, lengths, top):
    """Select from the local scores when the attention prologue is unfused."""
    from .kernels.index_topk_top16_indices_p128_plain_wave4 import (
        compile_top16_indices_wave4,
    )

    run_compiled(
        compile_top16_indices_wave4(),
        score.data_ptr(),
        int(score.stride(0)),
        int(score.stride(1)),
        score.shape[-1],
        lengths.data_ptr(),
        8,
        top.data_ptr(),
        int(top.stride(0)),
        int(top.stride(1)),
        score.shape[1],
        1,
        _current_stream(),
    )
