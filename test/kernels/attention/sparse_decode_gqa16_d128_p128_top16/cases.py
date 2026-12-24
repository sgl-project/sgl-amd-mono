# SPDX-License-Identifier: Apache-2.0
"""Check the TP4 decode branches and reuse their scratch with changed data."""

CASES = {"multi_split": 32, "single": 240, "tail": 264, "group": 712}


def check(rows):
    import torch

    from sgl_amd_mono.minimax_m31.ops.attention.sparse_decode_gqa16_d128_p128_top16 import (
        m31_sparse_fp8 as fp8,
    )
    from sgl_amd_mono.minimax_m31.ops.attention.sparse_decode_gqa16_d128_p128_top16 import (
        m31_sparse_frozen as single,
    )
    from sgl_amd_mono.minimax_m31.ops.attention.sparse_decode_gqa16_d128_p128_top16 import (
        m31_sparse_fused as fused,
    )

    from .reference import fill_pages, inputs

    args = inputs(rows, "cuda")
    q, k, v = args[:3]
    assert single.can_use_sparse_decode(q, k, v, args[7], 128)
    assert single.is_contiguous_slab(k, v)
    scratch = None
    if rows >= 257:
        fn = fp8.flash_decode_nvfp4_fp8
        scratch = fp8.maybe_alloc_fp8_scratch(rows, q.device)
    elif fused.stock_chunks_for(rows) > 1:
        fn = fused.flash_decode_nvfp4_fused
        scratch = fused.alloc_fused_scratch(
            rows, fused.stock_chunks_for(rows), q.device
        )
    else:
        fn = single.flash_decode_nvfp4
    kwargs = dict(scratch_bufs=scratch) if scratch is not None else {}
    for sign in (1, -1):
        fill_pages(v, sign)
        out = fn(*args, **kwargs)
        torch.testing.assert_close(out, torch.full_like(q, sign), atol=0, rtol=0)
        if scratch is not None:
            assert torch.count_nonzero(scratch[1]).item() == 0
