# SPDX-License-Identifier: Apache-2.0
"""Check the TP4 decode branches and reuse their scratch with changed data."""

CASES = {"multi_split": 32, "single": 240, "tail": 264, "group": 712}


def check(rows):
    import torch

    from sgl_amd_mono.minimax_m31.ops.attention.api import SparseDecodePlan

    from .reference import fill_pages, inputs

    args = inputs(rows, "cuda")
    q, k, v = args[:3]
    plan = SparseDecodePlan(rows)
    assert plan.can_use_sparse_decode(q, k, v, args[7], 128)
    assert plan.is_contiguous_slab(k, v)
    for sign in (1, -1):
        fill_pages(v, sign)
        out = plan(*args)
        torch.testing.assert_close(out, torch.full_like(q, sign), atol=0, rtol=0)
        if plan.scratch is not None:
            assert torch.count_nonzero(plan.scratch[1]).item() == 0
