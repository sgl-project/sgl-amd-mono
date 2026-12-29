# SPDX-License-Identifier: Apache-2.0
"""Check the TP4 decode branches and reuse their scratch with changed data."""

CASES = {
    "multi_split": 32,
    "single": 240,
    "tail": 264,
    "group": 712,
    "short_tail": (64, 9),
    "middle": (4096, 3073),
    "high_ties": (8192, 8191),
    "verify_lookahead": (8256, 8193),
    "last_page": (16384, 16384),
}


def check(case):
    import torch

    from sgl_amd_mono.minimax_m31.ops.attention.sparse_decode import SparseDecodePlan

    from .reference import fill_pages, inputs

    if isinstance(case, tuple):
        return _check_page_ids(*case)

    rows = case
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


def _check_page_ids(width, live):
    """Check the actual decode prologue, including ties and invalid padding."""
    import torch

    from sgl_amd_mono.minimax_m31.ops.attention.index_topk import select_top16
    from sgl_amd_mono.minimax_m31.ops.attention.sparse_decode import SparseDecodePlan

    from .reference import inputs, select

    scores = torch.zeros((1, 8, width), device="cuda")
    scores[0, 1] = torch.arange(width, device="cuda", dtype=torch.float32)
    scores[0, 2] = scores[0, 1].remainder(7)
    scores[..., live:] = 1.0e6

    # Map every logical page into the 16-page fixture, even for a 2M context.
    args = list(inputs(8, "cuda"))
    table, lengths, selected = args[3], args[4], args[7]
    args[3] = table.repeat(1, width // 16)
    lengths.copy_(torch.arange(128 * live - 7, 128 * live + 1, device="cuda"))
    selected.fill_(-2)
    SparseDecodePlan(8)(*args, index_score=scores, final_lengths=lengths[-1:])
    expected = select(scores, live)
    torch.testing.assert_close(selected, expected, rtol=0, atol=0)

    # A layout declined by the fused decoder must pick exactly the same pages.
    selected.fill_(-2)
    select_top16(scores, selected, (lengths + 127) // 128)
    torch.testing.assert_close(selected, expected, rtol=0, atol=0)
