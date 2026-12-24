# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the boundary between optional draft and packed TP4 operations."""

import pytest
import torch

from sgl_amd_mono.minimax_m31.ops import draft_prefix, tp4


def test_draft_decline_leaves_the_destination_intact(monkeypatch):
    output = torch.full((7, 16, 128), -1.0, dtype=torch.bfloat16)
    args = dict(
        q_extend=torch.zeros_like(output),
        k_extend=None,
        v_extend=None,
        k_buffer=torch.empty(0, dtype=torch.float8_e4m3fn),
        v_buffer=torch.empty(0, dtype=torch.float8_e4m3fn),
        qo_indptr=torch.tensor([0, 7]),
        kv_indptr=torch.tensor([0, 1], dtype=torch.int32),
        kv_indices=torch.tensor([0]),
        sm_scale=1.0,
        o_out=output,
        k_scale=1.0,
        v_scale=1.0,
        sliding_window_size=4096,
        l_ext=7,
        l_pad=8,
        att_out=None,
        att_lse=None,
        max_splits=8,
    )
    assert not draft_prefix.try_verify(**(args | {"k_scale": 0.5}))
    assert torch.all(output == -1)

    def partial_write(**kwargs):
        output.zero_()
        raise RuntimeError("launch failed")

    monkeypatch.setattr(draft_prefix.prefix, "draft_prefix_stage1", partial_write)
    with pytest.raises(RuntimeError, match="launch failed"):
        draft_prefix.try_verify(**args)


def test_sparse_scratch_is_private_to_each_plan(monkeypatch):
    from sgl_amd_mono.minimax_m31.ops.attention.sparse_decode_gqa16_d128_p128_top16 import (
        plan,
    )

    monkeypatch.setattr(plan.fused, "alloc_fused_scratch", lambda *args: object())
    monkeypatch.setattr(
        plan.fused, "flash_decode_nvfp4_fused", lambda *args, **kw: kw["scratch_bufs"]
    )
    q = torch.empty(8, 16, 128)
    first, second = tp4.SparseDecodePlan(8), tp4.SparseDecodePlan(8)
    scratch = first(q)
    assert scratch is not None
    assert first(q) is scratch
    assert second(q) is not scratch
