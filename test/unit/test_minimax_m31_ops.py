# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the boundary between local operators and peer communication."""

import pytest
import torch

from sgl_amd_mono.minimax_m31.ops import draft_verify as attention_draft
from sgl_amd_mono.minimax_m31.ops import mxfp8_linear as linear
from sgl_amd_mono.minimax_m31.ops.attention import api as attention
from sgl_amd_mono.minimax_m31.ops.comm import concat_gather as concat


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
    assert not attention_draft.prepare()(**(args | {"k_scale": 0.5}))
    assert torch.all(output == -1)

    def partial_write(**kwargs):
        output.zero_()
        raise RuntimeError("launch failed")

    monkeypatch.setattr(attention_draft, "draft_prefix_stage1", partial_write)
    with pytest.raises(RuntimeError, match="launch failed"):
        attention_draft.prepare()(**args)


def test_sparse_scratch_is_private_to_each_plan(monkeypatch):
    monkeypatch.setattr(attention.fused, "alloc_fused_scratch", lambda *args: object())
    monkeypatch.setattr(
        attention.fused,
        "flash_decode_nvfp4_fused",
        lambda *args, **kw: kw["scratch_bufs"],
    )
    q = torch.empty(8, 16, 128)
    first, second = attention.SparseDecodePlan(8), attention.SparseDecodePlan(8)
    scratch = first(q)
    assert scratch is not None
    assert first(q) is scratch
    assert second(q) is not scratch


@pytest.mark.parametrize("size", [1, 2, 8])
def test_local_projection_is_independent_of_peer_support(size, monkeypatch):
    monkeypatch.setattr(concat.dist, "get_world_size", lambda group: size)
    assert (6144, 2048) in linear.tuned_shapes()
    assert "four ranks" in concat.prepare(None, 0, None)


def test_uncovered_local_shape_preserves_checkpoint_bytes():
    weights = torch.arange(256 * 128, dtype=torch.uint8).view(256, 128)
    scales = torch.arange(256 * 4, dtype=torch.uint8).view(256, 4)
    original = weights.clone(), scales.clone()
    result = linear.prepare(
        weights.view(torch.float8_e4m3fn), scales, max_rows=1, inplace=True
    )
    assert isinstance(result, str) and "incomplete packed MXFP8 coverage" in result
    assert torch.equal(weights, original[0])
    assert torch.equal(scales, original[1])


def test_sample_rows_rejects_an_unsupported_index_before_launch():
    from sgl_amd_mono.minimax_m31.ops import sample_rows

    op = sample_rows.prepare("cpu")
    probabilities = torch.empty(2, 8, 200064, device="meta")
    rows = torch.arange(4)[::2]
    seed = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(ValueError, match="contiguous or broadcast"):
        op(probabilities, rows, seed)
