# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the boundary between local operators and peer communication."""

import pytest
import torch

from sgl_amd_mono.minimax_m31.ops import comm
from sgl_amd_mono.minimax_m31.ops.attention import api as attention
from sgl_amd_mono.minimax_m31.ops.attention import draft as attention_draft
from sgl_amd_mono.minimax_m31.ops.gemm import api as gemm
from sgl_amd_mono.minimax_m31.ops.moe import api as moe
from sgl_amd_mono.minimax_m31.ops.sampling import api as sampling


def test_sampling_exports_callable_launchers():
    assert callable(sampling.top_p.fused_temp_top_p_softmax)
    assert callable(sampling.top_p.top_p_mask)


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
def test_local_projection_is_independent_of_peer_support(size):
    # The same local projection can be used by different sharding plans.
    assert (6144, 2048) in gemm.linear.tuned_shapes()
    with pytest.raises(ImportError, match=f"{size} ranks"):
        comm.for_world_size(size)


def test_oversized_gather_declines_before_packing_or_peer_access():
    codes = torch.empty((8193, 3072), dtype=torch.uint8, device="meta")
    local = moe.MoeInput(codes, codes, codes, codes, codes, codes)
    with pytest.raises(ValueError, match="8192 rows"):
        comm.for_world_size(4).gather_mxfp4_moe(local, None)


def test_uncovered_local_shape_preserves_checkpoint_bytes():
    weights = torch.arange(256 * 128, dtype=torch.uint8).view(256, 128)
    scales = torch.arange(256 * 4, dtype=torch.uint8).view(256, 4)
    original = weights.clone(), scales.clone()
    assert not gemm.linear.preshuffle_mxfp8_weight_(
        weights.view(torch.float8_e4m3fn), scales
    )
    assert torch.equal(weights, original[0])
    assert torch.equal(scales, original[1])
