# SPDX-License-Identifier: Apache-2.0
"""What the operators refuse, and the buffers they keep."""

from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.minimax_m31.ops import (
    draft_verify,
    experts,
    mxfp8_linear,
    sparse_attention,
)
from sgl_amd_mono.minimax_m31.ops import sparse_attention_kernel as stage
from sgl_amd_mono.minimax_m31.ops import (
    verify_index,
)
from sgl_amd_mono.minimax_m31.ops.pages import index_pages, score_width
from sgl_amd_mono.minimax_m31.ops.warm_up import _build, _run_workers, _spec
from sgl_amd_mono.minimax_m31.serving.prepare import prepare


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
    assert not draft_verify.prepare()(**(args | {"k_scale": 0.5}))
    assert torch.all(output == -1)

    def partial_write(**kwargs):
        output.zero_()
        raise RuntimeError("launch failed")

    monkeypatch.setattr(draft_verify, "draft_prefix_stage1", partial_write)
    with pytest.raises(RuntimeError, match="launch failed"):
        draft_verify.prepare()(**args)


def test_sparse_scratch_is_private_to_each_plan(monkeypatch):
    monkeypatch.setattr(stage, "alloc_fused_scratch", lambda *args: object())
    monkeypatch.setattr(
        sparse_attention,
        "flash_decode_nvfp4_fused",
        lambda *args, **kw: kw["scratch_bufs"],
    )
    q = torch.empty(8, 16, 128)
    first, second = (sparse_attention.SparseDecodePlan(8) for _ in range(2))
    scratch = first(q)
    assert scratch is not None
    assert first(q) is scratch
    assert second(q) is not scratch


def test_uncovered_local_shape_preserves_checkpoint_bytes():
    weights = torch.arange(256 * 128, dtype=torch.uint8).view(256, 128)
    scales = torch.arange(256 * 4, dtype=torch.uint8).view(256, 4)
    original = weights.clone(), scales.clone()
    result = mxfp8_linear.prepare(
        weights.view(torch.float8_e4m3fn), scales, max_rows=1, inplace=True
    )
    assert isinstance(result, str) and "incomplete packed MXFP8 coverage" in result
    assert torch.equal(weights, original[0])
    assert torch.equal(scales, original[1])


def test_a_refusal_names_the_operator():
    w = torch.empty(256, 128, dtype=torch.float8_e4m3fn)
    s = torch.empty(256, 4, dtype=torch.uint8)
    with pytest.raises(ValueError, match="^mxfp8_linear: "):
        prepare(mxfp8_linear.prepare, w, s, max_rows=0)


def test_oproj_rejects_aliased_output_before_launching():
    # The output arena and input may be views into one larger allocation.
    out = torch.empty((7, 6144), dtype=torch.bfloat16)
    x = out.view(-1)[: 7 * 2048].view(7, 2048)
    w = torch.empty((6144, 2048), dtype=torch.float8_e4m3fn, device="meta")
    scales = torch.empty((6144, 64), dtype=torch.uint8, device="meta")
    with pytest.raises(ValueError, match="overlap"):
        mxfp8_linear.mxfp8_linear(x, w, scales, out=out)


def test_quark_input_layout():
    def tensor(*shape, dtype=torch.uint8):
        return torch.empty(shape, dtype=dtype, device="meta")

    fp8 = torch.float8_e4m3fn
    weights = (
        tensor(128, 1536, 3072),
        tensor(128, 1536, 192),
        tensor(128, 6144, 384),
        tensor(128, 6144, 24),
        tensor(1536, 6144, dtype=fp8),
        tensor(1536, 192),
        tensor(6144, 768, dtype=fp8),
        tensor(6144, 24),
    )
    assert experts.unsupported_reason(*weights) is None
    for idx in range(len(weights)):
        bad = list(weights)
        bad[idx] = bad[idx].transpose(0, 1)
        assert experts.unsupported_reason(*bad) is not None
    for swiglu in [(1.702, 7.0), (1.702, 7.0, 1.0, 1.0), (1.7, 7.0, 1.0)]:
        assert "SwiGLU" in experts.unsupported_reason(*weights, swiglu=swiglu)


def test_prefix_scratch_width_and_format():
    kv = torch.empty((128, 1, 128), dtype=torch.float8_e4m3fn)
    args = dict(
        q_extend=torch.empty((7, 16, 128), dtype=torch.bfloat16),
        k_buffer=kv,
        v_buffer=kv,
        qo_indptr=torch.tensor([0, 7]),
        kv_indptr=torch.tensor([0, 128], dtype=torch.int32),
        kv_indices=torch.arange(128),
        bs=1,
        l_ext=7,
        sliding_window_size=4095,
    )
    assert draft_verify.can_serve(l_pad=8, **args) == (True, "")
    assert not draft_verify.can_serve(l_pad=4, **args)[0]
    assert not draft_verify.can_serve(l_pad=8, v_scale=0.5, **args)[0]


def test_short_and_oversized_queries_decline_before_reading_metadata():
    for rows in (0, 1024, 1536, 32769):
        q = torch.empty((rows, 16, 128), device="meta")
        reason = sparse_attention.SparseAttention._check(
            q, None, None, None, None, None, None
        )
        assert "query count" in reason


def test_score_strip_width_includes_every_page():
    for strips in (1, 2, 4, 32, 128):
        end = strips * 64 * 128
        assert score_width(end - 1) == score_width(end) == strips * 64
        assert score_width(end + 1) == strips * 128
    assert score_width(0) == 64


def test_verify_refuses_more_rows_than_the_exchange_holds():
    pool = object.__new__(verify_index.IndexPool)
    pool.bound = 1 << 21
    table = torch.empty(1, pool.bound, device="meta")
    for pool.draft_rows in (4, 8):
        requests = verify_index.MAX_ROWS // pool.draft_rows
        ids = torch.empty(requests + 1, device="meta")
        lengths = torch.empty((requests + 1) * pool.draft_rows, device="meta")
        assert (
            pool.blocker(table, ids[:-1], lengths[: verify_index.MAX_ROWS], pool.bound)
            is None
        )
        assert pool.blocker(table, ids, lengths, pool.bound) is not None


def test_index_page_views_use_named_cache_fields():
    slab = torch.empty((2, 9216), dtype=torch.uint8)
    cache = SimpleNamespace(
        payload=slab[:, :8192].view(2, 128, 64),
        scales=slab[:, 8192:].view(2, 128, 8),
    )
    pages = index_pages(cache)
    assert pages.data_ptr() == slab.data_ptr()
    assert pages.shape == (2, 128, 72)
    cache.scales = torch.empty_strided((2, 128, 8), (9216, 8, 1), dtype=torch.uint8)
    with pytest.raises(ValueError, match="index pages"):
        index_pages(cache)


def test_worker_placeholder_keeps_noncontiguous_layout():
    a = torch.empty((11, 128), dtype=torch.bfloat16)[:, ::4].T
    b = _build(_spec(a))
    assert b.device.type == "cpu"
    assert b.dtype == a.dtype and b.shape == a.shape and b.stride() == a.stride()


def test_warmup_worker_imports_from_outside_checkout(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(gcnArchName="gfx950"),
    )
    assert _run_workers([], 1, lambda done: None, set()) == []
