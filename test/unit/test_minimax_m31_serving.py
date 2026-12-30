# SPDX-License-Identifier: Apache-2.0
"""Host-side invariants for the packed MiniMax provider."""

from types import SimpleNamespace

import pytest
import torch


def test_replace_linked_boundaries_from_fresh_declarations():
    from sglang.srt.layers.layer_boundary import append_stages, layer_stack
    from sglang.srt.models.minimax_m3 import MiniMaxM3DecoderLayer
    from sglang.test.boundary_fixtures import Norm, parallel_of, planning

    from sgl_amd_mono.minimax_m31.serving import post_norm, qkv, target

    cfg = SimpleNamespace(moe_layer_freq=[0, 1, 1], num_hidden_layers=3)
    model = SimpleNamespace(layers=[])
    with planning(parallel_of(attn_dp=1, attn_tp=4)):
        # Simulate SRT constructing its ordinary stack before the provider
        # takes ownership of the packed weights.
        with layer_stack():
            for i in range(cfg.num_hidden_layers):
                layer = SimpleNamespace(
                    layer_id=i,
                    stage_facts=MiniMaxM3DecoderLayer.stage_facts,
                    self_attn=object(),
                    is_layer_sparse=bool(cfg.moe_layer_freq[i]),
                    _norm_quant=SimpleNamespace(ffn_quant_format=lambda n: ""),
                    input_layernorm=Norm(),
                    post_attention_layernorm=Norm(),
                )
                a, f = layer.stage_facts(cfg, i)
                layer.attn_boundary, layer.ffn_boundary = append_stages(
                    (a, layer.input_layernorm), (f, layer.post_attention_layernorm)
                )
                model.layers.append(layer)
        assert model.layers[-1].ffn_boundary.plan.terminal
        target._boundaries(model, cfg)
        for i, layer in enumerate(model.layers):
            assert layer.attn_boundary.plan.enters_stack == (i == 0)
            assert layer.ffn_boundary.plan.terminal == (i == 2)
            assert isinstance(layer.attn_boundary.declaration.read, qkv.MXFP8QKVReadout)
            assert isinstance(
                layer.ffn_boundary.declaration.read, post_norm.PostNormReadout
            )


def test_draft_attention_declines_without_writing():
    from sgl_amd_mono.minimax_m31.serving.draft_attention import _verify

    def unreachable(**kwargs):
        pytest.fail("unexpected draft launch")

    q = torch.zeros(7, 16, 128, dtype=torch.bfloat16)
    k = q[:, :1]
    o = torch.full_like(q, 7)
    indptr = torch.tensor([0, 7])
    assert not _verify(
        unreachable,
        q,
        k,
        k,
        o,
        k,
        k,
        indptr,
        indptr.int(),
        torch.arange(7),
        None,
        True,
        None,
        7,
        1.0,
        1.0,
        0.1,
        logit_cap=0,
        sliding_window_size=4095,
        sinks=None,
        window_kv_offsets=None,
        xai_temperature_len=-1,
        max_bs=1,
        bf16_dot=False,
    )
    assert torch.all(o == 7)


def test_auto_packed_requires_both_loaders(monkeypatch):
    from sglang.srt import runtime_context
    from sglang.srt.models.dspark_minimax import DSparkMiniMaxDraftModel

    from sgl_amd_mono.minimax_m31.serving import forward

    target = SimpleNamespace(model=object())
    draft = DSparkMiniMaxDraftModel.__new__(DSparkMiniMaxDraftModel)
    torch.nn.Module.__init__(draft)
    monkeypatch.setattr(forward, "_cache_format", lambda: "auto")
    monkeypatch.setattr(
        runtime_context,
        "get_context",
        lambda: SimpleNamespace(
            is_config_namespace_published=lambda key: key == "spec"
        ),
    )
    monkeypatch.setattr(
        runtime_context,
        "get_spec",
        lambda: SimpleNamespace(speculative_algorithm="DSPARK"),
    )
    with pytest.raises(RuntimeError, match="checkpoint loader"):
        forward.build(target, None, None)
    with pytest.raises(RuntimeError, match="draft loader"):
        forward.DraftForward(draft, None, None)

    monkeypatch.setattr(forward, "_cache_format", lambda: "fp8")
    assert forward.model_class(type(target), draft=False) is type(target)
    assert forward.build(target, None, None).model is target
    assert forward.DraftForward(draft, None, None).model is draft


def test_short_prefill_uses_real_rows_before_padding(monkeypatch):
    from sgl_amd_mono.minimax_m31.serving.attention import (
        MiniMaxROCmSparseAttnBackend,
        SparseAttention,
    )

    seen = []

    def run(self, q, *args, **kwargs):
        seen.append(q.dtype)
        return None, q

    monkeypatch.setattr(MiniMaxROCmSparseAttnBackend, "forward_extend", run)
    backend = object.__new__(SparseAttention)
    backend._get_prefill_meta = lambda b: (b, None, None, None, b.rows, None, None)
    q = torch.ones(2048, 1, dtype=torch.bfloat16)
    for rows, verify in ((2046, False), (2048, False), (8, True)):
        mode = SimpleNamespace(is_target_verify=lambda flag=verify: flag)
        batch = SimpleNamespace(rows=rows, forward_mode=mode)
        _, out = backend.forward_extend(
            q, None, None, None, batch, idx_q=None, idx_k=None, idx_v=None
        )
        torch.testing.assert_close(out, q)
    assert seen == [torch.float16, torch.bfloat16, torch.bfloat16]


def test_packed_prefill_cutoff_is_independent_of_index_dtype(monkeypatch):
    from sgl_amd_mono.minimax_m31.serving import attention

    backend = object.__new__(attention.SparseAttention)
    backend.req_to_token = None
    backend._tp4_workspace = SimpleNamespace(meta=object())
    backend._get_prefill_meta = lambda b: (b, None, None, None, b.rows, None, None)
    backend._get_layer_caches = lambda *_: (None,) * 4
    scores = object()
    backend._prefill_topk = lambda *_: scores
    mode = SimpleNamespace(is_target_verify=lambda: False)
    layer = SimpleNamespace(layer_id=0, k_scale_float=None, v_scale_float=None)

    def ordinary(self, q, *args, **kwargs):
        assert self._prefill_top is scores
        return None, torch.zeros_like(q)

    monkeypatch.setattr(
        attention.MiniMaxROCmSparseAttnBackend, "forward_extend", ordinary
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(attention.packed, "try_prefill", lambda q, *args: q)
    for n, use_fp8 in (
        (1537, True),
        (2047, True),
        (2048, False),
        (4096, False),
        (4097, True),
    ):
        batch = SimpleNamespace(
            forward_mode=mode, rows=n, seq_lens_cpu=[n], req_pool_indices=None
        )
        backend._prefill_indexer = object() if use_fp8 else None
        q = torch.ones(n, 1, dtype=torch.bfloat16)
        _, result = backend.forward_extend(
            q,
            None,
            None,
            layer,
            batch,
            save_kv_cache=False,
            idx_q=torch.empty(n, 1, 128),
            idx_k=None,
            idx_v=None,
        )
        assert backend._prefill_top is None
        torch.testing.assert_close(result, q if n >= 2048 else torch.zeros_like(q))
