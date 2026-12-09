# SPDX-License-Identifier: Apache-2.0
"""The FP8 draft lm_head: the W8A16 GEMV against its dequantized fp32 reference, and
the draft's copy, made when SGLang hands the draft the target's lm_head (the bf16
lm_head when the copy does not fit)."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _weight(seed, n=4096, k=2560):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(n, k, generator=g, device="cuda") * 0.02).bfloat16()


@pytest.mark.parametrize("rows", [1, 3, 8, 32, 40])
def test_gemv_matches_dequantized_reference(rows):
    from sgl_amd_mono.qwen38_flash_next.gfx950 import draft_head

    torch.manual_seed(rows)
    n, k = 248320, 2560
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    q, s = draft_head.quantize_rows(w)
    x = torch.randn(rows, k, device="cuda").to(torch.bfloat16)
    ref = x.float() @ (q.float() * s[:, None]).t()
    got = draft_head.gemv(x, q, s)
    torch.testing.assert_close(got, ref, atol=2e-3, rtol=2e-3)
    out = torch.empty_like(got)
    assert draft_head.gemv(x, q, s, out=out) is out and torch.equal(out, got)


def test_draft_head_quantizes_the_shared_lm_head():
    from sgl_amd_mono.qwen38_flash_next.draft import _DraftHead, _refresh_head_on_share
    from sgl_amd_mono.qwen38_flash_next.gfx950 import draft_head

    target_head = SimpleNamespace(weight=_weight(1))

    def share(head):
        model.lm_head = head

    model = SimpleNamespace(lm_head=SimpleNamespace(weight=_weight(0)))
    model.set_lm_head_from_target = share
    draft = SimpleNamespace(head=_DraftHead(model))
    _refresh_head_on_share(model, draft)
    assert draft.head.weight is None  # nothing is quantized before the share
    model.set_lm_head_from_target(target_head)  # SGLang hands over the target's head
    q, s = draft_head.quantize_rows(target_head.weight)
    assert torch.equal(draft.head.weight.view(torch.uint8), q.view(torch.uint8))
    assert torch.equal(draft.head.scale, s)
    x = torch.randn(2, 2560, device="cuda").bfloat16()
    ref = x.float() @ (q.float() * s[:, None]).t()
    out = torch.empty(2, q.shape[0], device="cuda")
    draft.head.out = out
    assert draft.head.project(x) is out  # into the step's logits buffer
    torch.testing.assert_close(out, ref, atol=2e-3, rtol=2e-3)


def test_draft_head_keeps_the_bf16_lm_head_without_memory(monkeypatch, caplog):
    from sgl_amd_mono.qwen38_flash_next import draft as draft_mod
    from sgl_amd_mono.qwen38_flash_next.gfx950 import draft_head

    def oom(w, chunk=16384):
        raise torch.OutOfMemoryError("no memory")

    monkeypatch.setattr(draft_head, "quantize_rows", oom)
    head = draft_mod._DraftHead(
        SimpleNamespace(lm_head=SimpleNamespace(weight=_weight(0)))
    )
    head.refresh()
    # no copy: the draft step uses the bf16 lm_head
    assert head.weight is None and head.scale is None
    assert "keeps the bf16 lm_head" in caplog.text
