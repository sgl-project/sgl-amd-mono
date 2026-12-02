# SPDX-License-Identifier: Apache-2.0
"""The FP8 draft lm_head: the W8A16 GEMV against its dequantized fp32 reference, and
the draft's copy follows the model's lm_head (requantized into the same buffers when
it is replaced or written in place, the bf16 head for a graph captured with a stale
copy)."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("rows", [1, 3, 8, 32, 40])
def test_gemv_matches_dequantized_reference(rows):
    from sgl_amd_mono.qwen38_flash_next.gfx950 import draft_head

    torch.manual_seed(rows)
    n, k = 248320, 2560
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    q, s = draft_head.quantize_rows(w)
    x = torch.randn(rows, k, device="cuda").to(torch.bfloat16)
    ref = x.float() @ (q.float() * s[:, None]).t()
    got = draft_head.gemv(x, q, s, out_dtype=torch.float32)
    torch.testing.assert_close(got, ref, atol=2e-3, rtol=2e-3)
    out = torch.empty_like(got)
    assert draft_head.gemv(
        x, q, s, out_dtype=torch.float32, out=out
    ) is out and torch.equal(out, got)
    # a TP rank's shard logits: the same accumulation, rounded to bf16 at the store
    assert torch.equal(
        draft_head.gemv(x, q, s, out_dtype=torch.bfloat16), got.bfloat16()
    )


def test_draft_head_follows_the_lm_head():
    from sgl_amd_mono.qwen38_flash_next.draft import _DraftHead
    from sgl_amd_mono.qwen38_flash_next.gfx950 import draft_head

    def weight(seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        return (torch.randn(4096, 2560, generator=g, device="cuda") * 0.02).bfloat16()

    def is_copy_of(w):
        q, s = draft_head.quantize_rows(w)
        return torch.equal(
            head.weight.view(torch.uint8), q.view(torch.uint8)
        ) and torch.equal(head.scale, s)

    lm = SimpleNamespace(lm_head=SimpleNamespace(weight=weight(0)))
    head = _DraftHead(lm, tp=1)
    assert head.current() and head.weight is not None  # quantized on first use
    q0, s0 = head.weight, head.scale
    assert head.current() and head.weight is q0  # unchanged weight: no requantize
    lm.lm_head.weight = weight(1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stale = head.current()  # changed during a capture: the bf16 head
    assert not stale
    # requantized outside a capture, into the same buffers (captured graphs read them)
    assert (
        head.current()
        and head.weight is q0
        and head.scale is s0
        and is_copy_of(lm.lm_head.weight)
    )
    with torch.no_grad():
        lm.lm_head.weight.copy_(weight(2))  # an update written into the same parameter
    assert head.current() and head.weight is q0 and is_copy_of(lm.lm_head.weight)
    x = torch.randn(2, 2560, device="cuda").bfloat16()
    ref = x.float() @ (head.weight.float() * head.scale[:, None]).t()
    torch.testing.assert_close(head.project(x), ref, atol=2e-3, rtol=2e-3)
