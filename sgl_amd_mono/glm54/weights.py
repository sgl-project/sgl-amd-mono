# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4's shared expert next to its routed ones. The checkpoint keeps the routed
experts in MXFP4 and the shared one in bf16, which SGLang runs as a module of its own.
The layer launch reads it in the routed experts' format, as the sum of ``terms`` tensors
(``Glm53Build.shared_terms``), experts 256 on: MXFP4(W), then MXFP4 of what the terms
before leave of W. On this checkpoint one term is 12 % off W, two are 1.4 %, block FP8
2.6 % (the norm of the difference over W's)."""

from __future__ import annotations

import torch

from sgl_amd_mono.glm53.gfx950.config import HIDDEN
from sgl_amd_mono.glm53.gfx950.weights import N_EXPERTS, _need

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/layers/quantization/mxfp4.py": (
        "quantize_to_mxfp4",
        "_dequant_mxfp4_to_bf16_torch",
    ),
    "srt/models/deepseek_v2.py": (
        "experts",
        "shared_experts",
        "gate_up_proj",
        "down_proj",
    ),
}

# the experts' tensors in the launch's order: gate | up, its scales, down, its scales
NAMES = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")


def shared_reason(moe) -> str | None:
    """Why ``fuse_shared_expert`` cannot take this MoE's shared expert, or None."""
    shared = getattr(moe, "shared_experts", None)
    if shared is None:
        return "no shared expert"
    inter = moe.experts.w13_weight.shape[1] // 2
    try:
        bf16 = (torch.bfloat16,)
        _need("gate_up_proj", shared.gate_up_proj.weight, (2 * inter, HIDDEN), bf16)
        _need("down_proj", shared.down_proj.weight, (HIDDEN, inter), bf16)
    except ValueError as e:
        return f"shared expert: {e}"
    return None


def quantize_expert(w: torch.Tensor, terms: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A bf16 [rows, K] projection as ``terms`` MXFP4 tensors that add up to it, the way
    SGLang keeps the routed experts' after loading: E2M1 bytes [terms, rows, K / 2] in
    AITER's (16, 16) layout, ``e8m0_shuffle``'d codes [terms, rows, K / 32]."""
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility.fp4_utils import e8m0_shuffle
    from sglang.srt.layers.quantization.mxfp4 import (
        _dequant_mxfp4_to_bf16_torch,
        quantize_to_mxfp4,
    )

    left, qs, ss = w.float(), [], []
    for _ in range(terms):
        q, s = quantize_to_mxfp4(left)
        # exact: an E2M1 value times a power of two is a bf16 value
        left = left - _dequant_mxfp4_to_bf16_torch(q, s).float()
        qs.append(q)
        ss.append(e8m0_shuffle(s))
    return shuffle_weight(torch.stack(qs), (16, 16)), torch.stack(ss)


@torch.no_grad()
def fuse_shared_expert(
    moe, idx: int, copies: dict, terms: int
) -> tuple[torch.Tensor, ...]:
    """The layer's 256 experts and the shared one's ``terms`` MXFP4 copies in NAMES'
    order. SGLang's routed experts then are the first 256 rows of the same storage, so
    the weights are in memory once."""
    experts, shared = moe.experts, moe.shared_experts
    q13, s13 = quantize_expert(shared.gate_up_proj.weight, terms)
    q2, s2 = quantize_expert(shared.down_proj.weight, terms)
    out = []
    for name, last in zip(NAMES, (q13, s13, q2, s2)):
        routed = getattr(experts, name)
        full = routed.new_empty((N_EXPERTS + terms, *routed.shape[1:]))
        full[:N_EXPERTS] = routed.data
        full[N_EXPERTS:] = last
        routed.data = full[:N_EXPERTS]
        copies["shared expert as MXFP4", idx, name] = full[N_EXPERTS:]
        out.append(full)
        # the tensor's first storage goes back to the device before the next allocation,
        # which would else take part of it and keep the rest from the KV cache
        torch.cuda.empty_cache()
    return tuple(out)


def experts_as_fp8(moe, idx: int, copies: dict) -> tuple[torch.Tensor, ...]:
    """The bf16 experts of the draft's layer, the shared one after them, as the launch
    reads bf16 experts: block-FP8 copies (w13, its scales, w2, its)."""
    from sgl_amd_mono.glm53.gfx950.weights import (
        _bf16_experts_shuffled,
        _block_fp8,
        _unshuffle_bf16,
    )

    experts, shared = moe.experts, moe.shared_experts
    shuffled, out = _bf16_experts_shuffled(experts), []
    for w, last in (
        (experts.w13_weight, shared.gate_up_proj.weight),
        (experts.w2_weight, shared.down_proj.weight),
    ):
        parts = [_block_fp8(_unshuffle_bf16(p) if shuffled else p) for p in w.split(16)]
        parts.append(_block_fp8(last[None]))
        out += [torch.cat(t) for t in zip(*parts)]
    for name, t in zip(NAMES, out):
        copies["bf16 experts as block FP8", idx, name] = t
    return tuple(out)
