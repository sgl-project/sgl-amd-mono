# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4's shared expert next to its routed ones, which SGLang runs as a module of its
own. The layer launch reads it in the routed experts' format, as experts 256 on.

- The MXFP4 checkpoint keeps the routed experts in MXFP4 and the shared one in bf16: it
  becomes the sum of ``terms`` tensors (``Glm53Build.shared_terms``), MXFP4(W), then
  MXFP4 of what the terms before leave of W. On this checkpoint one term is 12 % off W,
  two are 1.4 %, block FP8 2.6 % (the norm of the difference over W's).
- The MXFP8 checkpoint keeps every expert in MXFP8. SGLang turns the shared one's
  linears into block FP8 where it runs the attention in it, so ``keep_shared`` holds the
  checkpoint's own values from the load on."""

from __future__ import annotations

import re

import torch

from sgl_amd_mono.glm53.gfx950.config import HIDDEN
from sgl_amd_mono.glm53.gfx950.weights import N_EXPERTS, _need, is_mxfp8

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
    "srt/runtime_context.py": ("get_parallel", '"tp_size"', '"tp_rank"'),
}

# the experts' tensors in the launch's order: gate | up, its scales, down, its scales
NAMES = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
MXFP8_NAMES = (
    "w13_weight",
    "w13_weight_scale_inv",
    "w2_weight",
    "w2_weight_scale_inv",
)

# the checkpoint's names of the shared experts' MXFP8 tensors
_SHARED = re.compile(
    r"(?:model\.language_model|model|language_model\.model)\.layers\.(?P<layer>\d+)\.mlp\."
    r"shared_experts\.(?P<proj>gate|up|down)_proj\.(?P<kind>weight|weight_scale_inv)"
)
_KEPT = "shared expert's MXFP8 shard"


def expert_names(experts) -> tuple[str, ...]:
    """The experts' four tensors in the launch's order."""
    return MXFP8_NAMES if is_mxfp8(experts) else NAMES


def keep_shared(copies: dict, layers: range, name: str, tensor: torch.Tensor) -> None:
    """The specs' load hook: keep this rank's shard of the MXFP8 shared experts of
    checkpoint layers ``layers``, by their names (gate's and up's rows, down's columns)."""
    m = _SHARED.fullmatch(name)
    if m is None or int(m["layer"]) not in layers or tensor.element_size() != 1:
        return  # the MXFP4 checkpoint's shared experts are bf16
    from sglang.srt.runtime_context import get_parallel

    p, t = get_parallel(), tensor.view(torch.uint8)
    dim = 1 if m["proj"] == "down" else 0  # the TP-sharded intermediate dimension
    n = t.shape[dim] // p.tp_size
    # in host memory: on the GPU, freed between the server's tensors, it would leave gaps
    shard = t.narrow(dim, p.tp_rank * n, n).clone()
    copies[_KEPT, int(m["layer"]), m["proj"], m["kind"]] = shard


def _kept(copies: dict, layer: int, take: bool) -> dict:
    """What ``keep_shared`` holds of checkpoint layer ``layer``, by (projection, kind)."""
    get = copies.pop if take else copies.get
    return {
        (proj, kind): get((_KEPT, layer, proj, kind), None)
        for proj in ("gate", "up", "down")
        for kind in ("weight", "weight_scale_inv")
    }


def shared_reason(moe, layer: int, copies: dict) -> str | None:
    """Why ``fuse_shared_expert`` cannot take this MoE's shared expert, or None;
    ``layer``: the layer's number in the checkpoint."""
    shared = getattr(moe, "shared_experts", None)
    if shared is None:
        return "no shared expert"
    if is_mxfp8(moe.experts):
        missing = [k for k, t in _kept(copies, layer, False).items() if t is None]
        if missing:
            return f"shared expert: its MXFP8 tensors were not seen at load: {missing}"
        return None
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


def _mxfp8_expert(kept: dict) -> tuple[torch.Tensor, ...]:
    """One MXFP8 expert's checkpoint tensors in the layouts SGLang keeps the routed ones
    in for AITER, in MXFP8_NAMES' order."""
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4
    from aiter.utility.fp4_utils import e8m0_shuffle

    def both(kind):
        return torch.cat([kept["gate", kind], kept["up", kind]])

    return (
        shuffle_weight_a16w4(both("weight")[None], 16, True),
        shuffle_scale_a16w4(both("weight_scale_inv"), 1, True),
        shuffle_weight_a16w4(kept["down", "weight"][None], 16, False),
        e8m0_shuffle(kept["down", "weight_scale_inv"]),
    )


@torch.no_grad()
def fuse_shared_expert(
    moe, layer: int, copies: dict, terms: int
) -> tuple[torch.Tensor, ...]:
    """The layer's 256 experts and the shared one after them, in ``expert_names``' order:
    its ``terms`` MXFP4 copies, or its one MXFP8 copy (``terms`` 1), taken from what
    ``keep_shared`` holds of checkpoint layer ``layer``. SGLang's routed experts then are
    the first 256 rows of the same storage, so the weights are in memory once."""
    experts, shared = moe.experts, moe.shared_experts
    if is_mxfp8(experts):
        last = _mxfp8_expert(_kept(copies, layer, True))
        kind = "shared expert as MXFP8"
    else:
        q13, s13 = quantize_expert(shared.gate_up_proj.weight, terms)
        q2, s2 = quantize_expert(shared.down_proj.weight, terms)
        last = (q13, s13, q2, s2)
        kind = "shared expert as MXFP4"
    out = []
    for name, extra in zip(expert_names(experts), last):
        routed = getattr(experts, name)
        # SGLang keeps MXFP8's scales as [experts x rows, K / 32]
        one = (routed.numel() // N_EXPERTS // routed.shape[-1], routed.shape[-1])
        full = routed.new_empty((N_EXPERTS + terms, *one))
        full[:N_EXPERTS] = routed.data.view(N_EXPERTS, *one)
        full[N_EXPERTS:] = extra.view(full.dtype).view(terms, *one)
        routed.data = full[:N_EXPERTS].view(routed.shape)
        copies[kind, layer, name] = full[N_EXPERTS:]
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
