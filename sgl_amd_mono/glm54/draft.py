# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4's NextN (MTP) draft on gfx950: GLM-5.3's (``glm53/draft.py``), whose layer
this one has, once and unlooped, with GLM-5.4's differences:

- a row's rotary factors come from its three-axis position;
- the MXFP4 checkpoint keeps the layer in bf16 and SGLang its shared expert apart, so the
  launch reads block-FP8 copies of all 257 experts. A draft only proposes tokens: the
  target verifies each one, so the copies can cost accepted tokens, not accuracy. The
  MXFP8 checkpoint's are MXFP8, read as the target's (``weights.py``);
- draft decode steps run on the launches under rejection sampling too, which SGLang turns
  on for EAGLE on ROCm: it samples the proposal, and keeps the distribution it sampled
  from, on the tail's logits, as it does for the draft extend's. SGLang captures its
  greedy draft graph on a batch that is not marked greedy, so without this every graph
  has its own layers.
"""

from __future__ import annotations

import functools

import msgspec
import torch

from sgl_amd_mono.glm53 import draft as glm53
from sgl_amd_mono.glm53.gfx950.weights import N_EXPERTS
from sgl_amd_mono.glm54.config import CHECKPOINT_LAYERS
from sgl_amd_mono.glm54.spec import ROWS, TP_SIZES, WIDTHS, tp_widths


def _load_tensor(copies: dict, model, name: str, tensor: torch.Tensor) -> None:
    from sgl_amd_mono.glm54.weights import keep_shared

    # the checkpoint keeps the NextN layer after the target's
    keep_shared(copies, range(CHECKPOINT_LAYERS, CHECKPOINT_LAYERS + 1), name, tensor)


def _layer_weights(decoder, layer_id: int, tp: int, copies: dict):
    from sgl_amd_mono.glm53.gfx950.weights import is_mxfp8, layer_weights
    from sgl_amd_mono.glm54.weights import (
        experts_as_fp8,
        fuse_shared_expert,
        shared_reason,
    )

    moe = decoder.mlp
    why = shared_reason(moe, CHECKPOINT_LAYERS, copies)
    if why is not None:
        raise ValueError(f"GLM-5.4 MTP draft: {why}")
    if is_mxfp8(moe.experts):
        fused = fuse_shared_expert(moe, CHECKPOINT_LAYERS, copies, 1)
    else:
        fused = experts_as_fp8(moe, layer_id, copies)
    return layer_weights(decoder, layer_id, tp, copies, fused=fused)


class _MropeLayer:
    """The draft's layer as check mode runs it, on the rows' three-axis positions."""

    def __init__(self, layer):
        self.layer, self.mlp, self.self_attn = layer, layer.mlp, layer.self_attn

    def __call__(self, positions, hidden, forward_batch, zero, *_, prev_topk_indices):
        rows = forward_batch.mrope_positions[:, : positions.shape[-1]]
        return self.layer(
            rows, hidden, forward_batch, zero, prev_topk_indices=prev_topk_indices
        )


class _Draft(glm53._Draft):
    name = "glm54_nextn_hip"
    WIDTHS = WIDTHS
    tp_widths = staticmethod(tp_widths)
    experts = N_EXPERTS  # the shared one is a module of its own
    rope_rows = True
    sampled_decode = True
    layer_weights = staticmethod(_layer_weights)

    def __init__(self, lm, layer, *args, **kwargs):
        super().__init__(lm, layer, *args, **kwargs)
        rotary = layer.module.self_attn.rotary_emb
        device = self.cos.device
        self.cos_sin = rotary.cos_sin_cache.to(torch.bfloat16).contiguous()
        self.axis_map = rotary.axis_map.to(device=device, dtype=torch.int64)
        self.factors = {
            w: tuple(
                torch.zeros(w, 32, dtype=torch.bfloat16, device=device)
                for _ in range(2)
            )
            for w in {w for _, w in self.ops}
        }
        layer.module = _MropeLayer(layer.module)

    def rows(self, positions, fb, S: int, W: int):
        from sgl_amd_mono.glm54.tables import loop_rows

        cos, sin = self.factors[W]
        loop_rows(cos, sin, self.cos_sin, self.axis_map, fb.mrope_positions, S)
        return fb.positions, cos, sin


SPEC = msgspec.structs.replace(
    glm53.SPEC,
    name=_Draft.name,
    devices={
        isa: msgspec.structs.replace(limits, widths=ROWS, tp_sizes=TP_SIZES)
        for isa, limits in glm53.SPEC.devices.items()
    },
    build=functools.partial(glm53._build, draft_cls=_Draft),
    load_tensor=_load_tensor,
)
