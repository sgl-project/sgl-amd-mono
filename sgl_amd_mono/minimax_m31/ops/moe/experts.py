# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MXFP4 routed MoE H6144 I768 E128 top4 with an optional MXFP8 shared expert, dispatched by token count."""

from dataclasses import dataclass

import torch

from ...gfx950.stages.shared_expert import SharedFullWeights, warm_up_shared_dense_full
from ...gfx950.tables import TOPK, E, H, I
from .chain import MoeWeights, mxfp4_moe, warm_up_mxfp4_moe
from .prepared_input import MoeInput, MoeInputCompact

SWIGLU_OAI = (1.702, 7.0, 1.0)  # alpha, limit, beta (up + beta)


def unsupported_reason(
    w13,
    w13_scale,
    w2,
    w2_scale,
    shared_w13,
    shared_s13,
    shared_w2,
    shared_s2,
    swiglu=SWIGLU_OAI,
) -> str | None:
    """None when ``MoeWeights.from_row_major`` (with ``SharedWeights``) takes these checkpoint-layout tensors:
    MXFP4 routed experts [E, 2I, H/2] / [E, H, I/2] + e8m0 scales, MXFP8 shared expert [2I, H] / [H, I] + scales,
    SwiGLU-OAI (alpha, limit, beta) as the kernels compute it."""
    if len(swiglu) != len(SWIGLU_OAI) or any(
        abs(a - b) > 1e-6 for a, b in zip(swiglu, SWIGLU_OAI)
    ):
        return (
            f"needs SwiGLU-OAI (alpha, limit, beta) {SWIGLU_OAI}, got {tuple(swiglu)}"
        )
    for name, t, shape, dtype in (
        ("w13", w13, (E, 2 * I, H // 2), torch.uint8),
        ("w13_scale", w13_scale, (E, 2 * I, H // 32), torch.uint8),
        ("w2", w2, (E, H, I // 2), torch.uint8),
        ("w2_scale", w2_scale, (E, H, I // 32), torch.uint8),
        ("shared w13", shared_w13, (2 * I, H), torch.float8_e4m3fn),
        ("shared w13 scale", shared_s13, (2 * I, H // 32), None),
        ("shared w2", shared_w2, (H, I), torch.float8_e4m3fn),
        ("shared w2 scale", shared_s2, (H, I // 32), None),
    ):
        if (
            t is None
            or tuple(t.shape) != shape
            or (dtype is not None and t.dtype != dtype)
        ):
            got = None if t is None else (tuple(t.shape), t.dtype)
            return f"{name}: needs {shape} {dtype or 'e8m0'}, got {got}"
    return None


@dataclass(frozen=True)
class Experts:
    weights: MoeWeights
    full: SharedFullWeights | None

    @property
    def routed_parameters(self):
        """Replace the router's four checkpoint buffers, preserving loader views."""
        w = self.weights
        return w.w13, w.w13_scale, w.w2, w.w2_scale

    def blocker(self, x, *, return_partials=False):
        if isinstance(x, (MoeInput, MoeInputCompact)):
            x = x.topk_ids
            if x.ndim != 2 or x.shape[1] != TOPK:
                return "expected one set of four routed expert IDs per token"
        elif (
            x.ndim != 2
            or x.shape[1] != H
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
        ):
            return f"expected contiguous BF16 [M,{H}]"
        if x.device != self.weights.w13.device:
            return "the activations and experts must share a device"
        if not 1 <= x.shape[0] <= 87381:
            return "unsupported number of routed tokens"
        return None

    def warm_up(self):
        warm_up_mxfp4_moe(self.weights)
        if self.full is not None:
            warm_up_shared_dense_full(self.weights.w13.device)

    def __call__(self, x, *, return_partials=False):
        return mxfp4_moe(x, self.weights, return_partials=return_partials)
