# SPDX-License-Identifier: Apache-2.0
"""Routed MXFP4 experts with the shared MXFP8 expert."""

import torch

from sgl_amd_mono.common.operators import Prepared

__all__ = [
    "prepare_experts",
]


def prepare_experts(
    router,
    bias,
    *tensors,
    swiglu=(1.702, 7.0, 1.0),
    routed_scaling_factor=2.0,
    full=None,
) -> Prepared | str:
    """Bind local routed experts and the optional full prefill shared expert.

    Use MXFP4 for routed experts and MXFP8 for the shared expert.
    moe/h6144_i768_e128_top4 checks exact top-four membership and
    the rounded sum for constant inputs."""
    from ...gfx950.stages.shared_expert import SharedFullWeights
    from ...gfx950.tables import E, H
    from .chain import MoeWeights
    from .experts import Experts, unsupported_reason
    from .shared_expert import SharedWeights

    if reason := unsupported_reason(*tensors, swiglu=swiglu):
        return reason
    if router.shape != (E, H) or bias.shape != (E,):
        return f"expected router [{E},{H}] and bias [{E}]"
    if any(t.device != router.device for t in (*tensors, bias)):
        return "the router and experts must share a device"
    packed = [t.detach().view(torch.uint8) for t in tensors]
    weights = MoeWeights.from_row_major(
        router.detach().float(),
        bias.detach(),
        *packed[:4],
        shared=SharedWeights.from_row_major(*packed[4:]),
        routed_scaling_factor=routed_scaling_factor,
    )
    shared = None if full is None else SharedFullWeights.from_row_major(*full)
    return Experts(weights, shared)
