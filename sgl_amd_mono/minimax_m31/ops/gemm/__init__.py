# SPDX-License-Identifier: Apache-2.0
"""Matrix products that hold their packed weights."""

import torch

from sgl_amd_mono.common.operators import Prepared

__all__ = [
    "prepare_mxfp8_linear",
    "prepare_concat_linear",
    "prepare_lm_head",
]


def prepare_mxfp8_linear(
    weight, weight_scale, *, max_rows: int, inplace: bool = False
) -> Prepared | str:
    """Pack a copy by default, or reuse checkpoint storage with inplace=True.

    Use E4M3 codes and one E8M0 scale per 32 values along K. Accumulate
    in FP32 and round to BF16. gemm/mxfp8 checks exact power-of-two
    cases and defines block rounding before packing."""
    from ...gfx950 import tables
    from .mxfp8_linear import _PreparedLinear, _weight_blocker, preshuffle_mxfp8_weight

    if reason := _weight_blocker(weight, weight_scale):
        return reason
    if not 1 <= max_rows <= tables.MAX_ROWS:
        return f"max_rows must be between 1 and {tables.MAX_ROWS}"
    if not weight.is_contiguous() or not weight_scale.is_contiguous():
        return "expected contiguous checkpoint tensors"
    if getattr(weight, "is_shuffled", False):
        return "expected checkpoint layout, got shuffled weight"
    if (
        weight.device.type != "cuda"
        or getattr(
            torch.cuda.get_device_properties(weight.device), "gcnArchName", ""
        ).split(":")[0]
        != "gfx950"
    ):
        return "requires gfx950"
    with torch.cuda.device(weight.device):
        packed, scales = preshuffle_mxfp8_weight(weight, weight_scale)
        if inplace:
            weight.copy_(packed)
            weight_scale.copy_(scales)
            return _PreparedLinear(weight, weight_scale, max_rows)
    return _PreparedLinear(packed, scales, max_rows)


def prepare_concat_linear(weight: torch.Tensor) -> Prepared | str:
    """Project five BF16 taps without changing the input weight.

    Reduce split-K partials in FP32 before the single BF16 rounding.
    The identity weights in gemm/concat_bf16 require exact sums."""
    from .concat_linear import ConcatLinear, _check_weight

    reason = _check_weight(weight)
    return reason if reason else ConcatLinear(weight)


def prepare_lm_head(weight):
    """Prepare one vocabulary shard for target and draft scoring.

    The target uses BF16 weights. The draft uses E4M3 with E8M0 scales
    per 32 values. Both accumulate in FP32. gemm/bf16_n50016_k6144 and
    gemm/mxfp8_n50016_k6144 check exact results on integer products."""
    from ...gfx950.tables import K, N
    from .lm_head import LanguageHead, supports

    if not supports(weight) or not weight.is_cuda:
        return f"expected a contiguous BF16 head [{N},{K}] on the active device"
    return LanguageHead(weight)
