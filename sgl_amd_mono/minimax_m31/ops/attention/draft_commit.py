# SPDX-License-Identifier: Apache-2.0
"""Commit the five MiniMax M3.1 draft layers into their FP8 KV planes."""

import torch

from .kernels.draft_commit import commit_prefix


def commit_fp8_prefix(
    kv, weights, cos_sin, positions, locations, lengths, keys, values, eps
):
    """Commit accepted rows from a packed [tokens, 5 * 256] BF16 KV matrix.

    The ten output planes are contiguous, unscaled E4M3 NHD caches. A slot
    must be unique among the accepted rows. Other slots stay untouched.
    """
    if reason := _blocker(
        kv, weights, cos_sin, positions, locations, lengths, keys, values, eps
    ):
        raise ValueError(reason)
    bs, width = locations.shape
    if bs == 0:
        return
    commit_prefix[(kv.shape[0], 5)](
        kv,
        weights,
        cos_sin,
        positions,
        locations,
        lengths,
        *keys,
        *values,
        keys[0].shape[0],
        cos_sin.shape[0],
        128,
        eps,
        WIDTH=locations.shape[1],
        num_warps=4,
    )


def warmup_commit_fp8_prefix(device, weight_dtype, eps):
    """Compile both verification widths before graph capture, without any writes."""
    weights = torch.zeros((5, 128), dtype=weight_dtype, device=device)
    trig = torch.zeros((16, 64), dtype=torch.bfloat16, device=device)
    planes = torch.empty((10, 16, 1, 128), dtype=torch.float8_e4m3fn, device=device)
    keys, values = planes[:5].unbind(), planes[5:].unbind()
    for width in (4, 8):
        kv = torch.empty((width, 1280), dtype=torch.bfloat16, device=device)
        pos = torch.zeros(width, dtype=torch.int64, device=device)
        lengths = torch.zeros(1, dtype=torch.int32, device=device)
        commit_fp8_prefix(
            kv, weights, trig, pos, pos[None, :], lengths, keys, values, eps
        )


def _blocker(kv, weights, cos_sin, positions, locations, lengths, keys, values, eps):
    if locations.ndim != 2 or locations.shape[1] not in (4, 8):
        return "Expected a four- or eight-column prefix layout"
    bs, width = locations.shape
    if not (
        kv.shape == (bs * width, 1280)
        and kv.dtype == cos_sin.dtype == torch.bfloat16
        and weights.shape == (5, 128)
        and weights.dtype in (torch.bfloat16, torch.float32)
        and cos_sin.ndim == 2
        and cos_sin.shape[1] == 64
        and positions.shape == (bs * width,)
        and locations.dtype == positions.dtype == torch.int64
        and lengths.shape == (bs,)
        and lengths.dtype == torch.int32
        and len(keys) == len(values) == 5
        and all(
            t.ndim == 3
            and t.shape == (keys[0].shape[0], 1, 128)
            and t.dtype == torch.float8_e4m3fn
            for t in (*keys, *values)
        )
        and all(
            t.device == kv.device and t.is_contiguous()
            for t in (
                kv,
                weights,
                cos_sin,
                positions,
                locations,
                lengths,
                *keys,
                *values,
            )
        )
    ):
        return (
            "Expected five matching 128-wide FP8 draft K/V planes and contiguous inputs"
        )
    return None


class DraftCommit:
    blocker = staticmethod(_blocker)
    __call__ = staticmethod(commit_fp8_prefix)

    def __init__(self, device, dtype, eps):
        self.device, self.dtype, self.eps = device, dtype, eps

    def warm_up(self):
        warmup_commit_fp8_prefix(self.device, self.dtype, self.eps)
