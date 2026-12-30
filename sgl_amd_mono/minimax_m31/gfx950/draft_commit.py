# SPDX-License-Identifier: Apache-2.0
# Adapted from sgl-project/sglang b3f0ed59344291ed188eb4680fd891f44c71f90a,
# kernels/ops/{layernorm/minimax_m3_rmsnorm,kvcache/cache_move}.py and
# kernels/aot/csrc/elementwise/pos_enc.cu.
"""Normalize, rotate and store accepted draft keys and values in the five FP8 cache planes."""

import torch
import triton
import triton.language as tl

# Normalize, rotate, saturate and store the accepted draft keys and values.


@triton.jit
def _saturate_to_fp8_range(x):
    # Preserve NaNs and BF16 subnormal tie breaking before the E4M3 cast.
    value = x.to(tl.float32)
    high = tl.full(x.shape, 448.0, tl.float32).to(tl.bfloat16)
    low = tl.full(x.shape, -448.0, tl.float32).to(tl.bfloat16)
    return tl.where(value > 448.0, high, tl.where(value < -448.0, low, x))


@triton.jit
def _plane(layer, a, b, c, d, e):
    return tl.where(
        layer == 0,
        a,
        tl.where(layer == 1, b, tl.where(layer == 2, c, tl.where(layer == 3, d, e))),
    )


@triton.jit
def commit_prefix(
    kv,
    weights,
    cos_sin,
    positions,
    locations,
    lengths,
    k0,
    k1,
    k2,
    k3,
    k4,
    v0,
    v1,
    v2,
    v3,
    v4,
    capacity,
    trig_rows,
    head_dim,
    eps,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    layer = tl.program_id(1)
    count = tl.load(lengths + row // WIDTH)
    if (row % WIDTH >= count) | (count > WIDTH):
        return
    slot = tl.load(locations + row).to(tl.int64)
    pos = tl.load(positions + row).to(tl.int64)
    if (slot < 0) | (slot >= capacity) | (pos < 0) | (pos >= trig_rows):
        return

    # Rows hold five [K, V] pairs, each with one 128-wide head.
    src = kv + row * 1280 + layer * 256
    w_ptr = weights + layer * 128
    cols = tl.arange(0, 128)
    x = tl.load(src + cols).to(tl.float32)
    var = tl.sum(x * x, axis=0) / head_dim
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + cols).to(tl.float32)
    a = (x * rstd * (1.0 + w)).to(tl.bfloat16).to(tl.float32)

    # NeoX rotates the first 64 columns. Round each product through BF16
    # before the sum, matching the separate norm and rotary kernels.
    mate = cols ^ 32
    y = tl.load(src + mate, mask=cols < 64, other=0.0).to(tl.float32)
    z = tl.load(w_ptr + mate, mask=cols < 64, other=0.0).to(tl.float32)
    b = (y * rstd * (1.0 + z)).to(tl.bfloat16).to(tl.float32)
    trig = cos_sin + pos * 64 + cols % 32
    p = (a * tl.load(trig).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    q = (b * tl.load(trig + 32).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    rotated = tl.where(cols < 32, p - q, p + q)
    key = tl.where(cols < 64, rotated, a).to(tl.bfloat16)
    val = tl.load(src + 128 + cols)

    # This route accepts unit scales only. Saturate in the source dtype.
    kp = _plane(layer, k0, k1, k2, k3, k4)
    vp = _plane(layer, v0, v1, v2, v3, v4)
    dst = slot * 128 + cols
    k8 = _saturate_to_fp8_range(key).to(k0.dtype.element_ty)
    v8 = _saturate_to_fp8_range(val).to(v0.dtype.element_ty)
    tl.store(kp + dst, k8)
    tl.store(vp + dst, v8)


# Commit the five MiniMax M3.1 draft layers into their FP8 KV planes.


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


def prepare(device, dtype, eps):
    """Write only accepted keys and values for the five draft layers.

    Apply RMSNorm and RoPE to keys, then saturate both K and V to E4M3.
    attention/draft_prefix_commit_d128 checks exact bytes and untouched slots."""

    if dtype not in (torch.bfloat16, torch.float32):
        return "draft K normalization requires BF16 or FP32 weights"
    return DraftCommit(device, dtype, eps)
