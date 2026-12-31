# SPDX-License-Identifier: Apache-2.0
"""The edges of GLM-5.4's loop in one launch each: what SGLang's
``GlmLoopDecoderLayer._enter_region`` runs before slots 26, 54 and 82, up to eight small
launches there (blend, norm, gate, sigmoid, clone).

A row of a step, in the order and with the bf16 roundings of the eager ops:

    h     = kept + beta * (z - kept)               # after a cycle: its output z and input
    beta' = sigmoid(gate(rms_norm(h, eps=None)))   # before a cycle

``h`` equals the eager ops' bitwise. ``beta'`` can differ in its last bits: the norm's and
the gate's sums run in f32 in another order."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

# torch.nn.functional.rms_norm(eps=None) of bf16 rows computes in f32
EPS = torch.finfo(torch.float32).eps


@triton.jit
def _loop_edge(
    z_ptr,
    kept_ptr,
    beta_ptr,
    weight_ptr,
    bias_ptr,
    h_ptr,
    next_beta_ptr,
    H,
    eps,
    BLEND: tl.constexpr,
    GATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    at = tl.arange(0, BLOCK)
    mask = at < H
    h = tl.load(z_ptr + row * H + at, mask=mask, other=0.0)
    if BLEND:
        kept = tl.load(kept_ptr + row * H + at, mask=mask, other=0.0).to(tl.float32)
        beta = tl.load(beta_ptr + row).to(tl.float32)
        moved = (h.to(tl.float32) - kept).to(tl.bfloat16).to(tl.float32)
        moved = (beta * moved).to(tl.bfloat16).to(tl.float32)
        h = (kept + moved).to(tl.bfloat16)
    tl.store(h_ptr + row * H + at, h, mask=mask)
    if GATE:
        x = h.to(tl.float32)
        scale = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
        x = (x * scale).to(tl.bfloat16).to(tl.float32)
        w = tl.load(weight_ptr + at, mask=mask, other=0.0).to(tl.float32)
        v = tl.sum(x * w, axis=0) + tl.load(bias_ptr).to(tl.float32)
        v = v.to(tl.bfloat16).to(tl.float32)
        tl.store(next_beta_ptr + row, tl.sigmoid(v).to(tl.bfloat16))


def gate_reason(gate) -> Optional[str]:
    """Why the launch cannot read this damp gate, or None."""
    for name, t in (("weight", gate.weight), ("bias", gate.bias)):
        if t is None or t.dtype != torch.bfloat16 or not t.is_contiguous():
            return f"damp gate {name}: needs a contiguous bf16 tensor"
    return None


def loop_edge(
    z: torch.Tensor,
    kept: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
    gate,
    h: torch.Tensor,
    next_beta: Optional[torch.Tensor],
) -> None:
    """Fill ``h`` [W, H] from a cycle's output ``z``, blended into its input ``kept`` by
    ``beta`` [W] unless ``kept`` is None (then a copy of ``z``), and, with ``gate``, the
    next cycle's ``next_beta`` [W]."""
    blend = kept is not None
    for t in (z, kept if blend else z, h):
        if t.dtype != torch.bfloat16 or t.shape != h.shape or not t.is_contiguous():
            raise ValueError(f"GLM-5.4 loop edge: rows {t.dtype} {tuple(t.shape)}")
    W, hidden = h.shape
    _loop_edge[(W,)](
        z,
        kept if blend else z,
        beta if blend else z,
        z if gate is None else gate.weight,
        z if gate is None else gate.bias,
        h,
        z if gate is None else next_beta,
        hidden,
        EPS,
        BLEND=blend,
        GATE=gate is not None,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=8,
    )
