# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from karverma-amd/vllm's port (vllm/models/deepseek_v41/amd/mono/gfx1250/
# config.py), itself from ROCm/ATOM (https://github.com/ROCm/ATOM) pull request 4542 at
# c7217c23f, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/gfx1250/config.py
# atom/mono/runtime/deployment.py
"""The deployments the gfx1250 single-launch step is built for, and why a
deployment cannot run it.

DeepSeek-V4.1-Flash at TP4 (one host) or TP8 (one host, or two 4-GPU hosts of one
UALink pod, whose ranks map each other's receive buffers through HIP fabric handles),
1 .. 8 requests a step at TP4 and one at TP8, with DSpark and 5 draft tokens
(a verify of 6 rows a request), contexts up to 1M tokens, SGLang's KVLayout.V4 caches with
the split FP4 index-K pages. Refusals, each a list of reasons or None:

- `config_reasons`: SGLang's server arguments and environment (no GPU, no FlyDSL);
- `model_refusal`: the checkpoint's dimensions, from its config alone;
- `device_refusal`: the process's environment;
- `admission_refusal`: what the built code objects ask of the device.

The kernels of a step wait for each other and for their TP peers, so every
rank must take the same verdict before it launches.
"""

import os
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from .kernels import dims as D

TP = D.TP
TP_SIZES = (4, 8)
"""The TP sizes the kernels are laid out for (``kernels/dims.py``); a process builds
them for its TP group's size, ``TP``."""
SPEC_TOKENS = D.DSPARK_W
ROWS_PER_REQ = D.ROWS_PER_REQ
MAX_REQUESTS_ENV = "SGLANG_AMD_MONO_DSV41_MAX_REQUESTS"
MULTI_REQUESTS = 8 if TP == 4 else 1  # TP8 over two hosts: checked at one request only


def max_requests(value: str | None = None) -> int:
    """The most requests a step serves: `MAX_REQUESTS_ENV` when set, else `MULTI_REQUESTS`."""
    n = int(value) if value else MULTI_REQUESTS
    if not 1 <= n <= MULTI_REQUESTS:
        raise ValueError(f"{MAX_REQUESTS_ENV}={n}: 1 .. {MULTI_REQUESTS} at TP{TP}")
    return n


MAX_REQUESTS = max_requests(os.environ.get(MAX_REQUESTS_ENV))
"""Requests a step: a launch is built for each count 1 .. `MAX_REQUESTS` (the
buffers' capacity, `dims.MAX_REQ`, is wider); a wider batch runs SGLang's path."""
WIDTHS = tuple(n * ROWS_PER_REQ for n in range(1, MAX_REQUESTS + 1))
MAX_ROWS = MAX_REQUESTS * ROWS_PER_REQ
NL, NDR = D.LAYERS, D.DRAFT_LAYERS

ARCH = "gfx1250"
# The checkpoint's dimensions the kernels are compiled for (`kernels/dims.py`):
# (hf text config attribute, value).
MODEL_DIMS: tuple[tuple[str, Any], ...] = (
    ("hidden_size", D.HID),
    ("num_hidden_layers", D.LAYERS),
    ("num_attention_heads", D.Q_HEADS),
    ("head_dim", D.KV_DIM),
    ("q_lora_rank", D.Q_RANK),
    ("vocab_size", D.VOCAB),
    ("moe_intermediate_size", D.MOE_INTER),
    ("n_routed_experts", D.EXPERTS),
    ("num_experts_per_tok", D.TOPK),
    ("hc_mult", D.HC),
    ("index_n_heads", D.INDEX_HEADS),
    ("index_head_dim", D.INDEX_DIM),
    ("index_topk", 512),
    ("sliding_window", 128),
    ("qk_rope_head_dim", 64),
    ("num_nextn_predict_layers", D.DRAFT_LAYERS),
    ("dspark_n_routed_experts", D.DRAFT_EXPERTS),
    ("dspark_num_experts_per_tok", D.DRAFT_TOPK),
    ("dspark_block_size", D.DSPARK_W),
    ("dspark_markov_rank", 256),
    ("candidate_block_size", 8),
    ("hc_sinkhorn_iters", 20),
    ("n_shared_experts", 1),
    ("routed_scaling_factor", 1.5),
    ("swiglu_limit", 10.0),
    ("scoring_func", "sqrtsoftplus"),
    ("rms_norm_eps", D.RMS_EPS),
)
COMPRESS_RATIOS = (0, 0) + (2,) * 18 + (1,) * 20 + (0,) * D.DRAFT_LAYERS
KV_SOURCE_LAYERS = (2, 8, 14, 20)
INDEX_SOURCE_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
ENGRAM_LAYERS = (1, 14)
DSPARK_TARGET_LAYERS = (37, 38, 39)


class AcceptanceCurve(ValueError):
    """Synthetic acceptance rates the step's verify stage does not hold."""


def forced_acceptance(rates: Sequence[float] | None) -> tuple[int, float] | None:
    """vLLM's synthetic acceptance (`SpeculativeConfig.synthetic_acceptance_rates`:
    per-position unconditional rates, which `synthetic_acceptance_length`
    resolves to) as the verify stage's two words `(nf, fr)`: draft p is accepted
    with conditional rate 1 for p < nf, fr at p = nf and 0 past it. That is the
    minimum-variance schedule of an acceptance length; any other curve raises
    `AcceptanceCurve`. None (real verification) gives None."""
    if rates is None:
        return None
    rates = [float(r) for r in rates]
    if len(rates) != SPEC_TOKENS:
        raise AcceptanceCurve(
            f"synthetic acceptance over {len(rates)} positions (the step verifies "
            f"{SPEC_TOKENS} drafts)"
        )
    cond = [
        r / prev if prev > 0.0 else 0.0 for r, prev in zip(rates, [1.0, *rates[:-1]])
    ]
    nf = 0
    while nf < SPEC_TOKENS and cond[nf] >= 1.0:
        nf += 1
    fr = cond[nf] if nf < SPEC_TOKENS else 0.0
    if not 0.0 <= fr < 1.0 or any(c != 0.0 for c in cond[nf + 1 :]):
        raise AcceptanceCurve(
            f"synthetic acceptance rates {rates} (the step takes 1 .. 1, f, 0 .. 0: "
            "an acceptance length)"
        )
    return nf, fr


def first_refusal(checks: Iterable[tuple[bool, str]]) -> str | None:
    """The reason of the first `(ok, reason)` that is not ok, or None."""
    for ok, reason in checks:
        if not ok:
            return reason
    return None


def model_refusal(text_config: Any) -> str | None:
    """Why the checkpoint is not the one the kernels are compiled for, or None.
    `text_config`: the HF text config (`hf_config`, or its `text_config`)."""
    checks = [
        (
            getattr(text_config, name, None) == value,
            f"{name} {getattr(text_config, name, None)} (the step is built for {value})",
        )
        for name, value in MODEL_DIMS
    ]
    for name, value in (
        ("compress_ratios", COMPRESS_RATIOS),
        ("kv_source_layer_ids", KV_SOURCE_LAYERS),
        ("index_source_layer_ids", INDEX_SOURCE_LAYERS),
        ("engram_layer_ids", ENGRAM_LAYERS),
        ("dspark_target_layer_ids", DSPARK_TARGET_LAYERS),
    ):
        got = getattr(text_config, name, None)
        checks.append(
            (
                got is not None and tuple(got) == value,
                f"{name} {got} (the step is built for {list(value)})",
            )
        )
    return first_refusal(checks)


CHECK_ENV = "SGLANG_AMD_MONO_CHECK"
"""1: check mode (SGLang's path serves every step, and the step kernel's target launch
runs beside each one-request verify step on the same inputs and caches, ``check.py``); otherwise
the kernel serves decode rounds (``dspark_runtime.py``)."""


def config_reasons(
    cfg: Any, environ: Any = None, fabric_supported: Callable[[], bool] | None = None
) -> list[str]:
    """Why this SGLang deployment cannot run the step, beyond what ``spec.SPEC.requires``
    states. ``cfg``: the resolved server arguments. Identical on every rank.
    ``fabric_supported``: whether this process's HIP runtime has the fabric-handle calls
    (``common.hip_fabric.fabric_supported``; a CPU test passes its own)."""
    environ = os.environ if environ is None else environ
    reasons = []
    nnodes = getattr(cfg, "nnodes", 1) or 1
    if nnodes > 1:
        if fabric_supported is None:
            from sgl_amd_mono.common.hip_fabric import fabric_supported
        if not fabric_supported():
            reasons.append(
                f"{nnodes} nodes: the step's TP ranks write into each other's receive "
                "buffers, and this HIP runtime has no fabric handles to map another "
                "host's memory"
            )
    page = getattr(cfg, "page_size", None)
    if page is None or page < 2 or page & (page - 1) or page > 256:
        reasons.append(
            f"page size {page} (the step addresses power-of-two pages of 2 .. 256 tokens)"
        )
    context = getattr(cfg, "context_length", None)
    if context is not None and context > (1 << 20):
        reasons.append(
            f"context length {context} (the step's index scorer holds {1 << 20} tokens)"
        )
    mode = getattr(cfg, "disaggregation_mode", None)
    if mode not in (None, "null"):
        reasons.append("PD disaggregation (the step reads the caches of one server)")
    why = device_refusal(environ)
    if why is not None:
        reasons.append(why)
    return reasons


def device_refusal(environ: Any = None) -> str | None:
    """Why the process's environment cannot run the step, from what is known
    before anything is built, or None. What the built code objects ask of the
    device is `admission_refusal`.

    A CU mask is refused here: the launch's clusters of `dims.CL` CTAs do not
    dispatch on a masked device, while the runtime and the occupancy query
    still report the unmasked one."""
    environ = os.environ if environ is None else environ
    mask = environ.get("HSA_CU_MASK", "").strip()
    if mask:
        return (
            f"HSA_CU_MASK={mask} (a masked device does not dispatch the step's "
            f"clusters of {D.CL})"
        )
    return None


Binary = tuple[bytes, str, int, int, int, int]
"""`(elf, symbol, grid, threads, dynamic LDS bytes, cluster)` of one kernel."""


def admission_refusal(
    binaries: Sequence[Binary],
    gcn_arch_name: str,
    wave_size: int,
    compute_units: int,
    blocks_per_cu: Callable[[bytes, str, int, int], int],
    code_object_target: Callable[[bytes], tuple[str | None, int | None]],
) -> str | None:
    """Why the device cannot run the step's built code objects, or None.

    The step is `dims.CTAS` persistent CTAs that wait for each other through a
    device-wide counter. A device that cannot keep all of them resident makes
    every hand-off run out its poll, and the results are wrong; such a device
    keeps SGLang's path. Asked of the code object and the runtime: the
    code object's ISA and wave width against the device's, and the CTAs of the
    loaded kernel the device keeps resident (HIP occupancy a CU, over whole
    clusters of CUs)."""
    device_isa = str(gcn_arch_name).split(":")[0]
    for elf, symbol, grid, threads, dyn_smem, cluster in binaries:
        isa, wave = code_object_target(elf)
        if isa is not None and isa != device_isa:
            return f"code object built for {isa}, device is {device_isa}"
        if wave is not None and wave != wave_size:
            return f"code object is wave{wave}, device wave size {wave_size}"
        try:
            per_cu = blocks_per_cu(elf, symbol, threads, dyn_smem)
        except (RuntimeError, OSError) as err:
            return f"the runtime cannot load {symbol} on this device: {err}"
        resident = (int(compute_units) // cluster) * cluster * per_cu
        if resident < grid:
            return (
                f"device holds {resident} of the step's {grid} CTAs "
                f"({compute_units} CUs, {per_cu} CTA a CU at {dyn_smem} B dynamic "
                f"LDS, whole clusters of {cluster}): a device-wide hand-off would "
                "wait for CTAs that cannot be resident"
            )
    return None


def step_rows_served(rows: int, num_reqs: int) -> bool:
    """A decode step the step kernel takes: whole requests of `ROWS_PER_REQ`
    rows (the anchor and its drafts), at most `MAX_REQUESTS`."""
    return 0 < rows <= MAX_ROWS and rows == num_reqs * ROWS_PER_REQ
