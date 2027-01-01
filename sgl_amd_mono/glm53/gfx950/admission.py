# SPDX-License-Identifier: Apache-2.0
"""What the gfx950 (MI350X, MI355X) launches of GLM-5.3 serve, and gfx950's part of
why a setup is refused.

``glm53/spec.py`` takes these names from the directory of the process's ISA
(``glm53.target.isa_module("admission")``): the widths and TP sizes, the reasons that
depend on the ISA's kernels, and the build. ``gfx942/admission.py`` has gfx942's
under the same names.

On gfx950 every layer is a launch, layer 0 from the step's tokens, on the FP8
block-128 or the MXFP4 checkpoint, with SGLang's gfx950 fused DSA indexer.
"""

from __future__ import annotations

from typing import Optional

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/models/deepseek_v2.py": ("model", "layers", "self_attn", "mlp", "indexer"),
    "srt/layers/attention/dsa/dsa_indexer.py": ("use_gfx950_fused_indexer",),
}

# kernel widths; a step of fewer rows runs at the next width, the rest pad rows (a
# one-row launch never completes on gfx950)
WIDTHS = (2, 4, 8, 12, 16)
ROWS = tuple(range(1, max(WIDTHS) + 1))
TP_SIZES = (2, 4, 8)
# layer 0 is a launch from the step's tokens: it reads the embedding's shard
FROM_TOKENS = True
# Check mode counts the keys of its step SGLang selects that a row's selection lacks
# (``layer.topk_own``, ``check._topk_outputs``)
OWN_KEYS_FROM_SCORES = False
# Check mode holds the launch's dense MLP output to SGLang's MLP's own, which no
# residual add has rounded (``dense.excess``, ``check.dense_excess``)
STOCK_OFF_THE_STREAM = False
# Every rank scores every row of a launch that runs its indexer
# (``check.split_scores``)
INDEX_SCORES_BY_RANK = False


def quant_reason(quant: dict) -> Optional[str]:
    """Why the checkpoint's quantization is not one the kernels run, or None: the FP8
    block-128 checkpoint, or the MXFP4 one (static FP4 weights, dynamic FP4
    activations, an E8M0 a 32 values). Each layer's tensors are checked as loaded."""
    method = quant.get("quant_method")
    if method == "fp8" and list(quant.get("weight_block_size") or ()) == [128, 128]:
        return None
    if method == "quark":
        g = quant.get("global_quant_config") or {}

        def mx(spec: dict, dynamic: bool) -> bool:
            return (
                spec.get("dtype") == "fp4"
                and spec.get("qscheme") == "per_group"
                and spec.get("group_size") == 32
                and spec.get("scale_format", "e8m0") == "e8m0"
                and bool(spec.get("is_dynamic")) == dynamic
            )

        if mx(g.get("weight") or {}, False) and mx(g.get("input_tensors") or {}, True):
            return None
        return (
            "needs the MXFP4 checkpoint (E2M1 a 32 with an E8M0, dynamic "
            f"MXFP4 activations), got weight {g.get('weight')!r} input "
            f"{g.get('input_tensors')!r}"
        )
    return (
        "needs the FP8 block-128 or the MXFP4 checkpoint, got "
        f"{method!r} {quant.get('weight_block_size')!r}"
    )


def config_reasons(cfg, hf_config) -> list[str]:
    """What gfx950 refuses before the weights load, on top of the checks the ISAs
    share: a checkpoint the kernels do not run."""
    why = quant_reason(getattr(hf_config, "quantization_config", None) or {})
    return [] if why is None else [why]


def _where(ids: list) -> str:
    return f"layer {ids[0]}" if len(ids) == 1 else f"{len(ids)} layers from {ids[0]}"


def model_reasons(model, hf_config, tp: int) -> list[str]:
    """Why the launches cannot read the layers as loaded, where every layer is one."""
    from . import weights

    dense_reason, experts_reason = weights.dense_reason, weights.experts_reason
    is_dense, unshuffled_projections = weights.is_dense, weights.unshuffled_projections
    reasons = []
    # every layer: the dense ones below first_k_dense_replace, then the MoE ones
    covered = list(range(hf_config.num_hidden_layers))
    row_major, unrotated = {}, []
    for i in covered:
        layer = model.model.layers[i]
        if is_dense(layer):
            why = dense_reason(layer, tp)
        else:
            why = experts_reason(layer.mlp)
        if why is not None:
            reasons.append(f"layer {i}: {why}")
        for name in unshuffled_projections(layer):
            row_major.setdefault(name, []).append(i)
        indexer = layer.self_attn.indexer
        if indexer is not None and not indexer.use_gfx950_fused_indexer:
            unrotated.append(i)
    reasons += [
        f"{name} of {_where(ids)}: needs AITER's (16, 16) FP8 layout, which SGLang "
        "applies for its AITER block-FP8 GEMM"
        for name, ids in row_major.items()
    ]
    if unrotated:
        reasons.append(
            f"the indexer of {_where(unrotated)}: needs SGLang's gfx950 fused DSA "
            "indexer, which caches rotated index keys"
        )
    if model.model.layers[covered[0]].self_attn.indexer is None:
        reasons.append(f"layer {covered[0]} reuses a top-k no layer computed")
    return reasons


def build(model, hf_config, ctx):
    """gfx950's build: every layer a launch, layer 0 from the step's tokens."""
    from sgl_amd_mono.glm53 import spec

    return spec._build_every_layer(model, hf_config, ctx)
