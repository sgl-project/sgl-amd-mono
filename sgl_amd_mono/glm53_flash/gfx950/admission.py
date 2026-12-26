# SPDX-License-Identifier: Apache-2.0
"""What the gfx950 launches of GLM-5.3-Flash serve: the values and the build's MoE
side that ``spec.py`` reads from its ISA's directory (``isa_module("admission")``),
where another ISA's differ (``gfx942/admission.py``)."""

from __future__ import annotations

# kernel widths; a step of fewer rows runs at the next width, the rest pad rows
# (12: two MTP5 or three MTP3 requests)
WIDTHS = (2, 4, 8, 12, 16)
# above this width the MoE runs expert-major (``FlashBuild.grouped``)
GROUPED_FROM = 9
ROWS = tuple(range(1, max(WIDTHS) + 1))
TP_SIZES = (2, 4, 8)
# the rows a step runs on the kernels at most at this TP size: at TP2 a sparse-
# attention launch of 8 rows does not fit the LDS, so wider steps run the model's
# forward
TP_MAX_ROWS = {2: 4}
# the layer kinds (``_Layer.kind``) that run as launches: all three
LAUNCHED = ("dense", "kda", "dsa")
# every expert is sliced by TP: the launches take no part in expert parallel
EXPERT_PARALLEL = False
# the forward a server runs is the spec's own (``spec._Built``): every layer a launch
FORWARD = None
# the wide launch (``wide_spec``) is built for this ISA
WIDE = True
# the launch checks (``SGLANG_AMD_MONO_CHECK``) run on decode steps only, and judge
# their values against the spec's bounds (``spec.NUMERICS``)
CHECK_VERIFY = False
CHECK_JUDGED = True
# the narrow launches' server args (the wide launch does not need them)
NARROW_ARGS = {
    "kv_cache_dtype": ("auto", "bfloat16", "fp8_e4m3"),
    # the launch updates the KDA state in place; ReplaySSM defers it to a ring
    "enable_linear_replayssm": (False,),
    # HiSparse maps the logical KV slots to device rows; the kernels write raw slots
    "enable_hisparse": (False,),
}


def config_reasons(cfg, hf_config) -> list[str]:
    """What gfx950 refuses of the checkpoint before the weights load, on top of the
    spec's own checks: it serves the Quark checkpoint and the block-FP8 one."""
    reasons = []
    qc = getattr(hf_config, "quantization_config", None) or {}
    quant = qc.get("quant_method")
    block = qc.get("weight_block_size")
    if quant == "fp8" and (
        block is None
        or list(block) != [128, 128]
        or qc.get("fmt", "e4m3") != "e4m3"
        or qc.get("activation_scheme", "dynamic") != "dynamic"
    ):
        reasons.append(
            f"needs a block-FP8 checkpoint with 128 x 128 E4M3 blocks and dynamic "
            f"activations, got weight_block_size {block!r}, fmt {qc.get('fmt')!r}, "
            f"activation_scheme {qc.get('activation_scheme')!r}"
        )
    elif quant not in ("quark", "fp8"):
        reasons.append(
            f"needs a Quark checkpoint (MXFP4 experts, FP8 block-128 attention) or a "
            f"block-FP8 one (128 x 128), got {quant!r}"
        )
    return reasons


def experts_reason(weights, layer, parallel) -> str | None:
    """Why the launches cannot read ``layer``'s experts, or None (``weights`` is this
    directory's ``weights``). Every rank holds every expert: nothing of ``parallel``
    (SGLang's parallel context) is read."""
    return weights.experts_reason(layer)


def moe_build(config, tp: int, rank: int) -> tuple[dict, tuple, dict]:
    """The MoE side of a rank's build (``config`` is this directory's ``config``):
    the launch key's fields, what ``weights.layer_weights`` takes for the experts,
    and the key's KDA split."""
    # every routed and the shared expert sliced by TP
    moe = dict(inter=config.GLOBAL_INTER // tp)
    moe_weights = (moe["inter"],)
    split = {}
    return moe, moe_weights, split
