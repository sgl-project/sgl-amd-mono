# SPDX-License-Identifier: Apache-2.0
# Adapted from sgl-project/sgl-amd-mono#268 at 53ef802e1f (Apache-2.0):
# sgl_amd_mono/glm53_flash/spec.py (the block-FP8 checkpoint's check)
"""What the gfx942 (MI300X) launches of GLM-5.3-Flash serve, and why a setup is
refused.

They are built for one setup: the block-FP8 checkpoint on four cards with expert
parallel across them (``--tp-size 4 --ep-size 4``: a card holds 72 whole routed
experts and its slice of the shared one), each expert in the slot of its own number
(SGLang's ``trivial`` expert location, without redundant experts), and MTP verify
steps of 6 rows a request, of as many requests as the widest launch holds
(``WIDTHS``: two). Every other step runs SGLang's forward.

A served step is mixed (``forward.py``). The layers with KDA attention run as
launches: the dense layers 0 to 2 and the 31 KDA MoE layers; so does the tail. The
11 sparse-attention layers (3, 7, 11, 15, 19, 23, 27, 31, 35, 39 and 43) have no
launch on gfx942: SGLang's own layer runs each of them between two launches, with
SGLang's own KV cache and index. So the launches read no MLA cache, and any
``--kv-cache-dtype`` SGLang serves is accepted.

``spec.py`` reads the values below and the build's MoE side from its ISA's
directory (``isa_module("admission")``); ``gfx950/admission.py`` states gfx950's.

``config_reasons`` is gfx942's part of the spec's ``config_disable_reasons``, which
SGLang asks once, while it resolves the server's arguments: before a rank runs or
the weights load. ``experts_reason`` is part of the reasons after the weights load,
which SGLang asks of every rank and collects before a launch is built, and it
refuses the start on all ranks when one has any. So nothing here raises: a
condition that does not hold is a reason.
"""

from __future__ import annotations

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/arg_groups/fields/*.py": (
        "tp_size",
        "ep_size",
        "speculative_algorithm",
        "speculative_num_draft_tokens",
        # where SGLang places the experts (``NARROW_ARGS``, read by ``spec.py``)
        "init_expert_location",
        "ep_num_redundant_experts",
        # whether SGLang changes the EP ranks while it serves (``NARROW_ARGS``)
        "elastic_ep_backend",
    ),
    # the parallel context's fields (``experts_reason``)
    "srt/runtime_context.py": ('"tp_rank"', '"tp_size"'),
}

# an MTP verify request's rows (--speculative-num-draft-tokens): the launches are
# built for this one draft-chain length
VERIFY_ROWS = 6
# the launch widths: one for a step of one request and one for a step of two, each
# of the step's own rows (a step runs at the first width that holds its rows; a wider
# one would run it with pad rows). Another width is another entry here (18 for three
# requests): the steps below, the spec's device limits, the runtimes it builds and
# the steps its forward takes all follow from this one tuple
# A width above 16 rows is not only another entry: SGLang runs its unfused chain there,
# and the FFN seam (``seam_post`` in ``kernel.py``) must project the rounded streams
WIDTHS = (6, 12)
# the rows of a step the launches take: whole requests, as many as the widest launch
# holds. A wider step runs SGLang's forward
ROWS = tuple(range(VERIFY_ROWS, max(WIDTHS) + 1, VERIFY_ROWS))
TP_SIZES = (4,)
# the rows a step runs on the kernels at most at a TP size: none is held below the
# widest launch
TP_MAX_ROWS = {}
# the width from which the MoE runs expert-major (``FlashBuild.grouped``): every
# width (a launch reads an expert's weights once for all the rows that pick it)
GROUPED_FROM = min(WIDTHS)
# the layer kinds that run as launches (``spec._Layer.kind``). A layer of another
# kind, the sparse-attention ones, runs SGLang's own layer between them
LAUNCHED = ("dense", "kda")
# the launches run with expert parallel across the TP group, which ``config_reasons``
# requires of the server
EXPERT_PARALLEL = True
# the module of this directory whose ``Built`` is the forward a server runs: a mixed
# step, SGLang's own layer where a layer has no launch
FORWARD = "forward"
# the wide launch (``wide_spec``) is not built for this ISA; what the spec refuses
# the server that asks for it with
WIDE = False
NO_WIDE = (
    "--enable-linear-replayssm-spec: the wide launch (MTP verify on "
    "SGLang's ReplaySSM ring) is built for gfx950 only; the gfx942 "
    "launches verify on the verify scratch"
)
# the launch checks (``SGLANG_AMD_MONO_CHECK``) run on verify steps, the only steps
# the launches serve, and judge their values against the spec's bounds
# (``spec.NUMERICS``)
CHECK_VERIFY = True
# the bounds of those checks that are this ISA's own, on top of the ones the spec
# holds every ISA to. What an expert reads as FP8 these launches quantize as SGLang
# does, so the streams a KDA launch writes and the FFN input rows it routes stay far
# closer to SGLang's than the bound every ISA's streams are held to allows (a cosine,
# set where gfx950's kernel quantizes otherwise). The streams are held to their bound
# on the rows the launch routes to the same 8 experts as SGLang's layer routes its
# own FFN input rows to (``streams_same_route``: the largest relative distance of
# such a row; a step without such a row has no row to hold, and its value is not a
# number, which is past the bound). One expert of a row's 8 swapped moves that row's
# FFN output by the expert's share of it, so a whole step's distance
# (``kda.streams.rel``, reported) also measures the rows SGLang's own layer routed
# elsewhere on its own input: it has no bound here, and what a launch routes
# elsewhere on its own input that one bf16 step of one logit does not explain is
# held to none (``kda.route_same_input_unexplained.max_abs``). Each bound is 3x the
# largest relative distance this check measured in serving on MI300X (as the dense
# bounds are of theirs), rounded up to two digits
BOUNDS = {
    "kda.streams_same_route.rel": 0.12,
    "kda.mlp_in.rel": 9.5e-3,
}
# the launches' server args. No gfx942 launch reads the MLA cache (the sparse-attention
# layers run SGLang's own layer), so its dtype is SGLang's to choose: --kv-cache-dtype
# is not among them
NARROW_ARGS = {
    # the launch updates the KDA state in place; ReplaySSM defers it to a ring
    "enable_linear_replayssm": (False,),
    # HiSparse maps the logical KV slots to device rows; the kernels write raw slots
    "enable_hisparse": (False,),
    # a launch reads the expert its router picks from the slot of that number (card
    # id // experts, at id - card * experts). Another initial location loads the
    # experts into other slots, and SGLang's own top-k renames its picks to them
    "init_expert_location": ("trivial",),
    # redundant experts are slots beyond the model's experts, which SGLang's top-k
    # renames its picks to as well; the launches are built for the model's alone
    "ep_num_redundant_experts": (0,),
    # elastic EP can retire and join EP ranks while SGLang serves, and a retirement
    # places the experts anew; the launches are built for the ranks of the start
    "elastic_ep_backend": (None,),
}
# FP8 on gfx942: the type SGLang holds the weights in there, and the one the ISA's
# FP8 instructions read and write. A byte stands for half its E4M3FN value, which
# SGLang's doubled block scales make up for
FP8 = torch.float8_e4m3fnuz
# the speculative decoding the launches serve, as server arguments
SERVED = (
    f"--speculative-algorithm EAGLE --speculative-num-steps {VERIFY_ROWS - 1} "
    f"--speculative-eagle-topk 1 --speculative-num-draft-tokens {VERIFY_ROWS}"
)


def config_reasons(cfg, hf_config) -> list[str]:
    """What gfx942 refuses before the weights load, on top of the spec's own checks."""
    reasons = []
    tp, ep = cfg.tp_size, cfg.ep_size or 1
    if ep != tp:
        reasons.append(
            f"--ep-size {ep} at --tp-size {tp}: the gfx942 launches are built only "
            f"for --ep-size equal to --tp-size (expert parallel across the TP group: "
            f"a card holds 288 / {tp} whole routed experts), not for "
            + ("experts sliced by TP" if ep == 1 else "another split")
        )
    qc = getattr(hf_config, "quantization_config", None) or {}
    quant, block = qc.get("quant_method"), qc.get("weight_block_size")
    if quant == "quark":
        reasons.append(
            "gfx942 runs the block-FP8 checkpoint only: it has no FP4 MFMA for the "
            "Quark checkpoint's MXFP4 experts"
        )
    elif quant != "fp8":
        reasons.append(f"needs a block-FP8 checkpoint (128 x 128), got {quant!r}")
    elif (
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
    if cfg.speculative_algorithm is None:
        reasons.append(
            f"the gfx942 launches serve only MTP verify steps of {VERIFY_ROWS} rows a "
            f"request ({SERVED}); decode steps without speculative decoding are not "
            "built"
        )
    elif cfg.speculative_num_draft_tokens != VERIFY_ROWS:
        reasons.append(
            f"--speculative-num-draft-tokens {cfg.speculative_num_draft_tokens}: the "
            f"gfx942 launches serve only MTP verify steps of {VERIFY_ROWS} rows a "
            f"request ({SERVED})"
        )
    return reasons


def experts_reason(weights, layer, parallel) -> str | None:
    """Why the launches cannot read ``layer``'s experts, or None (``weights`` is this
    directory's ``weights``, ``parallel`` SGLang's parallel context): those this card
    holds under expert parallel."""
    return weights.experts_reason(layer, parallel.tp_size, parallel.tp_rank)


def moe_build(config, tp: int, rank: int) -> tuple[dict, tuple, dict]:
    """The MoE side of a rank's build (``config`` is this directory's ``config``):
    the launch key's fields, what ``weights.layer_weights`` takes for the experts,
    and the key's KDA split."""
    # expert parallel across the TP group: a card's whole routed experts (the
    # global ids from rank * experts) and its TP slice of the shared one
    moe = dict(
        inter=config.GLOBAL_INTER,
        shared_inter=config.GLOBAL_INTER // tp,
        experts=config.N_EXPERTS // tp,
    )
    moe_weights = (tp, rank)
    # a verify step's KDA state update, a head over ``KDA_PARTS`` CTAs
    split = dict(kda_parts=config.KDA_PARTS)
    return moe, moe_weights, split
