# SPDX-License-Identifier: Apache-2.0
"""What the gfx942 (MI300X, MI325X) launches of GLM-5.3 serve, and why a setup is
refused.

gfx942 has 64 KB of LDS a workgroup, which every launch of a layer fits at 2, 4, 8,
12 and 16 rows (``test/kernels/test_glm53_gfx942_compile.py``) for a served context
of up to 1,048,576 tokens; a longer one is refused (``context_reason``). A step past
16 rows runs SGLang's forward. Every layer and the tail run as launches: the 57 MoE
layers that reuse the previous layer's top-k, and the layers that run their own
indexer (the dense layers 0 to 2 and every fourth layer from 6), which share
SGLang's index key cache. A setup whose layers a launch cannot read in place, or
whose index key cache it cannot share, is refused (``model_reasons``). Layer 0's
launch starts from the step's tokens when it can read this rank's rows of SGLang's
embedding in place (``embed_reasons``); else it is a dense launch on the rows
SGLang's embedding and its all-reduce give. The NextN (MTP draft) layer's steps are
not launches on gfx942: the draft runs SGLang's forward (``glm53/draft.py``).

``glm53/spec.py`` takes these names from the directory of the process's ISA
(``glm53.target.isa_module("admission")``; ``gfx950/admission.py`` has gfx950's under
the same names). ``config_reasons`` and ``model_reasons`` are gfx942's part of the
spec's ``config_disable_reasons`` and ``model_disable_reasons``. SGLang collects every
rank's reasons before a launch is built and refuses the start on all ranks when one
has any, so nothing here raises: a condition that does not hold is a reason.
"""

from __future__ import annotations

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/arg_groups/fields/*.py": ("dcp_size",),
    # the served context, which SGLang's model config sets on the HF config
    "srt/configs/model_config.py": ("context_len",),
    "srt/models/deepseek_v2.py": (
        "model",
        "layers",
        "self_attn",
        "mlp",
        "indexer",
        "gate_up_proj",
        "lm_head",
    ),
    # the index key cache as SGLang's indexer writes and reads it
    "srt/layers/attention/dsa/dsa_indexer.py": (
        "use_dsa_indexer_fusion",
        "use_aiter_fused_fp8_writer",
        "apply_hadamard",
        "scale_fmt",
        "fp4_index_k",
        "skip_rope",
        "is_neox_style",
        "num_init_tokens",
        "num_local_tokens",
        "k_norm",
    ),
    "srt/layers/attention/dsa/utils.py": ("aiter_can_use_preshuffle_paged_mqa",),
    "srt/layers/layernorm.py": ("LayerNorm",),
}

# the launch widths; a step of fewer rows runs at the next one, the rest pad rows.
# 12 and 16 rows are an MTP verify step of 3 and of 4 requests; above 8 rows a
# launch's MoE stages half of each row's K in a CTA (``layout.COMPACT_ROWS``)
WIDTHS = (2, 4, 8, 12, 16)
# the rows of a step the launches take: a wider step runs SGLang's forward
ROWS = tuple(range(1, max(WIDTHS) + 1))
# the FP8 checkpoint is 704 GiB: 88 GiB a card at TP8, more than a card holds at TP4,
# where a rank's 16 heads would not fit a launch into gfx942's LDS either
TP_SIZES = (8,)
# An embedding shard a launch cannot read does not refuse the setup: layer 0 is then a
# dense launch on SGLang's embedding rows (``embed_reasons``, ``forward.py``)
FROM_TOKENS = False
# Check mode counts the keys of its step a row scored through a poisoned cached scale
# on the launch's own scores (``check._own_outputs``; a key whose sum is 0 or NaN does
# not show). The count of the keys of the step SGLang selects that a row lacks named
# keys here that the launch had scored from its row: at 108K keys they sat at the
# threshold of the two selections (16 of 4,351 checks on 8 x MI300X)
OWN_KEYS_FROM_SCORES = True
# Check mode reads SGLang's dense MLP output as it reads the launch's, off the bf16
# stream the residual add writes, and holds the ratio of the two distances to the f32
# MLP as ``dense.excess_sym`` (``check.dense_excess``). With SGLang's MLP's own output
# the launch's side alone carries the stream's rounding, the coarser step wherever the
# FFN input is many times the MLP's output
STOCK_OFF_THE_STREAM = True
# A launch that runs its indexer scores each row on one rank where the layout deals
# the rows to the ranks (``layout.index_rank_rows``, ``index_row_rank``): check mode
# then reads on a rank the scores of that rank's rows (``check.split_scores``)
INDEX_SCORES_BY_RANK = True


def indexer_layers(layers) -> list[int]:
    """The layers that run their own indexer."""
    return [i for i, layer in enumerate(layers) if layer.self_attn.indexer is not None]


def launch_kinds(layers, *, from_tokens: bool = False) -> dict:
    """The layers by the kind of their launch, in step order (kind -> layers; a
    kind without layers is left out): ``embed`` (with ``from_tokens``: layer 0, a
    dense layer that starts from the step's tokens, in a runtime of its own),
    ``dense`` (a dense layer; it runs its indexer, and without ``from_tokens`` layer
    0 starts from SGLang's embedding rows), ``index`` (an MoE layer that runs its
    indexer) and ``shared`` (an MoE layer that reuses the previous top-k)."""
    from .weights import is_dense

    kinds: dict = {"embed": [], "dense": [], "index": [], "shared": []}
    for i, layer in enumerate(layers):
        if from_tokens and i == 0:
            kinds["embed"].append(i)
        elif is_dense(layer):
            kinds["dense"].append(i)
        elif layer.self_attn.indexer is not None:
            kinds["index"].append(i)
        else:
            kinds["shared"].append(i)
    return {kind: ids for kind, ids in kinds.items() if ids}


def _where(ids: list) -> str:
    return f"layer {ids[0]}" if len(ids) == 1 else f"{len(ids)} layers from {ids[0]}"


def index_cache_reason(indexer) -> str | None:
    """What keeps a launch from sharing the index key cache with SGLang's indexer, as
    ``model_reasons`` says it of the indexer of a layer, or None. A launch reads and
    writes that cache as SGLang's ROCm indexer keeps it on gfx942
    (``Indexer._get_q_k_bf16`` and ``_write_index_k_cache``, AITER's
    ``indexer_k_quant_and_cache``): each token's key ``k_norm(wk(x))``, a LayerNorm,
    with its first 64 dimensions rotated (interleaved RoPE), Hadamard-transformed,
    as FNUZ bytes over a power-of-two scale (``config.INDEX_KEY_MAX``)."""
    from sglang.srt.layers.layernorm import LayerNorm

    if indexer.use_dsa_indexer_fusion or indexer.use_aiter_fused_fp8_writer:
        return (
            "merges wk and weights_proj for SGLang's fused FP8 writer, which caches "
            "keys without the Hadamard transform"
        )
    if not indexer.apply_hadamard:
        return "caches keys without the Hadamard transform"
    if indexer.fp4_index_k:
        return "caches MXFP4 keys"
    if indexer.scale_fmt != "ue8m0":
        return f"its key scales are {indexer.scale_fmt!r}, not 'ue8m0'"
    if indexer.skip_rope or indexer.is_neox_style:
        return "does not rotate keys with the interleaved RoPE"
    if indexer.num_init_tokens or indexer.num_local_tokens:
        return "masks init / local tokens"
    if not isinstance(indexer.k_norm, LayerNorm):
        return "its k norm is not a LayerNorm"
    return None


def embed_reasons(model, tp: int, rank: int) -> list[str]:
    """Why layer 0's launch cannot start from the step's tokens; none when it can. It
    reads this rank's rows of SGLang's input embedding in place (equal vocabulary
    shards in rank order, bf16), as many as the tail reads of the LM head, and the
    rank that holds a token's row pushes it to every rank: the embedding's
    all-reduce, whose other terms are zeros. With a reason layer 0 is a dense launch
    on the rows SGLang's embedding and its all-reduce give, and the reason is logged:
    it does not refuse the setup. GLM-5.3's vocabulary shards are alike on every
    rank, so the ranks decide alike."""
    from . import weights

    layer = model.model.layers[0]
    if not weights.is_dense(layer) or layer.self_attn.indexer is None:
        return ["layer 0 is not a dense layer that runs its indexer"]
    try:
        emb = weights.embedding(model, tp, rank)
    except ValueError as e:
        return [f"the input embedding: {e}"]
    rows = model.lm_head.weight.shape[0]
    if emb.shape[0] != rows:
        return [
            f"the input embedding's shard holds {emb.shape[0]} rows, the LM head's "
            f"{rows}"
        ]
    return []


def context_reason(context_len) -> str | None:
    """Why a served context of ``context_len`` tokens is refused, or None (None too
    for a context that is not known). A launch that runs an indexer scores a row's
    keys up to the context and selects over them in slices held in LDS; past
    ``layout.INDEX_MAX_KEYS`` keys a slice outgrows gfx942's LDS and the builder
    refuses the launch (``test/unit/test_glm53_gfx942_budget.py`` builds both
    sides of the limit)."""
    from .layout import INDEX_MAX_KEYS, INDEX_SEL_SLICES, INDEX_SLICE_KEYS

    if context_len is None or context_len <= INDEX_MAX_KEYS:
        return None
    return (
        f"context length {context_len}: a gfx942 launch that runs an indexer selects "
        f"a row's top-k over at most {INDEX_MAX_KEYS} keys ({INDEX_SEL_SLICES} slices "
        f"of {INDEX_SLICE_KEYS}, which its 64 KB of LDS holds)"
    )


def config_reasons(cfg, hf_config) -> list[str]:
    """What gfx942 refuses before the weights load, on top of the checks the ISAs
    share. Both MLA cache types fit (bf16 and FP8), so the cache type is not one."""
    reasons = []
    # SGLang's resolved context length (``ModelConfig`` sets it on the HF config)
    why = context_reason(getattr(hf_config, "context_len", None))
    if why is not None:
        reasons.append(why)
    quant = getattr(hf_config, "quantization_config", None) or {}
    method, block = quant.get("quant_method"), quant.get("weight_block_size")
    if method != "fp8" or list(block or ()) != [128, 128]:
        reasons.append(
            "gfx942 runs the FP8 block-128 checkpoint only (it has no scaled FP4 MFMA "
            f"for the MXFP4 one): got quant_method {method!r}, weight_block_size "
            f"{block!r}"
        )
    dcp = getattr(cfg, "dcp_size", None) or 1
    if dcp != 1:
        reasons.append(
            f"--dcp-size {dcp}: the gfx942 launches are built without decode context "
            "parallelism"
        )
    return reasons


def model_reasons(model, hf_config, tp: int) -> list[str]:
    """gfx942's part of the spec's ``model_disable_reasons``: why the launches cannot
    read the layers as loaded, where every layer is one, or share the index key cache
    with SGLang's indexer (``index_cache_reason``)."""
    from sglang.srt.layers.attention.dsa.utils import (
        aiter_can_use_preshuffle_paged_mqa,
    )

    from .config import GLM5_GLOBAL_HEADS
    from .weights import (
        _mxfp4_linear,
        dense_reason,
        experts_reason,
        is_dense,
        is_mxfp4_experts,
        uk_uv_reason,
        unshuffled_projections,
    )

    layers = model.model.layers
    reasons = []
    if not aiter_can_use_preshuffle_paged_mqa():
        reasons.append(
            "SGLang's index key cache is not in 64-token pages of 16 x 16 tiles "
            "(AITER's preshuffled paged MQA is off)"
        )
    heads = GLM5_GLOBAL_HEADS // tp
    row_major: dict = {}
    unshared: dict = {}
    for i, layer in enumerate(layers):
        indexer = layer.self_attn.indexer
        if is_dense(layer):
            if _mxfp4_linear(layer.mlp.gate_up_proj):
                mlp = "an MXFP4 dense MLP: gfx942 has no scaled FP4 MFMA"
            else:
                mlp = dense_reason(layer, tp)
        elif is_mxfp4_experts(layer.mlp):
            mlp = "MXFP4 experts: gfx942 has no scaled FP4 MFMA"
        else:
            mlp = experts_reason(layer.mlp)
        attention = uk_uv_reason(layer.self_attn, heads)
        for why in (mlp, attention):
            if why is not None:
                reasons.append(f"layer {i}: {why}")
        for name in unshuffled_projections(layer):
            row_major.setdefault(name, []).append(i)
        cache = None if indexer is None else index_cache_reason(indexer)
        if cache is not None:
            unshared.setdefault(cache, []).append(i)
    reasons += [
        f"{name} of {_where(ids)}: needs AITER's (16, 16) FP8 layout, which SGLang "
        "applies for its AITER block-FP8 GEMM"
        for name, ids in row_major.items()
    ]
    reasons += [f"the indexer of {_where(ids)}: {why}" for why, ids in unshared.items()]
    if layers[0].self_attn.indexer is None:
        reasons.append("layer 0 reuses a top-k no layer computed")
    return reasons


def build(model, hf_config, ctx):
    """gfx942's build (``forward.py``): every layer a launch, layer 0 from the step's
    tokens or from SGLang's embedding rows."""
    from . import forward

    return forward.build(model, hf_config, ctx)
