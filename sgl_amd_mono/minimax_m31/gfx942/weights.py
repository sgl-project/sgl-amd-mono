# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1-Flash's weights as the gfx942 launches read them: one rank's view of
SGLang's loaded parameters, a layer at a time. Nothing is copied: every field is the
tensor SGLang holds, so a launch reads it in place.

What SGLang holds on gfx942 for the Quark MXFP4 export at TP4 (a rank's shard):

- **FP8 linears** (``Fp8Linear``: the fused q | k | v | index_q | index_k projection,
  o_proj, the shared expert's and the dense MLP's gate_up and down). The checkpoint's
  MXFP8 is converted at load to block FP8: E4M3FNUZ bytes (a byte stands for half its
  E4M3FN value, 0x80 is NaN) under f32 scales of 128 x 128 blocks (doubled for FNUZ),
  and the weight is rewritten in place to AITER's ``shuffle_weight(W, (16, 16))``
  layout, which its block-scale GEMM reads.
- **Routed experts** (``RoutedExperts``). MXFP4 as the W4A16 fallback keeps it for
  triton_kernels, on the layer's quant scheme (SGLang deletes the layer's own
  ``w13_weight`` / ``w2_weight``): row-major bytes [expert, row, column], two E2M1 a
  byte, one E8M0 scale a 32 columns; in w13 an expert's 768 gate rows come before its
  768 up rows. The tensors are triton_kernels' [expert, column, row] views of that
  memory.
- **bf16**: the router, the norm weights, the embedding and the LM head shards.

``model_view`` checks every layout it states and raises on the first that differs;
``model_reasons`` is the spec's ``model_disable_reasons``.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Union

import msgspec
import torch

from sgl_amd_mono.common.hooks import check_enabled

from .admission import (
    DENSE_LAYERS,
    EXPERTS,
    HEAD_DIM,
    HEADS,
    HIDDEN,
    KV_HEADS,
    LAYERS,
    TP,
    VOCAB,
)

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/models/minimax_m3.py": (
        "model",
        "layers",
        "embed_tokens",
        "norm",
        "is_layer_sparse",
        "self_attn",
        "mlp",
        "input_layernorm",
        "post_attention_layernorm",
        "is_sparse_attention_layer",
        "disable_index_value",
        '"fused_qkv_index_proj"',
        "o_proj",
        "q_norm",
        "k_norm",
        "index_q_norm",
        "index_k_norm",
        "rotary_emb",
        "gate",
        "e_score_correction_bias",
        "shared_experts",
        "experts",
        "gate_up_proj",
        "down_proj",
    ),
    "srt/models/minimax_m3_vl.py": ("lm_head", "is_mrope_enabled"),
    "srt/layers/rotary_embedding/base.py": (
        "cos_sin_cache",
        "_ensure_cos_sin_cache_length",
    ),
    "srt/layers/quantization/fp8.py": (
        "weight_scale_inv",
        "aiter_bpreshuffled",
    ),
    "srt/layers/quantization/quark/quark.py": ("scheme",),
    # the scheme sets w13_triton_weight / w2_triton_weight by name; the tensors under
    # them (storage.data) and b_mx_scale are triton_kernels' own names
    "srt/layers/quantization/quark/schemes/quark_w4a4_mxfp4_moe.py": (
        '"_triton_weight"',
        "w13_precision_config",
        "w2_precision_config",
    ),
    "srt/distributed/parallel_state.py": ("get_tp_group", "rank_in_group"),
}

# FP8 on gfx942: the type SGLang holds the weights in there, and the one the ISA's
# FP8 instructions read and write
FP8 = torch.float8_e4m3fnuz
BLOCK = 128  # an FP8 weight's scale block, rows and columns
# a rank's shard at TP4
Q_ROWS = HEADS // TP * HEAD_DIM  # 2048: 16 query heads, o_proj's input columns
KV_ROWS = KV_HEADS // TP * HEAD_DIM  # 128: one KV head; one index head is as wide
QKV_ROWS = Q_ROWS + 4 * KV_ROWS  # 2560: q | k | v | index_q | index_k
INTER = 3072 // TP  # 768: an expert's intermediate columns (the shared one's too)
DENSE_INTER = 12288 // TP  # 3072: a dense MLP's
VOCAB_ROWS = VOCAB // TP  # 50016: the embedding's and the LM head's rows
ROTARY_DIM = 64  # the RoPE table's columns: cos | sin of the 32 rotated pairs


class Fp8Linear(msgspec.Struct, frozen=True):
    """A block-FP8 linear of N outputs over K inputs."""

    # [N, K] E4M3FNUZ, contiguous: AITER's shuffle_weight(W, (16, 16)) of the weight
    weight: torch.Tensor
    # [ceil(N / 128), K / 128] f32, contiguous: the scale of each 128 x 128 block
    scale: torch.Tensor


class RoutedExperts(msgspec.Struct, frozen=True):
    """The 128 routed experts of a MoE layer: MXFP4, row-major, read through
    triton_kernels' [expert, column, row] views (``address`` gives the bytes)."""

    # u8 [128, 3072, 1536]: view of row-major [128, 1536, 3072], two E2M1 a byte over
    # K = 6144; rows 0 to 767 of an expert are its gate, 768 to 1535 its up
    w13: torch.Tensor
    # u8 [128, 192, 1536]: view of row-major [128, 1536, 192], an E8M0 a 32 columns
    s13: torch.Tensor
    # u8 [128, 384, 6144]: view of row-major [128, 6144, 384], two E2M1 a byte over
    # K = 768
    w2: torch.Tensor
    # u8 [128, 24, 6144]: view of row-major [128, 6144, 24]
    s2: torch.Tensor


class Attention(msgspec.Struct, frozen=True):
    """A layer's attention half: every layer's is sparse, with one index head."""

    norm: torch.Tensor  # [6144]: input_layernorm (Gemma: x * rstd * (1 + w))
    # [2560, 6144]: q 2048 | k 128 | v 128 | index_q 128 | index_k 128 output rows
    qkv: Fp8Linear
    # [128] each: the per-head Gemma norms of q, k, index_q and index_k
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    index_q_norm: torch.Tensor
    index_k_norm: torch.Tensor
    # SGLang's RoPE table [positions, 64]: cos | sin of rotary_dim 64 (the layers
    # share one tensor)
    cos_sin: torch.Tensor
    o: Fp8Linear  # [6144, 2048]: o_proj, this rank's 16 heads


class Moe(msgspec.Struct, frozen=True):
    """A MoE layer's FFN half (layers 3 to 59)."""

    norm: torch.Tensor  # [6144]: post_attention_layernorm
    router: torch.Tensor  # [128, 6144]: gate, every rank holds all of it
    router_bias: torch.Tensor  # [128] f32: e_score_correction_bias
    shared_gate_up: Fp8Linear  # [1536, 6144]: 768 gate rows, then 768 up rows
    shared_down: Fp8Linear  # [6144, 768]
    experts: RoutedExperts


class Dense(msgspec.Struct, frozen=True):
    """A dense layer's FFN half (layers 0 to 2)."""

    norm: torch.Tensor  # [6144]: post_attention_layernorm
    gate_up: Fp8Linear  # [6144, 6144]: 3072 gate rows, then 3072 up rows
    down: Fp8Linear  # [6144, 3072]


class Layer(msgspec.Struct, frozen=True):
    index: int
    module: torch.nn.Module  # SGLang's decoder layer, for the segments it runs
    attention: Attention
    ffn: Union[Moe, Dense]

    @property
    def is_moe(self) -> bool:
        return isinstance(self.ffn, Moe)


class Model(msgspec.Struct, frozen=True):
    layers: tuple[Layer, ...]
    embedding: torch.Tensor  # [50016, 6144] bf16: this rank's quarter of the vocabulary
    final_norm: torch.Tensor  # [6144]: model.norm
    lm_head: torch.Tensor  # [50016, 6144] bf16: this rank's quarter of the logits


def address(t: torch.Tensor) -> int:
    """The device address of a view's first byte in memory order (a routed-expert
    tensor is a transposed view: its ``data_ptr`` is the same byte, its strides are
    not the memory's)."""
    return t.untyped_storage().data_ptr() + t.storage_offset() * t.element_size()


def _need(name: str, t, shape: tuple, dtypes: tuple) -> torch.Tensor:
    if not isinstance(t, torch.Tensor):
        raise ValueError(f"needs {name}, which SGLang's model does not hold")
    if tuple(t.shape) != shape or t.dtype not in dtypes or not t.is_contiguous():
        raise ValueError(
            f"needs {name} as contiguous {'/'.join(map(str, dtypes))} {shape}, "
            f"got {t.dtype} {tuple(t.shape)}"
        )
    return t


def _data(name: str, owner, attr: str):
    p = getattr(owner, attr, None)
    if p is None:
        raise ValueError(f"needs {name}, which SGLang's model does not hold")
    return p.data


def _norm(name: str, module, width: int) -> torch.Tensor:
    return _need(name, _data(name, module, "weight"), (width,), (torch.bfloat16,))


def _fp8(name: str, linear, n: int, k: int) -> Fp8Linear:
    """``linear`` as SGLang's ``Fp8LinearMethod`` leaves a 128 x 128 block-FP8 layer
    on gfx942: FNUZ bytes, f32 block scales, the (16, 16) preshuffle recorded."""
    weight = _need(f"{name}.weight", _data(name, linear, "weight"), (n, k), (FP8,))
    scale = _need(
        f"{name}.weight_scale_inv",
        _data(name, linear, "weight_scale_inv"),
        ((n + BLOCK - 1) // BLOCK, k // BLOCK),
        (torch.float32,),
    )
    if not getattr(linear, "aiter_bpreshuffled", False):
        raise ValueError(
            f"needs {name} in AITER's (16, 16) preshuffled layout "
            "(--fp8-gemm-backend aiter with SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK), "
            "and SGLang left it row-major"
        )
    return Fp8Linear(weight=weight, scale=scale)


def _row_major(name: str, t, n: int, k_bytes: int) -> torch.Tensor:
    """``t`` as triton_kernels' [E, K, N] view of row-major u8 [E, N, K] from the
    start of its storage: what its strided MXFP4 layouts leave on gfx942. The
    conditions are those of ``_row_major_bytes`` in SGLang's
    ``kernels/ops/moe/w4a16_experts_gfx942`` (sgl-project/sglang#59788), which reads
    the same tensors."""
    if not isinstance(t, torch.Tensor):
        raise ValueError(f"needs {name}, which SGLang's model does not hold")
    if (
        t.dtype != torch.uint8
        or tuple(t.shape) != (EXPERTS, k_bytes, n)
        or t.stride() != (n * k_bytes, 1, k_bytes)
        or t.storage_offset() != 0
    ):
        raise ValueError(
            f"needs {name} as triton_kernels' view {(EXPERTS, k_bytes, n)} of "
            f"row-major u8 {(EXPERTS, n, k_bytes)}, got {t.dtype} {tuple(t.shape)} "
            f"strides {tuple(t.stride())} offset {t.storage_offset()}"
        )
    return t


def _storage(holder, path: tuple):
    """``holder.a.b...storage.data``, or None where an attribute is missing."""
    for attr in path + ("storage", "data"):
        holder = getattr(holder, attr, None)
        if holder is None:
            return None
    return holder


def _routed(name: str, experts) -> RoutedExperts:
    scheme = getattr(experts, "scheme", None)
    if getattr(scheme, "w13_triton_weight", None) is None:
        raise ValueError(
            f"needs {name} as the Quark MXFP4 W4A16 fallback keeps them for "
            "triton_kernels (SGLang's QuarkW4A4MXFp4MoE on gfx942), and the layer "
            "has no such scheme"
        )
    return RoutedExperts(
        w13=_row_major(
            f"{name}.w13",
            _storage(scheme, ("w13_triton_weight",)),
            2 * INTER,
            HIDDEN // 2,
        ),
        s13=_row_major(
            f"{name}.w13 scale",
            _storage(scheme, ("w13_precision_config", "b_mx_scale")),
            2 * INTER,
            HIDDEN // 32,
        ),
        w2=_row_major(
            f"{name}.w2", _storage(scheme, ("w2_triton_weight",)), HIDDEN, INTER // 2
        ),
        s2=_row_major(
            f"{name}.w2 scale",
            _storage(scheme, ("w2_precision_config", "b_mx_scale")),
            HIDDEN,
            INTER // 32,
        ),
    )


def _attention(i: int, layer) -> Attention:
    attn = layer.self_attn
    name = f"layer {i} self_attn"
    if not getattr(attn, "is_sparse_attention_layer", False) or not getattr(
        attn, "disable_index_value", False
    ):
        raise ValueError(
            f"{name}: needs sparse attention without an index value, as every layer "
            "of the checkpoint has it"
        )
    fused = getattr(attn, "fused_qkv_index_proj", None)
    if fused is None:
        raise ValueError(
            f"{name}: needs q, k, v and the index q, k as SGLang's one fused "
            "projection (fused_qkv_index_proj), and it kept them apart"
        )
    cos_sin = getattr(attn.rotary_emb, "cos_sin_cache", None)
    if (
        not isinstance(cos_sin, torch.Tensor)
        or cos_sin.dim() != 2
        or cos_sin.shape[1] != ROTARY_DIM
        or cos_sin.dtype != torch.float32
        or not cos_sin.is_contiguous()
    ):
        raise ValueError(
            f"{name}: needs SGLang's RoPE table (cos_sin_cache) as contiguous "
            f"torch.float32 [positions, {ROTARY_DIM}]"
        )
    return Attention(
        norm=_norm(f"layer {i} input_layernorm", layer.input_layernorm, HIDDEN),
        qkv=_fp8(f"{name}.fused_qkv_index_proj", fused, QKV_ROWS, HIDDEN),
        q_norm=_norm(f"{name}.q_norm", attn.q_norm, HEAD_DIM),
        k_norm=_norm(f"{name}.k_norm", attn.k_norm, HEAD_DIM),
        index_q_norm=_norm(f"{name}.index_q_norm", attn.index_q_norm, HEAD_DIM),
        index_k_norm=_norm(f"{name}.index_k_norm", attn.index_k_norm, HEAD_DIM),
        cos_sin=cos_sin,
        o=_fp8(f"{name}.o_proj", attn.o_proj, HIDDEN, Q_ROWS),
    )


def _ffn(i: int, layer) -> Union[Moe, Dense]:
    mlp = layer.mlp
    norm = _norm(
        f"layer {i} post_attention_layernorm", layer.post_attention_layernorm, HIDDEN
    )
    name = f"layer {i} mlp"
    if not layer.is_layer_sparse:
        return Dense(
            norm=norm,
            gate_up=_fp8(
                f"{name}.gate_up_proj", mlp.gate_up_proj, 2 * DENSE_INTER, HIDDEN
            ),
            down=_fp8(f"{name}.down_proj", mlp.down_proj, HIDDEN, DENSE_INTER),
        )
    shared = getattr(mlp, "shared_experts", None)
    if shared is None:
        raise ValueError(
            f"{name}: needs the shared expert apart from the routed ones (SGLang "
            "does not fuse it on gfx942), and the layer has none"
        )
    bias = getattr(mlp, "e_score_correction_bias", None)
    if bias is None:
        raise ValueError(f"{name}: needs the routing bias (e_score_correction_bias)")
    return Moe(
        norm=norm,
        router=_need(
            f"{name}.gate.weight",
            _data(f"{name}.gate", mlp.gate, "weight"),
            (EXPERTS, HIDDEN),
            (torch.bfloat16,),
        ),
        router_bias=_need(
            f"{name}.e_score_correction_bias", bias.data, (EXPERTS,), (torch.float32,)
        ),
        shared_gate_up=_fp8(
            f"{name}.shared_experts.gate_up_proj",
            shared.gate_up_proj,
            2 * INTER,
            HIDDEN,
        ),
        shared_down=_fp8(
            f"{name}.shared_experts.down_proj", shared.down_proj, HIDDEN, INTER
        ),
        experts=_routed(f"{name}.experts", mlp.experts),
    )


# The positions ``settle_rope`` has a RoPE table hold past its own. SGLang lengthens
# a table after the build by the positions a speculative step reads past the context
# length: 384 by its defaults
ROPE_AHEAD = 1024


def settle_rope(lm) -> None:
    """Before ``model_view`` takes a RoPE table: have SGLang's rotary embeddings make
    the rows SGLang gives their tables after the build. SGLang's own call
    (``reserve_rope_cache_for_long_sequences``) puts a longer tensor in a table's
    place: a view made before it holds the shorter table, kept alive beside SGLang's,
    and a copy of it lacks the positions SGLang added. Every module that call
    lengthens is lengthened here, by the module's own method and called as SGLang
    calls it (under no device context: an older SGLang computes the inverse
    frequencies on torch's default device), so a row is the row SGLang would have
    made and SGLang's call finds nothing to add."""
    # (a model that is no torch module has no modules to walk)
    for module in getattr(lm, "modules", tuple)():
        grow = getattr(module, "_ensure_cos_sin_cache_length", None)
        table = getattr(module, "cos_sin_cache", None)
        if grow is not None and table is not None:
            # the method takes the last position the table is to hold
            grow(int(table.shape[0]) + ROPE_AHEAD - 1)


def rope_positions(layer: Layer):
    """The positions SGLang's RoPE table of the layer holds now: SGLang can put a
    longer table in its place after the view took it. None where the layer's module
    has no table."""
    rotary = getattr(getattr(layer.module, "self_attn", None), "rotary_emb", None)
    table = getattr(rotary, "cos_sin_cache", None)
    return None if table is None else int(table.shape[0])


def model_view(lm) -> Model:
    """One rank's view of SGLang's loaded model (``lm``: the served model object,
    whose ``model`` holds the layers). Raises ValueError, naming the tensor, where
    SGLang's layout is not the one the launches read."""
    m = lm.model
    layers = list(m.layers)
    dense = [i for i, layer in enumerate(layers) if not layer.is_layer_sparse]
    if len(layers) != LAYERS or dense != list(range(DENSE_LAYERS)):
        raise ValueError(
            f"needs {LAYERS} layers with the dense MLP in layers 0 to "
            f"{DENSE_LAYERS - 1}, got {len(layers)} with it in {dense}"
        )
    if getattr(lm, "is_mrope_enabled", False):
        raise ValueError("needs one position a row; the model runs with M-RoPE")
    bf16 = (torch.bfloat16,)
    return Model(
        layers=tuple(
            Layer(
                index=i,
                module=layer,
                attention=_attention(i, layer),
                ffn=_ffn(i, layer),
            )
            for i, layer in enumerate(layers)
        ),
        embedding=_need(
            "embed_tokens.weight",
            _data("embed_tokens", m.embed_tokens, "weight"),
            (VOCAB_ROWS, HIDDEN),
            bf16,
        ),
        final_norm=_norm("norm", m.norm, HIDDEN),
        lm_head=_need(
            "lm_head.weight",
            _data("lm_head", lm.lm_head, "weight"),
            (VOCAB_ROWS, HIDDEN),
            bf16,
        ),
    )


def describe_into(out: list, name: str, value) -> None:
    """Append ``name: dtype shape layout @address`` for a tensor, or a line for every
    tensor of a view (a tuple too), to ``out``."""
    if isinstance(value, torch.Tensor):
        how = (
            "contiguous"
            if value.is_contiguous()
            else f"strides {tuple(value.stride())}"
        )
        out.append(
            f"{name}: {str(value.dtype).replace('torch.', '')} {tuple(value.shape)} "
            f"{how} @{address(value):#x}"
        )
    elif isinstance(value, msgspec.Struct):
        for field in value.__struct_fields__:
            if field not in ("module", "index"):
                describe_into(out, f"{name}.{field}", getattr(value, field))
    elif isinstance(value, (tuple, list)):
        fields = getattr(value, "_fields", range(len(value)))
        for field, item in zip(fields, value):
            describe_into(out, f"{name}.{field}", item)
    elif isinstance(value, SimpleNamespace):
        for field, item in vars(value).items():
            describe_into(out, f"{name}.{field}", item)
    elif value is None:
        out.append(f"{name}: none")


def describe(view: Model, layers: tuple = (0, DENSE_LAYERS, LAYERS - 1)) -> list[str]:
    """The view's tensors as lines of ``name: dtype shape layout @address``, for the
    layers named (a dense one, the first MoE one and the last by default)."""
    out: list = []
    for i in layers:
        describe_into(out, f"layer {i}", view.layers[i])
    for field in ("embedding", "final_norm", "lm_head"):
        describe_into(out, field, getattr(view, field))
    return out


def _loaded(lm, layers: tuple = (0, DENSE_LAYERS)) -> list[str]:
    """What SGLang holds for the layers named, whatever its layout: every parameter
    and buffer, and the routed experts' scheme. For a refusal's log in check mode."""
    out: list = []
    for i in layers:
        if i >= len(lm.model.layers):
            continue
        layer = lm.model.layers[i]
        tensors = list(layer.named_parameters()) + list(layer.named_buffers())
        for name, t in tensors:
            describe_into(out, f"layer {i} {name}", t.data)
        for name, module in layer.named_modules():
            if getattr(module, "aiter_bpreshuffled", False):
                out.append(f"layer {i} {name}: aiter_bpreshuffled")
        scheme = getattr(getattr(layer.mlp, "experts", None), "scheme", None)
        for path in (
            ("w13_triton_weight",),
            ("w13_precision_config", "b_mx_scale"),
            ("w2_triton_weight",),
            ("w2_precision_config", "b_mx_scale"),
        ):
            describe_into(
                out,
                f"layer {i} experts.scheme.{'.'.join(path)}",
                _storage(scheme, path),
            )
    return out


def model_reasons(lm, hf_config, copies: dict) -> list[str]:
    """gfx942's ``model_disable_reasons``: where the loaded weights are not what the
    launches read. Check mode (``SGLANG_AMD_MONO_CHECK=1``) logs rank 0's view, or
    what SGLang holds where the view is refused."""
    check = check_enabled()
    if check:
        from sglang.srt.distributed import get_tp_group

        check = get_tp_group().rank_in_group == 0
    try:
        view = model_view(lm)
    except ValueError as e:
        if check:
            for line in _loaded(lm):
                logger.info("monokernel check, loaded: %s", line)
        return [str(e)]
    if check:
        for line in describe(view):
            logger.info("monokernel check, weights: %s", line)
    return []
