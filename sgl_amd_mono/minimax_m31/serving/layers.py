# SPDX-License-Identifier: Apache-2.0
"""Target transformer body shared by eager execution and breakable graph capture."""

from __future__ import annotations

import torch
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import get_forward

from . import insert, qkv

SGLANG_READS = {
    "srt/layers/aux_hidden_states.py": ("AuxHiddenStateList",),
    "srt/layers/layer_boundary/residual/batch.py": ("start", "clear", "final_norm"),
    "srt/models/minimax_m3.py": ("residual_batch",),
    "srt/model_executor/runner_utils/prefill_graph.py": ("is_in_prefill_graph_scope",),
    "srt/runtime_context.py": ("get_forward",),
}


def attention(attn, x, positions, batch, *, projected=None):
    """Read local packed weights or consume an SP projection already exchanged."""
    q, k, v, iq, ik = insert.project_and_write(attn, x, positions, batch, projected)
    mode = batch.forward_mode
    out_quant = ""
    if (
        x is not None
        and q.shape[0] >= 32
        and (mode.is_decode() or mode.is_target_verify())
        and not is_in_prefill_graph_scope()
    ):
        out_quant = "mxfp8_o"
    cached = batch.minimax_m3_precached_sparse_layers
    save = cached is None or attn.attn.layer_id not in cached
    _, out = attn.attn(
        q.view(-1, 16, 128),
        k.view(-1, 1, 128),
        v.view(-1, 1, 128),
        batch,
        idx_q=iq.reshape(-1, 1, 128),
        idx_k=ik.reshape(-1, 1, 128),
        idx_v=None,
        save_kv_cache=save,
        out_quant=out_quant,
    )
    return out if x is None else attn.o_proj(out)[0]


def _rows(x):
    return (x[0] if isinstance(x, tuple) else x).shape[0]


def _layer(layer, x, positions, batch, capture, pre_normalized, capture_next):
    if not pre_normalized:
        x = layer.attn_boundary.prepare(
            x, batch, capture_gathered=capture, quant_format=""
        )
    if _rows(x):
        x = attention(layer.self_attn, x, positions, batch)
    x = layer.attn_boundary.finish(x, batch)
    x = layer.ffn_boundary.prepare(x, batch)

    fused = getattr(layer, "_m31_ffn_norm", None)
    if fused is not None:
        result = fused(layer, x, batch, owned_residual=not capture_next)
        if result is not None:
            output, residual = result
            batch.residual_stream.write(residual)
            return output, True

    with layer.ffn_boundary.exit(batch) as exit_ffn:
        if _rows(x):
            if layer.is_layer_sparse:
                if get_forward().defer_moe_finalize or x.dtype != torch.bfloat16:
                    raise ValueError(
                        "MiniMax MXFP4 MoE requires BF16 and immediate finalization"
                    )
                x = layer.mlp._mxfp4_moe(x.contiguous())
            else:
                x = layer.mlp(x, forward_batch=batch)
    return exit_ffn.finish(x), False


def embedding(model, ids):
    layer = model.get_input_embeddings()
    gather = getattr(layer, "_m31_vocab_gather", None)
    if (
        gather is not None
        and ids.is_cuda
        and ids.numel()
        and ids.dtype in (torch.int32, torch.int64)
    ):
        return gather(ids.reshape(-1).contiguous()).view(
            *ids.shape, layer.embedding_dim
        )
    return layer(ids)


def body(model, ids, positions, batch, embeds):
    """Run the target layers, retaining the worker-selected residuals for DSpark."""
    gathered = qkv.gather_input(model, ids, batch) if embeds is None else None
    residual_batch.start(batch)
    if gathered is None:
        x = embedding(model, ids) if embeds is None else embeds
        cuts = model._m31_sp.lanes(batch, x)
        if cuts:
            try:
                return model._m31_sp.run(model, x, positions, batch, cuts)
            finally:
                residual_batch.clear(batch)
    else:
        x, residual = gathered
        batch.residual_stream.write(residual)

    aux = AuxHiddenStateList()
    taps = model.layers_to_capture
    fused = gathered is not None
    for i, layer in enumerate(model.layers):
        x, fused = _layer(
            layer, x, positions, batch, aux if i in taps else None, fused, i + 1 in taps
        )
        if fused and i + 1 in taps:
            # The next layer reads normalized input and skips its boundary.
            aux.capture(batch.residual_stream.residual, owned=True)
    if fused:
        residual_batch.clear(batch)
    else:
        x = residual_batch.final_norm(
            x,
            batch,
            model.norm,
            finalize_norm=model.finalize_norm,
            capture=aux.capture if model.end_layer in taps else None,
            skip_empty=True,
        )
    return (x, aux) if aux else x
