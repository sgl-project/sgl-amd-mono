# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vorapolsiloai/vllm at b55d7c2617 (Apache-2.0), which extends
# vllm-project/vllm#64534:
# vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/op.py
# ruff: noqa: E501
# Copyright (c) 2025 FlyDSL Project Contributors

"""Host wrapper for the ML4 indexed decode MonoKernel."""

from __future__ import annotations

from dataclasses import replace

import torch

from sgl_amd_mono.mistral_large4.gfx950.mono.common.weights.layer import (
    LayerWeights,
    prepare_mxfp4_expert_storage,
)
from sgl_amd_mono.mistral_large4.gfx950.mono.common.weights.packing import (
    pack_bf16,
    pack_layer_weights,
    pack_mxfp4,
    pack_mxfp4_scale_tiles,
    pack_ptpc_fp8,
)

from .geometry_config import (
    AttentionWeight,
    MoeMode,
    Mxfp4ScaleLayout,
    Mxfp4WeightLayout,
    RouterWeightLayout,
)
from .kernel import build_ml4_monokernel
from .layout import (
    PARAM_TABLE_SLOTS,
)

# what runner.py and weights.py use (Ml4MonoKernel, vLLM's runner around these, is not vendored)
__all__ = ["build_ml4_monokernel", "param_table", "prepare_ml4_weights"]


def prepare_ml4_weights(
    W: LayerWeights, attention_weight: AttentionWeight | str
) -> dict[str, torch.Tensor]:
    """Pack one layer once for every graph bucket using it."""
    t = W.t
    expert_mxfp4 = t["w_ug"].dtype is torch.uint8
    moe_mode = MoeMode.A16W4 if expert_mxfp4 else MoeMode.W8A8
    profile = replace(W.config, attention_weight=AttentionWeight(attention_weight))
    if profile.attention_weight is AttentionWeight.FP8_PTPC:
        attention = {
            "w_qkv_a": t["w_qkv_a"],
            "w_q_b": t["w_q_b"],
            "w_uk": pack_ptpc_fp8(t["w_uk"]),
            "w_uv": pack_ptpc_fp8(t["w_uv"]),
            "w_o": t["w_o"],
        }
    else:
        attention = pack_layer_weights(t, moe_mode, profile, attention_only=True)
    atom_experts = (
        expert_mxfp4
        and W.mxfp4_weight_layout is Mxfp4WeightLayout.ATOM
        and W.mxfp4_scale_layout is Mxfp4ScaleLayout.ATOM
    )
    if (
        W.mxfp4_weight_layout is Mxfp4WeightLayout.ATOM
        or W.mxfp4_scale_layout is Mxfp4ScaleLayout.ATOM
    ) and not atom_experts:
        raise ValueError(
            "ATOM expert storage requires MXFP4 values and scales together"
        )
    if atom_experts:
        packed = attention
        packed["w_r"] = pack_bf16(t["w_r"])
        packed.update(
            dict(
                zip(
                    ("w_ug", "s_ug", "w_dn", "s_dn"),
                    prepare_mxfp4_expert_storage(W, canonical=False),
                )
            )
        )
        return packed
    if profile.attention_weight is AttentionWeight.FP8_PTPC:
        raise ValueError("PTPC attention currently requires ATOM expert storage")
    packed = pack_layer_weights(
        t,
        moe_mode,
        profile,
        mxfp4_weight_layout=Mxfp4WeightLayout.NATIVE,
        mxfp4_scale_layout=Mxfp4ScaleLayout.NATIVE,
        router_weight_layout=RouterWeightLayout.NATIVE,
        attention_only=expert_mxfp4,
    )
    if expert_mxfp4:
        packed["w_r"] = pack_bf16(t["w_r"])
        for weight, scale in (("w_ug", "s_ug"), ("w_dn", "s_dn")):
            q, scales = t[weight], t[scale]
            if weight == "w_ug":
                # Preserve the native-storage optimization: eight gate/up row
                # pairs form one contiguous MFMA tile at either TP geometry.
                def pair_rows(value):
                    experts, rows, cols = value.shape
                    return (
                        value.reshape(experts, 2, W.config.inter // 8, 8, cols)
                        .permute(0, 2, 1, 3, 4)
                        .reshape(experts, rows, cols)
                    )

                q, scales = pair_rows(q), pair_rows(scales)
            packed[weight] = pack_mxfp4(q)
            packed[scale] = pack_mxfp4_scale_tiles(scales)
    return packed


INDEX_PARAM_NAMES = (
    "w_index_k",
    "s_index_k",
    "w_index_w",
    "w_index_q",
    "s_index_q",
    "g_index_k",
    "b_index_k",
)
SHARED_EXPERT_NAMES = ("w_ug_sh", "s_ug_sh", "w_dn_sh", "s_dn_sh")


def param_table(
    tensors: dict[str, torch.Tensor], with_indexer: bool, separate_shared: bool
) -> list[int]:
    """The int64 pointer table a launch takes in its timeline argument (layout.PARAM_TABLE_SLOTS)."""
    table = [
        tensors[n].data_ptr() if with_indexer else 0 for n in INDEX_PARAM_NAMES
    ] + [0]
    table += [
        tensors[n].data_ptr() if separate_shared else 0 for n in SHARED_EXPERT_NAMES
    ]
    assert len(table) == PARAM_TABLE_SLOTS
    return table
