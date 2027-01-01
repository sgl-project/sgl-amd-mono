# SPDX-License-Identifier: Apache-2.0
"""Tier 3 structural smoke test for GLM-5.3 on ``torch.device('meta')``: the layer
seams ``glm53/gfx942/weights.py`` reads from SGLang's model."""

from __future__ import annotations

from test_glm53_meta_structure import _build_meta_glm53


def test_real_glm53_meta_model_exposes_gfx942_weight_seams() -> None:
    from sgl_amd_mono.glm53.gfx942.weights import is_dense, unshuffled_projections

    cfg, model = _build_meta_glm53()
    for layer_id, layer in enumerate(model.model.layers):
        unshuffled = set(unshuffled_projections(layer))
        assert {"fused_qkv_a_proj_with_mqa", "q_b_proj", "o_proj"} <= unshuffled
        if layer_id < cfg.first_k_dense_replace:
            assert is_dense(layer) is True
            assert {"mlp.gate_up_proj", "mlp.down_proj"} <= unshuffled
        else:
            assert is_dense(layer) is False
