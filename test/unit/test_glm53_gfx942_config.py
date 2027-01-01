# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 on gfx942: the shapes and constants the kernels build in
(``gfx942/config.py``) are the checkpoint's (``glm53.config.HF_CONFIG``, which the
spec holds a served config to), at the TP size the profile is written for; and the
two that no config field carries are the FP8 checkpoint's and the index cache
writer's."""

from sgl_amd_mono.glm53.config import HF_CONFIG as HF
from sgl_amd_mono.glm53.gfx942 import config as C


def test_the_profile_is_the_checkpoints_at_tp8():
    assert C.GLM5_REFERENCE_TP == 8
    assert C.HIDDEN == HF["hidden_size"]
    assert (C.Q_LORA, C.KV_LORA) == (HF["q_lora_rank"], HF["kv_lora_rank"])
    assert (C.NOPE_DIM, C.PE_DIM) == (HF["qk_nope_head_dim"], HF["qk_rope_head_dim"])
    assert C.V_DIM == HF["v_head_dim"]
    assert C.GLM5_GLOBAL_HEADS == HF["num_attention_heads"]
    assert C.GLM5_GLOBAL_INTER == HF["moe_intermediate_size"]
    assert C.N_EXPERTS == HF["n_routed_experts"]
    assert C.TOP_K == HF["num_experts_per_tok"]


def test_what_the_kernels_derive_from_it():
    # the fused A projection's rows: q_a, kv_a and the rope rows
    rows = HF["q_lora_rank"] + HF["kv_lora_rank"] + HF["qk_rope_head_dim"]
    assert C.QKV_A_ROWS == rows == 2624
    # SGLang fuses the shared expert behind the routed ones: its id, and its slot
    assert C.SHARED_EXPERT == HF["n_routed_experts"]
    assert C.MOE_SLOTS == HF["n_shared_experts"] + HF["num_experts_per_tok"]
    head_dim = HF["qk_nope_head_dim"] + HF["qk_rope_head_dim"]
    assert C.SOFTMAX_SCALE == head_dim**-0.5
    assert C.ROUTE_SCALE == HF["routed_scaling_factor"]
    assert C.EPS == HF["rms_norm_eps"]


def test_the_constants_no_config_field_carries():
    # the FP8 checkpoint's block scales are 128 x 128; an index key is cached over
    # FNUZ's largest value, as SGLang's writer caches it
    assert C.SCALE_BM == 128
    assert C.INDEX_KEY_MAX == 240.0
