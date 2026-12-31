# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-27B dense model configuration constants."""

# The text config the kernels are compiled for
HF_CONFIG = dict(
    model_type="qwen3_5_text",
    hidden_size=5120,
    intermediate_size=17408,
    hidden_act="silu",
    linear_num_key_heads=16,
    linear_num_value_heads=48,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
)
