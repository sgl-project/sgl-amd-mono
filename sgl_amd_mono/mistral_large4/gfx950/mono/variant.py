# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vorapolsiloai/vllm at b55d7c2617 (Apache-2.0), which extends
# vllm-project/vllm#64534:
# vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/variant.py
# ruff: noqa: E501
# Compile-time layer variant; mono/variants.py loads this package once per variant with its own copy of this module.
NOPE_LAYER = False  # ML4 NoPE layers (i % 4 == 3): q is 128 nope dims, zero rope key, no indexer RoPE
KV_SHARE = False  # ML4 KV-sharing layers (39, 43, ..., 71): read layer 35's latent cache, never write it
