# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vorapolsiloai/vllm at b55d7c2617 (Apache-2.0), which extends
# vllm-project/vllm#64534:
# vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/device/__init__.py
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.
"""Device-side mechanisms every mono kernel shares: `ops` (wave / math / packing
primitives)."""
