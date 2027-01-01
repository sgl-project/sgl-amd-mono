# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vorapolsiloai/vllm at b55d7c2617 (Apache-2.0), which extends
# vllm-project/vllm#64534:
# vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/runtime/consensus.py
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.
"""The error the kernel package raises for a model or runtime configuration it does not
serve. (vLLM's file also holds its runner's TP agreements; the runner here,
``mistral_large4/runner.py``, agrees across ranks itself.)"""


class MonoUnsupported(Exception):
    """The loaded model or runtime configuration is outside what mono serves."""
