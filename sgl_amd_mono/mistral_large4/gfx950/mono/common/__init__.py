# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vorapolsiloai/vllm at b55d7c2617 (Apache-2.0), which extends
# vllm-project/vllm#64534:
# vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/__init__.py
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.
"""Mono decode: a model's decode step as one persistent kernel per layer, with the
tensor-parallel reductions inside the kernel.

This package holds what every mono model shares -- the mechanisms: `runtime`
(host: the unsupported-configuration error, peer memory), `plan` (plain Python: the execution model and
its tiles), `weights` (the layer's packed weights) and `device` (traced inside
kernels: wave / math primitives). The kernels, their layouts and schedules stay in the model's own
`mono` package. It imports no model and holds no model constant.
"""
