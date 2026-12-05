# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vorapolsiloai/vllm at b55d7c2617 (Apache-2.0), which extends
# vllm-project/vllm#64534:
# vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/common/runtime/__init__.py
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.
"""Host-side mechanisms of a mono runner, one module each (imported directly, so
the ones without an AITER dependency load without it): `consensus` (the
`MonoUnsupported` error), `peer_memory` (symmetric peer buffers) and `hip_ipc` (the HIP IPC
calls under them)."""
