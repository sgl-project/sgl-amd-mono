# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash monokernels (RFC #43949): the spec and its SGLang glue in
``spec``, and the kernel and host runner of each ISA in its directory: ``gfx950``
(MI355X) and ``gfx942`` (MI300X). A process runs one of them, picked once in
``target`` (``ISA``).

Adapted from vLLM's GLM-5.3-Flash MonoKernel decode (vllm-project/vllm at
ca328e297b, Apache-2.0), whose kernel comes from ROCm/aiter#6173 at c39b56c36
(Apache-2.0, Copyright (c) 2025 FlyDSL Project Contributors); each file names its
origin.
"""
