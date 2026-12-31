# SPDX-License-Identifier: Apache-2.0
"""Shared runtime and device primitives for AMD Instinct monokernels (RFC #43949).

Host utilities cover target detection (``arch``), writable FlyDSL cache setup
(``cache``), shared debug/test hooks (``hooks``), precompilation (``precompile``),
symmetric HIP peer memory (``peer``), HIP C++ extensions (``hip_ext``), ROCr code
addresses (``code_addr``), static SGLang config views (``sglang_types``), and
grid/layout planning (``plan``). Device primitives cover wave/buffer ops
(``ops``), FP8/MX arithmetic (``mx``), epoch counters (``epoch``), tagged
mailboxes (``sync``), fail-stop wait guards (``guard``), and timeline/SQTT
instrumentation (``stamps``).

Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6 (MIT License,
Copyright (C) 2026, Advanced Micro Devices, Inc.) by way of vLLM's DeepSeek-V4.1
mono decode; each file names its origin.
"""
