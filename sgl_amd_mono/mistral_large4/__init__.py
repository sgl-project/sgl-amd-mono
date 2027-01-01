# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 4's decode monokernel: every MoE decoder layer (1 to 71) of a decode
step of 1, 2 or 4 rows as one persistent launch (``spec``, ``runner``, ``weights``).

The kernels (``gfx950/``) are vLLM's Mistral Large 4 specialized decode
(vllm-project/vllm#64534) with the fused indexer, local top-k, expert-down and TP8
commits of Vorapol (GitHub vorapolsiloai; vorapolsiloai/vllm at b55d7c2617), vendored
with the import prefix changed and a build key added (``gfx950/sources.py``)."""
