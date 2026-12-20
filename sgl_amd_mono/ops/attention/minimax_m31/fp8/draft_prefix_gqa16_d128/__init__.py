# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1 FP8 DSpark draft prefix attention Stage 1 (GQA16, D=128, gfx950)."""

from .gfx950 import _run_compiled, compile_stage1
from .host import VARIANTS, can_serve, draft_prefix_stage1
from .reference import reference_draft_prefix_stage1

__all__ = [
    "VARIANTS",
    "_run_compiled",
    "can_serve",
    "compile_stage1",
    "draft_prefix_stage1",
    "reference_draft_prefix_stage1",
]
