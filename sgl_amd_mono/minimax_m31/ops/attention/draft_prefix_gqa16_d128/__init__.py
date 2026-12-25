# SPDX-License-Identifier: Apache-2.0
"""GQA16 split-prefix attention and verification for the FP8 draft cache."""

from .host import (
    VARIANTS,
    can_serve,
    choose_splits,
    draft_prefix_stage1,
    draft_prefix_stage2,
)

__all__ = [
    "VARIANTS",
    "can_serve",
    "choose_splits",
    "draft_prefix_stage1",
    "draft_prefix_stage2",
]
