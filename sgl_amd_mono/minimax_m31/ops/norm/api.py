# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 local normalization and activation operations."""

from ..activation import swiglu_oai_i3072 as swiglu
from . import gemma_add_rmsnorm_h6144 as residual_norm
from . import gemma_rmsnorm_bf16_h6144 as rmsnorm

__all__ = ["residual_norm", "rmsnorm", "swiglu"]
