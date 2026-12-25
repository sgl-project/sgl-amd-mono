# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 local normalization and activation operations."""

import sys

from . import norm_add as add_rmsnorm
from . import norm_rms as rmsnorm
from . import norm_swiglu as swiglu

__all__ = ["add_rmsnorm", "residual_norm", "rmsnorm", "swiglu"]

api = residual_norm = sys.modules[__name__]
