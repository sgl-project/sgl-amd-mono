# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 local normalization and activation operations."""

import sys

from . import add as add_rmsnorm
from . import rms as rmsnorm
from . import swiglu

__all__ = ["add_rmsnorm", "residual_norm", "rmsnorm", "swiglu"]

residual_norm = sys.modules[__name__]
