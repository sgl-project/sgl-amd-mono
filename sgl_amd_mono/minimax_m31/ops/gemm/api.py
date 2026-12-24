# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 local GEMM operations."""

from . import bf16_n50016_k6144 as lm_head
from . import gateup_swiglu_n6144_k6144_i3072 as gate_up
from . import mxfp8_n50016_k6144 as draft_head
from .bf16_n50016_k6144 import host as lm_head_host
from .common import gemm as linear
from .concat_n1536_k30720 import host as concat
from .n200064_k256 import host as vocab_project

__all__ = [
    "concat",
    "draft_head",
    "gate_up",
    "linear",
    "lm_head",
    "lm_head_host",
    "vocab_project",
]
