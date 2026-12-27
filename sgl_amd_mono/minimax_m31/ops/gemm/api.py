# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 GEMM operators."""

from importlib import import_module

from . import linear

__all__ = [
    "concat",
    "draft_head",
    "gate_up",
    "linear",
    "lm_head",
    "lm_head_host",
    "vocab_project",
]

# API 2 exposes the BF16 head's weight layout and its warm-up under two names.
_ALIASES = {"lm_head_host": "lm_head"}


def __getattr__(name):
    # A linear-only caller loads no vocabulary, draft or concatenation kernels.
    if name not in __all__:
        raise AttributeError(name)
    module = import_module(f".{_ALIASES.get(name, name)}", __package__)
    globals()[name] = module
    return module
