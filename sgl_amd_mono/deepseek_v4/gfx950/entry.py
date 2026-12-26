# SPDX-License-Identifier: Apache-2.0
"""The one entry of DeepSeek-V4-Pro's layer kernels.

``build_layer(key)`` builds the launches of one decoder layer for a step shape.
Every field of ``LayerKey`` is a compile-time constant of the build; ``batch``
(the requests a step decodes) selects the template:

- ``t1`` (batch 1): one request, ``tokens`` rows (7 under DSpark). Tuned for
  latency: the rows share one request's context and ride one MFMA pass.

This entry builds a layer's stage launches, which exist for one request a step
(``BATCHES``). A step of two requests has a template of its own, ``t2/``, built for
the span launches alone (``layer_launch.host_build``). A template is a directory of
its own; templates share the stage helpers under ``stages/`` and nothing else: each
owns its task split, LDS layout and stage order.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass

TP = 8
TOKENS = 7  # a DSpark verify step's rows a request (6 drafts + 1)
BATCHES = (1,)  # the requests a step the kernels are built for: one
STAGES = (
    "ffn_experts",
    "ffn_route",
    "ffn_reduce",
    "mhc_boundary",
    "attn_front",
    "attn_comp",
    "attn_core",
    "attn_back",
)


@dataclass(frozen=True)
class LayerKey:
    """A layer build's compile-time constants."""

    batch: int  # requests a step: selects the template
    tokens: int = TOKENS  # rows a request
    tp: int = TP
    hash_route: bool = False  # layers 0-2 route by the token id
    ratio: int = (
        0  # the attention's compress ratio (4: CSA, 128: HCA); 0: no attention stage
    )
    stages: tuple = ("ffn_experts",)

    def __post_init__(self):
        if self.batch not in BATCHES:
            raise ValueError(f"batch {self.batch}: this package builds {BATCHES}")
        if self.tp != TP:
            raise ValueError(f"TP{self.tp}: this package builds TP{TP}")
        unknown = set(self.stages) - set(STAGES)
        if unknown:
            raise ValueError(f"unknown stages {sorted(unknown)}")

    @property
    def rows(self) -> int:
        return self.batch * self.tokens


def template_of(batch: int) -> str:
    """The template a step of ``batch`` requests runs."""
    return {1: "t1"}[batch]


def build_layer(key: LayerKey | dict):
    """The layer's launches for ``key``, from the template its batch selects."""
    if isinstance(key, dict):
        key = LayerKey(**key)
    template = importlib.import_module(f"{__package__}.{template_of(key.batch)}")
    return template.build(key)
