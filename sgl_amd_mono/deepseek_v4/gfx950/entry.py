# SPDX-License-Identifier: Apache-2.0
"""The one entry of DeepSeek-V4-Pro's layer kernels.

``build_layer(key)`` builds the stage launches of one decoder layer for a step shape,
from the span template (``span/``). Every field of ``LayerKey`` is a compile-time
constant of the build; ``batch`` (the requests a step decodes) x ``tokens`` is its
row count.

The stage launches exist for one request a step (``BATCHES``): ``tokens`` rows (7
under DSpark), tuned for latency: the rows share one request's context and ride one
MFMA pass. A verify step's span launches, of one request or of two, are built from
the same template for the step's row count (``layer_launch.host_build``,
``span/layer_host.py``); the template's modules build on the stage helpers under
``stages/``.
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

    batch: int  # requests a step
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


def build_layer(key: LayerKey | dict):
    """The layer's stage launches for ``key``, from the span template."""
    if isinstance(key, dict):
        key = LayerKey(**key)
    template = importlib.import_module(f"{__package__}.span")
    return template.build(key)
