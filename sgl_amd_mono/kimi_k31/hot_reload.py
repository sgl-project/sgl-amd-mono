# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 wide launches for SGLang's opt-in forward_hot_reload plugin.

Prepare a trusted copy of gfx950/layer.py or gfx950/dsa_post.py as a single
candidate. Only the builder changes. The installed host code, imported helpers,
weights and buffer layouts stay fixed.

With the plugin enabled in a trusted, idle engine using eager prefill, run
``python -m sgl_amd_mono.kimi_k31.hot_reload path/to/layer.py new.py``
on an edited copy, then call ``hot_reload_forward(engine, "new.py")`` and
``restore_forward(engine)`` from sglang_forward_hot_reload. Check each rank for
the builder selection log. A narrow-only run never reaches these builders.
Changes to imported helpers, the launch ABI or memory layout need a restart.
"""

import contextvars
import functools
import hashlib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)
_CANDIDATE = contextvars.ContextVar("kimi_k31_candidate", default=None)
_BUILDERS = {"layer": "kda_layer", "dsa_post": "dsa_post"}


def select_builder(original):
    """Use the candidate only while its forward runs, including graph capture."""
    candidate = _CANDIDATE.get()
    if candidate is None or original is not candidate[0]:
        return original
    return candidate[1]


def candidate_forward(original, installed, replacement):
    if not callable(replacement) or replacement is installed:
        raise ValueError("expected a new wide launch builder")

    selected = False

    def checked(*args, **kwargs):
        nonlocal selected
        _, reference = installed(*args, **kwargs)
        launch, plan = replacement(*args, **kwargs)
        if plan.regions != reference.regions:
            raise ValueError("the candidate changes the live peer or scratch layout")
        if not selected:
            logger.info(
                "Kimi wide launch selected %s.%s",
                replacement.__module__,
                replacement.__name__,
            )
            selected = True
        return launch, plan

    @functools.wraps(original)
    def forward(*args, **kwargs):
        token = _CANDIDATE.set((installed, checked))
        try:
            return original(*args, **kwargs)
        finally:
            _CANDIDATE.reset(token)

    return forward


def snapshot(path: Path) -> str:
    """Package one edited builder for the plugin's SHA-checked Python loader."""
    builder = _BUILDERS.get(path.stem)
    if builder is None or path.suffix != ".py":
        raise ValueError("expected layer.py or dsa_post.py")
    source = path.read_text()
    marker = "SOURCES = kernel_sources(__name__)"
    if source.splitlines().count(marker) != 1 or source.count(marker) != 1:
        raise ValueError(f"expected one {marker!r}")
    # The plugin gives the file a temporary module name outside our package.
    # Key it by both the live builder's imported sources and the exact edit.
    digest = hashlib.sha256(source.encode()).hexdigest()
    header = (
        f"from sgl_amd_mono.kimi_k31.gfx950 import {path.stem} as _installed\n"
        f'SOURCES = _installed.SOURCES + "-{digest}"'
    )
    return (
        source.replace(marker, header)
        + f"""


def make_forward(original):
    from sgl_amd_mono.kimi_k31.hot_reload import candidate_forward

    return candidate_forward(original, _installed.{builder}, {builder})
"""
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    candidate = snapshot(args.source)
    with args.output.open("x") as out:
        out.write(candidate)
