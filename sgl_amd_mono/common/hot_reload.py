# SPDX-License-Identifier: Apache-2.0
"""Package a trusted builder edit for SGLang's forward_hot_reload plugin.

Run python -m sgl_amd_mono.common.hot_reload MODEL SOURCE OUTPUT on an
edited copy. With eager prefill and an idle engine, use hot_reload_forward
and restore_forward. Check the selection log on every rank for a covered
batch. Imported helpers, the launch ABI and buffer layouts must stay fixed.

Each participating model lists its builders in MODEL.hot_reload and supplies
a layout key for the second item of its (launch, plan) result. Select the
builder inside forward, before looking up the model's cached launch.
"""

import contextvars
import functools
import hashlib
import logging
from importlib import import_module
from pathlib import Path

logger = logging.getLogger(__name__)
_CANDIDATE = contextvars.ContextVar("mono_candidate", default=None)


def select_builder(original):
    """Use the candidate only while its forward runs, including graph capture."""
    candidate = _CANDIDATE.get()
    if candidate is None or original is not candidate[0]:
        return original
    return candidate[1]


def forward_revision():
    """An opaque identity for a live edit, without retaining its code on restore."""
    candidate = _CANDIDATE.get()
    return candidate[2] if candidate is not None else None


def candidate_forward(original, installed, replacement, *, layout):
    if not callable(installed) or not callable(replacement) or replacement is installed:
        raise ValueError("expected a new launch builder")

    selected = False

    def checked(*args, **kwargs):
        nonlocal selected
        _, reference = installed(*args, **kwargs)
        launch, plan = replacement(*args, **kwargs)
        if layout(plan) != layout(reference):
            raise ValueError("the candidate changes the live peer or scratch layout")
        if not selected:
            logger.info(
                "Monokernel selected %s.%s",
                replacement.__module__,
                replacement.__name__,
            )
            selected = True
        return launch, plan

    candidate = (installed, checked, object())

    @functools.wraps(original)
    def forward(*args, **kwargs):
        token = _CANDIDATE.set(candidate)
        try:
            return original(*args, **kwargs)
        finally:
            _CANDIDATE.reset(token)

    return forward


def snapshot(path: Path, model: str) -> str:
    """Build one candidate without importing GPU code on the packaging host."""
    if not model.isidentifier():
        raise ValueError("expected a model package name")
    package = f"sgl_amd_mono.{model}"
    adapter = import_module(f"{package}.hot_reload")
    target = adapter.BUILDERS.get(path.name)
    if target is None:
        raise ValueError(f"expected one of {', '.join(adapter.BUILDERS)}")
    module, builder = target
    source = path.read_text()
    marker = "SOURCES = kernel_sources(__name__)"
    if source.splitlines().count(marker) != 1 or source.count(marker) != 1:
        raise ValueError(f"expected one {marker!r}")
    # The loader assigns a temporary module name. Keep the live helpers' key
    # and give every edit a distinct compilation cache entry.
    digest = hashlib.sha256(source.encode()).hexdigest()
    parent, _, name = f"{package}.{module}".rpartition(".")
    header = (
        f"from {parent} import {name} as _installed\n"
        f'SOURCES = _installed.SOURCES + "-{digest}"'
    )
    return (
        source.replace(marker, header)
        + f"""


def make_forward(original):
    from sgl_amd_mono.common.hot_reload import candidate_forward
    from {package}.hot_reload import layout

    return candidate_forward(original, _installed.{builder}, {builder}, layout=layout)
"""
    )


def main(model=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    if model is None:
        parser.add_argument("model")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    candidate = snapshot(args.source, model or args.model)
    with args.output.open("x") as out:
        out.write(candidate)


if __name__ == "__main__":
    main()
