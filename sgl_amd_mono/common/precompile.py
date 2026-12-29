# SPDX-License-Identifier: Apache-2.0
"""Compile a FlyDSL launch ahead of its first call, without running it."""

import contextlib
import inspect
import os

import torch


@contextlib.contextmanager
def compile_only_mode(enabled: bool):
    """FlyDSL's compile-without-launch switch, which it reads at every call. The
    compile_only=True keyword of flyc.compile needs FlyDSL >= 0.5.1, newer than the
    one in SGLang's ROCm image."""
    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1" if enabled else "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("COMPILE_ONLY", None)
        else:
            os.environ["COMPILE_ONLY"] = old


def compile_only(launch) -> None:
    """Compile a launch for this process without running it (FlyDSL's compile-only
    mode, for the one call); the first real call then only loads the code."""
    names = [n for n in inspect.signature(launch.func).parameters if n != "stream"]
    with compile_only_mode(True):
        launch(*([0] * len(names)), stream=torch.cuda.current_stream())
