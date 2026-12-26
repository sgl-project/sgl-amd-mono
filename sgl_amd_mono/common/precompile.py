# SPDX-License-Identifier: Apache-2.0
"""Compile a FlyDSL launch ahead of its first call, without running it."""

import inspect
import os
import re

import torch

# What LLVM writes to stderr when it cannot build what a kernel asks for. It aborts the
# process on some of these ("LLVM ERROR") and fails the compile on others, but two it
# only prints, and FlyDSL up to 0.5.0 returns their code as if it were whole: an
# instruction the target lacks, dropped with whatever read its result ("requires target
# feature", v_permlane16_swap on gfx942), and a workgroup's LDS past the target's
# ("local memory (N) exceeds limit"). From FlyDSL 0.5.5 the MLIR bindings keep LLVM's
# errors to themselves and abort the process on them, with these words for all of them:
# "unhandled captured errors".
_LLVM_SAID = re.compile(
    r"^.*(?:\berror:|LLVM ERROR|requires target feature"
    r"|local memory \(\d+\) exceeds limit|unhandled captured errors).*$",
    re.MULTILINE,
)


def llvm_complaints(log: str) -> list[str]:
    """The lines of a compile's stderr ``log`` in which LLVM reports a failure. A
    compile is good only if there are none: read the log of a build made in a process
    of its own (a compile-only test, an offline build), where stderr can be kept."""
    return _LLVM_SAID.findall(log)


def compile_only(launch) -> None:
    """Compile a launch for this process without running it (FlyDSL's compile-only
    mode, for the one call); the first real call then only loads the code."""
    names = [n for n in inspect.signature(launch.func).parameters if n != "stream"]
    # FlyDSL's documented compile-without-launch switch: the compile_only=True keyword
    # of flyc.compile needs FlyDSL >= 0.5.1, newer than the one in SGLang's ROCm image.
    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        launch(*([0] * len(names)), stream=torch.cuda.current_stream())
    finally:
        if old is None:
            os.environ.pop("COMPILE_ONLY", None)
        else:
            os.environ["COMPILE_ONLY"] = old
