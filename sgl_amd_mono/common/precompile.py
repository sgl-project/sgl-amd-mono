# SPDX-License-Identifier: Apache-2.0
"""Pre-compile and dispatch FlyDSL launches via FlyDSL >= 0.6.0's native APIs.

Each launcher's cached ``CompiledFunction`` belongs to one GPU device
(https://github.com/ROCm/FlyDSL/issues/1536): build a separate launcher per GPU
or run one rank per process.
"""

from __future__ import annotations

import functools
import inspect
import re
from typing import Any

_COMPILED_ATTR = "_mono_compiled"
_COMPILED_DEVICE_ATTR = "_mono_compiled_device"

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


def _unwrap(launch: Any) -> Any:
    return getattr(launch, "launch", launch)


def _current_device() -> int | None:
    try:
        import torch

        if not torch.cuda.is_initialized():
            return None
        return int(torch.cuda.current_device())
    except (ImportError, RuntimeError):
        return None


def _is_compile_only() -> bool:
    from flydsl.utils import env

    return bool(env.compile.compile_only)


@functools.cache
def _require_compile_only_api(compile_fn: Any) -> None:
    if "compile_only" not in inspect.signature(compile_fn).parameters:
        raise RuntimeError(
            "sgl_amd_mono requires FlyDSL >= 0.6.0 with native "
            "flyc.compile(..., compile_only=True); upgrade the FlyDSL image or wheel."
        )


def _check_device_owner(target: Any) -> None:
    dev = _current_device()
    home = getattr(target, _COMPILED_DEVICE_ATTR, None)
    if home is not None and dev is not None and dev != home:
        name = getattr(target, "__name__", type(target).__name__)
        raise RuntimeError(
            f"{name} was compiled for cuda:{home} and cannot run on cuda:{dev} "
            "(ROCm/FlyDSL#1536); build a separate launcher per GPU or run one rank per process."
        )
    if home is None and dev is not None:
        setattr(target, _COMPILED_DEVICE_ATTR, dev)


def compile_only(launch: Any) -> Any:
    """Compile a FlyDSL launch for this process without running it.

    Uses FlyDSL >= 0.6.0's native ``flyc.compile(..., compile_only=True)``
    (thread-safe, no ``COMPILE_ONLY`` env mutation), caches the returned
    ``CompiledFunction`` on the launch for ``run_compiled``, and binds the
    active GPU device as the launcher's owner.
    """
    import flydsl.compiler as flyc
    from flydsl.expr.typing import Stream

    _require_compile_only_api(flyc.compile)
    target = _unwrap(launch)
    _check_device_owner(target)
    params = inspect.signature(target.func).parameters
    names = [n for n in params if n != "stream"]
    kwargs: dict[str, Any] = {"stream": Stream(None)} if "stream" in params else {}
    compiled = flyc.compile(
        target,
        *([0] * len(names)),
        compile_only=True,
        **kwargs,
    )
    setattr(target, _COMPILED_ATTR, compiled)
    return compiled


def run_compiled(launch: Any, *args: Any) -> Any:
    """Dispatch a FlyDSL launch through its cached ``CompiledFunction``.

    Reuses the ``CompiledFunction`` built by ``compile_only`` (skipping Python
    retracing even on the first real call) or compiles once on first use via
    ``flyc.compile(..., compile_only=True)``. Honors ``COMPILE_ONLY=1`` without
    executing the cached callable (for cold, precompiled, and warm launchers)
    and rejects cross-GPU reuse in the same process (ROCm/FlyDSL#1536).
    """
    target = _unwrap(launch)
    _check_device_owner(target)
    compiled = getattr(target, _COMPILED_ATTR, None)
    if compiled is None:
        import flydsl.compiler as flyc

        _require_compile_only_api(flyc.compile)
        compiled = flyc.compile(target, *args, compile_only=True)
        setattr(target, _COMPILED_ATTR, compiled)
    if _is_compile_only():
        return None
    return compiled(*args)
