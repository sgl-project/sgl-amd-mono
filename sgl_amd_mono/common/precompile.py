# SPDX-License-Identifier: Apache-2.0
"""Pre-compile and dispatch FlyDSL launches via FlyDSL 0.6's native APIs."""

from __future__ import annotations

import inspect
from typing import Any

_COMPILED_ATTR = "_mono_compiled"


def _unwrap(launch: Any) -> Any:
    return getattr(launch, "launch", launch)


def compile_only(launch: Any) -> Any:
    """Compile a FlyDSL launch for this process without running it.

    Uses FlyDSL's native ``flyc.compile(..., compile_only=True)`` (thread-safe,
    no ``os.environ["COMPILE_ONLY"]`` mutation), caches the returned
    ``CompiledFunction`` on the launch for ``run_compiled``, and returns it.
    """
    import flydsl.compiler as flyc
    from flydsl.expr.typing import Stream

    target = _unwrap(launch)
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
    ``flyc.compile(..., compile_only=True)`` and then executes.
    """
    target = _unwrap(launch)
    compiled = getattr(target, _COMPILED_ATTR, None)
    if compiled is None:
        import flydsl.compiler as flyc

        compiled = flyc.compile(target, *args, compile_only=True)
        setattr(target, _COMPILED_ATTR, compiled)
    return compiled(*args)
