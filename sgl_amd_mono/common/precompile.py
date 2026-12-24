# SPDX-License-Identifier: Apache-2.0
"""Compile FlyDSL launches ahead of their first call, without running them."""

import hashlib
import inspect
import logging
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

WORKERS = 16
TIMEOUT_S = 1800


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


def compile_parallel(build, keys, sources: str) -> None:
    """Compile ``build(key)`` of every key into FlyDSL's disk cache
    (``FLYDSL_RUNTIME_CACHE_DIR``) in up to ``WORKERS`` processes; the first call of
    each launch then loads it. ``sources`` is the kernel's source digest. Keys compiled
    before leave a stamp in the cache and are skipped. A failure is logged, and the
    launches compile at their first call."""
    import flydsl

    def stamp(key) -> Path:
        name = repr((build.__qualname__, key, sources, flydsl.__version__))
        digest = hashlib.sha256(name.encode()).hexdigest()
        return Path(os.environ["FLYDSL_RUNTIME_CACHE_DIR"]) / f"precompiled-{digest}"

    keys = [k for k in dict.fromkeys(keys) if not stamp(k).exists()]
    if len(keys) < 2:
        return
    start = time.perf_counter()
    # A fresh interpreter: SGLang's scheduler process may not fork (it runs on the GPU).
    try:
        subprocess.run(
            [sys.executable, "-m", __name__],
            input=pickle.dumps((build, keys, torch.cuda.current_device())),
            check=True,
            timeout=TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning("compiling %d launches in parallel failed: %s", len(keys), e)
        return
    for k in keys:
        stamp(k).touch()
    logger.info(
        "compiled %d launches in parallel in %.0f s",
        len(keys),
        time.perf_counter() - start,
    )


def _compile(build, key, device: int) -> None:
    torch.cuda.set_device(device)
    compile_only(build(key))


def _main() -> None:
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    from multiprocessing import get_context

    build, keys, device = pickle.load(sys.stdin.buffer)
    workers = min(WORKERS, len(keys))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(partial(_compile, build, device=device), keys))


if __name__ == "__main__":
    _main()
