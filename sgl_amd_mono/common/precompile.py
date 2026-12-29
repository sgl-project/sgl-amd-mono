# SPDX-License-Identifier: Apache-2.0
"""Compile FlyDSL launches ahead of their first call, without running them."""

import hashlib
import inspect
import logging
import os
import pickle
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

WORKERS = 16
TIMEOUT_S = 600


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
    try:
        # a fresh interpreter: the server's process holds the GPU and cannot fork
        subprocess.run(
            [sys.executable, "-m", __name__],
            input=pickle.dumps((build, keys, torch.cuda.current_device(), os.getpid())),
            check=True,
            start_new_session=True,  # the group _stop_group kills
        )
        for k in keys:
            stamp(k).touch()
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning("compiling %d launches in parallel failed: %s", len(keys), e)
        return
    logger.info(
        "compiled %d launches in parallel in %.0f s",
        len(keys),
        time.perf_counter() - start,
    )


def _stop_group(parent: int, timeout: float) -> None:
    """Kill this process group once ``parent`` is gone or after ``timeout`` seconds: a
    worker left over would hold GPU memory and FlyDSL's lock on its kernel."""
    end = time.monotonic() + timeout
    while os.getppid() == parent and time.monotonic() < end:
        time.sleep(0.5)
    os.killpg(0, signal.SIGKILL)


def _compile(build, key, device: int) -> None:
    llvm_dir = os.environ.get("SGLANG_AMD_MONO_ROCM_LLVM")
    if llvm_dir:  # as register_specs does in the server
        from sgl_amd_mono.common import rocm_codegen

        rocm_codegen.install(llvm_dir)
    torch.cuda.set_device(device)
    compile_only(build(key))


def _main() -> None:
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    from multiprocessing import get_context
    from threading import Thread

    build, keys, device, server = pickle.load(sys.stdin.buffer)
    Thread(target=_stop_group, args=(server, TIMEOUT_S), daemon=True).start()
    workers = min(WORKERS, len(keys))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(partial(_compile, build, device=device), keys))


if __name__ == "__main__":
    _main()
