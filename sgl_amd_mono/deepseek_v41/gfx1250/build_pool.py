# SPDX-License-Identifier: Apache-2.0
"""The step's launchers compiled side by side, one child process each.

FlyDSL traces a launcher before it looks into its caches, seconds a width even when the
binary is on disk, and the kernels keep trace-time state in module globals, so one
process builds one launcher at a time. ``build_all`` gives each launcher to a child
(``python -m ...build_pool``, no device) that builds it with this process's deployment
values, compiles it (or finds it in FlyDSL's disk cache) and sends the artifact back;
``adopt`` makes it the launcher's compiled function without another trace.

A child reports the build's key (``step.build``: sources, deployment, every plan value).
A launcher whose child failed, or built under another key, is left out of the result: the
runner compiles it itself."""

from __future__ import annotations

import logging
import os
import pickle
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import overrides

logger = logging.getLogger(__name__)

CHILD_TIMEOUT_S = 900.0  # a cold compile of the widest launcher takes about a minute
REPO = str(Path(__file__).resolve().parents[3])
# A launch's arguments by type (``StepRunner._launch_args``, then the stream's default)
PLACEHOLDERS = (0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 0)


def deployment() -> dict:
    """The values the kernels of this process were imported with, as ``overrides``."""
    from .kernels import dims as D

    values = {n: v for n, v in vars(overrides).items() if n.isupper()}
    values.update(TP=D.TP, PAGE_SIZE=1 << D.WBLK_SH, SERVE_MAX_ROWS=D.SERVE_MAX_ROWS)
    return values


def child_env() -> dict:
    """This process's environment for a child without a device: what the device reported
    here is passed on, so that the child builds (and caches) for the same target."""
    from flydsl.compiler.backends import get_backend

    from sgl_amd_mono.common import arch

    path = [REPO, *(p for p in sys.path if p)]
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(dict.fromkeys(path)),
        "FLYDSL_GPU_ARCH": get_backend().target.arch,
        "SGLANG_AMD_MONO_ARCH": arch.ARCH,
        "SGLANG_AMD_MONO_BLOCKS": str(arch.BLOCKS),
        "HIP_VISIBLE_DEVICES": "",
        "CUDA_VISIBLE_DEVICES": "",
    }


def workers(tp: int) -> int:
    """Children at a time: this rank's share of the host's CPUs (every rank builds)."""
    return max(1, min(len(os.sched_getaffinity(0)), (os.cpu_count() or 1) // tp))


def _build_one(job: dict, env: dict):
    with tempfile.TemporaryDirectory(prefix="mono_step_build_") as tmp:
        out = Path(tmp) / "artifact"
        run = subprocess.run(
            [sys.executable, "-m", __name__, str(out)],
            input=pickle.dumps(job),
            capture_output=True,
            env=env,
            cwd=tmp,
            timeout=CHILD_TIMEOUT_S,
        )
        if run.returncode != 0:
            raise RuntimeError(run.stderr.decode(errors="replace")[-2000:])
        return pickle.loads(out.read_bytes())


def build_all(jobs: list[tuple[tuple, dict]], keys: list, tp: int) -> list:
    """Per ``(args, kwargs)`` of ``step.build``: its ``(cache key, artifact)``, or None
    where the caller has to compile it. ``keys``: this process's key of each build."""
    env, values = child_env(), deployment()

    def one(i: int):
        (args, kwargs), want = jobs[i], keys[i]
        try:
            key, *made = _build_one(
                {"overrides": values, "args": args, "kwargs": kwargs}, env
            )
            if key != want:
                raise RuntimeError("the child built under another key")
            return tuple(made)
        except Exception as err:
            logger.warning(
                "gfx1250 step: build %s %s in a child process failed, compiled here: %s: %s",
                args,
                kwargs.get("part"),
                type(err).__name__,
                err,
            )
            return None

    # the widest launchers take the longest: first
    order = sorted(range(len(jobs)), key=lambda i: -jobs[i][0][0])
    with ThreadPoolExecutor(min(len(jobs), workers(tp))) as pool:
        made = dict(zip(order, pool.map(one, order)))
    return [made[i] for i in range(len(jobs))]


def adopt(launch, args: tuple, cache_key: str, artifact):
    """``flyc.compile(launch, *args, compile_only=True)`` of a launcher whose artifact
    another process compiled: the same compiled function, no trace. FlyDSL has no public
    entry for it; these are the steps of ``JitFunction._compile_or_execute`` behind its
    cache lookup."""
    from flydsl.compiler.backends import get_backend

    _, args = launch._split_self(args)
    bound = launch._sig.bind(*args)
    bound.apply_defaults()
    launch._backend_target = get_backend().target
    launch._resolve_arguments(bound.arguments)
    launch._mem_cache[cache_key] = artifact
    launch._last_compiled = (cache_key, artifact)
    return launch._make_compiled_function(cache_key, bound, None)


def _child(out: str) -> None:
    job = pickle.loads(sys.stdin.buffer.read())
    for name, value in job["overrides"].items():
        setattr(overrides, name, value)
    import flydsl.compiler as flyc

    from .kernels import step

    launch, info = step.build(*job["args"], **job["kwargs"])
    flyc.compile(launch, *PLACEHOLDERS, compile_only=True)
    Path(out).write_bytes(pickle.dumps((info["KEY"], *launch._last_compiled)))


if __name__ == "__main__":
    _child(sys.argv[1])
