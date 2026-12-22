# SPDX-License-Identifier: Apache-2.0
"""Compile FlyDSL launches in worker processes, off the serving process's critical path.

A monokernel build compiles one launch for each (width, variant) on its first call,
inside a loop whose launches wait on the peer ranks, so every compile is serial and
the GPU-side work between them is milliseconds. Compiling needs no GPU and no device
state: every launch argument of these launchers is an ``Int64`` address or an
``Int32``, and what a launch compiles to is decided by the arguments of its builder
(``kda_layer(b, cfg, ...)``). So a worker process can build the same launcher from the
same builder arguments, compile it (``flyc.compile(..., compile_only=True)``) and
export it (``export_to_c``); the serving process then loads the object
(``flyc.load_module``, a few ms, no tracing) and hands it to the launcher, which
``_run_compiled`` calls directly from then on.

Workers are plain subprocesses (``python -m sgl_amd_mono.common.prebuild``), not a
multiprocessing pool: a spawned multiprocessing child re-imports the server's main
module, and FlyDSL's tracing is not thread-safe, so threads are no option. Each
worker hides every GPU (``HIP_VISIBLE_DEVICES=``), takes the arch from
``FLYDSL_GPU_ARCH`` / ``SGLANG_AMD_MONO_ARCH`` and runs at a lower priority, so it
competes as little as it can with weight loading.

A job is ``(builder, kwargs)``: ``builder`` is ``"module:function"`` returning the
launcher (or a tuple whose first item is the launcher). Its name is a digest of the
builder, its arguments and the package's sources, so a job the serving process asks
for later under the same arguments finds the object a prediction already built; a
prediction that missed costs only worker time.

Workers per rank: 3/4 of the container's CPUs divided by this node's ranks, at most
what memory allows. A plan waits at most ``WAIT_TIMEOUT_S`` for its objects; what is
not built by then compiles in the serving process.

Environment (test hooks; serving sets neither):

- ``SGLANG_AMD_MONO_PREBUILD``: ``0`` compiles every launch in the serving process as
  before; ``1`` prebuilds where the spec does not by default (Kimi-K3).
- ``SGLANG_AMD_MONO_PREBUILD_DIR``: where objects go (default: a fresh directory under
  the system temp dir, removed when the pool closes; a persistent directory makes later
  starts load them). Objects live under a digest of everything that decides the code:
  the package's sources, the target (arch, resident grid, XNACK codegen) and the FlyDSL
  build. The FlyDSL build is identified by its installed files' paths, sizes and
  modification times, so reinstalling even the same FlyDSL version (a rebuilt image)
  starts a new, cold directory: safe, but a kept directory does not carry over to a
  rebuilt image. AITER's FlyDSL helpers, which the builders import, are hashed the
  same way.

Older FlyDSL (before ``flyc.load_module`` and ``compile(..., compile_only=True)``,
e.g. 0.5.0) cannot export and load: there a worker compiles into FlyDSL's own disk
cache (``_compile_only``), which the workers and the serving process share
(``FLYDSL_RUNTIME_CACHE_DIR``, which they inherit). The serving process then traces
each launch at its first call but skips LLVM. ``aot_supported()`` tells the two
apart; results of that mode carry ``warmed`` instead of ``path``.

Every failure leaves the launcher on the JIT path: a pool that does not start, a
build that raises, a worker that dies, a wait that times out, an object that does not
load. The launcher then compiles at its first call, as without prebuilding. Which
launchers load an object is agreed across the TP group (``agree_failed``), so every
rank compiles the same ones in place.
"""

from __future__ import annotations

import atexit
import fcntl
import hashlib
import importlib
import logging
import os
import pickle
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

ENV = "SGLANG_AMD_MONO_PREBUILD"
DIR_ENV = "SGLANG_AMD_MONO_PREBUILD_DIR"
# share of the container's CPUs the workers of all local ranks take together
CPU_SHARE = 0.75
# the longest a plan waits for its objects; what is not built by then compiles in place
WAIT_TIMEOUT_S = 1800.0
# measured peak RSS of a worker compiling a wide Kimi-K3.1 launch: about 1.2 GB
WORKER_BYTES = 1_600_000_000
# argument value for every launcher parameter at compile time: any non-zero value
# (all-zero arguments fold into code LLVM cannot select)
DUMMY_ARG = 4096
# the launcher parameter annotations a dummy value stands in for: values packed at run
# time, never baked into the code
RUNTIME_ARGS = ("Int32", "Int64")


def enabled(default: bool = True) -> bool:
    """Whether to prebuild: ``SGLANG_AMD_MONO_PREBUILD`` when set, else ``default``
    (the spec's choice)."""
    v = os.environ.get(ENV)
    return default if v is None else v == "1"


def aot_supported() -> bool:
    """Whether this FlyDSL exports objects a process can load (``flyc.load_module``,
    FlyDSL 0.5.1 and later): else the workers only warm FlyDSL's disk cache.

    TODO: drop the disk-cache path (FlyDSL 0.5.0) once SGLang's ROCm images build
    gfx942 / gfx950 with an AITER commit that pins FlyDSL 0.5.1 or later (AITER of
    2026-11-22 on; docker/rocm.Dockerfile's AITER_COMMIT_DEFAULT is 09497204a,
    FlyDSL 0.5.0, as of 2026-12-16)."""
    import flydsl.compiler as flyc

    return hasattr(flyc, "load_module")


def wait_timeout() -> float:
    return WAIT_TIMEOUT_S


def _say(msg: str) -> None:
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    if rank == 0:
        print(f"[mono prebuild r{rank} t={time.time():.1f}] {msg}", flush=True)


# ---------------------------------------------------------------- job identity
_SOURCES_DIGEST = None


# the environment variables that change the code a build compiles to, besides its
# arguments: the target and the codegen switches arch.py and FlyDSL read
_CODEGEN_ENV = (
    "SGLANG_AMD_MONO_ARCH",
    "SGLANG_AMD_MONO_BLOCKS",
    "SGLANG_AMD_MONO_NO_XCNT",
    "HSA_XNACK",
    "LLVM_GFX1250_ANY_XNACK_CODEGEN",
    "SGLANG_AMD_MONO_ROCM_LLVM",
    "SGLANG_AMD_MONO_ROCM_LLVM_OPT",
    "SGLANG_AMD_MONO_ROCM_LLVM_SCOPE",
    "FLYDSL_COMPILE_LLVM_DIR",
    "FLYDSL_GPU_ARCH",
    "FLYDSL_COMPILE_ARCH",
)


def _files_id(root: Path) -> str:
    """Every file under ``root`` (path, size, modification time)."""
    h = hashlib.sha1(usedforsecurity=False)
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            st = p.stat()
            h.update(f"{p.relative_to(root)}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def _flydsl_build_id() -> str:
    """The installed FlyDSL build: its version and every file of the package, so a
    development build under an unchanged version still names new objects."""
    import flydsl

    root = Path(flydsl.__file__).resolve().parent
    return f"{getattr(flydsl, '__version__', '?')}:{_files_id(root)}"


def _aiter_flydsl_id() -> str:
    """AITER's FlyDSL helpers (``aiter/ops/flydsl``), which the builders import, found
    without importing AITER."""
    import importlib.util

    spec = importlib.util.find_spec("aiter")
    if spec is None or not spec.submodule_search_locations:
        return "none"
    root = Path(list(spec.submodule_search_locations)[0]) / "ops" / "flydsl"
    return _files_id(root) if root.is_dir() else "none"


def _sources_digest() -> str:
    """Digest of everything a build's code depends on besides its arguments: this
    package's sources, the target the kernels are built for (arch, the resident
    grid ``BLOCKS`` that sizes their launch and their sync regions, XNACK codegen),
    the codegen environment and the FlyDSL build. Objects of another target or
    compiler never share a directory."""
    global _SOURCES_DIGEST
    if _SOURCES_DIGEST is None:
        from sgl_amd_mono.common import arch

        h = hashlib.sha1(usedforsecurity=False)
        h.update(f"arch={arch.ARCH} blocks={arch.BLOCKS} wave={arch.WAVE}".encode())
        h.update(f"no_xcnt={getattr(arch, 'NO_XCNT', None)}".encode())
        for k in _CODEGEN_ENV:
            h.update(f"{k}={os.environ.get(k)}".encode())
        h.update(_flydsl_build_id().encode())
        h.update(_aiter_flydsl_id().encode())
        root = Path(__file__).resolve().parents[1]
        for p in sorted(root.rglob("*.py")):
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
        _SOURCES_DIGEST = h.hexdigest()[:12]
    return _SOURCES_DIGEST


def job_name(builder: str, kwargs: dict) -> str:
    h = hashlib.sha1(usedforsecurity=False)
    h.update(_sources_digest().encode())
    h.update(builder.encode())
    h.update(repr(sorted(kwargs.items())).encode())
    return "mk" + h.hexdigest()[:24]


# ---------------------------------------------------------------- the worker side
def _read_frame(f):
    head = f.read(4)
    if len(head) < 4:
        return None
    (n,) = struct.unpack("<I", head)
    return pickle.loads(f.read(n))


def _write_frame(f, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    f.write(struct.pack("<I", len(data)) + data)
    f.flush()


def runtime_params(launch, what: str = "launcher") -> list:
    """The launcher's parameters but the stream, which must all be runtime
    ``Int32`` / ``Int64`` arguments: a ``Constexpr`` or type parameter would be baked
    into the object with the dummy value, so such a launcher is refused (it then
    compiles in place)."""
    import inspect

    params = [
        p for n, p in inspect.signature(launch.func).parameters.items() if n != "stream"
    ]
    bad = [
        p.name
        for p in params
        if getattr(p.annotation, "__name__", str(p.annotation)) not in RUNTIME_ARGS
    ]
    if bad:
        raise TypeError(
            f"{what}: parameters {bad} are not runtime Int32/Int64 arguments; "
            "this launcher compiles in place"
        )
    return [p.name for p in params]


def _build_one(job: dict, out_dir: str) -> dict:
    """Build one job into ``<out_dir>/<name>.o``. Other processes (the other ranks'
    workers, which share a persistent directory) may build the same name: a lock a
    name makes one of them build it, and the object appears under its name only
    when it is complete (exported under a temporary name, then renamed), so a
    process that finds ``<name>.o`` finds a whole object."""
    import flydsl.compiler as flyc

    t0 = time.time()
    name = job["name"]
    aot = aot_supported()
    path = os.path.join(out_dir, name + ".o")
    with open(os.path.join(out_dir, name + ".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if aot and os.path.exists(path):
            return dict(name=name, path=path, cached=True, done_at=time.time())
        module, _, attr = job["builder"].partition(":")
        fn = importlib.import_module(module)
        for part in attr.split("."):
            fn = getattr(fn, part)
        launch = fn(**job["kwargs"])
        if isinstance(launch, tuple):
            launch = launch[0]
        names = runtime_params(launch, job["builder"])
        args = [DUMMY_ARG] * len(names)
        t1 = time.time()
        if not aot:
            # FlyDSL's disk cache keeps the artifact; the serving process's first
            # call of this launcher traces it and finds the artifact there
            launch._compile_only(*args)
            t2 = time.time()
            return dict(
                name=name, warmed=True, build_s=t1 - t0, compile_s=t2 - t1, done_at=t2
            )
        cf = flyc.compile(launch, *args, compile_only=True)
        t2 = time.time()
        tmp = tempfile.mkdtemp(prefix=f".{name}.", dir=out_dir)
        try:
            cf.export_to_c(tmp, name, function_prefix=name)
            os.replace(
                os.path.join(tmp, name + ".h"), os.path.join(out_dir, name + ".h")
            )
            os.replace(os.path.join(tmp, name + ".o"), path)  # last: publishes it
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        t3 = time.time()
    return dict(
        name=name,
        path=path,
        build_s=t1 - t0,
        compile_s=t2 - t1,
        export_s=t3 - t2,
        done_at=t3,
    )


def _all_cpus() -> set:
    """The CPUs this container may use (its cgroup's cpuset, else every online CPU).
    Not this process's affinity: SGLang pins each rank to a few CPUs, and a worker
    would inherit its rank's pinning."""
    for path in (
        "/sys/fs/cgroup/cpuset.cpus.effective",
        "/sys/fs/cgroup/cpuset/cpuset.effective_cpus",
    ):
        try:
            text = open(path).read().strip()
        except OSError:
            continue
        cpus = set()
        for part in text.split(","):
            if "-" in part:
                lo, hi = part.split("-")
                cpus.update(range(int(lo), int(hi) + 1))
            elif part:
                cpus.add(int(part))
        if cpus:
            return cpus
    return set(range(os.cpu_count() or 1))


def worker_main(job_fd: int, result_fd: int, out_dir: str) -> None:
    """Build jobs read from ``job_fd`` until it closes; one result frame a job."""
    try:
        os.nice(10)
    except OSError:
        pass
    try:
        os.sched_setaffinity(0, _all_cpus())
    except (AttributeError, OSError):
        pass
    # the serving process routes this package's codegen through an external ROCm LLVM
    # when asked (sgl_amd_mono.register_specs); the workers must compile the same way
    llvm_dir = os.environ.get("SGLANG_AMD_MONO_ROCM_LLVM")
    if llvm_dir:
        from sgl_amd_mono.common import rocm_codegen

        rocm_codegen.install(llvm_dir)
    jobs = os.fdopen(job_fd, "rb")
    results = os.fdopen(result_fd, "wb")
    _write_frame(results, dict(ready=os.getpid(), at=time.time()))
    while True:
        job = _read_frame(jobs)
        if job is None:
            return
        try:
            res = _build_one(job, out_dir)
        except BaseException as e:  # noqa: BLE001 - report, keep serving
            import traceback

            res = dict(
                name=job["name"],
                error=f"{type(e).__name__}: {e}",
                trace=traceback.format_exc()[-3000:],
            )
        _write_frame(results, res)


# ---------------------------------------------------------------- the serving side
def local_ranks(tp_size: int) -> int:
    """Ranks on this node: the GPUs this process can see (each rank of a node sees the
    node's GPUs), at most the TP size. A TP group across nodes has fewer ranks a
    node than its size."""
    n = 0
    try:
        import torch

        n = torch.cuda.device_count()
    except Exception:  # noqa: BLE001
        pass
    v = os.environ.get("LOCAL_WORLD_SIZE")
    if v:
        n = int(v)
    return max(1, min(tp_size, n) if n else tp_size)


def _default_workers(local_ranks: int) -> int:
    # not this process's affinity: SGLang pins each rank to a few CPUs, and the
    # workers take every CPU of the host (_all_cpus)
    cpus = len(_all_cpus())
    n = max(1, int(cpus * CPU_SHARE) // max(1, local_ranks))
    try:
        with open("/proc/meminfo") as f:
            avail = next(
                int(line.split()[1]) * 1024
                for line in f
                if line.startswith("MemAvailable:")
            )
        # leave half of what is available to the server (pinned staging, page cache)
        n = min(n, max(1, int(avail * 0.5 / WORKER_BYTES) // max(1, local_ranks)))
    except (OSError, StopIteration):
        pass
    return n


class _Worker:
    def __init__(self, pool: Pool, idx: int):
        self.pool, self.idx = pool, idx
        job_r, self._job_w = os.pipe()
        self._res_r, res_w = os.pipe()
        env = dict(os.environ)
        env.update(pool.worker_env)
        log = open(os.path.join(pool.dir, f"worker{idx}.log"), "ab")
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "sgl_amd_mono.common.prebuild",
                str(job_r),
                str(res_w),
                pool.dir,
            ],
            pass_fds=(job_r, res_w),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            close_fds=True,
        )
        os.close(job_r)
        os.close(res_w)
        log.close()
        self.jobs = os.fdopen(self._job_w, "wb")
        self.results = os.fdopen(self._res_r, "rb")
        # started by the pool once its worker list exists (_worker_died reads it)
        self.thread = threading.Thread(
            target=self._run, name=f"mono-prebuild-{idx}", daemon=True
        )

    def _run(self):
        ready = _read_frame(self.results)
        if ready is None:
            self.pool._worker_died(self, "exited before it was ready")
            return
        self.pool._mark_ready(ready)
        while True:
            job = self.pool._next_job()
            if job is None:
                break
            try:
                _write_frame(self.jobs, job)
                res = _read_frame(self.results)
            except Exception as e:  # noqa: BLE001 - a pipe, a frame or a pickle
                res = None
                err = f"{type(e).__name__}: {e}"
            else:
                err = "exited"
            if res is None:
                self.pool._finish(
                    dict(name=job["name"], error=f"worker {self.idx} {err}")
                )
                self.pool._worker_died(self, err)
                return
            self.pool._finish(res)
        try:
            self.jobs.close()
        except OSError:
            pass


class Pool:
    """Workers building jobs in submission order; results by job name."""

    def __init__(self, workers: int, out_dir: str | None = None, tag: str = ""):
        base = os.environ.get(DIR_ENV)
        self.temporary = False
        if out_dir is None:
            if base:
                out_dir = os.path.join(base, _sources_digest())
                os.makedirs(out_dir, exist_ok=True)
            else:
                out_dir = tempfile.mkdtemp(prefix=f"mono_prebuild_{tag}_")
                self.temporary = True
        self.dir = out_dir
        self.aot = aot_supported()
        from sgl_amd_mono.common import arch

        self.worker_env = {
            "HIP_VISIBLE_DEVICES": "",
            "CUDA_VISIBLE_DEVICES": "",
            "FLYDSL_GPU_ARCH": arch.ARCH,
            "SGLANG_AMD_MONO_ARCH": arch.ARCH,
            "SGLANG_AMD_MONO_BLOCKS": str(arch.BLOCKS),
            "SGLANG_AMD_MONO_PREBUILD_WORKER": "1",
            # each worker is one process; no OpenMP / BLAS thread fan-out
            "OMP_NUM_THREADS": "1",
        }
        self._lock = threading.Condition()
        self._queue: list[dict] = []
        self._known: dict[str, dict] = {}  # name -> job
        self._results: dict[str, dict] = {}
        self._cancelled: set[str] = set()
        self._closed = False
        self.started_at = time.time()
        self.first_ready_at = None
        self.n_workers = workers
        self.workers = []
        try:
            for i in range(workers):
                self.workers.append(_Worker(self, i))
        except BaseException:
            self.terminate()
            raise
        for w in self.workers:
            w.thread.start()

    # -- called by worker threads
    def _mark_ready(self, ready):
        with self._lock:
            if self.first_ready_at is None:
                self.first_ready_at = time.time()

    def _next_job(self):
        with self._lock:
            while True:
                while self._queue:
                    job = self._queue.pop(0)
                    if job["name"] in self._cancelled:
                        self._results[job["name"]] = dict(
                            name=job["name"], error="cancelled"
                        )
                        self._lock.notify_all()
                        continue
                    job["started_at"] = time.time()
                    return job
                if self._closed:
                    return None
                self._lock.wait()

    def _finish(self, res):
        with self._lock:
            job = self._known.get(res["name"])
            if job is not None:
                res["started_at"] = job.get("started_at")
            self._results[res["name"]] = res
            self._lock.notify_all()

    def _worker_died(self, worker, why):
        logger.warning("mono prebuild: worker %d: %s", worker.idx, why)
        with self._lock:
            self.workers = [w for w in self.workers if w is not worker]
            if not self.workers:
                # nobody left to build the queue: every queued job fails over to the JIT path
                for job in self._queue:
                    self._results[job["name"]] = dict(
                        name=job["name"], error="no worker left"
                    )
                self._queue.clear()
            self._lock.notify_all()

    # -- called by the serving process
    def submit(self, builder: str, kwargs: dict, *, front: bool = False) -> str:
        name = job_name(builder, kwargs)
        with self._lock:
            self._cancelled.discard(name)
            if name in self._known:
                res = self._results.get(name)
                if res is not None and res.get("error") == "cancelled":
                    del self._results[name]
                else:
                    return name
            job = dict(
                name=name, builder=builder, kwargs=kwargs, submitted_at=time.time()
            )
            self._known[name] = job
            if self.aot and os.path.exists(os.path.join(self.dir, name + ".o")):
                self._results[name] = dict(
                    name=name, path=os.path.join(self.dir, name + ".o"), cached=True
                )
                return name
            if not self.workers:
                self._results[name] = dict(name=name, error="no worker left")
                return name
            if front:
                self._queue.insert(0, job)
            else:
                self._queue.append(job)
            self._lock.notify_all()
        return name

    def keep_only(self, names) -> int:
        """Drop queued jobs not in ``names`` (a prediction the exact plan does not
        need); returns how many were dropped."""
        keep = set(names)
        with self._lock:
            drop = [j for j in self._queue if j["name"] not in keep]
            self._queue = [j for j in self._queue if j["name"] in keep]
            for j in drop:
                self._results[j["name"]] = dict(name=j["name"], error="cancelled")
            self._lock.notify_all()
        return len(drop)

    def prioritize(self, names) -> None:
        """Move queued jobs in ``names`` to the front, in that order."""
        order = {n: i for i, n in enumerate(names)}
        with self._lock:
            first = sorted(
                (j for j in self._queue if j["name"] in order),
                key=lambda j: order[j["name"]],
            )
            rest = [j for j in self._queue if j["name"] not in order]
            self._queue = first + rest

    def wait(self, names, timeout: float | None = None) -> dict:
        names = list(names)
        end = None if timeout is None else time.time() + timeout
        with self._lock:
            while any(n not in self._results for n in names):
                left = None if end is None else end - time.time()
                if left is not None and left <= 0:
                    break
                self._lock.wait(timeout=min(left, 30) if left else 30)
            return {n: self._results.get(n) for n in names}

    def result(self, name):
        with self._lock:
            return self._results.get(name)

    def results_snapshot(self) -> list:
        """The results so far, copied under the lock (worker threads may still add)."""
        with self._lock:
            return list(self._results.values())

    def stats(self) -> dict:
        with self._lock:
            res = list(self._results.values())
            return dict(
                submitted=len(self._known),
                done=sum(1 for r in res if "path" in r or r.get("warmed")),
                failed=sum(
                    1 for r in res if "error" in r and r["error"] != "cancelled"
                ),
                cancelled=sum(1 for r in res if r.get("error") == "cancelled"),
                queued=len(self._queue),
                workers=len(self.workers),
            )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._queue.clear()
            self._lock.notify_all()
        for w in list(self.workers):
            try:
                w.jobs.close()
            except OSError:
                pass

    def terminate(self) -> None:
        self.close()
        for w in list(self.workers):
            if w.proc.poll() is None:
                w.proc.terminate()

    def shutdown(self) -> None:
        """Stop the workers (a job still running is abandoned) and remove a temporary
        object directory. A loaded object is linked in memory and needs no file."""
        # every worker sees its job pipe close at once; an idle one exits, a busy one is
        # given one shared grace period (not one per worker) and then killed
        self.close()
        deadline = time.time() + 5
        for w in list(self.workers):
            try:
                w.proc.wait(timeout=max(0.0, deadline - time.time()))
            except subprocess.TimeoutExpired:
                pass
        for w in list(self.workers):
            if w.proc.poll() is None:
                w.proc.kill()
                w.proc.wait()
        if self.temporary:
            shutil.rmtree(self.dir, ignore_errors=True)


# ---------------------------------------------------------------- one pool a process
# A spec starts it when the weights start loading (a prediction) or at its build; every
# build step of the spec then submits to it, and the last one closes it.
_SHARED: Pool | None = None


def shared_pool(tp_size: int, tag: str = ""):
    """This process's pool, started on the first call with the workers of this rank's
    share of the node (``local_ranks``); None when it cannot start (an unwritable
    directory, a process limit), and the builds then compile in place. The caller
    decides whether to prebuild."""
    global _SHARED
    if _SHARED is None:
        try:
            _SHARED = Pool(_default_workers(local_ranks(tp_size)), tag=tag)
        except Exception as e:  # noqa: BLE001 - prebuilding is an optimization
            logger.warning(
                "mono prebuild: the worker pool did not start (%s: %s); compiling in place",
                type(e).__name__,
                e,
            )
            return None
    return _SHARED


def has_shared_pool() -> bool:
    return _SHARED is not None


def close_shared_pool() -> None:
    global _SHARED
    if _SHARED is not None:
        pool, _SHARED = _SHARED, None
        pool.shutdown()


# a server that exits (a refused spec, a failed load) takes its workers and a
# temporary object directory with it
atexit.register(close_shared_pool)


# ---------------------------------------------------------------- agreed across ranks
def _gather(group, obj) -> list:
    import torch.distributed as dist

    if group is None or not (dist.is_available() and dist.is_initialized()):
        return [obj]
    out = [None] * dist.get_world_size(group)
    dist.all_gather_object(out, obj, group=group)
    return out


def agree_all(group, ok: bool) -> bool:
    """True when every rank of ``group`` says ``ok`` (a collective)."""
    return all(_gather(group, bool(ok)))


def agree_failed(group, failed) -> set:
    """The union of every rank's failed entry indices (a collective): a launcher
    compiles in place on every rank when it does on one."""
    return set().union(*_gather(group, set(failed)))


def _resolve(builder: str, kw: dict):
    module, _, attr = builder.partition(":")
    launch = getattr(importlib.import_module(module), attr)(**kw)
    return launch[0] if isinstance(launch, tuple) else launch


def load_agreed(group, entries, res) -> dict:
    """Load the objects of ``entries`` (``(builder, kwargs, name)``, in the same order
    on every rank) and hand them to their launchers, except those that failed on any
    rank: those compile in place everywhere (AGENTS.md, ranks decide alike). Returns
    counts."""
    import flydsl.compiler as flyc

    loaded, failed, warmed = {}, set(), 0
    for i, (builder, kw, name) in enumerate(entries):
        r = res.get(name) or {}
        if r.get("warmed"):
            warmed += 1  # in FlyDSL's disk cache: the launch traces, skips LLVM
            continue
        if "path" not in r:
            failed.add(i)
            logger.warning(
                "mono prebuild: %s(%s): %s; compiling it here",
                builder,
                kw,
                r.get("error", "no result"),
            )
            if r.get("trace"):
                logger.warning("%s", r["trace"])
            continue
        launch = _resolve(builder, kw)
        if getattr(launch, "_cf", None) is not None:
            continue  # an earlier entry (another kind's name for it) loaded it
        try:
            loaded[i] = (launch, flyc.load_module(r["path"]))
        except Exception as e:  # noqa: BLE001 - the launch compiles in place instead
            failed.add(i)
            logger.warning(
                "mono prebuild: %s does not load (%s: %s); compiling it here",
                r["path"],
                type(e).__name__,
                e,
            )
    failed = agree_failed(group, failed)
    attached = 0
    for i, (launch, cf) in loaded.items():
        if i not in failed:
            launch._cf = cf
            attached += 1
    return dict(attached=attached, failed=len(failed), warmed=warmed)


def build_and_attach(pool: Pool, entries, group=None) -> dict:
    """Submit ``entries`` (``(builder, kwargs)``), wait for them and hand each launcher
    its object (``load_agreed``). Returns counts and the time waited; a failed build
    stays on the JIT path (its launcher compiles at its first call, as without
    prebuilding)."""
    t0 = time.time()
    names = [pool.submit(builder, kw) for builder, kw in entries]
    pool.prioritize(names)
    res = pool.wait(names, timeout=wait_timeout())
    waited = time.time() - t0
    st = load_agreed(group, [(b, kw, n) for (b, kw), n in zip(entries, names)], res)
    return dict(**st, waited_s=waited, builds=len(set(names)))


def attach(launch, path: str) -> None:
    """Hand ``launch`` the object at ``path``: ``_run_compiled`` then calls it directly
    (no trace, no compile). Loads the GPU code on the current device."""
    import flydsl.compiler as flyc

    launch._cf = flyc.load_module(path)


def try_attach(launch, path: str) -> bool:
    """``attach``, or False with the launcher left on the JIT path when the object
    does not load (truncated, stale, built for another target)."""
    if getattr(launch, "_cf", None) is not None:
        return True
    try:
        attach(launch, path)
        return True
    except Exception as e:  # noqa: BLE001 - the launch compiles in place instead
        logger.warning(
            "mono prebuild: %s does not load (%s: %s); compiling it here",
            path,
            type(e).__name__,
            e,
        )
        return False


if __name__ == "__main__":
    worker_main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
