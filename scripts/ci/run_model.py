"""One job of the AMD PR test, nightly or weekly run: one model's checks, inside
the SGLang ROCm container on a CI node.

    python3 scripts/ci/run_model.py --mode pr --model deepseek_v41 \\
        --checks server-startup,server-tests,kernel-tests,kernel-speed \\
        --pr /ci/pr --base /ci/base --out /ci/out --cache /cache

``--checks`` lists the job's checks (``models.CHECKS``; scope.py or
``models.py nightly|weekly`` writes the list, scripts/ci/README.md has the table).
They run in the order of ``models.CHECKS``, each the method of its name here. The
PR test stops at its first failed check (the ones after it are not run); the
nightly and weekly run them all. ``result.json`` (rewritten after each check) has
``checks``: {check: {state, detail, seconds}}, which report.py prints, and
``logs/`` each check's logs under its name. The job first prints what it runs on
(Env: the image, SGLang, sgl-amd-mono, AITER, FlyDSL, torch, ROCm ...) and keeps
it in ``result.json`` (``versions``), so a red run can be compared with a green one.

Each checkout is installed in turn over the image's sgl-amd-mono (editable), and
every server takes the PR's recipe (``test/e2e``), so the sides of a comparison
differ only in the package or in ``--enable-amd-monokernel``. Sides:

* ``base``: the PR's merge-base with its base branch, monokernels on (PR mode):
  kernel-speed and server-speed;
* ``on``: the PR (main in the nightly and weekly), monokernels on: server-speed
  and server-accuracy;
* ``off``: the same build, monokernels off (SGLang's own path): server-accuracy,
  and server-speed in the weekly run. It does not depend on the package, so the
  weekly run's result for the recipe is kept as the monokernel-off reference
  (``monokernel_off_ref``) and reused until the next weekly run.

A model whose ``models.py`` entry merged before its package has no base package;
its off side is its server-speed base. (A model new in the PR is not run at all:
``models.py`` comes from the base branch.) Outside the weekly run, kernel tests
run with MONO_CI_QUICK_KERNELS=1 at representative widths; default PR runs
(without CI_FULL=1) also set MONO_CI_PR_FAST=1 so e2e suites run a single
routing+KL server and kernel suites check boundary widths at the served TP size.
"""

import argparse
import contextlib
import fcntl
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Self

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import (  # noqa: E402
    CHECKS,
    COMMON_KERNEL_TESTS,
    GPU,
    ISL,
    MODELS,
    OSL,
    PR_COMMON_KERNEL_SELECT,
    PROMPTS_PER_SLOT,
    RANGE_RATIO,
    eval_args,
    evals_for,
)
from report import (  # noqa: E402
    FAIL,
    NOT_RUN,
    PASS,
    SKIP,
    WARN,
    accuracy_result,
    speed_result,
    tests_result,
)

PORT = 31000
LAUNCH_TIMEOUT = 3600
SGL_EVAL = "sgl-eval==0.1.3"
# Trial runs of the CI itself: fewer examples a benchmark, other concurrencies.
NUM_EXAMPLES = os.environ.get("MONO_CI_NUM_EXAMPLES")
# The sgl-amd-mono SGLang's ROCm image installs (docker/rocm.Dockerfile names
# the commit).
IMAGE_BAKED_MONO_SRC = "/sgl-workspace/sgl-amd-mono"
# The requests server-startup sends.
STARTUP_REQUESTS = 8
CONCURRENCY = os.environ.get("MONO_CI_CONCURRENCY")
# Exit code of ``--speed later`` when server-speed has to run in a separate
# whole-node job (slurm_launch.sh reads it).
SPEED_LATER = 75

# Node-local persistent kernel caches (/cache/kernels/<image-slug>-<sha8>/),
# shared across PRs on the same ROCm image.
KERNEL_CACHE_MAX_IMAGE_DIRS = 3
KERNEL_CACHE_MAX_AGE_DAYS = 14
KERNEL_CACHE_MAX_BYTES = 30 * 1024**3
KERNEL_CACHE_ACTIVE_GRACE_SECONDS = 24 * 3600
_TOOLCHAIN_CACHE_KEYS = ("ROCm", "FlyDSL", "triton", "torch", "Python", "AITER")
_CACHE_SUBDIRS = ("flydsl", "triton", "mono")
_MONO_NESTED_SUBDIRS = ("hip", "py")
_UNIT_PARENTS = (
    ("flydsl",),
    ("triton",),
    ("mono",),
    ("mono", "hip"),
    ("mono", "py"),
)
_SKIP_UNIT_SUFFIXES = (".lock", ".tmp")
_EVICT_PREFIX = ".evict-"
_IN_USE_LOCK = ".in_use.lock"


@dataclass
class KernelCache:
    """Leased persistent kernel cache directories for one job."""

    root: Path
    flydsl: Path
    triton: Path
    mono: Path
    _lease_fd: IO[str] | None = None

    def close(self) -> None:
        if self._lease_fd is not None:
            self._lease_fd.close()
            self._lease_fd = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _kernel_cache_key(image: str, toolchain: dict[str, str] | None = None) -> str:
    """Stable directory name for an image and its compiler/runtime toolchain."""
    tag = image.rsplit("/", 1)[-1] if image else "default"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", tag)[:48].strip(".-") or "default"
    parts = [image, *((toolchain or {}).get(k, "") for k in _TOOLCHAIN_CACHE_KEYS)]
    digest = hashlib.sha256("\0".join(parts).encode()).hexdigest()[:8]
    return f"{slug}-{digest}"


def _real_subdir(base: Path, *parts: str) -> Path | None:
    """Descend ``parts`` under ``base`` verifying every component is a real directory
    (never following symlinks at any ancestor)."""
    cur = base
    for part in parts:
        cur = cur / part
        try:
            st = cur.lstat()
        except OSError:
            return None
        if not stat.S_ISDIR(st.st_mode):
            return None
    return cur


def _iter_dir_safe(path: Path) -> list[Path]:
    try:
        return list(path.iterdir())
    except OSError:
        return []


def _dir_last_used(path: Path) -> float:
    for candidate in (path / ".last_used", path):
        try:
            return candidate.lstat().st_mtime
        except OSError:
            continue
    return 0.0


def _is_dir_in_use(image_dir: Path) -> bool:
    """Whether any live job currently holds a shared lease on ``image_dir``."""
    lock_path = image_dir / _IN_USE_LOCK
    try:
        st = lock_path.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if not stat.S_ISREG(st.st_mode):
        return True
    try:
        with open(lock_path, "a+") as fd:
            try:
                fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False
    except OSError:
        return True


def _entry_stats(path: Path) -> tuple[int, float]:
    """(total bytes, newest mtime) of a file, symlink, or directory tree without
    following symlinks."""
    try:
        st = path.lstat()
    except OSError:
        return 0, 0.0
    if not stat.S_ISDIR(st.st_mode):
        return st.st_size, st.st_mtime
    total, newest = 0, st.st_mtime
    stack: list[str | Path] = [path]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as entries:
                for entry in entries:
                    try:
                        est = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    newest = max(newest, est.st_mtime)
                    if stat.S_ISDIR(est.st_mode):
                        stack.append(entry.path)
                    else:
                        total += est.st_size
        except OSError:
            continue
    return total, newest


def _evict_entry(path: Path) -> bool:
    """Atomically detach and remove a cache unit (file, symlink, or whole directory).

    For directories, only deletes after ``os.replace`` detaches the directory into a
    unique sibling ``.evict-*`` path so concurrent readers never observe a partial
    tree. Returns whether eviction detached the entry.
    """
    try:
        st = path.lstat()
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode):
        try:
            path.unlink(missing_ok=True)
            return True
        except OSError:
            return False
    trash = path.parent / f"{_EVICT_PREFIX}{os.getpid()}-{time.time_ns()}-{path.name}"
    try:
        os.replace(path, trash)
    except OSError:
        return False
    shutil.rmtree(trash, ignore_errors=True)
    return True


def _clean_evict_orphans(kernels_root: Path) -> None:
    """Remove leftover ``.evict-*`` entries from a previously killed pruner without
    traversing any symlinked ancestor."""
    parents = [kernels_root]
    for child in _iter_dir_safe(kernels_root):
        if child.name.startswith("."):
            continue
        image_dir = _real_subdir(kernels_root, child.name)
        if image_dir is None:
            continue
        for parts in _UNIT_PARENTS:
            sub = _real_subdir(image_dir, *parts)
            if sub is not None:
                parents.append(sub)
    for parent in parents:
        for child in _iter_dir_safe(parent):
            if not child.name.startswith(_EVICT_PREFIX):
                continue
            try:
                st = child.lstat()
            except OSError:
                continue
            if stat.S_ISDIR(st.st_mode):
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink(missing_ok=True)
                except OSError:
                    pass


def _cache_units(image_dir: Path) -> list[Path]:
    """Atomic evictable cache entries under one image cache directory.

    FlyDSL, Triton, and ``common/hip_ext.py`` store each compiled kernel as a
    multi-file directory, so size-cap eviction removes whole entry directories
    rather than individual files inside them, leaving ``*.lock`` / ``*.tmp`` alone.
    """
    units: list[Path] = []
    for parts in _UNIT_PARENTS:
        parent = _real_subdir(image_dir, *parts)
        if parent is None:
            continue
        for child in _iter_dir_safe(parent):
            if child.name.startswith(".") or child.name.endswith(_SKIP_UNIT_SUFFIXES):
                continue
            if (
                parts == ("mono",)
                and child.name in _MONO_NESTED_SUBDIRS
                and _real_subdir(parent, child.name) is not None
            ):
                continue
            units.append(child)
    return units


def _prune_kernel_cache(
    kernels_root: Path,
    active_key: str,
    *,
    now: float,
    max_image_dirs: int,
    max_age_days: int,
    max_bytes: int,
    active_grace_seconds: float,
) -> None:
    """Prune stale image dirs and old cache units while caller holds exclusive
    ``.prune.lock`` (and before caller acquires its own ``.in_use.lock``)."""
    _clean_evict_orphans(kernels_root)
    dated: list[tuple[Path, float, bool]] = []
    for child in _iter_dir_safe(kernels_root):
        if child.name.startswith("."):
            continue
        d = _real_subdir(kernels_root, child.name)
        if d is None:
            continue
        dated.append((d, _dir_last_used(d), _is_dir_in_use(d)))
    dated.sort(key=lambda item: (item[0].name == active_key, item[1]), reverse=True)

    age_cutoff = now - max_age_days * 86400
    grace_cutoff = now - active_grace_seconds
    survivors: list[tuple[Path, bool]] = []
    for idx, (d, last_used, in_use) in enumerate(dated):
        protected = d.name == active_key or in_use or last_used >= grace_cutoff
        if not protected and (idx >= max_image_dirs or last_used < age_cutoff):
            if not _evict_entry(d):
                survivors.append((d, in_use))
        else:
            survivors.append((d, in_use))

    total = sum(_entry_stats(d)[0] for d, _ in survivors)
    if total <= max_bytes:
        return

    evictable: list[tuple[bool, float, int, Path]] = []
    for d, in_use in survivors:
        # Never touch units inside an image dir leased by a live job.
        if in_use:
            continue
        is_active = d.name == active_key
        for unit in _cache_units(d):
            size, mtime = _entry_stats(unit)
            if size > 0 and mtime < grace_cutoff:
                evictable.append((is_active, mtime, size, unit))
    # Drain old units from inactive image dirs before touching the active dir.
    evictable.sort(key=lambda item: (item[0], item[1]))
    for _, _, size, unit in evictable:
        if total <= max_bytes:
            break
        if _evict_entry(unit):
            total -= size


def setup_kernel_cache(
    cache_root: Path,
    image: str,
    *,
    toolchain: dict[str, str] | None = None,
    max_image_dirs: int = KERNEL_CACHE_MAX_IMAGE_DIRS,
    max_age_days: int = KERNEL_CACHE_MAX_AGE_DAYS,
    max_bytes: int = KERNEL_CACHE_MAX_BYTES,
    active_grace_seconds: float = KERNEL_CACHE_ACTIVE_GRACE_SECONDS,
    now: float | None = None,
    log: Callable[[str], None] | None = None,
) -> KernelCache:
    """Create and lease image-scoped persistent kernel cache directories under
    ``<cache_root>/kernels/<image>-<sha8>/{flydsl,triton,mono}`` and run
    best-effort pruning coordinated by ``.prune.lock`` and per-image
    ``.in_use.lock`` leases."""
    kernels_root = Path(cache_root) / "kernels"
    kernels_root.mkdir(parents=True, exist_ok=True)
    key = _kernel_cache_key(image, toolchain)
    image_dir = kernels_root / key
    caches = {name: image_dir / name for name in _CACHE_SUBDIRS}

    # Strict lock order across all jobs: .prune.lock -> <image>/.in_use.lock.
    with open(kernels_root / ".prune.lock", "a+") as prune_fd:
        try:
            fcntl.flock(prune_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            can_prune = True
        except BlockingIOError:
            # Another job is pruning or setting up; wait for shared access so our
            # new dir and lease cannot race with an in-progress directory eviction.
            fcntl.flock(prune_fd.fileno(), fcntl.LOCK_SH)
            can_prune = False

        for path in caches.values():
            path.mkdir(parents=True, exist_ok=True)
        marker = image_dir / ".last_used"
        marker.touch(exist_ok=True)
        ts = time.time() if now is None else now
        if now is not None:
            os.utime(marker, (ts, ts))

        if can_prune:
            try:
                _prune_kernel_cache(
                    kernels_root,
                    key,
                    now=ts,
                    max_image_dirs=max_image_dirs,
                    max_age_days=max_age_days,
                    max_bytes=max_bytes,
                    active_grace_seconds=active_grace_seconds,
                )
            except OSError as e:
                if log is not None:
                    log(f"kernel cache prune skipped: {type(e).__name__}: {e}")

        lease_fd = open(image_dir / _IN_USE_LOCK, "a+")
        try:
            fcntl.flock(lease_fd.fileno(), fcntl.LOCK_SH)
        except BaseException:
            lease_fd.close()
            raise

    return KernelCache(
        root=image_dir,
        flydsl=caches["flydsl"],
        triton=caches["triton"],
        mono=caches["mono"],
        _lease_fd=lease_fd,
    )


def per_question(run_dir):
    """{question id: fraction of its repeats answered right}, from sgl-eval's
    per-sample dumps (output-rs<repeat>.jsonl), for the paired GSM8K test."""
    right, seen = {}, {}
    for f in run_dir.glob("output-rs*.jsonl"):
        for line in f.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ok = row.get("symbolic_correct", row.get("is_correct"))
            if ok is None:
                continue
            q = str(row["id"])
            right[q] = right.get(q, 0) + bool(ok)
            seen[q] = seen.get(q, 0) + 1
    return {q: right[q] / seen[q] for q in seen}


def failure_signature(el, src):
    """How a test failed, from its junit ``<failure>``/``<error>`` element: its
    message (the exception and its text), with what changes between two runs of
    the same failure masked: the checkout's path, pytest's tmp dirs, object
    addresses. Two runs fail a test the same way when these match; a PR that makes
    a failing test fail differently (another hash, file, value) changes it."""
    msg = el.get("message") or el.tag
    msg = msg.replace(str(src), "<checkout>")
    msg = re.sub(r"/tmp/pytest-of-[^/\s]+/pytest-\d+", "<tmp>", msg)
    msg = re.sub(r"\b0x[0-9a-fA-F]+\b", "0x?", msg)
    return " ".join(msg.split())[:1000]


CUT_TENSOR = "tensor(?"


def same_failure(a, b):
    """Whether two signatures are the same failure, a tensor's values aside."""
    if a is None or b is None:
        return False
    a, b = _mask_tensors(a), _mask_tensors(b)
    if a == b:
        return True
    # a signature is cut at 1000 characters, inside a tensor whose values print
    # longer in one run than in the other
    return any(
        x.endswith(CUT_TENSOR)
        and len(x) > len(CUT_TENSOR)
        and y.startswith(x[: -len(CUT_TENSOR)])
        for x, y in ((a, b), (b, a))
    )


def _mask_tensors(msg):
    # A tensor's repr in an assertion message can show torch.empty or random
    # values, which differ between two runs of the same failure.
    out, i = [], 0
    while (j := msg.find("tensor(", i)) >= 0:
        depth, k = 0, j + len("tensor")
        while k < len(msg):
            depth += {"(": 1, ")": -1}.get(msg[k], 0)
            if depth == 0:
                break
            k += 1
        if k == len(msg):  # cut inside the tensor
            return "".join(out) + msg[i:j] + CUT_TENSOR
        out.append(msg[i:j] + "tensor(?)")
        i = k + 1
    return "".join(out) + msg[i:]


def _test_id_to_relpath(root: Path, tid: str) -> str | None:
    """Map a JUnit testcase id (``test.unit.foo.Cls::bar`` or a file path on
    collection error) back to its relative ``.py`` path under ``root``."""
    head = tid.split("::", 1)[0]
    if head.endswith(".py") and (root / head).is_file():
        return Path(head).as_posix()
    parts = head.split(".")
    for n in range(len(parts), 0, -1):
        rel = Path(*parts[:n]).with_suffix(".py")
        if (root / rel).is_file():
            return rel.as_posix()
    return None


def base_targets_for(pr_root: Path, base_root: Path, failed: list[str]) -> list[str]:
    """The pytest paths to run on ``base_root`` for ``failed`` test ids.

    Maps each failing test id to its ``.py`` file under ``pr_root`` and returns
    the subset that exists on ``base_root`` (empty if every failing file is new
    in the PR). Falls back to ``["test/unit"]`` if any id cannot be mapped, so
    base failures are never misclassified as new.
    """
    mapped: set[str] = set()
    for tid in failed:
        rel = _test_id_to_relpath(pr_root, tid)
        if rel is None:
            return ["test/unit"]
        mapped.add(rel)
    return sorted(rel for rel in mapped if (base_root / rel).is_file())


def versions(pr, base, mode):
    """What the job runs on, so a red run can be compared with a green one:
    {name: "short-sha date subject" of a git checkout, or the installed version}.
    "?" for what cannot be read: this never fails the job."""

    def commit(path):
        try:
            got = subprocess.run(
                ["git", "-C", str(path), "log", "-1", "--format=%h %cs %s"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return got.stdout.strip()[:120]

    def installed(*names):
        for name in names:
            try:
                return importlib.metadata.version(name)
            except Exception:  # not installed, or its metadata does not read
                continue
        return ""

    def package(names, checkout):
        """An installed package, with the commit of its checkout in the image."""
        version, at = installed(*names), commit(checkout)
        return f"{version} ({at})" if version and at else version or at

    def first_line(path):
        try:
            return Path(path).read_text().split("\n")[0].strip()
        except (OSError, ValueError):
            return ""

    table = [
        ("SGLang image", os.environ.get("CI_IMAGE", "")),
        ("node", platform.node()),
        ("SGLang", commit("/sgl-workspace/sglang")),
        ("sgl-amd-mono", commit(pr)),
        # a PR's merge-base
        *([("sgl-amd-mono base", commit(base))] if mode == "pr" else []),
        ("sgl-amd-mono baked into the image", commit(IMAGE_BAKED_MONO_SRC)),
        ("AITER", package(("amd-aiter", "aiter"), "/sgl-workspace/aiter")),
        ("FlyDSL", package(("flydsl",), "/sgl-workspace/FlyDSL")),
        ("torch", installed("torch")),
        ("triton", installed("triton", "pytorch-triton-rocm")),
        ("transformers", installed("transformers")),
        ("Python", platform.python_version()),
        (
            "ROCm",
            first_line("/opt/rocm/.info/version") or installed("rocm-sdk-core", "rocm"),
        ),
    ]
    # the kernel driver, where the container shows it
    driver = first_line("/sys/module/amdgpu/version")
    return {k: v or "?" for k, v in table} | (
        {"amdgpu driver": driver} if driver else {}
    )


FRAME = re.compile(r'File "([^"]+)", line (\d+)')  # a Python traceback's
PYTEST_FRAME = re.compile(r"^(\S+\.py):(\d+): ")  # pytest's, after each frame


def failure_reason(el, src=""):
    """Why a test failed, from its junit ``<failure>``/``<error>`` element: (the
    error, in one line; ``file:line`` of the deepest frame inside the checkout
    ``src``, or ""). The error is the root cause, not what wraps it: the
    traceback's first ``E`` block is the innermost exception; a Python traceback
    quoted inside it (a subprocess's) has the cause as its first exception; a
    unittest assertion ends with the test's own message after " : "."""
    src = str(src).rstrip("/")

    def inside(path):
        if src and path.startswith(src + "/"):
            return path[len(src) + 1 :]
        return "" if path.startswith(("/", "..")) or ":\\" in path else path

    block, frames, done = [], [], False
    for line in (el.text or "").splitlines():
        if line.startswith("E ") and not done:
            block.append(line[1:])
        elif m := PYTEST_FRAME.match(line):
            if path := inside(m[1]):
                frames.append(f"{path}:{m[2]}")
            if block:  # the frame that raised the first exception
                break
        elif block:
            done = True
    block = [x for x in block if x.strip()]
    at = frames[-1] if frames else ""
    if not block:
        return " ".join((el.get("message") or el.tag).split())[:300], at
    quoted = [i for i, x in enumerate(block) if x.strip().startswith("Traceback (")]
    if quoted:
        first = quoted[0]
        indent = len(block[first]) - len(block[first].lstrip())
        for n, x in enumerate(block[first + 1 :], first + 1):
            if len(x) - len(x.lstrip()) <= indent:  # the exception, after its frames
                its = [
                    f"{path}:{m[2]}"
                    for y in block[first:n]
                    if (m := FRAME.search(y)) and (path := inside(m[1]))
                ]
                return x.strip()[:300], its[-1] if its else at
    lines = [x.strip() for x in block]
    if lines[0].startswith("AssertionError") and " : " in lines[-1]:
        return lines[-1].rsplit(" : ", 1)[1][:300], at
    return lines[0][:300], at


def image_baked_head(versions):
    """The first lines of an image-baked check's result: the image, and the
    sgl-amd-mono commit in it ("sha date title" in ``versions``)."""
    read = str(versions.get("sgl-amd-mono baked into the image") or "")
    sha, date = [*read.split(), "?", "?"][:2]
    return (
        f"Image `{versions.get('SGLang image', '?')}`<br>"
        f"sgl-amd-mono in it: `{sha}` ({date})<br><br>"
    )


class Run:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.logs = self.out / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.key = args.model
        self.m = MODELS.get(args.model, {})
        # in the order of models.CHECKS, whatever the order they were given in
        self.checks = [c for c in CHECKS if c in args.checks.split(",")]
        self.result = {
            "model": args.model,
            "mode": args.mode,
            "checks": {
                c: {"state": NOT_RUN, "detail": "the job ended before it"}
                for c in self.checks
            },
            "name": self.m.get("name", "common"),
            "image": os.environ.get("CI_IMAGE", ""),
            "node": os.uname().nodename,
            "pr_sha": os.environ.get("CI_PR_SHA", ""),
            "base_sha": os.environ.get("CI_BASE_SHA", ""),
            "tests": {},
            "kernel_speed": {},
            "perf": {},
            "accuracy": {},
            "routing": {},
        }
        if args.speed == "only":
            self.result = json.loads((self.out / "result.json").read_text())
            self.result["speed_node"] = os.uname().nodename
            self.result.pop("finished", None)
        self.speed_later = False
        self.installed = None  # the checkout install() last installed
        self.install_failed = {}  # checkout -> why its install failed
        self.mono_cache_dir: Path | None = None
        self._unit_workers_cached: int | None = None
        for k, v in self.m.get("paths", {}).items():
            os.environ[k] = f"/hf-models/ready/{v}"  # slurm_job.sh downloaded it

    # -- plumbing -------------------------------------------------------------

    def save(self):
        # write then rename: the job's end may pack out/ while a check is saving
        tmp = self.out / "result.json.tmp"
        tmp.write_text(json.dumps(self.result, indent=2))
        os.replace(tmp, self.out / "result.json")

    def log(self, msg):
        print(f"[mono-ci {time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def sh(self, cmd, name, cwd=None, env=None, timeout=None, echo=True):
        """Run ``cmd`` (a string, through bash) with its output in logs/<name>.log,
        and echoed when ``echo``. Returns the exit code; 124 on timeout."""
        path = self.logs / f"{name}.log"
        self.log(f"$ {cmd}  (cwd={cwd or os.getcwd()}, log={path.name})")
        argv = ["bash", "-c", cmd]
        if timeout:
            argv = ["timeout", "--kill-after=60", str(timeout), *argv]
        with open(path, "a") as f:
            p = subprocess.Popen(
                argv,
                cwd=cwd,
                env={**os.environ, **(env or {})},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                start_new_session=True,
            )
            for line in p.stdout:
                f.write(line)
                if echo:
                    sys.stdout.write(line)
            rc = p.wait()
        try:  # what the step left running (torchrun ranks, servers)
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.log(f"exit {rc}{' (timed out)' if rc == 124 else ''}: {name}")
        return rc

    def install(self, src):
        """Make ``src`` the installed sgl-amd-mono, pointing ``common/hip_ext.py``
        at the persistent content-addressed kernel cache (or ``/tmp`` fallback). A
        no-op when ``src`` is already installed."""
        side = Path(src).name
        os.environ["SGLANG_AMD_MONO_CACHE_DIR"] = (
            str(self.mono_cache_dir)
            if self.mono_cache_dir is not None
            else f"/tmp/sgl-amd-mono-cache-{side}"
        )
        if self.installed == str(src):
            return
        if str(src) in self.install_failed:  # the same pip run would fail again
            raise RuntimeError(self.install_failed[str(src)])
        self.installed = None
        rc = self.sh(
            "pip uninstall -y -q sgl-amd-mono; "
            f"pip install -q --no-deps --no-build-isolation -e {shlex.quote(str(src))}",
            f"install-{side}",
        )
        if rc:
            self.install_failed[str(src)] = f"installing {src} failed"
            raise RuntimeError(self.install_failed[str(src)])
        self.installed = str(src)

    # -- tests ----------------------------------------------------------------

    def pytest(
        self,
        name,
        files,
        timeout,
        first_failure=False,
        src=None,
        select="",
        workers: int = 0,
    ):
        """Run ``files`` of the PR's checkout (or of ``src``), or the tests in them that
        ``select`` picks (pytest -k), stopping at the first failure if
        ``first_failure`` (pytest -x), optionally distributing across ``workers``
        xdist workers (``-n <workers> --dist worksteal``), and record the counts,
        which tests ran and which failed, as ``result["tests"][name]``. ``name``
        is the check's, and the log's."""
        src = str(src or self.args.pr)
        files = [f for f in files if (Path(src) / f).exists()]
        if not files:
            return
        xml = self.logs / f"{name}.xml"
        x = "-x " if first_failure else ""
        k = f"-k {shlex.quote(select)} " if select else ""
        n = f"-n {workers} --dist worksteal " if workers > 0 else ""
        rc = self.sh(
            f"python3 -m pytest -v -rA --continue-on-collection-errors --junitxml={xml} {n}{x}{k}"
            + " ".join(shlex.quote(f) for f in files),
            name,
            cwd=src,
            timeout=timeout,
        )
        counts = {"passed": 0, "failed": 0, "skipped": 0, "rc": rc}
        sigs, whys, ats = {}, {}, {}
        if xml.exists():
            # one state per test id: a test that fails and then errors in its
            # teardown has two <testcase> entries, and counts once, as failed,
            # the way its call failed
            state = {}
            for case in ET.parse(xml).getroot().iter("testcase"):
                cls, fn = case.get("classname"), case.get("name")
                if not fn:  # the empty entry pytest writes when it is interrupted
                    continue
                tid = f"{cls}::{fn}" if cls else fn  # no class: a collection error
                bad = [c for c in case if c.tag in ("failure", "error")]
                if bad:
                    state[tid] = "failed"
                    sigs.setdefault(tid, failure_signature(bad[0], src))
                    if tid not in whys:
                        whys[tid], ats[tid] = failure_reason(bad[0], src)
                elif any(c.tag == "skipped" for c in case):
                    state.setdefault(tid, "skipped")
                else:
                    state.setdefault(tid, "passed")
            for st in state.values():
                counts[st] += 1
            counts["ran"] = sorted(state)
            counts["passed_ids"] = sorted(
                t for t, st in state.items() if st == "passed"
            )
            # every failure by id and how it failed: the report quotes the first
            counts["failed_ids"] = sorted(sigs)
            counts["failed_msgs"] = sigs
            counts["failed_why"] = whys
            counts["failed_at"] = ats
        elif rc:
            counts["failed"] = 1  # collection or the run itself failed
        if rc == 124:
            counts["failed"] = max(counts["failed"], 1)
            counts["timeout"] = True
        self.result["tests"][name] = counts
        self.save()

    # -- servers --------------------------------------------------------------

    def recipe(self):
        """(model path, env, args) of the model's server, from the PR's tree."""
        m = self.m
        if "recipe" in m:
            mod, attr = m["recipe"]
            path = Path(self.args.pr) / "test" / "e2e" / f"{mod}.py"
            spec = importlib.util.spec_from_file_location(mod, path)
            r = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(r)
            return r.MODEL, dict(r.ENV), list(getattr(r, attr))
        return os.environ[m["model_env"]], dict(m["env"]), list(m["args"])

    def model_ready(self):
        """Why this model's server cannot run here, or None."""
        if self.m.get("blocked"):
            return self.m["blocked"]
        if GPU not in self.m.get("gpus", [GPU]):
            return f"the launches cover {', '.join(self.m['gpus'])} only; CI nodes are {GPU}"
        if not self.m.get("paths") or not ("recipe" in self.m or "args" in self.m):
            return "no checkpoint or serving recipe on the CI nodes"
        return None

    def serve(self, side, mono=True):
        """Start the model's server, its output in logs/<side>.log (``side``: the
        check, and for a check with several servers its side: server-speed-on).
        (process, model path, args); the process is None when it did not start."""
        model, env, args = self.recipe()
        args = [*args, "--host", "127.0.0.1", "--port", str(PORT)]
        if mono:
            args.append("--enable-amd-monokernel")
        log = open(self.logs / f"{side}.log", "w")
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            model,
            *args,
        ]
        self.log(f"server {side}: {shlex.join(cmd)}  env={env}")
        p = subprocess.Popen(
            cmd,
            env={**os.environ, **env},
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + LAUNCH_TIMEOUT
        while time.time() < deadline:
            if p.poll() is not None:
                self.log(f"server {side} exited {p.returncode} during startup")
                self.start_failure = f"exited {p.returncode} during startup"
                self.stop(p)
                return None, model, args
            try:
                if requests.get(
                    f"http://127.0.0.1:{PORT}/health_generate", timeout=60
                ).ok:
                    self.log(f"server {side} ready")
                    return p, model, args
            except requests.RequestException:
                pass
            time.sleep(10)
        self.log(f"server {side} not ready after {LAUNCH_TIMEOUT}s")
        self.start_failure = f"not ready after {LAUNCH_TIMEOUT} s"
        self.stop(p)
        return None, model, args

    def stop(self, p):
        if p is None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=120)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        # no shell: `sh -c "pkill -f sglang.launch_server; ..."` matches and kills
        # itself; the bracket keeps the pattern off pkill's own command line too
        subprocess.run(["pkill", "-9", "-f", "sglang[.]launch_server"])
        time.sleep(15)  # let the GPUs' memory drain before the next server

    def routing(self, side):
        """The startup lines that say which steps the launches serve."""
        text = (self.logs / f"{side}.log").read_text(errors="replace")
        lines = sorted(set(re.findall(r"monokernel \S+ on \S+ runs [^\n]*", text)))
        self.result["routing"][side] = lines
        self.save()

    def perf(self, side, model):
        res = self.result["perf"].setdefault(side, {})
        levels = self.m["concurrency"]
        if CONCURRENCY:
            levels = [int(c) for c in CONCURRENCY.split(",")]
            self.result["concurrency"] = levels  # what the report judges
        for c in levels:
            out = self.logs / f"server-speed-{side}-c{c}.jsonl"
            out.unlink(missing_ok=True)
            n = max(c * PROMPTS_PER_SLOT, PROMPTS_PER_SLOT)
            bench = (
                f"python3 -m sglang.benchmark.serving --backend sglang --host 127.0.0.1 "
                f"--port {PORT} --model {shlex.quote(model)} --dataset-name random "
                f"--random-input-len {ISL} --random-output-len {OSL} "
                f"--random-range-ratio {RANGE_RATIO} --max-concurrency {c} "
                f"--num-prompts {n} --warmup-requests {c} --output-file "
            )
            # An untimed pass of the same load first: the shapes a server meets the
            # first time compile then, into caches the next server in this container
            # reuses, so the side timed first would otherwise read 2-5% slower. Its
            # prompts are the timed pass's (one seed), so the radix cache is flushed
            # in between: else about half the timed pass's prefill comes from it.
            warm = self.logs / f"server-speed-{side}-c{c}-warmup.jsonl"
            self.sh(
                bench + str(warm), f"server-speed-{side}-c{c}-warmup", timeout=3 * 3600
            )
            flushed = self.flush_cache()
            self.log(f"flush_cache after the warm-up pass: {flushed}")
            if flushed != 200:
                res[str(c)] = {
                    "error": f"cache not flushed after the warm-up ({flushed})"
                }
                self.save()
                continue
            rc = self.sh(
                bench + str(out), f"server-speed-{side}-c{c}", timeout=3 * 3600
            )
            rows = out.read_text().splitlines() if out.exists() else []
            if rc or not rows:
                res[str(c)] = {"error": f"exit {rc}"}
            else:
                d = json.loads(rows[-1])
                res[str(c)] = {
                    k: d.get(k)
                    for k in (
                        # the metrics the report judges; the others swing too
                        # much with the monokernels
                        "median_tpot_ms",
                        "median_itl_ms",
                        "output_throughput",
                        "completed",
                    )
                }
            self.save()

    def flush_cache(self):
        """Flush the server's radix cache: its status code, or the error. SGLang
        refuses while requests are in flight, so it is retried for a minute."""
        got = None
        for _ in range(6):
            try:
                got = requests.post(
                    f"http://127.0.0.1:{PORT}/flush_cache", timeout=120
                ).status_code
            except requests.RequestException as e:
                got = type(e).__name__
            if got == 200:
                break
            time.sleep(10)
        return got

    def evals(self, side, threads, names):
        res = self.result["accuracy"].setdefault(side, {})
        for name in names:
            log_name = f"server-accuracy-{side}-{name}"
            out = self.logs / log_name
            cmd = (
                f"sgl-eval run {name} --base-url http://127.0.0.1:{PORT}/v1 "
                f"--num-threads {threads} --out-dir {out} "
                + shlex.join(eval_args(self.m, name))
            )
            if NUM_EXAMPLES:
                cmd += f" --num-examples {NUM_EXAMPLES}"
            log_path = self.logs / f"{log_name}.log"
            rc = self.sh(cmd, log_name, timeout=8 * 3600, echo=False)
            log = log_path.read_text(errors="replace")
            if "gated dataset" in log:
                # a gated dataset the job cached with the CI's token: read the cache
                log_path.unlink()
                rc = self.sh(
                    cmd,
                    log_name,
                    env={"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"},
                    timeout=8 * 3600,
                    echo=False,
                )
                log = log_path.read_text(errors="replace")
            metrics = sorted(out.glob("*/metrics.json"))
            # The offline retry fails with datasets' OfflineModeIsEnabled when the
            # token could not fill the cache: the dataset was not run, not lost.
            offline = log.lower().replace(" ", "")
            if "gated dataset" in log or (rc and "offlinemode" in offline):
                res[name] = {
                    "skipped": "gated dataset: the CI needs an HF token for it"
                }
            elif rc or not metrics:
                res[name] = {"error": f"exit {rc}"}
            else:
                d = json.loads(metrics[-1].read_text())
                agg = d.get("aggregate", {})
                # sgl-eval's headline: pass@1 (the mean over repeats) with repeats
                score = agg.get("pass@1", agg.get("score"))
                if d.get("partial") or not d.get("total_completion_tokens"):
                    res[name] = {"error": "no completions (partial or empty run)"}
                else:
                    res[name] = {
                        "score": score,
                        "n_repeats": d.get("n_repeats"),
                        "num_examples": d.get("num_examples"),
                        "no_answer": agg.get("no_answer"),
                        "per_question": per_question(metrics[-1].parent),
                    }
            self.log(f"{side} {name}: {res[name]}")
            self.save()

    def timing(self, side, src):
        """The model's kernel timing scripts on the checkout ``src``."""
        for i, cmd in enumerate(self.m.get("microbench", [])):
            name = f"kernel-speed-{side}-{i}"
            rc = self.sh(cmd, name, cwd=src, timeout=3600)
            log = (self.logs / f"{name}.log").read_text(errors="replace")
            # nanobind's leak report at each rank's exit is longer than what is shown
            leaks = r"(nanobind: (leaked|this is)| - (leaked|\.{3})) .*\n?|See \S+?leaks\.html\n?"
            tail = re.sub(leaks, "", log)[-4000:]
            self.result["kernel_speed"].setdefault(side, []).append(
                {"cmd": cmd, "rc": rc, "tail": tail}
            )
            self.save()

    # -- the run --------------------------------------------------------------

    def monokernel_off_ref_path(self, name):
        """The monokernel-off reference of benchmark ``name`` (or "perf") for this
        model and server recipe: the latest weekly run's off-side result. The
        weekly run writes it, the PR test and the nightly read it. None on a trial
        run (MONO_CI_NUM_EXAMPLES): its few examples neither read nor write it.
        For a benchmark the model has ``eval_args`` for, all of the benchmark's
        sgl-eval arguments are part of the key: a reference measured with others
        is not read."""
        if NUM_EXAMPLES:
            return None
        key = self.recipe()
        if self.m.get("eval_args", {}).get(name):
            key = [key, eval_args(self.m, name)]
        recipe = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
        return (
            Path(self.args.cache)
            / "monokernel_off_ref"
            / self.key
            / recipe
            / f"{name}.json"
        )

    def read_monokernel_off_ref(self, names, perf=False):
        """Load the monokernel-off reference of ``names`` (and, with ``perf``, of
        the speed test) into the result as the off side, each marked with the
        image and day it was measured on. Returns the benchmark names found."""
        found = []
        for name in [*names, *(["perf"] if perf else [])]:
            path = self.monokernel_off_ref_path(name)
            if not (path and path.is_file()):
                continue
            got = {**json.loads(path.read_text()), "from_monokernel_off_ref": True}
            if name == "perf":
                self.result["perf"]["off"] = got
            else:
                self.result["accuracy"].setdefault("off", {})[name] = got
                found.append(name)
        self.save()
        return found

    def write_monokernel_off_ref(self, name, got):
        # Only a weekly run writes the reference (slurm_job.sh mounts it writable
        # for CI_MODE=weekly only): PR code runs in this container, and a PR run
        # must not change what other PRs compare against.
        if self.args.mode != "weekly":
            return
        path = self.monokernel_off_ref_path(name)
        if path and got and "error" not in got:
            path.parent.mkdir(parents=True, exist_ok=True)
            stamp = {
                "image": self.result["image"],
                "measured": time.strftime("%Y-%m-%d"),
            }
            # write then rename: a job on the other node may be reading it
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({**got, **stamp}))
            os.replace(tmp, path)
            # The container writes as root; give the files to the shared
            # directory's owner (the runner account), so it can clean them up.
            top = Path(self.args.cache) / "monokernel_off_ref"
            owner = top.stat()
            rel = path.relative_to(top)
            for p in [rel, *rel.parents][:-1]:  # the file and its new dirs, not "."
                os.chown(top / p, owner.st_uid, owner.st_gid)

    def side(self, check, side, mono, perf=False, evals=(), fresh=False):
        """One server of ``check``: its routing lines, then the speed test
        (``perf``: server-speed) or the benchmarks (``evals``: server-accuracy).
        The off side reuses the monokernel-off reference unless ``fresh``, and (in
        the weekly run) makes what it measures the new reference."""
        if side == "off" and not fresh:
            found = self.read_monokernel_off_ref(evals)
            evals = [e for e in evals if e not in found]
        if not (perf or evals):
            self.save()
            return
        tag = f"{check}-{side}"
        p, model, args = self.serve(tag, mono)
        if p is None:
            if perf:
                self.result["perf"][side] = {"error": "server did not start"}
            for name in evals:
                self.result["accuracy"].setdefault(side, {})[name] = {
                    "error": "server did not start"
                }
            self.save()
            return
        try:
            self.routing(tag)
            if perf:
                self.perf(side, model)
            if evals:
                # With the monokernels on, no more requests in flight than the
                # launches cover: wider steps take SGLang's own path, and the score
                # would not be the kernels'. Off, as many as the recipe runs.
                threads = max(self.m["gate_concurrency"], default=1)
                if not mono and "--max-running-requests" in args:
                    threads = int(args[args.index("--max-running-requests") + 1])
                self.evals(side, threads, evals)
        finally:
            self.stop(p)
        if side == "off":
            for name in evals:
                got = self.result["accuracy"]["off"].get(name, {})
                if "score" in got:
                    self.write_monokernel_off_ref(name, got)
            # every measured concurrency, none failed (the dict holds only those)
            off = self.result["perf"].get("off", {})
            if (
                perf
                and off
                and "error" not in off
                and all("error" not in v for v in off.values())
            ):
                self.write_monokernel_off_ref("perf", off)

    def trust_checkouts(self):
        # the checkouts belong to the job's user, not the container's root: git
        # (and so pip's editable install) refuses them otherwise
        self.sh("git config --global --add safe.directory '*'", "setup")

    def run(self):
        a = self.args
        self.trust_checkouts()
        # (its dependencies may move a package the versions below name)
        self.sh(f"pip install -q {SGL_EVAL}", "setup")
        try:
            run_versions = versions(a.pr, a.base, a.mode)
        except Exception as e:  # never the job's failure
            run_versions = {}
            self.log(f"Env not read: {type(e).__name__}: {e}")
        # Preserve Stage-1 provenance in result["versions"]; record Stage-2 separately.
        self.result["speed_versions" if a.speed == "only" else "versions"] = (
            run_versions
        )
        self.log("Env:")
        for name, value in run_versions.items():
            self.log(f"  {name}: {value}")
        kernel_cache: KernelCache | None = None
        try:
            kernel_cache = setup_kernel_cache(
                Path(a.cache),
                self.result["image"],
                toolchain=run_versions,
                log=self.log,
            )
        except OSError as e:
            self.log(f"persistent kernel cache disabled: {type(e).__name__}: {e}")
        with kernel_cache or contextlib.nullcontext():
            if kernel_cache is not None:
                os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(kernel_cache.flydsl)
                os.environ["TRITON_CACHE_DIR"] = str(kernel_cache.triton)
                self.mono_cache_dir = kernel_cache.mono
                self.log(f"kernel cache: {kernel_cache.root}")
            self.save()
            # why the model's server cannot run here, or None
            why = self.model_ready() if self.key != "common" else None
            if a.mode != "weekly":
                # the weekly run sweeps every width
                os.environ["MONO_CI_QUICK_KERNELS"] = "1"
            if a.mode == "pr" and not os.environ.get("CI_FULL"):
                # fast PR gate: single-server e2e + boundary kernel widths
                os.environ["MONO_CI_PR_FAST"] = "1"
            else:
                os.environ.pop("MONO_CI_PR_FAST", None)
            res = self.result["checks"]
            failed = None
            for name in self.checks:
                if a.speed == "only" and name != "server-speed":
                    continue
                if failed:
                    res[name] = {"state": NOT_RUN, "detail": f"`{failed}` failed"}
                    continue
                if (
                    (a.speed, name) == ("later", "server-speed")
                    and self.m.get("concurrency")
                    and not why
                ):
                    self.speed_later = True
                    continue
                t0 = time.time()
                try:
                    state, detail = getattr(self, name.replace("-", "_"))(why)
                except Exception as e:  # an install that failed, a step that raised
                    state, detail = FAIL, f"`{type(e).__name__}: {e}`"
                res[name] = {
                    "state": state,
                    "detail": detail,
                    "seconds": round(time.time() - t0),
                }
                self.log(f"check {name}: {state}: {detail}")
                self.save()
                # A PR test stops at its first failed check: a PR whose server does not
                # start fails in minutes, not after its kernel tests and the base side.
                # The nightly and weekly run every check.
                if state == FAIL and a.mode == "pr":
                    failed = name
            self.image_baked_fixed_on_main()
            self.save()

    def image_baked_fixed_on_main(self):
        """The image's sgl-amd-mono is an older commit: a unit test that fails there
        and passes on main in the same job was fixed after it, and stays failed
        until SGLang's image takes a newer commit. Such failures warn; one main has
        too, or did not pass, still fails."""
        check = self.result["checks"].get("image-baked-mono-unit-tests", {})
        baked = self.result["tests"].get("image-baked-mono-unit-tests", {})
        main = self.result["tests"].get("unit-tests", {})
        failed = baked.get("failed_ids")
        if check.get("state") != FAIL or not failed or baked.get("rc") != 1:
            return
        if set(failed) <= set(main.get("passed_ids") or []):
            check["state"] = WARN
            check["detail"] += (
                f"<br>All {len(failed)} pass on main: fixed after the image's commit"
            )

    # -- the checks (models.CHECKS): each returns (state, detail) ---------------

    def image_baked_mono(self):
        """The sgl-amd-mono inside the SGLang image, the commit the image installs,
        before main replaces it: (its checkout, the head of the check's result:
        the image and that commit), or (None, why it is not there). SGLang can add a field to an op that this commit does not set;
        the two image-baked-mono checks catch it the day the image changes."""
        src = Path(IMAGE_BAKED_MONO_SRC)
        if not (src / "sgl_amd_mono").is_dir():
            return None, f"no sgl-amd-mono in the image ({src})"
        os.environ["SGLANG_AMD_MONO_CACHE_DIR"] = (
            "/tmp/sgl-amd-mono-cache-image-baked-mono"
        )
        return src, image_baked_head(self.result.get("versions", {}))

    def _unit_workers(self) -> int:
        """xdist worker count for ``test/unit``, installing pytest-xdist at most once."""
        if self._unit_workers_cached is not None:
            return self._unit_workers_cached
        if importlib.util.find_spec("xdist") is None:
            self.sh("python3 -m pip install -q pytest-xdist", "setup", timeout=120)
            importlib.invalidate_caches()
        self._unit_workers_cached = (
            min(8, os.cpu_count() or 1)
            if importlib.util.find_spec("xdist") is not None
            else 0
        )
        return self._unit_workers_cached

    def image_baked_mono_unit_tests(self, why):
        """The image's sgl-amd-mono: every test under its test/unit."""
        src, head = self.image_baked_mono()
        if src is None:
            return WARN, head
        name = "image-baked-mono-unit-tests"
        self.pytest(name, ["test/unit"], 1800, src=src, workers=self._unit_workers())
        state, text = tests_result(self.result, name)
        return state, head + text

    def image_baked_mono_server_startup(self, why):
        """The model's server on the image's sgl-amd-mono, monokernels on."""
        src, head = self.image_baked_mono()
        if src is None:
            return WARN, head
        if why:
            return WARN, f"not run: {why}"
        if not all((src / "sgl_amd_mono" / p).is_dir() for p in self.m["packages"]):
            return SKIP, head + "that commit predates this model"
        state, text = self.startup("image-baked-mono-server-startup")
        return state, head + text

    def unit_tests(self, why):
        """Every test under test/unit, in the real image on a GPU node: the verdict
        (the CPU job, cpu_tests.py, is a PR's first look, without AITER). A PR
        fails on the failures it adds: only when the PR has failures does it
        re-run the failing test files on the base branch (falling back to all of
        test/unit if a failure cannot be mapped to a file) and mark failures with
        the same message as the base branch's."""
        a = self.args
        workers = self._unit_workers()
        self.install(a.pr)
        self.pytest("unit-tests", ["test/unit"], 1800, workers=workers)
        mine = self.result["tests"].get("unit-tests", {})
        # rc 1: every test ran and some failed; anything else is not comparable
        if a.mode == "pr" and mine.get("rc") == 1 and mine.get("failed_msgs"):
            targets = base_targets_for(
                Path(a.pr), Path(a.base), sorted(mine["failed_msgs"])
            )
            if targets:
                base_workers = (
                    workers if (len(targets) > 1 or targets == ["test/unit"]) else 0
                )
                try:
                    self.install(a.base)
                    self.pytest(
                        "unit-tests-base",
                        targets,
                        1800,
                        src=a.base,
                        workers=base_workers,
                    )
                except (
                    RuntimeError,
                    ET.ParseError,
                ) as e:  # no base: every failure counts
                    self.log(f"unit-tests on the base branch: {e}")
            theirs = (
                self.result["tests"].get("unit-tests-base", {}).get("failed_msgs") or {}
            )
            mine["known_on_base"] = sorted(
                i
                for i, msg in mine["failed_msgs"].items()
                if same_failure(msg, theirs.get(i))
            )
            self.save()
        return tests_result(self.result, "unit-tests")

    def server_startup(self, why):
        """The PR's (or main's) server with the monokernels on."""
        self.install(self.args.pr)
        if why:
            return WARN, f"not run: {why}"
        state, text = self.startup("server-startup")
        return state, f"TP{self.m.get('tp')}: {text}"

    def server_tests(self, why):
        """The model's server tests in one run. The PR test's stops at the first
        failure: a PR that breaks one is red without the GSM8K and fault tests after
        it, which take up to two hours. The nightly and weekly run them all."""
        if not self.m.get("e2e_tests"):
            return SKIP, "no server tests for this model"
        if why:
            return WARN, f"not run: {why}"
        self.install(self.args.pr)
        self.pytest(
            "server-tests",
            self.m["e2e_tests"],
            self.m.get("server_tests_timeout", 6 * 3600),
            first_failure=self.args.mode == "pr",
        )
        return tests_result(self.result, "server-tests")

    def kernel_tests(self, why):
        """The model's kernel tests; in `common`, the common ones (a PR leaves the TP4
        fault sweep to the nightly)."""
        self.install(self.args.pr)
        if self.key == "common":
            select = PR_COMMON_KERNEL_SELECT if self.args.mode == "pr" else ""
            self.pytest("kernel-tests", COMMON_KERNEL_TESTS, 3600, select=select)
        elif not self.m.get("kernel_tests"):
            return SKIP, "no kernel tests for this model"
        else:
            self.pytest("kernel-tests", self.m["kernel_tests"], 2 * 3600)
        return tests_result(self.result, "kernel-tests")

    def base_has_package(self):
        """Whether the base branch has the model's packages (not a new model)."""
        return all(
            (Path(self.args.base) / "sgl_amd_mono" / p).is_dir()
            for p in self.m["packages"]
        )

    def kernel_speed(self, why):
        """The model's kernel timing scripts: the timings are shown, not judged; a
        script of the PR that exits non-zero fails the check. A PR
        whose job also measures server-speed (its code changed) times the base
        branch too."""
        a = self.args
        if not self.m.get("microbench"):
            return WARN, "no kernel timing script for this model in CI yet"
        self.install(a.pr)
        self.timing("pr", a.pr)
        sides = "the PR" if a.mode == "pr" else "main"
        if a.mode == "pr" and "server-speed" in self.checks and self.base_has_package():
            try:
                self.install(a.base)
                self.timing("base", a.base)
                sides = "the base branch and the PR"
            except RuntimeError as e:  # server-speed fails on it, not this check
                self.log(f"kernel-speed on the base branch: {e}")
        bad = [x["cmd"] for x in self.result["kernel_speed"]["pr"] if x["rc"]]
        if bad:
            return FAIL, f"failed: `{bad[0]}`"
        return PASS, f"{len(self.m['microbench'])} script(s) on {sides}; output below"

    def server_speed(self, why):
        """The speed test (each after an untimed pass of the same load). A PR: the
        base branch, then the PR, monokernels on. The nightly: main against the
        monokernel-off reference; the weekly run measures that reference."""
        a = self.args
        if not self.m.get("concurrency"):
            return WARN, "no speed test for this model in CI yet"
        if why:
            return WARN, f"not run ({why}): author-provided InferenceX results needed"
        if a.mode == "pr":
            base = self.base_has_package()
            self.result["baseline"] = (
                "base branch, monokernels on" if base else "monokernels off (new model)"
            )
            if base:
                self.install(a.base)
                self.side("server-speed", "base", True, perf=True)
            self.install(a.pr)
            if not base:
                # a new model's speed baseline is SGLang's own path
                self.side("server-speed", "off", False, perf=True)
                self.result["perf"]["base"] = self.result["perf"].pop("off")
            self.side("server-speed", "on", True, perf=True)
        else:
            self.install(a.pr)
            self.side("server-speed", "on", True, perf=True)
            if a.mode == "weekly":
                # the reference the nightly and the PR test read until next week
                self.side("server-speed", "off", False, perf=True, fresh=True)
            else:
                self.read_monokernel_off_ref([], perf=True)
        state, text, _ = speed_result(self.key, self.result)
        return state, text

    def server_accuracy(self, why):
        """The model's benchmarks (``models.evals_for``) with the monokernels on,
        against off: the monokernel-off reference, which the weekly run measures and
        the PR test and the nightly run themselves for a benchmark the reference
        lacks (a new model, or a recipe changed since the weekly run)."""
        a = self.args
        # CI_EXTRA: the run-ci-extra label
        self.result["extra"] = bool(os.environ.get("CI_EXTRA"))
        evals = evals_for(self.m, a.mode, self.result["extra"])
        if not evals:
            return WARN, "no accuracy benchmarks for this model in CI yet"
        if why:
            return WARN, f"not run ({why}): author-provided results needed"
        self.install(a.pr)
        self.side("server-accuracy", "on", True, evals=evals)
        if a.mode != "weekly":
            # no off side where it cannot change the verdict: the on side failed,
            # or the nightly holds the score to the model's fixed baseline
            on = self.result["accuracy"].get("on", {})
            floor = self.m.get("baseline", {}) if a.mode == "nightly" else {}
            evals = [
                e for e in evals if "score" in on.get(e, {}) and floor.get(e) is None
            ]
        self.side(
            "server-accuracy", "off", False, evals=evals, fresh=a.mode == "weekly"
        )
        return accuracy_result(self.key, self.result)

    # -- what the checks share ------------------------------------------------

    def startup_error(self, side):
        """The line of the server's log that says why it stopped: the last
        exception or error line, else its last line."""
        try:
            lines = (self.logs / f"{side}.log").read_text(errors="replace")
        except OSError:
            return "no server log"
        lines = [x.strip() for x in lines.splitlines() if x.strip()]
        for x in reversed(lines):
            if re.search(r"(Error|Exception|error:|Traceback|exit code)", x):
                return x[-300:]
        return lines[-1][-300:] if lines else "empty server log"

    def startup(self, side):
        """A server with the monokernels on (the installed package): it starts, logs
        its routing lines and answers ``STARTUP_REQUESTS`` short requests.
        (PASS or FAIL, what it found)."""
        p, model, _ = self.serve(side, mono=True)
        if p is None:
            why = getattr(self, "start_failure", "")
            if not why.startswith("not ready"):
                why = self.startup_error(side)
            return FAIL, f"the server did not start: {why}"
        try:
            self.routing(side)
            bad = []
            for i in range(STARTUP_REQUESTS):
                try:
                    r = requests.post(
                        f"http://127.0.0.1:{PORT}/generate",
                        json={
                            "text": f"Question {i}: what is {i + 17} * 3? Answer:",
                            "sampling_params": {
                                "max_new_tokens": 64,
                                "temperature": 0,
                            },
                        },
                        timeout=600,
                    )
                    if not (r.ok and r.json().get("text")):
                        bad.append(f"request {i}: HTTP {r.status_code}")
                except requests.RequestException as e:
                    bad.append(f"request {i}: {type(e).__name__}")
            if bad:
                return FAIL, "; ".join(bad[:3])
            routes = self.result["routing"].get(side)
            if not routes:
                return (
                    FAIL,
                    "no monokernel routing logged: every step ran SGLang's own path",
                )
            return PASS, f"{STARTUP_REQUESTS} requests answered; " + "; ".join(
                f"`{x}`" for x in routes
            )
        finally:
            self.stop(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pr", required=True, help="the PR's checkout")
    ap.add_argument("--base", required=True, help="the base branch's checkout")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--cache",
        required=True,
        help="persistent: pip, datasets, kernel caches, the monokernel-off reference",
    )
    ap.add_argument(
        "--checks",
        default="",
        help=f"the job's checks, comma-separated: {', '.join(CHECKS)}",
    )
    ap.add_argument("--mode", choices=("pr", "nightly", "weekly"), default="pr")
    ap.add_argument(
        "--speed",
        choices=("with", "later", "only"),
        default="with",
        help="server-speed: with the other checks; left to a later whole-node job "
        f"(exit code {SPEED_LATER} if it has to run); or that job: only it, added "
        "to the result.json in --out",
    )
    args = ap.parse_args()
    if args.model != "common" and args.model not in MODELS:
        sys.exit(f"unknown model {args.model}")
    unknown = set(args.checks.split(",")) - {*CHECKS, ""}
    if unknown:
        sys.exit(f"unknown checks {sorted(unknown)}; known: {', '.join(CHECKS)}")
    run = Run(args)
    if not run.checks:
        sys.exit(f"--checks names no check: {args.checks!r}")
    try:
        run.run()
    except Exception as e:  # report what ran; the report marks the error
        run.result["error"] = f"{type(e).__name__}: {e}"
        run.log(run.result["error"])
    finally:
        if not run.speed_later or "error" in run.result:
            run.result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        run.save()
    if run.speed_later and "error" not in run.result:
        sys.exit(SPEED_LATER)


if __name__ == "__main__":
    main()
