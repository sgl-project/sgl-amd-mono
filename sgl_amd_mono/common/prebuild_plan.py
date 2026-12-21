# SPDX-License-Identifier: Apache-2.0
"""A prebuild plan: the builds a serving process asked the pool for, kept beside their
objects so that a host without GPUs can build them for a later start.

A serving process that keeps its objects (``SGLANG_AMD_MONO_PREBUILD_DIR``) writes
``plan-<spec>-tp<N>.json`` into its object directory. On a CPU host with the same
image and package::

    SGLANG_AMD_MONO_PREBUILD_DIR=/some/dir python -m sgl_amd_mono.common.prebuild_plan PLAN

builds the plan's objects into ``/some/dir/<digest>/``; copy that directory into the
GPU host's ``SGLANG_AMD_MONO_PREBUILD_DIR`` and its next start loads them instead of
compiling. The plan keeps the serving process's codegen environment, which is part of
the directory's digest, and this module restores it before anything reads it; a host
whose sources, FlyDSL or target still give another digest is refused, since nothing
would load its objects.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from sgl_amd_mono.common import prebuild as pb

VERSION = 1


def path(out_dir: str, spec: str, tp: int) -> str:
    return os.path.join(out_dir, f"plan-{spec}-tp{tp}.json")


def write(out_dir: str, spec: str, tp: int, entries) -> str:
    """Write the plan of ``entries`` (``(builder, kwargs)``) into ``out_dir``."""
    doc = {
        "version": VERSION,
        "spec": spec,
        "tp": tp,
        "digest": pb._sources_digest(),
        "env": {k: os.environ.get(k) for k in pb._CODEGEN_ENV},
        "jobs": [[builder, kw] for builder, kw in entries],
    }
    p = path(out_dir, spec, tp)
    tmp = f"{p}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f)
    os.replace(tmp, p)
    return p


def build(plan: dict, workers: int | None = None, timeout: float | None = None) -> dict:
    """Build ``plan``'s jobs into ``SGLANG_AMD_MONO_PREBUILD_DIR``; the counts.

    Call ``restore_env`` first, in a process that has not imported the package's
    ``arch`` yet."""
    if not os.environ.get(pb.DIR_ENV):
        raise SystemExit(f"set {pb.DIR_ENV} to the directory the objects go to")
    digest = pb._sources_digest()
    if digest != plan["digest"]:
        raise SystemExit(
            f"this host's sources, FlyDSL or target give digest {digest}, the plan's is "
            f"{plan['digest']}: nothing would load these objects"
        )
    pool = pb.Pool(workers or pb._default_workers(1), tag="plan")
    try:
        names = [pool.submit(builder, kw) for builder, kw in plan["jobs"]]
        res = pool.wait(names, timeout=timeout)
    finally:
        pool.shutdown()
    got = list(res.values())
    return dict(
        dir=pool.dir,
        jobs=len(set(names)),
        built=sum(1 for r in got if r and "path" in r and not r.get("cached")),
        cached=sum(1 for r in got if r and r.get("cached")),
        warmed=sum(1 for r in got if r and r.get("warmed")),
        failed=sorted({n for n, r in res.items() if not r or "error" in r}),
    )


def restore_env(plan: dict) -> None:
    for k, v in plan["env"].items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("plan")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    with open(a.plan) as f:
        plan = json.load(f)
    if plan.get("version") != VERSION:
        raise SystemExit(
            f"plan version {plan.get('version')}, this module reads {VERSION}"
        )
    restore_env(plan)
    st = build(plan, a.workers)
    print(json.dumps({k: (v[:20] if k == "failed" else v) for k, v in st.items()}))
    return 1 if st["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
