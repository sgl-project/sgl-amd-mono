# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's monokernel builds compiled in worker processes (``common.prebuild``).

The target's and the DSpark draft's ``_build`` compile every width's K1, K2 and K2i
one at a time before the server is ready. ``run`` sends the same builds to the
worker pool first and hands their objects to the runner's launchers; a launcher with
an object skips ``precompile``'s compile, and any failure leaves it to compile there
as before. Every rank lists the same builds in the same order (the collectives of
``load_agreed`` need that); each submits them from its own width onwards, so ranks
that share a kept directory (``SGLANG_AMD_MONO_PREBUILD_DIR``) split the compile.

The launchers come from the cached ``*_of`` functions, which the runner calls as
well: the launcher a worker's object is loaded into is the one the runner launches.

A kept directory also gets the plan (``common.prebuild_plan``), from which a host
without GPUs builds the same objects for a later start.
"""

from __future__ import annotations

import functools
import time

import msgspec

from sgl_amd_mono.common import prebuild as pb
from sgl_amd_mono.common import prebuild_plan

from .gfx950.indexer.k2i import build_k2i
from .gfx950.layer import MonoBuild, build_mono_ffn, build_mono_k1, build_mono_k2

K1 = f"{__name__}:k1"
K2 = f"{__name__}:k2"
FFN = f"{__name__}:ffn"
K2I = f"{__name__}:k2i"


@functools.cache
def k1_of(build: MonoBuild):
    return build_mono_k1(build)


@functools.cache
def k2_of(build: MonoBuild):
    return build_mono_k2(build)


@functools.cache
def ffn_of(build: MonoBuild):
    return build_mono_ffn(build)


@functools.cache
def k2i_of(tokens: int):
    return build_k2i(tokens)


def k1(**fields):
    return k1_of(MonoBuild(**fields))


def k2(**fields):
    return k2_of(MonoBuild(**fields))


def ffn(**fields):
    return ffn_of(MonoBuild(**fields))


def k2i(tokens: int):
    return k2i_of(int(tokens))


def job(builder: str, build: MonoBuild) -> tuple[str, dict]:
    return builder, msgspec.structs.asdict(build)


def run(runner, widths: dict, group, start: int, spec: str) -> dict | None:
    """Build ``widths`` (``{width: precompile's keywords}``) in the worker pool and hand
    the objects to ``runner``'s launchers. ``start``: this rank's first width. Returns
    the counts, or None when the ranks compile in place."""
    if not pb.enabled():
        return None
    order = list(widths)
    entries = [e for m in order for e in runner.builds(m, **widths[m])]
    pool = pb.shared_pool(runner.tp, tag=spec)
    if not pb.agree_all(group, pool is not None):
        pb.close_shared_pool()
        return None
    try:
        if not pool.temporary and runner.rank == 0:
            prebuild_plan.write(pool.dir, spec, runner.tp, entries)
        t0 = time.time()
        mine = [
            e
            for m in order[start:] + order[:start]
            for e in runner.builds(m, **widths[m])
        ]
        for builder, kw in mine:
            pool.submit(builder, kw)
        names = [pb.job_name(builder, kw) for builder, kw in entries]
        res = pool.wait(names, timeout=pb.wait_timeout())
        st = pb.load_agreed(
            group, [(b, kw, n) for (b, kw), n in zip(entries, names)], res
        )
        kept = sum(1 for n in set(names) if (res.get(n) or {}).get("cached"))
        pb._say(
            f"{spec}: {st['attached']} of {len(entries)} launchers loaded, "
            f"{st['failed']} compile here, {st['warmed']} in FlyDSL's cache; "
            f"{kept} of {len(set(names))} builds were in {pool.dir} already; "
            f"{time.time() - t0:.0f} s ({pool.stats()})"
        )
        return st
    finally:
        pb.close_shared_pool()
