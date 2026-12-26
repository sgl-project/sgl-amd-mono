# SPDX-License-Identifier: Apache-2.0
"""The test fault injection (``SGLANG_AMD_MONO_FAULT_INJECT``, the hook of the fail-stop tests) for the launches
of two requests that are written by hand: ``post_launch.py`` and ``draft_ffn.py``. It is what the span assembler
does for the launches it assembles (``assembler.assemble``), from the same build constant
(``span_runtime.FAULT``: rank, guard site, launches of the family before the stall):

- the injection is in the build's key and in its kernel's name (``key``, ``tag``): a fault build never takes a
  served kernel's place, nor its entry of the compile cache;
- the launch's guard carries the stall at that site, armed on that rank alone once that many launches of the
  family have run (``scope``); the family's first epoch is in its epoch buffer for the count (``arm``);
- the guard's sites are recorded with the part of the launch that owns each (``at``, ``sites``): the kernel test
  names the wait it injects at.

A served build -- the variable is not set, ``span_runtime.FAULT`` is None -- has the guard it has without this
module, and none of the rest.
"""

import contextlib

from sgl_amd_mono.common import guard

from . import span_runtime as LR

# kernel name -> {guard site: {"group", "label"}}: the fault builds traced in this process
SITES: dict = {}


def key() -> tuple:
    """What the injection adds to a build's key (nothing for a served build)."""
    return () if LR.FAULT is None else (("fault", LR.FAULT),)


def tag() -> str:
    """... and to its kernel's name."""
    return "" if LR.FAULT is None else "_fault" + "_".join(map(str, LR.FAULT))


def sites(name: str) -> dict:
    """The guard sites of the kernel ``name``: filled when a fault build of it traces, {} otherwise."""
    return SITES.setdefault(name, {})


@contextlib.contextmanager
def scope(name: str, epoch, **peers):
    """``guard.scope`` of the launch's guard on ``epoch`` (``peers``: ``guard.Guard``'s own, peers, rank, npes
    and flags_offset), around the trace of the kernel ``name``."""
    if LR.FAULT is None:
        with guard.scope(guard.Guard(epoch, **peers)):
            yield
        return
    rank, site, after = LR.FAULT
    gd = LR.LayerGuard(
        epoch,
        **peers,
        fault_site=site,
        fault_after=after,
        fault_rank=rank,
        rank_now=peers["rank"],
    )
    tr = LR.Trace()
    LR._TRACE.append(tr)
    try:
        with guard.scope(gd):
            yield
    finally:
        LR._TRACE.pop()
        sites(name).update(tr.sites)


def at(group: str, label: str = "") -> None:
    """Trace time, in a fault build: the guard sites handed out from here on are ``group``'s (``label``: the
    wait). Nothing in a served build."""
    tr = LR.current_trace()
    if tr is not None:
        tr.stack[-1] = (group, label)


def arm(epoch, e0: int) -> None:
    """Host side: the family's first epoch ``e0`` into its epoch buffer, from which a fault build counts the
    family's launches (``span_runtime.FAULT_E0_WORD``). A served family's word stays 0."""
    if LR.FAULT is not None:
        epoch[LR.FAULT_E0_WORD] = e0
