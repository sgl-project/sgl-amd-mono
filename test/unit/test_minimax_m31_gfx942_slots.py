# SPDX-License-Identifier: Apache-2.0
"""How the routed experts' slots share the grid's CTAs on gfx942 (``minimax_m31/gfx942/
stages/experts.py::slot_ctas``), on CPU.

A step's number of slots is known when the launch runs, so a slot's CTAs are worked
out in the kernel, and a card's tests only meet the numbers of slots of their steps.
Here the kernel's own arithmetic runs on Python integers (the stage's ``fx`` replaced
by one whose ``Int32``, ``min`` and ``max`` are Python's) for every number of slots a
step can have: a CTA no slot has would run no task, one two slots have a task twice.
"""

import importlib.util
import os
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("flydsl", "aiter")),
    reason="needs FlyDSL and AITER",
)


@pytest.fixture()
def slots(monkeypatch):
    """``slot_ctas`` on Python integers: (grid, slots) -> every slot's (first CTA, the
    next slot's)."""
    if os.environ.get("SGLANG_AMD_MONO_ARCH") != "gfx942":
        pytest.skip("the stage is imported in a gfx942 process (SGLANG_AMD_MONO_ARCH)")
    from sgl_amd_mono.minimax_m31.gfx942.stages import experts

    monkeypatch.setattr(experts, "fx", SimpleNamespace(Int32=int, min=min, max=max))
    return lambda grid, n: [experts.slot_ctas({"grid": grid}, n, u) for u in range(n)]


def _grids():
    """The grid the layer is served on, which is the largest a key may name, the
    smallest, and one between."""
    from sgl_amd_mono.minimax_m31.gfx942.layout import GRID, SEAM_TASKS

    return (SEAM_TASKS, 256, GRID)


def _counts(grid):
    from sgl_amd_mono.minimax_m31.gfx942.layout import WIDTHS, max_slots

    return range(1, min(max_slots(max(WIDTHS)), grid) + 1)


def test_the_slots_tile_the_grid(slots):
    """The slots' CTAs follow each other from the grid's first CTA to its last, so a
    CTA is one slot's; a slot has ``grid // slots`` CTAs or one more, and ``grid %
    slots`` of them have the one more."""
    for grid in _grids():
        for n in _counts(grid):
            runs = slots(grid, n)
            k, more = divmod(grid, n)
            assert runs[0][0] == 0 and runs[-1][1] == grid, (grid, n)
            assert all(a[1] == b[0] for a, b in zip(runs, runs[1:])), (grid, n)
            sizes = [c1 - c0 for c0, c1 in runs]
            assert set(sizes) <= {k, k + 1}, (grid, n)
            assert sizes.count(k + 1) == more, (grid, n)


def test_the_slots_with_a_cta_more_are_one_run_on_the_ctas_with_shared_work(slots):
    """The slots with a CTA more are consecutive. Their CTAs begin at or before the
    first CTA with a shared-expert up task, and at the grid's first CTA unless they
    end by the last CTA with a shared-expert down task: none is spent past those
    CTAs while one of those CTAs before them is left to a smaller slot. Short of
    that they are as far up the grid as it allows: they begin less than a slot
    before the first CTA with a shared-expert up task, or end less than a slot
    before the last with a shared-expert down task."""
    from sgl_amd_mono.minimax_m31.gfx942.layout import SEAM_TASKS, SHARED_UP_BASE

    for grid in _grids():
        for n in _counts(grid):
            runs = slots(grid, n)
            k = grid // n
            larger = [u for u, (c0, c1) in enumerate(runs) if c1 - c0 == k + 1]
            if not larger:
                continue
            assert larger == list(range(larger[0], larger[-1] + 1)), (grid, n)
            first, last = runs[larger[0]][0], runs[larger[-1]][1]
            assert first <= SHARED_UP_BASE, (grid, n)
            assert first == 0 or last <= SEAM_TASKS, (grid, n)
            assert first == 0 or SHARED_UP_BASE - first < k or SEAM_TASKS - last < k, (
                grid,
                n,
            )


def test_the_served_grid_at_some_numbers_of_slots(slots):
    """The grid the layer is served on: 52 slots are 44 of 6 CTAs on the first 264
    CTAs and 8 of 5 on the rest; of 20 slots the four of 16 CTAs are those from the
    CTAs with a shared-expert up task on; 38 slots divide the grid."""
    from sgl_amd_mono.minimax_m31.gfx942.layout import (
        GRID,
        SHARED_UP_BASE,
        SHARED_UP_TASKS,
    )

    sizes = [c1 - c0 for c0, c1 in slots(GRID, 52)]
    assert sizes == [6] * 44 + [5] * 8
    runs = slots(GRID, 20)
    assert [c1 - c0 for c0, c1 in runs] == [15] * 4 + [16] * 4 + [15] * 12
    assert (
        runs[4][0] <= SHARED_UP_BASE and runs[7][1] >= SHARED_UP_BASE + SHARED_UP_TASKS
    )
    assert [c1 - c0 for c0, c1 in slots(GRID, 38)] == [8] * 38
