# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.3-Flash expert-major MoE under expert parallel on gfx942 (MI300X), on
CPU: its LDS budget at the two served widths, the polls that stage a unit's columns,
the up/gate task split, and a model of the route table every workgroup builds (each
of the rank's experts' row mask, a scan in expert order, the units and their picks):
every (row, slot) the rank holds is one column of one unit, a unit's rows ascend, and
no unit is wider than a tile's columns. That the stages give each row the row-major
stages' bytes is the on-card check's to show
(``check_layer_gfx942.py --check-major``)."""

import random

import pytest

from sgl_amd_mono.glm53_flash.gfx942 import layout as L
from sgl_amd_mono.glm53_flash.gfx942.config import (
    ACT_BLOCK,
    HIDDEN,
    MOE_SLOTS,
    N_EXPERTS,
    TOP_K,
)
from sgl_amd_mono.glm53_flash.gfx942.tiles import (
    BLOCKS,
    POLL_MAX,
    THREADS,
    UG_TILE,
)

EP = dict(experts=72, shared_inter=512)
INTER = 2048


@pytest.mark.parametrize("rows", [6, 12])
@pytest.mark.parametrize("kda", [True, False])
def test_the_launch_fits_the_lds(rows, kda):
    plan = L.lds_plan(
        rows, 4, INTER, kda=kda, verify=6 if kda else 1, grouped=True, **EP
    )
    cap = L.ep_unit_rows(rows)
    assert cap == rows  # at the served widths an expert is one unit
    assert plan["work_bytes"] <= L.LDS_BYTES
    # a unit's rows' FP8 input; their FP8 mid and the tile's term of every (row, slot)
    assert plan["x"]["xq"] == cap * HIDDEN // 4
    assert plan["x"]["down"] == cap * INTER // 4 + rows * MOE_SLOTS * (HIDDEN // BLOCKS)
    assert plan["MISC_WORDS"] >= 8 + cap * HIDDEN // ACT_BLOCK
    assert plan["RT_WORDS"] == L.ep_route_words(rows, 72)
    # the row-major launch's plan is the one it had
    rows_plan = L.lds_plan(rows, 4, INTER, kda=kda, verify=6 if kda else 1, **EP)
    assert rows_plan["RT_WORDS"] == 0 and rows_plan["x"]["xq"] == HIDDEN // 4
    # the same scratch and peer buffers either way
    assert L.layout(rows, 4, INTER, kda=kda, grouped=True, **EP) == L.layout(
        rows, 4, INTER, kda=kda, **EP
    )


def test_experts_sliced_by_tp_have_no_expert_major_stages():
    with pytest.raises(AssertionError, match="expert parallel only"):
        L.lds_plan(12, 4, 512, kda=True, grouped=True, verify=6)
    with pytest.raises(AssertionError, match="expert parallel only"):
        L.stage_tasks(12, 512, 4, kda=True, grouped=True)


@pytest.mark.parametrize("cap", [2, 6, 8, 12, 16])
def test_the_staging_polls_cover_a_units_columns_once(cap):
    xq = L.ep_xq_chunks(cap)
    assert xq[0] == (0, 1)  # a unit of one row polls what the row-major task polls
    assert [j for j0, j1 in xq for j in range(j0, j1)] == list(range(cap))
    row_specs = HIDDEN // 4 // THREADS + 1
    assert all((j1 - j0) * row_specs <= POLL_MAX for j0, j1 in xq)
    for k in (INTER, 512):
        mid = L.ep_mid_chunks(cap, k)
        assert [j for j0, j1, _ in mid for j in range(j0, j1)] == list(range(cap))
        for j0, j1, q in mid:
            # q two-word loads a thread hold the columns' words; their scales a thread
            assert (j1 - j0) * (k // 8) <= q * THREADS < (j1 - j0) * (k // 8) + THREADS
            assert (j1 - j0) * (k // ACT_BLOCK) <= THREADS and q + 1 <= POLL_MAX
        assert mid[0][2] == 1


@pytest.mark.parametrize("tasks", [0, 1, 32, 160, 255, 256, 257, 6176, 9248])
def test_the_up_gate_split_partitions_the_tasks_in_equal_shares(tasks):
    end = 0
    for cta in range(BLOCKS):
        lo, hi = L.ep_ug_split(cta, tasks, BLOCKS)
        assert lo == end and tasks // BLOCKS <= hi - lo <= -(-tasks // BLOCKS)
        end = hi
    assert end == tasks


def _route_table(sel, first, n_local, cap):
    """The route table as the kernel builds it from the picks ``sel`` ([rows][8]
    expert ids, a row's slots 1 .. 8): (units, picks). A unit is (index among the
    rank's experts, rows, first pick); a pick is row * MOE_SLOTS + slot."""
    rows = len(sel)
    mask = [0] * n_local
    for s in range(rows):
        for k in range(TOP_K):
            i = sel[s][k] - first
            if 0 <= i < n_local:
                mask[i] |= 1 << s
    # the exclusive scan of (picks | units << 16) in expert order
    units, picks, poff, acc = [], [None] * (rows * TOP_K), [0] * n_local, 0
    for i in range(n_local):
        cnt = bin(mask[i]).count("1")
        poff[i] = acc & 0xFFFF
        for j in range(-(-cnt // cap)):
            units.append((i, min(cnt - j * cap, cap), poff[i] + j * cap))
        acc += cnt | (-(-cnt // cap) << 16)
    assert acc >> 16 == len(units)
    for s in range(rows):
        for k in range(TOP_K):
            i = sel[s][k] - first
            if 0 <= i < n_local:
                below = bin(mask[i] & ((1 << s) - 1)).count("1")
                assert picks[poff[i] + below] is None
                picks[poff[i] + below] = s * MOE_SLOTS + k + 1
    return units, picks


def _routings(rows, rng):
    every = list(range(N_EXPERTS))
    yield "random", [rng.sample(every, TOP_K) for _ in range(rows)]
    same = rng.sample(every, TOP_K)
    yield "same", [rng.sample(same, TOP_K) for _ in range(rows)]
    yield "one rank", [rng.sample(range(72, 144), TOP_K) for _ in range(rows)]
    pool = rng.sample(every, 12)
    yield "pool", [rng.sample(pool, TOP_K) for _ in range(rows)]
    apart = rng.sample(every, rows * TOP_K)
    yield "disjoint", [apart[s * TOP_K : (s + 1) * TOP_K] for s in range(rows)]


@pytest.mark.parametrize("rows", [6, 12, 16])
def test_every_pick_the_rank_holds_is_one_column_of_one_unit(rows):
    rng = random.Random(rows)
    cap = L.ep_unit_rows(rows)
    for _ in range(40):
        for name, sel in _routings(rows, rng):
            for rank in range(4):
                first = rank * 72
                units, picks = _route_table(sel, first, 72, cap)
                assert len(units) <= L.ep_units_max(rows, 72), (name, rank)
                held = {
                    s * MOE_SLOTS + k + 1
                    for s in range(rows)
                    for k in range(TOP_K)
                    if first <= sel[s][k] < first + 72
                }
                seen = []
                for i, n, at in units:
                    assert 1 <= n <= min(cap, 16), (name, rank)
                    col = picks[at : at + n]
                    # the unit's rows pick its expert, in ascending row order
                    assert all(
                        sel[p // MOE_SLOTS][p % MOE_SLOTS - 1] == first + i for p in col
                    )
                    assert [p // MOE_SLOTS for p in col] == sorted(
                        p // MOE_SLOTS for p in col
                    )
                    seen += col
                assert sorted(seen) == sorted(held) and len(seen) == len(held)
                # units in expert order; an expert's units are its rows in order
                assert [u[0] for u in units] == sorted(u[0] for u in units)
                if cap >= rows:
                    assert len(units) == len(
                        {sel[p // MOE_SLOTS][p % MOE_SLOTS - 1] for p in held}
                    )
                # the up/gate tasks: the shared expert's tiles, then the routed units'
                tasks = -(-rows // cap) * (512 // UG_TILE) + len(units) * (
                    INTER // UG_TILE
                )
                assert L.ep_ug_split(BLOCKS - 1, tasks, BLOCKS)[1] == tasks
