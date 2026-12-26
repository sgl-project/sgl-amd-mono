# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.3 gfx942 sliced top-k plan on CPU: ``test_glm53_select.py`` for
``gfx942/layout.py``, where a selecting CTA holds at most 8,192 radix keys (gfx942's
64 KB of LDS a workgroup) and a row of more keys than 64 such slices takes up to 128.
On Python ints: at the served 1M context every width's slices are 8,192 keys; a row
of up to 64 x 8,192 keys has the slices gfx950's layout gives it; the slices tile a
row's keys once, none empty, each within a slice's keys; rows whose slices do not
interleave take runs of 64 or 128 tasks, whole rows a round of the grid; and the
slice tasks cover every row's 128 slices. The scoring runs of a request whose every
workgroup has one: they tile its pages once, differ by at most a page, and the longer
ones come first, so the last runs (the uk workgroups') are the shorter. And from 4
rows, where a slice sums the histograms of the scoring runs its keys touch, no slice
touches more runs than ``slice_score_runs`` lets it read."""

import importlib
from pathlib import Path

import pytest

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.glm53.gfx942 import layout as L
from sgl_amd_mono.glm53.gfx942.admission import WIDTHS
from sgl_amd_mono.glm53.gfx942.tiles import THREADS
from sgl_amd_mono.glm53.gfx950 import layout as L950

MAX_SEQ = 1 << 20
KEYS = L.INDEX_SEL_SLICE_KEYS
CHUNK = THREADS * L.INDEX_SEL_ITEMS
BLOCK = 64
TOPK = 2048
# the X regions the other stages leave the selection at 2, 4, 8, 12 and 16 rows
# (words): the split tile, the four staged rows, at 8 rows the wide launch's expert
# jobs (a dense layer's slots; an MoE layer's and, past them, each expert's first
# pick), at 12 rows the four staged rows again (its expert jobs follow half of each
# row's K), and at 16 rows those jobs: half of each row's K, then the expert groups
ROOMS = {2: (11808,), 4: (12288,), 8: (12906, 13162), 12: (12288,), 16: (12482,)}
CASES = [(rows, room) for rows in WIDTHS for room in ROOMS[rows]]
BOUNDS = [1, 2, 2047, 2048, 2049, KEYS, KEYS + 1, 65535, 65536, 65537, 100003, 131072,
          262144, 262145, 524288, 524289, 786433, MAX_SEQ - 1, MAX_SEQ]  # fmt: skip


def _keys(max_seq, rows, room=None):
    """A slice's keys in ``room`` words of X (default: the width's smallest)."""
    room = min(ROOMS[rows]) if room is None else room
    return L.slice_keys(max_seq, rows, BLOCK, THREADS, room, TOPK)


@pytest.mark.parametrize("rows,room", CASES)
def test_a_slice_of_the_served_context_is_8192_keys(rows, room):
    keys = _keys(MAX_SEQ, rows, room)
    assert keys == 8192 == MAX_SEQ // L.INDEX_SEL_SLICES
    # the selection (its keys, block ids, bins and lists) inside the other stages' X
    assert L.paged_select_lds(keys, BLOCK)[3] + TOPK <= room
    # and no more keys would fit it
    assert L.paged_select_lds(keys + CHUNK, BLOCK)[3] + TOPK > room


@pytest.mark.parametrize("rows,room", CASES)
@pytest.mark.parametrize("max_seq", [4096, 202752, 300032, 524288])
def test_a_context_of_up_to_64_slices_keeps_gfx950s_slice_keys(max_seq, rows, room):
    assert _keys(max_seq, rows, room) == L950.slice_keys(
        max_seq, rows, BLOCK, THREADS, room, TOPK
    )


@pytest.mark.parametrize("rows", WIDTHS)
@pytest.mark.parametrize("bound", BOUNDS + list(range(3, MAX_SEQ, 7919)))
def test_slices_tile_a_rows_keys_once_in_position_order(bound, rows):
    keys = _keys(MAX_SEQ, rows)
    n, per = L.select_slices(bound, rows, keys)
    assert 1 <= n <= L.INDEX_SEL_SLICES
    # slice c takes keys [c * per, min((c + 1) * per, bound)): each nonempty, all taken
    assert (n - 1) * per < bound <= n * per
    # a slice's keys fit its LDS and its counts 16 bits
    assert per <= keys < 1 << 16
    # a slice per INDEX_SEL_SLICE_KEYS keys up to one round of the grid, then the
    # fewest slices that hold their keys
    most = L.round_slices(rows)
    assert n == max(min(-(-bound // KEYS), most), -(-bound // keys))
    if bound <= L.INDEX_ROUND_SLICES * keys and n <= most:
        # gfx950's slices of the row, were its slices this small
        assert (n, per) == L950.select_slices(bound, rows, keys)


@pytest.mark.parametrize("rows", WIDTHS)
def test_rows_that_do_not_interleave_take_whole_rounds(rows):
    keys = _keys(MAX_SEQ, rows)
    stages = L.stage_tasks(rows, 8, 2048, with_indexer=True, index_max_seq=MAX_SEQ)
    slice_tasks = dict(stages)["index_slice"]
    for bound in BOUNDS:
        n, _ = L.select_slices(bound, rows, keys)
        if n * rows <= BLOCKS:
            continue  # the rows' slices interleave: task c * rows + row
        run = 1 << L.slice_run_shift(n)
        assert run in (L.INDEX_ROUND_SLICES, L.INDEX_SEL_SLICES) and n <= run
        # whole rows a round of the grid, every row's run inside the stage's tasks
        assert BLOCKS % run == 0 and rows * run <= slice_tasks
    assert L.slice_run_shift(1) == L.slice_run_shift(64) == 6
    assert L.slice_run_shift(65) == L.slice_run_shift(128) == 7


def test_two_rows_always_interleave():
    # 2 rows' slices are one round of the grid at every length of a row, the longest
    # included: the launch of 2 rows has no run of tasks a row
    keys = _keys(MAX_SEQ, 2)
    most = max(L.select_slices(bound, 2, keys)[0] for bound in BOUNDS)
    assert most == L.INDEX_SEL_SLICES and 2 * most <= BLOCKS


def test_an_empty_row_has_one_slice():
    assert all(
        L.select_slices(0, rows, _keys(MAX_SEQ, rows)) == (1, 0) for rows in WIDTHS
    )


@pytest.mark.parametrize("rows", WIDTHS)
def test_slice_tasks_cover_every_rows_slices_between_score_and_split(rows):
    stages = L.stage_tasks(rows, 8, 2048, with_indexer=True, index_max_seq=MAX_SEQ)
    tasks = dict(stages)
    assert tasks["index_slice"] == rows * L.INDEX_SEL_SLICES
    assert BLOCKS % L.INDEX_SEL_SLICES == 0 == BLOCKS % L.INDEX_ROUND_SLICES
    assert tasks["index_score"] == BLOCKS
    assert tasks["index_key"] == rows
    order = [name for name, _ in stages]
    chain = ["q_norm", "index_key", "index_q", "index_qh", "index_score",
             "index_slice", "split"]  # fmt: skip
    assert [order.index(name) for name in chain] == sorted(
        order.index(name) for name in chain
    )


@pytest.mark.parametrize("runs", [124, 248, 252])
def test_scoring_runs_tile_a_requests_pages_the_longer_ones_first(runs):
    for pages in [runs, runs + 1, 2 * runs - 1, 2 * runs, 2048, 5469, 16384] + list(
        range(runs, 6 * runs, 37)
    ):
        starts = [L.score_run_pages(r, pages, runs) for r in range(runs + 1)]
        sizes = [b - a for a, b in zip(starts, starts[1:])]
        # every page once, in run order
        assert starts[0] == 0 and starts[-1] == pages
        # a page between any two runs, the longer runs first
        assert set(sizes) <= {pages // runs, pages // runs + 1} and min(sizes) >= 1
        assert sizes == sorted(sizes, reverse=True)
        assert sizes.count(pages // runs + 1) == pages % runs
        # the run holding a page, as the selection finds it
        for r in range(runs):
            for page in {starts[r], starts[r + 1] - 1}:
                assert L.score_run_of(page, pages, runs) == r
        # a run past the last starts at the end, as the selection's sum of runs reads it
        assert L.score_run_pages(runs + 7, pages, runs) >= pages


def test_the_last_scoring_runs_are_the_shorter_ones():
    # the uk workgroups take a request's last 32 runs (4 rows: of 252): theirs are a
    # page shorter than the longest unless more than 220 runs are the longer ones
    runs, uk = 252, 32
    short_last = 0
    for pages in range(runs, 40 * runs):
        longest = L.score_run_pages(1, pages, runs)
        last = [
            L.score_run_pages(r + 1, pages, runs) - L.score_run_pages(r, pages, runs)
            for r in range(runs - uk, runs)
        ]
        longer = pages % runs
        assert (max(last) < longest) == (0 < longer <= runs - uk)
        short_last += max(last) < longest
    assert short_last / (39 * runs) > 0.85


def _runs_a_slice_touches(rows, keys, bound, back, ctas):
    """The most scoring runs one slice's keys touch, of the row ``back`` rows before
    the last of a request of ``bound`` keys (slices of up to ``keys`` keys): the
    request's pages go to ``ctas`` workgroups' runs as the scoring lays them out, its
    rows' slices are their own."""
    pages = -(-bound // BLOCK)
    runs = min(ctas, -(-pages // L.INDEX_SCORE_PAGES))
    per = -(-pages // runs)

    def run_of(key):
        page = key // BLOCK
        if runs == ctas:  # every workgroup has a run
            return L.score_run_of(page, pages, runs)
        return page // per

    row = bound - back
    n, per_slice = L.select_slices(row, rows, keys)
    return max(
        run_of(min((c + 1) * per_slice, row) - 1) - run_of(c * per_slice) + 1
        for c in range(n)
    )


@pytest.mark.parametrize("rows", [rows for rows in WIDTHS if rows >= 4])
def test_a_slice_reads_every_scoring_run_its_keys_touch(rows):
    # a request alone on the scoring workgroups, or sharing them with others down to
    # two runs a slice: every page count up to 4 pages a run (the shorter runs are
    # furthest below a run's average between 2 and 3), then a sample up to the served
    # context; a whole last page and a part of one; the group's last row and the one
    # 3 rows before it
    keys = _keys(MAX_SEQ, rows)
    score_ctas = BLOCKS - rows
    most = 0
    for ctas in (score_ctas, score_ctas // 2, 2 * L.round_slices(rows)):
        dense = 4 * ctas
        for pages in [*range(1, dense), *range(dense, MAX_SEQ // BLOCK + 1, 251)]:
            for bound in (pages * BLOCK, pages * BLOCK - 37):
                for back in (0, 3):
                    if bound > back:
                        most = max(
                            most, _runs_a_slice_touches(rows, keys, bound, back, ctas)
                        )
    reads = L.slice_score_runs(rows, score_ctas, BLOCK)
    # no slice touches more runs than it may read, and some slice needs all but one
    assert reads - 1 <= most <= reads


def test_the_kernel_check_compares_lists_at_the_candidates_these_regions_hold(
    monkeypatch,
):
    # ``check_layer.py --close-scores`` compares a row's list with a narrower launch's
    # at the candidates each launch's select holds: two words a candidate of its X
    # region, less the select's 4,096 bins. Its two counts are ROOMS' regions at 2 and
    # at 4 rows, and an 8-row launch's regions are no smaller than a 4-row launch's
    kernels = Path(__file__).resolve().parents[1] / "kernels" / "glm53_gfx942"
    monkeypatch.syspath_prepend(str(kernels))
    check_layer = importlib.import_module("check_layer")
    assert check_layer.SELECT_ROOM_2 == (min(ROOMS[2]) - 4096) // 2 == 3856
    assert check_layer.SELECT_ROOM == (min(ROOMS[4]) - 4096) // 2 == 4096
    assert all(room >= min(ROOMS[4]) for room in ROOMS[8])
