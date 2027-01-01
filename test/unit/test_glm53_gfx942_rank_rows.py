# SPDX-License-Identifier: Apache-2.0
"""The split of a GLM-5.3 gfx942 launch's rows among the ranks for index scoring
(``gfx942/layout.py``), on Python ints: every row has one rank and one place among that
rank's rows; a request's verify rows fall to different ranks; a rank has its share of
the rows at the most, at TP8 one row up to 8 rows and two at 12 and at 16; and a launch
below ``INDEX_RANK_ROWS`` rows, or one without peers, keeps every row on every rank.

Then what a launch that splits its rows has for it: the slice tasks of a rank's rows
(at TP8 one round of the grid at every length of a row), ``INDEX_PUSH_PARTS`` tasks
that hand each of them over, a part of its list each, and one that takes each row of
the launch in, between the selection and split; the ``lists`` region the lists cross
in, past the other peer regions, whose offsets stay; and a workgroup of its own to
take each row's list, among split's first.
A launch that does not split has the tasks and the regions it had. The scores and the
selection's counts and candidates are kept for a rank's rows alone: at TP8 an eighth
of the bytes of the 12-row launch that selects every row. And the kernel's source:
every masked store or load is on a resource made with its size, which a peer's buffer
(where a row's list goes) is not."""

import ast
from pathlib import Path

import pytest

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.glm53.gfx942 import layout as L
from sgl_amd_mono.glm53.gfx942.admission import TP_SIZES, WIDTHS

# the TP size gfx942 serves, and the ranks of a kernel test that gives each of 2 or 4
# GPUs a TP8 shard
RANKS = sorted({2, 4, *TP_SIZES})
SPLIT = [rows for rows in WIDTHS if rows >= L.INDEX_RANK_ROWS]
MAX_SEQ = 1 << 20
TOPK = 2048


def _layout(*args, **kwargs):
    # the layout reads the guard's flag bytes, and the guard imports FlyDSL and AITER
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    return L.layout(*args, **kwargs)


def _stages(rows, npes=1):
    return L.stage_tasks(
        rows, 8, TOPK, with_indexer=True, index_max_seq=MAX_SEQ, npes=npes
    )


@pytest.mark.parametrize("npes", RANKS)
@pytest.mark.parametrize("rows", SPLIT)
def test_every_row_has_one_rank_and_one_place_among_its_rows(rows, npes):
    seats = [
        (L.index_row_rank(s, npes), L.index_row_place(s, npes)) for s in range(rows)
    ]
    assert len(set(seats)) == rows
    most = L.index_rank_rows(rows, npes)
    for s, (rank, place) in enumerate(seats):
        assert 0 <= rank < npes and 0 <= place < most
        # the row a rank's place stands for
        assert place * npes + rank == s


@pytest.mark.parametrize("npes", RANKS)
@pytest.mark.parametrize("rows", SPLIT)
def test_a_rank_scores_its_share_of_the_rows(rows, npes):
    mine = [0] * npes
    for s in range(rows):
        mine[L.index_row_rank(s, npes)] += 1
    assert sum(mine) == rows
    assert max(mine) == L.index_rank_rows(rows, npes) == -(-rows // npes)
    # the ranks differ by a row at the most
    assert max(mine) - min(mine) <= 1


@pytest.mark.parametrize("tokens", [4, 6])
def test_a_requests_verify_rows_fall_to_different_ranks(tokens):
    # MTP's verify rows: ``tokens`` consecutive rows a request, which score the
    # request's keys. At TP8 each of them has a rank of its own
    (npes,) = TP_SIZES
    for rows in SPLIT:
        for first in range(0, rows - tokens + 1, tokens):
            ranks = {L.index_row_rank(first + j, npes) for j in range(tokens)}
            assert len(ranks) == tokens


def test_tp8_scores_one_row_a_rank_up_to_8_rows_and_two_at_12_and_16():
    (npes,) = TP_SIZES
    assert {rows: L.index_rank_rows(rows, npes) for rows in WIDTHS} == {
        2: 2,
        4: 1,
        8: 1,
        12: 2,
        16: 2,
    }
    # over the widths a rank's rows are 8 where every rank scoring every row has 42
    assert sum(L.index_rank_rows(rows, npes) for rows in WIDTHS) == 8
    assert sum(WIDTHS) == 42


def test_a_launch_below_the_split_or_without_peers_keeps_every_row():
    assert L.INDEX_RANK_ROWS == 4
    for npes in RANKS:
        assert L.index_rank_rows(2, npes) == 2
    for rows in WIDTHS:
        assert L.index_rank_rows(rows, 1) == rows


@pytest.mark.parametrize("npes", RANKS)
@pytest.mark.parametrize("rows", WIDTHS)
def test_a_split_launch_selects_its_ranks_rows_and_trades_the_lists(rows, npes):
    stages = _stages(rows, npes)
    tasks = dict(stages)
    mine = L.index_rank_rows(rows, npes)
    assert tasks["index_slice"] == mine * L.INDEX_SEL_SLICES
    if mine == rows:
        # every rank selects every row: the tasks of a launch without peers
        assert stages == _stages(rows)
        assert "index_push" not in tasks and "index_pull" not in tasks
        return
    # a row of the rank's goes out as INDEX_PUSH_PARTS tasks, a part of its list each;
    # a list comes in a row of the launch
    assert tasks["index_push"] == mine * L.INDEX_PUSH_PARTS
    assert tasks["index_pull"] == rows
    order = [name for name, _ in stages]
    at = order.index("index_slice")
    assert order[at : at + 4] == ["index_slice", "index_push", "index_pull", "split"]
    # and nothing else differs from the launch without peers
    plain = [(n, c) for n, c in _stages(rows) if n != "index_slice"]
    kept = ("index_slice", "index_push", "index_pull")
    assert [(n, c) for n, c in stages if n not in kept] == plain
    # the parts go out from the workgroups of the rank's first slices, one a
    # workgroup, and a row's list comes in on a workgroup of its own among split's
    # first, ahead of that workgroup's split tasks
    bases = L.stage_bases(rows, 8, TOPK, True, MAX_SEQ)
    assert bases["index_push"] == bases["index_slice"]
    assert tasks["index_push"] <= min(tasks["index_slice"], BLOCKS)
    assert bases["index_pull"] == bases["split"] and rows <= BLOCKS
    assert order.index("index_pull") < order.index("split")


def test_at_tp8_a_ranks_slices_are_one_round_of_the_grid():
    # two rows of 128 slices at the most: no row waits a round of the grid for its
    # slices, as the third pair of rows of a 12-row launch that selects every row does
    (npes,) = TP_SIZES
    for rows in SPLIT:
        assert L.index_rank_rows(rows, npes) * L.INDEX_SEL_SLICES <= BLOCKS
    assert 12 * L.INDEX_SEL_SLICES == 6 * BLOCKS


@pytest.mark.parametrize("tokens", [False, True])
@pytest.mark.parametrize("npes", RANKS)
@pytest.mark.parametrize("rows", WIDTHS)
def test_a_split_launch_has_the_lists_past_the_other_peer_regions(rows, npes, tokens):
    _, plain = _layout(rows, 8, npes, TOPK, tokens=tokens)
    scratch, peer = _layout(rows, 8, npes, TOPK, True, MAX_SEQ, tokens=tokens)
    if L.index_rank_rows(rows, npes) == rows:
        assert peer == plain
        return
    # a (cache slot, tag) pair a place of a row's list, as the selection's pairs
    lists = rows * TOPK * 8
    assert lists == scratch["sel_hist"] - scratch["indices"]
    assert peer["lists"] == plain["_bytes"] and peer["_lists_stride"] == lists
    # two slots, by launch parity
    assert peer["_bytes"] == plain["_bytes"] + 2 * lists
    there = {k: v for k, v in peer.items() if k in plain and k != "_bytes"}
    assert there == {k: v for k, v in plain.items() if k != "_bytes"}
    assert "lists" not in scratch


@pytest.mark.parametrize("npes", [1, *RANKS])
@pytest.mark.parametrize("rows", WIDTHS)
def test_the_scores_are_kept_for_a_ranks_rows(rows, npes):
    scratch, _ = _layout(rows, 8, npes, TOPK, True, MAX_SEQ)
    at = sorted(v for k, v in scratch.items() if not k.startswith("_"))
    size = {
        k: at[at.index(v) + 1] - v
        for k, v in scratch.items()
        if not k.startswith("_") and v != at[-1]
    }
    mine = L.index_rank_rows(rows, npes)
    # a (score, tag) pair a key of a row; a slice's 64 counts a digit of a row, two a
    # pair; a (key, cache slot) a candidate of a row; a run's two segments of 64 counts
    assert size["index_scores"] == mine * MAX_SEQ * 8
    assert size["sel_hist"] == mine * L.INDEX_SEL_DIGITS * L.INDEX_SEL_SLICES * 32 * 8
    assert size["sel_cand"] == mine * L.INDEX_CAND_STAGE_CAP * 2 * 8
    assert size["score_hist"] == mine * BLOCKS * 64 * 8
    # every row's list and the rows' keys and queries stay: every rank has them
    assert size["indices"] == rows * TOPK * 8
    assert size["index_k8"] >= rows * (L.INDEX_DIM // 4 + 1) * 8


def test_tp8_keeps_an_eighth_of_the_widest_launches_scores():
    (npes,) = TP_SIZES
    kept = {rows: _layout(rows, 8, npes, TOPK, True, MAX_SEQ)[0] for rows in WIDTHS}
    whole = {rows: _layout(rows, 8, 1, TOPK, True, MAX_SEQ)[0] for rows in WIDTHS}

    def scores(scratch):
        return scratch["indices"] - scratch["index_scores"]

    # 8 MiB a row of the served 1M context; over the five widths 8 rows for 42
    assert scores(kept[16]) == 2 * (8 << 20) and scores(whole[16]) == 16 * (8 << 20)
    assert sum(map(scores, kept.values())) == 8 * (8 << 20)
    assert sum(map(scores, whole.values())) == 42 * (8 << 20)


# aiter's masked buffer accesses move a masked lane's byte offset here, and take the
# mask by name or by place: a store's fourth argument, a load's fifth
MASKED_OFFSET = 0x7FFFFFFF
MASK_AT = {"buffer_store": 3, "buffer_load": 4}


def _number(node):
    """The value of an int written out (ints joined by ``+ - * << |``), else None."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.BinOp):
        left, right = _number(node.left), _number(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.LShift):
            return left << right
        if isinstance(node.op, ast.BitOr):
            return left | right
    return None


def _masked_accesses(source: str):
    """(line, the resource's name or None, whether the name is only ever made with a
    size) of every ``bo.buffer_store`` / ``bo.buffer_load`` of ``source`` that takes a
    mask, by name or by place. A size written out as a number past MASKED_OFFSET
    bounds no masked lane and does not count."""
    tree = ast.parse(source)
    sized, plain = set(), set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)):
            continue
        if getattr(node.value.func, "id", None) != "_rsrc":
            continue
        names = {t.id for t in node.targets if isinstance(t, ast.Name)}
        given = [*node.value.args, *(k.value for k in node.value.keywords)]
        size = _number(given[1]) if len(given) >= 2 else None
        bounds = len(given) >= 2 and (size is None or size <= MASKED_OFFSET)
        (sized if bounds else plain).update(names)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        attr = getattr(node.func, "attr", None)
        by_name = [k.value for k in node.keywords if k.arg == "mask"]
        if attr not in MASK_AT:
            assert not by_name, (node.lineno, attr)
            continue
        mask = (by_name or node.args[MASK_AT[attr] :][:1] or [None])[0]
        if mask is None or (isinstance(mask, ast.Constant) and mask.value is None):
            continue
        resource = node.args[1 if attr == "buffer_store" else 0]
        name = resource.id if isinstance(resource, ast.Name) else None
        found.append((node.lineno, name, name in sized and name not in plain))
    return found


def test_a_masked_access_of_the_kernel_is_on_a_resource_with_a_size():
    # aiter's buffer_store(mask=m) and buffer_load(mask=m) move a masked lane's byte
    # offset to 0x7FFFFFFF and leave it to the hardware's range check. A resource
    # made without a size (num_records 0xFFFFFFFF) passes that offset: the lane then
    # really reads or writes its base + 2 GB. So a masked access takes a resource
    # made with its size, as the index scores' store does, and a store that has none
    # (a row's list into a peer's buffer) runs in a branch of its own instead
    source = (Path(L.__file__).parent / "kernel.py").read_text()
    masked = _masked_accesses(source)
    assert masked, "the index scores' store is masked"
    for line, name, has_size in masked:
        assert has_size, f"kernel.py:{line}: a masked access on {name or 'a resource'}"
    # the scores' resource is RANK_ROWS x index_max_seq pairs of 8 bytes: below the
    # masked offset at every width, up to the longest context a launch serves
    for rows in WIDTHS:
        for npes in (1, *RANKS):
            pairs = L.index_rank_rows(rows, npes) * L.INDEX_MAX_KEYS
            assert pairs * 8 <= MASKED_OFFSET
    # the check finds one: the same store on a resource made without a size, or
    # with one that bounds nothing; by name and by place; a load as a store
    made = ["r = _rsrc(a)\n", "r = _rsrc(a, 0xFFFFFFFF)\n"]
    took = [
        "bo.buffer_store(v, r, i, mask=m)\n",
        "bo.buffer_store(v, r, i, m, CM_SYS)\n",
        "bo.buffer_load(r, i, 1, T.i32, m)\n",
    ]
    for resource in made:
        for access in took:
            masked = _masked_accesses(resource + access)
            assert [has for _, _, has in masked] == [False], resource + access
    # and passes the store on a resource with a size below the masked offset
    bounded = "r = _rsrc(a, 0x7FFFFFF0)\n" + took[1]
    assert [has for _, _, has in _masked_accesses(bounded)] == [True]
    # an access without a mask is none of its business
    plain = "r = _rsrc(a)\nbo.buffer_store(v, r, i, None, CM)\nbo.buffer_load(r, i)\n"
    assert _masked_accesses(plain) == []
    inline = "bo.buffer_store(v, _rsrc(a, n), i, mask=m)\n"
    assert [(n, has) for _, n, has in _masked_accesses(inline)] == [(None, False)]
