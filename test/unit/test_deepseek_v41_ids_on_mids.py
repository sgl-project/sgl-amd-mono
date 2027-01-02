"""The step ids on the draft launch's drafts (the early rounds at TP8).

- The early path on aliased ids (the glue, then the draft launch writing its drafts
  into the last 5 ids, no ``_round_mids``) writes the same bytes as the early path with
  ``_round_mids``, except the int64 verify ids 1..5, which only check mode reads. The
  late path (epilogue, fill, prologue) on aliased ids writes the same bytes as on
  separate ones. Run under Triton's interpreter.
- ``StepRunner.step_ids_on_mids``: the view ends in ``draft_ids(1)``.
- The early rounds launch no ``_round_mids`` on aliased ids."""

import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

sys.path.insert(0, os.path.dirname(__file__))

import test_deepseek_v41_earlydraft as E  # noqa: E402
import triton_interpreter  # noqa: E402

from sgl_amd_mono.deepseek_v41.gfx1250 import dspark_runtime as DR  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250 import runner as RN  # noqa: E402

ROWS = DR.ROWS
W = ROWS - 1  # drafts a request


def _alias(s):
    """``s`` with its ids and drafts moved into one buffer: the ids end in the drafts
    (as ``step_ids_on_mids``). Both start equal there, as after any round."""
    room = torch.zeros(RN.MIDS_ROOM // 4 + s["mids"].numel(), dtype=torch.int32)
    k = RN.MIDS_ROOM // 4
    room[k:] = s["mids"]
    room[k - 1] = s["ids"][0]
    t = dict(s)
    t["mids"] = room[k:]
    t["ids"] = room[k - 1 : k - 1 + ROWS]
    return t


def _draft(s, gen_seed):
    """The draft launch: new drafts into the first W words of the drafts (one request)."""
    gen = torch.Generator().manual_seed(gen_seed)
    s["mids"][:W] = torch.randint(0, 1000, (W,), generator=gen).to(torch.int32)


def _cases():
    out, seed = [], 100
    for seq in (3, 15, 16, 47, 250):
        for acc in range(ROWS):
            for depth, relay in ((3, True), (8, False)):
                seed += 1
                out.append((seq, acc, depth, relay, seed))
    return out


def _early_vs_alias(cases):
    """(interpreted) Names where the aliased early path differs from the early path
    with ``_round_mids`` (the int64 verify ids 1..5 left out), for each case."""
    page, block = 16, 4
    res = []
    for seq, acc, depth, relay, seed in cases:
        gen = torch.Generator().manual_seed(seed)
        pages = (seq + 2 * ROWS + 4 * page) // page + 2
        s = E._state(seq, acc, depth, page, pages, gen)
        s["ids"][1:] = s["mids"][:W]  # what the last round left
        a = {k: v.clone() for k, v in s.items()}
        b = _alias({k: v.clone() for k, v in s.items()})
        nxt = seq + acc + 1 + 3
        # both: the glue, then the draft launch; (a) then ``_round_mids``
        last = (nxt + ROWS - 1) // page + 1
        for t in (a, b):
            DR._round_glue[(-(-last // block),)](
                *E._epilogue_args(t, relay),
                t["row"],
                t["swa"],
                t["dswa"],
                t["full"],
                t["win"],
                t["draft"],
                -(-nxt // page),
                last,
                nxt,
                t["win_pos"],
                t["win_loc"],
                t["pos"],
                t["vids"],
                t["look"],
                t["bad"],
                P=page,
                ROWS=ROWS,
                DEPTH=depth,
                RELAY=relay,
                NSTOP=4,
                NSTAMP=5,
                NSTAMP_P2=8,
                BLOCK=block,
            )
            _draft(t, seed + 7)
        DR._round_mids[(1,)](a["mids"], a["vids"], a["ids"], ROWS=ROWS)
        diff = []
        for k in a:
            x, y = a[k], b[k]
            if k == "vids":
                x, y = x[:, :1], y[:, :1]
            if not torch.equal(x, y):
                diff.append(k)
        res.append(diff)
    return res


def _late_vs_alias(cases):
    """(interpreted) Names where the late path (epilogue, the draft launch, fill,
    prologue on the kernel's drafts) on aliased ids differs from separate ones."""
    page, block = 16, 4
    res = []
    for seq, acc, depth, relay, seed in cases:
        gen = torch.Generator().manual_seed(seed)
        pages = (seq + 2 * ROWS + 4 * page) // page + 2
        s = E._state(seq, acc, depth, page, pages, gen)
        s["ids"][1:] = s["mids"][:W]
        a = {k: v.clone() for k, v in s.items()}
        b = _alias({k: v.clone() for k, v in s.items()})
        for t in (a, b):
            # the late path's draft launch runs before its prologue; the epilogue reads
            # the verified ids before it
            DR._round_epilogue[(1,)](
                *E._epilogue_args(t, relay),
                ROWS=ROWS,
                DEPTH=depth,
                COMMIT=True,
                RELAY=relay,
                NSTOP=4,
                NSTAMP=5,
                NSTAMP_P2=8,
            )
            _draft(t, seed + 7)
            DR._round_prologue[(1,)](
                t["bonus"],
                t["mids"],
                t["vids"],
                t["win_pos"],
                t["hist"],
                t["vids"],
                t["ids"],
                t["pos"],
                t["look"],
                KERNEL_DRAFTS=True,
                ROWS=ROWS,
                DEPTH=depth,
                DEPTH_P2=8,
            )
        res.append([k for k in a if not torch.equal(a[k], b[k])])
    return res


def test_the_aliased_early_path_writes_what_the_mids_copy_writes():
    cases = _cases()
    got = triton_interpreter.run(__file__, "_early_vs_alias", cases)
    bad = [(c, d) for c, d in zip(cases, got) if d]
    assert not bad, bad[:5]


def test_the_late_path_writes_the_same_on_aliased_ids():
    cases = _cases()
    got = triton_interpreter.run(__file__, "_late_vs_alias", cases)
    bad = [(c, d) for c, d in zip(cases, got) if d]
    assert not bad, bad[:5]


def test_the_step_ids_end_in_the_first_request_drafts():
    r = RN.StepRunner.__new__(RN.StepRunner)
    n = RN.D.MAX_REQ * W * 4
    room = torch.zeros(RN.MIDS_ROOM + n, dtype=torch.uint8)
    r._mids_room = room
    r.scratch = {"mids": room[RN.MIDS_ROOM :]}
    ids = r.step_ids_on_mids()
    assert ids.dtype == torch.int32 and ids.numel() == ROWS and ids.is_contiguous()
    d = r.draft_ids(1)
    assert ids[1:].data_ptr() == d.data_ptr()
    assert (r.scratch["mids"].data_ptr() - room.data_ptr()) % 16 == 0
    d.view(-1)[:] = torch.arange(1, W + 1, dtype=torch.int32)
    assert ids[1:].tolist() == list(range(1, W + 1))


def test_the_ids_are_separate_until_an_early_setup_aliases_them():
    assert DR.Gfx1250DSparkRuntime._ids_on_mids is False


def test_the_early_rounds_launch_no_mids_copy(monkeypatch):
    rt, log = E._runtime(monkeypatch, early=True)
    rt._ids_on_mids = True
    req = E._req(100, 256)
    got = E._rounds(rt, log, [(req, 100), (req, 104), (req, 108)])
    assert got[0] == ["fill"] + E.FIRST + ["glue", "publish", "draft"]
    assert got[1] == got[2] == ["step", "glue", "publish", "draft"]
    assert rt.early_rounds == 3
