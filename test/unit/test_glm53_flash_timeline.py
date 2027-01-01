# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.3-Flash gfx942 launch's timeline marks on CPU: the names the kernel
marks are the layout's (``layout.TL_MARKS``), and the reader of a timeline build's
rows (``test/kernels/glm53_flash/timeline_gfx942.py``) reduces rows of known ticks to
the numbers they stand for: which CTAs took a mark (one left over from an older
launch is not taken), when the first, median and last CTA did, each stage's share of
the launch's length, and a CTA's own time since its previous mark; a row no launch
stored (zeros), or one without its ``entry``, did not take the launch's last mark."""

import importlib.util
import re
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
GFX942 = REPO / "sgl_amd_mono" / "glm53_flash" / "gfx942"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tlx():
    return _load(
        REPO / "test" / "kernels" / "glm53_flash" / "timeline_gfx942.py",
        "timeline_gfx942",
    )


def _marks():
    """``layout.TL_MARKS``, read from the source (the module needs no ISA)."""
    text = (GFX942 / "layout.py").read_text()
    body = re.search(r"^TL_MARKS = \((.*?)^\)", text, re.S | re.M).group(1)
    return tuple(re.findall(r'"(\w+)"', body))


def test_the_kernel_marks_the_layouts_names():
    marks = _marks()
    assert len(set(marks)) == len(marks) and marks[0] == "entry" and marks[-1] == "end"
    # a CTA row holds stamps.TL_POINTS words
    stamps = (REPO / "sgl_amd_mono" / "common" / "stamps.py").read_text()
    points = int(re.search(r"^TL_POINTS = (\d+)", stamps, re.M).group(1))
    assert len(marks) <= points
    kernel = (GFX942 / "kernel.py").read_text()
    used = set(re.findall(r'mark\(\s*"(\w+)"', kernel))
    used |= set(re.findall(r'mark\("(\w+)" if [^)]* else "(\w+)"\)', kernel)[0])
    assert used == set(marks), used ^ set(marks)


def _launch(marks, n_ctas=8, t0=1_000_000):
    """One launch's rows [CTAs, marks]: CTA c enters at t0 + c; every CTA leaves
    stage ``aseam`` (CTAs 0-4 run a task there: their inputs arrive at +200 + 10 c,
    they leave 50 later; the others leave at +30) and ``end`` (+400 + c)."""
    i = {n: k for k, n in enumerate(marks)}
    rows = torch.zeros(n_ctas, len(marks), dtype=torch.int64)
    for c in range(n_ctas):
        rows[c, i["entry"]] = t0 + c
        rows[c, i["epoch"]] = t0 + 20
        if c < 5:
            rows[c, i["aseam_in"]] = t0 + 200 + 10 * c
            rows[c, i["aseam"]] = t0 + 250 + 10 * c
        else:
            # a mark an older launch left: before this launch's entry
            rows[c, i["aseam_in"]] = t0 - 5000
            rows[c, i["aseam"]] = t0 + 30
        rows[c, i["end"]] = t0 + 400 + c
    return rows


def test_reduce_reads_known_rows(tlx):
    marks = _marks()
    ticks = torch.stack([_launch(marks, t0=1_000_000 + 7_000 * n) for n in range(3)])
    rows = {r["name"]: r for r in tlx.reduce(ticks, marks)}
    assert set(rows) == {"entry", "epoch", "aseam_in", "aseam", "end"}
    us = tlx.TICK_US
    assert rows["entry"]["ctas"] == 8 and rows["entry"]["first"] == 0.0
    assert rows["entry"]["last"] == pytest.approx(7 * us)
    # the stale words are not marks of this launch
    a_in = rows["aseam_in"]
    assert a_in["ctas"] == 5 and a_in["span"] is None
    assert a_in["first"] == pytest.approx(200 * us)
    assert a_in["last"] == pytest.approx(240 * us)
    # a CTA with a task waited from its epoch mark (+20) to its inputs
    assert a_in["own_median"] == pytest.approx(200 * us)  # of 180, 190, .., 220
    assert a_in["own_max"] == pytest.approx(220 * us)
    a = rows["aseam"]
    assert a["ctas"] == 8 and a["last"] == pytest.approx(290 * us)
    # the stage's share of the launch: its last CTA against the previous stage's
    assert a["span"] == pytest.approx((290 - 20) * us)
    assert a["own_max"] == pytest.approx(50 * us)
    assert rows["end"]["span"] == pytest.approx((407 - 290) * us)
    spans = tlx.spans(list(rows.values()))
    assert sum(spans.values()) == pytest.approx(rows["end"]["last"])
    assert tlx.lengths(ticks, marks).tolist() == pytest.approx([407 * us] * 3)
    # every CTA's marks follow the kernel's order; one stored out of it is noticed
    assert tlx.ordered(ticks, marks)
    late = ticks.clone()
    late[1, 2, marks.index("epoch")] = late[1, 2, marks.index("end")] + 1
    assert not tlx.ordered(late, marks)


def test_a_row_no_launch_stored_did_not_take_the_last_mark(tlx):
    """``took_end`` (what ``--timeline`` passes on): a launch stores a CTA's row as
    it ends, so one that did not get there leaves zeros, and zeros are no marks."""
    marks = _marks()
    ticks = torch.stack([_launch(marks, t0=1_000_000 + 7_000 * n) for n in range(3)])
    assert tlx.took_end(ticks, marks)
    # a region no launch stored
    assert not tlx.took_end(torch.zeros_like(ticks), marks)
    # one CTA of one launch without its entry, its later marks there
    no_entry = ticks.clone()
    no_entry[1, 2, marks.index("entry")] = 0
    assert not tlx.took_end(no_entry, marks)
    # one CTA of one launch that did not come to the end
    no_end = ticks.clone()
    no_end[2, 5, marks.index("end")] = 0
    assert not tlx.took_end(no_end, marks)


def test_the_saved_form_reduces_to_the_same_table(tlx):
    marks = _marks()
    ticks = torch.stack([_launch(marks, t0=5_000 + 900 * n) for n in range(4)])
    ticks = ticks.view(2, 2, *ticks.shape[1:])  # [replays, layers, CTAs, marks]
    packed = tlx.pack(ticks, marks)
    assert packed.dtype == torch.int32 and int(packed.min()) == -1
    assert tlx.reduce(tlx.unpack(packed), marks) == tlx.reduce(ticks, marks)
    assert "aseam_in" in tlx.table(tlx.reduce(ticks, marks))
