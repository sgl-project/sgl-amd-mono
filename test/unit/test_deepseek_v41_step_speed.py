# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The speed setup of the gfx1250 step kernel's 12 .. 60-row steps (plan/width_plan.py TP_DEFAULTS: idxrs_min, wtp_min,
rpc1_max, psf_min, ps_w): where each one acts, and that a build it does not concern keeps its key."""

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402

KNOBS = ("idxrs_min", "wtp_min", "rpc1_max", "psf_min", "ps_w")
TRS = tuple(range(6, 97, 6))


def _plan(TR, tp, part="target", **over):
    return WP.resolve(TR, TR // 6 * 5, part=part, env={}, tp=tp, over=over)


@pytest.mark.parametrize("tp", [4, 8])
def test_only_the_wider_steps_change(tp):
    base = {n: WP.KNOB[n].default for n in KNOBS}
    for part in ("target", "draft"):
        a, b = _plan(6, tp, part), _plan(6, tp, part, **base)
        assert a.segs == b.segs
    for TR in TRS:
        a, b = (_plan(TR, tp, **o).seg(WP.TARGET) for o in ({}, base))
        assert (a == b) == (TR in (6, 18) or TR >= 66), TR


@pytest.mark.parametrize("tp", [4, 8])
def test_the_rank_split_has_a_request_a_rank(tp):
    for TR in TRS:
        if _plan(TR, tp).seg(WP.TARGET).idxrs:
            assert TR // 6 >= tp


@pytest.mark.parametrize("knob", ["rpc1_max", "ps_w"])
def test_a_new_knob_is_keyed_only_when_changed(knob):
    d = WP.KNOB[knob].default
    changed = {"rpc1_max": 12, "ps_w": (36,)}[knob]
    assert knob not in str(_plan(18, 8, **{knob: d}).key())
    assert knob in str(_plan(18, 8, **{knob: changed}).key())


def test_rows_a_d_row_cluster():
    for rows in range(1, 97):
        old = 1 if rows <= 8 else 3 if 30 < rows <= 42 or rows > 64 else 2
        assert WP.rpc(rows, True) == old
        assert WP.rpc(rows, True, 12) == (1 if rows <= 12 else old)
    # one pass: a cluster is 16 of D's CTAs
    for tp in (4, 8):
        assert _plan(12, tp).seg(WP.TARGET).rpc == 1
    for bad in (7, 16):
        with pytest.raises(AssertionError):
            _plan(12, 4, rpc1_max=bad)


@pytest.mark.parametrize("tp", [4, 8])
def test_postsplit_widths_need_the_ffn_split(tp):
    for TR in TRS:
        p = _plan(TR, tp).seg(WP.TARGET)
        assert p.postsplit == (TR >= 36) and p.postsplitf == (
            TR == 12 or TR >= 36
        )  # (12: tp8p, as before)
        # without the FFN post's split at that width, ps_w alone does nothing
        assert _plan(TR, tp, psf_min=66).seg(WP.TARGET).postsplit == (TR >= 66)
