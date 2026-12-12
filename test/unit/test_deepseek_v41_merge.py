"""The TP4 6-row K2(l) + K1(l+1) merged launch (``gfx950.merge``), on CPU: which builds merge,
that the runner defers a K2 only where they do, and what it launches when a deferred K2 is
read by something other than the next K1. The merged launch's bytes against the separate
launches need GPUs (test/kernels/test_deepseek_v41_kernels.py, TP4 cases)."""

import pytest

from sgl_amd_mono.deepseek_v41.gfx950 import layer as L
from sgl_amd_mono.deepseek_v41.gfx950 import merge as M
from sgl_amd_mono.deepseek_v41.gfx950 import runner as R


def _k2(s, tp, **kw):
    return L.MonoBuild(s, tp, **{"kt": True, "compressed": True} | kw)


def _k1(s, tp, **kw):
    return L.MonoBuild(s, tp, **{"fold": True} | kw)


def test_merge_widths():
    assert M.MERGE_TOKENS == frozenset({6})


def test_merges_tp4_six_rows():
    assert M.merges(_k2(6, 4), _k1(6, 4))
    # every K2 kind before every folding K1 kind
    for k2 in ({}, {"compressed": False}, {"index": True}):
        for k1 in ({}, {"index": True, "iq": True, "kt": False}):
            assert M.merges(_k2(6, 4, **k2), _k1(6, 4, **k1))


@pytest.mark.parametrize(
    "k2, k1",
    [
        # TP2 and TP8 builds
        (_k2(6, 2), _k1(6, 2)),
        (_k2(6, 8), _k1(6, 8)),
        # other widths (12 and 18 rows are served too, but are not merged)
        (_k2(1, 4), _k1(1, 4)),
        (_k2(12, 4), _k1(12, 4)),
        (_k2(24, 4), _k1(24, 4)),
        # token parallel
        (_k2(12, 4, tok_par=True), _k1(12, 4, tok_par=True)),
        (_k2(6, 4, tok_par=True), _k1(6, 4, tok_par=True)),
        # the control
        (_k2(6, 4, generic=True), _k1(6, 4, generic=True)),
        # a K1 that does not fold K2's post
        (_k2(6, 4), L.MonoBuild(6, 4, fold=False)),
        # K2 and K1 of different widths
        (_k2(6, 4), _k1(12, 4)),
        # the DSpark draft route (another expert layout)
        (
            _k2(6, 4, experts=128, topk=3, swa_width=192),
            _k1(6, 4, experts=128, topk=3, swa_width=192),
        ),
        # a K2 and a K1 built differently (route, timeline)
        (_k2(6, 4, timeline=True), _k1(6, 4)),
        (_k2(6, 4), _k1(6, 4, experts=128, topk=3, swa_width=192)),
    ],
)
def test_merges_only_tp4_six_row_target_builds(k2, k1):
    assert not M.merges(k2, k1)


def test_grdy_flags_are_the_last_region_at_tp4_only():
    route = dict(experts=384, topk=6, ug_groups=2, swa_width=128)
    lay = L.scratch_layout(6, 4, False, False, **route)
    assert lay["grdy"][1] == 6 * 8
    assert lay["grdy"][0] >= max(o + n for k, (o, n) in lay.items() if k != "grdy")
    assert "grdy" not in L.scratch_layout(6, 2, False, True, **route)


class _Runner:
    """The runner's deferral state without a device: ``flush`` and ``k2_kernel`` only."""

    flush = R.DSV41MonoRunner.flush
    deferred = R.DSV41MonoRunner.deferred

    def __init__(self):
        self.launched = []
        self._pending = None

    def k2_kernel(self, *variant):
        return ("k2", variant)


def test_flush_launches_a_deferred_k2_once(monkeypatch):
    runner = _Runner()
    monkeypatch.setattr(
        R, "_run_compiled", lambda kernel, *a: runner.launched.append((kernel, a[:-1]))
    )
    monkeypatch.setattr(R.torch.cuda, "current_stream", lambda: "stream")
    runner.flush()  # nothing deferred: no launch
    assert runner.launched == [] and not runner.deferred
    runner._pending = (6, (True, False, False), ("arg0", "arg1"), ())
    assert runner.deferred
    runner.flush()
    runner.flush()
    assert runner.launched == [(("k2", (6, True, False, False)), ("arg0", "arg1"))]
    assert runner._pending is None
