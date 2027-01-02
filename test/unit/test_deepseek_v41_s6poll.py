"""The poll switch mask of the gfx1250 step kernel (plan/width_plan.py pollsw): 1 at TP4 and 3 at TP8 (TP_DEFAULTS),
keyed; and the poll helpers keep their defaults."""

import inspect

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250.kernels import device as HX  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import front as FS  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402

TR = 6


def test_pollsw_per_tp():
    for part in ("target", "draft"):
        assert WP.resolve(TR, 5, part=part, env={}, tp=4).pollsw == 1
        assert WP.resolve(TR, 5, part=part, env={}, tp=8).pollsw == 3
        assert ("pollsw", WP.TP_DEFAULTS[8]["pollsw"]) in WP.resolve(
            TR, 5, part=part, env={}, tp=8
        ).key()


def test_poll_helpers_keep_their_defaults():
    assert "burst" not in inspect.signature(HX.wait_flags).parameters
    assert inspect.signature(HX._stop_due).parameters["now"].default is None
    assert inspect.signature(FS.wait_own3).parameters["slp"].default == 4
