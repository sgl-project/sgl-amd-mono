"""The early index front of the gfx1250 step kernel (idx_front_early, its mode 2): the only path (no knob, no key
entry), and the LDS the c1 indexer layer touches around stage C (lds_map.idxfront_table) has no two regions live at once
over the same bytes."""

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250.kernels import lds_map as LM  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402


def _knob_gone(name):
    """name is no switch: no Knob, no plan field, no key entry; every build takes its path."""
    assert name not in WP.KNOB
    for part in ("target", "draft"):
        plan = WP.resolve(6, 5, part=part, env={})
        assert not hasattr(plan, name)
        assert name not in dict(plan.key())


def test_the_early_index_front_is_the_only_path():
    _knob_gone("idx_front_early")


@pytest.mark.parametrize("rows", [6, 12])
def test_stage_c_partials_miss_what_the_index_stages_keep_across_it(rows):
    rows_ = {r[0]: r for r in LM.check_idxfront(rows)}
    c_hi = rows_["C.part"][2]
    # rx_prefill's page batch and iquant's words are written past C; the scorer reads the batch
    assert rows_["rx.pf"][1] >= c_hi
    assert rows_["iquant.words"][3] == "post"
    assert rows_["cgk.part"][3] == "post"
