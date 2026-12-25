"""The early wqkv prefetch of the gfx1250 step kernel (wqkv_early): the only path (no knob, no key entry); the owners
prefetch the next layer's wqkv tile before their TP2 poll, so the late prefetch at the end of part 2 skips them."""

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250.kernels import front as FS  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import step as ST  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402


def test_wqkv_early_is_the_only_path():
    assert "wqkv_early" not in WP.KNOB and "saprobe" not in WP.KNOB
    for part in ("target", "draft"):
        plan = WP.resolve(6, 5, part=part, env={})
        assert not hasattr(plan, "wqkv_early") and not hasattr(plan, "saprobe")
        assert not {"wqkv_early", "saprobe"} & set(dict(plan.key()))


def test_the_late_prefetch_skips_the_owners():
    late = [b for b in range(256) if ST._wqkv_pf_late(b)]
    assert late == list(range(FS.NOWN, 224))
