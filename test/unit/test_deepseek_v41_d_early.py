"""The d_early path of the gfx1250 step kernel: the only path (no knob, no key entry), and in D only on the one-pass
path with staged keys (vLLM's fp8 records: the c1 builds and the draft)."""

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250.kernels import attention as AS  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402


def _knob_gone(name):
    """name is no switch: no Knob, no plan field, no key entry; every build takes its path."""
    assert name not in WP.KNOB
    for part in ("target", "draft"):
        plan = WP.resolve(6, 5, part=part, env={})
        assert not hasattr(plan, name)
        assert name not in dict(plan.key())


def test_d_early_is_the_only_path():
    _knob_gone("d_early")


def test_d_early_takes_the_one_pass_path_with_staged_keys_only():
    rec = dict(kvrec="fp8", cflag=0)
    assert AS._d_early(rec, False, False, False) == (True, True)
    assert AS._d_early(rec, True, False, False) == (False, False)  # A+ (c16)
    assert AS._d_early(
        {k: v for k, v in rec.items() if k != "cflag"}, False, False, False
    ) == (False, True)  # no kv flag poll to hide the ids under
    assert AS._d_early(dict(cflag=0), False, False, False) == (
        False,
        False,
    )  # BF16 keys: no staged records
