"""The c1 FFN front rebalance of the gfx1250 step kernel (router_fast): the only path (no knob, no key entry); its
shared-tile split over the 15 shared CTAs but the Sinkhorn CTA gives every tile to one CTA, at most SHT_MAX a CTA; its
shared UG issues no weight L2 hints; and the one-CTA mix_l1 covers every (block, token, value) the Sinkhorn reads
exactly once."""

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250.kernels import front as FS  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import moe as MS  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels.rows import MRW  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402


def _knob_gone(name):
    """name is no switch: no Knob, no plan field, no key entry; every build takes its path."""
    assert name not in WP.KNOB
    for part in ("target", "draft"):
        plan = WP.resolve(6, 5, part=part, env={})
        assert not hasattr(plan, name)
        assert name not in dict(plan.key())


def test_router_fast_is_the_only_path():
    _knob_gone("router_fast")


def test_the_sinkhorn_cta_is_a_shared_cta_and_the_tiles_fit_the_others():
    skb = MS.SC0 + 6 + FS.NL1 - 1
    assert MS.SC0 <= skb < MS.SC0 + MS.NSC
    nsc = MS.NSC - 1
    seen = []
    for j in range(nsc):
        t0, t1 = (MS.SHT * j) // nsc, (MS.SHT * (j + 1)) // nsc
        assert 1 <= t1 - t0 <= MS.SHT_MAX, (j, t0, t1)
        seen += list(range(t0, t1))
    assert seen == list(range(MS.SHT))


def test_the_shared_ug_issues_no_weight_hints():
    """(noshpf) the shared UG under router_fast issues no L2 hints for its weight units: the hints slowed the shared
    UG body, and the shared act became the last input of routed down."""
    import inspect

    from sgl_amd_mono.deepseek_v41.gfx1250.kernels import step as ST

    assert "shared_ug_prefetch" not in inspect.getsource(ST)
    assert "shpf" not in inspect.getsource(ST)
    assert not hasattr(MS, "shared_ug_prefetch")
    assert "shpf" not in inspect.getsource(MS)


@pytest.mark.parametrize("tr", [5, 6, 7, 8])
def test_mix_l1_all_covers_every_block_token_value_once(tr):
    mr = MRW(tr)
    nt = FS.NL1 * mr * FS.L1G4
    cells = []
    for ti in range(nt):
        j, tok, vg = ti // (mr * FS.L1G4), (ti // FS.L1G4) % mr, ti % FS.L1G4
        cells += [(j, tok, 4 * vg + e) for e in range(4)]
    want = {(j, tok, v) for j in range(FS.NL1) for tok in range(mr) for v in range(25)}
    assert want <= set(cells) and len(cells) == len(set(cells))
    assert FS.OPL * FS.NL1 >= FS.NOWN
