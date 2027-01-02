"""The c1 x8 rows' early path of the gfx1250 step kernel (x8_row): the only path (no knob, no key entry); every x8 row
has exactly one publisher (f0_row on its (r, 0) CTA, else the shared CTA SC0 + r, which is never the router_fast
Sinkhorn CTA); the shared CTAs' rotated block order stores every (row, col) block exactly once, with the publisher's row
whole in iteration 0; and the rstd partials go out with iteration 0's loads, the x1 cache hints after them and the other
iterations' loads past the rstd."""

import inspect
import re

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250.kernels import front as FS  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import moe as MS  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import step as ST  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402

NCOL = FS.H // 32  # x8_self's blocks a row (160)


def _knob_gone(name):
    """name is no switch: no Knob, no plan field, no key entry; every build takes its path."""
    assert name not in WP.KNOB
    for part in ("target", "draft"):
        plan = WP.resolve(6, 5, part=part, env={})
        assert not hasattr(plan, name)
        assert name not in dict(plan.key())


def test_x8_row_is_the_only_path():
    _knob_gone("x8_row")


def _routed_cta(r, s):
    """the CTA of routed slot (row r, slice s): step / moe.rslot's inverse."""
    i = r * MS.NRC + s
    return i if i < MS.SC0 else i + MS.NSC


@pytest.mark.parametrize("tr", range(1, 9))
def test_every_x8_row_has_one_publisher(tr):
    skb = MS.SC0 + 6 + FS.NL1 - 1
    pubs = {}
    for r in range(min(tr, MS.RPG)):  # f0_row: CTA (r, 0) below the router CTAs
        if _routed_cta(r, 0) < FS.RCTA0:
            pubs.setdefault(r, []).append(_routed_cta(r, 0))
    for jsh in range(MS.NSC):  # step.py's shared publisher predicate
        ip = jsh * MS.NRC
        if jsh < tr and (ip if ip < MS.SC0 else ip + MS.NSC) >= FS.RCTA0:
            pubs.setdefault(jsh, []).append(MS.SC0 + jsh)
            assert MS.SC0 + jsh != skb
    assert sorted(pubs) == list(range(tr)), pubs
    assert all(len(v) == 1 for v in pubs.values()), pubs


def _blocks(tr, rot):
    """front._x8r_ld's (iteration, row, col) of every stored block, in plain python."""
    nbk = tr * NCOL
    out = []
    for it in range((nbk + 255) // 256):
        for t in range(256):
            blk = t + 256 * it
            if blk < nbk:
                rr = blk // NCOL + rot
                rr = rr - tr if rr >= tr else rr
                out.append((it, rr, blk % NCOL))
    return out


@pytest.mark.parametrize("tr", range(1, 9))
def test_the_rotated_blocks_store_every_block_once_and_row_rot_first(tr):
    for rot in range(tr):
        b = _blocks(tr, rot)
        cells = [(r, c) for _, r, c in b]
        assert sorted(cells) == [(r, c) for r in range(tr) for c in range(NCOL)]
        assert {(r, c) for it, r, c in b if it == 0} >= {(rot, c) for c in range(NCOL)}
    assert _blocks(tr, 0) == [
        (it, (t + 256 * it) // NCOL, (t + 256 * it) % NCOL)
        for it in range((tr * NCOL + 255) // 256)
        for t in range(256)
        if t + 256 * it < tr * NCOL
    ]


def test_the_rstd_partials_go_out_before_the_x1_loads_and_the_hints_after():
    text = open(inspect.getsourcefile(FS._x8r_ld)).read()
    src = text[text.index("def x8_self_r(") : text.index("def x8_self_r2(")]
    i_wait = src.index("hx.wait_flags(")
    i_pv = src.index("pv = [hx.gload(")
    i_l0 = src.index("L0 = _x8r_ld(c, TR, 0, rot)")
    i_pf = src.index('_pf_lines(c["x1g"]')
    i_rs = src.index("rsq(")
    i_ln = src.index("L = [_x8r_ld(c, TR, it, rot) for it in range(1, NIT)]")
    i_put = src.index("_x8r_put(c, TR, L0)")
    assert i_wait < i_pv < i_l0 < i_pf < i_rs < i_ln < i_put


def test_step_publishes_the_shared_row_once():
    src = open(inspect.getsourcefile(ST)).read()
    assert len(re.findall(r"_x8_self_pub\(cx_, cr, TR, jx_, pubx_\)", src)) == 2
    assert "if fx.const_expr(not X8R):" in src
