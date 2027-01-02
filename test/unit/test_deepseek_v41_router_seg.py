"""The router-segment knobs of the gfx1250 step kernel (plan/width_plan.py tkpr / rasm / rpollth): on at TP8 (rpollth
150) and off at TP4 (TP_DEFAULTS), absent from every build's key when off, keyed when set, and their gates. TKPR: the
register copies of the top-k CTA write the same 16 B at the same addresses as the barrier + copy loop for every entry
topk_take reads. RASM: the padded LDS rows hold the same elements at the WMMA operand addresses, have no bank conflicts
past the minimum and fit the router region; the x1 load addresses are the old ones; the reordered square sums and the
[e][r][w] partial sums give the same f32 bits as router_v2's order (a numpy reference)."""

import inspect

import numpy as np
import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250.kernels import front as FS  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import step as ST  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402


def _keyed(over, tp=4):
    return {
        name
        for part in ("target", "draft")
        for name, _ in WP.resolve(6, 5, part=part, env={}, tp=tp, over=over).key()
    }


def _e(over, tr=6, part="target", seg=WP.TARGET):
    p = WP.resolve(tr, tr // 6 * 5 or 5, part=part, env={}, tp=4, over=over)
    return {"P": p, "SP": p.seg(seg)}


# ---------------------------------------------------------------------------------------------- TKPR


def test_tkpr_per_tp_and_keyed_only_when_on():
    for part in ("target", "draft"):
        assert WP.resolve(6, 5, part=part, env={}, tp=4).tkpr == False
        assert WP.resolve(6, 5, part=part, env={}, tp=8).tkpr == True
    assert "tkpr" not in _keyed(None, tp=4)
    assert "tkpr" in _keyed(None, tp=8)


@pytest.mark.parametrize(
    "over,tr,rtk,want",
    [
        ({}, 6, True, False),
        ({"tkpr": True}, 6, True, True),
        ({"tkpr": True}, 8, True, True),
        ({"tkpr": True}, 6, False, False),  # not the rtk top-k path
        ({"tkpr": True}, 12, True, False),  # two top-k passes
    ],
)
def test_tkpr_gate(over, tr, rtk, want):
    assert ST._tkpr(_e(over, tr), tr, rtk) is want


def test_tkpr_gate_draft_segment():
    e = _e({"tkpr": True}, 6, part="draft", seg=WP.DRAFT)
    assert ST._tkpr(e, 5, True) is True


def test_tkpr_is_off_under_tklane():
    class _SP:
        tklane = True

    e = {
        "P": WP.resolve(6, 5, part="target", env={}, tp=4, over={"tkpr": True}),
        "SP": _SP(),
    }
    assert ST._tkpr(e, 6, True) is False


def _loop_copies(np_, tag):
    """The step's barrier + copy loop (one pass): wave w = copy w, entry i < ceil(np / 8) * 8 -> LDS pick min(i, np - 1)."""
    out = {}
    npad = -(-np_ // 8) * 8
    for w in range(8):
        for i in range((npad + 31) // 32):
            for l in range(32):
                pi = l + 32 * i
                if pi < npad:
                    pc = min(pi, np_ - 1)
                    out[(w, pi)] = ("id", pc, tag, "wt", pc, tag)
    return out


def _reg_copies(tr, topk, tag):
    """topk_v3's tkcp stores: row wave r, lane l < topk -> pick r * topk + l into all 8 copies."""
    out = {}
    for r in range(tr):
        for l in range(topk):
            p = r * topk + l
            for cp in range(8):
                out[(cp, p)] = ("id", p, tag, "wt", p, tag)
    return out


def _take_reads(np_):
    k = (np_ + 31) // 32
    return {min(l + 32 * kk, np_ - 1) for l in range(32) for kk in range(k)}


@pytest.mark.parametrize("tr,topk", [(5, 6), (6, 6), (8, 6), (5, 3), (6, 3)])
def test_tkpr_copies_match_the_copy_loop_on_every_entry_the_take_reads(tr, topk):
    np_ = tr * topk
    loop, reg = _loop_copies(np_, 7), _reg_copies(tr, topk, 7)
    for cp in range(8):
        for p in _take_reads(np_):
            assert reg[(cp, p)] == loop[(cp, p)]
    # only the pad entries (>= np) differ, and the take never reads them
    assert {k for k in loop if k not in reg} == {
        (cp, p) for cp in range(8) for p in range(np_, -(-np_ // 8) * 8)
    }
    pm = ST.plog_map(tr, WP.resolve(tr, 5, part="target", env={}).dg)
    assert np_ * 16 <= pm.tkcs


def test_tkpr_step_wiring():
    src = inspect.getsource(ST.layer_part)
    assert "TKCP = _tkpr(E, TR, RTK)" in src
    assert "**(dict(tkcp=tkg, tkcs=PM.tkcs) if TKCP else {})" in src
    assert "if fx.const_expr(not TKCP):" in src
    # the stamps build reads the LDS picks only after a barrier when the copy loop (and its barrier) is gone
    i = src.index("if fx.const_expr(TKCP):   # (tkpr")
    assert src.index("hx.bar()", i) < src.index(
        "_lstamp_ids(E, Ly, t, sm + FLO, 0, TR * RTOPK)", i
    )
    tk = inspect.getsource(FS.topk_v3)
    assert 'if fx.const_expr("tkcp" in c):' in tk
    assert '[sel, c["tag"], wfin.bitcast(I32), c["tag"]]' in tk


# ---------------------------------------------------------------------------------------------- RASM


def test_rasm_per_tp_and_keyed_only_when_on():
    for part in ("target", "draft"):
        assert WP.resolve(6, 5, part=part, env={}, tp=4).rasm == False
        assert WP.resolve(6, 5, part=part, env={}, tp=8).rasm == True
    assert "rasm" not in _keyed(None, tp=4)
    assert "rasm" in _keyed(None, tp=8)


@pytest.mark.parametrize(
    "over,tr,ne,want",
    [
        ({}, 6, FS.NE, False),
        ({"rasm": True}, 6, FS.NE, True),
        ({"rasm": True}, 8, FS.NE, True),
        ({"rasm": True}, 5, 128, True),  # the draft's router shape
        ({"rasm": True}, 12, FS.NE, False),  # two passes
    ],
)
def test_rasm_gate(over, tr, ne, want):
    assert ST._rasm(_e(over, 6), tr, ne) is want


def test_rasm_xn_end_off_is_the_old_bound():
    for tr in list(range(1, 25)) + [30, 48, 96]:
        old = FS.XN_OFF + min(tr, 16 if tr > FS.XN_ROWS_MAX else tr) * FS.GL_STR
        assert FS.xn_end(tr) == old


H2 = FS.RB  # bytes a bf16 row


def test_rasm_rows_do_not_overlap_and_stay_in_the_router_region():
    gl = [FS.rasm_gl(e) for e in range(FS.EPR)]
    xn = [FS.rasm_xn(r) for r in range(FS.RASM_ROWS)]
    assert H2 % 256 == 0 and FS.GL_OFF % 256 == 0
    assert all(a % 16 == 0 for a in gl + xn)
    for rows in (gl, xn):
        for a, b in zip(rows, rows[1:]):
            assert a + H2 <= b
    assert gl[-1] + H2 <= FS.RASM_XN_OFF == xn[0]
    assert FS.RASM_XN_OFF == 49232  # the padded x1 rows' base
    # the padded x1 rows end at most 336 B past the old ones (TR 6: 192 B)
    for tr in range(1, FS.RASM_ROWS + 1):
        assert 0 <= FS.xn_end(tr, True) - FS.xn_end(tr) <= 336
    assert FS.xn_end(6, True) - FS.xn_end(6) == 192


def _pk4_lane(l, w, ks, tr, epr):
    """router_v2's PK4 operand addresses (bytes past sm) of lane l, wave w, step ks: (A, B) for both layouts."""
    kh = (l // 16) * 16
    k0 = (w * FS.KW + ks) * 32 + kh
    ga, gb = ((l % 16) // 4) % 2, (l % 16) // 8
    am4, bn8 = min(l % 4, epr - 1), min(l % 8, tr - 1)
    hk = FS.KW // 2 * 32
    ka, kb = (k0 + ga * hk) * 2, (k0 + gb * hk) * 2
    old = (FS.GL_OFF + am4 * FS.GL_STR + ka, FS.XN_OFF + bn8 * FS.GL_STR + kb)
    new = (FS.rasm_gl(am4) + ka, FS.rasm_xn(bn8) + kb)
    return old, new, (am4, ka // 2), (bn8, kb // 2)


def _lds_rows(base, n):
    """LDS byte -> (row, element) for n bf16 rows at base(row) (what gate_pre / router_v2 store)."""
    m = {}
    for r in range(n):
        for k in range(0, FS.H, 8):
            a = base(r) + 2 * k
            for i in range(8):
                assert a + 2 * i not in m
                m[a + 2 * i] = (r, k + i)
    return m


@pytest.mark.parametrize("tr,epr", [(5, 2), (6, 4), (8, 4)])
def test_rasm_wmma_operands_are_the_same_elements(tr, epr):
    ga_old = _lds_rows(lambda e: FS.GL_OFF + e * FS.GL_STR, epr)
    xn_old = _lds_rows(lambda r: FS.XN_OFF + r * FS.GL_STR, tr)
    ga_new = _lds_rows(FS.rasm_gl, epr)
    xn_new = _lds_rows(FS.rasm_xn, tr)
    for w in range(8):
        for ks in range(FS.KW // 2):
            for l in range(32):
                old, new, (e, ka), (r, kb) = _pk4_lane(l, w, ks, tr, epr)
                for i in range(16):
                    assert (
                        ga_old[old[0] + 2 * i] == ga_new[new[0] + 2 * i] == (e, ka + i)
                    )
                    assert (
                        xn_old[old[1] + 2 * i] == xn_new[new[1] + 2 * i] == (r, kb + i)
                    )


def _hits(addrs):
    """Max distinct 16 B lines a 16 B bank group of a 256 B LDS row (64 banks of 4 B) gets; one line read by several lanes is a broadcast."""
    groups = {}
    for a in set(addrs):
        groups.setdefault((a // 16) % 16, set()).add(a // 16)
    return max(len(v) for v in groups.values())


@pytest.mark.parametrize("tr", [6, 8])
def test_rasm_pads_remove_the_bank_conflicts(tr):
    for w in range(8):
        for ks in range(FS.KW // 2):
            lanes = [_pk4_lane(l, w, ks, tr, FS.EPR) for l in range(32)]
            assert (
                _hits([n[1][0] for n in lanes]) == 1
            )  # A: 16 distinct lines, 16 groups
            assert (
                _hits([n[1][1] for n in lanes]) <= 2
            )  # B: 2 x 16 B x 8 rows x 2 halves = 512 B -> 2 a group, the minimum
            assert (
                _hits([n[0][0] for n in lanes]) == 2
            )  # the old stride GL_STR: 2-way on A


def test_rasm_x1_load_addresses_are_the_old_ones():
    for t in range(256):
        q = [t, t + 256, min(t + 512, FS.NCHUNK - 1)]
        base = [q[0] * 8 * 2, q[2] * 8 * 2]
        for r in range(8):
            for j in range(3):
                old = (r * FS.H + q[j] * 8) * 2
                new = base[j // 2] + r * FS.RB + (4096 if j == 1 else 0)
                assert old == new


def _bf16_rows(rng, tr):
    """Random bf16 x1 rows (as f32 values) with the spread of real activations, some zeros and tiny values."""
    x = rng.standard_normal((tr, FS.H)).astype(np.float32) * np.float32(4.0)
    x[:, ::97] = 0.0
    x[:, 5::131] *= np.float32(1e-20)
    b = (x.view(np.uint32) + np.uint32(0x8000)) & np.uint32(0xFFFF0000)  # round to bf16
    return b.view(np.float32)


def _lane_sums(x, t, order):
    """One lane's square sum of each row, router_v2's expressions: each chunk 8 products from 0.0 in order, the row ((0 + s0) + s1)
    + sel(s2); `order` = the (row, chunk) evaluation order (it must not matter)."""
    tr = x.shape[0]
    q = [t, t + 256, min(t + 512, FS.NCHUNK - 1)]
    s = [np.float32(0.0)] * tr
    sj = {}
    for r, j in order:
        a = np.float32(0.0)
        for e in range(8):
            xf = x[r, q[j] * 8 + e]
            a = np.float32(a + np.float32(xf * xf))
        if j == 2 and not t + 512 < FS.NCHUNK:
            a = np.float32(0.0)
        sj[(r, j)] = a
    for r in range(tr):
        for j in range(3):
            s[r] = np.float32(s[r] + sj[(r, j)])
    return s


def _butterfly(v):
    """xor 16, 8, 4, 2, 1 over 32 lanes (v: [32] f32)."""
    v = np.array(v, dtype=np.float32)
    for o in range(5):
        v = (v + v[np.arange(32) ^ (16 >> o)]).astype(np.float32)
    return v


@pytest.mark.parametrize("tr", [5, 6, 8])
def test_rasm_sums_and_partials_are_bit_identical(tr):
    """The square sums (row-major vs chunk-major order) and the final (row, expert) sum (8 wave partials from [w][e][r]
    word loads vs [e][r][w] b128 loads, the 8 square sums likewise) give the same f32 bits."""
    rng = np.random.default_rng(1222 + tr)
    x = _bf16_rows(rng, tr)
    old_order = [(r, j) for r in range(tr) for j in range(3)]
    new_order = [(r, j) for j in range(3) for r in range(tr)]
    rs_old, rs_new = {}, {}
    for w in range(8):
        lanes_old = [_lane_sums(x, 32 * w + l, old_order) for l in range(32)]
        lanes_new = [_lane_sums(x, 32 * w + l, new_order) for l in range(32)]
        for r in range(tr):
            a = _butterfly([lanes_old[l][r] for l in range(32)])[0]
            b = _butterfly([lanes_new[l][r] for l in range(32)])[0]
            assert a.view(np.uint32) == b.view(np.uint32)
            rs_old[w * FS.RSTR(tr) + r] = a  # word (w RSTR + r)
            rs_new[r * 8 + w] = b  # word (r 8 + w)
    part = rng.standard_normal((8, FS.EPR, tr)).astype(np.float32)
    p_old = {
        (w * FS.EPR + e) * FS.RSTR(tr) + r: part[w, e, r]
        for w in range(8)
        for e in range(FS.EPR)
        for r in range(tr)
    }
    p_new = {
        (e * 8 + r) * 8 + w: part[w, e, r]
        for w in range(8)
        for e in range(FS.EPR)
        for r in range(tr)
    }
    assert max(p_new) < 8 * FS.EPR * FS.RSTR(tr) and max(rs_new) < 8 * FS.RSTR(tr)
    inv_h, eps = np.float32(1.0 / FS.H), np.float32(1e-6)
    for r in range(tr):
        for e in range(FS.EPR):
            s_o = np.float32(0.0)
            ss_o = np.float32(0.0)
            for ww in range(8):
                s_o = np.float32(s_o + p_old[(ww * FS.EPR + e) * FS.RSTR(tr) + r])
                ss_o = np.float32(ss_o + rs_old[ww * FS.RSTR(tr) + r])
            pv = [
                np.array(
                    [p_new[(e * 8 + r) * 8 + 4 * h + i] for i in range(4)], np.float32
                )
                for h in range(2)
            ]
            sv = [
                np.array([rs_new[r * 8 + 4 * h + i] for i in range(4)], np.float32)
                for h in range(2)
            ]
            s_n = np.float32(0.0)
            ss_n = np.float32(0.0)
            for ww in range(8):
                s_n = np.float32(s_n + pv[ww // 4][ww % 4])
                ss_n = np.float32(ss_n + sv[ww // 4][ww % 4])
            assert s_o.view(np.uint32) == s_n.view(np.uint32)
            assert ss_o.view(np.uint32) == ss_n.view(np.uint32)
            assert np.float32(ss_o * inv_h + eps).view(np.uint32) == np.float32(
                ss_n * inv_h + eps
            ).view(np.uint32)


def test_rasm_wiring():
    src = inspect.getsource(ST.layer_part)
    assert "RASM = _rasm(E, TR, RNE)" in src
    assert (
        src.count("**(dict(rasm=1) if RASM else {})") == 2
    )  # gate_pre and router_v2: one layout
    rv = inspect.getsource(FS.router_v2)
    assert "_rasm_sums(c, TR, q, v3)" in rv
    assert "hx.lstore(sm + ((i * 8 + l) * 8 + w) * 4, acc4[i])" in rv
    assert "hx.lstore(sm + ((i * 8 + l) * 8 + w) * 4, acc[i])" in rv
    sums = inspect.getsource(FS._rasm_sums)
    # router_v2's expressions, kept verbatim
    for frag in (
        "sj = F32(0.0)",
        "sj = sj + xf * xf",
        "sj = v3.select(sj, F32(0.0))",
        "S[r_] = S[r_] + sj",
        "S[r_] = S[r_] + S[r_].shuffle_xor(16 >> o, 32)",
        "S = [F32(0.0) for _ in range(TR)]",
    ):
        assert frag in sums
    gp = inspect.getsource(FS.router_gate_pre)
    assert "hx.lstore(sm + rasm_gl(e) + q[j] * 16, G[e][j], align=16)" in gp


# ---------------------------------------------------------------------------------------------- RPOLLTH


def test_rpollth_per_tp_and_keyed_only_when_on():
    for part in ("target", "draft"):
        assert WP.resolve(6, 5, part=part, env={}, tp=4).rpollth == 0
        assert WP.resolve(6, 5, part=part, env={}, tp=8).rpollth == 150
    assert "rpollth" not in _keyed(None, tp=4)
    assert "rpollth" in _keyed(None, tp=8)


def test_rpollth_out_of_range_is_refused():
    with pytest.raises(AssertionError):
        WP.resolve(6, 5, part="target", env={}, tp=4, over={"rpollth": 161})


@pytest.mark.parametrize(
    "over,tr,drs,want",
    [
        ({}, 6, False, 0),
        ({"rpollth": 150}, 6, False, 150),
        ({"rpollth": 160}, 8, False, 160),
        ({"rpollth": 150}, 6, True, 0),  # the draft segment
        ({"rpollth": 150}, 12, False, 0),  # two post passes
    ],
)
def test_rpollth_gate(over, tr, drs, want):
    assert ST._rpollth(_e(over, tr), tr, drs, FS.NE) == want


def test_rpollth_wiring():
    rv = inspect.getsource(FS.router_v2)
    i = rv.index('if fx.const_expr("rpth" in c):')
    # lane 0's hint, then the CTA barrier, then the 3-owner flag wait (the wait that decides)
    assert rv.index('_cnt_hint(c["postcnt"], c["rpth"])', i) < rv.index("hx.bar()", i)
    assert rv.index("hx.bar()", i) < rv.index("wait_own3(", i)
    assert "if t == 0:" in rv[i : rv.index("hx.bar()", i)]
    hint = inspect.getsource(FS._cnt_hint)
    assert (
        "hx.APCNT_HINT_TICKS" in hint and "poll_fail" not in hint
    )  # bounded, never a failure
    # the owners count once, as they start the post (before any pass and before their flags)
    own = inspect.getsource(FS.ffn_post_owner)
    k = own.index('if fx.const_expr("pcnt" in c):')
    assert own.index('hx.atomic_add(c["cnt"], 1)', k) < own.index(
        "for p in range_constexpr(NPS):"
    )
    assert (
        own.count('hx.atomic_add(c["cnt"], 1)') == 2
    )  # the pcnt count and the counter form (no pflag)
    assert 'atomic_add(c["cnt"]' not in inspect.getsource(FS._post_body)
    src = inspect.getsource(ST.layer_part)
    assert "RPT = _rpollth(E, TR, DRS, RNE)" in src
    assert "**(dict(pcnt=1) if RPT else {})" in src
    assert "**(dict(rpth=RPT) if RPT else {})" in src
    assert "postcnt=lc + i64(LY.FFN_POST)" in src and "cnt=lc + i64(LY.FFN_POST)" in src
