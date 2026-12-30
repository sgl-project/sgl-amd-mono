"""The target head's h1x tiling (headx): the only path (no knob, no key entry), taken only at TP8 (TPC_T 4) for one
16-row group of head rows. A python model of head_once_r8's tile / K-part / reduce indexing (checked against the source)
shows that the h1x call (TW_X tiles a wave, TPC_T tiles a CTA) writes every tile once with the same f32 bits as the
default call (TW 2, TPC 8): each tile's 2 K parts are summed step by step in the same order and then added p0 + p1. It
also shows the default call's CTAs past NT / 8 at TP8 stream only wrapped tiles they never store, and that the one-line
fix (TW 2, TPC_T: 4 K parts) is not bit-identical."""

import inspect

import numpy as np
import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250.kernels import head as HF  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import step as ST  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import tail as TL  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402

CTAS, WAVES = HF.CTAS_H, 8


# ---------------------------------------------------------------------------------------------- the gate


def test_headx_is_the_only_path():
    assert "headx" not in WP.KNOB
    for part in ("target", "draft"):
        plan = WP.resolve(6, 5, part=part, env={})
        assert not hasattr(plan, "headx")
        assert "headx" not in dict(plan.key())


@pytest.mark.parametrize("tr", [6, 12, 18, 48])
def test_headx_gate(tr):
    rows = TL.SF.geom(tr)[0]
    want = HF.TPC_T == 4 and rows <= 16 and HF.head_nph(rows) == 1
    assert ST._headx(tr) is want


def test_headx_wiring():
    tsrc = inspect.getsource(TL.target)
    i = tsrc.index("if fx.const_expr(headx):")
    call = tsrc[i : tsrc.index("else:", i)]
    assert (
        "HF.head_once_r8(P['xh'], P['hw'], P['logits'], t, t % 32, t // 32, sm, b, 2, HF.TW_X, ROWS_, HF.TPC_T)"
        in call
    )
    # the draft head: its own cut (TW 2) with one row group, the target's past it
    dsrc = inspect.getsource(TL.draft)
    assert "headx" not in dsrc and "2 if QRD <= 16 else HF.TW_X" in dsrc
    bsrc = inspect.getsource(ST.build)
    assert "_hdx = _headx(TR)" in bsrc
    assert bsrc.count("headx=_hdx") == 2


# ---------------------------------------------------------------------------------------------- the indexing model


def test_model_matches_head_once_r8_source():
    src = inspect.getsource(HF.head_once_r8)
    for s in (
        "KP = 8 * TW // TPC",
        "NSW = NS8 // KP",
        "kq = w % KP",
        "grp = w // KP",
        "tiles = [(b * TPC + grp * TW + i) % NT for i in range(TW)]",
        "wt = [wb + i64(tiles[i]) * (NS8 * BLK8) + i64(kq * NSW) * BLK8 for i in range(TW)]",
        "ks = kq * NSW + s",
        "acc[i] = hx.wmma_mx(a[i][0], a[i][1], bv, sb, acc[i])",
        "if fx.const_expr(KP == 1):",
        "hx.lstore(gbase + ((i * KP + kq) * 32 + l) * 32, acc[i])",
        "tile = b * TPC + grp * TW + kq",
        "fin = (kq < TW) & (tile < NT)",
        "sacc = hx.lload(gbase + ((kq * KP + 0) * 32 + l) * 32, F32, 8)",
        "for q in range_constexpr(1, KP):",
        "sacc = sacc + hx.lload(gbase + ((kq * KP + q) * 32 + l) * 32, F32, 8)",
        "if TW == 1 and KP == 2:",
        "NR = nr_x(NSW, HNB)",
    ):
        assert s in src, s


def _run(TW, TPC, prod):
    """head_once_r8's MTH 1 path on prod[tile][k-step] (f32: one lane's WMMA contribution of a K128 step): the wave
    accumulations in step order, the LDS partials, the reducers' q order. Returns (out[tile], loads[cta], stores[tile])."""
    KP = 8 * TW // TPC
    NSW = HF.NS8 // KP
    nt = prod.shape[0]
    out = np.full(nt, np.nan, np.float32)
    stores = np.zeros(nt, np.int64)
    loads = np.zeros(CTAS, np.int64)
    for b in range(CTAS):
        part = {}
        for w in range(WAVES):
            kq, grp = w % KP, w // KP
            tiles = [(b * TPC + grp * TW + i) % nt for i in range(TW)]
            for i in range(TW):
                acc = np.float32(0.0)
                for s in range(NSW):
                    acc = np.float32(acc + prod[tiles[i], kq * NSW + s])
                    loads[b] += 1
                part[(grp, i * KP + kq)] = acc
        for w in range(WAVES):
            kq, grp = w % KP, w // KP
            if KP == 1:
                tile = b * 8 + w
                if tile < nt:
                    out[tiles[0]] = part[(grp, kq)]
                    stores[tiles[0]] += 1
                continue
            tile = b * TPC + grp * TW + kq
            fin = (kq < TW) and (tile < nt) if KP > TW else tile < nt
            if fin:
                sacc = part[(grp, kq * KP + 0)]
                for q in range(1, KP):
                    sacc = np.float32(sacc + part[(grp, kq * KP + q)])
                out[tile] = sacc
                stores[tile] += 1
    return out, loads, stores


def _prod(nt, seed=0):
    rng = np.random.default_rng(seed)
    # wide exponent range: a different summation order changes the bits
    return (
        rng.standard_normal((nt, HF.NS8)) * np.exp2(rng.integers(-12, 12, (nt, HF.NS8)))
    ).astype(np.float32)


def test_h1x_is_bit_identical_to_the_default_head():
    nt = HF.NT
    prod = _prod(nt)
    ref, lref, sref = _run(2, 8, prod)
    tw = HF.TPC_T // 4
    got, lgot, sgot = _run(tw, HF.TPC_T, prod)
    assert (sref == 1).all() and (sgot == 1).all()
    assert np.array_equal(ref.view(np.uint32), got.view(np.uint32))
    if (
        HF.TPC_T == 4
    ):  # TP8: half the weight steps a CTA, none of the CTAs past NT / 8 streams only wrapped tiles
        assert lref.max() == 8 * 2 * HF.NS8 // 2 and lgot.max() == 8 * HF.NS8 // 2
        assert lgot.sum() * 2 == lref.sum()
        wrapped = [b for b in range(CTAS) if b * 8 >= nt]
        assert wrapped and wrapped[0] == -(-nt // 8)


def test_h1x_on_the_tp8_shard_and_the_one_line_fix_is_not():
    nt = 1010  # TP8's 16160 vocab rows
    assert HF.tpc_of(nt) == 4
    prod = _prod(nt, 1)
    ref, _, _ = _run(2, 8, prod)
    got, _, _ = _run(1, 4, prod)
    assert np.array_equal(ref.view(np.uint32), got.view(np.uint32))
    alt, _, st = _run(2, 4, prod)  # TW 2, TPC 4: 4 K parts of 10 steps
    assert (st == 1).all()
    assert not np.array_equal(ref.view(np.uint32), alt.view(np.uint32))


def test_h1x_ring_and_lds():
    nsw = HF.NS8 // 2
    nr = HF.nr_x(nsw, HF.HNB)
    assert nsw % nr == 0 and nr <= HF.HNB and nsw >= nr
    if HF.TPC_T == 4:
        assert (HF.HNB, nr) == (10, 10)
    # the 8 waves' rings (1 x nr units each) inside the launch's head LDS; the 4 groups' partials (2 x 1 KB) below the x rows' end
    assert HF.HRB + 8 * nr * HF.HSL <= HF.LDS8
    assert 4 * (1 * 2 * 32 * 32) <= HF.HRB
