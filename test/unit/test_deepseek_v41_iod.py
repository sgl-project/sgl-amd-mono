"""The die-local routed expert layout (width plan ``iod``): the bytes the kernel's own address functions read are the
plain layout's, every unit's bytes are on its domain's side, nothing overlaps, and the CTA map is a permutation."""

import subprocess
import sys

import pytest
import torch

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250 import iod_place as P  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import dims as D  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import iod_layout as L  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import moe as MS  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402

pytestmark = pytest.mark.skipif(L.NG % 2 != 0, reason="TP4 only")


def home(a):
    """The die side of byte offset a (measured: iod_read.hip)."""
    return (a >> 14 ^ a >> 17 ^ a >> 20 ^ a >> 23 ^ a >> 26) & 1


@pytest.fixture
def host(monkeypatch):
    """The kernel's address functions on Python ints, the switch on."""
    for k in ("i64", "I32"):
        monkeypatch.setattr(MS, k, int)
    monkeypatch.setattr(MS.fx, "const_expr", bool)
    monkeypatch.setattr(L, "ON", True)
    monkeypatch.setattr(MS, "SKS2", 64)
    return {"w13": 0, "s13": 0, "w2": 0, "s2": 0}


def _plain(E):
    g = torch.Generator().manual_seed(1)
    H, PAD = D.HID, D.MOE_IPAD
    shapes = dict(
        mw13=(E, 2 * PAD, H // 2),
        ms13=(E, 2 * PAD // 32, H),
        mw2=(E, H, PAD // 2),
        ms2=(E, H // 32, PAD),
    )
    return {
        k: torch.randint(0, 256, s, dtype=torch.uint8, generator=g)
        for k, s in shapes.items()
    }


def test_the_kernel_reads_the_plain_bytes_from_the_units_own_side(host):
    E = 10  # past a w13 pair number of 512: every term of the home rule but a26's
    plain, placed = _plain(E), None
    placed = P.place(plain, chunk=3)
    assert placed["ms13"] is placed["mw13"] and placed["ms2"] is placed["mw2"]
    w13, s13 = plain["mw13"].view(E, -1), plain["ms13"].view(E, -1)
    w2, s2 = plain["mw2"].view(E, -1), plain["ms2"].view(E, -1)
    d13, d2 = placed["mw13"], placed["mw2"]
    used13, used2 = (torch.zeros(t.numel(), dtype=torch.uint8) for t in (d13, d2))

    def check(dst, used, a, n, want, side):
        assert home(a) == home(a + n - 1) == side
        assert torch.equal(dst[a : a + n], want)
        used[a : a + n] += 1

    for e in range(E):
        for g in range(L.NG):
            wb, sb = MS.ug_at(host, e, g)
            for tile in range(4):
                T = g * 4 + tile
                for ks in range(40):
                    a, s = MS.ug_unit(wb, sb, ks, tile)
                    o = T * MS.W13_TS + ks * 1024
                    check(d13, used13, a, 1024, w13[e, o : o + 1024], g // 9 ^ 1)
                    o = T // 2 * MS.W13_KC + ks * 128 + T % 2 * 64
                    check(d13, used13, s, 64, s13[e, o : o + 64], g // 9 ^ 1)
                for m in range(10):  # the TDM segments
                    assert (
                        MS.w13_gran(wb, m) + tile * 4096
                        == MS.ug_unit(wb, sb, 4 * m, tile)[0]
                    )
        for tt in range(MS.NDN):
            wb, sb = MS.dn_at(host, e, tt)
            side = tt >> 5 & 1 ^ 1
            check(
                d2,
                used2,
                wb,
                MS.W2_TS,
                w2[e, tt * MS.W2_TS : (tt + 1) * MS.W2_TS],
                side,
            )
            for ks in range(MS.DNU):
                o = tt // 2 * MS.W2_KC + ks * 128 + tt % 2 * 64
                check(d2, used2, sb + ks * MS.SKS2, 64, s2[e, o : o + 64], side)
    assert used13.max() == 1 and used2.max() == 1


def test_every_expert_is_on_its_side(host):
    for e in range(D.EXPERTS):
        for g in range(L.NG):
            wb, sb = MS.ug_at(host, e, g)
            assert {home(MS.w13_gran(wb, m)) for m in range(10)} | {home(sb)} == {
                g // 9 ^ 1
            }
            assert sb < D.EXPERTS * L.W13_PAIRS * 2 * L.GRAN
        for tt in range(0, MS.NDN, 7):
            wb, _ = MS.dn_at(host, e, tt)
            assert home(wb) == home(wb + MS.W2_TS - 1) == tt >> 5 & 1 ^ 1


@pytest.mark.parametrize("workers", [0, 56])
def test_the_cta_map_is_a_permutation_with_local_jobs(workers):
    for c in range(8):
        for rot in range(4):
            jobs = L.jobs_host(c, rot, workers)
            assert sorted(j for j, _ in jobs.values()) == list(range(L.NJ))
            far = [b for b, (j, d) in jobs.items() if j & 1 != d]
            assert len(far) == 8
            sl = {L.slice_of(j) for j, _ in jobs.values()}
            assert sl == {(r, s) for r in range(6) for s in range(40)}
            assert all(
                (s >> 2) & 1 == j & 1
                for j, _ in jobs.values()
                for s in [L.slice_of(j)[1]]
            )
            # each CTA's domain from its hardware index
            for b, (_, d) in jobs.items():
                k = ((b >> 4) - rot) % 16
                assert d == int((k + c) % 8 >= 4)
    for nr in (1, 2, 23, 60, 200):  # nr union entries: every group once, on its domain
        U = nr * L.NG
        got = []
        for job in range(L.NJ):
            for s in range(U // L.NJ + 1):
                G = L.ug_group((job >> 1) + s * 120, job & 1)
                if G < U:
                    got.append(G)
                    assert L.group_domain(G) == G % L.NG // 9 == job & 1
        assert sorted(got) == list(range(U))
    for d in (0, 1):
        assert sorted(L.dtile(y, d) for y in range(160)) == [
            t for t in range(320) if t >> 5 & 1 == d
        ]


def test_on_by_default_and_keyed(monkeypatch):
    assert WP.PROC.iod == 1 and L.ON
    on = WP.resolve(6, 5, part="target", tp=4, env={})
    monkeypatch.setattr(WP.overrides, "IOD", 0)
    monkeypatch.setattr(WP, "PROC", WP.Proc(**WP.proc_from()))
    off = WP.resolve(6, 5, part="target", tp=4, env={})
    assert set(on.key()) - set(off.key()) == {("iod", 1)}


def test_tp8_has_no_layout():
    code = (
        "from sgl_amd_mono.deepseek_v41.gfx1250 import overrides\n"
        "overrides.TP = {tp}\n"
        "from sgl_amd_mono.deepseek_v41.gfx1250.kernels import iod_layout as L\n"
        "print(L.MODE)\n"
    )
    for tp, want in ((4, "1"), (8, "0")):
        out = subprocess.run(
            [sys.executable, "-c", code.format(tp=tp)], capture_output=True, text=True
        )
        assert out.stdout.strip() == want, out.stderr[-500:]
