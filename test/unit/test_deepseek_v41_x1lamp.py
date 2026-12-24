"""The tp8-x1lamp knob of the gfx1250 step kernel (plan/width_plan.py xlamp): the two c1 TP exchanges (TP1 and TP2) in
the Lamport format (kernels/xlamp.py). On at TP8, off at TP4 (TP_DEFAULTS); absent from every build's key when off.
Checked here on the CPU: the word encoding (never 0, decodes back bit for bit, so the sums are the tagged form's bits),
the byte layout (8 B units, owner-private 128 B lines, inside the tagged form's area, below the Engram / arrival-flag
words), the reset coverage (each owner clears exactly the units it read), the region rotation over the launches and
segments (every push finds its units cleared, no unread unit is cleared), and the source contracts the ordering argument
rests on (the FFN post drains its stores before its pflag)."""

import inspect
import random
import re

import numpy as np
import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250.kernels import attention as AS  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import dims as D  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import engram as ES  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import front as FS  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import moe as MS  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import step as ST  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import xlamp as XL  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels.rows import TP3W, TPTG  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402

WIDTHS = (5, 6)  # the c1 draft / target rows
MASK = 0xFFFFFFFF


def _plan(tp, part="target"):
    return WP.resolve(6, 5, part=part, env={}, tp=tp)


def _keyed(tp):
    return {name for part in ("target", "draft") for name, _ in _plan(tp, part).key()}


def test_knob_per_tp_and_keyed_only_when_on():
    for part in ("target", "draft"):
        assert _plan(4, part=part).xlamp is False
        assert _plan(8, part=part).xlamp is True
    assert "xlamp" not in _keyed(4) and "xlamp" in _keyed(8)
    assert "xlamp_site" not in WP.KNOB


@pytest.mark.parametrize(
    "tp,tr,want",
    [
        (4, 6, 0),
        (8, 6, 3),
        (8, 5, 3),
        (8, 7, 0),
        (8, 12, 0),
    ],
)
def test_site_gate(tp, tr, want):
    assert ST._xlamp({"P": _plan(tp)}, tr) == want


def test_geometry_constants_match_the_kernels():
    assert (
        (XL.NOWN, XL.NRC, XL.MAX_ROWS) == (AS.NOWN, MS.NRC, MS.RPG) == (FS.NOWN, 40, 6)
    )
    for tr in range(1, XL.MAX_ROWS + 1):
        assert XL.tpg2(tr) == AS._tp3_geom({"TR": tr})[3]
        assert (
            MS.dn_passes(tr) == 1 and not MS.dnu_on(tr, FS.TOPK) and tr * 32 <= 256
        )  # one push pass, no union down, recv_owner_s


# ---------------------------------------------------------------- encoding
def _bf16_nan(h):
    return (h & 0x7F80) == 0x7F80 and (h & 0x7F) != 0


def test_encoding_never_zero_and_decodes_back():
    special = [
        0x0000,
        0x8000,
        0x0001,
        0x8001,
        0x7F80,
        0xFF80,
        0x7FC0,
        0xFFC0,
        0xFFFF,
        0x7FFF,
        0x3F80,
        0xBF80,
    ]
    words = [(hi << 16) | lo for hi in range(0x10000) for lo in special] + [
        (lo << 16) | hi for hi in range(0x10000) for lo in special
    ]
    rng = random.Random(1)
    words += [rng.getrandbits(32) for _ in range(200000)]
    for w in words:
        e = XL.enc_py(w)
        assert e != 0
        if w != MASK:
            assert XL.dec_py(e) == w, hex(w)
        else:  # the one word not sent as itself: two -NaN with every payload bit, sent as two NaNs
            assert (
                e == XL.NAN2 & MASK
                and XL.dec_py(e) == e
                and _bf16_nan(e & 0xFFFF)
                and _bf16_nan(e >> 16)
            )


def _f32(b16):
    return np.array([b16 << 16], dtype=np.uint32).view(np.float32)[0]


def _rne_bf16(x):
    u = int(np.array([x], dtype=np.float32).view(np.uint32)[0])
    if (u & 0x7F800000) == 0x7F800000 and (u & 0x7FFFFF):
        return (u >> 16) | 0x40
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def _tp1_sum(own, peers):
    """tp3_sum's order: own first, then the peers by rank, f32."""
    s = np.float32(_f32(own))
    for p in peers:
        s = np.float32(s + _f32(p))
    return _rne_bf16(s)


def _tp2_sum(srcs):
    """recv_owner_s's order: +0.0, then the sources by rank 0 .. TP - 1, f32."""
    s = np.float32(0.0)
    for p in srcs:
        s = np.float32(s + _f32(p))
    return _rne_bf16(s)


def test_sums_are_the_tagged_forms_bits():
    """Each peer word goes through enc -> the wire -> dec: the halves the sum reads are the sent halves, so the sums (and the
    sign of every zero) are the same bits."""
    rng = random.Random(7)
    pool = [0x0000, 0x8000, 0x0001, 0x8001, 0x3F80, 0xBF80, 0x7F80, 0xFF80] + [
        rng.getrandbits(16) for _ in range(64)
    ]
    pool = [h for h in pool if not _bf16_nan(h)]
    for _ in range(4000):
        lo = [rng.choice(pool) for _ in range(D.TP)]
        hi = [rng.choice(pool) for _ in range(D.TP)]
        words = [(h << 16) | lw for lw, h in zip(lo, hi)]
        wire = [XL.dec_py(XL.enc_py(w)) for w in words]
        assert wire == words
        for half in (lambda w: w & 0xFFFF, lambda w: w >> 16):
            a = [half(w) for w in words]
            b_ = [half(w) for w in wire]
            assert _tp2_sum(a) == _tp2_sum(b_)
            for rank in range(D.TP):
                pa = [a[o] for o in range(D.TP) if o != rank]
                pb = [b_[o] for o in range(D.TP) if o != rank]
                assert _tp1_sum(a[rank], pa) == _tp1_sum(b_[rank], pb)


# ---------------------------------------------------------------- byte layout
@pytest.mark.parametrize("tr", WIDTHS)
def test_tp1_layout(tr):
    tg2 = XL.tpg2(tr)
    units = {}
    for b in range(XL.NOWN):
        for tt in range(tg2):
            u = XL.tp1_unit(b, tt, tr)
            assert u not in units
            units[u] = b
    lines = {}
    for u, b in units.items():  # every 128 B line holds one owner's units only
        assert lines.setdefault(u // XL.LINE_UNITS, b) == b
    assert (XL.tp1_unit(0, 0, tr) * 8) % 128 == 0 and (XL.lstr(tr) * 8) % 128 == 0
    end = XL.tp1_bytes(tr)
    assert (
        max(units) * 8 + 8 <= end <= TP3W(tr) * 16
    )  # inside the tagged form's tp3 area
    assert end <= ES.eng_eoff(tr) * 16  # below the Engram kv words of region par * 2
    assert (
        sum(1 for _ in units) * 8 * 2 == XL.NOWN * tg2 * 16
    )  # half the tagged form's bytes


@pytest.mark.parametrize("tr", WIDTHS)
def test_tp2_layout_and_read_map(tr):
    written = {}
    for r in range(tr):
        for s in range(XL.NRC):
            for lane in range(32):
                u = XL.tp2_unit(r, s, lane)
                assert (
                    u not in written and u == (r * MS.NRC + s) * 32 + lane
                )  # push_row's slot
                written[u] = (r, s)
    for (
        u,
        rs,
    ) in written.items():  # a routed CTA's 32 units fill 2 whole lines of its own
        assert all(written.get(v) == rs for v in range(u // 16 * 16, u // 16 * 16 + 16))
    read = {}
    for b in range(XL.NOWN):
        for r in range(tr):
            for q in range(8):
                u = XL.tp2_read_unit(r, b, q)
                assert u not in read
                read[u] = b
    assert set(read) == set(written)  # every unit is read by exactly one owner
    assert (
        XL.tp2_bytes(tr) == len(written) * 8 <= MS.RF_SLOT(0) * 16
    )  # below the arrival flags of region par * 2 + 1


def test_slot_base_is_the_tagged_forms():
    for region in range(D.TP_REGIONS):
        for src in range(D.TP):
            assert (
                XL.slot_off(region, src)
                == ((region * D.TP) * TPTG() + src * TPTG()) * 16
            )


# ---------------------------------------------------------------- reset coverage
@pytest.mark.parametrize("tr", WIDTHS)
@pytest.mark.parametrize("sites", (1, 2, 3))
def test_reset_covers_exactly_what_the_owner_read(tr, sites):
    for rank in range(D.TP):
        allc = set()
        for b in (0, 1, 2, 3, 77, 159):
            st = XL.reset_units(b, rank, tr, sites)
            assert len(st) == XL.reset_count(tr, sites)
            assert [
                XL.reset_index_py(i, b, rank, tr, sites) for i in range(len(st))
            ] == st  # the device arithmetic
            cl = {(k, o, u + d) for k, o, u in st for d in (0, 1)}
            assert len(cl) == 2 * len(st)
            want = set()
            if sites & 1:
                want |= {
                    (1, o, XL.tp1_unit(b, tt, tr))
                    for o in range(D.TP)
                    if o != rank
                    for tt in range(XL.tpg2(tr))
                }
            if sites & 2:
                want |= {
                    (2, o, XL.tp2_read_unit(r, b, q))
                    for o in range(D.TP)
                    for r in range(tr)
                    for q in range(8)
                }
            assert want <= cl  # everything read is cleared
            extra = cl - want  # beyond it: only the owner's TP1 line padding
            assert all(
                k == 1 and b * XL.lstr(tr) <= u < (b + 1) * XL.lstr(tr)
                for k, o, u in extra
            )
            assert not (allc & cl)  # no two owners clear the same unit
            allc |= cl


# ---------------------------------------------------------------- region rotation
def _launches(n):
    """The served order: target launch (layers 0 .. NL - 1), draft launch (NL .. NL + NDR - 1), each flips the epoch; also
    the one-launch form (part all) every third step."""
    NL, NDR = D.LAYERS, D.DRAFT_LAYERS
    out = []
    for k in range(n):
        if k % 3 == 2:
            out.append([(0, NL, 6), (NL, NL + NDR, 5)])
        else:
            out.append([(0, NL, 6)])
            out.append([(NL, NL + NDR, 5)])
    return out


def test_region_rotation_every_push_finds_its_units_clear():
    """Owner-level model of one rank's receive halves: per (half, region) the state of the units an owner reads -- 'clear',
    'data' (pushed, not yet read) or 'read'. The kernel's schedule per layer L (parity p): TP1 push into region 2p, the
    deferred clear of regions 2(1-p), 2(1-p)+1 (layer L - 1's), TP1 read, TP2 push into region 2p+1, TP2 read, and on the
    segment's last layer the clear of regions 2p, 2p+1. A push must find 'clear'; a clear must never hit 'data'."""
    st = {}
    ep = 0
    for launch in _launches(12):
        half = ep & 1
        for lo, hi, tr in launch:
            for L in range(lo, hi):
                p = L % 2

                def push(reg):
                    assert st.get((half, reg), "clear") == "clear", (
                        ep,
                        L,
                        reg,
                        st.get((half, reg)),
                    )
                    st[(half, reg)] = "data"

                def read(reg):
                    assert st[(half, reg)] == "data"
                    st[(half, reg)] = "read"

                def clear(reg):
                    assert st.get((half, reg), "clear") != "data", (ep, L, reg)
                    st[(half, reg)] = "clear"

                push(2 * p)
                clear(2 * (1 - p))
                clear(2 * (1 - p) + 1)
                read(2 * p)
                push(2 * p + 1)
                read(2 * p + 1)
                if L == hi - 1:
                    clear(2 * p)
                    clear(2 * p + 1)
        assert all(
            v == "clear" for (h, _), v in st.items() if h == half
        )  # a launch leaves its half clear
        ep += 1


# ---------------------------------------------------------------- source contracts
def test_ffn_post_drains_before_its_flag():
    """The clears are ordered before any next write by the FFN post's s_wait_storecnt 0 + barrier before its pflag."""
    src = inspect.getsource(FS.ffn_post_owner)
    tail = src[src.rindex("hx.wait_storecnt0()") :]
    assert re.match(
        r"hx\.wait_storecnt0\(\)\s+hx\.bar\(\)\s+if t == 0:\s+if fx\.const_expr\(\"pflag\" in c\)",
        tail,
    )


def test_step_wires_the_lamport_paths():
    src = inspect.getsource(ST.layer_part)
    assert (
        'XL.reset(dict(t=t, b=b, rank=rank, recv=c["recv"]), (1 - par) * 2, (1 - par) * 2 + 1, TR, XLS)'
        in src
    )
    assert (
        'XL.reset(dict(t=tq5, b=b, rank=rank, recv=c["recv"]), par * 2, par * 2 + 1, TR, _xlamp(E, TR))'
        in src
    )
    assert (
        "AS.tp3_sum_l if XLS & XL.SITE_TP1 else AS.tp3_sum" in src
        and "MS.recv_owner_sl(" in src
    )
    i_push = src.index("own3 = AS.tp3_push(")
    i_reset = src.index("(1 - par) * 2, (1 - par) * 2 + 1")
    i_sum = src.index("AS.tp3_sum_l if")
    i_post = src.index("FS.ffn_post_owner(dict(t=tq6")
    assert (
        i_push < i_reset < i_sum < i_post
    )  # cleared in the TP1 flight, drained by the FFN post
    assert '"xlamp" in c' in inspect.getsource(
        AS.tp3_push
    ) and '"xlamp" in c' in inspect.getsource(MS.push_row)
    for f in (AS.tp3_sum_l, MS.recv_owner_sl):
        s = inspect.getsource(f)
        assert "hx.peek_many(" in s or "_tp3_peek_l(" in s
        assert "XL.dec(" in s and "!= tag" not in s
