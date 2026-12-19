"""The tuned K1 / K2 builds (``MonoBuild.tuned``, from vLLM #63027 and #68124), on CPU: which builds take
them, their scratch and LDS layouts, and the index math they rewrite. The bit-for-bit check against the generic
builds needs a GPU (test/kernels/test_deepseek_v41_kernels.py, TestMonoDeepseekV41Tuned: the default builds
against the generic ones on the same inputs)."""

from types import SimpleNamespace

import pytest

from sgl_amd_mono.deepseek_v41.gfx950 import layer as L
from sgl_amd_mono.deepseek_v41.gfx950.attention import plan as P
from sgl_amd_mono.deepseek_v41.gfx950.stages import moe
from sgl_amd_mono.deepseek_v41.gfx950.stages.moe_shape import (
    EXPERTS,
    MoeBuild,
    route_shape,
)
from sgl_amd_mono.deepseek_v41.gfx950.stages.seam import HIDDEN


def test_tuned_builds():
    # every compress ratio and kind of the target at TP2 (vLLM #68124), with either ug width
    assert L.MonoBuild(6, 2, ug_groups=1).tuned
    assert L.MonoBuild(18, 2, compressed=False, index=True, tok_par=True).tuned
    # the control, the FFN launch, TP4 and the DSpark draft's route stay generic
    assert not L.MonoBuild(18, 2, generic=True).tuned
    assert not L.MonoBuild(18, 2, ffn=True).tuned
    assert not L.MonoBuild(6, 4).tuned
    assert not L.MonoBuild(6, 2, experts=128, topk=3, ug_groups=1).tuned


@pytest.mark.parametrize("s", [1, 6, 12, 18, 30, 48])
def test_tuned_scratch_is_disjoint(s):
    lay = L.scratch_layout(
        s, 2, True, True, experts=384, topk=6, ug_groups=2, swa_width=128
    )
    spans = sorted(
        (o, o + n, k) for k, (o, n) in lay.items() if k not in L.SHARED_REGIONS
    )
    for (_, e0, k0), (o1, _, k1) in zip(spans, spans[1:]):
        assert e0 <= o1, (k0, k1)
    assert {"sdx", "dpb"} <= set(lay)
    gen = L.scratch_layout(
        s, 2, True, False, experts=384, topk=6, ug_groups=2, swa_width=128
    )
    assert not {"sdx", "dpb"} & set(gen)
    # the polled flags' copies: whole lines a copy, COPIES of them
    for name, n in (("xrdy", 2 * s), ("qrdy", s), ("crdy", s * P.Dims(2).heads // 8)):
        assert lay[name][1] == P.COPIES * P.flag_stride(n) * P.PAIR
        assert gen[name][1] == n * P.PAIR


def test_flag_copies():
    assert (
        P.flag_stride(1) == 16 and P.flag_stride(16) == 16 and P.flag_stride(17) == 32
    )
    assert P.on_copy(0, 5) == 5
    assert P.flag_copy({"tuned": False}, 13, 32) == 0
    assert P.flag_copy({"tuned": True}, 13, 32) == 13 % P.COPIES * 32


# a gfx950 CU's LDS; the persistent grid is one CTA a CU (``common.arch.GFX950_BLOCKS``)
LDS_BYTES = 160 * 1024


def moe_lds_bytes(s, rs):
    """``moe.moe_smem``'s members (red, tab, pair, stage), 16-byte aligned."""
    words = (
        2 * moe.WAVES * 64 * 4,
        rs.tab_words,
        moe.ROWS * s,
        sum(moe.stage_lds(s, rs)["words"].values()),
    )
    return sum(-(-4 * w // 16) * 16 for w in words)


@pytest.mark.parametrize("s", range(1, L.MAX_TOKENS + 1))
@pytest.mark.parametrize("tuned", [False, True])
def test_moe_lds_fits_a_cu(s, tuned):
    # one CTA a CU: the MoE stages' LDS (K2's largest member) fits the CU's
    assert moe_lds_bytes(s, route_shape(MoeBuild(s, 2, tuned=tuned))) <= LDS_BYTES


@pytest.mark.parametrize("s", [1, 4, 6, 7, 12, 13, 18, 24, 36, 48])
def test_down_pipe_lds(s):
    rs = route_shape(MoeBuild(s, 2, tuned=True))
    lay = moe.stage_lds(s, rs)
    gen = moe.stage_lds(s, route_shape(MoeBuild(s, 2)))
    if moe.down_lds(rs):
        # every pick's MID row (``down_slots_lds``, at most DOWN_LDS_PICKS picks) outgrows
        # the generic stage words at these widths, but not the widest build's, and fits a CU
        widest = moe.stage_lds(L.MAX_TOKENS, route_shape(MoeBuild(L.MAX_TOKENS, 2)))
        assert lay["words"]["all"] <= widest["words"]["all"]
        assert moe_lds_bytes(s, rs) <= LDS_BYTES
    else:
        # the tuned layout fits the generic stage words (the pipelined MID block takes the ug stage's)
        assert lay["words"]["all"] <= gen["words"]["all"] + 32
    if moe.down_pipe(rs):
        # with ``down_lds`` (at or below DOWN_LDS_PICKS) the block holds every pick's row;
        # else as many as fit
        assert lay["pipe_picks"] >= 1
        if moe.down_lds(rs):
            assert lay["pipe_picks"] == s * rs.topk
        off = lay["offsets"]
        # the MID block past the contributions and shared rows, MIDS past it
        assert off["dmid"] >= off["sdl"] + 2 * s * moe.ROWS
        assert off["dmids"] == off["dmid"] + lay["pipe_picks"] * rs.dims.mid_words
    else:
        assert lay.get("pipe_picks", 0) == 0


def test_shared_offload_fits_the_grid():
    extra = moe.DOWN_TASKS - moe.BLOCKS
    assert moe.DSH_UNITS == 2 * extra and moe.DSH_RANKS == 3 * extra <= moe.BLOCKS


# --skewed in test_deepseek_v41_kernels.py (every row routed to the same TOPK experts)
SKEWED_WIDTHS = (7, 11, 13, 18, 24, 36, 48)


@pytest.mark.parametrize("s", SKEWED_WIDTHS)
def test_skewed_route_outgrows_the_pipe(s):
    # the GPU test's skewed route gives each of its experts every row: the first down round
    # of a two-task CTA then holds more picks than the pipe's LDS block, so ``down_round_pipe``
    # takes ``fits`` false and ``down_slot`` reads MID directly
    rs = route_shape(MoeBuild(s, 2, tuned=True))
    assert moe.down_pipe(rs) and 2 in moe.DOWN_PIPE_N
    per_round = moe.WAVES * (moe.DOWN_R_MAX // 2)
    assert min(per_round, rs.topk) * s > moe.stage_lds(s, rs)["pipe_picks"]


class Traced:
    """An int32 index as FlyDSL traces it: the value, and each operation applied to it."""

    def __init__(self, v, ops):
        self.v, self.ops = v, ops

    def _op(self, name, other, f):
        self.ops.append(name)
        return Traced(
            f(self.v, other.v if isinstance(other, Traced) else other), self.ops
        )

    def __rshift__(self, o):
        return self._op(">>", o, lambda a, b: a >> b)

    def __and__(self, o):
        return self._op("&", o, lambda a, b: a & b)

    def __floordiv__(self, o):
        return self._op("//", o, lambda a, b: a // b)

    def __mod__(self, o):
        return self._op("%", o, lambda a, b: a % b)

    def __add__(self, o):
        return self._op("+", o, lambda a, b: a + b)

    __radd__ = __add__

    def __mul__(self, o):
        return self._op("*", o, lambda a, b: a * b)

    __rmul__ = __mul__


def _int32(t):
    v = (t.v if isinstance(t, Traced) else t) & 0xFFFFFFFF
    v = v - (1 << 32) if v >= 1 << 31 else v
    return Traced(v, t.ops) if isinstance(t, Traced) else v


@pytest.fixture
def traced(monkeypatch):
    """``stages.moe``'s FlyDSL casts on ``Traced`` values (Uint32 reinterprets the bits)."""

    def uint32(t):
        t.ops.append("u32")
        return Traced(t.v & 0xFFFFFFFF, t.ops)

    fake = SimpleNamespace(Uint32=uint32, Int32=_int32)
    monkeypatch.setattr(moe, "fx", fake)
    return fake


INDICES = list(range(0, 4096, 7)) + [2**31 - 1 - k for k in range(0, 4096, 13)]


@pytest.mark.parametrize("d", [1, 4, 16, 32, 64, 128, 256])
def test_udiv_umod_power_of_two(traced, d):
    # a shift and a mask: floor division for any sign
    for x in INDICES + [-1, -7, -4096]:
        ops = []
        assert moe.udiv(Traced(x, ops), d).v == x // d
        assert moe.umod(Traced(x, ops), d).v == x % d
        assert set(ops) <= {">>", "&"}


@pytest.mark.parametrize("d", [6, 320, 384, 768])
def test_udiv_umod_other_divisors(traced, d):
    # an unsigned 32-bit division: the same as // and % for every index a launch forms (>= 0)
    for x in INDICES:
        ops = []
        assert moe.udiv(Traced(x, ops), d).v == x // d
        assert moe.umod(Traced(x, ops), d).v == x % d
        assert ops == ["u32", "//", "u32", "%"]
    # ``unsigned`` false is main's signed // and %
    ops = []
    assert moe.udiv(Traced(-7, ops), d, False).v == -7 // d and ops == ["//"]
    # untraced (a Python int): plain // and %
    assert moe.udiv(12345, d) == 12345 // d and moe.umod(12345, d) == 12345 % d


def test_scale_index_u_shifts_and_masks(traced):
    from sgl_amd_mono.common.mx import scale_index

    for cols in (40, 48, 160):
        for row in range(0, 96, 7):
            for col in range(0, cols, 3):
                ops = []
                got = moe.scale_index_u(
                    Traced(row, ops), Traced(col, ops), cols, sm=True
                )
                assert got.v == scale_index(row, col, cols)
                assert "//" not in ops and "%" not in ops


def test_oob_lanes_read_past_w2(traced):
    # a dead lane's load (``oob``) reads dword OOB_DWORD of a resource of OOB_RECORDS bytes
    # (``oob_rsrc``): past the end, so it returns 0; every live load of a tuned build's
    # largest weight, w2 at TP2 (384 experts), lies inside the records
    class Live:
        def select(self, a, b):
            return a, b

    assert moe.oob(None, 5) == 5
    live_i, dead_i = moe.oob(Live(), 5)
    assert live_i == 5 and dead_i * 4 >= moe.OOB_RECORDS
    d = route_shape(MoeBuild(48, 2, tuned=True)).dims
    assert EXPERTS * HIDDEN * d.inter // 2 < moe.OOB_RECORDS
    # another expert count never takes the tuned loads
    assert not L.MonoBuild(6, 2, experts=2 * EXPERTS).tuned


@pytest.mark.parametrize("half", [0, 1])
def test_lds_scales_half_matches_lds_scales(monkeypatch, half):
    # ``down_mfma``'s tuned scale reads against the generic ones, on a fake LDS of random words
    import random

    rng = random.Random(half)
    mem = {}

    def ptr_load(a):
        return mem.setdefault(a, rng.getrandbits(32))

    monkeypatch.setattr(moe, "fx", SimpleNamespace(ptr_load=ptr_load))
    d = route_shape(MoeBuild(24, 2, tuned=True)).dims
    blk = d.inter // 128
    for lane in range(64):
        want = moe.lds_scales(0, half * 16 + lane % 16, lane, 0, blk, d.down_scale_cols)
        assert moe.lds_scales_half(0, half, lane, blk) == want


# the window ``ug_leave_tasks`` gives at a request's verify widths, 18-48 rows
UG_LEAVE_WINDOW = {18: 320, 24: 384, 30: 448, 36: 512, 42: 576, 48: 640}


@pytest.mark.parametrize("s", range(1, L.MAX_TOKENS + 1))
@pytest.mark.parametrize("tuned", [False, True])
def test_ug_leave_gate(s, tuned):
    """The two-task CTAs leave ug early only in tuned builds from 18 rows (several pick
    tiles); the leaving window (DOWN_TASKS - BLOCKS queued tasks) lies within its distance
    from the queue's end, and every task number stays below the leave bit."""
    rs = route_shape(MoeBuild(tokens=s, tp=2, tuned=tuned))
    on = moe.ug_leave(SimpleNamespace(tokens=s), rs)
    assert on == (tuned and s >= 18)
    if on:
        assert s > moe.TILE
        assert moe.DOWN_TASKS - moe.BLOCKS < moe.ug_leave_tasks(s)
        # a queued value reaches ug_total + BLOCKS - 1 (the offset, one take past the end)
        assert rs.max_tiles * rs.ug_parts + moe.BLOCKS <= moe.UG_LEAVE
    if s in UG_LEAVE_WINDOW:
        assert moe.ug_leave_tasks(s) == UG_LEAVE_WINDOW[s]


def _down_paths(s):
    return {
        n: moe.down_path(route_shape(MoeBuild(tokens=s, tp=2, tuned=True)), n)
        for n in (1, 2)
    }


@pytest.mark.parametrize("s", range(1, L.MAX_TOKENS + 1))
def test_down_path_by_width(s):
    """Which down stage a one- and a two-task CTA run at each tuned TP2 width: MID rows in
    LDS at 1-6 rows, the one-task CTAs' register stream and the two-task CTAs' pipelined
    rounds at 7-12, the pipelined rounds (two-task) and the plain rounds (one-task) past
    12; a generic build and the draft route always run the plain rounds."""
    want = (
        {1: "lds", 2: "lds"}
        if s <= 6
        else {1: "stream", 2: "pipe"}
        if s <= 12
        else {1: "rounds", 2: "pipe"}
    )
    assert _down_paths(s) == want
    # a generic build (the draft route is never tuned: test_tuned_builds)
    assert {
        moe.down_path(route_shape(MoeBuild(tokens=s, tp=2)), n) for n in (1, 2)
    } == {"rounds"}
    # the register stream and the LDS slots take one pick tile a slot (no j0 loop)
    rs = route_shape(MoeBuild(tokens=s, tp=2, tuned=True))
    if moe.down_stream(rs) or moe.down_lds(rs):
        assert s <= moe.TILE
