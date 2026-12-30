# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""D -> E4 hand-off by tags of the gfx1250 step kernel (plan/width_plan.py dtag): on at TP4 and TP8 (TP_DEFAULTS), absent
from every build's key when off, its gate (one-pass widths of <= 8 rows, target and draft), and the layout it relies on. It
moves D's MXFP8 output from o8 / os into tagged ypart regions: every byte E4's WMMA reads and every scale dword it reads must
be the byte / code D wrote for the same (row, head, dim) in o8 / os, so E4's inputs, and with its unchanged WMMA order and
sums its output, are bit-identical. The tags are the layer's D flag tag: unique per (epoch, layer) across the epoch
counter's wrap."""

import inspect
import types

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250 import buffers as BF  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import attention as AS  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import device as HX  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import dims as DM  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import step as ST  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402

CL, H, HD, HPAD, NQ, KWOA, G = AS.CL, AS.H, AS.HD, AS.HPAD, AS.NQ, AS.KWOA, AS.G


def _plan(tp, part="target", rows=6, trd=5, over=None):
    return WP.resolve(rows, trd, part=part, env={}, tp=tp, over=over)


def _keyed(tp):
    return {name for part in ("target", "draft") for name, _ in _plan(tp, part).key()}


def test_dtag_per_tp_and_keyed_only_when_on():
    for part in ("target", "draft"):
        for tp in (4, 8):
            assert _plan(tp, part).dtag is True
            off = _plan(tp, part, over=dict(dtag=False))
            assert off.dtag is False and "dtag" not in {name for name, _ in off.key()}
    assert "dtag" in _keyed(4) and "dtag" in _keyed(8)


def _kw(rows, tp, e4a=False):
    plan = _plan(tp, "all", max(rows, 6), rows)
    return ST._dtag_kw(dict(P=plan), rows, types.SimpleNamespace(e4a=e4a))


@pytest.mark.parametrize("rows", [5, 6, 8])
def test_dtag_gate_one_pass_narrow(rows):
    for tp in (4, 8):
        assert _kw(rows, tp) == dict(dtagr=1)
    assert _kw(rows, 8, e4a=True) == {}  # E4's both-forms build: not covered


@pytest.mark.parametrize("rows", [9, 12, 18, 48])
def test_dtag_gate_off_past_8_rows(rows):
    assert _kw(rows, 8) == {}


def test_dtag_wiring():
    src = inspect.getsource(ST)
    assert src.count("**_dtag_kw(E, TR, SP)") == 3  # both stage_D calls and stage_E4
    m = inspect.getsource(AS._d_merge)
    # the region word, the sched barrier, then the tag (no drain, no CTA barrier)
    i = m.index("if fx.const_expr(DTG):")
    j = m.index("else:", i)
    seg = m[i:j]
    assert "wait_storecnt0" not in seg and "bar" not in seg.replace("sched.barrier", "")
    assert (
        seg.index('c["stx"](c["ypart"]')
        < seg.index("sched.barrier")
        < seg.index("hx.put(")
    )
    assert 'if fx.const_expr("dflag" in c and not DTG):' in m
    # E4: the old wait only when off; the tag wait bounded and stopped like wait_flags
    for f in (AS._e4_k8, AS._e4_q4):
        e = inspect.getsource(f)
        assert (
            e.index("if fx.const_expr(not DTG):")
            < e.index("hx.cluster_barrier()")
            < e.index("else:")
        )
        assert "_e4_dtag_wait(c, g, w, l, TR)" in e
    wt = inspect.getsource(AS._e4_dtag_wait)
    assert (
        "t0 < fx.Int64(hx.poll_bound())" in wt
        and "hx.stop_cold64(" in wt
        and "hx.poll_fail(" in wt
    )
    assert "cluster_barrier" not in wt and wt.rstrip().count("hx.bar()") == 1


def _o8_off(row, h, d):
    return row * NQ + h * HD + d


@pytest.mark.parametrize("TR", [5, 6, 8])
def test_dtag_writer_and_readers_see_o8_bytes(TR):
    """Every A byte E4 reads (both forms) is the region byte D wrote for the (row, head, dim) the o8 form reads."""
    # D's writer (WMERGE): row cl, segment jj, wave w, lane l < 16 (qv 2 w + l // 8, dims 32 jj + 4 (l % 8) ..): 4 bytes
    wr = {}
    for cl in range(TR):
        for jj in range(CL):
            for w in range(8):
                for ln in range(16):
                    qm = w * 2 + ln // 8
                    if qm % HPAD >= H:
                        continue
                    for e in range(4):
                        off = AS.dt_region(cl * CL + jj, w) + ln * 4 + e
                        assert off not in wr
                        wr[off] = (cl, qm, jj * 32 + (ln % 8) * 4 + e)
    old = {_o8_off(*v): v for v in wr.values()}
    assert (
        len(old) == TR * H * HD
    )  # D writes every (row, head, dim) once, in both layouts

    def check(row_lane, g, h, kb_head, half, offs):
        # ld_op on o8 row lr: kb (absolute in the group) = h * HD + kb_head, + 32 cc + 16 half, 16 bytes each
        for cc in range(4):
            for e in range(16):
                o_old = (
                    row_lane * NQ
                    + g * KWOA
                    + (h - g * 8) * HD
                    + kb_head
                    + cc * 32
                    + half * 16
                    + e
                )
                assert wr[offs[cc] + e] == old[o_old]

    for g in range(G):
        for lr in range(TR):
            for half in range(2):
                for w in range(
                    8
                ):  # _e4_k8: wave w = head g 8 + w, K steps s = dims 128 s ..
                    for s in range(4):
                        offs = AS.dt_a_offs(
                            lr, g * AS.DT_NPG + w // 2, w % 2, s * 128, half
                        )
                        check(lr, g, g * 8 + w, s * 128, half, offs)
                for kq in range(
                    4
                ):  # _e4_q4: K quarter kq = heads g 8 + 2 kq, + 1; step s = head s // 4, dims 128 (s % 4)
                    for s in range(8):
                        offs = AS.dt_a_offs(
                            lr, g * AS.DT_NPG + kq, s // 4, (s % 4) * 128, half
                        )
                        check(lr, g, g * 8 + 2 * kq + s // 4, (s % 4) * 128, half, offs)
    # dt_ld_op: the first part's base + dt_region(cc, 0) is dt_a_offs' part cc
    for row in range(TR):
        for hp in range(AS.NHP):
            for kb in (0, 128, 256, 384):
                offs = AS.dt_a_offs(row, hp, 1, kb, 1)
                assert [offs[0] + AS.dt_region(cc, 0) for cc in range(4)] == offs


@pytest.mark.parametrize("TR", [5, 6, 8])
def test_dtag_codes_are_os_dwords(TR):
    """The tag payload (code of head 2 hp | code of head 2 hp + 1 << 8), the strip the polling waves write from it, and the dword E4
    reads at dt_code_off: byte k = the os code of (row, head, segment kb // 32 + k), as os's dword."""
    import random

    rnd = random.Random(TR)
    code = {
        (r, h, jj): rnd.randrange(1, 255)
        for r in range(TR)
        for h in range(H)
        for jj in range(CL)
    }
    os_ = {}
    for (r, h, jj), v in code.items():
        os_[r * (NQ // 32) + h * (HD // 32) + jj] = v
    for g in range(G):
        strip = {}
        for pw in range(AS.DT_NPG):  # E4 polling wave pw: pair hp = g 4 + pw
            hp = g * AS.DT_NPG + pw
            for ln in range(32):
                for k in range(AS.dt_rounds(TR)):
                    ic = AS.dt_poll_ic(ln, k, TR)
                    pay = code[(ic // CL, 2 * hp, ic % CL)] | (
                        code[(ic // CL, 2 * hp + 1, ic % CL)] << 8
                    )
                    strip[AS.DT_STRIP + pw * 256 + ic] = pay & 255
                    strip[AS.DT_STRIP + pw * 256 + 128 + ic] = (pay >> 8) & 255
        for lr in range(TR):
            for h in range(g * 8, g * 8 + 8):
                hl = h - g * 8
                for s in range(4):
                    o = AS.dt_code_off(hl // 2, hl % 2, lr, s * 128)
                    assert o % 4 == 0
                    new = [strip[o + k] for k in range(4)]
                    oo = lr * (NQ // 32) + (g * KWOA + hl * HD + s * 128) // 32
                    assert new == [os_[oo + k] for k in range(4)]
    assert AS.DT_STRIP >= 16384 and AS.DT_NPG * 256 <= 1024


@pytest.mark.parametrize("TR", [5, 6, 8])
def test_dtag_polls_cover_every_publisher(TR):
    seen = {
        AS.dt_poll_ic(ln, k, TR) for ln in range(32) for k in range(AS.dt_rounds(TR))
    }
    assert seen == set(range(TR * CL))
    assert AS.dt_rounds(TR) <= 4


def test_dtag_regions_and_tags_layout():
    ypart = (
        BF.scratch_sizes(DM.T_MAX)["ypart"]
        if hasattr(BF, "scratch_sizes")
        else 256 * DM.T_MAX * 32 * 4
    )
    n = 8 * CL
    # a region a (ic, pair), 128 B aligned; data [0, 64) and the tag [DT_TAG, + 8) in its first 128 B line
    regs = sorted(AS.dt_region(ic, hp) for ic in range(n) for hp in range(AS.NHP))
    assert all(r % 128 == 0 for r in regs) and len(set(regs)) == len(regs)
    assert all(b - a >= AS.DTR for a, b in zip(regs, regs[1:]))
    assert 64 <= AS.DT_TAG and AS.DT_TAG % 8 == 0 and AS.DT_TAG + 8 <= 128
    assert regs[-1] + AS.DTR <= ypart
    # the pair of D wave w: heads 2 w, 2 w + 1; E4 group g's pairs g 4 .. g 4 + 3
    assert AS.NHP * 2 == H and AS.DT_NPG * G == AS.NHP


def _i32(x):
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x & (1 << 31) else x


def _epoch32(tep, layer, site):
    return _i32(
        _i32(tep * (HX.LAYER_SLOTS * HX.SITES) + layer * HX.SITES + site) | -2147483648
    )


def test_dtag_tag_is_unique_per_epoch_and_layer():
    """The tag D puts (c["dtag"] = epoch32(tep, Ly, F_D)) never equals a zeroed word, another layer's tag of the same launch, or any
    tag of the previous launch, including where tep wraps (2^21 epochs of the tag, 2^31 of the int32 counter)."""
    src = inspect.getsource(HX.epoch32)
    assert (
        "(tep * (LAYER_SLOTS * SITES) + layer * SITES + site) | I32(-2147483648)" in src
    )
    assert "dfl, dtg = flag(F_D, Ly)" in inspect.getsource(ST)
    assert "hx.epoch32(tep, Lf, site[1])" in inspect.getsource(ST)
    site = ST.F_D[1]
    nl = HX.LAYER_SLOTS
    for t0 in (
        0,
        1 << 20,
        (1 << 21) - 2,
        (1 << 31) - 3,
        -(1 << 31),
        -3,
    ):
        for tep in (_i32(t0 + d) for d in range(4)):
            prev = _i32(tep - 1)
            now = [_epoch32(tep, ly, site) for ly in range(nl)]
            before = {_epoch32(prev, ly, site) for ly in range(nl)}
            assert len(set(now)) == nl
            assert all(t < 0 and t != 0 for t in now)  # bit 31 set: never a zeroed word
            assert not set(now) & before
