# SPDX-License-Identifier: Apache-2.0
"""Derived-property, invariant, and integration tests for wide ``dsa_pre``."""

from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.kimi_k31 import wide
from sgl_amd_mono.kimi_k31.gfx950 import dsa_post as dp
from sgl_amd_mono.kimi_k31.gfx950 import dsa_pre as dpr
from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm
from sgl_amd_mono.kimi_k31.gfx950.stages.tile_mma import BK
from sgl_amd_mono.kimi_k31.opt import OPT_GRAM_CACHE, OPT_PAD_SKIP


def _up_gemm(b: int, L: int) -> Gemm:
    up_s = wide.cfg_rows(b, L)[0]
    return Gemm(*(int(v) for v in up_s.split(":")))


@pytest.mark.parametrize("L", wide.SUPPORTED_L)
@pytest.mark.parametrize("timeline", [False, True])
def test_dsa_pre_plan_and_tile_invariants_across_buckets(
    L: int, timeline: bool
) -> None:
    """Every wide bucket's (up, s1) config fits in one BLOCKS round with invariant peer offsets."""
    for b in wide.buckets(L):
        gu = _up_gemm(b, L)
        gs1 = dpr.s1_cfg(b)
        assert gu.ks > 1 and gu.bm % gu.ks == 0 and dpr.SL % gu.bn == 0, (L, b, gu)
        assert gs1.ks > 0 and gs1.bm % gs1.ks == 0, (L, b, gs1)
        assert gs1.wm * gs1.wn == 8, (L, b, gs1)
        assert gs1.bm % (gs1.wm * 16) == 0 and gs1.bn % (gs1.wn * 16) == 0, (L, b, gs1)
        assert (gs1.bm * gs1.bn) % 512 == 0, (L, b, gs1)
        assert dpr.H % gs1.ks == 0 and (dpr.H // gs1.ks) % BK == 0, (L, b, gs1)
        tasks_u = ((b + gu.bm - 1) // gu.bm) * (dpr.SL // gu.bn) * gu.ks
        tasks_s1 = (
            ((b + gs1.bm - 1) // gs1.bm)
            * ((dpr.S1_NIN + gs1.bn - 1) // gs1.bn)
            * gs1.ks
        )
        assert tasks_u <= BLOCKS, (L, b, gu, tasks_u)
        assert tasks_s1 <= BLOCKS, (L, b, gs1, tasks_s1)
        ref_peer = None
        for nvb in (0, 1, 4, 8):
            pl = dpr.plan(
                b,
                gu,
                gs1,
                dpr.S1_NIN,
                nvb,
                timeline=timeline,
                nbk=8,
                gram_cache=True,
            )
            if ref_peer is None:
                ref_peer = pl.peer_offsets
            else:
                assert pl.peer_offsets == ref_peer, (L, b, nvb)
            assert pl.scratch_bytes() > 0
            assert "s1buf" in pl.scratch_offsets[0]
            assert "gcache" in pl.scratch_offsets[0]
            if timeline:
                assert "tl" in pl.scratch_offsets[0]


def test_dsa_pre_factory_builds_and_caches_on_cpu() -> None:
    """dsa_pre() constructs, caches, and validates negative bounds on CPU."""
    gu = _up_gemm(96, 6)
    gs1 = dpr.s1_cfg(96)
    launch1, pl1 = dpr.dsa_pre(
        96,
        gu,
        gs1,
        dpr.S1_NIN,
        nvb_a=3,
        launches=24,
        opt=OPT_GRAM_CACHE | OPT_PAD_SKIP,
        gram_cached=2,
    )
    launch2, pl2 = dpr.dsa_pre(
        96,
        gu,
        gs1,
        dpr.S1_NIN,
        nvb_a=3,
        launches=24,
        opt=OPT_GRAM_CACHE | OPT_PAD_SKIP,
        gram_cached=2,
    )
    assert launch1 is launch2 and pl1 is pl2
    launch_cap, pl_cap = dpr.dsa_pre(
        96,
        gu,
        gs1,
        dpr.S1_NIN,
        nvb_a=8,
        launches=24,
        capture="attn_res",
        half_bytes=pl1.peer_offsets[1],
        opt=OPT_GRAM_CACHE | OPT_PAD_SKIP,
        gram_cached=8,
    )
    assert launch_cap is not launch1
    assert pl_cap.peer_offsets == pl1.peer_offsets
    with pytest.raises(AssertionError):
        dpr.dsa_pre(96, gu, gs1, dpr.S1_NIN, nvb_a=9, nbk=8, launches=24)


def test_dsa_post_pre_ld_sl_builds_and_caches_on_cpu() -> None:
    """dsa_post(pre_ld=SL) builds a distinct launcher from pre_ld=H with identical peer layout."""
    _, _, go_s, gf_s, gs_s = wide.cfg_rows(96, 6)
    go, gf, gs = (Gemm(*(int(v) for v in s.split(":"))) for s in (go_s, gf_s, gs_s))
    l_h, pl_h = dp.dsa_post(96, go, gf, gs, wide.NF, nvb_m=3, launches=24, pre_ld=dp.H)
    l_sl, pl_sl = dp.dsa_post(
        96, go, gf, gs, wide.NF, nvb_m=3, launches=24, pre_ld=dp.SL
    )
    assert l_h is not l_sl
    assert pl_h.peer_offsets == pl_sl.peer_offsets


def test_dsa_launch_args_pre_ld_sl_uses_mid_pointer_directly() -> None:
    """When pre_ld=SL, _dsa_launch_args passes bufs['mid'] without +col0 and exact b*SL*2 bytes."""
    b, rows, rank = 18, 18, 5
    w = object.__new__(wide.Wide)
    w.rank = rank
    w.cols = slice(rank * wide.SL, (rank + 1) * wide.SL)
    w.epoch = torch.zeros(4, dtype=torch.int32)
    w.peers_dsa = {b: SimpleNamespace(addresses=torch.zeros(8, dtype=torch.int64))}
    z = lambda *s, dt=torch.bfloat16: torch.zeros(*s, dtype=dt)
    from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt

    pk = SimpleNamespace(
        o_fmt=wfmt.BF16,
        w=dict(
            wo=z(wide.H, wide.KO),
            wo_s=None,
            cw_m=z(wide.H, dt=torch.float32),
            w_ln=z(wide.H),
            wf=z(wide.NF, wide.H),
            bias=z(wide.E, dt=torch.float32),
            w_sd=z(wide.H, wide.SI),
        ),
    )
    mid = z(b, wide.SL)
    bufs = dict(
        core=z(b, wide.KO),
        pout=[z(b, wide.H), z(b, wide.H)],
        bank=z(b, 8, wide.SL),
        acc_o=z(b * wide.H),
        lat=z(b, wide.LAT),
        ids=z(b, 16, dt=torch.int32),
        w=z(b, 16, dt=torch.float32),
        sh=[z(b, wide.H), z(b, wide.H)],
        lat_p=[z(b, wide.LAT), z(b, wide.LAT)],
        logits=z(b, wide.E, dt=torch.float32),
        cnt_dsa=z(64, dt=torch.int32),
        scratch_dsa=z(64, dt=torch.uint8),
        sort=z(64, dt=torch.uint8),
    )
    args = w._dsa_launch_args(pk, b, bufs, z(rows, wide.KO), mid, 1, 0, pre_ld=wide.SL)
    assert args[3] == mid.data_ptr()
    assert args[24] == b * wide.SL * 2
