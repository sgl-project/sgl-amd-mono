"""The TP4 target builds' flag copies and head-weight helpers (``MonoBuild.tuned_tp4``), on CPU:
which builds take them and their scratch regions. The bit-for-bit check against the generic
builds needs GPUs (test/kernels/test_deepseek_v41_kernels.py: the default builds against the
generic ones on the same inputs)."""

import pytest

from sgl_amd_mono.deepseek_v41.gfx950 import layer as L
from sgl_amd_mono.deepseek_v41.gfx950.attention import index_query as IQ
from sgl_amd_mono.deepseek_v41.gfx950.attention import plan as P
from sgl_amd_mono.deepseek_v41.gfx950.token_par import token_par

TP4_REGIONS = ("iwh", "crdy_c", "ardy_c", "xrdy_c", "qrdy_c", "grdy")


def test_tuned_tp4_builds():
    # every TP4 target layer kind, with either ug width
    assert L.MonoBuild(6, 4).tuned_tp4
    assert L.MonoBuild(6, 4, ug_groups=1).tuned_tp4
    assert L.MonoBuild(24, 4, compressed=False, index=True, tok_par=True).tuned_tp4
    # the control, the FFN launch, TP2, TP8 and the DSpark draft's route do not
    assert not L.MonoBuild(6, 4, generic=True).tuned_tp4
    assert not L.MonoBuild(6, 4, ffn=True).tuned_tp4
    assert not L.MonoBuild(6, 2).tuned_tp4
    assert not L.MonoBuild(6, 8).tuned_tp4
    assert not L.MonoBuild(6, 4, experts=128, topk=3, ug_groups=1).tuned_tp4
    # TP4 takes none of the tuned TP2 paths
    assert not L.MonoBuild(6, 4).tuned


@pytest.mark.parametrize("s", range(1, L.MAX_TOKENS + 1))
def test_iw_help_at(s):
    # helpers only for a TP4 index source with the fused index query, one token tile (at
    # most 16 rows) and not token parallel
    tp = token_par(s, 4)
    key = L.MonoBuild(s, 4, index=True, iq=True, tok_par=tp)
    assert L.iw_help_at(key) == (s <= 16 and not tp)
    assert not L.iw_help_at(L.MonoBuild(s, 4, tok_par=tp))
    assert not L.iw_help_at(L.MonoBuild(s, 4, index=True, tok_par=tp))
    assert not L.iw_help_at(L.MonoBuild(s, 4, index=True, iq=True, kt=True))
    assert not L.iw_help_at(L.MonoBuild(s, 4, index=True, iq=True, generic=True))
    assert not L.iw_help_at(L.MonoBuild(s, 2, index=True, iq=True))
    assert not L.iw_help_at(L.MonoBuild(s, 8, index=True, iq=True))


def test_iw_helpers_cover_the_moved_splits():
    # the helper CTAs run every head tile's moved splits, IW_HELP_PER chains each
    assert IQ.IW_HELPERS * IQ.IW_HELP_PER == (IQ.HEADS // 16) * IQ.HELP_SPLITS
    assert IQ.IW_KEEP + IQ.HELP_SPLITS == IQ.IW_SPLITS
    # one IWH pair a (head tile, moved split, lane, word), all of IWH and no pair twice
    pairs = {
        IQ.help_pair(ht, j, lane, q)
        for ht in range(IQ.HEADS // 16)
        for j in range(IQ.HELP_SPLITS)
        for lane in range(64)
        for q in range(4)
    }
    assert pairs == set(range(IQ.help_bytes() // P.PAIR))


@pytest.mark.parametrize("s", [1, 6, 12, 18, 24, 48])
def test_tp4_scratch_regions_last(s):
    route = dict(experts=384, topk=6, ug_groups=2, swa_width=128)
    lay = L.scratch_layout(s, 4, True, False, **route)
    new = {k: lay[k] for k in TP4_REGIONS}
    old = {k: v for k, v in lay.items() if k not in TP4_REGIONS}
    # the new regions come past every other one (no region moves) and do not overlap
    assert min(o for o, _ in new.values()) >= max(o + n for o, n in old.values())
    spans = sorted((o, o + n) for o, n in new.values())
    assert all(e0 <= o1 for (_, e0), (o1, _) in zip(spans, spans[1:]))
    d = P.Dims(4)
    assert new["iwh"][1] == IQ.help_bytes()
    for name, n in (
        ("xrdy_c", P.WQKV_KPARTS * s),
        ("qrdy_c", s),
        ("crdy_c", s * d.heads // 8),
        ("ardy_c", d.woa_tasks * P.cdiv(s, P.ROWS)),
    ):
        assert new[name][1] == P.COPIES * P.flag_stride(n) * P.PAIR
    # a merged K2 + K1 launch's gate flags: a token each
    assert new["grdy"][1] == s * 8
    # TP2 places none of them
    assert not set(TP4_REGIONS) & set(L.scratch_layout(s, 2, True, True, **route))


def test_tp4_contexts_take_the_copies():
    assert L._front_key(L.MonoBuild(6, 4)).copies
    assert L._back_key(L.MonoBuild(6, 4)).copies
    for key in (L.MonoBuild(6, 2), L.MonoBuild(6, 4, generic=True)):
        assert not L._front_key(key).copies
        assert not L._back_key(key).copies
