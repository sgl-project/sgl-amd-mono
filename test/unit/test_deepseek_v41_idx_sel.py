"""The idx_sel path of the gfx1250 step kernel (its mode 2): the only path (no knob, no key entry); the LDS words it
adds miss what the selection keeps there; and the totals its polls wait for (topk bpoll) are the counts the group's CTAs
add up to: the histogram atomics of select_mf / select_ma cover the row's n keys once, and select_ord's rounds and
ordered counts sum to (n, the found bins' counts, k - need) on random keys."""

import random
import struct

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250.kernels import index_score as SC  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import topk as TK  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402


def _knob_gone(name):
    """name is no switch: no Knob, no plan field, no key entry; every build takes its path."""
    assert name not in WP.KNOB
    for part in ("target", "draft"):
        plan = WP.resolve(6, 5, part=part, env={})
        assert not hasattr(plan, name)
        assert name not in dict(plan.key())


def test_idx_sel_is_the_only_path():
    _knob_gone("idx_sel")


def test_the_new_lds_words_miss_the_selection_s():
    TK.configure(6)
    # select_ord's next-round total: inside O_MAL's first 128 B, past select_ma's wave counts / bases (0..72) and select_mf's
    # zeroed pair (72..80), below select_ma's junk lanes (128..) and select_ord's scan buffer (O_MCH .. + 144)
    assert TK.O_MAL + 80 <= TK.O_SEXP and TK.O_SEXP + 4 <= TK.O_MAL + 128
    assert TK.O_MCH + 144 <= TK.O_MAL
    # REINDEX's nmax word: select_ma_prep's header (n, lo, 0, 0) word 2, before its lifts (O_MAP + 16 ..), past the scorer's LDS
    assert TK.O_MAP + 8 + 4 <= TK.O_MAP + 16
    assert SC.O_PF <= TK.O_MAP and SC.O_SRB + 3 * TK.RW * 4 <= TK.O_MAP


def _ok(x):
    """topk.order_key on the f32 bits x (unsigned order of the scores)."""
    x = 0 if x == 0x80000000 else x
    return ~x & 0xFFFFFFFF if x & 0x80000000 else x | 0x80000000


@pytest.mark.parametrize("n", [600, 4096, 9001, 16384])  # (n <= NCAND x 8: rx_context)
def test_select_ma_chunks_count_each_key_once(n):
    G = TK.mc_g(6) if n > TK.MC_G_MIN_N else TK.mc_g_short(6)
    assert n <= 512 * G  # (the caller's gate: 2 keys a thread)
    seen = []
    CH = (n + G - 1) // G
    for g in range(G):
        i1 = min(g * CH + CH, n)
        for t in range(256):
            seen += [i for i in (g * CH + t, g * CH + t + 256) if i < i1]
    assert sorted(seen) == list(range(n))


@pytest.mark.parametrize("n", [600, 70000, 200001])
def test_select_mf_pass_one_counts_each_key_once(n):
    G = TK.mc_g_long(6)
    CH = (n + G - 1) // G
    seen = []
    for g in range(G):
        i0, i1 = g * CH, min(g * CH + CH, n)
        for t in range(256):
            for i in range(i0 + t, i1, 256 * TK.MF_P1_U):
                seen += [i + 256 * u for u in range(TK.MF_P1_U) if i + 256 * u < i1]
    assert sorted(seen) == list(range(n))


def _select_ord_totals(keys, k):
    """select_ord's radix rounds on the order keys (the scan as in topk): each round's histogram total, and the ordered
    pass's (above, ties) sums against what bpoll waits for."""
    pre, msk, need, exp = 0, 0, k, len(keys)
    if len(keys) > k:
        for p in range(4):
            shift = 24 - 8 * p
            hist = [0] * 256
            for x in keys:
                if x & msk == pre:
                    hist[(x >> shift) & 255] += 1
            assert sum(hist) == exp  # the round's bins add up to the keys it counts
            before, found = 0, None
            for b in range(255, -1, -1):
                if before < need <= before + hist[b]:
                    found, mb, done = b, hist[b], need == before + hist[b]
                    need -= before
                    break
                before += hist[b]
            pre |= found << shift
            msk |= 255 << shift
            exp = mb
            if done:
                break
    above = sum(1 for x in keys if (x & msk) > pre)
    ties = sum(1 for x in keys if (x & msk) == pre)
    return above, ties, k - need, exp


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("n,k", [(300, 512), (5000, 512), (20000, 2048), (40000, 512)])
def test_select_ord_rounds_and_counts_sum_to_the_polled_totals(seed, n, k):
    rnd = random.Random(seed * 7919 + n)
    vals = [
        rnd.choice([rnd.gauss(0, 1), rnd.gauss(0, 1), round(rnd.gauss(0, 2), 1)])
        for _ in range(n)
    ]
    keys = [_ok(struct.unpack("<I", struct.pack("<f", v))[0]) for v in vals]
    above, ties, want_above, want_ties = _select_ord_totals(keys, k)
    assert (above, ties) == (want_above, want_ties)
