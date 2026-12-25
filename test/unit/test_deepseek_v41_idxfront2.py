"""The idxfront2 changes of the gfx1250 step kernel: F2 / F3 / F5 the only path (no knob, no key entry), F1 / D1 gone;
the layer-stamps knob SGLANG_AMD_MONO_LAYER_STAMPS_INDEX off by default; the LL word layouts of F2 / F3 (kernels/index_query.py) give every
writer its own 128 B lines, store each instruction's lanes contiguously and map every word back to the plain buffers'
value; F5 only moves work whose inputs and outputs do not meet."""

import inspect
import re

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250.kernels import attention as AS  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import compressor as CS  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import index_query as IQ  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import index_score as SC  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import step  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402

GONE = ("idx_f1", "idx_f2", "idx_f3", "idx_f5", "idx_d1")
ROWS = (1, 2, 3, 4, 5, 6, 7, 8)
LINE = 128
HEADS, DIM = IQ.HEADS, IQ.DIM


def _keyed(env):
    return {
        name
        for part in ("target", "draft")
        for name, _ in WP.resolve(6, 5, part=part, env=env).key()
    }


def test_the_sub_stamps_knob_is_off_by_default():
    assert WP.Proc(**WP.proc_from({})).lstamp_idx is False


def test_no_idxfront2_knob_is_left():
    for name in GONE:
        assert name not in WP.KNOB
        for part in ("target", "draft"):
            plan = WP.resolve(6, 5, part=part, env={})
            assert not hasattr(plan, name)
    assert not set(GONE) & _keyed({})


def test_the_sub_stamps_knob_is_a_process_constant():
    assert (
        WP.Proc(**WP.proc_from({"SGLANG_AMD_MONO_LAYER_STAMPS_INDEX": "1"})).lstamp_idx
        is True
    )
    # the import-time constant of this process (the CPU tests do not set it): the default build's 12 points
    assert step.LSTAMP_PARTS == (20 if step.LSTAMP_IDX else 12)


# ---------------------------------------------------------------------------------------------------------- layouts
def _writers_own_lines(words):
    """words: {byte offset: writer id}. Every 128 B line holds the words of one writer only; offsets unique and 8 B aligned."""
    assert all(o % IQ.LLW == 0 for o in words)
    lines = {}
    for o, wr in words.items():
        lines.setdefault(o // LINE, set()).add(wr)
    shared = {ln: ws for ln, ws in lines.items() if len(ws) > 1}
    assert not shared, list(shared.items())[:4]


def _contiguous(offs):
    offs = sorted(offs)
    assert offs == list(range(offs[0], offs[0] + IQ.LLW * len(offs), IQ.LLW)), offs


@pytest.mark.parametrize("TR", ROWS)
def test_f3_iq_words_private_lines_and_contiguous_stores(TR):
    words = {}
    for b in range(AS.CTAS):
        for r in range(
            TR
        ):  # store instruction r of CTA b's wave 0: lanes 0, 2, .. 14 -> words j = l // 2
            ins = [IQ.iqll_off(TR, b, r, (l % 16) // 2) for l in range(0, 16, 2)]
            _contiguous(ins)
            for o in ins:
                assert o not in words
                words[o] = b
    _writers_own_lines(words)
    assert max(words) + IQ.LLW <= IQ.ll_bytes(TR)[0]


@pytest.mark.parametrize("TR", ROWS)
def test_f3_iq_reader_gets_the_plain_columns(TR):
    # word (b, r, j) holds row r's cols 16 b + 2 j (low half) and + 1 (high half) (stage_iq's even lane l: col n0 + l, lane l + 1)
    held = {
        IQ.iqll_off(TR, b, r, j): (r, 16 * b + 2 * j)
        for b in range(AS.CTAS)
        for r in range(TR)
        for j in range(8)
    }
    for tok in range(TR):
        for h in range(HEADS):
            for l in range(32):
                o = IQ.iqll_off(TR, h * 8 + l // 4, tok, (l % 4) * 2)
                assert o % 16 == 0  # (one b128 load)
                r0, c0 = held[o]
                r1, c1 = held[o + IQ.LLW]
                # iquant's plain load: iq[tok][h DIM + 4 l .. + 3]
                assert (r0, r1) == (tok, tok) and (c0, c1) == (
                    h * DIM + 4 * l,
                    h * DIM + 4 * l + 2,
                )


@pytest.mark.parametrize("TR", ROWS)
def test_f3_iw_words_private_lines_and_reader_map(TR):
    words = {}
    plain = {}
    for s in range(IQ.IW_SLICES):
        for ni in range(2):  # wave ni + 1
            for i in range(
                TR
            ):  # store instruction i: lanes 0..15, token i, heads 16 ni + l
                ins = [IQ.iwll_off(TR, s, ni, i, l) for l in range(16)]
                _contiguous(ins)
                assert ins[0] % LINE == 0
                for l, o in enumerate(ins):
                    words[o] = (s, ni)
                    plain[o] = (
                        s,
                        i,
                        16 * ni + l,
                    )  # the plain iwp[(s T + tok) HEADS + h]
    _writers_own_lines(words)
    assert max(words) + IQ.LLW <= IQ.ll_bytes(TR)[1]
    for tok in range(TR):
        for h in range(
            HEADS
        ):  # iquant lane s reads slice s's word; the sum runs over lanes 0..31 in order
            assert [
                plain[IQ.iwll_off(TR, s, h // 16, tok, h % 16)] for s in range(32)
            ] == [(s, tok, h) for s in range(32)]


def _plain_q_lds(rows):
    """{LDS byte: source} of _q_slots_plain (FP4): slot k's value chunk p (16 B of iq_out row rows[k] at 16 p), its scales, its weights."""
    out = {}
    NCH = HEADS * DIM // 32
    for k, r in enumerate(rows):
        for p in range(NCH):
            for e in range(16):
                out[SC.O_Q + k * HEADS * DIM + p * 16 + e] = ("v", r, 16 * p + e)
        for h in range(HEADS):
            for e in range(4):
                out[SC.O_Q + k * HEADS * DIM + SC.QS_OFF + 4 * h + e] = ("s", r, h, e)
                out[SC.O_W + k * HEADS * 4 + 4 * h + e] = ("w", r, h, e)
    return out


def _ll_q_lds(rows):
    """The same map for _q_slots_ll from the LL words (index_query.qll_off): thread t, slot k: the b128 of words 2 (t % 8), + 1 of
    head t // 8 -> LDS O_Q + k 4096 + h 64 + 8 (t % 8); thread t's (slot, head) of min(t, NS HEADS - 1): word 16 -> the scale,
    word 17 -> the weight. Each word's payload is iquant's dword: value word j = iq_out bytes 4 j .. of (tok, h)."""
    out = {}
    NS = len(rows)
    for t in range(256):
        hq, jj = t // 8, t % 8
        for k, r in enumerate(rows):
            o = IQ.qll_off(r, hq, 2 * jj)
            assert o % 16 == 0
            for wd in range(2):
                j = 2 * jj + wd
                for e in range(4):
                    out[SC.O_Q + k * HEADS * DIM + hq * 64 + jj * 8 + 4 * wd + e] = (
                        "v",
                        r,
                        hq * 64 + 4 * j + e,
                    )
        us = min(t, NS * HEADS - 1)
        su, hu = us // HEADS, us % HEADS
        assert (
            IQ.qll_off(rows[su], hu, IQ.QLL_SCALE) % 16 == 0
            and IQ.QLL_W == IQ.QLL_SCALE + 1
        )
        for e in range(4):
            out[SC.O_Q + su * HEADS * DIM + SC.QS_OFF + 4 * hu + e] = (
                "s",
                rows[su],
                hu,
                e,
            )
            out[SC.O_W + su * HEADS * 4 + 4 * hu + e] = ("w", rows[su], hu, e)
    return out


@pytest.mark.parametrize("rows", [list(range(6)), [3], [5, 0, 2], list(range(4))])
def test_f2_scorer_slots_get_the_same_bytes(rows):
    assert _ll_q_lds(rows) == _plain_q_lds(rows)


@pytest.mark.parametrize("TR", ROWS)
def test_f2_query_words_private_lines_and_contiguous_stores(TR):
    words = {}
    for tok in range(TR):
        for h in range(
            HEADS
        ):  # iquant wave (tok, h): even lanes l -> word l // 2 (one instruction), lane 0 -> the {scale, weight} b128
            ins = [IQ.qll_off(tok, h, l // 2) for l in range(0, 32, 2)]
            _contiguous(ins)
            assert ins[0] % LINE == 0
            sw = [IQ.qll_off(tok, h, IQ.QLL_SCALE), IQ.qll_off(tok, h, IQ.QLL_W)]
            _contiguous(sw)
            for o in ins + sw:
                assert o not in words
                words[o] = (tok, h)
    _writers_own_lines(words)
    assert max(words) + IQ.LLW <= IQ.ll_bytes(TR)[2]


def test_the_ll_areas_fit_their_scratch_buffers():
    import importlib

    from sgl_amd_mono.deepseek_v41.gfx1250 import buffers as B

    K = {
        n: importlib.import_module("sgl_amd_mono.deepseek_v41.gfx1250.kernels." + n)
        for n in (
            "attention",
            "draft_ctx",
            "front",
            "head",
            "moe",
            "sample",
            "step",
            "tail",
        )
    }
    sb = B.scratch_bytes(K, 43)
    for TR in ROWS:
        a, w, q = IQ.ll_bytes(TR)
        assert IQ.ll_fits(TR)
        assert a <= sb["iq"] and w <= sb["iwp"] and q <= sb["iq_out"], (TR, a, w, q)


def test_bf16_pair_words_unpack_exactly():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    lo = rng.integers(0, 1 << 16, 4096, dtype=np.uint32)
    hi = rng.integers(0, 1 << 16, 4096, dtype=np.uint32)
    word = (lo | (hi << 16)).astype(
        np.uint32
    )  # stage_iq: the even lane's bf16 low, the next lane's high
    as_f32 = lambda u: u.astype(np.uint32).view(np.float32)
    lo_f = as_f32((word << 16) & 0xFFFFFFFF)  # index_query._bf_lo
    hi_f = as_f32(word & 0xFFFF0000)  # index_query._bf_hi (& -65536)
    np.testing.assert_array_equal(
        lo_f.view(np.uint32), as_f32(lo << 16).view(np.uint32)
    )
    np.testing.assert_array_equal(
        hi_f.view(np.uint32), as_f32(hi << 16).view(np.uint32)
    )


# ---------------------------------------------------------------------------------------------------------- F1 / F5
def _keys(*fns):
    """The context keys a stage reads (c["k"] / c.get("k")), from its source."""
    src = "".join(inspect.getsource(f) for f in fns)
    return set(re.findall(r'c\["([A-Za-z0-9_]+)"\]', src)) | set(
        re.findall(r'c\.get\("([A-Za-z0-9_]+)"', src)
    )


# the stage-context keys that are not data: indices, geometry, LDS base, the store helper, build flags
NON_DATA = {
    "t",
    "b",
    "w",
    "l",
    "MT",
    "TR",
    "sm",
    "stx",
    "ifp4",
    "rank",
    "scale",
    "xcpol",
    "QV",
    "QL",
    "HD",
    "NJ",
    "kvfp4",
    "kvrec",
    "tp8p",
    "lltag",
    "qtag",
    "lst15",
}
# iquant's own buffers: the plain ones and the LL areas (the c keys ending in "ll" its LL reader takes)
IQUANT_IO = {"iq", "iwp", "iq_out", "iqs_out", "iw_out", "qll"} | {
    k for k in _keys(IQ._iquant_ll_in) if k.endswith("ll")
}


def test_f5_only_the_iw_and_compressor_gemm_read_axn():
    readers = {
        f.__name__
        for f in (
            IQ.stage_iq,
            IQ._stage_iq_rounds,
            IQ.stage_iw,
            IQ._stage_iw_rounds,
            IQ.stage_iquant,
            CS.stage_cgemm_split,
            AS.stage_C,
            AS.stage_C_pre,
            SC.rx_prefill,
        )
        if "axn" in _keys(f)
    }
    assert readers == {"stage_iw", "_stage_iw_rounds", "stage_cgemm_split"}, readers


def test_f5_the_axn_readers_wait_the_publishers_first():
    src = inspect.getsource(step.layer_part)
    wait = 'hx.wait_flags(pub["pubflag"], 32, pub["pubtag"], fx.Int32(0), ll_l, 9)'
    # the iw waves: their own wait right before stage_iw; the GEMM's waves: before each stage_cgemm_split call site of the front
    i_iw = src.index("IS.stage_iw(ci)")
    assert src.rfind(wait, 0, i_iw) > src.rfind("IS.stage_iq(ci)", 0, i_iw)
    for m in re.finditer(r"CS\.stage_cgemm_split\(", src):
        j = src.rfind("if hascomp:", 0, m.start())
        assert src.find(wait, j, m.start()) > 0, src[j : m.start()]
