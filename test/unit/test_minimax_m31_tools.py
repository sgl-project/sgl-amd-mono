# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from tools.kernels.bench import _trace_dispatch, _weight_count, summarize
from tools.kernels.routes import candidate_config, case_id, explain, mxfp8, parse_case


def test_cases_use_the_serving_table():
    for key, rows in mxfp8.ROUTES.items():
        assert parse_case(case_id(key)) == key
        for row in rows:
            report = explain(key, row.first)
            assert report["interval"] == [row.first, row.last]
            assert report["fallback"] is None
            assert report["config"]["kernel"] == row.config.kernel
    with pytest.raises(ValueError, match="Malformed"):
        parse_case("minimax_m31/gemm.mxfp8")


def test_crossing_a_boundary_after_padding():
    key = mxfp8.Key(6144, 8192)
    assert "split2" not in explain(key, 416)["config"]["kernel"]
    assert "split2" in explain(key, 416, 417)["config"]["kernel"]
    with pytest.raises(ValueError, match="Padding"):
        explain(key, 417, 416)
    assert explain(key._replace(mode="invalid"), 416)["fallback"]
    assert explain(key._replace(weight="plain"), 416)["fallback"]


def test_forcing_does_not_edit_the_table():
    key = mxfp8.Key(6144, 8192)
    before = mxfp8.lookup(key, 4)
    alternative = candidate_config(key, 4, "row_major")
    assert alternative != before.config
    assert mxfp8.lookup(key, 4) == before
    with pytest.raises(ValueError, match="No schedule"):
        candidate_config(key, 32769, "served")
    with pytest.raises(ValueError, match="Unknown candidate"):
        candidate_config(key, 4, "unregistered")
    with pytest.raises(ValueError, match="BF16"):
        candidate_config(key._replace(x="deferred"), 4, "served")


def test_abba_keeps_all_rounds_and_aa_noise():
    samples = [{"aa": [10, 11, 12, 13], "ab": [10, 9, 10, 13]}] * 2
    result = summarize(samples)
    assert result["aa_max_abs_pct"] == 0
    assert result["change_pct"] == pytest.approx(-400 / 23)
    assert result["faster_rounds"] == 2


@pytest.mark.parametrize("m", (1, 4, 5, 8, 16))
def test_offline_trial_changes_just_one_row_and_restores_on_error(m):
    from tools.kernels.routes import trial_row

    key = mxfp8.Key(6144, 8192)
    rows = mxfp8.ROUTES[key]
    cfg = candidate_config(key, m, "row_major")
    eager = key._replace(mode="eager")
    before = [mxfp8.lookup(key, i).config for i in range(1, 18)]
    with pytest.raises(RuntimeError, match="end trial"), trial_row(key, m, cfg):
        assert mxfp8.covers(key.n, key.k)
        for i, original in enumerate(before, 1):
            assert mxfp8.lookup(eager, i).config == original
            assert mxfp8.lookup(key, i).config == (cfg if i == m else original)
        raise RuntimeError("end trial")
    assert mxfp8.ROUTES[key] is rows


def test_trial_requires_every_round_to_clear_noise():
    from tools.kernels.bench import recommendation

    result = dict(exact=True, same_config=False, worst_change_pct=-3, aa_max_abs_pct=2)
    assert recommendation(result) == "check_serving"
    for change in (
        dict(exact=False),
        dict(same_config=True),
        dict(worst_change_pct=-2),
    ):
        assert recommendation(result | change) == "keep"


def test_trial_follows_the_second_lookup_and_restores_the_selector():
    key = mxfp8.Key(6144, 8192)
    rows = 4
    args = (rows, key.n, key.k)
    served = candidate_config(key, rows, "served")
    other = candidate_config(key, rows, "row_major")

    def route(m, n, k, x):
        return mxfp8.lookup(mxfp8.Key(n, k, x), m).config

    gemm = SimpleNamespace(_route=route)
    with _trace_dispatch(gemm, key, rows, served) as path:
        assert gemm._route(*args, key.x) == served
    assert path == ["bf16"]
    with pytest.raises(RuntimeError, match="row_major schedule"):
        with _trace_dispatch(gemm, key, rows, served):
            gemm._route(*args, key.x)
            gemm._route(*args, "row_major")
    with pytest.raises(RuntimeError, match="physical shape"):
        with _trace_dispatch(gemm, key, rows, served):
            gemm._route(8, key.n, key.k, key.x)
    with pytest.raises(RuntimeError, match="bypassed"):
        with _trace_dispatch(gemm, key, rows, other):
            gemm._route(*args, "row_major")
    with pytest.raises(RuntimeError, match="bypassed"):
        with _trace_dispatch(gemm, key, rows, served):
            pass
    assert gemm._route is route


@pytest.mark.parametrize("pair_bytes", [4 << 20, 51 << 20, 512 << 20, 513 << 20])
def test_rotation_keeps_other_weights_between_reuses(pair_bytes):
    assert _weight_count("warm", pair_bytes) == 1
    count = _weight_count("rotating", pair_bytes)
    assert (count - 2) * pair_bytes < (512 << 20) <= (count - 1) * pair_bytes
