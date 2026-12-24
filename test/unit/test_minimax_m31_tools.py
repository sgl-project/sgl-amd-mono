# SPDX-License-Identifier: Apache-2.0

import pytest

from tools.kernels.bench import summarize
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
