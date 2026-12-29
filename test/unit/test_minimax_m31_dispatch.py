# SPDX-License-Identifier: Apache-2.0
"""Verify schedule eligibility before any checkpoint is repacked."""

from dataclasses import replace

import pytest
import torch

from sgl_amd_mono.minimax_m31.ops.gemm import mxfp8_linear as gemm
from sgl_amd_mono.minimax_m31.ops.gemm import prepare_mxfp8_linear, projection
from sgl_amd_mono.minimax_m31.ops.gemm import tables as mxfp8


def test_negotiated_shapes_require_every_mode_and_producer(monkeypatch):
    assert gemm.tuned_shapes() == mxfp8.SHAPES
    assert not gemm.tuned_shapes(torch.float16)
    for key in mxfp8.ROUTES.copy():
        with monkeypatch.context() as mp:
            mp.delitem(mxfp8.ROUTES, key)
            assert (key.n, key.k) not in gemm.tuned_shapes()


def test_all_route_boundaries_are_reachable():
    for key, rows in mxfp8.ROUTES.items():
        assert mxfp8.covers(key.n, key.k)
        assert mxfp8.lookup(key, 0) is None
        assert mxfp8.lookup(key, mxfp8.MAX_ROWS + 1) is None
        for row in rows:
            assert mxfp8.lookup(key, row.first) == row
            assert mxfp8.lookup(key, row.last) == row
            c = row.config
            assert c.tile_m > 0 and key.n % c.tile_n == key.k % c.tile_k == 0
            assert c.split_k > 0 or c.kernel in gemm._FOURWAVE_KERNELS
            if c.kernel in gemm._DECODE_KERNELS:
                assert key.x != "row_major"
                assert 1 <= c.waves_m <= 8 and c.waves_n in (0, 1)
                assert c.w_cm in (None, 0, 1, 2)
                assert key.k % (256 * c.split_k * c.waves_m) == 0
                assert c.tile_m % 16 == 0 or gemm._decode_fold(c) > 1
            elif c.kernel == "staged_ab":
                assert key.k % (256 * c.split_k) == 0
            elif c.kernel in gemm._FOURWAVE_KERNELS:
                assert key.n % 256 == key.k % 256 == 0
                assert c.tile_k == 128 and c.waves_m == c.waves_n == 2
            elif c.kernel != "aiter":
                assert projection.LAUNCHERS.get(c.kernel) is not None


def test_dispatch_uses_physical_rows_and_input_layout():
    key = mxfp8.Key(6144, 8192)
    for m in (4, 7, 65, 416, 417, 1024, 1025):
        row = mxfp8.lookup(key, m)
        assert gemm._select_config(m, key.n, key.k) == row.config
    # A five-row decode padded to eight must not use the M=4 fusion.
    assert mxfp8.lookup(key, 4).config.kernel == "decode_fq"
    assert mxfp8.lookup(key, 8).config.kernel == "decode"
    assert "split2" not in mxfp8.lookup(key, 416).config.kernel
    assert "split2" in mxfp8.lookup(key, 417).config.kernel
    assert mxfp8.lookup(key._replace(x="row_major"), 4).config.kernel != "decode_fq"
    assert gemm.prequant_code_tile_rows(0, 2560, 6144) == 0


def test_reject_overlap_and_keep_gaps_on_original_layout(monkeypatch):
    key = mxfp8.Key(2560, 6144)
    row = mxfp8.lookup(key, 1)
    with pytest.raises(ValueError, match="overlapping"):
        mxfp8.validate((row, row._replace(first=row.last)))
    with pytest.raises(ValueError, match="Invalid"):
        mxfp8.validate((row._replace(first=9, last=7),))
    rows = (row, row._replace(first=32, last=32))
    mxfp8.validate(rows)
    monkeypatch.setitem(mxfp8.ROUTES, key, rows)
    assert mxfp8.lookup(key, 24) is None
    assert mxfp8.lookup(key, 32) == rows[1]
    assert not mxfp8.covers(key.n, key.k)
    assert gemm.tuned_shapes() == mxfp8.SHAPES - {(key.n, key.k)}
    assert mxfp8.covers(key.n, key.k, row.last)
    weight = torch.empty((key.n, key.k), dtype=torch.float8_e4m3fn, device="meta")
    scale = torch.empty((key.n, key.k // 32), dtype=torch.uint8, device="meta")
    result = prepare_mxfp8_linear(weight, scale, max_rows=32, inplace=True)
    assert isinstance(result, str) and "incomplete packed MXFP8 coverage" in result


def test_one_row_override_does_not_change_another_mode(monkeypatch):
    key = mxfp8.Key(2560, 6144)
    rows = mxfp8.ROUTES[key]
    incumbent = mxfp8.lookup(key, 12)
    before = {m: mxfp8.lookup(key, m).config for m in range(9, 17)}
    trial = replace(incumbent.config, split_k=999)
    i = rows.index(incumbent)
    split = (
        incumbent._replace(last=11),
        mxfp8.Rows(12, 12, trial, "test"),
        incumbent._replace(first=13),
    )
    monkeypatch.setitem(mxfp8.ROUTES, key, rows[:i] + split + rows[i + 1 :])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    for m, old in before.items():
        assert gemm._select_config(m, key.n, key.k) == (trial if m == 12 else old)
        assert mxfp8.lookup(key._replace(mode="eager"), m).config == old
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert gemm._select_config(12, key.n, key.k) == before[12]
    assert 12 in mxfp8.warmup_rows(key.n, key.k, 16, "graph")
    assert 12 not in mxfp8.warmup_rows(key.n, key.k, 16, "eager")


@pytest.mark.parametrize(
    "change",
    [
        {"arch": "gfx942"},
        {"weight": "plain"},
        {"x": "fp16"},
        {"mode": "unsupported"},
        {"n": 17},
        {"k": 512},
    ],
)
def test_layout_mismatch_declines(change):
    assert mxfp8.lookup(mxfp8.Key(2560, 6144)._replace(**change), 64) is None


def test_warmup_visits_all_input_transitions_and_remainder_tiles():
    for n, k in mxfp8.SHAPES:
        starts = mxfp8.warmup_rows(n, k, 32768, "graph")
        assert len(starts) < 512
        for x in mxfp8.INPUTS:
            for row in mxfp8.ROUTES[mxfp8.Key(n, k, x)]:
                assert row.first in starts
                if row.config.kernel not in gemm._FOURWAVE_KERNELS:
                    continue

                def plans(inputs):
                    return {
                        tiles
                        for m in inputs
                        for tiles, _, _ in gemm._fourwave_plan(m, n, row.config)
                    }

                inside = (m for m in starts if row.first <= m <= row.last)
                assert plans(inside) == plans(range(row.first, row.last + 1))


def test_decode_override_requires_local_shape_and_compatible_input(monkeypatch):
    from sgl_amd_mono.minimax_m31.ops.gemm.kernels import decode as gemm_decode
    from sgl_amd_mono.minimax_m31.ops.gemm.kernels import (
        output_decode_astage as gemm_output_decode_astage,
    )

    config = mxfp8.lookup(mxfp8.Key(6144, 2048), 97).config
    monkeypatch.setattr(
        gemm_output_decode_astage,
        "compile_mxfp8_gemm_n6144_k2048_astage",
        lambda: "lds",
    )
    monkeypatch.setattr(
        gemm_decode, "compile_mxfp8_gemm_decode", lambda **kwargs: "common"
    )
    # Bypass the compilation cache so the test cannot leave fake executables.
    select = gemm._decode_launcher.__wrapped__
    assert select(6144, 2048, config, False) == "lds"
    assert select(6144, 8192, config, False) == "common"
    assert select(6144, 2048, config, True) == "common"
    assert select(6144, 2048, replace(config, la_w=1), False) == "common"


@pytest.mark.parametrize("edited", ["bf16", "row_major", "prequant"])
def test_editing_one_input_table_changes_only_that_route(monkeypatch, edited):
    m, n, k = 640, 6144, 2048
    launched = []
    for name in ("incumbent", "candidate"):
        monkeypatch.setitem(
            projection.LAUNCHERS, name, lambda *_, name=name: launched.append(name)
        )
    for x in ("bf16", "row_major", "prequant"):
        name = "candidate" if x == edited else "incumbent"
        for mode in ("eager", "graph"):
            key = mxfp8.Key(n, k, x, mode=mode)
            row = mxfp8.lookup(key, m)
            table = (row._replace(config=replace(row.config, kernel=name)),)
            monkeypatch.setitem(mxfp8.ROUTES, key, table)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    codes, scales, _ = gemm.prequant_buffers(m, n, k, "cpu")
    codes = codes.view(torch.float8_e4m3fn)
    monkeypatch.setattr(gemm, "mxfp8_e4m3_quantize_aiter", lambda x: (codes, scales))
    w = torch.empty(n, k, dtype=torch.float8_e4m3fn)
    s = torch.empty(n, k // 32, dtype=torch.uint8)
    bf16 = torch.bfloat16
    gemm.mxfp8_linear(torch.empty(m, k, dtype=bf16), w, s)
    gemm.mxfp8_gemm(codes, scales, w, s, bf16)
    gemm.mxfp8_gemm_prequant(codes, scales, w, s, bf16, m)
    expected = ["candidate" if x == edited else "incumbent" for x in ("bf16", "row_major", "prequant")]  # fmt: skip
    assert launched == expected
