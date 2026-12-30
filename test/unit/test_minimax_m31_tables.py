# SPDX-License-Identifier: Apache-2.0
"""Kernel choice by row count: the boundaries, the fallbacks and the warm-up rows."""

from dataclasses import replace

import pytest
import torch

from sgl_amd_mono.minimax_m31.ops import (
    draft_verify,
    mxfp8_linear,
    sparse_attention_kernel,
    tables,
)


def test_negotiated_shapes_require_every_mode_and_producer(monkeypatch):
    assert mxfp8_linear.tuned_shapes() == tables.SHAPES
    assert not mxfp8_linear.tuned_shapes(torch.float16)
    for key in tables.ROUTES.copy():
        with monkeypatch.context() as mp:
            mp.delitem(tables.ROUTES, key)
            assert (key.n, key.k) not in mxfp8_linear.tuned_shapes()


def test_all_route_boundaries_are_reachable():
    for key, rows in tables.ROUTES.items():
        assert tables.covers(key.n, key.k)
        assert tables.lookup(key, 0) is None
        assert tables.lookup(key, tables.MAX_ROWS + 1) is None
        for row in rows:
            assert tables.lookup(key, row.first) == row
            assert tables.lookup(key, row.last) == row
            c = row.config
            assert c.tile_m > 0 and key.n % c.tile_n == key.k % c.tile_k == 0
            assert c.split_k > 0 or c.kernel in mxfp8_linear._FOURWAVE_KERNELS
            if c.kernel in mxfp8_linear._DECODE_KERNELS:
                assert key.x != "row_major"
                assert 1 <= c.waves_m <= 8 and c.waves_n in (0, 1)
                assert c.w_cm in (None, 0, 1, 2)
                assert key.k % (256 * c.split_k * c.waves_m) == 0
                assert c.tile_m % 16 == 0 or mxfp8_linear._decode_fold(c) > 1
            elif c.kernel == "staged_ab":
                assert key.k % (256 * c.split_k) == 0
            elif c.kernel in mxfp8_linear._FOURWAVE_KERNELS:
                assert key.n % 256 == key.k % 256 == 0
                assert c.tile_k == 128 and c.waves_m == c.waves_n == 2
            elif c.kernel != "aiter":
                assert mxfp8_linear.LAUNCHERS.get(c.kernel) is not None


def test_dispatch_uses_physical_rows_and_input_layout():
    key = tables.Key(6144, 8192)
    for m in (4, 7, 65, 416, 417, 1024, 1025):
        row = tables.lookup(key, m)
        assert mxfp8_linear._select_config(m, key.n, key.k) == row.config
    # A five-row decode padded to eight must not use the M=4 fusion.
    assert tables.lookup(key, 4).config.kernel == "decode_fq"
    assert tables.lookup(key, 8).config.kernel == "decode"
    assert "split2" not in tables.lookup(key, 416).config.kernel
    assert "split2" in tables.lookup(key, 417).config.kernel
    assert tables.lookup(key._replace(x="row_major"), 4).config.kernel != "decode_fq"
    assert mxfp8_linear.prequant_code_tile_rows(0, 2560, 6144) == 0


def test_reject_overlap_and_keep_gaps_on_original_layout(monkeypatch):
    key = tables.Key(2560, 6144)
    row = tables.lookup(key, 1)
    with pytest.raises(ValueError, match="overlapping"):
        tables.validate((row, row._replace(first=row.last)))
    with pytest.raises(ValueError, match="Invalid"):
        tables.validate((row._replace(first=9, last=7),))
    rows = (row, row._replace(first=32, last=32))
    tables.validate(rows)
    monkeypatch.setitem(tables.ROUTES, key, rows)
    assert tables.lookup(key, 24) is None
    assert tables.lookup(key, 32) == rows[1]
    assert not tables.covers(key.n, key.k)
    assert mxfp8_linear.tuned_shapes() == tables.SHAPES - {(key.n, key.k)}
    assert tables.covers(key.n, key.k, row.last)
    weight = torch.empty((key.n, key.k), dtype=torch.float8_e4m3fn, device="meta")
    scale = torch.empty((key.n, key.k // 32), dtype=torch.uint8, device="meta")
    result = mxfp8_linear.prepare(weight, scale, max_rows=32, inplace=True)
    assert isinstance(result, str) and "incomplete packed MXFP8 coverage" in result


def test_one_row_override_does_not_change_another_mode(monkeypatch):
    key = tables.Key(2560, 6144)
    rows = tables.ROUTES[key]
    incumbent = tables.lookup(key, 12)
    before = {m: tables.lookup(key, m).config for m in range(9, 17)}
    trial = replace(incumbent.config, split_k=999)
    i = rows.index(incumbent)
    split = (
        incumbent._replace(last=11),
        tables.Rows(12, 12, trial, "test"),
        incumbent._replace(first=13),
    )
    monkeypatch.setitem(tables.ROUTES, key, rows[:i] + split + rows[i + 1 :])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    for m, old in before.items():
        assert mxfp8_linear._select_config(m, key.n, key.k) == (
            trial if m == 12 else old
        )
        assert tables.lookup(key._replace(mode="eager"), m).config == old
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert mxfp8_linear._select_config(12, key.n, key.k) == before[12]
    assert 12 in tables.warmup_rows(key.n, key.k, 16, "graph")
    assert 12 not in tables.warmup_rows(key.n, key.k, 16, "eager")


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
    assert tables.lookup(tables.Key(2560, 6144)._replace(**change), 64) is None


def test_warmup_visits_all_input_transitions_and_remainder_tiles():
    for n, k in tables.SHAPES:
        starts = tables.warmup_rows(n, k, 32768, "graph")
        assert len(starts) < 512
        for x in tables.INPUTS:
            for row in tables.ROUTES[tables.Key(n, k, x)]:
                assert row.first in starts
                if row.config.kernel not in mxfp8_linear._FOURWAVE_KERNELS:
                    continue

                def plans(inputs):
                    return {
                        tiles
                        for m in inputs
                        for tiles, _, _ in mxfp8_linear._fourwave_plan(m, n, row.config)
                    }

                inside = (m for m in starts if row.first <= m <= row.last)
                assert plans(inside) == plans(range(row.first, row.last + 1))


def test_decode_override_requires_local_shape_and_compatible_input(monkeypatch):
    from sgl_amd_mono.minimax_m31.ops import mxfp8_gemm_kernel as gemm

    config = tables.lookup(tables.Key(6144, 2048), 97).config
    monkeypatch.setattr(
        gemm,
        "compile_mxfp8_gemm_n6144_k2048_astage",
        lambda: "lds",
    )
    monkeypatch.setattr(gemm, "compile_mxfp8_gemm_decode", lambda **kwargs: "common")
    # Bypass the compilation cache so the test cannot leave fake executables.
    select = mxfp8_linear._decode_launcher.__wrapped__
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
            mxfp8_linear.LAUNCHERS, name, lambda *_, name=name: launched.append(name)
        )
    for x in ("bf16", "row_major", "prequant"):
        name = "candidate" if x == edited else "incumbent"
        for mode in ("eager", "graph"):
            key = tables.Key(n, k, x, mode=mode)
            row = tables.lookup(key, m)
            table = (row._replace(config=replace(row.config, kernel=name)),)
            monkeypatch.setitem(tables.ROUTES, key, table)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    codes, scales, _ = mxfp8_linear.prequant_buffers(m, n, k, "cpu")
    codes = codes.view(torch.float8_e4m3fn)
    monkeypatch.setattr(
        mxfp8_linear, "mxfp8_e4m3_quantize_aiter", lambda x: (codes, scales)
    )
    w = torch.empty(n, k, dtype=torch.float8_e4m3fn)
    s = torch.empty(n, k // 32, dtype=torch.uint8)
    bf16 = torch.bfloat16
    mxfp8_linear.mxfp8_linear(torch.empty(m, k, dtype=bf16), w, s)
    mxfp8_linear.mxfp8_gemm(codes, scales, w, s, bf16)
    mxfp8_linear.mxfp8_gemm_prequant(codes, scales, w, s, bf16, m)
    expected = ["candidate" if x == edited else "incumbent" for x in ("bf16", "row_major", "prequant")]  # fmt: skip
    assert launched == expected


def test_deferred_qkv_never_reads_past_the_norm_tiles():
    # With speculative decoding, a rectangular decode batch can straddle
    # several producer and split-K thresholds before it reaches 1,024 rows.
    n, k = 2560, 6144
    for m in range(1, 1025):
        tile = mxfp8_linear.prequant_code_tile_rows(m, n, k)
        selected = mxfp8_linear._select_prequant_config(m, n, k, torch.bfloat16)
        consumer = mxfp8_linear._deferred_qkv_config(m, n, k, selected)
        if not tile:
            assert consumer.kernel not in mxfp8_linear._SHUFFLED_A_KERNELS
            continue
        assert consumer.tile_m % 16 == 0
        producer_rows = -(-m // tile) * tile
        consumer_rows = -(-m // consumer.tile_m) * consumer.tile_m
        assert consumer_rows <= producer_rows, (m, selected, consumer)


@pytest.mark.parametrize("n,k", [(2560, 6144), (6144, 2048), (6144, 8192)])
def test_row_major_codes_never_select_a_tiled_decode_kernel(n, k):
    for m in (1, 7, 32, 49, 64, 97, 112, 128, 384, 2048, 32768):
        cfg = mxfp8_linear._select_config(m, n, k, allow_decode=False)
        assert cfg.kernel not in mxfp8_linear._SHUFFLED_A_KERNELS
        if cfg.kernel not in ("aiter", "staged_ab", "4wave", "4wave_nt"):
            assert mxfp8_linear.LAUNCHERS.get(cfg.kernel) is not None


@pytest.mark.parametrize(
    "n,name",
    [
        (1, "a4w4_small"),
        (768, "a4w4_small"),
        (769, "a4w4_bm128"),
        (2047, "a4w4_bm128"),
        (2048, "a4w4_bm128_router_quant"),
        (4096, "a4w4_bm128_router_quant"),
        (4097, "a4w4_router_quant"),
        (32768, "a4w4_router_quant"),
    ],
)
def test_moe_dispatch(n, name):
    assert tables.variant_for(n) == name


@pytest.mark.parametrize("n", [-1, 0, 87382])
def test_invalid_moe_dispatch(n):
    with pytest.raises(ValueError, match="token count"):
        tables.variant_for(n)


def test_decode_splits():
    assert [
        sparse_attention_kernel.stock_chunks_for(rows)
        for rows in (1, 32, 33, 64, 65, 128, 129)
    ] == [
        8,
        8,
        4,
        4,
        2,
        2,
        1,
    ]


def test_tail_storage():
    for rows in range(257, 409):
        heavy, tpx, splits, grid = sparse_attention_kernel._schedule(rows, 256, 8)
        if splits == 1:
            assert tpx == 0 and grid >= rows
        else:
            assert heavy == 256
            assert 2 <= splits <= 4
            assert rows <= heavy + 8 * tpx < rows + 8
            assert grid == heavy + 8 * tpx * splits
        assert sparse_attention_kernel._schedule(rows, 256, 0) == (0, 0, 1, rows)
    assert sparse_attention_kernel.maybe_alloc_fp8_scratch(409, None) is None


def test_split_budget():
    assert [draft_verify.choose_splits(n) for n in (1, 8, 9, 32, 33, 64, 112)] == [
        32,
        32,
        16,
        16,
        15,
        8,
        4,
    ]
