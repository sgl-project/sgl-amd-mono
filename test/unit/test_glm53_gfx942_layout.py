# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 on gfx942: where a lane finds its bytes of an FP8 weight that SGLang keeps
in AITER's (16, 16) layout (``layout.shuffled_fp8_word``). gfx950 loads 16 bytes a lane
and swaps halves between lane rows; gfx942 has no such swap, so a lane loads its own 8
bytes of each of a chunk's two K 32 blocks: row lane % 16 of the row group, K
8 (lane // 16) .. + 8 of the block."""

import pytest
import torch

from sgl_amd_mono.glm53.gfx942 import layout as L


def _shuffled(w: torch.Tensor) -> torch.Tensor:
    """AITER's ``shuffle_weight(w, (16, 16))`` for one-byte elements, flat:
    out[bn, bk, kh, n, kl] = w[16 bn + n, 32 bk + 16 kh + kl]."""
    rows, k = w.shape
    return w.reshape(rows // 16, 16, k // 32, 2, 16).permute(0, 2, 3, 1, 4).reshape(-1)


def _check(where_row: torch.Tensor, where_k: torch.Tensor, rows: int, k: int):
    """``where_row`` / ``where_k``: the row and the K of every byte of the weight as
    stored."""
    for rg in range(rows // 16):
        for kc in range(k // 64):
            for lane in range(64):
                word = L.shuffled_fp8_word(rg, kc, lane, k)
                for block in range(2):
                    at = 4 * (word + block * L.SHUFFLED_FP8_BLOCK_WORDS)
                    k0 = 64 * kc + 32 * block + 8 * (lane // 16)
                    assert where_row[at : at + 8].tolist() == [16 * rg + lane % 16] * 8
                    assert where_k[at : at + 8].tolist() == list(range(k0, k0 + 8))


@pytest.mark.parametrize("rows,k", [(16, 64), (32, 128), (48, 256)])
def test_two_loads_give_a_lane_its_row_and_k(rows, k):
    row = torch.arange(rows).view(rows, 1).expand(rows, k)
    col = torch.arange(k).view(1, k).expand(rows, k)
    _check(_shuffled(row), _shuffled(col), rows, k)


def test_against_aiters_shuffle():
    shuffle = pytest.importorskip("aiter.ops.shuffle")
    rows, k = 48, 256
    row = torch.arange(rows, dtype=torch.uint8).view(rows, 1).expand(rows, k)
    col = torch.arange(k, dtype=torch.uint8).view(1, k).expand(rows, k)
    fp8 = torch.float8_e4m3fnuz
    stored = [
        shuffle.shuffle_weight(m.contiguous().view(fp8), (16, 16))
        .contiguous()
        .view(torch.uint8)
        .reshape(-1)
        .to(torch.int64)
        for m in (row, col)
    ]
    _check(stored[0], stored[1], rows, k)


@pytest.mark.parametrize("rows", [2, 4, 8])
@pytest.mark.parametrize(
    "indexer,tokens", [(False, False), (True, False), (True, True)]
)
def test_the_traded_latent_is_the_last_scratch_region(rows, indexer, tokens):
    """``uv_lat``, a head's merged latent that its four uv tasks trade a quarter each,
    holds a tagged pair for every bf16 pair of every head's latent, and sits past every
    other mailbox: the regions before it are where they were without it."""
    # the layout reads the guard's flag bytes, and the guard imports FlyDSL and AITER
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    from sgl_amd_mono.glm53.gfx942.config import KV_LORA

    heads = 8
    scratch, _ = L.layout(
        rows,
        heads,
        8,
        2048,
        indexer,
        1 << 20 if indexer else 4096,
        inter=256,
        output_heads=heads,
        tokens=tokens,
    )
    regions = {name: at for name, at in scratch.items() if not name.startswith("_")}
    assert max(regions, key=regions.get) == "uv_lat"
    assert scratch["_bytes"] - scratch["uv_lat"] >= rows * heads * (KV_LORA // 2) * 8
    starts = sorted(regions.values())
    assert len(set(starts)) == len(starts) and all(at % 256 == 0 for at in starts)


@pytest.mark.parametrize("rows", [12, 16])
@pytest.mark.parametrize(
    "indexer,tokens", [(False, False), (True, False), (True, True)]
)
def test_the_regions_of_a_launch_above_8_rows_hold_every_cell_it_writes(
    rows, indexer, tokens
):
    """Above ``COMPACT_ROWS`` the MoE keeps three more regions, each as large as the
    cells the launch indexes: ``ugh`` a tagged pair for every (expert group,
    eight-intermediate tile, row, sum of 16), ``dnp`` 16 f32 for every (CTA, 16-row
    group of its tile, row, slot, 128-k unit), and with an indexer ``plan``, the
    scoring plan's words (a header of 5, four a row). The plan alone follows
    ``uv_lat``."""
    # the layout reads the guard's flag bytes, and the guard imports FlyDSL and AITER
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    from sgl_amd_mono.glm53.gfx942.config import MOE_SLOTS, TOP_K

    heads, inter = 8, 256
    scratch, _ = L.layout(
        rows,
        heads,
        8,
        2048,
        indexer,
        1 << 20 if indexer else 4096,
        inter=inter,
        output_heads=heads,
        tokens=tokens,
    )
    regions = sorted(
        (at, name) for name, at in scratch.items() if not name.startswith("_")
    )
    ends = [at for at, _ in regions[1:]] + [scratch["_bytes"]]
    size = {name: end - at for (at, name), end in zip(regions, ends)}
    # the launch's expert groups: each row's routed experts, and the shared one
    groups = rows * TOP_K + 1
    assert size["ugh"] >= groups * (inter // 8) * rows * 16 * 8
    # a down tile of 24 rows touches two 16-row groups
    assert size["dnp"] >= L.BLOCKS * 2 * rows * MOE_SLOTS * (inter // 128) * 16 * 4
    assert ("plan" in size) == indexer
    if indexer:
        assert size["plan"] >= (5 + 4 * rows) * 8
    assert [name for _, name in regions][-1] == ("plan" if indexer else "uv_lat")
    # a launch of up to COMPACT_ROWS has none of the three
    narrow, _ = L.layout(L.COMPACT_ROWS, heads, 8, 2048, indexer, 1 << 20, inter=inter)
    assert L.COMPACT_ROWS < rows and not {"ugh", "dnp", "plan"} & set(narrow)
