# SPDX-License-Identifier: Apache-2.0
"""Reconstruct logical MFMA operands from the byte addresses used by a wave."""

from types import SimpleNamespace

import pytest
import torch

from sgl_amd_mono.minimax_m31.ops.common.shuffle import (
    e8m0_shuffle,
    shuffle_scale_a16w4,
    shuffle_weight,
)
from sgl_amd_mono.minimax_m31.ops.common.warm_up import _build, _run_workers, _spec


def test_mxfp8_weight_tile_bytes():
    weight = torch.randint(
        256, (48, 96), generator=torch.Generator().manual_seed(7), dtype=torch.uint8
    )
    packed = shuffle_weight(weight)
    r, c = torch.arange(48)[:, None], torch.arange(96)[None, :]
    offsets = r // 16 * 16 * 96 + c // 16 * 256 + r % 16 * 16 + c % 16
    torch.testing.assert_close(packed.flatten()[offsets], weight, rtol=0, atol=0)
    assert packed.is_shuffled
    with pytest.raises(ValueError, match="16x32"):
        shuffle_weight(weight[:, :48])


@pytest.mark.parametrize("experts,gate_up", [(0, False), (2, False), (2, True)])
def test_e8m0_lane_addresses_and_neutral_padding(experts, gate_up):
    rows, cols = (259 if not experts else 256), 13
    raw = torch.randint(
        256, (rows, cols), generator=torch.Generator().manual_seed(4), dtype=torch.uint8
    )
    packed = (
        shuffle_scale_a16w4(raw, experts, gate_up) if experts else e8m0_shuffle(raw)
    )
    height = rows if experts else 512
    assert packed.shape == (height, 16)
    r, c = torch.arange(height)[:, None], torch.arange(16)[None, :]
    if gate_up:
        # Each expert has 64 gate rows followed by the 64 matching up rows.
        tile = r // 128 * 4 + (r % 64) // 16
        half = (r // 64) % 2
    else:
        tile, half = r // 32, (r // 16) % 2
    offsets = (
        (tile * 2 + c // 8) * 256 + c % 4 * 64 + r % 16 * 4 + (c // 4) % 2 * 2 + half
    )
    expected = torch.full((height, 16), 127, dtype=torch.uint8)
    expected[:rows, :cols] = raw
    torch.testing.assert_close(packed.flatten()[offsets], expected, rtol=0, atol=0)


def test_worker_placeholder_keeps_noncontiguous_layout():
    a = torch.empty((11, 128), dtype=torch.bfloat16)[:, ::4].T
    b = _build(_spec(a))
    assert b.device.type == "cpu"
    assert b.dtype == a.dtype and b.shape == a.shape and b.stride() == a.stride()


def test_warmup_worker_imports_from_outside_checkout(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(gcnArchName="gfx950"),
    )
    assert _run_workers([], 1, lambda done: None, set()) == []


def test_index_page_views_use_named_cache_fields():
    from sgl_amd_mono.minimax_m31.ops.attention.pages import index_pages

    slab = torch.empty((2, 9216), dtype=torch.uint8)
    cache = SimpleNamespace(
        payload=slab[:, :8192].view(2, 128, 64),
        scales=slab[:, 8192:].view(2, 128, 8),
    )
    pages = index_pages(cache)
    assert pages.data_ptr() == slab.data_ptr()
    assert pages.shape == (2, 128, 72)
    cache.scales = torch.empty_strided((2, 128, 8), (9216, 8, 1), dtype=torch.uint8)
    with pytest.raises(ValueError, match="index pages"):
        index_pages(cache)
