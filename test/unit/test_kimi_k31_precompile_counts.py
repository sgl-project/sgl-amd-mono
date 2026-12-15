# SPDX-License-Identifier: Apache-2.0
"""Distinguish fast-index hits from cache hits that still launch workers."""

from concurrent.futures import Future
from unittest.mock import patch

import pytest

from sgl_amd_mono.kimi_k31 import precompile as pc

SPECS = [("kda_layer", {"m": m}) for m in (6, 12, 18, 6)]


def test_empty_and_disabled(monkeypatch):
    monkeypatch.setenv("SGLANG_AMD_MONO_COMPILE_WORKERS", "0")
    for specs, total in (([], 0), (SPECS, 3)):
        with patch.object(pc, "_probe_fast_cache_hits") as probe:
            stats = pc.compile_specs_parallel(specs)
            probe.assert_not_called()
        assert stats["total"] == total
        assert stats["compiled"] == stats["cached"] == 0
        assert stats["index_hits"] == stats["worker_hits"] == stats["workers"] == 0


def test_index_hits_need_no_workers():
    with (
        patch.object(pc, "_probe_fast_cache_hits", return_value=(SPECS[:3], [])),
        patch.object(pc.concurrent.futures, "ProcessPoolExecutor") as pool,
    ):
        stats = pc.compile_specs_parallel(SPECS, workers=8)
        pool.assert_not_called()
    assert stats["total"] == stats["cached"] == stats["index_hits"] == 3
    assert stats["compiled"] == stats["worker_hits"] == stats["workers"] == 0


@pytest.mark.parametrize("spawn", [False, True])
@pytest.mark.parametrize("miss", [False, True])
def test_worker_hits(spawn, miss):
    def compile_one(spec):
        return miss and spec == SPECS[2], 0.0, "test"

    def submit(fn, spec):
        future = Future()
        future.set_result(fn(spec))
        return future

    with (
        patch.object(
            pc, "_probe_fast_cache_hits", return_value=(SPECS[:1], SPECS[1:3])
        ),
        patch.object(pc, "_worker_init"),
        patch.object(pc, "_compile_one_spec", side_effect=compile_one),
        patch.object(pc.concurrent.futures, "ProcessPoolExecutor") as pool,
    ):
        pool.return_value.__enter__.return_value.submit.side_effect = submit
        stats = pc.compile_specs_parallel(
            SPECS, workers=8 if spawn else 1, force_spawn=spawn
        )
    assert stats["workers"] == (2 if spawn else 1)
    assert stats["index_hits"] == 1
    assert stats["worker_hits"] == 2 - int(miss)
    assert stats["cached"] == stats["index_hits"] + stats["worker_hits"]
    assert stats["compiled"] == int(miss)
    assert stats["total"] == stats["compiled"] + stats["cached"] == 3
