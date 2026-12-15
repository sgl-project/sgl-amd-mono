# SPDX-License-Identifier: Apache-2.0
"""Check the CPU graph planner against exhaustive small searches."""

from itertools import combinations

import pytest

from sgl_amd_mono.kimi_k31.capture_plan import decode_histogram, padding_rows, plan


def test_samples_only_graph_decodes_from_rank_zero():
    line = "[date TP0 PID12] Decode batch, #running-req: 13, cuda graph: True"
    assert decode_histogram(
        [
            line,
            line,
            line.replace("TP0", "TP1"),
            line.replace("Decode", "Prefill"),
            line.replace("True", "False"),
        ]
    ) == {13: 2}


@pytest.mark.parametrize("extra", range(6))
def test_optimal_with_fixed_endpoints(extra, monkeypatch):
    monkeypatch.delenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", raising=False)
    hist = {1: 20, 3: 2, 4: 5, 5: 1, 7: 9, 9: 17}
    fixed = [1, 2, 6, 10]
    proposed = plan(hist, fixed, 6, extra)
    options = [
        sorted(fixed + list(t))
        for k in range(extra + 1)
        for t in combinations([3, 4, 5, 7, 8, 9], k)
    ]
    assert proposed == min(options, key=lambda x: (padding_rows(hist, x, 6), len(x), x))


def test_skips_inexact_launch_buckets(monkeypatch):
    monkeypatch.delenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", raising=False)
    assert plan({33: 3, 37: 10}, [1, 32, 48], 6, 8) == [1, 32, 36, 40, 48]
    monkeypatch.setenv("SGLANG_AMD_MONO_K31_WIDE_BUCKETS", "16,64,96")
    assert plan({5: 8, 7: 4}, [1, 2, 12], 6, 8) == [1, 2, 8, 12]


def test_invalid_inputs():
    for hist, fixed, length, extra in [
        ({}, [1], 6, 1),
        ({0: 5}, [1], 6, 1),
        ({2: 3}, [1], 6, 2),
        ({1: 1}, [1], 6, -1),
        ({1: 1}, [1], 7, 1),
        ({1: 1}, [1, 33], 6, 1),
    ]:
        with pytest.raises(ValueError):
            plan(hist, fixed, length, extra)
