# SPDX-License-Identifier: Apache-2.0
"""Derived-property tests exercising production K2 shared-down CTA placement."""

import pytest

from sgl_amd_mono.common.plan import BLOCKS
from sgl_amd_mono.kimi_k3.gfx950.stages import moe


@pytest.mark.parametrize("rank", range(moe.TP))
def test_sdown_balanced_production_schedule_is_exact_bijection(
    monkeypatch, rank: int
) -> None:
    """Running production run_sdown_first and run_sdown_rest with sdown_bal=True
    assigns every shared-down group 0..447 exactly once per rank, emits zero tasks
    on stage_reduce CTAs 200..223, and calls load_h only once on CTAs 224..255."""
    recorded: list[tuple[int, int]] = []
    load_h_calls: dict[int, int] = {}
    cur_bid = -1

    monkeypatch.setattr(moe, "const_expr", lambda x: x)
    monkeypatch.setattr(moe, "range_constexpr", range)
    monkeypatch.setattr(moe.fx, "min", min)
    monkeypatch.setattr(moe.gemv, "loads", lambda lane, wave, w_sd, r0, k: r0)
    monkeypatch.setattr(
        moe,
        "load_h",
        lambda c: load_h_calls.__setitem__(cur_bid, load_h_calls.get(cur_bid, 0) + 1),
    )
    monkeypatch.setattr(
        moe,
        "stage_sdown",
        lambda c, j, ops: recorded.append((cur_bid, j)),
    )

    ctx = {"rank": rank, "lane": 0, "wave": 0, "sdown_bal": True}
    for bid in range(BLOCKS):
        cur_bid = bid
        moe.run_sdown_first.func(ctx, bid, 0)
        moe.run_sdown_rest.func(ctx, bid, 0)

    groups = [j for _, j in recorded]
    assert len(groups) == moe.SD_TASKS
    assert set(groups) == set(range(moe.SD_TASKS))
    assert not any(moe.RED0 <= bid < moe.DOWN_TASKS for bid, _ in recorded)
    for bid in range(moe.DOWN_TASKS, BLOCKS):
        assert load_h_calls.get(bid, 0) == 1
