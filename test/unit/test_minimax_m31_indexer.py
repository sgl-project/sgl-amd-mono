# SPDX-License-Identifier: Apache-2.0
"""Reference shape, tail, and alias invariants for the TP4 indexer."""

import torch

from sgl_amd_mono.minimax_m31.gfx950 import launch
from sgl_amd_mono.minimax_m31.gfx950.launch import score_width
from sgl_amd_mono.minimax_m31.ops.comm import index


def test_score_strip_width_includes_every_page():
    for strips in (1, 2, 4, 32, 128):
        end = strips * 64 * 128
        assert score_width(end - 1) == score_width(end) == strips * 64
        assert score_width(end + 1) == strips * 128
    assert score_width(0) == 64


def test_verify_refuses_more_rows_than_the_exchange_holds():
    from sgl_amd_mono.minimax_m31.ops.comm.verify_index import IndexPool

    pool = object.__new__(IndexPool)
    pool.bound = 1 << 21
    table = torch.empty(1, pool.bound, device="meta")
    for pool.draft_rows in (4, 8):
        requests = index.MAX_ROWS // pool.draft_rows
        ids = torch.empty(requests + 1, device="meta")
        lengths = torch.empty((requests + 1) * pool.draft_rows, device="meta")
        assert (
            pool.blocker(table, ids[:-1], lengths[: index.MAX_ROWS], pool.bound) is None
        )
        assert pool.blocker(table, ids, lengths, pool.bound) is not None


def test_release_rank_owned_buffers_once(monkeypatch):
    calls = []

    def release(rank, group, device, *tables):
        for table in tables:
            calls.extend(table)
            table.clear()

    monkeypatch.setattr(launch, "release", release)
    comm = object.__new__(index.IndexExchange)
    comm.rank, comm.group, comm.device = 0, "tp4", "cuda:0"
    comm.scores, comm.queries, comm.flags = (
        list(range(i, i + 4)) for i in range(0, 12, 4)
    )
    comm.close()
    comm.close()
    assert sorted(calls) == list(range(12))
