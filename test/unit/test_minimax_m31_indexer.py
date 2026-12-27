# SPDX-License-Identifier: Apache-2.0
"""Reference shape, tail, and alias invariants for the TP4 indexer."""

import torch

from sgl_amd_mono.minimax_m31.ops.attention.index_constants import score_width
from sgl_amd_mono.minimax_m31.ops.comm import index as host


def test_score_strip_width_includes_every_page():
    for strips in (1, 2, 4, 32, 128):
        end = strips * 64 * 128
        assert score_width(end - 1) == score_width(end) == strips * 64
        assert score_width(end + 1) == strips * 128
    assert score_width(0) == 64


def test_verify_refuses_more_rows_than_the_exchange_holds():
    from sgl_amd_mono.minimax_m31.ops.comm.verify import IndexPool

    pool = object.__new__(IndexPool)
    pool.bound = 1 << 21
    table = torch.empty(1, pool.bound, device="meta")
    for pool.draft_rows in (4, 8):
        requests = host.MAX_ROWS // pool.draft_rows
        ids = torch.empty(requests + 1, device="meta")
        lengths = torch.empty((requests + 1) * pool.draft_rows, device="meta")
        assert (
            pool.blocker(table, ids[:-1], lengths[: host.MAX_ROWS], pool.bound) is None
        )
        assert pool.blocker(table, ids, lengths, pool.bound) is not None


def test_release_rank_owned_buffers_once(monkeypatch):
    calls = []

    def release(rank, group, device, *tables):
        for table in tables:
            calls.extend(table)
            table.clear()

    monkeypatch.setattr(host.ipc, "release", release)
    comm = object.__new__(host.IndexExchange)
    comm.rank, comm.group, comm.device = 0, "tp4", "cuda:0"
    comm.scores, comm.queries, comm.flags = (
        list(range(i, i + 4)) for i in range(0, 12, 4)
    )
    comm.close()
    comm.close()
    assert sorted(calls) == list(range(12))


def test_unfused_decode_never_publishes_unfilled_ids(monkeypatch):
    from types import SimpleNamespace

    from sgl_amd_mono.minimax_m31.ops.comm import verify

    step = object.__new__(verify.IndexStep)
    step.rows, step.final = 8, torch.tensor([128])
    step.decoder = SimpleNamespace(try_launch=lambda *args, **kwargs: None)
    monkeypatch.setattr(verify, "index_pages", lambda page: page)
    query = torch.empty(8, 1, 128)
    top = torch.empty(1, 8, 16, dtype=torch.int32)
    for scores in (torch.empty(1, 8, 64), None):
        step._score = lambda *_: (top, scores)
        ids, output = step.decode(
            None, None, None, query, None, None, None, 0, 1, "", None, None, None
        )
        assert output is None
        assert ids is (top if scores is None else None)
