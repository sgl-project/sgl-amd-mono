# SPDX-License-Identifier: Apache-2.0
"""Reference shape, tail, and alias invariants for the TP4 indexer."""

import torch

from sgl_amd_mono.minimax_m31.ops.indexer.d128_p128_top16 import reference
from sgl_amd_mono.minimax_m31.ops.indexer.d128_p128_top16.split4 import host


def test_equal_scores_keep_high_block_ids_over_one_million():
    assert reference.score_width(1 << 20) == 8192
    assert reference.score_width((1 << 20) + 1) == 16384
    scores = torch.zeros((1, 1, 16384))
    scores[:, :, 8257:] = 100
    result = reference.topk_reference(scores, torch.tensor([8257]), 8257 * 128)
    torch.testing.assert_close(
        result[0, 0], torch.arange(8256, 8240, -1, dtype=torch.int32)
    )


def test_release_rank_owned_buffers_once(monkeypatch):
    calls = []

    def release(rank, group, device, *tables):
        for table in tables:
            calls.extend(table)
            table.clear()

    monkeypatch.setattr(host.ipc, "release", release)
    comm = object.__new__(host.IndexSplit4RankOwned)
    comm.rank, comm.group, comm.device = 0, "tp4", "cuda:0"
    comm.ping_ptrs, comm.flag_ptrs, comm.iq_ptrs, comm.score_ptrs = (
        list(range(i, i + 4)) for i in range(0, 16, 4)
    )
    comm.score_rcv = object()
    comm.close()
    comm.close()
    assert comm.score_rcv is None
    assert sorted(calls) == list(range(16))
