# SPDX-License-Identifier: Apache-2.0
"""Reference shape, tail, and alias invariants for the TP4 indexer."""

from sgl_amd_mono.minimax_m31.ops.indexer.d128_p128_top16.constants import score_width
from sgl_amd_mono.minimax_m31.ops.indexer.d128_p128_top16.split4 import host


def test_score_strip_width_includes_every_page():
    for strips in (1, 2, 4, 32, 128):
        end = strips * 64 * 128
        assert score_width(end - 1) == score_width(end) == strips * 64
        assert score_width(end + 1) == strips * 128
    assert score_width(0) == 64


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
