# SPDX-License-Identifier: Apache-2.0
"""``minimax_m31.vocab_gather`` against plain indexing on four GPUs: token IDs on both
sides of every shard boundary, and new IDs on graph replay."""

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("flydsl")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)

from minimax_m31.ranks import WORLD, run_ranks  # noqa: E402

from sgl_amd_mono.minimax_m31.gfx950 import vocab_gather  # noqa: E402

TOKENS = (0, 7, 8, 15, 16, 23, 24, 31, 8)


def reference(weight, ids):
    return weight[ids]


def _check():
    rows = torch.arange(32, device="cuda")[:, None]
    cols = torch.arange(6144, device="cuda")
    # distinct rows and columns
    weight = ((31 * rows + cols) % 257 - 128).bfloat16()
    local = weight.chunk(WORLD)[dist.get_rank()].clone()
    gather = vocab_gather.prepare(dist.group.WORLD, local)
    assert not isinstance(gather, str), gather
    try:
        gather.warm_up()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for dtype in (torch.int32, torch.int64):
                ids = torch.tensor(TOKENS, dtype=dtype, device="cuda")
                assert torch.equal(gather(ids), reference(weight, ids))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    result = gather(ids)
                ids.copy_(ids.flip(0))
                graph.replay()
                assert torch.equal(result, reference(weight, ids))
    finally:
        gather.close()


def test_matches_indexing(tmp_path):
    run_ranks(tmp_path, _check)
