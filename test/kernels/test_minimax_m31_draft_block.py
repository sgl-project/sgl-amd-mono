# SPDX-License-Identifier: Apache-2.0
"""``minimax_m31.draft_block`` against PyTorch on four GPUs: the all-reduce, residual add
and Gemma RMSNorm of the draft, run eagerly and then from a captured graph."""

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("flydsl")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)

from minimax_m31.ranks import run_ranks  # noqa: E402

from sgl_amd_mono.minimax_m31.ops.draft_block import Bf16ArNormComm  # noqa: E402

ROWS = {"oneshot": 7, "staged": 257}


def reference(sign, residual, weight):
    # Rank r submits ±2**r. Their sum and the residual are exactly representable.
    x = sign * 15 + residual.float()
    norm = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)
    return (norm * (1 + weight.float())).bfloat16(), x.bfloat16()


def _check(rows):
    rank = dist.get_rank()
    device = torch.device("cuda", torch.cuda.current_device())
    x = torch.full((rows, 6144), 1 << rank, dtype=torch.bfloat16, device=device)
    weight = torch.full((6144,), 0.25, dtype=x.dtype, device=device)
    residual = torch.ones_like(x)
    comm = Bf16ArNormComm(rank, dist.group.WORLD, device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        eager = comm.ar_add_rmsnorm(x, residual, weight)
        graph = torch.cuda.CUDAGraph()
        with comm.capture(), torch.cuda.graph(graph, stream=stream):
            out = comm.ar_add_rmsnorm(x, residual, weight)
        graph.replay()
        positive = tuple(t.clone() for t in out)
        x.neg_()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    expected = reference(1, residual, weight)
    torch.testing.assert_close(eager, expected, atol=0, rtol=0)
    torch.testing.assert_close(positive, expected, atol=0, rtol=0)
    torch.testing.assert_close(out, reference(-1, residual, weight), atol=0, rtol=0)


@pytest.mark.parametrize("rows", ROWS.values(), ids=ROWS)
def test_matches_pytorch(rows, tmp_path):
    run_ranks(tmp_path, _check, rows)
