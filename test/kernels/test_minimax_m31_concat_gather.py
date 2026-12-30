# SPDX-License-Identifier: Apache-2.0
"""``minimax_m31.concat_gather`` on four GPUs. Each rank owns a disjoint quarter of
the columns of five identity blocks, so the gathered row is the sum of the taps."""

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

from sgl_amd_mono.minimax_m31.gfx950 import concat_gather, concat_linear  # noqa: E402


def reference(taps):
    return torch.stack(taps).float().sum(0).bfloat16()


def _check(row_counts):
    rank = dist.get_rank()
    rows = torch.arange(1536, device="cuda")
    w = torch.zeros((1536, 30720), dtype=torch.bfloat16, device="cuda")
    for t in range(5):
        w[rows, t * 6144 + rank * 1536 + rows] = 1
    gen = torch.Generator(device="cuda").manual_seed(119)
    op = concat_gather.prepare(concat_linear.prepare(w), rank, dist.group.WORLD)
    assert not isinstance(op, str), op
    op.warm_up()
    try:
        for m in row_counts:
            taps = tuple(
                torch.randint(-5, 6, (m, 6144), device="cuda", generator=gen).bfloat16()
                for _ in range(5)
            )
            assert op.blocker(taps, taps[-1]) == "out overlaps tap 4"
            result = op(taps, torch.empty_like(taps[0]))
            assert torch.equal(result, reference(taps))
    finally:
        op.close()
        op.close()


def test_buffers_are_reused_and_wrap(tmp_path):
    run_ranks(tmp_path, _check, (7, 65, 257, 7, 2048, 2057, 1))
