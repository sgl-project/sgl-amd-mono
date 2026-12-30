# SPDX-License-Identifier: Apache-2.0
"""``minimax_m31.verify_index`` against PyTorch: exact page scores for uniform queries and
signed unit keys on one GPU, with a partial last page after the first sweep, and the best
pages on four GPUs while the call count wraps."""

import time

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

from sgl_amd_mono.minimax_m31.ops import verify_index  # noqa: E402
from sgl_amd_mono.minimax_m31.ops.ipc import DeviceBytes  # noqa: E402
from sgl_amd_mono.minimax_m31.ops.verify_index import score_local  # noqa: E402
from sgl_amd_mono.minimax_m31.ops.verify_index_kernel import (  # noqa: E402
    CNT_SC,
    FLAG_BYTES,
)

PAGES = 1600
# the lengths of one request, split over the GPU, or of two that run independently
LENGTHS = {"split": (1536 * 128 + 4,), "independent": (1536 * 128 + 4, 129)}


def reference(query, table, lengths):
    pages = torch.arange(table.shape[1], device=table.device)
    row_end = lengths[:, None, None] - 8 + torch.arange(8, device=table.device)[:, None]
    last = row_end // 128
    signs = 1 - 2 * table[:, None]
    dots = query.float().sum(-1).view(-1, 8, 1) * signs
    dots.masked_fill_(pages > last, -torch.inf)
    dots.masked_fill_(pages == last, 1e29)
    return torch.where(pages * 128 < lengths[:, None, None], dots, 0.0)


@pytest.mark.parametrize("lengths", LENGTHS.values(), ids=LENGTHS)
def test_matches_pytorch(lengths):
    n = len(lengths)
    seq = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    query = torch.arange(1, 8 * n + 1, device="cuda")[:, None].repeat(1, 128)
    query = query.to(torch.float8_e4m3fn)
    # packed E2M1 +1 and -1 with an E4M3 scale of one
    pages = torch.full((2, 9216), 0x38, dtype=torch.uint8, device="cuda")
    pages[0, :8192] = 0x22
    pages[1, :8192] = 0xAA
    table = torch.arange(n * PAGES, dtype=torch.int32, device="cuda").view(n, PAGES) % 2
    result = torch.zeros((1, 8 * n, PAGES), device="cuda")
    score_local(query, pages.view(2, 128, 72), result, table, seq, PAGES * 128)
    assert torch.equal(result.view(n, 8, PAGES), reference(query, table, seq))


def reference_top16(query, signs, table, lengths):
    """Per row, the last page and then the 15 best, the later page first on a tie."""
    scores = query.float() @ signs.T
    rows = []
    for row, length in enumerate(lengths.tolist()):
        live = (length + 127) // 128
        score = scores[row, table[row // 8, :live]]
        score[-1] = torch.inf
        ids = live - 1 - score.flip(0).argsort(descending=True, stable=True)[:16]
        rows.append(torch.nn.functional.pad(ids, (0, 16 - ids.numel()), value=-1))
    return torch.stack(rows).int()


def _check_wrap():
    """Later calls must not take the flags of earlier ones when the count passes 2^31."""
    rank, pages = dist.get_rank(), 64
    device = torch.device("cuda", rank)
    pool = verify_index.prepare(dist.group.WORLD, device, pages * 128, 8, None)
    assert not isinstance(pool, str), pool
    start = 2**31 - 5
    pool.cp.counts[CNT_SC] = start
    flags = torch.as_tensor(DeviceBytes(pool.cp.flags[rank], FLAG_BYTES), device=device)
    flags.view(torch.int32).fill_(start)

    shared = torch.Generator(device=device).manual_seed(53)
    own = torch.Generator(device=device).manual_seed(rank)
    signs = torch.randint(2, (pages, 128), device=device, generator=shared) * 2 - 1
    # packed E2M1 +1 and -1 with an E4M3 scale of one
    codes = torch.where(signs > 0, 0x2, 0xA).view(pages, 64, 2)
    slab = torch.full((pages, 9216), 0x38, dtype=torch.uint8, device=device)
    slab[:, :8192] = (codes[..., 0] | codes[..., 1] << 4).repeat(1, 128)
    slab = slab.view(pages, 128, 72)

    def launch(requests, longest):
        order = torch.rand((requests, pages), device=device, generator=shared)
        table = order.argsort(dim=1)
        slots = (table[..., None] * 128 + torch.arange(128, device=device)).flatten(1)
        final = torch.randint(
            8, longest * 128 + 1, (requests,), device=device, generator=shared
        )
        lengths = (final[:, None] - 7 + torch.arange(8, device=device)).flatten()
        query = torch.randint(-3, 4, (8 * requests, 128), device=device, generator=own)
        step = pool(slots, torch.arange(requests, device=device), lengths, pages * 128)
        top, _ = step._score(query.to(torch.float8_e4m3fn), slab, 0, 1)
        return top[0], (query, signs.float(), table, lengths)

    try:
        pool.warm_up()
        for call in range(8):
            torch.cuda.synchronize()
            dist.barrier()
            if rank == call % WORLD:
                time.sleep(0.05)  # the others wait for this rank's queries
            top, inputs = launch((3, 40)[call % 2], pages)
            assert torch.equal(top, reference_top16(*inputs)), call
        # One to three pages leave some ranks nothing to score. They may start the next
        # call before the others finish this one.
        results = [launch(3, 3) for _ in range(64)]
        for top, inputs in results:
            assert torch.equal(top, reference_top16(*inputs))
        assert int(pool.cp.counts[CNT_SC]) < 0
    finally:
        pool.close()


def test_four_ranks_match_pytorch_while_the_count_wraps(tmp_path):
    run_ranks(tmp_path, _check_wrap)
