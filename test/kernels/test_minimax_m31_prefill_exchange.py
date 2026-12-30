# SPDX-License-Identifier: Apache-2.0
"""``minimax_m31.prefill_exchange`` on four GPUs: the SDMA push with its ready signal,
and the four-slot reduce-scatter that ends in RMSNorm and MXFP8."""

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

from sgl_amd_mono.minimax_m31.gfx950.prefill_exchange import (  # noqa: E402
    RING,
    SdmaPush,
    SlotsReduceScatterComm,
)


def reference_push(step, rank, peers, width, device):
    """The source rank and generation in a region of per-rank slices."""
    out = torch.zeros((4, width), dtype=torch.uint8, device=device)
    for peer in peers:
        if peer != rank:
            out[peer].fill_((step * 4 + peer + 1) % 256)
    return out


def reference_reduce(rank, sign):
    """(codes, scale byte, residual) of every element in the slab this rank owns.

    Sender s contributes 2**(s + rank), which survives the INT8 round trip. Only the
    owner adds rank + 1. A constant row normalizes to ±1: E8M0 stores 2**-8 with bias
    127, and the code is the value over it."""
    return sign * 256, 119, sign * 15 * 2**rank + (rank + 1) + 2


def _check_push(neighbor_only):
    group = dist.group.WORLD
    rank = dist.get_rank()
    width = 4096
    device = torch.device("cuda", torch.cuda.current_device())
    tx = SdmaPush(rank, group, device, [WORLD * width])
    others = [p for p in range(WORLD) if p != rank]
    srcs = [(rank - 1) % WORLD] if neighbor_only else others
    dests = [(rank + 1) % WORLD] if neighbor_only else others
    stream = torch.cuda.Stream()
    snapshots = []
    with torch.cuda.stream(stream):
        tx.region(0).zero_()
        stream.synchronize()
        dist.barrier(group=group)
        for i in range(RING + 1):
            buf = torch.full(
                (width,), (4 * i + rank + 1) % 256, dtype=torch.uint8, device=device
            )
            copies = [(p, buf.data_ptr(), rank * width, width) for p in dests]
            seq = tx.push(0, copies, keep=(buf,))
            tx.wait(0, seq, peers=srcs if neighbor_only else None)
            snapshots.append(tx.region(0).view(WORLD, width).clone())
            # readers must finish before peers overwrite the same slice
            stream.synchronize()
            dist.barrier(group=group)
    tx.close()
    tx.close()
    for i, actual in enumerate(snapshots):
        assert torch.equal(actual, reference_push(i, rank, srcs, width, device))


def _check_reduce(row_counts):
    rank = dist.get_rank()
    device = torch.device("cuda", rank)
    stream = torch.cuda.Stream(device=device)

    def verify(outputs, sign):
        for actual, value in zip(outputs, reference_reduce(rank, sign), strict=True):
            assert (actual.float() == value).all()

    with torch.cuda.stream(stream):
        comm = SlotsReduceScatterComm(rank, dist.group.WORLD, device, max(row_counts))
        try:
            comm.warm_up()
            for n in row_counts:
                slots = torch.empty((n, 4, 6144), dtype=torch.bfloat16, device=device)
                for dst, slab in enumerate(slots.chunk(WORLD)):
                    slab.fill_(2 ** (rank + dst) / 4)
                local = slots.new_full((n // WORLD, 6144), rank + 1)
                residual = torch.full_like(local, 2)
                weight = slots.new_zeros((6144,))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs = comm.slots4_only_reduce_scatter_add_rmsnorm_mxfp8(
                        slots, local, residual, weight, 1e-6
                    )
                graph.replay()
                verify(outputs, 1)
                slots.neg_()
                graph.replay()
                verify(outputs, -1)
        finally:
            comm.close()


@pytest.mark.parametrize("neighbor_only", (False, True), ids=("all_peers", "neighbor"))
def test_push_delivers_each_generation(neighbor_only, tmp_path):
    run_ranks(tmp_path, _check_push, neighbor_only)


def test_reduce_scatter_matches_the_closed_form(tmp_path):
    run_ranks(tmp_path, _check_reduce, (128, 4096))
