# SPDX-License-Identifier: Apache-2.0
"""Run one check on four ranks, one GPU each."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

WORLD = 4


def _run(rank, rendezvous, check, args):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=120),
    )
    try:
        check(*args)
        # A peer may still be reading this rank's buffers.
        torch.cuda.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def run_ranks(tmp_path, check, *args):
    """``check(*args)`` on every rank. ``check`` is a module-level function."""
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    torch.multiprocessing.spawn(
        _run, args=((tmp_path / "group").as_uri(), check, args), nprocs=WORLD
    )
