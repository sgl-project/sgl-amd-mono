# SPDX-License-Identifier: Apache-2.0
"""Check model-local kernels against shared references on gfx950."""

from datetime import timedelta
from importlib import import_module
from pathlib import Path

import pytest
import torch


def _cases():
    root = Path(__file__).parent
    for path in sorted(root.glob("*/*/cases.py")):
        if not path.with_name("reference.py").is_file():
            raise ValueError(f"Missing independent reference next to {path}")
        family, op, _ = path.relative_to(root).parts
        module = import_module(f"{family}.{op}.cases")
        for name in module.CASES:
            yield pytest.param(module.__name__, name, id=f"{family}.{op}-{name}")


def _run_rank(rank, count, rendezvous, module_name, name):
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=count,
        timeout=timedelta(seconds=120),
    )
    try:
        module = import_module(module_name)
        module.check(module.CASES[name])
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("module_name,name", list(_cases()))
def test_operation(module_name, name, tmp_path):
    module = import_module(module_name)
    count = getattr(module, "WORLD_SIZE", 1)
    if torch.cuda.device_count() < count:
        pytest.skip(f"requires {count} GPUs")
    if any(
        "gfx950"
        not in getattr(torch.cuda.get_device_properties(rank), "gcnArchName", "")
        for rank in range(count)
    ):
        pytest.skip("requires gfx950")
    if count == 1:
        module.check(module.CASES[name])
        return
    torch.multiprocessing.spawn(
        _run_rank,
        args=(count, (tmp_path / "group").as_uri(), module_name, name),
        nprocs=count,
    )
