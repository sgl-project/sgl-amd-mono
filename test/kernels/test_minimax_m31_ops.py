# SPDX-License-Identifier: Apache-2.0
"""Run every operator's cases (``minimax_m31/<family>/<op>/cases.py``) on gfx950."""

from importlib import import_module
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parent


def _cases():
    for path in sorted(ROOT.glob("minimax_m31/*/*/cases.py")):
        parts = path.relative_to(ROOT).with_suffix("").parts
        module = import_module(".".join(parts))
        for name in module.CASES:
            yield pytest.param(module, name, id=f"{parts[1]}.{parts[2]}-{name}")


@pytest.mark.parametrize("module,name", list(_cases()))
def test_operator(module, name):
    if not torch.cuda.is_available() or "gfx950" not in getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", ""
    ):
        pytest.skip("requires gfx950")
    module.check(module.CASES[name])
