"""Fixtures shared by the unit tests."""

import ast
import importlib
import sys
import types
from pathlib import Path

import pytest


def _no_arch():
    raise RuntimeError("this host has no GPU to read the arch from")


@pytest.fixture
def aiter_kernels():
    """Skips where AITER's FlyDSL kernel helpers, which every kernel builder imports,
    do not import: no AITER, or an AITER whose JIT finds no GPU."""
    try:
        importlib.import_module("aiter.ops.flydsl.kernels.buffer_ops")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"AITER's kernel helpers do not import: {type(e).__name__}: {e}")


def _aiter_e8m0_shuffle(shuffle):
    """AITER's ``fp4_utils.e8m0_shuffle`` as its source defines it, on ``shuffle``'s
    names, without importing ``fp4_utils``."""
    path = Path(sys.modules["aiter"].__file__).parent / "utility/fp4_utils.py"
    fns = [
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.FunctionDef) and n.name == "e8m0_shuffle"
    ]
    assert len(fns) == 1, f"{path} no longer defines e8m0_shuffle as one function"
    names = dict(vars(shuffle))
    exec(compile(ast.Module(fns, []), str(path), "exec"), names)
    return names["e8m0_shuffle"]


@pytest.fixture
def aiter_shuffles(monkeypatch):
    """AITER's ``shuffle_weight`` and ``e8m0_shuffle`` (CPU torch), also where AITER
    is only its Python sources: ``aiter.ops.shuffle`` imports the JIT's arch
    detection, which needs a ROCm install, for its arch-aware ``moe_shuffle_*`` alone,
    and ``aiter.utility.fp4_utils`` imports the JIT itself. There ``shuffle.py`` is
    loaded next to an arch detection that raises when asked, ``e8m0_shuffle`` is
    taken from the source of ``fp4_utils``, and both modules resolve to them until
    the test ends, for the code under test that imports them. Skipped where there
    is no AITER at all."""
    try:
        shuffle = importlib.import_module("aiter.ops.shuffle")
    except Exception:  # noqa: BLE001 - no AITER, or no ROCm to import it on
        chip_info = types.ModuleType("aiter.jit.utils.chip_info")
        chip_info.get_gfx = _no_arch
        monkeypatch.setitem(sys.modules, chip_info.__name__, chip_info)
        try:
            shuffle = importlib.import_module("aiter.ops.shuffle")
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"AITER does not import: {type(e).__name__}: {e}")
        # leave no trace of this copy after the test: the import set both
        del sys.modules["aiter.ops.shuffle"]
        monkeypatch.setitem(sys.modules, "aiter.ops.shuffle", shuffle)
        ops = sys.modules["aiter.ops"]
        del ops.shuffle
        monkeypatch.setattr(ops, "shuffle", shuffle, raising=False)
        e8m0_shuffle = None  # fp4_utils needs the JIT too
    else:
        try:
            from aiter.utility.fp4_utils import e8m0_shuffle
        except Exception:  # noqa: BLE001
            e8m0_shuffle = None
    if e8m0_shuffle is None:
        e8m0_shuffle = _aiter_e8m0_shuffle(shuffle)
        fp4_utils = types.ModuleType("aiter.utility.fp4_utils")
        fp4_utils.e8m0_shuffle = e8m0_shuffle
        monkeypatch.setitem(sys.modules, fp4_utils.__name__, fp4_utils)
    return types.SimpleNamespace(
        shuffle_weight=shuffle.shuffle_weight, e8m0_shuffle=e8m0_shuffle
    )
