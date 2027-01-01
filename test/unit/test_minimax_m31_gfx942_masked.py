# SPDX-License-Identifier: Apache-2.0
"""Masked buffer accesses of the gfx942 linears, front and entry (``minimax_m31/
gfx942/fp8.py``: ``bounded``, ``masked_load``, ``masked_store``), on CPU.

AITER masks a lane off by moving its offset to 0x7FFFFFFF, so the access is dropped
by the bound of its resource and by nothing else. These modules' accesses that take
a ``mask`` go through ``masked_load`` and ``masked_store``, which take a resource of
a stated size below 2^31 bytes (``bounded``): a trace that states none is not built.
"""

import ast
import importlib.util
import os
from pathlib import Path

import pytest

import sgl_amd_mono

GFX942 = Path(sgl_amd_mono.__file__).resolve().parent / "minimax_m31" / "gfx942"
MODULES = (
    "fp8.py",
    "stages/entry.py",
    "stages/front.py",
    "stages/linear.py",
    "stages/mlp.py",
)
HELPERS = ("masked_load", "masked_store")
# AITER's positional parameters ahead of ``mask``
AHEAD_OF_MASK = {"buffer_load": 4, "buffer_store": 3}


def _aiter_accesses(node):
    """The calls of AITER's ``buffer_load`` and ``buffer_store`` under ``node``, by
    the function's name, however the module reaches it: (name, call)."""
    for n in ast.walk(node):
        if not isinstance(n, ast.Call):
            continue
        name = getattr(n.func, "attr", None) or getattr(n.func, "id", None)
        if name in AHEAD_OF_MASK:
            yield name, n


@pytest.mark.parametrize("module", MODULES)
def test_an_access_that_takes_a_mask_goes_through_the_helpers(module):
    tree = ast.parse((GFX942 / module).read_text())
    helpers = {
        id(call)
        for fn in tree.body
        if isinstance(fn, ast.FunctionDef) and fn.name in HELPERS
        for _, call in _aiter_accesses(fn)
    }
    for name, call in _aiter_accesses(tree):
        if id(call) in helpers:
            continue
        where = f"{module}:{call.lineno}"
        # a mask neither by name, nor in a ``**`` mapping, nor by position
        assert all(k.arg not in ("mask", None) for k in call.keywords), where
        assert len(call.args) <= AHEAD_OF_MASK[name], where


@pytest.fixture()
def fp8():
    if any(importlib.util.find_spec(m) is None for m in ("flydsl", "aiter")):
        pytest.skip("needs FlyDSL and AITER")
    if os.environ.get("SGLANG_AMD_MONO_ARCH") != "gfx942":
        pytest.skip("fp8 is imported in a gfx942 process (SGLANG_AMD_MONO_ARCH)")
    from sgl_amd_mono.minimax_m31.gfx942 import fp8

    return fp8


def test_an_access_of_no_stated_size_is_refused(fp8):
    with pytest.raises(AssertionError, match="needs the buffer's size"):
        fp8.bounded(0, None)
    for nbytes in (0, -8, 1 << 31):
        with pytest.raises(AssertionError):
            fp8.bounded(0, nbytes)
    # a resource ``bounded`` did not make
    for res in (None, object()):
        with pytest.raises(AssertionError, match="needs the buffer's size"):
            fp8.masked_load(res, 0, mask=None)
        with pytest.raises(AssertionError, match="needs the buffer's size"):
            fp8.masked_store(0, res, 0, mask=None)
