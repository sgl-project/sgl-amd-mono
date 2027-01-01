# SPDX-License-Identifier: Apache-2.0
"""Every launch GLM-5.3 builds for gfx942 (MI300X, MI325X) fits the target: each kind
(a layer that reuses the previous top-k, a layer that runs its indexer, the dense
layers 1 and 2, layer 0 from the step's tokens, and the three dense layers where
layer 0 starts from SGLang's embedding rows, each on the FP8 and on the bf16 MLA
cache; the tail) at 2, 4, 8, 12 and 16 rows, TP8, a 1M-key context, within a
workgroup's 64 KB of LDS and the 256 vector registers, with nothing on the stack but
where listed.

The launches that split their rows among the ranks for index scoring (the ones that
run an indexer, from 4 rows: 32 of the 55) are held to how they push a row's list to
the other ranks as well: the stores a pushing lane's code has for a part of the list
follow one another, with no load from memory and no wait for one between them.

Compile only (``glm53_gfx942/launch_budget.py``): FlyDSL builds each launch for gfx942
in a process of its own and LLVM writes its assembly. No GPU is needed, on any host
with FlyDSL and AITER; the 55 launches compile a few side by side, in minutes. The
unit tests compile the tightest launch of each kind up to 8 rows and every launch
above them in every run
(``test/unit/test_glm53_gfx942_budget.py``); this is the whole sweep, to run with a
change to the gfx942 kernel or its layout, to ``common/ops.py``, or to the FlyDSL
release:

    pytest test/kernels/test_glm53_gfx942_compile.py
"""

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "glm53_gfx942"))
import launch_budget as B  # noqa: E402

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("flydsl", "aiter")),
    reason="needs FlyDSL and AITER",
)


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    """Every launch, compiled once for the module."""
    import flydsl

    work = tmp_path_factory.mktemp("launches")
    return flydsl.__version__, B.compile_launches(B.CELLS, work)


@pytest.mark.parametrize("kind, rows", B.CELLS)
def test_launch_fits_gfx942(kind, rows, compiled):
    version, results = compiled
    B.assert_fits(kind, rows, results[kind, rows], version)


@pytest.mark.parametrize("kind, rows", [cell for cell in B.CELLS if B.splits(*cell)])
def test_a_split_launch_pushes_a_list_s_stores_together(kind, rows, compiled):
    _, results = compiled
    B.assert_pushes_together(kind, rows, results[kind, rows])


def _taken(results) -> dict:
    return {
        cell: B.taken(isa) for cell, (rc, _, isa) in results.items() if isa is not None
    }


def test_the_unit_tests_compile_the_tightest_launch_of_each_kind(compiled):
    _, results = compiled
    taken = _taken(results)
    assert sorted(taken) == sorted(B.CELLS)
    for kind in B.KINDS:
        # the least room left in either budget, as a share of it
        room = {
            rows: min(
                1 - taken[kind, rows][0] / B.LDS_BYTES,
                1 - taken[kind, rows][1] / B.REGISTERS,
            )
            for rows in B.WIDTHS
        }
        # up to 8 rows the unit tests compile the tightest launch; above, every one
        narrow = {rows: left for rows, left in room.items() if rows not in B.WIDER}
        assert (kind, min(narrow, key=narrow.get)) in B.TIGHTEST, (kind, room)
        tightest = min(room, key=room.get)
        assert (kind, tightest) in B.TIGHTEST + B.TIGHTEST_WIDE, (kind, room)


@pytest.mark.parametrize("bf16, fp8", sorted(B.ON_BF16.items()))
def test_a_launch_on_the_bf16_cache_takes_the_lds_it_takes_on_fp8(bf16, fp8, compiled):
    _, results = compiled
    taken = _taken(results)
    # its vector registers differ from the FP8 launch's by a few either way, as LLVM
    # allocates them: each launch's are within the target's (test_launch_fits_gfx942)
    for rows in B.WIDTHS:
        assert taken[bf16, rows][0] == taken[fp8, rows][0], rows
