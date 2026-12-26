# SPDX-License-Identifier: Apache-2.0
"""The two-request template's span assembler, plan and runtime are the one-request template's files, copied (a
template imports nothing of the other): ``span_plan.py`` and ``span_runtime.py`` byte for byte, ``assembler.py``
but for the template's name in two lines. Whoever changes one side is told here to look at the other.

The files' text alone: nothing of them is imported, so this runs on a CPU job."""

from pathlib import Path

import pytest

import sgl_amd_mono

GFX950 = Path(sgl_amd_mono.__file__).parent / "deepseek_v4" / "gfx950"


@pytest.mark.parametrize("name", ["span_plan.py", "span_runtime.py"])
def test_the_two_request_plan_and_runtime_are_the_one_request_files(name):
    one, two = ((GFX950 / t / name).read_bytes() for t in ("t1", "t2"))
    assert one == two, (
        f"t1/{name} and t2/{name} differ: a change of one is a change of both"
    )


def test_the_two_request_assembler_differs_by_the_templates_name_in_two_lines():
    one, two = (
        (GFX950 / t / "assembler.py").read_text().splitlines() for t in ("t1", "t2")
    )
    assert len(one) == len(two)
    differ = [(a, b) for a, b in zip(one, two) if a != b]
    # the generated module's header and the kernels' name: the template's own, and nothing else
    assert [a.replace("t1", "t2") for a, _ in differ] == [b for _, b in differ]
    assert len(differ) == 2, differ
    assert ".t1.assembler" in differ[0][0] and "dsv4_t1_" in differ[1][0]
