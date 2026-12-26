# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.3-Flash gfx942 kernels divide through their own ``div``, read from the
sources (no FlyDSL, no GPU). ``common.ops.div_rn`` is IEEE's quotient only where the
divisor and its reciprocal are finite: for 1 + exp(-x) past the overflow of the f32 exp
(x < -88.72) its correction is 0 x inf, a NaN, where SGLang's quotient is +-0. The
kernel's ``div`` gives a x 0 there, so no stage may reach ``div_rn`` any other way."""

import ast
from pathlib import Path

import sgl_amd_mono

SOURCES = Path(sgl_amd_mono.__file__).parent / "glm53_flash" / "gfx942"


def _reaches_div_rn(source: str) -> list:
    """(line, enclosing function, how) of every place a module's source names
    ``div_rn`` other than a plain import of it: as a name or an attribute, under
    another name (``import .. as``), or as the string a ``getattr`` would take."""
    found = []

    def walk(node, inside):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Name) and child.id == "div_rn":
                found.append((child.lineno, inside, "name"))
            if isinstance(child, ast.Attribute) and child.attr == "div_rn":
                found.append((child.lineno, inside, "attribute"))
            if isinstance(child, ast.Constant) and child.value == "div_rn":
                found.append((child.lineno, inside, "string"))
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                for alias in child.names:
                    if alias.name.split(".")[-1] == "div_rn" and alias.asname:
                        found.append((child.lineno, inside, f"as {alias.asname}"))
            fn = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            walk(child, child.name if fn else inside)

    walk(ast.parse(source), None)
    return found


def test_the_kernel_divides_through_its_own_div():
    paths = sorted(SOURCES.rglob("*.py"))
    assert paths, SOURCES
    found = [(p.name, *hit) for p in paths for hit in _reaches_div_rn(p.read_text())]
    # one place in all of them: the call in the kernel's div (a second function of that
    # name, in another stage, would be a second place)
    assert len(found) == 1, found
    assert found[0][0] == "kernel.py" and found[0][2:] == ("div", "name"), found


def test_the_check_sees_every_way_around_div():
    # what the check above must not let through, each in a stage of its own
    stage = "def stage(g, d, r):\n    return {}\n"
    ways = {
        "the call itself": ("", "div_rn(g, d, r)"),
        "an attribute": ("import ops\n", "ops.div_rn(g, d, r)"),
        "another name at the import": ("from ops import div_rn as rn\n", "rn(g, d, r)"),
        "another name by assignment": ("", "(lambda f: f(g, d, r))(div_rn)"),
        "a getattr": ("import ops\n", 'getattr(ops, "div_rn")(g, d, r)'),
    }
    for what, (head, call) in ways.items():
        assert _reaches_div_rn(head + stage.format(call)), what
    # and what it lets through: the import and the wrapper's own call
    ok = "from ops import div_rn\n\n\ndef div(a, b):\n    return div_rn(a, b, 1 / b)\n"
    assert [hit[1:] for hit in _reaches_div_rn(ok)] == [("div", "name")]
