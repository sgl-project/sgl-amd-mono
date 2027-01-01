# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash on gfx942 (MI300X) at TP4: every launch kind the spec builds there
at its two widths (6 rows: one EAGLE request; 12: two) compiles for gfx942 with a
clean LLVM log and fits a resident workgroup: 64 KB of LDS, 256 vector registers and
accumulators, no stack. The MoE is built under expert parallel (``_ep``: the MI300X
recipe's ``--ep-size 4``, 72 whole routed experts a rank and its slice of the shared
one), row-major and expert-major (``_epm``: an expert's weights read once for every
row that picks it); a key whose experts are sliced by TP is refused with the reason,
and so are a sparse-attention key (SGLang's own layer runs those layers on gfx942)
and an expert-parallel key of a width or an expert count the MoE's stages do not
cover.

Compile only: FlyDSL builds each launch for gfx942 and LLVM writes its code. Nothing
is launched and no GPU is needed, so this says that the code fits the target, not
that it computes the layer (``test_glm53_flash_gfx942_kernels.py`` does, on MI300X).
A launch compiles in a process of its own: the target is chosen when the package is
imported, and LLVM aborts the process on an instruction the target lacks."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
LDS_BYTES = 64 * 1024
REGISTERS = 256
# layers of each kind a step (the epoch's layer stride), as glm53_flash/spec.py builds
LAYERS = {"embed": 1, "dense": 2, "kda": 31, "dsa": 11, "ffn": 1, "head": 1}
# the public benchmark's launch parameters: its served context / KPOOL, rounded to 256
MAX_POOLS = 262144

_COMPILE = r"""
import inspect, json, sys

from sgl_amd_mono.glm53_flash.gfx942 import kernel

launch, scratch, _ = kernel.build_flash_kernel(kernel.FlashBuild(**json.loads(sys.argv[1])))
names = [n for n in inspect.signature(launch.func).parameters if n != "stream"]
launch(*([0] * len(names)))
print("DESCRIPTOR " + json.dumps(kernel.assert_resident(launch)))
print("SCRATCH " + json.dumps(scratch))
"""

# ``_COMPILE`` with the kernel module read from an edited copy of its source (argv[2])
_COMPILE_EDITED = (
    r"""
import importlib.util, sys

name = "sgl_amd_mono.glm53_flash.gfx942.kernel"
spec = importlib.util.spec_from_file_location(name, sys.argv[2])
sys.modules[name] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules[name])
"""
    + _COMPILE
)


def _key(kind: str, rows: int, verify: int = 6) -> dict:
    """The FlashBuild fields of a launch for the public benchmark's launch parameters
    at TP4: block FP8 experts and projections (AITER's preshuffled layout), EAGLE of 6
    rows. A kind ``<kind>_ep`` holds its experts as expert parallel does;
    ``<kind>_epm`` runs them expert-major."""
    major = kind.endswith("_epm")
    ep = major or kind.endswith("_ep")
    kind = kind.removesuffix("_epm").removesuffix("_ep")
    dense = kind in ("dense", "embed")
    if kind == "head":
        return dict(rows=rows, tp=4, launches_per_step=1, inter=512, head=True)
    experts = dict(inter=512, grouped=rows >= 9 and not dense)
    if ep:
        experts = dict(inter=2048, experts=72, shared_inter=512, grouped=major)
    return dict(
        rows=rows,
        tp=4,
        launches_per_step=LAYERS[kind],
        **experts,
        kda=kind in ("embed", "dense", "kda"),
        dsa=kind == "dsa",
        max_pools=MAX_POOLS if kind == "dsa" else 0,
        qkv_shuffled=True,
        qb_shuffled=True,
        o_shuffled=True,
        dense=dense,
        dense_shuffled=dense,
        tokens=kind == "embed",
        verify=verify if kind != "ffn" else 1,
        expert_fp8=not dense,
        kv_fp8=kind == "dsa",
    )


def _compile(key: dict, tmp_path: Path, edited: Path | None = None):
    """Compile one launch for gfx942: (return code, output, its assembly or None).
    ``edited``: a copy of kernel.py to build from in place of the package's."""
    env = dict(os.environ)
    env.update(
        SGLANG_AMD_MONO_ARCH="gfx942",
        ARCH="gfx942",
        FLYDSL_GPU_ARCH="gfx942",
        COMPILE_ONLY="1",
        FLYDSL_DEBUG_DUMP_ASM="1",
        FLYDSL_DUMP_DIR=str(tmp_path / "dump"),
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
        FLYDSL_RUNTIME_CACHE_DIR=str(tmp_path / "cache"),
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join(
            p for p in (str(REPO), os.environ.get("PYTHONPATH")) if p
        ),
    )
    env.pop("SGLANG_AMD_MONO_BLOCKS", None)
    script = [_COMPILE] if edited is None else [_COMPILE_EDITED, str(edited)]
    run = subprocess.run(
        [sys.executable, "-c", script[0], json.dumps(key), *script[1:]],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=900,
    )
    isa = sorted((tmp_path / "dump").rglob("*_final_isa.s"))
    text = "\n".join(f.read_text(errors="replace") for f in isa) if isa else None
    return run.returncode, run.stdout + run.stderr, text


def _field(isa: str, name: str) -> int:
    return max(int(x) for x in re.findall(rf"\.amdhsa_{name}\s+(\d+)", isa))


@pytest.mark.parametrize("rows", [6, 12])
@pytest.mark.parametrize(
    "kind", ["embed", "dense", "head", "kda_ep", "ffn_ep", "kda_epm", "ffn_epm"]
)
@pytest.mark.parametrize("verify", [6, 1])
def test_launch_fits_gfx942(kind, rows, verify, tmp_path):
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    if verify == 1 and kind in ("head", "ffn", "ffn_ep", "ffn_epm"):
        pytest.skip("no verify variant")
    rc, out, isa = _compile(_key(kind, rows, verify), tmp_path)
    assert rc == 0 and isa is not None, out[-3000:]
    # LLVM reports an instruction the target lacks, or an LDS past its limit, and may
    # still write code: a clean log is part of "it compiles"
    from sgl_amd_mono.common.precompile import llvm_complaints

    said = llvm_complaints(out)
    assert not said, said[:4]
    assert re.search(r'\.amdgcn_target "[^"\n]*-amd-amdhsa-unknown-gfx942"', isa)
    lds = _field(isa, "group_segment_fixed_size")
    assert lds <= LDS_BYTES, f"{kind} at {rows} rows: {lds} bytes of LDS"
    # next_free_vgpr counts the accumulators (they follow the vector registers)
    regs = _field(isa, "next_free_vgpr")
    assert regs <= REGISTERS, f"{kind} at {rows} rows: {regs} registers"
    stack = _field(isa, "private_segment_fixed_size")
    assert stack == 0, f"{kind} at {rows} rows: {stack} bytes of stack (spills)"
    # the builder's own check read the same numbers from the code object
    got = json.loads(re.search(r"DESCRIPTOR (\{.*\})", out).group(1))
    assert got["lds_bytes"] == lds and got["stack"] == 0
    assert regs <= got["registers"] <= REGISTERS


@pytest.mark.parametrize("kind", ["embed", "dense", "head", "kda_ep"])
def test_a_timeline_build_fits_and_keeps_its_marks_in_scratch(kind, tmp_path):
    """``FlashBuild.timeline`` (the test hook that times a launch's stages): the build
    is a kernel of its own name, fits the same budget with a CTA's row of marks in its
    LDS, and its scratch ends with a row of ``TL_POINTS`` int64 marks a (launch of
    the step, CTA) past the regions of the build without them, where the launch
    stores its LDS row as it ends."""
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    from sgl_amd_mono.common.stamps import TL_POINTS

    key = _key(kind, 6)
    rc, out, isa = _compile(dict(key, timeline=True), tmp_path)
    assert rc == 0 and isa is not None, out[-3000:]
    from sgl_amd_mono.common.precompile import llvm_complaints

    assert not llvm_complaints(out), llvm_complaints(out)[:4]
    assert re.search(r"^_ZN5aiter\d+glm53_flash_\w+_t1E:", isa, re.M), isa[:400]
    assert _field(isa, "group_segment_fixed_size") <= LDS_BYTES
    assert _field(isa, "next_free_vgpr") <= REGISTERS
    assert _field(isa, "private_segment_fixed_size") == 0
    scratch = json.loads(re.search(r"SCRATCH (\{.*\})", out).group(1))
    marks = key["launches_per_step"] * 256 * TL_POINTS * 8
    assert scratch["_bytes"] - scratch["timeline"] == marks
    assert all(v <= scratch["timeline"] for n, v in scratch.items() if n != "_bytes")
    # a CTA marks with the 100 MHz clock the guard's deadline checks read
    assert isa.count("s_memrealtime") > 6


@pytest.mark.parametrize("rows", [6, 12])
@pytest.mark.parametrize("parts", [2, 4])
@pytest.mark.parametrize("kind", ["embed", "dense", "kda_epm"])
def test_a_verify_launch_split_over_ctas_fits_and_adds_one_mailbox(
    kind, rows, parts, tmp_path
):
    """``FlashBuild.kda_parts``: a verify launch whose (request, head) state update is
    shared out over 2 or 4 CTAs is a kernel of its own name, fits the same budget, and
    its scratch gains one mailbox, ``kda_o`` (the read-outs a head's other parts hand
    its part 0: a bf16 pair a word, as ``o_in``), past every region of the unsplit
    launch."""
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    rc, out, isa = _compile(dict(_key(kind, rows), kda_parts=parts), tmp_path)
    assert rc == 0 and isa is not None, out[-3000:]
    from sgl_amd_mono.common.precompile import llvm_complaints

    assert not llvm_complaints(out), llvm_complaints(out)[:4]
    assert re.search(rf"^_ZN5aiter\d+glm53_flash_layer_\w+_p{parts}E:", isa, re.M), isa[
        :400
    ]
    assert _field(isa, "group_segment_fixed_size") <= LDS_BYTES
    assert _field(isa, "next_free_vgpr") <= REGISTERS
    assert _field(isa, "private_segment_fixed_size") == 0
    scratch = json.loads(re.search(r"SCRATCH (\{.*\})", out).group(1))
    # a row's 2048 read-outs on this rank (16 heads of 128), a bf16 pair and its tag
    assert scratch["_bytes"] - scratch["kda_o"] == rows * 2048 // 2 * 8
    assert all(v <= scratch["kda_o"] for n, v in scratch.items() if n != "_bytes")


def test_a_key_that_cannot_be_split_is_built_unsplit(tmp_path):
    """A decode launch (one row a request) has no idle task numbers for the parts: a
    key that asks for a split there builds the unsplit launch, under its name and
    without the mailbox."""
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    rc, out, isa = _compile(dict(_key("kda_epm", 6, verify=1), kda_parts=4), tmp_path)
    assert rc == 0 and isa is not None, out[-3000:]
    assert not re.search(r"^_ZN5aiter\d+glm53_flash_layer_\w+_p\d+E:", isa, re.M)
    scratch = json.loads(re.search(r"SCRATCH (\{.*\})", out).group(1))
    assert "kda_o" not in scratch


@pytest.mark.parametrize("rows", [6, 12])
def test_builder_refuses_the_sparse_attention_kind(rows, tmp_path):
    """gfx942 has no sparse-attention launch (the step runs SGLang's own layer for
    those layers): the key is refused, with the reason, before anything is compiled."""
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    rc, out, isa = _compile(_key("dsa_ep", rows), tmp_path)
    assert rc != 0 and isa is None, out[-3000:]
    assert "a sparse-attention layer has no launch" in out, out[-3000:]


@pytest.mark.parametrize("kind", ["kda", "ffn"])
def test_builder_refuses_experts_sliced_by_tp(kind, tmp_path):
    """gfx942 has the MoE's stages under expert parallel only (what SGLang serves on
    MI300X): a key without ``experts`` is refused before anything is compiled."""
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    rc, out, isa = _compile(_key(kind, 12), tmp_path)
    assert rc != 0 and isa is None, out[-3000:]
    assert "the MoE is built under expert parallel only" in out, out[-3000:]


# Expert shapes the MoE's stages do not cover, as (the fields of an expert-parallel
# key that differ, what the builder says): a routed expert's mid of 10 K blocks, more
# than one a wave and not a whole number a wave; a shared expert's mid of more values
# than a CTA's threads quantize; 36 experts a rank, on four ranks half the model's;
# all 288 on every rank at a whole expert's width, each then added once a rank
_UNCOVERED_EXPERTS = {
    "inter-1280": (dict(inter=1280), "would leave K blocks of a mid out"),
    "shared-4096": (dict(shared_inter=4096), "wider than a CTA quantizes"),
    "experts-36": (dict(experts=36), "a rank holds N_EXPERTS / tp whole experts"),
    "experts-288": (dict(experts=288), "a rank holds N_EXPERTS / tp whole experts"),
}


@pytest.mark.parametrize("shape", sorted(_UNCOVERED_EXPERTS))
def test_builder_refuses_expert_shapes_its_stages_do_not_cover(shape, tmp_path):
    """The MoE's stages add every K block of a mid, quantize every value of the shared
    expert's mid and take the ranks' experts to be the model's only for the widths and
    the expert counts they were written for: a key outside them is refused, with the
    reason, before anything is compiled."""
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    change, said = _UNCOVERED_EXPERTS[shape]
    rc, out, isa = _compile(dict(_key("ffn_ep", 6), **change), tmp_path)
    assert rc != 0 and isa is None, out[-3000:]
    assert said in out, out[-3000:]


# Wrong edits of kernel.py, as (a text that is once in the file, its replacement).
# Each breaks what a CTA's task rests on when it reuses the rows the task before it
# left staged (``run_row_groups``, k > 0): something is staged, or stored on the X
# pointer, between two tasks of the KDA input projection or two tiles of the tail;
# an odd task takes the groups in an even one's order; a task gets a wrong ordinal.
_NEXT_INPROJ = "                if const_expr(k + 1 < IN_ROUNDS):\n"
_NEXT_TILE = "                if const_expr(k + 1 < HD_ROUNDS):\n"
_X_STORE = "                lds_st(xs, tid, fx.Float32(0.0))\n"
_STAGED_ROWS_EDITS = {
    "helper-inproj": (
        _NEXT_INPROJ,
        '                stage_plain(mb("a_in"), HIDDEN, 0, 1)\n' + _NEXT_INPROJ,
    ),
    "helper-tiles": (
        _NEXT_TILE,
        '                stage_rows(mb("hc"), HIDDEN, 0, 1)\n' + _NEXT_TILE,
    ),
    "store-inproj": (_NEXT_INPROJ, _X_STORE + _NEXT_INPROJ),
    "store-tiles": (_NEXT_TILE, _X_STORE + _NEXT_TILE),
    "no-reversal": (
        "            if const_expr(k % 2):\n",
        "            if const_expr(False):\n",
    ),
    "ordinal-2": ("task(k + 1, t + IN_G, nxt)", "task(k + 2, t + IN_G, nxt)"),
    "first-ordinal-1": ("task(0, t0, pre, early)", "task(1, t0, pre, early)"),
}
_ONE_GROUP = "task 1 reuses rows (0, 6), the X area holds None"
_LAST_GROUP = "task 1 reuses rows (6, 6), the X area holds None"
_OTHER_GROUP = "reuses rows (0, 6), the X area holds (6, (6, 6))"
# (the edit, the launch, its rows, what the check says)
_STAGED_ROWS_CASES = [
    ("helper-inproj", "kda_ep", 6, _ONE_GROUP),
    ("helper-inproj", "kda_ep", 12, _LAST_GROUP),
    ("helper-tiles", "head", 6, _ONE_GROUP),
    ("helper-tiles", "head", 12, _LAST_GROUP),
    ("store-inproj", "kda_ep", 6, _ONE_GROUP),
    ("store-inproj", "kda_ep", 12, _LAST_GROUP),
    ("store-tiles", "head", 6, _ONE_GROUP),
    ("store-tiles", "head", 12, _LAST_GROUP),
    ("no-reversal", "kda_ep", 12, "task 1 " + _OTHER_GROUP),
    ("no-reversal", "head", 12, "task 1 " + _OTHER_GROUP),
    ("ordinal-2", "kda_ep", 12, "task 2 " + _OTHER_GROUP),
    ("first-ordinal-1", "kda_ep", 6, _ONE_GROUP),
    ("first-ordinal-1", "kda_ep", 12, _LAST_GROUP),
]


@pytest.mark.parametrize(
    "edit, kind, rows, said",
    _STAGED_ROWS_CASES,
    ids=[f"{edit}-{kind}-{rows}" for edit, kind, rows, _ in _STAGED_ROWS_CASES],
)
def test_a_task_that_would_reuse_rows_not_staged_stops_the_build(
    edit, kind, rows, said, tmp_path
):
    """A CTA's task after its first does not stage the group of rows it starts with:
    the task before it left them in the X area. The builder checks that premise from
    a record it keeps while the kernel is built. Each case builds a launch from a
    copy of kernel.py with one wrong edit (``_STAGED_ROWS_EDITS``); the build must
    stop at the check, naming the task, the rows it would reuse and what the record
    holds. One group of rows (6) and two (12), where the wrong edit shows at both."""
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    old, new = _STAGED_ROWS_EDITS[edit]
    src = (REPO / "sgl_amd_mono/glm53_flash/gfx942/kernel.py").read_text()
    assert src.count(old) == 1, (
        f"{edit}: {old!r} is {src.count(old)} times in kernel.py"
    )
    edited = tmp_path / "kernel_edited.py"
    edited.write_text(src.replace(old, new))
    rc, out, isa = _compile(_key(kind, rows), tmp_path, edited)
    assert rc != 0 and isa is None, out[-3000:]
    assert f"run_row_groups: {said}" in out, out[-3000:]


def test_the_lds_plan_is_gfx942s():
    """The plan the builder asserts, without FlyDSL: every kind at both widths within
    64 KB, a launch past it refused; sparse attention and experts sliced by TP
    (row-major or expert-major) refused, each with its reason."""
    from sgl_amd_mono.glm53_flash.gfx942 import layout as L

    assert L.LDS_BYTES == LDS_BYTES and L.REGISTERS == REGISTERS
    ep = dict(experts=72, shared_inter=512)
    # the rows a projection stages at once (K = HIDDEN, the dense mid, the KDA o): a
    # one-request step's 6 rows together, two requests' in two groups or one
    assert [L.staged_rows(6, k) for k in (4096, 3072, 2048)] == [6, 6, 6]
    assert [L.row_groups(12, L.staged_rows(12, k)) for k in (4096, 3072, 2048)] == [
        [(0, 6), (6, 6)],
        [(0, 8), (8, 4)],
        [(0, 12)],
    ]
    # and every width the builder takes still fits
    for rows in range(2, 17):
        for plan in (
            L.lds_plan(rows, 4, 2048, kda=True, verify=min(rows, 6), **ep),
            L.lds_plan(
                rows, 4, 2048, kda=True, verify=min(rows, 6), grouped=True, **ep
            ),
            L.lds_plan(rows, 4, 512, kda=True, dense=True, verify=min(rows, 6)),
            L.lds_plan(rows, 4, 512, head=True),
        ):
            assert plan["work_bytes"] <= LDS_BYTES, (rows, plan)
    for rows in (6, 12):
        for kind in ("embed", "dense", "head"):
            plan = L.lds_plan(
                rows,
                4,
                512,
                kda=kind != "head",
                dense=kind != "head",
                head=kind == "head",
                verify=6,
            )
            assert plan["work_bytes"] <= LDS_BYTES, (kind, rows, plan)
        # expert parallel: one row's FP8 input and one slot's mid at a time
        for kda in (True, False):
            plan = L.lds_plan(rows, 4, 2048, kda=kda, verify=6 if kda else 1, **ep)
            assert plan["work_bytes"] <= LDS_BYTES and plan["x"]["down"] * 4 == 2048, (
                plan
            )
            # expert-major: a unit's rows' FP8 input, and their mid, at a time
            plan = L.lds_plan(
                rows, 4, 2048, kda=kda, verify=6 if kda else 1, grouped=True, **ep
            )
            assert plan["work_bytes"] <= LDS_BYTES, plan
            assert plan["x"]["xq"] * 4 == L.ep_unit_rows(rows) * 4096, plan
        # an expert too wide for the LDS (its mid is staged a slot at a time)
        with pytest.raises(AssertionError, match="bytes of LDS"):
            L.lds_plan(rows, 4, 131072, experts=72, shared_inter=512)
        for refused in (
            lambda: L.lds_plan(rows, 4, 2048, dsa=True, verify=6, **ep),
            lambda: L.stage_tasks(rows, 2048, 4, dsa=True, **ep),
            lambda: L.layout(rows, 4, 2048, dsa=True, **ep),
        ):
            with pytest.raises(AssertionError, match="sparse-attention layer has no"):
                refused()
        # experts sliced by TP (no ``experts``), row-major or expert-major: no stages
        with pytest.raises(AssertionError, match="expert parallel only"):
            L.lds_plan(rows, 4, 512, kda=True, verify=6)
        with pytest.raises(AssertionError, match="expert parallel only"):
            L.stage_tasks(rows, 512, 4, kda=True)
        with pytest.raises(AssertionError, match="expert parallel only"):
            L.lds_plan(rows, 4, 512, kda=True, grouped=True, verify=6)
