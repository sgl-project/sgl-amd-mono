"""The DeepSeek-V4.1 gfx1250 step kernel over SGLang's caches compiles for gfx1250 on a host
without the GPU (FlyDSL's compile-only switch): the preparation launch and the target and
draft launches at one request's 6 rows, KVLayout.V4 records and the split FP4 index pages.
Their code objects are what admission expects: gfx1250, wave32, a bounded spill."""

import os
import subprocess
import sys

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250 import config as C  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250 import device_query as Q  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.code_objects import (  # noqa: E402
    launcher_code_objects,
)
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import dims as D  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import prep, step  # noqa: E402

# the most bytes a lane each launch may spill at 6 rows (FlyDSL 0.5.5), by TP
SCRATCH_BOUNDS = {4: {"target": 256, "draft": 80}, 8: {"target": 256, "draft": 192}}
SCRATCH_BOUND = SCRATCH_BOUNDS[D.TP]


@pytest.fixture(autouse=True)
def compile_only(monkeypatch):
    monkeypatch.setenv("COMPILE_ONLY", "1")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", C.ARCH)


@pytest.mark.parametrize("part", ["target", "draft"])
def test_the_step_builds_for_gfx1250_wave32(part):
    launch, info = step.build(
        C.ROWS_PER_REQ,
        0,
        part=part,
        sources=step.SOURCES,
        NL=C.NL,
        ndr=C.NDR,
        trd=C.SPEC_TOKENS,
        kv_rec="fp8",
        index_fp4=True,
    )
    launch(0, 0, 0, 0, 0, 1.0, 0, 0, 0, C.NL, 0)
    (elf,) = launcher_code_objects(launch)
    assert Q.code_object_target(elf) == (C.ARCH, 32)
    assert Q.scratch_bytes(elf) <= SCRATCH_BOUND[part]
    binaries = [(elf, Q.entry_symbol(elf), D.CTAS, step.BLOCK, info["SMEM"], D.CL)]
    one = lambda *a: 1  # noqa: E731
    assert (
        C.admission_refusal(binaries, "gfx1250", 32, 256, one, Q.code_object_target)
        is None
    )
    assert "192 of the step's 256" in C.admission_refusal(
        binaries, "gfx1250", 32, 192, one, Q.code_object_target
    )


@pytest.mark.skipif(D.TP != 4, reason="TP8 serves one request a step")
@pytest.mark.parametrize("part,requests", [("target", 10), ("draft", 12)])
def test_the_two_block_attention_builds_on_the_serving_caches(part, requests):
    """60 target and 60 draft rows: attention D runs both key blocks of a CTA on one row
    cluster (the width plan's ``d1p_rows``)."""
    trd = C.SPEC_TOKENS * requests
    rows = C.ROWS_PER_REQ * requests if part == "target" else trd
    assert rows in step.WP.KNOB["d1p_rows"].default
    launch, _ = step.build(
        C.ROWS_PER_REQ * requests,
        0,
        part=part,
        sources=step.SOURCES,
        NL=C.NL,
        ndr=C.NDR,
        trd=trd,
        kv_rec="fp8",
        index_fp4=True,
    )
    launch(0, 0, 0, 0, 0, 1.0, 0, 0, 0, C.NL, 0)
    (elf,) = launcher_code_objects(launch)
    assert Q.code_object_target(elf) == (C.ARCH, 32)


def test_the_preparation_launch_compiles():
    """3 ratio-2 state rings, 4-grams over a 3-token lookback window."""
    launch = prep.build(
        C.ROWS_PER_REQ,
        C.SPEC_TOKENS,
        D.T_MAX,
        3,
        4,
        3,
        7,
        129264,
        4096,
        8256,
        480,
        97 * 8,
    )
    launch(0, C.ROWS_PER_REQ, 1)
    (elf,) = launcher_code_objects(launch)
    assert Q.code_object_target(elf) == (C.ARCH, 32) and Q.scratch_bytes(elf) == 0


_OTHER_TP_BUILD = """
from sgl_amd_mono.deepseek_v41.gfx1250 import overrides
overrides.TP = {tp}
from sgl_amd_mono.deepseek_v41.gfx1250 import config as C, device_query as Q
from sgl_amd_mono.deepseek_v41.gfx1250.code_objects import launcher_code_objects
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import dims as D, step
assert D.TP == {tp}, D.TP
for part in ("target", "draft"):
    launch, info = step.build(C.ROWS_PER_REQ, 0, part=part, sources=step.SOURCES, NL=C.NL, ndr=C.NDR,
                              trd=C.SPEC_TOKENS, kv_rec="fp8", index_fp4=True)
    launch(0, 0, 0, 0, 0, 1.0, 0, 0, 0, C.NL, 0)
    (elf,) = launcher_code_objects(launch)
    print(part, *Q.code_object_target(elf), Q.scratch_bytes(elf))
"""


def test_the_step_builds_at_the_other_tp_width():
    """The kernels' widths come from the TP size at import, so the TP width this process
    did not import (TP8 when the CPU tests run at TP4) builds in a child process."""
    tp = 8 if D.TP == 4 else 4
    env = dict(os.environ, COMPILE_ONLY="1")
    env["FLYDSL_GPU_ARCH"] = C.ARCH
    env.setdefault("SGLANG_AMD_MONO_BLOCKS", str(D.CTAS))
    out = subprocess.run(
        [sys.executable, "-c", _OTHER_TP_BUILD.format(tp=tp)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert out.returncode == 0, out.stderr[-4000:]
    built = {}
    for line in out.stdout.splitlines():
        part, isa, wave, scratch = line.split()
        built[part] = (isa, int(wave), int(scratch))
    for part in ("target", "draft"):
        isa, wave, scratch = built[part]
        assert (isa, wave) == (C.ARCH, 32)
        assert scratch <= SCRATCH_BOUNDS[tp][part], (part, scratch)


def test_a_child_builds_the_launcher_this_process_would(monkeypatch):
    """``build_pool``: the child's artifact is the one a compile here gives (cache key and
    code object) and becomes a compiled function without a trace; a launcher the child
    built under another key is left to this process."""
    import flydsl.compiler as flyc

    from sgl_amd_mono.deepseek_v41.gfx1250 import build_pool

    monkeypatch.setenv("FLYDSL_GPU_ARCH", C.ARCH)
    job = (
        (C.ROWS_PER_REQ, 1),
        {
            "part": "draft",
            "sources": step.SOURCES,
            "NL": C.NL,
            "ndr": C.NDR,
            "trd": C.SPEC_TOKENS,
            "kv_rec": "fp8",
            "index_fp4": True,
            "rotate": True,
        },
    )
    launch, info = step.build(*job[0], **job[1])
    good, bad = build_pool.build_all([job, job], [info["KEY"], ("another",)], D.TP)
    assert bad is None and good is not None
    monkeypatch.setattr(
        type(launch), "_trace", lambda *a, **k: pytest.fail("adopt traced")
    )
    adopted = build_pool.adopt(launch, build_pool.PLACEHOLDERS, *good)
    monkeypatch.undo()
    assert callable(adopted)
    (elf,) = launcher_code_objects(launch)
    monkeypatch.setenv("FLYDSL_GPU_ARCH", C.ARCH)
    here, _ = step.build(*job[0], **job[1])
    flyc.compile(here, *build_pool.PLACEHOLDERS, compile_only=True)
    assert here._last_compiled[0] == good[0]
    assert launcher_code_objects(here) == [elf]


_TP8_WIDE = """
import sys
from sgl_amd_mono.deepseek_v41.gfx1250 import overrides
overrides.TP = 8
from sgl_amd_mono.deepseek_v41.gfx1250 import config as C
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import dims as D, engram as ES, moe, rows as R
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import head as H, step, xlamp as XL
# the one-request width's units lie past every word a tagged step writes in a slot
end = max(R.TP3W(96), ES.eng_eoff(96) + 12 * ES.ENT * 32, moe.RF_SLOT(63) + 1)
assert end <= XL.unit0() and XL.unit0() + R.XLW() == R.TPTG()
assert max(XL.tp1_bytes(6), XL.tp2_bytes(6)) <= R.XLW() * 16
assert (H.TW_X, H.TPC_T) == (1, 4)
rows = int(sys.argv[1])
for part in ("target", "draft"):
    launch, _ = step.build(rows, 1, part=part, sources=step.SOURCES, NL=C.NL, ndr=C.NDR,
                           trd=rows // 6 * 5, kv_rec="fp8", index_fp4=True, rotate=True)
    launch(0, 0, 0, 0, 0, 1.0, 0, 0, 0, C.NL, 0)
    assert launch._last_compiled
"""


@pytest.mark.parametrize("rows", [24, 54])
def test_the_wide_steps_build_at_tp8(rows):
    """24 rows: the head keeps every row in LDS; 54: it runs in K phases. Both past one
    16-row group, where the step had TP4's cuts only."""
    env = dict(os.environ, COMPILE_ONLY="1", FLYDSL_GPU_ARCH=C.ARCH)
    env.setdefault("SGLANG_AMD_MONO_BLOCKS", str(D.CTAS))
    out = subprocess.run(
        [sys.executable, "-c", _TP8_WIDE, str(rows)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert out.returncode == 0, out.stderr[-4000:]
