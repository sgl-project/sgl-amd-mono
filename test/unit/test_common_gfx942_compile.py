# SPDX-License-Identifier: Apache-2.0
"""The gfx942 forms of the shared helpers compile for gfx942, and LLVM has nothing to
say about them.

Compile only: FlyDSL builds the test kernels of
``test/kernels/common/gfx942_kernels.py`` for gfx942 in a process of their own (the
target is read once, at import) with no GPU visible, and LLVM writes their assembly.
LLVM reports an instruction the target lacks, or an LDS past the target's, on stderr
and, with FlyDSL up to 0.5.0, still writes code, so a clean log is part of "it
compiles" (``precompile.llvm_complaints``); from FlyDSL 0.5.5 the MLIR bindings abort
the process on LLVM's error, in words the same helper knows. The two kernels that ask
LLVM for what gfx942 has not are each compiled in a process of their own, so neither
ends the others' compile. What the code computes is
``test/kernels/test_common_gfx942.py``'s to say, on a card.
"""

import importlib.util
import os
import re
import resource
import subprocess
import sys
from pathlib import Path

import pytest

from sgl_amd_mono.common.precompile import llvm_complaints

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("flydsl", "aiter")),
    reason="needs FlyDSL and AITER",
)

REPO = Path(__file__).resolve().parents[2]
KERNELS = REPO / "test" / "kernels" / "common" / "gfx942_kernels.py"

# kernel -> the instructions its helper's gfx942 form is made of, and how many
COMPILES = {
    "mfma_bf16": {"v_mfma_f32_16x16x16_bf16": 2},
    "mfma_fp8": {"v_mfma_f32_16x16x32_fp8_fp8": 1},
    "mfma_fp8_k128": {"v_mfma_f32_16x16x32_fp8_fp8": 4},
    "xred": {},
    "wave_sum": {},
    "fp8_pack4": {"v_cvt_pk_fp8_f32": 2},
    "fnuz_saturate": {"v_cvt_pk_fp8_f32": 2},
    "clamp_fp8": {"v_cvt_pk_fp8_f32": 2},
    "fp8_roundtrip": {"v_cvt_pk_fp8_f32": 1, "v_cvt_pk_f32_fp8": 1},
    "fp8_to_bf16x8": {"v_cvt_pk_f32_fp8": 4, "v_perm_b32": 4},
    "fp8_words_to_bf16": {"v_cvt_f32_fp8": 8},
}
# the kernels that read another lane row: gfx942 has only these two to do it with
LANE_ROWS = ("xred", "wave_sum")
CROSS_ROW = ("ds_swizzle_b32", "ds_bpermute_b32")
# gfx950 instructions gfx942 lacks
GFX950_ONLY = (
    "v_permlane16_swap",
    "v_permlane32_swap",
    "v_mfma_f32_16x16x32_bf16",
    "v_mfma_scale_f32",
    "v_cvt_scalef32",
)
# kernel -> what its helper says it cannot give gfx942
REFUSED = {
    "mfma_scaled": "scaled MFMA",
    "mxfp4_to_bf16x8": "FP4 conversion",
    "fp4x2": "FP4 conversion",
    # the swap, and the two scans that take it across lane rows
    "permlane_swap": "lane swap",
    "wave_incl_scan": "lane swap",
    "block_excl_scan": "lane swap",
}
# kernel -> what LLVM says of it. FlyDSL up to 0.5.0 lets both through: LLVM prints
# this, and FlyDSL calls the compile good and writes its assembly. From 0.5.5 the MLIR
# bindings abort the process on LLVM's error and print none of it
LET_THROUGH = {
    "lds_past_the_target": "local memory (65540) exceeds limit (65536)",
    "raw_permlane16_swap": "requires target feature 'permlane16-swap'",
}


def _env(arch: str, tmp: Path) -> dict:
    env = dict(os.environ)
    env.update(
        # the target, for the package and for FlyDSL (up to 0.5.0 it reads ARCH first)
        SGLANG_AMD_MONO_ARCH=arch,
        FLYDSL_GPU_ARCH=arch,
        ARCH=arch,
        FLYDSL_DEBUG_DUMP_ASM="1",
        FLYDSL_DUMP_DIR=str(tmp / "dump"),
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
        FLYDSL_RUNTIME_CACHE_DIR=str(tmp / "cache"),
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join(
            p for p in (str(REPO), os.environ.get("PYTHONPATH")) if p
        ),
    )
    for var in ("SGLANG_AMD_MONO_BLOCKS", "HSA_OVERRIDE_GFX_VERSION"):
        env.pop(var, None)
    return env


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Every test kernel compiled for gfx942, in one process: name -> (FlyDSL's
    verdict, the kernel's part of stderr, its assembly or None)."""
    tmp = tmp_path_factory.mktemp("gfx942")
    names = [*COMPILES, *REFUSED]
    run = subprocess.run(
        [sys.executable, str(KERNELS), *names],
        env=_env("gfx942", tmp),
        cwd=tmp,
        capture_output=True,
        text=True,
        timeout=900,
    )
    parts = {}
    for name in names:
        part = re.search(
            rf"^### {name}\n(.*?)^### {name} (ok|failed)$", run.stderr, re.M | re.S
        )
        # no closing line: LLVM aborted the process in this kernel or an earlier one
        assert part, f"{name} was not compiled:\n{run.stderr[-3000:]}"
        isa = sorted(
            (tmp / "dump" / f"test_common_gfx942_{name}_1").glob("*_final_isa.s")
        )
        text = isa[-1].read_text(errors="replace") if isa else None
        parts[name] = (part.group(2), part.group(1), text)
    return parts


def _count(isa: str, mnemonic: str) -> int:
    return len(re.findall(rf"^\s*{mnemonic}(?:_e32|_e64|_sdwa)?\s", isa, re.M))


@pytest.mark.parametrize("name", COMPILES)
def test_helper_compiles_for_gfx942_with_a_clean_log(built, name):
    verdict, log, isa = built[name]
    assert verdict == "ok" and isa is not None, log[-3000:]
    assert not llvm_complaints(log), llvm_complaints(log)[:4]
    assert 'amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx942"' in isa
    made_of = {m: _count(isa, m) for m in COMPILES[name]}
    assert made_of == COMPILES[name]
    if name in LANE_ROWS:
        assert any(_count(isa, m) for m in CROSS_ROW), "no lane row was read"
    assert not [m for m in GFX950_ONLY if m in isa]


@pytest.mark.parametrize("name", REFUSED)
def test_helper_gfx942_cannot_give_stops_the_trace(built, name):
    verdict, log, isa = built[name]
    assert verdict == "failed" and isa is None, log[-3000:]
    assert f"NotImplementedError: gfx942 has no {REFUSED[name]}" in log
    # refused before LLVM saw it
    assert not llvm_complaints(log), llvm_complaints(log)[:4]


@pytest.mark.parametrize("name", LET_THROUGH)
def test_what_llvm_cannot_build_is_refused(name, tmp_path):
    # a build that keeps LLVM's stderr (``--guarded``) hands back no kernel either
    # way: where FlyDSL lets the compile through, the log has LLVM's complaint and
    # the build refuses it (exit code 3); where the MLIR bindings abort on LLVM's
    # error, the process ends in this kernel. The exit code says so first; the log
    # alone says so too (``llvm_complaints``), for a reader who has only the log
    run = subprocess.run(
        [sys.executable, str(KERNELS), "--guarded", name],
        env=_env("gfx942", tmp_path),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=900,
        # an abort is one of the two outcomes: it leaves no core file
        preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)),
    )
    log = (tmp_path / f"{name}.log").read_text(errors="replace")
    seen = (run.returncode, log[-3000:], run.stderr[-3000:])
    assert run.returncode != 0 and f"### {name} ok" not in run.stderr, seen
    assert log.startswith(f"### {name}\n"), seen
    said = llvm_complaints(log)
    if run.returncode > 0:
        # LLVM's own words reached the log
        assert any(LET_THROUGH[name] in line for line in said), seen
    else:
        # aborted while it compiled this kernel: no verdict, no assembly, and the
        # bindings' last words in the log
        assert f"### {name} " not in run.stderr, seen
        assert not list((tmp_path / "dump").rglob("*_final_isa.s")), seen
        assert said, seen


@pytest.mark.parametrize(
    "arch,fp8_max", [("gfx942", 224.0), ("gfx950", 448.0), ("gfx1250", 448.0)]
)
def test_the_quantization_maximum_is_the_targets(arch, fp8_max, tmp_path):
    code = "from sgl_amd_mono.common import mx; print('FP8_MAX', mx.FP8_MAX)"
    env = _env(arch, tmp_path)
    env["SGLANG_AMD_MONO_BLOCKS"] = "256"  # gfx1250 sizes its grid from a device
    run = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert f"FP8_MAX {fp8_max}" in run.stdout.splitlines(), run.stderr[-3000:]
