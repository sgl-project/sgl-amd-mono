# SPDX-License-Identifier: Apache-2.0
"""``precompile.llvm_complaints`` on the lines LLVM wrote for gfx942 kernels: the two
failures FlyDSL 0.5.0 only prints, the one LLVM aborts on, what FlyDSL 0.5.5's MLIR
bindings abort with in place of the first two, and a clean log."""

from sgl_amd_mono.common.precompile import llvm_complaints

PERMLANE = (
    "error: <unknown>:0:0: in function @k void (i64, i64): "
    "llvm.amdgcn.permlane16.swap requires target feature 'permlane16-swap'"
)
LDS = "error: <unknown>:0:0: local memory (79936) exceeds limit (65536) in function 'k'"
ABORT = "LLVM ERROR: Cannot select: intrinsic %llvm.amdgcn.mfma.f32.16x16x32.bf16"
ASSEMBLER = (
    "error: instruction not supported on this GPU (gfx942): v_cvt_scalef32_pk_bf16_fp8"
)
CAPTURED = (
    "python3: /llvm-project/mlir_install/include/mlir/Bindings/Python/IRCore.h:534: "
    "mlir::python::mlir::PyMlirContext::ErrorCapture::~ErrorCapture(): Assertion "
    '`errors.empty() && "unhandled captured errors"\' failed.'
)
# the two FlyDSL up to 0.5.0 lets through, as the message alone (no "error:" before it)
PERMLANE_BARE = "llvm.amdgcn.permlane16.swap requires target feature 'permlane16-swap'"
LDS_BARE = "local memory (79936) exceeds limit (65536) in function 'k'"
CLEAN = (
    "[aiter] import [module_aiter_core] under /aiter/jit/module_aiter_core.so\n"
    "[flydsl.compile] dump 22_final_isa -> /tmp/dump/k/22_final_isa.s\n"
)


def test_a_clean_log_has_no_complaint():
    assert llvm_complaints("") == []
    assert llvm_complaints(CLEAN) == []


def test_each_failure_is_found_with_its_line():
    for line in (PERMLANE, LDS, ABORT, ASSEMBLER, CAPTURED):
        assert llvm_complaints(f"{CLEAN}{line}\n{CLEAN}") == [line]


def test_the_two_llvm_only_prints_are_found_by_their_own_words():
    for line in (PERMLANE_BARE, LDS_BARE):
        assert llvm_complaints(f"{CLEAN}{line}\n{CLEAN}") == [line]
    # their words, not any line that names the instruction or a limit
    assert llvm_complaints("v_permlane16_swap is a gfx950 instruction\n") == []
    assert llvm_complaints("local memory (65536) is within the limit\n") == []


def test_a_python_error_is_not_llvms():
    log = "flydsl.compiler.diagnostics.DSLCompileError: lld invocation failed\n"
    assert llvm_complaints(log) == []
