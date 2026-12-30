# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The LLVM compile-option knobs of the gfx1250 step kernel (plan/width_plan.py draft_noah, target_noah):

- draft_noah / target_noah compile the draft / target launch with LLVM's amdgpu-anti-hints off (FlyDSL 0.5.5's
  LLVM turns them on, and the 256-VGPR step then spills more);
- both are on at TP8, and draft_noah at TP4 (TP_DEFAULTS); each is absent from every build's key when off, keyed once when
  set, and changes only the launch it names; off, the launch's LLVM options are the parent's."""

import pytest

pytest.importorskip("flydsl")

from sgl_amd_mono.deepseek_v41.gfx1250 import config as C  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250 import runner as RN  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import dims as D  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import step as ST  # noqa: E402
from sgl_amd_mono.deepseek_v41.gfx1250.plan import width_plan as WP  # noqa: E402

TR = 6
KNOBS = ("draft_noah", "target_noah")
# the step launch's LLVM options at the parent commit, both parts
PARENT_OPTS = {
    "unroll-threshold": 300,
    "amdgpu-enable-delay-alu": False,
    "amdgpu-enable-vopd": False,
}


def _keys(tr=TR, tp=4, over=None):
    return {
        part: WP.resolve(tr, tr // 6 * 5, part=part, env={}, tp=tp, over=over).key()
        for part in ("target", "draft")
    }


def test_per_tp_defaults():
    for part in ("target", "draft"):
        p4 = WP.resolve(TR, 5, part=part, env={}, tp=4)
        p8 = WP.resolve(TR, 5, part=part, env={}, tp=8)
        assert p4.draft_noah and not p4.target_noah
        assert p8.draft_noah and p8.target_noah
    assert "unroll_amdgpu" not in WP.KNOB
    for k in _keys(tp=4).values():
        assert set(dict(k)) & set(KNOBS) == {"draft_noah"}
    for k in _keys(tp=8).values():
        assert {"draft_noah", "target_noah"} <= set(dict(k))


@pytest.mark.parametrize("tr", WP.SERVED)
@pytest.mark.parametrize("name", KNOBS)
def test_set_is_keyed_once_at_every_width(tr, name):
    off, on = (_keys(tr, over=dict.fromkeys(KNOBS, False) | {name: v}) for v in (0, 1))
    for part in ("target", "draft"):
        k0, k1 = list(off[part]), list(on[part])
        assert (name, True) in k1
        k1.remove((name, True))
        assert k1 == k0


def _opts(monkeypatch, part, **knobs):
    monkeypatch.setitem(WP.TP_DEFAULTS, D.TP, {k: True for k in knobs})
    launch, _ = ST.build(C.ROWS_PER_REQ, 0, part=part, sources=ST.SOURCES, NL=C.NL, ndr=C.NDR,
                         trd=C.SPEC_TOKENS, kv_rec="fp8", index_fp4=True)  # fmt: skip
    return dict(launch.compile_hints["llvm_options"])


@pytest.mark.parametrize("part", ["target", "draft"])
def test_llvm_options_off_are_the_parents(monkeypatch, part):
    assert _opts(monkeypatch, part) == PARENT_OPTS


def test_anti_hints_off_only_in_the_named_launch(monkeypatch):
    noah = dict(PARENT_OPTS, **{"amdgpu-anti-hints": False})
    assert _opts(monkeypatch, "draft", draft_noah=1) == noah
    assert _opts(monkeypatch, "target", draft_noah=1) == PARENT_OPTS
    assert _opts(monkeypatch, "target", target_noah=1) == noah
    assert _opts(monkeypatch, "draft", target_noah=1) == PARENT_OPTS
    both = {"draft_noah": 1, "target_noah": 1}
    assert _opts(monkeypatch, "target", **both) == noah
    assert _opts(monkeypatch, "draft", **both) == noah


def test_the_options_are_llvm_options_of_this_flydsl():
    """The knobs must not be dropped the way "unroll-threshold" is: the option they set is a registered cl::opt
    (set, then restored)."""
    from flydsl._mlir._mlir_libs import _mlirDialectsFly as F

    old = F.set_llvm_option_bool("amdgpu-anti-hints", False)
    F.set_llvm_option_bool("amdgpu-anti-hints", old)


def test_build_log_text():
    p = dict(WP.params_from(tp=4), draft_noah=False)
    assert RN.llvm_knobs_text(p) == ""
    assert (
        RN.llvm_knobs_text(WP.params_from(tp=4))
        == ", LLVM anti-hints off for the draft"
    )
    assert (
        RN.llvm_knobs_text(WP.params_from(tp=8))
        == ", LLVM anti-hints off for the draft and target"
    )
    assert (
        RN.llvm_knobs_text(dict(p, draft_noah=True))
        == ", LLVM anti-hints off for the draft"
    )
    assert (
        RN.llvm_knobs_text(dict(p, draft_noah=True, target_noah=True))
        == ", LLVM anti-hints off for the draft and target"
    )


def test_draft_spill_with_the_knob(monkeypatch):
    """Compile-only: the draft at 6 rows keeps its VGPRs with anti-hints off, draft_noah (at most
    4 VGPR spills and 32 B of scratch a lane)."""
    from sgl_amd_mono.deepseek_v41.gfx1250 import device_query as Q
    from sgl_amd_mono.deepseek_v41.gfx1250.code_objects import launcher_code_objects

    monkeypatch.setenv("COMPILE_ONLY", "1")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", C.ARCH)
    monkeypatch.setitem(WP.TP_DEFAULTS, D.TP, dict(draft_noah=True))
    launch, _ = ST.build(C.ROWS_PER_REQ, 0, part="draft", sources=ST.SOURCES, NL=C.NL, ndr=C.NDR,
                         trd=C.SPEC_TOKENS, kv_rec="fp8", index_fp4=True)  # fmt: skip
    launch(0, 0, 0, 0, 0, 1.0, 0, 0, 0, C.NL, 0)
    (elf,) = launcher_code_objects(launch)
    assert Q.code_object_target(elf) == (C.ARCH, 32)
    assert Q.scratch_bytes(elf) <= 32, (D.TP, Q.scratch_bytes(elf))
    assert Q._note_uint(elf, b".vgpr_spill_count", optional=True) <= 4
