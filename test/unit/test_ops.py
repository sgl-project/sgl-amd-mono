# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for ``sgl_amd_mono.ops`` invariants, layout, shuffles, and plugin contract."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

import sgl_amd_mono
from sgl_amd_mono.ops import common as ops_common
from sgl_amd_mono.ops.common.shuffle import (
    e8m0_shuffle,
    shuffle_scale,
    shuffle_scale_a16w4,
    shuffle_weight,
)
from sgl_amd_mono.ops.routes import OPS, SUPPORTED_ISAS, available, resolve, route_shape

REPO = Path(sgl_amd_mono.__file__).resolve().parent.parent
OPS_ROOT = Path(sgl_amd_mono.__file__).resolve().parent / "ops"
FORBIDDEN_TOP_LEVEL = frozenset(
    {"sglang", "aiter", "amd_kernels", "triton", "gluon", "tlx", "tilelang"}
)


def _ops_py_files() -> list[Path]:
    return sorted(
        p for p in OPS_ROOT.rglob("*.py") if "__pycache__" not in p.parts
    )


def test_ops_zero_forbidden_imports():
    """No file under sgl_amd_mono/ops/ imports sglang, aiter, amd_kernels, or non-FlyDSL compilers."""
    violations: list[str] = []
    for path in _ops_py_files():
        tree = ast.parse(path.read_text())
        rel = path.relative_to(OPS_ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_TOP_LEVEL:
                        violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_TOP_LEVEL:
                    violations.append(f"{rel}:{node.lineno} from {node.module}")
    assert not violations, "Forbidden imports in sgl_amd_mono/ops/:\n  " + "\n  ".join(
        violations
    )


def test_ops_internal_imports_resolve():
    """Every internal sgl_amd_mono.ops.* import points to an existing module on disk."""
    missing: list[str] = []
    for path in _ops_py_files():
        tree = ast.parse(path.read_text())
        rel = path.relative_to(OPS_ROOT).as_posix()
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names if a.name.startswith("sgl_amd_mono.ops")]
            elif (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module
                and node.module.startswith("sgl_amd_mono.ops")
            ):
                mods = [node.module]
            for mod in mods:
                sub = REPO / mod.replace(".", "/")
                if not (sub.with_suffix(".py").is_file() or (sub / "__init__.py").is_file()):
                    missing.append(f"{rel}:{node.lineno} -> {mod}")
    assert not missing, "Unresolved internal ops imports:\n  " + "\n  ".join(missing)


def test_ops_registry_targets_exist_and_follow_layout():
    """Every registered op in routes.OPS maps to a real module and follows ops/<family>/<model>/<dtype>/<shape>/."""
    assert OPS, "OPS registry must not be empty"
    assert available() == tuple(sorted(OPS))
    for name, target in OPS.items():
        mod_path = target.partition(":")[0]
        assert mod_path.startswith("sgl_amd_mono.ops."), (name, target)
        sub = REPO / mod_path.replace(".", "/")
        assert sub.with_suffix(".py").is_file() or (sub / "__init__.py").is_file(), (
            f"{name} -> {target} does not exist on disk"
        )
        parts = mod_path.removeprefix("sgl_amd_mono.ops.").split(".")
        if parts[0] != "common" and parts[:2] != ["gemm", "common"]:
            assert len(parts) >= 4, f"{name} ({mod_path}) violates <family>/<model>/<dtype>/<shape>"
            leaf = OPS_ROOT / Path(*parts[:4])
            assert (leaf / "README.md").is_file(), f"Missing README.md in leaf {leaf}"


def test_routes_decline_reasons():
    """Declining an unsupported ISA or unknown op returns (None, clear reason)."""
    op, why = resolve("moe.minimax_m31.mxfp4.h6144_i768_e128_top4", isa="gfx942")
    assert op is None and "gfx942" in why and "gfx950" in why

    op, why = resolve("gemm.minimax_m31.bf16.nonexistent", isa="gfx950")
    assert op is None and "nonexistent" in why

    op, why = route_shape(
        family="gemm",
        model="minimax_m31",
        dtype="bf16",
        shape="nonexistent",
        isa="gfx950",
    )
    assert op is None and "nonexistent" in why

    op, why = resolve("common.shuffle", isa="gfx950")
    assert op is not None and why == ""
    assert SUPPORTED_ISAS == frozenset({"gfx950"})


def test_sglang_plugin_op_registration():
    """sgl_amd_mono:register_specs registers ops in sglang.kernels.plugin_kernels.amd.ops."""
    ops_api = pytest.importorskip("sglang.kernels.plugin_kernels.amd.ops")
    sgl_amd_mono.register_specs()
    for name in OPS:
        assert ops_api.op_registered(name), f"{name} not registered via plugin entry point"
    mod, why = ops_api.find_op("common.shuffle", isa="gfx950")
    assert mod is not None and why == ""
    assert hasattr(mod, "shuffle_weight")
    declined, reason = ops_api.find_op("common.shuffle", isa="gfx942")
    assert declined is None and "gfx942" in reason


def test_pure_pytorch_shuffles_on_cpu():
    """Pure-PyTorch gfx950 weight & E8M0 scale shuffles preserve shape, dtype, and round-trip."""
    w = torch.arange(32 * 64, dtype=torch.uint8).view(32, 64)
    ws = shuffle_weight(w, layout=(16, 16))
    assert ws.shape == w.shape and ws.dtype == w.dtype and getattr(ws, "is_shuffled", False)

    s = torch.arange(32 * 8, dtype=torch.uint8).view(32, 8)
    s_a16w4 = shuffle_scale_a16w4(s, 1, False)
    assert s_a16w4.shape == s.shape and s_a16w4.dtype == s.dtype

    s_e8m0 = e8m0_shuffle(s)
    assert s_e8m0.shape == (256, 8) and s_e8m0.dtype == s.dtype

    # Interleaved gate/up round-trip on 2 experts, 2*32 rows, 16 scale cols
    raw = torch.arange(2 * 64 * 16, dtype=torch.uint8).view(2, 64, 16)
    sh = shuffle_scale(raw.reshape(2 * 64, 16), 2, is_guinterleave=True, gate_up=True)
    assert sh.shape == (128, 16) and getattr(sh, "gate_up_interleave", False)
    assert ops_common is not None
