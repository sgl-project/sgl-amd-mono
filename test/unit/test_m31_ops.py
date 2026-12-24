# SPDX-License-Identifier: Apache-2.0
"""The standalone TP4 operators must resolve without running device code."""

import pytest

import sgl_amd_mono
from sgl_amd_mono.minimax_m31.ops import routes


def test_gfx950_registration():
    registry = pytest.importorskip("sglang.kernels.plugin_kernels.amd.ops")
    sgl_amd_mono.register_specs()
    # Multiple worker initializers may load the same plugin.
    sgl_amd_mono.register_specs()
    assert routes.API_VERSION == registry.OP_API_VERSION
    for name in routes.OPS:
        assert registry.op_registered(name)
        assert registry.find_op(name, isa="gfx942")[0] is None
        target, reason = registry.find_op(name, isa="gfx950")
        assert target is not None, reason
        assert not reason
    pack = registry.require_op(
        "attention.minimax_m31.nvfp4.pack_nvfp4_prefill", isa="gfx950"
    )
    assert callable(pack)
    gemm = registry.require_op("gemm.minimax_m31.mxfp8", isa="gfx950")
    assert callable(gemm.mxfp8_gemm_shuffled)
