# SPDX-License-Identifier: Apache-2.0
"""Selecting a SiTU variant must not return a launcher built for the other math."""

import os

import pytest


@pytest.mark.parametrize("site", ["narrow", "wide"])
def test_situ_launcher_cache(site):
    # Construct host launchers only: no lowering, allocation or GPU dispatch.
    if site == "narrow":
        from sgl_amd_mono.kimi_k3.gfx950 import layer
        from sgl_amd_mono.kimi_k3.gfx950.stages import moe

        builders = (
            lambda **kw: layer.build(layer.K2Build(tokens=8, nblocks=3, **kw)),
            lambda **kw: moe.build(moe.MoeBuild(tokens=8, **kw)),
        )
    else:
        from sgl_amd_mono.kimi_k31 import wide
        from sgl_amd_mono.kimi_k31.gfx950 import dsa_post, layer
        from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm

        m, L = 128, 8
        cfg = layer.LayerCfg(
            *(Gemm(*map(int, t.split(":"))) for t in wide.cfg_rows(m, L))
        )
        builders = (
            lambda **kw: layer.kda_layer(m, cfg, L, wide.NF, **kw)[0],
            lambda **kw: dsa_post.dsa_post(
                m, cfg.oproj, cfg.front, cfg.sdown, wide.NF, **kw
            )[0],
        )

    enabled = os.environ.get(f"SGLANG_AMD_MONO_KIMI_{site.upper()}_SITU_1RCP") == "1"
    for build in builders:
        off, on = build(situ_1rcp=False), build(situ_1rcp=True)
        assert off is not on
        assert build() is (on if enabled else off)
        assert build(situ_1rcp=False) is off
        assert build(situ_1rcp=True) is on
