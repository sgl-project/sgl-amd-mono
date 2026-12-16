# SPDX-License-Identifier: Apache-2.0
"""Kimi's bounded one-reciprocal SiTUv2 (ROCm/aiter#9390)."""

import flydsl.expr as fx

from sgl_amd_mono.common.ops import hw_exp2, hw_rcp
from sgl_amd_mono.kimi_k3.gfx950.stages.dims import BETA, LBETA, LOG2E


def situ_1rcp(g, u):
    # Kimi's spec fixes beta = 4 and linear_beta = 25. For these betas all
    # three exponentials are <= 1, so the reciprocal input is in [1, 8].
    ag = abs(g)
    tg = hw_exp2(ag * fx.Float32(-2.0 * LOG2E / BETA))
    tu = hw_exp2(abs(u) * fx.Float32(-2.0 * LOG2E / LBETA))
    eg = hw_exp2(ag * fx.Float32(-LOG2E))
    one = fx.Float32(1.0)
    r = hw_rcp((one + tg) * (one + tu) * (one + eg))
    # Scale the negative-gate sigmoid numerator first (e.g. g=-87).
    sn = (g >= fx.Float32(0.0)).select(one, eg)
    mag = (fx.Float32(BETA * LBETA) * sn) * (one - tg) * (one - tu) * r
    sign = (g.bitcast(fx.Int32) ^ u.bitcast(fx.Int32)) & fx.Int32(-2147483648)
    return (mag.bitcast(fx.Int32) ^ sign).bitcast(fx.Float32)
