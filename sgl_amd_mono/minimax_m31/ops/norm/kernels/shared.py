# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/activation/swiglu_oai_mxfp8_i3072/kernel_partitioned.py
"""Device helpers shared by more than one norm kernel."""

import flydsl.expr as fx

from ...common.device import bf16x8, maxnum, minnum, pk_bf16

I = 3072  # output columns per row
SCALE_K1 = I // 256  # AITER scale layout: 256-column blocks per row


def _bf(vals):
    """Round 8 fp32 to bf16 (RNE) and back to fp32."""
    return bf16x8([pk_bf16(vals[2 * i], vals[2 * i + 1]) for i in range(4)])


def _code_off(m, p):
    """Byte of (row, 16-column piece) in the (16, 16) code layout."""
    return (m // 16) * (16 * I) + (p // 4) * 1024 + (p % 4) * 256 + (m % 16) * 16


def _scale_off(m, g):
    """Byte of (row, group) in AITER's shuffled scale layout."""
    return (
        ((((m // 32) * SCALE_K1 + g // 8) * 4 + g % 4) * 16 + m % 16) * 2 + (g % 8) // 4
    ) * 2 + (m % 32) // 16


def _swiglu_bf16_chain(gate, up, alpha, beta, limit):
    g = [minnum(v, limit) for v in gate]
    u = [minnum(maxnum(v, -limit), limit) for v in up]
    t1 = _bf([alpha * v for v in g])
    t2 = _bf([fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp(-v)) for v in t1])
    t3 = _bf([a * b for a, b in zip(g, t2)])
    t4 = _bf([v + beta for v in u])
    return _bf([a * b for a, b in zip(t3, t4)])


def _swiglu_fp32(gate, up, alpha, beta, limit):
    """swiglu_oai_split's form: fp32 math, one bf16 rounding of the result."""
    out = []
    for gv, uv in zip(gate, up):
        g = minnum(gv, limit)
        u = minnum(maxnum(uv, -limit), limit)
        sig = fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp(-(alpha * g)))
        out.append((g * sig) * (u + beta))
    return _bf(out)
