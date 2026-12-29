# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/attention/mxfp8_qkv_norm_rope_nvfp4_insert_n2560_k6144_rot64_p128/quant.py
"""Exact NVFP4 quantization with scale reciprocals staged in LDS during the GEMM.

Entries 0-255 contain the same correctly rounded 1/(gs * decode_e4m3(byte)) as the standalone insert's quantizer
(``_quant4`` in ``qkv_nvfp4.py``);
zero scale encodings contain zero. Entry 256 contains the same correctly rounded 1/gs.
No arithmetic, rounding or quantization threshold changes: only its scheduling and storage change.
"""

import flydsl.expr as fx

from ...common.device import _f32, maxnum, minnum
from .qkv_nvfp4 import F448, RCP6, _e2m1x2, _e4m3_byte, _xmax


def _quant4_table(xs, table):
    """``_quant4``'s four codes and group scale, using the current call's exact reciprocal table."""
    a = [fx.math.absf(x) for x in xs]
    m = maxnum(maxnum(a[0], a[1]), maxnum(a[2], a[3]))
    m = _xmax(_xmax(m, 1), 2)
    inv_gs = fx.Int32(table[256]).bitcast(fx.Float32)
    sf = minnum((m * _f32(RCP6)) * inv_gs, _f32(F448))
    byte = _e4m3_byte(sf)
    quant = fx.Int32(table[byte]).bitcast(fx.Float32)
    y = [x * quant for x in xs]
    return _e2m1x2(y[2], y[3], _e2m1x2(y[0], y[1], fx.Int32(0), 0), 1), byte
