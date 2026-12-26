# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm-project/vllm#60731 at 5f0a1dd04d (Apache-2.0):
# vllm/models/deepseek_v41/amd/mono/common/gfx942.py
"""What the GLM-5.3 kernel needs on gfx942 (MI300X, MI325X) beyond ``common.ops``.

``common.ops`` has the gfx942 form of the gfx950 instructions the target lacks, and
the kernel of this directory takes them from there: the K 32 bf16 product as two K 16
MFMAs (``mfma_bf16``), the K 128 FP8 x FP8 product as four K 32 ones
(``mfma_fp8_k128``), the lane reductions without a lane swap (``xred``), FP8 bytes to
bf16 (``fp8_to_bf16x8``) and the FP8 conversions (``fp8_pack4``, ``fp8_roundtrip``).
This module holds the three things only this kernel does, and reads only FlyDSL and
``common.ops``.

FP8 on gfx942 is FNUZ: the same bit patterns as OCP e4m3 stand for half the OCP
value, and 0x80 is NaN instead of -0. The FP8 instructions of gfx942 read and write
the bytes that way. The kernel quantizes with an FP8 maximum of 224 there
(``config.FP8_MAX``), which gives the same bit patterns as OCP quantization with 448
and a scale twice as large. The conversion to FP8 does not saturate on gfx942: a
value that rounds past FNUZ's largest (248 and up, and the infinities) is stored as
0x80, FNUZ's NaN (test/kernels/test_glm53_gfx942_isa.py prints the bytes). The
quantizers clamp to ``config.FP8_MAX`` before they convert; an MLA cache row, which
is converted without a scale, goes through ``fp8_saturate`` first.
"""

import flydsl.expr as fx
from flydsl.expr import math as fmath
from flydsl.expr import rocdl
from flydsl.expr.typing import T

from sgl_amd_mono.common.ops import FNUZ_MAX, xshfl

# the largest finite f32
F32_MAX = 3.4028234663852886e38


def head_sums(halves, lane):
    """Each row's indexer score from its two head halves' lane partials (``halves``:
    one or two rows of [h0, h1]; ``lane``: the lane index): a half sums its four lane
    rows as (r0 + r1) + (r2 + r3), then the row's score is h0 + h1, as two butterflies
    a half would. Lanes 0-31 hold the first row's score, lanes 32-63 the second's (the
    first's again when there is one row).

    gfx950 does this with three ``v_permlane*_swap``. Here a lane adds the value of
    lane ^ 16 or lane ^ 32 (a shuffle) to its own, and keeps the sum of the half or
    the row its lane row stands for. Where gfx950's lane holds x + y this one holds
    x + y or y + x, the same bits."""
    odd_row = (lane & 16) != 0
    # lane rows: h0 (0 + 1), h1 (0 + 1), h0 (2 + 3), h1 (2 + 3)
    ts = [odd_row.select(h1 + xshfl(h1, 16), h0 + xshfl(h0, 16)) for h0, h1 in halves]
    # lane rows: h0, h1 of the first row, then of the second
    u = ts[0] + xshfl(ts[0], 32)
    if len(halves) > 1:
        u = (lane >= 32).select(ts[-1] + xshfl(ts[-1], 32), u)
    return u + xshfl(u, 16)


def fp8_saturate(v):
    """``v``, a finite value past the FNUZ range held at the largest FNUZ value of its
    sign, so that its byte is +-240 and not the NaN byte. An infinity and a NaN stay
    what they are: the conversion stores the NaN byte for both. These are the bytes
    SGLang's FP8 MLA cache writer stores on gfx942 for a bf16 value, cast without a
    scale (``set_mla_kv_buffer_triton_fp8_quant``;
    test/kernels/test_glm53_gfx942_isa.py compares every bf16 value).
    ``common.ops.fnuz_saturate`` is the other convention, which holds an infinity too:
    the one ahead of a quantization, not of this cast."""
    size = fmath.absf(v)
    past = (size > FNUZ_MAX) & (size <= F32_MAX)  # false for an infinity and a NaN
    edge = (v > 0.0).select(fx.Float32(FNUZ_MAX), fx.Float32(-FNUZ_MAX))
    return past.select(edge, v)


def fp8_pack2(a, b):
    """Two f32 (already in range) -> their two FNUZ bytes in the low half of a dword,
    a low, rounded to nearest even; the high half is zero (``common.ops.fp8_pack4``
    packs four)."""
    return fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, a, b, fx.Int32(0), False)) & 0xFFFF
