# SPDX-License-Identifier: Apache-2.0
"""The post-attention norm: the residual add and Gemma RMSNorm of a row, ``(x + res)
rstd (1 + w)``.

Numerics: SGLang's ``_gemma_fused_add_rmsnorm_kernel`` bit for bit (``front.
norm_row``, which adds the sum of squares as that kernel does): ``res_out`` is the
rounding of the all-reduced row plus the residual, XN the norm of the sum before its
rounding. A row's sums are its own.

In a dense layer's launch the task also quantizes the row as the FP8 linears read it
(AITER's ``per1x128_quant``, bit for bit): XQ and XS. A MoE layer's launch does that
in a task of its own after this one (``linear.stage_quant``): its router waits for
XRDY, which the quantization would hold back.
"""

import flydsl.compiler as flyc
from flydsl.expr import const_expr

from sgl_amd_mono.common.ops import CM_DEV
from sgl_amd_mono.common.sync import Space

from ..layout import SEAM_TASKS
from ..sync import cta_sync
from .front import stage_norm as norm_of_row


@flyc.jit
def stage_norm(c, t):
    """Row t, once every seam task stored its columns of AR: ``res_out`` and XN, then
    XRDY; in a dense layer's launch also XQ and XS, then XQF."""
    tid, a = c["tid"], c["args"]
    if tid < SEAM_TASKS:
        c["mb"].poll([(c["arf"], t * SEAM_TASKS + tid, 1)])
        c["mb"].acquire(Space.SCRATCH)
    cta_sync()
    rows = {
        "x": c["ar"].value,
        "res": a["res_in"],
        "res_out": a["res_out"],
        "norm_w": a["norm_w"],
    }
    # AR is rows other CTAs of this launch stored
    if const_expr(c["key"].dense):
        norm_of_row(
            c, t, rows, True, c["xn"], c["xrdy"], c["xq"], c["xs"], c["xqf"], CM_DEV
        )
    else:
        norm_of_row(c, t, rows, True, c["xn"], c["xrdy"], x_cm=CM_DEV)
