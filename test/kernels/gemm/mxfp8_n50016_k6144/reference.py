# SPDX-License-Identifier: Apache-2.0
"""Reference for the MiniMax M3.1 MXFP8 lm_head shard GEMM (N=50016, K=6144)."""

from ..mxfp8.reference import linear, quantize

N = 50016
K = 6144


def reference_mxfp8_gemm_n50016_k6144(x, w):
    return linear(x, *quantize(w))
