# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm-project/vllm at ca328e297b (Apache-2.0):
# vllm/models/glm5next/amd/ops/mono/config.py
"""GLM-5.3-Flash monokernel geometry on gfx942 (MI300X): the block-FP8
``zai-org/GLM-5.3-Flash`` as SGLang loads it there, FP8 bytes FNUZ and the block
scales doubled."""

import msgspec

HIDDEN = 4096
# the vocabulary (the vocab-parallel embedding and LM head hold VOCAB / TP rows a rank)
VOCAB = 154880
N_EXPERTS = 288
TOP_K = 8
# the fused shared expert is the last expert slot of the routed tensor
SHARED_EXPERT = N_EXPERTS
MOE_SLOTS = TOP_K + 1
# router candidates per lane: experts lane + 64 i, i < ROUTER_CANDIDATES
ROUTER_CANDIDATES = (N_EXPERTS + 63) // 64
GLOBAL_INTER = 2048
# the dense MLP of layers 0-2 (FP8 with 128 x 128 block scales)
DENSE_INTER = 12288
FP8_BLOCK = 128
ROUTE_SCALE = 2.5
# -log2(e) split in two f32 for the router's score: for a bf16 logit x,
# fma(hi, x, lo * x) is the f64 product -log2(e) * x rounded to f32, the exponent
# AITER's router gives the hardware exp2 (its sigmoid_neg_log2e; the two forms differ
# only below 2^-100, where the score is 1 / 2 either way)
ROUTE_NEG_LOG2E_HI = -1.4426950216293335  # the f32 nearest to -log2(e)
ROUTE_NEG_LOG2E_LO = -1.925963033500011e-08  # the f32 nearest to -log2(e) - hi
SWIGLU_LIMIT = 10.0
EPS = 1e-5
# what a weight block's largest magnitude is quantized to (the layer check makes its
# random block-FP8 weights so; the kernel quantizes no weight). gfx942's FP8 is FNUZ,
# where a byte stands for half its OCP E4M3 value: 224 is the value of the byte OCP
# reads as 448 (SGLang's ``fp8_max`` on gfx942). FNUZ's own largest value is 240
# (``common.ops.FNUZ_MAX``), which the activations go by (``ACT_MAX``).
FP8_MAX = 224.0
# K values that share one scale where the launch quantizes an activation to FP8 (the
# FFN input row, an expert's mid): four K 32 FP8 MFMAs sum one block
ACT_BLOCK = 128
# SGLang's FP8 activation quantization on gfx942 (AITER's per_1x128, its continuous
# f32 scale): a block's scale is its largest magnitude, at least ACT_FLOOR, times
# f32(1 / ACT_MAX). ACT_MAX is FNUZ's largest value: the kernel reads it as
# ``common.ops.FNUZ_MAX``, the layer check by this name
ACT_MAX = 240.0
ACT_FLOOR = 1e-10
# a divisor above DIV_BIG has a reciprocal below the smallest normal f32, which the
# reciprocal instruction returns as 0: the kernels' division scales such a divisor and
# its dividend by DIV_DOWN first (powers of two: the quotient is the same). The mHC
# gates' division gives 0 for such a divisor instead, as SGLang's mHC kernels do
DIV_BIG = 2.0**126
DIV_DOWN = 2.0**-32
HC_MULT = 4
HC_EPS = 1e-6
HC_POST_MULT = 2.0
SINKHORN_ITERS = 20
# KDA linear attention
KDA_HEADS = 64
KDA_DIM = 128
KDA_PROJ = KDA_HEADS * KDA_DIM
# the CTAs a verify step's state update of a (request, head) is shared out over in
# the launches the server builds (``FlashBuild.kda_parts``; 1: one CTA a head)
KDA_PARTS = 4
KDA_LOWER_BOUND = -5.0
L2_EPS = 1e-6
O_NORM_EPS = 1e-5
# sparse (DSA) attention has no launch on gfx942; the step's row table still counts
# its kpool pools (KPOOL tokens each), as the shared spec lays it out
KPOOL = 4
# the TP size the launches are built for (``admission.TP_SIZES``)
TP_SIZES = (4,)


class FlashShard(msgspec.Struct, frozen=True):
    """One TP rank's share of the dense MLP's intermediate width, of the vocabulary
    and of the KDA heads and their projections: 1/TP of each."""

    tp: int

    def __post_init__(self) -> None:
        if self.tp not in TP_SIZES:
            raise ValueError(
                f"GLM-5.3-Flash tensor parallel size must be one of {TP_SIZES}"
            )

    @property
    def dense_inter(self) -> int:
        return DENSE_INTER // self.tp

    @property
    def vocab(self) -> int:
        return VOCAB // self.tp

    @property
    def kda_heads(self) -> int:
        return KDA_HEADS // self.tp

    @property
    def kda_proj(self) -> int:
        return KDA_PROJ // self.tp

    @property
    def kda_in_rows(self) -> int:
        """Rows of this rank's merged q|k|v|beta|f_a|g_a projection."""
        return 3 * self.kda_proj + self.kda_heads + 2 * KDA_DIM
