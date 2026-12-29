# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/norm/allreduce_gemma_bf16_mxfp8_h6144/host.py
"""Row ranges of the four-rank reductions. Plain data, no device imports."""

from sgl_amd_mono.common.operators import Rows

MAX_DECODE_ROWS = 1024
_TUNED = "tuned for this model, measurement not recorded"

# rows per workgroup of the BF16-row norm. The peers must all reach the handshake: at most 256 workgroups
NORM_ROWS_PER_GROUP = (
    Rows(1, 256, 1, "256 workgroups"),
    Rows(257, 512, 2, "256 workgroups"),
    Rows(513, 1024, 4, "256 workgroups"),
    Rows(1025, 2048, 8, "256 workgroups"),
)

# (rows per wave, sub-slices, push the second phase) of the streaming reductions
SLOTS_STREAM_FROM = 161
SLOTS_STREAM = (
    Rows(SLOTS_STREAM_FROM, 448, (2, 1, False), _TUNED),
    Rows(449, 832, (4, 2, False), _TUNED),
    Rows(833, MAX_DECODE_ROWS, (4, 2, True), "at most 224 workgroups"),
)
PARTIAL_STREAM_FROM = 225
PARTIAL_STREAM = (
    Rows(PARTIAL_STREAM_FROM, 384, (2, 1, False), _TUNED),
    Rows(385, 640, (4, 2, False), _TUNED),
    Rows(641, MAX_DECODE_ROWS, (4, 2, True), "at most 256 workgroups"),
)

# the MXFP8 output reads registered inputs in one launch, then streams: (path, rows per wave)
TWO_PHASE_FROM = 128
PARTIAL_MXFP8 = (
    Rows(TWO_PHASE_FROM, 256, ("register", 1), _TUNED),
    Rows(257, 384, ("register", 2), _TUNED),
    Rows(385, 512, ("stream", 2), _TUNED),
    Rows(513, 768, ("stream", 3), _TUNED),
    Rows(769, MAX_DECODE_ROWS, ("stream", 4), _TUNED),
)
