# SPDX-License-Identifier: Apache-2.0
"""Row ranges of the QKV insert and the draft prefix. Plain data, no device imports."""

from sgl_amd_mono.common.operators import Rows

_TUNED = "tuned for this model, measurement not recorded"

# (16-row tiles, K waves, share tap buffers) of the fused projection, norm, RoPE and page write
QKV_FUSED_LARGE = (
    Rows(289, 384, (2, 3, True), _TUNED),
    Rows(385, 576, (3, 3, True), _TUNED),
    Rows(577, 768, (4, 4, True), _TUNED),
    Rows(769, 960, (5, 4, False), _TUNED),
    Rows(961, 1152, (6, 4, False), _TUNED),
)
