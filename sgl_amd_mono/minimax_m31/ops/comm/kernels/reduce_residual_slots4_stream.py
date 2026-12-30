# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/norm/gemma_add_rmsnorm_h6144/allreduce_add_rmsnorm/slots4_ar_add_rmsnorm_mxfp8_stream.py
"""Peer-buffer layout and synchronization for the streamed INT8 reduction."""

from ...common.h6144_layout import H
from .reduce_residual_common import LINE, WORLD

ROWB = H * 2
SLOTS = 4


def stream_layout(max_rows):
    """(RED flag word, reduced-row offset, staging offset, bytes) of a buffer for max_rows."""
    red_off = 2 * max_rows * LINE * 4
    stg_off = red_off + (max_rows // WORLD) * ROWB
    return max_rows * LINE, red_off, stg_off, stg_off + max_rows * ROWB


MAX_ROWS = 4096  # rows < MAX_ROWS
RED, RED_OFF, STG_OFF, _STREAM_BASE_BYTES = stream_layout(MAX_ROWS)
RED2_OFF = _STREAM_BASE_BYTES
STREAM_BUF_BYTES = RED2_OFF + MAX_ROWS * ROWB
