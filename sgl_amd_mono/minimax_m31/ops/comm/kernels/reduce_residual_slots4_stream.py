# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/norm/gemma_add_rmsnorm_h6144/allreduce_add_rmsnorm/slots4_ar_add_rmsnorm_mxfp8_stream.py
"""Peer-buffer layout and synchronization for the streamed INT8 reduction."""

import flydsl.compiler as flyc
import flydsl.expr as fx

from ...common.h6144_layout import H
from .reduce_residual_common import LINE, WORLD, _spin
from .shared import _flag_store, sel4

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


@flyc.jit
def publish_stream(b0, b1, b2, b3, me, b, e, reducer):
    lane = fx.thread_idx.x
    if reducer & (lane < WORLD - 1):
        p = (me + 1 + lane) % WORLD
        _flag_store(sel4(p, b0, b1, b2, b3) + fx.Int64((RED + b * LINE) * 4), e)


@flyc.jit
def wait_reduced_stream(mine, b, e):
    if fx.thread_idx.x == 0:
        _spin(mine, mine + fx.Int64((RED + b * LINE) * 4), e)
    fx.gpu.barrier()
