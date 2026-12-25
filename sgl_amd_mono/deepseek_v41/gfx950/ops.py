# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ``peer_bases`` and ``first_task`` adapted from sgl_amd_mono.common.ops and
# sgl_amd_mono.common.plan, themselves adapted from ROCm/ATOM
# (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.
"""DeepSeek-V4.1's own copies of ``sgl_amd_mono.common`` device helpers, changed for its
gfx950 launches only: the LDS-only workgroup barrier, the peer bases as scalar loads
and the power-of-two task wrap."""

import flydsl.expr as fx
from flydsl.expr import rocdl

from sgl_amd_mono.common.ops import sload64
from sgl_amd_mono.common.plan import BLOCKS


def lds_barrier():
    """A workgroup barrier for an LDS hand-off only.

    ``gpu.barrier()`` lowers to a device-scope release/acquire fence around the
    barrier, and the release fence drains the wave's outstanding global stores and
    loads (``s_waitcnt vmcnt(0)``): every ``res_out``/``lin``/``pmix`` store issued
    before the hand-off was waited on there.  The seam's hand-offs inside a CTA are
    LDS only (the cross-CTA ones are tagged mailbox pairs, already uncached); a
    workgroup-scoped fence orders the LDS and nothing else."""
    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="workgroup")
    rocdl.s_barrier()
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="workgroup")


def peer_bases(peers, tp):
    """Load every rank's peer buffer base from the ``peers`` table once, as scalar loads.

    LLVM rematerializes the bases at each push rather than keep them live, and a scalar
    reload waits on the scalar cache only, where a vector reload's ``s_waitcnt vmcnt(0)``
    would also drain every weight load in flight.  The vector form also pulled the
    peers-table load and its wait (and the epoch load) into the K1 token-parallel / K2
    entry block, in front of stamp 32 / stamp 0; the scalar loads sink to the first
    mailbox / wo_b use."""
    return [sload64(fx.Int64(peers) + fx.Int64(8 * p)) for p in range(tp)]


def first_task(bid, base):
    """Return CTA ``bid``'s first task of a stage placed from CTA ``base``."""
    if BLOCKS & (BLOCKS - 1) == 0:
        # A power-of-two grid: the wrap is the low bits.  A signed ``% BLOCKS`` lowers
        # to a multi-instruction sign-correct sequence that every stage loop runs on
        # the scalar pipe; ``base`` is a build-time int at every call site.
        return (bid - (base & (BLOCKS - 1))) & (BLOCKS - 1)
    return (bid - base % BLOCKS + BLOCKS) % BLOCKS
