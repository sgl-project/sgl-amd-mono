# SPDX-License-Identifier: Apache-2.0
"""Stages of a launch around ``fp8``'s linears: a row quantized once for every task
that multiplies it, and the wait for rows another stage announces.

Also how the launches built in this directory's ``stages`` lay their scratch out
(``scratch_layout``, ``scratch_regions``). A launch's mailbox pairs carry the tag
``epoch + 1``; the host raises the epoch (the guard block's word 0) once a step, not
before every launch. What tells the launches of one step apart is the ``salt`` each
takes: the scratch holds ``SALTS`` copies of the mailbox regions, and a launch uses
copy ``salt``. The host's part:

- the epoch goes up before a step's first launch, and never down;
- the launches of a step that share a scratch have different salts in ``0 ..
  SALTS - 1`` (a layer's index: a model of more layers needs more copies), and run
  one after the other.

Then a pair a launch waits for never holds its tag from before the launch: only the
launches with its salt write that copy, the last of them ran in an earlier step, and
so stored the tag of a smaller epoch. (The tags repeat after 2^32 steps, as they did
after 2^32 launches when every launch had an epoch of its own.) The data regions are
not copied: a stage reads them only once the pair that announces them is the
launch's.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr

from sgl_amd_mono.common.ops import CM_DEV, fresh
from sgl_amd_mono.common.plan import THREADS, kernel_sources, pair_layout
from sgl_amd_mono.common.sync import Space, sreg

from ..fp8 import (
    BLOCK,
    quant_row,
    row_words,
)
from ..sync import cta_sync, flag_after_stores

SOURCES = kernel_sources(__name__)

SALTS = 64  # launches of a step that may share a scratch: a layer each; a power of 2
assert SALTS & (SALTS - 1) == 0


def flag_block(flags) -> int:
    """Bytes of one copy of the mailbox regions ``flags`` = [(name, pairs)]."""
    ends = [o + n for o, n in pair_layout(flags, align=256).values()]
    return -(-max(ends) // 256) * 256


def scratch_layout(flags, data) -> dict[str, tuple[int, int]]:
    """A launch's scratch regions, name -> (byte offset, bytes): the mailbox regions
    ``flags`` = [(name, pairs)] as a block the scratch holds ``SALTS`` copies of (the
    offsets are those in copy 0), then the data regions ``data`` = [(name, bytes)]."""
    out = pair_layout(flags, align=256)
    off = SALTS * flag_block(flags)
    for name, nbytes in data:
        out[name] = (off, nbytes)
        off += -(-nbytes // 256) * 256
    return out


def scratch_bytes(layout) -> int:
    return -(-max(o + n for o, n in layout.values()) // 256) * 256


def scratch_regions(scratch, salt, layout, flags):
    """name -> ``Addr`` of the regions of ``scratch_layout``: the mailbox regions in
    copy ``salt`` of their block (``salt`` mod ``SALTS``: a salt out of range reaches
    no other region)."""
    names = {name for name, _ in flags}
    lift = (fx.Int64(salt) & fx.Int64(SALTS - 1)) * fx.Int64(flag_block(flags))
    return {
        name: sreg(scratch + lift if name in names else scratch, off, name)
        for name, (off, _) in layout.items()
    }


def stage_tid(c):
    """The thread's index through an opaque move, for a stage to derive its lane math
    from: what LLVM could compute from the index itself it hoists to the kernel's
    start, and the registers of every stage's addresses stay live through all of
    them."""
    return fresh(c["tid"]) & (THREADS - 1)


@flyc.jit
def wait_rows(c, flags):
    """Every row's pair of the mailbox region ``flags`` (thread ``t`` polls row ``t``),
    then the workgroup's barrier: what the flags announce is there for every thread."""
    if c["tid"] < c["S"]:
        c["mb"].poll([(flags, c["tid"], 1)])
        c["mb"].acquire(Space.SCRATCH)
    cta_sync()


@flyc.jit
def stage_quant(c, r, k, x, xf, xq, xs, xqf, cm=CM_DEV):
    """Row ``r`` of the bf16 rows ``[S, k]`` at the address ``x`` (announced by pair
    ``r`` of ``xf``, or there before the launch: ``xf`` None, ``cm`` 0): its FP8 bytes
    and block scales (``fp8.quant_row``) -> XQ ``[S, k]`` bytes and XS ``[S, k / 128]``
    f32 in the scratch, then XQF[r]."""
    tid = stage_tid(c)
    if const_expr(xf is not None):
        if tid == 0:
            c["mb"].poll([(xf, r, 1)])
            c["mb"].acquire(Space.SCRATCH)
        cta_sync()
    at = fx.Int64(r)
    src = row_words(x + at * fx.Int64(2 * k), k, cm)
    quant_row(
        tid,
        k,
        src,
        xq.value + at * fx.Int64(k),
        xs.value + at * fx.Int64(4 * (k // BLOCK)),
    )
    flag_after_stores(c, xqf, r, tid == 0)
