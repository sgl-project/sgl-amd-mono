# SPDX-License-Identifier: Apache-2.0
# ruff: noqa
# fmt: off
"""Zero the LDS of every CU, once, before a process's first step launch.

LDS is not cleared between dispatches, nor between processes. The step's CTA-local signals (moe._hbar's arrival words, UNI_TAG, DNU_SHT,
attention's hpp word, the helpers' words past HWOFF, ..) are LDS words that hold a tag of (step epoch, layer, site) once posted, and a
wait passes when its word equals the tag. Inside a process no tag comes twice, but the epoch starts at 0 in every process: a process that
dies inside its first launch (a page fault, a kill) leaves exactly the tags the next process's first launch waits for. Seen at 48 rows: the
helper team's barrier (moe._hbar) passed on the dead process's words, the team read a stale queue unit and split, and the launch never
ended; the kill of that process left the same words for the next one.

One launch of the step's own shape (CTAS CTAs of 16 waves, clusters of CL) with a CU's whole LDS each. The CTAs wait (bounded) until all
are in, so no CU runs two of them and none is missed; the host reads the count back."""
from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Int64

from sgl_amd_mono.common.plan import kernel_sources
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import device as hx
from sgl_amd_mono.deepseek_v41.gfx1250.kernels import dims as D
from sgl_amd_mono.deepseek_v41.gfx1250.kernels.lds_map import LDS_CAP

SOURCES = kernel_sources(__name__)  # the plugin's cache key of every launcher built here

I32, I64 = fx.Int32, fx.Int64
THREADS = 512
WAIT_TICKS = 100_000_000   # 1 s of the 100 MHz steady counter: a device that cannot hold every CTA ends the launch, the count tells


def build():
    """The launcher. words: int32 [2], zeroed: the CTAs that came in, the CTAs that saw all D.CTAS in."""
    keyed = (SOURCES, LDS_CAP)
    assert LDS_CAP % (THREADS * 16) == 0

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def body(words: Int64):
        _ = keyed
        t = hx.opaque_v(fx.thread_idx.x)
        zero = fx.Vector.from_elements([I32(0)] * 4, I32)
        for k in range_constexpr(LDS_CAP // (THREADS * 16)):
            hx.lstore(hx.lds_base() + (t + I32(k * THREADS)) * 16, zero, align=16)
        gpu.barrier()
        if t == 0:
            hx.atomic_add(words, I32(1))
            t0 = hx.clock()
            seen = hx.gload(words, I32, scope="agent")
            while (seen < I32(D.CTAS)) & (hx.clock() - t0 < I64(WAIT_TICKS)):
                hx.s_sleep(1)
                seen = hx.gload(words, I32, scope="agent")
            if seen >= I32(D.CTAS):
                hx.atomic_add(words + I64(4), I32(1))
        gpu.barrier()

    @flyc.jit
    def launch(words: Int64, stream: fx.Stream = fx.Stream(None)):
        _ = keyed
        body(words).launch(grid=(D.CTAS,), block=(THREADS,), smem=LDS_CAP, cluster=(D.CL, 1, 1), stream=stream)

    return launch
