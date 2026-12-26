# SPDX-License-Identifier: Apache-2.0
"""One-wave test kernels around what GLM-5.3's gfx942 kernel has beyond ``common.ops``
(``sgl_amd_mono/glm53/gfx942/isa.py``): each stores what a helper returns for the
inputs a lane loads, and nothing else. ``test_glm53_gfx942_isa.py`` runs them on one
gfx942 GPU and compares with torch on the CPU. Building them needs no GPU. The
helpers the kernel takes from ``common.ops`` have theirs in ``common/gfx942_kernels.py``.

Buffers are int32 words; a kernel argument is a tensor's address.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr.typing import Int64, T

from sgl_amd_mono.common.ops import rsrc
from sgl_amd_mono.common.plan import kernel_sources
from sgl_amd_mono.glm53.gfx942 import isa

SOURCES = kernel_sources(isa.__name__)
# words a probe of the conversion kernel writes: pack2, pack2 of the saturated values
CONV_WORDS = 2


def _ld(ptr, i, n=1):
    v = bo.buffer_load(rsrc(ptr), i, vec_width=n, dtype=T.i32)
    return fx.Int32(v) if n == 1 else fx.Vector(v)


def _st(v, ptr, i):
    bo.buffer_store(v, rsrc(ptr), i)


def _conv_probe(i, f, out):
    """One probe's stores (plain Python at trace time)."""
    v = _ld(f, 2 * i, 2).bitcast(fx.Float32)
    o = CONV_WORDS * i
    _st(isa.fp8_pack2(v[0], v[1]), out, o)
    _st(isa.fp8_pack2(isa.fp8_saturate(v[0]), isa.fp8_saturate(v[1])), out, o + 1)


def _head_lane(lane, v, out, rows):
    halves = [
        [_ld(v, (2 * r + h) * 64 + lane).bitcast(fx.Float32) for h in range(2)]
        for r in range(rows)
    ]
    _st(isa.head_sums(halves, lane).bitcast(fx.Int32), out, lane)


def build_head_sums(rows: int):
    """``isa.head_sums`` of one or two rows: ``v`` holds a lane's partial of row r's
    head half h at word (2 r + h) 64 + lane; ``out``: a lane's score."""
    keyed = SOURCES

    @flyc.kernel(
        name=f"test_glm53_gfx942_head_sums_{rows}", known_block_size=[64, 1, 1]
    )
    def kern(v: Int64, out: Int64):
        _ = keyed
        _head_lane(fx.thread_idx.x, v, out, rows)

    @flyc.jit
    def launch(v: Int64, out: Int64):
        kern(v, out).launch(grid=(1,), block=(64,))

    return launch


def build_conv(blocks: int):
    """The FP8 conversions, a probe a lane: ``f`` holds 2 f32 a probe, ``out``
    ``CONV_WORDS`` words a probe."""
    keyed = SOURCES

    @flyc.kernel(name=f"test_glm53_gfx942_conv_{blocks}", known_block_size=[64, 1, 1])
    def kern(f: Int64, out: Int64):
        _ = keyed
        _conv_probe(fx.block_idx.x * 64 + fx.thread_idx.x, f, out)

    @flyc.jit
    def launch(f: Int64, out: Int64):
        kern(f, out).launch(grid=(blocks,), block=(64,))

    return launch
