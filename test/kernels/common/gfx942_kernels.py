# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-project/vllm#60731 at 5f0a1dd04d (Apache-2.0):
# tests/kernels/models/amd/test_dsv41_mono_gfx942.py (the ``_ld`` and ``_st``
# accessors; the A and B input layout of the ``mfma_bf16`` test kernel)
"""Test kernels around the ``common.ops`` and ``common.mx`` helpers that stand in, on
gfx942, for the gfx950 instructions it lacks: each stores what one helper returns for
the inputs a thread loads, and nothing else.

``test/unit/test_common_gfx942_compile.py`` compiles them for gfx942 without a GPU and
reads LLVM's log and assembly; ``test/kernels/test_common_gfx942.py`` runs them on one
gfx942 GPU against references computed on the CPU.

A kernel takes the addresses of its input and of its output, both int32 words; the
builder's docstring gives the layout. Run as a script, ``gfx942_kernels.py NAME ...``
compiles the named kernels (FlyDSL's compile-only mode); with ``--guarded`` a kernel
LLVM complained about is refused (``_main``).
"""

import hashlib
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import Int64, T, as_ir_value

from sgl_amd_mono.common import arch, mx, ops
from sgl_amd_mono.common.arch import WAVE
from sgl_amd_mono.common.plan import THREADS, WAVES, kernel_sources

SOURCES = kernel_sources(mx.__name__)
# This file is not a module of the package, so ``kernel_sources`` does not see it, and
# a test kernel's body is called by the jitted function, not part of it. The file's
# own digest, taken at import as ``SOURCES`` is, goes into every kernel's key: a body
# or a helper edited here is then another kernel, whatever the JIT's cache keys on
OWN_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def _ld(ptr, i, n=1):
    v = bo.buffer_load(ops.rsrc(ptr), i, vec_width=n, dtype=T.i32)
    return fx.Int32(v) if n == 1 else fx.Vector(v)


def _st(v, ptr, i):
    bo.buffer_store(v, ops.rsrc(ptr), i)


def _f32(*values):
    return fx.Vector.from_elements(list(values), fx.Float32).bitcast(fx.Int32)


def _add(p, q):
    return p + q


def _probe():
    """The probe a thread holds: kernels of several blocks take a probe a thread."""
    return fx.block_idx.x * WAVE + fx.thread_idx.x


# ---------------------------------------------------------------- matrix products
def mfma_bf16(src, out):
    """``ops.mfma_bf16``, one wave. Lane l holds row (A) or column (B) l % 16 and K
    8 (l // 16) .. + 8 of 32: A at word 4 l (8 bf16), B at 256 + 4 l, the accumulator
    (rows 4 (l // 16) .. + 4 of column l % 16, 4 f32) at 512 + 4 l. ``out``: the
    result at word 4 l, in the accumulator's layout."""
    lane = fx.thread_idx.x
    a = _ld(src, 4 * lane, 4).bitcast(fx.BFloat16)
    b = _ld(src, 256 + 4 * lane, 4).bitcast(fx.BFloat16)
    c = _ld(src, 512 + 4 * lane, 4).bitcast(fx.Float32)
    _st(ops.mfma_bf16(a, b, c).bitcast(fx.Int32), out, 4 * lane)


def mfma_fp8(src, out):
    """``ops.mfma_fp8``, one wave, as ``mfma_bf16`` with 8 FP8 bytes a lane: A at
    word 2 l, B at 128 + 2 l, the accumulator at 256 + 4 l."""
    lane = fx.thread_idx.x
    a, b = _ld(src, 2 * lane, 2), _ld(src, 128 + 2 * lane, 2)
    c = _ld(src, 256 + 4 * lane, 4).bitcast(fx.Float32)
    r = ops.mfma_fp8(ops.pair_i64(a[0], a[1]), ops.pair_i64(b[0], b[1]), c)
    _st(r.bitcast(fx.Int32), out, 4 * lane)


def _fp8_lane(ptr, word):
    """A lane's 32 FP8 bytes as 8 dwords (two 16-byte loads)."""
    halves = [_ld(ptr, word + 4 * h, 4) for h in range(2)]
    return fx.Vector.from_elements(
        [halves[h][e] for h in range(2) for e in range(4)], fx.Int32
    )


def mfma_fp8_k128(src, out):
    """``ops.mfma_fp8_k128``, one wave. Lane l holds row (A) or column (B) l % 16 and
    K 32 (l // 16) .. + 32 of 128, the scaled MFMA's order: A at word 8 l (32 bytes),
    B at 512 + 8 l, the accumulator at 1024 + 4 l."""
    lane = fx.thread_idx.x
    a, b = _fp8_lane(src, 8 * lane), _fp8_lane(src, 512 + 8 * lane)
    c = _ld(src, 1024 + 4 * lane, 4).bitcast(fx.Float32)
    _st(ops.mfma_fp8_k128(a, b, c).bitcast(fx.Int32), out, 4 * lane)


def mfma_scaled(src, out):
    """``mx.mfma_scaled`` with unit scales on ``mfma_fp8_k128``'s inputs (gfx950; the
    helper refuses gfx942)."""
    lane = fx.thread_idx.x
    a, b = _fp8_lane(src, 8 * lane), _fp8_lane(src, 512 + 8 * lane)
    c = _ld(src, 1024 + 4 * lane, 4).bitcast(fx.Float32)
    unit = fx.Int32(mx.UNIT_SCALE)
    _st(mx.mfma_scaled(a, b, c, unit, unit).bitcast(fx.Int32), out, 4 * lane)


# ---------------------------------------------------------------- lane exchange
# These run a CTA of THREADS threads: every wave exchanges its own lanes.
def permlane_swap(src, out):
    """``ops.permlane_swap`` at 16 and 32 lanes: x at word t, y at THREADS + t.
    ``out``: x' and y' of the 16-lane swap, then of the 32-lane one (wave64), THREADS
    words each (gfx950, gfx1250; the helper refuses gfx942)."""
    t = fx.thread_idx.x
    x, y = _ld(src, t), _ld(src, THREADS + t)
    for n, off in enumerate(o for o in (16, 32) if o < WAVE):
        xs, ys = ops.permlane_swap(off, x, y)
        _st(xs, out, 2 * THREADS * n + t)
        _st(ys, out, 2 * THREADS * n + THREADS + t)


def xred(src, out):
    """``ops.xred`` across lane rows: an f32 at word t and an i32 at THREADS + t.
    ``out``, THREADS words each: f32 add at 16, at 32, f32 max at 16, at 32, i32 add at
    16, at 32 (wave32: the 16-lane ones only, in that order)."""
    t = fx.thread_idx.x
    v, i = _ld(src, t).bitcast(fx.Float32), _ld(src, THREADS + t)
    offs = [o for o in (16, 32) if o < WAVE]
    n = 0
    for op in (_add, fx.max):
        for off in offs:
            _st(ops.xred(v, off, op).bitcast(fx.Int32), out, THREADS * n + t)
            n += 1
    for off in offs:
        _st(ops.xred(i, off, _add), out, THREADS * n + t)
        n += 1


def wave_sum(src, out):
    """``ops.wave_sum`` and ``ops.butterfly`` of the f32 at word t. ``out``, THREADS
    words each: the wave sum (widest offset first), the butterfly sum narrowest first,
    the butterfly maximum."""
    t = fx.thread_idx.x
    v = _ld(src, t).bitcast(fx.Float32)
    _st(ops.wave_sum(v).bitcast(fx.Int32), out, t)
    up = ops.butterfly(v, ops.WAVE_OFFSETS[::-1])
    _st(up.bitcast(fx.Int32), out, THREADS + t)
    top = ops.butterfly(v, ops.WAVE_OFFSETS, fx.max)
    _st(top.bitcast(fx.Int32), out, 2 * THREADS + t)


def wave_incl_scan(src, out):
    """``ops.wave_incl_scan`` of the i32 at word t: a lane's prefix sum in its wave
    (it takes ``ops.permlane_swap`` across lane rows, which refuses gfx942)."""
    t = fx.thread_idx.x
    _st(ops.wave_incl_scan(_ld(src, t), t % WAVE), out, t)


def block_excl_scan(src, out):
    """``ops.block_excl_scan`` of the i32 at word t, one CTA of THREADS threads.
    ``out``: a thread's exclusive prefix at word t, the CTA total at THREADS + t (as
    ``wave_incl_scan``: not on gfx942)."""

    @fx.struct
    class Scan:
        waves: fx.Array[fx.Int32, WAVES, 16]

    tid = fx.thread_idx.x
    buf = fx.SharedAllocator().allocate(Scan).peek().waves.ptr
    excl, total = ops.block_excl_scan(_ld(src, tid), tid % WAVE, tid // WAVE, buf)
    _st(excl, out, tid)
    _st(total, out, THREADS + tid)


# ---------------------------------------------------------------- FP8 conversions
def fp8_pack4(src, out):
    """``ops.fp8_pack4``: probe i's 4 f32 at word 4 i; ``out`` word i: their bytes."""
    i = _probe()
    v = _ld(src, 4 * i, 4).bitcast(fx.Float32)
    _st(ops.fp8_pack4(v[0], v[1], v[2], v[3]), out, i)


def _held(hold, src, out):
    """Probe i's 4 f32 at word 4 i through ``hold``: ``out`` words 8 i .. + 4 the held
    values, word 8 i + 4 their bytes."""
    i = _probe()
    v = _ld(src, 4 * i, 4).bitcast(fx.Float32)
    h = [hold(v[e]) for e in range(4)]
    _st(_f32(*h), out, 8 * i)
    _st(ops.fp8_pack4(*h), out, 8 * i + 4)


def clamp_fp8(src, out):
    """``mx.clamp_fp8`` (E4M3's range, which FNUZ's is not: refused on gfx942), then
    ``ops.fp8_pack4`` (layout: ``_held``)."""
    _held(mx.clamp_fp8, src, out)


def fp8_roundtrip(src, out):
    """``ops.fp8_roundtrip``: probe i's 2 f32 at word 2 i; ``out`` words 2 i, 2 i + 1:
    the two f32 it returns."""
    i = _probe()
    v = _ld(src, 2 * i, 2).bitcast(fx.Float32)
    _st(_f32(*ops.fp8_roundtrip(v[0], v[1])), out, 2 * i)


def fp8_to_bf16x8(src, out):
    """``ops.fp8_to_bf16x8``: probe i's 8 FP8 bytes at words 2 i, 2 i + 1; ``out``
    words 4 i .. + 4: their 8 bf16, in byte order."""
    i = _probe()
    w = _ld(src, 2 * i, 2)
    _st(ops.fp8_to_bf16x8(w[0], w[1]).bitcast(fx.Int32), out, 4 * i)


def fp8_words_to_bf16(src, out):
    """``ops.fp8_words_to_bf16`` (gfx1250's form of ``fp8_to_bf16x8``), same layout."""
    i = _probe()
    w = _ld(src, 2 * i, 2)
    _st(ops.fp8_words_to_bf16([w[0], w[1]]).bitcast(fx.Int32), out, 4 * i)


# ---------------------------------------------------------------- FP4 (not on gfx942)
def mxfp4_to_bf16x8(src, out):
    """``ops.mxfp4_to_bf16x8``: probe i's 8 E2M1 nibbles at word 2 i and their f32
    scale at 2 i + 1; ``out`` words 4 i .. + 4: 8 bf16."""
    i = _probe()
    w = _ld(src, 2 * i, 2)
    scale = as_ir_value(w[1].bitcast(fx.Float32))
    v = ops.mxfp4_to_bf16x8(as_ir_value(w[0]), scale)
    _st(v.bitcast(fx.Int32), out, 4 * i)


def fp4x2(src, out):
    """``mx.fp4x2``: probe i's 2 f32 at word 4 i and their E8M0 code at 4 i + 2;
    ``out`` word i: the E2M1 byte."""
    i = _probe()
    w = _ld(src, 4 * i, 4)
    f = w.bitcast(fx.Float32)
    _st(mx.fp4x2(f[0], f[1], w[2]), out, i)


# ---------------------------------------------------------------- what LLVM lets through
def lds_past_the_target(src, out):
    """A CTA with one word of LDS more than the target has (``arch.LDS_BYTES``): LLVM
    prints an error and writes the code all the same (FlyDSL up to 0.5.0; from 0.5.5
    its MLIR bindings abort the process on the error)."""
    words = arch.LDS_BYTES // 4 + 1

    @fx.struct
    class Lds:
        words_: fx.Array[fx.Int32, words, 16]

    t = fx.thread_idx.x
    buf = fx.SharedAllocator().allocate(Lds).peek().words_.ptr
    fx.ptr_store(_ld(src, t), buf + t)
    gpu.barrier()
    _st(fx.ptr_load(buf + (t ^ 1)), out, t)


def raw_permlane16_swap(src, out):
    """``v_permlane16_swap`` asked of the target itself, not of ``ops.permlane_swap``:
    for gfx942 LLVM prints an error and drops it with the stores that read it (FlyDSL
    up to 0.5.0; from 0.5.5 its MLIR bindings abort the process on the error)."""
    t = fx.thread_idx.x
    pair = rocdl.permlane16_swap(
        llvm.StructType.get_literal([T.i32, T.i32]),
        as_ir_value(_ld(src, t)),
        as_ir_value(_ld(src, THREADS + t)),
        False,
        False,
    )
    for j in range(2):
        _st(fx.Int32(llvm.extractvalue(T.i32, pair, [j])), out, THREADS * j + t)


# name -> (body, threads a block, blocks; None: as many as the caller's probes need)
KERNELS = {
    "mfma_bf16": (mfma_bf16, 64, 1),
    "mfma_fp8": (mfma_fp8, 64, 1),
    "mfma_fp8_k128": (mfma_fp8_k128, 64, 1),
    "mfma_scaled": (mfma_scaled, 64, 1),
    "permlane_swap": (permlane_swap, THREADS, 1),
    "xred": (xred, THREADS, 1),
    "wave_sum": (wave_sum, THREADS, 1),
    "wave_incl_scan": (wave_incl_scan, THREADS, 1),
    "block_excl_scan": (block_excl_scan, THREADS, 1),
    "fp8_pack4": (fp8_pack4, WAVE, None),
    "clamp_fp8": (clamp_fp8, WAVE, None),
    "fp8_roundtrip": (fp8_roundtrip, WAVE, None),
    "fp8_to_bf16x8": (fp8_to_bf16x8, WAVE, None),
    "fp8_words_to_bf16": (fp8_words_to_bf16, WAVE, None),
    "mxfp4_to_bf16x8": (mxfp4_to_bf16x8, WAVE, None),
    "fp4x2": (fp4x2, WAVE, None),
    "lds_past_the_target": (lds_past_the_target, THREADS, 1),
    "raw_permlane16_swap": (raw_permlane16_swap, THREADS, 1),
}


def build(name: str, blocks: int = 1):
    """The launch of test kernel ``name``, ``launch(src, out)``, on ``blocks`` blocks
    where the kernel takes a probe a thread."""
    body, threads, fixed = KERNELS[name]
    grid = fixed if fixed is not None else blocks
    keyed = (name, grid, SOURCES, OWN_SOURCE)

    @flyc.kernel(
        name=f"test_common_gfx942_{name}_{grid}", known_block_size=[threads, 1, 1]
    )
    def kern(src: Int64, out: Int64):
        _ = keyed
        body(src, out)

    @flyc.jit
    def launch(src: Int64, out: Int64, stream: fx.Stream = fx.Stream(None)):
        _ = keyed
        kern(src, out).launch(grid=(grid,), block=(threads,), stream=stream)

    return launch


def _main(names, guarded=False) -> int:
    """Compile each named kernel without launching it. A line ``### NAME`` on stderr
    opens a kernel's part of the log (LLVM writes its diagnostics there) and ``###
    NAME ok`` or ``### NAME failed`` closes it.

    ``guarded``: as a build that keeps LLVM's stderr does. A kernel's part goes to
    ``NAME.log`` in the working directory as it is written, so it outlives an abort,
    and a compile whose part has a complaint of LLVM's
    (``precompile.llvm_complaints``) closes with ``### NAME refused``. The exit code
    is 3 where a kernel was refused, 1 where one failed and none was refused; a
    process that LLVM or the MLIR bindings abort has neither."""
    import os
    import sys
    import traceback

    from sgl_amd_mono.common.precompile import llvm_complaints

    os.environ["COMPILE_ONLY"] = "1"
    failed = refused = 0
    for name in names:
        if guarded:
            sys.stderr.flush()
            log, stderr = open(f"{name}.log", "w"), os.dup(2)
            os.dup2(log.fileno(), 2)
        print(f"### {name}", file=sys.stderr, flush=True)
        try:
            build(name)(0, 0)
            verdict = "ok"
        except Exception:
            traceback.print_exc()
            verdict, failed = "failed", failed + 1
        if guarded:
            sys.stderr.flush()
            os.dup2(stderr, 2)
            os.close(stderr)
            log.close()
            with open(f"{name}.log") as f:
                if verdict == "ok" and llvm_complaints(f.read()):
                    verdict, refused = "refused", refused + 1
        print(f"### {name} {verdict}", file=sys.stderr, flush=True)
    return 3 if refused else 1 if failed else 0


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    sys.exit(
        _main(
            [a for a in args if a != "--guarded"] or list(KERNELS), "--guarded" in args
        )
    )
