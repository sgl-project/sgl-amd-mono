# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/moe/mxfp4_h6144_i768_e128_top4/mxfp8/shared_dense_4wave.py
"""The MXFP8 shared expert, its fusion with the routed sum, and the packed side buffers."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple
from sgl_amd_mono.common.precompile import run_compiled

from .device import _acc_read, _as_f32, _scale_off
from .expert_common import _cvt_pk_fp4, _e8m0_even_e2m1, _fmax3_abs, _swiglu
from .mxfp8_gemm_kernel import _min, compile_mxfp8_gemm_4w, four_wave_tile
from .warm_up import launcher

SOURCES = kernel_sources(__name__)


# Shared MXFP8 activation quantization and joint MXFP4/MXFP8 router output.


def _e8m0_fp8(amax):
    """e8m0 exponent of ceil_pow2(amax / 448), floored at 1; 255 (NaN / Inf) is not bumped."""
    u = (amax * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
    e = (u >> 23) & 255
    bump = ((u & 0x7FFFFF) != 0) & (e < 255)
    e = bump.select(e + 1, e)
    return (e < 1).select(fx.Int32(1), e)


def _fp8(old, a, b, scale, hi):
    """v_cvt_scalef32_pk_fp8_f32: (a, b) / scale -> 2 e4m3 into the low (``hi`` False) or high half of ``old``."""
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    old_v = llvm.bitcast(ty, fx.as_ir_value(old))
    res = llvm.call_intrinsic(
        ty,
        "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
        [
            old_v,
            fx.as_ir_value(a),
            fx.as_ir_value(b),
            fx.as_ir_value(scale),
            fx.Boolean(hi).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(llvm.bitcast(T.i32, res))


def dual_quant_group(i32_m, arg_x, arg_q, arg_s, arg_q8, arg_s8, blk):
    """One lane reads a 32-value block for both the routed and shared expert."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    H = 6144
    xr = bo.create_buffer_resource_from_addr(
        arg_x, num_records_bytes=fx.Int64(i32_m) * (H * 2)
    )
    xv = [
        Vec(bo.buffer_load(xr, blk * 16 + j * 4, vec_width=4, dtype=fx.Int32))
        for j in range_constexpr(4)
    ]
    qr = bo.create_buffer_resource_from_addr(
        arg_q, num_records_bytes=fx.Int64(i32_m) * (H // 2)
    )
    sr = bo.create_buffer_resource_from_addr(
        arg_s, num_records_bytes=fx.Int64(i32_m) * (H // 32)
    )
    q8r = bo.create_buffer_resource_from_addr(
        arg_q8, num_records_bytes=fx.Int64(i32_m) * H
    )
    s8r = bo.create_buffer_resource_from_addr(
        arg_s8, num_records_bytes=fx.Int64(i32_m) * (H // 32)
    )
    store_dual_quant(xv, qr, sr, q8r, s8r, blk, blk)


def store_dual_quant(xv, qr, sr, q8r, s8r, blk, scale_index):
    """Use one absolute maximum for the two formats. Only FP8 scales may be tiled."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    vals = []
    for j in range_constexpr(4):
        for kk in range_constexpr(4):
            w = fx.Int32(xv[j][kk])
            vals.append(_as_f32(w << 16))
            vals.append(_as_f32(w & fx.Int32(-65536)))
    amax = _fmax3_abs(vals[0], vals[1], vals[2])
    for i in range_constexpr(3, 31, 2):
        amax = _fmax3_abs(vals[i], vals[i + 1], amax)
    amax = _fmax3_abs(vals[31], vals[31], amax)
    e8 = _e8m0_fp8(amax)
    sf8 = (e8 << 23).bitcast(fx.Float32)
    for half in range_constexpr(2):
        words = []
        for dw in range_constexpr(4):
            j = half * 16 + dw * 4
            pk = _fp8(fx.Int32(0), vals[j], vals[j + 1], sf8, False)
            pk = _fp8(pk, vals[j + 2], vals[j + 3], sf8, True)
            words.append(pk)
        bo.buffer_store(Vec.from_elements(words, fx.Int32), q8r, blk * 8 + half * 4)
    bo.buffer_store(e8.to(fx.Int8), s8r, scale_index, offset_is_bytes=True)
    e8m0 = _e8m0_even_e2m1(amax)
    scale_f = _as_f32(e8m0 << 23)
    qo = []
    for d in range_constexpr(4):
        p = fx.Int32(0)
        for kk in range_constexpr(4):
            p = _cvt_pk_fp4(
                p, vals[8 * d + 2 * kk], vals[8 * d + 2 * kk + 1], scale_f, kk
            )
        qo.append(p)
    bo.buffer_store(Vec.from_elements(qo, fx.Int32), qr, blk * 4)
    bo.buffer_store(fx.Int32(e8m0).to(fx.Int8), sr, blk)


@functools.cache
@launcher
def compile_quant():
    """bf16 [m, 6144] -> e4m3 codes + row-major e8m0 scales per 32 columns, a workgroup per 2048 columns of a row."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    @flyc.kernel(name="shared_mxfp8_quant_h6144", known_block_size=[256, 1, 1])
    def kernel(X: fx.Tensor, Q: fx.Tensor, S: fx.Tensor, m: fx.Int32):
        tx = fx.thread_idx.x
        row, chunk = fx.block_idx.x // 3, fx.block_idx.x % 3
        col = chunk * 2048 + tx * 8
        xr = bo.create_buffer_resource(
            X, max_size=False, num_records_bytes=m * 6144 * 2
        )
        qr = bo.create_buffer_resource(Q, max_size=False, num_records_bytes=m * 6144)
        sr = bo.create_buffer_resource(S, max_size=False, num_records_bytes=m * 192)
        raw = Vec(
            bo.buffer_load(xr, (row * 6144 + col) // 2, vec_width=4, dtype=fx.Int32)
        )
        v = []
        for j in range_constexpr(4):
            dw = fx.Int32(raw[j])
            v.append((dw << 16).bitcast(fx.Float32))
            v.append((dw & fx.Int32(-65536)).bitcast(fx.Float32))
        amax = fx.math.absf(v[0])
        for j in range_constexpr(1, 8):
            z = fx.math.absf(v[j])
            amax = (amax > z).select(amax, z)
        for sh in range_constexpr(2):
            z = amax.shuffle_xor(1 << sh, 64)
            amax = (amax > z).select(amax, z)
        e = _e8m0_fp8(amax)
        scale = (e << 23).bitcast(fx.Float32)
        lo = _fp8(fx.Int32(0), v[0], v[1], scale, False)
        lo = _fp8(lo, v[2], v[3], scale, True)
        hi = _fp8(fx.Int32(0), v[4], v[5], scale, False)
        hi = _fp8(hi, v[6], v[7], scale, True)
        bo.buffer_store(
            Vec.from_elements([lo, hi], fx.Int32), qr, (row * 6144 + col) // 4
        )
        bo.buffer_store(
            e.to(fx.Int8),
            sr,
            row * 192 + col // 32,
            offset_is_bytes=True,
            mask=(tx % 4) == 0,
        )

    @flyc.jit
    def launch_shared_mxfp8_quant(
        X: fx.Tensor, Q: fx.Tensor, S: fx.Tensor, m: fx.Int32, stream: fx.Stream
    ):
        _ = keyed
        kernel(X, Q, S, m).launch(grid=(m * 3, 1, 1), block=(256, 1, 1), stream=stream)

    return launch_shared_mxfp8_quant


def shared_quant(x, stream=None):
    """MXFP8 codes [m, 6144] and row-major e8m0 scales [m, 192] of bf16 ``x``.

    Args:
        stream: launch there; the codes and scales still come from the current stream's allocator pool and are
            recorded on ``stream`` (the shared expert's side stream).
    """
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] == 6144
    m = x.shape[0]
    q = torch.empty((m, 6144), device=x.device, dtype=torch.uint8)
    s = torch.empty((m, 192), device=x.device, dtype=torch.uint8)
    if stream is None:
        stream = torch.cuda.current_stream()
    elif stream != torch.cuda.current_stream():
        q.record_stream(stream)
        s.record_stream(stream)
    run_compiled(compile_quant(), x.view(-1), q.view(-1), s.view(-1), m, stream)
    return q, s


# Persistent MXFP8 gate/up GEMM with a fused SwiGLU and MXFP8 epilogue.


class _StoreGateUp:
    """Apply SwiGLU to FP32 accumulators before quantizing groups of 32.

    The fused routed kernel needs write-through stores so the subsequent
    workgroup can consume its input in the same launch. Single-tile grids
    have no previous tile to retire.
    """

    def __init__(self, Q, S, c_m, out_n, c_idx_fn, lane_id, n_a, n_b, schedule):
        from aiter.ops.flydsl.kernels import buffer_ops as bo

        self.c_idx_fn = c_idx_fn
        self.n_a = n_a
        self.n_b = n_b
        self.out_n = out_n
        self.scale_k1 = out_n // 256
        self.schedule = schedule
        self.cache_modifier = 16 if schedule == "write_through" else 0
        self.qg = lane_id // 16  # the lane's 4-column quarter of a 16-column tile row
        self.r = lane_id % 16
        self.q_rsrc = bo.create_buffer_resource(
            Q, max_size=False, num_records_bytes=c_m * out_n
        )
        self.s_rsrc = bo.create_buffer_resource(
            S, max_size=False, num_records_bytes=((c_m + 31) // 32 * 32) * (out_n // 32)
        )

    def _read_acts(self, cg, cu, ti):
        values = []
        for j in range_constexpr(self.n_b):
            g = cg[self.c_idx_fn(ti, j)]
            u = cu[self.c_idx_fn(ti, j)]
            values.extend(
                [
                    _swiglu(fx.Float32(_acc_read(g, k)), fx.Float32(_acc_read(u, k)))
                    for k in range_constexpr(4)
                ]
            )
        return values

    def _quant_store(self, values, base_row, base_col, ti):
        from aiter.ops.flydsl.kernels import buffer_ops as bo

        row = base_row + ti * 16 + self.r
        for h in range_constexpr(self.n_b // 2):
            v = values[h * 8 : h * 8 + 8]
            amax = fx.math.absf(v[0])
            for j in range_constexpr(1, 8):
                z = fx.math.absf(v[j])
                amax = (amax > z).select(amax, z)
            for sh in range_constexpr(2):
                z = amax.shuffle_xor(16 << sh, 64)
                amax = (amax > z).select(amax, z)
            e = _e8m0_fp8(amax)
            scale = (e << 23).bitcast(fx.Float32)
            col = base_col + 32 * h + self.qg * 4
            for j in range_constexpr(2):
                pk = _fp8(fx.Int32(0), v[j * 4], v[j * 4 + 1], scale, False)
                pk = _fp8(pk, v[j * 4 + 2], v[j * 4 + 3], scale, True)
                bo.buffer_store(
                    pk,
                    self.q_rsrc,
                    (row * self.out_n + col + j * 16) // 4,
                    cache_modifier=self.cache_modifier,
                )
            bo.buffer_store(
                e.to(fx.Int8),
                self.s_rsrc,
                _scale_off(row, base_col // 32 + h, self.scale_k1),
                offset_is_bytes=True,
                mask=self.qg == 0,
                cache_modifier=self.cache_modifier,
            )

    def thunks(self, c_gate, c_up, base_row, base_col):
        return [
            (
                lambda ti=ti: self._quant_store(
                    self._read_acts(c_gate, c_up, ti), base_row, base_col, ti
                )
            )
            for ti in range_constexpr(self.n_a)
        ]

    def thunks_rm(self, c_gate, c_up, base_row, base_col):
        if self.schedule in ("single", "write_through"):
            return [], []
        if self.schedule == "early":
            return self.thunks(c_gate, c_up, base_row, base_col), []
        # The next tile reuses the accumulators. Read them before its first
        # MFMA and interleave the stores with its later instruction groups.
        dws = [None] * self.n_a

        def _r(ti):
            dws[ti] = self._read_acts(c_gate, c_up, ti)

        def _m(ti):
            self._quant_store(dws[ti], base_row, base_col, ti)

        return (
            [(lambda ti=ti: _r(ti)) for ti in range_constexpr(self.n_a)],
            [(lambda ti=ti: _m(ti)) for ti in range_constexpr(self.n_a)],
        )

    def previous(self, c10, c11, row, col, valid):
        """Read the old tile in groups 0 and 1 before quantizing in 2 and 3."""
        reads, writes = self.thunks_rm(c10, c11, row, col)
        r, w = (len(reads) + 1) // 2, (len(writes) + 1) // 2
        groups = reads[:r], reads[r:], writes[:w], writes[w:]
        return lambda group, c00, c01: groups[group]

    def current(self, base_row, base_col):
        def stores(g, c00, c01):
            if const_expr(g < 2):
                return ()
            ts = self.thunks(c00, c01, base_row, base_col)
            n_h1 = (len(ts) + 1) // 2
            if const_expr(g == 2):
                return ts[:n_h1]
            return ts[n_h1:]

        return stores

    def drain(self, c10, c11, row, col):
        for store in self.thunks(c10, c11, row, col):
            store()


@launcher
def compile_gate_up(*, tiles, schedule):
    """Return the MXFP8 gate/up launcher with its workgroup tile for fused launches."""
    assert schedule in ("deferred", "early", "single", "write_through")
    K = 6144
    keyed = key_tuple({"schedule": schedule, "tiles": str(tiles)}, SOURCES)
    N_TILES_A, N_TILES_B = tiles

    GRID_MAX = 256
    name = f"m31_shared_gate_{schedule}_t{N_TILES_A}x{N_TILES_B}"

    def gate_store(*args):
        return _StoreGateUp(*args, schedule=schedule)

    compute, SharedStorage, sub_split, sizes = four_wave_tile(
        K=K,
        tiles=tiles,
        gate_store=gate_store,
    )

    @flyc.jit
    def workgroup_tile(
        base_ptr,
        scale_ptr,
        out_ptr,
        wg,
        A: fx.Tensor,
        B_T: fx.Tensor,
        Q: fx.Tensor,
        S: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        tile_off: fx.Int32,
        n_work: fx.Int32,
    ):
        compute(
            base_ptr,
            scale_ptr,
            out_ptr,
            wg,
            A,
            B_T,
            (Q, S),
            A_scale,
            B_scale,
            c_m,
            c_n,
            tile_off,
            n_work,
        )

    @flyc.kernel(name=name)
    def kernel_gemm_gusq(
        A: fx.Tensor,
        B_T: fx.Tensor,
        Q: fx.Tensor,
        S: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        tile_off: fx.Int32,
        n_work: fx.Int32,
    ):

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        workgroup_tile(
            lds.all_lds.ptr,
            lds.scale_lds.ptr,
            lds.out_lds.ptr,
            fx.Int32(fx.block_idx.x),
            A,
            B_T,
            Q,
            S,
            A_scale,
            B_scale,
            c_m,
            c_n,
            tile_off,
            n_work,
        )

    @flyc.jit
    def launch_shared_dense_gateup_mxfp8(
        A: fx.Tensor,
        B_T: fx.Tensor,
        Q: fx.Tensor,
        S: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        tile_off: fx.Int32,
        n_work: fx.Int32,
        stream: fx.Stream,
    ):
        """``n_work`` work items from parent tile ``tile_off``; all: (0, ceil(M / 256) ceil(N / 256) SUB_SPLIT)."""
        _ = keyed
        grid_x = _min(n_work, fx.Int32(GRID_MAX))
        kernel_gemm_gusq(
            A, B_T, Q, S, A_scale, B_scale, c_m, c_n, tile_off, n_work,
            value_attrs={"rocdl.waves_per_eu": 1, "rocdl.flat_work_group_size": "256,256"},
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)  # fmt: skip

    launch_shared_dense_gateup_mxfp8.kernel_name = name
    launch_shared_dense_gateup_mxfp8.sub_split = sub_split
    launch_shared_dense_gateup_mxfp8.tile = workgroup_tile
    launch_shared_dense_gateup_mxfp8.lds_bytes = sizes
    return launch_shared_dense_gateup_mxfp8


# MXFP8 shared expert with a fused gate/up projection and a BF16 down projection.


@functools.cache
@launcher
def _shuffle_scales(k):
    """Row-major e8m0 scales [m, k / 32] -> AITER's shuffled layout (``_scale_off``), rows padded to 32."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    sc = k // 32
    kt = k // 256

    @flyc.kernel(name=f"shared_scale_row_to_tiles_k{k}", known_block_size=[256, 1, 1])
    def kernel(S: fx.Tensor, O: fx.Tensor, m: fx.Int32):
        t = fx.thread_idx.x
        b = fx.block_idx.x
        row = (b // kt) * 32 + (t // 4) % 16 + (t % 2) * 16
        col = (b % kt) * 8 + (t // 64) + (t % 4 // 2) * 4
        sr = bo.create_buffer_resource(S, max_size=False, num_records_bytes=m * sc)
        out = bo.create_buffer_resource(
            O, max_size=False, num_records_bytes=((m + 31) // 32 * 32) * sc
        )
        v = bo.buffer_load(sr, row * sc + col, vec_width=1, dtype=fx.Int8)
        bo.buffer_store(v, out, b * 256 + t, offset_is_bytes=True)

    @flyc.jit
    def launch_shared_scales_to_tiles(
        S: fx.Tensor, O: fx.Tensor, m: fx.Int32, stream: fx.Stream
    ):
        _ = keyed
        kernel(S, O, m).launch(
            grid=(((m + 31) // 32) * kt, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch_shared_scales_to_tiles


@functools.cache
def _gemm1(tiles=(4, 4), *, schedule="deferred"):
    if tiles != (4, 4) and schedule != "write_through":
        schedule = "deferred"
    return compile_gate_up(tiles=tiles, schedule=schedule)


@functools.cache
@launcher
def _gemm2(tiles=(4, 4), *, nt=False):
    return compile_mxfp8_gemm_4w(K=768, tiles=tiles, store_nt=nt)


# nt bf16 output stores (same bits, kernel suffix _nt): entry -0.4..-1.0% at 4096-32768, -0.1..-0.5% at 1025-3072
SHARED_GEMM2_NT_FROM = 2048


def _gemm2_nt_for(m):
    return m >= SHARED_GEMM2_NT_FROM


def _gemm1_schedule_for(m):
    # six 256-column gate/up parent tiles per 256 rows: at most 252 tiles through 10752 rows, above that a
    # workgroup owns two
    return "single" if 1025 <= m <= 10752 else "early" if m > 10752 else "deferred"


def shared_dense(q, s, w, *, config=((4, 4), (4, 4)), scales_tiled=False, stream=None):
    """The shared expert's bf16 output [m, 6144] from ``shared_quant``'s codes ``q`` and scales ``s``.

    Args:
        scales_tiled: ``s`` is already in the shuffled layout (``_shuffle_scales``).
        stream: launch there; the buffers still come from the current stream's allocator pool and are recorded on
            ``stream`` (the shared expert's side stream).
    """
    m = q.shape[0]
    side = stream is not None and stream != torch.cuda.current_stream()
    if stream is None:
        stream = torch.cuda.current_stream()
    if scales_tiled:
        ss = s
    else:
        ss = torch.empty(((m + 31) // 32 * 32, 192), device=q.device, dtype=torch.uint8)
        if side:
            ss.record_stream(stream)
        run_compiled(_shuffle_scales(6144), s.view(-1), ss.view(-1), m, stream)
    hq = torch.empty((m, 768), device=q.device, dtype=torch.uint8)
    hs = torch.empty(((m + 31) // 32 * 32, 24), device=q.device, dtype=torch.uint8)
    out = torch.empty((m, 6144), device=q.device, dtype=torch.bfloat16)
    if side:
        for t in (hq, hs, out):
            t.record_stream(stream)
    i8 = lambda t: t.view(torch.int8).view(-1)
    g1, g2 = (
        _gemm1(config[0], schedule=_gemm1_schedule_for(m)),
        _gemm2(config[1], nt=_gemm2_nt_for(m)),
    )
    p1 = ((m + 255) // 256) * 6
    p2 = ((m + 255) // 256) * 24
    n1 = ((p1 + 7) // 8 * 8 if g1.sub_split > 1 else p1) * g1.sub_split
    n2 = ((p2 + 7) // 8 * 8 if g2.sub_split > 1 else p2) * g2.sub_split
    run_compiled(
        g1,
        i8(q),
        i8(w.w13),
        i8(hq),
        hs.view(-1),
        ss.view(-1),
        w.s13.view(-1),
        m,
        1536,
        0,
        n1,
        stream,
    )
    run_compiled(
        g2,
        i8(hq),
        i8(w.w2),
        out.view(-1),
        hs.view(-1),
        w.s2.view(-1),
        m,
        6144,
        0,
        n2,
        stream,
    )
    return out


# ---- the full shared expert on every rank (I=3072, H=6144) for local SP prefill ----

_I_FULL = 3072


class SharedFullWeights:
    """Replicated full TP1 shared expert weights (w13 [6144, 6144], w2 [6144, 3072]) in 4-wave layout."""

    __slots__ = ("w13", "s13", "w2", "s2")

    def __init__(self, w13, s13, w2, s2):
        self.w13, self.s13, self.w2, self.s2 = w13, s13, w2, s2

    @classmethod
    def from_row_major(cls, w13, s13, w2, s2):
        """From full row-major e4m3 w13 [6144, 6144] (3072 gate then 3072 up) and w2 [6144, 3072]."""
        assert w13.shape == (2 * _I_FULL, 6144) and w2.shape == (6144, _I_FULL), (
            w13.shape,
            w2.shape,
        )
        assert s13.shape == (2 * _I_FULL, 192) and s2.shape == (6144, _I_FULL // 32), (
            s13.shape,
            s2.shape,
        )
        v13 = (
            w13.view(torch.uint8)
            .reshape(384, 16, 96, 4, 16)
            .permute(0, 2, 3, 1, 4)
            .contiguous()
        )
        b13 = (
            s13.view(torch.uint8)
            .reshape(192, 2, 16, 24, 2, 4)
            .permute(0, 3, 5, 2, 4, 1)
            .contiguous()
        )
        v2 = (
            w2.view(torch.uint8)
            .reshape(384, 16, 48, 4, 16)
            .permute(0, 2, 3, 1, 4)
            .contiguous()
        )
        b2 = (
            s2.view(torch.uint8)
            .reshape(192, 2, 16, 12, 2, 4)
            .permute(0, 3, 5, 2, 4, 1)
            .contiguous()
        )
        return cls(v13, b13, v2, b2)


@functools.cache
def _gemm1_full(tiles=(4, 2)):
    return compile_gate_up(tiles=tiles, schedule="deferred")


@functools.cache
@launcher
def _gemm2_full(tiles=(4, 4), *, nt=True):
    return compile_mxfp8_gemm_4w(K=_I_FULL, tiles=tiles, store_nt=nt)


def shared_dense_full(q, s, w_full, *, scales_tiled=False, stream=None):
    """Run replicated TP1 shared expert locally on [m, 6144] MXFP8 codes/scales -> [m, 6144] bf16."""
    m = q.shape[0]
    cur = torch.cuda.current_stream(q.device)
    side = stream is not None and stream != cur
    if stream is None:
        stream = cur
    if scales_tiled:
        ss = s
    else:
        ss = torch.empty(((m + 31) // 32 * 32, 192), device=q.device, dtype=torch.uint8)
        if side:
            ss.record_stream(stream)
        run_compiled(_shuffle_scales(6144), s.view(-1), ss.view(-1), m, stream)
    hq = torch.empty((m, _I_FULL), device=q.device, dtype=torch.uint8)
    hs = torch.empty(
        ((m + 31) // 32 * 32, _I_FULL // 32), device=q.device, dtype=torch.uint8
    )
    out = torch.empty((m, 6144), device=q.device, dtype=torch.bfloat16)
    if side:
        for t in (q, s, hq, hs, out):
            t.record_stream(stream)
    i8 = lambda t: t.view(torch.int8).view(-1)
    g1 = _gemm1_full((4, 2))
    g2 = _gemm2_full((4, 2) if m <= 1024 else (4, 4), nt=True)
    p1 = ((m + 255) // 256) * (_I_FULL // 128)
    p2 = ((m + 255) // 256) * (6144 // 256)
    n1 = ((p1 + 7) // 8 * 8 if g1.sub_split > 1 else p1) * g1.sub_split
    n2 = ((p2 + 7) // 8 * 8 if g2.sub_split > 1 else p2) * g2.sub_split
    run_compiled(
        g1,
        i8(q),
        i8(w_full.w13),
        i8(hq),
        hs.view(-1),
        ss.view(-1),
        w_full.s13.view(-1),
        m,
        2 * _I_FULL,
        0,
        n1,
        stream,
    )
    run_compiled(
        g2,
        i8(hq),
        i8(w_full.w2),
        out.view(-1),
        hs.view(-1),
        w_full.s2.view(-1),
        m,
        6144,
        0,
        n2,
        stream,
    )
    return out


@functools.cache
def warm_up_shared_dense_full(device):
    """Compile the replicated shared-expert kernels once before serving."""
    dev = torch.device(device)
    stream = torch.cuda.current_stream(dev)
    w_dummy = SharedFullWeights(
        torch.zeros((384, 96, 4, 16, 16), dtype=torch.uint8, device=dev),
        torch.full((192, 24, 4, 16, 2, 2), 127, dtype=torch.uint8, device=dev),
        torch.zeros((384, 48, 4, 16, 16), dtype=torch.uint8, device=dev),
        torch.full((192, 12, 4, 16, 2, 2), 127, dtype=torch.uint8, device=dev),
    )
    for m in (1024, 2048):
        q = torch.zeros((m, 6144), dtype=torch.uint8, device=dev)
        s = torch.full((m, 192), 127, dtype=torch.uint8, device=dev)
        shared_dense_full(q, s, w_dummy, stream=stream)
    torch.cuda.synchronize(dev)


# The reduced output: routed slots 0..3, then the shared expert, summed in fp32 to bf16 (H 6144).


@functools.cache
@launcher
def compile_reduce():
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    @flyc.kernel(name="moe_top4_shared_sum_h6144", known_block_size=[256, 1, 1])
    def kernel(P: fx.Tensor, S: fx.Tensor, O: fx.Tensor, m: fx.Int32):
        tx = fx.thread_idx.x
        row, chunk = fx.block_idx.x // 3, fx.block_idx.x % 3
        col = chunk * 2048 + tx * 8
        pr = bo.create_buffer_resource(
            P, max_size=False, num_records_bytes=m * 4 * 6144 * 2
        )
        sr = bo.create_buffer_resource(
            S, max_size=False, num_records_bytes=m * 6144 * 2
        )
        out = bo.create_buffer_resource(
            O, max_size=False, num_records_bytes=m * 6144 * 2
        )
        acc = Vec.filled(8, 0.0, fx.Float32)
        for k in range_constexpr(4):
            v = (
                Vec(
                    bo.buffer_load(
                        pr,
                        ((row * 4 + k) * 6144 + col) // 2,
                        vec_width=4,
                        dtype=fx.Int32,
                    )
                )
                .bitcast(fx.BFloat16)
                .to(fx.Float32)
            )
            acc = acc + v
        sh = (
            Vec(
                bo.buffer_load(sr, (row * 6144 + col) // 2, vec_width=4, dtype=fx.Int32)
            )
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        bo.buffer_store(
            (acc + sh).to(fx.BFloat16).bitcast(fx.Int32), out, (row * 6144 + col) // 2
        )

    @flyc.jit
    def launch_moe_slots_shared_reduce(
        P: fx.Tensor, S: fx.Tensor, O: fx.Tensor, m: fx.Int32, stream: fx.Stream
    ):
        _ = keyed
        kernel(P, S, O, m).launch(grid=(m * 3, 1, 1), block=(256, 1, 1), stream=stream)

    return launch_moe_slots_shared_reduce


def reduce_slots_shared(parts, shared):

    out = torch.empty_like(shared)
    run_compiled(
        compile_reduce(),
        parts.view(-1),
        shared.view(-1),
        out.view(-1),
        shared.shape[0],
        torch.cuda.current_stream(),
    )
    return out


# The correction mask of the lossless MXFP4 sidecar: one bit per value, set where FP4 rounding of the shared MXFP8
# value (with the source FP4 scale) differs from the direct MXFP4 code.
#
# That happens only where FP8 rounding lands on an FP4 midpoint; the sign, negative zero included, stays in the FP8 code.
# Both operands come straight from finite bf16: the transport changes, never the quantization rule.


def _e4m3x2(word, scale_f, hi):
    """Bytes 0, 1 (``hi``: 2, 3) of ``word`` as f32 times ``scale_f``."""
    pk = _rocdl_ops.cvt_scalef32_pk_f32_fp8(
        T.vec(2, T.f32), fx.as_ir_value(word), fx.as_ir_value(scale_f), hi
    )
    v = Vec(pk)
    return fx.Float32(v[0]), fx.Float32(v[1])


@functools.cache
@launcher
def compile_sidecar_pack():
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    name = "mxfp4_mxfp8_sidecar_pack_h6144"

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        Q8: fx.Tensor,
        S8: fx.Tensor,
        S4: fx.Tensor,
        Q4: fx.Tensor,
        MASK: fx.Tensor,
        n: fx.Int32,
    ):
        b = fx.block_idx.x * 256 + fx.thread_idx.x
        q8r = bo.create_buffer_resource(Q8, max_size=False, num_records_bytes=n * 32)
        s8r = bo.create_buffer_resource(S8, max_size=False, num_records_bytes=n)
        s4r = bo.create_buffer_resource(S4, max_size=False, num_records_bytes=n)
        q4r = bo.create_buffer_resource(Q4, max_size=False, num_records_bytes=n * 16)
        mr = bo.create_buffer_resource(MASK, max_size=False, num_records_bytes=n * 4)
        e8 = (
            fx.Int32(bo.buffer_load(s8r, b, vec_width=1, dtype=fx.Int8)).to(fx.Int32)
            & 255
        )
        e4 = (
            fx.Int32(bo.buffer_load(s4r, b, vec_width=1, dtype=fx.Int8)).to(fx.Int32)
            & 255
        )
        # unscaled FP8 values times the FP4 / FP8 scale ratio: midpoint comparisons stay normal for tiny bf16 values
        ratio = ((e4 - e8 + 127) << 23).bitcast(fx.Float32)
        mask = fx.Int32(0)
        for d in range_constexpr(4):
            words = Vec(bo.buffer_load(q8r, b * 8 + d * 2, vec_width=2, dtype=fx.Int32))
            vals = []
            for w in range_constexpr(2):
                for hi in (False, True):
                    vals.extend(_e4m3x2(fx.Int32(words[w]), fx.Float32(1.0), hi))
            candidate = fx.Int32(0)
            for j in range_constexpr(4):
                candidate = _cvt_pk_fp4(
                    candidate, vals[j * 2], vals[j * 2 + 1], ratio, j
                )
            direct = fx.Int32(
                bo.buffer_load(q4r, b * 4 + d, vec_width=1, dtype=fx.Int32)
            )
            for j in range_constexpr(8):
                diff = ((direct >> (j * 4)) & 15) != ((candidate >> (j * 4)) & 15)
                mask = mask | diff.select(fx.Int32(1 << (d * 8 + j)), fx.Int32(0))
        bo.buffer_store(mask, mr, b)

    @flyc.jit
    def launch_mxfp4_mxfp8_sidecar_pack_h6144(
        Q8: fx.Tensor,
        S8: fx.Tensor,
        S4: fx.Tensor,
        Q4: fx.Tensor,
        MASK: fx.Tensor,
        n: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(Q8, S8, S4, Q4, MASK, n).launch(
            grid=((n + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch_mxfp4_mxfp8_sidecar_pack_h6144


def pack_mxfp4_sidecar(q4, s4, q8, s8):
    n = s4.numel()
    m = q4.shape[0]
    mask = torch.empty((m, q4.shape[1] // 4), dtype=torch.uint8, device=q4.device)
    run_compiled(
        compile_sidecar_pack(),
        q8.view(-1),
        s8.view(-1),
        s4.view(-1),
        q4.view(-1),
        mask.view(-1),
        n,
        torch.cuda.current_stream(),
    )
    return mask


# The direct MXFP4 codes rebuilt from the shared MXFP8 codes, the source FP4 scales and ``sidecar_pack``'s correction
# bit per value: FP4 rounding of the FP8 value, moved to the other neighbour where the bit is set.
#
# The bit is set only where FP8 rounding lands on an FP4 midpoint; the sign, negative zero included, stays in the FP8
# code. Both operands come straight from finite bf16: the transport changes, never the quantization rule.


@functools.cache
@launcher
def compile_sidecar_unpack():
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    name = "mxfp4_mxfp8_sidecar_unpack_bit_direction_h6144"

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        Q8: fx.Tensor,
        S8: fx.Tensor,
        S4: fx.Tensor,
        Q4: fx.Tensor,
        MASK: fx.Tensor,
        n: fx.Int32,
    ):
        b = fx.block_idx.x * 256 + fx.thread_idx.x
        q8r = bo.create_buffer_resource(Q8, max_size=False, num_records_bytes=n * 32)
        s8r = bo.create_buffer_resource(S8, max_size=False, num_records_bytes=n)
        s4r = bo.create_buffer_resource(S4, max_size=False, num_records_bytes=n)
        q4r = bo.create_buffer_resource(Q4, max_size=False, num_records_bytes=n * 16)
        mr = bo.create_buffer_resource(MASK, max_size=False, num_records_bytes=n * 4)
        e8 = (
            fx.Int32(bo.buffer_load(s8r, b, vec_width=1, dtype=fx.Int8)).to(fx.Int32)
            & 255
        )
        e4 = (
            fx.Int32(bo.buffer_load(s4r, b, vec_width=1, dtype=fx.Int8)).to(fx.Int32)
            & 255
        )
        # unscaled FP8 values times the FP4 / FP8 scale ratio: midpoint comparisons stay normal for tiny bf16 values
        ratio = ((e4 - e8 + 127) << 23).bitcast(fx.Float32)
        mask = fx.Int32(bo.buffer_load(mr, b, vec_width=1, dtype=fx.Int32))
        out = []
        for d in range_constexpr(4):
            words = Vec(bo.buffer_load(q8r, b * 8 + d * 2, vec_width=2, dtype=fx.Int32))
            vals = []
            for w in range_constexpr(2):
                for hi in (False, True):
                    vals.extend(_e4m3x2(fx.Int32(words[w]), fx.Float32(1.0), hi))
            candidate = fx.Int32(0)
            for j in range_constexpr(4):
                candidate = _cvt_pk_fp4(
                    candidate, vals[j * 2], vals[j * 2 + 1], ratio, j
                )
            fixed = fx.Int32(0)
            for j in range_constexpr(8):
                code = (candidate >> (j * 4)) & 15
                # only set mask bits reach the correction; at the seven midpoints FP8 mantissa bit 2 selects upper-even
                # (.75 / 1.75 / 3.5)
                twice_down = (fx.Int32(words[j // 4]) >> ((j % 4) * 8 + 1)) & 2
                other = code + 1 - twice_down
                code = (((mask >> (d * 8 + j)) & 1) != 0).select(other, code)
                fixed = fixed | (code << (j * 4))
            out.append(fixed)
        bo.buffer_store(Vec.from_elements(out, fx.Int32), q4r, b * 4)

    @flyc.jit
    def launch_mxfp4_mxfp8_sidecar_unpack_bit_direction_h6144(
        Q8: fx.Tensor,
        S8: fx.Tensor,
        S4: fx.Tensor,
        Q4: fx.Tensor,
        MASK: fx.Tensor,
        n: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(Q8, S8, S4, Q4, MASK, n).launch(
            grid=((n + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch_mxfp4_mxfp8_sidecar_unpack_bit_direction_h6144


def unpack_mxfp4_sidecar(mask, s4, q8, s8):
    q4 = torch.empty(
        (q8.shape[0], q8.shape[1] // 2), dtype=torch.uint8, device=q8.device
    )
    run_compiled(
        compile_sidecar_unpack(),
        q8.view(-1),
        s8.view(-1),
        s4.view(-1),
        q4.view(-1),
        mask.view(-1),
        s4.numel(),
        torch.cuda.current_stream(),
    )
    return q4
