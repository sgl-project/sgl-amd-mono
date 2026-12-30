# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/moe/mxfp4_h6144_i768_e128_top4/mxfp8/shared_dense_4wave.py
"""Persistent MXFP8 gate/up GEMM with a fused SwiGLU and MXFP8 epilogue."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common.device import _acc_read
from ...common.warm_up import launcher
from ...gemm.kernels.four_wave import _min, four_wave_tile
from .shared import _swiglu
from .shared_quant import _e8m0_fp8, _fp8

SOURCES = kernel_sources(__name__)


def _scale_off(m, g, scale_k1):
    """Byte of (row m, group g) in AITER's shuffled scale layout [M/32, K/256, KLane 4, NLane 16, KPack 2, MPack 2]."""
    return (
        ((((m // 32) * scale_k1 + g // 8) * 4 + g % 4) * 16 + m % 16) * 2 + (g % 8) // 4
    ) * 2 + (m % 32) // 16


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
