# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Persistent MXFP8 gate/up GEMM with a fused SwiGLU and MXFP8 epilogue."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import buffer_ops as _buffer_ops
from ...common.device import (
    _acc_read,
    _ceildiv,
    _divmod_nonneg,
    _g2s_thunks,
    _global_swizzle,
    _riffle,
    wait_barrier,
)
from ...common.warm_up import launcher
from ...gemm.kernels.four_wave import (
    _LDS_BUF_BYTES,
    _N_WAVES,
    _PACK,
    _SCALE_A_REGION,
    _SCALE_B_REGION,
    _SCALE_SLOT_BYTES,
    _SCALE_SLOTS,
    BLOCK_K,
    PARENT_M,
    PARENT_N,
    G2SLoaderAsm,
    MfmaRowStationary,
    S2RLoader,
    ScaleGatherLDS,
    ScaleLoaderLDS,
    _Buf,
    _min,
    _s2r_thunks,
    _xcd_swizzle,
)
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
        self.c_idx_fn = c_idx_fn
        self.n_a = n_a
        self.n_b = n_b
        self.out_n = out_n
        self.scale_k1 = out_n // 256
        self.schedule = schedule
        self.cache_modifier = 16 if schedule == "write_through" else 0
        self.qg = lane_id // 16  # the lane's 4-column quarter of a 16-column tile row
        self.r = lane_id % 16
        self.q_rsrc = _buffer_ops.create_buffer_resource(
            Q, max_size=False, num_records_bytes=c_m * out_n
        )
        self.s_rsrc = _buffer_ops.create_buffer_resource(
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
                _buffer_ops.buffer_store(
                    pk,
                    self.q_rsrc,
                    (row * self.out_n + col + j * 16) // 4,
                    cache_modifier=self.cache_modifier,
                )
            _buffer_ops.buffer_store(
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


@launcher
def compile_gate_up(*, tiles, schedule):
    """Return the MXFP8 gate/up launcher with its workgroup tile for fused launches."""
    assert schedule in ("deferred", "early", "single", "write_through")
    K = 6144
    keyed = key_tuple({"schedule": schedule, "tiles": str(tiles)}, SOURCES)
    N_TILES_A, N_TILES_B = tiles
    assert N_TILES_A in (2, 4) and N_TILES_B in (2, 4)
    BLOCK_M = 64 * N_TILES_A
    BLOCK_N = 64 * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    SUB_M = PARENT_M // BLOCK_M  # sub-tiles per parent tile
    SUB_N = PARENT_N // BLOCK_N
    SUB_SPLIT = SUB_M * SUB_N
    assert K % 256 == 0
    K_ITERS = K // BLOCK_K  # even
    UNROLL = 4 if (K_ITERS - 4) % 4 == 0 else 2
    assert (K_ITERS - 4) % UNROLL == 0, K_ITERS
    N_ACCUMS = N_TILES_A * N_TILES_B
    assert (
        LDS_BLOCK_M * BLOCK_K <= _LDS_BUF_BYTES
        and LDS_BLOCK_N * BLOCK_K <= _LDS_BUF_BYTES
    )
    GRID_MAX = 256
    name = f"m31_shared_gate_{schedule}_t{N_TILES_A}x{N_TILES_B}"
    SCALE_SLOTS = _SCALE_SLOTS
    OUT_LDS_BYTES = _N_WAVES * 2 * 16 * 32 * N_TILES_B

    @fx.struct
    class SharedStorage:
        all_lds: fx.Array[fx.Int8, 8 * _LDS_BUF_BYTES, 16]
        scale_lds: fx.Array[fx.Int8, SCALE_SLOTS * _SCALE_SLOT_BYTES, 16]
        out_lds: fx.Array[
            fx.Int8, OUT_LDS_BYTES, 16
        ]  # unused by the gate/up epilogue; keeps the plain kernel's LDS map and occupancy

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
        _base_ptr = base_ptr

        def _buf(idx):
            return _Buf(_base_ptr, idx * _LDS_BUF_BYTES)

        a_cur0, a_cur1, a_next0, a_next1 = _buf(0), _buf(1), _buf(2), _buf(3)
        b_cur0, b_cur1, b_next0, b_next1 = _buf(4), _buf(5), _buf(6), _buf(7)

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        n_pid_m = _ceildiv(c_m, PARENT_M)  # the parent tiles' grid
        n_blocks = _ceildiv(c_n, PARENT_N)
        grid = _min(fx.Int32(n_work), fx.Int32(GRID_MAX))
        my_tiles = (fx.Int32(n_work) - wg + grid - fx.Int32(1)) // grid
        wave_i = wave_id // 2
        wave_j = wave_id % 2
        A_K_STEP = BLOCK_K
        B_K_STEP = 2 * 1024  # preshuffled (16, 16): a 16-row block spans 2 KB per 128 K

        def tile_coords(t):
            """Work item -> (tile_i, tile_j) in this kernel's tile units, the parents in ``_xcd_swizzle``'s order.

            Item ``t = 8 q + x`` is sub-tile ``q % SUB_SPLIT`` of parent ``tile_off + 8 (q / SUB_SPLIT) + x``
            (``tile_off`` a multiple of 8), so a sub-tile launch keeps a workgroup on its XCD's parents; a negative or
            out-of-range index lands beyond M, where the buffer bounds drop its stores."""
            if const_expr(SUB_SPLIT > 1):
                q, x = _divmod_nonneg(t, 8)
                p_intra, sub = _divmod_nonneg(q, SUB_SPLIT)
                parent = fx.Int32(tile_off) + p_intra * 8 + x
            else:
                parent, sub = _divmod_nonneg(t, SUB_SPLIT)
                parent = fx.Int32(tile_off) + parent
            pi, pj = _xcd_swizzle(n_pid_m, n_blocks, parent)
            si, sj = _divmod_nonneg(sub, SUB_N)
            return pi * SUB_M + si, pj * SUB_N + sj

        def tile_bases(ti, tj):
            """The g2s byte bases of a tile's two A halves (row-major) and its gate / up W halves (preshuffled)."""
            gate0 = tj * LDS_BLOCK_N
            return (
                (ti * BLOCK_M) * K,
                (ti * BLOCK_M + LDS_BLOCK_M) * K,
                gate0 * K,
                (gate0 + c_n // 2) * K,
            )

        mfma = MfmaRowStationary(N_TILES_A, N_TILES_B)
        _scale_base_ptr = scale_ptr
        scale_gather = ScaleGatherLDS(
            A_scale,
            B_scale,
            K,
            lane_id,
            wave_id,
            _scale_base_ptr,
            c_m,
            c_n,
            N_TILES_A,
            N_TILES_B,
            fused_gu=True,
        )
        scale_gather.set_wave_base()
        # the two scale slots' LDS addresses, once; the gather's K-block offset rides the uniform soffset
        _gm0_s = (
            scale_gather._wave_base_s,
            fx.as_ir_value(
                fx.Int32(scale_gather._wave_base_s) + fx.Int32(_SCALE_SLOT_BYTES)
            ),
        )
        a_scale_ld = ScaleLoaderLDS(
            N_TILES_A, lane_id, wave_i, _scale_base_ptr, _SCALE_A_REGION
        )
        b_scale_ld = ScaleLoaderLDS(
            N_TILES_B, lane_id, wave_j, _scale_base_ptr, _SCALE_B_REGION
        )

        def _slot(b):
            return fx.Int32(b) % fx.Int32(SCALE_SLOTS)

        gl_off_a = _global_swizzle(lane_id, wave_id, K, N_TILES_A, False)
        gl_off_b = _global_swizzle(lane_id, wave_id, K, N_TILES_B, True)
        a_rsrc = _buffer_ops.create_buffer_resource(
            A, max_size=False, num_records_bytes=c_m * K
        )
        b_rsrc = _buffer_ops.create_buffer_resource(
            B_T, max_size=False, num_records_bytes=c_n * K
        )
        a_g2s = G2SLoaderAsm(a_rsrc, gl_off_a, N_TILES_A, wave_id)
        b_g2s = G2SLoaderAsm(b_rsrc, gl_off_b, N_TILES_B, wave_id)
        a_g2s.set_wave_base(_base_ptr)
        b_g2s.set_wave_base(_base_ptr)
        a_s2r = S2RLoader(wave_i, N_TILES_A)
        b_s2r = S2RLoader(wave_j, N_TILES_B)
        out_n = c_n // 2
        store_sq = _StoreGateUp(
            Q,
            S,
            c_m,
            out_n,
            mfma.idx,
            lane_id,
            N_TILES_A,
            N_TILES_B,
            schedule,
        )

        # a step issues [ac0 (n_a) | bc0 (n_b) | bc1 (n_b) | ac1 (n_a)] loads per wave: at a step's top the previous
        # step's may all be in flight; mid-step the previous step's ac1 and this step's first two batches
        _MAIN_VMCNT = 2 * N_TILES_A + 2 * N_TILES_B
        _SEG2_VMCNT = 2 * N_TILES_A + N_TILES_B

        def _read_scale_thunks(block, holder):
            s = block

            def _r(dst, ld, half, _s=s):
                holder[dst] = ld.read_half(_s, half)

            return [
                lambda: _r(0, a_scale_ld, 0),
                lambda: _r(1, a_scale_ld, 1),
                lambda: _r(2, b_scale_ld, 0),
                lambda: _r(3, b_scale_ld, 1),
            ]

        def _g2s_bases(bases, step):
            a0, a1, b0, b1 = bases
            st = fx.Int32(step)
            return (
                fx.Int32(a0) + st * fx.Int32(A_K_STEP),
                fx.Int32(a1) + st * fx.Int32(A_K_STEP),
                fx.Int32(b0) + st * fx.Int32(B_K_STEP),
                fx.Int32(b1) + st * fx.Int32(B_K_STEP),
            )

        def _one_step(
            parity,
            a0f,
            b0f,
            b1f_in,
            sc,
            accs,
            bufs,
            load,
            gather,
            read_block,
            zero_acc=False,
            extra=None,
        ):
            """One K-step: its MFMAs with the next step's LDS reads and the step after's global loads interleaved.

            Args:
                load: uniform offsets for the two A and B panels.
                gather: even steps fetch scales using m0 and a scalar offset.
                read_block: odd steps read the selected scale slot into VGPRs.
                extra: ``extra(g, c00f, c01f)`` before group g = 0..3 (the accumulators finished so far, else None)
                    returns more thunks for that group: the epilogue of this tile's (c00, c01) pair in the last
                    step, of the previous tile's (c10, c11) pair in the first.
            """
            ac0, ac1, an0, an1, bc0, bc1, bn0, bn1 = bufs
            saR0, saR1, sbC0, sbC1 = sc
            c00f, c01f, c10f, c11f = accs
            _a1 = [None] * N_TILES_A
            _a0n = [None] * N_TILES_A
            _b0n = [None] * N_TILES_B
            _b1n = [None] * N_TILES_B
            a0_off, a1_off, b0_off, b1_off = load
            _scn = [None, None, None, None]
            _rd_scn = _read_scale_thunks(read_block, _scn) if parity == 1 else []
            _sc_gather = (
                []
                if parity == 1
                else [lambda: scale_gather.gather_soff(gather[0], gather[1])]
            )
            ex = extra if extra is not None else (lambda g, c00, c01: ())

            wait_barrier(_MAIN_VMCNT)
            il = _riffle(
                _g2s_thunks(a_g2s, ac0, a0_off, N_TILES_A),
                _s2r_thunks(a_s2r, ac1, _a1, N_TILES_A, False),
            ) + list(ex(0, None, None))
            c00f = mfma.call(
                a0f, b0f, c00f, saR0, sbC0, parity, interleave=il, zero_acc=zero_acc
            )
            il = _riffle(
                _g2s_thunks(b_g2s, bc0, b0_off, N_TILES_B), list(ex(1, c00f, None))
            )
            c01f = mfma.call(
                a0f, b1f_in, c01f, saR0, sbC1, parity, interleave=il, zero_acc=zero_acc
            )
            a1f = _a1

            wait_barrier(_SEG2_VMCNT)
            il = (_riffle(_g2s_thunks(b_g2s, bc1, b1_off, N_TILES_B), _s2r_thunks(a_s2r, an0, _a0n, N_TILES_A, False))
                  + _sc_gather + _rd_scn[:2] + list(ex(2, c00f, c01f)))  # fmt: skip
            c10f = mfma.call(
                a1f, b0f, c10f, saR1, sbC0, parity, interleave=il, zero_acc=zero_acc
            )
            a0nf = _a0n
            il = (
                _riffle(
                    _g2s_thunks(a_g2s, ac1, a1_off, N_TILES_A),
                    _s2r_thunks(b_s2r, bn0, _b0n, N_TILES_B, True)
                    + _s2r_thunks(b_s2r, bn1, _b1n, N_TILES_B, True),
                )
                + _rd_scn[2:]
                + list(ex(3, c00f, c01f))
            )
            c11f = mfma.call(
                a1f, b1f_in, c11f, saR1, sbC1, parity, interleave=il, zero_acc=zero_acc
            )
            b0nf, b1nf = _b0n, _b1n

            sc_next = (_scn[0], _scn[1], _scn[2], _scn[3]) if parity == 1 else sc
            new_bufs = (an0, an1, ac0, ac1, bn0, bn1, bc0, bc1)
            return a0nf, b0nf, b1nf, sc_next, (c00f, c01f, c10f, c11f), new_bufs

        bufs0 = (a_cur0, a_cur1, a_next0, a_next1, b_cur0, b_cur1, b_next0, b_next1)

        n_a = N_TILES_A
        n_b = N_TILES_B
        n_ga = N_TILES_A // _PACK
        n_gb = N_TILES_B // _PACK
        n_sc = 2 * n_ga + 2 * n_gb
        _R = fx.as_ir_value

        def _flat_sc(sc):
            saR0, saR1, sbC0, sbC1 = sc
            return (
                [_R(v) for v in saR0]
                + [_R(v) for v in saR1]
                + [_R(v) for v in sbC0]
                + [_R(v) for v in sbC1]
            )

        def _unflat_sc(flat):
            o = 0
            saR0 = list(flat[o : o + n_ga])
            o += n_ga
            saR1 = list(flat[o : o + n_ga])
            o += n_ga
            sbC0 = list(flat[o : o + n_gb])
            o += n_gb
            sbC1 = list(flat[o : o + n_gb])
            return (saR0, saR1, sbC0, sbC1)

        # ---- prologue: the first tile's steps 0 / 1 and its scale blocks 0 / 1 ----
        t0 = wg
        ti0, tj0 = tile_coords(t0)
        bases0 = tile_bases(ti0, tj0)
        G0 = scale_gather.tile_group(ti0 * BLOCK_M, tj0 * BLOCK_N)
        scale_gather.set_tile_voff(G0)
        scale_gather.gather_soff(_gm0_s[0], 0)
        scale_gather.gather_soff(_gm0_s[1], 256)
        s0 = _g2s_bases(bases0, 0)
        s1 = _g2s_bases(bases0, 1)
        a_g2s.load(a_cur0, s0[0])
        b_g2s.load(b_cur0, s0[2])
        b_g2s.load(b_cur1, s0[3])
        a_g2s.load(a_cur1, s0[1])
        a_g2s.load(a_next0, s1[0])
        b_g2s.load(b_next0, s1[2])
        b_g2s.load(b_next1, s1[3])
        a_g2s.load(a_next1, s1[1])
        # 2 gathers + 32 loads in flight: a_cur0 landed at vmcnt(28), b_cur0 / b_cur1 at 20
        wait_barrier((3 * N_TILES_A) + (4 * N_TILES_B))
        a0_frag = a_s2r.load(a_cur0)
        wait_barrier((3 * N_TILES_A) + (2 * N_TILES_B))
        b0_frag = b_s2r.load(b_cur0, preshuffled=True)
        b1_frag = b_s2r.load(b_cur1, preshuffled=True)
        sc0_saR0, sc0_saR1 = a_scale_ld.read(_slot(0))
        sc0_sbC0, sc0_sbC1 = b_scale_ld.read(_slot(0))
        sc0 = (sc0_saR0, sc0_saR1, sc0_sbC0, sc0_sbC1)
        zero4 = Vec.filled(4, 0.0, fx.Float32)
        c10_prev = [zero4] * N_ACCUMS
        c11_prev = [zero4] * N_ACCUMS

        # ---- the tile loop: state = the tile's step-0 fragments and scale block 0, the previous tile's c10 / c11
        # (their epilogue runs during this tile's first step), the tile indices
        tile_state = (
            [_R(x) for x in a0_frag] + [_R(x) for x in b0_frag] + [_R(x) for x in b1_frag] + _flat_sc(sc0)
            + [_R(x) for x in c10_prev] + [_R(x) for x in c11_prev] + [_R(fx.Int32(t0)), _R(fx.Int32(-1))]
        )  # fmt: skip
        for jt, tstate in range(0, my_tiles, 1, init=tile_state):
            off = 0
            a0f = list(tstate[off : off + n_a])
            off += n_a
            b0f = list(tstate[off : off + n_b])
            off += n_b
            b1f = list(tstate[off : off + n_b])
            off += n_b
            sc = _unflat_sc(tstate[off : off + n_sc])
            off += n_sc
            c10p = list(tstate[off : off + N_ACCUMS])
            off += N_ACCUMS
            c11p = list(tstate[off : off + N_ACCUMS])
            off += N_ACCUMS
            t_cur = fx.Int32(tstate[off])
            t_prev = fx.Int32(tstate[off + 1])
            t_next = t_cur + grid
            ti, tj = tile_coords(t_cur)
            bases = tile_bases(ti, tj)
            G = scale_gather.tile_group(ti * BLOCK_M, tj * BLOCK_N)
            scale_gather.set_tile_voff(G)
            # the next tile (after the last tile one beyond the grid: its rows beyond M read zero, nothing is stored)
            tin, tjn = tile_coords(t_next)
            bases_n = tile_bases(tin, tjn)
            Gn = scale_gather.tile_group(tin * BLOCK_M, tjn * BLOCK_N)
            # the previous tile's pair window (rows beyond M when there is none)
            tip, tjp = tile_coords(t_prev)
            has_prev = t_prev >= fx.Int32(0)
            prev_row1 = fx.arith.select(
                has_prev,
                tip * BLOCK_M + wave_i * (N_TILES_A * 16) + LDS_BLOCK_M,
                fx.Int32(c_m),
            )
            prev_col0 = fx.arith.select(
                has_prev, tjp * LDS_BLOCK_N + wave_j * (N_TILES_B * 16), fx.Int32(0)
            )
            base_row = ti * BLOCK_M + wave_i * (N_TILES_A * 16)
            base_col = tj * LDS_BLOCK_N + wave_j * (N_TILES_B * 16)

            accs = (
                [None] * N_ACCUMS,
                [None] * N_ACCUMS,
                [None] * N_ACCUMS,
                [None] * N_ACCUMS,
            )
            # step 0: zero accumulators; the previous tile's (c10, c11) epilogue: the accumulator reads in groups 0-1
            # (the group-2 MFMAs zero the new c10, group 3 c11), the VGPR math + stores in groups 2-3; gather block 1
            prev_r, prev_m = store_sq.thunks_rm(c10p, c11p, prev_row1, prev_col0)
            n_r1 = (len(prev_r) + 1) // 2
            n_m1 = (len(prev_m) + 1) // 2

            def _prev_extra(g, c00, c01, _r=prev_r, _m=prev_m, _nr=n_r1, _nm=n_m1):
                if const_expr(g == 0):
                    return _r[:_nr]
                if const_expr(g == 1):
                    return _r[_nr:]
                if const_expr(g == 2):
                    return _m[:_nm]
                return _m[_nm:]

            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                0, a0f, b0f, b1f, sc, accs, bufs0, _g2s_bases(bases, 2), (_gm0_s[1], 256), None, zero_acc=True,
                extra=_prev_extra,
            )  # fmt: skip
            # step 1: read block 1
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                1, a0f, b0f, b1f, sc, accs, bufs, _g2s_bases(bases, 3), None, 1
            )
            # the four g2s streams advance by uniform strides and the gather block by 256 B: uniform
            # accumulators, incremented per step, instead of base | (step << s) every K-step
            ka0 = fx.Int32(bases[0]) + fx.Int32(4 * A_K_STEP)
            ka1 = fx.Int32(bases[1]) + fx.Int32(4 * A_K_STEP)
            kb0 = fx.Int32(bases[2]) + fx.Int32(4 * B_K_STEP)
            kb1 = fx.Int32(bases[3]) + fx.Int32(4 * B_K_STEP)
            kg = fx.Int32(512)  # gather block soff at kk=2: block 2 << 8
            init_state = (
                [_R(x) for x in a0f] + [_R(x) for x in b0f] + [_R(x) for x in b1f] + _flat_sc(sc)
                + [_R(x) for x in accs[0]] + [_R(x) for x in accs[1]] + [_R(x) for x in accs[2]] + [_R(x) for x in accs[3]]
                + [_R(ka0), _R(ka1), _R(kb0), _R(kb1), _R(kg)]
            )  # fmt: skip
            for kk, state in range(2, K_ITERS - 2, UNROLL, init=init_state):
                off = 0
                a0f = list(state[off : off + n_a])
                off += n_a
                b0f = list(state[off : off + n_b])
                off += n_b
                b1f = list(state[off : off + n_b])
                off += n_b
                sc = _unflat_sc(state[off : off + n_sc])
                off += n_sc
                c00f = list(state[off : off + N_ACCUMS])
                off += N_ACCUMS
                c01f = list(state[off : off + N_ACCUMS])
                off += N_ACCUMS
                c10f = list(state[off : off + N_ACCUMS])
                off += N_ACCUMS
                c11f = list(state[off : off + N_ACCUMS])
                accs = (c00f, c01f, c10f, c11f)
                bufs = bufs0
                off += N_ACCUMS  # past c11f: the uniform address accumulators
                ka0 = fx.Int32(state[off])
                ka1 = fx.Int32(state[off + 1])
                kb0 = fx.Int32(state[off + 2])
                kb1 = fx.Int32(state[off + 3])
                kg = fx.Int32(state[off + 4])
                for u in range_constexpr(UNROLL):
                    if const_expr(UNROLL == 4):
                        # kk == 2 (mod 4): u 0 gathers an even block (slot 0), u 2 an odd one (slot 1), so
                        # the gather slots fold; the read slots stay runtime
                        lds_off = (ka0, ka1, kb0, kb1)
                        gath = None
                        if const_expr(u % 2 == 0):
                            gath = (
                                _gm0_s[u // 2],
                                kg if u == 0 else kg + fx.Int32(256),
                            )
                        rslot = None
                        if const_expr(u % 2 == 1):
                            # a runtime value: a constant slot makes LLVM split the scale ds_read2st64
                            # into 2 ds_read_b32
                            rslot = (
                                fx.Int32(kk) // fx.Int32(2) + fx.Int32(1 + u // 2)
                            ) % fx.Int32(2)
                    else:
                        kc = fx.Int32(kk) + fx.Int32(u)
                        block = kc // fx.Int32(2) + fx.Int32(1)
                        lds_off = _g2s_bases(bases, kc + fx.Int32(2))
                        gath = None
                        if const_expr(u % 2 == 0):
                            gath = (
                                fx.as_ir_value(
                                    fx.Int32(scale_gather._wave_base_s)
                                    + (block % fx.Int32(2))
                                    * fx.Int32(_SCALE_SLOT_BYTES)
                                ),
                                block * fx.Int32(256),
                            )
                        rslot = None
                        if const_expr(u % 2 == 1):
                            rslot = block % fx.Int32(2)
                    a0f, b0f, b1f, sc, accs, bufs = _one_step(
                        u % 2,
                        a0f,
                        b0f,
                        b1f,
                        sc,
                        accs,
                        bufs,
                        lds_off,
                        gath,
                        rslot,
                    )
                    ka0 = ka0 + fx.Int32(A_K_STEP)
                    ka1 = ka1 + fx.Int32(A_K_STEP)
                    kb0 = kb0 + fx.Int32(B_K_STEP)
                    kb1 = kb1 + fx.Int32(B_K_STEP)
                new_state = (
                    [_R(x) for x in a0f] + [_R(x) for x in b0f] + [_R(x) for x in b1f] + _flat_sc(sc)
                    + [_R(x) for x in accs[0]] + [_R(x) for x in accs[1]] + [_R(x) for x in accs[2]] + [_R(x) for x in accs[3]]
                    + [_R(ka0), _R(ka1), _R(kb0), _R(kb1), _R(kg + fx.Int32(UNROLL * 128))]
                )  # fmt: skip
                state = yield new_state

            off = 0
            a0f = list(state[off : off + n_a])
            off += n_a
            b0f = list(state[off : off + n_b])
            off += n_b
            b1f = list(state[off : off + n_b])
            off += n_b
            sc = _unflat_sc(state[off : off + n_sc])
            off += n_sc
            c00f = list(state[off : off + N_ACCUMS])
            off += N_ACCUMS
            c01f = list(state[off : off + N_ACCUMS])
            off += N_ACCUMS
            c10f = list(state[off : off + N_ACCUMS])
            off += N_ACCUMS
            c11f = list(state[off : off + N_ACCUMS])
            accs = (c00f, c01f, c10f, c11f)
            # step K_ITERS - 2 (even): loads of the next tile's step 0, gather of its block 0
            scale_gather.set_tile_voff(Gn)
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                0,
                a0f,
                b0f,
                b1f,
                sc,
                accs,
                bufs0,
                _g2s_bases(bases_n, 0),
                (_gm0_s[0], 0),
                None,
            )

            # step K_ITERS - 1 (odd): loads of the next tile's step 1, read of its block 0; this tile's (c00, c01)
            # epilogue in groups 2-3 (c00 is final after group 0, c01 after group 1)
            def _last_extra(g, c00, c01):
                # compile-time Python only: no mutable state (the DSL rewriter turns body-level literals into
                # None), every `if` under const_expr
                if const_expr(g < 2):
                    return ()
                ts = store_sq.thunks(c00, c01, base_row, base_col)
                n_h1 = (len(ts) + 1) // 2
                if const_expr(g == 2):
                    return ts[:n_h1]
                return ts[n_h1:]

            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                1,
                a0f,
                b0f,
                b1f,
                sc,
                accs,
                bufs,
                _g2s_bases(bases_n, 1),
                None,
                0,
                extra=_last_extra,
            )
            new_tile_state = (
                [_R(x) for x in a0f] + [_R(x) for x in b0f] + [_R(x) for x in b1f] + _flat_sc(sc)
                + [_R(x) for x in accs[2]] + [_R(x) for x in accs[3]] + [_R(t_next), _R(t_cur)]
            )  # fmt: skip
            tstate = yield new_tile_state

        # ---- epilogue: the last tile's c10 / c11 pair ----
        off = n_a + 2 * n_b + n_sc
        c10_last = list(tstate[off : off + N_ACCUMS])
        off += N_ACCUMS
        c11_last = list(tstate[off : off + N_ACCUMS])
        off += N_ACCUMS
        t_last = fx.Int32(tstate[off + 1])
        til, tjl = tile_coords(t_last)
        last_row1 = til * BLOCK_M + wave_i * (N_TILES_A * 16) + LDS_BLOCK_M
        last_col0 = tjl * LDS_BLOCK_N + wave_j * (N_TILES_B * 16)
        for t in store_sq.thunks(c10_last, c11_last, last_row1, last_col0):
            t()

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
    launch_shared_dense_gateup_mxfp8.sub_split = SUB_SPLIT
    launch_shared_dense_gateup_mxfp8.tile = workgroup_tile
    launch_shared_dense_gateup_mxfp8.lds_bytes = (
        8 * _LDS_BUF_BYTES,
        SCALE_SLOTS * _SCALE_SLOT_BYTES,
        OUT_LDS_BYTES,
    )
    return launch_shared_dense_gateup_mxfp8
