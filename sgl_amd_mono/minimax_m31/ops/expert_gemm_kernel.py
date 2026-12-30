# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/gemm1_a4w4_bm128_half_rows.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/gemm2_a4w4_bm128_epilogue_groups.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/gemm12_a4w4.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/gemm12_a4w4_shared_a8w8.py
"""The two routed-expert MXFP4 matrix products, separate or in one launch."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T as _T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from .device import (
    G2SLoader,
    S2RLoader,
    _as_f32,
    _asm_void,
    _Buf,
    _g2s_thunks,
    _maxf_nn,
    _riffle,
    wait_barrier,
)
from .expert_common import (
    _MFMA_RESULT_WAIT,
    _N_WAVES,
    _NUM_XCDS,
    _SCALE_A_REGION,
    _SCALE_B_REGION,
    _SCALE_LDS_BYTES,
    _SCALE_SLOT_BYTES,
    _SCALE_SLOTS,
    _STORE_CPOL,
    BLOCK_K,
    CLAIM_COUNTERS,
    N_XCDS,
    READY_STRIDE,
    SC1,
    Mfma16x16x128Fp4,
    MfmaRowStationaryFp4,
    ScaleGatherMoE,
    ScaleLoaderLDS,
    _bf16x2,
    _buffer_atomic_add,
    _cu_count,
    _cvt_pk_fp4,
    _divmod_nonneg,
    _e8m0_pair,
    _flat_frag,
    _fmax3_abs,
    _lds_load_vec,
    _lds_store_vec,
    _min,
    _permlane16_swap,
    _s2r_thunks,
    _swiglu_oai_x4,
    _swizzled_col,
    _unflat_frag,
    _v2i32,
    down_offsets,
    global_atomic_add_agent,
    packed_w4_offset,
    poll_ready,
    wait_ready_from,
)
from .warm_up import launcher

SOURCES = kernel_sources(__name__)


# MXFP4 gate/up, SwiGLU and requantization with 128 or 256 sorted rows.
#
# A tile whose midpoint is padding skips upper-half arithmetic and stores. Both
# bodies issue the same loads so the vmcnt waits and ready counts stay identical.
# The next tile's nine prologue groups overlap three or seven epilogue blocks.


@launcher
def compile_moe_gemm1_mxfp4_h6144_i768(
    *, E: int, BLOCK_M: int, signal: bool = False, w13_nt: bool | None = None
):
    """The persistent launcher: one workgroup per CU, ``grid_size`` = the tile map's size.

    Args:
        signal: build the body for the fused launch (``launch.tile``): write-through stores, and each tile counted in
            its m-block's ready counter at the next tile's tail wait (the last tile after the loop's final wait).
    """
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    H, I = 6144, 768  # noqa: E741
    _w13_nt = False if w13_nt is None else bool(w13_nt)
    assert BLOCK_M in (128, 256)
    N_CTAS = _cu_count()
    assert N_CTAS % N_XCDS == 0, N_CTAS
    K = H
    BLOCK_K_BYTES = BLOCK_K
    BLOCK_N = 256  # 128 gate cols + the matching 128 up cols
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_TILES_A = LDS_BLOCK_M // 2 // 16  # 16-row tiles per wave per LDS half
    N_TILES_B = LDS_BLOCK_N // 2 // 16  # = 4

    assert K % 256 == 0 and I % LDS_BLOCK_N == 0
    K_ITERS = (K // 2) // BLOCK_K  # fp4: 256 K per 128-B step
    UNROLL = 4 if (K_ITERS - 4) % 4 == 0 else 2
    assert K_ITERS >= 4 and (K_ITERS - 4) % UNROLL == 0, K_ITERS
    N_ACCUMS = N_TILES_A * N_TILES_B
    K_BYTES = K // 2
    N_BITS = (I // 128 - 1).bit_length()
    N0 = I // 16  # 16-column (gate + up) groups per expert

    a_lds_size = LDS_BLOCK_M * BLOCK_K_BYTES
    b_lds_size = LDS_BLOCK_N * BLOCK_K_BYTES
    A_BUFS = 4 * a_lds_size
    LDS_TILES_BYTES = A_BUFS + 4 * b_lds_size

    A_WAVE_GROUPS = N_TILES_A // 2  # groups per wave per LDS half
    A_HALF_GROUPS = LDS_BLOCK_M // 32
    B_WAVE_GROUPS = 4  # consecutive groups per wave quarter
    B_HALF_GROUPS = 2  # quarter block b -> group G + b (via (b//2)*2 + b%2)
    SCALE_COLS_OUT = I // 32  # e8m0 per output row
    OUT_SC_BLOCKS_PER_ROW32 = SCALE_COLS_OUT // 8
    W_BYTES = (2 * I) * K_BYTES
    assert W_BYTES <= 0xFFFFFFFF, "buffer resources address 4 GB"

    @fx.struct
    class SharedStorage:
        all_lds: fx.Array[fx.Int8, LDS_TILES_BYTES, 16]
        scale_lds: fx.Array[fx.Int8, _SCALE_LDS_BYTES, 16]
        claim: fx.Array[fx.Int32, 4, 16]

    STORE_KW = {"cache_modifier": SC1} if signal else {}

    @flyc.jit
    def tile(
        _base_ptr,
        _scale_lds_ptr,
        claim_slot,
        bx,
        A,
        W13,
        OUT_Q,
        A_scale,
        W13_scale,
        OUT_scale,
        sorted_ids,
        sorted_expert_ids,
        n_tokens,
        num_m_blocks,
        a_scale_bytes,
        tile_map_t,
        grid_size,
        ready,
    ):
        """Workgroup ``bx``'s persistent tile loop on its LDS tiles (``_base_ptr``), scale slots (``_scale_lds_ptr``)
        and claim words (``claim_slot``); with ``signal``, ``ready`` holds the fused launch's m-block counters."""

        a_cur0 = _Buf(_base_ptr, 0 * a_lds_size)
        a_cur1 = _Buf(_base_ptr, 1 * a_lds_size)
        a_next0 = _Buf(_base_ptr, 2 * a_lds_size)
        a_next1 = _Buf(_base_ptr, 3 * a_lds_size)
        b_cur0 = _Buf(_base_ptr, A_BUFS + 0 * b_lds_size)
        b_cur1 = _Buf(_base_ptr, A_BUFS + 1 * b_lds_size)
        b_next0 = _Buf(_base_ptr, A_BUFS + 2 * b_lds_size)
        b_next1 = _Buf(_base_ptr, A_BUFS + 3 * b_lds_size)
        bufs0 = (a_cur0, a_cur1, a_next0, a_next1, b_cur0, b_cur1, b_next0, b_next1)

        tid = fx.thread_idx.x
        lane_id = tid % 64
        wave_id = tid // 64
        wave_i = wave_id // 2
        wave_j = wave_id % 2

        ids_rsrc = bo.create_buffer_resource(
            sorted_ids, max_size=False, num_records_bytes=num_m_blocks * (BLOCK_M * 4)
        )
        eid_rsrc = bo.create_buffer_resource(
            sorted_expert_ids, max_size=False, num_records_bytes=num_m_blocks * 4
        )
        # tile_map[grid_size] = valid entries; XCD x (workgroup w runs on XCD w % 8) claims its run [x * per_xcd,
        # min((x + 1) * per_xcd, valid)) through tile_map[grid_size - CLAIM_COUNTERS + x] (-1 from the tile map)
        tm_rsrc = bo.create_buffer_resource(
            tile_map_t, max_size=False, num_records_bytes=(grid_size + 1) * 4
        )
        xcd = bx % N_XCDS
        n_valid = fx.Int32(
            bo.buffer_load(
                tm_rsrc, grid_size, vec_width=1, dtype=fx.Int32, is_scalar=True
            )
        )
        per_xcd = (n_valid + fx.Int32(N_XCDS - 1)) // fx.Int32(N_XCDS)
        run_lo = xcd * per_xcd
        run_n = _min(per_xcd, n_valid - run_lo)
        # only thread 0 is in range: one claim per workgroup
        claim_off = (tid == 0).select(
            (grid_size - CLAIM_COUNTERS + xcd) * fx.Int32(4), fx.Int32(0x7FFFFFF0)
        )

        def _entry_of(c):
            """Tile-map entry of a claimed counter value c (uniform; run index c + 1), -1 past the run."""
            t = c + fx.Int32(1)
            ok = t < run_n
            e = fx.Int32(
                bo.buffer_load(
                    tm_rsrc,
                    ok.select(run_lo + t, fx.Int32(0)),
                    vec_width=1,
                    dtype=fx.Int32,
                    is_scalar=True,
                )
            )
            return ok.select(e, fx.Int32(-1))

        def _expert_of(entry):
            tile_i = (entry >= 0).select(entry >> N_BITS, fx.Int32(0))
            return fx.Int32(
                bo.buffer_load(
                    eid_rsrc, tile_i, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )

        def _a_offsets(entry):
            """Per-lane gathered A offsets of both LDS halves (sorted ids loads)."""
            m_base = (entry >= 0).select(entry >> N_BITS, fx.Int32(0)) * BLOCK_M
            offs = []
            for half in range_constexpr(2):
                for rnd in range_constexpr(N_TILES_A):
                    row = lane_id // 8 + wave_id * 8 + rnd * (_N_WAVES * 8)
                    col = (lane_id % 8) * 16
                    sid = fx.Int32(
                        bo.buffer_load(
                            ids_rsrc,
                            m_base + half * LDS_BLOCK_M + row,
                            vec_width=1,
                            dtype=fx.Int32,
                        )
                    )
                    # padded rows: tok == n_tokens -> OOB -> zeros
                    tok = sid & fx.Int32(0x00FFFFFF)
                    offs.append(tok * fx.Int32(K_BYTES) + _swizzled_col(row, col))
            return offs

        class _Tile:
            """Loaders and addresses of one tile (entry, its expert, its A offsets)."""

            def __init__(self, entry, expert, a_offs, live=True):
                """``live`` False: every load of the tile is out of range (no memory
                traffic; the loop exits before anything reads the LDS)."""
                self.entry = entry
                tile_i = entry >> N_BITS
                self.tile_j = entry & ((1 << N_BITS) - 1)
                self.m_base = tile_i * BLOCK_M
                weight_group0 = self.tile_j * fx.Int32(LDS_BLOCK_N // 16)
                group0 = expert * fx.Int32(N0) + weight_group0

                def _b_offsets(gu):
                    offs = []
                    for rnd in range_constexpr(N_TILES_B):
                        row = lane_id % 8 + wave_id * 8 + rnd * (_N_WAVES * 8)
                        col = (lane_id // 8) * 16
                        # a16w4 order: gate block g at 2g, its up block at 2g + 1
                        blk = (weight_group0 + fx.Int32(row // 16)) * fx.Int32(
                            2
                        ) + fx.Int32(gu)
                        offs.append(
                            blk * fx.Int32(K_BYTES * 16) + packed_w4_offset(row, col)
                        )
                    return offs

                self.scale_gather = ScaleGatherMoE(
                    A_scale,
                    W13_scale,
                    K,
                    lane_id,
                    wave_id,
                    _scale_lds_ptr,
                    a_scale_bytes * live,
                    E * 2 * I * (K // 32) * live,
                    A_WAVE_GROUPS,
                    A_HALF_GROUPS,
                    B_WAVE_GROUPS,
                    B_HALF_GROUPS,
                )
                self.scale_gather.set_wave_base(self.m_base, group0 * fx.Int32(32))
                a_rsrc = bo.create_buffer_resource(
                    A, max_size=False, num_records_bytes=n_tokens * K_BYTES * live
                )
                b_rsrc = bo.create_buffer_resource(
                    W13,
                    max_size=False,
                    num_records_bytes=fx.Int32(W_BYTES) * live,
                    base_byte_offset=fx.Int64(expert) * W_BYTES,
                )
                self.a0 = G2SLoader(a_rsrc, a_offs[:N_TILES_A], N_TILES_A, wave_id)
                self.a1 = G2SLoader(a_rsrc, a_offs[N_TILES_A:], N_TILES_A, wave_id)
                self.b0 = G2SLoader(
                    b_rsrc, _b_offsets(0), N_TILES_B, wave_id, non_temporal=_w13_nt
                )
                self.b1 = G2SLoader(
                    b_rsrc, _b_offsets(1), N_TILES_B, wave_id, non_temporal=_w13_nt
                )
                for ld in (self.a0, self.a1, self.b0, self.b1):
                    ld.set_wave_base(_base_ptr)

            def prologue_groups(self):
                """Scale blocks 0-2 and K steps 0, 1 into the cur / next buffers as groups of thunks, in the issue order
                the loop-top waits count."""
                sg = self.scale_gather
                return [
                    [
                        lambda: sg.gather(0, _slot(0)),
                        lambda: sg.gather(1, _slot(1)),
                        lambda: sg.gather(2, _slot(2)),
                    ],
                    [lambda: self.a0.load(a_cur0, fx.Int32(0 * A_K_STEP))],
                    [lambda: self.b0.load(b_cur0, fx.Int32(0 * B_K_STEP))],
                    [lambda: self.b1.load(b_cur1, fx.Int32(0 * B_K_STEP))],
                    [lambda: self.a1.load(a_cur1, fx.Int32(0 * A_K_STEP))],
                    [lambda: self.a0.load(a_next0, fx.Int32(1 * A_K_STEP))],
                    [lambda: self.b0.load(b_next0, fx.Int32(1 * B_K_STEP))],
                    [lambda: self.b1.load(b_next1, fx.Int32(1 * B_K_STEP))],
                    [lambda: self.a1.load(a_next1, fx.Int32(1 * A_K_STEP))],
                ]

            def prologue(self):
                for grp in self.prologue_groups():
                    for th in grp:
                        th()

        A_K_STEP = BLOCK_K_BYTES
        B_K_STEP = 2 * 1024  # 128 B of K = two 1 KB blocks

        def _slot(g):
            return fx.Int32(g) % fx.Int32(_SCALE_SLOTS)

        _scale_base_ptr = _scale_lds_ptr

        def _publish(i, v):
            """LDS claim word i <- v (thread 0 hands a claimed index to the waves)."""
            claim_slot[i] = v

        out_rsrc = bo.create_buffer_resource(
            OUT_Q, max_size=False, num_records_bytes=num_m_blocks * (BLOCK_M * (I // 2))
        )
        osc_rsrc = bo.create_buffer_resource(
            OUT_scale,
            max_size=False,
            num_records_bytes=num_m_blocks * (BLOCK_M * SCALE_COLS_OUT),
        )
        g = lane_id // 16
        r16 = lane_id % 16

        # ---- first claim (exposed once per workgroup) ----
        first = _buffer_atomic_add(tm_rsrc, claim_off, 1)
        if tid == 0:
            _publish(0, first)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        entry = _entry_of(
            fx.Int32(
                _rocdl.readfirstlane(_T.i32, fx.as_ir_value(fx.Int32(claim_slot[0])))
            )
        )
        expert = _expert_of(entry)
        a_offs = _a_offsets(entry)
        if entry >= 0:
            _Tile(entry, expert, a_offs).prologue()

        # ``half`` is a Python constant: the runtime dispatch below emits two bodies with the prologue's G2S load counts
        def _run_tile(entry, expert, a_offs, prev_mb=None, half=False):
            """One tile (its prologue already issued); claims, prepares and issues the next tile's prologue and returns
            its (entry, expert, A offsets). The tile's objects live here: pre-loop objects whose methods the loop
            body called would become loop-carried state of the scf.while."""
            tile = _Tile(entry, expert, a_offs)
            a0_g2s, a1_g2s, b0_g2s, b1_g2s = tile.a0, tile.a1, tile.b0, tile.b1
            scale_gather = tile.scale_gather
            a_scale_ld = ScaleLoaderLDS(
                N_TILES_A, lane_id, wave_i, _scale_base_ptr, _SCALE_A_REGION
            )
            b_scale_ld = ScaleLoaderLDS(
                N_TILES_B, lane_id, wave_j, _scale_base_ptr, _SCALE_B_REGION
            )
            a_s2r = S2RLoader(wave_i, N_TILES_A)
            b_s2r = S2RLoader(wave_j, N_TILES_B)
            mfma = MfmaRowStationaryFp4(N_TILES_A, N_TILES_B)

            # gathers + a_cur0 landed: b0/b1/a1 + the 4 next batches may fly
            wait_barrier((3 * N_TILES_A) + (4 * N_TILES_B))
            a0_frag = a_s2r.load_halves(a_cur0)
            # b_cur0 and b_cur1 landed: a1 + the 4 next batches may fly
            wait_barrier((3 * N_TILES_A) + (2 * N_TILES_B))
            b0_frag = b_s2r.load_halves(b_cur0, preshuffled=True)
            b1_frag = b_s2r.load_halves(b_cur1, preshuffled=True)

            sc0_saR0, sc0_saR1 = a_scale_ld.read(_slot(0))
            sc0_sbC0, sc0_sbC1 = b_scale_ld.read(_slot(0))
            sc0 = (sc0_saR0, sc0_saR1, sc0_sbC0 + sc0_sbC1)

            def _top_vmcnt(k2):
                return 2 * N_TILES_A + 2 * N_TILES_B + 1  # fp4: a gather every step

            def _seg2_vmcnt(k2):
                return 2 * N_TILES_A + N_TILES_B + 1

            _STEP0_VMCNT = 2 * N_TILES_A + 2 * N_TILES_B
            _STEP0_SEG2_VMCNT = 2 * N_TILES_A + N_TILES_B

            def _read_scale_thunks(kc_idx, holder):
                s = _slot(fx.Int32(kc_idx))

                def _r(dst, ld, half, _s=s):
                    holder[dst] = ld.read_half(_s, half)

                return [
                    lambda: _r(0, a_scale_ld, 0),
                    lambda: _r(1, a_scale_ld, 1),
                    lambda: _r(2, b_scale_ld, 0),
                    lambda: _r(3, b_scale_ld, 1),
                ]

            def _one_step(
                kc,
                k2,
                a0f,
                b0f,
                b1f_in,
                sc,
                accs,
                bufs,
                zero_acc=False,
                top_vmcnt=None,
                seg2_vmcnt=None,
            ):
                kc_i = fx.Int32(kc)
                top_vmcnt = _top_vmcnt(k2) if top_vmcnt is None else top_vmcnt
                seg2_vmcnt = _seg2_vmcnt(k2) if seg2_vmcnt is None else seg2_vmcnt
                ac0, ac1, an0, an1, bc0, bc1, bn0, bn1 = bufs
                saR0, saR1, sbC = sc
                c00f, c01f, c10f, c11f = accs

                _a1 = [None] * N_TILES_A
                _a0n = [None] * N_TILES_A
                _b0n = [None] * N_TILES_B
                _b1n = [None] * N_TILES_B
                a_off = (kc_i + fx.Int32(2)) * fx.Int32(A_K_STEP)
                b_off = (kc_i + fx.Int32(2)) * fx.Int32(B_K_STEP)

                _scn = [None, None, None, None]  # type: list
                _rd_scn = _read_scale_thunks(kc_i + fx.Int32(1), _scn)
                _gk = _min(kc_i + fx.Int32(3), fx.Int32(K_ITERS - 1))
                _sc_gather = [lambda: scale_gather.gather(_gk, _slot(_gk))]

                wait_barrier(top_vmcnt)
                if const_expr(half):
                    # overlap a0+b0 under c00f, then b1+gather+a1+all S2R under c01f (identical vmcnt)
                    il = (
                        _g2s_thunks(a0_g2s, ac0, a_off, N_TILES_A)
                        + _g2s_thunks(b0_g2s, bc0, b_off, N_TILES_B)
                        + _rd_scn[:2]
                        + [lambda: fx.rocdl.s_waitcnt(vmcnt=seg2_vmcnt, lgkmcnt=0)]
                    )
                    c00f = mfma.call(
                        a0f,
                        b0f,
                        c00f,
                        saR0,
                        sbC,
                        0,
                        k2,
                        interleave=il,
                        zero_acc=zero_acc,
                    )
                    wait_barrier(seg2_vmcnt)
                    il = (
                        _riffle(
                            _g2s_thunks(b1_g2s, bc1, b_off, N_TILES_B)
                            + _sc_gather
                            + _g2s_thunks(a1_g2s, ac1, a_off, N_TILES_A),
                            _s2r_thunks(a_s2r, an0, _a0n, N_TILES_A, False)
                            + _s2r_thunks(b_s2r, bn0, _b0n, N_TILES_B, True)
                            + _s2r_thunks(b_s2r, bn1, _b1n, N_TILES_B, True),
                        )
                        + _rd_scn[2:]
                        + [
                            lambda: fx.rocdl.s_waitcnt(
                                vmcnt=_top_vmcnt(1 - k2), lgkmcnt=0
                            )
                        ]
                    )
                    c01f = mfma.call(
                        a0f,
                        b1f_in,
                        c01f,
                        saR0,
                        sbC,
                        1,
                        k2,
                        interleave=il,
                        zero_acc=zero_acc,
                    )
                    a0nf = _a0n
                    b0nf = _b0n
                    b1nf = _b1n
                    c10f = c00f
                    c11f = c01f
                else:
                    il = (
                        _riffle(
                            _g2s_thunks(a0_g2s, ac0, a_off, N_TILES_A),
                            _s2r_thunks(a_s2r, ac1, _a1, N_TILES_A, False),
                        )
                        + _rd_scn[:2]
                    )
                    c00f = mfma.call(
                        a0f,
                        b0f,
                        c00f,
                        saR0,
                        sbC,
                        0,
                        k2,
                        interleave=il,
                        zero_acc=zero_acc,
                    )

                    il = _riffle(
                        _g2s_thunks(b0_g2s, bc0, b_off, N_TILES_B), _rd_scn[2:]
                    )
                    # the second half's wait also under c01f's MFMAs (the barrier keeps its own): it overlaps them
                    il += [lambda: fx.rocdl.s_waitcnt(vmcnt=seg2_vmcnt, lgkmcnt=0)]
                    c01f = mfma.call(
                        a0f,
                        b1f_in,
                        c01f,
                        saR0,
                        sbC,
                        1,
                        k2,
                        interleave=il,
                        zero_acc=zero_acc,
                    )
                    a1f = _a1

                    wait_barrier(seg2_vmcnt)
                    il = (
                        _riffle(
                            _g2s_thunks(b1_g2s, bc1, b_off, N_TILES_B),
                            _s2r_thunks(a_s2r, an0, _a0n, N_TILES_A, False),
                        )
                        + _sc_gather
                    )
                    c10f = mfma.call(
                        a1f,
                        b0f,
                        c10f,
                        saR1,
                        sbC,
                        0,
                        k2,
                        interleave=il,
                        zero_acc=zero_acc,
                    )
                    a0nf = _a0n

                    il = _riffle(
                        _g2s_thunks(a1_g2s, ac1, a_off, N_TILES_A),
                        _s2r_thunks(b_s2r, bn0, _b0n, N_TILES_B, True)
                        + _s2r_thunks(b_s2r, bn1, _b1n, N_TILES_B, True),
                    )
                    # likewise the next step's top wait under c11f's MFMAs
                    il += [
                        lambda: fx.rocdl.s_waitcnt(vmcnt=_top_vmcnt(1 - k2), lgkmcnt=0)
                    ]
                    c11f = mfma.call(
                        a1f,
                        b1f_in,
                        c11f,
                        saR1,
                        sbC,
                        1,
                        k2,
                        interleave=il,
                        zero_acc=zero_acc,
                    )
                    b0nf = _b0n
                    b1nf = _b1n

                sc_next = (_scn[0], _scn[1], _scn[2] + _scn[3])
                new_bufs = (an0, an1, ac0, ac1, bn0, bn1, bc0, bc1)
                return a0nf, b0nf, b1nf, sc_next, (c00f, c01f, c10f, c11f), new_bufs

            def _swap_bufs(bufs):
                ac0, ac1, an0, an1, bc0, bc1, bn0, bn1 = bufs
                return (an0, an1, ac0, ac1, bn0, bn1, bc0, bc1)

            n_a = 2 * N_TILES_A
            n_b = 2 * N_TILES_B
            n_ga = N_TILES_A // 2
            n_sc = 2 * n_ga + N_TILES_B
            _R = fx.as_ir_value

            def _flat_sc(sc):
                saR0, saR1, sbC = sc
                return (
                    [_R(v) for v in saR0] + [_R(v) for v in saR1] + [_R(v) for v in sbC]
                )

            def _unflat_sc(flat):
                o = 0
                saR0 = list(flat[o : o + n_ga])
                o += n_ga
                saR1 = list(flat[o : o + n_ga])
                o += n_ga
                sbC = list(flat[o : o + N_TILES_B])
                return (saR0, saR1, sbC)

            _accs0 = tuple([None] * N_ACCUMS for _ in range(4))
            a0f, b0f, b1f, sc, accs, _ = _one_step(
                0,
                0,
                a0_frag,
                b0_frag,
                b1_frag,
                sc0,
                _accs0,
                bufs0,
                zero_acc=True,
                top_vmcnt=_STEP0_VMCNT,
                seg2_vmcnt=_STEP0_SEG2_VMCNT,
            )
            a0f, b0f, b1f, sc, accs, _ = _one_step(
                1, 1, a0f, b0f, b1f, sc, accs, _swap_bufs(bufs0)
            )

            init_state = (
                _flat_frag(a0f)
                + _flat_frag(b0f)
                + _flat_frag(b1f)
                + _flat_sc(sc)
                + [_R(x) for x in accs[0]]
                + [_R(x) for x in accs[1]]
                + [_R(x) for x in accs[2]]
                + [_R(x) for x in accs[3]]
            )
            for kk, state in range(  # type: ignore[call-overload]
                2, K_ITERS - 2, UNROLL, init=init_state
            ):
                off = 0
                a0f = _unflat_frag(state[off : off + n_a], N_TILES_A)
                off += n_a
                b0f = _unflat_frag(state[off : off + n_b], N_TILES_B)
                off += n_b
                b1f = _unflat_frag(state[off : off + n_b], N_TILES_B)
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
                off += N_ACCUMS
                accs = (c00f, c01f, c10f, c11f)

                bufs = bufs0
                for u in range_constexpr(UNROLL):
                    a0f, b0f, b1f, sc, accs, bufs = _one_step(
                        kk + u, u % 2, a0f, b0f, b1f, sc, accs, bufs
                    )

                new_state = (
                    _flat_frag(a0f)
                    + _flat_frag(b0f)
                    + _flat_frag(b1f)
                    + _flat_sc(sc)
                    + [_R(x) for x in accs[0]]
                    + [_R(x) for x in accs[1]]
                    + [_R(x) for x in accs[2]]
                    + [_R(x) for x in accs[3]]
                )
                state = yield new_state

            off = 0
            a0_frag = _unflat_frag(state[off : off + n_a], N_TILES_A)
            off += n_a
            b0_frag = _unflat_frag(state[off : off + n_b], N_TILES_B)
            off += n_b
            b1_frag = _unflat_frag(state[off : off + n_b], N_TILES_B)
            off += n_b
            sc = _unflat_sc(state[off : off + n_sc])
            off += n_sc
            c00_frag = list(state[off : off + N_ACCUMS])
            off += N_ACCUMS
            c01_frag = list(state[off : off + N_ACCUMS])
            off += N_ACCUMS
            c10_frag = list(state[off : off + N_ACCUMS])
            off += N_ACCUMS
            c11_frag = list(state[off : off + N_ACCUMS])
            off += N_ACCUMS

            # Tail step K_ITERS - 2 (no gather; reads the last scale block)
            saR0, saR1, sbC = sc
            _scn = [None, None, None, None]  # type: list
            _rd_scn = _read_scale_thunks(fx.Int32(K_ITERS - 1), _scn)
            _a1 = [None] * N_TILES_A
            wait_barrier((2 * N_TILES_A) + (2 * N_TILES_B))
            # claim the next tile now (thread 0; younger than every load the
            # remaining waits count, so they can only over-wait on it)
            nxt = _buffer_atomic_add(tm_rsrc, claim_off, 1)
            il = (
                [] if half else _s2r_thunks(a_s2r, a_cur1, _a1, N_TILES_A, False)
            ) + _rd_scn
            c00_frag = mfma.call(
                a0_frag, b0_frag, c00_frag, saR0, sbC, 0, 0, interleave=il
            )
            a1_frag = _a1
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag, saR0, sbC, 1, 0)
            _a0n = [None] * N_TILES_A
            _b0n = [None] * N_TILES_B
            _b1n = [None] * N_TILES_B
            wait_barrier(1 * N_TILES_A)
            il = (
                _s2r_thunks(a_s2r, a_next0, _a0n, N_TILES_A, False)
                + _s2r_thunks(b_s2r, b_next0, _b0n, N_TILES_B, True)
                + _s2r_thunks(b_s2r, b_next1, _b1n, N_TILES_B, True)
            )
            if const_expr(not half):
                c10_frag = mfma.call(
                    a1_frag, b0_frag, c10_frag, saR1, sbC, 0, 0, interleave=il
                )
            else:
                for th in il:
                    th()
                c10_frag = c00_frag
            if const_expr(not half):
                c11_frag = mfma.call(a1_frag, b1_frag, c11_frag, saR1, sbC, 1, 0)
            else:
                c11_frag = c01_frag
            a0_frag = _a0n
            b0_frag = _b0n
            b1_frag = _b1n

            # Tail step K_ITERS - 1 (its A half 1 sits in a_next1)
            _a1 = [None] * N_TILES_A
            wait_barrier(0)
            if tid == 0:
                _publish(1, nxt)
            if const_expr(signal):
                # every wave's loads and stores so far have completed, the previous
                # tile's stores included: count its block (4 waves) at no extra wait
                if tid == 0:
                    if prev_mb >= 0:
                        global_atomic_add_agent(
                            ready + fx.Int64(prev_mb * READY_STRIDE), 4
                        )
            saR0, saR1, sbC = (_scn[0], _scn[1], _scn[2] + _scn[3])
            il = [] if half else _s2r_thunks(a_s2r, a_next1, _a1, N_TILES_A, False)
            c00_frag = mfma.call(
                a0_frag, b0_frag, c00_frag, saR0, sbC, 0, 1, interleave=il
            )
            a1_frag = _a1
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag, saR0, sbC, 1, 1)
            c00_frag = mfma.hold(c00_frag)
            if const_expr(not half):
                c10_frag = mfma.call(a1_frag, b0_frag, c10_frag, saR1, sbC, 0, 1)
            else:
                c10_frag = c00_frag
            c01_frag = mfma.hold(c01_frag)
            if const_expr(not half):
                c11_frag = mfma.call(a1_frag, b1_frag, c11_frag, saR1, sbC, 1, 1)
            else:
                c11_frag = c01_frag
            c10_frag = mfma.hold(c10_frag)
            c11_frag = mfma.hold(c11_frag, wait=_MFMA_RESULT_WAIT)

            # every wave is done with the tile's LDS; the claim is visible
            wait_barrier(0)
            entry_n = _entry_of(
                fx.Int32(
                    _rocdl.readfirstlane(
                        _T.i32, fx.as_ir_value(fx.Int32(claim_slot[1]))
                    )
                )
            )
            expert_n = _expert_of(entry_n)
            a_offs_n = _a_offsets(entry_n)

            # ---- epilogue: swiglu-OAI + MXFP4 quant, sorted-row output ----
            col_base = tile.tile_j * LDS_BLOCK_N + wave_j * (N_TILES_B * 16)
            colgrp_base = col_base // 32

            def _epilogue(c_gate, c_up, base_row, inter=(), defer=False):
                """One quadrant pair (rows base_row + ti*16 + r16, the wave's 64 gate columns), row tiles in pairs
                (2 tp, 2 tp + 1) sharing the e8m0 exchange. ``inter[k]``: thunks run after the k-th (p, ti) block's
                SwiGLU. ``defer``: return the stores as thunks and fence each block (the inter thunks carry the next
                tile's prologue loads; unfenced, the scheduler bunches them and they stall at issue)."""
                stores = []
                k_it = 0
                for p in range_constexpr(N_TILES_B // 2):  # 32-col group p
                    colgrp = colgrp_base + p
                    sc_in_block = (colgrp % 4) * 64 + r16 * 4 + ((colgrp % 8) // 4) * 2
                    for tp in range_constexpr(N_TILES_A // 2):
                        hs = []
                        amaxs = []
                        for ti in (2 * tp, 2 * tp + 1):
                            gv = Vec(c_gate[mfma.idx(ti, 2 * p)])
                            gw = Vec(c_gate[mfma.idx(ti, 2 * p + 1)])
                            uv = Vec(c_up[mfma.idx(ti, 2 * p)])
                            uw = Vec(c_up[mfma.idx(ti, 2 * p + 1)])
                            h = []
                            for cg, cu in ((gv, uv), (gw, uw)):
                                h += _swiglu_oai_x4(
                                    [fx.Float32(cg[v]) for v in range_constexpr(4)],
                                    [fx.Float32(cu[v]) for v in range_constexpr(4)],
                                )
                            a01 = _fmax3_abs(h[0], h[1], h[2])
                            a34 = _fmax3_abs(h[3], h[4], h[5])
                            a67 = _fmax3_abs(h[6], h[7], a01)
                            amaxs.append(_maxf_nn(a67, a34))
                            hs.append(h)
                            if const_expr(k_it < len(inter)):
                                for th in inter[k_it]:
                                    th()
                            k_it += 1
                            if const_expr(defer):
                                fx.rocdl.sched_barrier(0)
                        e8m0s = _e8m0_pair(amaxs[0], amaxs[1])
                        for k in range_constexpr(2):
                            h = hs[k]
                            scale_f = _as_f32(e8m0s[k] << 23)
                            pa = _cvt_pk_fp4(fx.Int32(0), h[0], h[1], scale_f, 0)
                            pa = _cvt_pk_fp4(pa, h[2], h[3], scale_f, 1)
                            pb = _cvt_pk_fp4(fx.Int32(0), h[4], h[5], scale_f, 0)
                            pb = _cvt_pk_fp4(pb, h[6], h[7], scale_f, 1)
                            # after the swap, lane group g holds tile 2p + g%2, columns (g//2)*8 .. +8: one dword
                            pa, pb = _permlane16_swap(pa, pb)
                            row = base_row + (2 * tp + k) * 16 + r16
                            col = col_base + (2 * p + (g % 2)) * 16 + (g // 2) * 8
                            stores.append(
                                functools.partial(
                                    bo.buffer_store,
                                    pa | (pb << 16),
                                    out_rsrc,
                                    row * (I // 2) + col // 2,
                                    offset_is_bytes=True,
                                    **STORE_KW,
                                )
                            )
                            if const_expr(not defer):
                                stores.pop()()
                        row32 = (base_row // 32) + tp
                        blk = row32 * OUT_SC_BLOCKS_PER_ROW32 + colgrp // 8
                        pair = e8m0s[0] | (e8m0s[1] << 8)
                        pair16 = fx.Int32(pair).to(fx.Int16)
                        stores.append(
                            functools.partial(
                                bo.buffer_store,
                                pair16,
                                osc_rsrc,
                                blk * 256 + sc_in_block,
                                offset_is_bytes=True,
                                **STORE_KW,
                            )
                        )
                        if const_expr(not defer):
                            stores.pop()()
                return stores

            row_r0 = tile.m_base + wave_i * (N_TILES_A * 16)
            row_r1 = row_r0 + LDS_BLOCK_M
            # the next tile's prologue (past the run: tile 0 with every load out of range, drained before exit) goes out
            # under the first quadrant pair's blocks after block 0, which covers the sorted-ids latency; that pair's
            # stores wait until those loads are issued (the compiler's wait for the sorted ids would otherwise drain
            # them), then spread over the second pair's blocks
            live_n = entry_n >= 0
            nt = _Tile(
                live_n.select(entry_n, fx.Int32(0)),
                expert_n,
                a_offs_n,
                live=live_n.select(fx.Int32(1), fx.Int32(0)),
            )
            grp = nt.prologue_groups()
            if const_expr(BLOCK_M == 128):
                inter0 = [
                    [],
                    grp[0] + grp[1] + grp[2],
                    grp[3] + grp[4] + grp[5],
                    grp[6] + grp[7] + grp[8],
                ]
            else:
                inter0 = [
                    [],
                    grp[0] + grp[1],
                    grp[2],
                    grp[3],
                    grp[4],
                    grp[5],
                    grp[6],
                    grp[7] + grp[8],
                ]
            stores0 = _epilogue(c00_frag, c01_frag, row_r0, inter=inter0, defer=True)
            n_it = N_TILES_A * (N_TILES_B // 2)
            inter1 = [stores0[k::n_it] for k in range(n_it)]
            if const_expr(half):
                for store in stores0:
                    store()
            else:
                _epilogue(c10_frag, c11_frag, row_r1, inter=inter1)

            if const_expr(signal):
                return entry_n, expert_n, a_offs_n, entry >> N_BITS
            return entry_n, expert_n, a_offs_n

        if const_expr(signal):
            prev_mb = fx.Int32(-1)
            while entry >= 0:
                sid128 = fx.Int32(
                    bo.buffer_load(
                        ids_rsrc,
                        (entry >> N_BITS) * BLOCK_M + BLOCK_M // 2,
                        vec_width=1,
                        dtype=fx.Int32,
                        is_scalar=True,
                    )
                )
                if (sid128 & 0x00FFFFFF) < n_tokens:
                    entry, expert, a_offs, prev_mb = _run_tile(
                        entry, expert, a_offs, prev_mb, half=False
                    )
                else:
                    entry, expert, a_offs, prev_mb = _run_tile(
                        entry, expert, a_offs, prev_mb, half=True
                    )
            # the last tile's stores (and sanitized prologue loads) have completed
            fx.rocdl.s_waitcnt(vmcnt=0)
            if lane_id == 0:
                if prev_mb >= 0:
                    global_atomic_add_agent(ready + fx.Int64(prev_mb * READY_STRIDE), 1)
        else:
            while entry >= 0:
                sid128 = fx.Int32(
                    bo.buffer_load(
                        ids_rsrc,
                        (entry >> N_BITS) * BLOCK_M + BLOCK_M // 2,
                        vec_width=1,
                        dtype=fx.Int32,
                        is_scalar=True,
                    )
                )
                if (sid128 & 0x00FFFFFF) < n_tokens:
                    entry, expert, a_offs = _run_tile(entry, expert, a_offs, half=False)
                else:
                    entry, expert, a_offs = _run_tile(entry, expert, a_offs, half=True)

            # the last tile's (sanitized) prologue loads land before the LDS goes away
            fx.rocdl.s_waitcnt(vmcnt=0)

    @flyc.kernel(
        name=f"kernel_gemm1_mxfp4_h6144_i768_bm{BLOCK_M}_half_rows"
        + ("_w13nt" if _w13_nt else "")
    )
    def kernel_gemm1_mxfp4_h6144_i768_half_rows(
        A: fx.Tensor,
        W13: fx.Tensor,
        OUT_Q: fx.Tensor,
        A_scale: fx.Tensor,
        W13_scale: fx.Tensor,
        OUT_scale: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        n_tokens: fx.Int32,
        num_m_blocks: fx.Int32,
        a_scale_bytes: fx.Int32,
        tile_map_t: fx.Tensor,
        grid_size: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        tile(
            lds.all_lds.ptr,
            lds.scale_lds.ptr,
            lds.claim.ptr,
            fx.block_idx.x,
            A,
            W13,
            OUT_Q,
            A_scale,
            W13_scale,
            OUT_scale,
            sorted_ids,
            sorted_expert_ids,
            n_tokens,
            num_m_blocks,
            a_scale_bytes,
            tile_map_t,
            grid_size,
            fx.Int64(0),
        )

    @flyc.jit
    def launch_gemm1_mxfp4_h6144_i768_half_rows(
        A: fx.Tensor,
        W13: fx.Tensor,
        OUT_Q: fx.Tensor,
        A_scale: fx.Tensor,
        W13_scale: fx.Tensor,
        OUT_scale: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        n_tokens: fx.Int32,
        num_m_blocks: fx.Int32,
        a_scale_bytes: fx.Int32,
        tile_map_t: fx.Tensor,
        grid_size: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel_gemm1_mxfp4_h6144_i768_half_rows(
            A,
            W13,
            OUT_Q,
            A_scale,
            W13_scale,
            OUT_scale,
            sorted_ids,
            sorted_expert_ids,
            n_tokens,
            num_m_blocks,
            a_scale_bytes,
            tile_map_t,
            grid_size,
            value_attrs={
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": "256,256",
            },
        ).launch(grid=(N_CTAS, 1, 1), block=(256, 1, 1), stream=stream)

    launch_gemm1_mxfp4_h6144_i768_half_rows.tile = tile
    launch_gemm1_mxfp4_h6144_i768_half_rows.n_ctas = N_CTAS
    launch_gemm1_mxfp4_h6144_i768_half_rows.n_tiles_n = I // 128
    launch_gemm1_mxfp4_h6144_i768_half_rows.lds_bytes = (
        LDS_TILES_BYTES,
        _SCALE_LDS_BYTES,
    )
    return launch_gemm1_mxfp4_h6144_i768_half_rows


# MXFP4 down projection for sorted 128- and 256-row expert blocks.
#
# Each step uses both halves of W2. A half-full block only needs the low
# half of A. Small blocks decide this after the prologue. Large blocks
# decide before it to keep the half path's accumulators out of the full path.


def build_tile(
    *, E, topk, bm, n_tokens, n_split, adaptive, wait_for, epilogue_groups=False
):
    """Return the workgroup body, shared storage sizes and launch suffix."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert E == 128 and topk == 4 and n_split == 6
    assert bm in (128, 256)
    assert not adaptive or bm == 128
    assert bm == 256 or wait_for > 0
    BM = bm
    small = BM == 128
    # The larger tile needs more LDS for activations. Three scale slots
    # still cover the distance between the gather and final read.
    scale_slots = 4 if small else 3
    short = small and n_tokens <= 1536
    skip_groups = (short or adaptive) if small else epilogue_groups
    skip_upper = skip_groups or (small and n_tokens <= 2048)
    scalar_probe = short if small else epilogue_groups
    # Dense 256-row blocks precompute destinations and keep the final
    # prefetch in range. All other schedules work from raw routing IDs.
    raw_ids = small or epilogue_groups
    early_w2 = small and skip_groups
    suffix = ""
    if small:
        suffix = "_epilogue_groups_wnt_hf_pw2" if short else "_wave_probes"
        if adaptive or 1537 <= n_tokens <= 2048:
            suffix += "_pad_skip"
        if adaptive:
            suffix = f"_adaptive{suffix}_wait{wait_for}"
    H, I = 6144, 768  # noqa: E741
    BN = 256
    K = I
    K_BYTES = K // 2  # A row bytes (packed e2m1)
    KW_BYTES = K // 2  # W2 row bytes
    BLOCK_K_BYTES = BLOCK_K
    N_TILES_ALL = H // BN
    K_ITERS = K_BYTES // BLOCK_K
    assert K_ITERS == 3 and K % 256 == 0
    FLAT = 2 * K_ITERS  # K-steps per iteration
    SCALE_BLOCKS = K_ITERS  # one 256-B scale block (8 K-groups = 256 K) per step
    LDS_BLOCK_M = BM // 2
    LDS_BLOCK_N = BN // 2
    N_TILES_A = LDS_BLOCK_M // 2 // 16
    N_TILES_B = LDS_BLOCK_N // 2 // 16  # 4
    N_ACCUMS = N_TILES_A * N_TILES_B
    NB = N_TILES_B
    NA = N_TILES_A
    OUT_ROW_BYTES = H * 2
    W2_BYTES = H * KW_BYTES
    assert W2_BYTES <= 0xFFFFFFFF
    B_TILE_BYTES = BN * KW_BYTES  # one n-tile of W2 (256 rows)

    B_STAGES = 2
    a_lds_size = LDS_BLOCK_M * BLOCK_K_BYTES
    b_lds_size = LDS_BLOCK_N * BLOCK_K_BYTES
    A_BUFS = 4 * a_lds_size
    LDS_TILES_BYTES = A_BUFS + 2 * B_STAGES * b_lds_size
    SCALE_LDS_BYTES2 = scale_slots * _SCALE_SLOT_BYTES
    # epilogue staging, wave-private: 16 rows x (2 halves x 64 cols) bf16, 256 B rows
    STG_ROW = 2 * N_TILES_B * 16 * 2  # 256 B: the wave's two 128-B line segments
    STG_CH = STG_ROW // 16  # 16 chunks of 16 B per staged row
    STG_ROWS = 16  # one (row half, a-tile) at a time
    STG_WAVE = STG_ROWS * STG_ROW  # 4 KB
    STG_LDS_BYTES = _N_WAVES * STG_WAVE
    N_FLUSH = (STG_ROWS * 2) // 8  # dwordx4 stores per round per lane: 32 lines, 8 each
    SID_LDS_BYTES = BM * 4  # the m-tile's sorted ids, read by every n-tile's epilogue
    assert (
        LDS_TILES_BYTES + SCALE_LDS_BYTES2 + STG_LDS_BYTES + SID_LDS_BYTES <= 160 * 1024
    )

    A_WAVE_GROUPS = N_TILES_A // 2
    A_HALF_GROUPS = LDS_BLOCK_M // 32
    B_WAVE_GROUPS = 2  # 32-row groups per wave (64 W2 rows)
    B_HALF_GROUPS = LDS_BLOCK_N // 32  # 4: half 1 = 128 rows further
    SC_COLS = K // 32
    W2_SC_BYTES = E * H * SC_COLS

    @flyc.jit
    def tile(
        _base_ptr,
        _scale_base_ptr,
        _stg_ptr,
        sids_ptr,
        bx,
        A,
        W2,
        OUT,
        A_scale,
        W2_scale,
        sorted_ids,
        sorted_expert_ids,
        sorted_weights,
        num_valid_ids,
        n_tokens,
        num_m_blocks,
        ready,
    ):
        """Process one routed block and a contiguous set of output columns."""

        a_cur0 = _Buf(_base_ptr, 0 * a_lds_size)
        a_cur1 = _Buf(_base_ptr, 1 * a_lds_size)
        a_next0 = _Buf(_base_ptr, 2 * a_lds_size)
        a_next1 = _Buf(_base_ptr, 3 * a_lds_size)
        # B: 2 stages x 2 halves
        b_st = [
            [_Buf(_base_ptr, A_BUFS + (2 * st + hf) * b_lds_size) for hf in range(2)]
            for st in range(B_STAGES)
        ]

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_i = wave_id // 2
        wave_j = wave_id % 2
        g4 = lane_id // 16
        r16 = lane_id % 16

        # ---- work item: (m-tile, n-chunk); consecutive m-tiles share an XCD ----
        nv_rsrc = bo.create_buffer_resource(
            num_valid_ids, max_size=False, num_records_bytes=4
        )
        num_valid = fx.Int32(
            bo.buffer_load(
                nv_rsrc, fx.Int32(0), vec_width=1, dtype=fx.Int32, is_scalar=True
            )
        )
        blocks = num_valid // BM

        @flyc.jit
        def run_chunk(nt_count, split):
            n_work = blocks * split
            per_xcd = (n_work + fx.Int32(_NUM_XCDS - 1)) // fx.Int32(_NUM_XCDS)
            intra, xcd = _divmod_nonneg(bx, _NUM_XCDS)
            work = xcd * per_xcd + intra
            block_valid = (intra < per_xcd) & (work < n_work)
            work_safe = block_valid.select(work, fx.Int32(0))
            if const_expr(small):
                tile_i = (work_safe * nt_count) // N_TILES_ALL
                chunk = work_safe - tile_i * split
            else:
                tile_i, chunk = _divmod_nonneg(work_safe, n_split)
            m_base = tile_i * BM
            eid_rsrc = bo.create_buffer_resource(
                sorted_expert_ids, max_size=False, num_records_bytes=num_m_blocks * 4
            )
            expert = fx.Int32(
                bo.buffer_load(
                    eid_rsrc,
                    tile_i,
                    vec_width=1,
                    dtype=fx.Int32,
                    is_scalar=True,
                )
            )
            ids_rsrc = bo.create_buffer_resource(
                sorted_ids, max_size=False, num_records_bytes=num_m_blocks * (BM * 4)
            )
            chunk_n0 = chunk * nt_count

            def _n_glob(nt):
                # Clamp speculative loads past the last tile to a valid address.
                return chunk_n0 + (nt >= nt_count).select(nt_count - 1, nt)

            if block_valid:
                if const_expr(wait_for > 0):
                    # Overlap the first poll with setup loads.
                    ready_addr = ready + fx.Int64(tile_i * READY_STRIDE)
                    got0 = poll_ready(ready_addr)
                if const_expr(not scalar_probe):
                    # Sorted padding is a suffix. Probe the first row in each group of 16.
                    probe_sid = fx.Int32(
                        bo.buffer_load(
                            ids_rsrc,
                            m_base + (lane_id % (BM // 16)) * 16,
                            vec_width=1,
                            dtype=fx.Int32,
                        )
                    )
                    probe_mask = fx.Int64(
                        fx.rocdl.ballot(_T.i64, (probe_sid & 0x00FFFFFF) < n_tokens)
                    )
                    m_active = (
                        fx.math.ctpop(
                            probe_mask.to(fx.Int32) & ((1 << (BM // 16)) - 1)
                        ).to(fx.Int32)
                        * 16
                    )
                else:
                    # the sort ends each expert's rows with the sentinel, so padding is a row suffix of the m-tile: one
                    # scalar load (lgkmcnt, not vmcnt) per 16-row group leader counts the valid rows in 16-row groups
                    m_active = fx.Int32(0)
                    for g in range_constexpr(BM // 16):
                        sid_g = fx.Int32(
                            bo.buffer_load(
                                ids_rsrc,
                                m_base + g * 16,
                                vec_width=1,
                                dtype=fx.Int32,
                                is_scalar=True,
                            )
                        )
                        m_active = m_active + (
                            (sid_g & fx.Int32(0x00FFFFFF)) < n_tokens
                        ).select(fx.Int32(16), fx.Int32(0))

                def compute(half_block=False):
                    sw_rsrc = bo.create_buffer_resource(
                        sorted_weights,
                        max_size=False,
                        num_records_bytes=num_m_blocks * (BM * 4),
                    )
                    a_rsrc = bo.create_buffer_resource(
                        A,
                        max_size=False,
                        num_records_bytes=num_m_blocks * (BM * K_BYTES),
                    )
                    b_rsrc = bo.create_buffer_resource(
                        W2,
                        max_size=False,
                        num_records_bytes=W2_BYTES,
                        base_byte_offset=fx.Int64(expert) * W2_BYTES,
                    )
                    # padded sorted rows (tok == n_tokens) fall outside the resource: dropped
                    out_rows = n_tokens * fx.Int32(topk)
                    out_rsrc = bo.create_buffer_resource(
                        OUT, max_size=False, num_records_bytes=out_rows * OUT_ROW_BYTES
                    )

                    a_oob = num_m_blocks * fx.Int32(BM * K_BYTES)
                    gl_off_a0, gl_off_a1, gl_off_b0, gl_off_b1 = down_offsets(
                        lane_id, wave_id, m_base, m_active, a_oob, BM, BN, K_BYTES
                    )
                    e_row0 = expert * fx.Int32(H)
                    A_K_STEP = BLOCK_K_BYTES
                    B_K_STEP = BLOCK_K_BYTES * 16

                    mfma = Mfma16x16x128Fp4(N_TILES_A, N_TILES_B)
                    sb_index = lambda j, hf: (j // 2, j % 2)  # noqa: E731  (32-row groups)

                    scale_gather = ScaleGatherMoE(
                        A_scale,
                        W2_scale,
                        K,
                        lane_id,
                        wave_id,
                        _scale_base_ptr,
                        num_m_blocks * (BM * SC_COLS),
                        W2_SC_BYTES,
                        A_WAVE_GROUPS,
                        A_HALF_GROUPS,
                        B_WAVE_GROUPS,
                        B_HALF_GROUPS,
                    )

                    def _set_scale_tile(nt):
                        scale_gather.set_wave_base(
                            m_base, e_row0 + _n_glob(nt) * fx.Int32(BN)
                        )

                    a_scale_ld = ScaleLoaderLDS(
                        N_TILES_A, lane_id, wave_i, _scale_base_ptr, _SCALE_A_REGION
                    )
                    b_scale_ld = ScaleLoaderLDS(
                        N_TILES_B, lane_id, wave_j, _scale_base_ptr, _SCALE_B_REGION
                    )

                    def _slot(nt, g):
                        return (
                            fx.Int32(nt) * fx.Int32(SCALE_BLOCKS) + fx.Int32(g)
                        ) % fx.Int32(scale_slots)

                    a0_g2s = G2SLoader(a_rsrc, gl_off_a0, N_TILES_A, wave_id)
                    a1_g2s = G2SLoader(a_rsrc, gl_off_a1, N_TILES_A, wave_id)
                    if const_expr(short):
                        b0_g2s = G2SLoader(
                            b_rsrc, gl_off_b0, N_TILES_B, wave_id, non_temporal=True
                        )
                        b1_g2s = G2SLoader(
                            b_rsrc, gl_off_b1, N_TILES_B, wave_id, non_temporal=True
                        )
                    else:
                        b0_g2s = G2SLoader(b_rsrc, gl_off_b0, N_TILES_B, wave_id)
                        b1_g2s = G2SLoader(b_rsrc, gl_off_b1, N_TILES_B, wave_id)
                    for ld in (a0_g2s, a1_g2s, b0_g2s, b1_g2s):
                        ld.set_wave_base(_base_ptr)
                    a_s2r = S2RLoader(wave_i, N_TILES_A)
                    b_s2r = S2RLoader(wave_j, N_TILES_B)

                    # ---- output rows / weights of the 4 rows this lane writes ----
                    def _orow(sid):
                        tok = sid & fx.Int32(
                            0x00FFFFFF
                        )  # padded: tok == n_tokens -> OOB
                        slot = (sid >> 24) & fx.Int32(0xFF)
                        return tok * fx.Int32(topk) + slot

                    # routing weights of the lane's rows (row half h, tile ti, r16). The 32 output-row offsets are not held
                    # across the main loop: they spilled, and each scratch reload before a store forced vmcnt(0) (stores count
                    # in vmcnt).
                    wave_row0 = m_base + wave_i * (N_TILES_A * 16)
                    row_w = []
                    for h in range_constexpr(2):
                        for ti in range_constexpr(N_TILES_A):
                            row = wave_row0 + fx.Int32(h * LDS_BLOCK_M + ti * 16) + r16
                            row_w.append(
                                fx.Float32(
                                    bo.buffer_load(
                                        sw_rsrc, row, vec_width=1, dtype=fx.Float32
                                    )
                                )
                            )

                    sid_t = fx.thread_idx.x % BM if small else fx.thread_idx.x
                    sid_slot = sids_ptr
                    sid_value = fx.Int32(
                        bo.buffer_load(
                            ids_rsrc, m_base + sid_t, vec_width=1, dtype=fx.Int32
                        )
                    )
                    if const_expr(raw_ids):
                        sid_slot[sid_t] = sid_value
                    else:
                        sid_slot[sid_t] = _orow(sid_value) * fx.Int32(OUT_ROW_BYTES)
                    sid_lds = fx.Int32(fx.ptrtoint(sid_slot))
                    stg_base = fx.Int32(fx.ptrtoint(_stg_ptr)) + wave_id * fx.Int32(
                        STG_WAVE
                    )

                    def _stg_addr(row, chunk, half):
                        """Staging address of (row 0..15, 16-B chunk, 8-B half); chunks are XOR-swizzled by the row so the
                        tile-wise writes and the line-wise reads spread over the banks."""
                        return (
                            stg_base
                            + row * fx.Int32(STG_ROW)
                            + ((chunk ^ (row % STG_CH)) * 16 + half * 8)
                        )

                    if const_expr(early_w2):
                        # W2 needs no GEMM1 result. Keep the two reads in the
                        # same order as the producer wait count.
                        b_soff0 = _n_glob(fx.Int32(0)) * fx.Int32(B_TILE_BYTES)
                        b0_g2s.load(b_st[0][0], b_soff0)
                        b1_g2s.load(b_st[0][1], b_soff0)
                    if const_expr(wait_for > 0):
                        wait_ready_from(
                            ready_addr, wait_for, split if small else n_split, got0
                        )
                    _set_scale_tile(fx.Int32(0))
                    scale_gather.gather(0, _slot(0, 0))
                    if const_expr(not early_w2):
                        b_soff0 = _n_glob(fx.Int32(0)) * fx.Int32(B_TILE_BYTES)
                        b0_g2s.load(b_st[0][0], b_soff0)
                        b1_g2s.load(b_st[0][1], b_soff0)
                    a0_g2s.load(a_cur0, fx.Int32(0 * A_K_STEP))
                    a1_g2s.load(a_cur1, fx.Int32(0 * A_K_STEP))
                    scale_gather.gather(1, _slot(0, 1))
                    b0_g2s.load(b_st[1][0], b_soff0 + fx.Int32(1 * B_K_STEP))
                    b1_g2s.load(b_st[1][1], b_soff0 + fx.Int32(1 * B_K_STEP))
                    a0_g2s.load(a_next0, fx.Int32(1 * A_K_STEP))
                    scale_gather.gather(2, _slot(0, 2))
                    a1_g2s.load(a_next1, fx.Int32(1 * A_K_STEP))

                    # g0, B(0) and a0(0) landed: a1(0), g1, B(1), a0(1), g2, a1(1) may fly
                    wait_barrier(NA + 1 + 2 * NB + NA + 1 + NA)
                    a0_frag = a_s2r.load_halves(a_cur0)
                    b0_frag = b_s2r.load_halves(b_st[0][0], preshuffled=True)
                    b1_frag = b_s2r.load_halves(b_st[0][1], preshuffled=True)
                    sc0_saR0, sc0_saR1 = a_scale_ld.read(_slot(0, 0))
                    sc0_sbC0, sc0_sbC1 = b_scale_ld.read(_slot(0, 0))
                    sc0 = (sc0_saR0, sc0_saR1, sc0_sbC0, sc0_sbC1)

                    # Step kc issues B(kc+2) (b0, b1), then after the MID wait a0(kc+2), the scale gather and a1(kc+2), into
                    # stage (step % 2). The top wait lands a1(kc), the MID wait a0(kc+1). The counts take loads only: stores
                    # retire out of order with loads, so counting the epilogue's stores races.
                    def _top_vmcnt(kc):
                        return 2 * NB + 2 * NA + 1  # one gather per step

                    def _mid_vmcnt(kc):
                        # exact: step kc-1's gather and a1(kc+1), then B(kc+2), are the loads younger than a0(kc+1); a larger
                        # count would release with a0(kc+1) in flight and c10f's s2r would read stale LDS
                        return 2 * NB + NA + 1

                    def _read_scale_thunks(nt, kc_next, holder):
                        # the next step's scales: block kc_next of this tile or block 0 of the next (Python ints only: an ``if``
                        # here would trace to an scf.if and lose the binding)
                        s = _slot(nt + fx.Int32(kc_next // K_ITERS), kc_next % K_ITERS)

                        def _r(dst, ld, half, _s=s):
                            holder[dst] = ld.read_half(_s, half)

                        return [
                            lambda: _r(0, a_scale_ld, 0),
                            lambda: _r(1, a_scale_ld, 1),
                            lambda: _r(2, b_scale_ld, 0),
                            lambda: _r(3, b_scale_ld, 1),
                        ]

                    def _one_step(
                        nt, kc, f, a0f, b0f, b1f_in, sc, accs, abufs, half=False
                    ):
                        """One K-step: constexpr ``kc`` of n-tile ``nt``; the parity of ``f``, the iteration's constexpr
                        flat step, picks the B stage."""
                        k2 = f % 2
                        ac0, ac1, an0, an1 = abufs
                        bst = b_st[
                            f % B_STAGES
                        ]  # consumed this step, refilled for step f + 2
                        bnx = b_st[
                            (f + 1) % B_STAGES
                        ]  # step f + 1's halves, read this step
                        saR0, saR1, sbC0, sbC1 = sc
                        c00f, c01f, c10f, c11f = accs
                        zero_acc = kc == 0

                        _a1 = [None] * NA
                        _a0n = [None] * NA
                        _b0n = [None] * NB
                        _b1n = [None] * NB
                        # A and B of step kc + 2 (B of tile nt + 1 from kc = K_ITERS - 2 on)
                        ka = (kc + 2) % K_ITERS
                        kb = (kc + B_STAGES) % K_ITERS
                        nt_b = nt + fx.Int32((kc + B_STAGES) // K_ITERS)
                        if const_expr(raw_ids):
                            in_b = nt_b < nt_count
                            a_off = in_b.select(fx.Int32(ka * A_K_STEP), a_oob)
                            b_off = in_b.select(
                                _n_glob(nt_b) * fx.Int32(B_TILE_BYTES)
                                + fx.Int32(kb * B_K_STEP),
                                fx.Int32(W2_BYTES),
                            )
                        else:
                            a_off = fx.Int32(ka * A_K_STEP)
                            b_off = _n_glob(nt_b) * fx.Int32(B_TILE_BYTES) + fx.Int32(
                                kb * B_K_STEP
                            )

                        _scn = [None, None, None, None]
                        _rd_scn = _read_scale_thunks(nt, kc + 1, _scn)
                        # Gather scales three steps ahead, crossing n-tiles as needed.
                        future_block = kc + 3
                        _g_blk = future_block % SCALE_BLOCKS
                        _g_slot = _slot(
                            nt + fx.Int32(future_block // SCALE_BLOCKS), _g_blk
                        )
                        _sc_gather = [lambda: scale_gather.gather(_g_blk, _g_slot)]

                        wait_barrier(_top_vmcnt(kc))
                        if const_expr(half and raw_ids):
                            # overlap both B(f+2) halves under c00f, then all A/gather/S2R under c01f (identical vmcnt)
                            il = (
                                _g2s_thunks(b0_g2s, bst[0], b_off, NB)
                                + _g2s_thunks(b1_g2s, bst[1], b_off, NB)
                                + _rd_scn[:2]
                            )
                        else:
                            il = (
                                _riffle(
                                    _g2s_thunks(b0_g2s, bst[0], b_off, NB),
                                    (
                                        []
                                        if half
                                        else _s2r_thunks(a_s2r, ac1, _a1, NA, False)
                                    ),
                                )
                                + _rd_scn[:2]
                            )
                        c00f = mfma.call(
                            a0f,
                            b0f,
                            c00f,
                            saR0,
                            sbC0,
                            0,
                            k2,
                            interleave=il,
                            zero_acc=zero_acc,
                            sb_index=sb_index,
                        )
                        # Keep a0's loads with c10f so the wait counts still match.
                        if const_expr(half and raw_ids):
                            wait_barrier(_mid_vmcnt(kc))
                            il = (
                                _riffle(
                                    _g2s_thunks(a0_g2s, ac0, a_off, NA)
                                    + _sc_gather
                                    + _g2s_thunks(a1_g2s, ac1, a_off, NA),
                                    _s2r_thunks(a_s2r, an0, _a0n, NA, False)
                                    + _s2r_thunks(b_s2r, bnx[0], _b0n, NB, True)
                                    + _s2r_thunks(b_s2r, bnx[1], _b1n, NB, True),
                                )
                                + _rd_scn[2:]
                            )
                        else:
                            il = _g2s_thunks(b1_g2s, bst[1], b_off, NB) + _rd_scn[2:]
                        c01f = mfma.call(
                            a0f,
                            b1f_in,
                            c01f,
                            saR0,
                            sbC1,
                            1,
                            k2,
                            interleave=il,
                            zero_acc=zero_acc,
                            sb_index=sb_index,
                        )
                        if const_expr(half and raw_ids):
                            # Both A loads were issued with c01f in this schedule.
                            a0nf = _a0n
                            c10f = c00f
                            c11f = c01f
                        else:
                            a1f = _a1

                            wait_barrier(_mid_vmcnt(kc))
                            # a0(kc+2) may overwrite ac0 here: its last reads retired before the top barrier, and the s2r reads
                            # below take an0. Concatenated, not riffled.
                            il = (
                                _g2s_thunks(a0_g2s, ac0, a_off, NA)
                                + _s2r_thunks(a_s2r, an0, _a0n, NA, False)
                                + _sc_gather
                            )
                            if const_expr(not half):
                                c10f = mfma.call(
                                    a1f,
                                    b0f,
                                    c10f,
                                    saR1,
                                    sbC0,
                                    0,
                                    k2,
                                    interleave=il,
                                    zero_acc=zero_acc,
                                    sb_index=sb_index,
                                )
                            else:
                                for th in il:
                                    th()
                                c10f = c00f
                            a0nf = _a0n
                            il = _riffle(
                                _g2s_thunks(a1_g2s, ac1, a_off, NA),
                                _s2r_thunks(b_s2r, bnx[0], _b0n, NB, True)
                                + _s2r_thunks(b_s2r, bnx[1], _b1n, NB, True),
                            )
                            if const_expr(not half):
                                c11f = mfma.call(
                                    a1f,
                                    b1f_in,
                                    c11f,
                                    saR1,
                                    sbC1,
                                    1,
                                    k2,
                                    interleave=il,
                                    zero_acc=zero_acc,
                                    sb_index=sb_index,
                                )
                            else:
                                for th in il:
                                    th()
                                c11f = c01f
                        sc_next = (_scn[0], _scn[1], _scn[2], _scn[3])
                        return (
                            a0nf,
                            _b0n,
                            _b1n,
                            sc_next,
                            (c00f, c01f, c10f, c11f),
                            (an0, an1, ac0, ac1),
                        )

                    def _stage(accs, h, ti):
                        """Routing-weighted BF16 of the 16 rows (half ``h``, a-tile ``ti``) x the wave's 128 columns into
                        its staging buffer, 8 B per lane per tile; one wave's LDS ops run in order, so the writes follow the
                        last flush's reads."""
                        w = row_w[h * NA + ti]
                        for hf in range_constexpr(2):
                            cq = accs[h * 2 + hf]
                            for j in range_constexpr(NB):
                                v = Vec(cq[mfma.idx(ti, j)])
                                d0 = _bf16x2(fx.Float32(v[0]) * w, fx.Float32(v[1]) * w)
                                d1 = _bf16x2(fx.Float32(v[2]) * w, fx.Float32(v[3]) * w)
                                # cols hf*128 + j*16 + 4*g4 of the wave's 128 -> chunk
                                chunk = fx.Int32(hf * 8 + j * 2) + g4 // 2
                                _lds_store_vec(
                                    _v2i32(d0, d1), _stg_addr(r16, chunk, g4 % 2), 2
                                )

                    def _flush(nt, h, ti, sids):
                        """The staged 16 rows -> full 128-B output lines, 8 per store (non-temporal): a lane takes row
                        Each wave owns its private LDS staging area."""
                        col_wave = (
                            _n_glob(nt) * fx.Int32(BN) + wave_j * (N_TILES_B * 16)
                        ) * 2
                        hf_l = (lane_id // 8) % 2
                        ch_l = lane_id % 8
                        if const_expr(raw_ids):
                            _asm_void([], "s_waitcnt lgkmcnt(0)", "")
                        datas = []
                        for k in range_constexpr(N_FLUSH):
                            row = (lane_id // 16) * 4 + fx.Int32(k)
                            datas.append(
                                _lds_load_vec(_stg_addr(row, hf_l * 8 + ch_l, 0), 4)
                            )
                        for k in range_constexpr(N_FLUSH):
                            row_byte = fx.Int32(sids[k])
                            if const_expr(raw_ids):
                                row_byte = _orow(row_byte) * fx.Int32(OUT_ROW_BYTES)
                            bo.buffer_store(
                                datas[k],
                                out_rsrc,
                                row_byte
                                + col_wave
                                + hf_l * fx.Int32(LDS_BLOCK_N * 2)
                                + ch_l * fx.Int32(16),
                                offset_is_bytes=True,
                                cache_modifier=_STORE_CPOL,
                            )

                    def load_ids(h, ti, sid_row):
                        offset = sid_row + fx.Int32(h * LDS_BLOCK_M + ti * 16)
                        return Vec(_lds_load_vec(sid_lds + offset * 4, 4))

                    @flyc.jit
                    def _epilogue(nt, accs, act):
                        sid_row = wave_i * (N_TILES_A * 16) + (lane_id // 16) * 4
                        # Only the smaller tile has enough VGPRs for all IDs at once.
                        prefetched = []
                        if const_expr(small):
                            for h in range_constexpr(act):
                                for ti in range_constexpr(NA):
                                    prefetched.append(load_ids(h, ti, sid_row))

                        def store_group(h, ti):
                            ids = (
                                prefetched[h * NA + ti]
                                if small
                                else load_ids(h, ti, sid_row)
                            )
                            _stage(accs, h, ti)
                            _flush(nt, h, ti, ids)

                        for h in range_constexpr(act):
                            for ti in range_constexpr(NA):
                                if const_expr(skip_groups):
                                    if (
                                        m_active
                                        > wave_i * (NA * 16) + h * LDS_BLOCK_M + ti * 16
                                    ):
                                        store_group(h, ti)
                                else:
                                    store_group(h, ti)

                    abufs0 = (a_cur0, a_cur1, a_next0, a_next1)
                    n_a = 2 * NA
                    n_b = 2 * NB
                    n_sc = 2 * (NA // 2) + 2 * (NB // 2)
                    _R = fx.as_ir_value

                    def _flat_sc(sc):
                        return [_R(v) for part in sc for v in part]

                    def _unflat_sc(flat):
                        sizes = (NA // 2, NA // 2, NB // 2, NB // 2)
                        out, o = [], 0
                        for n in sizes:
                            out.append(list(flat[o : o + n]))
                            o += n
                        return tuple(out)

                    init_state = (
                        _flat_frag(a0_frag)
                        + _flat_frag(b0_frag)
                        + _flat_frag(b1_frag)
                        + _flat_sc(sc0)
                    )

                    def _iteration(pair_idx, state, act, half=False):
                        nt0 = fx.Int32(pair_idx) * fx.Int32(
                            2
                        )  # first n-tile of the iteration
                        off = 0
                        a0f = _unflat_frag(state[off : off + n_a], NA)
                        off += n_a
                        b0f = _unflat_frag(state[off : off + n_b], NB)
                        off += n_b
                        b1f = _unflat_frag(state[off : off + n_b], NB)
                        off += n_b
                        sc = _unflat_sc(state[off : off + n_sc])
                        abufs = abufs0  # six rotations per iteration: back to the start
                        for f in range_constexpr(FLAT):
                            nt = nt0 + fx.Int32(f // K_ITERS)
                            kc = f % K_ITERS
                            if const_expr(kc == 0):
                                accs = (
                                    [None] * N_ACCUMS,
                                    [None] * N_ACCUMS,
                                    [None] * N_ACCUMS,
                                    [None] * N_ACCUMS,
                                )
                                # K = 768: every gather of n-tile nt is for n-tile nt + 1
                                _set_scale_tile(nt + fx.Int32(1))
                            a0f, b0f, b1f, sc, accs, abufs = _one_step(
                                nt, kc, f, a0f, b0f, b1f, sc, accs, abufs, half=half
                            )
                            if const_expr(kc == K_ITERS - 1):
                                _epilogue(nt, accs, act)
                        return (
                            _flat_frag(a0f)
                            + _flat_frag(b0f)
                            + _flat_frag(b1f)
                            + _flat_sc(sc)
                        )

                    # Only the short schedule omits the upper half's MFMA work.
                    if const_expr(not small):
                        for pair_idx, state in range(
                            0, N_TILES_ALL // n_split // 2, 1, init=init_state
                        ):
                            state = yield _iteration(
                                pair_idx, state, 1 if half_block else 2, half_block
                            )
                    elif const_expr(skip_upper):
                        if m_active > fx.Int32(LDS_BLOCK_M):
                            for pair_idx, state in range(
                                0, nt_count // 2, 1, init=init_state
                            ):
                                state = yield _iteration(pair_idx, state, 2)
                        else:
                            for pair_idx, state in range(
                                0, nt_count // 2, 1, init=init_state
                            ):
                                state = yield _iteration(
                                    pair_idx, state, 1, skip_groups
                                )
                    else:
                        for pair_idx, state in range(
                            0, nt_count // 2, 1, init=init_state
                        ):
                            state = yield _iteration(pair_idx, state, 2)
                    # the redundant loads of the tile after the last one must land before the LDS is handed on
                    wait_barrier(0)

                if const_expr(small):
                    compute()
                else:
                    if m_active <= BM // 2:
                        compute(half_block=True)
                    else:
                        compute()

        if const_expr(adaptive):
            # Minimize whole rounds of 256 CUs. One setup costs roughly
            # one column tile. Ties favor the common six-chunk schedule.
            split = fx.Int32(n_split)
            nt_count = fx.Int32(N_TILES_ALL // n_split)
            best = ((blocks * n_split + 255) // 256) * (N_TILES_ALL // n_split + 1)
            for i in range_constexpr(3):
                ns = (2, 4, 12)[i]
                cost = ((blocks * ns + 255) // 256) * (N_TILES_ALL // ns + 1)
                better = cost < best
                split = better.select(fx.Int32(ns), split)
                nt_count = better.select(fx.Int32(N_TILES_ALL // ns), nt_count)
                best = better.select(cost, best)
            if split == n_split:
                run_chunk(fx.Int32(N_TILES_ALL // n_split), fx.Int32(n_split))
            else:
                run_chunk(nt_count, split)
        else:
            run_chunk(fx.Int32(N_TILES_ALL // n_split), fx.Int32(n_split))

    return tile, (LDS_TILES_BYTES, SCALE_LDS_BYTES2, STG_LDS_BYTES, BM), suffix


@launcher
def compile_down(*, E, topk, n_split):
    # Only the two-launch path needs its own grid and shared storage.
    keyed = key_tuple(locals(), SOURCES)
    tile, lds, _ = build_tile(
        E=E,
        topk=topk,
        bm=256,
        n_tokens=None,
        n_split=n_split,
        adaptive=False,
        wait_for=0,
    )
    LDS_TILES_BYTES, SCALE_LDS_BYTES2, STG_LDS_BYTES, BM = lds

    @fx.struct
    class SharedStorage:
        all_lds: fx.Array[fx.Int8, LDS_TILES_BYTES, 16]
        scale_lds: fx.Array[fx.Int8, SCALE_LDS_BYTES2, 16]
        stage_lds: fx.Array[fx.Int8, STG_LDS_BYTES, 16]
        sids: fx.Array[fx.Int32, BM, 16]

    @flyc.kernel(name="kernel_gemm2_mxfp4_h6144_i768_bm256")
    def kernel_gemm2_mxfp4_h6144_i768_bm256(
        A: fx.Tensor,
        W2: fx.Tensor,
        OUT: fx.Tensor,
        A_scale: fx.Tensor,
        W2_scale: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        sorted_weights: fx.Tensor,
        num_valid_ids: fx.Tensor,
        n_tokens: fx.Int32,
        num_m_blocks: fx.Int32,
        grid_size: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        tile(
            lds.all_lds.ptr,
            lds.scale_lds.ptr,
            lds.stage_lds.ptr,
            lds.sids.ptr,
            fx.block_idx.x,
            A,
            W2,
            OUT,
            A_scale,
            W2_scale,
            sorted_ids,
            sorted_expert_ids,
            sorted_weights,
            num_valid_ids,
            n_tokens,
            num_m_blocks,
            fx.Int64(0),
        )

    @flyc.jit
    def launch_gemm2_mxfp4_h6144_i768_bm256(
        A: fx.Tensor,
        W2: fx.Tensor,
        OUT: fx.Tensor,
        A_scale: fx.Tensor,
        W2_scale: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        sorted_weights: fx.Tensor,
        num_valid_ids: fx.Tensor,
        n_tokens: fx.Int32,
        num_m_blocks: fx.Int32,
        grid_size: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel_gemm2_mxfp4_h6144_i768_bm256(
            A,
            W2,
            OUT,
            A_scale,
            W2_scale,
            sorted_ids,
            sorted_expert_ids,
            sorted_weights,
            num_valid_ids,
            n_tokens,
            num_m_blocks,
            grid_size,
            value_attrs={
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": "256,256",
            },
        ).launch(grid=(grid_size, 1, 1), block=(256, 1, 1), stream=stream)

    launch_gemm2_mxfp4_h6144_i768_bm256.kernel_name = (
        "kernel_gemm2_mxfp4_h6144_i768_bm256"
    )
    return launch_gemm2_mxfp4_h6144_i768_bm256


# The W4A4 GEMM1 and GEMM2 in one launch (128- or 256-row tiles): workgroups [0, N_CTAS) run GEMM1's persistent tile
# loop (one per CU, per-XCD claims), the rest GEMM2's (m-tile, n-chunk) work items, each computing what it computes in
# the BM256 host's two launches (bit-equal slots). GEMM2 tiles start on the CUs GEMM1 leaves while its last tiles run: no
# partial last GEMM1 round, no GEMM2 ramp, no launch gap between the W13 and the W2 stream.
#
# A GEMM1 wave stores its rows write-through and counts the tile in its m-block's ready counter at the next tile's tail
# wait, which retires the workgroup's stores (24 units per block, 48 with split-column tasks); a GEMM2 work item waits
# for its block, and the block's last consumer resets the counters (``wait_ready``). Counters only order
# work: every output element has one writer. With six fixed chunks GEMM2 work item w runs on XCD w % 8 and follows
# GEMM1's claim order, earliest first. Deadlock-free: every GEMM1 workgroup has a lower id than every GEMM2 one and never
# waits, and each XCD dispatches its workgroups in id order.


@launcher
def compile_moe_gemm12_mxfp4_h6144_i768(
    *,
    E: int,
    topk: int,
    n_split: int = 6,
    bm: int = 128,
    n_tokens: int = 2049,
    adaptive: bool = False,
    epilogue_groups: bool = False,
):
    """The fused launch on ``bm``-row tiles: GEMM1 skips the upper half's math on tiles with at most ``bm`` / 2 valid
    rows (``compile_moe_gemm1_mxfp4_h6144_i768``); at 256 GEMM2 skips it too.

    Args:
        n_tokens: picks GEMM2's row-probe form (``bm`` 128).
        adaptive: GEMM2's adaptive chunks (``bm`` 128); the device-selected split also gives the number of
            counter-reset consumers.
        epilogue_groups: GEMM2 skips fully padded groups of 16 rows at ``bm=256``.
    """
    keyed = key_tuple(locals(), SOURCES)

    k1 = compile_moe_gemm1_mxfp4_h6144_i768(
        E=E, BLOCK_M=bm, signal=True, w13_nt=bm == 128 and n_tokens <= 1536
    )
    n_ready = getattr(k1, "ready_per_block", k1.n_tiles_n * 4)
    tile2, lds2, suffix = build_tile(
        E=E,
        topk=topk,
        bm=bm,
        n_tokens=n_tokens,
        n_split=n_split,
        adaptive=adaptive,
        wait_for=n_ready,
        epilogue_groups=epilogue_groups,
    )
    N_CTAS = k1.n_ctas
    t1, s1 = k1.lds_bytes
    t2, s2, stg, n_sids = lds2
    name = (
        f"kernel_gemm12_mxfp4_h6144_i768_bm{bm}"
        + suffix
        + ("_w13nt" if (bm == 128 and n_tokens <= 1536) else "")
        + f"_ns{n_split}_g1_half_rows"
    )

    if bm == 256:
        name = (
            "kernel_gemm12_mxfp4_h6144_i768_bm256_half_rows"
            + ("_epilogue_groups" if epilogue_groups else "")
            + f"_ns{n_split}"
        )

    # GEMM1 = tiles + scale slots + claim words, GEMM2 = tiles + scale slots + staging + ids. If both side by side
    # exceed the CU's 160 KB (BM256: 161 KB), GEMM1's scale slots share GEMM2's staging bytes, not GEMM2's scale slots.
    flat = max(t1, t2) + max(s1, s2) + stg + 4 * n_sids <= 160 * 1024
    a_bytes = max(s1, s2) if flat else max(s1, stg)
    b_bytes = stg if flat else s2

    @fx.struct
    class SharedStorage:
        all_lds: fx.Array[fx.Int8, max(t1, t2), 16]
        scale_lds: fx.Array[fx.Int8, a_bytes, 16]  # scales (GEMM1; flat: GEMM2 too)
        stage_lds: fx.Array[
            fx.Int8, b_bytes, 16
        ]  # flat: GEMM2's staging, else its scales
        sids: fx.Array[
            fx.Int32, max(n_sids, 4), 16
        ]  # GEMM2's ids / GEMM1's claim words

    @flyc.kernel(name=name)
    def kernel_gemm12(
        A: fx.Tensor,
        W13: fx.Tensor,
        HQ: fx.Tensor,
        A_scale: fx.Tensor,
        W13_scale: fx.Tensor,
        HS: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        n_tokens: fx.Int32,
        num_m_blocks: fx.Int32,
        a_scale_bytes: fx.Int32,
        tile_map_t: fx.Tensor,
        grid1: fx.Int32,
        W2: fx.Tensor,
        OUT: fx.Tensor,
        W2_scale: fx.Tensor,
        sorted_weights: fx.Tensor,
        num_valid_ids: fx.Tensor,
        ready: fx.Int64,
    ):
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        bx = fx.block_idx.x
        if bx < N_CTAS:
            k1.tile(
                lds.all_lds.ptr, lds.scale_lds.ptr, lds.sids.ptr, bx,
                A, W13, HQ, A_scale, W13_scale, HS, sorted_ids, sorted_expert_ids,
                n_tokens, num_m_blocks, a_scale_bytes, tile_map_t, grid1, ready,
            )  # fmt: skip
        else:
            if const_expr(flat):
                tile2(
                    lds.all_lds.ptr, lds.scale_lds.ptr, lds.stage_lds.ptr, lds.sids.ptr,
                    bx - N_CTAS, HQ, W2, OUT, HS, W2_scale, sorted_ids, sorted_expert_ids,
                    sorted_weights, num_valid_ids, n_tokens, num_m_blocks, ready,
                )  # fmt: skip
            else:
                tile2(
                    lds.all_lds.ptr, lds.stage_lds.ptr, lds.scale_lds.ptr, lds.sids.ptr,
                    bx - N_CTAS, HQ, W2, OUT, HS, W2_scale, sorted_ids, sorted_expert_ids,
                    sorted_weights, num_valid_ids, n_tokens, num_m_blocks, ready,
                )  # fmt: skip

    @flyc.jit
    def launch_gemm12_mxfp4_h6144_i768(
        A: fx.Tensor,
        W13: fx.Tensor,
        HQ: fx.Tensor,
        A_scale: fx.Tensor,
        W13_scale: fx.Tensor,
        HS: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        n_tokens: fx.Int32,
        num_m_blocks: fx.Int32,
        a_scale_bytes: fx.Int32,
        tile_map_t: fx.Tensor,
        grid1: fx.Int32,
        W2: fx.Tensor,
        OUT: fx.Tensor,
        W2_scale: fx.Tensor,
        sorted_weights: fx.Tensor,
        num_valid_ids: fx.Tensor,
        ready: fx.Int64,
        grid2: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel_gemm12(
            A, W13, HQ, A_scale, W13_scale, HS, sorted_ids, sorted_expert_ids,
            n_tokens, num_m_blocks, a_scale_bytes, tile_map_t, grid1,
            W2, OUT, W2_scale, sorted_weights, num_valid_ids, ready,
            value_attrs={
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": "256,256",
            },
        ).launch(grid=(grid2 + N_CTAS, 1, 1), block=(256, 1, 1), stream=stream)  # fmt: skip

    launch_gemm12_mxfp4_h6144_i768.kernel_name = name
    return launch_gemm12_mxfp4_h6144_i768


# Routed MXFP4 and shared MXFP8 GEMM1 / GEMM2 in one persistent launch (BF16-entry rows 449-3583).
#
# Both formats run their own tile bodies and quantization; producers precede consumers and never wait on them, the
# workgroup classes alias whole LDS arenas, and no output uses an atomic add.


@launcher
def compile_moe_gemm12_mxfp4_shared_mxfp8_h6144_i768(*, n_tokens, adaptive, shared_nt):
    """Four workgroup classes in launch order: shared GEMM1, routed GEMM1, shared GEMM2, routed GEMM2.

    The producers finish without waiting; a shared GEMM1 workgroup retires every wave's stores before its leader
    bumps the ready counter, and the last shared consumer restores the two ready words.
    """
    keyed = key_tuple(locals(), SOURCES)
    E, topk, bm, n_split = 128, 4, 128, 6

    _w13_nt = n_tokens <= 1536
    k1 = compile_moe_gemm1_mxfp4_h6144_i768(
        E=128, BLOCK_M=128, signal=True, w13_nt=_w13_nt
    )
    n_ready = getattr(k1, "ready_per_block", k1.n_tiles_n * 4)
    tile2, lds2, suffix = build_tile(
        bm=bm,
        E=E,
        topk=topk,
        n_tokens=n_tokens,
        n_split=n_split,
        adaptive=adaptive,
        wait_for=n_ready,
    )
    N_CTAS = k1.n_ctas
    t1, s1 = k1.lds_bytes
    t2, s2, stg, n_sids = lds2
    from .expert_common import wait_ready
    from .shared_expert_kernel import _gemm1, _gemm2

    # 128-row shared tiles through 1536 rows, 256-row tiles above
    shared_tiles = (2, 4) if n_tokens <= 1536 else (4, 4)
    sh1 = _gemm1(shared_tiles, schedule="write_through")
    sh2 = _gemm2((4, 4), nt=shared_nt)
    SHARED_SUB_SPLIT = sh1.sub_split
    name = (
        "kernel_gemm12_a4w4_shared_a8w8_h6144_i768"
        + suffix
        + ("_w13nt" if _w13_nt else "")
        + f"_st{shared_tiles[0]}x{shared_tiles[1]}"
        + ("_nt" if shared_nt else "")
    )

    # GEMM1 = tiles + scale slots + claim words, GEMM2 = tiles + scale slots + staging + ids. If both side by side
    # exceed the CU's 160 KB (BM256: 161 KB), GEMM1's scale slots share GEMM2's staging bytes instead of its slots.
    flat = max(t1, t2) + max(s1, s2) + stg + 4 * n_sids <= 160 * 1024
    a_bytes = max(s1, s2) if flat else max(s1, stg)
    b_bytes = stg if flat else s2

    raw_bytes = max(
        max(t1, t2) + a_bytes + b_bytes + 4 * max(n_sids, 4), sum(sh2.lds_bytes)
    )
    assert raw_bytes <= 160 * 1024, (raw_bytes, bm, t1, s1, t2, s2, stg, n_sids)

    @fx.struct
    class SharedStorage:
        all_lds: fx.Array[fx.Int8, raw_bytes, 16]

    @flyc.kernel(name=name)
    def kernel_gemm12(
        A: fx.Tensor,
        W13: fx.Tensor,
        HQ: fx.Tensor,
        A_scale: fx.Tensor,
        W13_scale: fx.Tensor,
        HS: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        n_tokens: fx.Int32,
        num_m_blocks: fx.Int32,
        a_scale_bytes: fx.Int32,
        tile_map_t: fx.Tensor,
        grid1: fx.Int32,
        W2: fx.Tensor,
        OUT: fx.Tensor,
        W2_scale: fx.Tensor,
        sorted_weights: fx.Tensor,
        num_valid_ids: fx.Tensor,
        ready: fx.Int64,
        A8: fx.Tensor,
        AS8: fx.Tensor,
        W138: fx.Tensor,
        WS138: fx.Tensor,
        Q8: fx.Tensor,
        S8: fx.Tensor,
        W28: fx.Tensor,
        WS28: fx.Tensor,
        OUT8: fx.Tensor,
        shared_ready: fx.Int64,
        nsh1: fx.Int32,
        nsh2: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        bx = fx.block_idx.x
        p1 = ((n_tokens + 255) // 256) * 6
        if const_expr(SHARED_SUB_SPLIT > 1):
            p1 = ((p1 + 7) // 8 * 8) * SHARED_SUB_SPLIT
        needed = p1
        if bx < nsh1:
            if bx < p1:
                sh1.tile(
                    lds.all_lds.ptr,
                    lds.all_lds.ptr + 131072,
                    lds.all_lds.ptr + 139264,
                    fx.Int32(bx),
                    A8,
                    W138,
                    Q8,
                    S8,
                    AS8,
                    WS138,
                    n_tokens,
                    fx.Int32(1536),
                    fx.Int32(0),
                    p1,
                )
                fx.rocdl.s_waitcnt(vmcnt=0)
                fx.gpu.barrier()
                if fx.thread_idx.x == 0:
                    global_atomic_add_agent(shared_ready, 1)
        elif bx < nsh1 + N_CTAS:
            bx = bx - nsh1
            k1.tile(
                lds.all_lds.ptr, (lds.all_lds.ptr+max(t1,t2)), fx.recast_iter(fx.Int32,(lds.all_lds.ptr+max(t1,t2))+a_bytes+b_bytes), bx,
                A, W13, HQ, A_scale, W13_scale, HS, sorted_ids, sorted_expert_ids,
                n_tokens, num_m_blocks, a_scale_bytes, tile_map_t, grid1, ready,
            )  # fmt: skip
        elif bx < nsh1 + N_CTAS + nsh2:
            wait_ready(shared_ready, needed, nsh2)
            sh2.tile(
                lds.all_lds.ptr,
                lds.all_lds.ptr + 131072,
                lds.all_lds.ptr + 139264,
                fx.Int32(bx - nsh1 - N_CTAS),
                Q8,
                W28,
                OUT8,
                S8,
                WS28,
                n_tokens,
                fx.Int32(6144),
                fx.Int32(0),
                ((n_tokens + 255) // 256) * 24,
            )
        else:
            bx = bx - nsh1 - nsh2
            if const_expr(flat):
                tile2(
                    lds.all_lds.ptr, (lds.all_lds.ptr+max(t1,t2)), (lds.all_lds.ptr+max(t1,t2))+a_bytes, fx.recast_iter(fx.Int32,(lds.all_lds.ptr+max(t1,t2))+a_bytes+b_bytes),
                    bx - N_CTAS, HQ, W2, OUT, HS, W2_scale, sorted_ids, sorted_expert_ids,
                    sorted_weights, num_valid_ids, n_tokens, num_m_blocks, ready,
                )  # fmt: skip
            else:
                tile2(
                    lds.all_lds.ptr, (lds.all_lds.ptr+max(t1,t2))+a_bytes, (lds.all_lds.ptr+max(t1,t2)), fx.recast_iter(fx.Int32,(lds.all_lds.ptr+max(t1,t2))+a_bytes+b_bytes),
                    bx - N_CTAS, HQ, W2, OUT, HS, W2_scale, sorted_ids, sorted_expert_ids,
                    sorted_weights, num_valid_ids, n_tokens, num_m_blocks, ready,
                )  # fmt: skip

    @flyc.jit
    def launch_gemm12_mxfp4_shared_mxfp8_h6144_i768(
        A: fx.Tensor,
        W13: fx.Tensor,
        HQ: fx.Tensor,
        A_scale: fx.Tensor,
        W13_scale: fx.Tensor,
        HS: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        n_tokens: fx.Int32,
        num_m_blocks: fx.Int32,
        a_scale_bytes: fx.Int32,
        tile_map_t: fx.Tensor,
        grid1: fx.Int32,
        W2: fx.Tensor,
        OUT: fx.Tensor,
        W2_scale: fx.Tensor,
        sorted_weights: fx.Tensor,
        num_valid_ids: fx.Tensor,
        ready: fx.Int64,
        A8: fx.Tensor,
        AS8: fx.Tensor,
        W138: fx.Tensor,
        WS138: fx.Tensor,
        Q8: fx.Tensor,
        S8: fx.Tensor,
        W28: fx.Tensor,
        WS28: fx.Tensor,
        OUT8: fx.Tensor,
        shared_ready: fx.Int64,
        nsh1: fx.Int32,
        nsh2: fx.Int32,
        grid2: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel_gemm12(
            A, W13, HQ, A_scale, W13_scale, HS, sorted_ids, sorted_expert_ids,
            n_tokens, num_m_blocks, a_scale_bytes, tile_map_t, grid1,
            W2, OUT, W2_scale, sorted_weights, num_valid_ids, ready,
            A8,AS8,W138,WS138,Q8,S8,W28,WS28,OUT8,shared_ready,nsh1,nsh2,
            value_attrs={
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": "256,256",
            },
        ).launch(grid=(grid2 + N_CTAS+nsh1+nsh2, 1, 1), block=(256, 1, 1), stream=stream)  # fmt: skip

    launch_gemm12_mxfp4_shared_mxfp8_h6144_i768.kernel_name = name
    return launch_gemm12_mxfp4_shared_mxfp8_h6144_i768
