# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/common/sort.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/sort_a16w4.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/common/sort_count_all.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/common/scale_sort_tile_map.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/common/sort_scales_all.py
#   amd_kernels/moe/mxfp4_h6144_i768_e128_top4/common/sort_tile_map.py
"""Sort routed rows by expert and lay them out in tiles."""

import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple
from sgl_amd_mono.common.precompile import run_compiled

from .compiled import PRELOAD_HINTS
from .device import pk_bf16, swap_xor1
from .expert_common import (
    _fp4,
    _hold,
    _lds_atomic_add_i32,
    _lds_ptr,
    _lds_ptr_at,
    _load8_cm,
    _mfma,
    _min,
    _raw_value,
    _swiglu,
    _ubfe8,
    wave_incl_scan_i32,
)
from .shared_expert_kernel import _e8m0_fp8, _fp8
from .tables import E, H, I
from .warm_up import launcher

SOURCES = kernel_sources(__name__)


# The routing sort's buffers and bounds (aiter's ``moe_3stage_sort.cuh`` contract), written by ``moe_sort_count_all``,
# ``moe_sort_scales_all`` and ``moe_sort_tile_map``.
#
# Outputs: ``sorted_ids[row] = token | slot << 24`` (padding rows: ``n_tokens``), ``sorted_weights`` (padding 0),
# ``sorted_expert_ids`` per block, ``num_valid_ids`` = [padded total, the last expert's first row]. Rows inside an expert
# come out in atomic arrival order; consumers do not rely on it.

SORT_CTAS = 128  # histogram / placement blocks
THREADS = 1024  # >= E and >= block_m


def max_sorted_rows(n_tokens: int, E: int, topk: int, block_m: int) -> int:
    """Aiter's bound: every active expert pads by < block_m rows."""
    active = min(E, n_tokens * topk)
    cumsum_max = n_tokens * topk + active * (block_m - 1)
    return ((cumsum_max + block_m - 1) // block_m) * block_m


@dataclass
class SortBuffers:
    sorted_ids: torch.Tensor
    sorted_expert_ids: torch.Tensor
    num_valid_ids: (
        torch.Tensor
    )  # [2] i32: padded row count, the last expert's first row
    sorted_weights: torch.Tensor
    block_offsets: torch.Tensor  # workspace [E * SORT_CTAS]: per-CTA counts
    max_sorted: int
    block_m: int

    @staticmethod
    def allocate(n_tokens, E, topk, block_m, device):
        ms = max_sorted_rows(n_tokens, E, topk, block_m)
        i32 = torch.int32
        return SortBuffers(
            sorted_ids=torch.empty(ms, dtype=i32, device=device),
            sorted_expert_ids=torch.empty(ms // block_m, dtype=i32, device=device),
            num_valid_ids=torch.empty(
                2, dtype=i32, device=device
            ),  # written by sort_place_pad
            sorted_weights=torch.empty(ms, dtype=torch.float32, device=device),
            block_offsets=torch.empty(E * SORT_CTAS, dtype=i32, device=device),
            max_sorted=ms,
            block_m=block_m,
        )

    def launch_args(self, topk_ids, topk_weights, n_tokens):
        return (
            topk_ids.contiguous().int().view(-1),
            topk_weights.contiguous().float().view(-1),
            self.sorted_ids,
            self.sorted_expert_ids,
            self.num_valid_ids,
            self.sorted_weights,
            self.block_offsets,
            int(n_tokens),
            torch.cuda.current_stream(),
        )


# One-workgroup expert sort for up to 768 tokens (16 / 32-row blocks); no output clearing.
# Above 512 tokens it runs 512 threads with 68 KiB of LDS.

SORT_RANK_FROM = 17
SORT_TOKEN_TIERS = (64, 128, 192, 256, 384, 448, 512, 640, 768)


@functools.cache
@launcher
def compile_a16w4_sort(
    *,
    E: int,
    topk: int,
    block_m: int,
    max_tokens: int,
    rank: bool = True,
    pair_meta: bool = False,
):
    """Histogram, padded-count scan and placement, with no cross-CTA state."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert E == 128
    assert (block_m & (block_m - 1)) == 0
    assert (not pair_meta) or block_m == 32
    threads = 512 if max_tokens >= 256 else 256
    assert threads >= E
    bm_shift = block_m.bit_length() - 1
    PPT = (max_tokens * topk + threads - 1) // threads
    tag = (
        f"e{E}_top{topk}_bm{block_m}_ppt{PPT}_t{threads}"
        + ("_rank" if rank else "")
        + ("_pm" if pair_meta else "")
    )
    COUNT = E + threads * PPT if rank else E
    CURSOR = E if rank else E + threads * PPT
    MS = max_sorted_rows(max_tokens, E, topk, block_m)
    CH = (MS // 4 + threads - 1) // threads
    TAB = CH * threads * 4
    assert TAB > MS
    NB = MS // block_m
    assert NB <= threads

    @fx.struct
    class Shared:
        count: fx.Array[fx.Int32, COUNT]
        cursor: fx.Array[fx.Int32, CURSOR]
        scan: fx.Array[fx.Int32, E]
        nvs: fx.Array[fx.Int32, 4]
        tab: fx.Array[fx.Int32, 2 * TAB, 16]
        blk: fx.Array[fx.Int32, threads + threads * PPT]

    @flyc.kernel(name=f"sort_a16w4_pairs_{tag}", known_block_size=[threads, 1, 1])
    def sort_a16w4(
        topk_ids: fx.Tensor,
        topk_w: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_w: fx.Tensor,
        sorted_eids: fx.Tensor,
        num_valid: fx.Tensor,
        n_tok: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        if bx == 0:
            count, cursor, blk = smem.count.ptr, smem.cursor.ptr, smem.blk.ptr
            scan = [smem.scan.ptr]
            n_pairs = n_tok * topk
            last_pair = n_pairs - 1
            t_lt_E = tx < E
            active = (n_pairs < E).select(n_pairs, fx.Int32(E))
            ms_rows = (
                (n_pairs + active * (block_m - 1) + (block_m - 1)) >> bm_shift
            ) << bm_shift
            ids_r = bo.create_buffer_resource(
                sorted_ids, max_size=False, num_records_bytes=ms_rows * 4
            )
            w_r = bo.create_buffer_resource(
                sorted_w, max_size=False, num_records_bytes=ms_rows * 4
            )
            e_r = bo.create_buffer_resource(
                sorted_eids, max_size=False, num_records_bytes=(ms_rows >> bm_shift) * 4
            )

            pairs = []
            for k in range_constexpr(PPT):
                p = tx + k * threads
                valid = p < n_pairs
                pc = valid.select(p, last_pair)
                pairs.append((p, valid, fx.Int32(topk_ids[pc]), fx.Float32(topk_w[pc])))

            lds16 = fx.logical_divide(
                fx.make_view(
                    fx.recast_iter(fx.Int32, smem.tab.ptr), fx.make_layout(2 * TAB, 1)
                ),
                fx.make_layout(4, 1),
            )
            lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)

            def lds_store16(tile, vec4):
                r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                r.store(vec4)
                fx.copy(lds_atom, r, fx.slice(lds16, (None, tile)))

            def lds_load16(tile):
                r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                fx.copy(lds_atom, fx.slice(lds16, (None, tile)), r)
                return Vec(r.load())

            pad_ids = Vec.from_elements([n_tok] * 4, fx.Int32)
            pad_w = Vec.filled(4, 0, fx.Int32)
            for j in range_constexpr(CH):
                lds_store16(tx + j * threads, pad_ids)
                lds_store16(tx + (j + CH) * threads, pad_w)
            tab = smem.tab.ptr

            if t_lt_E:
                count[tx] = 0
            fx.gpu.barrier()

            ranks = []
            for k, (p, valid, e, _w) in enumerate(pairs):
                if const_expr(rank):
                    slot = valid.select(e, fx.Int32(E + k * threads) + tx)
                    ranks.append(_lds_atomic_add_i32(count + slot, 1))
                else:
                    if valid:
                        _lds_atomic_add_i32(count + e, 1)
            fx.gpu.barrier()

            if wave == 0:
                c0, c1 = fx.Int32(count[lane * 2]), fx.Int32(count[lane * 2 + 1])
                p0 = (c0 + (block_m - 1)) & ~(block_m - 1)
                p1 = (c1 + (block_m - 1)) & ~(block_m - 1)
                pair_end = wave_incl_scan_i32(p0 + p1)
                pair_start = pair_end - (p0 + p1)
                for j in range_constexpr(2):
                    e_t = lane * 2 + j
                    start = pair_start + (p0 if const_expr(j == 1) else fx.Int32(0))
                    end = start + (p0 if const_expr(j == 0) else p1)
                    scan[0][e_t] = start if const_expr(rank) else end
                    if const_expr(not rank):
                        cursor[e_t] = start
                if const_expr(pair_meta):
                    mb0 = pair_start >> bm_shift
                    mb1 = (pair_start + p0) >> bm_shift
                    n4_0 = (c0 + 15) >> 6
                    rem0 = c0 & 63
                    n3_0 = ((rem0 >= 33) & (rem0 <= 48)).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                    n2_0 = ((rem0 >= 17) & (rem0 <= 32)).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                    n1_0 = ((rem0 >= 1) & (rem0 <= 16)).select(fx.Int32(1), fx.Int32(0))
                    n4_1 = (c1 + 15) >> 6
                    rem1 = c1 & 63
                    n3_1 = ((rem1 >= 33) & (rem1 <= 48)).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                    n2_1 = ((rem1 >= 17) & (rem1 <= 32)).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                    n1_1 = ((rem1 >= 1) & (rem1 <= 16)).select(fx.Int32(1), fx.Int32(0))
                    pcnt = (
                        (n4_0 + n4_1)
                        | ((n3_0 + n3_1) << 8)
                        | ((n2_0 + n2_1) << 16)
                        | ((n1_0 + n1_1) << 24)
                    )
                    pend = wave_incl_scan_i32(pcnt)
                    pstart = pend - pcnt
                    ptot = fx.Int32(fx.rocdl.readlane(T.i32, pend, fx.Int32(63)))
                    tot4 = ptot & 0xFF
                    tot3 = (ptot >> 8) & 0xFF
                    tot2 = (ptot >> 16) & 0xFF
                    tot1 = (ptot >> 24) & 0xFF
                    off4 = fx.Int32(0)
                    off3 = tot4
                    off2 = off3 + tot3
                    off1 = off2 + tot2
                    total_pairs = off1 + tot1
                    s4_0 = pstart & 0xFF
                    s3_0 = (pstart >> 8) & 0xFF
                    s2_0 = (pstart >> 16) & 0xFF
                    s1_0 = (pstart >> 24) & 0xFF
                    s4_1 = s4_0 + n4_0
                    s3_1 = s3_0 + n3_0
                    s2_1 = s2_0 + n2_0
                    s1_1 = s1_0 + n1_0
                    for ej, mbj, n4j, n3j, n2j, n1j, s4j, s3j, s2j, s1j in (
                        (lane * 2, mb0, n4_0, n3_0, n2_0, n1_0, s4_0, s3_0, s2_0, s1_0),
                        (
                            lane * 2 + 1,
                            mb1,
                            n4_1,
                            n3_1,
                            n2_1,
                            n1_1,
                            s4_1,
                            s3_1,
                            s2_1,
                            s1_1,
                        ),
                    ):
                        k4 = fx.Int32(0)
                        while k4 < n4j:
                            blk[off4 + s4j + k4] = (
                                ej | ((mbj + k4 * 2) << 8) | fx.Int32(4 << 20)
                            )
                            k4 = k4 + fx.Int32(1)
                        tail_mb = mbj + n4j * 2
                        if n3j != 0:
                            blk[off3 + s3j] = ej | (tail_mb << 8) | fx.Int32(3 << 20)
                        if n2j != 0:
                            blk[off2 + s2j] = ej | (tail_mb << 8) | fx.Int32(2 << 20)
                        if n1j != 0:
                            blk[off1 + s1j] = ej | (tail_mb << 8) | fx.Int32(1 << 20)
                    if lane == 63:
                        num_valid[1] = total_pairs
                        smem.nvs.ptr[1] = total_pairs
                if lane == 63:
                    num_valid[0] = pair_end
                    smem.nvs.ptr[0] = pair_end
            fx.gpu.barrier()

            rows = []
            for k, (p, valid, e, w) in enumerate(pairs):
                if const_expr(rank):
                    rows.append(fx.Int32(scan[0][e]) + ranks[k])
                else:
                    slot = valid.select(e, fx.Int32(E + k * threads) + tx)
                    rows.append(_lds_atomic_add_i32(cursor + slot, 1))
            nv = fx.Int32(smem.nvs.ptr[0])
            for k, (p, valid, e, w) in enumerate(pairs):
                r = valid.select(rows[k], fx.Int32(MS))
                tab[r] = ((p // topk) & 0x00FFFFFF) | ((p % topk) << 24)
                tab[r + TAB] = w.bitcast(fx.Int32)
                if const_expr(not pair_meta):
                    first = valid & ((r & (block_m - 1)) == 0)
                    blk[
                        first.select(
                            r >> bm_shift, fx.Int32(threads + k * threads) + tx
                        )
                    ] = e
            fx.gpu.barrier()

            tiles = []
            for j in range_constexpr(CH):
                t = tx + j * threads
                tiles.append((t, lds_load16(t), lds_load16(t + CH * threads)))
            blk_e = fx.Int32(blk[tx])
            n_e_out = (
                fx.Int32(smem.nvs.ptr[1]) if const_expr(pair_meta) else (nv >> bm_shift)
            )
            bo.buffer_store(blk_e, e_r, tx, mask=tx < n_e_out, cache_modifier=1)
            for t, vi, vw in tiles:
                in_rows = t * 4 < nv
                bo.buffer_store(vi, ids_r, t * 4, mask=in_rows, cache_modifier=1)
                bo.buffer_store(vw, w_r, t * 4, mask=in_rows, cache_modifier=1)

    @flyc.jit
    def launch_sort_pairs_mxfp4_a16w4(
        topk_ids: fx.Tensor,
        topk_w: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_w: fx.Tensor,
        sorted_eids: fx.Tensor,
        num_valid: fx.Tensor,
        n_tokens: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        sort_a16w4(
            topk_ids, topk_w, sorted_ids, sorted_w, sorted_eids, num_valid, n_tokens
        ).launch(grid=(1, 1, 1), block=(threads, 1, 1), stream=stream)

    launch_sort_pairs_mxfp4_a16w4.compile_hints = PRELOAD_HINTS
    return launch_sort_pairs_mxfp4_a16w4


def moe_sort_a16w4(topk_ids, topk_weights, E, block_m, *, rank=None, pair_meta=False):
    n_tokens, topk = topk_ids.shape
    if rank is None:
        rank = n_tokens >= SORT_RANK_FROM
    dev = topk_ids.device
    ms = max_sorted_rows(n_tokens, E, topk, block_m)
    sorted_ids = torch.empty(ms, dtype=torch.int32, device=dev)
    sorted_w = torch.empty(ms, dtype=torch.float32, device=dev)
    sorted_eids = torch.empty(ms // block_m, dtype=torch.int32, device=dev)
    num_valid = torch.empty(2, dtype=torch.int32, device=dev)
    assert n_tokens <= 768, f"sort_a16w4 supports n_tokens <= 768, got {n_tokens}"
    launch = compile_a16w4_sort(
        E=E,
        topk=topk,
        block_m=block_m,
        max_tokens=next(t for t in SORT_TOKEN_TIERS if n_tokens <= t),
        rank=rank,
        pair_meta=pair_meta,
    )
    run_compiled(
        launch,
        topk_ids.contiguous().int().view(-1),
        topk_weights.contiguous().float().view(-1),
        sorted_ids,
        sorted_w,
        sorted_eids,
        num_valid,
        int(n_tokens),
        torch.cuda.current_stream(),
    )
    return sorted_ids, sorted_w, sorted_eids, num_valid


# Upstream ``sort.py``'s routing sort in one launch, plus GEMM1's tile map: every CTA histograms all (token, slot) pairs in
# LDS itself (those before its range and the rest: the totals and per-CTA prefix ``sort_place_pad`` reads from the
# workspace), then pads, scans, places and pads as ``sort_place_pad``. Each CTA reads all of ``topk_ids`` (L2 resident),
# so the host takes it while that costs less than the second launch.
#
# Block b's expert comes from a search over the start rows (blocks spread over all CTAs, so skewed routing does not
# serialize them); the same thread writes block b's ``I // 128`` entries of the tile map (``expert_common.py``).


@functools.cache
@launcher
def compile_moe_sort_count_all(*, E: int, topk: int, block_m: int, I: int):  # noqa: E741
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert (block_m & (block_m - 1)) == 0 and max(E, block_m) <= THREADS
    assert topk == 4 and 2 * E <= THREADS
    NB_N = I // 128
    N_BITS = (NB_N - 1).bit_length()
    assert _MAX_BLOCKS * NB_N + 16 <= SORT_CTAS * THREADS  # the tail in one pass
    experts_per_cta = (E + SORT_CTAS - 1) // SORT_CTAS
    bm_shift = block_m.bit_length() - 1
    tag = f"E{E}_K{topk}_BM{block_m}"
    SCAN_W = THREADS
    E_WAVES = (E + 63) // 64  # waves holding an expert's padded total
    search_steps = E.bit_length() + 1
    # SUB counters per histogram bin, picked by lane: lanes of a wave that count the same expert (skewed routing) hit
    # SUB addresses, not one (an LDS atomic to one address serializes the wave's lanes)
    SUB = 8
    assert (2 * E * SUB) % THREADS == 0 and 2 * E <= THREADS

    @fx.struct
    class Shared:
        cursor: fx.Array[fx.Int32, E]
        total: fx.Array[fx.Int32, E]
        starts: fx.Array[fx.Int32, E + 1]  # expert start rows, [E] = padded total
        hist: fx.Array[
            fx.Int32, 2 * E * SUB
        ]  # pairs before this CTA's range | the rest, SUB counters each
        scan: fx.Array[fx.Int32, 2 * SCAN_W]

    def pair_range(n_tok, bx):
        """This CTA's [start, end) of the n_tok * topk routing pairs (as upstream's sort.py)."""
        total = n_tok * topk
        per_cta = (total + (SORT_CTAS - 1)) // SORT_CTAS
        start = bx * per_cta
        end = start + per_cta
        return start, (end < total).select(end, total)

    @flyc.kernel(
        name=f"sort_all_place_pad_tile_map_{tag}_i{I}", known_block_size=[THREADS, 1, 1]
    )
    def sort_all_place_pad(
        topk_ids: fx.Tensor,
        topk_w: fx.Tensor,
        num_valid: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_w: fx.Tensor,
        tile_map: fx.Tensor,  # [grid_entries + 1] i32
        n_tok: fx.Int32,
        grid_entries: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        cursor, total_c, starts, hist = (
            smem.cursor.ptr,
            smem.total.ptr,
            smem.starts.ptr,
            smem.hist.ptr,
        )
        scan = [smem.scan.ptr, smem.scan.ptr + SCAN_W]
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        start, end = pair_range(n_tok, bx)
        # 1. histogram of all pairs: [0, E) those before this CTA's range, [E, 2E) the rest, SUB counters per bin
        for z in range_constexpr(2 * E * SUB // THREADS):
            hist[tx + z * THREADS] = 0
        fx.gpu.barrier()
        sub = tx % SUB
        ids_r = bo.create_buffer_resource(
            topk_ids, max_size=False, num_records_bytes=n_tok * (topk * 4)
        )
        for ct in range(tx, n_tok, THREADS):
            cv = Vec(bo.buffer_load(ids_r, ct * topk, vec_width=4, dtype=fx.Int32))
            for ck in range_constexpr(topk):
                cp = ct * topk + ck
                half = (cp >= start).select(fx.Int32(E), fx.Int32(0))
                _lds_atomic_add_i32(hist + (half + fx.Int32(cv[ck])) * SUB + sub, 1)
        fx.gpu.barrier()
        if tx < 2 * E:
            hs = fx.Int32(0)
            for j in range_constexpr(SUB):
                hs = hs + fx.Int32(hist[tx * SUB + j])
            scan[1][tx] = hs
        fx.gpu.barrier()
        # 2. inclusive scan of the padded totals (0 beyond E) -> start rows
        in_e = tx < E
        ec = in_e.select(tx, fx.Int32(0))
        pre = fx.Int32(scan[1][ec])
        tot = pre + fx.Int32(scan[1][E + ec])
        padded = in_e.select((tot + (block_m - 1)) & ~(block_m - 1), fx.Int32(0))
        if in_e:
            total_c[tx] = tot
        # per wave by DPP, the totals of the waves holding experts through LDS (one barrier, not one per round)
        incl = wave_incl_scan_i32(padded)
        lane, wave = tx % 64, tx // 64
        scan[0][(lane == 63).select(wave, fx.Int32(E_WAVES))] = incl
        fx.gpu.barrier()
        for w in range_constexpr(E_WAVES - 1):
            incl = incl + (fx.Int32(w) < wave).select(fx.Int32(scan[0][w]), fx.Int32(0))
        if in_e:
            st = incl - padded
            starts[tx] = st
            cursor[tx] = st + pre
        if tx == E - 1:
            starts[E] = incl
        fx.gpu.barrier()
        nv = fx.Int32(starts[E])
        if bx == 0:
            if tx == 0:
                num_valid[0] = nv
                num_valid[1] = fx.Int32(starts[E - 1])  # the last expert's first row
        # 3. block b = gtid: its expert = the first e with starts[e + 1] > b * block_m, its tile-map entries; then the
        #    tile map's -1 tail and count
        gtid = bx * THREADS + tx
        vb = nv >> bm_shift
        if gtid < vb:
            r0 = gtid << bm_shift
            lo = fx.Int32(0)
            n = fx.Int32(E)
            for _ in range_constexpr(search_steps):
                hn = n // 2
                mid = lo + hn
                probe = fx.Int32(starts[(mid < E).select(mid + 1, fx.Int32(E))])
                go_right = (n > 0) & (probe <= r0)
                lo = go_right.select(mid + 1, lo)
                n = go_right.select(n - hn - 1, hn)
            sorted_expert_ids[gtid] = lo
            blo = fx.Int32(starts[lo]) >> bm_shift
            cnt = (fx.Int32(starts[lo + 1]) >> bm_shift) - blo
            for nn in range_constexpr(NB_N):
                tile_map[blo * NB_N + cnt * nn + (gtid - blo)] = (gtid << N_BITS) | nn
        tail = vb * NB_N + gtid
        if tail < grid_entries:
            tile_map[tail] = fx.Int32(-1)
        if gtid == 0:
            tile_map[grid_entries] = vb * NB_N
        # 4. place this CTA's pairs
        for pi in range(start + tx, end, THREADS):
            pp = fx.Int32(pi)
            prow = _lds_atomic_add_i32(cursor + fx.Int32(topk_ids[pp]), 1)
            sorted_ids[prow] = ((pp // topk) & 0x00FFFFFF) | ((pp % topk) << 24)
            sorted_w[prow] = fx.Float32(topk_w[pp])
        # 5. padding: every expert pads by < block_m rows, lanes [0, block_m) do it
        if tx < block_m:
            for ee in range_constexpr(experts_per_cta):
                pe = bx * experts_per_cta + ee
                if pe < E:
                    zlo = fx.Int32(starts[pe]) + fx.Int32(total_c[pe]) + tx
                    for zr in range(zlo, fx.Int32(starts[pe + 1]), THREADS):
                        sorted_ids[fx.Int32(zr)] = n_tok  # token n_tokens, slot 0
                        sorted_w[fx.Int32(zr)] = fx.Float32(0.0)

    @flyc.jit
    def launch_sort_all_tile_map_mxfp4_i768(
        topk_ids: fx.Tensor,
        topk_w: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        num_valid: fx.Tensor,
        sorted_w: fx.Tensor,
        tile_map: fx.Tensor,
        n_tokens: fx.Int32,
        grid_entries: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        sort_all_place_pad(
            topk_ids, topk_w, num_valid, sorted_expert_ids, sorted_ids, sorted_w, tile_map,
            n_tokens, grid_entries,
        ).launch(grid=(SORT_CTAS, 1, 1), block=(THREADS, 1, 1), stream=stream)  # fmt: skip

    return launch_sort_all_tile_map_mxfp4_i768


def moe_sort_count_all(
    bufs, topk_ids, topk_weights, tile_map, grid_entries, n_tokens, *, E, I
):  # noqa: E741
    """The routing sort into ``bufs`` (a ``SortBuffers``) and GEMM1's tile map, one launch."""
    import torch

    # the cached CompiledFunction: a direct jit call re-resolves its cache key on every call (~100+ us of host time)
    run_compiled(
        compile_moe_sort_count_all(E=E, topk=topk_ids.shape[1], block_m=bufs.block_m, I=I),
        *bufs.launch_args(topk_ids, topk_weights, n_tokens)[:6],
        tile_map.view(-1),
        int(n_tokens),
        int(grid_entries),
        torch.cuda.current_stream(),
    )  # fmt: skip


# GEMM1's sorted + swizzled e8m0 activation scales (H 6144: 192 bytes per token row, the bytes of aiter's
# ``e8m0_shuffle`` of the gathered rows) and, with ``with_tile_map``, the tile map (``expert_common.py``) from the first ``TM_CTAS``
# CTAs, in one launch (gfx950).
#
# Per 32-row tile, each row gathers its token's 192 scale bytes (8 threads per row, three 8-B masked loads; invalid and
# padding rows stage 0), then the tile's byte (xl, y) lands at tile * 6144 + (y // 8) * 256 + ((y % 8) % 4) * 64 +
# (xl % 16) * 4, packed little-endian as [xl][y], [xl + 16][y], [xl][y + 4], [xl + 16][y + 4]. Tiles past
# num_valid_ids[0] are skipped (the GEMM never reads them).

SCN = 192  # H / 32 scale bytes per token row
LDS_STRIDE = SCN + 4  # +4B pad: kills the 32-bank aliasing of the xl/xl+16 reads
TILE_B = 32 * SCN  # 6144 B per swizzled tile

TM_CTAS = 16  # the tile_map duty lives on CTAs [0, TM_CTAS)
_MAX_BLOCKS = 4096  # tile_map_grid: >= max_sorted / BM at every covered shape
_SEARCH_STEPS = 13  # 2^13 > _MAX_BLOCKS


def _lds_u8(base, off):
    v = llvm.LoadOp(
        _ir.IntegerType.get_signless(8), _lds_ptr_at(base + off), alignment=1
    ).result
    return fx.Int32(llvm.ZExtOp(T.i32, v).result)


def _lds_store_dw(val, base, off):
    llvm.StoreOp(fx.Int32(val).ir_value(), _lds_ptr_at(base + off), alignment=4)


@launcher
def compile_scale_sort_tile_map(
    *, block_m: int, a_group_bj: int = 0, with_tile_map: bool = True
):
    """The scale sort for sort blocks of ``block_m`` rows, with the tile map on the first ``TM_CTAS`` CTAs.

    Args:
        a_group_bj: the tile map's grouped order (a trace-time int; 0: n-major).
        with_tile_map: False drops the tile-map CTAs (the routing sort writes the map; their two 13-step binary
            searches over global memory were this kernel's longest path).
    """
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    bm_shift = block_m.bit_length() - 1
    name = f"scale_sort_tile_map_h6144_i768_bm{block_m}"
    if not with_tile_map:
        name = f"scale_sort_h6144_i768_bm{block_m}"
    if a_group_bj:
        name += f"_agrp{a_group_bj}"
    TM = TM_CTAS if with_tile_map else 0
    NB_N = 6  # I // 128 with I = 768
    N_BITS = (NB_N - 1).bit_length()
    TAIL_ITERS = (_MAX_BLOCKS * NB_N + 8) // (256 * TM_CTAS) + 1
    assert a_group_bj == 0 or NB_N % a_group_bj == 0

    @fx.struct
    class Shared:
        stage: fx.Array[fx.Int8, 32 * LDS_STRIDE]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        scale: fx.Tensor,  # [n_tok, SCN] u8, token order
        sorted_ids: fx.Tensor,  # [capacity] i32, token | slot<<24
        sorted_expert_ids: fx.Tensor,  # [capacity // block_m] i32
        num_valid: fx.Tensor,  # [2] i32
        out: fx.Tensor,  # [capacity32, SCN] u8, swizzled tiles
        tile_map: fx.Tensor,  # [grid_entries + 1] i32
        n_tok: fx.Int32,
        grid_entries: fx.Int32,
        i32_sid_dw: fx.Int32,  # sorted_ids capacity in dwords (bounds for masks)
    ):
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        nv = fx.Int32(num_valid[0])
        if bx < TM:
            # upstream tile_map.py's kernel: thread gtid handles sorted block gtid
            gtid = bx * 256 + tx
            vb = nv >> bm_shift  # valid blocks (num_valid is BM-padded)

            def _eid(i):
                return fx.Int32(sorted_expert_ids[i])

            def _bound(e, upper):
                """First index in [0, vb) whose expert id is > e / >= e."""
                lo = fx.Int32(0)
                n = vb
                for _ in range_constexpr(_SEARCH_STEPS):
                    half = n // 2
                    mid = lo + half
                    probe = _eid(_min(mid, vb - 1))
                    go_right = (n > 0) & ((probe <= e) if upper else (probe < e))
                    lo = go_right.select(mid + 1, lo)
                    n = go_right.select(n - half - 1, half)
                return lo

            m = gtid
            if m < vb:
                e = _eid(m)
                lo = _bound(e, False)
                hi = _bound(e, True)
                cnt = hi - lo
                # upstream tile_map.py's _pos: n-major, or 8-m-block x a_group_bj-slab groups, m fastest
                for n in range_constexpr(NB_N):
                    if const_expr(a_group_bj > 0):
                        mg = (m - lo) // 8
                        mi = (m - lo) - mg * 8
                        gs = _min(cnt - mg * 8, fx.Int32(8))
                        pos = (
                            lo * NB_N
                            + mg * (8 * NB_N)
                            + (n // a_group_bj) * (gs * a_group_bj)
                            + (n % a_group_bj) * gs
                            + mi
                        )
                    else:
                        pos = lo * NB_N + cnt * n + (m - lo)
                    tile_map[pos] = (m << N_BITS) | n
            tail0 = vb * NB_N
            for it in range_constexpr(TAIL_ITERS):
                i = tail0 + gtid + it * (256 * TM_CTAS)
                if i < grid_entries:
                    tile_map[i] = fx.Int32(-1)
            if gtid == 0:
                tile_map[grid_entries] = tail0
        else:
            tile = bx - TM
            if tile * 32 < nv:
                lds = fx.SharedAllocator().allocate(Shared).peek()
                base = fx.Int32(fx.ptrtoint(lds.stage.ptr))
                # load phase: thread handles row i = tx//8, bytes [kk, kk+24)
                i = tx // 8
                kk4 = (tx % 8) * 6  # 24 bytes = 6 dwords; kk4 = kk / 4
                row = tile * 32 + i
                # masked: rows >= num_valid (past capacity too) load 0, which the row < nv term excludes again
                idr = bo.create_buffer_resource(
                    sorted_ids, max_size=False, num_records_bytes=i32_sid_dw * 4
                )
                in_nv = row < nv
                sid = fx.Int32(
                    bo.buffer_load(idr, row, vec_width=1, dtype=fx.Int32, mask=in_nv)
                )
                tok = sid & 0x00FFFFFF
                ok = in_nv & (tok < n_tok)
                sr = bo.create_buffer_resource(
                    scale, max_size=False, num_records_bytes=n_tok * SCN
                )
                row_dw = tok * (SCN // 4) + kk4
                w = [
                    Vec(
                        bo.buffer_load(
                            sr,
                            row_dw + 2 * j,
                            vec_width=2,
                            dtype=fx.Int32,
                            mask=ok,
                        )
                    )
                    for j in range_constexpr(3)
                ]
                for j in range_constexpr(3):
                    for d in range_constexpr(2):
                        _lds_store_dw(
                            fx.Int32(w[j][d]),
                            base,
                            i * LDS_STRIDE + (kk4 + 2 * j + d) * 4,
                        )
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                # store phase: 1536 dwords; thread tx takes d = tx + 256*j
                or_ = bo.create_buffer_resource(out, max_size=True)
                tile_dw = tile * (TILE_B // 4)
                for j in range_constexpr(6):
                    d = tx + 256 * j
                    y_blk = d >> 6
                    t63 = d & 63
                    xl = t63 & 15
                    c = t63 >> 4
                    col_a = y_blk * 8 + c
                    b0 = _lds_u8(base, xl * LDS_STRIDE + col_a)
                    b1 = _lds_u8(base, (xl + 16) * LDS_STRIDE + col_a)
                    b2 = _lds_u8(base, xl * LDS_STRIDE + col_a + 4)
                    b3 = _lds_u8(base, (xl + 16) * LDS_STRIDE + col_a + 4)
                    packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                    bo.buffer_store(packed, or_, tile_dw + y_blk * 64 + c * 16 + xl)

    @flyc.jit
    def launch_scale_sort_tile_map_mxfp4_i768(
        scale: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        num_valid: fx.Tensor,
        out: fx.Tensor,
        tile_map: fx.Tensor,
        n_tok: fx.Int32,
        grid_entries: fx.Int32,
        n_tiles: fx.Int32,
        i32_sid_dw: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            scale,
            sorted_ids,
            sorted_expert_ids,
            num_valid,
            out,
            tile_map,
            n_tok,
            grid_entries,
            i32_sid_dw,
        ).launch(
            grid=(fx.Int64(n_tiles + TM), 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    launch_scale_sort_tile_map_mxfp4_i768.kernel_name = name
    return launch_scale_sort_tile_map_mxfp4_i768


@functools.cache
def _get_scale_sort_tile_map(
    block_m: int, a_group_bj: int = 0, with_tile_map: bool = True
):
    return compile_scale_sort_tile_map(
        block_m=block_m, a_group_bj=a_group_bj, with_tile_map=with_tile_map
    )


def scale_sort_tile_map(
    scale: torch.Tensor,  # [n_tokens, 192] u8 / fp8_e8m0, token order
    sorted_ids: torch.Tensor,  # [capacity] int32
    sorted_expert_ids: torch.Tensor,  # [capacity // block_m] int32
    num_valid: torch.Tensor,  # [2] int32
    out: torch.Tensor,  # [capacity32, 192] u8 / fp8_e8m0 (swizzled out)
    tile_map: torch.Tensor,  # [grid_entries + 1] int32
    grid_entries: int,
    n_tokens: int,
    block_m: int,
    a_group_bj: int = 0,
    with_tile_map: bool = True,
) -> None:
    """GEMM1's sorted + swizzled activation scales and, with ``with_tile_map``, the tile map, in one launch."""
    n_tiles = (sorted_ids.numel() + 31) // 32
    run_compiled(
        _get_scale_sort_tile_map(block_m, a_group_bj, with_tile_map),
        scale.view(torch.uint8).view(-1),
        sorted_ids.view(-1),
        sorted_expert_ids.view(-1),
        num_valid.view(-1),
        out.view(torch.uint8).view(-1),
        tile_map.view(-1),
        n_tokens,
        grid_entries,
        n_tiles,
        sorted_ids.numel(),
        torch.cuda.current_stream(),
    )


# ``moe_sort_count_all``'s routing sort and tile map plus ``scale_sort_tile_map``'s scale tiles, in one launch.
#
# The scale tiles need every row's token, so placement is owned by row blocks, not pair ranges: CTA c owns the sorted
# blocks ``[c * bpc, (c + 1) * bpc)`` (skewed routing spreads a hot expert's blocks over many CTAs), and a block scan of
# the threads' match counts of the block's expert ranks its pairs in pair order. Rows inside an expert thus come out in
# pair order, not atomic order; a GEMM output element depends on its own row only, so the entry's outputs are bit-equal.

# tokens per thread of the pair scan, by token count (one compile each)
TPT_TIERS = ((1024, 1), (2048, 2), (4096, 4), (8192, 8))
MAX_TOKENS = TPT_TIERS[-1][0]


def tpt_for(n_tokens: int) -> int:
    for bound, tpt in TPT_TIERS:
        if n_tokens <= bound:
            return tpt
    raise ValueError(
        f"sort_scales_all covers up to {MAX_TOKENS} tokens, got {n_tokens}"
    )


@functools.cache
@launcher
def compile_moe_sort_scales_all(*, E: int, topk: int, block_m: int, I: int, tpt: int):  # noqa: E741
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert (block_m & (block_m - 1)) == 0 and 128 <= block_m <= THREADS
    assert topk == 4 and 2 * E <= THREADS
    NB_N = I // 128
    N_BITS = (NB_N - 1).bit_length()
    assert _MAX_BLOCKS * NB_N + 16 <= SORT_CTAS * THREADS  # the tail in one pass
    bm_shift = block_m.bit_length() - 1
    tag = f"E{E}_K{topk}_BM{block_m}"
    NWAVE = THREADS // 64
    search_steps = E.bit_length() + 1
    SUB = 8  # sub-counters per histogram bin, picked by lane (skewed routing)
    assert (E * SUB) % THREADS == 0
    TILES = block_m // 32  # 32-row scale tiles per block
    TPP = THREADS // 256  # tiles staged per pass (256 threads per tile)
    PASSES = TILES // TPP
    assert TILES % TPP == 0
    max_blocks = max_sorted_rows(THREADS * tpt, E, topk, block_m) // block_m
    BPC_MAX = (max_blocks + SORT_CTAS - 1) // SORT_CTAS

    @fx.struct
    class Shared:
        total: fx.Array[fx.Int32, E]
        starts: fx.Array[fx.Int32, E + 1]  # expert start rows, [E] = padded total
        hist: fx.Array[fx.Int32, E * SUB]
        wsum: fx.Array[fx.Int32, NWAVE + 1]  # wave totals of a block scan
        blk_e: fx.Array[fx.Int32, 1]  # the current block's expert
        rows: fx.Array[
            fx.Int32, block_m + 64
        ]  # the block's sorted ids, then a dump slot per lane
        stage: fx.Array[fx.Int8, TPP * 32 * LDS_STRIDE]

    @flyc.kernel(
        name=f"sort_all_place_pad_tile_map_scales_{tag}_i{I}_t{tpt}",
        known_block_size=[THREADS, 1, 1],
    )
    def sort_scales_all(
        topk_ids: fx.Tensor,
        topk_w: fx.Tensor,
        num_valid: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_w: fx.Tensor,
        tile_map: fx.Tensor,  # [grid_entries + 1] i32
        scale: fx.Tensor,  # [n_tok, SCN] u8, token order
        out: fx.Tensor,  # [capacity32, SCN] u8, swizzled tiles
        n_tok: fx.Int32,
        grid_entries: fx.Int32,
        i32_ctas: fx.Int32,  # grid size (>= SORT_CTAS)
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        total_c, starts, hist, rows = (
            smem.total.ptr,
            smem.starts.ptr,
            smem.hist.ptr,
            smem.rows.ptr,
        )
        stage_base = fx.Int32(fx.ptrtoint(smem.stage.ptr))
        wsum, blk_e = smem.wsum.ptr, smem.blk_e.ptr
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = tx // 64

        def block_incl_scan(v):
            """Inclusive scan of v over the block: per wave by DPP, then the wave totals through LDS and one barrier;
            the caller barriers before the next scan."""
            x = wave_incl_scan_i32(v)
            wsum[(lane == 63).select(wave, fx.Int32(NWAVE))] = x  # [NWAVE] = dump slot
            fx.gpu.barrier()
            off = fx.Int32(0)
            for w in range_constexpr(NWAVE):
                off = off + (fx.Int32(w) < wave).select(fx.Int32(wsum[w]), fx.Int32(0))
            return x + off

        # 1. this thread's tokens' ids; histogram of all pairs
        for z in range_constexpr(E * SUB // THREADS):
            hist[tx + z * THREADS] = 0
        ids_r = bo.create_buffer_resource(
            topk_ids, max_size=False, num_records_bytes=n_tok * (topk * 4)
        )
        toks, ok, cid = [], [], []
        for j in range_constexpr(tpt):
            t = tx + j * THREADS  # coalesced; the rank order is (thread, j, slot)
            v = t < n_tok
            toks.append(t)
            ok.append(v)
            cid.append(
                Vec(
                    bo.buffer_load(ids_r, t * topk, vec_width=4, dtype=fx.Int32, mask=v)
                )
            )
        fx.gpu.barrier()
        sub = tx % SUB
        for j in range_constexpr(tpt):
            if ok[j]:
                for k in range_constexpr(topk):
                    _lds_atomic_add_i32(hist + fx.Int32(cid[j][k]) * SUB + sub, 1)
        fx.gpu.barrier()
        # 2. totals, inclusive scan of the padded totals -> start rows
        in_e = tx < E
        ec = in_e.select(tx, fx.Int32(0))
        tot = fx.Int32(0)
        for s in range_constexpr(SUB):
            tot = tot + fx.Int32(hist[ec * SUB + s])
        padded = in_e.select((tot + (block_m - 1)) & ~(block_m - 1), fx.Int32(0))
        if in_e:
            total_c[tx] = tot
        incl = block_incl_scan(padded)
        if in_e:
            starts[tx] = incl - padded
        if tx == E - 1:
            starts[E] = incl
        fx.gpu.barrier()
        nv = fx.Int32(starts[E])
        if bx == 0:
            if tx == 0:
                num_valid[0] = nv
                num_valid[1] = fx.Int32(starts[E - 1])  # the last expert's first row

        def expert_of_row(r0):
            """The first e with starts[e + 1] > r0."""
            lo = fx.Int32(0)
            n = fx.Int32(E)
            for _ in range_constexpr(search_steps):
                hn = n // 2
                mid = lo + hn
                probe = fx.Int32(starts[(mid < E).select(mid + 1, fx.Int32(E))])
                go_right = (n > 0) & (probe <= r0)
                lo = go_right.select(mid + 1, lo)
                n = go_right.select(n - hn - 1, hn)
            return lo

        # 3. block b = gtid: its expert and tile-map entries; the tile map's tail, count
        gtid = bx * THREADS + tx
        vb = nv >> bm_shift
        if gtid < vb:
            lo = expert_of_row(gtid << bm_shift)
            sorted_expert_ids[gtid] = lo
            blo = fx.Int32(starts[lo]) >> bm_shift
            cnt = (fx.Int32(starts[lo + 1]) >> bm_shift) - blo
            for nn in range_constexpr(NB_N):
                tile_map[blo * NB_N + cnt * nn + (gtid - blo)] = (gtid << N_BITS) | nn
        tail = vb * NB_N + gtid
        if tail < grid_entries:
            tile_map[tail] = fx.Int32(-1)
        if gtid == 0:
            tile_map[grid_entries] = vb * NB_N
        # 4. this CTA's blocks: placement in pair order, padding, scale tiles (the host launches a CTA per possible
        #    block, so bpc is 1; the loop keeps any grid valid)
        bpc = (vb + (i32_ctas - 1)) // i32_ctas
        b0 = bx * bpc
        b1 = b0 + bpc
        b1 = (b1 < vb).select(b1, vb)
        sr = bo.create_buffer_resource(
            scale, max_size=False, num_records_bytes=n_tok * SCN
        )
        or_ = bo.create_buffer_resource(out, max_size=True)
        w_r = bo.create_buffer_resource(
            topk_w, max_size=False, num_records_bytes=n_tok * (topk * 4)
        )
        for blk in range(b0, b1):
            row0 = fx.Int32(blk) << bm_shift
            # the block's expert: the one whose padded rows hold row0 (one compare per thread, no dependent search)
            if in_e:
                if (fx.Int32(starts[tx]) <= row0) & (row0 < fx.Int32(starts[tx + 1])):
                    blk_e[0] = tx
            fx.gpu.barrier()
            e = fx.Int32(blk_e[0])
            e_start = fx.Int32(starts[e])
            e_tot = fx.Int32(total_c[e])
            r0 = row0 - e_start  # the block's first rank of e
            # exclusive scan of the threads' match counts of e
            mc = fx.Int32(0)
            for j in range_constexpr(tpt):
                for k in range_constexpr(topk):
                    hit = ok[j] & (fx.Int32(cid[j][k]) == e)
                    mc = mc + hit.select(fx.Int32(1), fx.Int32(0))
            rank = block_incl_scan(mc) - mc - r0
            # the pairs ranked in this block put their id in its LDS row (no branch: the others write their lane's dump
            # slot)
            for j in range_constexpr(tpt):
                for k in range_constexpr(topk):
                    hit = ok[j] & (fx.Int32(cid[j][k]) == e)
                    put = hit & (rank >= 0) & (rank < block_m)
                    rows[put.select(rank, block_m + lane)] = (toks[j] & 0x00FFFFFF) | (
                        k << 24
                    )
                    rank = rank + hit.select(fx.Int32(1), fx.Int32(0))
            fx.gpu.barrier()
            # one thread per row: sorted id and weight (stored after the first scale loads are out); rows past e's total
            # are padding
            in_b = tx < block_m
            pad = r0 + tx >= e_tot
            val = (pad | ~in_b).select(
                n_tok, fx.Int32(rows[in_b.select(tx, fx.Int32(0))])
            )
            pair = (val & 0x00FFFFFF) * topk + (val >> 24)
            wgt = fx.Float32(
                bo.buffer_load(
                    w_r, pair, vec_width=1, dtype=fx.Float32, mask=~pad & in_b
                )
            )
            # scale tiles: 256 threads per tile, TPP tiles per pass
            lt = tx % 256
            ti = tx // 256
            i = lt // 8  # row of the tile
            kk4 = (lt % 8) * 6  # 24 bytes = 6 dwords of the row
            st = stage_base + ti * (32 * LDS_STRIDE)
            for p in range_constexpr(PASSES):
                tile_r = (p * TPP + ti) * 32  # first row of the tile in the block
                okr = r0 + tile_r + i < e_tot  # padding rows stage zeros
                tok = fx.Int32(rows[okr.select(tile_r + i, fx.Int32(0))]) & 0x00FFFFFF
                row_dw = tok * (SCN // 4) + kk4
                wv = [
                    Vec(
                        bo.buffer_load(
                            sr, row_dw + 2 * jj, vec_width=2, dtype=fx.Int32, mask=okr
                        )
                    )
                    for jj in range_constexpr(3)
                ]
                if p == 0:
                    if in_b:
                        sorted_ids[row0 + tx] = val  # padding: token n_tokens, slot 0
                        sorted_w[row0 + tx] = wgt  # padding: 0 (masked load)
                for jj in range_constexpr(3):
                    for dd in range_constexpr(2):
                        _lds_store_dw(
                            fx.Int32(wv[jj][dd]),
                            st,
                            i * LDS_STRIDE + (kk4 + 2 * jj + dd) * 4,
                        )
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                tile_dw = ((row0 + tile_r) >> 5) * (TILE_B // 4)
                for jj in range_constexpr(6):
                    dw = lt + 256 * jj
                    y_blk = dw >> 6
                    t63 = dw & 63
                    xl = t63 & 15
                    c = t63 >> 4
                    col_a = y_blk * 8 + c
                    q0 = _lds_u8(st, xl * LDS_STRIDE + col_a)
                    q1 = _lds_u8(st, (xl + 16) * LDS_STRIDE + col_a)
                    q2 = _lds_u8(st, xl * LDS_STRIDE + col_a + 4)
                    q3 = _lds_u8(st, (xl + 16) * LDS_STRIDE + col_a + 4)
                    packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24)
                    bo.buffer_store(packed, or_, tile_dw + y_blk * 64 + c * 16 + xl)
                fx.gpu.barrier()

    @flyc.jit
    def launch_sort_scales_all_mxfp4_i768(
        topk_ids: fx.Tensor,
        topk_w: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        num_valid: fx.Tensor,
        sorted_w: fx.Tensor,
        tile_map: fx.Tensor,
        scale: fx.Tensor,
        out: fx.Tensor,
        n_tokens: fx.Int32,
        grid_entries: fx.Int32,
        i32_ctas: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        sort_scales_all(
            topk_ids, topk_w, num_valid, sorted_expert_ids, sorted_ids, sorted_w, tile_map,
            scale, out, n_tokens, grid_entries, i32_ctas,
        ).launch(grid=(fx.Int64(i32_ctas), 1, 1), block=(THREADS, 1, 1), stream=stream)  # fmt: skip

    assert BPC_MAX >= 1
    return launch_sort_scales_all_mxfp4_i768


def moe_sort_scales_all(
    bufs, topk_ids, topk_weights, scale, a_s, tile_map, grid_entries, n_tokens, *, E, I
):  # noqa: E741
    """The routing sort into ``bufs`` (a ``SortBuffers``), GEMM1's tile map and the sorted scale tiles ``a_s`` (rows <
    num_valid) in one launch, up to ``MAX_TOKENS``."""
    import torch

    # the cached CompiledFunction, not a direct jit call (host cost)
    run_compiled(
        compile_moe_sort_scales_all(
            E=E, topk=topk_ids.shape[1], block_m=bufs.block_m, I=I, tpt=tpt_for(n_tokens)
        ),
        *bufs.launch_args(topk_ids, topk_weights, n_tokens)[:6],
        tile_map.view(-1),
        scale.view(torch.uint8).view(-1),
        a_s.view(torch.uint8).view(-1),
        int(n_tokens),
        int(grid_entries),
        max(SORT_CTAS, bufs.max_sorted // bufs.block_m),  # a CTA per possible block
        torch.cuda.current_stream(),
    )  # fmt: skip


# Upstream ``sort.py``'s two-launch routing sort with a CTA-major count workspace, plus GEMM1's n-major tile map.
#
# The count launch stores [SORT_CTAS, E] expert histograms, so placement loads contiguous experts per wave and sums eight
# partial sums through LDS. CTA e writes expert e's tile-map run (the layout in ``expert_common.py``) from the start rows it
# already has, without the tile map's binary searches.

# eight threads per expert: fewer requests than four, coalesced across experts
COUNT_PARTS = 8
NB_N = 6  # I / 128 for I768
N_BITS = 3


@functools.cache
@launcher
def compile_moe_sort_tile_map(*, E: int, topk: int, block_m: int):
    keyed = key_tuple(locals(), SOURCES)
    assert E <= SORT_CTAS and topk == 4
    assert (block_m & (block_m - 1)) == 0 and max(E, block_m) <= THREADS
    experts_per_cta = (E + SORT_CTAS - 1) // SORT_CTAS
    bm_shift = block_m.bit_length() - 1
    tag = f"E{E}_K{topk}_BM{block_m}"

    SCAN_W = THREADS  # the padded-count scan runs on the whole block (no branch)
    assert E <= SCAN_W and (SCAN_W & (SCAN_W - 1)) == 0
    PART = COUNT_PARTS  # threads per expert summing the per-CTA counts in place_pad
    assert PART * E <= THREADS and SORT_CTAS % PART == 0 and PART * E <= 2 * SCAN_W
    E_WAVES = (E + 63) // 64  # waves holding an expert's padded count

    @fx.struct
    class Shared:
        count: fx.Array[fx.Int32, E]  # per-CTA count / cursor
        total: fx.Array[fx.Int32, E]  # expert total
        padded: fx.Array[fx.Int32, E]
        prefix: fx.Array[
            fx.Int32, E
        ]  # rows of expert e placed by the CTAs before this one
        starts: fx.Array[fx.Int32, E + 1]  # expert start rows, [E] = padded total
        scan: fx.Array[
            fx.Int32, 2 * SCAN_W
        ]  # ping-pong scan arrays; first the PART sums

    def pair_range(n_tok, bx):
        """This CTA's [start, end) of the n_tok * topk routing pairs."""
        total = n_tok * topk
        per_cta = (total + (SORT_CTAS - 1)) // SORT_CTAS
        start = bx * per_cta
        end = start + per_cta
        return start, (end < total).select(end, total)

    @flyc.kernel(name=f"sort_count_cta_major_{tag}", known_block_size=[THREADS, 1, 1])
    def sort_count(topk_ids: fx.Tensor, block_offsets: fx.Tensor, n_tok: fx.Int32):
        count = fx.SharedAllocator().allocate(Shared).peek().count.ptr
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        start, end = pair_range(n_tok, bx)
        if tx < E:
            count[tx] = 0
        fx.gpu.barrier()
        for i in range(start + tx, end, THREADS):
            _lds_atomic_add_i32(count + fx.Int32(topk_ids[fx.Int32(i)]), 1)
        fx.gpu.barrier()
        if tx < E:
            block_offsets[bx * E + tx] = fx.Int32(count[tx])

    @flyc.kernel(
        name=f"sort_place_pad_tile_map_{tag}", known_block_size=[THREADS, 1, 1]
    )
    def sort_place_pad(
        topk_ids: fx.Tensor,
        topk_w: fx.Tensor,
        block_offsets: fx.Tensor,
        num_valid: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_w: fx.Tensor,
        n_tok: fx.Int32,
        tile_map: fx.Tensor,
        grid_entries: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        cursor, total_c, padded_c = smem.count.ptr, smem.total.ptr, smem.padded.ptr
        prefix_c, starts = smem.prefix.ptr, smem.starts.ptr
        scan = [smem.scan.ptr, smem.scan.ptr + SCAN_W]
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        # 1. per expert: the total over the SORT_CTAS counts and the rows the CTAs
        #    before this one place; PART threads per expert, SORT_CTAS / PART
        #    counts each (independent loads), partial sums through LDS
        e, k = tx % E, tx // E
        if tx < PART * E:
            tot = fx.Int32(0)
            pre = fx.Int32(0)
            for i in range_constexpr(SORT_CTAS // PART):
                c = k * (SORT_CTAS // PART) + i
                v = fx.Int32(block_offsets[c * E + e])
                tot = tot + v
                pre = pre + (c < bx).select(v, 0)
            scan[0][tx] = tot
            scan[1][tx] = pre
        fx.gpu.barrier()
        if tx < E:
            tot = fx.Int32(0)
            pre = fx.Int32(0)
            for i in range_constexpr(PART):
                tot = tot + fx.Int32(scan[0][i * E + tx])
                pre = pre + fx.Int32(scan[1][i * E + tx])
            total_c[tx] = tot
            padded_c[tx] = (tot + (block_m - 1)) & ~(block_m - 1)
            prefix_c[tx] = pre
        fx.gpu.barrier()
        # 2. inclusive scan of the padded counts (0 beyond E) -> expert start rows
        #    (every CTA computes them): per wave by DPP, the totals of the waves
        #    holding experts through LDS, one barrier
        in_e = tx < E
        pd = in_e.select(fx.Int32(padded_c[in_e.select(tx, 0)]), 0)
        incl = wave_incl_scan_i32(pd)
        lane, wave = tx % 64, tx // 64
        scan[0][(lane == 63).select(wave, fx.Int32(E_WAVES))] = incl
        fx.gpu.barrier()
        for w in range_constexpr(E_WAVES - 1):
            incl = incl + (fx.Int32(w) < wave).select(fx.Int32(scan[0][w]), fx.Int32(0))
        if tx < E:
            start = incl - pd
            starts[tx] = start
            cursor[tx] = start + fx.Int32(prefix_c[tx])
        if tx == E - 1:
            starts[E] = incl
        fx.gpu.barrier()
        if bx == 0:
            if tx == 0:
                num_valid[0] = fx.Int32(starts[E])
                num_valid[1] = fx.Int32(starts[E - 1])  # the last expert's first row
        # every CTA knows every expert start: CTA e writes expert e's map
        if bx < E:
            blo = fx.Int32(starts[bx]) >> bm_shift
            cnt = (fx.Int32(starts[bx + 1]) >> bm_shift) - blo
            if tx // 64 < NB_N:
                nn = tx // 64
                for j in range(tx % 64, cnt, 64):
                    local = fx.Int32(j)
                    m = blo + local
                    tile_map[blo * NB_N + cnt * nn + local] = (m << N_BITS) | nn
            for j in range(tx, cnt, THREADS):
                sorted_expert_ids[blo + fx.Int32(j)] = bx
        vb = fx.Int32(starts[E]) >> bm_shift
        tail = vb * NB_N + bx * THREADS + tx
        if tail < grid_entries:
            tile_map[tail] = fx.Int32(-1)
        if bx == 0:
            if tx == 0:
                tile_map[grid_entries] = vb * NB_N
        # 3. place this CTA's pairs
        start, end = pair_range(n_tok, bx)
        for i in range(start + tx, end, THREADS):
            p = fx.Int32(i)
            row = _lds_atomic_add_i32(cursor + fx.Int32(topk_ids[p]), 1)
            sorted_ids[row] = ((p // topk) & 0x00FFFFFF) | ((p % topk) << 24)
            sorted_w[row] = fx.Float32(topk_w[p])
        fx.gpu.barrier()
        # 4. padding: every expert pads by < block_m rows, lanes [0, block_m) do it
        if tx < block_m:
            for ee in range_constexpr(experts_per_cta):
                e = bx * experts_per_cta + ee
                if e < E:
                    lo = fx.Int32(starts[e]) + fx.Int32(total_c[e]) + tx
                    for r in range(lo, fx.Int32(starts[e + 1]), THREADS):
                        sorted_ids[fx.Int32(r)] = n_tok  # token n_tokens, slot 0
                        sorted_w[fx.Int32(r)] = fx.Float32(0.0)

    @flyc.jit
    def launch_sort_tile_map_mxfp4_i768(
        topk_ids: fx.Tensor,
        topk_w: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        num_valid: fx.Tensor,
        sorted_w: fx.Tensor,
        block_offsets: fx.Tensor,
        n_tokens: fx.Int32,
        tile_map: fx.Tensor,
        grid_entries: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        sort_count(topk_ids, block_offsets, n_tokens).launch(
            grid=(SORT_CTAS, 1, 1), block=(THREADS, 1, 1), stream=stream
        )
        sort_place_pad(
            topk_ids,
            topk_w,
            block_offsets,
            num_valid,
            sorted_expert_ids,
            sorted_ids,
            sorted_w,
            n_tokens,
            tile_map,
            grid_entries,
        ).launch(grid=(SORT_CTAS, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch_sort_tile_map_mxfp4_i768


def moe_sort_tile_map(
    bufs, topk_ids, topk_weights, tile_map, grid_entries, n_tokens, *, E
):
    """The two-launch sort and the I768 n-major tile map into the caller's buffers."""

    args = bufs.launch_args(topk_ids, topk_weights, n_tokens)
    # the cached CompiledFunction, not a direct jit call (host cost)
    run_compiled(
        compile_moe_sort_tile_map(E=E, topk=topk_ids.shape[1], block_m=bufs.block_m),
        *args[:-1],
        tile_map,
        int(grid_entries),
        args[-1],
    )


# Expert GEMMs whose blocks build their rows from ``topk_ids``, with no sort launch, for 32 and 64 tokens.
#
# ``compile_id_gate``: the routing sort leaves early on short rows, and at 64 tokens two waves share the shared
# expert's epilogue.
# ``compile_id_down``: the down GEMM transposes packed BF16 through LDS. The shared block and tile are (16, 128)
# at 32 tokens and (32, 256) at 64.

COOP_ROWS_OFF = 12288
COOP_LDS_BYTES = 12288 + (16 + 256) * 4  # 13,376 B


def _swiglu_quant_store_shared(vals, row0, col, l16, q16, tok0, m, qr, ss):
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    y = [
        [
            _swiglu(fx.Float32(vals[ni * 2][v]), fx.Float32(vals[ni * 2 + 1][v]))
            for v in range_constexpr(4)
        ]
        for ni in range_constexpr(2)
    ]
    amax = fx.math.absf(y[0][0])
    for ni in range_constexpr(2):
        for v in range_constexpr(4):
            z = fx.math.absf(y[ni][v])
            amax = (amax > z).select(amax, z)
    for sh in range_constexpr(2):
        z = amax.shuffle_xor(16 << sh, 64)
        amax = (amax > z).select(amax, z)
    e = _e8m0_fp8(amax)
    scale = (e << 23).bitcast(fx.Float32)
    row = row0 + l16
    for ni in range_constexpr(2):
        pk = _fp8(fx.Int32(0), y[ni][0], y[ni][1], scale, False)
        pk = _fp8(pk, y[ni][2], y[ni][3], scale, True)
        off = row * I + col + ni * 16 + q16 * 4
        bo.buffer_store(pk, qr, off // 4, mask=tok0 < m, cache_modifier=1)
    bo.buffer_store(
        e.to(fx.Int8),
        ss,
        row * (I // 32) + col // 32,
        offset_is_bytes=True,
        mask=(tok0 < m) & (q16 == 0),
        cache_modifier=1,
    )


def _pack_and_store_lds(base, flat_vec, row_base_mi, wave, j, l16, q16, row_dw):
    odd = (l16 & 1) == 1
    v = Vec(flat_vec)
    x = [fx.Float32(v[ii]) for ii in range_constexpr(4)]
    s0 = odd.select(x[0], x[2]).bitcast(fx.Int32)
    s1 = odd.select(x[1], x[3]).bitcast(fx.Int32)
    r0_i, r1_i = swap_xor1([s0, s1])
    r0_f, r1_f = r0_i.bitcast(fx.Float32), r1_i.bitcast(fx.Float32)
    lo0 = odd.select(r0_f, x[0])
    hi0 = odd.select(x[2], r0_f)
    lo1 = odd.select(r1_f, x[1])
    hi1 = odd.select(x[3], r1_f)
    pk0 = pk_bf16(lo0, hi0)
    pk1 = pk_bf16(lo1, hi1)
    r_even = q16 * 4 + (l16 & 1) * 2
    swz = ((r_even >> 1) & 3) * 8
    col_dw = (wave * (row_dw // 4) + j * 8 + (l16 >> 1)) ^ swz
    off0 = ((row_base_mi + r_even) * row_dw + col_dw) * 4
    off1 = ((row_base_mi + r_even + 1) * row_dw + col_dw) * 4
    llvm.StoreOp(_raw_value(pk0), _lds_ptr(base, off0), alignment=4)
    llvm.StoreOp(_raw_value(pk1), _lds_ptr(base, off1), alignment=4)


@functools.cache
def _routed_down():
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    pf = 3
    tn, bm, ni, n_sb, n_nb = 256, 16, 4, 2, 24

    @flyc.jit
    def routed_tile(base, rb, A, AS, W, WS, OUT, IDS, WT, EIDS, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb = rb // n_nb
        nb_raw = rb % n_nb
        nb = (nb_raw % 8) * 3 + (nb_raw // 8)
        record = fx.Int32(EIDS[mb])
        blocks = fx.Int32(EIDS[rows // 16])
        fx.rocdl.sched_barrier(0)
        active = mb < blocks
        expert = record & 127

        if active:
            ar = bo.create_buffer_resource(
                A, max_size=False, num_records_bytes=rows * (I // 2)
            )
            sr = bo.create_buffer_resource(
                AS, max_size=False, num_records_bytes=rows * (I // 32)
            )
            wr = bo.create_buffer_resource(
                W,
                max_size=False,
                num_records_bytes=H * I // 2,
                base_byte_offset=fx.Int64(expert) * (H * I // 2),
            )
            sw = bo.create_buffer_resource(
                WS, max_size=False, num_records_bytes=E * H * (I // 32)
            )
            out = bo.create_buffer_resource(
                OUT, max_size=False, num_records_bytes=m * 4 * H * 2
            )
            ad = ((mb * bm + l16) * (I // 2) + q16 * 16) // 4
            sd = (mb * bm + l16) * (I // 32) // 4
            wd = [
                ((nb * 16 + wave * ni + j) * 6 * 1024 + q16 * 256 + l16 * 16) // 4
                for j in range_constexpr(ni)
            ]
            swd_u = [
                ((expert * (H // 32) + nb * 8 + wave * 2 + jp) * 3) * 64
                + q16 * 16
                + l16
                for jp in range_constexpr(n_sb)
            ]
            q16_8 = q16 * 8
            sa_v4 = Vec(
                bo.buffer_load(sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=0)
            )
            sa_v2 = Vec(
                bo.buffer_load(sr, sd, vec_width=2, dtype=fx.Int32, soffset_bytes=16)
            )
            sa_words = [sa_v4[0], sa_v4[1], sa_v4[2], sa_v4[3], sa_v2[0], sa_v2[1]]
            sb_all = [
                [
                    bo.buffer_load(
                        sw,
                        swd_u[jp],
                        vec_width=1,
                        dtype=fx.Int32,
                        soffset_bytes=c2 * 256,
                    )
                    for jp in range_constexpr(n_sb)
                ]
                for c2 in range_constexpr(3)
            ]

            def load(k):
                bb = [
                    bo.buffer_load(
                        wr,
                        wd[j],
                        vec_width=4,
                        dtype=fx.Int32,
                        soffset_bytes=k * 1024,
                        cache_modifier=2,
                    )
                    for j in range_constexpr(ni)
                ]
                aa = bo.buffer_load(
                    ar, ad, vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64
                )
                return aa, bb, sb_all[k // 2]

            acc = [None] * ni
            ring = [load(k) for k in range_constexpr(pf)]
            for k in range_constexpr(6):
                if const_expr(k + pf < 6):
                    ring.append(load(k + pf))
                aa, bb, sb_u = ring.pop(0)
                sa = _ubfe8(sa_words[k], q16_8)
                for j in range_constexpr(ni):
                    acc[j] = _mfma(
                        aa, bb[j], acc[j], sa, sb_u[j // 2], (k % 2) * 2 + j % 2
                    )

            # Transpose FP32 accumulators before indexing unsorted top-k weights.
            flat = _hold([acc[j] for j in range(ni)])
            swz_w = (q16 & 1) * 16
            for j in range_constexpr(ni):
                v = Vec(flat[j])
                col_sw = (wave * 64 + j * 16 + l16) ^ swz_w
                for ii in range_constexpr(4):
                    llvm.StoreOp(
                        _raw_value(v[ii]),
                        _lds_ptr(base, ((q16 * 4 + ii) * tn + col_sw) * 4),
                    )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            row, t16 = tx // 16, tx % 16
            packed = fx.Int32(IDS[mb * bm + row])
            token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
            pair = (token < m).select(token * 4 + slot, fx.Int32(0))
            weight = fx.Float32(WT[pair])
            swz_r = ((row // 4) & 1) * 16
            for c in range_constexpr(2):
                col = t16 * 8 + c * 128
                col_sw = col ^ swz_r
                v0 = Vec(
                    llvm.load(
                        T.vec(4, T.f32),
                        _lds_ptr(base, (row * tn + col_sw) * 4),
                        alignment=16,
                    )
                )
                v1 = Vec(
                    llvm.load(
                        T.vec(4, T.f32),
                        _lds_ptr(base, (row * tn + col_sw + 4) * 4),
                        alignment=16,
                    )
                )
                p0, p1 = (
                    Vec((v0 * weight).to(fx.BFloat16).bitcast(fx.Int32)),
                    Vec((v1 * weight).to(fx.BFloat16).bitcast(fx.Int32)),
                )
                pk4 = Vec.from_elements([p0[0], p0[1], p1[0], p1[1]], fx.Int32)
                bo.buffer_store(
                    pk4,
                    out,
                    ((token * 4 + slot) * H + nb * tn + col) // 2,
                    mask=token < m,
                    cache_modifier=1,
                )

    return routed_tile


@functools.cache
def _shared_down(*, sh_bm=32, sh_tn=256):
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert sh_bm in (16, 32, 64) and sh_tn in (128, 256)
    mr, ni = sh_bm // 16, sh_tn // 64
    n_sb = max(1, ni // 2)
    n_nb = H // sh_tn
    row_dw = sh_tn // 2

    @flyc.jit
    def tile(base, bid, A, AS, W, WS, OUT, m):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb = bid // n_nb
        nb_raw = bid % n_nb
        nb = (nb_raw % 8) * (n_nb // 8) + (nb_raw // 8)
        if mb * sh_bm < m:
            ar = bo.create_buffer_resource(A, max_size=False, num_records_bytes=m * I)
            sr = bo.create_buffer_resource(
                AS, max_size=False, num_records_bytes=m * (I // 32)
            )
            wr = bo.create_buffer_resource(W, max_size=False, num_records_bytes=H * I)
            sw = bo.create_buffer_resource(
                WS, max_size=False, num_records_bytes=H * (I // 32)
            )
            out = bo.create_buffer_resource(
                OUT, max_size=False, num_records_bytes=m * H * 2
            )
            ad = [
                ((mb * sh_bm + mi * 16 + l16) * I + q16 * 16) // 4
                for mi in range_constexpr(mr)
            ]
            sd = [
                (mb * sh_bm + mi * 16 + l16) * (I // 32) // 4
                for mi in range_constexpr(mr)
            ]
            wd = [
                ((nb * (sh_tn // 16) + wave * ni + j) * 6 * 2048 + q16 * 256 + l16 * 16)
                // 4
                for j in range_constexpr(ni)
            ]
            swd_u = [
                ((nb * (sh_tn // 32) + wave * n_sb + jp) * 3) * 64 + q16 * 16 + l16
                for jp in range_constexpr(n_sb)
            ]
            q16_8 = q16 * 8
            sa_v4 = [
                Vec(
                    bo.buffer_load(
                        sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0
                    )
                )
                for mi in range_constexpr(mr)
            ]
            sa_v2 = [
                Vec(
                    bo.buffer_load(
                        sr, sd[mi], vec_width=2, dtype=fx.Int32, soffset_bytes=16
                    )
                )
                for mi in range_constexpr(mr)
            ]
            sa_words = [
                [
                    sa_v4[mi][0],
                    sa_v4[mi][1],
                    sa_v4[mi][2],
                    sa_v4[mi][3],
                    sa_v2[mi][0],
                    sa_v2[mi][1],
                ]
                for mi in range_constexpr(mr)
            ]
            sb_all = [
                [
                    bo.buffer_load(
                        sw,
                        swd_u[jp],
                        vec_width=1,
                        dtype=fx.Int32,
                        soffset_bytes=c2 * 256,
                    )
                    for jp in range_constexpr(n_sb)
                ]
                for c2 in range_constexpr(3)
            ]
            acc = [[None] * ni for _ in range(mr)]
            if const_expr(mr == 1):

                def load1(k_idx):
                    bb = [
                        _load8_cm(wr, wd[j], k_idx * 2048, 256, 1)
                        for j in range_constexpr(ni)
                    ]
                    aa = _load8_cm(ar, ad[0], k_idx * 128, 16, 0)
                    return aa, bb

                ring = [load1(0), load1(1)]
                for k in range_constexpr(6):
                    if const_expr(k + 2 < 6):
                        ring.append(load1(k + 2))
                    aa_m, bb = ring.pop(0)
                    sb_cur = sb_all[k // 2]
                    sa_m = _ubfe8(sa_words[0][k], q16_8)
                    for j in range_constexpr(ni):
                        acc[0][j] = _mfma(
                            aa_m,
                            bb[j],
                            acc[0][j],
                            sa_m,
                            sb_cur[j // 2],
                            (k % 2) * 2 + j % 2,
                            fp8=True,
                        )
            else:
                for k in range_constexpr(6):
                    sb_cur = sb_all[k // 2]
                    bb = [
                        _load8_cm(wr, wd[j], k * 2048, 256, 1)
                        for j in range_constexpr(ni)
                    ]
                    aa_next = _load8_cm(ar, ad[0], k * 128, 16, 0)
                    for mi in range_constexpr(mr):
                        aa_m = aa_next
                        if const_expr(mi + 1 < mr):
                            aa_next = _load8_cm(ar, ad[mi + 1], k * 128, 16, 0)
                        sa_m = _ubfe8(sa_words[mi][k], q16_8)
                        for j in range_constexpr(ni):
                            acc[mi][j] = _mfma(
                                aa_m,
                                bb[j],
                                acc[mi][j],
                                sa_m,
                                sb_cur[j // 2],
                                (k % 2) * 2 + j % 2,
                                fp8=True,
                            )
            flat = _hold([acc[mi][j] for mi in range(mr) for j in range(ni)])
            for mi in range_constexpr(mr):
                for j in range_constexpr(ni):
                    _pack_and_store_lds(
                        base,
                        flat[mi * ni + j],
                        mi * 16,
                        wave,
                        j,
                        l16,
                        q16,
                        row_dw,
                    )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            row, t16 = tx // 16, tx % 16
            swz_r = ((row >> 1) & 3) * 8
            n_c = sh_tn // 128
            for mi in range_constexpr(mr):
                token = mb * sh_bm + mi * 16 + row
                for c in range_constexpr(n_c):
                    col_dw = t16 * 4 + c * 64
                    col_sw = col_dw ^ swz_r
                    pk4 = Vec(
                        llvm.load(
                            T.vec(4, T.i32),
                            _lds_ptr(base, ((mi * 16 + row) * row_dw + col_sw) * 4),
                            alignment=16,
                        )
                    )
                    bo.buffer_store(
                        pk4,
                        out,
                        (token * H + nb * sh_tn + t16 * 8 + c * 128) // 2,
                        mask=token < m,
                        cache_modifier=1,
                    )

    return tile


# ===========================================================================
# 4. 32 & 64-Row ID-Rows Final (early-exit coop + bpre + par2 + D4 shared Down)
# ===========================================================================
@functools.cache
def _shared_gate(sh_bm):
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert sh_bm in (16, 32)
    mr, kt, n_nb, tn = sh_bm // 16, 12, 24, 32

    @flyc.jit
    def tile(base, bid, A, AS, W, WS, Q, S, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        kk = wave
        mb = bid // n_nb
        nb_raw = bid % n_nb
        nb = (nb_raw % 8) * 3 + (nb_raw // 8)
        if mb * sh_bm < m:
            col = nb * tn
            ar = bo.create_buffer_resource(A, max_size=False, num_records_bytes=m * H)
            sr = bo.create_buffer_resource(
                AS, max_size=False, num_records_bytes=m * (H // 32)
            )
            wr = bo.create_buffer_resource(
                W, max_size=False, num_records_bytes=2 * I * H
            )
            ws = bo.create_buffer_resource(
                WS, max_size=False, num_records_bytes=I * (H // 16)
            )
            qr = bo.create_buffer_resource(Q, max_size=False, num_records_bytes=m * I)
            ss = bo.create_buffer_resource(
                S, max_size=False, num_records_bytes=m * (I // 32)
            )
            tok = [mb * sh_bm + mi * 16 + l16 for mi in range_constexpr(mr)]
            ad = [
                (tok[mi] * H + kk * (kt * 128) + q16 * 16) // 4
                for mi in range_constexpr(mr)
            ]
            sd = [tok[mi] * (H // 32) // 4 + kk * kt for mi in range_constexpr(mr)]
            wd = [
                [
                    ((col // 16 + ni + gu * 48) * 48 * 2048 + q16 * 256 + l16 * 16) // 4
                    + kk * kt * 512
                    for gu in range_constexpr(2)
                ]
                for ni in range_constexpr(2)
            ]
            swd = [
                ((col // 32 + gu * 24) * 24) * 64 + q16 * 16 + l16 + kk * (kt // 2) * 64
                for gu in range_constexpr(2)
            ]
            q16_8 = q16 * 8

            def load_bb(k_idx):
                return [
                    [
                        _load8_cm(wr, wd[ni][gu], k_idx * 2048, 256, cm=1)
                        for gu in range_constexpr(2)
                    ]
                    for ni in range_constexpr(2)
                ]

            def load_sb(c2):
                return [
                    bo.buffer_load(
                        ws, swd[gu], vec_width=1, dtype=fx.Int32, soffset_bytes=c2 * 256
                    )
                    for gu in range_constexpr(2)
                ]

            acc = [[[None] * 2 for _ in range(2)] for _ in range(mr)]
            bb_cur = load_bb(0)
            aa_next0 = _load8_cm(ar, ad[0], 0, 16, cm=0)
            sb_cur, sb_nxt = load_sb(0), load_sb(1)
            sa_v4 = [
                Vec(
                    bo.buffer_load(
                        sr, sd[mi], vec_width=4, dtype=fx.Int32, soffset_bytes=0
                    )
                )
                for mi in range_constexpr(mr)
            ]
            for k in range_constexpr(kt):
                if const_expr(k > 0 and k % 4 == 0):
                    sa_v4 = [
                        Vec(
                            bo.buffer_load(
                                sr,
                                sd[mi],
                                vec_width=4,
                                dtype=fx.Int32,
                                soffset_bytes=(k // 4) * 16,
                            )
                        )
                        for mi in range_constexpr(mr)
                    ]
                bb = bb_cur
                if const_expr(k + 1 < kt):
                    bb_cur = load_bb(k + 1)
                if const_expr(k > 0 and k % 2 == 0):
                    sb_cur = sb_nxt
                    if const_expr((k // 2) + 1 < 6):
                        sb_nxt = load_sb((k // 2) + 1)
                sb = sb_cur
                aa_cur = aa_next0
                for mi in range_constexpr(mr):
                    if const_expr(mi + 1 < mr):
                        aa_step = _load8_cm(ar, ad[mi + 1], k * 128, 16, cm=0)
                    elif const_expr(k + 1 < kt):
                        aa_next0 = _load8_cm(ar, ad[0], (k + 1) * 128, 16, cm=0)
                    sa = _ubfe8(sa_v4[mi][k % 4], q16_8)
                    for ni in range_constexpr(2):
                        for gu in range_constexpr(2):
                            acc[mi][ni][gu] = _mfma(
                                aa_cur,
                                bb[ni][gu],
                                acc[mi][ni][gu],
                                sa,
                                sb[gu],
                                (k % 2) * 2 + ni,
                                True,
                                fp8=True,
                            )
                    if const_expr(mi + 1 < mr):
                        aa_cur = aa_step

            flat = _hold(
                [
                    acc[mi][ni][gu]
                    for mi in range(mr)
                    for ni in range(2)
                    for gu in range(2)
                ]
            )
            if const_expr(mr == 2):
                if kk != 0:
                    s0 = kk - 1
                    for j in range_constexpr(4):
                        llvm.StoreOp(
                            _raw_value(flat[j]),
                            _lds_ptr(base, ((s0 * 4 + j) * 64 + lane) * 16),
                            alignment=16,
                        )
                if kk != 1:
                    s1 = 3 + (kk < 1).select(kk, kk - 1)
                    for j in range_constexpr(4):
                        llvm.StoreOp(
                            _raw_value(flat[4 + j]),
                            _lds_ptr(base, ((s1 * 4 + j) * 64 + lane) * 16),
                            alignment=16,
                        )
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                if kk == 0:
                    vals = [Vec(flat[j]) for j in range_constexpr(4)]
                    for k_w in range_constexpr(1, 4):
                        for j in range_constexpr(4):
                            other = Vec(
                                llvm.load(
                                    T.vec(4, T.f32),
                                    _lds_ptr(
                                        base, (((k_w - 1) * 4 + j) * 64 + lane) * 16
                                    ),
                                    alignment=16,
                                )
                            )
                            vals[j] = vals[j] + other
                    _swiglu_quant_store_shared(
                        vals, mb * sh_bm, col, l16, q16, tok[0], m, qr, ss
                    )
                if kk == 1:
                    vals = []
                    for j in range_constexpr(4):
                        t0 = Vec(
                            llvm.load(
                                T.vec(4, T.f32),
                                _lds_ptr(base, ((3 * 4 + j) * 64 + lane) * 16),
                                alignment=16,
                            )
                        )
                        t1 = Vec(flat[4 + j])
                        t2 = Vec(
                            llvm.load(
                                T.vec(4, T.f32),
                                _lds_ptr(base, ((4 * 4 + j) * 64 + lane) * 16),
                                alignment=16,
                            )
                        )
                        t3 = Vec(
                            llvm.load(
                                T.vec(4, T.f32),
                                _lds_ptr(base, ((5 * 4 + j) * 64 + lane) * 16),
                                alignment=16,
                            )
                        )
                        vals.append(((t0 + t1) + t2) + t3)
                    _swiglu_quant_store_shared(
                        vals, mb * sh_bm + 16, col, l16, q16, tok[1], m, qr, ss
                    )
            else:
                for mi in range_constexpr(mr):
                    if const_expr(mi > 0):
                        fx.gpu.barrier()
                    if kk != 0:
                        for j in range_constexpr(4):
                            llvm.StoreOp(
                                _raw_value(flat[mi * 4 + j]),
                                _lds_ptr(base, (((wave - 1) * 4 + j) * 64 + lane) * 16),
                                alignment=16,
                            )
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    if kk == 0:
                        vals = [Vec(flat[mi * 4 + j]) for j in range_constexpr(4)]
                        for k_w in range_constexpr(1, 4):
                            for j in range_constexpr(4):
                                other = Vec(
                                    llvm.load(
                                        T.vec(4, T.f32),
                                        _lds_ptr(
                                            base, (((k_w - 1) * 4 + j) * 64 + lane) * 16
                                        ),
                                        alignment=16,
                                    )
                                )
                                vals[j] = vals[j] + other
                        _swiglu_quant_store_shared(
                            vals,
                            mb * sh_bm + mi * 16,
                            col,
                            l16,
                            q16,
                            tok[mi],
                            m,
                            qr,
                            ss,
                        )

    return tile


@functools.cache
def _routed_gate():
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    n_nb, kt, pf = 24, 12, 3

    @flyc.jit
    def routed_tile(base, rb, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        kk = wave
        mb = rb // n_nb
        nb_raw = rb % n_nb
        nb = (nb_raw % 8) * 3 + (nb_raw // 8)
        n_pairs = m * 4
        ir_ = bo.create_buffer_resource(
            IDS, max_size=False, num_records_bytes=n_pairs * 4
        )
        v1 = fx.Int32(bo.buffer_load(ir_, tx, vec_width=1, dtype=fx.Int32))
        p_id = (tx < n_pairs).select(v1, fx.Int32(-1))
        if tx < 128:
            llvm.StoreOp(_raw_value(fx.Int32(0)), _lds_ptr(base, tx * 4), alignment=4)
        if tx < 16:
            llvm.StoreOp(
                _raw_value(m), _lds_ptr(base, COOP_ROWS_OFF + tx * 4), alignment=4
            )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        slot1 = (p_id >= 0).select(p_id, fx.Int32(128) + tx)
        llvm.AtomicRMWOp(
            llvm.AtomicBinOp.add,
            _lds_ptr(base, slot1 * 4),
            _raw_value(fx.Int32(1)),
            llvm.AtomicOrdering.monotonic,
            syncscope="workgroup",
            alignment=4,
        )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if wave == 0:
            cc = Vec(llvm.load(T.vec(2, T.i32), _lds_ptr(base, lane * 8), alignment=8))
            b0, b1 = (fx.Int32(cc[0]) + 15) >> 4, (fx.Int32(cc[1]) + 15) >> 4
            end = wave_incl_scan_i32(b0 + b1)
            start = end - b0 - b1
            total = fx.Int32(fx.rocdl.readlane(T.i32, end, fx.Int32(63)))
            has = (mb >= start) & (mb < end)
            mask = fx.Int64(fx.rocdl.ballot(T.i64, has))
            winner = (mask != fx.Int64(0)).select(
                fx.math.cttz(mask).to(fx.Int32), fx.Int32(0)
            )
            second = mb >= start + b0
            local_e = lane * 2 + second.select(fx.Int32(1), fx.Int32(0))
            local_s = second.select(start + b0, start)
            exp0 = fx.Int32(fx.rocdl.readlane(T.i32, local_e, winner))
            org0 = fx.Int32(fx.rocdl.readlane(T.i32, local_s, winner))
            if lane == 0:
                llvm.StoreOp(_raw_value(exp0), _lds_ptr(base, 1536), alignment=4)
                llvm.StoreOp(
                    _raw_value((mb - org0) * 16), _lds_ptr(base, 1540), alignment=4
                )
                llvm.StoreOp(_raw_value(total), _lds_ptr(base, 1544), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        expert = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1536), alignment=4))
        first = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1540), alignment=4))
        blocks = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1544), alignment=4))

        if (tx == 0) & (nb == 0):
            if mb == 0:
                EIDS[rows // 16] = blocks
            if mb < blocks:
                EIDS[mb] = expert

        if mb < blocks:
            col = nb * 32
            ar = bo.create_buffer_resource(
                A, max_size=False, num_records_bytes=m * (H // 2)
            )
            sr = bo.create_buffer_resource(
                AS, max_size=False, num_records_bytes=m * (H // 32)
            )
            wr = bo.create_buffer_resource(
                W,
                max_size=False,
                num_records_bytes=I * H,
                base_byte_offset=fx.Int64(expert) * (I * H),
            )
            ws = bo.create_buffer_resource(
                WS, max_size=False, num_records_bytes=E * I * (H // 16)
            )
            qr = bo.create_buffer_resource(
                Q, max_size=False, num_records_bytes=rows * (I // 2)
            )
            ss = bo.create_buffer_resource(
                S, max_size=False, num_records_bytes=rows * (I // 32)
            )
            wd = [
                [
                    (((col // 16 + ni) * 2 + gu) * 48 * 1024 + q16 * 256 + l16 * 16)
                    // 4
                    + kk * kt * 256
                    for gu in range_constexpr(2)
                ]
                for ni in range_constexpr(2)
            ]
            swd = [
                ((expert * 48 + col // 16 + ni) * 24) * 64
                + q16 * 16
                + l16
                + kk * (kt // 2) * 64
                for ni in range_constexpr(2)
            ]
            q16_8 = q16 * 8
            bpre = [
                [
                    bo.buffer_load(
                        wr, wd[ni][gu], vec_width=4, dtype=fx.Int32, cache_modifier=2
                    )
                    for gu in range_constexpr(2)
                ]
                for ni in range_constexpr(2)
            ]
            spre = [
                bo.buffer_load(ws, swd[ni], vec_width=1, dtype=fx.Int32)
                for ni in range_constexpr(2)
            ]

            match = p_id == expert
            bal = rocdl.ballot(T.i64, _raw_value(match))
            lo = arith.trunci(T.i32, bal)
            hi = arith.trunci(T.i32, arith.shrui(bal, arith.constant(32, type=T.i64)))
            below = fx.Int32(
                rocdl.mbcnt_hi(
                    T.i32, hi, rocdl.mbcnt_lo(T.i32, lo, _raw_value(fx.Int32(0)))
                )
            )
            tot_w = fx.Int32(
                fx.rocdl.readlane(
                    T.i32, below + match.select(fx.Int32(1), fx.Int32(0)), fx.Int32(63)
                )
            )
            if lane == 0:
                llvm.StoreOp(
                    _raw_value(tot_w), _lds_ptr(base, 1552 + wave * 4), alignment=4
                )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            p0 = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1552), alignment=4))
            p1 = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1556), alignment=4))
            p2 = fx.Int32(llvm.load(T.i32, _lds_ptr(base, 1560), alignment=4))
            w_off = (
                (wave > 0).select(p0, fx.Int32(0))
                + (wave > 1).select(p1, fx.Int32(0))
                + (wave > 2).select(p2, fx.Int32(0))
            )
            r_pos = w_off + below - first
            slot2 = (match & (r_pos >= 0) & (r_pos < 16)).select(
                r_pos, fx.Int32(16) + tx
            )
            llvm.StoreOp(
                _raw_value((tx >> 2) | ((tx & 3) << 24)),
                _lds_ptr(base, COOP_ROWS_OFF + slot2 * 4),
                alignment=4,
            )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            packed = fx.Int32(
                llvm.load(T.i32, _lds_ptr(base, COOP_ROWS_OFF + l16 * 4), alignment=4)
            )

            if (tx < 16) & (nb == 0):
                NV[mb * 16 + tx] = packed
            tok = packed & 0xFFFFFF
            ad = (tok * (H // 2) + kk * (kt * 64) + q16 * 16) // 4
            sd = tok * (H // 32) // 4 + kk * kt
            sa_all = [
                bo.buffer_load(
                    sr, sd, vec_width=4, dtype=fx.Int32, soffset_bytes=c4 * 16
                )
                for c4 in range_constexpr(3)
            ]

            def load(k):
                bb = (
                    bpre
                    if k == 0
                    else [
                        [
                            bo.buffer_load(
                                wr,
                                wd[ni][gu],
                                vec_width=4,
                                dtype=fx.Int32,
                                soffset_bytes=k * 1024,
                                cache_modifier=2,
                            )
                            for gu in range_constexpr(2)
                        ]
                        for ni in range_constexpr(2)
                    ]
                )
                aa = bo.buffer_load(
                    ar, ad, vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64
                )
                sb = (
                    spre
                    if k == 0
                    else (
                        [
                            bo.buffer_load(
                                ws,
                                swd[ni],
                                vec_width=1,
                                dtype=fx.Int32,
                                soffset_bytes=(k // 2) * 256,
                            )
                            for ni in range_constexpr(2)
                        ]
                        if k % 2 == 0
                        else None
                    )
                )
                return aa, bb, sb

            acc = [[None] * 2 for _ in range(2)]
            ring = [load(k) for k in range_constexpr(pf)]
            sb_live = None
            for k in range_constexpr(kt):
                if const_expr(k + pf < kt):
                    ring.append(load(k + pf))
                aa, bb, sb = ring.pop(0)
                if const_expr(k % 2 == 0):
                    sb_live = sb
                sa = _ubfe8(Vec(sa_all[k // 4])[k % 4], q16_8)
                for ni in range_constexpr(2):
                    for gu in range_constexpr(2):
                        acc[ni][gu] = _mfma(
                            aa,
                            bb[ni][gu],
                            acc[ni][gu],
                            sa,
                            sb_live[ni],
                            (k % 2) * 2 + gu,
                            True,
                        )

            flat = _hold([acc[ni][gu] for ni in range(2) for gu in range(2)])
            if kk != 0:
                for j in range_constexpr(4):
                    llvm.StoreOp(
                        _raw_value(flat[j]),
                        _lds_ptr(base, (((wave - 1) * 4 + j) * 64 + lane) * 16),
                        alignment=16,
                    )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            if kk == 0:
                vals = [Vec(v) for v in flat]
                for k_w in range_constexpr(1, 4):
                    for j in range_constexpr(4):
                        other = Vec(
                            llvm.load(
                                T.vec(4, T.f32),
                                _lds_ptr(base, (((k_w - 1) * 4 + j) * 64 + lane) * 16),
                                alignment=16,
                            )
                        )
                        vals[j] = vals[j] + other
                y = [
                    [
                        _swiglu(
                            fx.Float32(vals[ni * 2][v]), fx.Float32(vals[ni * 2 + 1][v])
                        )
                        for v in range_constexpr(4)
                    ]
                    for ni in range_constexpr(2)
                ]
                amax = fx.math.absf(y[0][0])
                for ni in range_constexpr(2):
                    for v in range_constexpr(4):
                        z = fx.math.absf(y[ni][v])
                        amax = (amax > z).select(amax, z)
                for sh in range_constexpr(2):
                    z = amax.shuffle_xor(16 << sh, 64)
                    amax = (amax > z).select(amax, z)
                e = (amax.bitcast(fx.Int32) - fx.Int32(0xE00000)) >> 23
                e = (e > 1).select(e, fx.Int32(1))
                scale = (e << 23).bitcast(fx.Float32)
                row = mb * 16 + l16
                for ni in range_constexpr(2):
                    pk = _fp4(fx.Int32(0), y[ni][0], y[ni][1], scale, 0)
                    pk = _fp4(pk, y[ni][2], y[ni][3], scale, 1)
                    off = row * (I // 2) + col // 2 + ni * 8 + q16 * 2
                    bo.buffer_store(
                        pk.to(fx.Int16),
                        qr,
                        off,
                        offset_is_bytes=True,
                        mask=tok < m,
                        cache_modifier=1,
                    )
                bo.buffer_store(
                    e.to(fx.Int8),
                    ss,
                    row * (I // 32) + col // 32,
                    offset_is_bytes=True,
                    mask=(tok < m) & (q16 == 0),
                    cache_modifier=1,
                )

    return routed_tile


@functools.cache
@launcher
def compile_id_gate(sh_bm):
    keyed = key_tuple(locals(), SOURCES)
    bm = 16
    s_lds = 24576 if (sh_bm == 32) else 12288
    lds = max(COOP_LDS_BYTES, s_lds)
    sh_tile = _shared_gate(sh_bm)
    routed_tile = _routed_gate()
    name = f"m31_id_gate_sh{sh_bm}"

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        A: fx.Tensor,
        AS: fx.Tensor,
        W: fx.Tensor,
        WS: fx.Tensor,
        Q: fx.Tensor,
        S: fx.Tensor,
        IDS: fx.Tensor,
        EIDS: fx.Tensor,
        NV: fx.Tensor,
        A8: fx.Tensor,
        AS8: fx.Tensor,
        W8: fx.Tensor,
        WS8: fx.Tensor,
        Q8: fx.Tensor,
        S8: fx.Tensor,
        m: fx.Int32,
        rows: fx.Int32,
        nsh: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        if bid < nsh:
            sh_tile(base, bid, A8, AS8, W8, WS8, Q8, S8, m, m)
        if bid >= nsh:
            routed_tile(base, bid - nsh, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows)

    @flyc.jit
    def launch_fn(
        A: fx.Tensor,
        AS: fx.Tensor,
        W: fx.Tensor,
        WS: fx.Tensor,
        Q: fx.Tensor,
        S: fx.Tensor,
        IDS: fx.Tensor,
        EIDS: fx.Tensor,
        NV: fx.Tensor,
        A8: fx.Tensor,
        AS8: fx.Tensor,
        W8: fx.Tensor,
        WS8: fx.Tensor,
        Q8: fx.Tensor,
        S8: fx.Tensor,
        m: fx.Int32,
        rows: fx.Int32,
        nsh: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            A, AS, W, WS, Q, S, IDS, EIDS, NV, A8, AS8, W8, WS8, Q8, S8, m, rows, nsh
        ).launch(grid=(rows // bm * 24 + nsh, 1, 1), block=(256, 1, 1), stream=stream)

    launch_fn.kernel_name = name
    launch_fn.compile_hints = PRELOAD_HINTS
    return launch_fn


@functools.cache
@launcher
def compile_id_down(sh_bm, sh_tn):
    keyed = key_tuple(locals(), SOURCES)
    bm = 16
    lds = max(
        16 * 256 * 4, sh_bm * sh_tn * 2
    )  # 16 KiB (routed FP32 LDS + 1-barrier BF16 shared LDS)
    sh_tile = _shared_down(sh_bm=sh_bm, sh_tn=sh_tn)
    routed_tile = _routed_down()
    name = f"m31_id_down_sh{sh_bm}_tn{sh_tn}"

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        A: fx.Tensor,
        AS: fx.Tensor,
        W: fx.Tensor,
        WS: fx.Tensor,
        OUT: fx.Tensor,
        IDS: fx.Tensor,
        WT: fx.Tensor,
        EIDS: fx.Tensor,
        A8: fx.Tensor,
        AS8: fx.Tensor,
        W8: fx.Tensor,
        WS8: fx.Tensor,
        OUT8: fx.Tensor,
        m: fx.Int32,
        rows: fx.Int32,
        nsh: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        if bid < nsh:
            sh_tile(base, bid, A8, AS8, W8, WS8, OUT8, m)
        if bid >= nsh:
            routed_tile(base, bid - nsh, A, AS, W, WS, OUT, IDS, WT, EIDS, m, rows)

    @flyc.jit
    def launch_fn(
        A: fx.Tensor,
        AS: fx.Tensor,
        W: fx.Tensor,
        WS: fx.Tensor,
        OUT: fx.Tensor,
        IDS: fx.Tensor,
        WT: fx.Tensor,
        EIDS: fx.Tensor,
        A8: fx.Tensor,
        AS8: fx.Tensor,
        W8: fx.Tensor,
        WS8: fx.Tensor,
        OUT8: fx.Tensor,
        m: fx.Int32,
        rows: fx.Int32,
        nsh: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            A, AS, W, WS, OUT, IDS, WT, EIDS, A8, AS8, W8, WS8, OUT8, m, rows, nsh
        ).launch(grid=(rows // bm * 24 + nsh, 1, 1), block=(256, 1, 1), stream=stream)

    launch_fn.kernel_name = name
    launch_fn.compile_hints = PRELOAD_HINTS
    return launch_fn
