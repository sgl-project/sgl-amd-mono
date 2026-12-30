# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/score_prefill/kernel.py
#   amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/score_prefill/kernel_shared.py
#   amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/topk/kernel.py
#   amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/topk/prefill_kernel.py
#   amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/topk/top16_indices_p128_plain_wave4.py
"""Top-16 block selection from the sparse index."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir as _mlir_ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from .attention_common import _mfma_fp8_16x16x128, _perm, _permlane_swap
from .device import _as_f32, _bits, _global_i32_ptr, _i32_max, _maxf_nn, _pack8

SOURCES = kernel_sources(__name__)


# Prefill index scorer over the NVFP4 index pages, fp8 keys (e4m3_rn_satfinite(e2m1 x scale)), FlyDSL (gfx950): per
# (row, block) the max over the row's causal tokens of q . k with the init (1e30) / local (1e29) sentinels; bit for bit
# the scores of ``compile_score_prefill_shared``'s fp8 route.
#
# A workgroup is 4 waves x 128 query rows (a 512-row tile) x a segment of the request's context. A query row is a (token,
# head) pair, row = token * H + head (H = 1, 2 or 4 heads share one index-K head), so every dequantized key block serves
# all 512 rows. Q^T stays in VGPRs; one ``v_mfma_f32_16x16x128_f8f6f4`` per (16-token M-tile, 16-row N-tile) covers the
# whole head. Two 16 KB LDS slots hold e4m3 key rows (16 B column c of row r at c ^ ((r >> 1) & 7): an A fragment's 16
# rows hit 16 bank groups). Two accumulator sets: the previous tile's max runs under this tile's MFMAs.
#
# Lane l of wave w owns token 32w + l/2, dims 64(l%2) .. +63 of a page. Its 32 code bytes and 4 scale bytes reach a
# per-wave LDS staging area by ``buffer_load ... lds`` DMA one block ahead; block b+1 is dequantized into the other key
# slot under block b's MFMAs. A 256-entry LDS table holds per scale byte the e4m3 keys of the 8 e2m1 magnitudes
# (``index_e4m3_lut``), so 8 codes cost two ``v_perm_b32`` plus the sign bits. Code dword k of a half gives the even
# dims (8k + 0, 2, 4, 6), then the odd ones; Q is loaded in the same order.
#
# The DMA is the intrinsic (``_dma``), page ids a constant-space ``s_load`` (``page_lookup``): inline-asm DMAs spilled
# more and ran 3-8% slower.

NW = 4  # waves per workgroup
ROWS_PER_WAVE = 128  # 8 MFMA N-tiles of query rows
TILE_Q = NW * ROWS_PER_WAVE  # 512 query rows per workgroup
BLK = 128  # tokens per sparse block (one page)
D = 128  # index head dim
ROW_BYTES = D  # 128 B per e4m3 key row in LDS
BLOCK_BYTES = BLK * ROW_BYTES  # 16 KB
RS_T = ROW_BYTES // 16  # 16 B tiles per LDS row
SLOT_T = BLK * RS_T  # tiles per block slot
N_SLOTS = 2
LDS_BYTES = N_SLOTS * BLOCK_BYTES  # 32 KB
PAGE_CODES = (
    BLK * D // 2
)  # NVFP4 page: [128 x 64 B] e2m1 codes, then [128 x 8 B] e4m3 scales
PAGE_BYTES = PAGE_CODES + BLK * 8
GROUP = 4  # blocks buffered per score store (16 B per row)
# Store groups written per row together (``staged``): the first SPAN - 1 wait in LDS, so memory gets whole 64 B
# pieces; L2 evicts half-written 128 B score lines, and 16 B groups reached memory as 32 B writes.
SPAN = 4
STAGE_T = (SPAN - 1) * NW * 2 * 64  # 16 B LDS tiles: (group, wave, row half, lane)
NI = ROWS_PER_WAVE // 16  # N-tiles (query rows) per wave
MT = BLK // 16  # M-tiles (tokens) per block
SENTINEL_INIT = 1e30  # AITER's forced-selection scores (its top-k orders by them)
SENTINEL_LOCAL = 1e29
PERM_EVEN, PERM_ODD = 0x06040200, 0x07050301
STAGE_W = (
    2048 + 256
)  # raw bytes per wave and block: 32 tokens x 64 B codes + their scales
RAW_SLOTS = 2  # raw pages DMA'd one block ahead (two blocks ahead measured slower)
# dequant schedule: M-tile -> code dwords dequantized under its MFMAs (raw reads and table lookups under M-tile 0)
DQ_AT = {1: (0,), 2: (1,), 3: (2,), 4: (3,), 5: (4,), 6: (5,), 7: (6, 7)}


def _ir(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _dma(rsrc, lds_addr, voff, size):
    """``buffer_load ... lds``: ``size`` bytes per lane into LDS at ``lds_addr`` (the intrinsic: LLVM schedules it as
    a load and counts it in vmcnt)."""
    lds = llvm.IntToPtrOp(_mlir_ir.Type.parse("!llvm.ptr<3>"), _ir(fx.Int32(lds_addr)))
    fx.rocdl.raw_ptr_buffer_load_lds(
        rsrc,
        lds.result,
        fx.Int32(size),
        fx.Int32(voff),
        fx.Int32(0),
        fx.Int32(0),
        aux=0,
    )


def page_lookup(arg_bt, bt_row, end):
    """``page_of(blk)``: the page of block ``blk`` of block-table row ``bt_row`` (from ``end``: block ``end - 1``), a
    constant-space ``s_load`` (before an ``s_buffer_load`` LLVM waits for the in-flight LDS DMAs)."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    bt = llvm.IntToPtrOp(
        _mlir_ir.Type.parse("!llvm.ptr<4>"), _ir(fx.Int64(arg_bt))
    ).result

    def page_of(blk):
        bi = (blk < end).select(blk, end - 1)
        p = bo.get_element_ptr(bt, byte_offset=_ir((bt_row + bi) * 4), elem_type=T.i8)
        return fx.Int32(llvm.LoadOp(T.i32, p, alignment=4, invariant=True).result)

    return page_of


def _fmax3(a, b, c):
    """v_max3_f32 (gfx950 3-input max, halves VALU max ops in reduce)."""
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [fx.as_ir_value(fx.Float32(v)) for v in (a, b, c)],
            "v_max3_f32 $0, $1, $2, $3",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


def _xlane_max4_pair(x, y):
    """Max over lanes L, L^16, L^32, L^48 of two values at once, both broadcast to every lane: swap32(x, y) + max ->
    [X2 | Y2]; swap16 + max -> [X4 X4 | Y4 Y4]; swap32 -> [X4 | X4], [Y4 | Y4]."""
    a, b = _permlane_swap(_rocdl.permlane32_swap, _bits(x), _bits(y))
    m = _bits(_maxf_nn(_as_f32(a), _as_f32(b)))
    a, b = _permlane_swap(_rocdl.permlane16_swap, m, m)
    big = _bits(_maxf_nn(_as_f32(a), _as_f32(b)))
    a, b = _permlane_swap(_rocdl.permlane32_swap, big, big)
    return _as_f32(a), _as_f32(b)


def _dequant8(c, t_lo, t_hi):
    """8 e2m1 codes (one dword: dims 0..7, low nibble the even dim) with the group's table -> the e4m3 keys of the
    even dims (0, 2, 4, 6) and of the odd dims (1, 3, 5, 7)."""
    ml = _perm(t_hi, t_lo, c & fx.Int32(0x07070707))
    mh = _perm(t_hi, t_lo, (c >> 4) & fx.Int32(0x07070707))
    return ml ^ ((c << 4) & fx.Int32(0x80808080 - (1 << 32))), mh ^ (
        c & fx.Int32(0x80808080 - (1 << 32))
    )


def compile_score_prefill(heads: int):
    """Stage groups of four page scores in LDS for coalesced 64-byte stores."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert heads in (1, 2, 4), heads
    H = heads
    name = f"nvfp4_fp8mfma_index_score_prefill_d128_p128_tq{TILE_Q}_h{H}" + "_xcd_m3"

    @fx.struct
    class Shared:
        a: fx.Array[fx.Uint8, LDS_BYTES, 16]  # K block slots (e4m3 rows)
        lut: fx.Array[
            fx.Int32, 512, 16
        ]  # per scale byte: keys of magnitudes 0..3, 4..7
        raw: fx.Array[
            fx.Uint8, RAW_SLOTS * NW * STAGE_W, 16
        ]  # DMA'd NVFP4 pages, per wave
        stage: fx.Array[fx.Int32, STAGE_T * 4, 16]  # staged score groups, lane-private

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        arg_q: fx.Int64,  # idx_q [total_q, H, 128] e4m3, rows contiguous
        arg_kv: fx.Int64,  # NVFP4 index pages [num_blocks, 128, 72] u8
        arg_lut: fx.Int64,  # index_e4m3_lut [256] i64
        arg_score: fx.Int64,  # score [H, total_q, S] fp32 (head stride i32_hs)
        arg_bt: fx.Int64,  # block table [batch, >= max_block] i32
        arg_cu: fx.Int64,  # cu_seqlens_q [batch + 1] i32
        arg_seq: fx.Int64,  # seq_lens [batch] i32
        i64_page_stride: fx.Int64,  # bytes between pages
        i32_bt_stride: fx.Int32,
        i32_S: fx.Int32,
        i32_nseg: fx.Int32,
        i32_qt: fx.Int32,  # query tiles per request
        i32_total_q: fx.Int32,
        i32_nb: fx.Int32,
        i64_bt_bytes: fx.Int64,  # block table storage size (unused: the launch signature of every prefill scorer)
        i32_init: fx.Int32,  # leading blocks forced in (sentinel 1e30)
        i32_local: fx.Int32,  # trailing blocks forced in (sentinel 1e29)
        i32_hs: fx.Int32,  # score head stride (elements)
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, pid = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        l16, q16 = lane % 16, lane // 16
        n_wg = i32_qt * i32_nseg * i32_nb
        # Bijective XCD-grouped swizzle: all qt tiles of a (b, seg) execute on the same XCD
        per_xcd = (n_wg + fx.Int32(7)) // fx.Int32(8)
        wid = (pid % fx.Int32(8)) * per_xcd + (pid // fx.Int32(8))
        q_tile = wid % i32_qt
        seg = (wid // i32_qt) % i32_nseg
        b = wid // (i32_qt * i32_nseg)

        bc = (wid < n_wg).select(b, fx.Int32(0))  # padded workgroups read request 0
        cu = _global_i32_ptr(arg_cu)
        seq_start = fx.Int32(cu[bc])
        q_len = fx.Int32(cu[bc + 1]) - seq_start
        seq_len = fx.Int32(_global_i32_ptr(arg_seq)[bc])
        prefix = seq_len - q_len  # rows are aligned to the end of the request
        q_rows = q_len * H  # request-local query rows: token * H + head
        row0 = q_tile * TILE_Q
        if (wid < n_wg) & (row0 < q_rows):
            # causal window of this query tile, split into segments of 4k blocks
            hi_pos = prefix + (row0 + TILE_Q) // H
            hi = (hi_pos < seq_len).select(hi_pos, seq_len)
            nblk = (hi + (BLK - 1)) // BLK
            seg_len = ((nblk + i32_nseg - 1) // i32_nseg + (GROUP - 1)) & ~(GROUP - 1)
            blk0 = seg * seg_len
            blk1e = blk0 + seg_len
            blk1 = (blk1e < nblk).select(blk1e, nblk)
            if blk0 < blk1:
                qr = bo.create_buffer_resource_from_addr(
                    arg_q, num_records_bytes=fx.Int64(i32_total_q) * (H * ROW_BYTES)
                )
                sr = bo.create_buffer_resource_from_addr(
                    arg_score,
                    num_records_bytes=(
                        fx.Int64(i32_hs) * (H - 1)
                        + fx.Int64(i32_total_q) * fx.Int64(i32_S)
                    )
                    * 4,
                )
                page_of = page_lookup(arg_bt, b * i32_bt_stride, nblk)

                # this lane's share of a page: token 32*wave + lane/2, dims
                # 64*(lane%2) .. +63 = code bytes [32*lane, +32) of the wave's 2 KB
                # and its 4 group scales. DMA (buffer_load ... lds, lane-linear LDS
                # writes): codes half h -> stage + h*1 KB + 16*lane, scales ->
                # stage + 2 KB + 4*lane, so each lane reads back its own bytes.
                raw_base_s = fx.Int32(
                    fx.rocdl.readfirstlane(T.i32, fx.Int32(fx.ptrtoint(smem.raw.ptr)))
                )
                code_voff = [wave * 2048 + lane * 32 + h * 16 for h in range(2)]
                scale_voff = PAGE_CODES + wave * 256 + lane * 4

                def dma_raw(page, st):
                    kr = bo.create_buffer_resource_from_addr(
                        arg_kv + fx.Int64(page) * i64_page_stride,
                        num_records_bytes=PAGE_BYTES,
                    )
                    base = raw_base_s + (st * NW + wave) * STAGE_W
                    for h in range_constexpr(2):
                        _dma(kr, base + h * 1024, code_voff[h], 16)
                    _dma(kr, base + 2048, scale_voff, 4)

                raw_t = fx.logical_divide(
                    fx.make_view(
                        fx.recast_iter(fx.Int32, smem.raw.ptr),
                        fx.make_layout(RAW_SLOTS * NW * STAGE_W // 4, 1),
                    ),
                    fx.make_layout(4, 1),
                )
                raw_d = smem.raw.ptr

                def read_raw(st):
                    """This lane's 8 code dwords and its scale dword from stage st"""
                    b4 = (st * NW + wave) * (STAGE_W // 4)
                    out = []
                    for h in range_constexpr(2):
                        r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                        fx.copy(
                            fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32),
                            fx.slice(raw_t, (None, b4 // 4 + h * 64 + lane)),
                            r,
                        )
                        v = Vec(r.load())
                        out += [fx.Int32(v[i]) for i in range_constexpr(4)]
                    sc = fx.Int32(
                        fx.make_view(
                            fx.recast_iter(fx.Int32, raw_d),
                            fx.make_layout(RAW_SLOTS * NW * STAGE_W // 4, 1),
                        )[b4 + 512 + lane]
                    )
                    return out + [sc]

                pg = [page_of(blk0 + i) for i in range_constexpr(2)]
                for i in range_constexpr(2):
                    dma_raw(pg[i], i)
                pg_next = page_of(blk0 + 2)

                # e4m3 key table -> LDS (2 dwords per thread)
                lut_g = _global_i32_ptr(arg_lut)
                lut_l = smem.lut.ptr
                for i in range_constexpr(2):
                    lut_l[tx * 2 + i] = fx.Int32(lut_g[tx * 2 + i])

                # this wave's query rows (request-local): row0 + wave*128 + ni*16 +
                # l16 = token * H + head; rows past q_len * H read the next request's
                # rows and are masked at store
                rows = [row0 + wave * ROWS_PER_WAVE + ni * 16 + l16 for ni in range(NI)]
                qpos = [prefix + r // H for r in rows]  # absolute query positions
                # Q^T B operands: lane (l16, q16) holds 16 B columns q16 and 4 + q16
                # of its row in the key order (even dims, odd dims per 8 dims)
                qf = []
                for ni in range_constexpr(NI):
                    qrow = (seq_start * H + rows[ni]) * ROW_BYTES
                    halves = []
                    for h in range_constexpr(2):
                        d = Vec(
                            bo.buffer_load(
                                qr,
                                (qrow + h * 64 + q16 * 16) // 4,
                                vec_width=4,
                                dtype=fx.Int32,
                            )
                        )
                        d = [fx.Int32(d[i]) for i in range_constexpr(4)]
                        halves.append(
                            Vec.from_elements(
                                [
                                    _perm(d[1], d[0], PERM_EVEN),
                                    _perm(d[1], d[0], PERM_ODD),
                                    _perm(d[3], d[2], PERM_EVEN),
                                    _perm(d[3], d[2], PERM_ODD),
                                ],
                                fx.Int32,
                            )
                        )
                    qf.append(_pack8(halves[0], halves[1]))

                # LDS as 16 B tiles
                lds16 = fx.logical_divide(
                    fx.make_view(
                        fx.recast_iter(fx.Int32, smem.a.ptr),
                        fx.make_layout(LDS_BYTES // 4, 1),
                    ),
                    fx.make_layout(4, 1),
                )
                lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
                lut8 = fx.logical_divide(
                    fx.make_view(
                        fx.recast_iter(fx.Int32, smem.lut.ptr), fx.make_layout(512, 1)
                    ),
                    fx.make_layout(2, 1),
                )
                lut_atom = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)

                def lds_load16(tile):
                    r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    fx.copy(lds_atom, fx.slice(lds16, (None, tile)), r)
                    return r.load()

                def lds_store16(tile, vals):
                    r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    r.store(Vec.from_elements(vals, fx.Int32))
                    fx.copy(lds_atom, r, fx.slice(lds16, (None, tile)))

                def lut_load(sbyte):
                    r = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
                    fx.copy(lut_atom, fx.slice(lut8, (None, sbyte)), r)
                    v = Vec(r.load())
                    return fx.Int32(v[0]), fx.Int32(v[1])

                # dequant writer: token row t = 32*wave + lane/2, half hh; 16 B
                # column c of row t sits at c ^ ((t >> 1) & 7)
                t_row = wave * 32 + (lane >> 1)
                hh = lane & 1
                wr_base = t_row * RS_T
                wr_sw = (t_row >> 1) & 7

                def dq_tables(raw):
                    sc = raw[8]
                    return [
                        lut_load((sc >> (8 * g)) & 0xFF) for g in range_constexpr(4)
                    ]

                def dq_step(raw, tabs, dslot, k, pend):
                    """Code dword k of this lane's half -> 8 keys; every second one
                    stores 16 B (column 4*hh + k/2 of the token row)"""
                    lo, hi = _dequant8(raw[k], *tabs[k // 2])
                    if const_expr(k % 2 == 0):
                        return [lo, hi]
                    col = (hh * 4 + k // 2) ^ wr_sw
                    lds_store16(dslot * SLOT_T + wr_base + col, pend + [lo, hi])
                    return []

                zero4 = fx.Vector.filled(4, 0.0, fx.Float32)
                neg_inf = fx.Float32(float("-inf"))
                # A operand of M-tile mt: row mt*16 + l16, 16 B columns q16 and 4 + q16,
                # swizzled by (row >> 1) & 7 = l16 >> 1
                rd_row = l16 * RS_T
                rd_col = [q16 ^ (l16 >> 1), (4 + q16) ^ (l16 >> 1)]

                def compute_block(slot, blk, masked, st, dslot):
                    """Block scores of this wave's 128 rows (8 values per lane,
                    identical across the 4 q16 lanes), and the dequant of the next
                    block's raw page (staging buffer ``st``) into ``dslot``."""
                    if const_expr(masked):
                        vis = [
                            qpos[ni] - (blk * BLK + q16 * 4)
                            for ni in range_constexpr(NI)
                        ]
                    run = [neg_inf for _ in range(NI)]
                    raw = read_raw(st)
                    tabs = dq_tables(raw)

                    def read_a(mt):
                        base = slot * SLOT_T + mt * 16 * RS_T + rd_row
                        return _pack8(
                            lds_load16(base + rd_col[0]), lds_load16(base + rd_col[1])
                        )

                    accs = [[None] * NI, [None] * NI]

                    def issue(mt, a):
                        acc = accs[mt % 2]
                        for ni in range_constexpr(NI):
                            acc[ni] = _mfma_fp8_16x16x128(a, qf[ni], zero4)

                    def reduce(mt):
                        acc = accs[mt % 2]
                        for ni in range_constexpr(NI):
                            v = acc[ni]
                            xs = [
                                (vis[ni] >= mt * 16 + i).select(v[i], neg_inf)
                                if const_expr(masked)
                                else v[i]
                                for i in range_constexpr(4)
                            ]
                            m01 = _fmax3(run[ni], xs[0], xs[1])
                            run[ni] = _fmax3(m01, xs[2], xs[3])

                    pend = []
                    a_next = read_a(0)
                    for mt in range_constexpr(MT):
                        a = a_next
                        if const_expr(mt + 1 < MT):
                            a_next = read_a(mt + 1)
                        issue(mt, a)
                        if const_expr(mt >= 1):
                            reduce(mt - 1)
                        ks = DQ_AT.get(mt, ())
                        for k in ks:
                            pend = dq_step(raw, tabs, dslot, k, pend)
                        n_valu = (16 if not masked else 48) + 10 * len(ks)
                        n_dsw = sum(k % 2 for k in ks)
                        for i in range_constexpr(NI):
                            fx.rocdl.sched_group_barrier(0x008, 1, 0)
                            fx.rocdl.sched_group_barrier(
                                0x002, (n_valu + NI - 1) // NI, 0
                            )
                            if const_expr(i < 2):
                                fx.rocdl.sched_group_barrier(0x100, 1, 0)
                            if const_expr(i == 4 and n_dsw):
                                fx.rocdl.sched_group_barrier(0x200, n_dsw, 0)
                        fx.rocdl.sched_barrier(0)
                    reduce(MT - 1)
                    out = []
                    for p in range_constexpr(NI // 2):
                        x, y = _xlane_max4_pair(run[2 * p], run[2 * p + 1])
                        out += [x, y]
                    return out

                sent_init = fx.Float32(SENTINEL_INIT)
                sent_local = fx.Float32(SENTINEL_LOCAL)

                stage16 = fx.logical_divide(
                    fx.make_view(
                        fx.recast_iter(fx.Int32, smem.stage.ptr),
                        fx.make_layout(STAGE_T * 4, 1),
                    ),
                    fx.make_layout(4, 1),
                )

                def stage_tile(k, h):
                    return ((k * NW + wave) * 2 + h) * 64 + lane

                def store_group(g0, sc):
                    """sc[j][ni]: scores of blocks g0..g0+3. Lane q16 = k stores rows
                    ni = 2k, 2k+1, 16 B per row (single dwords for a partial tail).
                    The row's init / local blocks get AITER's sentinels instead.
                    ``staged``: a group waits in LDS unless it ends its row's SPAN-group
                    piece or the segment; that one stores the piece's staged groups
                    (from the segment's first) and itself back to back."""
                    full = g0 + GROUP <= blk1
                    pos = (g0 >> 2) & (SPAN - 1)  # group within the 16-block piece
                    piece0 = g0 & ~(SPAN * GROUP - 1)
                    first = (piece0 < blk0).select(
                        (blk0 >> 2) & (SPAN - 1), fx.Int32(0)
                    )
                    flush = (pos == SPAN - 1) | (g0 + GROUP >= blk1)

                    def store_now(vals, off, valid):
                        """16 B per row (single dwords for a partial tail)."""
                        if full:
                            bo.buffer_store(
                                fx.Vector.from_elements(vals, fx.Float32),
                                sr,
                                off,
                                mask=valid,
                            )
                        else:
                            for j in range_constexpr(GROUP):
                                bo.buffer_store(
                                    vals[j], sr, off + j, mask=valid & (g0 + j < blk1)
                                )

                    def flush_piece(h, vals, off, valid):
                        """The piece's staged groups, then this one, back to back."""
                        for k in range_constexpr(SPAN - 1):
                            t = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                            fx.copy(
                                lds_atom, fx.slice(stage16, (None, stage_tile(k, h))), t
                            )
                            bo.buffer_store(
                                Vec(t.load()),
                                sr,
                                off - (pos - k) * GROUP,
                                mask=valid & (first <= k) & (pos > k),
                            )
                        store_now(vals, off, valid)

                    def stage_group(h, vals):
                        t = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                        t.store(Vec.from_elements([_bits(x) for x in vals], fx.Int32))
                        fx.copy(
                            lds_atom, t, fx.slice(stage16, (None, stage_tile(pos, h)))
                        )

                    for h in range_constexpr(2):
                        row = rows[h]
                        vals = [sc[j][h] for j in range_constexpr(GROUP)]
                        for k in range_constexpr(1, NW):
                            is_k = q16 == k
                            row = is_k.select(rows[2 * k + h], row)
                            vals = [
                                is_k.select(sc[j][2 * k + h], vals[j])
                                for j in range_constexpr(GROUP)
                            ]
                        valid = row < q_rows
                        tok = row // H
                        nb_row = (
                            prefix + tok
                        ) // BLK + 1  # the row's causal block count
                        for j in range_constexpr(GROUP):
                            blk = g0 + j
                            is_local = (blk >= nb_row - i32_local) & (blk < nb_row)
                            is_init = (blk < i32_init) & (blk < nb_row)
                            vals[j] = is_local.select(
                                sent_local, is_init.select(sent_init, vals[j])
                            )
                        off = (row % H) * i32_hs + (seq_start + tok) * i32_S + g0
                        if flush:
                            flush_piece(h, vals, off, valid)
                        else:
                            stage_group(h, vals)

                n_groups = (blk1 - blk0 + (GROUP - 1)) // GROUP
                # groups whose 4 blocks every row of the tile sees whole (block
                # blk*128+127 <= prefix + row0 / H) need no causal select
                v = prefix + row0 // H - (BLK - 1)
                last_full = (v < 0).select(fx.Int32(-1), v // BLK)
                d = last_full - (GROUP - 1) - blk0
                nf = (d < 0).select(fx.Int32(0), d // GROUP + 1)
                n_full = (nf < n_groups).select(nf, n_groups)

                # prologue: table and the first raw pages in LDS, block blk0
                # dequantized into slot 0
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                fx.gpu.barrier()
                raw0 = read_raw(0)
                tabs0 = dq_tables(raw0)
                pend = []
                for k in range_constexpr(8):
                    pend = dq_step(raw0, tabs0, 0, k, pend)
                fx.gpu.barrier()

                def group(g0, pg_next, masked):
                    """Blocks g0 .. g0+3: per block, DMA the raw page of block b+2
                    (its page id fetched one block earlier), compute block b while
                    dequantizing block b+1 into the other slot, wait for the raw page
                    of block b+2, barrier. Block blk0 + n's raw page sits in staging
                    buffer n % 2 (g0 - blk0 is a multiple of 4)."""
                    sc = []
                    for j in range_constexpr(GROUP):
                        blk = g0 + j
                        dma_raw(pg_next, (j + 2) % RAW_SLOTS)
                        pg_next = page_of(blk + 3)
                        sc.append(
                            compute_block(
                                j % N_SLOTS,
                                blk,
                                masked,
                                (j + 1) % RAW_SLOTS,
                                (j + 1) % N_SLOTS,
                            )
                        )
                        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                        fx.gpu.barrier()
                    store_group(g0, sc)
                    return pg_next

                def one(st):
                    return fx.Int32(st[0] if isinstance(st, (list, tuple)) else st)

                for g, st in range(
                    fx.Index(0), fx.Index(n_full), fx.Index(1), init=[_ir(pg_next)]
                ):
                    pgn = group(blk0 + fx.Int32(g) * GROUP, one(st), False)
                    res = yield [_ir(pgn)]
                for g, st in range(
                    fx.Index(n_full),
                    fx.Index(n_groups),
                    fx.Index(1),
                    init=[_ir(one(res))],
                ):
                    pgn = group(blk0 + fx.Int32(g) * GROUP, one(st), True)
                    res = yield [_ir(pgn)]

    @flyc.jit
    def launch(
        arg_q: fx.Int64,
        arg_kv: fx.Int64,
        arg_lut: fx.Int64,
        arg_score: fx.Int64,
        arg_bt: fx.Int64,
        arg_cu: fx.Int64,
        arg_seq: fx.Int64,
        i64_page_stride: fx.Int64,
        i32_bt_stride: fx.Int32,
        i32_S: fx.Int32,
        i32_nseg: fx.Int32,
        i32_qt: fx.Int32,
        i32_total_q: fx.Int32,
        i32_nb: fx.Int32,
        i64_bt_bytes: fx.Int64,
        i32_init: fx.Int32,
        i32_local: fx.Int32,
        i32_hs: fx.Int32,
        i32_grid: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_q,
            arg_kv,
            arg_lut,
            arg_score,
            arg_bt,
            arg_cu,
            arg_seq,
            i64_page_stride,
            i32_bt_stride,
            i32_S,
            i32_nseg,
            i32_qt,
            i32_total_q,
            i32_nb,
            i64_bt_bytes,
            i32_init,
            i32_local,
            i32_hs,
            # staged: LLVM picks 264 VGPRs (1 wave / SIMD) unless held to 2 waves
            value_attrs={"rocdl.waves_per_eu": 2},
        ).launch(grid=(fx.Int64(i32_grid), 1, 1), block=(64 * NW, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch


# Score small prefill batches in groups of 128 queries.
#
# Each wave owns 32 queries. All four waves reuse the same keys via two
# alternating LDS buffers. Each key is dequantized from NVFP4, clamped
# to the E4M3 range and rounded before the two FP8 MFMA steps.

NT = BLK // 32  # 32-token tiles per block (tile w dequantized by wave w)
RING = 4  # fragment reads in flight ahead of the MFMA


def _f32(x):
    return fx.as_ir_value(fx.Float32(x))


def _cvt_fp4x2_f16(word, sel):
    """Byte ``sel`` of ``word`` (two e2m1, low nibble first) -> 2 x f16, exact."""
    return Vec(
        _rocdl_ops.cvt_scalef32_pk_f16_fp4(
            Vec.make_type(2, fx.Float16), fx.as_ir_value(word), _f32(1.0), sel
        )
    )


def _cvt_fp8x2_f16(word, hi):
    """Half ``hi`` of ``word`` (two e4m3) -> 2 x f16, exact."""
    return Vec(
        _rocdl_ops.cvt_scalef32_pk_f16_fp8(
            Vec.make_type(2, fx.Float16), fx.as_ir_value(word), _f32(1.0), hi
        )
    )


def _sat448_fp8x2(x):
    """2 x f16 clamped to +-448 -> 2 x e4m3 (the hardware convert is not saturating)"""
    fm = _mlir_ir.Attribute.parse("#arith.fastmath<nnan>")
    hi = fx.as_ir_value(fx.Vector.filled(2, 448.0, fx.Float16))
    lo = fx.as_ir_value(fx.Vector.filled(2, -448.0, fx.Float16))
    v = _arith.MaxNumFOp(fx.as_ir_value(x), lo, fastmath=fm).result
    return _arith.MinNumFOp(v, hi, fastmath=fm).result


def _fp8_pair(w, sv):
    """Code dword w (8 e2m1, dims 8 apart) x splat scale sv -> 2 dwords of e4m3"""
    out = []
    for h in range_constexpr(2):
        p = fx.as_ir_value(fx.Vector.filled(2, 0, fx.Int16))
        for k in range_constexpr(2):
            x = _sat448_fp8x2(_cvt_fp4x2_f16(w, 2 * h + k) * sv)
            p = _rocdl_ops.cvt_scalef32_pk_fp8_f16(
                Vec.make_type(2, fx.Int16), p, x, _f32(1.0), k == 1
            )
        out.append(fx.Int32(Vec(p).bitcast(fx.Int32)[0]))
    return out


def _mfma_fp8_32x32x64(a8, b8, acc16):
    zero = fx.as_ir_value(fx.Int32(0))
    args = [
        fx.as_ir_value(a8),
        fx.as_ir_value(b8),
        fx.as_ir_value(acc16),
        0,
        0,
        0,
        zero,
        0,
        zero,
    ]
    return Vec(
        fx.rocdl.mfma_scale_f32_32x32x64_f8f6f4(Vec.make_type(16, fx.Float32), args)
    )


def _xlane_max32(x):
    """max(x[L], x[L ^ 32])"""
    a, b = _permlane_swap(_rocdl.permlane32_swap, _bits(x), _bits(x))
    return _maxf_nn(_as_f32(a), _as_f32(b))


def compile_score_prefill_shared(heads: int):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert heads in (1, 2, 4)
    H = heads
    ROWS_PER_WAVE = 32
    TILE_Q = NW * ROWS_PER_WAVE
    KS = 2
    FL = 32
    FRAG_BYTES = NT * KS * 64 * FL
    name = f"nvfp4_fp8mfma_index_score_prefill_shared_d128_p128_tq{TILE_Q}_h{H}"

    @fx.struct
    class Shared:
        frag: fx.Array[fx.Uint8, 2 * FRAG_BYTES, 16]  # A fragments, 2 blocks

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        arg_q: fx.Int64,  # idx_q [total_q, H, 128] e4m3, rows contiguous
        arg_kv: fx.Int64,  # NVFP4 index pages [num_blocks, 128, 72] u8
        arg_score: fx.Int64,  # score [H, total_q, S] fp32 (head stride i32_hs)
        arg_bt: fx.Int64,  # block table [batch, >= max_block] i32
        arg_cu: fx.Int64,  # cu_seqlens_q [batch + 1] i32
        arg_seq: fx.Int64,  # seq_lens [batch] i32
        i64_page_stride: fx.Int64,  # bytes between pages
        i32_bt_stride: fx.Int32,
        i32_S: fx.Int32,
        i32_nseg: fx.Int32,
        i32_qt: fx.Int32,  # query tiles per request
        i32_total_q: fx.Int32,
        i32_nb: fx.Int32,
        i64_bt_bytes: fx.Int64,  # block table storage size (unused: the launch signature of every prefill scorer)
        i32_init: fx.Int32,  # leading blocks forced in (sentinel 1e30)
        i32_local: fx.Int32,  # trailing blocks forced in (sentinel 1e29)
        i32_hs: fx.Int32,  # score head stride (elements)
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, pid = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        r32, h = lane % 32, lane // 32
        n_wg = i32_qt * i32_nseg * i32_nb
        wid = pid
        q_tile = wid % i32_qt
        seg = (wid // i32_qt) % i32_nseg
        b = wid // (i32_qt * i32_nseg)

        bc = (wid < n_wg).select(b, fx.Int32(0))  # padded workgroups read request 0
        cu = _global_i32_ptr(arg_cu)
        seq_start = fx.Int32(cu[bc])
        q_len = fx.Int32(cu[bc + 1]) - seq_start
        seq_len = fx.Int32(_global_i32_ptr(arg_seq)[bc])
        prefix = seq_len - q_len  # rows are aligned to the end of the request
        q_rows = q_len * H  # request-local query rows: token * H + head
        row0 = q_tile * TILE_Q
        if (wid < n_wg) & (row0 < q_rows):
            # causal window of this query tile, split into segments
            hi_pos = prefix + (row0 + TILE_Q) // H
            hi = (hi_pos < seq_len).select(hi_pos, seq_len)
            nblk = (hi + (BLK - 1)) // BLK
            seg_len = (nblk + i32_nseg - 1) // i32_nseg
            blk0 = seg * seg_len
            blk1e = blk0 + seg_len
            blk1 = (blk1e < nblk).select(blk1e, nblk)
            if blk0 < blk1:
                qr = bo.create_buffer_resource_from_addr(
                    arg_q, num_records_bytes=fx.Int64(i32_total_q) * (H * D)
                )
                sr = bo.create_buffer_resource_from_addr(
                    arg_score,
                    num_records_bytes=(
                        fx.Int64(i32_hs) * (H - 1)
                        + fx.Int64(i32_total_q) * fx.Int64(i32_S)
                    )
                    * 4,
                )
                # past the segment: its last block
                page_of = page_lookup(arg_bt, b * i32_bt_stride, blk1)

                tok = wave * 32 + r32  # this lane's token of the wave's tile

                def load_raw(blk):
                    """Token tok's codes of dims 64 h .. +63 (two 16 B loads) and
                    its group scales 4 h .. 4 h + 3 (one dword) of block blk
                    (past the segment: no memory access, zeros)"""
                    ok = blk < blk1
                    kr = bo.create_buffer_resource_from_addr(
                        arg_kv + fx.Int64(page_of(blk)) * i64_page_stride,
                        num_records_bytes=PAGE_BYTES,
                    )
                    w = []
                    for i in range_constexpr(2):
                        v = Vec(
                            bo.buffer_load(
                                kr,
                                (tok * 64 + h * 32 + i * 16) // 4,
                                vec_width=4,
                                dtype=fx.Int32,
                                mask=ok,
                            )
                        )
                        w += [fx.Int32(v[e]) for e in range_constexpr(4)]
                    sc = fx.Int32(
                        bo.buffer_load(
                            kr,
                            (PAGE_CODES + tok * 8 + h * 4) // 4,
                            vec_width=1,
                            dtype=fx.Int32,
                            mask=ok,
                        )
                    )
                    return w + [sc]

                frag128 = fx.logical_divide(
                    fx.make_view(
                        fx.recast_iter(fx.Int32, smem.frag.ptr),
                        fx.make_layout(2 * FRAG_BYTES // 4, 1),
                    ),
                    fx.make_layout(4, 1),
                )
                atom16 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)

                def frag_slot(buf, n, s, half=0):
                    """16 B slot of this lane's fragment (token tile n, k-step s;
                    fp8: its 16 B half) in buffer buf"""
                    return (
                        buf * (FRAG_BYTES // 16)
                        + ((n * KS + s) * 64 + lane) * (FL // 16)
                        + half
                    )

                def store16(words, slot):
                    r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    r.store(Vec.from_elements(words, fx.Int32))
                    fx.copy(atom16, r, fx.slice(frag128, (None, slot)))

                def load16(slot):
                    r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    fx.copy(atom16, fx.slice(frag128, (None, slot)), r)
                    return [fx.Int32(x) for x in Vec(r.load())]

                def dequant_step(raw, buf, s):
                    """Unpack the wave's 32-channel fragment using two E4M3 scales."""
                    scl = _cvt_fp8x2_f16(raw[8], s == 1)
                    sv = [
                        Vec.from_elements([scl[g], scl[g]], fx.Float16) for g in (0, 1)
                    ]
                    k = []
                    for e in range_constexpr(4):
                        k += _fp8_pair(raw[4 * s + e], sv[e // 2])
                    store16(k[:4], frag_slot(buf, wave, s, 0))
                    store16(k[4:], frag_slot(buf, wave, s, 1))

                def read_frag(buf, n, s):
                    return Vec.from_elements(
                        load16(frag_slot(buf, n, s, 0))
                        + load16(frag_slot(buf, n, s, 1)),
                        fx.Int32,
                    )

                mfma = _mfma_fp8_32x32x64

                # Each wave scores 32 queries. Rows past q_rows never write to the output.
                row = row0 + wave * ROWS_PER_WAVE + r32
                qpos = prefix + row // H
                qrow = (seq_start * H + row) * D
                d = []
                for i in range_constexpr(4):
                    v = Vec(
                        bo.buffer_load(
                            qr,
                            (qrow + h * 64 + i * 16) // 4,
                            vec_width=4,
                            dtype=fx.Int32,
                            mask=row < q_rows,
                        )
                    )
                    d += [fx.Int32(v[e]) for e in range_constexpr(4)]
                qf = [
                    Vec.from_elements(d[8 * s : 8 * s + 8], fx.Int32) for s in range(KS)
                ]

                zero16 = fx.Vector.filled(16, 0.0, fx.Float32)
                neg_inf = fx.Float32(float("-inf"))
                sent_init = fx.Float32(SENTINEL_INIT)
                sent_local = fx.Float32(SENTINEL_LOCAL)
                st_out = (row % H) * i32_hs + (seq_start + row // H) * i32_S
                st_nb = qpos // BLK + 1  # the row's causal blocks

                # the wave's first query position: blocks ending at or before it
                # need no causal mask
                qpos_min = prefix + (row0 + wave * ROWS_PER_WAVE) // H

                def max16(acc):
                    v = acc[0]
                    for i in range_constexpr(1, 16):
                        v = _maxf_nn(v, acc[i])
                    return v

                def max16_masked(acc, lim):
                    v = neg_inf
                    for i in range_constexpr(16):
                        x = (lim >= 8 * (i // 4) + i % 4).select(acc[i], neg_inf)
                        v = _maxf_nn(v, x)
                    return v

                def block(blk, buf, raw_next, masked):
                    """Scores of block blk (fragments in buffer buf) for this wave's
                    rows (``masked``: the causal mask, a block on the diagonal);
                    dequantizes raw_next into the other buffer meanwhile"""
                    best = neg_inf
                    jobs = [(n, s) for n in range(NT) for s in range(KS)]
                    ring = [None] * len(jobs)
                    for j in range_constexpr(RING - 1):
                        ring[j] = read_frag(buf, *jobs[j])
                    for n in range_constexpr(NT):
                        score = zero16
                        for s in range_constexpr(KS):
                            j = n * KS + s
                            if const_expr(j + RING - 1 < len(jobs)):
                                ring[j + RING - 1] = read_frag(buf, *jobs[j + RING - 1])
                            if const_expr(j % NT == 0):
                                dequant_step(raw_next, 1 - buf, j // NT)
                            score = mfma(ring[j], qf[s], score)
                        base = blk * BLK + 32 * n + 4 * h
                        if const_expr(masked):
                            mx = max16_masked(score, qpos - base)
                        else:
                            mx = max16(score)
                        best = _maxf_nn(best, mx)
                    v = _xlane_max32(best)
                    is_local = (blk >= st_nb - i32_local) & (blk < st_nb)
                    is_init = (blk < i32_init) & (blk < st_nb)
                    v = is_local.select(sent_local, is_init.select(sent_init, v))
                    bo.buffer_store(
                        v,
                        sr,
                        st_out + blk,
                        mask=(row < q_rows) & (h == 0),
                    )

                # prologue: block blk0's fragments in buffer 0, blk0 + 1's raw
                raw0 = load_raw(blk0)
                for s in range_constexpr(KS):
                    dequant_step(raw0, 0, s)
                r0, r1, r2, r3, r4, r5, r6, r7, r8 = load_raw(blk0 + 1)
                fx.gpu.barrier()

                # blocks below dsplit end at or before the wave's first query position (no causal mask); two loops,
                # not a branch per block (one straight-line copy each keeps the wave at <= 256 registers). The waves
                # split at different blocks but pass the same barriers.
                dfirst = (qpos_min + 1) // BLK  # first block with a token > qpos_min
                dsplit = (dfirst < blk0).select(blk0, dfirst)
                dsplit = (dsplit > blk1).select(blk1, dsplit)
                blk = blk0
                buf = fx.Int32(0)
                while blk < dsplit:
                    cur = [r0, r1, r2, r3, r4, r5, r6, r7, r8]
                    r0, r1, r2, r3, r4, r5, r6, r7, r8 = load_raw(blk + 2)
                    block(blk, buf, cur, False)
                    # publish the next block's fragments; every wave is done
                    # reading this buffer before it is overwritten
                    fx.gpu.barrier()
                    blk = blk + 1
                    buf = 1 - buf
                while blk < blk1:
                    cur = [r0, r1, r2, r3, r4, r5, r6, r7, r8]
                    r0, r1, r2, r3, r4, r5, r6, r7, r8 = load_raw(blk + 2)
                    block(blk, buf, cur, True)
                    fx.gpu.barrier()
                    blk = blk + 1
                    buf = 1 - buf

    @flyc.jit
    def launch(
        arg_q: fx.Int64,
        arg_kv: fx.Int64,
        arg_score: fx.Int64,
        arg_bt: fx.Int64,
        arg_cu: fx.Int64,
        arg_seq: fx.Int64,
        i64_page_stride: fx.Int64,
        i32_bt_stride: fx.Int32,
        i32_S: fx.Int32,
        i32_nseg: fx.Int32,
        i32_qt: fx.Int32,
        i32_total_q: fx.Int32,
        i32_nb: fx.Int32,
        i64_bt_bytes: fx.Int64,
        i32_init: fx.Int32,
        i32_local: fx.Int32,
        i32_hs: fx.Int32,
        i32_grid: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_q,
            arg_kv,
            arg_score,
            arg_bt,
            arg_cu,
            arg_seq,
            i64_page_stride,
            i32_bt_stride,
            i32_S,
            i32_nseg,
            i32_qt,
            i32_total_q,
            i32_nb,
            i64_bt_bytes,
            i32_init,
            i32_local,
            i32_hs,
        ).launch(grid=(fx.Int64(i32_grid), 1, 1), block=(64 * NW, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch


# Top-k of the index scores with the attend's page table, FlyDSL (gfx950): AITER's ``pa_sparse_block_topk`` bit for
# bit, for ragged prefill rows that carry their request, causal length and block count.
#
# AITER's order: key = the fp32 score's order-preserving bits (NaN as -inf, -0 below +0), ties to the larger block
# index; the top min(16, live) of a row in descending order, -1 after; live = block < min(the row's block count, slots *
# 64). Its page table: the full blocks in that order, the row's own (partial) block last, 8 pages each, zeros after; the
# context bound from the same rule.
#
# One wave per (row, head), no workgroup barriers. The row is read in windows of STRIPS 64-wide strips (lane l holds
# blocks 64 j + l; up to 32 strips, fewer if max_seq_len needs fewer); the first window's loads go out before the row's
# length is known. A window's candidates are the keys at or above the 16th largest lane maximum (its top 16 bits) and the
# running 16th of the earlier windows, compacted into LDS and ranked against each other while their pages load. A window
# whose candidates overflow one wave, or whose NaNs or -infs could reach the top 16, takes an exact bit search for its
# 16th key and the index cut among the keys tied with it instead.

KEY_NEG_INF = (0xFF800000 ^ 0x7FFFFFFF) - (1 << 32)  # signed key of -inf (NaN's)
KEY_POS_INF = 0x7F800000
# LDS: cand = (index, key) pairs (layout in ``index_topk``); sel = (index, key, page, -) of the running top 16
# in order


def _s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= 1 << 31 else v


def _key(bits):
    """Signed key in AITER's order (the float's bits, negatives flipped); NaNs land above +inf / below -inf and are
    folded to -inf only where they could matter (``_fold_nan``)."""
    return bits ^ ((bits >> 31) & 0x7FFFFFFF)


def _fold_nan(k):
    return ((k > KEY_POS_INF) | (k < KEY_NEG_INF)).select(fx.Int32(KEY_NEG_INF), k)


def _ballot(c):
    return fx.Int64(fx.rocdl.ballot(T.i64, c))


def _popc(m):
    """Set bits of a wave mask as i32 (two 32-bit counts keep the compare scalar)."""
    lo = fx.math.ctpop(m.to(fx.Int32)).to(fx.Int32)
    hi = fx.math.ctpop((m >> 32).to(fx.Int32)).to(fx.Int32)
    return fx.Int32(lo) + fx.Int32(hi)


def _below(mask, base):
    """The set bits of ``mask`` below this lane, plus ``base`` (v_mbcnt)."""
    lo = mask.to(fx.Int32)
    hi = (mask >> 32).to(fx.Int32)
    r = _rocdl_ops.mbcnt_lo(T.i32, lo.ir_value(), fx.Int32(base).ir_value())
    return fx.Int32(_rocdl_ops.mbcnt_hi(T.i32, hi.ir_value(), r))


def _one(c):
    return c.select(fx.Int32(1), fx.Int32(0))


def _comp(k, i):
    """(key, index) as one i64, the key in the high word: the signed compare is AITER's order."""
    return (k.to(fx.Int64) << 32) | (i.to(fx.Int64) & 0xFFFFFFFF)


# One-wave page selection for prefill and unfused verification.
#
# The fused attention prologue also uses row_top16 to resolve ties.

TOPK = 16
PREFILL_STRIPS = (4, 8, 16, 20, 26)
CAP = 64  # candidates one rank pass holds (one per lane)
IDX_BITS = 14  # include tied page IDs 8192..16383 after context padding
INT_MIN = -(1 << 31)
# Bits of the 16th lane maximum that bound the candidates: 16 keep ~18 per row on Gaussian scores.
BOUND_BITS = 16
# The prefill ids' bound (12-16 swept, 4-16K rows, 0-256K context): 14 as fast as 16 on long rows, -1% at 0 prefix.
PREFILL_BOUND_BITS = 14
# Strips of the first window loaded before the row's length is known; the rest
# only up to the row's live end (a 32K row has 4 live strips of the 26).
FIRST_STRIPS = 4


def _rsrc(base, nbytes):
    """A buffer over ``nbytes`` from the 64-bit address ``base``: every tensor is rebased per row (bases in i64, the
    operands widened before they multiply), so offsets stay small at any tensor size."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    return bo.create_buffer_resource_from_addr(base, num_records_bytes=fx.Int64(nbytes))


def cand_dwords(strips: int) -> int:
    """LDS dwords of one row's candidate pairs (``row_top16``'s ``cand``)."""
    return 2 * (CAP + 8 + 64)


SEL_DWORDS = 4 * TOPK  # LDS dwords of one row's running top 16 (``sel``)


def row_top16(
    strips,
    rank_owned_order,
    lane,
    score_row,
    width,
    nblk_fn,
    cand_ptr,
    cand_total,
    sel_ptr,
    sel_total,
    cbase,
    sbase,
    out_row,
    sync,
    bound_bits=BOUND_BITS,
):
    """One wave's top 16 of one score row (``strips`` x 64 blocks per window): ``score_row`` the row's i64 address,
    ``width`` (i32) its readable blocks, ``nblk_fn()`` its block count (called once the first strips are in flight),
    the row's LDS at pair ``cbase`` of ``cand_ptr`` and quad ``sbase`` of ``sel_ptr`` (dwords ``cand_total`` /
    ``sel_total`` in all), the 16 ids (-1 past the row's count) to ``out_row``; ``sync()`` orders the wave's LDS
    writes before its reads of other lanes' (a workgroup barrier when the wave is the workgroup, else a wave-local
    wait)."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    STRIPS = strips
    COUNT_BITS = STRIPS.bit_length()  # a lane's count of kept keys is <= STRIPS
    FIRST = min(FIRST_STRIPS, STRIPS)
    BITS = bound_bits
    WIN = STRIPS * 64
    RANK_BLOCK = 8
    # running / window candidates, rank-loop padding, then one discard slot per lane; an overflowing window rebuilds
    # its candidates exactly
    TRASH = CAP + RANK_BLOCK
    assert cand_dwords(strips) == 2 * (TRASH + 64)

    def at(base, i):
        return i if isinstance(base, int) and base == 0 else i + base

    # this row's scores, bounded by its width: a window past it reads 0s
    srs = _rsrc(score_row, width.to(fx.Int64) * 4)
    # rank_owned_order: lane l still holds block 64 j + l of a strip, read from its
    # position 64 j + 16 (l % 4) + l // 4
    pos = (((lane & 3) << 4) | (lane >> 2)) if rank_owned_order else lane

    def load_strips(srs, wbase, j0, j1):
        """Strips j0..j1-1 of a window's score bits (past the row: masked as
        keys, or 0)."""
        return [
            fx.Int32(
                bo.buffer_load(
                    srs,
                    wbase + (j * 64) + pos,
                    vec_width=1,
                    dtype=fx.Int32,
                )
            )
            for j in range_constexpr(j0, j1)
        ]

    def load_window(srs, wbase):
        return Vec.from_elements(load_strips(srs, wbase, 0, STRIPS), fx.Int32)

    # the first window's first strips go out before the row's length is known
    head = load_strips(srs, fx.Int32(0), 0, FIRST)
    nblk = nblk_fn()
    nlive = (nblk < width).select(nblk, width)
    # later windows: the row's live blocks only (no dead-tail reads). In rank_owned_order a live block of the last
    # 64-block chunk can sit past nlive (block 64 c + 4 j + r at 64 c + 16 r + j), so the bound is that chunk's end;
    # the positions there no rank wrote hold dead blocks, masked by their block index
    live_end = ((nlive + 63) // 64) * 64 if rank_owned_order else nlive
    live_end = (live_end < width).select(live_end, width)
    srs_live = _rsrc(score_row, live_end.to(fx.Int64) * 4)
    # the rest of the first window: the row's live strips only
    bits = Vec.from_elements(
        head + load_strips(srs_live, fx.Int32(0), FIRST, STRIPS), fx.Int32
    )

    def view(ptr, n_dw, w):
        return fx.logical_divide(
            fx.make_view(fx.recast_iter(fx.Int32, ptr), fx.make_layout(n_dw, 1)),
            fx.make_layout(w, 1),
        )

    pairs = view(cand_ptr, cand_total, 2)
    quads = view(cand_ptr, cand_total, 4)
    sels = view(sel_ptr, sel_total, 4)
    qbase = cbase // 2 if isinstance(cbase, int) else cbase >> 1
    atom64 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)
    atom128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)

    def lds_put(atom, v, w, vals):
        r = fx.make_rmem_tensor(fx.make_layout(w, 1), fx.Int32)
        r.store(Vec.from_elements(vals, fx.Int32))
        fx.copy(atom, r, v)

    def lds_get(atom, v, w):
        r = fx.make_rmem_tensor(fx.make_layout(w, 1), fx.Int32)
        fx.copy(atom, v, r)
        x = Vec(r.load())
        return [fx.Int32(x[e]) for e in range_constexpr(w)]

    def put_pair(pos, i, k):
        lds_put(atom64, fx.slice(pairs, (None, at(cbase, pos))), 2, [i, k])

    def wave_sum(c):
        """Sum over the wave of a per-lane count in [0, STRIPS]."""
        t = fx.Int32(0)
        for b in range_constexpr(COUNT_BITS):
            t = t + (_popc(_ballot((c & (1 << b)) != 0)) << b)
        return t

    def compact(keys, wbase, base, pred):
        """The keys ``pred`` keeps, appended at ``base`` in lane-major order
        (only if they fit below CAP); returns the new end either way."""
        oks = [
            _one(pred(keys[j], wbase + (j * 64) + lane))
            for j in range_constexpr(STRIPS)
        ]
        cnt = oks[0]
        for j in range_constexpr(1, STRIPS):
            cnt = cnt + oks[j]
        pos = fx.Int32(base)
        end = fx.Int32(base)
        for b in range_constexpr(6):  # cnt <= 32
            bm = _ballot((cnt & (1 << b)) != 0)
            pos = pos + (_below(bm, 0) << b)
            end = end + (_popc(bm) << b)
        # the wave-uniform count includes every kept key; an overflow skips the writes and the caller rebuilds
        if end <= CAP:
            for j in range_constexpr(STRIPS):
                put_pair(
                    (oks[j] != 0).select(pos, TRASH + lane),
                    wbase + (j * 64) + lane,
                    keys[j],
                )
                pos = pos + oks[j]
        return end

    def exact_cut(keys, wbase):
        """The window's 16th key v and the index cut ie among the keys tied
        with it: (k > v) | (k == v & i >= ie) keeps exactly its top 16."""
        pe = fx.Int32(0)
        b = fx.Int32(31)
        while b >= 0:
            t = (pe | (fx.Int32(1) << b)) ^ INT_MIN
            c = fx.Int32(0)
            for j in range_constexpr(STRIPS):
                c = c + _one(keys[j] >= t)
            pe = (wave_sum(c) >= TOPK).select(t ^ INT_MIN, pe)
            b = b - 1
        v = pe ^ INT_MIN
        c = fx.Int32(0)
        for j in range_constexpr(STRIPS):
            c = c + _one(keys[j] > v)
        need = TOPK - wave_sum(c)
        ie = fx.Int32(0)
        b = fx.Int32(IDX_BITS - 1)
        while b >= 0:
            t = ie | (fx.Int32(1) << b)
            c = fx.Int32(0)
            for j in range_constexpr(STRIPS):
                c = c + _one((keys[j] == v) & ((wbase + (j * 64) + lane) >= t))
            ie = (wave_sum(c) >= need).select(t, ie)
            b = b - 1
        return v, ie

    def lane_max_bound(m):
        p = fx.Int32(0)
        for d in range_constexpr(BITS):
            t = p | _s32(1 << (31 - d))
            count = _popc(_ballot(m >= (t ^ INT_MIN)))
            p = (count >= TOPK).select(t, p)
        return p ^ INT_MIN

    def window(bits, wbase, nrun, tprev):
        """One window of keys merged into the running top 16 (sel)."""
        keys = []
        for j in range_constexpr(STRIPS):
            live = (wbase + (j * 64) + lane) < nlive
            keys.append(live.select(_key(bits[j]), fx.Int32(INT_MIN)))
        m = keys[0]
        for j in range_constexpr(1, STRIPS):
            m = _i32_max(m, keys[j])
        # the first window is bounded by its lane maxima, a later one by the
        # running 16th
        tw = fx.Int32(INT_MIN)
        if nrun < TOPK:
            tw = lane_max_bound(m)
        ta = _i32_max(tw, tprev)
        total = compact(keys, wbase, nrun, lambda k, i: k >= ta)
        # NaN keys are not folded yet: exact only while 16 keys above -inf
        # bound the window and no NaN sits above +inf
        nan_hi = _ballot(m > KEY_POS_INF) != fx.Int64(0)
        if (total > CAP) | (ta <= KEY_NEG_INF) | nan_hi:
            wl = nlive - wbase
            if wl <= CAP - nrun:
                # every live block of the window is a candidate (strip 0)
                put_pair(
                    (lane < wl).select(nrun + lane, TRASH + lane),
                    wbase + lane,
                    _fold_nan(keys[0]),
                )
                total = nrun + wl
            else:
                # NaNs as -inf, re-bounded by the lane maxima; the exact
                # search only if that still overflows
                fixed = []
                for j in range_constexpr(STRIPS):
                    live = (wbase + (j * 64) + lane) < nlive
                    fixed.append(live.select(_fold_nan(keys[j]), fx.Int32(INT_MIN)))
                mf = fixed[0]
                for j in range_constexpr(1, STRIPS):
                    mf = _i32_max(mf, fixed[j])
                tf = _i32_max(lane_max_bound(mf), tprev)
                total = compact(fixed, wbase, nrun, lambda k, i: k >= tf)
                if total > CAP:
                    v, ie = exact_cut(fixed, wbase)
                    total = compact(
                        fixed,
                        wbase,
                        nrun,
                        lambda k, i: (k > v) | ((k == v) & (i >= ie)),
                    )
        if lane < RANK_BLOCK:
            put_pair(total + lane, fx.Int32(0), fx.Int32(INT_MIN))
        sync()
        mi, mk = lds_get(atom64, fx.slice(pairs, (None, at(cbase, lane))), 2)
        mw = _comp(mk, mi)
        rank = fx.Int32(0)
        for g in range_constexpr(CAP // RANK_BLOCK):
            if total > RANK_BLOCK * g:
                es = [
                    lds_get(
                        atom128,
                        fx.slice(quads, (None, at(qbase, RANK_BLOCK // 2 * g + u))),
                        4,
                    )
                    for u in range_constexpr(RANK_BLOCK // 2)
                ]
                # all of a block's reads in flight before the compares
                fx.rocdl.sched_barrier(0)
                for e in es:
                    rank = rank + _one(_comp(e[1], e[0]) > mw)
                    rank = rank + _one(_comp(e[3], e[2]) > mw)
        if (lane < total) & (rank < TOPK):
            lds_put(
                atom128, fx.slice(sels, (None, at(sbase, rank))), 4, [mi, mk, 0, mi]
            )
        return (total < TOPK).select(total, fx.Int32(TOPK))

    wbase = fx.Int32(0)
    nrun = fx.Int32(0)
    tprev = fx.Int32(INT_MIN + 1)  # dead keys are INT_MIN
    while (wbase == 0) | (wbase < nlive):
        if wbase > 0:
            bits = load_window(srs_live, wbase)
            # the running top 16 back into cand; its 16th key bounds the window
            sync()
            r = lds_get(
                atom128, fx.slice(sels, (None, at(sbase, lane & (TOPK - 1)))), 4
            )
            if lane < nrun:
                put_pair(lane, r[0], r[1])
            k15 = fx.Int32(fx.rocdl.readlane(T.i32, r[1], fx.Int32(TOPK - 1)))
            tprev = (nrun >= TOPK).select(k15, fx.Int32(INT_MIN + 1))
            sync()
        nrun = window(
            [fx.Int32(bits[j]) for j in range_constexpr(STRIPS)],
            wbase,
            nrun,
            tprev,
        )
        wbase = wbase + WIN

    # outputs
    sync()
    r = lds_get(atom128, fx.slice(sels, (None, at(sbase, lane & (TOPK - 1)))), 4)
    blk = (lane < nrun).select(r[0], fx.Int32(-1))
    bo.buffer_store(
        blk,
        _rsrc(out_row, TOPK * 4),
        lane,
        mask=lane < TOPK,
    )


# A module-level helper is not rewritten with the kernel that calls it: its dynamic ifs / whiles become scf ops only
# through the kernel's rewriter, applied here by hand.
row_top16 = ASTRewriter.transform(row_top16)


def wave_sync():
    """``row_top16``'s sync for a wave that shares its workgroup: the wave's LDS writes done, and no code motion
    across (the wave runs in lockstep)."""
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    _rocdl_ops.wave_barrier()


def compile_topk_prefill(strips: int):
    """Compile a selector for a fixed window size and runtime score shape."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert strips in PREFILL_STRIPS
    STRIPS = strips
    CAND = cand_dwords(STRIPS) // 2
    name = f"index_top16_p128_prefill_indices_w{STRIPS}"
    bound_bits = PREFILL_BOUND_BITS

    @fx.struct
    class Shared:
        cand: fx.Array[fx.Int32, 2 * CAND, 16]
        sel: fx.Array[fx.Int32, SEL_DWORDS, 16]

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(
        arg_score: fx.Int64,
        i64_s_head: fx.Int64,
        i64_s_row: fx.Int64,
        i32_width: fx.Int32,
        arg_nvp: fx.Int64,
        arg_topk: fx.Int64,
        i64_t_head: fx.Int64,
        i64_t_row: fx.Int64,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        n, h = fx.block_idx.x, fx.block_idx.y
        lane = fx.thread_idx.x
        n64 = fx.Int32(n).to(fx.Int64)
        h64 = fx.Int32(h).to(fx.Int64)

        def scalar_at(base, idx64, nbytes):
            """One i32 at ``base[idx64]`` (a scalar load; 0 if ``nbytes`` is 0)"""
            return fx.Int32(
                bo.buffer_load(
                    _rsrc(base + idx64 * 4, nbytes),
                    fx.Int32(0),
                    vec_width=1,
                    is_scalar=True,
                )
            )

        def nblk_fn():
            return scalar_at(arg_nvp, n64, fx.Int64(4))

        row_top16(
            STRIPS,
            False,
            lane,
            arg_score + (h64 * i64_s_head + n64 * i64_s_row) * 4,
            i32_width,
            nblk_fn,
            smem.cand.ptr,
            2 * CAND,
            smem.sel.ptr,
            SEL_DWORDS,
            0,
            0,
            arg_topk + (h64 * i64_t_head + n64 * i64_t_row) * 4,
            fx.gpu.barrier,
            bound_bits,
        )

    @flyc.jit
    def launch(
        arg_score: fx.Int64,
        i64_s_head: fx.Int64,
        i64_s_row: fx.Int64,
        i32_width: fx.Int32,
        arg_nvp: fx.Int64,
        arg_topk: fx.Int64,
        i64_t_head: fx.Int64,
        i64_t_row: fx.Int64,
        i32_rows: fx.Int32,
        i32_heads: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_score,
            i64_s_head,
            i64_s_row,
            i32_width,
            arg_nvp,
            arg_topk,
            i64_t_head,
            i64_t_row,
        ).launch(
            grid=(fx.Int64(i32_rows), fx.Int64(i32_heads), 1),
            block=(64, 1, 1),
            stream=stream,
        )

    launch.kernel_name = name
    # the score / table / length addresses arrive in SGPRs: the first loads do not wait for the kernel-argument load
    launch.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": True,
            "amdgpu-kernarg-preload-count": 16,
        }
    }
    return launch


# Four-wave page selection for local and rank-owned NVFP4 scores.
#
# The collective scorer stripes the four ranks over a wave. Local scores
# are contiguous and can load their first window ahead of the row length.
# Both layouts use the same exact fallback for ties or exceptional scores.

# strips per wave, chosen from the device-side length: 7 keeps a short row's issue cost low, 16 (64 strips) saves two
# selection passes at 512K
SHORT_STRIPS = 7
LONG_STRIPS = 16
SHORT_BLOCKS = 4 * SHORT_STRIPS * 64
CAND_DWORDS = cand_dwords(28)


def _window(strips, rank_owned):
    STRIPS = strips

    def row_top16_w4_fast(tx, score_row, width, nblk, cand, sel, tmp, out_row, pre):
        from aiter.ops.flydsl.kernels import buffer_ops as bo

        lane, wave = tx % 64, tx // 64
        nlive = (nblk < width).select(nblk, width)
        live_end = ((nlive + 63) // 64) * 64
        live_end = (live_end < width).select(live_end, width)
        srs = _rsrc(score_row, live_end.to(fx.Int64) * 4)
        pos = ((lane & 3) << 4) | (lane >> 2) if const_expr(rank_owned) else lane

        def sync():
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()

        def view(ptr, n_dw, w):
            return fx.logical_divide(
                fx.make_view(fx.recast_iter(fx.Int32, ptr), fx.make_layout(n_dw, 1)),
                fx.make_layout(w, 1),
            )

        pairs, quads = view(cand, CAND_DWORDS, 2), view(cand, CAND_DWORDS, 4)
        atom64, atom128 = (
            fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32),
            fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32),
        )

        def pair_put(i, blk, key):
            r = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
            r.store(Vec.from_elements([blk, key], fx.Int32))
            fx.copy(atom64, r, fx.slice(pairs, (None, i)))

        def quad_get(i):
            r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
            fx.copy(atom128, fx.slice(quads, (None, i)), r)
            v = Vec(r.load())
            return [fx.Int32(v[e]) for e in range_constexpr(4)]

        def reduce_waves(v):
            tmp[tx] = v
            sync()
            return _i32_max(
                _i32_max(fx.Int32(tmp[lane]), fx.Int32(tmp[64 + lane])),
                _i32_max(fx.Int32(tmp[128 + lane]), fx.Int32(tmp[192 + lane])),
            )

        nrun, tprev = fx.Int32(0), fx.Int32(INT_MIN + 1)
        wbase, bad = fx.Int32(0), fx.Int32(0)
        while ((wbase == 0) | (wbase < nlive)) & (bad == 0):
            keys = []
            for j in range_constexpr(STRIPS):
                if const_expr(j < len(pre)):
                    # the first window's strips arrived with the kernel's start
                    raw = fx.Int32(
                        bo.buffer_load(
                            srs,
                            wbase + (j * 4 + wave) * 64 + pos,
                            vec_width=1,
                            dtype=fx.Int32,
                            mask=wbase != 0,
                        )
                    )
                    raw = (wbase == 0).select(pre[j], raw)
                else:
                    raw = fx.Int32(
                        bo.buffer_load(
                            srs,
                            wbase + (j * 4 + wave) * 64 + pos,
                            vec_width=1,
                            dtype=fx.Int32,
                        )
                    )
                keys.append(
                    (wbase + (j * 4 + wave) * 64 + lane < nlive).select(
                        _key(raw), fx.Int32(INT_MIN)
                    )
                )
            m = keys[0]
            for j in range_constexpr(1, STRIPS):
                m = _i32_max(m, keys[j])
            m = reduce_waves(m)
            # Bound: 16 bits of the first window's 16th lane maximum. A later window (rows past 4096 blocks) is
            # bounded by the running 16th key and, when 16 of its lane maxima reach that key (scores that rise
            # toward the row's end), by all 32 bits of its own 16th lane maximum.
            tw = fx.Int32(INT_MIN)
            if nrun < 16:
                p = fx.Int32(0)
                for d in range_constexpr(BOUND_BITS):
                    t = p | _s32(1 << (31 - d))
                    count = _popc(_ballot(m >= (t ^ INT_MIN)))
                    p = (count >= 16).select(t, p)
                tw = p ^ INT_MIN
            else:
                if _popc(_ballot(m >= tprev)) >= 16:
                    p = fx.Int32(0)
                    bit = fx.Int32(31)
                    while bit >= 0:
                        t = p | (fx.Int32(1) << bit)
                        p = (_popc(_ballot(m >= (t ^ INT_MIN))) >= 16).select(t, p)
                        bit = bit - 1
                    tw = p ^ INT_MIN
            ta = _i32_max(tw, tprev)
            oks = [_one(k >= ta) for k in keys]
            cnt = oks[0]
            for j in range_constexpr(1, STRIPS):
                cnt = cnt + oks[j]
            prefix, wtotal = fx.Int32(0), fx.Int32(0)
            for b in range_constexpr(STRIPS.bit_length()):
                mask = _ballot((cnt & (1 << b)) != 0)
                prefix = prefix + (_below(mask, 0) << b)
                wtotal = wtotal + (_popc(mask) << b)
            if lane == 0:
                tmp[256 + wave] = wtotal
            sync()
            offset, total = nrun + prefix, nrun
            for w in range_constexpr(4):
                wt = fx.Int32(tmp[256 + w])
                offset = offset + (wave > w).select(wt, fx.Int32(0))
                total = total + wt
            # every wave sees the same maximum and total; an exceptional window restarts the exact one-wave
            # selector over the whole row
            nan_hi = _ballot(m > KEY_POS_INF) != fx.Int64(0)
            bad = ((total > 64) | (ta <= KEY_NEG_INF) | nan_hi).select(
                fx.Int32(1), fx.Int32(0)
            )
            if bad == 0:
                if wave == 0:
                    if lane < nrun:
                        pair_put(
                            lane, fx.Int32(sel[4 * lane]), fx.Int32(sel[4 * lane + 1])
                        )
                    if lane < 8:
                        pair_put(total + lane, fx.Int32(0), fx.Int32(INT_MIN))
                for j in range_constexpr(STRIPS):
                    if oks[j] != 0:
                        pair_put(offset, wbase + (j * 4 + wave) * 64 + lane, keys[j])
                    offset = offset + oks[j]
                sync()
                mi, mk = fx.Int32(cand[2 * lane]), fx.Int32(cand[2 * lane + 1])
                mw = _comp(mk, mi)
                rank = fx.Int32(0)
                # each wave compares two groups of eight; the partial ranks are summed
                for g in range_constexpr(2):
                    start = wave * 8 + g * 32
                    if total > start:
                        es = [quad_get(start // 2 + u) for u in range_constexpr(4)]
                        fx.rocdl.sched_barrier(0)
                        for e in es:
                            rank = rank + _one(_comp(e[1], e[0]) > mw)
                            rank = rank + _one(_comp(e[3], e[2]) > mw)
                tmp[tx] = rank
                sync()
                if wave == 0:
                    r = (
                        fx.Int32(tmp[lane])
                        + fx.Int32(tmp[64 + lane])
                        + fx.Int32(tmp[128 + lane])
                        + fx.Int32(tmp[192 + lane])
                    )
                    if (lane < total) & (r < 16):
                        sel[4 * r] = mi
                        sel[4 * r + 1] = mk
                sync()
                nrun = (total < 16).select(total, fx.Int32(16))
                tprev = (nrun >= 16).select(
                    fx.Int32(sel[4 * 15 + 1]), fx.Int32(INT_MIN + 1)
                )
            wbase = wbase + 4 * STRIPS * 64
        if bad == 0:
            if tx < 16:
                blk = (tx < nrun).select(fx.Int32(sel[4 * tx]), fx.Int32(-1))
                bo.buffer_store(blk, _rsrc(out_row, 64), tx)
        sync()
        return bad

    return ASTRewriter.transform(row_top16_w4_fast)


def _xlane_sum4(x):
    """Sum over lanes L, L^16, L^32, L^48, on every lane."""
    a, b = _permlane_swap(_rocdl.permlane32_swap, x, x)
    s = a + b
    a, b = _permlane_swap(_rocdl.permlane16_swap, s, s)
    return a + b


def row_top16_w4_one(tx, score_row, width, nblk, cand, tmp, out_row, pre):
    """A row of at most SHORT_BLOCKS blocks, its whole window in ``pre``: the window selection of
    ``row_top16_w4_fast`` (16-bit bound of the 16th lane maximum, candidates >= it, exact rank by (key, block)) with
    four barriers instead of six. Candidate c's rank is split over lanes c % 16 + 16 q of wave c // 16 (16 candidates
    each), summed by permlane swaps; id r goes through LDS to one contiguous 64-byte store of wave 0 (per-lane stores
    from four waves cost +0.7-1.1 us per call). Returns ``bad`` as the window loop does (the caller restarts the
    exact one-wave selector)."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    lane, wave = tx % 64, tx // 64
    nlive = (nblk < width).select(nblk, width)

    def sync():
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()

    def view(ptr, n_dw, w):
        return fx.logical_divide(
            fx.make_view(fx.recast_iter(fx.Int32, ptr), fx.make_layout(n_dw, 1)),
            fx.make_layout(w, 1),
        )

    pairs, quads = view(cand, CAND_DWORDS, 2), view(cand, CAND_DWORDS, 4)
    atom64, atom128 = (
        fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32),
        fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32),
    )

    def pair_put(i, blk, key):
        r = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
        r.store(Vec.from_elements([blk, key], fx.Int32))
        fx.copy(atom64, r, fx.slice(pairs, (None, i)))

    def quad_get(i):
        r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
        fx.copy(atom128, fx.slice(quads, (None, i)), r)
        v = Vec(r.load())
        return [fx.Int32(v[e]) for e in range_constexpr(4)]

    # candidate slots past the live count compare below every candidate
    if tx < 64:
        pair_put(tx, fx.Int32(0), fx.Int32(INT_MIN))
    keys = []
    for j in range_constexpr(SHORT_STRIPS):
        keys.append(
            ((j * 4 + wave) * 64 + lane < nlive).select(_key(pre[j]), fx.Int32(INT_MIN))
        )
    m = keys[0]
    for j in range_constexpr(1, SHORT_STRIPS):
        m = _i32_max(m, keys[j])
    tmp[tx] = m
    sync()
    m = _i32_max(
        _i32_max(fx.Int32(tmp[lane]), fx.Int32(tmp[64 + lane])),
        _i32_max(fx.Int32(tmp[128 + lane]), fx.Int32(tmp[192 + lane])),
    )
    # both endpoint counts prove this six-bit interval holds the 16th lane maximum; a failed guess runs the whole
    # 16-bit search
    seed = fx.Int32(fx.rocdl.readlane(T.i32, m.ir_value(), fx.Int32(31).ir_value()))
    seed = (seed ^ INT_MIN) & _s32(0xFFFFFFFF << 26 & 0xFFFFFFFF)
    upper = seed + _s32(1 << 26)
    lo_count = _popc(_ballot(m >= (seed ^ INT_MIN)))
    hi_count = _popc(_ballot(m >= (upper ^ INT_MIN)))
    valid = (lo_count >= 16) & (hi_count < 16) & (upper != 0)
    p = fx.Int32(0)
    if valid:
        p = seed
        for d in range_constexpr(6, BOUND_BITS):
            t = p | _s32(1 << (31 - d))
            count = _popc(_ballot(m >= (t ^ INT_MIN)))
            p = (count >= 16).select(t, p)
    else:
        for d in range_constexpr(BOUND_BITS):
            t = p | _s32(1 << (31 - d))
            count = _popc(_ballot(m >= (t ^ INT_MIN)))
            p = (count >= 16).select(t, p)
    ta = _i32_max(p ^ INT_MIN, fx.Int32(INT_MIN + 1))
    oks = [_one(k >= ta) for k in keys]
    cnt = oks[0]
    for j in range_constexpr(1, SHORT_STRIPS):
        cnt = cnt + oks[j]
    prefix, wtotal = fx.Int32(0), fx.Int32(0)
    for b in range_constexpr(SHORT_STRIPS.bit_length()):
        mask = _ballot((cnt & (1 << b)) != 0)
        prefix = prefix + (_below(mask, 0) << b)
        wtotal = wtotal + (_popc(mask) << b)
    if lane == 0:
        tmp[256 + wave] = wtotal
    sync()
    offset, total = prefix, fx.Int32(0)
    for w in range_constexpr(4):
        wt = fx.Int32(tmp[256 + w])
        offset = offset + (wave > w).select(wt, fx.Int32(0))
        total = total + wt
    nan_hi = _ballot(m > KEY_POS_INF) != fx.Int64(0)
    bad = ((total > 64) | (ta <= KEY_NEG_INF) | nan_hi).select(fx.Int32(1), fx.Int32(0))
    if bad == 0:
        for j in range_constexpr(SHORT_STRIPS):
            if oks[j] != 0:
                pair_put(offset, (j * 4 + wave) * 64 + lane, keys[j])
            offset = offset + oks[j]
        sync()
        c = wave * 16 + lane % 16
        q = lane // 16
        mi, mk = fx.Int32(cand[2 * c]), fx.Int32(cand[2 * c + 1])
        mw = _comp(mk, mi)
        rank = fx.Int32(0)
        if total <= 32:
            es = [quad_get(q * 4 + u) for u in range_constexpr(4)]
            fx.rocdl.sched_barrier(0)
            for e in es:
                rank = rank + _one(_comp(e[1], e[0]) > mw)
                rank = rank + _one(_comp(e[3], e[2]) > mw)
        else:
            es = [quad_get(q * 8 + u) for u in range_constexpr(8)]
            fx.rocdl.sched_barrier(0)
            for e in es:
                rank = rank + _one(_comp(e[1], e[0]) > mw)
                rank = rank + _one(_comp(e[3], e[2]) > mw)
        rank = _xlane_sum4(rank)
        if (q == 0) & (c < total) & (rank < 16):
            tmp[rank] = mi
        sync()
        if tx < 16:
            bo.buffer_store(fx.Int32(tmp[tx]), _rsrc(out_row, 64), tx)
    return bad


row_top16_w4_one = ASTRewriter.transform(row_top16_w4_one)


def first_window(tx, score_row, width):
    """The first window's SHORT_STRIPS strips of a row's raw score words, for the local selector: issued
    before the row's length is loaded (it only masks them), so their latency overlaps the length's and the setup."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    lane, wave = tx % 64, tx // 64
    pos = lane
    span = (width < SHORT_BLOCKS).select(width, fx.Int32(SHORT_BLOCKS))
    prs = _rsrc(score_row, span.to(fx.Int64) * 4)
    return [
        fx.Int32(
            bo.buffer_load(prs, (j * 4 + wave) * 64 + pos, vec_width=1, dtype=fx.Int32)
        )
        for j in range_constexpr(SHORT_STRIPS)
    ]


def _selector(rank_owned):
    short = _window(SHORT_STRIPS, True) if rank_owned else None
    long = _window(LONG_STRIPS, rank_owned)

    def select(tx, score_row, width, nblk, cand, sel, tmp, out_row, pre=()):
        # A successful single-window local selection leaves IDs in LDS.
        bad = fx.Int32(0)
        fast = fx.Int32(0)
        if nblk <= SHORT_BLOCKS:
            if const_expr(rank_owned):
                bad = short(tx, score_row, width, nblk, cand, sel, tmp, out_row, pre)
            else:
                bad = row_top16_w4_one(
                    tx, score_row, width, nblk, cand, tmp, out_row, pre
                )
                fast = (bad == 0).select(fx.Int32(1), fx.Int32(0))
        else:
            bad = long(tx, score_row, width, nblk, cand, sel, tmp, out_row, pre)
        if bad != 0:
            if tx < 64:
                row_top16(
                    4,
                    rank_owned,
                    tx,
                    score_row,
                    width,
                    lambda: nblk,
                    cand,
                    CAND_DWORDS,
                    sel,
                    SEL_DWORDS,
                    0,
                    0,
                    out_row,
                    wave_sync,
                )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        return fast

    return ASTRewriter.transform(select)


select_ranked = _selector(True)
select_local = _selector(False)


def row_top16_prologue_ids(
    tx, score_row, width, arg_seq, n, ql, cand, sel, tmp, out_row
):
    """Select pages for one decode row in a 256-thread workgroup.

    A return value of one means the IDs are already visible in tmp[0:16].
    Otherwise the consumer waits for stores, synchronizes, and reads
    out_row with L1 bypass. Workgroups on the same row store equal IDs.
    """
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    pre = first_window(tx, score_row, width)
    seq = fx.Int32(
        bo.buffer_load(
            _rsrc(arg_seq + (n // ql).to(fx.Int64) * 4, 4),
            fx.Int32(0),
            vec_width=1,
            is_scalar=True,
        )
    )
    kv0 = seq - ql + n % ql + 1
    nblk = ((kv0 > 0).select(kv0, fx.Int32(0)) + 127) // 128
    return select_local(tx, score_row, width, nblk, cand, sel, tmp, out_row, pre)
