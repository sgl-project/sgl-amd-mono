# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The draft sampler's rank-local scoring and owner exchange."""

import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from .. import launch
from ..launch import exchange
from ..tables import NO_INDEX, V_SHARD, V_TOTAL, R
from . import device as dev
from .device import _i32, _log_normal, _lshr, _swap
from .pull import SYS, _read_sequence, sel4

SOURCES = kernel_sources(__name__)


# Shared lifetime for TP4 row exchange, draft selection and sampler gathers.

FLAG_BYTES = 256


class OwnerExchange:
    """An uncached, double-buffered IPC region and its device sequence."""

    def __init__(self, rank, group, device, slot_bytes):
        if dist.get_world_size(group) != 4 or rank != dist.get_rank(group):
            raise ValueError("owner exchange requires a matching TP4 group")
        self.rank, self.group = rank, group
        self.counter = torch.zeros(1, dtype=torch.int32, device=device)
        self.device = self.counter.device
        self.closed = False
        with torch.cuda.device(self.device):
            ptr, handle = launch.allocate_shared_buffer_and_handle(2 * slot_bytes)
            flag, fh = launch.allocate_shared_buffer_and_handle(
                FLAG_BYTES + launch.GUARD_BYTES
            )
            handles = exchange((handle, fh), rank, group)
            self.ptrs = [
                ptr if r == rank else launch.open_mem_handle(h)
                for r, (h, _) in enumerate(handles)
            ]
            self.flags = [
                flag if r == rank else launch.open_mem_handle(h)
                for r, (_, h) in enumerate(handles)
            ]
            self.pool = torch.as_tensor(
                launch.DeviceBytes(ptr, 2 * slot_bytes), device=self.device
            )
            launch.prepare(rank, self.flags, self.device, FLAG_BYTES)
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

    def reset_after_capture(self):
        """Reset every rank after warm-up. Preserve the IPC guard and its sticky flags."""
        if self.closed:
            raise RuntimeError("the TP4 owner exchange is closed")
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        self.counter.zero_()
        torch.as_tensor(
            launch.DeviceBytes(self.flags[self.rank], FLAG_BYTES), device=self.device
        ).zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

    def close(self):
        if self.closed:
            return
        self.pool = None
        launch.release(self.rank, self.group, self.device, self.ptrs, self.flags)
        self.closed = True


# The DSpark Markov walk over TP4: next-token bias GEMM, Gumbel-max and the four-rank reduce, up to 12 requests.
#
# Kernel 1 (``markov_w2_gumbel_argmax_v50016_r256``): 256 persistent workgroups of four waves. In MFMA 16x16x32 BF16,
# A = w2_shard [16, 32] and B = w1[previous tokens, 32], so a lane owns one request row and four consecutive vocabulary
# columns. It reads the embedding row itself and keeps the [B, 50016] bias out of memory. ``w2_shard`` (25.6 MB) uses
# cached loads, so later steps hit the MALL. Philox4x32-10 Gumbel-max and the NaN and lowest-id tie rules are Triton's
# bit for bit.
#
# Kernel 2 (``markov_tp4_ipc_reduce_bs16``): one workgroup reduces the 256 partials to one (value, id) per row,
# exchanges at most 96 bytes with each peer through a two-slot ping-pong, reduces the four ranks, and writes the token
# to ``out[b, step]`` and ``verify_ids[b, step + 1]`` (the anchor too on step 0). The last step advances the offset.

F, I = fx.Float32, fx.Int32
NEG_INF = float("-inf")
GRID_WGS = 256
MAX_BS = 16
SLOT_BYTES = MAX_BS * 8  # One (score, index) pair per row.
NT = 256
N_TILES = (V_SHARD + 63) // 64  # 782
ITERS = (N_TILES + GRID_WGS - 1) // GRID_WGS  # 4
_C = [float(struct.unpack("<f", struct.pack("<f", 1.0 / k))[0]) for k in range(1, 9)]


def _gumbel_from_u32(r):
    u = _lshr(r, 16).to(F) * F(1.52587890625e-05) + ((r & 0xFFFF).to(F) + F(0.5)) * F(
        2.3283064365386963e-10
    )
    p = F(_C[7])
    for k in (7, 6, 5, 4, 3, 2, 1):
        p = fx.math.fma(u, p, F(_C[k - 1]))
    series = (u * F(-1.0)) * p
    one_m = F(1.0) - u
    direct = _log_normal(
        (one_m > F(5.960464477539063e-08)).select(one_m, F(5.960464477539063e-08))
    )
    l1 = (u < F(0.25)).select(series, direct)
    return _log_normal(l1 * F(-1.0)) * F(-1.0)


def _mulhi_lo_u32(a, b_u32):
    au = a.to(fx.Int64) & fx.Int64(0xFFFFFFFF)
    p = au * fx.Int64(b_u32)
    return (p >> fx.Int64(32)).to(I), p.to(I)


def _philox10(k0, k1, c0, c1, c2, c3):
    for _ in range_constexpr(10):
        hi_b, lo_b = _mulhi_lo_u32(c2, 0xCD9E8D57)
        hi_a, lo_a = _mulhi_lo_u32(c0, 0xD2511F53)
        c0 = hi_b ^ c1 ^ k0
        c1 = lo_b
        c2 = hi_a ^ c3 ^ k1
        c3 = lo_a
        k0 = k0 + I(_i32(0x9E3779B9))
        k1 = k1 + I(_i32(0xBB67AE85))
    return c0, c1, c2, c3


def _dpp(src, ctrl, old=None, bank_mask=0xF):
    o = _llvm.mlir_undef(T.i32) if old is None else fx.as_ir_value(old)
    full = old is None and bank_mask == 0xF
    return I(
        _rocdl_ops.update_dpp(T.i32, o, fx.as_ir_value(src), ctrl, 0xF, bank_mask, full)
    )


def _xor_lane(v, m, upper):
    if m == 1:
        return _dpp(v, 0xB1)
    if m == 2:
        return _dpp(v, 0x4E)
    if m == 4:
        return _dpp(v, 0x104, old=_dpp(v, 0x114, bank_mask=0xA), bank_mask=0x5)
    if m == 8:
        return _dpp(v, 0x128)
    a, b = _swap(
        _rocdl_ops.permlane16_swap if m == 16 else _rocdl_ops.permlane32_swap, v
    )
    return upper.select(a, b)


def _comb(v1, i1, v2, i2):
    n1 = v1 != v1
    n2 = v2 != v2
    finite_win1 = (v1 > v2) | ((v1 == v2) & (i1 < i2))
    win1 = n1.select(
        n2.select(i1 < i2, fx.Boolean(True)),
        n2.select(fx.Boolean(False), finite_win1),
    )
    return win1.select(v1, v2), win1.select(i1, i2)


def compile_markov_w2_gumbel_argmax(store_logits: bool, sample: bool):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    name = f"markov_w2_gumbel_argmax_v50016_r256_st{int(store_logits)}_sm{int(sample)}"

    @fx.struct
    class Shared:
        val: fx.Array[fx.Int32, 4 * MAX_BS]
        idx: fx.Array[fx.Int32, 4 * MAX_BS]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_tok: fx.Int64,  # int64[B] strided by i32_tok_stride
        arg_w1: fx.Int64,  # bf16[200064, 256]
        arg_w2: fx.Int64,  # bf16[50016, 256]
        arg_base: fx.Int64,  # bf16[B, >=50016] strided by i32_base_stride
        arg_corr: fx.Int64,  # bf16[B, >=50016] strided by i32_corr_stride (unused if not store_logits)
        arg_temp: fx.Int64,  # fp32[B] (unused if not sample)
        arg_offset: fx.Int64,  # int64[1] (unused if not sample)
        arg_wg_val: fx.Int64,  # fp32[256, 16]
        arg_wg_idx: fx.Int64,  # int32[256, 16]
        i32_bs: fx.Int32,
        i32_tok_stride: fx.Int32,
        i32_base_stride: fx.Int32,
        i32_corr_stride: fx.Int32,
        i32_vocab_start: fx.Int32,
        i32_step: fx.Int32,
        i32_k0: fx.Int32,
        i32_k1: fx.Int32,
    ):
        tx, bid = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = I(fx.rocdl.readfirstlane(T.i32, tx // 64))
        r = lane % 16
        q = lane // 16
        valid_r = r < i32_bs
        safe_r = valid_r.select(r, I(0))
        smem = fx.SharedAllocator().allocate(Shared).peek()

        # Load previous token id and embed its 256-dim row directly from w1 (eliminates nn.Embedding)
        tok_ptr = fx.inttoptr(
            fx.PointerType.get(
                T.i64, address_space=fx.AddressSpace.Global, alignment=8
            ),
            arg_tok,
        )
        tok_raw = fx.Int64(tok_ptr[safe_r * i32_tok_stride]).to(I)
        tok = ((tok_raw >= I(0)) & (tok_raw < I(V_TOTAL))).select(tok_raw, I(0))

        w1r = bo.create_buffer_resource_from_addr(
            arg_w1, num_records_bytes=V_TOTAL * R * 2
        )
        xv = [
            Vec(
                bo.buffer_load(
                    w1r, tok * 128 + k * 16 + q * 4, vec_width=4, dtype=I, mask=valid_r
                )
            )
            for k in range_constexpr(8)
        ]

        wr = bo.create_buffer_resource_from_addr(
            arg_w2, num_records_bytes=V_SHARD * R * 2
        )
        br = bo.create_buffer_resource_from_addr(
            arg_base, num_records_bytes=MAX_BS * i32_base_stride * 2
        )
        cr = bo.create_buffer_resource_from_addr(
            arg_corr if const_expr(store_logits) else arg_base,
            num_records_bytes=MAX_BS
            * (i32_corr_stride if const_expr(store_logits) else i32_base_stride)
            * 2,
        )

        use_noise = fx.Boolean(False)
        safe_t = F(1.0)
        off32 = I(0)
        if const_expr(sample):
            tr = bo.create_buffer_resource_from_addr(
                arg_temp, num_records_bytes=MAX_BS * 4
            )
            temp = F(bo.buffer_load(tr, safe_r, vec_width=1, dtype=F))
            use_noise = valid_r & (temp != F(0.0))
            safe_t = use_noise.select(temp, F(1.0))
            off_ptr = fx.inttoptr(
                fx.PointerType.get(
                    T.i32, address_space=fx.AddressSpace.Global, alignment=4
                ),
                arg_offset,
            )
            off32 = I(off_ptr[0])

        best_val = F(NEG_INF)
        best_idx = I(NO_INDEX)
        base_row_dw = safe_r * (i32_base_stride // 2)
        corr_row_dw = (
            safe_r * (i32_corr_stride // 2) if const_expr(store_logits) else I(0)
        )

        for it in range_constexpr(ITERS):
            tile = bid + I(it * GRID_WGS)
            n0 = tile * 64 + wave * 16
            if n0 < I(V_SHARD):
                wi = n0 + r
                col0 = n0 + q * 4
                wv = [
                    Vec(
                        bo.buffer_load(
                            wr, wi * 128 + k * 16 + q * 4, vec_width=4, dtype=I
                        )
                    )
                    for k in range_constexpr(8)
                ]
                acc = Vec.filled(4, 0.0, F)
                for k in range_constexpr(8):
                    acc = Vec(
                        fx.rocdl.mfma_f32_16x16x32_bf16(
                            Vec.make_type(4, F),
                            [
                                wv[k].bitcast(fx.BFloat16),
                                xv[k].bitcast(fx.BFloat16),
                                acc,
                                0,
                                0,
                                0,
                            ],
                        )
                    )
                # Load 4 consecutive bf16 base_logits for (safe_r, col0..col0+3)
                b_raw = Vec(
                    bo.buffer_load(
                        br,
                        base_row_dw + (col0 // 2),
                        vec_width=2,
                        dtype=I,
                        mask=valid_r,
                    )
                )
                b_bf = b_raw.bitcast(fx.BFloat16)
                bias_bf = acc.to(fx.BFloat16)
                corr_f32 = [
                    fx.BFloat16(b_bf[j]).to(F) + fx.BFloat16(bias_bf[j]).to(F)
                    for j in range_constexpr(4)
                ]
                corr_bf = Vec.from_elements(corr_f32, F).to(fx.BFloat16)
                if const_expr(store_logits):
                    bo.buffer_store(
                        corr_bf.bitcast(I), cr, corr_row_dw + (col0 // 2), mask=valid_r
                    )
                vals = [fx.BFloat16(corr_bf[j]).to(F) for j in range_constexpr(4)]
                gid0 = i32_vocab_start + col0
                if const_expr(sample):
                    p0, p1, p2, p3 = _philox10(
                        i32_k0, i32_k1, _lshr(gid0, 2), safe_r, i32_step, off32
                    )
                    pws = (p0, p1, p2, p3)
                    keys = [
                        use_noise.select(
                            vals[j] / safe_t + _gumbel_from_u32(pws[j]), vals[j]
                        )
                        for j in range_constexpr(4)
                    ]
                else:
                    keys = vals
                for j in range_constexpr(4):
                    best_val, best_idx = _comb(best_val, best_idx, keys[j], gid0 + I(j))

        # Reduce 4 quads (q=0..3) within wave to lane < 16 (q == 0)
        up16 = (lane & I(16)) != I(0)
        up32 = (lane & I(32)) != I(0)
        ov = _xor_lane(best_val.bitcast(I), 16, up16).bitcast(F)
        oi = _xor_lane(best_idx, 16, up16)
        best_val, best_idx = _comb(best_val, best_idx, ov, oi)
        ov = _xor_lane(best_val.bitcast(I), 32, up32).bitcast(F)
        oi = _xor_lane(best_idx, 32, up32)
        best_val, best_idx = _comb(best_val, best_idx, ov, oi)

        if lane < I(MAX_BS):
            smem.val[wave * MAX_BS + lane] = best_val.bitcast(I)
            smem.idx[wave * MAX_BS + lane] = best_idx
        fx.gpu.barrier()

        if tx < i32_bs:
            rv = I(smem.val[tx]).bitcast(F)
            ri = I(smem.idx[tx])
            for w in range_constexpr(1, 4):
                wv_s = I(smem.val[w * MAX_BS + tx]).bitcast(F)
                wi_s = I(smem.idx[w * MAX_BS + tx])
                rv, ri = _comb(rv, ri, wv_s, wi_s)
            vr = bo.create_buffer_resource_from_addr(
                arg_wg_val, num_records_bytes=MAX_BS * GRID_WGS * 4
            )
            ir = bo.create_buffer_resource_from_addr(
                arg_wg_idx, num_records_bytes=MAX_BS * GRID_WGS * 4
            )
            bo.buffer_store(rv.bitcast(I), vr, tx * GRID_WGS + bid)
            bo.buffer_store(ri, ir, tx * GRID_WGS + bid)

    @flyc.jit
    def launch(
        arg_tok: fx.Int64,
        arg_w1: fx.Int64,
        arg_w2: fx.Int64,
        arg_base: fx.Int64,
        arg_corr: fx.Int64,
        arg_temp: fx.Int64,
        arg_offset: fx.Int64,
        arg_wg_val: fx.Int64,
        arg_wg_idx: fx.Int64,
        i32_bs: fx.Int32,
        i32_tok_stride: fx.Int32,
        i32_base_stride: fx.Int32,
        i32_corr_stride: fx.Int32,
        i32_vocab_start: fx.Int32,
        i32_step: fx.Int32,
        i32_k0: fx.Int32,
        i32_k1: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_tok,
            arg_w1,
            arg_w2,
            arg_base,
            arg_corr,
            arg_temp,
            arg_offset,
            arg_wg_val,
            arg_wg_idx,
            i32_bs,
            i32_tok_stride,
            i32_base_stride,
            i32_corr_stride,
            i32_vocab_start,
            i32_step,
            i32_k0,
            i32_k1,
        ).launch(grid=(GRID_WGS, 1, 1), block=(NT, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch


def compile_markov_tp4_ipc_reduce(has_verify_ids: bool):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    name = f"markov_tp4_ipc_reduce_bs16_vid{int(has_verify_ids)}"

    @fx.struct
    class Shared:
        val: fx.Array[fx.Int32, MAX_BS * 4]
        idx: fx.Array[fx.Int32, MAX_BS * 4]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        arg_wg_val: fx.Int64,  # fp32[256, 16]
        arg_wg_idx: fx.Int64,  # int32[256, 16]
        arg_out: fx.Int64,  # int64[B, gamma]
        arg_verify: fx.Int64,  # int64[B, gamma+1] (unused if not has_verify_ids)
        arg_anchor: fx.Int64,  # int64[B] (used on step == 0 if has_verify_ids)
        arg_offset: fx.Int64,  # int64[1] (incremented if inc_offset != 0)
        p0: fx.Int64,
        p1: fx.Int64,
        p2: fx.Int64,
        p3: fx.Int64,
        f0: fx.Int64,
        f1: fx.Int64,
        f2: fx.Int64,
        f3: fx.Int64,
        counter: fx.Tensor,
        i32_bs: fx.Int32,
        i32_gamma: fx.Int32,
        i32_step: fx.Int32,
        i32_rank: fx.Int32,
        i32_inc_offset: fx.Int32,
        i32_anc_stride: fx.Int32,
    ):
        tx = fx.thread_idx.x
        lane = tx % 64
        wave = I(fx.rocdl.readfirstlane(T.i32, tx // 64))
        smem = fx.SharedAllocator().allocate(Shared).peek()
        vr = bo.create_buffer_resource_from_addr(
            arg_wg_val, num_records_bytes=GRID_WGS * MAX_BS * 4
        )
        ir = bo.create_buffer_resource_from_addr(
            arg_wg_idx, num_records_bytes=GRID_WGS * MAX_BS * 4
        )

        up16 = (lane & I(16)) != I(0)
        up32 = (lane & I(32)) != I(0)
        for b in range_constexpr(MAX_BS):
            if I(b) < i32_bs:
                v = I(
                    bo.buffer_load(vr, b * GRID_WGS + tx, vec_width=1, dtype=I)
                ).bitcast(F)
                ix = I(bo.buffer_load(ir, b * GRID_WGS + tx, vec_width=1, dtype=I))
                for m in (1, 2, 4, 8):
                    ov = _xor_lane(v.bitcast(I), m, up16).bitcast(F)
                    oi = _xor_lane(ix, m, up16)
                    v, ix = _comb(v, ix, ov, oi)
                ov = _xor_lane(v.bitcast(I), 16, up16).bitcast(F)
                oi = _xor_lane(ix, 16, up16)
                v, ix = _comb(v, ix, ov, oi)
                ov = _xor_lane(v.bitcast(I), 32, up32).bitcast(F)
                oi = _xor_lane(ix, 32, up32)
                v, ix = _comb(v, ix, ov, oi)
                if lane == I(0):
                    smem.val[b * 4 + wave] = v.bitcast(I)
                    smem.idx[b * 4 + wave] = ix
        fx.gpu.barrier()

        seq = I(counter[0]) + I(1)
        slot = fx.Int64((seq - I(1)) & I(1)) * SLOT_BYTES
        my_slot = bo.create_buffer_resource_from_addr(
            sel4(i32_rank, p0, p1, p2, p3) + slot, num_records_bytes=SLOT_BYTES
        )
        if tx < i32_bs:
            rv = I(smem.val[tx * 4]).bitcast(F)
            ri = I(smem.idx[tx * 4])
            for w in range_constexpr(1, 4):
                wv_s = I(smem.val[tx * 4 + w]).bitcast(F)
                wi_s = I(smem.idx[tx * 4 + w])
                rv, ri = _comb(rv, ri, wv_s, wi_s)
            pair = Vec.from_elements([rv.bitcast(I), ri], I)
            bo.buffer_store(pair, my_slot, tx * 2, cache_modifier=SYS)
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()

        if tx == I(0):
            fr = bo.create_buffer_resource_from_addr(
                sel4(i32_rank, f0, f1, f2, f3), num_records_bytes=4
            )
            bo.buffer_store(seq, fr, 0, cache_modifier=SYS)
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()

        if tx < I(4):
            flag = sel4(tx, f0, f1, f2, f3)
            dev.wait_until(
                sel4(i32_rank, f0, f1, f2, f3) + fx.Int64(FLAG_BYTES),
                flag,
                _read_sequence,
                seq,
                signed=True,
            )
        fx.gpu.barrier()
        _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="")

        if tx < i32_bs:
            pr0 = bo.create_buffer_resource_from_addr(
                p0 + slot, num_records_bytes=SLOT_BYTES
            )
            pr1 = bo.create_buffer_resource_from_addr(
                p1 + slot, num_records_bytes=SLOT_BYTES
            )
            pr2 = bo.create_buffer_resource_from_addr(
                p2 + slot, num_records_bytes=SLOT_BYTES
            )
            pr3 = bo.create_buffer_resource_from_addr(
                p3 + slot, num_records_bytes=SLOT_BYTES
            )
            d0 = Vec(
                bo.buffer_load(pr0, tx * 2, vec_width=2, dtype=I, cache_modifier=SYS)
            )
            d1 = Vec(
                bo.buffer_load(pr1, tx * 2, vec_width=2, dtype=I, cache_modifier=SYS)
            )
            d2 = Vec(
                bo.buffer_load(pr2, tx * 2, vec_width=2, dtype=I, cache_modifier=SYS)
            )
            d3 = Vec(
                bo.buffer_load(pr3, tx * 2, vec_width=2, dtype=I, cache_modifier=SYS)
            )
            bv, bi = _comb(I(d0[0]).bitcast(F), I(d0[1]), I(d1[0]).bitcast(F), I(d1[1]))
            bv, bi = _comb(bv, bi, I(d2[0]).bitcast(F), I(d2[1]))
            bv, bi = _comb(bv, bi, I(d3[0]).bitcast(F), I(d3[1]))
            tok64 = bi.to(fx.Int64)
            out_ptr = fx.inttoptr(
                fx.PointerType.get(
                    T.i64, address_space=fx.AddressSpace.Global, alignment=8
                ),
                arg_out,
            )
            out_ptr[tx * i32_gamma + i32_step] = tok64
            if const_expr(has_verify_ids):
                vid_ptr = fx.inttoptr(
                    fx.PointerType.get(
                        T.i64, address_space=fx.AddressSpace.Global, alignment=8
                    ),
                    arg_verify,
                )
                stride_v = i32_gamma + I(1)
                vid_ptr[tx * stride_v + i32_step + I(1)] = tok64
                if i32_step == I(0):
                    anc_ptr = fx.inttoptr(
                        fx.PointerType.get(
                            T.i64, address_space=fx.AddressSpace.Global, alignment=8
                        ),
                        arg_anchor,
                    )
                    vid_ptr[tx * stride_v] = anc_ptr[tx * i32_anc_stride]

        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        if tx == I(0):
            counter[0] = seq
            if i32_inc_offset != I(0):
                off_ptr = fx.inttoptr(
                    fx.PointerType.get(
                        T.i64, address_space=fx.AddressSpace.Global, alignment=8
                    ),
                    arg_offset,
                )
                off_ptr[0] = fx.Int64(off_ptr[0]) + fx.Int64(1)

    @flyc.jit
    def launch(
        arg_wg_val: fx.Int64,
        arg_wg_idx: fx.Int64,
        arg_out: fx.Int64,
        arg_verify: fx.Int64,
        arg_anchor: fx.Int64,
        arg_offset: fx.Int64,
        p0: fx.Int64,
        p1: fx.Int64,
        p2: fx.Int64,
        p3: fx.Int64,
        f0: fx.Int64,
        f1: fx.Int64,
        f2: fx.Int64,
        f3: fx.Int64,
        counter: fx.Tensor,
        i32_bs: fx.Int32,
        i32_gamma: fx.Int32,
        i32_step: fx.Int32,
        i32_rank: fx.Int32,
        i32_inc_offset: fx.Int32,
        i32_anc_stride: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_wg_val,
            arg_wg_idx,
            arg_out,
            arg_verify,
            arg_anchor,
            arg_offset,
            p0,
            p1,
            p2,
            p3,
            f0,
            f1,
            f2,
            f3,
            counter,
            i32_bs,
            i32_gamma,
            i32_step,
            i32_rank,
            i32_inc_offset,
            i32_anc_stride,
        ).launch(grid=(1, 1, 1), block=(NT, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch
