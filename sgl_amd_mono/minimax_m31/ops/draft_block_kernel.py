# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/activation/swiglu_oai_mxfp8_i3072/kernel_partitioned.py
#   amd_kernels/gemm/mxfp8_decode_prequant/kernel.py
#   amd_kernels/norm/allreduce_gemma_bf16_mxfp8_h6144/common.py
#   amd_kernels/norm/allreduce_gemma_bf16_mxfp8_h6144/kernel.py
"""The draft block: gate/up projection, SwiGLU, and the reduction with its norm."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from .add_rmsnorm_kernel import _swiglu_bf16_chain, _swiglu_code_off, _swiglu_fp32
from .compiled import PRELOAD_HINTS
from .device import (
    H,
    _block_sum,
    _code_off,
    _codes,
    _e8m0,
    _gptr,
    _pack8,
    _raw,
    _scale_off,
    _set_fp16_ovfl,
    bf16x8,
    max_dpp,
    maxnum,
    minnum,
    pk_bf16,
    rsqrt_rn,
    seq_sum_sq,
    swap_xor1,
    wave_sum_lane63,
    xcd_grid,
    xcd_row,
)
from .mxfp8_gemm_kernel import _addr, _mfma, _pin_accumulators
from .peer_kernel import _flag_store, load_ptrs, sel4, sum4, unrotate
from .residual_kernel import _spin, arrive, publish, wait_pullers, wait_reduced

SOURCES = kernel_sources(__name__)


# SwiGLU-OAI of a split-layout gate_up row + MXFP8 (1x32, E8M0) quant of the result, FlyDSL (gfx950),
# I = 3072 output columns per row (the M3.1 dense FFN at TP4: gate_up N 6144 = [gate 3072 | up 3072]).
#
# ``form`` (compile time, the caller's numerics; never chosen by row count):
#   ``bf16_chain``: the aten chain of ``SiluAndMulWithClamp.forward_native`` (each op in fp32, rounded to
#   bf16): g = min(gate, limit); u = clamp(up, -limit, limit); t1 = bf(alpha * g); t2 = bf(1 / (1 + exp(-t1)));
#   t3 = bf(g * t2); t4 = bf(u + beta); act = bf(t3 * t4)  (the DSpark draft).
#   ``fp32``: ``swiglu_oai_split``'s form: act = bf((g * (1 / (1 + exp(-alpha * g)))) * (u + beta)), fp32
#   throughout, one rounding (the target's dense layers 0-2).
# The quant then reads the bf16 ``act`` exactly as the Triton MXFP8 quantizer (``_mxfp8_quantize_kernel``)
# does: amax over 32 columns, scale byte ``clamp(ceil(log2(amax / 448)) + 127, 0, 254)``, codes by
# ``v_cvt_scalef32_pk_fp8_f32`` of ``act * 2^(127 - byte)`` with MODE.fp16_ovfl. Codes row-major [m, I] or in the
# decode GEMM's (16, 16) layout; scales in AITER's shuffled layout.
#
# One or six independent workgroups cover a row.
# Thread t owns eight columns; each 32-column MX group stays within four adjacent lanes.
# The XCD mapping deals out pieces; the activation and quantization order is unchanged.

I = 3072  # output columns per row
FORMS = ("bf16_chain", "fp32")


def compile_swiglu_oai_mxfp8(form: str, shuffled: bool, partitioned: bool):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert form in FORMS, form
    pieces = 6 if partitioned else 1
    threads = I // 8 // pieces
    name = (
        f"swiglu_oai_p{pieces}_{form}_mxfp8_{'tiled' if shuffled else 'rowmajor'}_i{I}"
    )

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        i32_sx: fx.Int32,  # gate_up row stride (elements)
        arg_x: fx.Int64,  # [m, 2I] bf16
        arg_q: fx.Int64,  # codes e4m3
        arg_s: fx.Int64,  # scales u8, AITER layout
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_alpha: fx.Int32,  # fp32 bits
        i32_beta: fx.Int32,
        i32_limit: fx.Int32,
    ):
        _set_fp16_ovfl()
        tx = fx.thread_idx.x
        item, live = xcd_row(fx.block_idx.x, i32_m * pieces)
        row = item // pieces
        tx = tx + (item % pieces) * threads
        if live:
            xr = bo.create_buffer_resource_from_addr(
                arg_x + fx.Int64(row) * fx.Int64(i32_sx * 2), num_records_bytes=4 * I
            )
            qr = bo.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=i64_q_bytes
            )
            sr = bo.create_buffer_resource_from_addr(
                arg_s, num_records_bytes=i64_s_bytes
            )
            gv = bf16x8(Vec(bo.buffer_load(xr, tx * 4, vec_width=4, dtype=fx.Int32)))
            uv = bf16x8(
                Vec(bo.buffer_load(xr, I // 2 + tx * 4, vec_width=4, dtype=fx.Int32))
            )
            alpha = i32_alpha.bitcast(fx.Float32)
            beta = i32_beta.bitcast(fx.Float32)
            limit = i32_limit.bitcast(fx.Float32)
            if const_expr(form == "bf16_chain"):
                y = _swiglu_bf16_chain(gv, uv, alpha, beta, limit)
            else:
                y = _swiglu_fp32(gv, uv, alpha, beta, limit)
            sb, rescale = _e8m0(y)
            codes = _codes(y, rescale)
            if const_expr(shuffled):
                recv = swap_xor1(codes)
                piece = Vec.from_elements(
                    [codes[0], codes[1], recv[0], recv[1]], fx.Int32
                )
                bo.buffer_store(
                    piece, qr, _swiglu_code_off(row, tx // 2) // 4, mask=(tx % 2) == 0
                )
            else:
                bo.buffer_store(
                    Vec.from_elements(codes, fx.Int32), qr, row * (I // 4) + tx * 2
                )
            if (tx % 4) == 0:
                bo.buffer_store(
                    fx.Int32(sb.to(fx.Int32)).to(fx.Int8),
                    sr,
                    _scale_off(row, tx // 4, I // 256),
                    offset_is_bytes=True,
                )

    @flyc.jit
    def launch(
        arg_x: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
        i32_alpha: fx.Int32,
        i32_beta: fx.Int32,
        i32_limit: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_m,
            i32_sx,
            arg_x,
            arg_q,
            arg_s,
            i64_q_bytes,
            i64_s_bytes,
            i32_alpha,
            i32_beta,
            i32_limit,
        ).launch(
            grid=(fx.Int64(xcd_grid(i32_m * pieces)), 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


# DSpark gate/up projection and SwiGLU for one to eight live rows.
#
# Each workgroup computes a pair of 16-column tiles. Two waves cover disjoint
# halves of K, add in FP32 and round to BF16 before the draft activation.
# Input rows come from the preceding MXFP8 norm in a single padded tile.


def compile_mxfp8_gateup_swiglu_bf16():
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    N, K = 6144, 6144
    NI, KW = 2, 2  # paired projections, two K waves
    SW = K // (128 * KW)
    SCB = K // 256
    LOOKAHEAD = 7
    RED_SLOT = 64 * NI * 16
    LDS_BYTES = KW * RED_SLOT

    @fx.struct
    class Shared:
        red: fx.Array[fx.Uint8, LDS_BYTES, 16]

    name = f"m31_draft_gate_up_mxfp8_kw{KW}_la{LOOKAHEAD}"

    @flyc.kernel(name=name, known_block_size=[64 * KW, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        a_scale_bytes: fx.Int32,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_as: fx.Int64,
        arg_a: fx.Int64,
        arg_out: fx.Int64,
        i32_alpha: fx.Int32,
        i32_beta: fx.Int32,
        i32_limit: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        l16, q16 = lane % 16, lane // 16
        lane_off = q16 * 256 + l16 * 16
        k_base = wave * (SW * 2048)
        a_rsrc = bo.create_buffer_resource_from_addr(arg_a, num_records_bytes=16 * K)
        w_rsrc = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=N * K)
        as_rsrc = bo.create_buffer_resource_from_addr(
            arg_as, num_records_bytes=a_scale_bytes
        )
        ws_rsrc = bo.create_buffer_resource_from_addr(
            arg_ws, num_records_bytes=(N // 32) * SCB * 256
        )
        out_rsrc = bo.create_buffer_resource_from_addr(
            arg_out, num_records_bytes=i32_m * ((N // 2) * 2)
        )

        # Each 128-K step reads two 16-byte vectors per lane and operand.
        # Adjacent steps share a scale word. The shifted bytes are selected
        # by the scaled matrix instruction's K parity.
        n16 = [bx, bx + N // 32]
        a_dw = (k_base + lane_off) // 4
        w_dw = [a_dw + n16[i] * (16 * K // 4) for i in range_constexpr(NI)]
        scale_lane = wave * (SW // 2 * 64) + lane
        ws_dw = [n16[i] // 2 * SCB * 64 + scale_lane for i in range_constexpr(NI)]
        shifts = [n16[i] % 2 * 8 for i in range_constexpr(NI)]

        def load_pair(rsrc, dw, step, weight):
            kw = dict(vec_width=4, dtype=fx.Int32)
            if const_expr(weight):
                kw["cache_modifier"] = 2  # read each weight once
            return _pack8(
                bo.buffer_load(rsrc, dw, soffset_bytes=step * 2048, **kw),
                bo.buffer_load(rsrc, dw, soffset_bytes=step * 2048 + 1024, **kw),
            )

        def scale(rsrc, dw, step):
            v = bo.buffer_load(
                rsrc, dw, vec_width=1, dtype=fx.Int32, soffset_bytes=step // 2 * 256
            )
            return fx.Int32(v)

        def weights(step):
            values = [
                load_pair(w_rsrc, w_dw[i], step, True) for i in range_constexpr(NI)
            ]
            if const_expr(step % 2 == 0):
                sw = [
                    scale(ws_rsrc, ws_dw[i], step).shrui(shifts[i])
                    for i in range_constexpr(NI)
                ]
                return values, (sw, scale(as_rsrc, scale_lane, step))
            return values, None

        acc = [None] * NI
        wq = [None] * SW
        aq = [None] * SW
        for step in range_constexpr(LOOKAHEAD):
            wq[step] = weights(step)
        for step in range_constexpr(LOOKAHEAD):
            aq[step] = load_pair(a_rsrc, a_dw, step, False)
        sw = sa = None
        for step in range_constexpr(SW):
            if const_expr(step + LOOKAHEAD < SW):
                wq[step + LOOKAHEAD] = weights(step + LOOKAHEAD)
                aq[step + LOOKAHEAD] = load_pair(a_rsrc, a_dw, step + LOOKAHEAD, False)
            w, sc = wq[step]
            if const_expr(step % 2 == 0):
                sw, sa = sc
            for i in range_constexpr(NI):
                acc[i] = _mfma(w[i], aq[step], acc[i], sw[i], sa, 0, 0, step % 2)
            wq[step] = aq[step] = None

        # Keep GEMM's BF16 materialization before the model's activation.
        flat = _pin_accumulators(acc)
        lds_base = fx.Int32(fx.ptrtoint(smem.red.ptr))

        def lds_ptr(i, w):
            off = w * RED_SLOT + i * 1024
            return llvm.inttoptr(
                ir.Type.parse("!llvm.ptr<3>"),
                _raw(fx.Int64(lds_base + off + lane * 16)),
            )

        for i in range_constexpr(NI):
            llvm.StoreOp(
                _raw(Vec(flat[i]).bitcast(fx.Int32)), lds_ptr(i, wave), alignment=16
            )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if wave == 0:
            vals = []
            for i in range_constexpr(2):
                v = Vec(flat[i])
                for w in range_constexpr(1, KW):
                    v = v + Vec(
                        llvm.load(T.vec(4, T.i32), lds_ptr(i, w), alignment=16)
                    ).bitcast(fx.Float32)
                vals.append(v.to(fx.BFloat16).to(fx.Float32))
            gate, up = vals
            alpha, beta, limit = (
                i32_alpha.bitcast(fx.Float32),
                i32_beta.bitcast(fx.Float32),
                i32_limit.bitcast(fx.Float32),
            )

            def bf(v):
                return v.to(fx.BFloat16).to(fx.Float32)

            ys = []
            for e in range_constexpr(4):
                gv = fx.Float32(gate[e]).minimumf(limit)
                uv = fx.Float32(up[e]).maximumf(-limit).minimumf(limit)
                ag = bf(alpha * gv)
                sig = bf(fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp(-ag)))
                ys.append(bf(bf(gv * sig) * bf(uv + beta)))
            row = l16
            col = bx * 16 + q16 * 4
            packed = Vec.from_elements(ys, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
            bo.buffer_store(
                packed, out_rsrc, (row * (N // 2) + col) // 2, mask=row < i32_m
            )

    @flyc.jit
    def launch(
        A: fx.Tensor,
        W: fx.Tensor,
        OUT: fx.Tensor,
        A_scale: fx.Tensor,
        W_scale: fx.Tensor,
        i32_m: fx.Int32,
        a_scale_bytes: fx.Int32,
        i32_alpha: fx.Int32,
        i32_beta: fx.Int32,
        i32_limit: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_m, a_scale_bytes, _addr(W), _addr(W_scale), _addr(A_scale), _addr(A),
            _addr(OUT), i32_alpha, i32_beta, i32_limit,
        ).launch(grid=(N // 32, 1, 1), block=(64 * KW, 1, 1), stream=stream)  # fmt: skip

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


# Bf16 reduction arithmetic and per-batch epoch handshakes.
#
# ARR(row,rank) means that rank's previous read is done and its new input is
# ready. RED(row) means the owner has published the reduced batch. Epochs live
# on device and advance in graph replays. Every flag uses a separate 128-byte
# line. Payload sums use fp32 with AITER's flush-to-zero, then round to bf16.

WORLD = 4
SYS = 0x11  # sc0 | sc1: system-coherent loads, write-through stores
MAX_ROWS = 2048
MAX_Q = MAX_ROWS // WORLD
LINE = 32  # flag words per row: each row's flags in their own 128-byte line
ARR = 0  # flag word b * LINE + s
RED = MAX_ROWS * LINE  # flag word RED + b * LINE
FLAG_BYTES = 2 * MAX_ROWS * LINE * 4
RED_OFF = FLAG_BYTES
P1_OFF = RED_OFF + MAX_Q * H * 2
P1_ROWB = 6656  # 6144 B int8 codes + 384 B bf16 scales + 128 B pad
ONESHOT_ROWS = 8
ONESHOT_WFLAG_OFF = P1_OFF + MAX_ROWS * P1_ROWB
ONESHOT_WFLAG_BYTES = (ONESHOT_ROWS * WORLD * 128 + 4095) // 4096 * 4096
BUF_BYTES = ONESHOT_WFLAG_OFF + ONESHOT_WFLAG_BYTES


def _flag_read(addr):
    """An atomic add of 0 at system scope (a spin on it is never hoisted)."""
    return fx.Int32(
        llvm.AtomicRMWOp(
            llvm.AtomicBinOp.add,
            _gptr(addr).llvm_ptr,
            fx.Int32(0).ir_value(),
            llvm.AtomicOrdering.monotonic,
            syncscope="",
            alignment=4,
        ).result
    )


# Phase-1 INT8-block32 BF16-scale wire codec for 12-wave Bf16ArNormComm (H=6144).
#
# 12 physical waves (tx = 0..767, lane = tx % 64, vwave = tx // 64) encode/decode an entire
# 6144-wide row in a single pass with zero LDS, using hardware `_rocdl.rcp` and 6,528 B/row
# (47% less Phase-1 xGMI traffic than 12,288 B BF16).

Q_DW = H // 4  # 1536 dwords = 6144 B int8 codes
MAGIC_RNE = 12582912.0  # 1.5 * 2^23
BIAS_I8 = 8388736.0  # 2^23 + 128.0
SIGN_XOR = -2139062144  # 0x80808080
TINY_F32 = 1.17549435e-38


@flyc.jit
def _group_amax(vals):
    a = fx.math.absf(vals[0])
    for i in range_constexpr(1, 8):
        a = maxnum(a, fx.math.absf(vals[i]))
    a = max_dpp(a, 0xB1)
    a = max_dpp(a, 0x4E)
    return a


@flyc.jit
def p1_int8_store(bf16_pack, base, tid, mask):
    """Encode 8 local bf16 values per thread -> 6144B int8 codes + 384B bf16 scales at base."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    lane, vwave = tid % 64, tid // 64
    vals = bf16x8(bf16_pack)
    amax = _group_amax(vals)
    s_raw = amax * fx.Float32(1.0 / 126.5)
    s16 = pk_bf16(s_raw, fx.Float32(0.0)) & 0xFFFF
    scale = (s16 << 16).bitcast(fx.Float32)
    nz = scale > fx.Float32(TINY_F32)
    rcp_s = fx.Float32(
        _rocdl.rcp(T.f32, fx.as_ir_value(maxnum(scale, fx.Float32(TINY_F32))))
    )
    inv_scale = nz.select(rcp_s, fx.Float32(0.0))
    bs = []
    for i in range_constexpr(8):
        clamped = minnum(
            maxnum(vals[i] * inv_scale, fx.Float32(-127.0)), fx.Float32(127.0)
        )
        bs.append((clamped + fx.Float32(MAGIC_RNE)).bitcast(fx.Int32) & 0xFF)
    q0 = bs[0] | (bs[1] << 8) | (bs[2] << 16) | (bs[3] << 24)
    q1 = bs[4] | (bs[5] << 8) | (bs[6] << 16) | (bs[7] << 24)
    rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=P1_ROWB)
    bo.buffer_store(
        Vec.from_elements([q0, q1], fx.Int32),
        rs,
        tid * 2,
        mask=mask,
        cache_modifier=SYS,
    )
    l8 = lane & 7
    s_lo = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8) * 4, s16))
    s_hi = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (l8 * 8 + 4) * 4, s16))
    s_dw = (s_lo & 0xFFFF) | (s_hi << 16)
    bo.buffer_store(
        s_dw, rs, Q_DW + vwave * 8 + lane, mask=mask & (lane < 8), cache_modifier=SYS
    )


@flyc.jit
def p1_int8_fetch(base, tid, mask):
    """Fetch 1 peer's Phase-1 INT8-b32 slot -> (q0, q1, sdw)."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    lane, vwave = tid % 64, tid // 64
    rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=P1_ROWB)
    qv = Vec(
        bo.buffer_load(
            rs, tid * 2, vec_width=2, dtype=fx.Int32, mask=mask, cache_modifier=SYS
        )
    )
    sdw = fx.Int32(
        bo.buffer_load(
            rs,
            Q_DW + vwave * 8 + lane,
            vec_width=1,
            dtype=fx.Int32,
            mask=mask & (lane < 8),
            cache_modifier=SYS,
        )
    )
    return fx.Int32(qv[0]), fx.Int32(qv[1]), sdw


@flyc.jit
def _finish(data, tid):
    lane = tid % 64
    q0, q1, sdw = data
    w = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (lane // 8) * 4, sdw))
    s16 = (((lane // 4) & 1) == 0).select(w & 0xFFFF, (w >> 16) & 0xFFFF)
    scale = (s16 << 16).bitcast(fx.Float32)
    u0 = q0 ^ fx.Int32(SIGN_XOR)
    u1 = q1 ^ fx.Int32(SIGN_XOR)
    out = []
    for u in (u0, u1):
        for i in range_constexpr(4):
            b = (u >> (8 * i)) & 0xFF
            kf = (fx.Int32(0x4B000000) | b).bitcast(fx.Float32) - fx.Float32(BIAS_I8)
            out.append(kf * scale)
    return out


@flyc.jit
def sum4_int8_to_f32(local_pack, peers_data, tid, rot):
    """Sum local BF16 pack + 3 rotated INT8-b32 peers in canonical FP32 order -> list[8] FP32."""
    loc = bf16x8(local_pack)
    p0 = _finish(peers_data[0], tid)
    p1 = _finish(peers_data[1], tid)
    p2 = _finish(peers_data[2], tid)
    c0 = [
        (rot == 0).select(p0[i], (rot == 1).select(p2[i], p1[i]))
        for i in range_constexpr(8)
    ]
    c1 = [
        (rot == 0).select(p1[i], (rot == 1).select(p0[i], p2[i]))
        for i in range_constexpr(8)
    ]
    c2 = [
        (rot == 0).select(p2[i], (rot == 1).select(p1[i], p0[i]))
        for i in range_constexpr(8)
    ]
    return [((loc[i] + c0[i]) + c1[i]) + c2[i] for i in range_constexpr(8)]


# Registered-input, batched two-stage bf16 all-reduce with the 12-wave norm and bf16-row quant rule.
#
# Owners reduce their whole rows in rank order and publish a batch; peers pull it; then the norm and optional quant. The
# ``owner`` form publishes the 6144 code + 192 scale bytes of a row (bf16 out: the bf16 row) instead of the reduced
# bf16 row: about half the gather bytes.

NW = H // 8 // 64  # 12 waves of 8 columns per lane (the plain norm's layout)


def compile_allreduce_gemma_bf16_mxfp8(
    rpw: int,
    shuffled: bool,
    quantized: bool,
    owner: bool = False,
    use_int8_p1: bool = False,
):
    """``owner``: each chunk's owner runs the add + norm (+ quant) on its rows and
    publishes the result (MXFP8 codes + scale bytes, or bf16); peers copy it. The
    residual output is then written for the owned rows only (reduce-scatter form)."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    R = rpw
    name = (
        f"allreduce_gemma_bf16_{'mxfp8' if quantized else 'out'}_{'tiled' if shuffled else 'rowmajor'}_h6144_r{R}"
        + ("_owner" if owner else "")
        + ("_p1i8" if use_int8_p1 else "")
        + "_sc1"
    )

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 16]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        i32_me: fx.Int32,
        arg_xs: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_cnt: fx.Int64,
        i32_sr: fx.Int32,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_res: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_eps: fx.Int32,
    ):
        _set_fp16_ovfl()
        tx, b = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        q = (i32_m + 3) // 4
        qg = (q + R - 1) // R
        qp = (qg + 7) // 8 * 8
        grp = b // qp
        jg, inq = xcd_row(b % qp, qg)
        c = (i32_me + grp) % WORLD
        j0 = jg * R
        row0 = c * q + j0
        live = inq & (row0 < i32_m)
        if live:
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            bs = (arg_b0, arg_b1, arg_b2, arg_b3)
            mine = sel4(i32_me, *bs)
            reducer = grp == 0
            puller = grp != 0
            cr = bo.create_buffer_resource_from_addr(
                arg_cnt, num_records_bytes=MAX_ROWS * 4
            )
            e = (
                fx.Int32(
                    bo.buffer_load(
                        cr, row0, vec_width=1, dtype=fx.Int32, cache_modifier=0x10
                    )
                )
                + 1
            )
            xs = load_ptrs(arg_xs)
            nb = H * 2
            off = tx * 4

            def read_row(base, cm, ok):
                rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=nb)
                return Vec(
                    bo.buffer_load(
                        rs, off, vec_width=4, dtype=fx.Int32, mask=ok, cache_modifier=cm
                    )
                )

            if const_expr(use_int8_p1):
                if puller:
                    if const_expr(R <= 2):
                        for ri in range_constexpr(R):
                            row = row0 + ri
                            ok = (j0 + ri < q) & (row < i32_m)
                            own_p = read_row(
                                sel4(i32_me, *xs) + fx.Int64(row) * nb, 0, ok
                            )
                            p1_int8_store(
                                own_p, mine + P1_OFF + fx.Int64(row) * P1_ROWB, tx, ok
                            )
                    else:
                        for ri in range(fx.Int32(0), fx.Int32(R), fx.Int32(1)):
                            row = row0 + ri
                            ok = (j0 + ri < q) & (row < i32_m)
                            own_p = read_row(
                                sel4(i32_me, *xs) + fx.Int64(row) * nb, 0, ok
                            )
                            p1_int8_store(
                                own_p, mine + P1_OFF + fx.Int64(row) * P1_ROWB, tx, ok
                            )
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.gpu.barrier()
            arrive(*bs, c, i32_me, row0, e, puller)
            wait_pullers(mine, i32_me, row0, e, reducer, _flag_read)
            rot = wave % 3

            def load_rw(row, ok=None):
                """This lane's 8 residual and 8 norm-weight values of ``row``."""
                rr = bo.create_buffer_resource_from_addr(
                    arg_r + fx.Int64(row) * fx.Int64(i32_sr * 2), num_records_bytes=nb
                )
                wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=nb)
                rv = Vec(bo.buffer_load(rr, off, vec_width=4, dtype=fx.Int32, mask=ok))
                wv = Vec(bo.buffer_load(wr, off, vec_width=4, dtype=fx.Int32, mask=ok))
                return rv, wv

            def tail(xv, row, stage, part, rw=None):
                """add + norm (+ quant) of one row from its 8 reduced fp32 per lane; stores
                the local outputs and, if ``stage``, the published copy for the peers.
                ``rw``: the residual / weight packs, if already loaded."""
                resr = bo.create_buffer_resource_from_addr(
                    arg_res + fx.Int64(row) * nb, num_records_bytes=nb
                )
                rvp, wvp = load_rw(row) if rw is None else rw
                rv, wv = bf16x8(rvp), bf16x8(wvp)
                s = [xv[i] + rv[i] for i in range_constexpr(8)]
                res = [pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(4)]
                bo.buffer_store(Vec.from_elements(res, fx.Int32), resr, off)
                acc = wave_sum_lane63(seq_sum_sq(s))
                if lane == 63:
                    part[wave] = acc
                fx.gpu.barrier()
                rstd = rsqrt_rn(
                    _block_sum([part[i] for i in range_constexpr(NW)]),
                    i32_eps.bitcast(fx.Float32),
                )
                y = [
                    (s[i] * rstd) * (wv[i] + fx.Float32(1.0))
                    for i in range_constexpr(8)
                ]
                ypack = Vec.from_elements(
                    [pk_bf16(y[2 * i], y[2 * i + 1]) for i in range_constexpr(4)],
                    fx.Int32,
                )
                if const_expr(quantized):
                    # the standalone quantizer reads the bf16-rounded normed value
                    sb, rescale = _e8m0(bf16x8(ypack))
                    codes = _codes(bf16x8(ypack), rescale)  # 2 dwords, column order
                    sbyte = fx.Int32(sb.to(fx.Int32))
                    store_q(codes, row)
                    if (tx % 4) == 0:
                        store_s(sbyte, row, tx // 4)
                    if const_expr(stage is not None):
                        # published row: 6144 code bytes, then 192 scale bytes
                        bo.buffer_store(
                            Vec.from_elements(codes, fx.Int32),
                            stage,
                            tx * 2,
                            cache_modifier=SYS,
                        )
                        if (tx % 4) == 0:
                            bo.buffer_store(
                                sbyte.to(fx.Int8),
                                stage,
                                H + tx // 4,
                                offset_is_bytes=True,
                                cache_modifier=SYS,
                            )
                else:
                    qr = bo.create_buffer_resource_from_addr(
                        arg_q, num_records_bytes=i64_q_bytes
                    )
                    bo.buffer_store(ypack, qr, row * (H // 2) + off)
                    if const_expr(stage is not None):
                        bo.buffer_store(ypack, stage, off, cache_modifier=SYS)

            def store_q(codes, row):
                qr = bo.create_buffer_resource_from_addr(
                    arg_q, num_records_bytes=i64_q_bytes
                )
                if const_expr(shuffled):
                    # (16, 16) layout: even lanes store their piece's low 8 B plus
                    # the odd lane's high 8 B as one 16 B store; odd lanes idle
                    recv = swap_xor1(codes)
                    piece = Vec.from_elements(
                        [codes[0], codes[1], recv[0], recv[1]], fx.Int32
                    )
                    bo.buffer_store(
                        piece, qr, _code_off(row, tx // 2) // 4, mask=(tx % 2) == 0
                    )
                else:
                    bo.buffer_store(
                        Vec.from_elements(codes, fx.Int32),
                        qr,
                        (row * (H // 4)) + tx * 2,
                    )

            def store_s(sbyte, row, g):
                sr = bo.create_buffer_resource_from_addr(
                    arg_s, num_records_bytes=i64_s_bytes
                )
                bo.buffer_store(
                    sbyte.to(fx.Int8), sr, _scale_off(row, g), offset_is_bytes=True
                )

            def staged(owner_base, j):
                return bo.create_buffer_resource_from_addr(
                    owner_base + RED_OFF + fx.Int64(j) * nb, num_records_bytes=nb
                )

            def _norm_stage(xv, row, stage, part, rw):
                rvp, wvp = rw
                rv, wv = bf16x8(rvp), bf16x8(wvp)
                s = [xv[i] + rv[i] for i in range_constexpr(8)]
                res_v = Vec.from_elements(
                    [pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(4)],
                    fx.Int32,
                )
                acc = wave_sum_lane63(seq_sum_sq(s))
                if lane == 63:
                    part[wave] = acc
                fx.gpu.barrier()
                rstd = rsqrt_rn(
                    _block_sum([part[i] for i in range_constexpr(NW)]),
                    i32_eps.bitcast(fx.Float32),
                )
                y = [
                    (s[i] * rstd) * (wv[i] + fx.Float32(1.0))
                    for i in range_constexpr(8)
                ]
                ypack = Vec.from_elements(
                    [pk_bf16(y[2 * i], y[2 * i + 1]) for i in range_constexpr(4)],
                    fx.Int32,
                )
                if const_expr(quantized):
                    sb, rescale = _e8m0(bf16x8(ypack))
                    codes = _codes(bf16x8(ypack), rescale)
                    sbyte = fx.Int32(sb.to(fx.Int32))
                    bo.buffer_store(
                        Vec.from_elements(codes, fx.Int32),
                        stage,
                        tx * 2,
                        cache_modifier=SYS,
                    )
                    if (tx % 4) == 0:
                        bo.buffer_store(
                            sbyte.to(fx.Int8),
                            stage,
                            H + tx // 4,
                            offset_is_bytes=True,
                            cache_modifier=SYS,
                        )
                    return res_v, codes, sbyte
                bo.buffer_store(ypack, stage, off, cache_modifier=SYS)
                return res_v, ypack, fx.Int32(0)

            if const_expr(owner):
                if reducer:
                    if const_expr(R <= 2):
                        saved = []
                        for ri in range_constexpr(R):
                            row = row0 + ri
                            ok = (j0 + ri < q) & (row < i32_m)
                            if const_expr(use_int8_p1):
                                peer_i8 = [
                                    p1_int8_fetch(
                                        sel4((i32_me + 1 + (t + rot) % 3) % 4, *bs)
                                        + P1_OFF
                                        + fx.Int64(row) * P1_ROWB,
                                        tx,
                                        ok,
                                    )
                                    for t in range_constexpr(3)
                                ]
                                own = read_row(
                                    sel4(i32_me, *xs) + fx.Int64(row) * nb, 0, ok
                                )
                                rw = load_rw(row, ok)
                                xv_f32 = sum4_int8_to_f32(own, peer_i8, tx, rot)
                            else:
                                peer = [
                                    read_row(
                                        sel4((i32_me + 1 + (t + rot) % 3) % 4, *xs)
                                        + fx.Int64(row) * nb,
                                        SYS,
                                        ok,
                                    )
                                    for t in range_constexpr(3)
                                ]
                                own = read_row(
                                    sel4(i32_me, *xs) + fx.Int64(row) * nb, 0, ok
                                )
                                rw = load_rw(row, ok)
                                xv_f32 = bf16x8(sum4([own] + unrotate(rot, peer)))
                            res_v, out_v, sb_v = _norm_stage(
                                xv_f32, row, staged(mine, j0 + ri), part, rw
                            )
                            saved.append((row, ok, res_v, out_v, sb_v))
                            if const_expr(ri + 1 < R):
                                fx.gpu.barrier()
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        fx.gpu.barrier()
                        publish(*bs, i32_me, row0, e, reducer, RED)
                        for row, ok, res_v, out_v, sb_v in saved:
                            if ok:
                                resr = bo.create_buffer_resource_from_addr(
                                    arg_res + fx.Int64(row) * nb, num_records_bytes=nb
                                )
                                bo.buffer_store(res_v, resr, off)
                                if const_expr(quantized):
                                    store_q(out_v, row)
                                    if (tx % 4) == 0:
                                        store_s(sb_v, row, tx // 4)
                                else:
                                    qr = bo.create_buffer_resource_from_addr(
                                        arg_q, num_records_bytes=i64_q_bytes
                                    )
                                    bo.buffer_store(out_v, qr, row * (H // 2) + off)
                    else:
                        for ri in range(fx.Int32(0), fx.Int32(R), fx.Int32(1)):
                            row = row0 + ri
                            ok = (j0 + ri < q) & (row < i32_m)
                            if const_expr(use_int8_p1):
                                peer_i8 = [
                                    p1_int8_fetch(
                                        sel4((i32_me + 1 + (t + rot) % 3) % 4, *bs)
                                        + P1_OFF
                                        + fx.Int64(row) * P1_ROWB,
                                        tx,
                                        ok,
                                    )
                                    for t in range_constexpr(3)
                                ]
                                own = read_row(
                                    sel4(i32_me, *xs) + fx.Int64(row) * nb, 0, ok
                                )
                                rw = load_rw(row, ok)
                                xv_f32 = sum4_int8_to_f32(own, peer_i8, tx, rot)
                            else:
                                peer = [
                                    read_row(
                                        sel4((i32_me + 1 + (t + rot) % 3) % 4, *xs)
                                        + fx.Int64(row) * nb,
                                        SYS,
                                        ok,
                                    )
                                    for t in range_constexpr(3)
                                ]
                                own = read_row(
                                    sel4(i32_me, *xs) + fx.Int64(row) * nb, 0, ok
                                )
                                rw = load_rw(row, ok)
                                xv_f32 = bf16x8(sum4([own] + unrotate(rot, peer)))
                            if ok:
                                tail(xv_f32, row, staged(mine, j0 + ri), part, rw)
                            fx.rocdl.s_waitcnt(lgkmcnt=0)
                            fx.gpu.barrier()
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        fx.gpu.barrier()
                        publish(*bs, i32_me, row0, e, reducer, RED)
                if puller:
                    wait_reduced(mine, row0, e, RED, _flag_read)
                    for ri in range(fx.Int32(0), fx.Int32(R), fx.Int32(1)):
                        row = row0 + ri
                        ok = (j0 + ri < q) & (row < i32_m)
                        if ok:
                            src = staged(sel4(c, *bs), j0 + ri)
                            if const_expr(quantized):
                                cv = Vec(
                                    bo.buffer_load(
                                        src,
                                        tx * 2,
                                        vec_width=2,
                                        dtype=fx.Int32,
                                        cache_modifier=SYS,
                                    )
                                )
                                store_q([fx.Int32(cv[0]), fx.Int32(cv[1])], row)
                                if tx < H // 128:
                                    # lane l copies the scale bytes of groups 4l .. 4l + 3
                                    sw = fx.Int32(
                                        bo.buffer_load(
                                            src,
                                            H // 4 + tx,
                                            vec_width=1,
                                            dtype=fx.Int32,
                                            cache_modifier=SYS,
                                        )
                                    )
                                    for k in range_constexpr(4):
                                        store_s((sw >> (8 * k)) & 0xFF, row, tx * 4 + k)
                            else:
                                v = Vec(
                                    bo.buffer_load(
                                        src,
                                        off,
                                        vec_width=4,
                                        dtype=fx.Int32,
                                        cache_modifier=SYS,
                                    )
                                )
                                qr = bo.create_buffer_resource_from_addr(
                                    arg_q, num_records_bytes=i64_q_bytes
                                )
                                bo.buffer_store(v, qr, row * (H // 2) + off)
            else:
                if reducer:
                    for ri in range(fx.Int32(0), fx.Int32(R), fx.Int32(1)):
                        row = row0 + ri
                        ok = (j0 + ri < q) & (row < i32_m)
                        if const_expr(use_int8_p1):
                            peer_i8 = [
                                p1_int8_fetch(
                                    sel4((i32_me + 1 + (t + rot) % 3) % 4, *bs)
                                    + P1_OFF
                                    + fx.Int64(row) * P1_ROWB,
                                    tx,
                                    ok,
                                )
                                for t in range_constexpr(3)
                            ]
                            own = read_row(
                                sel4(i32_me, *xs) + fx.Int64(row) * nb, 0, ok
                            )
                            xv_f32 = sum4_int8_to_f32(own, peer_i8, tx, rot)
                            red = Vec.from_elements(
                                [
                                    pk_bf16(xv_f32[2 * i], xv_f32[2 * i + 1])
                                    for i in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                        else:
                            peer = [
                                read_row(
                                    sel4((i32_me + 1 + (t + rot) % 3) % 4, *xs)
                                    + fx.Int64(row) * nb,
                                    SYS,
                                    ok,
                                )
                                for t in range_constexpr(3)
                            ]
                            own = read_row(
                                sel4(i32_me, *xs) + fx.Int64(row) * nb, 0, ok
                            )
                            red = sum4([own] + unrotate(rot, peer))
                        dest = bo.create_buffer_resource_from_addr(
                            mine + RED_OFF + fx.Int64(j0 + ri) * nb,
                            num_records_bytes=nb,
                        )
                        bo.buffer_store(red, dest, off, mask=ok, cache_modifier=SYS)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.gpu.barrier()
                    publish(*bs, i32_me, row0, e, reducer, RED)
                if puller:
                    wait_reduced(mine, row0, e, RED, _flag_read)
                for ri in range(fx.Int32(0), fx.Int32(R), fx.Int32(1)):
                    row = row0 + ri
                    ok = (j0 + ri < q) & (row < i32_m)
                    xv_pack = read_row(
                        sel4(c, *bs) + RED_OFF + fx.Int64(j0 + ri) * nb, SYS, ok
                    )
                    if ok:
                        tail(bf16x8(xv_pack), row, None, part)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
            bo.buffer_store(e, cr, row0, mask=tx == 0, cache_modifier=0x10)

    @flyc.jit
    def launch_allreduce_gemma_bf16_mxfp8(
        i32_m: fx.Int32,
        i32_me: fx.Int32,
        arg_xs: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_cnt: fx.Int64,
        i32_sr: fx.Int32,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_res: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_m,
            i32_me,
            arg_xs,
            arg_b0,
            arg_b1,
            arg_b2,
            arg_b3,
            arg_cnt,
            i32_sr,
            arg_r,
            arg_w,
            arg_q,
            arg_s,
            arg_res,
            i64_q_bytes,
            i64_s_bytes,
            i32_eps,
        ).launch(
            grid=(fx.Int64(xcd_grid(((i32_m + 3) // 4 + R - 1) // R) * 4), 1, 1),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    launch_allreduce_gemma_bf16_mxfp8.kernel_name = name
    launch_allreduce_gemma_bf16_mxfp8.compile_hints = PRELOAD_HINTS
    return launch_allreduce_gemma_bf16_mxfp8


# One-stage BF16 all-reduce + Gemma RMSNorm (+ MXFP8 quantization) for 1 to 16 rows, the draft model's decode steps.
#
# Every rank pulls the other three rows and acknowledges them, which removes the second xGMI hop of the reduce-scatter +
# all-gather kernel. Rows are summed in the same cyclic owner order with AITER's flush-to-zero ``sum4``, so the bits are
# the two-stage kernel's.


def compile_allreduce_gemma_bf16_oneshot_pull_ack(shuffled: bool, quantized: bool):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    name = (
        f"allreduce_gemma_bf16_{'mxfp8' if quantized else 'out'}"
        f"_{'tiled' if shuffled else 'rowmajor'}_h6144_oneshot_nw12_pull_ack"
    )

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 16]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        i32_me: fx.Int32,
        arg_xs: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_cnt: fx.Int64,
        i32_sr: fx.Int32,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_res: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_eps: fx.Int32,
    ):
        _set_fp16_ovfl()
        tx, row = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me = i32_me
        smem = fx.SharedAllocator().allocate(Shared).peek()
        part = smem.part.ptr
        bs = (arg_b0, arg_b1, arg_b2, arg_b3)
        mine = sel4(me, *bs)
        cr = bo.create_buffer_resource_from_addr(
            arg_cnt, num_records_bytes=ONESHOT_ROWS * 4
        )
        e = (
            fx.Int32(
                bo.buffer_load(cr, row, vec_width=1, dtype=fx.Int32, is_scalar=True)
            )
            + 1
        )
        xs = load_ptrs(arg_xs)
        nb = H * 2
        off = tx * 4

        # Phase 1: 1 WG-level ready handshake per row (3 remote flags instead of 36),
        # with each (row, src_rank) on its own 128-byte cache line to avoid 3-way atomic contention.
        pl = (me + 1 + tx) % WORLD
        rflag = fx.Int64(ONESHOT_WFLAG_OFF) + fx.Int64(row * WORLD * 128)
        if tx < WORLD - 1:
            _flag_store(sel4(pl, *bs) + rflag + fx.Int64(me * 128), e * 2)
            _spin(mine, mine + rflag + fx.Int64(pl * 128), e * 2, _flag_read)
        fx.gpu.barrier()

        # Phase 2: single-hop pull of 3 peers' x[row] + overlapped local x, residual, weight loads
        def read_row(base, cm):
            rs = bo.create_buffer_resource_from_addr(base, num_records_bytes=nb)
            return Vec(
                bo.buffer_load(rs, off, vec_width=4, dtype=fx.Int32, cache_modifier=cm)
            )

        rot = wave % 3
        peer_rot = [
            read_row(
                sel4((me + 1 + (t + rot) % 3) % WORLD, *xs) + fx.Int64(row) * nb, SYS
            )
            for t in range_constexpr(WORLD - 1)
        ]
        own = read_row(sel4(me, *xs) + fx.Int64(row) * nb, 0)
        rr = bo.create_buffer_resource_from_addr(
            arg_r + fx.Int64(row) * fx.Int64(i32_sr * 2), num_records_bytes=nb
        )
        wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=nb)
        rvp = Vec(bo.buffer_load(rr, off, vec_width=4, dtype=fx.Int32))
        wvp = Vec(bo.buffer_load(wr, off, vec_width=4, dtype=fx.Int32))
        peer = unrotate(rot, peer_rot)

        # Cyclic order matching 2-stage reducer rank c = row // q (bit-exact sum4)
        q = (i32_m + 3) // 4
        d = (row // q - me + WORLD) % WORLD
        allv = [own, peer[0], peer[1], peer[2]]
        ordered = [
            Vec.from_elements(
                [
                    sel4(
                        d,
                        fx.Int32(allv[i % WORLD][n]),
                        fx.Int32(allv[(1 + i) % WORLD][n]),
                        fx.Int32(allv[(2 + i) % WORLD][n]),
                        fx.Int32(allv[(3 + i) % WORLD][n]),
                    )
                    for n in range_constexpr(4)
                ],
                fx.Int32,
            )
            for i in range_constexpr(WORLD)
        ]
        reduced = sum4(ordered)

        if const_expr(not quantized):
            # bf16_out has no quant work after RMSNorm, so fire early ack before residual/norm
            # to hide the ack round-trip behind s + res store + RMSNorm + output store (-0.80 us).
            fx.gpu.barrier()
            fx.rocdl.sched_barrier(0)
            if tx < WORLD - 1:
                _flag_store(sel4(pl, *bs) + rflag + fx.Int64(me * 128), e * 2 + 1)

        xv = bf16x8(reduced)
        rv, wv = bf16x8(rvp), bf16x8(wvp)
        s = [xv[i] + rv[i] for i in range_constexpr(8)]
        resr = bo.create_buffer_resource_from_addr(
            arg_res + fx.Int64(row) * nb, num_records_bytes=nb
        )
        res = [pk_bf16(s[2 * i], s[2 * i + 1]) for i in range_constexpr(4)]
        bo.buffer_store(Vec.from_elements(res, fx.Int32), resr, off)

        acc = wave_sum_lane63(seq_sum_sq(s))
        if lane == 63:
            part[wave] = acc
        fx.gpu.barrier()

        if const_expr(quantized):
            # mxfp8 reuses the existing RMSNorm barrier (zero extra barrier) and overlaps ack
            # with rsqrt + MXFP8 quant + tiled code/scale stores (-0.96 us).
            fx.rocdl.sched_barrier(0)
            if tx < WORLD - 1:
                _flag_store(sel4(pl, *bs) + rflag + fx.Int64(me * 128), e * 2 + 1)

        rstd = rsqrt_rn(
            _block_sum([part[i] for i in range_constexpr(NW)]),
            i32_eps.bitcast(fx.Float32),
        )
        y = [(s[i] * rstd) * (wv[i] + fx.Float32(1.0)) for i in range_constexpr(8)]
        ypack = Vec.from_elements(
            [pk_bf16(y[2 * i], y[2 * i + 1]) for i in range_constexpr(4)], fx.Int32
        )

        if const_expr(quantized):
            # Standalone quantizer reads bf16-rounded normed value (as the batched reduction above does)
            sb, rescale = _e8m0(bf16x8(ypack))
            codes = _codes(bf16x8(ypack), rescale)
            sbyte = fx.Int32(sb.to(fx.Int32))
            qr = bo.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=i64_q_bytes
            )
            if const_expr(shuffled):
                recv = swap_xor1(codes)
                piece = Vec.from_elements(
                    [codes[0], codes[1], recv[0], recv[1]], fx.Int32
                )
                bo.buffer_store(
                    piece, qr, _code_off(row, tx // 2) // 4, mask=(tx % 2) == 0
                )
            else:
                bo.buffer_store(
                    Vec.from_elements(codes, fx.Int32), qr, row * (H // 4) + tx * 2
                )
            if (tx % 4) == 0:
                sr = bo.create_buffer_resource_from_addr(
                    arg_s, num_records_bytes=i64_s_bytes
                )
                bo.buffer_store(
                    sbyte.to(fx.Int8),
                    sr,
                    _scale_off(row, tx // 4),
                    offset_is_bytes=True,
                )
        else:
            qr = bo.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=i64_q_bytes
            )
            bo.buffer_store(ypack, qr, row * (H // 2) + off)

        # Phase 4: confirm all peers finished reading our x[row] before returning (overlapped w/ RMSNorm+quant)
        if tx < WORLD - 1:
            _spin(mine, mine + rflag + fx.Int64(pl * 128), e * 2 + 1, _flag_read)
        bo.buffer_store(e, cr, row, mask=tx == 0)

    @flyc.jit
    def launch_oneshot_pull_ack(
        i32_m: fx.Int32,
        i32_me: fx.Int32,
        arg_xs: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_cnt: fx.Int64,
        i32_sr: fx.Int32,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        arg_res: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_m,
            i32_me,
            arg_xs,
            arg_b0,
            arg_b1,
            arg_b2,
            arg_b3,
            arg_cnt,
            i32_sr,
            arg_r,
            arg_w,
            arg_q,
            arg_s,
            arg_res,
            i64_q_bytes,
            i64_s_bytes,
            i32_eps,
        ).launch(grid=(fx.Int64(i32_m), 1, 1), block=(64 * NW, 1, 1), stream=stream)

    launch_oneshot_pull_ack.kernel_name = name
    launch_oneshot_pull_ack.compile_hints = PRELOAD_HINTS
    return launch_oneshot_pull_ack
