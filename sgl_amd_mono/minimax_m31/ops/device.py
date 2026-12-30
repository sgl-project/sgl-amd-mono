# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/norm/allreduce_gemma_bf16_mxfp8_h6144_ranks2/quant_math.py
#   amd_kernels/gemm/mxfp8_common/mfma_order.py
#   amd_kernels/gemm/mxfp8_common/mxfp8_gemm_4wave.py
# Adapted from the plugin's common/{ops,guard,sync}.py and ROCm/ATOM at
# 97359d6 (MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.).
"""Device primitives every operator builds on: bit casts, lane swaps, rounding, LDS loads, bounded waits
and the shuffled MXFP8 layouts."""

import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

# Where one hidden row of 6144 MXFP8 values lands in AITER's shuffled code and scale layouts.

H = 6144


def _scale_off(m, g, scale_k1=H // 256):
    """Byte of (row m, group g) in AITER's shuffled scale layout [M/32, K/256, KLane 4, NLane 16, KPack 2, MPack 2].
    ``scale_k1`` is the number of 256-column blocks per row."""
    return (
        ((((m // 32) * scale_k1 + g // 8) * 4 + g % 4) * 16 + m % 16) * 2 + (g % 8) // 4
    ) * 2 + (m % 32) // 16


def _code_off(m, p):
    """Byte of (row, 16-column piece) in the (16, 16) code layout."""
    return (m // 16) * (16 * H) + (p // 4) * 1024 + (p % 4) * 256 + (m % 16) * 16


# MFMA issue orders shared by the gfx950 MXFP8 FlyDSL GEMMs (pure Python).


def row_stationary_order(n_a: int, n_b: int) -> list[tuple[int, int]]:
    """(A tile, B tile) issue order of one quadrant, row by row: A tile i stays
    for ``n_b`` consecutive MFMAs while the B tiles serpentine, so adjacent MFMAs
    switch one operand (fewer than the 2x2 zig-zag). Every accumulator still
    takes its K-steps in order, so the output is bitwise the zig-zag order's."""
    cols = list(range(n_b))
    return [(i, j) for i in range(n_a) for j in (cols[::-1] if i % 2 else cols)]


# Device helpers shared by more than one operator family: bit casts, lane swaps, waits and rounding.

HWREG_MODE_FP16_OVFL = 1 | (23 << 6)  # hwreg(HW_REG_MODE, 23, 1)
TINY = 0x00800000  # fp32 tiny, the amax floor
_N_WAVES = 4
F, I = fx.Float32, fx.Int32


def _acc_read(vec4, i):
    """``v_accvgpr_read_b32`` as inline asm: the compiler does not know the inline-asm
    MFMA's latency and would hoist a plain read up to the MFMA that writes the
    accumulator (a stale read: the first two components of a tile came out wrong); a
    side-effecting asm keeps its place in the stream, after enough later MFMAs."""
    el = fx.as_ir_value(Vec(vec4)[i])
    return fx.Float32(
        llvm.inline_asm(
            fx.Float32.ir_type,
            [el],
            "v_accvgpr_read_b32 $0, $1",
            "=v,a",
            has_side_effects=True,
        )
    )


def _amax_bf16(dwords):
    """max |x| over the 2 * len(dwords) bf16 values, as a 16-bit bf16 pattern in an i32."""
    m = None
    for d in dwords:
        a = fx.Int32(d) & fx.Int32(0x7FFF7FFF)
        m = a if m is None else _pk_max_u16(m, a)
    lo, hi = m & fx.Int32(0xFFFF), m >> 16
    return (lo > hi).select(lo, hi)


def _as_f32(i):
    return fx.Int32(i).bitcast(fx.Float32)


def _asm_void(operands, asm_string, constraints, clobbers=""):
    """Side-effecting void inline asm (LLVM sees no memory op -> no waitcnt added)."""
    if clobbers:
        constraints = f"{constraints},{clobbers}"
    llvm.inline_asm(None, operands, asm_string, constraints, has_side_effects=True)


def _bits(x):
    return fx.Float32(x).bitcast(fx.Int32)


def _block_sum(w):
    """Triton's fold of 16 wave sums (lane 0 of xor 8, 4, 2, 1), waves 12-15 = +0."""
    return (((w[0] + w[8]) + w[4]) + ((w[2] + w[10]) + w[6])) + (
        ((w[1] + w[9]) + w[5]) + ((w[3] + w[11]) + w[7])
    )


def _ceildiv(a, b):
    return (a + b - 1) // b


def _codes(y, rescale):
    """8 e4m3 codes of y * rescale as 2 dwords (column order, low byte first)."""
    q = [v * rescale for v in y]
    lo = _cvt_pk_fp8(_cvt_pk_fp8(fx.Int32(0), q[0], q[1], False), q[2], q[3], True)
    hi = _cvt_pk_fp8(_cvt_pk_fp8(fx.Int32(0), q[4], q[5], False), q[6], q[7], True)
    return [lo, hi]


def _cvt_pk_bf16(a, b):
    """Two f32 -> one i32 of two bf16 (RNE), ``a`` in the low half."""
    v2f32 = ir.VectorType.get([2], fx.Float32.ir_type)
    vec = Vec.from_elements([fx.Float32(a), fx.Float32(b)], fx.Float32)
    src = fx.as_ir_value(vec)
    if src.type != v2f32:
        src = fx.arith.bitcast(v2f32, src)
    v2bf16 = ir.VectorType.get([2], fx.BFloat16.ir_type)
    return llvm.BitcastOp(fx.Int32.ir_type, fx.arith.trunc_f(v2bf16, src)).result


def _cvt_pk_fp8(old, a, b, hi: bool):
    """v_cvt_scalef32_pk_fp8_f32 (scale 1): a, b -> 2 e4m3 in the low / high half."""
    v2i16 = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    res = llvm.call_intrinsic(
        v2i16,
        "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
        [
            llvm.bitcast(v2i16, fx.as_ir_value(old)),
            fx.as_ir_value(a),
            fx.as_ir_value(b),
            fx.as_ir_value(fx.Float32(1.0)),
            fx.Boolean(hi).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(llvm.bitcast(T.i32, res))


def _divmod_nonneg(a, b):
    """divmod of a non-negative value; a power-of-two Python int ``b`` becomes a shift and a mask."""
    if const_expr(isinstance(b, int) and b > 0 and (b & (b - 1)) == 0):
        sh = b.bit_length() - 1
        return (a >> sh, a & (b - 1)) if const_expr(sh > 0) else (a, 0)
    return (a // b, a % b)


def _dpp_f(v, ctrl, row_mask=0xF, old=None):
    """v_mov_b32_dpp of an fp32; source lanes outside the row read 0 (bound_ctrl),
    rows ``row_mask`` leaves out keep ``old``."""
    o = llvm.mlir_undef(T.i32) if old is None else fx.as_ir_value(_bits(old))
    r = _rocdl_ops.update_dpp(
        T.i32, o, fx.as_ir_value(_bits(v)), ctrl, row_mask, 0xF, True
    )
    return fx.Int32(r).bitcast(fx.Float32)


def _e8m0(y):
    """(scale byte as fp32, 2^(127 - byte)) of a 32-column group whose 4 lanes hold ``y``: Triton's amax / log2 /
    ceil / clamp sequence."""
    a = fx.math.absf(y[0])
    for v in y[1:]:
        a = maxnum(a, fx.math.absf(v))
    a = max_dpp(a, 0x4E)  # quad_perm [2, 3, 0, 1]
    a = maxnum(max_dpp(a, 0xB1), _f32(TINY))  # quad_perm [1, 0, 3, 2]
    d = a / fx.Float32(448.0)
    small = d < _f32(TINY)
    lg = fx.Float32(
        _rocdl_ops.log(T.f32, fx.as_ir_value(small.select(d * fx.Float32(2.0**32), d)))
    ) - small.select(fx.Float32(32.0), fx.Float32(0.0))
    sb = minnum(
        maxnum(fx.math.ceil(lg) + fx.Float32(127.0), fx.Float32(0.0)),
        fx.Float32(254.0),
    )
    rescale = fx.Float32(_rocdl_ops.exp2(T.f32, fx.as_ir_value(fx.Float32(127.0) - sb)))
    return sb, rescale


def _e8m0_bf16(amax_bits):
    """(scale byte, conversion scale) of a block from the bf16 pattern of its maximum. The
    byte is the Triton MXFP8 quantizer's, clamp(ceil(log2(max(amax, tiny) / 448)) + 127, 0,
    254): with amax = 2^e * m, ceil(log2(amax / 448)) = e - 8 + [m > 1.75], so it is the
    exponent field - 8 + [mantissa > 0x60], which (a + 0x1F) >> 7 gives in one carry;
    zero, denormal and tiny maxima land on 0 as in that quantizer. The conversion divides by
    2^(byte - 127); byte 0 would make that a denormal, so such a block (maximum below
    2^-119) is converted with 2^-126 instead."""
    t = (fx.Int32(amax_bits) + fx.Int32(0x1F)) >> 7
    sb = _i32_max(t, fx.Int32(8)) - fx.Int32(8)
    scale = ((_i32_max(t, fx.Int32(9)) - fx.Int32(8)) << 23).bitcast(fx.Float32)
    return sb, scale


def _f32(bits):
    return fx.Int32(bits).bitcast(fx.Float32)


def _fbits(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def _g2s_thunks(g2s, dst, gl_off, n_steps):
    return [lambda s=s: g2s.load_one(dst, gl_off, s) for s in range(n_steps)]


def _global_i32_ptr(addr_i64):
    """Typed global i32 pointer at a raw device address (``p[i]`` loads / stores)."""
    ptr_ty = fx.PointerType.get(
        T.i32, address_space=fx.AddressSpace.Global, alignment=4
    )
    return fx.inttoptr(ptr_ty, fx.Int64(addr_i64))


def _global_swizzle(lane_id, wave_id, K, n_rounds, preshuffled):
    """Per-lane global byte offsets of the 16-byte pieces a wave's g2s loads move (the
    LDS destination is the linear m0 stream, so the swizzle sits on the global side)."""
    offsets = []
    for rnd in range_constexpr(n_rounds):
        if const_expr(preshuffled):
            row = lane_id % 8 + wave_id * 8 + rnd * (_N_WAVES * 8)
            col = (lane_id // 8) * 16
            offsets.append(
                (row // 16) * (K * 16)
                + (row % 16) * 16
                + (col // 64) * 1024
                + ((col % 64) // 16) * 256
                + (col % 16)
            )
        else:
            row = lane_id // 8 + wave_id * 8 + rnd * (_N_WAVES * 8)
            col = (lane_id % 8) * 16
            r, c = _swizzle_128(row, col)
            offsets.append(r * K + c)
    return offsets


def _gptr(addr):
    return fx.inttoptr(
        fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4),
        fx.Int64(addr),
    )


def _i32(x):
    return x - (1 << 32) if x >= (1 << 31) else x


def _i32_max(a, b):
    return (a > b).select(a, b)


def _lds_ptr_t():
    return ir.Type.parse("!llvm.ptr<3>")


def _log_normal(x):
    """Triton's ``tl.log`` (LLVM's llvm.log.f32 expansion on gfx950) for finite x >= 2^-126: the input scaling and
    the infinity select of the expansion are dead there, so they are left out (same bits)."""
    y = fx.math.log2(x, fastmath=fx.FastMathFlags.afn)
    r0 = y * F(_LN2_HI)
    f0 = fx.math.fma(y, F(_LN2_HI), r0 * F(-1.0))
    f1 = fx.math.fma(y, F(_LN2_LO), f0)
    return fx.math.fma(y, F(_LN2_HI), f1)


def _lshr(x, s):
    return (x >> s) & ((1 << (32 - s)) - 1)


def _maxf_nn(a, b):
    """v_max_f32 with nnan (the queue holds no NaN): no canonicalization, and the value does not wait for the index."""
    fm = ir.Attribute.parse("#arith.fastmath<nnan>")
    return fx.Float32(
        _arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=fm).result
    )


def _pack8(h0, h1):
    """Two 4 x i32 halves -> the 8 x i32 operand of the fp8 16x16x128 MFMA: VGPRs 0-3 = K bytes [16*klane, +16),
    VGPRs 4-7 = [64 + 16*klane, +16) of the lane's row (klane = lane // 16)."""
    a, b = Vec(h0), Vec(h1)
    return Vec.from_elements(
        [a[k] for k in range(4)] + [b[k] for k in range(4)], fx.Int32
    )


def _pk_max_u16(a, b):
    """per-16-bit-half unsigned max (v_pk_max_u16): on sign-cleared bf16 patterns that is
    the value order."""
    va = llvm.BitcastOp(T.i16x2, _raw(fx.Int32(a))).result
    vb = llvm.BitcastOp(T.i16x2, _raw(fx.Int32(b))).result
    return fx.Int32(llvm.BitcastOp(T.i32, llvm.intr_umax(va, vb)).result)


def _quant_bf16(dwords, scale):
    """dwords of bf16 pairs -> half as many dwords of fp8 codes: x / scale, round to nearest
    even (v_cvt_scalef32_pk_fp8_bf16, the scale is 2^(sb - 127))."""
    out = []
    for i in range(0, len(dwords), 2):
        pair0 = llvm.BitcastOp(T.bf16x2, _raw(fx.Int32(dwords[i]))).result
        pair1 = llvm.BitcastOp(T.bf16x2, _raw(fx.Int32(dwords[i + 1]))).result
        # the first conversion's other half is overwritten by the second
        w = fx.rocdl.cvt_scalef32_pk_fp8_bf16(
            T.i16x2, llvm.mlir_undef(T.i16x2), pair0, _raw(scale), False
        )
        w = fx.rocdl.cvt_scalef32_pk_fp8_bf16(T.i16x2, w, pair1, _raw(scale), True)
        out.append(fx.Int32(llvm.BitcastOp(T.i32, w).result))
    return Vec.from_elements(out, fx.Int32)


def _raw(v):
    if not isinstance(v, ir.Value) and hasattr(v, "ir_value"):
        return v.ir_value()
    return v


def _riffle(glb, lds):
    """Interleave the global and LDS thunk lists proportionally."""
    if not glb or not lds:
        return list(glb) + list(lds)
    out = []
    step = len(lds) / len(glb)
    li = 0
    for gi, t in enumerate(glb):
        out.append(t)
        upto = int(round((gi + 1) * step))
        out += lds[li:upto]
        li = upto
    return out + lds[li:]


def _set_fp16_ovfl():
    """MODE.fp16_ovfl = 1, which Triton sets before its fp8 conversions."""
    llvm.call_intrinsic(
        None,
        "llvm.amdgcn.s.setreg",
        [fx.Int32(HWREG_MODE_FP16_OVFL).ir_value(), fx.Int32(1).ir_value()],
        [],
        [],
    )


def _swap(op, v):
    pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = op(pair_ty, fx.as_ir_value(v), fx.as_ir_value(v), False, False)
    return I(llvm.extractvalue(T.i32, res, [0])), I(llvm.extractvalue(T.i32, res, [1]))


def _swizzle_128(row, col):
    """XOR bank swizzle of a 128-byte LDS row (16-byte chunks)."""
    offset = row * 128 + col
    swizzle = ((offset % (16 * 128)) >> 8) << 4
    swizzled = offset ^ swizzle
    return swizzled // 128, swizzled % 128


def _uniform_i32(value):
    """Cast to i32 and force a wave-uniform SGPR value for scalar inline-asm operands."""
    raw = fx.as_ir_value(value) if not isinstance(value, ir.Value) else value
    if raw.type != T.i32:
        raw = fx.as_ir_value(fx.Int32(raw))
    return _rocdl.readfirstlane(T.i32, raw)


def bf16x8(v):
    """8 fp32 of 4 dwords of bf16 (low half first)."""
    out = []
    for i in range(4):
        w = fx.Int32(v[i])
        out += [(w << 16).bitcast(fx.Float32), (w & -65536).bitcast(fx.Float32)]
    return out


def max_dpp(a, ctrl):
    """maxnum(a, DPP lane of a): the group amax steps (quad_perm)."""
    b = fx.Int32(
        _rocdl_ops.update_dpp(
            T.i32,
            llvm.mlir_undef(T.i32),
            fx.as_ir_value(_bits(a)),
            ctrl,
            0xF,
            0xF,
            True,
        )
    ).bitcast(fx.Float32)
    return maxnum(a, b)


def maxnum(a, b):
    return fx.Float32(_arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b)).result)


def minnum(a, b):
    return fx.Float32(_arith.MinNumFOp(fx.as_ir_value(a), fx.as_ir_value(b)).result)


def pk_bf16(a, b):
    """Two fp32 -> two bf16 in a dword (v_cvt_pk_bf16_f32, RNE), ``a`` low."""
    return fx.Int32(
        fx.rocdl.cvt_pk_bf16_f32(
            fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))
        )
    )


def rsqrt_rn(ss, eps):
    """1 / v_sqrt_f32(ss / 6144 + eps), both divisions correctly rounded (Triton's
    ``1.0 / tl.sqrt(var + eps)`` with ``var = sum / n_cols``)."""
    var = ss / fx.Float32(float(H))
    sq = fx.Float32(_rocdl_ops.sqrt(T.f32, fx.as_ir_value(var + eps)))
    return fx.Float32(1.0) / sq


def seq_sum_sq(vals):
    """((v0^2 + v1^2) + v2^2) + ...: each square rounded, no FMA (Triton's per-thread accumulation)."""
    sq = [v * v for v in vals]
    acc = sq[0] + sq[1]
    for q in sq[2:]:
        acc = acc + q
    return acc


def swap_xor1(words):
    """Each i32 of ``words`` from lane l ^ 1 (quad_perm [1, 0, 3, 2])."""
    return [
        fx.Int32(
            _rocdl_ops.update_dpp(
                T.i32, llvm.mlir_undef(T.i32), fx.as_ir_value(w), 0xB1, 0xF, 0xF, True
            )
        )
        for w in words
    ]


def wait_barrier(count):
    """``s_waitcnt vmcnt(count) lgkmcnt(0)`` + ``s_barrier``"""
    _rocdl.s_waitcnt(vmcnt=count, lgkmcnt=0)
    _rocdl.s_barrier()


def wave_sum_lane63(acc):
    """Triton's wave reduction: row_shr 8/4/2/1 adds (lane 15 of each row holds the
    row sum), row_bcast 15 into rows 1 and 3, row_bcast 31; the result is valid in
    lane 63: (R0 + R1) + (R2 + R3)."""
    for sh in (8, 4, 2, 1):
        acc = acc + _dpp_f(acc, 0x110 + sh)
    acc = _dpp_f(acc, 0x142, row_mask=0xA, old=acc) + acc
    return acc + _dpp_f(acc, 0x143)


def xcd_grid(m):
    return (m + 7) // 8 * 8


def xcd_row(bid, m):
    """(row, live) of workgroup ``bid``: workgroup b runs on XCD b % 8, and XCD x
    takes rows [x * (m // 8) + min(x, m % 8), ...), a contiguous run. Grid:
    ``xcd_grid(m)``."""
    x, k = bid % 8, bid // 8
    q8, r8 = m // 8, m % 8
    extra = x < r8
    row = x * q8 + extra.select(x, r8) + k
    return row, k < q8 + extra.select(fx.Int32(1), fx.Int32(0))


_LN2_HI, _LN2_LO = _fbits(0x3F317217), _fbits(0x3377D1CF)


# Shared four-wave loads for dense MXFP8 and expert MXFP4 matrix products.


class _Buf:
    def __init__(self, base_ptr, byte_off):
        self.base_ptr = base_ptr
        self.byte_off = byte_off

    @property
    def ptr(self):
        return fx.add_offset(self.base_ptr, self.byte_off)


def _issue_load(addr, voff, rsrc, soff, nt=False):
    """Move one 16-byte row per lane into LDS with an explicit destination."""
    dst = llvm.inttoptr(_lds_ptr_t(), fx.as_ir_value(fx.Int64(fx.Int32(addr))))
    _rocdl_ops.raw_ptr_buffer_load_async_lds(
        rsrc,
        dst,
        fx.Int32(16).ir_value(),
        voff,
        soff,
        fx.Int32(0).ir_value(),
        aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 2 if nt else 0),
    )


class G2SLoader:
    """Transfer 1 KiB per wave. Four waves advance the LDS offset by 4 KiB per step."""

    def __init__(self, rsrc, gl_offsets, n_load_steps, wave_id, *, non_temporal=False):
        self.non_temporal = non_temporal
        self.rsrc = fx.as_ir_value(rsrc)
        self.gl_offsets = gl_offsets
        self.n_load_steps = n_load_steps
        self.wave_id = wave_id

    def set_wave_base(self, base_ptr):
        wb = fx.Int32(fx.ptrtoint(base_ptr)) + fx.Int32(self.wave_id * 1024)
        self._wave_base_s = _rocdl.readfirstlane(T.i32, fx.as_ir_value(wb))

    def load_one(self, lds_dst, k_offset, step):
        voff = fx.as_ir_value(fx.Int32(self.gl_offsets[step]))
        soff = _uniform_i32(k_offset)
        addr = fx.Int32(self._wave_base_s) + fx.Int32(lds_dst.byte_off + step * 4096)
        _issue_load(addr, voff, self.rsrc, soff, self.non_temporal)

    def load(self, lds_dst, k_offset):
        for step in range_constexpr(self.n_load_steps):
            self.load_one(lds_dst, k_offset, step)


class S2RLoader:
    """LDS -> the 32-byte MFMA operand of lane (row lane % 16, klane lane // 16): the two
    16-byte K segments at 16 * klane and 64 + 16 * klane of the 128-byte row."""

    def __init__(self, wave_idx, n_tiles):
        self.lane_id = fx.thread_idx.x % 64
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles

    def _vec_load_16(self, lds_src, dyn_offset, const_offset):
        from aiter.ops.flydsl.kernels import buffer_ops as bo

        total_off = lds_src.byte_off + const_offset
        window_base = (total_off // 0x10000) * 0x10000
        imm = total_off - window_base
        assert 0 <= imm <= 0xFFFF
        vaddr = fx.Int32(fx.ptrtoint(lds_src.base_ptr)) + fx.Int32(
            window_base + dyn_offset
        )
        lds_ptr = llvm.inttoptr(_lds_ptr_t(), fx.as_ir_value(vaddr))
        if imm != 0:
            lds_ptr = bo.get_element_ptr(lds_ptr, static_byte_offset=imm)
        vec4_i32 = ir.VectorType.get([4], fx.Int32.ir_type)
        return Vec(llvm.LoadOp(vec4_i32, lds_ptr, alignment=16).result)

    def _dyn_offset(self, seg, preshuffled):
        row = self.wave_idx * (self.n_tiles * 16) + self.lane_id % 16
        col = (self.lane_id // 16) * 16 + seg * 64
        if const_expr(preshuffled):
            return (row // 8) * 1024 + (row % 8) * 16 + (col // 16) * 128
        row_swz, col_swz = _swizzle_128(row, col)
        return row_swz * 128 + col_swz

    def load_seg(self, lds_src, i, seg, preshuffled=False):
        """One 16-byte segment (tile i, K segment seg) as i32x4."""
        return self._vec_load_16(
            lds_src, self._dyn_offset(seg, preshuffled), i * 2048
        ).bitcast(fx.Int32)

    def load_halves(self, src, preshuffled=False):
        """FP4 consumes each half with a separate scale byte."""
        return [
            [self.load_seg(src, i, h, preshuffled) for h in range_constexpr(2)]
            for i in range_constexpr(self.n_tiles)
        ]

    def load(self, src, preshuffled=False):
        """FP8 consumes one eight-register operand."""
        return [
            _pack8_dwords(
                self.load_seg(src, i, 0, preshuffled),
                self.load_seg(src, i, 1, preshuffled),
            )
            for i in range_constexpr(self.n_tiles)
        ]


def _pack8_dwords(lo, hi):
    return lo.shuffle(hi, list(range(8)))


# Bounded standalone gfx950 waits with no serving runtime dependency.
#
# The first poll has the caller's acquire semantics. The timeout starts only on
# the slow path. The device-wide clock counts at 100 MHz. Its 32-bit difference
# covers over 21 seconds, well beyond the 2.5 second deadline. An expired
# producer cannot safely be skipped because its output can be a pointer.

DEADLINE_TICKS = 250_000_000
# gfx950 SC1 | SC0 for the cross-rank failure flags.
_CM_SYS = 17


def _clock():
    return fx.Int32(
        fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))
    )


def _stop_launch():
    # The same fail-stop as the whole-layer guard. Deliberately fault the
    # queue before any CTA consumes uninitialized output from a lost producer.
    p = fx.inttoptr(
        fx.Pointer[fx.Int32, fx.AddressSpace.Global, 4].ir_type, fx.Int64(0)
    )
    fx.generic_store(p, fx.Int32(1), volatile=True)


def _uniform(v):
    return fx.Int32(_rocdl.readfirstlane(T.i32, fx.Int32(v)))


def _notify_peers(record):
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    # Slots 8..15 hold IPC pointers as seen by this rank. Every writer
    # has a separate flag on every GPU, including its own.
    words = bo.create_buffer_resource_from_addr(record, num_records_bytes=80)
    rank = _uniform(bo.buffer_load(words, 7, vec_width=1, dtype=T.i32))
    for p in range_constexpr(4):
        peer = fx.Vector(bo.buffer_load(words, 8 + 2 * p, vec_width=2, dtype=T.i32))
        addr = (fx.Int64(_uniform(peer[1])) << 32) | fx.Int64(
            fx.Uint32(_uniform(peer[0]))
        )
        flags = bo.create_buffer_resource_from_addr(
            addr + fx.Int64(64), num_records_bytes=16
        )
        bo.buffer_store(fx.Int32(1), flags, rank, cache_modifier=_CM_SYS)
    _rocdl.s_waitcnt(vmcnt=0)


def _failed(record):
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    flags = bo.create_buffer_resource_from_addr(
        record + fx.Int64(64), num_records_bytes=16
    )
    v = fx.Vector(
        bo.buffer_load(flags, 0, vec_width=4, dtype=T.i32, cache_modifier=_CM_SYS)
    )
    return (v[0] | v[1] | v[2] | v[3]) != 0


def _first(load, first):
    return load() if first is None else first


@flyc.jit
def check_peer(record, polls, start):
    """Bound a caller's own ballot or workgroup-wide polling loop."""
    polls = _uniform(polls + 1)
    if (polls & 63) == 0:
        now = _clock()
        start = (polls == 64).select(now, start)
        if now - start > fx.Int32(DEADLINE_TICKS):
            _notify_peers(record)
            _stop_launch()
        if _failed(record):
            _stop_launch()
    return polls, start


@flyc.jit
def wait_peer(record, load, pending, first=None):
    """Abort on timeout or a peer failure. Recheck sticky flags every 64 polls."""
    v = _first(load, first)
    polls = fx.Int32(0)
    start = fx.Int32(0)
    while pending(v):
        _rocdl.s_sleep(1)
        v = load()
        polls, start = check_peer(record, polls, start)
    return v


@flyc.jit
def wait_local(load, pending, first=None):
    """Intra-grid producer. No peer table, deadline buffer or status load."""
    v = _first(load, first)
    if pending(v):
        start = _clock()
        while pending(v):
            _rocdl.s_sleep(1)
            v = load()
            if _clock() - start > fx.Int32(DEADLINE_TICKS):
                _stop_launch()


# TP4 setup, guard records and IPC teardown.
#
# Each rank writes its own wait record before the communicator's first barrier.
# Word seven holds the writer rank. Four 64-bit IPC addresses
# follow, then four system-scope error flags, one per possible failing rank.
# Each pointer is the peer address *as seen by the writer*.


def wait(record, load, pending, first=None):
    """Trace a bounded poll with the same sticky peer failure as the TP4 launches."""

    return wait_peer(record, load, pending, first)


def wait_until(record, address, read, target, *, signed=False):
    """Poll a target sequence, including wrapping signed counters."""

    def load():
        return read(address)

    def pending(value):
        return value - target < 0 if signed else value < target

    return wait(record, load, pending)
