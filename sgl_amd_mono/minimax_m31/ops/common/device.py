# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Device helpers shared by more than one operator family: bit casts, lane swaps, waits and rounding."""

import struct

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

HWREG_MODE_FP16_OVFL = 1 | (23 << 6)  # hwreg(HW_REG_MODE, 23, 1)
TINY = 0x00800000  # fp32 tiny, the amax floor
_N_WAVES = 4
H = 6144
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


def _imax(a, b):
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


def _maxnum(a, b):
    return fx.Float32(_arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b)).result)


def _minnum(a, b):
    return fx.Float32(_arith.MinNumFOp(fx.as_ir_value(a), fx.as_ir_value(b)).result)


def _pack8(h0, h1):
    """Two 4 x i32 halves -> the 8 x i32 operand of the fp8 16x16x128 MFMA: VGPRs 0-3 = K bytes [16*klane, +16),
    VGPRs 4-7 = [64 + 16*klane, +16) of the lane's row (klane = lane // 16)."""
    a, b = Vec(h0), Vec(h1)
    return Vec.from_elements(
        [a[k] for k in range(4)] + [b[k] for k in range(4)], fx.Int32
    )


def _pk_bf16(a, b):
    """Two fp32 -> one dword of two bf16 (RNE, v_cvt_pk_bf16_f32), ``a`` low."""
    return fx.Int32(
        fx.rocdl.cvt_pk_bf16_f32(
            fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))
        )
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
