# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Device math and page layout shared by the gfx950 sparse decoders."""

import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

BLK = 128  # tokens per block (one page)
D = 128
HG = 16  # query heads per KV head = the MFMA N dimension
NW = 4  # waves per workgroup; wave w owns keys [KPW w, KPW w + KPW) of every block
KPW = BLK // NW
DATA_B = BLK * D // 2  # packed e2m1 bytes per head per side
SCALE_B = BLK * D // 16  # e4m3 block-scale bytes per head per side
NDT = D // 16  # d-tiles of O^T
NKS = D // 32  # k-steps of S^T
RAW = 2 * 4 + 1 + 8 + 2  # NVFP4 dwords a lane loads per block
PART_F = 36  # split partials: fp32 per (split, row, lane): O (NDT x 4), max, sum, pad
# The XCDs' L2s are not coherent: with ``xcds`` (workgroup w on XCD w % xcds) a row's splits run on one XCD and plain
# stores / loads of the partials meet in its L2; otherwise they go at agent scope (sc1). Never an agent-scope release
# fence: it writes back the whole L2.
AGENT_SCOPE = 0x10
# kernel arguments preloaded into SGPRs (the first 56 bytes) instead of s_load'ed
PRELOAD_HINTS = {
    "llvm_options": {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    }
}
LOG2E = 1.4426950409
SIGN4 = 0x80808080 - (1 << 32)  # the four bytes' sign bits, as an i32
MAG4 = 0x07070707  # the four low-nibble magnitudes


def _global_i32_ptr(addr_i64):
    """Typed global i32 pointer at a raw device address (``p[i]`` loads)."""
    ptr_ty = fx.PointerType.get(
        T.i32, address_space=fx.AddressSpace.Global, alignment=4
    )
    return fx.inttoptr(ptr_ty, fx.Int64(addr_i64))


def _bits(f):
    return fx.Float32(f).bitcast(fx.Int32)


def _as_f32(i):
    return fx.Int32(i).bitcast(fx.Float32)


def _permlane_swap(op, d_a, d_b):
    """v_permlane{16,32}_swap (raw rocdl op; fx has no wrapper)."""
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = op(pair_ty, fx.as_ir_value(d_a), fx.as_ir_value(d_b), False, False)
    return fx.Int32(_llvm.extractvalue(T.i32, res, [0])), fx.Int32(
        _llvm.extractvalue(T.i32, res, [1])
    )


def _nnan():
    return _ir.Attribute.parse("#arith.fastmath<nnan>")


def _maxf_nn(a, b):
    """v_max_f32 with nnan (no canonicalizing v_max x, x, x on the inputs)."""
    return fx.Float32(
        _arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=_nnan()).result
    )


def _xlane4(x, op):
    """``op`` over lanes L, L^16, L^32, L^48, broadcast to all four (two swaps)."""
    a, b = _permlane_swap(_rocdl.permlane32_swap, _bits(x), _bits(x))
    m = op(_as_f32(a), _as_f32(b))
    a, b = _permlane_swap(_rocdl.permlane16_swap, _bits(m), _bits(m))
    return op(_as_f32(a), _as_f32(b))


def _pk_bf16(a, b):
    """Two fp32 -> one dword of two bf16 (RNE, v_cvt_pk_bf16_f32), ``a`` low."""
    return fx.Int32(
        fx.rocdl.cvt_pk_bf16_f32(
            fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))
        )
    )


def _pk_fp8(a, b, old, hi):
    """Two fp32 -> two e4m3 bytes (RNE, v_cvt_pk_fp8_f32) in the low (``hi``: high)
    word of ``old``, ``a`` the lower byte."""
    return fx.Int32(
        _rocdl_ops.cvt_pk_fp8_f32(
            T.i32,
            fx.as_ir_value(fx.Float32(a)),
            fx.as_ir_value(fx.Float32(b)),
            fx.as_ir_value(fx.Int32(old)),
            hi,
        )
    )


def _mxfp8_group(words):
    """32 finite bf16 values (16 dwords) -> eight dwords of e4m3 codes and the e8m0 scale byte (as fp32).

    The scale byte is the largest magnitude's exponent - 8, plus 1 when its mantissa > 0x60, clamped at 0; byte 0
    scales by 2^-127. Where amax / 448 is subnormal it keeps byte 1 and the reference 0 (strict xfail, ``test_quant``).
    """
    m = Vec.filled(2, 0, fx.Int16)
    for d in words:
        a = Vec.from_elements([d & 0x7FFF7FFF], fx.Int32).bitcast(fx.Int16)
        m = Vec(fx.arith.maxui(m, a))
    lo, hi = m.bitcast(fx.Int32)[0] & 65535, m.bitcast(fx.Int32)[0] >> 16
    ab = (lo > hi).select(lo, hi)
    t = (ab + 31) >> 7
    sb = (t > 8).select(t - 8, fx.Int32(0))
    scale = (sb << 23).bitcast(fx.Float32)
    # byte 0 is the subnormal 2^-127, not 0.
    scale = (sb == 0).select(fx.Int32(0x00400000).bitcast(fx.Float32), scale)
    dws = []
    for b in range_constexpr(8):
        pair0 = Vec.from_elements([words[2 * b]], fx.Int32).bitcast(fx.BFloat16)
        pair1 = Vec.from_elements([words[2 * b + 1]], fx.Int32).bitcast(fx.BFloat16)
        v = fx.rocdl.cvt_scalef32_pk_fp8_bf16(
            T.i16x2,
            _llvm.mlir_undef(T.i16x2),
            pair0.ir_value(),
            scale.ir_value(),
            False,
        )
        v = fx.rocdl.cvt_scalef32_pk_fp8_bf16(
            T.i16x2, v, pair1.ir_value(), scale.ir_value(), True
        )
        dws.append(fx.Int32(_llvm.bitcast(T.i32, v)))
    return dws, sb.to(fx.Float32)


def _mfma(a4, b4, acc, fp16=False):
    """v_mfma_f32_16x16x32_bf16 (``fp16``: _f16): lane (i, q) gives A[i][8q:8q+8], B[8q:8q+8][i] (4 dwords each),
    gets D[4q + e][i]."""
    dtype = fx.Float16 if fp16 else fx.BFloat16
    a = Vec(a4).bitcast(dtype)
    b = Vec(b4).bitcast(dtype)
    op = fx.rocdl.mfma_f32_16x16x32_f16 if fp16 else fx.rocdl.mfma_f32_16x16x32_bf16
    return Vec(op(Vec.make_type(4, fx.Float32), [a, b, acc, 0, 0, 0]))


def _exp2(x):
    """v_exp_f32 (no denormal range reduction: the P it feeds is rounded to bf16 or e4m3)."""
    return fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, fx.Float32(x).ir_value()))


def _perm(hi, lo, sel):
    """v_perm_b32: byte i of the result is byte sel_i of (hi:lo), 0-3 = lo."""
    return fx.Int32(_rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _bf16x2_e4m3(word, hi):
    """E4M3 bytes 0, 1 (``hi``: 2, 3) of ``word`` -> one dword of two bf16 (exact)."""
    return Vec(
        fx.rocdl.cvt_scalef32_pk_bf16_fp8(
            Vec.make_type(2, fx.BFloat16),
            fx.as_ir_value(fx.Int32(word)),
            fx.as_ir_value(fx.Float32(1.0)),
            hi,
        )
    ).bitcast(fx.Int32)[0]


def _k_bf16x8(codes, tab_lo, tab_hi):
    """Eight K codes (one dword: byte b = dims 2 b / 2 b + 1 in its low / high nibble) under one block scale with
    magnitude table (tab_lo: magnitudes 0-3, tab_hi: 4-7; ``device.nvfp4_e4m3_lut``) -> four dwords of bf16 pairs, dims
    (0, 2) (4, 6) (1, 3) (5, 7) (the Q operand's order), of e4m3_rn_satfinite(e2m1 x scale): v_perm lookups, the
    code's sign merged, widened."""
    even = _perm(tab_hi, tab_lo, codes & MAG4) ^ ((codes << 4) & SIGN4)
    odd = _perm(tab_hi, tab_lo, (codes >> 4) & MAG4) ^ (codes & SIGN4)
    return [
        _bf16x2_e4m3(even, False),
        _bf16x2_e4m3(even, True),
        _bf16x2_e4m3(odd, False),
        _bf16x2_e4m3(odd, True),
    ]


def _f16x2_e4m3(word, hi):
    """E4M3 bytes 0, 1 (``hi``: 2, 3) of ``word`` as an fp16 pair (exact)."""
    return Vec(
        fx.rocdl.cvt_scalef32_pk_f16_fp8(
            Vec.make_type(2, fx.Float16),
            fx.as_ir_value(fx.Int32(word)),
            fx.as_ir_value(fx.Float32(1.0)),
            hi,
        )
    )


def pack_f16(a, b):
    return Vec.from_elements([a, b], fx.Float32).to(fx.Float16).bitcast(fx.Int32)[0]


def dequant_f16(codes, scales):
    """One dword of eight e2m1 codes times their four fp16 scale pairs -> four dwords of fp16 pairs (exact)."""
    out = []
    for j in range_constexpr(4):
        pair = Vec(
            fx.rocdl.cvt_scalef32_pk_f16_fp4(
                Vec.make_type(2, fx.Float16),
                fx.as_ir_value(fx.Int32(codes)),
                fx.as_ir_value(fx.Float32(1.0)),
                j,
            )
        )
        out.append((pair * scales[j]).bitcast(fx.Int32)[0])
    return out


def _global_atomic_add(addr_i64, value):
    """``old = *addr; *addr += value`` on a global i32 (agent scope, relaxed)."""
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.add,
            _global_i32_ptr(addr_i64).llvm_ptr,
            fx.Int32(value).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        ).result
    )
