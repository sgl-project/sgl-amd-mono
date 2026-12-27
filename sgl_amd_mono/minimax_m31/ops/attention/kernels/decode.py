# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Device math and page layout shared by the gfx950 sparse decoders."""

import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ...common import buffer_ops
from ...common.device import _as_f32, _global_i32_ptr
from .shared import _permlane_swap

BLK = 128  # tokens per block (one page)
D = 128
HG = 16  # query heads per KV head = the MFMA N dimension
NW = 4  # waves per workgroup; wave w owns keys [KPW w, KPW w + KPW) of every block
KPW = BLK // NW
NDT = D // 16  # d-tiles of O^T
NKS = D // 32  # k-steps of S^T
PART_F = 36  # split partials: fp32 per (split, row, lane): O (NDT x 4), max, sum, pad
# The XCDs' L2s are not coherent: with ``xcds`` (workgroup w on XCD w % xcds) a row's splits run on one XCD and plain
# stores / loads of the partials meet in its L2; otherwise they go at agent scope (sc1). Never an agent-scope release
# fence: it writes back the whole L2.
AGENT_SCOPE = 0x10
SIGN4 = 0x80808080 - (1 << 32)  # the four bytes' sign bits, as an i32
MAG4 = 0x07070707  # the four low-nibble magnitudes


def _bits(f):
    return fx.Float32(f).bitcast(fx.Int32)


def _xlane4(x, op):
    """``op`` over lanes L, L^16, L^32, L^48, broadcast to all four (two swaps)."""
    a, b = _permlane_swap(_rocdl.permlane32_swap, _bits(x), _bits(x))
    m = op(_as_f32(a), _as_f32(b))
    a, b = _permlane_swap(_rocdl.permlane16_swap, _bits(m), _bits(m))
    return op(_as_f32(a), _as_f32(b))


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


_LOG2E = 1.4426950408889634
_SLAB_BYTES = 18432
_K_SC_OFF = 8192
_V_PAY_OFF = 9216
_V_SC_OFF = 17408


def _quad_lane(src, j):
    return fx.Int32(
        _rocdl_ops.update_dpp(
            T.i32,
            _llvm.mlir_undef(T.i32),
            fx.as_ir_value(src),
            0x55 * j,
            0xF,
            0xF,
            True,
        )
    )


def _bfi(mask, a, b):
    return fx.Int32(
        _llvm.inline_asm(
            T.i32,
            [
                fx.as_ir_value(fx.Int32(mask)),
                fx.as_ir_value(fx.Int32(a)),
                fx.as_ir_value(fx.Int32(b)),
            ],
            "v_bfi_b32 $0, $1, $2, $3",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


def _msa_pair(codes, dt):
    return Vec(
        fx.rocdl.cvt_scalef32_pk_f16_fp4(
            Vec.make_type(2, fx.Float16),
            fx.as_ir_value(fx.Int32(codes)),
            fx.as_ir_value(fx.Float32(1.0)),
            dt,
        )
    )


def _global_i64_i32_load(addr_i64, idx_i64):
    ptr = _global_i32_ptr(addr_i64 + idx_i64 * fx.Int64(4))
    return fx.Int32(ptr[0])


def _buf_load_off(rsrc, v_elem_off, *, vec_width, soffset_bytes=0):
    return buffer_ops.buffer_load(
        rsrc,
        v_elem_off,
        vec_width=vec_width,
        dtype=fx.Int32,
        soffset_bytes=soffset_bytes,
    )


def is_contiguous_slab(k_cache, v_cache) -> bool:
    if k_cache.page_size != 128 or k_cache.num_heads != 1:
        return False
    pay_page, _, pay_row = k_cache.payload_strides()
    sc_page, _, sc_row = k_cache.scale_strides()
    if (
        pay_page != _SLAB_BYTES
        or sc_page != _SLAB_BYTES
        or pay_row != 64
        or sc_row != 8
    ):
        return False
    base = k_cache.payload.data_ptr()
    return (
        k_cache.scales.data_ptr() - base == _K_SC_OFF
        and v_cache.payload.data_ptr() - base == _V_PAY_OFF
        and v_cache.scales.data_ptr() - base == _V_SC_OFF
    )


def can_use_sparse_decode(
    q, k_cache, v_cache, topk_idx, block_size: int, out_quant: str = ""
) -> bool:
    """Safe dispatch guard matching SGLang's served single-chunk TP4 NVFP4 decode path."""
    if not (
        block_size == 128
        and q.dtype == torch.bfloat16
        and q.ndim == 3
        and q.shape[1] == 16
        and q.shape[2] == 128
        and q.stride(2) == 1
        and q.stride(0) % 2 == 0
        and q.stride(1) % 2 == 0
        and q.data_ptr() % 4 == 0
        and k_cache.num_heads == 1
        and v_cache.num_heads == 1
        and k_cache.page_size == v_cache.page_size == 128
        and k_cache.payload.stride() == v_cache.payload.stride()
        and k_cache.scales.stride() == v_cache.scales.stride()
        and topk_idx.dtype == torch.int32
        and topk_idx.stride(-1) == 1
        and topk_idx.ndim == 3
        and topk_idx.shape == (1, q.shape[0], 16)
        and out_quant in ("", "mxfp8_o")
    ):
        return False
    for cache in (k_cache, v_cache):
        ps = cache.payload_strides()
        ss = cache.scale_strides()
        if not (
            ps[2] == 64
            and ss[2] == 8
            and ps[0] % 64 == 0
            and ps[1] % 64 == 0
            and ss[0] % 8 == 0
            and ss[1] % 8 == 0
            and cache.payload.stride(-1) == 1
            and cache.scales.stride(-1) == 1
            and cache.payload.data_ptr() % 16 == 0
            and cache.scales.data_ptr() % 4 == 0
        ):
            return False
    return True
