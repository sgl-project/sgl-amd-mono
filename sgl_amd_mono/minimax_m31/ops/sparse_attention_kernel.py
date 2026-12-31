# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe:
#   amd_kernels/attention/nvfp4_sparse_decode_gqa16_d128_p128_top16/fp8/kernel.py
#   amd_kernels/attention/nvfp4_sparse_decode_gqa16_d128_p128_top16/device.py
#   amd_kernels/attention/nvfp4_sparse_prefill_gqa16_d128_p128_top16/flydsl_utils.py
#   amd_kernels/attention/nvfp4_sparse_prefill_gqa16_d128_p128_top16/f16mfma_gqa16_d128_p128_top16_tq3_dsplit.py
"""Sparse GQA prefill and decode over NVFP4 pages."""

import ctypes
import functools
import logging

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.peer import hip_runtime
from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from .attention_common import (
    _K_SC_OFF,
    _SLAB_BYTES,
    _V_PAY_OFF,
    _V_SC_OFF,
    AGENT_SCOPE,
    MAG4,
    PART_F,
    SIGN4,
    _bfi,
    _buf_load_off,
    _exp2,
    _f16x2_e4m3,
    _global_atomic_add,
    _global_i64_i32_load,
    _maxf_nn,
    _mfma,
    _mfma_fp8_16x16x128,
    _msa_pair,
    _mxfp8_group,
    _perm,
    _permlane_swap,
    _pk_fp8,
    _quad_lane,
    dequant_f16,
    pack_f16,
)
from .compiled import PRELOAD_HINTS
from .device import _as_f32, _bits, _global_i32_ptr
from .device import _maxf_nn as _maxf_nnan
from .device import pk_bf16
from .index_topk_kernel import CAND_DWORDS, SEL_DWORDS, row_top16_prologue_ids
from .warm_up import launcher

SOURCES = kernel_sources(__name__)


# Convert NVFP4 fragments to FP8 pairs for the gfx950 sparse decoder.

P_SCALE = 448.0  # NV's FP8 probability scale
# O and the sum are kept against the last chunk's max m_c (a "reference"), so alpha may exceed 1; a chunk more than
# REF_SPAN (log2 units) below the running max is taken against max - REF_SPAN instead: its weight is < 2^-REF_SPAN (no
# visible difference), and O stays below 2^(REF_SPAN + 9 + 11) x |V|.
REF_SPAN = 32.0


def _mfma_fp8(a, b, acc):
    """v_mfma_f32_16x16x32_fp8_fp8: lane (i, q) gives A[i][8q:8q+8], B[8q:8q+8][i] (8 e4m3 bytes, one i64 each), gets
    D[4q + e][i]."""
    return Vec(
        fx.rocdl.mfma_f32_16x16x32_fp8_fp8(
            Vec.make_type(4, fx.Float32), [a, b, acc, 0, 0, 0]
        )
    )


def _i64(lo, hi):
    return Vec.from_elements([fx.Int32(lo), fx.Int32(hi)], fx.Int32).bitcast(fx.Int64)[
        0
    ]


def _pack_fp8x8(x):
    """Eight fp32 -> eight e4m3 bytes (RNE, v_cvt_pk_fp8_f32) as one i64, x[0] lowest."""
    words = []
    for i in range_constexpr(2):
        lo = _pk_fp8(x[4 * i], x[4 * i + 1], fx.Int32(0), False)
        words.append(_pk_fp8(x[4 * i + 2], x[4 * i + 3], lo, True))
    return _i64(words[0], words[1])


def _q_fp8x8(w4):
    """Match the key layout by packing even dimensions first, then odd."""
    xs = []
    for i in range_constexpr(4):
        xs.append(_as_f32(fx.Int32(w4[i]) << 16))
        xs.append(_as_f32(fx.Int32(w4[i]) & fx.Int32(-65536)))
    xs = [
        fx.arith.minimumf(fx.arith.maximumf(x, fx.Float32(-448.0)), fx.Float32(448.0))
        for x in xs
    ]
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    xs = [xs[i] for i in order]
    words = []
    for i in range_constexpr(2):
        lo = _pk_fp8(xs[4 * i], xs[4 * i + 1], fx.Int32(0), False)
        words.append(_pk_fp8(xs[4 * i + 2], xs[4 * i + 3], lo, True))
    return words


def _fp8_pair(codes, tab_lo, tab_hi):
    """Expand eight NVFP4 values with one FP8 table, even and odd nibbles separately."""
    even = _perm(tab_hi, tab_lo, codes & MAG4) ^ ((codes << 4) & SIGN4)
    odd = _perm(tab_hi, tab_lo, codes.shrui(fx.Int32(4)) & MAG4) ^ (codes & SIGN4)
    return [even, odd]


# The host's device queries: the XCD count (``initialize_xcd_topology``) and the e4m3 table (``nvfp4_e4m3_lut``).

logger = logging.getLogger(__name__)


# hipDeviceAttributeNumberOfXccs: HIP's XCC count, used as the count of independently cached XCDs
_HIP_DEVICE_ATTRIBUTE_NUMBER_OF_XCCS = 10018
_SUPPORTED_XCD_COUNT = 8


def _query_xcd_count(device_index: int) -> int:
    """Return the device's XCD count, or zero when HIP cannot report it."""
    try:
        get_attribute = hip_runtime().hipDeviceGetAttribute
        get_attribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        get_attribute.restype = ctypes.c_int
        value = ctypes.c_int()
        status = get_attribute(
            ctypes.byref(value),
            _HIP_DEVICE_ATTRIBUTE_NUMBER_OF_XCCS,
            device_index,
        )
    except (AttributeError, OSError, TypeError, ctypes.ArgumentError) as exc:
        logger.warning(
            "Could not query the XCD count through the loaded HIP runtime (%s); assuming no XCDs",
            str(exc),
        )
        return 0
    if status != 0 or value.value <= 0:
        return 0
    return value.value


def _supported_xcd_count(*, is_gfx950: bool, queried_count: int) -> int:
    """Fail closed outside the topology on which the mapping was measured."""
    if is_gfx950 and queried_count == _SUPPORTED_XCD_COUNT:
        return queried_count
    return 0


@functools.cache
def _initialize_xcd_topology(device_index: int) -> int:
    """Discover and validate the topology once for each logical device."""
    queried_count = _query_xcd_count(device_index)
    is_gfx950 = torch.cuda.get_device_properties(device_index).gcnArchName.startswith(
        "gfx950"
    )
    xcd_count = _supported_xcd_count(is_gfx950=is_gfx950, queried_count=queried_count)
    logger.info(
        "XCD-aware sparse attention on device %d: %d XCDs (gfx950=%s, reported %d)",
        device_index,
        xcd_count,
        is_gfx950,
        queried_count,
    )
    return xcd_count


def initialize_xcd_topology() -> int:
    """Initialize XCD-aware sparse attention for the current logical device."""
    return _initialize_xcd_topology(torch.cuda.current_device())


_NVFP4_E4M3_LUT: dict[torch.device, torch.Tensor] = {}


def nvfp4_e4m3_lut(device: torch.device) -> torch.Tensor:
    """[256] int64: byte j of entry s is e4m3_rn_satfinite(m_j * e4m3(s)) for the E2M1 magnitudes m = 0, 0.5, 1,
    1.5, 2, 3, 4, 6; the kernels index it by block scale byte and code magnitude."""
    lut = _NVFP4_E4M3_LUT.get(device)
    if lut is None:
        # device ops only (no host copy), so a first call under graph capture is fine
        scales = torch.arange(256, dtype=torch.uint8, device=device)
        scales = scales.view(torch.float8_e4m3fn).float()
        # unwritten tokens can carry NaN scale bytes, and P = 0 must not multiply a NaN V
        scales = torch.nan_to_num(scales, nan=0.0)
        code = torch.arange(8, device=device)
        exp, man = code // 2, (code % 2).float()
        # E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
        mags = torch.where(
            exp == 0, man * 0.5, torch.exp2((exp - 1).float()) * (1.0 + man * 0.5)
        )
        # e2m1 * e4m3 is exact in fp32; saturate, then round once to E4M3.
        values = (scales[:, None] * mags[None, :]).clamp(-448.0, 448.0)
        lut = values.to(torch.float8_e4m3fn).view(torch.int64).reshape(256)
        _NVFP4_E4M3_LUT[device] = lut
    return lut


# FlyDSL code shared by the prefill kernels: bit casts, cross-lane ops, conversions, MFMAs, the page load, the
# dequants and the output epilogue.

BLK = 128  # tokens per page
D = 128
HG = 16  # query heads per KV head
KPW = BLK // 4  # keys per wave and page
DATA_B = BLK * D // 2  # packed e2m1 bytes per head per side
SCALE_B = BLK * D // 16  # e4m3 block-scale bytes per head per side
NDT = D // 16  # d-tiles of O^T
NKS = D // 32  # k-steps of S^T
PACK_ROW_PER_HEAD = 132  # packed row bytes per head: 128 e4m3 codes + 4 e8m0 scales
LAZY_LOG2 = 8.0  # the lazy rescale's re-base bound in log2 units: fp16 P <= 2^8 = 256


def _xlane4(x, op):
    """``op`` over lanes L, L^16, L^32, L^48, broadcast to all four (two swaps)."""
    a, b = _permlane_swap(_rocdl.permlane32_swap, _bits(x), _bits(x))
    m = op(_as_f32(a), _as_f32(b))
    a, b = _permlane_swap(_rocdl.permlane16_swap, _bits(m), _bits(m))
    return op(_as_f32(a), _as_f32(b))


def _xlane4_or(x):
    """Bitwise or over lanes L, L^16, L^32, L^48 (Int32), broadcast to all four."""
    a, b = _permlane_swap(_rocdl.permlane32_swap, fx.Int32(x), fx.Int32(x))
    m = a | b
    a, b = _permlane_swap(_rocdl.permlane16_swap, m, m)
    return a | b


def _pk_f16(a, b):
    """Two fp32 -> one dword of two fp16 (RNE), ``a`` low."""
    return (
        Vec.from_elements([fx.Float32(a), fx.Float32(b)], fx.Float32)
        .to(fx.Float16)
        .bitcast(fx.Int32)[0]
    )


def _fp4x2_f16(word, sel):
    """E2M1 codes of byte ``sel`` of ``word`` (low nibble first) as two fp16."""
    return Vec(
        _rocdl_ops.cvt_scalef32_pk_f16_fp4(
            Vec.make_type(2, fx.Float16),
            fx.as_ir_value(word),
            fx.as_ir_value(fx.Float32(1.0)),
            sel,
        )
    )


def _e4m3x2_f16(word, hi):
    """E4M3 bytes 0, 1 (``hi``: 2, 3) of ``word`` as two fp16 (exact)."""
    return Vec(
        _rocdl_ops.cvt_scalef32_pk_f16_fp8(
            Vec.make_type(2, fx.Float16),
            fx.as_ir_value(word),
            fx.as_ir_value(fx.Float32(1.0)),
            hi,
        )
    )


def _q_f16(v):
    """Four dwords of bf16 pairs -> fp16 pairs (exact for |q| in [2^-17, 65504])."""
    return Vec(v).bitcast(fx.BFloat16).to(fx.Float32).to(fx.Float16).bitcast(fx.Int32)


def _mfma_f16(a4, b4, acc):
    """v_mfma_f32_16x16x32_f16: lane (i, q) gives A[i][8q:8q+8], B[8q:8q+8][i] (4 dwords each), gets D[4q + e][i]."""
    a = Vec(a4).bitcast(fx.Float16)
    b = Vec(b4).bitcast(fx.Float16)
    return Vec(
        fx.rocdl.mfma_f32_16x16x32_f16(
            Vec.make_type(4, fx.Float32), [a, b, acc, 0, 0, 0]
        )
    )


def _page_offsets(i32_hkv, kvh, w, n, g):
    """Lane (n, g) of wave w: the page dword offsets of its two K rows, their scales, its V dims and their scales."""
    # page offsets (bytes) of this KV head's K data / scales, V data / scales
    side_b = i32_hkv * (DATA_B + SCALE_B)
    k_data = kvh * DATA_B
    k_scl = i32_hkv * DATA_B + kvh * SCALE_B
    v_data = side_b + kvh * DATA_B
    v_scl = side_b + i32_hkv * DATA_B + kvh * SCALE_B
    # K: rows 32 w + 8 (n // 4) + 4 st + n % 4, bytes [16 g, 16 g + 16) (dims 32 g..); the scales of both rows
    # (groups 2 g, 2 g + 1) are one dword
    k_rows = [w * KPW + 8 * (n // 4) + 4 * st + n % 4 for st in range_constexpr(2)]
    k_load = [(k_data + r * (D // 2) + g * 16) // 4 for r in k_rows]
    k_scale_load = (k_scl + ((w * 4 + g) * 16 + n) * 4) // 4
    # V: keys 32 w + 8 g + j of dims 8 n.. are one 32-byte (token octet, dim octet) tile, dword dt = dim 8 n + dt
    # (a byte = two consecutive keys); their scales (group n // 2) are 8 contiguous bytes
    v_load = (v_data + ((w * KPW + 8 * g) // 8 * 16 + n) * 32) // 4
    v_scale_load = (v_scl + (n // 2) * BLK + w * KPW + 8 * g) // 4
    return k_load, k_scale_load, v_load, v_scale_load


def _load_page(
    page, arg_cache, i32_page_byte, k_load, k_scale_load, v_load, v_scale_load
):
    """This lane's 19 NVFP4 dwords of ``page``: K rows st = 0, 1 (4 + 4), their scales (1), V dims 8 n + dt (8), the
    scales of their keys (2)."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    pr = bo.create_buffer_resource_from_addr(
        arg_cache + fx.Int64(page) * fx.Int64(i32_page_byte),
        num_records_bytes=i32_page_byte,
    )
    raw = []
    for st in range_constexpr(2):
        kd = fx.Vector(bo.buffer_load(pr, k_load[st], vec_width=4, dtype=fx.Int32))
        raw += [kd[i] for i in range_constexpr(4)]
    raw.append(fx.Int32(bo.buffer_load(pr, k_scale_load, vec_width=1, dtype=fx.Int32)))
    for h in range_constexpr(2):
        vd = fx.Vector(bo.buffer_load(pr, v_load + 4 * h, vec_width=4, dtype=fx.Int32))
        raw += [vd[i] for i in range_constexpr(4)]
    vs = fx.Vector(bo.buffer_load(pr, v_scale_load, vec_width=2, dtype=fx.Int32))
    raw += [vs[i] for i in range_constexpr(2)]
    return raw


def _dequant_f16(raw):
    """Convert a page's K and transposed V fragments to FP16 pairs."""
    kf = []
    for st in range_constexpr(2):
        ksc = _e4m3x2_f16(raw[8], st == 1)  # row st: groups 2 g, 2 g + 1
        row = []
        for ks in range_constexpr(NKS):
            sv = Vec.from_elements([ksc[ks // 2], ksc[ks // 2]], fx.Float16)
            row.append(
                Vec.from_elements(
                    [
                        (_fp4x2_f16(raw[st * 4 + ks], i) * sv).bitcast(fx.Int32)[0]
                        for i in range_constexpr(4)
                    ],
                    fx.Int32,
                )
            )
        kf.append(row)
    # vs[i]: the block scales of key slots 2 i, 2 i + 1
    vs = []
    for h in range_constexpr(2):
        vs += [
            _e4m3x2_f16(raw[17 + h], False),
            _e4m3x2_f16(raw[17 + h], True),
        ]
    # V^T frag dt (dim 8 n + dt): data byte i of its dword holds key slots 2 i, 2 i + 1, the operand's fp16 pair
    vf = [
        Vec.from_elements(
            [
                (_fp4x2_f16(raw[9 + dt], i) * vs[i]).bitcast(fx.Int32)[0]
                for i in range_constexpr(4)
            ],
            fx.Int32,
        )
        for dt in range_constexpr(NDT)
    ]
    return kf, vf


def _store_out(words, tok, kvh, n, g, i32_T, i32_H, arg_out, arg_pack, pack):
    """Write BF16 or packed MXFP8 rows directly into the TP exchange."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    if pack:
        mag = Vec.filled(2, 0x0080, fx.Int16)
        for e in range_constexpr(4):
            for j in range_constexpr(4):
                v = Vec.from_elements([words[e][j] & 0x7FFF7FFF], fx.Int32).bitcast(
                    fx.Int16
                )
                mag = Vec(_arith.MaxUIOp(fx.as_ir_value(mag), fx.as_ir_value(v)).result)
        lo = mag[0].to(fx.Int32)
        hi = mag[1].to(fx.Int32)
        amax = (lo > hi).select(lo, hi)
        # 448 = 1.75 * 2^8: the bf16 mantissa decides whether ceil(log2(amax / 448)) rounds up.
        sb = (amax >> 7) - 8 + ((amax & 127) > 96).select(fx.Int32(1), fx.Int32(0))
        sb = (sb < 0).select(fx.Int32(0), sb)
        # The down-conversion divides by the scale; e8m0 zero is the fp32 subnormal 2^-127.
        rs = (sb == 0).select(fx.Int32(0x00400000), sb << 23).bitcast(fx.Float32)
        flat = [words[e][j] for e in range_constexpr(4) for j in range_constexpr(4)]
        dws = []
        for b in range_constexpr(8):
            dst = Vec.from_elements([fx.Int32(0)], fx.Int32).bitcast(fx.Int16)
            for h in range_constexpr(2):
                src = Vec.from_elements([flat[2 * b + h]], fx.Int32).bitcast(
                    fx.BFloat16
                )
                dst = Vec(
                    _rocdl_ops.cvt_scalef32_pk_fp8_bf16(
                        Vec.make_type(2, fx.Int16),
                        fx.as_ir_value(dst),
                        fx.as_ir_value(src),
                        fx.as_ir_value(rs),
                        h == 1,
                    )
                )
            dws.append(dst.bitcast(fx.Int32)[0])
        row_dw = i32_H * (PACK_ROW_PER_HEAD // 4)
        pack_bytes = fx.Int64(i32_T) * fx.Int64(i32_H) * PACK_ROW_PER_HEAD
        packr = bo.create_buffer_resource_from_addr(
            arg_pack, num_records_bytes=pack_bytes
        )
        p_row = tok * row_dw + (kvh * HG + n) * (D // 4) + g * 8
        for h in range_constexpr(2):
            val = Vec.from_elements(dws[4 * h : 4 * h + 4], fx.Int32)
            bo.buffer_store(
                val, packr, p_row + h * 4, mask=tok < i32_T, cache_modifier=2
            )
        # the head's four scale bytes: one dword after the codes
        sdw = _xlane4_or(sb.to(fx.Int32) << (g * 8))
        bo.buffer_store(
            sdw,
            packr,
            tok * row_dw + i32_H * (D // 4) + kvh * HG + n,
            mask=(tok < i32_T) & (g == 0),
            cache_modifier=2,
        )
    else:
        outr = bo.create_buffer_resource_from_addr(
            arg_out,
            num_records_bytes=fx.Int64(i32_T) * fx.Int64(i32_H) * (D * 2),
        )
        o_row = (tok * i32_H + kvh * HG + n) * (D // 2) + g * 16
        for e in range_constexpr(4):
            val = Vec.from_elements(words[e], fx.Int32)
            bo.buffer_store(val, outr, o_row + e * 4, mask=tok < i32_T)


# FP8 sparse decode for high-concurrency TP4 verification on gfx950.
#
# Contiguous NVFP4 slabs supply the keys and values. For a partial final
# wave of workgroups, split only the tail. Above 704 rows, neighboring
# queries can share page loads through a two-query workgroup on eight
# XCDs. Use the four-query mapping if the topology is unavailable.

MAX_TAIL_SPLITS = 4
TOPK_QUAD = 16
DECODE_RAW = 20  # K data (8), K scales (2), V data (8), V scales (2)


def _page_reader(base, w, n, g):
    """One 18,432-byte NVFP4 slab. A zero-length resource masks inactive pages."""
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    k_row0 = w * KPW + 8 * (n // 4) + (n % 4)
    k_base_v = k_row0 * 16 + g * 4
    ksc_base_v = (_K_SC_OFF // 4) + k_row0 * 2 + (g // 2)
    k_sel = (g % 2) * 0x02020202 + 0x05040100

    v_base_v = (_V_PAY_OFF // 4) + (w * KPW + 8 * g) * 16 + n
    q_id = n % 4
    vs_tok0 = w * KPW + 8 * g + 2 * q_id
    vsc_base_v = (_V_SC_OFF // 4) + vs_tok0 * 2 + (n // 8)
    v_sel = ((n // 4) % 2) * 0x02020202 + 0x05010400

    def read(pg, live):
        slab = bo.create_buffer_resource_from_addr(
            base + fx.Int64(pg) * fx.Int64(_SLAB_BYTES),
            num_records_bytes=live.select(fx.Int64(_SLAB_BYTES), fx.Int64(0)),
        )

        def word(offset, extra):
            return fx.Int32(
                _buf_load_off(slab, offset, vec_width=1, soffset_bytes=extra)
            )

        kd0 = fx.Vector(_buf_load_off(slab, k_base_v, vec_width=4, soffset_bytes=0))
        kd1 = fx.Vector(_buf_load_off(slab, k_base_v, vec_width=4, soffset_bytes=256))
        ks0 = word(ksc_base_v, 0)
        ks1 = word(ksc_base_v, 32)
        values = [word(v_base_v, k * 64) for k in range_constexpr(8)]
        vs0 = word(vsc_base_v, 0)
        vs1 = word(vsc_base_v, 8)
        return (
            [kd0[i] for i in range_constexpr(4)]
            + [kd1[i] for i in range_constexpr(4)]
            + [ks0, ks1]
            + values
            + [vs0, vs1]
        )

    return read, k_sel, v_sel


def _table(lut, scale):
    entry = Vec.from_elements([fx.Int64(lut[scale])], fx.Int64).bitcast(fx.Int32)
    return entry[0], entry[1]


def _expand_values(raw, lane, selector, lut, *, prefetch):
    """Both schedules feed the same transposed FP8 values to the second MFMA."""
    both = _perm(raw[19], raw[18], selector)
    shift = fx.Int32(16 * ((lane % 4) // 2))
    vt = []
    for j in range_constexpr(4):
        sp = _quad_lane(both, j).shrui(shift)
        vt.append(_table(lut, sp & fx.Int32(0xFF)))
        vt.append(_table(lut, sp.shrui(fx.Int32(8)) & fx.Int32(0xFF)))
    if prefetch:
        all_tabs = Vec.from_elements(
            [vt[k][j] for k in range_constexpr(8) for j in range_constexpr(2)],
            fx.Int32,
        )
        all_tabs = Vec(
            _llvm.inline_asm(
                Vec.make_type(16, fx.Int32),
                [all_tabs.ir_value()],
                "",
                "=v,0,~{memory}",
                has_side_effects=True,
            )
        )
        vt = [
            [all_tabs[2 * k + j] for j in range_constexpr(2)]
            for k in range_constexpr(8)
        ]
    z = [_fp8_pair(raw[10 + k], *vt[k]) for k in range_constexpr(8)]
    words = [[fx.Int32(0), fx.Int32(0)] for _ in range_constexpr(8)]
    for par in range_constexpr(2):
        for half in range_constexpr(2):
            a, b, c, d = [z[4 * half + k][par] for k in range_constexpr(4)]
            u0 = _perm(b, a, fx.Int32(0x05010400))
            u1 = _perm(b, a, fx.Int32(0x07030602))
            v0 = _perm(d, c, fx.Int32(0x05010400))
            v1 = _perm(d, c, fx.Int32(0x07030602))
            vals = [
                _perm(v0, u0, fx.Int32(0x05040100)),
                _perm(v0, u0, fx.Int32(0x07060302)),
                _perm(v1, u1, fx.Int32(0x05040100)),
                _perm(v1, u1, fx.Int32(0x07060302)),
            ]
            for i in range_constexpr(4):
                words[par + 2 * i][half] = vals[i]
    return [Vec.from_elements(wd, fx.Int32).bitcast(fx.Int64)[0] for wd in words]


def _join4(vs):
    words = []
    for i in range_constexpr(4):
        v = Vec.from_elements([vs[i]], fx.Int64).bitcast(fx.Int32)
        words += [v[j] for j in range_constexpr(2)]
    return Vec.from_elements(words, fx.Int32)


def _pack_fp8_i64(x):
    words = []
    for i in range_constexpr(2):
        lo = _pk_fp8(x[4 * i], x[4 * i + 1], fx.Int32(_llvm.mlir_undef(T.i32)), False)
        words.append(_pk_fp8(x[4 * i + 2], x[4 * i + 3], lo, True))
    return Vec.from_elements(words, fx.Int32).bitcast(fx.Int64)[0]


def _store_out_sglang(
    arg_out, i32_rows, i32_stride_ob, i32_stride_oh, row, kvh, lane, acc, inv
):
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    n, g = lane % 16, lane // 16
    outr = bo.create_buffer_resource_from_addr(
        arg_out, num_records_bytes=fx.Int64(i32_rows) * fx.Int64(i32_stride_ob) * 2
    )
    o_row = (row * i32_stride_ob + (kvh * HG + n) * i32_stride_oh) // 2 + g * 16
    for e in range_constexpr(4):
        val = Vec.from_elements(
            [
                pk_bf16(acc[2 * j][e] * inv, acc[2 * j + 1][e] * inv)
                for j in range_constexpr(4)
            ],
            fx.Int32,
        )
        bo.buffer_store(val, outr, o_row + e * 4, mask=row < i32_rows, cache_modifier=1)


def _store_q_sglang(arg_qc, arg_qs, i32_rows, i32_tile, row, kvh, lane, acc, inv):
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    n, g = lane % 16, lane // 16
    words = [
        pk_bf16(acc[2 * j][e] * inv, acc[2 * j + 1][e] * inv)
        for e in range_constexpr(4)
        for j in range_constexpr(4)
    ]
    dws, sb_f = _mxfp8_group(words)
    sb_i8 = sb_f.to(fx.Int32).to(fx.Int8)
    k_row = fx.Int32(HG * D)
    head = kvh * HG + n
    k0 = head * D + g * 32
    rows16 = (i32_rows + 15) // 16 * 16
    qcr = bo.create_buffer_resource_from_addr(
        arg_qc, num_records_bytes=fx.Int64(rows16) * fx.Int64(k_row)
    )
    shuffled = i32_tile > 0
    off_t = (
        (row // 16) * (16 * k_row)
        + (k0 // 64) * 1024
        + ((k0 % 64) // 16) * 256
        + (row % 16) * 16
    ) // 4
    off_l = (row * k_row + k0) // 4
    off = shuffled.select(off_t, off_l)
    step = shuffled.select(fx.Int32(64), fx.Int32(4))
    for h in range_constexpr(2):
        val = Vec.from_elements(dws[4 * h : 4 * h + 4], fx.Int32)
        bo.buffer_store(val, qcr, off + h * step, mask=row < i32_rows, cache_modifier=1)
    gi = head * 4 + g
    s_off = (
        ((((row // 32) * (k_row // 256) + gi // 8) * 4 + gi % 4) * 16 + row % 16) * 2
        + (gi % 8) // 4
    ) * 2 + (row % 32) // 16
    rows32 = (i32_rows + 31) // 32 * 32
    qsr = bo.create_buffer_resource_from_addr(
        arg_qs, num_records_bytes=fx.Int64(rows32) * fx.Int64(k_row // 32)
    )
    bo.buffer_store(sb_i8, qsr, s_off, mask=row < i32_rows, cache_modifier=1)


@functools.cache
@launcher
def compile_sglang_fp8_sparse_decode(
    splits: int = 1,
    xcds: int = 8,
    quant: bool = True,
    tail: bool = False,
    prefetch: bool = False,
    xcd_group: int = 8,
):
    """Per-row FP8-MFMA NVFP4 sparse decode directly on SGLang's 18,432 B single-slab KV layout."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert splits >= 1 and (not tail or xcds > 0) and xcd_group in (1, 8)
    SPLITS, XCDS, TAIL, PREFETCH = splits, xcds, tail, prefetch
    XCD_GROUP = xcd_group
    PART_SCOPE = 0 if XCDS else AGENT_SCOPE
    name = (
        f"m31_fp8_sparse_decode_s{SPLITS}"
        + (f"_xcd{XCDS}" if XCDS else "")
        + (f"_xg{XCD_GROUP}" if (XCDS and XCD_GROUP != 8) else "")
        + ("_mxfp8" if quant else "_bf16")
        + ("_tail" if tail else "")
        + ("_pre" if prefetch else "")
    )

    @fx.struct
    class Shared:
        lut: fx.Array[fx.Int64, 256, 32]
        o: fx.Array[fx.Int32, NW * NDT * 64 * 4, 16]
        ml: fx.Array[fx.Float32, NW * 2 * 64, 16]
        ticket: fx.Array[fx.Int32, 4]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_max_topk: fx.Int32,
        i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32,
        i32_page_size: fx.Int32,
        i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32,
        i32_stride_ti_b: fx.Int32,
        i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32,
        i32_stride_ob: fx.Int32,
        i32_stride_oh: fx.Int32,
        i32_tile: fx.Int32,
        f32_c: fx.Float32,
        f32_v_scale: fx.Float32,
        arg_q: fx.Int64,
        arg_k_pay: fx.Int64,
        arg_r2t: fx.Int64,
        arg_topk: fx.Int64,
        arg_seq: fx.Int64,
        arg_slot_ids: fx.Int64,
        arg_lut: fx.Int64,
        arg_out: fx.Int64,
        arg_part: fx.Int64,
        arg_cnt: fx.Int64,
        arg_qc: fx.Int64,
        arg_qs: fx.Int64,
        i64_part_bytes: fx.Int64,
        i32_heavy: fx.Int32,
        i32_tpx: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        bx = fx.block_idx.x
        kvh = fx.Int32(0)
        lane = tx % 64
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        n, g = lane % 16, lane // 16

        split = fx.block_idx.z
        heavy_i = fx.Int32(0)
        tid_t = fx.Int32(0)
        if const_expr(TAIL):
            xcd = bx % XCDS
            heavy = bx < i32_heavy
            t_slot = (bx - i32_heavy) // XCDS
            tid_t = xcd * i32_tpx + t_slot // SPLITS
            pair_id = heavy.select(
                xcd * (i32_heavy // XCDS) + bx // XCDS, i32_heavy + tid_t
            )
            split = heavy.select(fx.Int32(0), t_slot % SPLITS)
            split = fx.Int32(fx.rocdl.readfirstlane(T.i32, split))
            tid_t = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid_t))
            heavy_i = fx.Int32(
                fx.rocdl.readfirstlane(T.i32, heavy.select(fx.Int32(1), fx.Int32(0)))
            )
            row = fx.Int32(fx.rocdl.readfirstlane(T.i32, pair_id))
        else:
            if const_expr(XCDS > 0 and XCD_GROUP == 8):
                xcd = bx % XCDS
                slot_x = bx // XCDS
                row = ((slot_x // 8) * XCDS + xcd) * 8 + (slot_x % 8)
            else:
                row = bx

        if row < i32_rows:
            # Load 256-entry NVFP4 -> E4M3 LUT into LDS offset 0 (256 threads x 8 B)
            lp = _global_i32_ptr(arg_lut)
            lut_w = Vec.from_elements(
                [fx.Int32(lp[tx * 2]), fx.Int32(lp[tx * 2 + 1])], fx.Int32
            )
            smem.lut.ptr[tx] = lut_w.bitcast(fx.Int64)[0]

            seq_p = _global_i32_ptr(arg_seq)
            sid_p = _global_i32_ptr(arg_slot_ids)
            topk_p = _global_i32_ptr(arg_topk)

            raw_seq = fx.Int32(seq_p[row])
            seq_len = (raw_seq < i32_max_kv_len).select(raw_seq, i32_max_kv_len)
            seq_len = fx.Int32(fx.rocdl.readfirstlane(T.i32, seq_len))

            raw_sid = fx.Int64(fx.Int32(sid_p[row]))
            ms64 = fx.Int64(i32_max_slots)
            sid = fx.Int32(
                fx.rocdl.readfirstlane(T.i32, ((raw_sid + ms64) % ms64).to(fx.Int32))
            )

            slot_ok = lane < i32_max_topk
            blk = fx.Int32(
                topk_p[
                    kvh * i32_stride_ti_h
                    + row * i32_stride_ti_b
                    + slot_ok.select(lane, fx.Int32(0))
                ]
            )
            nonneg_mask = fx.Int64(fx.rocdl.ballot(T.i64, slot_ok & (blk >= 0)))
            real_topk = fx.Int32(fx.math.ctpop(nonneg_mask).to(fx.Int32))
            c_tok = blk * BLK
            ok = (lane < real_topk) & (blk >= 0) & (c_tok < seq_len)

            r2t_idx = fx.Int64(sid) * fx.Int64(i32_stride_r2t_b) + fx.Int64(
                ok.select(c_tok, fx.Int32(0))
            )
            raw_base = _global_i64_i32_load(arg_r2t, r2t_idx)
            base_slot = ((fx.Int64(raw_base) + ms64) % ms64).to(fx.Int32)
            page_reg = ok.select(base_slot // i32_page_size, fx.Int32(0))
            nvalid_reg = ok.select(seq_len - c_tok, fx.Int32(0))

            vmask = fx.Int64(fx.rocdl.ballot(T.i64, ok))
            n_v = fx.Int32(fx.math.ctpop(vmask).to(fx.Int32))
            if const_expr(SPLITS > 1):
                below = (fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1)
                rank = fx.Int32(fx.math.ctpop(vmask & below).to(fx.Int32))
                chunk = (n_v + (SPLITS - 1)) // SPLITS
                if const_expr(TAIL):
                    chunk = (heavy_i == fx.Int32(1)).select(n_v, chunk)
                lo = split * chunk
                vmask = fx.Int64(
                    fx.rocdl.ballot(T.i64, ok & (rank >= lo) & (rank < lo + chunk))
                )
                n_v = fx.Int32(fx.math.ctpop(vmask).to(fx.Int32))

            # Load Q (BF16 -> E4M3 pair order)
            qr = bo.create_buffer_resource_from_addr(
                arg_q,
                num_records_bytes=fx.Int64(i32_rows) * fx.Int64(i32_stride_qb) * 2,
            )
            q_row = (row * i32_stride_qb + (kvh * HG + n) * i32_stride_qh) // 2 + g * 16
            qf = [
                fx.Vector(
                    bo.buffer_load(qr, q_row + ks * 4, vec_width=4, dtype=fx.Int32)
                )
                for ks in range_constexpr(NKS)
            ]
            q8_words = []
            for ks in range_constexpr(NKS):
                q8_words += _q_fp8x8([qf[ks][i] for i in range_constexpr(4)])
            q8 = Vec.from_elements(q8_words, fx.Int32)

            load_page, k_sel, v_sel = _page_reader(arg_k_pay, w, n, g)

            def dequant_k(raw):
                ks_packed = _perm(raw[9], raw[8], k_sel)
                kf = []
                for st in range_constexpr(2):
                    tabs = []
                    for grp in range_constexpr(2):
                        sb = ks_packed.shrui(fx.Int32(8 * (2 * st + grp))) & fx.Int32(
                            0xFF
                        )
                        tabs.append(_table(smem.lut.ptr, sb))
                    words = []
                    for ks in range_constexpr(NKS):
                        words += _fp8_pair(raw[st * 4 + ks], *tabs[ks // 2])
                    kf.append(Vec.from_elements(words, fx.Int32))
                return kf

            if const_expr(not PREFETCH):
                fx.gpu.barrier()

            zero4 = Vec.filled(4, 0.0, fx.Float32)
            neg_inf = fx.Float32(float("-inf"))
            tok_in_page = [w * KPW + 8 * g + i for i in range_constexpr(8)]
            first = (n_v > 0).select(
                fx.Int32(fx.math.cttz(vmask).to(fx.Int32)), fx.Int32(0)
            )

            def slot_at(mask):
                return (mask != fx.Int64(0)).select(
                    fx.Int32(fx.math.cttz(mask).to(fx.Int32)), first
                )

            def page_of(slot):
                return fx.Int32(fx.rocdl.readlane(T.i32, page_reg, slot))

            def attend(kf, vf, cur_nv, live, m_t, r_t, l_t, o_t):
                a = []
                for st in range_constexpr(2):
                    acc = _mfma_fp8_16x16x128(kf[st], q8, zero4)
                    a += [acc[e] for e in range_constexpr(4)]
                dead = live == fx.Int32(0)
                partial = cur_nv < fx.Int32(BLK)
                a = [
                    (dead | (partial & (tok_in_page[i] >= cur_nv))).select(
                        neg_inf, a[i]
                    )
                    for i in range_constexpr(8)
                ]
                mx = a[0]
                for i in range_constexpr(1, 8):
                    mx = _maxf_nn(mx, a[i])
                mc = _xlane4(mx, _maxf_nn) * f32_c
                r_new = _maxf_nn(r_t, mc)
                m_new = (mc == neg_inf).select(
                    m_t, _maxf_nn(mc, r_new - fx.Float32(REF_SPAN))
                )
                m_use = (m_new == neg_inf).select(fx.Float32(0.0), m_new)
                alpha = _exp2(m_t - m_use)
                p = [_exp2(fx.math.fma(x, f32_c, -m_use)) for x in a]
                ps = p[0]
                for i in range_constexpr(1, 8):
                    ps = ps + p[i]
                pf = _pack_fp8x8([x * fx.Float32(P_SCALE) for x in p])
                av = Vec.filled(4, alpha, fx.Float32)
                o_t = [
                    _mfma_fp8(vf[dt], pf, o_t[dt] * av) for dt in range_constexpr(NDT)
                ]
                return m_new, r_new, l_t * alpha + ps, o_t

            init = [vmask, neg_inf, fx.Float32(0.0)]
            init += [zero4 for _ in range_constexpr(NDT)]
            init += load_page(page_of(slot_at(vmask)), vmask != fx.Int64(0))
            if const_expr(PREFETCH):
                fx.gpu.barrier()
            init.append(neg_inf)
            n_st = 3 + NDT
            results = init
            for u, st_ in range(  # type: ignore[call-overload]
                fx.Index(0),
                fx.Index((n_v + 1) // 2),
                fx.Index(1),
                init=[fx.as_ir_value(x) for x in init],
            ):
                rem = fx.Int64(st_[0])
                m_t = fx.Float32(st_[1])
                l_t = fx.Float32(st_[2])
                o_t = [Vec(st_[3 + dt]) for dt in range_constexpr(NDT)]
                raw_a = [fx.Int32(st_[n_st + i]) for i in range_constexpr(DECODE_RAW)]
                r_t = fx.Float32(st_[n_st + DECODE_RAW])
                nv_a = fx.Int32(fx.rocdl.readlane(T.i32, nvalid_reg, slot_at(rem)))
                rem_b = rem & (rem - fx.Int64(1))
                raw_b = load_page(page_of(slot_at(rem_b)), rem_b != fx.Int64(0))
                fx.rocdl.sched_barrier(0)
                kf_a = dequant_k(raw_a)
                vf_a = _expand_values(raw_a, n, v_sel, smem.lut.ptr, prefetch=PREFETCH)
                rem_n = rem_b & (rem_b - fx.Int64(1))
                fx.rocdl.sched_barrier(0)
                raw_n = load_page(page_of(slot_at(rem_n)), rem_n != fx.Int64(0))
                fx.rocdl.sched_barrier(0)
                m_t, r_t, l_t, o_t = attend(
                    kf_a, vf_a, nv_a, fx.Int32(1), m_t, r_t, l_t, o_t
                )
                nv_b = fx.Int32(fx.rocdl.readlane(T.i32, nvalid_reg, slot_at(rem_b)))
                live_b = (rem_b != fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))
                kf_b = dequant_k(raw_b)
                vf_b = _expand_values(raw_b, n, v_sel, smem.lut.ptr, prefetch=PREFETCH)
                m_t, r_t, l_t, o_t = attend(
                    kf_b, vf_b, nv_b, live_b, m_t, r_t, l_t, o_t
                )
                state = [rem_n, m_t, l_t] + o_t + raw_n + [r_t]
                results = yield [fx.as_ir_value(x) for x in state]

            o_lds = fx.logical_divide(
                fx.make_view(
                    fx.recast_iter(fx.Int32, smem.o.ptr),
                    fx.make_layout(NW * NDT * 64 * 4, 1),
                ),
                fx.make_layout(4, 1),
            )
            lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            ml = smem.ml.ptr
            ml[(w * 2) * 64 + lane] = fx.Float32(results[1])
            ml[(w * 2 + 1) * 64 + lane] = fx.Float32(results[2])
            for dt in range_constexpr(NDT):
                r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                r.store(Vec(results[3 + dt]).bitcast(fx.Int32))
                fx.copy(
                    lds_atom, r, fx.slice(o_lds, (None, (w * NDT + dt) * 64 + lane))
                )
            fx.gpu.barrier()

            if w == 0:
                ms = [
                    fx.Float32(ml[(ww * 2) * 64 + lane]) for ww in range_constexpr(NW)
                ]
                big = ms[0]
                for ww in range_constexpr(1, NW):
                    big = _maxf_nn(big, ms[ww])
                big_raw = big
                big = (big == neg_inf).select(fx.Float32(0.0), big)
                wt = [
                    fx.Float32(fx.math.exp2(ms[ww] - big)) for ww in range_constexpr(NW)
                ]
                l_tot = fx.Float32(0.0)
                for ww in range_constexpr(NW):
                    l_tot = l_tot + fx.Float32(ml[(ww * 2 + 1) * 64 + lane]) * wt[ww]
                l_tot = _xlane4(l_tot, lambda x, y: x + y)
                acc = [zero4 for _ in range_constexpr(NDT)]
                for ww in range_constexpr(NW):
                    wv = Vec.filled(4, wt[ww], fx.Float32)
                    for dt in range_constexpr(NDT):
                        r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                        fx.copy(
                            lds_atom,
                            fx.slice(o_lds, (None, (ww * NDT + dt) * 64 + lane)),
                            r,
                        )
                        acc[dt] = acc[dt] + Vec(r.load()).bitcast(fx.Float32) * wv

                if const_expr(SPLITS > 1):
                    if const_expr(TAIL):
                        tid = tid_t
                        zsp = split
                        split_on = heavy_i == fx.Int32(0)
                    else:
                        tid = row
                        zsp = fx.block_idx.z
                        split_on = True
                    if split_on:
                        part_r = bo.create_buffer_resource_from_addr(
                            arg_part, num_records_bytes=i64_part_bytes
                        )
                        row_f = (tid * SPLITS + zsp) * 64 + lane
                        for dt in range_constexpr(NDT):
                            bo.buffer_store(
                                acc[dt].bitcast(fx.Int32),
                                part_r,
                                row_f * PART_F + dt * 4,
                                cache_modifier=PART_SCOPE,
                            )
                        bo.buffer_store(
                            Vec.from_elements([_bits(big_raw), _bits(l_tot)], fx.Int32),
                            part_r,
                            row_f * PART_F + NDT * 4,
                            cache_modifier=PART_SCOPE,
                        )
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        if lane == 0:
                            smem.ticket.ptr[0] = _global_atomic_add(
                                arg_cnt + fx.Int64(tid) * 4, 1
                            )
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                        if (
                            fx.Int32(
                                fx.rocdl.readfirstlane(
                                    T.i32, fx.Int32(smem.ticket.ptr[0])
                                )
                            )
                            == SPLITS - 1
                        ):
                            rows_f = [
                                (tid * SPLITS + sp) * 64 + lane
                                for sp in range_constexpr(SPLITS)
                            ]
                            mls = [
                                Vec(
                                    bo.buffer_load(
                                        part_r,
                                        rf * PART_F + NDT * 4,
                                        vec_width=2,
                                        dtype=fx.Int32,
                                        cache_modifier=PART_SCOPE,
                                    )
                                )
                                for rf in rows_f
                            ]
                            bigs = [_as_f32(x[0]) for x in mls]
                            top = bigs[0]
                            for sp in range_constexpr(1, SPLITS):
                                top = _maxf_nn(top, bigs[sp])
                            top = (top == neg_inf).select(fx.Float32(0.0), top)
                            ws = [fx.Float32(fx.math.exp2(b - top)) for b in bigs]
                            l_all = fx.Float32(0.0)
                            for sp in range_constexpr(SPLITS):
                                l_all = l_all + _as_f32(mls[sp][1]) * ws[sp]
                            inv_all = (l_all > fx.Float32(0.0)).select(
                                f32_v_scale / (l_all * fx.Float32(P_SCALE)),
                                fx.Float32(0.0),
                            )
                            acc_all = [zero4 for _ in range_constexpr(NDT)]
                            for sp in range_constexpr(SPLITS):
                                wv = Vec.filled(4, ws[sp], fx.Float32)
                                for dt in range_constexpr(NDT):
                                    pvec = Vec(
                                        bo.buffer_load(
                                            part_r,
                                            rows_f[sp] * PART_F + dt * 4,
                                            vec_width=4,
                                            dtype=fx.Int32,
                                            cache_modifier=PART_SCOPE,
                                        )
                                    ).bitcast(fx.Float32)
                                    acc_all[dt] = acc_all[dt] + pvec * wv
                            if const_expr(quant):
                                _store_q_sglang(
                                    arg_qc,
                                    arg_qs,
                                    i32_rows,
                                    i32_tile,
                                    row,
                                    kvh,
                                    lane,
                                    acc_all,
                                    inv_all,
                                )
                            else:
                                _store_out_sglang(
                                    arg_out,
                                    i32_rows,
                                    i32_stride_ob,
                                    i32_stride_oh,
                                    row,
                                    kvh,
                                    lane,
                                    acc_all,
                                    inv_all,
                                )
                            if lane == 0:
                                cnt_p = _global_i32_ptr(arg_cnt + fx.Int64(tid) * 4)
                                cnt_p[0] = fx.Int32(0)
                    if const_expr(TAIL):
                        if heavy_i == fx.Int32(1):
                            inv = (l_tot > fx.Float32(0.0)).select(
                                f32_v_scale / (l_tot * fx.Float32(P_SCALE)),
                                fx.Float32(0.0),
                            )
                            if const_expr(quant):
                                _store_q_sglang(
                                    arg_qc,
                                    arg_qs,
                                    i32_rows,
                                    i32_tile,
                                    row,
                                    kvh,
                                    lane,
                                    acc,
                                    inv,
                                )
                            else:
                                _store_out_sglang(
                                    arg_out,
                                    i32_rows,
                                    i32_stride_ob,
                                    i32_stride_oh,
                                    row,
                                    kvh,
                                    lane,
                                    acc,
                                    inv,
                                )
                else:
                    inv = (l_tot > fx.Float32(0.0)).select(
                        f32_v_scale / (l_tot * fx.Float32(P_SCALE)), fx.Float32(0.0)
                    )
                    if const_expr(quant):
                        _store_q_sglang(
                            arg_qc, arg_qs, i32_rows, i32_tile, row, kvh, lane, acc, inv
                        )
                    else:
                        _store_out_sglang(
                            arg_out,
                            i32_rows,
                            i32_stride_ob,
                            i32_stride_oh,
                            row,
                            kvh,
                            lane,
                            acc,
                            inv,
                        )

    @flyc.jit
    def launch(
        i32_rows: fx.Int32,
        i32_max_topk: fx.Int32,
        i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32,
        i32_page_size: fx.Int32,
        i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32,
        i32_stride_ti_b: fx.Int32,
        i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32,
        i32_stride_ob: fx.Int32,
        i32_stride_oh: fx.Int32,
        i32_tile: fx.Int32,
        f32_c: fx.Float32,
        f32_v_scale: fx.Float32,
        arg_q: fx.Int64,
        arg_k_pay: fx.Int64,
        arg_r2t: fx.Int64,
        arg_topk: fx.Int64,
        arg_seq: fx.Int64,
        arg_slot_ids: fx.Int64,
        arg_lut: fx.Int64,
        arg_out: fx.Int64,
        arg_part: fx.Int64,
        arg_cnt: fx.Int64,
        arg_qc: fx.Int64,
        arg_qs: fx.Int64,
        i64_part_bytes: fx.Int64,
        i32_gx: fx.Int32,
        i32_heavy: fx.Int32,
        i32_tpx: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_rows,
            i32_max_topk,
            i32_max_kv_len,
            i32_max_slots,
            i32_page_size,
            i32_stride_r2t_b,
            i32_stride_ti_h,
            i32_stride_ti_b,
            i32_stride_qb,
            i32_stride_qh,
            i32_stride_ob,
            i32_stride_oh,
            i32_tile,
            f32_c,
            f32_v_scale,
            arg_q,
            arg_k_pay,
            arg_r2t,
            arg_topk,
            arg_seq,
            arg_slot_ids,
            arg_lut,
            arg_out,
            arg_part,
            arg_cnt,
            arg_qc,
            arg_qs,
            i64_part_bytes,
            i32_heavy,
            i32_tpx,
        ).launch(
            grid=(i32_gx, 1, 1) if TAIL else (i32_gx, 1, SPLITS),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


@functools.cache
@launcher
def compile_sglang_fp8_sparse_group(*, quant: bool, xcds: int):
    """Share page loads across two queries per workgroup, or four without swizzling."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    XCD_SWIZ = xcds == 8
    TPW = 2 if XCD_SWIZ else 4
    ACTIVE_LANES = TPW * TOPK_QUAD
    ROUNDS = TPW // 2
    DT_PER_ROUND = NDT // ROUNDS
    O_SLOTS = NW * TPW * DT_PER_ROUND * 64
    name = (
        f"m31_fp8_sparse_t{TPW}"
        + (f"_xcd{xcds}" if XCD_SWIZ else "")
        + ("_mxfp8" if quant else "_bf16")
    )

    @fx.struct
    class Shared:
        lut: fx.Array[fx.Int64, 256, 32]
        o: fx.Array[fx.Int32, O_SLOTS * 4, 16]
        ml: fx.Array[fx.Float32, NW * TPW * 2 * 64, 16]
        ticket: fx.Array[fx.Int32, NW, 16]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_max_topk: fx.Int32,
        i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32,
        i32_page_size: fx.Int32,
        i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32,
        i32_stride_ti_b: fx.Int32,
        i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32,
        i32_stride_ob: fx.Int32,
        i32_stride_oh: fx.Int32,
        i32_tile: fx.Int32,
        f32_c: fx.Float32,
        f32_v_scale: fx.Float32,
        arg_q: fx.Int64,
        arg_k_pay: fx.Int64,
        arg_r2t: fx.Int64,
        arg_topk: fx.Int64,
        arg_seq: fx.Int64,
        arg_slot_ids: fx.Int64,
        arg_lut: fx.Int64,
        arg_out: fx.Int64,
        arg_qc: fx.Int64,
        arg_qs: fx.Int64,
        i32_n_wg: fx.Int32,
        i32_per_xcd: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        raw_bx = fx.block_idx.x
        if const_expr(XCD_SWIZ):
            bidx = (raw_bx % fx.Int32(8)) * i32_per_xcd + (raw_bx // fx.Int32(8))
        else:
            bidx = raw_bx

        if bidx < i32_n_wg:
            kvh = fx.Int32(0)
            lane = tx % 64
            w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            n, g = lane % 16, lane // 16

            lp = _global_i32_ptr(arg_lut)
            lut_w = Vec.from_elements(
                [fx.Int32(lp[tx * 2]), fx.Int32(lp[tx * 2 + 1])], fx.Int32
            )
            smem.lut.ptr[tx] = lut_w.bitcast(fx.Int64)[0]

            seq_p = _global_i32_ptr(arg_seq)
            sid_p = _global_i32_ptr(arg_slot_ids)
            topk_p = _global_i32_ptr(arg_topk)
            ms64 = fx.Int64(i32_max_slots)
            neg_inf = fx.Float32(float("-inf"))

            lds = fx.logical_divide(
                fx.make_view(
                    fx.recast_iter(fx.Int32, smem.o.ptr), fx.make_layout(O_SLOTS * 4, 1)
                ),
                fx.make_layout(4, 1),
            )
            lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            qr = bo.create_buffer_resource_from_addr(
                arg_q,
                num_records_bytes=fx.Int64(i32_rows) * fx.Int64(i32_stride_qb) * 2,
            )
            qp = fx.recast_iter(fx.Int64, smem.o.ptr)

            diag, lim = [], []
            for t in range_constexpr(TPW):
                tok_g = bidx * TPW + t
                ok_t = tok_g < i32_rows
                tc = ok_t.select(tok_g, fx.Int32(0))
                raw_seq = fx.Int32(seq_p[tc])
                sl = (raw_seq < i32_max_kv_len).select(raw_seq, i32_max_kv_len)
                sl = ok_t.select(sl, fx.Int32(0))
                has_tok = sl > fx.Int32(0)
                pos = has_tok.select(sl - fx.Int32(1), fx.Int32(0))
                raw_sid = fx.Int64(fx.Int32(sid_p[tc]))
                sid_t = ((raw_sid + ms64) % ms64).to(fx.Int32)
                r2t_diag = fx.Int64(sid_t) * fx.Int64(i32_stride_r2t_b) + fx.Int64(
                    (pos // BLK) * BLK
                )
                raw_db = _global_i64_i32_load(arg_r2t, r2t_diag)
                d_pg = (
                    ((fx.Int64(raw_db) + ms64) % ms64).to(fx.Int32)
                ) // i32_page_size
                diag.append(
                    fx.Int32(
                        fx.rocdl.readfirstlane(
                            T.i32, has_tok.select(d_pg, fx.Int32(-2))
                        )
                    )
                )
                lim.append(
                    fx.Int32(
                        fx.rocdl.readfirstlane(
                            T.i32, has_tok.select(pos % BLK - w * KPW, fx.Int32(-1))
                        )
                    )
                )

            if w < fx.Int32(TPW):
                tok_q = bidx * TPW + w
                tc_q = (tok_q < i32_rows).select(tok_q, fx.Int32(0))
                q_row = (
                    tc_q * i32_stride_qb + (kvh * HG + n) * i32_stride_qh
                ) // 2 + g * 16
                for ks in range_constexpr(NKS):
                    vals = (
                        Vec(
                            bo.buffer_load(
                                qr, q_row + ks * 4, vec_width=4, dtype=fx.Int32
                            )
                        )
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                    )
                    packed = _pack_fp8_i64(
                        [
                            vals[j]
                            .maximumf(fx.Float32(-448.0))
                            .minimumf(fx.Float32(448.0))
                            for j in (0, 2, 4, 6, 1, 3, 5, 7)
                        ]
                    )
                    qp[(w * NKS + ks) * 64 + lane] = packed
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()

            load_page, k_sel, v_sel = _page_reader(arg_k_pay, w, n, g)

            lane_in = lane < fx.Int32(ACTIVE_LANES)
            lane_c = lane_in.select(lane, fx.Int32(0))
            lane_tok = bidx * TPW + lane_c // TOPK_QUAD
            lane_slot = lane_c % TOPK_QUAD
            lane_tok_ok = lane_in & (lane_tok < i32_rows)
            lane_tc = lane_tok_ok.select(lane_tok, fx.Int32(0))
            l_raw_seq = fx.Int32(seq_p[lane_tc])
            l_seq = (l_raw_seq < i32_max_kv_len).select(l_raw_seq, i32_max_kv_len)
            l_raw_sid = fx.Int64(fx.Int32(sid_p[lane_tc]))
            l_sid = ((l_raw_sid + ms64) % ms64).to(fx.Int32)
            blk = fx.Int32(
                topk_p[
                    kvh * i32_stride_ti_h
                    + lane_tc * i32_stride_ti_b
                    + (lane_slot < i32_max_topk).select(lane_slot, fx.Int32(0))
                ]
            )
            c_tok = blk * BLK
            lane_blk_ok = (
                lane_tok_ok & (lane_slot < i32_max_topk) & (blk >= 0) & (c_tok < l_seq)
            )
            r2t_l = fx.Int64(l_sid) * fx.Int64(i32_stride_r2t_b) + fx.Int64(
                lane_blk_ok.select(c_tok, fx.Int32(0))
            )
            raw_lb = _global_i64_i32_load(arg_r2t, r2t_l)
            l_pg = (((fx.Int64(raw_lb) + ms64) % ms64).to(fx.Int32)) // i32_page_size
            lane_page = lane_blk_ok.select(l_pg, fx.Int32(-1))

            valid = fx.Int64(fx.rocdl.ballot(T.i64, lane_page >= 0))
            first = (valid != fx.Int64(0)).select(
                fx.Int32(fx.math.cttz(valid).to(fx.Int32)), fx.Int32(0)
            )

            def page_at_g(mask):
                idx = (mask != fx.Int64(0)).select(
                    fx.Int32(fx.math.cttz(mask).to(fx.Int32)), first
                )
                pg = fx.Int32(fx.rocdl.readlane(T.i32, lane_page, idx))
                return (pg >= 0).select(pg, fx.Int32(0))

            page0 = page_at_g(valid)
            raw0 = load_page(page0, valid != fx.Int64(0))
            fx.rocdl.sched_barrier(0)

            def dequant_g(raw):
                ks_packed = _perm(raw[9], raw[8], k_sel)
                kt = [
                    _table(
                        smem.lut.ptr, ks_packed.shrui(fx.Int32(8 * i)) & fx.Int32(0xFF)
                    )
                    for i in range_constexpr(4)
                ]
                kf = [
                    [
                        Vec.from_elements(
                            _fp8_pair(raw[st * 4 + ks], *kt[st * 2 + ks // 2]), fx.Int32
                        ).bitcast(fx.Int64)[0]
                        for ks in range_constexpr(NKS)
                    ]
                    for st in range_constexpr(2)
                ]
                vf = _expand_values(raw, n, v_sel, smem.lut.ptr, prefetch=False)
                return kf, vf

            zero4 = Vec.filled(4, 0.0, fx.Float32)
            key_off = [
                8 * g + 4 * st + e
                for st in range_constexpr(2)
                for e in range_constexpr(4)
            ]
            q_all = [
                [
                    fx.Int64(qp[(t * NKS + ks) * 64 + lane])
                    for ks in range_constexpr(NKS)
                ]
                for t in range_constexpr(TPW)
            ]

            hit_mask = fx.Int64((1 << TOPK_QUAD) - 1)
            init = [valid, page0]
            init += [neg_inf for _ in range_constexpr(TPW)]
            init += [fx.Float32(0.0) for _ in range_constexpr(TPW)]
            init += [zero4 for _ in range_constexpr(TPW * NDT)]
            init += raw0
            init += [neg_inf for _ in range_constexpr(TPW)]
            n_st = 2 + 2 * TPW + TPW * NDT
            results = init
            rem_test = valid
            while rem_test != fx.Int64(0):
                st_ = results
                rem = fx.Int64(st_[0])
                page = fx.Int32(st_[1])
                m = [fx.Float32(st_[2 + t]) for t in range_constexpr(TPW)]
                l_run = [fx.Float32(st_[2 + TPW + t]) for t in range_constexpr(TPW)]
                o = [
                    [
                        Vec(st_[2 + 2 * TPW + t * NDT + dt])
                        for dt in range_constexpr(NDT)
                    ]
                    for t in range_constexpr(TPW)
                ]
                raw = [fx.Int32(st_[n_st + i]) for i in range_constexpr(DECODE_RAW)]
                r_run = [
                    fx.Float32(st_[n_st + DECODE_RAW + t]) for t in range_constexpr(TPW)
                ]

                duplicates = fx.Int64(fx.rocdl.ballot(T.i64, lane_page == page))
                rem = rem & ~duplicates
                page_next = page_at_g(rem)
                raw_next = load_page(page_next, rem != fx.Int64(0))
                kf, vf = dequant_g(raw)
                hits = duplicates
                for t in range_constexpr(TPW):
                    m_t, r_t, l_t, o_t = m[t], r_run[t], l_run[t], o[t]
                    if (hits.shrui(fx.Int64(TOPK_QUAD * t)) & hit_mask) != fx.Int64(0):
                        qf = q_all[t]
                        a = []
                        for st in range_constexpr(2):
                            acc_k = _mfma_fp8_16x16x128(
                                _join4(kf[st]), _join4(qf), zero4
                            )
                            a += [acc_k[e] for e in range_constexpr(4)]
                        if page == diag[t]:
                            a = [
                                (key_off[i] <= lim[t]).select(a[i], neg_inf)
                                for i in range_constexpr(8)
                            ]
                        mx = a[0]
                        for i in range_constexpr(1, 8):
                            mx = _maxf_nn(mx, a[i])
                        mc = _xlane4(mx, _maxf_nn) * f32_c
                        r_t = _maxf_nn(r_t, mc)
                        m_new = (mc == neg_inf).select(
                            m_t, _maxf_nn(mc, r_t - fx.Float32(REF_SPAN))
                        )
                        m_use = (m_new == neg_inf).select(fx.Float32(0.0), m_new)
                        alpha = _exp2(m_t - m_use)
                        p = [_exp2(fx.math.fma(x, f32_c, -m_use)) for x in a]
                        ps = p[0]
                        for i in range_constexpr(1, 8):
                            ps = ps + p[i]
                        l_t = l_t * alpha + ps
                        pf = _pack_fp8_i64([x * fx.Float32(P_SCALE) for x in p])
                        av = Vec.filled(4, alpha, fx.Float32)
                        o_t = [
                            _mfma_fp8(vf[dt], pf, o_t[dt] * av)
                            for dt in range_constexpr(NDT)
                        ]
                        m_t = m_new
                    m[t], r_run[t], l_run[t], o[t] = m_t, r_t, l_t, o_t
                results = (
                    [rem, page_next]
                    + m
                    + l_run
                    + [x for tok_o in o for x in tok_o]
                    + raw_next
                    + r_run
                )
                rem_test = rem

            ml = smem.ml.ptr
            for t in range_constexpr(TPW):
                ml[((w * TPW + t) * 2) * 64 + lane] = fx.Float32(results[2 + t])
                ml[((w * TPW + t) * 2 + 1) * 64 + lane] = fx.Float32(
                    results[2 + TPW + t]
                )
            fx.gpu.barrier()

            acc = [zero4 for _ in range_constexpr(NDT)]
            t_owner = (w < fx.Int32(TPW)).select(w, fx.Int32(0))
            ms = [
                fx.Float32(ml[((ww * TPW + t_owner) * 2) * 64 + lane])
                for ww in range_constexpr(NW)
            ]
            big_raw = ms[0]
            for ww in range_constexpr(1, NW):
                big_raw = _maxf_nn(big_raw, ms[ww])
            big = (big_raw == neg_inf).select(fx.Float32(0.0), big_raw)
            wt = [fx.Float32(fx.math.exp2(ms[ww] - big)) for ww in range_constexpr(NW)]
            l_tot = fx.Float32(0.0)
            for ww in range_constexpr(NW):
                l_tot = (
                    l_tot
                    + fx.Float32(ml[((ww * TPW + t_owner) * 2 + 1) * 64 + lane])
                    * wt[ww]
                )
            l_tot = _xlane4(l_tot, lambda a, b: a + b)

            for rnd in range_constexpr(ROUNDS):
                for tt in range_constexpr(TPW):
                    for dd in range_constexpr(DT_PER_ROUND):
                        dt = rnd * DT_PER_ROUND + dd
                        r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                        ri = 2 + 2 * TPW + tt * NDT + dt
                        r.store(Vec(results[ri]).bitcast(fx.Int32))
                        fx.copy(
                            lds_atom,
                            r,
                            fx.slice(
                                lds,
                                (
                                    None,
                                    ((w * TPW + tt) * DT_PER_ROUND + dd) * 64 + lane,
                                ),
                            ),
                        )
                fx.gpu.barrier()
                if w < fx.Int32(TPW):
                    for ww in range_constexpr(NW):
                        wv = Vec.filled(4, wt[ww], fx.Float32)
                        for dd in range_constexpr(DT_PER_ROUND):
                            dt = rnd * DT_PER_ROUND + dd
                            r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                            o_tile = (
                                (ww * TPW + t_owner) * DT_PER_ROUND + dd
                            ) * 64 + lane
                            fx.copy(lds_atom, fx.slice(lds, (None, o_tile)), r)
                            acc[dt] = acc[dt] + Vec(r.load()).bitcast(fx.Float32) * wv
                if const_expr(ROUNDS > 1) and const_expr(rnd == 0):
                    fx.gpu.barrier()

            if w < fx.Int32(TPW):
                tok = bidx * TPW + w
                if tok < i32_rows:
                    inv = (l_tot > fx.Float32(0.0)).select(
                        f32_v_scale / (l_tot * fx.Float32(P_SCALE)), fx.Float32(0.0)
                    )
                    if const_expr(quant):
                        _store_q_sglang(
                            arg_qc,
                            arg_qs,
                            i32_rows,
                            i32_tile,
                            tok,
                            kvh,
                            lane,
                            acc,
                            inv,
                        )
                    else:
                        _store_out_sglang(
                            arg_out,
                            i32_rows,
                            i32_stride_ob,
                            i32_stride_oh,
                            tok,
                            kvh,
                            lane,
                            acc,
                            inv,
                        )

    @flyc.jit
    def launch(
        i32_rows: fx.Int32,
        i32_max_topk: fx.Int32,
        i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32,
        i32_page_size: fx.Int32,
        i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32,
        i32_stride_ti_b: fx.Int32,
        i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32,
        i32_stride_ob: fx.Int32,
        i32_stride_oh: fx.Int32,
        i32_tile: fx.Int32,
        f32_c: fx.Float32,
        f32_v_scale: fx.Float32,
        arg_q: fx.Int64,
        arg_k_pay: fx.Int64,
        arg_r2t: fx.Int64,
        arg_topk: fx.Int64,
        arg_seq: fx.Int64,
        arg_slot_ids: fx.Int64,
        arg_lut: fx.Int64,
        arg_out: fx.Int64,
        arg_qc: fx.Int64,
        arg_qs: fx.Int64,
        i32_gx: fx.Int32,
        i32_n_wg: fx.Int32,
        i32_per_xcd: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_rows,
            i32_max_topk,
            i32_max_kv_len,
            i32_max_slots,
            i32_page_size,
            i32_stride_r2t_b,
            i32_stride_ti_h,
            i32_stride_ti_b,
            i32_stride_qb,
            i32_stride_qh,
            i32_stride_ob,
            i32_stride_oh,
            i32_tile,
            f32_c,
            f32_v_scale,
            arg_q,
            arg_k_pay,
            arg_r2t,
            arg_topk,
            arg_seq,
            arg_slot_ids,
            arg_lut,
            arg_out,
            arg_qc,
            arg_qs,
            i32_n_wg,
            i32_per_xcd,
        ).launch(grid=(i32_gx, 1, 1), block=(64 * NW, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


def _tail_schedule(rows: int, topk: int, cus: int, xcds: int):
    heavy = (rows // cus) * cus
    tail = rows - heavy
    if tail == 0:
        return heavy, 0, 1, heavy
    best_cost, best_s = None, 1
    for s in range(1, MAX_TAIL_SPLITS + 1):
        per = -(-topk // s)
        if s > 1 and per < 2:
            break
        rounds = -(-(tail * s) // cus)
        cost = rounds * (per + (1 if s > 1 else 0))
        if best_cost is None or cost < best_cost:
            best_cost, best_s = cost, s
    tpx = -(-tail // xcds)
    return heavy, tpx, best_s, heavy + xcds * tpx * best_s


def _schedule(rows: int, cus: int, xcds: int):
    """Keep full waves of workgroups intact and split only tail rows."""
    if xcds == 8 and cus < rows <= 408:
        heavy, tpx, splits, gx = _tail_schedule(rows, TOPK_QUAD, cus, xcds)
        if splits > 1:
            return heavy, tpx, splits, gx
    gx = ((rows + 63) // 64) * 64 if xcds else rows
    return 0, 0, 1, gx


def maybe_alloc_fp8_scratch(rows: int, device: torch.device):
    """Reserve split-tail storage for one stream or one captured forward.

    Complete workgroups never touch the scratch. Each tail row gets one
    counter and one 64-lane partial sum per split. Pad tail rows to the
    number of XCDs because the kernel uses a round-robin launch grid.
    """
    if not 257 <= rows <= 408:
        return None
    xcds = initialize_xcd_topology()
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    _, tpx, splits, _ = _schedule(rows, cus, xcds)
    if splits == 1:
        return None
    size = xcds * tpx
    part = torch.empty(size * splits * 64 * PART_F, dtype=torch.float32, device=device)
    cnt = torch.zeros(size, dtype=torch.int32, device=device)
    return part, cnt


# Sparse NVFP4 decode with one, two, four or eight chunks per row.
#
# A single chunk streams consecutive pages directly. For multiple chunks
# the grid keeps a row on one XCD. Its last workgroup combines partial sums
# and resets the cache-line-aligned counter. Each graph owns its scratch.

_PART_STRIDE_DW = (
    20  # 16 BF16-pair dwords + 2 (big, l_sum) dwords + 2 pad = 80 B/lane (16B aligned)
)
_CNT_STRIDE_DW = (
    32  # 128 B cache-line-isolated per-row counter (zero cross-XCD false sharing)
)
_SC0_L2 = (
    0x01  # gfx950 aux: bit0=sc0 (bypass vL1D, hit shared XCD-L2 when splits share XCD)
)


def _atomic_l2_xchg(addr_i64, value):
    """XCD-L2 coherent atomicrmw xchg (same-XCD splits when ROWS_PER_XCD=1)."""
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.xchg,
            _global_i32_ptr(addr_i64).llvm_ptr,
            fx.Int32(value).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        ).result
    )


def stock_chunks_for(batch_size: int, max_topk: int = 16) -> int:
    target = max(1, min(8, max_topk, 256 // max(1, batch_size)))
    return 1 << (target.bit_length() - 1)


def alloc_fused_scratch(max_rows: int, splits: int, device):
    """Allocate dedicated per-graph / per-stream scratch buffers `(part, cnt)`.
    Each row's arrival counter sits on its own 128-byte cache line (`shape=(max_rows, 32)`),
    zero-initialized once and reset by the last arriving workgroup.
    """
    part = torch.empty(
        (max_rows * splits * 64 * _PART_STRIDE_DW,), dtype=torch.int32, device=device
    )
    cnt = torch.zeros((max_rows, _CNT_STRIDE_DW), dtype=torch.int32, device=device)
    return part, cnt


_STREAM_SCRATCH = {}


def _get_owned_scratch(rows: int, splits: int, device, stream):
    if torch.cuda.is_current_stream_capturing():
        # Fresh private allocation owned by this CUDA graph's memory pool (no cross-graph aliasing)
        return alloc_fused_scratch(rows, splits, device)
    key = (device, int(stream.cuda_stream), splits)
    cur = _STREAM_SCRATCH.get(key)
    need_part = rows * splits * 64 * _PART_STRIDE_DW
    if cur is None or cur[0].numel() < need_part or cur[1].shape[0] < rows:
        cur = alloc_fused_scratch(max(rows, 256), splits, device)
        _STREAM_SCRATCH[key] = cur
    return cur


@functools.cache
@launcher
def compile_fused_sparse_decode(
    *,
    splits: int = 2,
    single_slab: bool = True,
    quant: bool = True,
    select16: bool = False,
):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert splits in (1, 2, 4, 8)
    XCDS = 8
    ROWS_PER_XCD = 1 if splits in (4, 8) else 8
    RAW = 20
    name = (
        f"m31_fused_s{splits}"
        + ("_slab" if single_slab else "_4buf")
        + ("_mxfp8" if quant else "_bf16")
        + ("_sel16" if select16 else "")
    )

    if select16:

        @fx.struct
        class Shared:
            o: fx.Array[fx.Int32, NW * NDT * 64 * 4, 16]
            ml: fx.Array[fx.Float32, NW * 2 * 64, 16]
            ticket: fx.Array[fx.Int32, 4, 16]
            cand: fx.Array[fx.Int32, CAND_DWORDS, 16]
            sel: fx.Array[fx.Int32, SEL_DWORDS, 16]
            tmp: fx.Array[fx.Int32, 260, 16]
    else:

        @fx.struct
        class Shared:
            o: fx.Array[fx.Int32, NW * NDT * 64 * 4, 16]
            ml: fx.Array[fx.Float32, NW * 2 * 64, 16]
            ticket: fx.Array[fx.Int32, 4, 16]

    def store_words_bf16(
        arg_out, i32_rows, i32_stride_ob, i32_stride_oh, row, kvh, lane, words
    ):
        n, g = lane % 16, lane // 16
        outr = bo.create_buffer_resource_from_addr(
            arg_out, num_records_bytes=fx.Int64(i32_rows) * fx.Int64(i32_stride_ob) * 2
        )
        o_row = (row * i32_stride_ob + (kvh * HG + n) * i32_stride_oh) // 2 + g * 16
        for e in range_constexpr(4):
            val = Vec.from_elements(words[4 * e : 4 * e + 4], fx.Int32)
            bo.buffer_store(
                val, outr, o_row + e * 4, mask=row < i32_rows, cache_modifier=1
            )

    def store_words_q(arg_qc, arg_qs, i32_rows, i32_H, i32_tile, row, kvh, lane, words):
        n, g = lane % 16, lane // 16
        dws, sb_f = _mxfp8_group(words)
        sb_i8 = sb_f.to(fx.Int32).to(fx.Int8)
        k_row = i32_H * D
        head = kvh * HG + n
        k0 = head * D + g * 32
        rows16 = (i32_rows + 15) // 16 * 16
        qcr = bo.create_buffer_resource_from_addr(
            arg_qc, num_records_bytes=fx.Int64(rows16) * fx.Int64(k_row)
        )
        shuffled = i32_tile > 0
        off_t = (
            (row // 16) * (16 * k_row)
            + (k0 // 64) * 1024
            + ((k0 % 64) // 16) * 256
            + (row % 16) * 16
        ) // 4
        off_l = (row * k_row + k0) // 4
        off = shuffled.select(off_t, off_l)
        step = shuffled.select(fx.Int32(64), fx.Int32(4))
        for h in range_constexpr(2):
            val = Vec.from_elements(dws[4 * h : 4 * h + 4], fx.Int32)
            bo.buffer_store(
                val, qcr, off + h * step, mask=row < i32_rows, cache_modifier=1
            )
        gi = head * 4 + g
        s_off = (
            ((((row // 32) * (k_row // 256) + gi // 8) * 4 + gi % 4) * 16 + row % 16)
            * 2
            + (gi % 8) // 4
        ) * 2 + (row % 32) // 16
        rows32 = (i32_rows + 31) // 32 * 32
        qsr = bo.create_buffer_resource_from_addr(
            arg_qs, num_records_bytes=fx.Int64(rows32) * fx.Int64(k_row // 32)
        )
        bo.buffer_store(sb_i8, qsr, s_off, mask=row < i32_rows, cache_modifier=1)

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_max_topk: fx.Int32,
        i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32,
        i32_page_size: fx.Int32,
        i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32,
        i32_stride_ti_b: fx.Int32,
        i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32,
        i32_pay_page: fx.Int32,
        i32_pay_head: fx.Int32,
        i32_sc_page: fx.Int32,
        i32_sc_head: fx.Int32,
        i32_stride_ob: fx.Int32,
        i32_stride_oh: fx.Int32,
        i32_tile: fx.Int32,
        f32_qk_scale: fx.Float32,
        f32_v_scale: fx.Float32,
        arg_q: fx.Int64,
        arg_k_pay: fx.Int64,
        arg_k_sc: fx.Int64,
        arg_v_pay: fx.Int64,
        arg_v_sc: fx.Int64,
        arg_r2t: fx.Int64,
        arg_topk: fx.Int64,
        arg_seq: fx.Int64,
        arg_slot_ids: fx.Int64,
        arg_out: fx.Int64,
        arg_qc: fx.Int64,
        arg_qs: fx.Int64,
        arg_part: fx.Int64,
        arg_cnt: fx.Int64,
        i64_pay_bytes: fx.Int64,
        i64_sc_bytes: fx.Int64,
        i64_part_bytes: fx.Int64,
        arg_score: fx.Int64,
        arg_final_seq: fx.Int64,
        i64_s_row: fx.Int64,
        i32_width: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        bx = fx.block_idx.x
        kvh = fx.block_idx.y
        lane = tx % 64
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        n, g = lane % 16, lane // 16

        xcd = bx % XCDS
        slot_x = bx // XCDS
        if const_expr(splits == 1):
            cid = fx.Int32(0)
            row = ((slot_x // ROWS_PER_XCD) * XCDS + xcd) * ROWS_PER_XCD + (
                slot_x % ROWS_PER_XCD
            )
        else:
            cid = slot_x % splits
            r_slot = slot_x // splits
            row = ((r_slot // ROWS_PER_XCD) * XCDS + xcd) * ROWS_PER_XCD + (
                r_slot % ROWS_PER_XCD
            )

        if row < i32_rows:
            seq_p = _global_i32_ptr(arg_seq)
            sid_p = _global_i32_ptr(arg_slot_ids)
            topk_p = _global_i32_ptr(arg_topk)

            raw_seq = fx.Int32(seq_p[row])
            seq_len = (raw_seq < i32_max_kv_len).select(raw_seq, i32_max_kv_len)
            seq_len = fx.Int32(fx.rocdl.readfirstlane(T.i32, seq_len))

            raw_sid = fx.Int64(fx.Int32(sid_p[row]))
            ms64 = fx.Int64(i32_max_slots)
            sid64 = (raw_sid + ms64) % ms64
            sid = fx.Int32(fx.rocdl.readfirstlane(T.i32, sid64.to(fx.Int32)))

            slot_ok = lane < i32_max_topk
            if const_expr(select16):
                id_row = (
                    arg_topk
                    + (kvh * i32_stride_ti_h + row * i32_stride_ti_b).to(fx.Int64) * 4
                )
                fast = row_top16_prologue_ids(
                    tx,
                    arg_score + row.to(fx.Int64) * i64_s_row * 4,
                    i32_width,
                    arg_final_seq,
                    row,
                    fx.Int32(8),
                    smem.cand.ptr,
                    smem.sel.ptr,
                    smem.tmp.ptr,
                    id_row,
                )
                blk_lds = fx.Int32(smem.tmp.ptr[lane % 16])
                blk_mem = fx.Int32(-1)
                if fast == 0:
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.gpu.barrier()
                    blk_mem = fx.Int32(
                        bo.buffer_load(
                            bo.create_buffer_resource_from_addr(
                                id_row, num_records_bytes=64
                            ),
                            slot_ok.select(lane, fx.Int32(0)),
                            vec_width=1,
                            dtype=fx.Int32,
                            cache_modifier=AGENT_SCOPE,
                        )
                    )
                blk = (fast != 0).select(blk_lds, blk_mem)
            else:
                blk = fx.Int32(
                    topk_p[
                        kvh * i32_stride_ti_h
                        + row * i32_stride_ti_b
                        + slot_ok.select(lane, fx.Int32(0))
                    ]
                )
            nonneg_mask = fx.Int64(fx.rocdl.ballot(T.i64, slot_ok & (blk >= 0)))
            real_topk = fx.Int32(fx.math.ctpop(nonneg_mask).to(fx.Int32))
            if const_expr(splits == 1):
                c_start = fx.Int32(0)
                c_end = real_topk
            else:
                chunk = (i32_max_topk + fx.Int32(splits - 1)) // fx.Int32(splits)
                c_start = cid * chunk
                c_hi = c_start + chunk
                c_end = (c_hi < real_topk).select(c_hi, real_topk)
            c_tok = blk * BLK
            ok = (lane < c_end) & (blk >= 0) & (c_tok < seq_len)
            if const_expr(splits > 1):
                ok = ok & (lane >= c_start)

            r2t_idx = fx.Int64(sid) * fx.Int64(i32_stride_r2t_b) + fx.Int64(
                ok.select(c_tok, fx.Int32(0))
            )
            raw_base = _global_i64_i32_load(arg_r2t, r2t_idx)
            base_slot = ((fx.Int64(raw_base) + ms64) % ms64).to(fx.Int32)
            page = base_slot // i32_page_size
            row0 = base_slot % i32_page_size
            nvalid_reg = ok.select(seq_len - c_tok, fx.Int32(0))
            if const_expr(single_slab):
                page_reg = page
            else:
                pay_off_reg = page * i32_pay_page + kvh * i32_pay_head + row0 * 16
                sc_off_reg = (page * i32_sc_page + kvh * i32_sc_head + row0 * 8) // 4

            vmask = fx.Int64(fx.rocdl.ballot(T.i64, ok))
            n_v = fx.Int32(fx.math.ctpop(vmask).to(fx.Int32))

            qr = bo.create_buffer_resource_from_addr(
                arg_q,
                num_records_bytes=fx.Int64(i32_rows) * fx.Int64(i32_stride_qb) * 2,
            )
            q_row = (row * i32_stride_qb + (kvh * HG + n) * i32_stride_qh) // 2 + g * 16
            qf = [
                fx.Vector(
                    bo.buffer_load(qr, q_row + ks * 4, vec_width=4, dtype=fx.Int32)
                )
                .bitcast(fx.BFloat16)
                .to(fx.Float16)
                .bitcast(fx.Int32)
                for ks in range_constexpr(NKS)
            ]

            k_sel = (g % 2) * 0x02020202 + 0x05040100
            v_toks = [
                w * KPW + 4 * g + (j % 4) + 16 * (j // 4) for j in range_constexpr(8)
            ]
            q_id = n % 4
            vs_tok0 = w * KPW + 4 * g + (q_id % 2) * 2 + (q_id // 2) * 16
            v_sel = ((n // 4) % 2) * 0x02020202 + 0x05010400

            if const_expr(single_slab):
                k_base_v = (w * KPW + n) * 16 + g * 4
                v_base_v = (_V_PAY_OFF // 4) + (w * KPW + 4 * g) * 16 + n
                ksc_v = (_K_SC_OFF // 4) + (w * KPW + n) * 2 + g // 2
                vsc_v = (_V_SC_OFF // 4) + vs_tok0 * 2 + n // 8
            else:
                kpr = bo.create_buffer_resource_from_addr(
                    arg_k_pay, num_records_bytes=i64_pay_bytes
                )
                ksr = bo.create_buffer_resource_from_addr(
                    arg_k_sc, num_records_bytes=i64_sc_bytes
                )
                vpr = bo.create_buffer_resource_from_addr(
                    arg_v_pay, num_records_bytes=i64_pay_bytes
                )
                vsr = bo.create_buffer_resource_from_addr(
                    arg_v_sc, num_records_bytes=i64_sc_bytes
                )
                k_rows = [w * KPW + 16 * st + n for st in range_constexpr(2)]
                k_load = [r * 16 + g * 4 for r in k_rows]
                k_scale_load = [r * 2 + g // 2 for r in k_rows]
                v_load = [t * 16 + n for t in v_toks]
                vs_load0 = vs_tok0 * 2 + n // 8
                vs_load1 = (vs_tok0 + 1) * 2 + n // 8

            def load_block(p0, p1):
                raw = []
                if const_expr(single_slab):
                    pr = bo.create_buffer_resource_from_addr(
                        arg_k_pay + fx.Int64(p0) * fx.Int64(_SLAB_BYTES),
                        num_records_bytes=fx.Int64(_SLAB_BYTES),
                    )
                    kd0 = fx.Vector(
                        _buf_load_off(pr, k_base_v, vec_width=4, soffset_bytes=0)
                    )
                    kd1 = fx.Vector(
                        _buf_load_off(pr, k_base_v, vec_width=4, soffset_bytes=16 * 64)
                    )
                    raw += [kd0[i] for i in range_constexpr(4)] + [
                        kd1[i] for i in range_constexpr(4)
                    ]
                    raw.append(
                        fx.Int32(_buf_load_off(pr, ksc_v, vec_width=1, soffset_bytes=0))
                    )
                    raw.append(
                        fx.Int32(
                            _buf_load_off(pr, ksc_v, vec_width=1, soffset_bytes=16 * 8)
                        )
                    )
                    for j in range_constexpr(8):
                        tok_off_b = ((j % 4) + 16 * (j // 4)) * 64
                        raw.append(
                            fx.Int32(
                                _buf_load_off(
                                    pr, v_base_v, vec_width=1, soffset_bytes=tok_off_b
                                )
                            )
                        )
                    raw.append(
                        fx.Int32(_buf_load_off(pr, vsc_v, vec_width=1, soffset_bytes=0))
                    )
                    raw.append(
                        fx.Int32(_buf_load_off(pr, vsc_v, vec_width=1, soffset_bytes=8))
                    )
                else:
                    po, so = p0, p1
                    for st in range_constexpr(2):
                        kd = fx.Vector(
                            bo.buffer_load(
                                kpr, po + k_load[st], vec_width=4, dtype=fx.Int32
                            )
                        )
                        raw += [kd[i] for i in range_constexpr(4)]
                    for st in range_constexpr(2):
                        raw.append(
                            fx.Int32(
                                bo.buffer_load(
                                    ksr,
                                    so + k_scale_load[st],
                                    vec_width=1,
                                    dtype=fx.Int32,
                                )
                            )
                        )
                    for j in range_constexpr(8):
                        raw.append(
                            fx.Int32(
                                bo.buffer_load(
                                    vpr, po + v_load[j], vec_width=1, dtype=fx.Int32
                                )
                            )
                        )
                    raw.append(
                        fx.Int32(
                            bo.buffer_load(
                                vsr, so + vs_load0, vec_width=1, dtype=fx.Int32
                            )
                        )
                    )
                    raw.append(
                        fx.Int32(
                            bo.buffer_load(
                                vsr, so + vs_load1, vec_width=1, dtype=fx.Int32
                            )
                        )
                    )
                return raw

            def dequant_k(raw):
                ks_packed = _perm(raw[9], raw[8], k_sel)
                kf = []
                for st in range_constexpr(2):
                    ks = _f16x2_e4m3(ks_packed, st == 1)
                    kf.append(
                        [
                            Vec.from_elements(
                                dequant_f16(
                                    raw[st * 4 + j],
                                    [
                                        Vec.from_elements(
                                            [ks[j // 2], ks[j // 2]], fx.Float16
                                        )
                                        for _ in range_constexpr(4)
                                    ],
                                ),
                                fx.Int32,
                            )
                            for j in range_constexpr(NKS)
                        ]
                    )
                return kf

            def dequant_v(raw, cur_nv):
                both = _perm(raw[19], raw[18], v_sel)
                sp = []
                need_mask = cur_nv < fx.Int32(128)
                for j in range_constexpr(4):
                    s = _quad_lane(both, j) >> (16 * ((n % 4) // 2))
                    pair = _f16x2_e4m3(s, False)
                    if need_mask:
                        pair = Vec.from_elements(
                            [
                                (v_toks[2 * j] < cur_nv).select(
                                    pair[0], fx.Float16(0.0)
                                ),
                                (v_toks[2 * j + 1] < cur_nv).select(
                                    pair[1], fx.Float16(0.0)
                                ),
                            ],
                            fx.Float16,
                        )
                    sp.append(pair)
                even, odd = [], []
                mask = fx.Int32(0x0F0F0F0F)
                for j in range_constexpr(4):
                    x, y = raw[10 + 2 * j], raw[10 + 2 * j + 1]
                    even.append(_bfi(mask, x, y << 4))
                    odd.append(_bfi(mask, x.shrui(fx.Int32(4)), y))
                vf = []
                for dt in range_constexpr(4):
                    for codes in (even, odd):
                        vf.append(
                            Vec.from_elements(
                                [
                                    (_msa_pair(codes[j], dt) * sp[j]).bitcast(fx.Int32)[
                                        0
                                    ]
                                    for j in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                        )
                return vf

            zero4 = Vec.filled(4, 0.0, fx.Float32)
            neg_inf = fx.Float32(float("-inf"))
            o_lds = fx.logical_divide(
                fx.make_view(
                    fx.recast_iter(fx.Int32, smem.o.ptr),
                    fx.make_layout(NW * NDT * 64 * 4, 1),
                ),
                fx.make_layout(4, 1),
            )
            lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            first = (n_v > 0).select(
                fx.Int32(fx.math.cttz(vmask).to(fx.Int32)), fx.Int32(0)
            )

            def slot_at(mask):
                return (mask != fx.Int64(0)).select(
                    fx.Int32(fx.math.cttz(mask).to(fx.Int32)), first
                )

            def offs_of(slot):
                if const_expr(single_slab):
                    pg = fx.Int32(fx.rocdl.readlane(T.i32, page_reg, slot))
                    nv = fx.Int32(fx.rocdl.readlane(T.i32, nvalid_reg, slot))
                    return pg, fx.Int32(0), nv
                po = fx.Int32(fx.rocdl.readlane(T.i32, pay_off_reg, slot))
                so = fx.Int32(fx.rocdl.readlane(T.i32, sc_off_reg, slot))
                nv = fx.Int32(fx.rocdl.readlane(T.i32, nvalid_reg, slot))
                return po, so, nv

            def attend(kf, vf, cur_nv, live, m_t, l_t, o_t):
                a = []
                for st in range_constexpr(2):
                    acc = zero4
                    for ks in range_constexpr(NKS):
                        acc = _mfma(kf[st][ks], qf[ks], acc, True)
                    a += [acc[e] for e in range_constexpr(4)]
                dead = live == fx.Int32(0)
                if dead | (cur_nv < fx.Int32(128)):
                    a = [
                        (dead | (v_toks[i] >= cur_nv)).select(neg_inf, a[i])
                        for i in range_constexpr(8)
                    ]
                mx = _maxf_nn(
                    _maxf_nn(_maxf_nn(a[0], a[1]), _maxf_nn(a[2], a[3])),
                    _maxf_nn(_maxf_nn(a[4], a[5]), _maxf_nn(a[6], a[7])),
                )
                m_new = _maxf_nn(m_t, _xlane4(mx, _maxf_nn) * f32_qk_scale)
                alpha = _exp2(m_t - m_new)
                p = [_exp2(fx.math.fma(x, f32_qk_scale, -m_new)) for x in a]
                v02 = Vec.from_elements([p[0], p[1]], fx.Float32) + Vec.from_elements(
                    [p[2], p[3]], fx.Float32
                )
                v46 = Vec.from_elements([p[4], p[5]], fx.Float32) + Vec.from_elements(
                    [p[6], p[7]], fx.Float32
                )
                vp = v02 + v46
                ps = fx.Float32(vp[0]) + fx.Float32(vp[1])
                p_wave = _xlane4(ps, lambda x, y: x + y)
                pf = Vec.from_elements(
                    [pack_f16(p[2 * j], p[2 * j + 1]) for j in range_constexpr(4)],
                    fx.Int32,
                )
                av = Vec.filled(4, alpha, fx.Float32)
                if alpha != fx.Float32(1.0):
                    o_t = [o_t[dt] * av for dt in range_constexpr(NDT)]
                o_t = [_mfma(vf[dt], pf, o_t[dt], True) for dt in range_constexpr(NDT)]
                l_new = fx.math.fma(l_t, alpha, p_wave)
                return m_new, l_new, o_t

            s0 = slot_at(vmask)
            p00, p01, _ = offs_of(s0)
            init = [vmask, fx.Float32(-1e30), fx.Float32(0.0)]
            init += [zero4 for _ in range_constexpr(NDT)]
            init += load_block(p00, p01)
            n_st = 3 + NDT
            results = init

            for u, st_ in range(  # type: ignore[call-overload]
                fx.Index(0),
                fx.Index((n_v + 1) // 2),
                fx.Index(1),
                init=[fx.as_ir_value(x) for x in init],
            ):
                rem = fx.Int64(st_[0])
                m_t = fx.Float32(st_[1])
                l_t = fx.Float32(st_[2])
                o_t = [Vec(st_[3 + dt]) for dt in range_constexpr(NDT)]
                raw_a = [fx.Int32(st_[n_st + i]) for i in range_constexpr(RAW)]
                _, _, nv_a = offs_of(slot_at(rem))
                rem_b = rem & (rem - fx.Int64(1))
                pb0, pb1, nv_b = offs_of(slot_at(rem_b))
                # One chunk reuses the safe slot for an empty mask. Keeping
                # the next two loads unconditional avoids divergent waits.
                if const_expr(splits > 1):
                    raw_b = [fx.Int32(0) for _ in range_constexpr(RAW)]
                    if rem_b != fx.Int64(0):
                        raw_b = load_block(pb0, pb1)
                    fx.rocdl.sched_barrier(0)
                    kf_a = dequant_k(raw_a)
                    rem_n = rem_b & (rem_b - fx.Int64(1))
                    pn0, pn1, _ = offs_of(slot_at(rem_n))
                    raw_n = [fx.Int32(0) for _ in range_constexpr(RAW)]
                    if rem_n != fx.Int64(0):
                        raw_n = load_block(pn0, pn1)
                    fx.rocdl.sched_barrier(0)
                else:
                    raw_b = load_block(pb0, pb1)
                    fx.rocdl.sched_barrier(0)
                    kf_a = dequant_k(raw_a)
                    rem_n = rem_b & (rem_b - fx.Int64(1))
                    pn0, pn1, _ = offs_of(slot_at(rem_n))
                    fx.rocdl.sched_barrier(0)
                    raw_n = load_block(pn0, pn1)
                    fx.rocdl.sched_barrier(0)
                vf_a = dequant_v(raw_a, nv_a)
                res = attend(kf_a, vf_a, nv_a, fx.Int32(1), m_t, l_t, o_t)
                m_t, l_t, o_t = res[0], res[1], res[2]
                live_b = (rem_b != fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))
                kf_b = dequant_k(raw_b)
                vf_b = dequant_v(raw_b, nv_b)
                res = attend(kf_b, vf_b, nv_b, live_b, m_t, l_t, o_t)
                m_t, l_t, o_t = res[0], res[1], res[2]
                state = [rem_n, m_t, l_t] + o_t + raw_n
                results = yield [fx.as_ir_value(x) for x in state]

            ml = smem.ml.ptr
            ml[(w * 2) * 64 + lane] = fx.Float32(results[1])
            ml[(w * 2 + 1) * 64 + lane] = fx.Float32(results[2])
            for dt in range_constexpr(NDT):
                r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                r.store(Vec(results[3 + dt]).bitcast(fx.Int32))
                fx.copy(
                    lds_atom, r, fx.slice(o_lds, (None, (w * NDT + dt) * 64 + lane))
                )
            fx.gpu.barrier()

            if w == 0:
                ms = [
                    fx.Float32(ml[(ww * 2) * 64 + lane]) for ww in range_constexpr(NW)
                ]
                ls = [
                    fx.Float32(ml[(ww * 2 + 1) * 64 + lane])
                    for ww in range_constexpr(NW)
                ]
                big = _maxf_nn(_maxf_nn(ms[0], ms[2]), _maxf_nn(ms[1], ms[3]))
                f = [_exp2(ms[ww] - big) for ww in range_constexpr(NW)]
                l_sum = (ls[0] * f[0] + ls[2] * f[2]) + (ls[1] * f[1] + ls[3] * f[3])
                has = l_sum > fx.Float32(0.0)
                inv = f32_v_scale / has.select(l_sum, fx.Float32(1.0))
                fw = [
                    Vec.filled(4, f[ww] * inv, fx.Float32) for ww in range_constexpr(NW)
                ]
                acc = []
                for dt in range_constexpr(NDT):
                    o_w = []
                    for ww in range_constexpr(NW):
                        r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                        fx.copy(
                            lds_atom,
                            fx.slice(o_lds, (None, (ww * NDT + dt) * 64 + lane)),
                            r,
                        )
                        o_w.append(Vec(r.load()).bitcast(fx.Float32) * fw[ww])
                    acc.append((o_w[0] + o_w[2]) + (o_w[1] + o_w[3]))
                words = [
                    pk_bf16(acc[2 * j][e], acc[2 * j + 1][e])
                    for e in range_constexpr(4)
                    for j in range_constexpr(4)
                ]
                if const_expr(splits == 1):
                    if const_expr(quant):
                        store_words_q(
                            arg_qc,
                            arg_qs,
                            i32_rows,
                            fx.Int32(HG),
                            i32_tile,
                            row,
                            kvh,
                            lane,
                            words,
                        )
                    else:
                        store_words_bf16(
                            arg_out,
                            i32_rows,
                            i32_stride_ob,
                            i32_stride_oh,
                            row,
                            kvh,
                            lane,
                            words,
                        )
                else:
                    pr_buf = bo.create_buffer_resource_from_addr(
                        arg_part, num_records_bytes=i64_part_bytes
                    )
                    p_lane = ((row * splits + cid) * 64 + lane) * _PART_STRIDE_DW
                    # Publish each split to the XCD-local L2 before taking a ticket.
                    for e in range_constexpr(4):
                        val = Vec.from_elements(words[4 * e : 4 * e + 4], fx.Int32)
                        bo.buffer_store(
                            val, pr_buf, p_lane + e * 4, cache_modifier=_SC0_L2
                        )
                    big_s = has.select(big, neg_inf)
                    l_s = has.select(l_sum, fx.Float32(0.0))
                    bo.buffer_store(
                        Vec.from_elements(
                            [big_s.bitcast(fx.Int32), l_s.bitcast(fx.Int32)],
                            fx.Int32,
                        ),
                        pr_buf,
                        p_lane + 16,
                        cache_modifier=_SC0_L2,
                    )
                    # 2. Drain partial stores + release fence before ticket atomic
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    _llvm.FenceOp(_llvm.AtomicOrdering.release, syncscope="workgroup")
                    fx.rocdl.sched_barrier(0)
                    cnt_addr = arg_cnt + fx.Int64(row) * fx.Int64(_CNT_STRIDE_DW * 4)
                    if lane == 0:
                        smem.ticket.ptr[0] = _global_atomic_add(cnt_addr, 1)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    if (
                        fx.Int32(
                            fx.rocdl.readfirstlane(T.i32, fx.Int32(smem.ticket.ptr[0]))
                        )
                        == splits - 1
                    ):
                        # 3. Acquire fence + winner reads all partials
                        _llvm.FenceOp(
                            _llvm.AtomicOrdering.acquire, syncscope="workgroup"
                        )
                        fx.rocdl.sched_barrier(0)
                        mls = [
                            fx.Vector(
                                bo.buffer_load(
                                    pr_buf,
                                    ((row * splits + sp) * 64 + lane) * _PART_STRIDE_DW
                                    + 16,
                                    vec_width=2,
                                    dtype=fx.Int32,
                                    cache_modifier=_SC0_L2,
                                )
                            )
                            for sp in range_constexpr(splits)
                        ]
                        bigs = [
                            fx.Int32(mls[sp][0]).bitcast(fx.Float32)
                            for sp in range_constexpr(splits)
                        ]
                        ls_sp = [
                            fx.Int32(mls[sp][1]).bitcast(fx.Float32)
                            for sp in range_constexpr(splits)
                        ]
                        if const_expr(splits == 2):
                            top = _maxf_nn(bigs[0], bigs[1])
                            ew = [
                                ls_sp[sp] * _exp2(bigs[sp] - top)
                                for sp in range_constexpr(2)
                            ]
                            wsum = ew[0] + ew[1]
                        elif const_expr(splits == 4):
                            top = _maxf_nn(
                                _maxf_nn(bigs[0], bigs[2]),
                                _maxf_nn(bigs[1], bigs[3]),
                            )
                            ew = [
                                ls_sp[sp] * _exp2(bigs[sp] - top)
                                for sp in range_constexpr(4)
                            ]
                            wsum = (ew[0] + ew[2]) + (ew[1] + ew[3])
                        else:
                            top = _maxf_nn(
                                _maxf_nn(
                                    _maxf_nn(bigs[0], bigs[4]),
                                    _maxf_nn(bigs[2], bigs[6]),
                                ),
                                _maxf_nn(
                                    _maxf_nn(bigs[1], bigs[5]),
                                    _maxf_nn(bigs[3], bigs[7]),
                                ),
                            )
                            ew = [
                                ls_sp[sp] * _exp2(bigs[sp] - top)
                                for sp in range_constexpr(8)
                            ]
                            wsum = ((ew[0] + ew[4]) + (ew[2] + ew[6])) + (
                                (ew[1] + ew[5]) + (ew[3] + ew[7])
                            )
                        inv_wsum = (wsum > fx.Float32(0.0)).select(
                            fx.Float32(1.0) / wsum, fx.Float32(0.0)
                        )
                        ws = [ew[sp] * inv_wsum for sp in range_constexpr(splits)]
                        m_words = []
                        for e in range_constexpr(4):
                            chunks_e = [
                                fx.Vector(
                                    bo.buffer_load(
                                        pr_buf,
                                        ((row * splits + sp) * 64 + lane)
                                        * _PART_STRIDE_DW
                                        + e * 4,
                                        vec_width=4,
                                        dtype=fx.Int32,
                                        cache_modifier=_SC0_L2,
                                    )
                                )
                                for sp in range_constexpr(splits)
                            ]
                            for j in range_constexpr(4):
                                terms_lo, terms_hi = [], []
                                for sp in range_constexpr(splits):
                                    pair = (
                                        Vec.from_elements([chunks_e[sp][j]], fx.Int32)
                                        .bitcast(fx.BFloat16)
                                        .to(fx.Float32)
                                    )
                                    terms_lo.append(fx.Float32(pair[0]) * ws[sp])
                                    terms_hi.append(fx.Float32(pair[1]) * ws[sp])
                                if const_expr(splits == 2):
                                    s_lo = terms_lo[0] + terms_lo[1]
                                    s_hi = terms_hi[0] + terms_hi[1]
                                elif const_expr(splits == 4):
                                    s_lo = (terms_lo[0] + terms_lo[2]) + (
                                        terms_lo[1] + terms_lo[3]
                                    )
                                    s_hi = (terms_hi[0] + terms_hi[2]) + (
                                        terms_hi[1] + terms_hi[3]
                                    )
                                else:
                                    # splits == 8: exact Gluon _merge_o_layout (tpw=2 adjacent pairs, then wpc=4 xor-2/xor-1)
                                    p01_lo, p23_lo = (
                                        terms_lo[0] + terms_lo[1],
                                        terms_lo[2] + terms_lo[3],
                                    )
                                    p45_lo, p67_lo = (
                                        terms_lo[4] + terms_lo[5],
                                        terms_lo[6] + terms_lo[7],
                                    )
                                    s_lo = (p01_lo + p45_lo) + (p23_lo + p67_lo)
                                    p01_hi, p23_hi = (
                                        terms_hi[0] + terms_hi[1],
                                        terms_hi[2] + terms_hi[3],
                                    )
                                    p45_hi, p67_hi = (
                                        terms_hi[4] + terms_hi[5],
                                        terms_hi[6] + terms_hi[7],
                                    )
                                    s_hi = (p01_hi + p45_hi) + (p23_hi + p67_hi)
                                m_words.append(pk_bf16(s_lo, s_hi))
                        if const_expr(quant):
                            store_words_q(
                                arg_qc,
                                arg_qs,
                                i32_rows,
                                fx.Int32(HG),
                                i32_tile,
                                row,
                                kvh,
                                lane,
                                m_words,
                            )
                        else:
                            store_words_bf16(
                                arg_out,
                                i32_rows,
                                i32_stride_ob,
                                i32_stride_oh,
                                row,
                                kvh,
                                lane,
                                m_words,
                            )
                        # 4. Coherent atomic counter reset + drain before kernel exit
                        _llvm.FenceOp(
                            _llvm.AtomicOrdering.release, syncscope="workgroup"
                        )
                        fx.rocdl.sched_barrier(0)
                        if lane == 0:
                            _atomic_l2_xchg(cnt_addr, 0)
                        fx.rocdl.s_waitcnt(vmcnt=0)

    @flyc.jit
    def launch(
        i32_rows: fx.Int32,
        i32_max_topk: fx.Int32,
        i32_max_kv_len: fx.Int32,
        i32_max_slots: fx.Int32,
        i32_page_size: fx.Int32,
        i32_stride_r2t_b: fx.Int32,
        i32_stride_ti_h: fx.Int32,
        i32_stride_ti_b: fx.Int32,
        i32_stride_qb: fx.Int32,
        i32_stride_qh: fx.Int32,
        i32_pay_page: fx.Int32,
        i32_pay_head: fx.Int32,
        i32_sc_page: fx.Int32,
        i32_sc_head: fx.Int32,
        i32_stride_ob: fx.Int32,
        i32_stride_oh: fx.Int32,
        i32_tile: fx.Int32,
        f32_qk_scale: fx.Float32,
        f32_v_scale: fx.Float32,
        arg_q: fx.Int64,
        arg_k_pay: fx.Int64,
        arg_k_sc: fx.Int64,
        arg_v_pay: fx.Int64,
        arg_v_sc: fx.Int64,
        arg_r2t: fx.Int64,
        arg_topk: fx.Int64,
        arg_seq: fx.Int64,
        arg_slot_ids: fx.Int64,
        arg_out: fx.Int64,
        arg_qc: fx.Int64,
        arg_qs: fx.Int64,
        arg_part: fx.Int64,
        arg_cnt: fx.Int64,
        i64_pay_bytes: fx.Int64,
        i64_sc_bytes: fx.Int64,
        i64_part_bytes: fx.Int64,
        arg_score: fx.Int64,
        arg_final_seq: fx.Int64,
        i64_s_row: fx.Int64,
        i32_width: fx.Int32,
        i32_gx: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_rows,
            i32_max_topk,
            i32_max_kv_len,
            i32_max_slots,
            i32_page_size,
            i32_stride_r2t_b,
            i32_stride_ti_h,
            i32_stride_ti_b,
            i32_stride_qb,
            i32_stride_qh,
            i32_pay_page,
            i32_pay_head,
            i32_sc_page,
            i32_sc_head,
            i32_stride_ob,
            i32_stride_oh,
            i32_tile,
            f32_qk_scale,
            f32_v_scale,
            arg_q,
            arg_k_pay,
            arg_k_sc,
            arg_v_pay,
            arg_v_sc,
            arg_r2t,
            arg_topk,
            arg_seq,
            arg_slot_ids,
            arg_out,
            arg_qc,
            arg_qs,
            arg_part,
            arg_cnt,
            i64_pay_bytes,
            i64_sc_bytes,
            i64_part_bytes,
            arg_score,
            arg_final_seq,
            i64_s_row,
            i32_width,
        ).launch(grid=(i32_gx, 1, 1), block=(64 * NW, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


# Four-query sparse prefill on NVFP4 pages.
#
# Each workgroup shares converted queries in LDS and walks the union of
# the selected pages once. Four waves split the keys and combine their
# outputs in wave order, one half of the head dimension at a time.

NW = 4  # waves per workgroup; wave w owns keys [KPW w, KPW w + KPW) of every page
TOK_PER_WG = 4  # query tokens per workgroup
TOPK = 16  # selected pages per token
PREFILL_RAW = 2 * 4 + 1 + 8 + 2  # NVFP4 dwords a lane loads per page
Q_ROW = D * 2 // 16 + 1  # 16 B LDS tiles per (token, head) row of Q^T, padded by one
M_FLOOR = -8.0e37


def compile_prefill(*, pack: bool):
    """Use FP16 matrix inputs, FP32 accumulation and lazy softmax rescaling."""
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    tpr = 2  # Four tokens times half of D.
    wpe = 2
    name = "m31_nvfp4_prefill_tq4" + ("_pack" if pack else "")

    @fx.struct
    class Shared:
        # 16 B tiles: Q^T during the page loop, then the partial O per (wave, token of the round, d-tile, lane);
        # (max, sum) per (wave, token, lane)
        o: fx.Array[fx.Int32, NW * tpr * NDT * 64 * 4, 16]
        ml: fx.Array[fx.Float32, NW * TOK_PER_WG * 2 * 64]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        arg_q: fx.Int64,  # [T, H, 128] bf16
        arg_cache: fx.Int64,  # [pages, 2 Hkv, 128, 72] uint8
        arg_topk: fx.Int64,  # [Hkv, T, 16] int32 logical blocks, -1 = none
        arg_bt: fx.Int64,  # [reqs, stride] int32
        arg_req: fx.Int64,  # [T] int32
        arg_pos: fx.Int64,  # [T] int32
        arg_out: fx.Int64,  # [T, H, 128] bf16
        arg_pack: fx.Int64,  # pack: [T, H * 132] uint8 packed rows (else unused)
        i32_T: fx.Int32,
        i32_H: fx.Int32,
        i32_hkv: fx.Int32,
        i32_topk_hs: fx.Int32,  # topk stride over KV heads (elements)
        i32_bt_s: fx.Int32,
        i32_page_byte: fx.Int32,  # cache page stride (bytes)
        f32_c: fx.Float32,  # sm_scale * log2(e)
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        raw_bidx, kvh = fx.block_idx.x, fx.block_idx.y
        n_wg = (i32_T + fx.Int32(TOK_PER_WG - 1)) // fx.Int32(TOK_PER_WG)
        per_xcd = (n_wg + fx.Int32(7)) // fx.Int32(8)
        bidx = (raw_bidx % fx.Int32(8)) * per_xcd + (raw_bidx // fx.Int32(8))
        lane = tx % 64
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        n, g = lane % 16, lane // 16
        topk = _global_i32_ptr(arg_topk)
        bt = _global_i32_ptr(arg_bt)
        req_p = _global_i32_ptr(arg_req)
        pos_p = _global_i32_ptr(arg_pos)
        c = f32_c
        neg_inf = fx.Float32(float("-inf"))
        topk_base = kvh * i32_topk_hs

        lds = fx.logical_divide(
            fx.make_view(
                fx.recast_iter(fx.Int32, smem.o.ptr),
                fx.make_layout(NW * tpr * NDT * 64 * 4, 1),
            ),
            fx.make_layout(4, 1),
        )
        lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        qr = bo.create_buffer_resource_from_addr(
            arg_q, num_records_bytes=fx.Int64(i32_T) * fx.Int64(i32_H) * (D * 2)
        )
        # every independent prologue load goes before the Q staging writes; the values are used below in serial order
        pre_tc, pre_pos, pre_req = [], [], []
        for t in range_constexpr(TOK_PER_WG):
            tok_t = bidx * TOK_PER_WG + t
            tc_t = (tok_t < i32_T).select(tok_t, fx.Int32(0))
            pre_tc.append(tc_t)
            pre_pos.append(fx.Int32(pos_p[tc_t]))
            pre_req.append(fx.Int32(req_p[tc_t]))
        # lane = (token lane // 16, slot lane % 16): the page it selected (-1: none)
        lane_tok = bidx * TOK_PER_WG + lane // TOPK
        lane_tok_ok = lane_tok < i32_T
        lane_tok_clamped = lane_tok_ok.select(lane_tok, fx.Int32(0))
        pre_blk = fx.Int32(topk[topk_base + lane_tok_clamped * TOPK + lane % TOPK])
        pre_lane_req = fx.Int32(req_p[lane_tok_clamped])
        # Q^T is staged through LDS as fp16, thread (token, head, quarter) stages 64 B
        tq, hq, qq = tx // 64, (tx // 4) % HG, tx % 4
        tok_q = bidx * TOK_PER_WG + tq
        tok_q = (tok_q < i32_T).select(tok_q, fx.Int32(0))
        q_src = (tok_q * i32_H + kvh * HG + hq) * (D // 2) + qq * 16
        pre_q4 = [
            bo.buffer_load(qr, q_src + 4 * i, vec_width=4, dtype=fx.Int32)
            for i in range_constexpr(4)
        ]
        # dependent page-table gathers (need the pos / req / topk values)
        pre_diag = [
            fx.Int32(bt[pre_req[t] * i32_bt_s + pre_pos[t] // BLK])
            for t in range_constexpr(TOK_PER_WG)
        ]
        lane_blk_ok = lane_tok_ok & (pre_blk >= 0)
        pre_lane_page = fx.Int32(
            bt[pre_lane_req * i32_bt_s + lane_blk_ok.select(pre_blk, fx.Int32(0))]
        )
        for i in range_constexpr(4):
            r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
            r.store(_q_f16(pre_q4[i]))
            q_tile = (tq * HG + hq) * Q_ROW + qq * 4 + i
            fx.copy(lds_atom, r, fx.slice(lds, (None, q_tile)))

        def q_lds(t):
            """Token t's Q^T from LDS: k-step ks's B operand (dims 32 g + 8 ks.. of head n)."""
            out = []
            for ks in range_constexpr(NKS):
                r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                q_tile = (t * HG + n) * Q_ROW + g * 4 + ks
                fx.copy(lds_atom, fx.slice(lds, (None, q_tile)), r)
                out.append(Vec(r.load()))
            return out

        # per token: its own block's page, the causal limit on this wave's key offsets
        diag, lim = [], []
        for t in range_constexpr(TOK_PER_WG):
            pos = fx.Int32(fx.rocdl.readfirstlane(T.i32, pre_pos[t]))
            diag.append(fx.Int32(fx.rocdl.readfirstlane(T.i32, pre_diag[t])))
            lim.append(pos % BLK - w * KPW)

        offs = _page_offsets(i32_hkv, kvh, w, n, g)

        def load_page(page):
            return _load_page(page, arg_cache, i32_page_byte, *offs)

        lane_page = lane_blk_ok.select(pre_lane_page, fx.Int32(-1))
        # the union's first page is the lowest valid lane's: load it before the dedup, which runs under its latency
        valid = fx.Int64(fx.rocdl.ballot(T.i64, lane_page >= 0))
        first = (valid != fx.Int64(0)).select(
            fx.Int32(fx.math.cttz(valid).to(fx.Int32)), fx.Int32(0)
        )

        def page_at(mask):
            """Page of the lowest union lane left in ``mask`` (the first page again when it is empty)."""
            idx = (mask != fx.Int64(0)).select(
                fx.Int32(fx.math.cttz(mask).to(fx.Int32)), first
            )
            pg = fx.Int32(fx.rocdl.readlane(T.i32, lane_page, idx))
            return (pg >= 0).select(pg, fx.Int32(0))

        # the lowest valid lane is always a first occurrence; its page is carried in the loop state
        page0 = page_at(valid)
        raw0 = load_page(page0)
        fx.rocdl.sched_barrier(0)
        umask = valid

        zero4 = Vec.filled(4, 0.0, fx.Float32)
        # page offset of S^T tile st, row 4 g + e within this wave's 32 keys
        key_off = [
            8 * g + 4 * st + e for st in range_constexpr(2) for e in range_constexpr(4)
        ]
        fx.gpu.barrier()  # Q^T staged
        # carry the current page with its prefetched bytes; removing every matching lane in the loop keeps the
        # first-occurrence order without a dedup pass before the first page
        # A finite initial maximum avoids NaNs for rows with no visible key.
        m_init = fx.Float32(M_FLOOR)
        init = [umask, page0]
        init += [m_init for _ in range_constexpr(TOK_PER_WG)] + [
            fx.Float32(0.0) for _ in range_constexpr(TOK_PER_WG)
        ]
        init += [zero4 for _ in range_constexpr(TOK_PER_WG * NDT)]
        init += raw0
        n_st = 2 + 2 * TOK_PER_WG + TOK_PER_WG * NDT
        results = init
        rem_test = umask
        while rem_test != fx.Int64(0):
            st_ = results
            rem = fx.Int64(st_[0])
            page = fx.Int32(st_[1])
            m = [fx.Float32(st_[2 + t]) for t in range_constexpr(TOK_PER_WG)]
            l_run = [
                fx.Float32(st_[2 + TOK_PER_WG + t]) for t in range_constexpr(TOK_PER_WG)
            ]
            o = [
                [
                    Vec(st_[2 + 2 * TOK_PER_WG + t * NDT + dt])
                    for dt in range_constexpr(NDT)
                ]
                for t in range_constexpr(TOK_PER_WG)
            ]
            raw = [fx.Int32(st_[n_st + i]) for i in range_constexpr(PREFILL_RAW)]
            hits = fx.Int64(fx.rocdl.ballot(T.i64, lane_page == page))
            rem = rem & ~hits
            page_next = page_at(rem)
            raw_next = load_page(page_next)
            kf, vf = _dequant_f16(raw)
            for t in range_constexpr(TOK_PER_WG):
                m_t, l_t, o_t = m[t], l_run[t], o[t]
                if (hits.shrui(fx.Int64(TOPK * t)) & fx.Int64(0xFFFF)) != fx.Int64(0):
                    qf = q_lds(t)
                    a = []
                    for st in range_constexpr(2):
                        acc = zero4
                        for ks in range_constexpr(NKS):
                            acc = _mfma_f16(kf[st][ks], qf[ks], acc)
                        a += [acc[e] for e in range_constexpr(4)]
                    if page == diag[t]:
                        a = [
                            (key_off[i] <= lim[t]).select(a[i], neg_inf)
                            for i in range_constexpr(8)
                        ]
                    mx = a[0]
                    for i in range_constexpr(1, 8):
                        mx = _maxf_nnan(mx, a[i])
                    m_new = m_t
                    if fx.Int64(
                        fx.rocdl.ballot(T.i64, mx * c > m_t + fx.Float32(LAZY_LOG2))
                    ) != fx.Int64(0):
                        mc = _xlane4(mx, _maxf_nnan) * c
                        m_new = (mc > m_t + fx.Float32(LAZY_LOG2)).select(mc, m_t)
                        alpha = _exp2(m_t - m_new)
                        av = Vec.filled(4, alpha, fx.Float32)
                        o_t = [x * av for x in o_t]
                        l_t = l_t * alpha
                    p = [_exp2(fx.math.fma(x, c, -m_new)) for x in a]
                    ps = p[0]
                    for i in range_constexpr(1, 8):
                        ps = ps + p[i]
                    l_t = l_t + ps
                    pf = Vec.from_elements(
                        [_pk_f16(p[2 * j], p[2 * j + 1]) for j in range_constexpr(4)],
                        fx.Int32,
                    )
                    o_t = [
                        _mfma_f16(vf[dt], pf, o_t[dt]) for dt in range_constexpr(NDT)
                    ]
                    m_t = m_new
                m[t], l_run[t], o[t] = m_t, l_t, o_t
            state = (
                [rem, page_next]
                + m
                + l_run
                + [x for output_tile in o for x in output_tile]
                + raw_next
            )
            results = [fx.as_ir_value(x) for x in state]
            rem_test = rem

        # the 64 KiB partial tile serves twice, once per half of D; each wave finalizes its own query
        ml = smem.ml.ptr
        for t in range_constexpr(TOK_PER_WG):
            ml[((w * TOK_PER_WG + t) * 2) * 64 + lane] = fx.Float32(results[2 + t])
            ml[((w * TOK_PER_WG + t) * 2 + 1) * 64 + lane] = fx.Float32(
                results[2 + TOK_PER_WG + t]
            )
        fx.gpu.barrier()  # ML ready and every wave past its Q reads
        t = w
        ms = [
            fx.Float32(ml[((ww * TOK_PER_WG + t) * 2) * 64 + lane])
            for ww in range_constexpr(NW)
        ]
        big = ms[0]
        for ww in range_constexpr(1, NW):
            big = _maxf_nnan(big, ms[ww])
        big = (big == neg_inf).select(fx.Float32(0.0), big)
        wt = [fx.Float32(fx.math.exp2(ms[ww] - big)) for ww in range_constexpr(NW)]
        l_tot = fx.Float32(0.0)
        for ww in range_constexpr(NW):
            l_w = ml[((ww * TOK_PER_WG + t) * 2 + 1) * 64 + lane]
            l_tot = l_tot + fx.Float32(l_w) * wt[ww]
        l_tot = _xlane4(l_tot, lambda a, b: a + b)
        inv = (l_tot > fx.Float32(0.0)).select(fx.Float32(1.0) / l_tot, fx.Float32(0.0))
        acc = [zero4 for _ in range_constexpr(NDT)]
        for rnd in range_constexpr(2):
            for tt in range_constexpr(TOK_PER_WG):
                for dd in range_constexpr(NDT // 2):
                    dt = rnd * (NDT // 2) + dd
                    r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    ri = 2 + 2 * TOK_PER_WG + tt * NDT + dt
                    r.store(Vec(results[ri]).bitcast(fx.Int32))
                    fx.copy(
                        lds_atom,
                        r,
                        fx.slice(
                            lds,
                            (
                                None,
                                ((w * TOK_PER_WG + tt) * (NDT // 2) + dd) * 64 + lane,
                            ),
                        ),
                    )
            fx.gpu.barrier()
            for ww in range_constexpr(NW):
                wv = Vec.filled(4, wt[ww], fx.Float32)
                for dd in range_constexpr(NDT // 2):
                    dt = rnd * (NDT // 2) + dd
                    r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    o_tile = ((ww * TOK_PER_WG + t) * (NDT // 2) + dd) * 64 + lane
                    fx.copy(lds_atom, fx.slice(lds, (None, o_tile)), r)
                    acc[dt] = acc[dt] + Vec(r.load()).bitcast(fx.Float32) * wv
            if const_expr(rnd == 0):
                fx.gpu.barrier()  # all reads complete before overwriting the tile
        # lane (n, g) holds dims 8 (4 g + e) + dt of head n: dims [32 g, 32 g + 32) in order
        tok = bidx * TOK_PER_WG + t
        words = [
            [
                pk_bf16(acc[2 * j][e] * inv, acc[2 * j + 1][e] * inv)
                for j in range_constexpr(4)
            ]
            for e in range_constexpr(4)
        ]
        _store_out(words, tok, kvh, n, g, i32_T, i32_H, arg_out, arg_pack, pack)

    @flyc.jit
    def launch_f16mfma_tq4_dsplit(
        arg_q: fx.Int64,
        arg_cache: fx.Int64,
        arg_topk: fx.Int64,
        arg_bt: fx.Int64,
        arg_req: fx.Int64,
        arg_pos: fx.Int64,
        arg_out: fx.Int64,
        arg_pack: fx.Int64,
        i32_T: fx.Int32,
        i32_H: fx.Int32,
        i32_hkv: fx.Int32,
        i32_topk_hs: fx.Int32,
        i32_bt_s: fx.Int32,
        i32_page_b: fx.Int32,
        f32_c: fx.Float32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_q,
            arg_cache,
            arg_topk,
            arg_bt,
            arg_req,
            arg_pos,
            arg_out,
            arg_pack,
            i32_T,
            i32_H,
            i32_hkv,
            i32_topk_hs,
            i32_bt_s,
            i32_page_b,
            f32_c,
            # rounds 2: two workgroups per CU (256 registers, 72 KB of LDS)
            value_attrs={
                "rocdl.waves_per_eu": wpe,
                "rocdl.flat_work_group_size": "256,256",
            },
        ).launch(
            grid=(
                (((i32_T + TOK_PER_WG - 1) // TOK_PER_WG + 7) // 8) * 8,
                i32_hkv,
                1,
            ),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    launch_f16mfma_tq4_dsplit.kernel_name = name
    return launch_f16mfma_tq4_dsplit
