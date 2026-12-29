# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/moe/mxfp4_h6144_i768_e128_top4/i3072/gemm1_prefill_h6144_i3072_persistent.py
"""Scaled MXFP4 tile math, work assignment and SwiGLU for MiniMax experts."""

import flydsl.expr as fx
import torch
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T as _T
from flydsl.expr.typing import Vector as Vec

from ...common.device import _as_f32, _bits, _maxf_nn
from ...common.mfma_order import row_stationary_order
from ..tile_map import CLAIM_COUNTERS
from .loaders import _permlane16_swap

SWIGLU_ALPHA = 1.702
SWIGLU_LIMIT = 7.0

BLOCK_K = 128  # K per pipeline step (128 B per row)


def _fmed3(a, b, c):
    """v_med3_f32 (rocdl.fmed3): the exact median of finite inputs, so max(min(u, lim), -lim) in one op."""
    return fx.Float32(
        _rocdl.fmed3(_T.f32, *[fx.as_ir_value(fx.Float32(v)) for v in (a, b, c)])
    )


def _fmax3_abs(a, b, c):
    """Max of 3 absolute values by v_max3_f32 with |.| source modifiers (asm: the MLIR bridge lacks amdgcn.fmax3)."""
    return fx.Float32(
        _llvm.inline_asm(
            _T.f32,
            [fx.as_ir_value(fx.Float32(v)) for v in (a, b, c)],
            "v_max3_f32 $0, |$1|, |$2|, |$3|",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


# The MFMAs are inline asm, so LLVM's hazard recognizer misses the XDL write -> v_accvgpr_read hazard and may copy a
# final accumulator out of the AGPRs before its last MFMA wrote it (BLOCK_M 256 with VGPR spills lost the last
# K-step). The last step hands each group's accumulators to the epilogue through ``Mfma16x16x128Fp4.hold`` only after
# the next group's 16 MFMAs (the last group after these wait states: 24 cover a 16x16x128 fp8 MFMA).
_MFMA_RESULT_WAIT = "s_nop 7\n s_nop 7\n s_nop 7"


class Mfma16x16x128Fp4:
    """e2m1 x e2m1 16x16x128 scaled MFMAs (``cbsz:4 blgp:4``, 4-VGPR operands): two per tile pair and 128-B step, on
    half h of the fragments (``a[i][h]``) with scale byte (row half, h); every pair's half 0 goes first, then half 1, so
    a pair's two dependent accumulates are a whole quadrant of MFMAs apart."""

    def __init__(self, n_tiles_a, n_tiles_b):
        assert n_tiles_a % 2 == 0
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        self.res_ty = Vec.make_type(4, fx.Float32)

    def idx(self, i, j):
        return i * self.n_tiles_b + j

    def _order(self):
        order = []
        j0s = list(range(0, self.n_tiles_b, 2))
        for n, i0 in enumerate(range(0, self.n_tiles_a, 2)):
            for j0 in reversed(j0s) if n % 2 else j0s:
                order += [(i0 + di, j0 + dj) for di in range(2) for dj in range(2)]
        return order

    def hold(self, c, wait=""):
        """``c`` through a side-effecting asm that ties each AGPR quad in place (``wait``: asm run first, e.g. wait
        states), so reads of the results cannot move above this point of the MFMA stream."""
        if wait:
            _llvm.inline_asm(None, [], wait, "", has_side_effects=True)
        return [
            _llvm.inline_asm(
                self.res_ty, [fx.as_ir_value(v)], "", "=a,0", has_side_effects=True
            )
            for v in c
        ]

    def call(
        self,
        a,
        b,
        c,
        sa,
        sb,
        gu,
        k2,
        interleave=None,
        zero_acc=False,
        sb_index=None,
    ):
        if sb_index is None:
            sb_index = lambda j, gu: (j, gu)  # noqa: E731
        thunks = list(interleave) if interleave else []
        order = self._order()
        seq = [(h, i, j) for h in range(2) for (i, j) in order]
        n_mfma = len(seq)
        by_slot: dict[int, list] = {}
        for t, th in enumerate(thunks):
            by_slot.setdefault((t * n_mfma) // len(thunks), []).append(th)
        for m, (h, i, j) in enumerate(seq):
            acc = None if (zero_acc and h == 0) else c[self.idx(i, j)]
            sbj, sbb = sb_index(j, gu)
            c[self.idx(i, j)] = self._mfma4(
                a[i][h], b[j][h], acc, sa[i // 2], sb[sbj], i % 2, sbb, h
            )
            for th in by_slot.get(m, ()):
                th()
        for m in range(n_mfma, n_mfma + len(thunks) + 1):
            for th in by_slot.get(m, ()):
                th()
        return c

    def _mfma4(self, a_op, b_op, acc, sa_v, sb_v, ia, jb, h):
        a_op, b_op = b_op, a_op
        sa_v, sb_v = sb_v, sa_v
        ia, jb = jb, ia
        src2 = "$0" if acc is not None else "0"
        asm = (
            f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, {src2}, $3, $4 "
            f"op_sel:[{ia},{jb},0] op_sel_hi:[{h},{h},0] cbsz:4 blgp:4"
        )
        ops = [
            fx.as_ir_value(a_op),
            fx.as_ir_value(b_op),
            fx.as_ir_value(sa_v),
            fx.as_ir_value(sb_v),
        ]
        cons = "=a,v,v,v,v"
        if acc is not None:
            ops.append(fx.as_ir_value(acc))
            cons += ",0"
        return _llvm.inline_asm(self.res_ty, ops, asm, cons, has_side_effects=True)


class MfmaRowStationaryFp4(Mfma16x16x128Fp4):
    """``Mfma16x16x128Fp4`` issuing each half's quadrant row by row."""

    def _order(self):
        return row_stationary_order(self.n_tiles_a, self.n_tiles_b)


def _cvt_pk_fp4(old, a, b, scale_f32, sel):
    """v_cvt_scalef32_pk_fp4_f32: two f32 / scale -> 2 e2m1 into byte ``sel``."""
    return fx.Int32(
        _llvm.call_intrinsic(
            _T.i32,
            "llvm.amdgcn.cvt.scalef32.pk.fp4.f32",
            [
                fx.as_ir_value(old),
                fx.as_ir_value(a),
                fx.as_ir_value(b),
                fx.as_ir_value(scale_f32),
                fx.as_ir_value(fx.Int32(sel)),
            ],
            [],
            [],
        )
    )


def _fmin_nn(a, b):
    """v_min_f32 with nnan: the select-based clamp lowers to minnum on a canonicalized input (one more ``v_max x, x``
    per value); an MFMA accumulator holds no signalling NaN, so the value is the same."""
    fm = _ir.Attribute.parse("#arith.fastmath<nnan>")
    return fx.Float32(
        _arith.MinNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=fm).result
    )


def _swiglu_oai_x4(gs, us):
    """``reference.swiglu_oai`` on four values: g clamped above (``_fmin_nn``), u both sides, t = (g * alpha) *
    (-log2 e) (one folded multiply changes the last bit), sigmoid = rcp(1 + exp2(t)), g * sig * (u + 1); the multiplies
    and adds as v_pk_mul_f32 / v_pk_add_f32 on two pairs, the two pairs interleaved in program order so a v_exp / v_rcp
    sits next to the other pair's work, not right after the packed op that produces its input (gfx950 puts a wait state
    between them)."""
    lim = fx.Float32(SWIGLU_LIMIT)
    nlim = fx.Float32(-SWIGLU_LIMIT)
    g = [
        Vec.from_elements(
            [_fmin_nn(gs[2 * q], lim), _fmin_nn(gs[2 * q + 1], lim)], fx.Float32
        )
        for q in range(2)
    ]
    u = [
        Vec.from_elements(
            [_fmed3(us[2 * q], nlim, lim), _fmed3(us[2 * q + 1], nlim, lim)], fx.Float32
        )
        for q in range(2)
    ]
    t = [g[q] * fx.Float32(SWIGLU_ALPHA) for q in range(2)]
    t = [t[q] * fx.Float32(-1.4426950408889634) for q in range(2)]
    e = [
        fx.Float32(_rocdl.exp2(_T.f32, fx.as_ir_value(fx.Float32(t[q][k]))))
        for k in range(2)
        for q in range(2)
    ]  # order e00 e10 e01 e11
    d = [
        Vec.from_elements([e[q], e[2 + q]], fx.Float32) + fx.Float32(1.0)
        for q in range(2)
    ]
    r = [
        fx.Float32(_rocdl.rcp(_T.f32, fx.as_ir_value(fx.Float32(d[q][k]))))
        for k in range(2)
        for q in range(2)
    ]
    u1 = [u[q] + fx.Float32(1.0) for q in range(2)]
    gs_ = [g[q] * Vec.from_elements([r[q], r[2 + q]], fx.Float32) for q in range(2)]
    h = [gs_[q] * u1[q] for q in range(2)]
    return [fx.Float32(h[q][k]) for q in range(2) for k in range(2)]


def _permlane32_swap(d_a, d_b):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = _rocdl.permlane32_swap(
        pair_ty, fx.as_ir_value(d_a), fx.as_ir_value(d_b), False, False
    )
    return fx.Int32(_llvm.extractvalue(_T.i32, res, [0])), fx.Int32(
        _llvm.extractvalue(_T.i32, res, [1])
    )


def _e8m0_even_e2m1(amax):
    """Quark FP4 even scale of a nonnegative f32 amax, exponent byte >= 1: exponent(amax + half an e2m1 mantissa ulp,
    0x200000) - 2, the subtraction folded into the bias (a signed shift for tiny inputs)."""
    t = (_bits(amax) - fx.Int32(0xE00000)) >> 23
    return (t > fx.Int32(1)).select(t, fx.Int32(1))


def _e8m0_pair(amax_a, amax_b):
    """The e8m0 of two row tiles (ti 2 tp, 2 tp + 1) from their per-lane amaxes: a permlane16 swap of a with b puts rows
    (0, 1) / (2, 3) of each side by side, a permlane32 swap of that with a copy gives a in rows 0 / 2 and b in
    rows 1 / 3, one e8m0 per lane covers both tiles, and a permlane16 swap of it with a copy broadcasts each tile's
    to all rows. Per tile the same max over the same 4 lanes (l, l ^ 16, l ^ 32, l ^ 48) as two shuffle_xor steps
    (max is exact and order-free)."""
    x, y = _permlane16_swap(_bits(amax_a), _bits(amax_b))
    m = _maxf_nn(_as_f32(x), _as_f32(y))
    x, y = _permlane32_swap(_bits(m), _bits(m))
    e = _e8m0_even_e2m1(_maxf_nn(_as_f32(x), _as_f32(y)))
    return _permlane16_swap(e, e)


N_XCDS = 8
# the per-XCD claim counters: the tile map table's last entries
assert CLAIM_COUNTERS >= N_XCDS


def _cu_count() -> int:
    import torch

    return torch.cuda.get_device_properties(
        torch.accelerator.current_device_index()
    ).multi_processor_count


def _buffer_atomic_add(rsrc, voffset_bytes, value):
    """``old = rsrc[voffset]; rsrc[voffset] += value`` (i32, per lane; lanes with an out-of-range offset do nothing and
    return 0)."""
    return fx.Int32(
        _llvm.call_intrinsic(
            _T.i32,
            "llvm.amdgcn.raw.ptr.buffer.atomic.add.i32",
            [
                fx.as_ir_value(fx.Int32(value)),
                fx.as_ir_value(rsrc),
                fx.as_ir_value(fx.Int32(voffset_bytes)),
                fx.as_ir_value(fx.Int32(0)),
                fx.as_ir_value(fx.Int32(0)),
            ],
            [],
            [],
        )
    )


def interleave_w13_scales(w13_scale_shuffled: torch.Tensor) -> torch.Tensor:
    """Aiter's e8m0_shuffle'd W13 scales [E, 2I, H/32] (gate rows, then up rows) -> the gate/up-interleaved shuffle
    GEMM1 reads (the MXFP8 chain's layout)."""
    from ...common.shuffle import shuffle_scale

    e, n, k32 = w13_scale_shuffled.shape
    t = w13_scale_shuffled.reshape(e * n // 32, k32 // 8, 4, 16, 2, 2)
    raw = t.permute(0, 5, 3, 1, 4, 2).reshape(e, n, k32)  # row-major again
    return shuffle_scale(
        raw.reshape(e * n, k32), e, is_guinterleave=True, gate_up=True
    ).view(torch.uint8)
