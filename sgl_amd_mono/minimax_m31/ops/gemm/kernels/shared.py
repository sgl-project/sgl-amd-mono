# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/gemm/mxfp8_gateup_swiglu_n6144_k6144_i3072/gateup_swiglu_bf16.py
"""Device helpers shared by more than one gemm kernel."""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ...common.device import _raw

# VGPRs the kernel may hold at once. An MFMA operand is 8 contiguous VGPRs, so the register
# allocator runs out well before all 256 are live (measured: clean at 199 live, parking
# operands in AGPRs at 202). A parked operand is copied back with v_accvgpr_read right
# before its MFMA and races the AGPR write: wrong sums, some of them only now and then.
VGPR_BUDGET = 192


def _addr(t):
    """A tensor argument's device address (in a launch body)."""
    return fx.Int64(fx.ptrtoint(fx.get_iter(t)))


def _lds_ptr(byte_addr):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(byte_addr)))


def _lookahead(SW, RT, NI, RP, CP, a_vgprs=8, reserve=0, fold=1):
    """(W steps, A blocks) issued ahead of the MFMAs: the longest common horizon whose
    registers fit. Held at once: the operands in flight plus the one in use of each
    queue (8 VGPRs per 128-K operand), a scale dword per 32-row / 32-column group for
    every other W step, and the per-lane offset vector of every row / column tile.
    An A block is one (step, row tile) pair, or ``fold`` steps of the folded bf16 mode."""
    budget = VGPR_BUDGET - (RT + NI) - reserve
    best = None
    for la_a in range(1, SW * RT // fold + 1):
        la_w = min(SW, -(-la_a * fold // RT))
        regs = a_vgprs * (la_a + 1) + 8 * NI * (la_w + 1) + (CP + RP) * (la_w // 2 + 2)
        if regs > budget:
            break
        best = (la_w, la_a)
    assert best is not None, f"RT {RT} x NI {NI} leaves no VGPRs for the operands"
    return best


def _mfma(w_op, a_op, acc, sw, sa, jw, ia, k2):
    """One scaled 16x16x128 fp8 MFMA, accumulator pinned in AGPR (``=a`` / tied ``0``).
    Operand order (W, A): lane (q, r) accumulates out[row r, columns 4q .. 4q+3].
    Scale byte of a dword = op_sel + 2 * op_sel_hi (16-row / 16-col half, 128-K half)."""
    src2 = "$0" if acc is not None else "0"
    asm = (
        f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, {src2}, $3, $4 "
        f"op_sel:[{jw},{ia},0] op_sel_hi:[{k2},{k2},0] cbsz:0 blgp:0"
    )
    ops = [
        fx.as_ir_value(w_op),
        fx.as_ir_value(a_op),
        fx.as_ir_value(sw),
        fx.as_ir_value(sa),
    ]
    cons = "=a,v,v,v,v"
    if acc is not None:
        ops.append(fx.as_ir_value(acc))
        cons += ",0"
    return llvm.inline_asm(
        Vec.make_type(4, fx.Float32), ops, asm, cons, has_side_effects=True
    )


def _pin_accumulators(values):
    """Route the accumulators through an inline asm that outputs them again (tied
    ``=a`` / ``0``) with the XDL wait states inside: the reads that follow depend on
    this fence and cannot be hoisted right behind the last inline-asm MFMA (the
    compiler sees no hazard through the asm; without it the last MFMA of a wave was
    missing from half of each accumulator)."""
    one = len(values) == 1  # an inline asm with one output returns it bare
    ty = ir.Type.parse(
        "vector<4xf32>"
        if one
        else "!llvm.struct<(" + ", ".join(["vector<4xf32>"] * len(values)) + ")>"
    )
    constraints = ",".join(["=a"] * len(values) + [str(i) for i in range(len(values))])
    r = llvm.inline_asm(
        ty,
        [_raw(v) for v in values],
        "s_nop 15\ns_nop 15",
        constraints,
        has_side_effects=True,
    )
    if one:
        return [r]
    return [llvm.extractvalue(T.vec(4, T.f32), r, [i]) for i in range(len(values))]


def _row_shl(vals, n):
    """Each lane takes the value of lane + n of its 16-lane row (v_mov_b32 dpp row_shl;
    the last n lanes of a row get 0)."""
    zero = _raw(fx.Int32(0))
    return [
        fx.Int32(
            fx.rocdl.update_dpp(
                T.i32, zero, _raw(fx.Int32(v)), 0x100 + n, 0xF, 0xF, True
            )
        )
        for v in vals
    ]


def _sb():
    fx.rocdl.sched_barrier(0)


def _swap16(v):
    """(even-row value, odd-row value) of this lane's 16-lane row pair (klane q, q ^ 1)."""
    pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    raw = _raw(fx.Int32(v))
    res = fx.rocdl.permlane16_swap(pair_ty, raw, raw, False, False)
    return fx.Int32(llvm.extractvalue(T.i32, res, [0])), fx.Int32(
        llvm.extractvalue(T.i32, res, [1])
    )


def _swap32(v):
    """(low-half value, high-half value): the values of klanes 0/1 and 2/3."""
    pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    raw = _raw(fx.Int32(v))
    res = fx.rocdl.permlane32_swap(pair_ty, raw, raw, False, False)
    return fx.Int32(llvm.extractvalue(T.i32, res, [0])), fx.Int32(
        llvm.extractvalue(T.i32, res, [1])
    )


def ring_depth(mt: int) -> int:
    """Ring slots that fit the 160 KB LDS (one slot = (14 + mt) x 2 KB)."""
    return 4 if mt <= 6 else 3


def head_loader(lds_base, ring, slot_bytes):
    """Build the 16-byte LDS load shared by the BF16 and MXFP8 output heads."""

    def issue(rs, dst, src, b, soff, aux):
        addr = fx.rocdl.readfirstlane(T.i32, lds_base + (b % ring) * slot_bytes + dst)
        rocdl.raw_ptr_buffer_load_async_lds(
            rs,
            _lds_ptr(fx.Int32(addr)),
            fx.Int32(16).ir_value(),
            fx.Int32(src).ir_value(),
            fx.Int32(soff).ir_value(),
            fx.Int32(0).ir_value(),
            aux=aux,
        )

    return issue
