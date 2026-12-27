# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Recover the four winning experts using AITER's split order and DPP tie order.

One wave processes one token at small sizes or two independent half waves
above 4096 tokens. Both layouts give a lane the same quartet for selection.
"""

import functools
import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.ops import written_order
from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import buffer_ops
from ...common.launch import PRELOAD_HINTS, run_compiled
from ...common.warm_up import launcher

SOURCES = kernel_sources(__name__)

# Use one wave per workgroup to distribute partial loads across CUs.
NW = 1
NEG_LOG2E = -1.44269504088896340736
# AITER's wave_reduce on gfx9: quad_perm [1,0,3,2], quad_perm [2,3,0,1],
# row_half_mirror, row_mirror, row_bcast:15, row_bcast:31
DPP_TREE = (0xB1, 0x4E, 0x141, 0x140, 0x142, 0x143)


def _ir(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _dpp(v, ctrl):
    """v_mov_b32_dpp, all rows / banks: an invalid source lane keeps its value (the lane-63 result never reads one)."""
    return fx.Int32(_rocdl_ops.update_dpp(T.i32, _ir(v), _ir(v), ctrl, 0xF, 0xF, False))


@launcher
def compile_router_topk(split_k: int, tokens_per_wave: int):
    keyed = key_tuple(locals(), SOURCES)
    E, K, S = 128, 4, split_k
    assert tokens_per_wave in (1, 2)
    tpw = tokens_per_wave
    LPT = 64 // tpw
    width = 2 * tpw
    # The last DPP broadcast crosses the half-wave boundary.
    tree = DPP_TREE if tpw == 1 else DPP_TREE[:-1]
    name = f"router_splitk_top4_e128_s{S}_t{tpw}"

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        arg_part: fx.Int64,  # split-K partials, fp32, [M, S, E] by strides
        arg_bias: fx.Int64,  # correction bias [E] fp32
        arg_w: fx.Int64,  # top-k weights fp32, row stride i32_stk
        arg_ids: fx.Int64,  # top-k ids int32, row stride i32_stk
        i64_part_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sm: fx.Int32,  # partial strides (elements): token, split
        i32_sk: fx.Int32,
        i32_stk: fx.Int32,
        i32_scale: fx.Int32,  # routed_scaling_factor (fp32 bits)
    ):
        tx, pid = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        t0 = pid * tpw
        if t0 < i32_m:
            pr = buffer_ops.create_buffer_resource_from_addr(
                arg_part, num_records_bytes=i64_part_bytes
            )
            br = buffer_ops.create_buffer_resource_from_addr(
                arg_bias, num_records_bytes=E * 4
            )
            out_bytes = fx.Int64(i32_m) * fx.Int64(i32_stk) * 4
            wr = buffer_ops.create_buffer_resource_from_addr(
                arg_w, num_records_bytes=out_bytes
            )
            ir = buffer_ops.create_buffer_resource_from_addr(
                arg_ids, num_records_bytes=out_bytes
            )
            if const_expr(tpw == 1):
                # Lane j and j + 32 read two values each for the same token.
                t, lh = t0, lane
                base = t * i32_sm + lane % 32 * 4 + lane // 32 * 2
                has = lane < 32
                valid = None
            else:
                t, lh = t0 + lane // 32, lane % 32
                base = t * i32_sm + lh * 4
                has = t < i32_m
                valid = has
            # Mask both reads and writes for the odd token at the end.
            # Issue all independent split loads before consuming the first.
            with written_order():
                parts = [
                    Vec(
                        buffer_ops.buffer_load(
                            pr,
                            base + k * i32_sk,
                            vec_width=width,
                            dtype=fx.Float32,
                            mask=valid,
                        )
                    )
                    for k in range_constexpr(S)
                ]
                bias = Vec(
                    buffer_ops.buffer_load(
                        br, lh * 4, vec_width=4, dtype=fx.Float32, mask=lh < 32
                    )
                )
                sig = []
                for i in range_constexpr(width):
                    x = fx.Float32(0.0)
                    for k in range_constexpr(S):
                        x = x + fx.Float32(parts[k][i])
                    y = (x.to(fx.Float64) * fx.Float64(NEG_LOG2E)).to(fx.Float32)
                    sig.append(
                        fx.Float32(fx.rocdl.rcp(T.f32, fx.Float32(1.0) + y.exp2()))
                    )
            if const_expr(tpw == 1):
                for i in range_constexpr(2):
                    sig.append(
                        fx.Int32(
                            fx.rocdl.ds_bpermute(
                                T.i32, (lane ^ 32) * 4, sig[i].bitcast(fx.Int32)
                            )
                        ).bitcast(fx.Float32)
                    )
            neg_inf = fx.Float32(float("-inf"))
            choice = [
                has.select(sig[i] + fx.Float32(bias[i]), neg_inf)
                for i in range_constexpr(4)
            ]
            total = fx.Float32(0.0)
            out_id = fx.Int32(0)
            out_val = fx.Float32(0.0)
            for k in range_constexpr(K):
                mv = neg_inf
                mi = fx.Int32(k)
                for i in range_constexpr(4):
                    take = choice[i] > mv
                    mv = take.select(choice[i], mv)
                    mi = take.select(lh * 4 + i, mi)
                for ctrl in tree:
                    rv = _dpp(mv.bitcast(fx.Int32), ctrl).bitcast(fx.Float32)
                    ri = _dpp(mi, ctrl)
                    take = rv > mv
                    mv = take.select(rv, mv)
                    mi = take.select(ri, mi)
                picks = []
                for h in range_constexpr(tpw):
                    hidx = fx.Int32(
                        fx.rocdl.readlane(T.i32, mi, fx.Int32(LPT * h + LPT - 1))
                    )
                    howner = hidx // 4 + LPT * h
                    hcomp = hidx % 4
                    # The winning component is uniform for each half. Select
                    # first, then read just one register from its owner.
                    local = sig[0]
                    for i in range_constexpr(1, 4):
                        local = (hcomp == i).select(sig[i], local)
                    hw = fx.Int32(
                        fx.rocdl.readlane(T.i32, local.bitcast(fx.Int32), howner)
                    ).bitcast(fx.Float32)
                    picks.append((hidx, howner, hw))
                idx, owner, w = picks[0]
                if const_expr(tpw == 2):
                    upper = lane >= LPT
                    idx = upper.select(picks[1][0], idx)
                    owner = upper.select(picks[1][1], owner)
                    w = upper.select(picks[1][2], w)
                comp = idx % 4
                for i in range_constexpr(4):
                    choice[i] = ((lane == owner) & (comp == i)).select(
                        neg_inf, choice[i]
                    )
                total = total + w
                out_id = (lh == k).select(idx, out_id)
                out_val = (lh == k).select(w, out_val)
            scale = i32_scale.bitcast(fx.Float32)
            factor = scale / total
            off = t * i32_stk + lh
            keep = lh < K
            if const_expr(tpw == 2):
                keep = keep & (t < i32_m)
            buffer_ops.buffer_store(out_val * factor, wr, off, mask=keep)
            buffer_ops.buffer_store(out_id, ir, off, mask=keep)

    @flyc.jit
    def launch_router_topk_mxfp4_moe(
        arg_part: fx.Int64,
        arg_bias: fx.Int64,
        arg_w: fx.Int64,
        arg_ids: fx.Int64,
        i64_part_bytes: fx.Int64,
        i32_m: fx.Int32,
        i32_sm: fx.Int32,
        i32_sk: fx.Int32,
        i32_stk: fx.Int32,
        i32_scale: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            arg_part,
            arg_bias,
            arg_w,
            arg_ids,
            i64_part_bytes,
            i32_m,
            i32_sm,
            i32_sk,
            i32_stk,
            i32_scale,
        ).launch(
            grid=(fx.Int64((i32_m + (NW * tpw - 1)) // (NW * tpw)), 1, 1),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    launch_router_topk_mxfp4_moe.kernel_name = name
    launch_router_topk_mxfp4_moe.compile_hints = PRELOAD_HINTS
    return launch_router_topk_mxfp4_moe


_get_kernel = functools.cache(compile_router_topk)


def splitk_biased_topk(
    partials: torch.Tensor,  # [M, split_k, E] fp32 (any strides, last dim dense)
    correction_bias: torch.Tensor,  # [E] fp32
    topk_weights: torch.Tensor,  # [M, topk] fp32 (row stride free)
    topk_ids: torch.Tensor,  # [M, topk] int32, same row stride
    routed_scaling_factor: float,
) -> None:
    """Sums the router's split-K partials and runs AITER's biased top-k (one group, renormalized) on the logits: AITER's
    ids and weights bit for bit."""
    m, split_k, num_experts = partials.shape
    if m == 0:
        return
    assert partials.dtype == torch.float32 and partials.stride(2) == 1
    assert correction_bias.dtype == torch.float32 and correction_bias.is_contiguous()
    assert topk_weights.stride(1) == 1 and topk_ids.stride(1) == 1
    assert topk_weights.stride(0) == topk_ids.stride(0)
    assert topk_weights.shape == topk_ids.shape == (m, 4)
    end = (
        (m - 1) * partials.stride(0) + (split_k - 1) * partials.stride(1) + num_experts
    )
    assert num_experts == 128 and correction_bias.numel() == 128
    tpw = 1 if m <= 4096 else 2
    run_compiled(
        _get_kernel(split_k, tpw),
        partials.data_ptr(),
        correction_bias.data_ptr(),
        topk_weights.data_ptr(),
        topk_ids.data_ptr(),
        end * 4,
        m,
        partials.stride(0),
        partials.stride(1),
        topk_ids.stride(0),
        struct.unpack("<i", struct.pack("<f", routed_scaling_factor))[0],
        torch.cuda.current_stream(),
    )
