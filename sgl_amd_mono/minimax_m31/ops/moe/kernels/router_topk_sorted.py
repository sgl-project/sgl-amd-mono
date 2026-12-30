# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/moe/mxfp4_h6144_i768_e128_top4/router_topk_mxfp4_mxfp8_quant_sorted_tasks.py
"""Stable top-4 routing with optional MXFP4 and MXFP8 quantization workgroups."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common.device import _maxf_nn
from ...common.launch import PRELOAD_HINTS
from ...common.warm_up import launcher
from .router_topk import DPP_TREE, NEG_LOG2E, NW, _dpp
from .shared import _raw
from .shared_quant import dual_quant_group

SOURCES = kernel_sources(__name__)

H = 6144
BLOCKS = H // 32
assert BLOCKS % 64 == 0 and NW == 1


# DPP steps whose source lane is valid in every lane (quad_perm, row_half_mirror, row_mirror)
FULL_DPP = (0xB1, 0x4E, 0x141, 0x140)


def _dpp_full(v, ctrl):
    """``_dpp`` for a step with a valid source in every lane: with bound_ctrl the old value is
    not read, so LLVM needs no copy of ``v`` before the v_mov_b32_dpp (same result)."""
    return fx.Int32(
        _rocdl_ops.update_dpp(T.i32, _raw(v), _raw(v), ctrl, 0xF, 0xF, True)
    )


@functools.cache
@launcher
def get_sorted(
    num_experts: int,
    topk: int,
    split_k: int,
    token_major: bool = False,
    *,
    quantize: bool = False,
):
    """Each lane sorts its four choices once; the winning lane pops its head after each pick.

    Strict adjacent swaps keep the lower component first on ties. The tree's sixth DPP step only copies lane 31's
    result to lane 63, so the tree stops at five steps and reads lane 31.

    Args:
        token_major: contiguous [m, S, 128] partials, read at constant split offsets.
        quantize: append three workgroups per token when the router GEMM did not quantize.
    """
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert num_experts == 128 and topk == 4
    E, K, S = num_experts, topk, split_k
    assert not token_major or S in (16, 48)
    mode = "mxfp4_mxfp8_quant_sorted_tasks" if quantize else "sorted"
    name = f"router_splitk_biased_top{K}_{mode}_h{H}_e{E}_s{S}"
    if token_major:
        name += "_token_partials"

    @flyc.jit
    def select(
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
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        t = pid * NW + wave
        if t < i32_m:
            pr = bo.create_buffer_resource_from_addr(
                arg_part, num_records_bytes=i64_part_bytes
            )
            br = bo.create_buffer_resource_from_addr(arg_bias, num_records_bytes=E * 4)
            out_bytes = fx.Int64(i32_m) * fx.Int64(i32_stk) * 4
            wr = bo.create_buffer_resource_from_addr(arg_w, num_records_bytes=out_bytes)
            ir = bo.create_buffer_resource_from_addr(
                arg_ids, num_records_bytes=out_bytes
            )
            has = lane < E // 4
            el = lane % 32 * 4 + lane // 32 * 2
            base = t * (S * E if const_expr(token_major) else i32_sm) + el
            parts = [
                Vec(
                    bo.buffer_load(
                        pr,
                        base + k * (E if const_expr(token_major) else i32_sk),
                        vec_width=2,
                        dtype=fx.Float32,
                    )
                )
                for k in range_constexpr(S)
            ]
            bias = Vec(
                bo.buffer_load(br, lane * 4, vec_width=4, dtype=fx.Float32, mask=has)
            )
            neg_inf = fx.Float32(float("-inf"))
            ss = []
            for i in range_constexpr(2):
                x = fx.Float32(0.0)
                for k in range_constexpr(S):
                    x = x + fx.Float32(parts[k][i])
                y = (x.to(fx.Float64) * fx.Float64(NEG_LOG2E)).to(fx.Float32)
                ss.append(fx.Float32(fx.rocdl.rcp(T.f32, fx.Float32(1.0) + y.exp2())))
            # components 2 / 3 back to the quartet's lower lane, for the same argmax tree and ties
            sig = [
                ss[0],
                ss[1],
                fx.Int32(
                    fx.rocdl.ds_bpermute(
                        T.i32, (lane ^ 32) * 4, ss[0].bitcast(fx.Int32)
                    )
                ).bitcast(fx.Float32),
                fx.Int32(
                    fx.rocdl.ds_bpermute(
                        T.i32, (lane ^ 32) * 4, ss[1].bitcast(fx.Int32)
                    )
                ).bitcast(fx.Float32),
            ]
            choice = [
                has.select(sig[i] + fx.Float32(bias[i]), neg_inf)
                for i in range_constexpr(4)
            ]
            # Strict argmax ignores NaNs and -inf; keep that behavior in the queue.
            choice = [(v > neg_inf).select(v, neg_inf) for v in choice]
            local_ids = [lane * 4 + i for i in range_constexpr(4)]
            # stable insertion network: ties keep the component order
            for a, b in ((0, 1), (1, 2), (0, 1), (2, 3), (1, 2), (0, 1)):
                take = choice[b] > choice[a]
                va, vb = choice[a], choice[b]
                ia, ib = local_ids[a], local_ids[b]
                choice[a], choice[b] = take.select(vb, va), take.select(va, vb)
                local_ids[a], local_ids[b] = take.select(ib, ia), take.select(ia, ib)
            total = fx.Float32(0.0)
            out_id = fx.Int32(0)
            out_val = fx.Float32(0.0)
            for k in range_constexpr(K):
                mv = choice[0]
                mi = (mv > neg_inf).select(local_ids[0], fx.Int32(k))
                for ctrl in DPP_TREE[:-1]:
                    dpp = _dpp_full if ctrl in FULL_DPP else _dpp
                    rv = dpp(mv.bitcast(fx.Int32), ctrl).bitcast(fx.Float32)
                    ri = dpp(mi, ctrl)
                    take = rv > mv
                    mv = _maxf_nn(rv, mv)
                    mi = take.select(ri, mi)
                idx = fx.Int32(fx.rocdl.readlane(T.i32, mi, fx.Int32(31)))
                owner, comp = idx >> 2, idx & 3
                # expert idx: element comp % 2 of lane owner + 32 (comp // 2), also the strict argmax's fallback index
                source_lane = owner + ((comp & 2) << 4)
                local_w = ((comp & 1) == 1).select(ss[1], ss[0])
                w = fx.Int32(
                    fx.rocdl.readlane(T.i32, local_w.bitcast(fx.Int32), source_lane)
                ).bitcast(fx.Float32)
                # Only the lane that supplied the global pick advances its queue.
                pick = lane == owner
                for i in range_constexpr(3):
                    choice[i] = pick.select(choice[i + 1], choice[i])
                    local_ids[i] = pick.select(local_ids[i + 1], local_ids[i])
                choice[3] = pick.select(neg_inf, choice[3])
                total = total + w
                out_id = (lane == k).select(idx, out_id)
                out_val = (lane == k).select(w, out_val)
            scale = i32_scale.bitcast(fx.Float32)
            factor = scale / total
            off = t * i32_stk + lane
            bo.buffer_store(out_val * factor, wr, off, mask=lane < K)
            bo.buffer_store(out_id, ir, off, mask=lane < K)

    if quantize:

        @flyc.kernel(name=name, known_block_size=[64, 1, 1])
        def top4_quant(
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
            arg_x: fx.Int64,  # bf16 [M, H] row-major (the router GEMM's input)
            arg_q: fx.Int64,  # e2m1 codes [M, H / 2]
            arg_s: fx.Int64,  # routed e8m0 [M,H/32]
            arg_q8: fx.Int64,
            arg_s8: fx.Int64,
        ):
            select(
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
            )
            if fx.block_idx.x >= i32_m:
                block = (fx.block_idx.x - i32_m) * 64 + fx.thread_idx.x
                dual_quant_group(i32_m, arg_x, arg_q, arg_s, arg_q8, arg_s8, block)

        @flyc.jit
        def launch(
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
            arg_x: fx.Int64,  # bf16 [M, H] row-major (the router GEMM's input)
            arg_q: fx.Int64,  # e2m1 codes [M, H / 2]
            arg_s: fx.Int64,  # routed e8m0 [M,H/32]
            arg_q8: fx.Int64,
            arg_s8: fx.Int64,
            stream: fx.Stream,
        ):
            _ = keyed
            top4_quant(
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
                arg_x,
                arg_q,
                arg_s,
                arg_q8,
                arg_s8,
            ).launch(
                grid=(fx.Int64(i32_m * (1 + BLOCKS // 64)), 1, 1),
                block=(64, 1, 1),
                stream=stream,
            )
    else:

        @flyc.kernel(name=name, known_block_size=[64, 1, 1])
        def top4_only(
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
            select(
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
            )

        @flyc.jit
        def launch(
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
            stream: fx.Stream,
        ):
            _ = keyed
            top4_only(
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
            ).launch(grid=(fx.Int64(i32_m), 1, 1), block=(64, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch
