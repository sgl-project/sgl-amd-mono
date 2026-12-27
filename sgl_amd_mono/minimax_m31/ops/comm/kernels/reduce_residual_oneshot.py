# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""One-hop TP4 reduction, residual add and Gemma RMSNorm.

Each workgroup owns one row. Eager calls stage the partial in a parity buffer.
Captured inputs registered for peer reads can skip that copy. Those waves publish
2e for readiness and 2e + 1 after the sum. They must hear from every reader
before returning. Both paths sum ranks in the row owner's order.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import buffer_ops
from ...common.device import (
    _block_sum,
    bf16x8,
    pk_bf16,
    rsqrt_rn,
    seq_sum_sq,
    wave_sum_lane63,
)
from ...common.h6144_layout import H
from ...common.launch import PRELOAD_HINTS
from ...norm.kernels.add import NW
from .reduce_residual_common import (
    SYS,
    WORLD,
    _enter_fp32_ftz,
    _restore_fp32_denorm_mode,
    _spin,
    _sum4_hardware_ftz,
)
from .shared import _flag_store, load_ptrs, sel4

SOURCES = kernel_sources(__name__)

NT = 64 * NW  # 768 threads
ROWB = H * 2
ONESHOT_ROWS = 32  # the staging buffer's rows per parity
MAX_ROWS = 1 << 13  # the call-count array (shared with the other variants' rows)
STAGE_OFF = 0  # [2, ONESHOT_ROWS, H] bf16 staged partials
# signal word (b * NW + v) * WORLD + s: wave v of rank s staged its part of row b
WFLAG_OFF = STAGE_OFF + 2 * ONESHOT_ROWS * ROWB
# Give the wide flag protocol a separate region to prevent kernels from
# interpreting a narrow flag as a completion.
WIDE_FLAG_OFF = WFLAG_OFF + 8192
ONESHOT_BUF_BYTES = WIDE_FLAG_OFF + ONESHOT_ROWS * NW * 128


def compile_ar_add_rmsnorm_oneshot(
    owner_order=False, wide_flags=False, *, registered=False
):
    keyed = key_tuple(locals(), SOURCES)
    capacity = ONESHOT_ROWS
    # Words 4..7 of each 128-byte line are for the BF16 direct readers.
    wave_flag_off = WIDE_FLAG_OFF if registered or wide_flags else WFLAG_OFF
    stride = 128 if registered or wide_flags else WORLD * 4
    offset = 16 if registered else 0
    suffix = "_owner_order" if owner_order else ""
    if registered:
        suffix = "_pull_ack"
    elif wide_flags:
        suffix += "_flags128"
    name = f"allreduce_oneshot{suffix}_scoped_ftz_ranks4_gemma_add_rmsnorm_h6144"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, 16]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        i32_q: fx.Int32,  # ceil(rows / 4): row b's 2-stage chunk owner is b / q
        i32_me: fx.Int32,
        i32_sx: fx.Int32,  # partial row stride (elements, a multiple of 8)
        i32_sr: fx.Int32,  # residual row stride (elements, a multiple of 8)
        arg_x: fx.Int64,  # BF16 partial or four registered addresses
        arg_b0: fx.Int64,  # the ranks' buffers
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,  # residual [rows, H] bf16
        arg_w: fx.Int64,  # norm weight [H] bf16
        arg_out: fx.Int64,  # [rows, H] bf16
        arg_res: fx.Int64,  # residual out [rows, H] bf16
        arg_cnt: fx.Int64,  # int32[MAX_ROWS] call counts
        i32_eps: fx.Int32,  # fp32 bits
    ):
        tx, rw = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me = i32_me
        smem = fx.SharedAllocator().allocate(Shared).peek()
        part = smem.part.ptr
        bs = (arg_b0, arg_b1, arg_b2, arg_b3)
        mine = sel4(me, *bs)
        cr = buffer_ops.create_buffer_resource_from_addr(
            arg_cnt, num_records_bytes=MAX_ROWS * 4
        )
        e = (
            fx.Int32(
                buffer_ops.buffer_load(
                    cr, rw, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )
            + 1
        )
        off = tx * 4
        rowoff = fx.Int64(rw) * ROWB

        def load(base, cm=0):
            rs = buffer_ops.create_buffer_resource_from_addr(
                base, num_records_bytes=ROWB
            )
            return Vec(
                buffer_ops.buffer_load(
                    rs, off, vec_width=4, dtype=fx.Int32, cache_modifier=cm
                )
            )

        if const_expr(registered):
            xs = load_ptrs(arg_x)
        else:
            mycopy = (
                fx.Int64(STAGE_OFF) + (fx.Int64(e & 1) * capacity + fx.Int64(rw)) * ROWB
            )
            local = load(arg_x + fx.Int64(rw) * fx.Int64(i32_sx * 2))
            stg = buffer_ops.create_buffer_resource_from_addr(
                mine + mycopy, num_records_bytes=ROWB
            )
            buffer_ops.buffer_store(local, stg, off, cache_modifier=SYS)
        rv = load(arg_r + fx.Int64(rw) * fx.Int64(i32_sr * 2))
        wv = load(arg_w)
        if const_expr(not registered):
            fx.rocdl.s_waitcnt(vmcnt=0)
        pl = (me + 1 + lane) % WORLD
        wflag = fx.Int64(wave_flag_off) + fx.Int64((rw * NW + wave) * stride + offset)
        ready = e * 2 if const_expr(registered) else e
        if lane < WORLD - 1:
            _flag_store(sel4(pl, *bs) + wflag + fx.Int64(me * 4), ready)
            _spin(mine, mine + wflag + fx.Int64(pl * 4), ready)
        if const_expr(registered):
            owner = rw // i32_q
            d = (owner - me + WORLD) % WORLD
            my_v = load(sel4(me, *xs) + rowoff, 0)
            peers = [
                load(sel4((me + 1 + t) % WORLD, *xs) + rowoff, SYS)
                for t in range_constexpr(WORLD - 1)
            ]
            byk = [my_v] + peers
            ordered = [
                Vec.from_elements(
                    [
                        sel4(
                            d,
                            fx.Int32(byk[i % WORLD][n]),
                            fx.Int32(byk[(1 + i) % WORLD][n]),
                            fx.Int32(byk[(2 + i) % WORLD][n]),
                            fx.Int32(byk[(3 + i) % WORLD][n]),
                        )
                        for n in range_constexpr(4)
                    ],
                    fx.Int32,
                )
                for i in range_constexpr(WORLD)
            ]
            ordered, mode = _enter_fp32_ftz(ordered)
        elif const_expr(owner_order):
            owner = rw // i32_q
            ordered = [
                load(sel4((owner + t) % WORLD, *bs) + mycopy, SYS)
                for t in range_constexpr(WORLD)
            ]
            ordered, mode = _enter_fp32_ftz(ordered)
        else:
            peer = [
                load(sel4((me + 1 + t) % WORLD, *bs) + mycopy, SYS)
                for t in range_constexpr(WORLD - 1)
            ]
            # packs by rank me + k -> in the order c, c + 1, c + 2, c + 3
            d = (rw // i32_q - me + WORLD) % WORLD
            allv, mode = _enter_fp32_ftz([local] + peer)
            byk = allv
            ordered = [
                Vec.from_elements(
                    [
                        sel4(
                            d,
                            fx.Int32(byk[i % WORLD][n]),
                            fx.Int32(byk[(1 + i) % WORLD][n]),
                            fx.Int32(byk[(2 + i) % WORLD][n]),
                            fx.Int32(byk[(3 + i) % WORLD][n]),
                        )
                        for n in range_constexpr(4)
                    ],
                    fx.Int32,
                )
                for i in range_constexpr(WORLD)
            ]
            # the residual pack crosses the restore too (an inline asm needs 2+ outputs to return a struct): nothing of the
            # norm runs before the mode is restored
        reduced, rv = _restore_fp32_denorm_mode([_sum4_hardware_ftz(ordered), rv], mode)
        if const_expr(registered):
            if lane < WORLD - 1:
                _flag_store(sel4(pl, *bs) + wflag + fx.Int64(me * 4), ready + 1)
        xv = bf16x8(reduced)
        rvf = bf16x8(rv)
        wvf = bf16x8(wv)
        s = [xv[n] + rvf[n] for n in range_constexpr(8)]
        resr = buffer_ops.create_buffer_resource_from_addr(
            arg_res + rowoff, num_records_bytes=ROWB
        )
        res = [pk_bf16(s[2 * n], s[2 * n + 1]) for n in range_constexpr(4)]
        buffer_ops.buffer_store(Vec.from_elements(res, fx.Int32), resr, off)
        acc = wave_sum_lane63(seq_sum_sq(s))
        if lane == 63:
            part[wave] = acc
        fx.gpu.barrier()
        rstd = rsqrt_rn(
            _block_sum([part[n] for n in range_constexpr(NW)]),
            i32_eps.bitcast(fx.Float32),
        )
        y = [(s[n] * rstd) * (wvf[n] + fx.Float32(1.0)) for n in range_constexpr(8)]
        out = [pk_bf16(y[2 * n], y[2 * n + 1]) for n in range_constexpr(4)]
        outr = buffer_ops.create_buffer_resource_from_addr(
            arg_out + rowoff, num_records_bytes=ROWB
        )
        buffer_ops.buffer_store(Vec.from_elements(out, fx.Int32), outr, off)
        if const_expr(registered):
            if lane < WORLD - 1:
                _spin(mine, mine + wflag + fx.Int64(pl * 4), ready + 1)
        buffer_ops.buffer_store(e, cr, rw, mask=tx == 0)

    @flyc.jit
    def launch_ar_add_rmsnorm_oneshot(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sx: fx.Int32,
        i32_sr: fx.Int32,
        arg_x: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_out: fx.Int64,
        arg_res: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_q,
            i32_me,
            i32_sx,
            i32_sr,
            arg_x,
            arg_b0,
            arg_b1,
            arg_b2,
            arg_b3,
            arg_r,
            arg_w,
            arg_out,
            arg_res,
            arg_cnt,
            i32_eps,
        ).launch(grid=(fx.Int64(i32_rows), 1, 1), block=(NT, 1, 1), stream=stream)

    launch_ar_add_rmsnorm_oneshot.kernel_name = name
    launch_ar_add_rmsnorm_oneshot.compile_hints = PRELOAD_HINTS
    return launch_ar_add_rmsnorm_oneshot
