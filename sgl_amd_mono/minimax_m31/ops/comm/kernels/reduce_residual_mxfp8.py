# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Shared TP reduction, Gemma residual RMSNorm and tiled MXFP8 output.

Each workgroup reduces one row. Inputs are either four routed expert slots
plus the shared expert, a local BF16 partial, or a captured table of peer
pointers. Only the first two need to stage their partial before the handoff.
The source selects the flag layout and the input ABI at compile time.
The reduction order, BF16 rounding and quantization are identical.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import buffer_ops
from ...common.device import (
    _codes,
    _e8m0,
    _set_fp16_ovfl,
    bf16x8,
    pk_bf16,
    rsqrt_rn,
    seq_sum_sq,
    swap_xor1,
    wave_sum_lane63,
    xcd_grid,
    xcd_row,
)
from ...common.h6144_layout import H, _code_off, _scale_off
from ...common.launch import PRELOAD_HINTS
from ...norm.kernels.add_mxfp8 import NT as CODE_NT
from ...norm.kernels.add_mxfp8 import _block_sum
from . import reduce_residual_register as partial
from .reduce_residual_common import (
    ARR,
    BUF_BYTES,
    LINE,
    MAX_ROWS,
    RED,
    RED_OFF,
    SYS,
    WORLD,
    _enter_fp32_ftz,
    _restore_fp32_denorm_mode,
    _spin,
    _sum4_hardware_ftz,
    arrive,
    publish,
    wait_pullers,
    wait_reduced,
)
from .shared import _flag_store, load_ptrs, sel4, sum4, unrotate

SOURCES = kernel_sources(__name__)

NW = 8
NT = 64 * NW
ROWB = H * 2
SLOTS = 4
STG_OFF = BUF_BYTES  # the staged partials [MAX_ROWS, H] bf16, after common's buffer
SLOTS_BUF_BYTES = STG_OFF + MAX_ROWS * ROWB
assert NW * WORLD <= LINE  # per-wave flag words: ARR (b, v, s) and RED (b, v)


@flyc.jit
def arrive_wave(b0, b1, b2, b3, c, me, b, v, e, puller):
    """A puller wave v's lane 0 stores e into ARR (b, v, me) on the reducer c (after
    the wave's own ``vmcnt(0)``: its staged columns are stored)."""
    if puller & ((fx.thread_idx.x % 64) == 0):
        _flag_store(
            sel4(c, b0, b1, b2, b3) + fx.Int64((ARR + b * LINE + v * WORLD + me) * 4), e
        )


@flyc.jit
def wait_pullers_wave(mine, me, b, v, e, reducer):
    """The reducer wave v's lanes 0-2 spin until ARR (b, v, s) of the 3 pullers reach
    e; the wave's other lanes wait at the branch's join. A poll waits for the
    wave's outstanding vector loads (vmcnt): issue none before it."""
    lane = fx.thread_idx.x % 64
    if reducer & (lane < WORLD - 1):
        _spin(
            mine,
            mine + fx.Int64((ARR + b * LINE + v * WORLD + (me + 1 + lane) % WORLD) * 4),
            e,
        )


@flyc.jit
def publish_wave(b0, b1, b2, b3, me, b, v, e, reducer):
    """The reducer wave v's lanes 0-2 store e into RED (b, v) on the 3 pullers."""
    lane = fx.thread_idx.x % 64
    if reducer & (lane < WORLD - 1):
        p = (me + 1 + lane) % WORLD
        _flag_store(sel4(p, b0, b1, b2, b3) + fx.Int64((RED + b * LINE + v) * 4), e)


@flyc.jit
def wait_reduced_wave(mine, b, v, e):
    """A puller wave v's lane 0 spins until RED (b, v) reaches e."""
    if (fx.thread_idx.x % 64) == 0:
        _spin(mine, mine + fx.Int64((RED + b * LINE + v) * 4), e)


def local_sum(slots, shared):
    """bf16((((s0 + s1) + s2) + s3) + shared) of 16 B packs, fp32 adds."""
    vs = [bf16x8(p) for p in slots] + [bf16x8(shared)]
    acc = vs[0]
    for v in vs[1:]:
        acc = [acc[n] + v[n] for n in range_constexpr(8)]
    return Vec.from_elements(
        [pk_bf16(acc[2 * n], acc[2 * n + 1]) for n in range_constexpr(4)], fx.Int32
    )


def compile_ar_mxfp8(source, wave_handoffs, scoped_ftz, *, reducer_only=False):
    """Specialize the input and flag layout before graph capture."""
    keyed = key_tuple(locals(), SOURCES)
    if source not in ("slots", "partial", "registered"):
        raise ValueError(f"unsupported reduction input {source!r}")
    slots = source == "slots"
    registered = source == "registered"
    assert not registered or scoped_ftz
    assert not reducer_only or (slots and wave_handoffs and scoped_ftz)
    # The first input is an expert pointer for slots and a row stride for
    # BF16 partials. Preserve each ABI, including scalar size and alignment.
    Input = fx.Int64 if slots else fx.Int32
    reduced_offset = RED_OFF if slots else partial.RED_OFF
    stage_offset = STG_OFF if slots else (0 if registered else partial.STG_OFF)
    signal = arrive_wave if slots else partial.register_arrive
    wait_inputs = wait_pullers_wave if slots else partial.register_wait_pullers
    signal_result = publish_wave if slots else partial.register_publish
    wait_result = wait_reduced_wave if slots else partial.register_wait_reduced
    R = 1
    name = (
        ("sum_slots4_shared_allreduce_" if slots else "allreduce_register_")
        + ("scoped_ftz_" if scoped_ftz else "")
        + "ranks4_gemma_add_rmsnorm_mxfp8_tiled_h6144"
        + ("_reducer" if reducer_only else "")
        + ("_wave_handoffs" if wave_handoffs else "")
        + ("_peer" if registered else "")
    )

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, NW * R]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,  # rows per chunk ceil(rows / 4); grid = 4 xcd_grid(ceil(q / R))
        i32_me: fx.Int32,
        i32_sr: fx.Int32,  # residual row stride (elements, a multiple of 8)
        arg_slots_or_stride: Input,
        arg_x: fx.Int64,  # shared expert, partial rows or peer table
        arg_b0: fx.Int64,  # the ranks' flag + reduced-row + staging buffers
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,  # residual [rows, H] bf16
        arg_w: fx.Int64,  # norm weight [H] bf16
        arg_res: fx.Int64,  # residual out [rows, H] bf16
        arg_q: fx.Int64,  # codes e4m3, (16, 16) tiles of 16 rows
        arg_s: fx.Int64,  # scales u8, AITER layout
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        arg_cnt: fx.Int64,  # int32[MAX_ROWS] call counts
        i32_eps: fx.Int32,  # fp32 bits
    ):
        _set_fp16_ovfl()
        tx, b = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        me, q = i32_me, i32_q
        # the workgroup's rows: c q + j0 + r, r < R
        qg = (q + (R - 1)) // R
        qp = (qg + 7) // 8 * 8
        one, zero = fx.Int32(1), fx.Int32(0)
        grp = (
            (b >= qp).select(one, zero)
            + (b >= 2 * qp).select(one, zero)
            + (b >= 3 * qp).select(one, zero)
        )
        jg, inq = xcd_row(b - grp * qp, qg)
        c = (me + grp) % WORLD
        j0 = jg * R  # the first row's slot in its reducer's buffer
        rw0 = c * q + j0
        live = inq & (rw0 < i32_rows)
        reducer = (grp == 0) & live
        puller = (grp != 0) & live
        if live:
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
                        cr, rw0, vec_width=1, dtype=fx.Int32, is_scalar=True
                    )
                )
                + 1
            )
            has1 = tx < 256  # second chunk (columns 4096 + 8 t) inside the row
            offs = [tx * 4, tx * 4 + 2048]
            always = fx.Boolean(True)
            rws = [rw0 + r for r in range_constexpr(R)]
            oks = [always] + [
                (j0 + r < q) & (rw0 + r < i32_rows) for r in range_constexpr(1, R)
            ]
            rowoffs = [fx.Int64(rws[r]) * ROWB for r in range_constexpr(R)]

            def row(base, cm, m):
                rs = buffer_ops.create_buffer_resource_from_addr(
                    base, num_records_bytes=ROWB
                )
                return [
                    Vec(
                        buffer_ops.buffer_load(
                            rs,
                            offs[h],
                            vec_width=4,
                            dtype=fx.Int32,
                            mask=m if h == 0 else m & has1,
                            cache_modifier=cm,
                        )
                    )
                    for h in range_constexpr(2)
                ]

            def store_row(vs, base, m, cm):
                rs = buffer_ops.create_buffer_resource_from_addr(
                    base, num_records_bytes=ROWB
                )
                for h in range_constexpr(2):
                    buffer_ops.buffer_store(
                        vs[h],
                        rs,
                        offs[h],
                        mask=m if h == 0 else m & has1,
                        cache_modifier=cm,
                    )

            if const_expr(registered):
                xs = load_ptrs(arg_x)
                local = [
                    row(sel4(me, *xs) + rowoffs[r], 0, reducer & oks[r])
                    for r in range_constexpr(R)
                ]
            else:
                xs = bs

                def local_row(r):
                    if const_expr(slots):
                        sbase = arg_slots_or_stride + fx.Int64(rws[r]) * (SLOTS * ROWB)
                        sl = [
                            row(sbase + k * ROWB, 0, oks[r])
                            for k in range_constexpr(SLOTS)
                        ]
                        sh = row(arg_x + rowoffs[r], 0, oks[r])
                        return [
                            local_sum([sl[k][h] for k in range_constexpr(SLOTS)], sh[h])
                            for h in range_constexpr(2)
                        ]
                    else:
                        return row(
                            arg_x
                            + fx.Int64(rws[r]) * fx.Int64(arg_slots_or_stride * 2),
                            0,
                            oks[r],
                        )

                local = [local_row(r) for r in range_constexpr(R)]
                for r in range_constexpr(R):
                    store_row(
                        local[r], mine + stage_offset + rowoffs[r], puller & oks[r], SYS
                    )
                fx.rocdl.s_waitcnt(vmcnt=0)
            if const_expr(wave_handoffs):
                signal(*bs, c, me, rw0, wave, e, puller)
                wait_inputs(mine, me, rw0, wave, e, reducer)
            else:
                if const_expr(not registered):
                    fx.gpu.barrier()
                if const_expr(slots):
                    arrive(*bs, c, me, rw0, e, puller)
                    wait_pullers(mine, me, rw0, e, reducer)
                else:
                    signal(*bs, c, me, rw0, fx.Int32(0), e, puller & (wave == 0))
                    wait_inputs(mine, me, rw0, fx.Int32(0), e, reducer & (wave == 0))
                    fx.gpu.barrier()

            def load_peers():
                # wave v loads the peers in the order me + 1 + (t + v) % 3: each CU's requests spread over the three links
                # (the sum keeps the rank order)
                rot = wave % (WORLD - 1)
                peer = [
                    [
                        row(
                            sel4((me + 1 + (t + rot) % (WORLD - 1)) % WORLD, *xs)
                            + stage_offset
                            + rowoffs[r],
                            SYS,
                            reducer & oks[r],
                        )
                        for t in range_constexpr(WORLD - 1)
                    ]
                    for r in range_constexpr(R)
                ]
                return rot, peer

            def load_norm_inputs():
                rv = [
                    row(arg_r + fx.Int64(rws[r]) * fx.Int64(i32_sr * 2), 0, oks[r])
                    for r in range_constexpr(R)
                ]
                wv = row(arg_w, 0, always)
                return rv, wv

            def reduce_and_publish(rot, peer):
                if const_expr(scoped_ftz):
                    # only the rank sum runs with hardware FP32 FTZ (AITER's flush): the slot sums before it and the norm
                    # after it keep denormals; every operand and sum crosses the mode-change asm, one region per row
                    reduced = []
                    for r in range_constexpr(R):
                        flat, mode = _enter_fp32_ftz(
                            [
                                pk
                                for h in range_constexpr(2)
                                for pk in [local[r][h]]
                                + unrotate(
                                    rot,
                                    [peer[r][t][h] for t in range_constexpr(WORLD - 1)],
                                )
                            ]
                        )
                        reduced.append(
                            _restore_fp32_denorm_mode(
                                [
                                    _sum4_hardware_ftz(flat[0:4]),
                                    _sum4_hardware_ftz(flat[4:8]),
                                ],
                                mode,
                            )
                        )
                else:
                    # keep this emission order: another took 67 VGPRs (64 here), and above 64 a CU holds 3 workgroups,
                    # too few for a 1024-workgroup grid whose ranks wait on each other
                    reduced = [
                        [
                            sum4(
                                [local[r][h]]
                                + unrotate(
                                    rot,
                                    [peer[r][t][h] for t in range_constexpr(WORLD - 1)],
                                )
                            )
                            for h in range_constexpr(2)
                        ]
                        for r in range_constexpr(R)
                    ]
                for r in range_constexpr(R):
                    store_row(
                        reduced[r],
                        mine + reduced_offset + fx.Int64(j0 + r) * ROWB,
                        reducer & oks[r],
                        SYS,
                    )
                fx.rocdl.s_waitcnt(vmcnt=0)
                if const_expr(wave_handoffs):
                    signal_result(*bs, me, rw0, wave, e, reducer)
                else:
                    fx.gpu.barrier()
                    if const_expr(slots):
                        publish(*bs, me, rw0, e, reducer)
                    else:
                        signal_result(
                            *bs, me, rw0, fx.Int32(0), e, reducer & (wave == 0)
                        )
                # no vmcnt wait after publishing: the peers acknowledge its flag stores only behind the bulk traffic
                return [
                    fx.Int32(reduced[r][h][i])
                    for r in range_constexpr(R)
                    for h in range_constexpr(2)
                    for i in range_constexpr(4)
                ]

            def pull_rows():
                pulled = [
                    row(
                        sel4(c, *bs) + reduced_offset + fx.Int64(j0 + r) * ROWB,
                        SYS,
                        puller & oks[r],
                    )
                    for r in range_constexpr(R)
                ]
                return [
                    fx.Int32(pulled[r][h][i])
                    for r in range_constexpr(R)
                    for h in range_constexpr(2)
                    for i in range_constexpr(4)
                ]

            if const_expr(reducer_only):
                rv, wv = load_norm_inputs()
                xw = [
                    fx.Int32(local[r][h][i])
                    for r in range_constexpr(R)
                    for h in range_constexpr(2)
                    for i in range_constexpr(4)
                ]
                if reducer:
                    rot, peer = load_peers()
                    xw = reduce_and_publish(rot, peer)
                if puller:
                    wait_result(mine, rw0, wave, e)
                    xw = pull_rows()
            else:
                rot, peer = load_peers()
                rv, wv = load_norm_inputs()
                xw = reduce_and_publish(rot, peer)
                if puller:
                    if const_expr(wave_handoffs):
                        wait_result(mine, rw0, wave, e)
                    else:
                        if const_expr(slots):
                            wait_reduced(mine, rw0, e)
                        else:
                            wait_result(mine, rw0, fx.Int32(0), e)
                            fx.gpu.barrier()
                    xw = pull_rows()
            wvf = [bf16x8(wv[h]) for h in range_constexpr(2)]
            s = [
                [
                    [
                        xv + rf
                        for xv, rf in zip(
                            bf16x8(
                                Vec.from_elements(
                                    xw[(r * 2 + h) * 4 : (r * 2 + h) * 4 + 4], fx.Int32
                                )
                            ),
                            bf16x8(rv[r][h]),
                        )
                    ]
                    for h in range_constexpr(2)
                ]
                for r in range_constexpr(R)
            ]
            acc = [
                wave_sum_lane63(seq_sum_sq(s[r][0] + s[r][1]))
                for r in range_constexpr(R)
            ]
            for r in range_constexpr(R):
                if lane == 63:
                    part[r * NW + wave] = acc[r]
            for r in range_constexpr(R):
                store_row(
                    [
                        Vec.from_elements(
                            [
                                pk_bf16(s[r][h][2 * n], s[r][h][2 * n + 1])
                                for n in range_constexpr(4)
                            ],
                            fx.Int32,
                        )
                        for h in range_constexpr(2)
                    ],
                    arg_res + rowoffs[r],
                    oks[r],
                    0,
                )
            fx.gpu.barrier()
            odd = (lane & 1) == 1
            p = tx // 2 + odd.select(fx.Int32(256), fx.Int32(0))  # 16-column piece
            qr = buffer_ops.create_buffer_resource_from_addr(
                arg_q, num_records_bytes=i64_q_bytes
            )
            q4 = lane % 4
            g = tx // 4 + (q4 == 1).select(fx.Int32(128), fx.Int32(0))
            sr = buffer_ops.create_buffer_resource_from_addr(
                arg_s, num_records_bytes=i64_s_bytes
            )
            for r in range_constexpr(R):
                rstd = rsqrt_rn(
                    _block_sum([part[r * NW + n] for n in range_constexpr(NW)]),
                    i32_eps.bitcast(fx.Float32),
                )
                codes, sbs = [], []
                for h in range_constexpr(2):
                    y = [
                        (s[r][h][n] * rstd) * (wvf[h][n] + fx.Float32(1.0))
                        for n in range_constexpr(8)
                    ]
                    sb, rescale = _e8m0(y)
                    codes.append(_codes(y, rescale))
                    sbs.append(fx.Int32(sb.to(fx.Int32)))
                # lane pairs: the even lane stores chunk 0's 16 columns, the odd chunk 1's
                recv = swap_xor1(
                    [odd.select(codes[0][n], codes[1][n]) for n in range_constexpr(2)]
                )
                piece = Vec.from_elements(
                    [
                        odd.select(recv[0], codes[0][0]),
                        odd.select(recv[1], codes[0][1]),
                        odd.select(codes[1][0], recv[0]),
                        odd.select(codes[1][1], recv[1]),
                    ],
                    fx.Int32,
                )
                buffer_ops.buffer_store(
                    piece,
                    qr,
                    _code_off(rws[r], p) // 4,
                    mask=(((lane & 1) == 0) | has1) & oks[r],
                    cache_modifier=CODE_NT,
                )
                # one lane per 32-column group stores its scale byte
                sb = (q4 == 1).select(sbs[1], sbs[0])
                buffer_ops.buffer_store(
                    sb.to(fx.Int8),
                    sr,
                    _scale_off(rws[r], g),
                    mask=((q4 == 0) | ((q4 == 1) & has1)) & oks[r],
                    offset_is_bytes=True,
                )
            buffer_ops.buffer_store(e, cr, rw0, mask=tx == 0)

    @flyc.jit
    def launch(
        i32_rows: fx.Int32,
        i32_q: fx.Int32,
        i32_me: fx.Int32,
        i32_sr: fx.Int32,
        arg_slots_or_stride: Input,
        arg_x: fx.Int64,
        arg_b0: fx.Int64,
        arg_b1: fx.Int64,
        arg_b2: fx.Int64,
        arg_b3: fx.Int64,
        arg_r: fx.Int64,
        arg_w: fx.Int64,
        arg_res: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i64_q_bytes: fx.Int64,
        i64_s_bytes: fx.Int64,
        arg_cnt: fx.Int64,
        i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            i32_rows,
            i32_q,
            i32_me,
            i32_sr,
            arg_slots_or_stride,
            arg_x,
            arg_b0,
            arg_b1,
            arg_b2,
            arg_b3,
            arg_r,
            arg_w,
            arg_res,
            arg_q,
            arg_s,
            i64_q_bytes,
            i64_s_bytes,
            arg_cnt,
            i32_eps,
        ).launch(
            grid=(fx.Int64(xcd_grid((i32_q + (R - 1)) // R) * WORLD), 1, 1),
            block=(NT, 1, 1),
            stream=stream,
        )

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch
