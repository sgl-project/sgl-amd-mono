# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""128-row MXFP8 projection with four waves and a four-step pipeline drain.

Output uses a three-panel A ring to fit the wider W tile. QKV can keep
four panels of both operands in LDS. Both paths accumulate in increasing K.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common import buffer_ops
from ...common.device import _asm_void, _global_swizzle, _uniform_i32
from .four_wave import G2SLoaderAsm, MfmaRowStationary, S2RLoader, _Buf, _s2r_thunks

SOURCES = kernel_sources(__name__)


def compile_tile(n: int, K: int):
    keyed = key_tuple(locals(), SOURCES)
    assert (n, K) in ((6144, 2048), (2560, 6144))
    qkv = n == 2560
    BM, BN = 128, 160 if qkv else 192
    A_SLOTS = 4 if qkv else 3
    GROUP_M = 8
    K_UNROLL = 4 if qkv else 12
    KSTEPS = K // 128
    NA, NB = BM // 32, BN // 32  # MFMA tiles per wave; also DMA rounds per panel
    AB, BB = BM * 128, BN * 128
    CPOL = 2  # Non-temporal stores leave L2 for the next operands.
    pending = (A_SLOTS - 2) * NA + 2 * NB
    name = f"m31_mxfp8_128x{BN}_n{n}_k{K}"

    @fx.struct
    class Shared:
        data: fx.Array[fx.Int8, A_SLOTS * AB + 4 * BB, 16]
        scales: fx.Array[fx.Int8, 8192, 16]

    @flyc.kernel(name=name, known_block_size=(256, 1, 1))
    def kernel(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        AS: fx.Tensor,
        BS: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        tid = fx.Int32(fx.gpu.thread_id("x"))
        wid = fx.Int32(_uniform_i32(tid // 64))
        lane = tid % 64
        wi, wj = wid // 2, wid % 2
        wg = fx.Int32(fx.gpu.block_id("x"))
        nm, nn = (m + BM - 1) // BM, n // BN
        # Workgroup w runs on XCD w%8. Deal contiguous column strips to it,
        # so its CUs share W through L2 rather than reading every W column.
        total = nm * nn
        x, q = wg % 8, wg // 8
        base, extra = total // 8, total % 8
        idx = x * base + (x < extra).select(x, extra) + q
        if const_expr(qkv):
            first = (idx // (GROUP_M * nn)) * GROUP_M
            rows_in = (nm - first < GROUP_M).select(nm - first, fx.Int32(GROUP_M))
            rem = idx % (GROUP_M * nn)
            pi, pj = first + rem % rows_in, rem // rows_in
        else:
            pi, pj = idx % nm, idx // nm
        ar, br = pi * BM, pj * BN
        lds = fx.SharedAllocator().allocate(Shared).peek()
        a0, a1 = _Buf(lds.data.ptr, 0), _Buf(lds.data.ptr, AB)
        b0, b1 = _Buf(lds.data.ptr, A_SLOTS * AB), _Buf(lds.data.ptr, A_SLOTS * AB + BB)
        ag = G2SLoaderAsm(
            buffer_ops.create_buffer_resource(
                A, max_size=False, num_records_bytes=m * K
            ),
            _global_swizzle(lane, wid, K, NA, False),
            NA,
            wid,
        )
        bg = G2SLoaderAsm(
            buffer_ops.create_buffer_resource(
                B, max_size=False, num_records_bytes=n * K
            ),
            _global_swizzle(lane, wid, K, NB, True),
            NB,
            wid,
        )
        ag.set_wave_base(lds.data.ptr)
        bg.set_wave_base(lds.data.ptr)
        al, bl = S2RLoader(wi, NA), S2RLoader(wj, NB)
        sar = buffer_ops.create_buffer_resource(
            AS,
            max_size=False,
            num_records_bytes=((m + 31) // 32 * 32) * (K // 32),
        )
        sbr = buffer_ops.create_buffer_resource(
            BS, max_size=False, num_records_bytes=n * (K // 32)
        )
        sp = fx.recast_iter(fx.Int32, lds.scales.ptr)
        is_a = wid == 0
        sr = fx.arith.select(is_a, sar, sbr)
        grp = is_a.select(ar // 32, br // 32 + (wid - 1) * 4) + lane // 16
        svoff = grp * (K // 256) * 256 + (lane % 16) * 16
        swb = _uniform_i32(fx.Int32(fx.ptrtoint(lds.scales.ptr)) + wid * 1024)

        def gather(blk, slot):
            # Async G2S asm avoids LLVM alias waits before unrelated operand LDS reads.
            _asm_void(
                [
                    fx.as_ir_value(fx.Int32(swb) + slot * 4096),
                    fx.as_ir_value(svoff),
                    fx.as_ir_value(sr),
                    _uniform_i32(blk * 256),
                ],
                "s_mov_b32 m0, $0\nbuffer_load_dwordx4 $1, $2, $3 offen lds",  # codespell:ignore offen
                "s,v,s,s",
                "~{m0}",
            )

        def scales(kt):
            sa, sb = [], []
            slot = (kt // 2) % 2
            sl = (lane // 16) * 16 + lane % 16
            for i in range_constexpr(NA):
                r = wi * (NA * 16) + i * 16
                off = slot * 1024 + (r // 32) * 64 + sl
                sa.append(fx.Int32(sp[off]).shrui((r % 32) // 16 * 8))
            for j in range_constexpr(NB):
                r = wj * (NB * 16) + j * 16
                off = slot * 1024 + 256 + (r // 32) * 64 + sl
                sb.append(fx.Int32(sp[off]).shrui((r % 32) // 16 * 8))
            return sa, sb

        mf = MfmaRowStationary(NA, NB)
        ag.load(a0, ar * K)
        bg.load(b0, br * K)
        ag.load(a1, ar * K + 128)
        bg.load(b1, br * K + 2048)
        if const_expr(A_SLOTS == 4):
            ag.load(_Buf(lds.data.ptr, 2 * AB), ar * K + 256)
        bg.load(_Buf(lds.data.ptr, A_SLOTS * AB + 2 * BB), br * K + 4096)
        gather(fx.Int32(0), fx.Int32(0))
        gather(fx.Int32(1), fx.Int32(1))
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        rocdl.s_barrier()
        zero = Vec.filled(4, 0.0, fx.Float32)
        init = (
            [fx.as_ir_value(zero)] * (NA * NB)
            + [fx.as_ir_value(v) for v in al.load(a0)]
            + [fx.as_ir_value(v) for v in bl.load(b0, True)]
        )
        if const_expr(A_SLOTS == 3):
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()

        def one_step(it, u, acc, av, bv, final=False):
            kt = fx.Int32(it) + u
            fut, nr = fx.Int32((u + 3) % 4), fx.Int32((u + 1) % 4)
            an = _Buf(lds.data.ptr, fx.Int32((u + A_SLOTS - 1) % A_SLOTS) * AB)
            bn = _Buf(lds.data.ptr, A_SLOTS * AB + fut * BB)
            na_buf = _Buf(
                fx.add_offset(lds.data.ptr, fx.Int32((u + 1) % A_SLOTS) * AB), 0
            )
            nb_buf = _Buf(fx.add_offset(lds.data.ptr, A_SLOTS * AB + nr * BB), 0)
            sa, sb = scales(kt)
            nxt = (kt + 3) % (K // 128)
            if const_expr(not final or u < 5 - A_SLOTS):
                ag.load(an, ar * K + ((kt + A_SLOTS - 1) % KSTEPS) * 128)
            if const_expr(not final or u == 0):
                bg.load(bn, br * K + nxt * 2048)
            # Last four steps retire both rings. After the second step
            # only the final pair of panels can still be in flight.
            wait_loads = (
                ((pending + 1) if u == 0 else (NA + NB if u == 1 else 0))
                if final
                else (pending + (1 if u % 2 == 0 else 0))
            )
            rocdl.s_waitcnt(vmcnt=wait_loads, lgkmcnt=0)
            rocdl.s_barrier()
            if const_expr(u % 2 == 1 and not final):
                # Waves 0-2 gather the packets every wave reads: overwrite the slot of
                # this step's packet only after the barrier, when every wave's reads of
                # it (lgkmcnt(0) above) are complete.
                gather((kt // 2 + 2) % (K // 256), (kt // 2 + 2) % 2)
            anext, bnext = [None] * NA, [None] * NB
            rd = (
                (
                    _s2r_thunks(al, na_buf, anext, NA, False)
                    + _s2r_thunks(bl, nb_buf, bnext, NB, True)
                )
                if not final or u < 3
                else []
            )
            for z, (i, j) in enumerate(mf._order()):
                if const_expr(z < len(rd)):
                    rd[z]()
                # Inline-asm MFMA pins the accumulator in AGPRs.
                acc[i * NB + j] = mf._mfma(
                    av[i], bv[j], acc[i * NB + j], sa[i], sb[j], u % 2, 0, 0
                )
            av, bv = (anext, bnext) if not final or u < 3 else (av, bv)
            return acc, av, bv

        # Unroll a full period of both rings before draining.
        for it, state in range(
            fx.Index(0), fx.Index(KSTEPS - 4), fx.Index(K_UNROLL), init=init
        ):
            acc = list(state[: NA * NB])
            av = list(state[NA * NB : NA * NB + NA])
            bv = list(state[NA * NB + NA :])
            for u in range_constexpr(K_UNROLL):
                acc, av, bv = one_step(it, u, acc, av, bv)
            state = (
                yield acc
                + [fx.as_ir_value(v) for v in av]
                + [fx.as_ir_value(v) for v in bv]
            )
        acc = list(state[: NA * NB])
        av = list(state[NA * NB : NA * NB + NA])
        bv = list(state[NA * NB + NA :])
        for u in range_constexpr(4):
            acc, av, bv = one_step(fx.Int32(KSTEPS - 4), u, acc, av, bv, final=True)
        results = (
            acc + [fx.as_ir_value(v) for v in av] + [fx.as_ir_value(v) for v in bv]
        )

        # All DMAs and fragment reads finish before the operand ring becomes output LDS.
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        rocdl.s_barrier()
        p16 = fx.recast_iter(fx.Int16, lds.data.ptr)
        for i in range_constexpr(NA):
            for j in range_constexpr(NB):
                a = Vec(results[i * NB + j]).to(fx.BFloat16).bitcast(fx.Int16)
                for z in range_constexpr(4):
                    # MFMA is W*A^T: lane%16 is row, 4*(lane//16)+z is column.
                    rr = wi * (NA * 16) + i * 16 + lane % 16
                    cc = wj * (NB * 16) + j * 16 + 4 * (lane // 16) + z
                    if const_expr(qkv):
                        p16[rr * BN + cc] = a[z]
                    else:
                        p16[rr * BN + (cc ^ ((rr % 8) * 8))] = a[z]
        rocdl.s_waitcnt(lgkmcnt=0)
        rocdl.s_barrier()
        out = buffer_ops.create_buffer_resource(
            C, max_size=False, num_records_bytes=m * n * 2
        )
        p32 = fx.recast_iter(fx.Int32, lds.data.ptr)
        for z in range_constexpr(BM * BN // 2048):
            lin = (tid + z * 256) * 8
            rr, cc = lin // BN, lin % BN
            off = ((ar + rr) * n + br + cc) // 2
            if const_expr(qkv):
                read = lin // 2
            else:
                read = (rr * BN + (cc ^ ((rr % 8) * 8))) // 2
            v = Vec.from_elements([p32[read + i] for i in range(4)], fx.Int32)
            buffer_ops.buffer_store(v, out, off, cache_modifier=CPOL)

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        AS: fx.Tensor,
        BS: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(A, B, C, AS, BS, m, n, value_attrs={"rocdl.waves_per_eu": 1}).launch(
            grid=(((m + BM - 1) // BM) * (n // BN), 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    launch.kernel_name = name
    return launch
