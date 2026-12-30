# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Modified from Inferact/amd-kernels@3b70bbe: amd_kernels/indexer/indexer_nvfp4_d128_p128_top16/score_decode/score_page_d128_p128_h1.py
"""Score a single local head over the eight DSpark rows.

For one request, two waves split each page. Issue the scales before the
codes, then combine the two maxima through LDS. For two requests, each
wave owns a whole page. Prefetch the later table entries into its lanes.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.common.ops import written_order
from sgl_amd_mono.common.plan import kernel_sources, key_tuple

from ...common.device import _maxf_nn
from ...common.warm_up import launcher
from .index_decode import NT, PAGE_BYTES, PAGE_CODES, SENTINEL_LOCAL, _xlane_max4
from .index_prefill import PERM_EVEN, PERM_ODD, _dequant8
from .shared import _mfma_fp8_16x16x128, _perm

SOURCES = kernel_sources(__name__)


@functools.cache
@launcher
def compile_score(requests: int):
    keyed = key_tuple(locals(), SOURCES)
    from aiter.ops.flydsl.kernels import buffer_ops as bo

    assert requests in (1, 2)
    QL = 8
    split = requests == 1
    NW = 2 if split else 1
    TILES = 8 // NW
    name = f"m31_index_local_w{NW}"

    @fx.struct
    class Shared:
        lut: fx.Array[fx.Int32, 512, 16]
        partial: fx.Array[fx.Int32, NW * 16, 16]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        q: fx.Int64,
        kv: fx.Int64,
        lut: fx.Int64,
        score: fx.Int64,
        bt: fx.Int64,
        seqs: fx.Int64,
        page_stride: fx.Int64,
        q_stride: fx.Int32,
        score_stride: fx.Int32,
        score_bytes: fx.Int64,
        table_bytes: fx.Int64,
        splits: fx.Int32,
        bt_stride: fx.Int32,
    ):
        sm = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        col, kl = lane % 16, lane // 16
        req = fx.block_idx.y
        b0 = fx.block_idx.x
        if const_expr(not split):
            # Remap only complete groups of 256. A block x maps to
            # 256 (y // 32) + 32 (x % 8) + y % 32 (y = x // 8): a bijection
            # there, so the 32 blocks of one 128-B score line come from
            # workgroups of one XCD (equal x % 8 share one); the rest keep x.
            yg = b0 >> 3
            remap = ((yg >> 5) << 8) + ((b0 & 7) << 5) + (yg & 31)
            b0 = (b0 < ((splits >> 8) << 8)).select(remap, b0)

        def resource(addr, nbytes):
            return bo.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)

        # The first table entry is independent of the request length.
        tab = fx.Int32(
            bo.buffer_load(
                resource(bt, table_bytes),
                req * bt_stride + b0,
                vec_width=1,
                dtype=fx.Int32,
                is_scalar=True,
            )
        )
        seq = fx.Int32(
            bo.buffer_load(
                resource(seqs + req.to(fx.Int64) * 4, 4),
                fx.Int32(0),
                vec_width=1,
                dtype=fx.Int32,
                is_scalar=True,
            )
        )
        seq = (seq < 0).select(fx.Int32(0), seq)
        nblk = (seq + 127) >> 7
        # The predicate is uniform across the workgroup.
        if b0 < nblk:
            qr = resource(q + req.to(fx.Int64) * QL * q_stride, QL * q_stride)
            qs = []
            for h in range_constexpr(2):
                d = Vec(
                    bo.buffer_load(
                        qr,
                        ((col * q_stride + kl * 32) >> 2) + h * 4,
                        vec_width=4,
                        dtype=fx.Int32,
                        mask=col < QL,
                    )
                )
                qs += [
                    _perm(fx.Int32(d[1]), fx.Int32(d[0]), PERM_EVEN),
                    _perm(fx.Int32(d[1]), fx.Int32(d[0]), PERM_ODD),
                    _perm(fx.Int32(d[3]), fx.Int32(d[2]), PERM_EVEN),
                    _perm(fx.Int32(d[3]), fx.Int32(d[2]), PERM_ODD),
                ]
            qf = Vec.from_elements(qs, fx.Int32)
            lr = resource(lut, 2048)
            # Stage the unmodified LUT with 16-byte loads and LDS writes.
            lut_quads = fx.logical_divide(
                fx.make_view(
                    fx.recast_iter(fx.Int32, sm.lut.ptr), fx.make_layout(512, 1)
                ),
                fx.make_layout(4, 1),
            )
            atom128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            for k in range_constexpr(512 // (64 * NW * 4)):
                lv = Vec(
                    bo.buffer_load(
                        lr, tx * 4 + k * 64 * NW * 4, vec_width=4, dtype=fx.Int32
                    )
                )
                r = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                r.store(lv)
                fx.copy(atom128, r, fx.slice(lut_quads, (None, tx + k * 64 * NW)))
            fx.gpu.barrier()
            lut_view = fx.logical_divide(
                fx.make_view(
                    fx.recast_iter(fx.Int32, sm.lut.ptr), fx.make_layout(512, 1)
                ),
                fx.make_layout(2, 1),
            )
            atom = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)

            def lut_load(s):
                r = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
                fx.copy(atom, fx.slice(lut_view, (None, s)), r)
                v = Vec(r.load())
                return fx.Int32(v[0]), fx.Int32(v[1])

            def codes(kr, t):
                return Vec(
                    bo.buffer_load(
                        kr,
                        col * 16 + kl * 4,
                        vec_width=4,
                        dtype=fx.Int32,
                        soffset_bytes=t * 1024,
                        cache_modifier=NT,
                    )
                )

            def scale(kr, t):
                return fx.Int32(
                    fx.Int16(
                        bo.buffer_load(
                            kr,
                            col * 4 + kl,
                            vec_width=1,
                            dtype=fx.Int16,
                            soffset_bytes=PAGE_CODES + t * 128,
                            cache_modifier=NT,
                        )
                    ).to(fx.Int32)
                )

            sr = resource(score, score_bytes)
            if const_expr(not split):
                # Later entries overlap the first page; one lane holds each entry.
                future = fx.Int32(
                    bo.buffer_load(
                        resource(bt, table_bytes),
                        req * bt_stride + b0 + (lane + 1) * splits,
                        vec_width=1,
                        dtype=fx.Int32,
                        mask=b0 + (lane + 1) * splits < nblk,
                    )
                )

            neg_inf = fx.Float32(float("-inf"))

            @flyc.jit
            def page_value(b: fx.Int32, page: fx.Int32):
                kr = resource(kv + page.to(fx.Int64) * page_stride, PAGE_BYTES)
                # Load the scales first to overlap LDS lookups with code fetch.
                with written_order():
                    ss = [scale(kr, t + wave * TILES) for t in range_constexpr(TILES)]
                    cs = [codes(kr, t + wave * TILES) for t in range_constexpr(TILES)]
                fx.rocdl.sched_barrier(0)
                frags = []
                for t in range_constexpr(TILES):
                    t0, t1 = lut_load(ss[t] & 255), lut_load((ss[t] >> 8) & 255)
                    fs = []
                    for e in range_constexpr(4):
                        lo, hi = _dequant8(fx.Int32(cs[t][e]), *(t0 if e < 2 else t1))
                        fs += [lo, hi]
                    frags.append(Vec.from_elements(fs, fx.Int32))
                fx.rocdl.sched_barrier(0)

                dots = [
                    _mfma_fp8_16x16x128(frags[t], qf, Vec.filled(4, 0.0, fx.Float32))
                    for t in range_constexpr(TILES)
                ]

                def reduce_page(masked):
                    run = neg_inf
                    lim = seq - QL + col - b * 128 - kl * 4 - wave * TILES * 16
                    for t in range_constexpr(TILES):
                        for e in range_constexpr(4):
                            x = dots[t][e]
                            if const_expr(masked):
                                x = (lim >= t * 16 + e).select(x, neg_inf)
                            run = _maxf_nn(run, x)
                    return _xlane_max4(run)

                mx = neg_inf
                if b * 128 + 127 > seq - QL:
                    mx = reduce_page(True)
                else:
                    mx = reduce_page(False)
                return mx

            def store(b, mx):
                row_len = seq - QL + col + 1
                rb = ((row_len < 0).select(fx.Int32(0), row_len) + 127) >> 7
                # M3.1 always retains the last visible page.
                value = (b == rb - 1).select(fx.Float32(SENTINEL_LOCAL), mx)
                bo.buffer_store(
                    value,
                    sr,
                    (req * QL + col) * score_stride + b,
                    mask=(col < QL) & (kl == 0) & (wave == 0),
                )

            b = b0
            j = fx.Int32(0)
            if const_expr(split):
                fx.rocdl.s_waitcnt(vmcnt=0)
                while b < nblk:
                    page = tab
                    if j != 0:
                        page = fx.Int32(
                            bo.buffer_load(
                                resource(bt, table_bytes),
                                req * bt_stride + b,
                                vec_width=1,
                                dtype=fx.Int32,
                                is_scalar=True,
                            )
                        )
                    mx = page_value(b, page)
                    if kl == 0:
                        sm.partial.ptr[wave * 16 + col] = mx.bitcast(fx.Int32)
                    fx.gpu.barrier()
                    mx = fx.Int32(sm.partial.ptr[col]).bitcast(fx.Float32)
                    for w in range_constexpr(1, NW):
                        mx = _maxf_nn(
                            mx,
                            fx.Int32(sm.partial.ptr[w * 16 + col]).bitcast(fx.Float32),
                        )
                    fx.gpu.barrier()
                    store(b, mx)
                    b = b + splits
                    j = j + 1
            else:
                first = page_value(b, tab)
                fx.rocdl.s_waitcnt(vmcnt=0)
                store(b, first)
                b = b + splits
                while b < nblk:
                    page = fx.Int32(fx.rocdl.readlane(T.i32, future, j))
                    store(b, page_value(b, page))
                    b = b + splits
                    j = j + 1

    @flyc.jit
    def launch_local_score(
        q: fx.Int64,
        kv: fx.Int64,
        lut: fx.Int64,
        score: fx.Int64,
        bt: fx.Int64,
        seqs: fx.Int64,
        page_stride: fx.Int64,
        q_stride: fx.Int32,
        score_stride: fx.Int32,
        score_bytes: fx.Int64,
        table_bytes: fx.Int64,
        splits: fx.Int32,
        bt_stride: fx.Int32,
        stream: fx.Stream,
    ):
        _ = keyed
        kernel(
            q,
            kv,
            lut,
            score,
            bt,
            seqs,
            page_stride,
            q_stride,
            score_stride,
            score_bytes,
            table_bytes,
            splits,
            bt_stride,
        ).launch(
            grid=(fx.Int64(splits), fx.Int64(requests), 1),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    launch_local_score.kernel_name = name
    if split:
        # Preload the pointer and stride arguments for two-wave scoring.
        launch_local_score.compile_hints = {
            "llvm_options": {
                "amdgpu-kernarg-preload": True,
                "amdgpu-kernarg-preload-count": 16,
            }
        }
    return launch_local_score
