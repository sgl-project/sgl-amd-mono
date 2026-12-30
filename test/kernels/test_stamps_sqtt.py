# SPDX-License-Identifier: Apache-2.0
"""GPU verification of sgl_amd_mono.common.stamps (LDS-buffered CTA stamps + gfx950 SQTT)."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_lds_stamps_and_sliced_flush_on_gpu():
    flyc = pytest.importorskip("flydsl.compiler")
    import flydsl.expr as fx

    from sgl_amd_mono.common.stamps import (
        TL_POINTS,
        mark,
        stamp,
        stamp_begin,
        stamp_flush,
    )

    blocks = 4

    @fx.struct
    class TlLds:
        v: fx.Array[fx.Int64, TL_POINTS, 16]

    @flyc.kernel
    def phase1(tl: fx.Int64):
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        tls = fx.SharedAllocator().allocate(TlLds).peek().v.ptr
        stamp_begin(True, tls, tid, TL_POINTS, mark0=False)
        stamp(True, tls, tid, 32)
        stamp(True, tls, tid, 40)
        stamp_flush(True, tls, tl, tid, bid, 16, start=32, stride=TL_POINTS)

    @flyc.kernel
    def phase2(tl: fx.Int64):
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        tls = fx.SharedAllocator().allocate(TlLds).peek().v.ptr
        stamp_begin(True, tls, tid, TL_POINTS)
        c = {"tls": tls, "tid": tid}
        mark(c, 16)
        mark(c, 27)
        stamp_flush(True, tls, tl, tid, bid, 32, start=0, stride=TL_POINTS)

    @flyc.jit
    def run1(tl: fx.Int64, stream: fx.Stream = fx.Stream(None)):
        phase1(tl).launch(grid=(blocks,), block=(64,), stream=stream)

    @flyc.jit
    def run2(tl: fx.Int64, stream: fx.Stream = fx.Stream(None)):
        phase2(tl).launch(grid=(blocks,), block=(64,), stream=stream)

    buf = torch.zeros(blocks, TL_POINTS, dtype=torch.int64, device="cuda")
    stream = torch.cuda.current_stream()
    run1(buf.data_ptr(), stream=stream)
    run2(buf.data_ptr(), stream=stream)
    torch.cuda.synchronize()

    host = buf.cpu()
    for b in range(blocks):
        # Phase 1 wrote slots [32, 48); phase 2 flushed [0, 32) without clobbering 32..47.
        assert 0 < host[b, 32] <= host[b, 40]
        assert 0 < host[b, 0] <= host[b, 16] <= host[b, 27]
        assert host[b, 1:16].eq(0).all()
        assert host[b, 33:40].eq(0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_sqtt_stage_and_handoff_markers_preserve_output_on_gpu():
    flyc = pytest.importorskip("flydsl.compiler")
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm

    from sgl_amd_mono.common.stamps import (
        SQTT_BEGIN,
        SQTT_END,
        SQTT_POINT,
        SQTT_PUBLISH,
        SQTT_WAIT_BEGIN,
        SQTT_WAIT_END,
        mark,
        sqtt_handoff,
        sqtt_stage,
    )

    def build(enabled: bool):
        @flyc.kernel
        def kernel(out: fx.Int64):
            tid = fx.thread_idx.x
            sqtt_stage(enabled, 101, SQTT_BEGIN)
            sqtt_stage(enabled, 102, SQTT_POINT)
            if tid < 5:
                # Exercise masked waves (lane 7 inactive here, lane 0 active).
                sqtt_stage(enabled, 103, SQTT_POINT, lane=0)
                sqtt_stage(enabled, 104, SQTT_POINT, lane=7)
            sqtt_handoff(enabled, SQTT_WAIT_BEGIN, tid, edge=1)
            sqtt_handoff(enabled, SQTT_PUBLISH, tid + 1, edge=2)
            sqtt_handoff(enabled, SQTT_WAIT_END, tid, edge=1)
            mark({"tid": tid}, 5)  # no "tls" -> zero-overhead no-op
            sqtt_stage(enabled, 101, SQTT_END)
            ptr = llvm.IntToPtrOp(
                ir.Type.parse("!llvm.ptr<1>"),
                (out + fx.Int64(tid) * fx.Int64(4)).ir_value(),
            ).result
            llvm.StoreOp((tid * 3 + 7).ir_value(), ptr)

        @flyc.jit
        def launch(out: fx.Int64, stream: fx.Stream = fx.Stream(None)):
            kernel(out).launch(grid=(1,), block=(64,), stream=stream)

        return launch

    out_on = torch.zeros(64, dtype=torch.int32, device="cuda")
    out_off = torch.zeros(64, dtype=torch.int32, device="cuda")
    stream = torch.cuda.current_stream()
    build(True)(out_on.data_ptr(), stream=stream)
    build(False)(out_off.data_ptr(), stream=stream)
    torch.cuda.synchronize()
    expected = [i * 3 + 7 for i in range(64)]
    assert out_on.tolist() == expected
    assert out_off.tolist() == expected
