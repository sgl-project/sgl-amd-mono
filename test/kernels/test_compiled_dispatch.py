# SPDX-License-Identifier: Apache-2.0
"""The dispatch the runners rely on (``common.precompile.compile_only`` /
``run_compiled``, plus backwards compatibility with AITER's ``_run_compiled``):
``compile_only`` never runs the kernel or mutates ``COMPILE_ONLY``, the first
real call runs it once, and later calls — in a graph too — skip FlyDSL's JIT
dispatch."""

import os

import pytest
import torch


def _make_increment_launch(flyc):
    import flydsl.expr as fx
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm
    from flydsl.expr.typing import T

    @flyc.kernel
    def increment(out: fx.Int64, value: fx.Int64):
        ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), out.ir_value()).result
        count = fx.Int32(llvm.LoadOp(T.i32, ptr).result)
        llvm.StoreOp((count + 1).ir_value(), ptr)
        ptr_value = llvm.IntToPtrOp(
            ir.Type.parse("!llvm.ptr<1>"), (out + 4).ir_value()
        ).result
        llvm.StoreOp(fx.Int32(value).ir_value(), ptr_value)

    @flyc.jit
    def launch(out: fx.Int64, value: fx.Int64, stream: fx.Stream = fx.Stream(None)):
        increment(out, value).launch(grid=(1,), block=(1,), stream=stream)

    return launch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_first_call_runs_once_then_reuses_its_compiled_callable(monkeypatch):
    flyc = pytest.importorskip("flydsl.compiler")
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    from sgl_amd_mono.common.precompile import compile_only

    launch = _make_increment_launch(flyc)
    monkeypatch.delenv("COMPILE_ONLY", raising=False)
    out1 = torch.zeros(2, dtype=torch.int32, device="cuda")
    out2 = torch.zeros_like(out1)
    compile_only(launch)
    assert "COMPILE_ONLY" not in os.environ
    torch.cuda.synchronize()
    assert out1.tolist() == [0, 0]
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    s1.wait_stream(torch.cuda.current_stream())
    s2.wait_stream(torch.cuda.current_stream())
    _run_compiled(launch, out1.data_ptr(), 11, s1)
    s1.synchronize()
    assert out1.tolist() == [1, 11]

    def no_jit(*args, **kwargs):
        raise AssertionError("a warm launch re-entered JIT dispatch")

    # the public ways into FlyDSL's JIT dispatch: flyc.compile and calling the launch
    monkeypatch.setattr(flyc, "compile", no_jit)
    monkeypatch.setattr(type(launch), "__call__", no_jit)
    _run_compiled(launch, out2.data_ptr(), 22, s2)
    s2.synchronize()
    assert out2.tolist() == [1, 22]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s1):
        _run_compiled(launch, out1.data_ptr(), 33, torch.cuda.current_stream())
    for n in (2, 3):
        graph.replay()
        torch.cuda.synchronize()
        assert out1.tolist() == [n, 33]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_native_run_compiled_reuses_compile_only_without_retracing(monkeypatch):
    flyc = pytest.importorskip("flydsl.compiler")

    from sgl_amd_mono.common.precompile import compile_only, run_compiled

    launch = _make_increment_launch(flyc)
    monkeypatch.delenv("COMPILE_ONLY", raising=False)
    out1 = torch.zeros(2, dtype=torch.int32, device="cuda")
    out2 = torch.zeros_like(out1)
    compiled = compile_only(launch)
    assert compiled is not None
    assert "COMPILE_ONLY" not in os.environ
    torch.cuda.synchronize()
    assert out1.tolist() == [0, 0]

    def no_jit(*args, **kwargs):
        raise AssertionError("a precompiled launch re-entered JIT dispatch")

    # Unlike AITER's _run_compiled, native run_compiled reuses compile_only's
    # CompiledFunction immediately — even the very first real call skips tracing.
    monkeypatch.setattr(flyc, "compile", no_jit)
    monkeypatch.setattr(type(launch), "__call__", no_jit)

    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    s1.wait_stream(torch.cuda.current_stream())
    s2.wait_stream(torch.cuda.current_stream())
    run_compiled(launch, out1.data_ptr(), 11, s1)
    s1.synchronize()
    assert out1.tolist() == [1, 11]

    run_compiled(launch, out2.data_ptr(), 22, s2)
    s2.synchronize()
    assert out2.tolist() == [1, 22]

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s1):
        run_compiled(launch, out1.data_ptr(), 33, torch.cuda.current_stream())
    for n in (2, 3):
        graph.replay()
        torch.cuda.synchronize()
        assert out1.tolist() == [n, 33]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_native_run_compiled_cold_compiles_once_then_reuses(monkeypatch):
    flyc = pytest.importorskip("flydsl.compiler")

    from sgl_amd_mono.common.precompile import run_compiled

    launch = _make_increment_launch(flyc)
    out = torch.zeros(2, dtype=torch.int32, device="cuda")
    s1 = torch.cuda.Stream()
    s1.wait_stream(torch.cuda.current_stream())
    run_compiled(launch, out.data_ptr(), 44, s1)
    s1.synchronize()
    assert out.tolist() == [1, 44]

    def no_jit(*args, **kwargs):
        raise AssertionError("a warm launch re-entered JIT dispatch")

    monkeypatch.setattr(flyc, "compile", no_jit)
    monkeypatch.setattr(type(launch), "__call__", no_jit)
    run_compiled(launch, out.data_ptr(), 55, s1)
    s1.synchronize()
    assert out.tolist() == [2, 55]

    # Under COMPILE_ONLY=1, neither a warm nor a cold launcher executes on the GPU.
    monkeypatch.setenv("COMPILE_ONLY", "1")
    run_compiled(launch, out.data_ptr(), 66, s1)
    s1.synchronize()
    assert out.tolist() == [2, 55]

    monkeypatch.undo()
    monkeypatch.setenv("COMPILE_ONLY", "1")
    cold = _make_increment_launch(flyc)
    out_cold = torch.zeros(2, dtype=torch.int32, device="cuda")
    run_compiled(cold, out_cold.data_ptr(), 77, s1)
    s1.synchronize()
    assert out_cold.tolist() == [0, 0]
