# SPDX-License-Identifier: Apache-2.0
"""``minimax_m31.mxfp8_linear`` against PyTorch on one GPU. The inputs are powers of
two, so every partial sum is exact in fp32 and any reduction order gives the same bits."""

from unittest.mock import patch

import pytest
import torch

flyc = pytest.importorskip("flydsl.compiler")
if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)

from sgl_amd_mono.minimax_m31.gfx950 import mxfp8_linear  # noqa: E402

ROUNDING = {"o_rounding_decode": (4, 6144, 8192), "o_rounding_split": (419, 6144, 8192)}
SPLIT = (513, 6144, 8192)
SHAPES = {
    **ROUNDING,
    "qkv_decode": (7, 2560, 6144),
    "o_decode": (49, 6144, 2048),
    "qkv_large": (3073, 2560, 6144),
    "o_before_split": (416, 6144, 8192),
    "o_split_start": (417, 6144, 8192),
    "o_split_partial": SPLIT,
    "o_split_end": (1024, 6144, 8192),
    "o_after_split": (1025, 6144, 8192),
    "o_large": (4096, 6144, 8192),
}


def reference_quantize(x):
    """Round BF16 blocks of 32 to E4M3FN with one E8M0 byte per block.

    The scale exponent rises just above 1.75 times a power of two. Byte zero is
    preserved in storage but the conversion uses a normal divisor."""
    x = x.bfloat16()
    blocks = x.reshape(x.shape[0], -1, 32)
    peak = (blocks.view(torch.int16).int() & 0x7FFF).amax(dim=-1)
    byte = ((peak >> 7) - 8 + ((peak & 127) > 96)).clamp_min(0)
    divisor = (byte.clamp_min(1) << 23).view(torch.float32)
    codes = (blocks.float() / divisor.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return codes.reshape_as(x), byte.byte()


def reference_dequantize(codes, scale):
    factors = (scale.int() << 23).view(torch.float32)
    blocks = codes.float().reshape(codes.shape[0], -1, 32)
    return (blocks * factors.unsqueeze(-1)).reshape_as(codes)


def reference(x, weight, scale):
    """Accumulate the logical product in FP32 and round the output to BF16."""
    x = reference_dequantize(*reference_quantize(x))
    return (x @ reference_dequantize(weight, scale).T).bfloat16()


def _inputs(shape):
    m, n, k = shape
    gen = torch.Generator(device="cuda").manual_seed(109)

    def signs(*shape):
        return (
            torch.randint(0, 2, shape, generator=gen, device="cuda", dtype=torch.int8)
            .mul_(2)
            .sub_(1)
        )

    x = signs(m, k).bfloat16()
    if shape in ROUNDING.values():
        # Two ties in opposite directions. Vary the block maximum across
        # 448 * 2**-8 and include an empty block in each row. The resulting
        # dot products are still exact in FP32 under both reduction orders.
        blocks = x.view(m, -1, 32)
        blocks[:, :, 0].mul_(1.0625)
        blocks[:, :, 1].mul_(1.1875)
        blocks[:, 0::4, 2].mul_(1.75)
        blocks[:, 1::4, 2].mul_(1.7578125)
        blocks[:, 2::4, :].mul_(0.5)
        blocks[:, 3::4, :].zero_()
    weight = signs(n, k).to(torch.float8_e4m3fn)
    scale = torch.randint(
        127, 129, (n, k // 32), generator=gen, device="cuda", dtype=torch.uint8
    )
    return x, weight, scale


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES)
def test_matches_pytorch(shape):
    x, w, s = _inputs(shape)
    expected = reference(x, w, s)
    weight, scales = mxfp8_linear.preshuffle_mxfp8_weight(w, s)
    selected = mxfp8_linear._select_config(*shape)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forced = mxfp8_linear.mxfp8_linear(x, weight, scales, config=selected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            replayed = mxfp8_linear.mxfp8_linear(x, weight, scales)
        x.neg_()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(forced, expected, atol=0, rtol=0)
    torch.testing.assert_close(replayed, -expected, atol=0, rtol=0)


def test_concurrent_callers_do_not_share_ready_words():
    """Two captured callers and an eager one, each on its own stream."""
    assert "split2" in mxfp8_linear._select_config(*SPLIT).kernel
    x, w, s = _inputs(SPLIT)
    weight, scales = mxfp8_linear.preshuffle_mxfp8_weight(w, s)
    values = [x, -x, x.roll(1, 0), x.roll(2, 1)]
    expected = [reference(v, w, s) for v in values]

    streams = [torch.cuda.Stream() for _ in range(3)]
    initial = torch.cuda.current_stream()
    calls = []
    for caller, stream in enumerate(streams):
        stream.wait_stream(initial)
        with torch.cuda.stream(stream):
            buf = values[caller].clone()
            result = mxfp8_linear.mxfp8_linear(buf, weight, scales)
            graph = None
            if caller < 2:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    result = mxfp8_linear.mxfp8_linear(buf, weight, scales)
            calls.append((stream, graph, buf, result))

    errors = []
    for step in range(16):
        for caller, (stream, graph, buf, result) in enumerate(calls):
            with torch.cuda.stream(stream):
                i = (step + caller + 1) % len(values)
                buf.copy_(values[i])
                if graph is None:
                    result = mxfp8_linear.mxfp8_linear(buf, weight, scales)
                else:
                    graph.replay()
                errors.append((result != expected[i]).any())
    for stream in streams:
        initial.wait_stream(stream)
    assert not torch.stack(errors).any().item()


def test_prepared_never_compiles_in_a_step():
    """Capture on both sides of the split threshold after ``warm_up``."""
    x, w, s = _inputs((417, 6144, 8192))
    expected = reference(x, w, s)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        prepared = mxfp8_linear.prepare(w, s, max_rows=417)
        assert callable(prepared), prepared
        prepared.warm_up()
        with patch.object(flyc, "compile", side_effect=AssertionError("late compile")):
            for m in (1, 416, 417):
                eager = prepared(x[:m])
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    replay = prepared(x[:m])
                x.neg_()
                graph.replay()
                torch.testing.assert_close(eager, expected[:m], atol=0, rtol=0)
                torch.testing.assert_close(replay, -expected[:m], atol=0, rtol=0)
                x.neg_()
        assert prepared.blocker(x.new_empty((418, 8192)))
    torch.cuda.current_stream().wait_stream(stream)
