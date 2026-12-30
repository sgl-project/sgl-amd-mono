# SPDX-License-Identifier: Apache-2.0
"""Fixed projection inputs shared by device checks and offline timing."""

ROUNDING = {"o_rounding_decode": (4, 6144, 8192), "o_rounding_split": (419, 6144, 8192)}
CASES = {
    **ROUNDING,
    "qkv_decode": (7, 2560, 6144),
    "o_decode": (49, 6144, 2048),
    "qkv_large": (3073, 2560, 6144),
    "o_before_split": (416, 6144, 8192),
    "o_split_start": (417, 6144, 8192),
    "o_split_partial": (513, 6144, 8192),
    "o_split_end": (1024, 6144, 8192),
    "o_after_split": (1025, 6144, 8192),
    "o_large": (4096, 6144, 8192),
    "concurrent_split": None,
    "prepared_no_compile": "prepared",
}


def inputs(case, *, device, seed=109):
    import torch

    m, n, k = case
    gen = torch.Generator(device=device).manual_seed(seed)

    # Exact BF16 powers of two keep the high-precision partial sums exactly
    # representable even when split-K changes the reduction order.
    def signs(*shape):
        return (
            torch.randint(0, 2, shape, generator=gen, device=device, dtype=torch.int8)
            .mul_(2)
            .sub_(1)
        )

    x = signs(m, k).bfloat16()
    if case in ROUNDING.values():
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
        127, 129, (n, k // 32), generator=gen, device=device, dtype=torch.uint8
    )
    return x, weight, scale


def check(case):
    if case == "prepared":
        return check_prepared()
    if case is None:
        return check_concurrent_split()

    import torch

    from sgl_amd_mono.minimax_m31.gfx950 import mxfp8_linear

    from .reference import linear

    x, w, s = inputs(case, device="cuda")
    expected = linear(x, w, s)
    weight, scales = mxfp8_linear.preshuffle_mxfp8_weight(w, s)
    selected = mxfp8_linear._select_config(*case)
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


def check_concurrent_split():
    """Two captured callers and an eager caller must not share ready words."""
    import torch

    from sgl_amd_mono.minimax_m31.gfx950 import mxfp8_linear

    from .reference import linear

    shape = CASES["o_split_partial"]
    assert "split2" in mxfp8_linear._select_config(*shape).kernel
    x, w, s = inputs(shape, device="cuda")
    weight, scales = mxfp8_linear.preshuffle_mxfp8_weight(w, s)
    values = [x, -x, x.roll(1, 0), x.roll(2, 1)]
    expected = [linear(v, w, s) for v in values]

    streams = [torch.cuda.Stream() for _ in range(3)]
    initial = torch.cuda.current_stream()
    calls = []
    for rank, stream in enumerate(streams):
        stream.wait_stream(initial)
        with torch.cuda.stream(stream):
            buf = values[rank].clone()
            result = mxfp8_linear.mxfp8_linear(buf, weight, scales)
            graph = None
            if rank < 2:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    result = mxfp8_linear.mxfp8_linear(buf, weight, scales)
            calls.append((stream, graph, buf, result))

    errors = []
    for step in range(16):
        for rank, (stream, graph, buf, result) in enumerate(calls):
            with torch.cuda.stream(stream):
                i = (step + rank + 1) % len(values)
                buf.copy_(values[i])
                if graph is None:
                    result = mxfp8_linear.mxfp8_linear(buf, weight, scales)
                else:
                    graph.replay()
                errors.append((result != expected[i]).any())
    for stream in streams:
        initial.wait_stream(stream)
    assert not torch.stack(errors).any().item()


def check_prepared():
    """Capture on both sides of the split threshold without compiling a new variant."""
    from unittest.mock import patch

    import flydsl.compiler as flyc
    import torch

    from sgl_amd_mono.minimax_m31.gfx950 import mxfp8_linear

    from .reference import linear

    x, w, s = inputs((417, 6144, 8192), device="cuda")
    expected = linear(x, w, s)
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
