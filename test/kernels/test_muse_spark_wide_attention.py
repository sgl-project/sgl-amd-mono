# SPDX-License-Identifier: Apache-2.0
"""Wide verification must preserve the model's BF16 projections and cache bytes."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (
        torch.version.hip
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    ),
    reason="Muse Spark wide attention requires gfx950",
)


def _same(actual, expected):
    assert actual.dtype == expected.dtype
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


@pytest.mark.parametrize("stride", [1024, 2304])
def test_full_merge_segment_counts(stride):
    from sglang.kernels.ops.attention.muse_verify_balanced import (
        segmented_reduce_norm_gate,
    )

    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.full_verify import merge_full

    torch.manual_seed(1758)
    device = torch.device("cuda")
    counts = torch.tensor(
        [1, 2, 15, 31, 32, 33, 63, 97], device=device, dtype=torch.int32
    )
    starts = counts.cumsum(0, dtype=torch.int32) - counts
    shape = (513, 8, 16)
    partial = torch.randn(*shape, 64, device=device)
    maximum = torch.randn(*shape, device=device)
    denom = torch.rand(*shape, device=device)
    scale = torch.tensor([0.015], device=device)
    gate = torch.randn(64, stride, device=device, dtype=torch.bfloat16)[:, -1024:]
    state = partial, maximum, denom, (starts, counts), scale
    merge_full(state, gate, 1e-5)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = merge_full(state, gate, 1e-5)
    for i in range(9):
        counts.copy_(counts.roll(1))
        starts.copy_(counts.cumsum(0, dtype=torch.int32) - counts)
        partial.normal_()
        maximum.normal_().mul_(8)
        denom.uniform_()
        denom[:, 0] = 0
        maximum[:, 0] = -torch.inf
        if i == 0:
            partial.fill_(-0.0)
        graph.replay()
        ref = segmented_reduce_norm_gate(
            state, gate.shape, gate.dtype, gate.unsqueeze(1), 1e-5
        )
        _same(result, ref)


@pytest.mark.parametrize("rows", [32, 64, 128, 256])
@pytest.mark.parametrize("rope", [True, False])
def test_bf16_projection_and_cache_replay(rows, rope):
    from aiter.tuned_gemm import tgemm
    from sglang.kernels.ops.attention.qk_norm_rope_cache import (
        qk_norm_rope_cache,
        qkv_proj_qk_norm_rope_cache,
    )

    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.bf16_verify import qkv

    torch.manual_seed(9510 + rows)
    bf = torch.bfloat16
    x = torch.randn(rows, 8192, device="cuda", dtype=bf)
    weight = torch.randn(2304, 8192, device="cuda", dtype=bf) * 0.01
    pos = torch.arange(rows, device="cuda")
    cos = torch.randn(8192, 64, device="cuda") if rope else None
    table = torch.randperm(4096, device="cuda") if rope else None
    slots = torch.randperm(4096, device="cuda")[:rows]
    cache = torch.zeros(2, 4096, 2, 64, dtype=torch.float8_e4m3fn, device="cuda")
    reference = cache.clone()
    ks, vs = (torch.tensor(v, device="cuda") for v in (0.025, 0.019))
    params = slots, table, 1e-5, 5.47300625, ks, vs

    def stock():
        args = pos, cos, *reference.unbind(), *params
        if rows == 32:
            return qkv_proj_qk_norm_rope_cache(
                x, weight, *args, num_heads=16, num_kv_heads=2
            )
        q, k, v, gate = tgemm.mm(x, weight, otype=bf).split((1024, 128, 128, 1024), -1)
        q, k = qk_norm_rope_cache(q, k, v, *args)
        return q, k, v, gate

    def run():
        return qkv(x, weight, pos, cos, *cache.unbind(), *params)

    for actual, expected in zip(run(), stock(), strict=True):
        _same(actual, expected)
    _same(cache, reference)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    for i in range(4):
        x.normal_()
        pos.random_(0, 8192)
        slots.copy_(torch.randperm(4096, device="cuda")[:rows])
        slots[i::11] = -1
        if table is not None:
            table.copy_(torch.randperm(4096, device="cuda"))
            table[::17] = -1
        ks.uniform_(0.008, 0.031)
        vs.uniform_(0.009, 0.04)
        graph.replay()
        for actual, expected in zip(result, stock(), strict=True):
            _same(actual, expected)
        _same(cache, reference)


@pytest.mark.parametrize("window", [False, True])
def test_replay_verify_lengths(window):
    from types import SimpleNamespace

    from sglang.kernels.ops.attention.muse_verify_balanced import swa_verify_flydsl
    from sglang.kernels.ops.attention.muse_verify_flydsl import gqa_verify_flydsl
    from sglang.kernels.ops.attention.verify_reduce_norm_gate import (
        verify_reduce_norm_gate,
    )

    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.full_verify import FullVerify

    torch.manual_seed(102)
    batch = 64 if window else 4
    q = torch.randn(batch * 8, 16, 64, dtype=torch.bfloat16, device="cuda")
    gate = torch.randn(batch * 8, 2304, dtype=q.dtype, device="cuda")[:, -1024:]
    k, v = (
        torch.randn(batch * 160, 16, 2, 64, device="cuda").to(torch.float8_e4m3fn)
        for _ in range(2)
    )
    ks, vs = (torch.tensor([s], device="cuda") for s in (0.009, 0.012))
    table = torch.randint(0, len(k), (batch, 640), device="cuda", dtype=torch.int32)
    lengths = torch.full((batch,), 512, dtype=torch.int64, device="cuda")
    prepared = lengths.int()

    def reduce(state, x, g):
        return verify_reduce_norm_gate(state, x.shape, x.dtype, g.unsqueeze(1), 1e-5)

    def run():
        plan = FullVerify(prepared, table.flip(0) if window else table, table)
        norm = SimpleNamespace(forward_verify_partials=reduce)
        return plan.run(q, k, v, 0.125, ks, vs, gate, norm, window=window)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    for upper in (17, 2047, 2048, 2055, 9216):
        lengths.random_(8, upper)
        prepared.copy_(lengths)
        graph.replay()
        fn = swa_verify_flydsl if window else gqa_verify_flydsl
        kwargs = {"window": 2047} if window else {}
        parts = fn(
            q, k, v, None, lengths, table, 0.125, ks, vs, defer_reduce=True, **kwargs
        )
        _same(result, reduce((*parts, vs), gate, gate))


@pytest.mark.parametrize("batch", [4, 8, 16, 32])
def test_sliding_verify_replay(batch):
    from sglang.kernels.ops.attention.gqa_verify_splitkv import gqa_verify_splitkv
    from sglang.kernels.ops.attention.swa_verify_splitkv import swa_verify_splitkv
    from sglang.kernels.ops.attention.verify_reduce_norm_gate import (
        verify_reduce_norm_gate,
    )

    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.sliding import merge_gate, sliding

    torch.manual_seed(1226 + batch)
    rows = batch * 8
    q = torch.randn(rows, 16, 64, dtype=torch.bfloat16, device="cuda")
    gate = torch.randn(rows, 1, 1024, dtype=q.dtype, device="cuda")
    k, v = (
        torch.randint(
            -96, 97, (batch * 160, 16, 2, 64), device="cuda", dtype=torch.int16
        ).to(torch.float8_e4m3fn)
        for _ in range(2)
    )
    table = torch.randperm(batch * 160, device="cuda", dtype=torch.int32).view(
        batch, 160
    )
    seq = torch.full((batch,), 1536, dtype=torch.int32, device="cuda")
    cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * 8
    ks, vs = (torch.tensor([s], device="cuda") for s in (0.009, 0.012))
    out = torch.empty_like(q)

    def reduce(partials):
        return verify_reduce_norm_gate(
            (*partials, vs), (rows, 1024), q.dtype, gate, 1e-5
        )

    def stock():
        if batch <= 8:
            parts = swa_verify_splitkv(
                q,
                k,
                v,
                out,
                cu,
                8,
                seq,
                None,
                0.125,
                True,
                (2046, 0),
                table,
                0,
                None,
                ks,
                vs,
                num_splits=16,
                defer_reduce=True,
            )
        else:
            parts = gqa_verify_splitkv(
                q,
                k,
                v,
                out,
                cu,
                seq,
                table,
                0.125,
                2047,
                ks,
                vs,
                splits=16 if batch == 16 else 8,
                bn=64,
                num_warps=4,
                num_stages=2,
                defer_reduce=True,
            )
        return reduce(parts)

    def run():
        parts = sliding(q.view(rows, -1), k, v, seq, table, ks)
        if rows == 128:
            return reduce(parts)
        return merge_gate(parts, vs, gate.view(rows, -1), 1e-5)

    _same(run(), stock())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    # Empty splits, page boundaries and a window edge inside the new query.
    lengths = torch.tensor(
        [
            8,
            15,
            16,
            17,
            63,
            64,
            65,
            1023,
            2046,
            2047,
            2048,
            2053,
            2054,
            2055,
            2056,
            2495,
        ],
        device="cuda",
    )
    for i in range(0, len(lengths), min(batch, len(lengths))):
        seq.copy_(lengths.repeat(3)[i : i + batch])
        q.normal_(0, 3.5)
        gate.normal_()
        ks.uniform_(0.003, 0.019)
        vs.uniform_(0.005, 0.03)
        table.copy_(torch.randperm(table.numel(), device="cuda").view_as(table))
        graph.replay()
        _same(result, stock())


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("rope", [False, True])
def test_window128_new_keys_and_cache(slot_dtype, rope):
    """Check both the attention result and every cache byte after each replay."""
    from sglang.kernels.ops.attention.gqa_verify_splitkv import gqa_verify_splitkv
    from sglang.kernels.ops.attention.verify_reduce_norm_gate import (
        verify_reduce_norm_gate,
    )

    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.bf16_verify import qkv
    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.sliding import Window128

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(5231)
    rows, page_count = 128, 16 * 160
    win = Window128(device)
    x = torch.empty(rows, 8192, dtype=torch.bfloat16, device=device)
    partial = torch.randn(8, rows, 2304, device=device)
    cosine = torch.rand(4096, 64, device=device) * 2 - 1 if rope else None
    table = torch.empty((16, 176), dtype=torch.int32, device=device)[:, :160]
    seq = torch.empty(16, dtype=torch.int32, device=device)
    positions = torch.empty(rows, dtype=torch.int64, device=device)
    slots = torch.empty(rows, dtype=slot_dtype, device=device)
    owners = torch.arange(16, device=device).repeat_interleave(8)
    mapping = torch.randperm(page_count * 16, device=device) if rope else None
    inverse = mapping.argsort() if mapping is not None else None
    ks, vs = (torch.tensor([s], device=device) for s in (0.009, 0.012))
    eps, scale = 1e-5, 5.47300625
    cache = torch.randint(
        -96, 97, (2, page_count, 16, 2, 64), device=device, dtype=torch.int16
    ).to(torch.float8_e4m3fn)
    expected = cache.clone()
    cu = torch.arange(17, device=device, dtype=torch.int32) * 8

    def stock():
        q, _, _, gate = qkv(
            x,
            None,
            positions,
            cosine,
            *expected.unbind(),
            slots,
            mapping,
            eps,
            scale,
            ks,
            vs,
            projected=partial,
        )
        q = q.view(rows, 16, 64)
        parts = gqa_verify_splitkv(
            q,
            *expected.unbind(),
            torch.empty_like(q),
            cu,
            seq,
            table,
            0.125,
            2047,
            ks,
            vs,
            splits=16,
            bn=64,
            num_warps=4,
            num_stages=2,
            defer_reduce=True,
        )
        return verify_reduce_norm_gate(
            (*parts, vs), (rows, 1024), q.dtype, gate.view(rows, 1, 1024), eps
        )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = win.run(
            partial,
            positions,
            cosine,
            slots,
            mapping,
            *cache.unbind(),
            seq,
            table,
            ks,
            vs,
            eps,
            scale,
        )
    lengths = torch.tensor(
        [8, 9, 15, 16, 17, 63, 64, 65, 512, 1023, 2046, 2047, 2048, 2054, 2055, 2495],
        device=device,
    )
    for i in range(12):
        seq.copy_(lengths.roll(i))
        if i > 4:
            seq.random_(8, 2500)
        table.copy_(torch.randperm(page_count, device=device).view(16, -1))
        # The graph pads a smaller number of requests to the captured width.
        # Keep the dummy page disjoint from the live requests.
        live = 16 if i < 10 else (13 if i == 10 else 9)
        if live < 16:
            table[:live].copy_(
                (torch.randperm(page_count - 1, device=device)[: live * 160] + 1).view(
                    live, 160
                )
            )
            table[live:].zero_()
            seq[live:].fill_(16)
        positions.copy_((seq[:, None] - 8 + torch.arange(8, device=device)).flatten())
        dst = table[owners, positions // 16] * 16 + positions % 16
        slots.copy_(dst if inverse is None else inverse[dst])
        # Make finite overflow frequent enough to exercise the FP8 saturation mode.
        ks.fill_(0.003 if i % 2 == 0 else 0.02)
        vs.fill_(0.005 if i % 2 == 0 else 0.038)
        partial.normal_()
        if live < 16:
            dummy = slice(live * 8, rows)
            partial[:, dummy].zero_()
            positions[dummy].zero_()
            slots[dummy] = -1 if i == 10 else (inverse[0] if rope else 0)
        want = stock()
        graph.replay()
        _same(actual[: live * 8], want[: live * 8])
        _same(cache, expected)
