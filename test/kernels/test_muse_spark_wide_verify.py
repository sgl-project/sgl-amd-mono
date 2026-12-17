# SPDX-License-Identifier: Apache-2.0
"""Verify route packing, expert tiling and the wide draft MLP on gfx950."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.version.hip
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    ),
    reason="Muse Spark TP8 wide verify needs gfx950",
)


@pytest.mark.parametrize("rows", [24, 32, 40, 48, 56, 64, 96])
def test_inline_queue_replay(rows):
    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.experts import InlineQueue
    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.router_pooler_topk import (
        joint_router_pooler_topk_fp8,
    )

    torch.manual_seed(427 + rows)
    dev = torch.device("cuda", torch.cuda.current_device())
    start = 64
    queue = InlineQueue(rows, start, dev)
    x = torch.randn(rows, 8192, device=dev, dtype=torch.bfloat16)
    packed = torch.randn(4608, 8192, device=dev, dtype=torch.bfloat16) * 0.01
    xq = x.to(torch.float8_e4m3fn)
    xs = torch.ones(rows, device=dev)
    pool = packed[:4096].to(xq.dtype), torch.ones(4096, device=dev)
    bias = torch.zeros(256, device=dev)
    norm = torch.ones(4096, device=dev, dtype=torch.bfloat16)

    def call(q):
        return joint_router_pooler_topk_fp8(
            xq,
            xs,
            x,
            packed,
            pool,
            bias,
            norm,
            0.17677669529663687,
            1.0,
            1e-5,
            queue=q,
        )[:2]

    call(queue)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scores, ids = call(queue)
    for shift in (0, start, None, 248, start):
        bias.zero_()
        if shift is not None:
            bias[shift : shift + 8] = 10.0
        graph.replay()
        want_scores, want_ids = call(None)
        _live = (want_ids >= start) & (want_ids < start + 32)
        assert torch.equal(scores.view(torch.int32), want_scores.view(torch.int32))
        assert torch.equal(ids, want_ids)
        # Atomic arrival order can vary. Reconstruct the actual slot list
        # consumed by the GEMM, including padding in each last tile.
        expert = queue.eid[: queue.blocks]
        block = queue.eid[queue.pitch : queue.pitch + queue.blocks][expert >= 0]
        slots = queue.sid.view(-1, queue.bm)[block.long()]
        valid = slots < rows * 8
        local = slots[valid]
        assert torch.equal(local.sort().values, torch.where(_live.flatten())[0].int())
        assert torch.equal(
            ids.flatten()[local.long()] - start,
            expert[expert >= 0, None].expand_as(slots)[valid],
        )


@pytest.mark.parametrize("rows", [16, 24, 32, 40, 48, 56, 64])
def test_shard_packet_replay(rows):
    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.router_pooler_topk import (
        _joint_finish,
    )

    # Same partials as the materialized BF16 path. Verify the packed data,
    # scales and top-8 as raw bytes, including routing ties and signed zero.
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(2457 + rows)
    p = torch.randn(4, rows, 4608, device=dev)
    bias = torch.zeros(256, device=dev)
    norm = torch.randn(4096, device=dev, dtype=torch.bfloat16)
    xs = torch.rand(rows, device=dev)
    ws = torch.rand(4096, device=dev)
    quant = tuple(
        torch.empty(rows, n, device=dev, dtype=torch.uint8) for n in (2048, 128)
    )
    ref = tuple(torch.empty_like(t) for t in quant)
    route = (
        torch.empty(rows, 8, device=dev),
        torch.empty(rows, 8, device=dev, dtype=torch.int32),
    )

    def launch(dst, out=None):
        return _joint_finish(
            p, 4, rows, bias, norm, 0.17677669529663687, 1.0, 1e-5, dst, (xs, ws), out
        )

    assert launch(quant, route)[2] is None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch(quant, route)
    for amplitude in (0.0, 0.01, 1.0, 128.0):
        p.normal_().mul_(amplitude)
        p[:, 0].zero_()
        graph.replay()
        scores, ids, bf16 = launch(ref)
        assert bf16.dtype == torch.bfloat16
        for got, want in zip((*route, *quant), (scores, ids, *ref)):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))


@pytest.mark.parametrize(
    "rows,split",
    [(16, True), (24, True), (64, True), (48, False), (192, False), (512, False)],
)
@pytest.mark.parametrize("final", [False, True])
def test_ffn_boundary_replay(rows, split, final):
    """Check unpool scaling, the final norm's rounding and strided DFlash captures."""
    from types import SimpleNamespace

    from sglang.srt.rocm_muse_spark.fused_norm_residual import (
        _fused_norm_residual_config,
        _fused_norm_residual_triton_kernel,
    )

    from sgl_amd_mono.muse_spark.gfx950.wide_ops import WideOps

    dev = torch.device("cuda", torch.cuda.current_device())
    ops = WideOps(dev)
    torch.manual_seed(2733 + rows)
    h = 8192
    layer = SimpleNamespace(
        pfw=torch.randn(h, device=dev, dtype=torch.bfloat16),
        npw=torch.randn(h, device=dev, dtype=torch.bfloat16),
        alpha2=torch.rand(h, device=dev),
        beta2=torch.rand(h, device=dev),
    )
    u = (
        torch.randn(2, rows, h, device=dev)
        if split
        else torch.randn(rows, h, device=dev, dtype=torch.bfloat16)
    )
    xs = torch.rand(rows, device=dev) if split else None
    ws = torch.rand(h, device=dev) if split else None
    aux = torch.full((rows, 3 * h), -1.0, device=dev, dtype=torch.bfloat16)
    x = torch.randn(rows, h, device=dev)
    ref = torch.empty_like(x)
    out = torch.empty_like(x, dtype=torch.bfloat16)
    bucket = 0 if rows <= 256 else 1
    block = h
    warps, stages, extra = _fused_norm_residual_config(h, bucket, rows, True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = ops.boundary(u, xs, ws, x, layer, final=final, aux=aux[:, h : 2 * h])
    for _ in range(3):
        x.normal_()
        u.normal_()
        branch = ((u[0] + u[1]) * xs[:, None] * ws).bfloat16() if split else u
        _fused_norm_residual_triton_kernel[(rows,)](
            branch,
            x,
            out,
            ref,
            x,
            x,
            x,
            layer.pfw,
            layer.npw,
            layer.alpha2,
            layer.beta2,
            1e-8,
            1e-5,
            0,  # split_stride: one branch
            h,
            block,
            True,
            True,
            True,
            True,
            True,
            False,
            final,
            bucket,
            False,
            num_warps=warps,
            num_stages=stages,
            **extra,
        )
        graph.replay()
        assert torch.equal(aux[:, h : 2 * h], x.bfloat16())
        assert (aux[:, :h] == -1).all() and (aux[:, 2 * h :] == -1).all()
        for got, want in ((x, ref), (y, out)):
            got, want = got.float(), want.float()
            assert (got - want).abs().amax() <= 0.05 * want.abs().amax()
            assert (
                torch.nn.functional.cosine_similarity(got, want, dim=-1).min() >= 0.996
            )


@pytest.mark.parametrize("rows", [32, 64])
def test_draft_silu_sum_replay(rows):
    """Compare both BF16 boundaries against the loaded draft's separate ops."""
    from sgl_kernel import silu_and_mul
    from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import _sum_partials

    from sgl_amd_mono.muse_spark.gfx950.wide_draft import _draft_silu_sum

    torch.manual_seed(690 + rows)
    p = torch.randn(4, rows, 7168, device="cuda")
    projection = torch.empty(rows, 7168, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(rows, 3584, dtype=projection.dtype, device="cuda")
    ref = torch.empty_like(out)
    block = 256 if rows == 32 else 512

    def launch():
        _draft_silu_sum[(out.numel() // block,)](
            p, out, rows, block, num_warps=block // 256
        )

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    # Every finite BF16 gate pattern, including both zeros, as well as
    # nontrivial four-way sums. Never compare against a skipped reduction.
    gates = (
        torch.arange(out.numel(), device="cuda").to(torch.int16).view(torch.bfloat16)
    )
    gates.masked_fill_(~gates.isfinite(), 0)
    for zero in (None, 0.0, -0.0):
        p.normal_()
        if zero is not None:
            p[0, :, :3584].copy_(gates.view_as(out))
            p[1:].fill_(zero)
        graph.replay()
        _sum_partials[(projection.numel() // 256,)](
            p,
            projection,
            projection.numel(),
            4,
            256,
            num_warps=4,
        )
        silu_and_mul(projection, ref)
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("bm", [32, 64])
def test_striped_bf16_down_replay(bm):
    """The last 16-row tile must not touch padding or another expert's slot."""
    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.bf16_compact_moe import (
        _expert_bf16,
        _striped_bf16_down,
    )

    torch.manual_seed(49)
    rows = 8 * bm
    x = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(3, 4096, 4096, device="cuda", dtype=x.dtype)
    eid = torch.tensor([1, 0, 2, -1], dtype=torch.int32, device="cuda")
    slots = torch.randperm(rows, dtype=torch.int32, device="cuda")[: 4 * bm].view(4, bm)
    sid = slots.clone()
    got, want = torch.empty_like(x), torch.empty_like(x)
    bn, bk, stages = (128, 64, 2) if bm == 32 else (64, 128, 3)

    def launch():
        _striped_bf16_down[(4096 // bn, 4)](
            x,
            w,
            sid,
            eid,
            got,
            rows,
            bm,
            bn,
            bk,
            num_warps=4,
            num_stages=stages,
            matrix_instr_nonkdim=16,
        )

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for tail in (1, 15, 16, 17, bm - 1, bm):
        sid.copy_(slots)
        sid[1, tail:] = rows
        sid[2, 1:] = rows
        got.fill_(-1)
        want.fill_(-1)
        graph.replay()
        _expert_bf16[(64, 4)](
            x,
            w,
            sid,
            eid,
            want,
            rows,
            64,
            256,
            False,
            bm,
            num_warps=4,
            num_stages=1,
            matrix_instr_nonkdim=16,
        )
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize(
    "rows", [24, 32, 40, 48, 56, 64, 96, 128, 192, 256, 320, 384, 448, 512]
)
def test_local_experts_skew_and_padding(rows):
    from sglang.kernels.ops.moe.mxfp4_compact_a4_moe import compact_a4_experts

    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.experts import wide_experts

    torch.manual_seed(458 + rows)
    start = 64

    def packed(n, k):
        return torch.randint(256, (n, k // 2), dtype=torch.uint8, device="cuda")

    def scales(n, k):
        return torch.randint(122, 128, (n, k // 32), dtype=torch.uint8, device="cuda")

    q, qs = packed(rows, 4096), scales(rows, 4096)
    weights = (
        packed(32 * 8192, 4096).view(32, 8192, -1),
        packed(32 * 4096, 4096).view(32, 4096, -1),
        scales(32 * 8192, 4096).view(32, 8192, -1),
        scales(32 * 4096, 4096).view(32, 4096, -1),
    )
    ids = torch.rand(rows, 256, device="cuda").topk(8).indices.int()

    def reference():
        return compact_a4_experts(
            q, ids, *weights, local_start=start, shuffled=True, quantized=(q, qs)
        )

    reference()
    wide_experts(q, qs, ids, weights, start)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = wide_experts(q, qs, ids, weights, start)
    # Reuse the same graph across a mixed route, a worst-case full local
    # queue, an empty queue, and a skewed queue with a long partial tile.
    for local in (None, rows, 0, 16, 17, rows - 1):
        if local is not None:
            ids[:local] = start + torch.arange(8, device="cuda")
            ids[local:] = torch.arange(8, device="cuda")
        graph.replay()
        want = reference()
        # Empty and remote slots are deliberately left unwritten by both kernels.
        live = ((ids >= start) & (ids < start + 32)).flatten()
        assert torch.equal(actual[live].view(torch.int16), want[live].view(torch.int16))
