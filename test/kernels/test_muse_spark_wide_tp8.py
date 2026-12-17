# SPDX-License-Identifier: Apache-2.0
"""Replay the wide Muse peer kernels across widths, including empty EP ranks."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist


def _equal_bytes(a, b):
    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _check_shard_transfers(ops, rank, group, dev):
    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.verify_shard import ShardTransfers

    transfer = ShardTransfers(rank, group, dev)
    for rows in (64, 128, 512, 192, 384, 256, 448, 320, 64, 128):
        torch.manual_seed(807 + rows)
        h, start = rows // 8, rank * 32
        packet = torch.randint(
            -(1 << 31), 1 << 31, (8, h * 560), dtype=torch.int32, device=dev
        )
        q, s, ids, scores = packet.split([512 * h, 32 * h, 8 * h, 8 * h], dim=1)
        ids.copy_(torch.rand(rows, 256, device=dev).topk(8).indices.view(8, -1))
        scores[:, :3] = torch.tensor([-1, -(1 << 31), 0x7FC00000], device=dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for bank in (1, 0):
                dst = transfer.packets[bank]
                dst[: h * 544].copy_(packet[rank, : h * 544])
                dst[h * 544 : h * 608].copy_(ids.flatten())
                dst[h * 608 : h * 672].copy_(scores.flatten())
                route = transfer.gather_routes(ops, bank, rows, start)
        for iteration in range(5):
            q.bitwise_xor_(iteration + 1)
            if iteration == 1:
                ids.fill_(0)  # all slots local to rank zero, even repeated IDs
            if iteration == 3:
                ids.copy_(torch.rand(rows, 256, device=dev).topk(8).indices.view(8, -1))
            graph.replay()
            got_scores, got_ids, got_q, got_s, (sid, eid) = route
            for got, expected in zip(
                (got_q, got_s, got_ids, got_scores), (q, s, ids, scores)
            ):
                assert torch.equal(got.view(torch.int32).flatten(), expected.flatten())
            bm = {64: 16, 512: 64}.get(rows, 32)
            e = eid.repeat_interleave(bm)[: sid.numel()]
            live = (e >= 0) & (sid < rows * 8)
            slots = sid[live]
            expected = torch.where(
                (ids.flatten() >= start) & (ids.flatten() < start + 32)
            )[0]
            assert torch.equal(slots.sort().values, expected.int())
            assert torch.equal(ids.flatten()[slots.long()] - start, e[live])


def _check_route_broadcast(ops, rank, group, dev):
    """Check every peer's slice against the non-communicating epilogue."""
    from types import SimpleNamespace

    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.router_pooler_topk import (
        _joint_finish,
    )
    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.verify_shard import (
        ShardTransfers,
        VerifyShard,
    )

    tr = ShardTransfers(rank, group, dev)
    torch.manual_seed(4271)
    bias = torch.zeros(256, device=dev)
    norm = torch.randn(4096, device=dev, dtype=torch.bfloat16)
    ws = torch.rand(4096, device=dev)
    view = SimpleNamespace(bias=bias, xn_w=norm)
    layer = SimpleNamespace(view=view, pool=(None, ws), start=rank * 32)
    for h in (8, 64, 16, 40, 32, 24, 56, 48, 8):
        shard = VerifyShard(8 * h, rank, group)
        p = torch.randn(8, 4, h, 4608, device=dev)
        xs = torch.rand(8, h, device=dev)

        def step(bank):
            view.layer_id = bank
            return shard.route(tr, ops, None, None, xs[rank], layer, 0.1, p[rank])

        step(1)
        step(0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step(1)
            result = step(0)
        for amplitude in (0.0, 0.01, 128.0, 1.0):
            p.normal_().mul_(amplitude)
            p[:, :, 0].zero_()
            for _ in range(3):
                graph.replay()
            for peer in range(8):
                span = slice(peer * h, (peer + 1) * h)
                quant = tuple(torch.empty_like(t[span]) for t in result[2:4])
                scores, ids, _ = _joint_finish(
                    p[peer], 4, h, bias, norm, 0.1, 1.0, 1e-5, quant, (xs[peer], ws)
                )
                for got, ref in zip(result[:4], (scores, ids, *quant), strict=True):
                    _equal_bytes(got[span], ref)


def _check_fused_unpool(ar, rank, dev):
    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.fp8w_small_m_gemm import (
        fp8_gemm_partials,
    )

    torch.manual_seed(9517)
    weight = (
        torch.randn(8192, 4096, device=dev)
        .mul_(38)
        .clamp_(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    ws = torch.rand(8192, device=dev)
    gamma = torch.randn(4096, device=dev, dtype=torch.bfloat16)
    for rows in (128, 64, 128, 64) if ar.scatter else (32, 64, 32, 64):
        y = torch.randn(rows * 8, 4096, device=dev, dtype=torch.bfloat16).mul_(rank + 1)
        scores = torch.rand(rows, 8, device=dev)
        ids = torch.arange(8, dtype=torch.int32, device=dev).repeat(rows, 1)
        parts = torch.empty(2, rows // 8 if ar.scatter else rows, 8192, device=dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = ar.run(
                y, gamma, scores, ids, local_start=rank * 32, unpool=(weight, parts)
            )
        for turn in range(12):
            if turn:
                ids.copy_(torch.rand(rows, 256, device=dev).topk(8).indices)
            y.neg_()
            for _ in range(7):
                graph.replay()
            q, s = (x.clone() for x in result)
            expected, scale = ar.run(y, gamma, scores, ids, local_start=rank * 32)
            _equal_bytes(q, expected)
            _equal_bytes(s, scale)
            # Compare the eight owned rows to the original 64-row projection.
            x = expected.repeat(8, 1) if expected.shape[0] == 8 else expected
            reference = fp8_gemm_partials(x, (weight, ws))[0][:, : len(expected)]
            _equal_bytes(parts, reference)


def _check_attention_exchange(ops, rank, group, dev):
    """Alternate replicated and owned O rows, including both signs of zero."""
    from types import SimpleNamespace

    from sglang.srt.rocm_muse_spark.fused_norm_residual import (
        _fused_norm_residual_triton_kernel,
    )

    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.attention_front import Front
    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.experts import InlineQueue
    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.router_pooler_topk import (
        _joint_finish,
        joint_router_pooler_topk_fp8,
    )
    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.verify_shard import ShardTransfers

    torch.manual_seed(12051)
    front = Front(ops, rank, group, dev, (32, 64, 128, 256))
    tr = ShardTransfers(rank, group, dev)
    tr.packets.zero_()
    bf = torch.bfloat16

    def rnd(*dims):
        return torch.randn(*dims, device=dev)

    view = SimpleNamespace(
        layer_id=0, alpha=rnd(8192), beta=rnd(8192), pre_w=rnd(8192).to(bf)
    )
    packed = rnd(4608, 8192).to(bf) * 0.01
    pool = (
        rnd(4096, 8192).mul_(36).clamp_(-448, 448).to(torch.float8_e4m3fn),
        torch.rand(4096, device=dev) * 0.025,
    )
    layer = SimpleNamespace(view=view, packed=packed, pool=pool)
    route_args = rnd(256) * 0.01, rnd(4096).to(bf), 0.1, 1.0, 1e-5
    for idx, rows in enumerate((32, 128, 64, 256, 32, 64, 192, 512, 384, 448, 320)):
        sharded = rows >= 64
        h = rows // 8 if sharded else rows
        segment = slice(rank * h, (rank + 1) * h) if sharded else slice(None)
        stream = rnd(h, 8192)
        branches = torch.empty(8, rows, 8192, dtype=bf, device=dev)
        expected = torch.empty_like(stream, dtype=bf)
        residual = torch.empty_like(stream)
        pooled = torch.empty_like(stream, dtype=pool[0].dtype)
        scales = torch.empty(h, device=dev)
        queue = InlineQueue(rows, rank * 32, dev) if not sharded else None
        view.layer_id = idx

        def invoke():
            branch = branches[rank]
            if sharded:
                buf = tr.inputs[idx & 1, :rows]
                buf.copy_(branch)
                branch = buf
            x, r, q, s, p = front.run(
                branch, stream, layer, queue, tr if sharded else None
            )
            if sharded:
                # Meet all readers before the following replay overwrites O.
                tr.gather_routes(ops, idx & 1, rows, rank * 32)
                if rows not in (64, 128, 256):
                    assert p is None
                    return x, r, q, s
                assert p is not None
            scores, ids, _ = _joint_finish(
                p, 4, h, *route_args, None, (s, pool[1]), queue=queue
            )
            return x, r, q, s, scores, ids

        branches.zero_()
        invoke()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = invoke()
        for turn in range(5):
            branches.normal_()
            branches[:, 0] = 0.0
            branches[:, 1] = -0.0
            stream.normal_()
            graph.replay()
            total = branches[0, segment].float()
            for peer in range(1, 8):
                total += branches[peer, segment].float()
            _fused_norm_residual_triton_kernel[(h,)](
                total.to(bf),
                stream,
                expected,
                residual,
                scales,
                pooled,
                scales,
                None,
                view.pre_w,
                view.alpha,
                view.beta,
                1e-8,
                1e-5,
                0,  # split_stride: one branch
                8192,
                8192,
                False,
                True,
                True,
                False,
                True,
                False,
                False,
                0,
                True,
                num_warps=8,
                num_stages=1,
            )
            want = expected, residual, pooled, scales
            if rows in (32, 64, 128, 256):
                want += joint_router_pooler_topk_fp8(
                    pooled, scales, expected, packed, pool, *route_args
                )[:2]
            for got, ref in zip(result, want, strict=True):
                _equal_bytes(got, ref)
        torch.cuda.synchronize()
        dist.barrier()


def _check_next_projection(ops, rank, group, dev):
    """Check the residual, strided aux capture and all eight FP32 K segments."""
    from types import SimpleNamespace

    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.attention_front import Front
    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.bf16_verify import partials
    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.verify_shard import ShardTransfers

    front = Front(ops, rank, group, dev, (32, 64))
    transfer = ShardTransfers(rank, group, dev)
    torch.manual_seed(588)

    def rnd(*dims):
        return torch.randn(*dims, device=dev)

    layer = SimpleNamespace(
        pfw=rnd(8192).bfloat16(),
        npw=rnd(8192).bfloat16(),
        alpha2=rnd(8192),
        beta2=rnd(8192),
    )
    weight = rnd(2304, 8192).bfloat16()
    for step, m in enumerate((32, 64, 64, 64, 32, 64, 64, 64)):
        layer.layer_id = step
        shared = step in (2, 3, 6, 7)
        owned = slice(8 * rank, 8 * rank + 8) if shared else slice(None)
        data = rnd(2, m, 8192)
        xs, ws = rnd(m), rnd(8192)
        stream = rnd(m, 8192)
        aux = rnd(m, 3 * 8192).bfloat16()
        ref_aux = aux.clone()
        project = front.prepare(m, weight)
        shard_data = torch.empty_like(data[:, owned]).contiguous()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            hidden = ops.boundary(
                shard_data,
                xs[owned],
                ws,
                stream[owned],
                layer,
                final=False,
                aux=aux[owned, 8192:16384],
                send=transfer if shared else None,
                project=project,
            )
        for i in range(6):
            data.normal_()
            if i == 0:
                data[0].copy_(-data[1])
            stream.normal_()
            ref_stream = stream.clone()
            ref_hidden = ops.boundary(
                data, xs, ws, ref_stream, layer, final=False, aux=ref_aux[:, 8192:16384]
            ).clone()
            expected = partials(ref_hidden, weight)
            shard_data.copy_(data[:, owned])
            graph.replay()
            for got, want in (
                (hidden, ref_hidden),
                (stream[owned], ref_stream[owned]),
                (aux[owned], ref_aux[owned]),
                (project[2], expected),
            ):
                _equal_bytes(got, want)
            if shared:
                # This isolated replay has no next-layer O rendezvous.
                dist.barrier()
    torch.cuda.synchronize()
    dist.barrier()


def _check_fused_projection(ops, ar, rank, dev):
    """Exercise alternating stand-alone and overlapped 32-row calls."""
    from types import SimpleNamespace

    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.bf16_verify import partials

    torch.manual_seed(1819)

    def rnd(*dims):
        return torch.randn(*dims, device=dev)

    view = SimpleNamespace(
        pfw=rnd(8192).bfloat16(),
        npw=rnd(8192).bfloat16(),
        alpha2=rnd(8192),
        beta2=rnd(8192),
    )
    y = rnd(256, 4096).bfloat16() * (rank + 1)
    gamma = rnd(4096).bfloat16()
    scores = rnd(32, 8)
    ids = torch.arange(8, dtype=torch.int32, device=dev).repeat(32, 1)
    weight = rnd(8192, 4096).to(torch.float8_e4m3fn)
    ws = rnd(8192)
    qkv = rnd(2304, 8192).bfloat16()
    data = rnd(2, 32, 8192)
    out = rnd(8, 32, 2304)
    stream = rnd(32, 8192)
    aux = rnd(32, 3 * 8192).bfloat16()
    ref_aux = aux.clone()
    hidden = ops.hidden[:32]
    boundary = ops.boundary_args(
        data, ar.scales, ws, stream, view, hidden, aux[:, 8192:16384]
    )
    args = dict(local_start=rank * 32, unpool=(weight, data))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ar.run(y, gamma, scores, ids, **args, project=(boundary, qkv, out))
    for shift in (0, None, 248, None):
        if shift is None:
            ids.copy_(rnd(32, 256).topk(8).indices)
        else:
            ids[:] = torch.arange(shift, shift + 8, device=dev)
        stream.normal_()
        ref_stream = stream.clone()
        _, scale = ar.run(y, gamma, scores, ids, **args)
        ref = ops.boundary(
            data, scale, ws, ref_stream, view, final=False, aux=ref_aux[:, 8192:16384]
        ).clone()
        expected = partials(ref, qkv)
        graph.replay()
        for got, want in (
            (hidden, ref),
            (stream, ref_stream),
            (aux, ref_aux),
            (out, expected),
        ):
            _equal_bytes(got, want)


def _check_published_rows(ops, rank, group, dev):
    """The two BF16 send orders and split unpool preserve each row and aux slot."""
    from types import SimpleNamespace

    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.verify_shard import ShardTransfers

    tr = ShardTransfers(rank, group, dev)
    torch.manual_seed(1309)

    def rnd(*shape):
        return torch.randn(*shape, device=dev)

    layer = SimpleNamespace(
        pfw=rnd(8192).bfloat16(),
        npw=rnd(8192).bfloat16(),
        alpha2=rnd(8192),
        beta2=rnd(8192),
    )
    for i, rows in enumerate((128, 512, 192, 256, 384, 448, 320, 128, 512)):
        layer.layer_id = i
        h = rows // 8
        owner = slice(rank * h, (rank + 1) * h)
        hidden = rnd(rows, 8192)
        local = torch.empty_like(hidden[owner])
        control = rnd(rows, 5 * 8192).bfloat16()
        aux = control[owner].clone()
        src = rnd(2, rows, 8192) if h == 16 else rnd(rows, 8192).bfloat16()
        shard = src[:, owner] if h == 16 else src[owner]
        x = torch.empty(shard.shape, device=dev, dtype=shard.dtype)
        xs, ws = (rnd(rows), rnd(8192)) if h == 16 else (None, None)
        target = slice(8192, 16384)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            sent = ops.boundary(
                x,
                xs[owner] if xs is not None else None,
                ws,
                local,
                layer,
                final=False,
                aux=aux[:, target],
                send=tr,
            )
        for _ in range(6):
            hidden.normal_()
            local.copy_(hidden[owner])
            src.normal_()
            x.copy_(shard)
            result = ops.boundary(
                src, xs, ws, hidden, layer, final=False, aux=control[:, target]
            ).clone()
            graph.replay()
            _equal_bytes(sent, result)
            _equal_bytes(hidden[owner], local)
            _equal_bytes(aux, control[owner])
            # Meet all readers before reusing the same bank in this isolated graph.
            dist.barrier()


def _worker(rank, rendezvous):
    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.finalize_tp8_cols import (
        Tp8ColsFinalizeAR,
    )
    from sgl_amd_mono.muse_spark.gfx950.wide_ops import WideOps

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=8)
    try:
        group = dist.group.WORLD
        ar = Tp8ColsFinalizeAR(rank, 8, group, dev)
        rs = Tp8ColsFinalizeAR(rank, 8, group, dev, scatter=True)
        ops = WideOps(dev)
        _check_shard_transfers(ops, rank, group, dev)
        _check_route_broadcast(ops, rank, group, dev)
        _check_attention_exchange(ops, rank, group, dev)
        _check_next_projection(ops, rank, group, dev)
        _check_fused_projection(ops, ar, rank, dev)
        _check_published_rows(ops, rank, group, dev)
        _check_fused_unpool(ar, rank, dev)
        _check_fused_unpool(rs, rank, dev)
        for rows in (512, 64, 128, 192, 320, 256, 448, 384, 64, 512):
            torch.manual_seed(2191 + rows)
            part = slice(rank * (rows // 8), (rank + 1) * (rows // 8))
            y = torch.randn(rows * 8, 4096, dtype=torch.bfloat16, device=dev)
            y.mul_(rank + 1)
            gamma = torch.randn(4096, dtype=torch.bfloat16, device=dev)
            ids = torch.zeros(rows, 8, device=dev, dtype=torch.int32)
            scores = torch.rand(rows, 8, device=dev)

            def reduce(op):
                return op.run(y, gamma, scores, ids, local_start=rank * 32)

            # A capture warmup may fill gathered IDs with zeros and omit all
            # later collectives. A rank without experts must still participate.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                scores.add_(1 / 512)
                actual = reduce(rs)
            for mode in ("empty", "mixed", "one_rank"):
                if mode == "mixed":
                    ids.copy_(torch.rand(rows, 256, device=dev).topk(8).indices)
                elif mode == "one_rank":
                    ids[:] = torch.arange(248, 256, device=dev)
                for _ in range(11):
                    graph.replay()
                expected = reduce(ar)
                for got, want in zip(actual, expected):
                    _equal_bytes(got, want[part])

        torch.cuda.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()


pytestmark = pytest.mark.skipif(
    not (
        torch.version.hip
        and torch.cuda.device_count() >= 8
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    ),
    reason="Muse Spark sharded verify requires eight gfx950 GPUs",
)


def test_shard_replay(tmp_path):
    torch.multiprocessing.spawn(
        _worker, args=((tmp_path / "group").as_uri(),), nprocs=8, join=True
    )


def _stall_one_rank(rank, directory):
    from sgl_amd_mono.common.guard import deadline_ticks

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", init_method=(directory / "ipc").as_uri(), rank=rank, world_size=8
    )
    from sgl_amd_mono.muse_spark.gfx950.wide_kernels.finalize_tp8_cols import (
        Tp8ColsFinalizeAR,
    )

    ops = Tp8ColsFinalizeAR(rank, 8, dist.group.WORLD, device)
    # Only rank 1 can expire in the test window. A peer that misses the
    # failure flag would still be polling at the host cutoff.
    ops.deadline_ticks = deadline_ticks(2 if rank == 1 else 60)
    weight = torch.ones(4096, device=device, dtype=torch.bfloat16)
    scores = torch.ones(24, 8, device=device)
    ids = torch.arange(8, device=device, dtype=torch.int32).repeat(24, 1) * 32
    x = torch.ones(24 * 8, 4096, device=device, dtype=torch.bfloat16)

    def run():
        ops.run(x, weight, scores, ids, local_start=rank * 32)
        torch.cuda.synchronize()

    run()
    if rank == 1:
        # Advance one row to the next *empty* inbox. No extra branch or
        # fault injection switch is needed in the serving kernel.
        ops.slice_state[0] = 2
        torch.cuda.synchronize()
    (directory / f"ready{rank}").touch()
    dist.barrier()
    run()
    (directory / f"completed{rank}").touch()


def test_wide_timeout_stops_every_rank(tmp_path):
    # Do not use mp.spawn: it terminates all peers when one process dies.
    env = {**os.environ, "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"}
    workers = []
    try:
        for r in range(8):
            workers.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        str(r),
                        str(tmp_path),
                    ],
                    env=env,
                )
            )
        start = time.monotonic()
        while len(list(tmp_path.glob("ready*"))) < 8:
            assert all(w.poll() is None for w in workers), (
                "rank died before the clean launch"
            )
            assert time.monotonic() - start < 180, "peer setup timed out"
            time.sleep(0.1)
        deadline = time.monotonic() + 25
        for w in workers:
            assert w.wait(timeout=max(0, deadline - time.monotonic())) != 0
        assert not list(tmp_path.glob("completed*")), (
            "a rank returned from a failed launch"
        )
    finally:
        for w in workers:
            if w.poll() is None:
                w.kill()
            w.wait()


if __name__ == "__main__":
    _stall_one_rank(int(sys.argv[1]), Path(sys.argv[2]))
