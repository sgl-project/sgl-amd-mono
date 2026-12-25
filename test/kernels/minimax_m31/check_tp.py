# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1's FFN launch across TP ranks on the peers (torchrun, TP 4 or 8): each
rank's attention rows, o_proj and experts its own (``make_weights`` at the rank's
widths), the post-attention norm, router and routing bias rank 0's on every rank.

From each rank's receive half it reads what every rank pushed, under this launch's
tags, and checks both all-reduces to the bit: the residual is bf16(bf16(the ranks'
o_proj partials summed in rank order) + residual) and the output bf16(the ranks' MoE
partials summed in rank order), the same on every rank. Each rank's own partials are
checked against native (o_proj: AITER's per-token FP8 quant on the rowwise-FP8 weight)
and torch (its routed experts on their real values plus the shared expert, on the
launch's XN). Every width runs twice (both parity halves), the second time with its
last row padding (a negative slot), whose MoE output must be zero.

    torchrun --nproc-per-node 8 test/kernels/minimax_m31/check_tp.py
    torchrun --nproc-per-node 8 test/kernels/minimax_m31/check_tp.py --stored 384
    torchrun --nproc-per-node 4 test/kernels/minimax_m31/check_tp.py

``--stored``: a TP8 rank's routed experts as SGLang stores them, 512 wide (its default)
or 384 (``SGLANG_AITER_K3_OPT``); ``--pad``: what fills the padding.
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_minimax_m31_ffn as t  # noqa: E402

from sgl_amd_mono.common import guard  # noqa: E402
from sgl_amd_mono.minimax_m31 import ffn  # noqa: E402

H = ffn.HIDDEN


def received(peer, tp, s, ep):
    """Launch ``ep``'s receive half (its parity's) on this rank, rows ``.. s``: every
    rank's o_proj partial and MoE partial [tp, s, H] and their pairs' tags."""
    half = ffn.peer_half_bytes(tp)
    buf = peer.bytes[(ep & 1) * half : ((ep & 1) + 1) * half]
    n = tp * ffn.MAX_TOKENS * ffn.TRIPLES
    tri = buf[: n * 8].view(torch.int64).view(tp, ffn.MAX_TOKENS, ffn.TRIPLES)[:, :s]
    bits = torch.stack([(tri >> (16 * k)) & 0xFFFF for k in range(3)], -1)
    parts = bits.to(torch.int16).view(torch.bfloat16).view(tp, s, H)
    pairs = buf[n * 8 :].view(torch.int32).view(tp, ffn.MAX_TOKENS, H // 2, 2)[:, :s]
    moe = pairs[..., 0].contiguous().view(torch.bfloat16).view(tp, s, H)
    return parts, (tri >> 48) & 0xFFFF, moe, pairs[..., 1]


def in_rank_order(values):
    """The f32 sum of bf16 ``values`` [tp, ...] in rank order, as the launch adds."""
    acc = values[0].float()
    for v in values[1:]:
        acc = acc + v.float()
    return acc


def gathered(x):
    out = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(out, x.contiguous())
    return out


def close(name, got, want, cos_min, rel_max, fails):
    cos, rel = t._metrics(got, want)
    if not (cos > cos_min and rel < rel_max):
        fails.append(f"{name}: cos {cos:.7f} rel {rel:.3g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="1,3,8,16")
    ap.add_argument("--stored", type=int, default=512, choices=(384, 512))
    ap.add_argument("--pad", choices=("zero", "garbage"), default="garbage")
    args = ap.parse_args()
    rank, tp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    cpu = dist.new_group(backend="gloo")
    from sgl_amd_mono.common.peer import PeerBuffer
    from sgl_amd_mono.minimax_m31.runner import FfnRunner

    dims = ffn.rank_dims(tp, args.stored if tp == 8 else None)
    widths = tuple(int(x) for x in args.widths.split(","))
    w = t.make_weights(dims, args.pad, seed=100 + rank)
    for name in ("post_norm", "router", "router_bias"):
        dist.broadcast(getattr(w, name), 0)
    peer = PeerBuffer(ffn.peer_bytes(tp), cpu, rank, tp, dev)
    peer.bytes.zero_()
    runner = FfnRunner(tp, rank, peer.local, peer.addresses, dev, widths, dims=dims)
    runner.warm(w, torch.cuda.get_device_properties(dev).multi_processor_count)
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        print(f"TP{tp} {dims} pad {args.pad}", flush=True)

    fails = []
    runs = [(s, padded) for s in widths for padded in (False, True)[: 1 + (s > 1)]]
    for s, padded in runs:
        run = f"S={s}{' pad row' if padded else ''}"
        g = torch.Generator(device=dev).manual_seed(7 + s + 1000 * rank)
        attn = torch.randn(s, dims.attn_k, device=dev, generator=g).mul(3).bfloat16()
        g = torch.Generator(device=dev).manual_seed(3 + s)  # replicated
        residual = torch.randn(s, H, device=dev, generator=g).mul(4).bfloat16()
        slots = torch.arange(s, dtype=torch.int64, device=dev)
        if padded:
            slots[-1] = -1
        live = slots >= 0
        ep = int(runner.epoch[0].item())
        out, res_out = runner(attn, residual, w, slots)
        torch.cuda.synchronize()
        err = runner.epoch[list(guard.ERROR_WORDS)].tolist()
        if any(err):
            fails.append(f"{run}: error words {err}")
            break
        parts, tags16, moe, tags = received(peer, tp, s, ep)
        if not (tags16 == ffn.tag16_of(ep)).all() or not (tags == ep + 1).all():
            fails.append(f"{run}: a received pair is not launch {ep}'s")
        # both all-reduces, to the bit
        reduced = in_rank_order(parts).bfloat16()
        want_res = (reduced.float() + residual.float()).bfloat16()
        if not torch.equal(res_out[live], want_res[live]):
            fails.append(f"{run}: residual is not the rank-order all-reduce")
        if not torch.equal(out, in_rank_order(moe).bfloat16()):
            fails.append(f"{run}: output is not the rank-order all-reduce")
        if padded and out[~live].any():
            fails.append(f"{run}: a padding row's MoE output is not zero")
        st = t._scratch_state(runner, s)
        for name, x in (("out", out), ("res_out", res_out), ("xn", st.x)):
            x = x if name == "out" else x[live]
            if not all(torch.equal(x, o) for o in gathered(x)):
                fails.append(f"{run}: ranks' {name} differ")
        # this rank's partials
        want_part = t._native_oproj(attn, w)
        close(f"{run} o_proj", parts[rank][live], want_part[live], 0.99999, 2e-3, fails)
        want_x, _ = t._native_norm(reduced, residual, w.post_norm)
        close(f"{run} xn", st.x[live], want_x[live], 0.99999, 4e-3, fails)
        x, ids, wts = st.x[live], st.ids[live], st.wts[live]
        want = t._torch_experts(x, w, ids, wts) + t._native_shared(x, w.shared)
        close(f"{run} moe", moe[rank][live], want, 0.9999, 1e-2, fails)
        if padded and moe[rank][~live].any():
            fails.append(f"{run}: this rank pushed a padding row's MoE")
        if rank == 0:
            print(f"{run}: done", flush=True)

    peer.close()
    if fails:
        print(f"rank {rank} FAILED: {fails}", flush=True)
    bad = torch.tensor([int(bool(fails))], device=dev)
    dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    if rank == 0:
        print("ALL PASS" if not bad.item() else "FAILED", flush=True)
    dist.destroy_process_group()
    sys.exit(int(bad.item()))


if __name__ == "__main__":
    main()
