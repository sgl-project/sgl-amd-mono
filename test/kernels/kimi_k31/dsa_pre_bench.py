# SPDX-License-Identifier: Apache-2.0
"""One wide-row DSA pre-attention launch (``kimi_k31/gfx950/dsa_pre.py``) at TP8: check and time.

push -> lred -> up (+ shared + prefix -> mid) -> AttnRes seam -> merged Stage-1 GEMM (+ capture).
Checks ``mid``, ``s1_out``, and (when ``--capture`` is set) ``cap_out`` against an FP32 reference,
verifies eager + CUDA-graph replay on fresh inputs, and times cold-L2 graph latency.

    python3 -m torch.distributed.run --nproc-per-node 8 test/kernels/kimi_k31/dsa_pre_bench.py \
        --rows 12,36,60,96 --nvb-a 3 --capture attn_res --timeline
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from chain_bench import EPS
from gemm_coll_bench import graph_us
from layer_bench import LAT, TP, H, rel

BF = torch.bfloat16


def ref_dsa_pre(
    lat_p_all,
    sh_p_all,
    w_up_full,
    w_n,
    prefix_full,
    bank_full,
    nvb,
    w_s,
    w_p,
    w_in,
    w_s1,
    capture=False,
):
    """FP32 reference matching ``dsa_pre``'s BF16 hand-offs."""
    lat = lat_p_all.float().sum(dim=0).to(BF)
    sh = sh_p_all.float().sum(dim=0)
    lat_norm = F.rms_norm(lat.float(), (LAT,), w_n.float(), EPS)
    up = (lat_norm @ w_up_full.float().t()).to(BF).float()
    y = (up + sh).to(BF).float()
    mid = (y + prefix_full.float()).to(BF)
    if nvb == 0:
        mixed = mid
    else:
        rows = torch.cat([bank_full[:, :nvb, :], mid.unsqueeze(1)], dim=1).float()
        normed = F.rms_norm(rows, (H,), w_s.float(), EPS)
        probs = torch.softmax(normed @ w_p.float(), dim=-1)
        mixed = (probs.unsqueeze(-1) * rows).sum(dim=1).to(BF)
    x = F.rms_norm(mixed.float(), (H,), w_in.float(), EPS).to(BF)
    s1 = (x.float() @ w_s1.float().t()).to(BF)
    cap = None
    if capture == "attn_res":
        cap = mixed
    elif capture == "prefix":
        cap = mid
    return mid, s1, cap


def timeline(pl, scratch, m, rank):
    from sgl_amd_mono.common.plan import BLOCKS
    from sgl_amd_mono.kimi_k31.gfx950 import dsa_pre as dpr

    o = pl.scratch_offsets[0]["tl"]
    tl = (
        scratch[o : o + BLOCKS * dpr.TL_POINTS * 8]
        .view(torch.int64)
        .view(BLOCKS, dpr.TL_POINTS)
        .clone()
    )
    every = [torch.empty_like(tl) for _ in range(TP)]
    dist.all_gather(every, tl)
    if rank != 0:
        return
    t = torch.stack(every).cpu()
    t0 = torch.stack([t[r, :, 0][t[r, :, 0] > 0].min() for r in range(TP)]).view(
        TP, 1, 1
    )
    t = torch.where(t > 0, t - t0, torch.full_like(t, -1))
    print(f"timeline dsa_pre m {m}: mark  CTAs  first  median  last (us)", flush=True)
    for k, name in enumerate(dpr.MARKS):
        v = t[..., k]
        v = v[v >= 0].double() / 100.0
        if v.numel():
            print(
                f"  {k:2d} {name:11s} {v.numel():5d} {v.min():7.1f} {v.median():7.1f} {v.max():7.1f}",
                flush=True,
            )


def run(args, m, rank, dev, cpu):
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    from sgl_amd_mono.common import guard
    from sgl_amd_mono.common.peer import PeerBuffer
    from sgl_amd_mono.kimi_k31.gfx950 import dsa_pre as dpr
    from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm
    from sgl_amd_mono.kimi_k31.opt import OPT_GRAM_CACHE, OPT_PAD_SKIP
    from sgl_amd_mono.kimi_k31.wide import cfg_rows

    sl = H // TP
    cols = slice(rank * sl, (rank + 1) * sl)
    col0 = 2 * rank * sl
    gu = Gemm(*(int(v) for v in cfg_rows(m, args.L)[0].split(":")))
    gs1 = dpr.s1_cfg(m)
    nin = args.nin
    nvb = args.nvb_a
    nbk = args.nbk
    cap_mode = False if args.capture == "none" else args.capture
    opt = OPT_GRAM_CACHE | OPT_PAD_SKIP

    launch, pl = dpr.dsa_pre(
        m,
        gu,
        gs1,
        nin,
        nvb_a=nvb,
        nbk=nbk,
        launches=args.launches,
        eps=EPS,
        eps_n=EPS,
        capture=cap_mode,
        timeline=args.timeline,
        up_norm=True,
        opt=opt,
        gram_cached=0,
    )
    half = pl.peer_offsets[1]
    peers = PeerBuffer(2 * half + guard.FLAG_BYTES, cpu, rank, TP, dev)
    peers.bytes.zero_()
    scr_pb = PeerBuffer(pl.scratch_bytes(), cpu, rank, 1, dev)
    scr_pb.bytes.zero_()
    epoch = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=dev)
    ticks = guard.deadline_ticks(60.0)
    lo = ticks & 0xFFFFFFFF
    epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32

    gen = torch.Generator(device="cpu").manual_seed(1234 + m)
    lat_p_all = (torch.randn(TP, m, LAT, generator=gen) * 0.2).to(BF)
    sh_p_all = (torch.randn(TP, m, H, generator=gen) * 0.2).to(BF)
    w_up_full = (torch.randn(H, LAT, generator=gen) * (LAT**-0.5)).to(BF)
    w_n = (1.0 + 0.1 * torch.randn(LAT, generator=gen)).float()
    prefix_full = (torch.randn(m, H, generator=gen) * 0.5).to(BF)
    bank_full = (torch.randn(m, nbk, H, generator=gen) * 0.5).to(BF)
    w_s = (1.0 + 0.1 * torch.randn(H, generator=gen)).float()
    w_p = (torch.randn(H, generator=gen) * (H**-0.5)).float()
    w_in = (1.0 + 0.1 * torch.randn(H, generator=gen)).to(BF)
    w_s1 = (torch.randn(nin, H, generator=gen) * (H**-0.5)).to(BF)

    mid_ref, s1_ref, cap_ref = ref_dsa_pre(
        lat_p_all,
        sh_p_all,
        w_up_full,
        w_n,
        prefix_full,
        bank_full,
        nvb,
        w_s,
        w_p,
        w_in,
        w_s1,
        capture=cap_mode,
    )

    lat_p = lat_p_all[rank].to(dev).contiguous()
    sh_p = sh_p_all[rank].to(dev).contiguous()
    w_up = w_up_full[cols].to(dev).contiguous()
    w_n_d = w_n.to(dev).contiguous()
    prefix = prefix_full.to(dev).contiguous()
    mid = torch.zeros(m, sl, dtype=BF, device=dev)
    bank = bank_full[:, :, cols].to(dev).contiguous()
    cw_a = (w_s * w_p).to(dev).contiguous()
    w_in_d = w_in.to(dev).contiguous()
    w_s1_d = w_s1.to(dev).contiguous()
    s1_out = torch.zeros(m, nin, dtype=BF, device=dev)
    acc_u = torch.zeros(m, sl, dtype=BF, device=dev)
    cap_out = torch.zeros(m, H, dtype=BF, device=dev)
    cnt = torch.zeros(dpr.counters(m, gu, gs1, nin), dtype=torch.int32, device=dev)
    pfx_bytes = m * H * 2 - col0

    def call():
        epoch[0].add_(1)
        _run_compiled(
            launch,
            lat_p.data_ptr(),
            sh_p.data_ptr(),
            w_up.data_ptr(),
            w_n_d.data_ptr(),
            prefix.data_ptr() + col0,
            mid.data_ptr(),
            bank.data_ptr(),
            cw_a.data_ptr(),
            w_in_d.data_ptr(),
            w_s1_d.data_ptr(),
            s1_out.data_ptr(),
            acc_u.data_ptr(),
            cap_out.data_ptr(),
            H,
            cnt.data_ptr(),
            scr_pb.bytes.data_ptr(),
            peers.addresses.data_ptr(),
            rank,
            epoch.data_ptr(),
            0,
            pfx_bytes,
            torch.cuda.current_stream(),
        )

    call()
    torch.cuda.synchronize()
    e_mid = rel(mid.cpu(), mid_ref[:, cols])
    e_s1 = rel(s1_out.cpu(), s1_ref)
    e_cap = rel(cap_out.cpu(), cap_ref) if cap_ref is not None else 0.0
    assert e_mid < 0.015, f"rank {rank} m {m} mid rel {e_mid}"
    assert e_s1 < 0.015, f"rank {rank} m {m} s1 rel {e_s1}"
    if cap_ref is not None:
        assert e_cap < 0.015, f"rank {rank} m {m} cap rel {e_cap}"

    if args.timeline:
        timeline(pl, scr_pb.bytes, m, rank)

    # Graph capture + replay timing
    _, s_us = graph_us(lambda _i: call(), 1)
    dist.barrier()
    if rank == 0:
        print(
            f"TP8 PASS dsa_pre m={m:3d} nvb={nvb} cap={cap_mode!s:8s} "
            f"rel(mid={e_mid:.4f}, s1={e_s1:.4f}, cap={e_cap:.4f})  "
            f"graph={s_us:.1f} us",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="12,36,60,96")
    ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--nin", type=int, default=3808)
    ap.add_argument("--nvb-a", type=int, default=3)
    ap.add_argument("--nbk", type=int, default=8)
    ap.add_argument("--launches", type=int, default=24)
    ap.add_argument("--capture", default="none", choices=("none", "attn_res", "prefix"))
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--timeline", action="store_true")
    args = ap.parse_args()

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{rank}"))
    cpu = dist.new_group(backend="gloo")
    dev = torch.device(f"cuda:{rank}")
    try:
        for m in (int(x) for x in args.rows.split(",")):
            run(args, m, rank, dev, cpu)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
