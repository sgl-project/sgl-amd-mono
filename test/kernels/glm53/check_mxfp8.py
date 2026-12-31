"""The MXFP8 experts of the GLM layer launch against the AITER op SGLang runs for them,
under torchrun (TP 4 or 8):

    torchrun --nproc-per-node 8 test/kernels/glm53/check_mxfp8.py --kind shared

At each of ``--rows``, one launch of ``--kind`` on random FP8 attention and random MXFP8
experts as SGLang holds them (``check_layer._mxfp8``). On the launch's own FFN input
(``xqd``, its MXFP8 values) and routing (``sel``, ``prob``), every rank's part summed:
``fused_moe`` per_1x32, and an f32 MoE whose mid is quantized to MXFP8 as the launch does.
The launch's MoE output is its output minus its residual ``a``; ``a`` plus the op's, rounded
to bf16, is the floor a bf16 output shows. Exits 1 past ``--rel``. ``--glm54``: the builds
GLM-5.4's spec serves each width with. ``--fault``: the f32 MoE reads each 32's scale from
the next 32; exits 1 unless every check sees it."""

import argparse
import json
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_layer as cl  # noqa: E402

from sgl_amd_mono.glm53.check import (  # noqa: E402
    _pairs_f32,
    _pairs_raw_f32,
    _rel,
    ffn_input,
)
from sgl_amd_mono.glm53.gfx950.config import HIDDEN, MOE_SLOTS  # noqa: E402


def quant(x: torch.Tensor) -> torch.Tensor:
    """MXFP8 of f32 ``x`` [..., k], dequantized: a 32's E8M0 is amax / 448 rounded up to a
    power of two, its values E4M3, saturating."""
    b = x.float().reshape(*x.shape[:-1], -1, 32)
    amax = b.abs().amax(-1, keepdim=True) / 448.0
    scale = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(2.0**-126))))
    q = (b / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * scale).reshape(x.shape)


def mx8_f32(w: torch.Tensor, s: torch.Tensor, shift: int = 0) -> torch.Tensor:
    """f32 of row-major E4M3 [rows, K] with E8M0 codes [rows, K / 32]."""
    s = s.roll(shift, -1)
    return w.float() * torch.exp2(s.float() - 127).repeat_interleave(32, -1)


def f32_moe(x, ids, weights, raw, shift: int) -> torch.Tensor:
    """This rank's part of the MoE in f32 on the activations ``x`` and ``quant``'s mid."""
    w_ug, s_ug, w_dn, s_dn = raw
    inter = w_ug.shape[1] // 2
    out = torch.zeros(x.shape[0], HIDDEN, device=x.device)
    for e in ids.unique().tolist():
        ug, dn = mx8_f32(w_ug[e], s_ug[e], shift), mx8_f32(w_dn[e], s_dn[e], shift)
        for s, j in (ids == e).nonzero().tolist():
            gu = ug @ x[s]
            mid = torch.nn.functional.silu(gu[:inter]) * gu[inter:]
            out[s] += weights[s, j] * (dn @ quant(mid))
    return out


def aiter_moe(x, ids, weights, w) -> torch.Tensor:
    """This rank's part of the MoE as SGLang's MXFP8 MoE calls AITER."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl.moe_common import GateMode

    return fused_moe(
        x.bfloat16(),
        w.w_ug,
        w.w_dn,
        weights.float(),
        ids.int(),
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x32,
        w1_scale=w.s_ug.view(torch.float8_e8m0fnu),
        w2_scale=w.s_dn.view(torch.float8_e8m0fnu),
        gate_mode=GateMode.INTERLEAVE.value,
    ).float()


def check(args, S: int, rowset: str, rank: int, tp: int, group, device) -> bool:
    """One launch at width S against the op and the f32 MoE; rank 0 prints them."""
    positions, requests = cl.rows_of(S, rowset)
    if args.glm54:
        from sgl_amd_mono.glm54 import spec

        args.build = {"rope_rows": True, **spec.moe_options(S, tp)}
    model = cl.Model(
        [args.kind], positions, requests, rank, tp, group, device, args, stop=True
    )
    out = model.step()
    torch.cuda.synchronize()
    rt = model.runtimes[args.kind]
    a = ffn_input(rt, S).float()
    x = _pairs_raw_f32(rt, "xqd", S * HIDDEN).view(S, HIDDEN).clone()
    ids = _pairs_f32(rt, "sel", S * MOE_SLOTS).view(torch.int32).view(S, -1).clone()
    weights = _pairs_f32(rt, "prob", S * MOE_SLOTS).view(S, MOE_SLOTS).clone()
    raw = model.weights[0].keep[-4:]
    ref = aiter_moe(x, ids, weights, model.weights[0])
    parts = torch.stack([ref, f32_moe(x, ids, weights, raw, int(args.fault))]).cpu()
    dist.all_reduce(parts, group=group)
    ref, f32 = parts[0], parts[1]
    ok = model.errors() == 0
    if rank == 0:
        mine = out.float().cpu() - a.cpu()
        floor = (a.cpu() + f32).bfloat16().float() - a.cpu()
        rel, to_f32 = _rel(mine, ref), _rel(mine, f32)
        print(
            f"MXFP8 kind={args.kind} rows={S}{rowset} {args.build}: launch vs f32 "
            f"{to_f32:.3e}, vs op {rel:.3e}; op vs f32 {_rel(ref, f32):.3e}; bf16 floor "
            f"{_rel(floor, f32):.3e}; experts used {ids.unique().numel()}; clean={ok}",
            flush=True,
        )
        ok = ok and (max(rel, to_f32) <= args.rel) != args.fault
    model.close()
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="2,4,8", help="comma-separated widths")
    ap.add_argument("--rowsets", default="p0", help="comma-separated: p0, p1, v4")
    ap.add_argument("--kind", choices=("shared", "index", "loop"), default="shared")
    ap.add_argument("--kv", choices=("bf16", "fp8"), default="fp8")
    ap.add_argument("--deadline", type=float, default=60.0)
    ap.add_argument("--rel", type=float, default=0.01, help="largest rel to either")
    ap.add_argument("--build", type=json.loads, default={}, help="Glm53Build's options")
    ap.add_argument("--glm54", action="store_true", help="GLM-5.4's served builds")
    ap.add_argument("--fault", action="store_true", help="plant a wrong scale")
    args = ap.parse_args()
    args.mxfp8 = True
    rank, tp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("gloo")
    group = dist.new_group(backend="gloo")
    ok = all(
        [
            check(args, S, rowset, rank, tp, group, device)
            for S in map(int, args.rows.split(","))
            for rowset in args.rowsets.split(",")
        ]
    )
    verdict = [ok]
    dist.broadcast_object_list(verdict, src=0, group=group)
    dist.destroy_process_group()
    return 0 if verdict[0] else 1


if __name__ == "__main__":
    sys.exit(main())
