# SPDX-License-Identifier: Apache-2.0
"""The shared expert as the sum of two MXFP4 tensors (``Glm53Build.shared_terms = 2``) on
random weights under torchrun (TP 4 or 8):
``torchrun --nproc-per-node 4 test/kernels/glm53/check_terms.py --rows 4,8,12``.

Against the launch that reads the whole shared expert as one tensor, on the same input:

1. a second term of zeros gives the same output rows, bitwise;
2. the shared expert split over the terms (even K columns in one, odd in the other, the
   same scales) gives them up to the order of the sums: rel <= SPLIT_BOUND;
3. faults must exceed that bound 10 times: the second term's up/gate rows zeroed, its down
   rows zeroed, both terms the whole expert."""

import argparse
import os
import sys

import msgspec
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_layer as cl  # noqa: E402
from check_loop import agree, cl_errors, rel, run  # noqa: E402

from sgl_amd_mono.glm53.gfx950 import runner  # noqa: E402

E = cl.N_EXPERTS
SPLIT_BOUND = 2e-3


def check(rows: int, name: str, positions, requests, args, at) -> bool:
    rank, tp, group, device = at
    model = cl.Model(["shared"], positions, requests, rank, tp, group, device, args)
    w = model.weights[0]
    live = torch.tensor([p is not None for p in positions], device=device)
    want = run(model, 0, model.h, model.step_tables)
    key = msgspec.structs.replace(model.runtimes["shared"].key, shared_terms=2)
    rt = runner.Glm53Runtime(key, rank, group, device)
    rt.set_deadline(args.deadline)

    def launch(ug, dn):
        """The two-term launch on (first, second) up/gate and down bytes."""
        two = msgspec.structs.replace(
            w,
            w_ug=torch.cat((w.w_ug[:E], ug[0][None], ug[1][None])),
            s_ug=torch.cat((w.s_ug, w.s_ug[E:])),
            w_dn=torch.cat((w.w_dn[:E], dn[0][None], dn[1][None])),
            s_dn=torch.cat((w.s_dn, w.s_dn[E:])),
        )
        model.step_tables.topk.copy_(model.topk0)
        out = runner.Glm53LayerOp(rt, two, 0).launch(
            model.h, model.caches[0], model.cos, model.sin, model.step_tables
        )
        rt.advance_step()
        torch.cuda.synchronize()
        return out.clone()

    ug, dn = w.w_ug[E], w.w_dn[E]  # two values a byte, the lower K in the low nibble
    even, odd, none = (lambda t: t & 0x0F), (lambda t: t & 0xF0), torch.zeros_like
    zero = launch((ug, none(ug)), (dn, none(dn)))
    split = launch((even(ug), odd(ug)), (even(dn), odd(dn)))
    faults = {
        "no second up/gate": launch((even(ug), none(ug)), (even(dn), odd(dn))),
        "no second down": launch((even(ug), odd(ug)), (even(dn), none(dn))),
        "twice the expert": launch((ug, ug), (dn, dn)),
    }
    # the update alone, or the residual hides the difference
    h = model.h.float()
    err = {k: rel(v.float() - h, want.float() - h, live) for k, v in faults.items()}
    split_err = rel(split.float() - h, want.float() - h, live)
    equal = torch.equal(zero[live], want[live])
    clean = model.errors() == 0 and all(int(rt.epoch[i]) == 0 for i in cl_errors())
    ok = equal and clean and split_err <= SPLIT_BOUND
    ok = ok and all(v > 10 * SPLIT_BOUND for v in err.values())
    if rank == 0:
        f = {k: round(v, 4) for k, v in err.items()}
        print(
            f"TERMS rows={rows} {name} ok={ok} zero_equal={equal} "
            f"split={split_err:.2e} clean={clean} faults={f}",
            flush=True,
        )
    rt.close()
    model.close()
    return agree(ok, group)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="4,8,12")
    ap.add_argument("--kv", choices=("bf16", "fp8"), default="fp8")
    ap.add_argument("--deadline", type=float, default=60.0)
    args = ap.parse_args()
    args.mxfp4 = args.native_fp4 = True
    rank, tp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("gloo")
    group = dist.new_group(backend="gloo")
    at, ok = (rank, tp, group, device), True
    for rows in map(int, args.rows.split(",")):
        full = [8447 + s % 4 for s in range(rows)]
        ok &= check(rows, "full", full, [s // 4 for s in range(rows)], args, at)
        pads = ([8447, None, 300, None] * 3)[:rows]
        ok &= check(rows, "padded", pads, list(range(rows)), args, at)
    if rank == 0:
        print(f"CHECK_TERMS {'pass' if ok else 'FAIL'}", flush=True)
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
