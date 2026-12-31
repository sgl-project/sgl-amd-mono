# SPDX-License-Identifier: Apache-2.0
"""Four rows that read an expert's weights once (``Glm53Build.share_reads``) against the
launch that reads them a row, on random weights under torchrun (TP 4 or 8):
``torchrun --nproc-per-node 4 test/kernels/glm53/check_share.py``.

For rows that share no, some and all of their experts, and with pad rows: the same output
rows and routing, bitwise with the shared expert as one tensor and up to the order of its
sums (rel <= SPLIT_BOUND) with two. A used expert's up/gate or down bytes zeroed must
differ by 10 times that bound."""

import argparse
import os
import sys

import msgspec
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_layer as cl  # noqa: E402
from check_loop import agree, cl_errors, rel  # noqa: E402

from sgl_amd_mono.glm53.gfx950 import runner  # noqa: E402

ROWS = 4
SPLIT_BOUND = 2e-3


def check(kind, name, positions, similar, terms, args, at) -> bool:
    rank, tp, group, device = at
    args.shared_terms = terms
    model = cl.Model(
        [kind], positions, [0] * ROWS, rank, tp, group, device, args, similar=similar
    )
    w, tables = (
        model.weights[0],
        model.loop_tables if kind == "loop" else model.step_tables,
    )
    live = torch.tensor([p is not None for p in positions], device=device)
    rts = {"rows": model.runtimes[kind]}
    key = msgspec.structs.replace(rts["rows"].key, share_reads=True)
    rts["shared"] = runner.Glm53Runtime(key, rank, group, device)
    rts["shared"].set_deadline(args.deadline)
    c = model.caches[0]
    fresh = [t.clone() for t in (c.kv, c.idx) if t is not None]

    def launch(arm, weights=w):
        for t, f in zip([t for t in (c.kv, c.idx) if t is not None], fresh):
            t.copy_(f)
        model.step_tables.topk.copy_(model.topk0)
        rt = rts[arm]
        out = runner.Glm53LayerOp(rt, weights, 0).launch(
            model.h, c, model.cos, model.sin, tables
        )
        rt.advance_step()
        torch.cuda.synchronize()
        n = ROWS * 9 * 8
        sel, prob = (
            rt.scratch[rt.sc[k] : rt.sc[k] + n].view(torch.int32)[::2].clone()
            for k in ("sel", "prob")
        )
        return out.clone(), sel, prob

    want, sel, prob = launch("rows")
    got, sel2, prob2 = launch("shared")
    h = model.h.float()

    def off(out):  # of the update: the residual would hide a difference
        return rel(out.float() - h, want.float() - h, live)

    routing = torch.equal(sel, sel2) and torch.equal(prob, prob2)
    err = off(got)
    same = torch.equal(got[live], want[live]) if terms == 1 else err <= SPLIT_BOUND
    distinct = int(sel.view(ROWS, 9)[:, 1:].unique().numel())
    used = int(sel.view(ROWS, 9)[0, 3])  # one of row 0's experts
    faults = {}
    for field in ("w_ug", "w_dn"):
        t = getattr(w, field).clone()
        t[used] = 0
        faults[field] = off(
            launch("shared", msgspec.structs.replace(w, **{field: t}))[0]
        )
        del t
    clean = model.errors() == 0
    clean = clean and all(int(rts["shared"].epoch[i]) == 0 for i in cl_errors())
    ok = (
        routing
        and same
        and clean
        and all(v > 10 * SPLIT_BOUND for v in faults.values())
    )
    if rank == 0:
        f = {k: round(v, 4) for k, v in faults.items()}
        print(
            f"SHARE kind={kind} {name} terms={terms} ok={ok} distinct={distinct} "
            f"routing_equal={routing} rel={err:.2e} clean={clean} faults={f}",
            flush=True,
        )
    rts["shared"].close()
    model.close()
    return agree(ok, group)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", choices=("bf16", "fp8"), default="fp8")
    ap.add_argument("--deadline", type=float, default=20.0)
    args = ap.parse_args()
    args.mxfp4 = args.native_fp4 = True
    rank, tp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("gloo")
    group = dist.new_group(backend="gloo")
    at, ok = (rank, tp, group, device), True
    full = [8447 + s for s in range(ROWS)]
    for kind in ("shared", "loop", "index"):
        for name, positions, similar in (
            ("no shared experts", full, 0.0),
            ("some", full, 0.3),
            ("all", full, 1e-6),
            ("padded", [8447, None, 300, None], 0.3),
        ):
            for terms in (1, 2):
                ok &= check(kind, name, positions, similar, terms, args, at)
    if rank == 0:
        print(f"CHECK_SHARE {'pass' if ok else 'FAIL'}", flush=True)
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
