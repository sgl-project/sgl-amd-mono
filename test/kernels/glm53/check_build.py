# SPDX-License-Identifier: Apache-2.0
"""Builds with further ``Glm53Build`` options against the build without them, on the same
random weights, with the rows' own rotary factors (``rope_rows``, as GLM-5.4 serves them),
under torchrun (TP 4 or 8): ``torchrun --nproc-per-node 4
test/kernels/glm53/check_build.py --options lean --options lean,l2_handoff,predict=5``.

1. Bitwise: over ``--steps`` steps of two layers, each from other input rows, the output
   rows and every cache row a step writes are the same, for verify rows of several
   requests, for single rows at mixed positions with a pad row, and for rows that route
   alike (fewer experts than ``predict`` names) before and after ones that do not.
2. Fault: the two layers' caches exchanged must fail check 1 on every option set.
3. ``--time``: microseconds a layer of a graph of each build, in turn, served builds."""

import argparse
import os
import statistics
import sys

import msgspec
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_layer as cl  # noqa: E402
from time_layers import serving_rows  # noqa: E402

from sgl_amd_mono.common import guard  # noqa: E402
from sgl_amd_mono.glm53.gfx950 import layout, runner  # noqa: E402


def agree(ok: bool, group) -> bool:
    got = [None] * dist.get_world_size(group)
    dist.all_gather_object(got, bool(ok), group=group)
    return all(got)


def build_options(text: str) -> dict:
    """``name`` (True) and ``name=number`` items, comma-separated, as Glm53Build fields."""
    items = (item.partition("=") for item in text.split(",") if item)
    return {name: int(value) if value else True for name, _, value in items}


class Arms:
    """The same layers in the build without options ("") and in each option set's."""

    def __init__(self, kind, at, n, similar, args, rank, tp, group, device, stop):
        self.kind, self.device = kind, device
        # GLM-5.4's launches: MXFP4 or MXFP8 experts, the dense MLPs as block FP8
        args.mxfp4 = args.native_fp4 = kind != "dense" and not args.mxfp8
        args.build = {"rope_rows": True}
        self.model = m = cl.Model(
            [kind] * n,
            *at,
            rank,
            tp,
            group,
            device,
            args,
            raw=False,
            stop=stop,
            similar=similar,
        )
        key = m.runtimes[kind].key
        self.rts = {"": m.runtimes[kind]}
        for o in dict.fromkeys(o for o in [args.against, *args.options] if o):
            rt = runner.Glm53Runtime(
                msgspec.structs.replace(key, **build_options(o)),
                rank,
                group,
                device,
            )
            rt.set_deadline(args.deadline)
            self.rts[o] = rt
        self.ops = {
            o: [runner.Glm53LayerOp(rt, w, i) for i, w in enumerate(m.weights)]
            for o, rt in self.rts.items()
        }
        self.tables = m.loop_tables if kind == "loop" else m.step_tables

    def step(self, option, h, caches=None):
        m = self.model
        m.step_tables.topk.copy_(m.topk0)
        for op, cache in zip(self.ops[option], caches or m.caches, strict=True):
            h = op.launch(h, cache, *m.rotary, self.tables)
        self.rts[option].advance_step()
        return h

    def clean(self) -> bool:
        return self.model.errors() == 0 and all(
            int(rt.epoch[i]) == 0 for rt in self.rts.values() for i in guard.ERROR_WORDS
        )

    def close(self):
        for o, rt in self.rts.items():
            if o:
                rt.close()
        self.model.close()


def bitwise(kind, name, at, similar, args, *where) -> bool:
    arms = Arms(kind, at, 2, similar, args, *where, stop=False)
    m, device = arms.model, arms.device
    fresh = [[t.clone() for t in (c.kv, c.idx) if t is not None] for c in m.caches]
    live = torch.tensor([p is not None for p in at[0]], device=device)

    def run(option, caches=None):
        got = []
        for c, f in zip(m.caches, fresh):
            for t, x in zip([t for t in (c.kv, c.idx) if t is not None], f):
                t.copy_(x)
        for step in range(args.steps):
            h = m.h
            if step % 2:
                g = torch.Generator(device=device).manual_seed(100 + step)
                h = torch.randn(m.h.shape, generator=g, device=device).bfloat16()
            out = arms.step(option, h, caches)
            got.append(out[live].clone())
            torch.cuda.synchronize()
        slots = arms.tables.slots
        got += [c.kv[slots[slots >= 0]] for c in m.caches]
        return [t.contiguous().view(torch.uint8) for t in got]

    want = run(args.against)
    same = {}
    for o in args.options:
        got = run(o)
        same[o] = all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
        bad = run(o, list(reversed(m.caches)))
        same[o] &= not all(torch.equal(a, b) for a, b in zip(bad, want, strict=True))
    clean = arms.clean()
    ok = clean and all(same.values())
    if dist.get_rank() == 0:
        print(
            f"BUILD kind={kind} rows={len(at[0])} {name} equal={same} clean={clean}",
            flush=True,
        )
    arms.close()
    return agree(ok, where[2])


def named(rt) -> str:
    """How many of the last launch's named experts (``predict``) some row picked."""
    if not rt.key.predict:
        return ""

    def words(name, n):
        at = rt.sc[name]
        return rt.scratch[at : at + n * 8].view(torch.int32)[::2]

    n = layout.predicted_experts(rt.key.predict, rt.key.inter)
    names = {e for e in words("named", n).tolist() if e >= 0}
    picks = set(words("sel", rt.width * 9).view(rt.width, 9)[:, 1:].flatten().tolist())
    return f"named={len(names & picks)}/{len(names)} of {len(picks)} picked "


def timed(kind, at, args, *where) -> None:
    arms = Arms(kind, at, args.layers, args.similar, args, *where, stop=True)
    m, graphs = arms.model, {}
    for o in arms.rts:
        arms.step(o, m.h)
        torch.cuda.synchronize()
        graphs[o] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[o]):
            arms.step(o, m.h)
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    us = {o: [] for o in graphs}
    for trial in range(args.trials + 1):
        for o, graph in graphs.items():
            dist.barrier(group=where[2])
            begin.record()
            for _ in range(args.reps):
                graph.replay()
            end.record()
            torch.cuda.synchronize()
            if trial:
                us[o].append(begin.elapsed_time(end) * 1e3 / (args.reps * args.layers))
    clean = arms.clean()
    if dist.get_rank() == 0:
        base = statistics.median(us[""])
        for o, v in us.items():
            med = statistics.median(v)
            print(
                f"TIME kind={kind} rows={len(at[0])} us_a_layer={med:.2f} "
                f"saved={base - med:.2f} range={min(v):.2f}-{max(v):.2f} "
                f"clean={clean} {named(arms.rts[o])}{o or '(without)'}",
                flush=True,
            )
    del graphs
    dist.barrier(group=where[2])
    arms.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="loop,shared")
    ap.add_argument("--rows", default="4,8,12")
    ap.add_argument(
        "--options", action="append", required=True, help="a build's options"
    )
    ap.add_argument(
        "--against",
        default="",
        help="the options of the build checks 1 and 2 compare with",
    )
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--pos", type=int, default=8447)
    ap.add_argument("--kv", choices=("bf16", "fp8"), default="fp8")
    ap.add_argument("--deadline", type=float, default=20.0)
    ap.add_argument("--shared-terms", type=int, default=2)
    ap.add_argument("--mxfp8", action="store_true", help="MXFP8 experts, not MXFP4")
    ap.add_argument(
        "--similar", type=float, default=0.0, help="--time: rows routing alike"
    )
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--layers", type=int, default=6, help="layers a graph (--time)")
    ap.add_argument("--reps", type=int, default=150)
    ap.add_argument("--trials", type=int, default=7)
    args = ap.parse_args()
    if args.mxfp8:
        args.shared_terms = 1
    rank, tp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("gloo")
    where = (rank, tp, dist.new_group(backend="gloo"), device)
    ok = True
    for kind in args.kinds.split(","):
        for rows in map(int, args.rows.split(",")):
            if args.time:
                timed(kind, serving_rows(rows, args.pos), args, *where)
            else:
                for name, at, similar in (
                    ("verify rows", serving_rows(rows, args.pos), 0.0),
                    ("single rows, one a pad", cl.rows_of(rows, "p1"), 0.0),
                    ("rows that route alike", cl.rows_of(rows, f"v{rows}"), 0.05),
                ):
                    ok &= bitwise(kind, name, at, similar, args, *where)
            torch.cuda.empty_cache()
    if rank == 0:
        print("PASS" if ok else "FAIL", flush=True)
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
