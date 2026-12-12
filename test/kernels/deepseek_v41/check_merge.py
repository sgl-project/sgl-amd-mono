"""K2(l) + K1(l+1) as one launch against two launches, byte for byte (torchrun, TP4): a chain
of layers with random weights runs once with every K2 launched at once and once with every K2
deferred (``runner.k2(defer=True)``, so the next K1 launches with it where they merge: TP4,
6 rows). Every K1 output, the final K2's outputs and the SWA cache must be equal, eager and
under graph replay, for compressing and window-only layers; at the widths that do not merge
the two runs launch alike. Only the plain (not index-source) K1 is chained here."""

import argparse
import os

import torch
import torch.distributed as dist
from check_ffn import HC, HIDDEN, finish, seam_inputs
from check_k1 import rope_table
from check_k2 import (
    COMP_BLOCK,
    COMP_PAGES,
    SWA_BLOCK,
    SWA_PAGES,
    key_lists,
    make_cache,
    source_keys,
)
from time_layer import build_layer

from sgl_amd_mono.deepseek_v41.gfx950.merge import MERGE_TOKENS
from sgl_amd_mono.deepseek_v41.gfx950.runner import DSV41MonoRunner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="6,12")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--replays", type=int, default=20)
    args = ap.parse_args()
    rank, tp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    cpu = dist.new_group(backend="gloo")
    cos_sin = rope_table(dev)
    layers = [build_layer(i, tp, rank, dev, cos_sin) for i in range(args.layers)]
    gc = torch.Generator(device=dev).manual_seed(5)
    swa_raw, _ = make_cache(SWA_PAGES, SWA_BLOCK, gc, dev)
    comp_raw, _ = make_cache(COMP_PAGES, COMP_BLOCK, gc, dev)
    swa0 = swa_raw.clone()
    runner = DSV41MonoRunner(tp, rank, cpu, dev)
    fails = []
    for M in (int(m) for m in args.widths.split(",")):
        gk = torch.Generator().manual_seed(1000 + M)
        _, _, lists = key_lists(M, gk, dev)
        slot, keys = source_keys(M, lists, dev)
        slot = slot.clamp(min=0)
        pos = torch.randint(0, 4096, (M,), generator=gk).to(dev)
        x0 = (torch.randn(M, HIDDEN, device=dev) * 0.1).bfloat16()
        _, res0, post0, comb0, pre0 = seam_inputs(M, tp, rank, dev)

        def chain(defer, comp):
            """Every K1's outputs, the last K2's, and the SWA cache, cloned."""
            x, res, post, comb, pre = x0, res0, post0, comb0, pre0
            got = []
            for L in layers:
                q = runner.k1(
                    L.k1, x, res, post.view(M, HC), comb, pre, pos, slot,
                    swa_raw, SWA_BLOCK, keys,
                )  # fmt: skip
                got += [t.clone() for t in q]
                x, res, post, comb, pre = runner.k2(
                    L.k2, L.ffn, M, pos, swa_raw, SWA_BLOCK, comp, COMP_BLOCK,
                    slot=slot, keys=keys, defer=defer,
                )  # fmt: skip
            runner.flush()
            return got + [x.clone(), res.clone(), post.clone(), comb.clone(), pre.clone()] + [swa_raw.clone()]  # fmt: skip

        def same(a, b):
            return len(a) == len(b) and all(
                torch.equal(u.contiguous().view(torch.uint8), v.contiguous().view(torch.uint8))
                for u, v in zip(a, b)
            )  # fmt: skip

        for name, comp in (("compressing", comp_raw), ("window only", None)):
            swa_raw.copy_(swa0)
            ref = chain(False, comp)
            torch.cuda.synchronize()
            assert not runner.deferred
            swa_raw.copy_(swa0)
            merged = chain(True, comp)
            torch.cuda.synchronize()
            ran = any(
                isinstance(k, tuple)
                and "k2k1" in k
                and k[0] == M
                and k[2] == (comp is not None)
                for k in runner._kernels
            )
            checks = {
                "merged launch ran at its widths only": ran == (M in MERGE_TOKENS and tp == 4),
                "eager": same(ref, merged),
            }  # fmt: skip
            # negative control: one flipped bit in the merged run's last x must be seen
            nudged = [t.clone() for t in merged]
            flip = nudged[-6].view(torch.uint8).view(-1)
            flip[0] = flip[0] ^ 1
            checks["negative control"] = not same(ref, nudged)
            swa_raw.copy_(swa0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gout = chain(True, comp)
            bad_replays = 0
            for i in range(args.replays):
                swa_raw.copy_(swa0)
                graph.replay()
                torch.cuda.synchronize()
                bad_replays += not same(ref, gout)
            checks["graph replays"] = bad_replays == 0
            ok = [k for k, v in checks.items() if not v]
            if rank == 0:
                print(
                    f"M={M:2d} {name}: {'PASS' if not ok else 'FAIL ' + ','.join(ok)} "
                    f"({len(layers)} layers, {args.replays} replays, "
                    f"{bad_replays} mismatching)",
                    flush=True,
                )
            fails += [f"M={M} {name} {k}" for k in ok]
    finish(fails, dev)


if __name__ == "__main__":
    main()
