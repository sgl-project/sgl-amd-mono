# SPDX-License-Identifier: Apache-2.0
"""One rank's worker for ``test_glm53_gfx942_stop.py``: a step of one indexer layer at
4 rows in a loop, its launch built as the spec builds it (``stop=True``).

At 4 rows the launch splits its rows among the ranks: a row's rank selects its top-k
and pushes the list, and every other rank waits for it. With
``SGLANG_AMD_MONO_FAULT_INJECT=rank:site:after`` that rank's wait at ``site`` times
out once ``after`` steps have run: it stops its launch and flags every peer, whose
wait for the lists it did not push stops too. An ``after`` past ``--steps`` arms
nothing: that rank's launch is built with the stall all the same, and every step
completes (the test's control). Each completed step appends a line to this rank's
progress file.

The stalled rank alone takes the short deadline, once the first step is over (it ends
in a barrier, so the short deadline times a steady state, not a peer's first compile).
The other ranks keep the default one, so they stop on the stalled rank's flag and not
on a timeout of their own (``test_glm53_gfx942_stop.py`` says what a timeout of their
own does)."""

import argparse
import os
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_layer as cl  # noqa: E402

ROWS = 4
# the guard floor is 5 s; a short wait so an injected fault fires fast
SHORT_DEADLINE_S = 6.0
# the other ranks' deadline, and every rank's on the first step: it covers a compile
DEFAULT_DEADLINE_S = 60.0


def _no_core():
    """Keep this rank's deliberate GPU fault from dumping a core, whatever the host's
    ``core_pattern``; refuse to run where that fails."""
    import ctypes

    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE = 4
        raise SystemExit(
            f"prctl(PR_SET_DUMPABLE, 0) failed: errno {ctypes.get_errno()}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world-size", type=int, required=True)
    ap.add_argument("--shard-tp", type=int, default=0)
    ap.add_argument("--init-file", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--progress-dir", required=True)
    args = ap.parse_args()
    _no_core()
    rank, tp = args.rank, args.world_size
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    # a file init method: a port picked in advance can be taken before rank 0 listens
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{args.init_file}",
        rank=rank,
        world_size=tp,
    )
    group = dist.new_group(backend="gloo")
    from sgl_amd_mono.common import guard

    positions, requests = cl.rows_of(ROWS, "p0")
    fault = guard.fault_injection(rank)
    options = SimpleNamespace(
        kv="fp8", deadline=DEFAULT_DEADLINE_S, shard_tp=args.shard_tp
    )
    model = cl.Model(
        ["index"],
        positions,
        requests,
        rank,
        tp,
        group,
        device,
        options,
        stop=True,
        fault=fault,
    )
    # a flushed line a step, so the count survives the process's own stop
    path = os.path.join(args.progress_dir, f"rank{rank}.log")
    with open(path, "a", buffering=1) as progress:
        for i in range(args.steps):
            model.step()
            torch.cuda.synchronize()
            progress.write(f"{i}\n")
            if i == 0:
                # every rank built its launch under the default deadline
                dist.barrier(group=group)
                if fault is not None:
                    # the stalled rank times out well inside the others' deadline
                    for rt in model.runtimes.values():
                        rt.set_deadline(SHORT_DEADLINE_S)
    model.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
