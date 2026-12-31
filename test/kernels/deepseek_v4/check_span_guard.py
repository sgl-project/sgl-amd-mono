# SPDX-License-Identifier: Apache-2.0
"""One rank's worker for ``test_deepseek_v4_span_guard.py``: a DeepSeek-V4-Pro span launch that
sums over the ranks, in a loop.

With ``SGLANG_AMD_MONO_FAULT_INJECT=rank:site:after`` every rank's kernel carries the stall at
guard site ``site`` (a span's kernel is one build for every rank) and it is armed on that rank
alone, once ``after`` launches of the family have run: its wait there times out, stops its
launch and flags every peer, so each peer's next guarded wait stops too. Each completed launch
appends a line to this rank's progress file. The first launch runs under the default deadline
and ends in a barrier, so the short deadline times a steady state, not a rank that traces its
kernel later than the others. ``--launch cross``: the cross-layer launch (a layer's back half
and the next layer's front half); ``--launch post``: the ``post`` span alone, with ``--batch
2`` the one of two requests a step (written by hand: ``gfx950/span/post_launch.py``); ``--launch
dffn``: the draft's FFN launch of two requests (``gfx950/span/draft_ffn.py``), its stages made as
``check_draft_ffn.py --batch 2`` makes them. ``--expect group:label`` names the wait the injected
site must be (the kernel's sites are numbered in trace order: ``Built.sites``, and for the two
launches written by hand ``gfx950/span/fault.py``'s record); another wait there exits 4 before any
launch. The layers and the step are ``check_cross_layer.py``'s (random tensors in SGLang's loaded
layouts: this test checks the fail-stop at a wait, not numerics).
"""

import argparse
import os
import sys

import attn_ref as ref
import check_attn_comp as cc
import check_cross_layer as cx
import check_span as cs
import torch
import torch.distributed as dist

from sgl_amd_mono.common import guard
from sgl_amd_mono.deepseek_v4 import layer_launch as ll

FAULT_ENV = "SGLANG_AMD_MONO_FAULT_INJECT"
# the guard floor is 5 s; a short wait so an injected fault fires fast
SHORT_DEADLINE_S = 6.0
# the first launch's deadline where the host takes a number (the span host's default)
FIRST_DEADLINE_S = 60.0
WRONG_SITE = 4


def _no_core():
    """Keep this rank's deliberate GPU fault from dumping a core, whatever the host's
    ``core_pattern``; refuse to run where that fails."""
    import ctypes

    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE = 4
        raise SystemExit(
            f"prctl(PR_SET_DUMPABLE, 0) failed: errno {ctypes.get_errno()}"
        )


def set_deadline(epoch, seconds: float) -> None:
    """The deadline of the family's waits from the next launch on: the guard's words of the
    family's epoch buffer ``epoch`` (``common/guard.py``), between two launches."""
    ticks = guard.deadline_ticks(seconds)
    lo = ticks & 0xFFFFFFFF
    epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
    epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
    torch.cuda.synchronize()


def epoch_of(host):
    """A span host's family epoch buffer: the assembled launches' family state, or the
    two-request post launch's runtime."""
    state = getattr(host, "state", None)
    return (state if state is not None else host.rt).epoch


def expect_site(args, rank: int, name: str, sites: dict) -> None:
    """Exit ``WRONG_SITE`` unless the injected guard site of the kernel ``name`` is the wait
    ``--expect`` names (``sites``: the kernel's guard sites by their owners)."""
    fault = os.environ.get(FAULT_ENV, "")
    if not (fault and args.expect):
        return
    site = int(fault.split(":")[1])
    owner = sites.get(site) or {}
    found = f"{owner.get('group')}:{owner.get('label')}"
    if found != args.expect:
        print(
            f"rank {rank}: site {site} of {name} is {found}, not "
            f"{args.expect}; its waits: "
            + ", ".join(
                f"{s} {o['group']}:{o['label']}"
                for s, o in sorted(sites.items())
                if o["label"].startswith("wait")
            ),
            flush=True,
        )
        sys.exit(WRONG_SITE)


def run_loop(args, rank: int, cpu, name: str, rows: int, launch, errors, epoch) -> None:
    """``args.launches`` launches (``launch()``) of the kernel ``name`` at ``rows`` rows, a
    flushed line of this rank's progress file after each, so the count survives the process's
    own stop; the first under the deadline the family was made with, the rest under the short
    one. Which launch this rank runs is said first (``rank<r>.launch``: the kernel, the requests
    a step, the rows), for the test to hold that it stopped the launch it means."""
    said = f"{name} {args.batch} {rows}"
    with open(os.path.join(args.progress_dir, f"rank{rank}.launch"), "w") as f:
        f.write(said + "\n")
    print(
        f"rank {rank}: {name}, {args.batch} request(s) a step ({rows} rows), "
        f"{os.environ.get(FAULT_ENV) or 'no fault injected'}",
        flush=True,
    )
    path = os.path.join(args.progress_dir, f"rank{rank}.log")
    with open(path, "a", buffering=1) as progress:
        for i in range(args.launches):
            launch()
            torch.cuda.synchronize()
            words = errors()
            if words:
                raise SystemExit(f"rank {rank}: the launch's guard reports {words}")
            progress.write(f"{i}\n")
            if i == 0:
                # every rank traced and ran its launch under the first deadline
                dist.barrier(group=cpu)
                # time the rest under the short deadline
                set_deadline(epoch, SHORT_DEADLINE_S)


def draft_ffn(args, rank: int, tp: int, dev, cpu) -> None:
    """``--launch dffn``: the draft's FFN launch of two requests a step on its stage 0, in a
    loop. The stages' MoE and the rows are ``check_draft_ffn.py --batch 2``'s."""
    import check_draft_ffn as df

    from sgl_amd_mono.deepseek_v4.gfx950.span import draft_ffn as DF
    from sgl_amd_mono.deepseek_v4.gfx950.span import draft_host, draft_stage

    rows = args.batch * draft_host.ROWS  # the step's rows: its requests' blocks
    df.ROWS, df.BIASES = rows, (torch.bfloat16,) * len(df.BIASES)
    tensors = [
        DF.stage_tensors(df.make_stage(stage, rank, dev)[0])
        for stage in range(len(df.BIASES))
    ]
    launch = draft_stage.ffn_launch(tp, rows)  # as the draft's stages build it
    ffn = DF.DraftFfn(
        tensors, dev, rank, tp, cpu, FIRST_DEADLINE_S, rows, launch=launch
    )
    ffn.compile()
    expect_site(args, rank, DF.kernel_name(rows, False, True), ffn.sites)
    torch.cuda.synchronize()
    dist.barrier(group=cpu)  # every rank built and compiled its launch
    x = df.make_steps(1, dev)[0][0]
    run_loop(
        args,
        rank,
        cpu,
        DF.kernel_name(rows, False, True),
        rows,
        lambda: ffn.run(0, x),
        lambda: [w for w in ffn.errors() if w],
        ffn.epoch,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", default="cross", choices=("cross", "post", "dffn"))
    ap.add_argument(
        "--batch",
        type=int,
        default=1,
        choices=(1, 2),
        help="requests a step: ``post`` at 2 is the launch written by hand for two "
        "requests' rows; the cross-layer launch is of one request, ``dffn`` of two",
    )
    ap.add_argument("--variant", default="128", choices=tuple(cx.VARIANTS))
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world-size", type=int, required=True)
    ap.add_argument("--init-file", required=True)
    ap.add_argument("--launches", type=int, required=True)
    ap.add_argument("--progress-dir", required=True)
    ap.add_argument("--expect", default="", help="group:label of the injected site")
    args = ap.parse_args()
    if args.batch != {"cross": 1, "dffn": 2}.get(args.launch, args.batch):
        ap.error(f"--launch {args.launch} is not built at --batch {args.batch}")
    _no_core()
    rank, tp = args.rank, args.world_size
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    # a file init method: a port picked in advance can be taken before rank 0 listens on it
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{args.init_file}",
        rank=rank,
        world_size=tp,
    )
    cpu = dist.new_group(backend="gloo")
    if args.launch == "dffn":
        draft_ffn(args, rank, tp, dev, cpu)
        dist.destroy_process_group()
        return
    hashed, next_ratio = cx.VARIANTS[args.variant]
    ratio = cx.this_ratio(hashed, next_ratio)
    if args.launch == "cross":
        key = cx.cross_key(ratio, hashed, next_ratio)
    else:
        key = ll.SpanKey(
            batch=args.batch, preset="post", ratio=ratio, hash_route=hashed, tp=tp
        )
    host = ll.host_build(key)
    # the default deadline covers the first launch (a rank that traces later than the others);
    # the two-request post launch's host takes a number
    host.attach(
        tp_rank=rank,
        tp_size=tp,
        group=cpu,
        device=dev,
        deadline_s=None if args.batch == 1 else FIRST_DEADLINE_S,
    )
    host.compile()
    expect_site(args, rank, host.built.name, host.built.sites)
    torch.cuda.synchronize()
    dist.barrier(group=cpu)  # every rank built and compiled its launch

    rows = args.batch * ref.TOKENS
    state0, meta0 = cx.make_layer(ratio, hashed, rank, dev, 0)
    meta0["layer"] = 40
    g = torch.Generator(device=dev).manual_seed(900 + 131 * next_ratio + 17 * hashed)
    s0 = cx.make_post_step(g, rows, dev)
    if args.launch == "cross":
        state1, meta1 = cx.make_layer(next_ratio, False, rank, dev, 1, moe=False)
        meta1["layer"] = 41
        both = dict(state0)
        both.update({cx.NEXT + k: v for k, v in state1.items()})
        handle = host.prepare(both, dict(meta0, next=meta1))
        s1 = cs.make_step(g, rows, next_ratio, dev, "some")
        gate_rows = state1["self_attn.compressor.wkv_gate.weight"].shape[0]
        own = torch.Generator(device=dev).manual_seed(77 + 131 * next_ratio + 7 * rank)
        pools = cc.typed(cc.make_pools(own, next_ratio, gate_rows, True, dev))
        ins = cx.cross_inputs(s0, cs.span_inputs(s1, next_ratio))
        given = {cx.NEXT + k: v for k, v in pools.items()}
    else:
        handle = host.prepare(state0, meta0)
        ins, given = s0, {}

    run_loop(
        args,
        rank,
        cpu,
        host.built.name,
        rows,
        lambda: host.run("post", handle, ins, given),
        host.errors,
        epoch_of(host),
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
