# SPDX-License-Identifier: Apache-2.0
"""A step whose first row is padding leaves that row's picks of ``y`` alone: the FFN
launch of MiniMax-M3.1-Flash on gfx942 (MI300X), one card, one rank, random weights.

    python test/kernels/minimax_m31/gfx942_mid_bound.py [--widths 8,16,24,32]

The routed experts' up tasks (``stages/experts.py``, ``run_up``) run 16 lanes a lane
group and a slot holds at most ``SLOT_COLS`` (8) rows, so every slot has lanes
without a row. Such a lane stores its two dwords of MID at the end of the launch's
``mid`` region, through a buffer descriptor of exactly the region's bytes: the store
is past the descriptor's bound and is dropped. ``layout.scratch_layout`` puts ``y``
right behind ``mid``, so a store the bound did not drop would land in the first 8
bytes of ``y``. That last sentence is read off the code; it is not measured here.

Those 8 bytes are row 0's first pick, which a step with a real row 0 writes anyway.
Only a step whose row 0 is padding (a negative slot: its picks are -1, in no slot,
and no task writes its four picks of ``y``) can show them untouched. At every width
the launch runs three times and one comparison is repeated by hand:

  real    every row real: what the padded step's other rows are held to
  padded  row 0 padded, its four picks of ``y`` (``TOPK * HIDDEN * 4`` bytes) filled
          with a mark before the launch. After it: row 0's picks are -1; those bytes
          are the mark, byte for byte; rows 1 on of the MoE output are the bytes of
          ``real`` and row 0's is zero, the mark in its picks or not; no error word
  bumped  the comparison of ``padded`` is live for the 8 bytes: one of them moved by
          hand on the card (``gfx942_negatives._bump``), no launch; the same
          comparison has to fail, its first difference inside the first 8 bytes
  marked  a real row writes there: the mark again, every row real; the first 8 bytes
          have to be gone

After every launch one record says whether the step had slots of fewer than 16 rows:
without one no lane stores past ``mid`` and the run has nothing to show, which fails
it; so does a layout whose ``y`` does not start at the end of ``mid``. Every record
is announced before the first launch; the run fails unless each has its passing
record (``gfx942_judge.Ledger``), so a launch that raised or a width that did not
run is no pass.

Every launch runs in a fence (``gfx942_guard``), as the check's fence takes a served
FFN launch (``gfx942_launches.py``): the width's scratch is swapped for a guarded
block once its runner is built and loaded, and each of the three launches is one
look. A write past the end of ``y``, ahead of the scratch's start or into a gap
between its tagged regions fails the run (``guard.planted``, ``guard.looks``). The
fence does not see the store this check is about: ``mid`` and ``y`` have no gap
between them.

What this does not show:

- that a store past ``mid`` the bound did not drop would land in ``y`` (read, above);
- such a store being caught as it lands: no kernel with a descriptor that is too
  long was built. ``marked`` shows that a real row's write changes those bytes and
  ``bumped`` that a change of the first 8 alone fails the comparison;
- the other rows against SGLang's own ops: rows 1 on are held to the same launch with
  every row real. That a row does not depend on the step's other rows is the
  judge's ``rows`` check (``check_gfx942.py``);
- the launch a served step runs a layer (``whole_layer.py``): another kernel, with
  the same stage and the same two regions one behind the other (its scratch starts
  with this launch's layout). The launch here is the FFN launch of a layer's four
  (``forward.FfnLaunch``), at one rank.
"""

import argparse
import os
import sys
import time
import traceback
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gfx942_guard as GD  # noqa: E402
import gfx942_judge as J  # noqa: E402
import gfx942_negatives as N  # noqa: E402
import gfx942_stock as S  # noqa: E402

RANK, TP = 0, 1
# a width's launches, in their order: each is one look of the fence
LAUNCHES = ("real", "padded", "marked")
# the tagged pairs every launch of the layer stores anew (``layout.scratch_layout``)
TAGGED = ("arf", "xrdy", "xqf", "smidf", "route")
# a width's records, announced before the first launch
RECORDS = (
    "layout|y_behind_mid",
    "real|errors",
    "real|short_slots",
    "padded|errors",
    "padded|short_slots",
    "padded|row0_in_no_slot",
    "padded|y_head",
    "padded|out_rows_1_on",
    "padded|row0_out_zero",
    "bumped|caught_in_first_8_bytes",
    "marked|errors",
    "marked|short_slots",
    "marked|y_head_written",
)
READ = (
    "read off stages/experts.py (run_up) and layout.scratch_layout, not measured "
    "here: a store past mid that its descriptor did not drop lands in the first 8 "
    "bytes of y"
)
NOT_SHOWN = (
    "not shown: such a store caught as it lands (no kernel with a descriptor that is "
    "too long was built); rows 1 on against SGLang's own ops; the launch a served "
    "step runs a layer (whole_layer.py), which is another kernel"
)


def mark_of(picks: int, nbytes: int, device) -> torch.Tensor:
    """uint8 [picks, nbytes] of period 251, no two bytes of a period alike. The first
    8 are four bf16 that are neither 0 nor a NaN, which is all a lane without a row
    has to store (``experts._swiglu``: its sigmoid is read past the table, as 0)."""
    i = torch.arange(picks * nbytes, dtype=torch.int64, device=device)
    return ((i * 131 + 89) % 251).to(torch.uint8).view(picks, nbytes)


def build(F, lo, widths, device, deadline_s: float):
    """This rank's FFN launches as the forward makes them (``forward._layer_runner``
    with ``FfnLaunch.BUILD``), at one rank: (the runner, its peer buffer). One rank
    exchanges no buffer, so there is no process group. The run makes one a width,
    so that a width's records are printed before the next width is compiled."""
    from sgl_amd_mono.common.peer import PeerBuffer
    from sgl_amd_mono.minimax_m31.gfx942.runner import LayerRunner

    peer = PeerBuffer(lo.peer_bytes(TP), None, RANK, TP, device)
    runner = LayerRunner(
        TP,
        RANK,
        peer.local,
        peer.addresses,
        device,
        tuple(widths),
        sym_bytes=peer.bytes.numel(),
        **F.FfnLaunch.BUILD,
    )
    runner.set_deadline(deadline_s)
    return runner, peer


def fenced(fence, runner, lo, s: int) -> str:
    """The width's scratch into the fence, as the check's fence takes a served FFN
    launch's (``gfx942_launches.py``): swapped for a guarded block once the runner
    is built and loaded (the load's launch returns at once and is in no look); the
    runner takes the block's address at every call. Then the fence's self-proof
    again: it has to cover every guard registered so far. -> the block's name."""
    name, key = f"mid.ffn.scratch.r{s}", runner.keys[s]
    runner.scratch[s] = fence.scratch(
        name, lo.scratch_bytes(key), lo.scratch_layout(key), RANK
    )
    fence.planted()
    return name


def weights(F, lo, seed: int, device) -> SimpleNamespace:
    """A MoE layer's weights by the launch's names of them (``layer.WEIGHTS``,
    ``layer.SHARED_WEIGHTS``), random: the FP8 linears as SGLang's loader leaves them
    on gfx942 and the routed experts' row-major bytes (``gfx942_stock``), the two
    tables the experts' SwiGLU reads as the forward fills them. The caller keeps it:
    a launch reads the tensors by their addresses."""
    g = torch.Generator().manual_seed(seed)
    norm = (torch.randn(lo.HIDDEN, generator=g) * 0.3).to(torch.bfloat16)
    router = torch.randn(lo.EXPERTS, lo.HIDDEN, generator=g) * 0.02
    bias = torch.randn(lo.EXPERTS, generator=g) * 1e-3
    o = S.random_fp8_linear("o_proj", seed + 1, device)
    gate_up = S.random_fp8_linear("shared_gate_up", seed + 2, device)
    down = S.random_fp8_linear("shared_down", seed + 3, device)
    sigmoid, swiglu = F._expert_tables(device, {})
    return SimpleNamespace(
        norm_w=norm.to(device),
        wo=o.weight,
        wos=o.scale,
        router_w=router.to(torch.bfloat16).to(device),
        router_b=bias.to(device),
        sig=sigmoid,
        wsu=gate_up.weight,
        wsus=gate_up.scale,
        wsd=down.weight,
        wsds=down.scale,
        swt=swiglu,
        **S.random_experts_raw(seed + 4, device),
    )


def picks(runner, lo, s: int) -> torch.Tensor:
    """The experts the width's last launch routed its rows to, int32 [s, TOPK] (a
    padded row's: -1), read as ``forward.FfnLaunch.picked`` reads them."""
    from sgl_amd_mono.common.plan import PAIR_BYTES

    pairs = runner.region(s, "route")[: s * 2 * lo.TOPK * PAIR_BYTES]
    # a tagged pair: the value's word, then its tag's
    words = pairs.view(torch.int32).view(s, 2 * lo.TOPK, 2)[:, :, 0]
    return words[:, : lo.TOPK].cpu()


def slot_rows(ids: torch.Tensor, lo) -> list:
    """The rows of every slot of a step with these picks: an expert's rows fill
    slots of ``SLOT_COLS`` (``experts.load_table``); a pick of -1 is in no slot."""
    rows = []
    of_expert = torch.bincount(ids[ids >= 0].long(), minlength=lo.EXPERTS)
    for n in of_expert.tolist():
        rows += [lo.SLOT_COLS] * (n // lo.SLOT_COLS)
        if n % lo.SLOT_COLS:
            rows.append(n % lo.SLOT_COLS)
    return rows


def run_width(ledger, fence, name, runner, wtab, lo, s: int, seed: int, device) -> None:
    """The passes of one width (the module's docstring); ``name``: the width's
    scratch in the fence."""
    w = f"w{s}"
    g = torch.Generator().manual_seed(seed + 7000 + s)
    attn = torch.randn(s, lo.ATTN_K, generator=g).to(torch.bfloat16)
    res = (torch.randn(s, lo.HIDDEN, generator=g) * 3).to(torch.bfloat16)
    attn, res = attn.to(device).contiguous(), res.to(device).contiguous()
    real = torch.arange(s, dtype=torch.int64, device=device)
    padded = real.clone()
    padded[0] = -1
    # row 0's four picks of y (f32), as bytes
    mark = mark_of(lo.TOPK, lo.HIDDEN * 4, device)
    # the bytes a store past mid would reach are the mark's first only where y starts
    # at mid's end: a layout that moved either region is no pass
    regions = lo.scratch_layout(runner.keys[s])
    mid_end = sum(regions["mid"])
    ledger.claim(
        f"{w}|layout|y_behind_mid",
        regions["y"][0] == mid_end,
        f"mid ends at byte {mid_end} of the scratch, y starts at {regions['y'][0]}",
    )

    # a look of the fence: the scratch at the address the runner hands on now, and
    # the tagged pairs the launch stores anew
    flags = {name: [regions[t] for t in TAGGED]}

    def using():
        return {name: runner.scratch[s].data_ptr()}

    def head():
        return runner.region(s, "y")[: mark.numel()].view(mark.shape)

    def launch(tag, slots):
        assert tag in LAUNCHES, tag
        with fence.around(f"{w}, {tag}", using, flags):
            out, _ = runner(attn, res, wtab, slots)
        torch.cuda.synchronize()
        errors = runner.errors()
        ledger.claim(f"{w}|{tag}|errors", not any(errors.values()), f"{errors}")
        ids = picks(runner, lo, s)
        rows = slot_rows(ids, lo)
        short = sum(n < lo.TILE for n in rows)
        ledger.claim(
            f"{w}|{tag}|short_slots",
            short > 0,
            f"{len(rows)} slots, {short} of fewer than {lo.TILE} rows"
            + ("" if short else ": no lane stores past mid, nothing to show"),
        )
        return out, ids

    out_real, _ = launch("real", real)

    head().copy_(mark)
    out_pad, ids = launch("padded", padded)
    ledger.claim(
        f"{w}|padded|row0_in_no_slot",
        bool((ids[0] < 0).all()),
        f"row 0's picks: {ids[0].tolist()}",
    )
    ledger.compare(f"{w}|padded|y_head", head().clone(), mark, J.Bytes())
    ledger.compare(f"{w}|padded|out_rows_1_on", out_pad[1:], out_real[1:], J.Bytes())
    # a padded row reads no y and pushes zeros (stages/final.py): the mark in its
    # picks does not reach its output
    nonzero = int(torch.count_nonzero(out_pad[0].float()))
    ledger.claim(
        f"{w}|padded|row0_out_zero",
        nonzero == 0,
        f"{nonzero} of row 0's {out_pad.shape[1]} MoE outputs are not 0",
    )

    N._bump(head()[0, :8])
    moved = head().clone()
    ok, detail, _ = J.Bytes().judge(moved, mark)
    first = J.byte_diff(moved, mark).get("first", (-1, -1))
    ledger.claim(
        f"{w}|bumped|caught_in_first_8_bytes",
        not ok and first[0] == 0 and 0 <= first[1] < 8,
        f"the comparison of y_head {'passed' if ok else 'failed'}: {detail}",
    )

    head().copy_(mark)
    launch("marked", real)
    now = head().clone()
    first8 = J.byte_diff(now[0, :8], mark[0, :8])["differing"]
    every = J.byte_diff(now, mark)["differing"]
    ledger.claim(
        f"{w}|marked|y_head_written",
        first8 > 0,
        f"{first8} of the first 8 bytes and {every} of {mark.numel()} are not the mark",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, default=TP, help="the ranks: one")
    ap.add_argument("--widths", default="8,16,24,32")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=60.0)
    a = ap.parse_args()
    widths = tuple(int(w) for w in a.widths.split(","))

    ledger = J.Ledger("a padded first row's picks of y are left alone")
    for s in widths:
        for record in RECORDS:
            ledger.expect(f"w{s}|{record}")
    ledger.note(READ)
    try:
        if a.tp != TP:
            raise ValueError(f"--tp {a.tp}: this check is one rank's")
        from sgl_amd_mono.minimax_m31.gfx942 import forward as F
        from sgl_amd_mono.minimax_m31.gfx942 import layout as lo

        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        props = torch.cuda.get_device_properties(device)
        held = weights(F, lo, a.seed, device)
        # the fence's two records, and the looks the run's plan comes to: a launch's
        fence = GD.Fence(device)
        fence.announce(ledger, len(widths) * len(LAUNCHES))
    except Exception as e:
        traceback.print_exc()
        ledger.error("build", f"{type(e).__name__}: {str(e)[:300]}")
        return 0 if ledger.verdict() else 1
    for s in widths:
        runner = peer = None
        try:
            start = time.perf_counter()
            runner, peer = build(F, lo, (s,), device, a.deadline)
            wtab = runner.weight_table(held)
            runner.warm(wtab, props.multi_processor_count)
            took = time.perf_counter() - start
            ledger.note(f"w{s}: built and loaded in {took:.0f} s on {props.name}")
            name = fenced(fence, runner, lo, s)
            run_width(ledger, fence, name, runner, wtab, lo, s, a.seed, device)
        except Exception as e:
            traceback.print_exc()
            ledger.error(f"w{s}|launch", f"{type(e).__name__}: {str(e)[:300]}")
        finally:
            for buffers in (runner, peer):
                if buffers is not None:
                    buffers.close()
    fence.settle(ledger)
    ledger.note(NOT_SHOWN)
    return 0 if ledger.verdict() else 1


if __name__ == "__main__":
    sys.exit(main())
