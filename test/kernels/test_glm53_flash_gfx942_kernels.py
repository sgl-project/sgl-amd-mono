# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.3-Flash gfx942 (MI300X) layer launch on random weights in SGLang's
layouts there (FP8 as FNUZ, block-FP8 experts), under torchrun at TP4
(``glm53_flash/check_layer_gfx942.py``), at the two widths the spec serves on gfx942
(6: one EAGLE request of 6 rows; 12: two requests): each launch kind
finishes on every rank with no error word and the same output, fits a resident
workgroup (64 KB of LDS, 256 vector registers, no stack), and writes exactly its valid
rows' state; a graph of several launches of each kind replays the eager step bitwise;
the dense launch's MLP output is within the spec's bound of an f32 MLP on its own FFN
input, on shuffled and row-major FP8 alike; the launch from the step's tokens equals
the dense launch on the gathered embedding rows; a verify launch of 6 rows a request
equals its draft tokens' decode launches bitwise; a launch on a bf16 recurrent state
equals the f32 launch on the same values; the router's top-8 equals SGLang's router's
and its route weights are its bits, on keys that tie and on biases as a
checkpoint holds them, where a bias rounded to bf16 picks other experts; the tail's
logits match a torch tail and an f32 tail; the MoE is
within a bound of an f32 MoE that quantizes its activations as the launch does (SGLang's
rule on gfx942: one f32 scale a 128-value block, its largest magnitude times
f32(1 / 240)), and the FP8 bytes and scales the launch makes of its FFN input rows and
mids are AITER's on the same rows. The same inputs twice give the same bytes, and a
row's (a request's) outputs and writes do not change when the other rows change or the
rows are permuted; a request's rows come out the same bytes at both widths; the
recorded outputs (``glm53_flash/recorded``) are reproduced.

The MoE runs under expert parallel only (``--ep``: SGLang's ``--ep-size 4`` on MI300X,
a rank holding 72 whole routed experts and its slice of the shared one; gfx942 has no
stages for experts sliced by TP): the MoE against the
f32 MoE on a steered routing (rows whose 8 experts are all one rank's, so every other
rank has none of that row; rows spread over the ranks; the first and last expert of
every rank; two rows on the same experts), the KDA layer's launch, its verify launch
against its tokens' decode launches, graph replays, twice and row independence.

The expert-major stages (``--expert-major``: an expert's weights read once for every
row that picks it) give every row the row-major stages' bytes: against the row-major
launch on routings steered to share experts between rows in every way
(``--check-major``), on the recorded outputs, and in the row, width, twice and replay
checks.

The fail-stop: the KDA layer's verify launch as a server builds it, a process a rank;
a wait stalled on one rank stops the launch on every rank (no rank completes that
step, every process ends by itself with an error), and the same launches run to
their end while the stall is not armed.

The CI nodes are MI355X: run by hand on four MI300X and attach the results. gfx942
has no sparse-attention launch (the step runs SGLang's own layer for those layers), so
there is no test of one here."""

import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import torch
from sglang.test.test_utils import CustomTestCase


def _gfx942_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx942" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


CHECK = Path(__file__).with_name("glm53_flash") / "check_layer_gfx942.py"
# digests of launch outputs and state writes on the check's fixed inputs, recorded on
# four MI300X (gfx942_tp4.json: a launch's outputs, the same on every rank, and each
# rank's writes): what a version that keeps the arithmetic reproduces. The tests only
# compare; the table is written by hand, with the check's --record-digest
RECORDED = Path(__file__).with_name("glm53_flash") / "recorded" / "gfx942_tp4"
TP = 4
WIDTHS = (6, 12)

# The fail-stop test. Its worker (``--fail-stop``) runs the KDA layer's verify launch
# as a server builds it (expert parallel, expert-major, 6 rows a request, one
# request; a failed wait stops the launch) for STEPS steps, with a deadline of
# STALL_DEADLINE_S seconds from the second step on. The injection ``rank:site:after``
# stalls that rank's wait at ``site`` from step ``after`` on; site 1 is the launch's
# first guarded wait, the attention-side mHC gate's wait for the streams its seam
# publishes. A rank may take STOP_MARGIN_S (a deadline and a host margin) to end
# after the stalled rank has; a run that has not ended after HANG_LIMIT_S is killed.
STEPS = 6
STALL_DEADLINE_S = 6.0
STOP_MARGIN_S = STALL_DEADLINE_S + 15.0
HANG_LIMIT_S = 420.0
FAIL_STOP_WORKER = (
    str(CHECK),
    "--fail-stop",
    "--kind",
    "kda",
    "--ep",
    "--expert-major",
    "--verify",
    "6",
    "--rows",
    "6",
    "--launches",
    str(STEPS),
    "--deadline",
    str(STALL_DEADLINE_S),
)
# ROCm names a GPU fault's address: a launch stopped by the guard faults on the
# null page and nowhere else
FAULT_ADDRESS = re.compile(r"(?:faulting addr: |on address )(0x[0-9a-fA-F]+|\(nil\))")


def _spawn_ranks(worker, inject: str, hang_limit: float = HANG_LIMIT_S) -> dict:
    """One process a rank, each started with its rank in the environment and the
    fault injection ``inject``, and waited for by this process: torchrun kills the
    siblings of a worker that fails, which would hide a peer that hung. A process
    still alive ``hang_limit`` seconds on is killed. Returns rank -> (the return
    code, None for a process that was killed; the time it ended; its output)."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    procs, ended = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        try:
            for rank in range(TP):
                env = {
                    **os.environ,
                    "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
                    "SGLANG_AMD_MONO_FAULT_INJECT": inject,
                    "WORLD_SIZE": str(TP),
                    "LOCAL_RANK": str(rank),
                    "RANK": str(rank),
                    "MASTER_ADDR": "127.0.0.1",
                    "MASTER_PORT": port,
                }
                with open(Path(tmp) / str(rank), "w") as log:
                    procs[rank] = subprocess.Popen(
                        [sys.executable, *worker],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
            limit = time.monotonic() + hang_limit
            while time.monotonic() < limit and len(ended) < len(procs):
                for rank, proc in procs.items():
                    if proc.poll() is not None:
                        ended.setdefault(rank, time.monotonic())
                time.sleep(0.1)
        finally:
            for proc in procs.values():
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=30)
        return {
            rank: (
                proc.returncode if rank in ended else None,
                ended.get(rank),
                (Path(tmp) / str(rank)).read_text(errors="replace"),
            )
            for rank, proc in procs.items()
        }


def _stall_problems(ranks: dict, stalled: int, after: int) -> list:
    """What is wrong with a run whose rank ``stalled`` was stalled at step ``after``
    (nothing, when the stop reached every rank): every process ended by itself, with
    a code other than 0, after the steps before ``after`` and without that step,
    within STOP_MARGIN_S of the stalled rank, and the GPU fault it reports is the
    guard's store to the null page."""
    problems = []
    for rank, (code, _, out) in sorted(ranks.items()):
        if code is None:
            problems.append(f"rank {rank} hung after the injected stall")
            continue
        if code == 0:
            problems.append(f"rank {rank} exited 0")
        for n in range(after):
            if f"rank {rank} completed {n}:" not in out:
                problems.append(f"rank {rank} did not complete step {n}")
        if f"rank {rank} completed {after}:" in out:
            problems.append(f"rank {rank} completed the stalled step {after}")
        faults = set(FAULT_ADDRESS.findall(out))
        if not faults:
            problems.append(f"rank {rank} reports no GPU fault")
        elif faults - {"0x0", "(nil)"}:
            problems.append(f"rank {rank} faulted at {sorted(faults)}")
    first = ranks[stalled][1]
    for rank, (_, at, _) in sorted(ranks.items()):
        if first is not None and at is not None and at - first > STOP_MARGIN_S:
            problems.append(
                f"rank {rank} ended {at - first:.1f} s after rank {stalled}"
            )
    return problems


def _finish_problems(ranks: dict, steps: int) -> list:
    """What is wrong with a run nothing stalled: every process ended by itself with
    code 0 after ``steps`` steps, each with no error word set."""
    problems = []
    for rank, (code, _, out) in sorted(ranks.items()):
        if code is None:
            problems.append(f"rank {rank} hung")
        elif code != 0:
            problems.append(f"rank {rank} exited {code}")
        for n in range(steps):
            if f"rank {rank} completed {n}: error words [0, 0, 0]" not in out:
                problems.append(f"rank {rank} did not complete step {n} cleanly")
    return problems


def _tails(ranks: dict) -> str:
    return "\n".join(
        f"-- rank {rank} (exit {code}):\n{out[-1500:]}"
        for rank, (code, _, out) in sorted(ranks.items())
    )


def _report(ranks: dict, stalled: int = -1) -> None:
    """A line a rank for the run's log: how its process ended, when against the
    stalled rank's end, the last step it completed and the GPU faults it names;
    then the lines of its output that name them, as the runtime wrote them."""
    first = ranks[stalled][1] if stalled in ranks else None
    for rank, (code, at, out) in sorted(ranks.items()):
        how = "was killed at the hang limit" if code is None else f"ended, code {code}"
        when = (
            f", {at - first:+.1f} s against rank {stalled}"
            if first is not None and at is not None
            else ""
        )
        steps = re.findall(rf"rank {rank} completed (\d+):", out)
        faults = sorted(set(FAULT_ADDRESS.findall(out)))
        print(
            f"fail-stop: rank {rank} {how}{when}; last completed step "
            f"{steps[-1] if steps else 'none'}; GPU faults at {faults or 'none'}",
            flush=True,
        )
        told = dict.fromkeys(
            line.strip()[:300]
            for line in out.splitlines()
            if FAULT_ADDRESS.search(line)
        )
        for line in list(told)[:3]:
            print(f"fail-stop: rank {rank} was told: {line}", flush=True)


@unittest.skipIf(_gfx942_gpus() < TP, "needs 4 gfx942 GPUs")
class TestMonoGlm53FlashGfx942Kernels(CustomTestCase):
    def _run(self, *args: str) -> None:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc-per-node={TP}",
            "--master-port=29714",
            str(CHECK),
            *args,
        ]
        result = subprocess.run(cmd, timeout=1800)
        self.assertEqual(result.returncode, 0, " ".join(args))

    def _widths(self, *args: str) -> None:
        for w in WIDTHS:
            self._run(*args, "--rows", str(w))

    def test_each_launch_kind(self):
        # the last row a pad row
        for kind in ("dense", "embed", "head"):
            self._widths("--kind", kind, "--pad-rows", "1", "--writes")

    def test_shuffled_fp8_projections_match_row_major(self):
        self._widths("--kind", "dense", "--compare-shuffled")

    def test_graph_replays_equal_the_eager_step(self):
        for kind, layers in (("dense", 2), ("embed", 1), ("head", 4)):
            self._widths("--kind", kind, "--layers", str(layers), "--replays", "20")

    def test_dense_mlp_matches_an_fp32_mlp(self):
        self._widths("--kind", "dense", "--check-dense")

    def test_the_launch_from_the_tokens_matches_the_dense_launch(self):
        for rows, step in ((6, 5), (6, 6), (12, 12)):
            self._run(
                "--kind",
                "embed",
                "--check-embed",
                "--rows",
                str(rows),
                "--step-rows",
                str(step),
            )
        # in its verify form (layer 0 of an MTP verify step): one request, two, and
        # one request in the two-request width
        for rows, step in ((6, 6), (12, 12), (12, 6)):
            self._run(
                "--kind",
                "embed",
                "--check-embed",
                "--verify",
                "6",
                "--rows",
                str(rows),
                "--step-rows",
                str(step),
            )

    def test_a_bf16_state_launch_matches_the_f32_launch(self):
        for kind in ("dense", "embed"):
            self._widths("--kind", kind, "--check-state-bf16")

    def test_the_tail_matches_a_torch_tail(self):
        self._widths("--kind", "head", "--check-head")

    def test_the_same_inputs_twice_give_the_same_bytes(self):
        for kind in ("dense", "embed", "head"):
            self._widths("--kind", kind, "--check-twice")
        self._widths("--kind", "dense", "--verify", "6", "--check-twice")

    def test_a_row_does_not_depend_on_the_other_rows(self):
        for kind in ("dense", "head"):
            self._widths("--kind", kind, "--check-rows")
        # requests of 6 rows: one (nothing else in the step to change), two
        self._widths("--kind", "dense", "--verify", "6", "--check-rows")

    # ---- the MoE: under expert parallel only (the MI300X recipe's --ep-size 4; the
    # builder refuses experts sliced by TP), alone (``ffn``) and in the KDA layer
    def test_expert_parallel_moe_matches_an_fp32_moe(self):
        # on a steered routing; then the same stages with every slot on the rank
        self._widths("--kind", "ffn", "--ep", "--check-moe")
        self._widths("--kind", "ffn", "--ep-local", "--check-moe")

    def test_expert_activations_are_quantized_as_sglang_quantizes_them(self):
        # the FP8 bytes and block scales of the FFN input rows and of the mids against
        # AITER's per_1x128 on the same rows
        self._widths("--kind", "ffn", "--ep", "--check-act", "--launches", "100")

    def test_expert_parallel_launches(self):
        for kind in ("ffn", "kda"):
            self._widths("--kind", kind, "--ep", "--pad-rows", "1", "--writes")
        self._widths("--kind", "ffn", "--ep", "--check-routing")
        self._widths("--kind", "kda", "--ep", "--verify", "6")
        self._widths("--kind", "kda", "--ep", "--layers", "4", "--replays", "20")
        self._widths("--kind", "kda", "--ep", "--verify", "6", "--check-state-bf16")

    def test_expert_parallel_twice_and_row_independence(self):
        self._widths("--kind", "ffn", "--ep", "--check-twice")
        self._widths("--kind", "kda", "--ep", "--verify", "6", "--check-twice")
        self._widths("--kind", "ffn", "--ep", "--check-rows")
        self._widths("--kind", "kda", "--ep", "--check-rows")
        self._widths("--kind", "kda", "--ep", "--verify", "6", "--check-rows")

    def test_a_gate_past_the_exp_overflow_gives_sglangs_values(self):
        # 1 + exp(-x) is +inf for x < -88.72, where the kernel's division has an
        # infinite divisor: a channel that does not decay keeps its state bit for
        # bit, a saturated post is 0. The decode launch and the verify launches
        self._widths("--kind", "kda", "--ep", "--check-saturated")
        self._widths("--kind", "kda", "--ep", "--verify", "6", "--check-saturated")
        self._widths("--kind", "dense", "--verify", "6", "--check-saturated")
        # the shared expert's gates past it (its SiLU's quotient): its mid against the
        # one a server's two kernels make, a zero there
        shared = ("--check-saturated", "--launches", "100")
        self._widths("--kind", "ffn", "--ep", *shared)

    def test_a_gate_next_to_the_exp_overflow_gives_sglangs_values(self):
        # 1 + exp(-x) is finite and above 2^126 for x at -88.5, -88 and -87.5: its
        # reciprocal is below the smallest normal f32. There, and beside it at -87
        # and -89, the KDA conv SiLU, the beta gate, the output gate and both mHC
        # post gates are the bits SGLang's own functions make of the launch's
        # inputs. The served forms first (the MoE expert-major, whole and with a
        # head over two CTAs; the dense layers), then the row-major MoE's verify
        # and decode launches
        band = ("--verify", "6", "--check-band")
        self._widths("--kind", "kda", "--ep", "--expert-major", *band)
        self._widths(
            "--kind", "kda", "--ep", "--expert-major", "--kda-parts", "2", *band
        )
        self._widths("--kind", "dense", *band)
        self._widths("--kind", "kda", "--ep", *band)
        self._widths("--kind", "kda", "--ep", "--check-band")

    def test_a_request_does_not_depend_on_the_width(self):
        # the same rows in a one-request step and in a two-request step
        pair = f"{WIDTHS[0]},{WIDTHS[1]}"
        self._run("--kind", "kda", "--ep", "--verify", "6", "--check-widths", pair)
        self._run("--kind", "dense", "--verify", "6", "--check-widths", pair)
        self._run("--kind", "ffn", "--ep", "--check-widths", pair)
        self._run("--kind", "head", "--check-widths", pair)

    def test_verify_steps_after_a_partial_acceptance_equal_a_decode_chain(self):
        # steps in a row, each request committing a random 1 .. 6 of its 6 rows as
        # SGLang's commit does: outputs, scratch cells and the committed state equal
        # a decode chain of the same tokens after every step. The served forms first
        # (the MoE expert-major), then the row-major MoE and the dense layers
        chain = ("--verify", "6", "--chain", "200")
        self._widths("--kind", "kda", "--ep", "--expert-major", *chain)
        self._widths("--kind", "kda", "--ep", *chain)
        self._widths("--kind", "dense", *chain)

    def test_recorded_outputs_are_reproduced(self):
        # every shape listed here is in the table: one that is not fails (the check
        # records only with --record-digest)
        for shape in (
            ("--kind", "ffn", "--rows", "12", "--ep"),
            ("--kind", "kda", "--rows", "12", "--ep"),
            ("--kind", "kda", "--rows", "12", "--ep", "--verify", "6"),
            ("--kind", "dense", "--rows", "12", "--verify", "6"),
            ("--kind", "head", "--rows", "12"),
            ("--kind", "ffn", "--rows", "6", "--ep"),
            ("--kind", "kda", "--rows", "6", "--ep"),
            ("--kind", "kda", "--rows", "6", "--ep", "--verify", "6"),
            ("--kind", "dense", "--rows", "6", "--verify", "6"),
            ("--kind", "head", "--rows", "6"),
        ):
            self._run(*shape, "--digest", str(RECORDED))

    # ---- the expert-major MoE stages: every row the row-major stages' bytes
    def test_expert_major_equals_row_major_on_steered_routings(self):
        # every row the same experts, all on one rank, pairs, a pool, none shared
        self._widths("--kind", "ffn", "--ep", "--check-major")
        self._widths("--kind", "kda", "--ep", "--check-major")
        self._widths("--kind", "kda", "--ep", "--verify", "6", "--check-major")
        # every slot on the rank: units of every size on every rank
        self._widths("--kind", "ffn", "--ep-local", "--check-major")

    def test_expert_major_reproduces_the_recorded_outputs(self):
        # the digests recorded from the row-major launches
        for rows in WIDTHS:
            for shape in (("ffn",), ("kda",), ("kda", "--verify", "6")):
                self._run(
                    "--kind",
                    shape[0],
                    "--rows",
                    str(rows),
                    "--ep",
                    *shape[1:],
                    "--expert-major",
                    "--digest",
                    str(RECORDED),
                )

    def test_expert_major_launches(self):
        major = ("--ep", "--expert-major")
        self._widths("--kind", "ffn", *major, "--check-moe")
        for kind in ("ffn", "kda"):
            self._widths("--kind", kind, *major, "--pad-rows", "1", "--writes")
        self._widths("--kind", "kda", *major, "--verify", "6")
        self._widths("--kind", "kda", *major, "--layers", "4", "--replays", "20")
        self._widths("--kind", "ffn", *major, "--check-twice")
        self._widths("--kind", "kda", *major, "--verify", "6", "--check-twice")
        self._widths("--kind", "ffn", *major, "--check-rows")
        self._widths("--kind", "kda", *major, "--check-rows")
        self._widths("--kind", "kda", *major, "--verify", "6", "--check-rows")
        self._widths("--kind", "kda", *major, "--verify", "6", "--check-saturated")
        self._widths("--kind", "ffn", *major, "--check-saturated", "--launches", "100")
        pair = f"{WIDTHS[0]},{WIDTHS[1]}"
        self._run("--kind", "kda", *major, "--verify", "6", "--check-widths", pair)
        self._run("--kind", "ffn", *major, "--check-widths", pair)
        self._widths("--kind", "kda", *major, "--check-entry")

    def test_the_entry_after_a_layer_outside_the_launches(self):
        # the mixed step: x = 0, post = 1, comb = I and the streams of SGLang's layer
        self._widths("--kind", "ffn", "--ep", "--check-entry")
        self._widths("--kind", "kda", "--ep", "--check-entry")
        self._widths("--kind", "dense", "--check-entry")

    # ---- the fail-stop: a stalled wait on one rank stops the launch on every rank
    def test_no_rank_stops_while_the_stall_is_not_armed(self):
        # the control: the same launches, rank 1's with the stall compiled in at
        # site 1 and armed only after more steps than the run has
        ranks = _spawn_ranks(FAIL_STOP_WORKER, f"1:1:{STEPS + 100}")
        _report(ranks)
        self.assertEqual(_finish_problems(ranks, STEPS), [], _tails(ranks))

    def test_one_stalled_rank_stops_every_rank(self):
        ranks = _spawn_ranks(FAIL_STOP_WORKER, "1:1:3")
        _report(ranks, 1)
        self.assertEqual(_stall_problems(ranks, 1, 3), [], _tails(ranks))


if __name__ == "__main__":
    unittest.main()
