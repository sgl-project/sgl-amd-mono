# SPDX-License-Identifier: Apache-2.0
"""The gfx942 (MI300X) launches of MiniMax-M3.1-Flash against SGLang's own ops, at one
rank and at four: ``minimax_m31/gfx942_four.py`` with the candidates of
``minimax_m31/gfx942_launches.py``, which build the launches through the forward's own
classes and call them as its step calls them. A whole layer as its four launches (at
one rank only: at four ranks the four run as what each served launch is held
against); and the launches a served step runs, built as a serving process builds
them (alone, with the step's two ends as launches): one a layer from its sparse
attention to the next layer's block selection (a MoE layer's, which first checks
itself as at a server's load, and a dense one's), the last layer's with the model's
norm, and the step's entry.

Every output and every cache row a launch writes is SGLang's bytes at every width;
a request's rows do not depend on the step's other requests; a CUDA graph a width
replays over four steps, each held to SGLang's own ops run eagerly; the one launch
gives what the launches it replaces give. Router scores made to tie, inside a row's
top 4 and across their end, go to SGLang's experts in SGLang's order: a tie to the
lower expert. A launch's result shown to the check with one thing wrong on purpose
(zeros for the shared expert or a dense layer's MLP, embeddings one bit off) is
rejected: the comparisons a launch's defect would fail are live. With the checkpoint
(``MINIMAX_M31_FLASH_QUARK_MODEL_PATH``, a directory) the same on its weights.

A wave of a workgroup made to read late where a barrier keeps the next round's stores
off what the round reads (a build of the MoE layer's launch for tests) changes no
byte; the same launch built without that barrier is rejected, at each such point.

A step whose first row is padding, in the FFN launch of the four at one rank
(``minimax_m31/gfx942_mid_bound.py``): the routed experts' lanes without a row store
past the end of MID, the scratch region ``y`` starts behind, and that row's picks
of ``y``, which no task writes, stay as they were filled before the launch.

A stall injected into one rank's wait for the other ranks stops every rank
(``...Stop``). A stop ends each rank with a deliberate GPU memory fault: run that
class on cards nothing else uses."""

import importlib.util
import os
import resource
import subprocess
import sys
import unittest
from pathlib import Path

import torch
from sglang.srt.utils import kill_process_tree
from sglang.test.test_utils import CustomTestCase

HERE = Path(__file__).with_name("minimax_m31")
CHECK = HERE / "gfx942_four.py"
LAUNCHES = HERE / "gfx942_launches.py"
MID_BOUND = HERE / "gfx942_mid_bound.py"
QUICK = os.environ.get("MONO_CI_QUICK_KERNELS") == "1"
# the checkpoint, under the name the serving recipe reads: these runs read it from
# a directory, and the default (its Hugging Face name) is none
MODEL_ENV = "MINIMAX_M31_FLASH_QUARK_MODEL_PATH"
MODEL = os.environ.get(MODEL_ENV, "amd/MiniMax-M3.1-Flash-Quark-MXFP4")
NO_CHECKPOINT = f"needs {MODEL_ENV} set to the checkpoint's directory"
TP = 4
TIMEOUT_S = 1800  # one run of the check program
DEADLINE_S = 10.0  # a stalled wait's deadline in the fail-stop tests
# launch -> (the segment's arguments, the one launch, the launches it replaces, the
# record its result shown wrong on purpose is refused by)
LAUNCHED = {
    "a MoE layer": (("--segment", "span"), "span_whole", "span_four", "|out"),
    "a dense layer": (
        ("--segment", "span", "--dense"),
        "span_whole",
        "span_four",
        "|out",
    ),
    "the last layer": (("--segment", "last"), "last", "last_four", "|out"),
    "the entry": (("--segment", "entry"), "entry", "entry_four", "|res_new"),
}
# a wave made to read late (``--lag``): the widest step, at the edge contexts
LAGGED = ("--widths", "32", "--contexts", "edge", "--checks", "compare")
# a point where a barrier guards a read (``gfx942/sync.LAG_POINTS``) -> the record
# that refuses the launch built without that barrier
LAG_REFUSED = ((1, "|attn"), (2, "|q"), (3, "|out"), (4, "|routed"))
# router scores made to tie (``--ties``): the widths' steps and a graph's replays
TIED = ("--ties", "--checks", "compare,graph")


def _gfx942_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx942" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


def _widths(rows: bool = False) -> str:
    """Every width, or with MONO_CI_QUICK_KERNELS=1 one of each group of widths
    (SGLang splits a row's attention one way at 8 and 16 rows, another at 24 and
    32); ``rows``: and a second one of the first group, for the rows check."""
    if not QUICK:
        return "8,16,24,32"
    return "8,16,24" if rows else "8,24"


def _waits(name: str) -> tuple:
    """The waits on the other ranks of a launch, in the order the launch meets them,
    as the candidates' file numbers them for ``--fault``."""
    spec = importlib.util.spec_from_file_location("gfx942_launches", LAUNCHES)
    launches = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launches)
    segment, one, _, _ = LAUNCHED[name]
    return tuple(launches.fault_sites(one, dense="--dense" in segment))


def _piped_cores() -> bool:
    return Path("/proc/sys/kernel/core_pattern").read_text().startswith("|")


def _core_limit() -> tuple:
    """The core limit of a fail-stop run: a rank the fault ends leaves no core. Where
    cores go to a pipe the kernel feeds it whatever the limit says, 0 included, and
    drops the dump only at a limit of 1 byte; anywhere else the limit is 0."""
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
    soft = 1 if _piped_cores() else 0
    if hard != resource.RLIM_INFINITY:
        soft = min(soft, hard)
    return soft, hard


class _Launches(CustomTestCase):
    """One run of the check program a call."""

    RANKS = ()

    def _run(self, *args, limit=None, program=CHECK):
        """(the command, the run's exit code, what it printed): the output is shown
        as it is, after the run. A run past TIMEOUT_S, or one the test is
        interrupted in, is killed with the processes it started: the ranks are its
        children, and left behind they keep their cards. ``program``: the program
        run, the check program unless another is given."""
        cmd = [sys.executable, str(program), *self.RANKS, *args]
        env = {**os.environ, "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"}
        process = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            preexec_fn=(
                (lambda: resource.setrlimit(resource.RLIMIT_CORE, limit))
                if limit
                else None
            ),
        )
        said = ""
        try:
            said, _ = process.communicate(timeout=TIMEOUT_S)
        except BaseException:
            kill_process_tree(process.pid)
            said, _ = process.communicate()
            raise
        finally:
            sys.stdout.write(said)
            sys.stdout.flush()
        return cmd, process.returncode, said

    def _check(self, *args, rejects: str = "") -> None:
        if rejects:
            args += ("--expect-reject", rejects)
        cmd, code, _ = self._run(*args)
        self.assertEqual(code, 0, " ".join(cmd[2:]))

    def _launch(self, name: str, *args, wrong: bool = False) -> None:
        segment, one, four, refused = LAUNCHED[name]
        if wrong:
            self._check(
                *segment, "--candidate", f"{LAUNCHES}:{one}_wrong", "--contexts", "edge",
                "--widths", "8,16", "--checks", "compare", rejects=refused,
            )  # fmt: skip
        else:
            self._check(
                *segment, "--candidate", f"{LAUNCHES}:{one}",
                "--against", f"{LAUNCHES}:{four}", *args,
            )  # fmt: skip

    def _every_check(self, name: str) -> None:
        # the program's defaults: compare, twice, rows and graph, by SGLang's bytes,
        # at the edge contexts and at 30000 tokens
        self._launch(name, "--widths", _widths(rows=True))

    def _checkpoint(self, name: str, *args) -> None:
        self._launch(
            name, "--weights", "real", *args, "--widths", _widths(),
            "--checks", "compare,twice",
        )  # fmt: skip


@unittest.skipIf(_gfx942_gpus() < 1, "needs a gfx942 GPU")
class TestMonoMinimaxM31Gfx942LaunchesOneRank(_Launches):
    """The launches' one-rank keys, on one card."""

    RANKS = ("--tp", "1")

    def test_a_whole_layer_as_its_four_launches_is_sglangs(self):
        self._check(
            "--segment", "layer", "--candidate", f"{LAUNCHES}:layer",
            "--widths", _widths(rows=True),
        )  # fmt: skip

    def test_a_moe_layers_launch_is_sglangs(self):
        self._every_check("a MoE layer")

    def test_a_dense_layers_launch_is_sglangs(self):
        self._every_check("a dense layer")

    def test_the_last_layers_launch_is_sglangs(self):
        self._every_check("the last layer")

    def test_the_entrys_launch_is_sglangs(self):
        self._every_check("the entry")

    def test_tied_router_scores_go_to_the_lower_expert(self):
        # every row's router scores tie inside its top 4 and across their end: the
        # launch's experts, their order and their weights are SGLang's
        self._launch("a MoE layer", *TIED, "--widths", _widths())

    def test_results_shown_wrong_on_purpose_are_rejected(self):
        self._check(
            "--segment", "layer", "--candidate", f"{LAUNCHES}:layer_wrong",
            "--contexts", "edge", "--widths", "8,16", "--checks", "compare",
            rejects="|out",
        )  # fmt: skip
        for name in LAUNCHED:
            self._launch(name, wrong=True)

    def test_a_spoilt_guard_fails_the_fences_record_and_the_run(self):
        # one byte of a guard of the fence spoilt ahead of a launch, as a store one
        # byte short of a buffer would leave it: the fence's record fails, and with
        # it the run, also one that expects another record's rejection
        spoilt = (
            "--segment", "layer", "--contexts", "edge", "--widths", "8,16",
            "--checks", "compare",
        )  # fmt: skip
        self._check(
            *spoilt, "--candidate", f"{LAUNCHES}:layer_spoilt", rejects="guard.looks"
        )
        for name, more in (
            ("layer_spoilt", ()),
            ("layer_wrong_spoilt", ("--expect-reject", "|out")),
        ):
            cmd, code, said = self._run(
                *spoilt, "--candidate", f"{LAUNCHES}:{name}", *more
            )
            self.assertEqual(code, 1, " ".join(cmd[2:]))
            self.assertIn("FOUR VERDICT FAIL", said)
            self.assertIn("WROTE OUTSIDE", said)

    def test_a_padded_first_row_leaves_its_picks_of_y_alone(self):
        # the FFN launch of the four: the routed experts' lanes without a row store
        # past MID, where Y starts, and the buffer descriptor's bound drops the store
        cmd, code, _ = self._run("--widths", _widths(), program=MID_BOUND)
        self.assertEqual(code, 0, " ".join(cmd[1:]))

    # (the entry's checkpoint run is the four ranks': a rank's vocabulary shard)
    @unittest.skipUnless(os.path.isdir(MODEL), NO_CHECKPOINT)
    def test_the_checkpoints_moe_layer(self):
        # layer 5 with layer 6's front
        self._checkpoint("a MoE layer", "--layer", "5", "--contexts", "30000")

    @unittest.skipUnless(os.path.isdir(MODEL), NO_CHECKPOINT)
    def test_the_checkpoints_last_layer(self):
        # the last layer with the model's norm
        self._checkpoint("the last layer", "--layer", "59", "--contexts", "30000")


@unittest.skipIf(_gfx942_gpus() < TP, "needs 4 gfx942 GPUs")
class TestMonoMinimaxM31Gfx942LaunchesFourRanks(_Launches):
    """Four processes, one a rank and a card; one run of the check program a test."""

    def test_a_moe_layers_launch_is_sglangs(self):
        self._every_check("a MoE layer")

    def test_a_dense_layers_launch_is_sglangs(self):
        self._every_check("a dense layer")

    def test_the_last_layers_launch_is_sglangs(self):
        self._every_check("the last layer")

    def test_the_entrys_launch_is_sglangs(self):
        self._every_check("the entry")

    def test_tied_router_scores_go_to_the_lower_expert(self):
        self._launch("a MoE layer", *TIED, "--widths", _widths())

    def test_a_moe_layers_result_shown_wrong_on_purpose_is_rejected(self):
        self._launch("a MoE layer", wrong=True)

    def test_a_dense_layers_result_shown_wrong_on_purpose_is_rejected(self):
        self._launch("a dense layer", wrong=True)

    def test_the_last_layers_result_shown_wrong_on_purpose_is_rejected(self):
        self._launch("the last layer", wrong=True)

    def test_the_entrys_result_shown_wrong_on_purpose_is_rejected(self):
        self._launch("the entry", wrong=True)

    def test_a_lagging_wave_changes_nothing(self):
        # a wave reads late at every point where a barrier guards the read: every
        # record is SGLang's bytes, as without it
        self._launch("a MoE layer", *LAGGED, "--lag", "1")
        # the same at one point, built without that point's barrier: the late wave
        # reads what the next round stored, and the check refuses the launch
        segment, one, _, _ = LAUNCHED["a MoE layer"]
        for point, refused in LAG_REFUSED:
            self._check(
                *segment, "--candidate", f"{LAUNCHES}:{one}", *LAGGED,
                "--lag", f"2:{point}", rejects=refused,
            )  # fmt: skip

    @unittest.skipUnless(os.path.isdir(MODEL), NO_CHECKPOINT)
    def test_the_checkpoints_moe_layer(self):
        self._checkpoint("a MoE layer", "--layer", "5", "--contexts", "30000")

    @unittest.skipUnless(os.path.isdir(MODEL), NO_CHECKPOINT)
    def test_the_checkpoints_last_layer(self):
        self._checkpoint("the last layer", "--layer", "59", "--contexts", "30000")

    @unittest.skipUnless(os.path.isdir(MODEL), NO_CHECKPOINT)
    def test_the_checkpoints_entry(self):
        # a rank's shard of the checkpoint's vocabulary, with layer 0's front
        self._checkpoint("the entry", "--contexts", "edge")


@unittest.skipIf(_gfx942_gpus() < TP, "needs 4 gfx942 GPUs")
class TestMonoMinimaxM31Gfx942LaunchesStop(_Launches):
    """A wait for the other ranks that stalls on one rank: every rank stops, in time.
    A stop is a deliberate GPU memory fault on every card of the run."""

    def _stall(self, name: str, rank: int, site: int, after: int, rows: int, stop=1):
        segment, one, _, _ = LAUNCHED[name]
        return self._run(
            *segment, "--candidate", f"{LAUNCHES}:{one}", "--widths", str(rows),
            "--contexts", "30000", "--fault", f"{rank}:{site}:{after}",
            "--stop", str(stop), "--failstop", "--deadline", str(DEADLINE_S),
            limit=_core_limit(),
        )  # fmt: skip

    def _stops(self, name: str, late_rows: int = 8) -> None:
        self.assertFalse(
            _piped_cores() and _core_limit()[0] != 1,
            "cores go to a pipe and the core limit cannot be 1 byte here (the hard "
            "limit is 0): every rank the fault ends would feed the pipe its dump. "
            "Start the container with --ulimit core=1",
        )
        waits = _waits(name)
        first, last = waits[0], waits[-1]
        # early in a launch: the other ranks stop at the same wait
        cmd, code, _ = self._stall(name, 1, first, 2, 8)
        self.assertEqual(code, 0, " ".join(cmd[2:]))
        # at its last wait for them (or its only one, at another width): they finish
        # that launch and stop at their next
        if last != first or late_rows != 8:
            rank = 3 if late_rows == 8 else 2
            cmd, code, _ = self._stall(name, rank, last, 1, late_rows)
            self.assertEqual(code, 0, " ".join(cmd[2:]))

    def test_a_stall_in_a_moe_layers_launch_stops_every_rank(self):
        self._stops("a MoE layer")

    def test_a_stall_in_a_dense_layers_launch_stops_every_rank(self):
        self._stops("a dense layer", late_rows=16)

    def test_a_stall_in_the_last_layers_launch_stops_every_rank(self):
        self._stops("the last layer")

    def test_a_stall_in_the_entrys_launch_stops_every_rank(self):
        self._stops("the entry", late_rows=16)

    def test_a_launch_that_runs_on_is_told_from_one_that_stops(self):
        # the same stall with the launch built to run on (an error word; no fault,
        # so no core either): every rank must be reported as one that ran on, and
        # the run must fail
        first = _waits("a MoE layer")[0]
        cmd, code, said = self._stall("a MoE layer", 1, first, 2, 8, stop=0)
        ran_on = [
            line
            for line in said.splitlines()
            if line.startswith("FAILSTOP rank ") and "RAN ON" in line
        ]
        self.assertEqual((code, len(ran_on)), (1, TP), " ".join(cmd[2:]))


if __name__ == "__main__":
    unittest.main()
