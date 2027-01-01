# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash DSpark draft's gfx942 (MI300X) launches at TP4 against
SGLang's own ops on the same inputs (``minimax_m31/gfx942_draft.py`` under torchrun),
at every width the spec declares (7, 14, 21 and 28 rows): each stage of a layer launch,
the entry launch, a whole draft step and the KV write after a verify step are SGLang's
bytes; a request's rows do not depend on the step's other requests, a graph's padding
request among them; a graph of each width replays the eager launch on another step's
values; inputs that are not ordinary numbers give SGLang's bytes. With the checkpoint
(``MINIMAX_M31_FLASH_QUARK_MODEL_PATH``, a directory) the same on its draft layers. A
stall injected into one rank's wait stops every rank."""

import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import torch
from sglang.test.test_utils import CustomTestCase

CHECK = Path(__file__).with_name("minimax_m31") / "gfx942_draft.py"
WIDTHS = (7, 14, 21, 28)
# a layer whose launch ends in the next layer's q / k / v, and the last layer
LAYERS = (0, 4)
QUICK = os.environ.get("MONO_CI_QUICK_KERNELS") == "1"
# the checkpoint, under the name the serving recipe reads
MODEL = os.environ.get(
    "MINIMAX_M31_FLASH_QUARK_MODEL_PATH", "amd/MiniMax-M3.1-Flash-Quark-MXFP4"
)
TP = 4
LAUNCHES = 12  # a clean run's launches; more than the latest injected `after`
DEADLINE_S = 6.0  # the workers' wait deadline in the fail-stop test
# host slack over one deadline for a peer to see the flag and tear down
STOP_MARGIN_S = 15.0


def _gfx942_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx942" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


def _piped_cores() -> bool:
    return Path("/proc/sys/kernel/core_pattern").read_text().startswith("|")


def _core_limit() -> tuple:
    """The core limit of a fail-stop worker: a rank the fault ends leaves no core.
    Where cores go to a pipe the kernel feeds it whatever the limit says, 0 included,
    and drops the dump only at a limit of 1 byte; anywhere else the limit is 0."""
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
    soft = 1 if _piped_cores() else 0
    if hard != resource.RLIM_INFINITY:
        soft = min(soft, hard)
    return soft, hard


@unittest.skipIf(_gfx942_gpus() < TP, "needs 4 gfx942 GPUs")
class TestMonoMinimaxM31Gfx942Draft(CustomTestCase):
    def _run(self, check: str, *args) -> None:
        args = [str(a) for a in args]
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc-per-node={TP}",
            "--master-port=29642",
            str(CHECK),
            "--check",
            check,
            *args,
        ]
        result = subprocess.run(cmd, timeout=1800)
        self.assertEqual(result.returncode, 0, f"{check} {' '.join(args)}")

    @staticmethod
    def _widths(widths=WIDTHS):
        """Every width, or with MONO_CI_QUICK_KERNELS=1 the narrowest and the widest."""
        return (widths[0], widths[-1]) if QUICK else widths

    def test_each_stage_of_a_layer_launch_is_sglangs(self):
        for rows in self._widths():
            for layer in LAYERS:
                self._run("stages", "--rows", rows, "--layer", layer)

    def test_the_entry_launch_is_sglangs(self):
        for rows in self._widths():
            self._run("entry", "--rows", rows)

    def test_a_step_twice_gives_the_same_bytes(self):
        for layer in LAYERS:
            self._run("twice", "--rows", WIDTHS[-1], "--layer", layer)

    def test_a_requests_rows_do_not_depend_on_the_other_requests(self):
        for rows in self._widths(WIDTHS[1:]):
            for layer in LAYERS:
                self._run("rows", "--rows", rows, "--layer", layer)

    def test_a_padding_request_leaves_the_other_requests_alone(self):
        for rows in self._widths(WIDTHS[1:]):
            for layer in LAYERS:
                self._run("pad", "--rows", rows, "--layer", layer)

    def test_graph_replays_equal_the_eager_launch_at_every_width(self):
        # a graph of 7 rows and one of the width, replayed in turn
        for rows in self._widths():
            for layer in LAYERS:
                self._run("replay", "--rows", rows, "--layer", layer)

    def test_values_that_are_not_numbers_give_sglangs_bytes(self):
        for layer in LAYERS:
            self._run("special", "--rows", 14, "--layer", layer)

    def test_a_position_table_past_4_gib(self):
        # the requests' rows of req_to_token lie where a 32-bit byte offset ends
        self._run("table", "--rows", 14, "--layer", 0)

    def test_a_whole_draft_step_is_sglangs(self):
        for rows in self._widths():
            self._run("model", "--rows", rows)

    def test_the_kv_write_is_sglangs(self):
        for rows in self._widths():
            self._run("kv", "--rows", rows)

    @unittest.skipUnless(os.path.isdir(MODEL), f"needs the checkpoint at {MODEL}")
    def test_the_checkpoints_draft_layers(self):
        for rows in self._widths():
            for layer in LAYERS:
                self._run(
                    "stages", "--rows", rows, "--layer", layer, "--weights", "real"
                )
            self._run("model", "--rows", rows, "--weights", "real")
            self._run("kv", "--rows", rows, "--weights", "real")

    # ---------------------------------------------------------------- the fail-stop
    def _spawn(self, fault, hard_timeout):
        """One worker a rank, each waited for on its own: a torchrun-style launcher
        tears the group down when a rank dies, which would hide whether each rank
        stopped by itself. Returns per-rank dicts of the stop time in seconds from
        the spawn (absent for a rank killed at the hang limit), the return code and
        the finished launches."""
        progress = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, progress, ignore_errors=True)
        env = {**os.environ, "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"}
        if fault:
            env["SGLANG_AMD_MONO_FAULT_INJECT"] = fault  # rank:site:after
        limit = _core_limit()
        procs = {}
        for r in range(TP):
            procs[r] = subprocess.Popen(
                [sys.executable, str(CHECK), "--check", "stall",
                 "--rows", "7", "--layer", "0", "--stop", "1",
                 "--deadline", str(DEADLINE_S), "--launches", str(LAUNCHES),
                 "--rank", str(r), "--init-file", str(progress / "init"),
                 "--progress", str(progress)],
                env=env,
                preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, limit),
            )  # fmt: skip
        t0 = time.monotonic()
        stop = {}
        while len(stop) < TP and time.monotonic() - t0 < hard_timeout:
            for r, p in procs.items():
                if r not in stop and p.poll() is not None:
                    stop[r] = time.monotonic() - t0
            time.sleep(0.1)
        # the hang limit only: a rank that never stopped is killed
        for r, p in procs.items():
            if r not in stop:
                p.kill()
                p.wait()
        done = {}
        for r in range(TP):
            f = progress / f"rank{r}.log"
            done[r] = sum(1 for _ in open(f)) if f.exists() else 0
        rc = {r: procs[r].returncode for r in range(TP)}
        return stop, rc, done

    def test_a_clean_run_finishes_on_every_rank(self):
        stop, rc, done = self._spawn(None, hard_timeout=900)
        self.assertEqual(set(stop), set(range(TP)), "a rank hung on the clean run")
        for r in range(TP):
            self.assertEqual(rc[r], 0, f"rank {r} clean exit {rc[r]}")
            self.assertEqual(done[r], LAUNCHES, f"rank {r} did {done[r]} launches")

    def test_a_stall_on_one_rank_stops_every_rank(self):
        self.assertFalse(
            _piped_cores() and _core_limit()[0] != 1,
            "cores go to a pipe and the core limit cannot be 1 byte here (the hard "
            "limit is 0): every rank the fault ends would feed the pipe its dump. "
            "Start the container with --ulimit core=1",
        )
        # rank 1's wait stalls: for its own workgroups' window slices (site 1), then
        # for the ranks' partial sums of o_proj (site 4); early and late in the run
        for site, after in ((1, 3), (4, 6)):
            tag = f"site {site} after {after}"
            stop, rc, done = self._spawn(f"1:{site}:{after}", hard_timeout=420)
            self.assertEqual(
                set(stop),
                set(range(TP)),
                f"{tag}: a rank hung {sorted(set(range(TP)) - set(stop))}",
            )
            for r in range(TP):
                self.assertGreaterEqual(
                    done[r], after, f"{tag}: rank {r} ran {done[r]} < {after}"
                )
                self.assertLess(
                    done[r], LAUNCHES, f"{tag}: rank {r} finished all {done[r]}"
                )
                self.assertNotEqual(rc[r], 0, f"{tag}: rank {r} exited 0")
            bound = stop[1] + DEADLINE_S + STOP_MARGIN_S  # the stalled rank is rank 1
            for r in range(TP):
                self.assertLessEqual(
                    stop[r],
                    bound,
                    f"{tag}: rank {r} stopped at {stop[r]:.1f}s > {bound:.1f}s",
                )


if __name__ == "__main__":
    unittest.main()
