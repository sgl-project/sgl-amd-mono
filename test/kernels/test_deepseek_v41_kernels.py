"""The DeepSeek-V4.1 gfx950 monokernels against SGLang's ops (RFC #43949).

Each ``deepseek_v41/check_*.py`` (K1, K2, the FFN launch on both routes, the sampled Markov block)
under torchrun at TP2 and TP4: outputs within the spec's bound, bitwise graph replays with every
rank agreeing; and ``check_glue.py`` (the step glue) on one GPU."""

import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from sglang.test.test_utils import CustomTestCase


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


CHECKS = Path(__file__).with_name("deepseek_v41")
# The PR test (MONO_CI_QUICK_KERNELS=1) runs K1, K2 and the target FFN launch at
# these widths, not all 48: both edges, each side of the pad row (from 6) and of
# token parallel (from 12), and a two-request verify step. The draft route keeps
# its own 8 widths (DRAFT_WIDTHS). The nightly runs every width.
QUICK_WIDTHS = "1,2,5,6,7,11,12,13,24,47,48"
# --skewed (every row on the same six experts): widths where the down rounds are pipelined
# and a skewed round outgrows the pipe's LDS block (test_deepseek_v41_tuned.py)
SKEWED_WIDTHS = "13,18,24,36,48"


def _widths() -> tuple:
    return ("--widths", QUICK_WIDTHS) if os.environ.get("MONO_CI_QUICK_KERNELS") else ()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipIf(_gfx950_gpus() < 4, "needs 4 gfx950 GPUs")
class TestMonoDeepseekV41Kernels(CustomTestCase):
    def _check(self, module: str, *args: str) -> None:
        for tp in (2, 4):
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nproc-per-node={tp}",
                f"--master-port={29600 + tp}",
                str(CHECKS / f"{module}.py"),
                *args,
            ]
            result = subprocess.run(cmd, timeout=1800)
            self.assertEqual(result.returncode, 0, f"{module} at TP{tp}")

    def test_ffn_launch(self):
        self._check("check_ffn", "--replays", "200", *_widths())

    def test_ffn_launch_draft_route(self):
        self._check("check_ffn", "--replays", "100", "--draft")

    def test_k1(self):
        self._check("check_k1", "--trials", "2", *_widths())

    def test_k1_preshuffled(self):
        self._check("check_k1", "--trials", "2", "--shuffled", *_widths())

    def test_k2(self):
        self._check("check_k2", "--replays", "100", *_widths())

    def test_k2_preshuffled(self):
        self._check("check_k2", "--replays", "100", "--shuffled", *_widths())

    def test_sampled_markov_block(self):
        self._check("check_markov", "--replays", "20")

    def test_step_glue(self):
        cmd = [sys.executable, str(CHECKS / "check_glue.py"), "--trials", "8"]
        self.assertEqual(subprocess.run(cmd, timeout=1800).returncode, 0, "check_glue")


@unittest.skipIf(_gfx950_gpus() < 2, "needs 2 gfx950 GPUs")
class TestMonoDeepseekV41Tuned(CustomTestCase):
    """The tuned K1 / K2 builds (TP2, ``MonoBuild.tuned``) against the generic ones
    (``--generic``): every output byte equal on the same inputs, at every width (each
    check's own tests run too, on both)."""

    def _same(self, module: str, stem: str, *args: str, tp: int = 2) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ("tuned", "generic"):
                cmd = [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    f"--nproc-per-node={tp}",
                    f"--master-port={_free_port()}",
                    str(CHECKS / f"{module}.py"),
                    *args,
                    "--dump",
                    os.path.join(tmp, arm),
                    *(("--generic",) if arm == "generic" else ()),
                ]
                result = subprocess.run(cmd, timeout=3600)
                self.assertEqual(result.returncode, 0, f"{module} {arm} at TP{tp}")
            for rank in range(tp):
                name = f"{stem}_rank{rank}.pt"
                tuned = torch.load(os.path.join(tmp, "tuned", name))
                generic = torch.load(os.path.join(tmp, "generic", name))
                self.assertEqual(sorted(tuned), sorted(generic))
                self.assertTrue(tuned)
                differ = [
                    k
                    for k in tuned
                    if not torch.equal(
                        tuned[k].contiguous().view(torch.uint8),
                        generic[k].contiguous().view(torch.uint8),
                    )
                ]
                self.assertEqual(differ, [], f"rank {rank}: tuned != generic")

    def test_k1_tuned_matches_generic(self):
        self._same("check_k1", "k1", "--trials", "1", *_widths())

    def test_k2_tuned_matches_generic(self):
        self._same("check_k2", "k2", "--replays", "50", *_widths())

    def test_k2_tuned_matches_generic_skewed(self):
        # every row on the same six experts: the pipelined down rounds outgrow their LDS
        # block and read MID directly (``down_slot`` without ``r0``)
        self._same(
            "check_k2", "k2", "--replays", "20", "--widths", SKEWED_WIDTHS, "--skewed"
        )


@unittest.skipIf(_gfx950_gpus() < 4, "needs 4 gfx950 GPUs")
class TestMonoDeepseekV41TP4(CustomTestCase):
    """The TP4 target builds' flag copies and head-weight helpers (``MonoBuild.tuned_tp4``)
    against the generic ones (``--generic``): every output byte equal on the same inputs."""

    _same = TestMonoDeepseekV41Tuned._same

    def test_k1_tp4_matches_generic(self):
        self._same("check_k1", "k1", "--trials", "1", *_widths(), tp=4)

    def test_k2_tp4_matches_generic(self):
        self._same("check_k2", "k2", "--replays", "50", *_widths(), tp=4)

    def test_k2_k1_merged_matches_separate(self):
        # the merged K2(l) + K1(l+1) launch (TP4, 6 rows) against two launches, bit for bit
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nproc-per-node=4",
                f"--master-port={_free_port()}",
                str(CHECKS / "check_merge.py"),
            ],
            timeout=3600,
        )
        self.assertEqual(result.returncode, 0, "check_merge at TP4")


if __name__ == "__main__":
    unittest.main()
