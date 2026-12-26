"""The DeepSeek-V4-Pro draft's launches on gfx950 against SGLang's ops (RFC #43949), at the
widths the draft serves (one request's block of 6 rows, and two requests' blocks: 12 rows, the
two-request template's launches; TP8), under torchrun, on a made-up, non-zero draft (no served
model is needed).

The launch chain of a draft step (``deepseek_v4/check_draft_chain.py``):

- the chain a served draft step runs, built and called as ``DraftStages`` does: the embedding
  launch, then a stage's boundary A, attention core, tail (wo_b + TP8 sum + boundary B) and
  FFN, three times, then SGLang's ``post``;
- what leaves each launch against SGLang's op on the launch's own inputs: the embedding bit
  for bit against the lookup; the boundaries against the fused mHC boundary and against the
  unfused post, pre and norm SGLang's draft stage runs there (the arithmetic the draft changes
  on purpose); the tail's sum against wo_b's rule summed over the ranks; the FFN's route
  against SGLang's rule and its output against ``aiter.fused_moe``; the attention core against
  a transcription of ``DSparkAttention.forward`` into torch (not SGLang's module, which needs
  a server's backend and KV pool);
- the chain's final hidden states and each stage's ring rows against the reference chain, as
  a coarse gate against a wrong pointer or a ring row that was not written (a chain of right
  launches drifts per cents by itself); every output of a sum over the ranks the same bytes
  on every rank; then a graph replay on the other steps, bit for bit against eager;
- on a request's ring as served (134 rows, wrapping), three blocks of one request in a row, a
  request's first positions, a window that fills inside the block and a graph capture's
  warm-up; every bound derived from where the two sides round;
- at two requests a step (``--batch 2``) the same on both requests' rows: the second request's
  block 12 positions on and on a ring slot of its own.

The sampled Markov block's launch (``deepseek_v4/check_draft_markov.py``), built and called as
the draft's sampler entry does, against SGLang's ``MarkovSampleStep`` steps on blocks at
temperature 0 and above, plain, peaked and with ties: the tokens SGLang's and the same on
every rank, the step logits SGLang's bits, the noise counter advanced once, then a graph
replay on the other blocks, bit for bit against eager. At one request a block and at two
(``--batch 2``: the two-request template's launch, the requests at temperatures of their own).

Every comparison prints its measured value next to its bound. The comparisons themselves run
without a GPU too (``--dry``): the chain's on the rules' own chain, which they must pass, and
on that chain with one tensor of a segment changed in one stage, which exactly that stage's
comparison must fail; the Markov block's on SGLang's torch step, against itself and against
changed blocks. The draft has one declared width: ``MONO_CI_QUICK_KERNELS`` shortens the
replays alone."""

import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch
from sglang.test.test_utils import CustomTestCase

TP = 8
CHECKS = Path(__file__).with_name("deepseek_v4")
REPLAYS = "10" if os.environ.get("MONO_CI_QUICK_KERNELS") else "100"


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


@unittest.skipIf(_gfx950_gpus() < TP, f"needs {TP} gfx950 GPUs")
class TestMonoDeepseekV4DraftKernels(CustomTestCase):
    def _check(self, module: str, *args: str) -> None:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc-per-node={TP}",
            f"--master-port={29740 + TP}",
            str(CHECKS / f"{module}.py"),
            "--replays",
            REPLAYS,
            *args,
        ]
        result = subprocess.run(cmd, timeout=1800)
        self.assertEqual(result.returncode, 0, f"{module} {' '.join(args)} at TP{TP}")

    def test_draft_chain(self):
        self._check("check_draft_chain")

    def test_draft_chain_at_two_requests(self):
        self._check("check_draft_chain", "--batch", "2")

    def test_draft_markov(self):
        self._check("check_draft_markov")

    def test_draft_markov_at_two_requests(self):
        self._check("check_draft_markov", "--batch", "2")


class TestMonoDeepseekV4DraftComparisons(CustomTestCase):
    def _dry(self, module: str, *args: str) -> None:
        cmd = [sys.executable, str(CHECKS / f"{module}.py"), "--dry", *args]
        result = subprocess.run(cmd, timeout=1200)
        self.assertEqual(result.returncode, 0, f"{module} --dry {' '.join(args)}")

    def test_the_chain_comparisons_see_a_changed_stage_without_a_gpu(self):
        self._dry("check_draft_chain")
        self._dry("check_draft_chain", "--batch", "2")

    def test_the_markov_comparison_sees_a_changed_block_without_a_gpu(self):
        self._dry("check_draft_markov")
        self._dry("check_draft_markov", "--batch", "2")


if __name__ == "__main__":
    unittest.main()
