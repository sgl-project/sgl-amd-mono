# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash's wide verify launch (``glm53_flash.gfx950.wide``) against torch, at
the request counts of the smallest, a middle and the largest MoE order, at TP4: each
launch the server builds (a KDA layer's, on its own and after a run's first layer
(``--t1``: the previous MoE's all-reduce and mHC write-back); a DSA layer's seams
before and after its attention), aiter's routed experts on the launch's sort against
aiter's own, and a chain of launches eager and replayed in a HIP graph. Each script
prints PASS or FAIL (``glm53_flash_wide/*.py`` say what each compares)."""

import subprocess
import sys
import unittest
from pathlib import Path

import torch
from sglang.test.test_utils import CustomTestCase

from sgl_amd_mono.glm53_flash import wide

DIR = Path(__file__).with_name("glm53_flash_wide")
REQS = ",".join(str(r) for r in (min(wide.REQ_BUCKETS), 16, max(wide.REQ_BUCKETS)))


def _moe_sort_rows() -> int:
    """The largest step whose experts aiter sorts at BM = 16, so on the launch's sort:
    32 rows by aiter's own rows; every width with SGLang's in-tree rows for the
    clamped block-FP8 experts (sgl-project/sglang#57120)."""
    from sglang.srt.utils import aiter_tuned_tables

    tuned = hasattr(aiter_tuned_tables, "FMOE_SWIGLU_LIMIT")
    return max(wide.REQ_BUCKETS) * wide.SUPPORTED_L[0] if tuned else 32


def _gfx950_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


@unittest.skipIf(_gfx950_gpus() < wide.TP, f"needs {wide.TP} gfx950 GPUs")
class TestMonoGlm53FlashWideKernels(CustomTestCase):
    def _run(self, script: str, *args: str, tp: int = 1) -> None:
        cmd = [sys.executable]
        if tp > 1:
            cmd += [
                "-m",
                "torch.distributed.run",
                f"--nproc-per-node={tp}",
                "--master-port=29640",
            ]
        cmd += [str(DIR / script), *args]
        result = subprocess.run(cmd, timeout=1800, capture_output=True, text=True)
        out = result.stdout + result.stderr
        what = f"{script} {' '.join(args)}"
        self.assertEqual(result.returncode, 0, f"{what}:\n{out[-4000:]}")
        self.assertIn("PASS", result.stdout, f"{what}:\n{out[-4000:]}")
        self.assertNotIn("FAIL", result.stdout, f"{what}:\n{out[-4000:]}")

    def test_layer_launch(self):
        self._run("layer_bench.py", "--reqs", REQS, tp=wide.TP)

    def test_layer_launch_after_a_runs_first_layer(self):
        self._run("layer_bench.py", "--reqs", REQS, "--t1", tp=wide.TP)

    def test_experts_on_the_launch_sort(self):
        # each size's experts must run on the launch's sort up to these rows and on
        # aiter's past them; the row error bound and its negative control hold where
        # the launch's sort runs
        self._run(
            "layer_bench.py",
            "--reqs",
            REQS,
            "--t1",
            "--moe",
            "--moe-sort-rows",
            str(_moe_sort_rows()),
            tp=wide.TP,
        )

    def test_chain_eager_and_replayed(self):
        self._run("chain_bench.py", "--reqs", REQS, tp=wide.TP)

    def test_dsa_seam_before_the_attention(self):
        self._run(
            "layer_bench.py", "--reqs", REQS, "--no-body", "--stop", "agate", tp=wide.TP
        )

    def test_dsa_seam_before_the_attention_after_a_moe(self):
        self._run(
            "layer_bench.py",
            "--reqs",
            REQS,
            "--no-body",
            "--stop",
            "agate",
            "--t1",
            tp=wide.TP,
        )

    def test_dsa_seam_after_the_attention(self):
        self._run(
            "layer_bench.py",
            "--reqs",
            REQS,
            "--no-body",
            "--stop",
            "route",
            "--t1",
            tp=wide.TP,
        )


if __name__ == "__main__":
    unittest.main()
