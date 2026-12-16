# SPDX-License-Identifier: Apache-2.0
"""Replay every configured DFlash2 graph, then cross the verify cap and back."""

import math
import os
import re
import tempfile
import unittest
from pathlib import Path

import requests
import torch
from muse_spark_server import ARGS, BATCHES, ENV, MODEL, WIDTHS
from sglang.srt.utils.auth import admin_auth_headers
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)
from transformers import AutoTokenizer

PROMPTS = (
    "Explain how a rainbow forms after a rainstorm.",
    "Give an example of a graph with an Eulerian path but not an Eulerian cycle.",
    "What is the difference between a Python list and a tuple?",
    "How can a baker divide a cake fairly among three people?",
    "Describe the lunar phases using the relative positions of Earth, Sun and Moon.",
    "Write an iterative algorithm to reverse a singly linked list, and prove it terminates.",
    "A bike travels 13 miles in 52 minutes. What is its average speed?",
    "Why do red and blue light travel at different speeds in glass?",
)
# The stock DFlash server averages 0.0051 (max batch 0.0101) on the same 192-token completions.
KL_BOUND = 0.02


@unittest.skipUnless(
    torch.version.hip
    and torch.cuda.device_count() >= 8
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"),
    "needs eight gfx950 GPUs",
)
class TestMuseSparkVerify(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.logs = tuple(tempfile.NamedTemporaryFile("w+") for _ in range(2))
        for f in cls.logs:
            cls.addClassCleanup(f.close)
        cls.server = popen_launch_server(
            MODEL,
            DEFAULT_URL_FOR_TEST,
            timeout=3600,
            other_args=[*ARGS, "--enable-amd-monokernel", "--decode-log-interval", "1"],
            env={**os.environ, **ENV, "SGLANG_AMD_MONO_MUSE_WIDTHS": WIDTHS},
            return_stdout_stderr=cls.logs,
        )
        cls.addClassCleanup(terminate_and_kill_process_tree, cls.server)

    def _log(self):
        return "".join(Path(f.name).read_text() for f in self.logs)

    def test_target_and_draft_routing(self):
        # A successful /generate alone would also pass with stock forwards.
        log = self._log()
        target = f"muse_spark_hip on gfx950 runs target_verify steps of batch size {list(BATCHES)} x 8 tokens"
        # Only the target reports captured routes. Check the draft's own
        # build line, which lists row counts rather than requests.
        draft = "muse_spark_dflash2_draft_hip on gfx950: widths [8, 16, 32, 64, 128, 192, 256, 320, 384, 448, 512] built"
        for rank in range(8):
            lines = [line for line in log.splitlines() if f" TP{rank} " in line]
            self.assertTrue(any(target in line for line in lines), f"target TP{rank}")
            self.assertTrue(any(draft in line for line in lines), f"draft TP{rank}")

    def _generate(self, ids, tokens):
        requests.post(
            DEFAULT_URL_FOR_TEST + "/flush_cache",
            params={"timeout": 30},
            headers=admin_auth_headers(),
            timeout=45,
        ).raise_for_status()
        r = requests.post(
            DEFAULT_URL_FOR_TEST + "/generate",
            json={
                "input_ids": ids,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": tokens,
                    "ignore_eos": True,
                },
                "return_logprob": True,
                "logprob_start_len": -1 if tokens else 0,
            },
            timeout=600,
        )
        r.raise_for_status()
        results = r.json()
        self.assertEqual(len(results), len(ids))
        return results

    def test_verify_against_prefill(self):
        tok = AutoTokenizer.from_pretrained(MODEL)
        inputs = [
            tok.encode(f"Question {i + 1}: {PROMPTS[i % len(PROMPTS)]}\nAnswer:")
            for i in range(65)
        ]
        for batch in (*BATCHES, 65, 64):
            with self.subTest(batch=batch):
                graph = re.compile(
                    rf"Decode batch, #running-req: {batch}, .*cuda graph: True"
                )
                before = len(graph.findall(self._log()))
                outputs = self._generate(inputs[:batch], 192)
                self.assertGreater(len(graph.findall(self._log())), before)
                ids = [x + result["output_ids"] for x, result in zip(inputs, outputs)]
                scored = self._generate(ids, 0)
                # Same sampled-token estimator as sglang.test.kl_test_utils.
                kl = []
                for generated, replay in zip(outputs, scored):
                    meta = generated["meta_info"]
                    self.assertGreater(meta["spec_verify_ct"], 0)
                    actual = meta["output_token_logprobs"]
                    reference = replay["meta_info"]["input_token_logprobs"][-192:]
                    self.assertEqual(len(actual), 192)
                    self.assertEqual([t[1] for t in actual], [t[1] for t in reference])
                    for a, b in zip(actual, reference):
                        d = b[0] - a[0]
                        kl.append(math.expm1(d) - d)
                self.assertLess(sum(kl) / len(kl), KL_BOUND)
