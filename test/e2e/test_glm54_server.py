# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 with --enable-amd-monokernel on MI350X or MI355X (RFC #43949), the MXFP4
checkpoint at TP4 or the MXFP8 one at TP8 (``glm54_server.py``): MTP verify steps of 1 to 3
requests (4 to 12 rows; TP8: to 4, 16 rows) and the NextN draft's steps on the launches,
more requests on SGLang's forward, with requests joining and leaving a batch that steps
past the widths and back (a short GSM8K run and the draft's accept length, for
gross failures); their tokens scored again by prefill (KL consistency); each pass, the
second cycle's included, the tail and each draft step against SGLang's, in verify steps of
4 and 6 rows a request and in decode steps; and a fault on one rank that stops the server
before any token of the failed step is sent."""

import os
import re
import tempfile
import time
import unittest
from types import SimpleNamespace

import requests
from glm54_server import ARGS, BASE, ENV, MODEL, REQUESTS, mtp
from prefill_match import assert_matches_prefill
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

LAUNCH_TIMEOUT = 3600
# For gross failures: SGLang's own forward scores about 0.97 on GSM8K (thinking on), and
# its draft's accept length on text is about 3 of 4
GSM8K_BOUND = 0.90
ACCEPT_BOUND = 2.2
KL_BOUND = 0.12
# the counts of requests whose verify steps run on the launches
ROUTED = range(1, REQUESTS + 1)
# passes 54 to 81 are the second cycle's
SECOND_CYCLE = range(54, 82)


def _launch(args, extra_env=None, log=None):
    return popen_launch_server(
        MODEL,
        DEFAULT_URL_FOR_TEST,
        timeout=LAUNCH_TIMEOUT,
        other_args=[*args, "--enable-amd-monokernel"],
        env={
            **os.environ,
            # a stopped server's crash dumps can outlast the wait for its stop
            "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
            **ENV,
            **(extra_env or {}),
        },
        return_stdout_stderr=log,
    )


def _logs():
    return tuple(tempfile.NamedTemporaryFile("w+", suffix=s) for s in (".out", ".err"))


def _read(log):
    for f in log:
        f.seek(0)
    return "".join(f.read() for f in log)


class TestMonokernelMtp(CustomTestCase):
    process = None

    @classmethod
    def setUpClass(cls):
        cls.log = _logs()
        cls.process = _launch([*ARGS, "--watchdog-timeout", "1200"], log=cls.log)

    @classmethod
    def tearDownClass(cls):
        if cls.process is not None:
            terminate_and_kill_process_tree(cls.process)
        for f in cls.log:
            f.close()

    def test_gsm8k_and_accept_length_past_the_largest_width(self):
        # 8 requests run at a time: the batch steps past ``ROUTED`` as it fills, and back
        # as it drains. A row that attends the wrong keys of its draft chain lowers
        # the accept length before the score
        metrics = run_sgl_eval(
            SimpleNamespace(
                base_url=DEFAULT_URL_FOR_TEST,
                model=MODEL,
                eval_name="gsm8k",
                num_examples=200,
                num_threads=8,
                max_tokens=32768,
                temperature=1.0,
                top_p=0.95,
                seed=42,
                sgl_eval_thinking=True,
            )
        )
        info = requests.get(DEFAULT_URL_FOR_TEST + "/server_info").json()
        accept = info["internal_states"][0]["avg_spec_accept_length"]
        print(f"{metrics=} {accept=}")
        self.assertGreater(metrics["score"], GSM8K_BOUND)
        self.assertGreater(accept, ACCEPT_BOUND)

    def test_routed_steps_match_prefill(self):
        # ``ROUTED`` on the launches, one request more on SGLang's forward
        for batch in (*ROUTED, REQUESTS + 1):
            requests.post(DEFAULT_URL_FOR_TEST + "/flush_cache").raise_for_status()
            assert_matches_prefill(
                MODEL, KL_BOUND, batch, max_new_tokens=512, trust_remote_code=True
            )
        # the target's verify graphs, and the draft's extend and decode steps
        log = _read(self.log)
        # SGLang's line lists the steps within the spec's widths, 16 rows at both TP
        # sizes; the package's own names those this TP size's launches do not take
        self.assertIn(
            "glm54_hip on gfx950 runs target_verify steps of batch size [1, 2, 3, 4] x 4",
            log,
        )
        last = 4 * REQUESTS
        fallback = "" if last == 16 else ", the routed steps of [16] rows too"
        self.assertRegex(
            log,
            f"steps of more than {last} rows run SGLang's forward"
            + re.escape(fallback)
            + "\n",
        )
        steps = re.findall(r"runs the MTP draft step \('(\w+)', (\d+), (\d+)\)", log)
        want = {("DRAFT_EXTEND_V2", str(n), str(4 * n)) for n in ROUTED}
        want |= {("DECODE", str(n), str(n)) for n in ROUTED}
        self.assertLessEqual(want, set(steps))


class TestMonokernelCheck(CustomTestCase):
    """SGLANG_AMD_MONO_CHECK (eager): every pass of a routed step against SGLang's layer
    on the same input."""

    def test_each_verify_pass_within_its_numerics(self):
        # past 2048 keys, where the indexer selects, and the 128 of the second's window
        batches = [(n, 200) for n in ROUTED]
        self._check(ARGS, batches, rows=[4 * n for n in ROUTED], draft_steps=3)

    def test_each_verify_pass_of_six_rows_a_request(self):
        self._check([*BASE, *mtp(6)], ((1, 200), (2, 200)), rows=(6, 12), draft_steps=5)

    def test_each_decode_pass_within_its_numerics(self):
        # pad rows at 1, 3 and 9; short rows, whose window is their whole prompt, too
        most = 4 * REQUESTS
        args = [
            *BASE,
            "--max-running-requests",
            str(most),
            "--cuda-graph-max-bs-decode",
            str(most),
        ]
        batches = ((1, 2), (3, 2), (6, 200), (9, 200), (most, 200))
        self._check(args, batches, [n for n, _ in batches])

    def _check(self, args, batches, rows, draft_steps=0):
        from transformers import AutoTokenizer

        para = "The river valley archive lists the flood height of every year. "
        tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
        log = _logs()
        process = _launch(
            [
                *args,
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
                "--watchdog-timeout",
                "1200",
            ],
            extra_env={"SGLANG_AMD_MONO_CHECK": "1"},
            log=log,
        )
        try:
            for n, repeats in batches:
                ids = [
                    tokenizer(f"Record {i}. " + para * repeats)["input_ids"]
                    for i in range(n)
                ]
                # one token each first puts every prompt in the radix cache, so that the
                # batch's rows then decode together
                for tokens in (1, 16):
                    r = requests.post(
                        DEFAULT_URL_FOR_TEST + "/generate",
                        json={
                            "input_ids": ids,
                            "sampling_params": {
                                "max_new_tokens": tokens,
                                "temperature": 0,
                            },
                        },
                        timeout=900,
                    )
                    r.raise_for_status()
        finally:
            terminate_and_kill_process_tree(process)
        text = _read(log)
        checks = re.findall(
            r"monokernel check layer (\d+) \((indexer|shared|dense), (\d+) rows, "
            r"positions \d+\.\.(\d+)\): (.*)",
            text,
        )
        tails = re.findall(r"monokernel check tail \((\d+) rows\): (.*)", text)
        values = {}
        for fields in [c[4] for c in checks] + [t[1] for t in tails]:
            for name, v in re.findall(r"(\S+)=(\S+)", fields):
                values.setdefault(name, []).append(float(v))
        for name, vs in sorted(values.items()):
            print(f"{name}: min {min(vs):.6g} max {max(vs):.6g} ({len(vs)} checks)")
        # all 106 passes at each count of rows, and past 2048 keys
        for n in rows:
            self.assertEqual(
                {int(c[0]) for c in checks if int(c[2]) == n}, set(range(106))
            )
        # and the MLP of each of the three dense passes
        for n in rows:
            mlps = re.findall(rf"check dense MLP layer (\d+) \({n} rows\)", text)
            self.assertEqual({int(i) for i in mlps}, {0, 1, 2})
        far = {int(c[0]) for c in checks if int(c[3]) >= 2048}
        self.assertLessEqual(set(SECOND_CYCLE), far)
        self.assertLessEqual(set(rows), {int(n) for n, _ in tails})
        if draft_steps:
            seen = re.findall(r"monokernel check draft (\d) \((index|shared),", text)
            want = {("1", "index")} | {
                (str(n), "shared") for n in range(2, draft_steps + 1)
            }
            self.assertLessEqual(want, set(seen))
        violations = re.findall(r"monokernel check violation: .*", text)
        self.assertEqual(violations, [], "\n".join(violations[:20]))


class TestMonokernelFault(CustomTestCase):
    expect_server_exit = True

    def test_a_stalled_rank_stops_the_server_without_tokens(self):
        # past the warmup (20 steps of a width), rank 1 stalls at its first wait; at the
        # deadline (half the watchdog) it stops, and its peers stop on its flag
        log = _logs()
        process = _launch(
            [*ARGS, "--watchdog-timeout", "20"],
            extra_env={
                "SGLANG_AMD_MONO_FAULT_INJECT": "1:1:20",
                "SGLANG_PYSPY_DUMP_BEFORE_CRASH": "0",
                "SGLANG_CUDA_COREDUMP_BEFORE_CRASH": "0",
            },
            log=log,
        )
        try:
            texts = []
            try:
                r = requests.post(
                    DEFAULT_URL_FOR_TEST + "/generate",
                    json={
                        "text": ["Write a long essay about lighthouses."] * 2,
                        "sampling_params": {
                            "max_new_tokens": 1024,
                            "temperature": 0,
                            "ignore_eos": True,
                        },
                    },
                    timeout=300,
                )
                if r.status_code == 200:
                    texts = [item.get("text") for item in r.json()]
            except requests.RequestException:
                pass
            self.assertFalse(any(texts), "a failed step's tokens reached the client")
            deadline = time.time() + 300
            while process.poll() is None and time.time() < deadline:
                time.sleep(2)
            self.assertIsNotNone(process.poll(), "the server kept running")
            # a launch never runs on after a failed wait: it stops with a store to the
            # null page, so the only faults are at address 0x0 (ROCm prints "faulting
            # addr: 0x0" or "on address (nil)")
            text = _read(log)
            faults = re.findall(
                r"(?:faulting addr: |on address )(0x[0-9a-fA-F]+|\(nil\))", text
            )
            self.assertTrue(faults, text[-2000:])
            self.assertEqual(set(faults) - {"0x0", "(nil)"}, set(), faults)
        finally:
            terminate_and_kill_process_tree(process)


if __name__ == "__main__":
    unittest.main()
