# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash with --enable-amd-monokernel on four MI300X (gfx942), TP4 with
expert parallel, on InferenceX's MI300X recipe (``glm53_flash_mi300x_server.py``).

There a verify step of one or two requests (6 or 12 rows) is a mixed step: the
dense layers, the 31 KDA layers and the tail run as launches, and the 11
sparse-attention layers run SGLang's own layer between them. A step of more
requests runs SGLang's forward.

- Against stock, the same server without the flag, one after the other on this host
  (AGENTS.md, "The comparison protocol"): GSM8K question by question, the draft's
  accept length on the same greedy prompts, and their tokens of covered steps scored
  again by the prefill path (KL consistency). A second turn, whose prefill starts
  from the KDA states the first turn's verify steps wrote, is scored the same way
  and held to that KL's bound alone: a guard that it started from such a state and
  is not broken, not a comparison with stock. Once with every verify step covered,
  once with up to 4 requests at a time, which steps past the launches and back.
- Every rank's startup lines name the launched layers, the widths and the routed
  steps, and its line for the first mixed step of each width shows steps of one
  and of two requests and of no other rows; the decode graphs of 1 to 4 requests
  each replay, past the two the launches cover and back.
- Eager verify steps of one and of two requests on every rank, where every step runs
  the host's checks of a step, which a decode graph replays without.
- The launches' numerics on eager verify steps of one and of two requests
  (SGLANG_AMD_MONO_CHECK): each launched layer against SGLang's own layer on the
  launch's input and the tail against SGLang's final norm and logits, every value
  within its bound in ``spec.NUMERICS``, on a repeated sentence and on real text.
- A bf16 KDA state (``--mamba-ssm-dtype bfloat16``), against stock.
- The hidden states a verify step returns give the tokens it emitted, through the LM
  head of the checkpoint on this host: its directory or the local Hugging Face cache
  (nothing is fetched; the test skips where the head is in neither).
- A stall on one rank stops the server: the request that met it comes back without
  text, and every GPU fault the server logs is at the null page.

The greedy prompts, which are also the check's real text, are the KL test's
LongBench-v2 prompts: ``sglang.test.kl_test_utils`` reads them from
``~/.cache/sglang/longbench`` and fetches them where a host has none.

The first server the file starts is stock: on a cold kernel cache SGLang compiles
its own kernels there, before a launch waits on a rank that still does (README.md).

The CI's nodes are MI355X: the file skips anywhere but on four gfx942 GPUs. Run it by
hand on MI300X and attach the results to the pull request."""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from math import comb
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import requests
import torch
from glm53_flash_mi300x_server import (
    ARGS,
    ARGS_C2,
    BF16_STATE,
    COVERED,
    ENV,
    MODEL,
    SERVED_MODEL,
    VERIFY_ROWS,
)
from sglang.test.kl_test_utils import get_input_ids
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

LAUNCH_TIMEOUT = 3600
RANKS = 4
# the rows of the steps the launches run, which are their widths
WIDTHS = [VERIFY_ROWS * n for n in range(1, COVERED + 1)]
# the sparse-attention layers, which run SGLang's own layer in a mixed step
OWN_LAYERS = list(range(3, 45, 4))
MIXED = re.compile(
    r"monokernel glm53_flash on gfx942: (\d+) layers and the tail run as launches, "
    r"layers \[([\d, ]+)\] run SGLang's own layer"
)
# a rank's line for the first mixed step it runs of each width (gfx942/forward.py)
STEP = re.compile(
    r"monokernel glm53_flash on gfx942: a step of (\d+) rows ran at width (\d+) "
)
# the (rows, width) of the mixed steps: a step of 1 to ``COVERED`` requests has a
# width's rows, so no launch has pad rows
MIXED_STEPS = [(w, w) for w in WIDTHS]
PROMPTS = [
    "Explain why the sky appears blue.",
    "Explain how a rainbow forms.",
    "Explain why the ocean appears blue.",
    "Explain how snowflakes form.",
]
NEW_TOKENS = 64
# GSM8K's significance level: the CI's server-accuracy check's (scripts/ci/models.py)
ALPHA = 0.05
# How far the draft's accept length with the monokernels on may fall below stock's,
# both as tokens a verify step on the same greedy prompts (``_decode_prompts``).
# Not the servers' lifetime averages: over GSM8K at temperature 1.0 the arms' texts
# and lengths differ (one question that runs to max_tokens repeating itself is
# accepted nearly whole, and can be half an arm's tokens), so those are printed only.
# The arms' texts part on greedy prompts too, so one prompt's two values differ by
# more than the bound; over ``ACCEPT_REQUESTS`` requests the mean's standard error
# is about half of it
ACCEPT_LOSS = 0.05
ACCEPT_REQUESTS = 48
# A covered step's KL against the prefill path: the MI355X test's bound and, to catch
# a regression below it, a multiple of stock's on the same prompts. Two measurements
# of stock differ from each other, so the multiple leaves room for that. A second
# turn's is small in both arms and varies tenfold from run to run, so it has the
# bound only: there the bound guards against a broken state and compares nothing
# with stock
KL_BOUND, KL_RATIO = 0.06, 3
# the prompts a KL is the mean over (each decoded in batches of 1, then of 2), and a
# second turn's
KL_PROMPTS, TURN_PROMPTS = 8, 4
# a decoded continuation's tokens, and a first turn's answer's: enough for the prefix
# cache to keep KDA states inside it (the second-turn test fails where it kept none)
KL_TOKENS, TURN_TOKENS = 512, 768


def _devices():
    """(device 0's ISA, the device count), asked in a process of its own: this one
    holds no GPU context while its servers fill the cards."""
    code = (
        "import torch\n"
        "ok = torch.cuda.is_available() and bool(torch.version.hip)\n"
        "arch = torch.cuda.get_device_properties(0).gcnArchName if ok else '-'\n"
        "print(arch.split(':')[0], torch.cuda.device_count() if ok else 0)"
    )
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
    )
    last = (run.stdout.strip().splitlines() or ["- 0"])[-1].split()
    return (last[0], int(last[1])) if run.returncode == 0 else ("-", 0)


def setUpModule():
    arch, count = _devices()
    if arch != "gfx942" or count < RANKS:
        raise unittest.SkipTest(
            f"needs {RANKS} gfx942 GPUs (MI300X), this host has {count} of {arch}: "
            "the CI's nodes are MI355X, so this file is run by hand on MI300X"
        )


def _launch(args=ARGS, mono=True, extra_env=None, extra_args=(), log=None):
    env = {**os.environ, **ENV, **(extra_env or {})}
    flag = ["--enable-amd-monokernel"] if mono else []
    return popen_launch_server(
        MODEL,
        DEFAULT_URL_FOR_TEST,
        timeout=LAUNCH_TIMEOUT,
        other_args=[*args, *flag, *extra_args],
        env=env,
        return_stdout_stderr=log,
    )


def _logs():
    return tuple(tempfile.NamedTemporaryFile("w+", suffix=s) for s in (".out", ".err"))


def _started(logs, **launch):
    """``_launch(**launch)`` with the server's output in ``logs``. A start that fails
    closes them: its lines are on this process's own output as well."""
    try:
        return _launch(log=logs, **launch)
    except Exception:
        for f in logs:
            f.close()
        raise


def _text(files) -> str:
    return "".join(Path(f.name).read_text(errors="replace") for f in files)


def _settled(files, timeout=30) -> str:
    """``_text(files)`` once it has stopped growing: a server's lines reach its files
    through SGLang's copying threads, which may still be writing when it has exited."""
    text, deadline = _text(files), time.time() + timeout
    while time.time() < deadline:
        time.sleep(1)
        again = _text(files)
        if again == text:
            break
        text = again
    return text


def _post(json_data, timeout=1800):
    r = requests.post(
        DEFAULT_URL_FOR_TEST + "/generate", json=json_data, timeout=timeout
    )
    r.raise_for_status()
    return r.json()


def _flush():
    r = requests.post(DEFAULT_URL_FOR_TEST + "/flush_cache", timeout=600)
    r.raise_for_status()


def _routed(log: str, graphs=None) -> list:
    """The ranks whose log has SGLang's line that routes verify steps of 1 to
    ``COVERED`` requests to the launches (of ``graphs`` captured decode graphs)."""
    steps = (
        f"monokernel glm53_flash_hip on gfx942 runs target_verify steps of batch "
        f"size {list(range(1, COVERED + 1))} x {VERIFY_ROWS} tokens"
    )
    if graphs is not None:
        steps += f" ({COVERED} of {graphs} captured decode graphs)"
    lines = log.splitlines()
    return [
        rank
        for rank in range(RANKS)
        if any(steps in line and f" TP{rank} " in line for line in lines)
    ]


def _steps(log: str) -> list:
    """Each rank's mixed steps by its own lines: the sorted (rows, width) of the
    first step it ran of each width, eager or captured in a graph."""
    steps = [set() for _ in range(RANKS)]
    for line in log.splitlines():
        m = STEP.search(line)
        for rank in range(RANKS) if m else ():
            if f" TP{rank} " in line:
                steps[rank].add((int(m.group(1)), int(m.group(2))))
    return [sorted(s) for s in steps]


# the server's line once its warm-up request is answered
READY = "The server is fired up and ready to roll!"
# its line of a decode step (it logs one step in 40 unless told otherwise)
DECODE = re.compile(r"Decode batch, #running-req: (\d+), ")


def _crossings(log: str) -> tuple:
    """Of the decode steps a server logged once it was ready: how many were of 1 to
    ``COVERED`` requests (the launches') and how many of more (SGLang's forward), and
    how often two that follow each other went from more to the launches', and back."""
    ready = log.find(READY)
    requests_of = DECODE.findall(log[ready:]) if ready >= 0 else []
    ours = [int(n) <= COVERED for n in requests_of]
    pairs = list(zip(ours, ours[1:]))
    return (
        sum(ours),
        len(ours) - sum(ours),
        pairs.count((False, True)),
        pairs.count((True, False)),
    )


# ---------------------------------------------------------------- against stock
def _per_question(run_dir: Path) -> dict:
    """{question id: answered right}, from sgl-eval's per-sample dump, as the CI's
    server-accuracy check reads it (scripts/ci/run_model.py)."""
    right = {}
    for f in run_dir.glob("output-rs*.jsonl"):
        for line in f.read_text(errors="replace").splitlines():
            if line.strip():
                row = json.loads(line)
                ok = row.get("symbolic_correct", row.get("is_correct"))
                if ok is not None:
                    right[str(row["id"])] = bool(ok)
    return right


def _mcnemar(off: dict, on: dict):
    """(lost, gained, p): questions right off and wrong on, the reverse, and the
    exact one-sided p-value of losing at least ``lost`` of the discordant questions
    by chance: the CI's server-accuracy test (scripts/ci/report.py)."""
    common = off.keys() & on.keys()
    lost = sum(1 for q in common if off[q] and not on[q])
    gained = sum(1 for q in common if not off[q] and on[q])
    n = lost + gained
    p = sum(comb(n, k) for k in range(lost, n + 1)) / 2**n if n else 1.0
    return lost, gained, p


def _gsm8k(threads: int, out_dir: str):
    """GSM8K, 200 questions ``threads`` at a time, thinking on: (sgl-eval's metrics,
    each question's verdict)."""
    metrics = run_sgl_eval(
        SimpleNamespace(
            base_url=DEFAULT_URL_FOR_TEST,
            model=SERVED_MODEL,
            eval_name="gsm8k",
            num_examples=200,
            num_threads=threads,
            max_tokens=32768,
            temperature=1.0,
            top_p=0.95,
            seed=42,
            sgl_eval_thinking=True,
            sgl_eval_out_dir=out_dir,
        )
    )
    return metrics, _per_question(Path(metrics["sgl_eval_metrics_path"]).parent)


def _accept_length() -> float:
    info = requests.get(DEFAULT_URL_FOR_TEST + "/server_info", timeout=600).json()
    return info["internal_states"][0]["avg_spec_accept_length"]


def _decode(input_ids: list, new_tokens: int) -> list:
    """Greedy continuations of ``input_ids``, one batch, with their logprobs."""
    return _post(
        {
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": new_tokens,
                "ignore_eos": True,
            },
            "return_logprob": True,
            "return_text_in_logprobs": False,
            "logprob_start_len": -1,
        }
    )


def _kl_against_prefill(input_ids: list, results: list) -> list:
    """Each prompt's KL of the decoded tokens' logprobs (``results``: ``_decode`` of
    ``input_ids``) against the prefill path scoring the same tokens from an empty
    cache, as sglang.test.kl_test_utils compares them."""
    _flush()
    scored = _post(
        {
            "input_ids": [p + r["output_ids"] for p, r in zip(input_ids, results)],
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 0,
                "ignore_eos": True,
            },
            "return_logprob": True,
            "return_text_in_logprobs": False,
            "logprob_start_len": 0,
        }
    )
    kls = []
    for r, s in zip(results, scored):
        decode = np.array([x[0] for x in r["meta_info"]["output_token_logprobs"]])
        prefill = [x[0] for x in s["meta_info"]["input_token_logprobs"]]
        logr = np.array(prefill[-len(decode) :]) - decode
        kls.append(float(np.mean((np.exp(logr) - 1) - logr)))
    return kls


def _mean(values: list) -> float:
    return sum(values) / len(values)


def _each(values: list) -> str:
    return " ".join(f"{v:.3g}" for v in values)


def _accepted(results: list) -> list:
    """Each request's tokens a verify step."""
    return [
        r["meta_info"]["completion_tokens"] / r["meta_info"]["spec_verify_ct"]
        for r in results
    ]


def _decode_prompts(n: int, count: int, kl: bool) -> dict:
    """``count`` long prompts decoded ``n`` at a time, greedy, ``KL_TOKENS`` each (so
    every verify step has ``n`` requests' rows, or fewer as they end): each prompt's
    tokens a verify step and, with ``kl``, the first ``KL_PROMPTS`` prompts' KL
    against prefill."""
    prompts = get_input_ids(tokenizer_path=MODEL, trust_remote_code=True)[:count]
    got = {"accepted": [], "kl": []}
    for i in range(0, len(prompts), n):
        input_ids = prompts[i : i + n]
        _flush()
        results = _decode(input_ids, KL_TOKENS)
        got["accepted"] += _accepted(results)
        if kl and i < KL_PROMPTS:
            got["kl"] += _kl_against_prefill(input_ids, results)
    return got


def _second_turn(n: int) -> dict:
    """A second turn, ``n`` requests at a time: each prompt, its first turn's answer
    and a few more tokens, so its prefill starts from a KDA state the first turn's
    verify steps wrote, where the prefix cache kept one. Each of the last
    ``TURN_PROMPTS`` prompts' KL against prefill from an empty cache, the fewest
    answer tokens a request found cached, and both turns' tokens a verify step."""
    prompts = get_input_ids(tokenizer_path=MODEL, trust_remote_code=True)
    prompts = prompts[-TURN_PROMPTS:]
    got = {"kl": [], "cached": [], "accepted": []}
    for i in range(0, len(prompts), n):
        first = prompts[i : i + n]
        _flush()
        answers = _decode(first, TURN_TOKENS)
        second = [p + r["output_ids"] + p[:8] for p, r in zip(first, answers)]
        results = _decode(second, KL_TOKENS)
        got["cached"] += [
            r["meta_info"]["cached_tokens"] - len(p) for p, r in zip(first, results)
        ]
        got["accepted"] += _accepted(answers) + _accepted(results)
        got["kl"] += _kl_against_prefill(second, results)
    got["cached"] = min(got["cached"])
    return got


class _AgainstStock:
    """The same server without and with --enable-amd-monokernel, stock first, each
    measured the same way: greedy prompts for the accept length (and with ``KL``
    the KL consistency) of 1 to ``COVERED`` requests, or of ``THREADS`` requests at
    a time without ``KL``; then GSM8K ``THREADS`` requests at a time."""

    SERVER_ARGS: list
    THREADS: int
    KL: bool

    @classmethod
    def setUpClass(cls):
        cls.out = tempfile.TemporaryDirectory(prefix="glm53_flash_mi300x_")
        # the requests the greedy prompts are decoded at a time, and the prompts at
        # each: with a second turn's requests, ACCEPT_REQUESTS in all
        cls.batches = list(range(1, COVERED + 1)) if cls.KL else [cls.THREADS]
        turns = 2 * TURN_PROMPTS if cls.KL else 0
        cls.prompts = ACCEPT_REQUESTS // len(cls.batches) - turns
        cls.arms = {mono: cls._arm(mono) for mono in (False, True)}

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "out", None) is not None:
            cls.out.cleanup()

    @classmethod
    def _arm(cls, mono: bool) -> dict:
        """One arm's measurements by name; one that failed holds its exception, so
        the others still have their test."""
        got = {}

        def measure(name, run):
            try:
                got[name] = run()
            except Exception as e:  # noqa: BLE001 - its test reports it
                got[name] = e

        logs = _logs()
        process = _started(
            logs,
            args=cls.SERVER_ARGS,
            mono=mono,
            extra_env={"HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"},
        )
        try:
            for n in cls.batches:
                measure(
                    ("decode", n), lambda n=n: _decode_prompts(n, cls.prompts, cls.KL)
                )
                if cls.KL:
                    measure(("turn", n), lambda n=n: _second_turn(n))
            out_dir = os.path.join(cls.out.name, "on" if mono else "off")
            measure("gsm8k", lambda: _gsm8k(cls.THREADS, out_dir))
            measure("accept", _accept_length)
        finally:
            terminate_and_kill_process_tree(process)
            got["log"] = _text(logs)
            for log in logs:
                log.close()
        return got

    def _both(self, name):
        """(stock's, the monokernels') measurement ``name``."""
        both = [self.arms[mono][name] for mono in (False, True)]
        for arm, value in zip(("stock", "monokernels"), both):
            if isinstance(value, Exception):
                raise AssertionError(f"{arm}: {name} did not run") from value
        return both

    def test_the_monokernel_arm_ran_the_launches_and_stock_did_not(self):
        graphs = int(
            self.SERVER_ARGS[self.SERVER_ARGS.index("--cuda-graph-max-bs-decode") + 1]
        )
        on = self.arms[True]["log"]
        self.assertEqual(_routed(on, graphs=graphs), list(range(RANKS)), on[-3000:])
        # steps of 1 and of 2 requests on every rank, and of no other rows
        self.assertEqual(_steps(on), [MIXED_STEPS] * RANKS)
        self.assertNotIn("monokernel glm53_flash", self.arms[False]["log"])
        if self.THREADS > COVERED:
            # with more requests at a time than the launches cover, the batch stepped
            # past them and back while the arm was measured: of the steps the server
            # logged, some were the launches' and some SGLang's, and it went from
            # one to the other both ways
            crossed = _crossings(on)
            print(
                f"decode steps logged, {self.THREADS} requests at a time: {crossed[0]} "
                f"of 1 to {COVERED} requests, {crossed[1]} of more; from more to those "
                f"{crossed[2]} times, back {crossed[3]} times"
            )
            self.assertGreater(min(crossed), 0, crossed)

    def test_gsm8k_question_by_question(self):
        (m_off, off), (m_on, on) = self._both("gsm8k")
        self.assertEqual(len(off), 200)
        self.assertEqual(off.keys(), on.keys())
        lost, gained, p = _mcnemar(off, on)
        print(
            f"GSM8K: stock {m_off['score']:.4f}, monokernels {m_on['score']:.4f}; "
            f"{lost} lost / {gained} gained, p={p:.3f}"
        )
        print(
            "GSM8K: right on stock only "
            f"{sorted(q for q in off if off[q] and not on[q])}, with the monokernels "
            f"only {sorted(q for q in off if on[q] and not off[q])}"
        )
        self.assertFalse(lost > gained and p < ALPHA, (lost, gained, p))

    def test_accept_length_is_stock_s(self):
        # tokens a verify step on the greedy prompts: the same requests in both arms
        pooled = [], []
        for n in self.batches:
            arms = [got["accepted"] for got in self._both(("decode", n))]
            if self.KL:
                turns = [got["accepted"] for got in self._both(("turn", n))]
                arms = [a + b for a, b in zip(arms, turns)]
            for name, values, all_values in zip(("stock", "monokernels"), arms, pooled):
                all_values += values
                print(f"accept length, {n} requests, a prompt: {name} {_each(values)}")
        off, on = map(_mean, pooled)
        print(
            f"accept length on the greedy prompts: stock {off:.3f}, monokernels "
            f"{on:.3f} ({on / off - 1:+.1%}, {len(pooled[1])} requests)"
        )
        lifetime = [self.arms[mono]["accept"] for mono in (False, True)]
        if not any(isinstance(value, Exception) for value in lifetime):
            print(
                "accept length over each server's lifetime (not compared): stock "
                f"{lifetime[0]:.3f}, monokernels {lifetime[1]:.3f} "
                f"({lifetime[1] / lifetime[0] - 1:+.1%})"
            )
        self.assertGreater(on, (1 - ACCEPT_LOSS) * off)

    def test_covered_steps_match_prefill_as_stock_s_do(self):
        if not self.KL:
            self.skipTest(
                "the KL of covered steps is measured at one request at a time"
            )
        means = {}
        for n in self.batches:
            off, on = [got["kl"] for got in self._both(("decode", n))]
            means[n] = _mean(off), _mean(on)
            print(
                f"KL against prefill, {n} requests: stock {_mean(off):.4g}, "
                f"monokernels {_mean(on):.4g} ({_mean(on) / _mean(off):.2f} times)"
            )
            print(f"KL against prefill, {n} requests, a prompt: stock {_each(off)}")
            print(
                f"KL against prefill, {n} requests, a prompt: monokernels {_each(on)}"
            )
        for n, (off, on) in means.items():
            self.assertLess(on, KL_BOUND, n)
            self.assertLess(on, KL_RATIO * off, n)

    def test_a_second_turn_starts_from_the_states_the_launches_wrote(self):
        if not self.KL:
            self.skipTest("the second turn is measured at one request at a time")
        got = {}
        for n in self.batches:
            off, on = self._both(("turn", n))
            got[n] = _mean(on["kl"]), on["cached"]
            print(
                f"second turn, {n} requests: KL against prefill stock "
                f"{_mean(off['kl']):.4g}, monokernels {_mean(on['kl']):.4g}; answer "
                f"tokens found cached {off['cached']}, {on['cached']}"
            )
            print(f"second turn, {n} requests, a prompt: stock {_each(off['kl'])}")
            print(f"second turn, {n} requests, a prompt: monokernels {_each(on['kl'])}")
        for n, (on, hit_on) in got.items():
            # else no request started from a state a verify step wrote
            self.assertGreater(hit_on, 0, n)
            self.assertLess(on, KL_BOUND, n)


class TestMonokernelAgainstStock(_AgainstStock, CustomTestCase):
    """InferenceX's limits for one request at a time: every verify step is of 1 or 2
    requests and runs the launches."""

    SERVER_ARGS, THREADS, KL = ARGS, COVERED, True


# ---------------------------------------------------------------- routing
class TestMonokernelRouting(CustomTestCase):
    """InferenceX's limits for two requests at a time: decode graphs of 1 to 4
    requests, of which the launches run the first two."""

    @classmethod
    def setUpClass(cls):
        cls.batches = list(range(1, 2 * COVERED + 1))
        cls.logs = _logs()
        # (not named ``process``: the base class watches a test's ``process`` and ends
        # the whole run when that server exits with an error, the later classes unrun;
        # a server that dies here fails this class's tests, as any other class's does)
        cls.server = _launch(
            ARGS_C2,
            extra_env={"HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1"},
            extra_args=[
                "--cuda-graph-bs-decode",
                *map(str, cls.batches),
                "--decode-log-interval",
                "1",
            ],
            log=cls.logs,
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "server", None) is not None:
            terminate_and_kill_process_tree(cls.server)
        for log in getattr(cls, "logs", ()):
            log.close()

    def test_every_rank_builds_the_mixed_step_and_routes_it(self):
        # routing is fixed at startup; without this the other tests could pass on
        # the normal path
        log = _text(self.logs)
        self.assertIn(
            f"glm53_flash_hip on gfx942, widths {WIDTHS} ({VERIFY_ROWS} tokens a "
            "request)",
            log,
        )
        lines = log.splitlines()
        for rank in range(RANKS):
            ours = [line for line in lines if f" TP{rank} " in line]
            mixed = [m for m in map(MIXED.search, ours) if m]
            self.assertEqual(len(mixed), 1, f"TP{rank}")
            own = [int(i) for i in mixed[0].group(2).split(",")]
            self.assertEqual(own, OWN_LAYERS, f"TP{rank}")
            # the model's 45 layers but those
            self.assertEqual(int(mixed[0].group(1)), 45 - len(OWN_LAYERS), f"TP{rank}")
            built = f"monokernel glm53_flash_hip on gfx942: widths {WIDTHS} built in"
            self.assertEqual(sum(built in line for line in ours), 1, f"TP{rank}")
        self.assertEqual(
            _routed(log, graphs=len(self.batches)), list(range(RANKS)), log[-3000:]
        )
        # each rank ran a step of 1 and of 2 requests as a mixed step while the
        # graphs were captured
        self.assertEqual(_steps(log), [MIXED_STEPS] * RANKS)

    def test_every_graph_replays_past_the_launches_and_back(self):
        # each captured batch in turn, the two that run SGLang's forward included,
        # then the widest covered batch again on the same server
        for n in [*self.batches, COVERED]:
            replay = re.compile(rf"Decode batch, #running-req: {n}, .*cuda graph: True")
            _flush()
            before = len(replay.findall(_text(self.logs)))
            results = _post(
                {
                    "text": PROMPTS[:n],
                    "sampling_params": {
                        "max_new_tokens": NEW_TOKENS,
                        "ignore_eos": True,
                        "temperature": 0,
                    },
                },
                timeout=600,
            )
            self.assertEqual(len(results), n)
            for out in results:
                self.assertEqual(out["meta_info"]["completion_tokens"], NEW_TOKENS)
                self.assertGreater(out["meta_info"]["spec_verify_ct"], 0)
            self.assertGreater(len(replay.findall(_text(self.logs))), before, n)
        # no rank has logged a mixed step it had not logged at its start. (A step of
        # 3 or of 4 requests is not a mixed step by SGLang's dispatch, which keeps a
        # step that is not served on its own forward: in a mixed step, which has no
        # width for its rows, the requests above would have failed)
        self.assertEqual(_steps(_text(self.logs)), [MIXED_STEPS] * RANKS)


# ---------------------------------------------------------------- past the launches
class TestMonokernelPastTheLaunches(_AgainstStock, CustomTestCase):
    """InferenceX's limits for two: requests join and leave a batch that steps past
    the two requests the launches cover (3 and 4 run SGLang's forward) and back."""

    SERVER_ARGS, THREADS, KL = ARGS_C2, 2 * COVERED, False


# ---------------------------------------------------------------- eager steps
class TestMonokernelEager(CustomTestCase):
    def test_eager_verify_steps_of_one_and_two_requests(self):
        # no decode graph: every verify step runs eagerly, with the host's checks of
        # a step (each launched layer's KDA state is the one its launch was built
        # for; a verify step reads the committed state), which a graph replays
        # without. 2 requests of 2 and 5 pages, so their rows differ; then one alone
        para = "The river valley archive lists the flood height of every year. "
        logs = _logs()
        process = _started(
            logs,
            extra_args=["--disable-decode-cuda-graph", "--decode-log-interval", "1"],
        )
        try:
            verify = []
            for texts in (
                [f"Record {i}. " + para * (40 + 60 * i) for i in range(COVERED)],
                ["Record 9. " + para * 40],
            ):
                results = _post(
                    {
                        "text": texts,
                        "sampling_params": {
                            "max_new_tokens": 32,
                            "temperature": 0,
                            # so the two decode together to their last token
                            "ignore_eos": True,
                        },
                    },
                    timeout=600,
                )
                verify.append([out["meta_info"]["spec_verify_ct"] for out in results])
        finally:
            terminate_and_kill_process_tree(process)
            log = _text(logs)
            for f in logs:
                f.close()
        print(f"{verify=}")
        self.assertEqual([len(v) for v in verify], [COVERED, 1])
        self.assertGreater(min(min(v) for v in verify), 0, verify)
        self.assertEqual(_routed(log), list(range(RANKS)), log[-3000:])
        # every rank ran a step of one request and a step of two as a mixed step,
        # and no decode step of the server ran in a graph
        self.assertEqual(_steps(log), [MIXED_STEPS] * RANKS, log[-3000:])
        decoded = re.findall(
            r"Decode batch, #running-req: (\d+), .*cuda graph: (\w+)", log
        )
        self.assertEqual(set(decoded), {("1", "False"), ("2", "False")})
        self.assertNotIn("cuda graph: True", log)


# ---------------------------------------------------------------- the launch checks
# rank 0's line of a launched layer's check (the layer, its kind, its step's rows, its
# values) and of the tail's (``check.py``). A value ends before the stamp of another
# rank's line, which may stand behind it on the same line of the log
CHECK_LAYER = re.compile(
    r"monokernel check layer (\d+) \((kda|dense), (\d+) rows, positions "
    r"\d+\.\.\d+\): ([^\n\[]*)"
)
CHECK_TAIL = re.compile(r"monokernel check tail \((\d+) rows\): ([^\n\[]*)")


def _numerics() -> dict:
    """The bounds of ``spec.NUMERICS`` by name, read in a process of its own, as
    ``_devices`` asks for the cards: importing the spec asks for the device, and this
    process holds no GPU context while its servers fill the cards."""
    code = (
        "import json\n"
        "from sgl_amd_mono.glm53_flash.spec import NUMERICS\n"
        "print(json.dumps(dict(NUMERICS.bounds)))"
    )
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
    )
    if run.returncode != 0:
        raise AssertionError(f"spec.NUMERICS could not be read: {run.stderr[-2000:]}")
    return json.loads(run.stdout.strip().splitlines()[-1])


def _judged(bounds: dict) -> dict:
    """{the kind of a check line: {a value's name: its bound}}: the bounds of
    ``spec.NUMERICS`` a mixed step's lines are held to. A KDA layer's, a dense layer's
    and the tail's (``head``): gfx942 builds no sparse-attention launch. Not those of
    the state a decode step writes (``conv``, ``state``): a verify step writes the
    scratch instead (``inter_rec``, ``inter_conv``)."""
    judged = {"kda": {}, "dense": {}, "head": {}}
    for name, bound in bounds.items():
        kind, out, _ = name.split(".")
        if kind in judged and out not in ("conv", "state"):
            judged[kind][name] = bound
    return judged


def _inside(name: str, value: float, bound: float) -> bool:
    """As ``check.py`` judges a value: a cosine at least its bound, any other at most
    its bound; one that is not a number is past it."""
    return value >= bound if name.endswith(".cosine") else value <= bound


def _worst(name: str, values: list) -> float:
    """The worst of a name's values: one that is not a number where there is one,
    else the smallest of a cosine and the largest of any other."""
    for value in values:
        if value != value:
            return value
    return min(values) if name.endswith(".cosine") else max(values)


def _checked(log: str, bounds: dict) -> dict:
    """What a server's log says of its launch checks: the layers checked, by the rows
    of their step; the rows of the steps whose tail was checked; every value, by its
    name; the lines that lack a value ``bounds`` holds for their kind (``_judged``),
    with the names they lack; the values past their bound; the violations the server
    logged; and the check's own lines (an error of the check, or a comparison it
    could not make)."""
    judged = _judged(bounds)
    layers, tails, values, lacking, outside = {}, set(), {}, [], []
    found = [
        (kind, f"layer {layer}", int(rows), fields)
        for layer, kind, rows, fields in CHECK_LAYER.findall(log)
    ]
    found += [("head", "tail", int(rows), f) for rows, f in CHECK_TAIL.findall(log)]
    for kind, what, rows, fields in found:
        if kind == "head":
            tails.add(rows)
        else:
            layers.setdefault(rows, set()).add(int(what.split()[1]))
        got = {name: float(v) for name, v in re.findall(r"(\S+)=(\S+)", fields)}
        for name, value in got.items():
            values.setdefault(name, []).append(value)
        missing = sorted(judged[kind].keys() - got.keys())
        if missing:
            lacking.append((what, rows, missing))
        for name, bound in judged[kind].items():
            if name in got and not _inside(name, got[name], bound):
                outside.append((what, rows, name, got[name], bound))
    lines = log.splitlines()
    return {
        "layers": {rows: sorted(found) for rows, found in layers.items()},
        "tails": tails,
        "values": values,
        "lacking": lacking,
        "outside": outside,
        "violations": [x for x in lines if "monokernel check violation: " in x],
        "own": [x for x in lines if "monokernel check: " in x],
    }


class TestMonokernelCheck(CustomTestCase):
    def test_each_launched_layer_and_the_tail_within_their_numerics(self):
        # SGLANG_AMD_MONO_CHECK, eager: next to each launch of a verify step SGLang's
        # own layer runs on the launch's input, and next to the tail SGLang's final
        # norm and logits; a value past its bound is logged as a violation. Two
        # requests together (steps of 12 rows), then one alone (steps of 6 rows):
        # first of one sentence repeated (of 2 and 5 pages, so their rows differ),
        # then of real text, the long prompts the stock-against-flag classes decode
        bounds = _numerics()  # (first: a spec that cannot be read costs no start)
        para = "The river valley archive lists the flood height of every year. "
        repeated = [f"Record {i}. " + para * (40 + 60 * i) for i in range(COVERED)]
        real = get_input_ids(tokenizer_path=MODEL, trust_remote_code=True)
        logs = _logs()
        process = _started(
            logs,
            extra_env={"SGLANG_AMD_MONO_CHECK": "1"},
            extra_args=["--disable-decode-cuda-graph"],
        )
        try:
            for prompts in (
                {"text": repeated},
                {"text": ["Record 9. " + para * 40]},
                {"input_ids": real[:COVERED]},
                {"input_ids": real[COVERED : COVERED + 1]},
            ):
                _post(
                    {
                        **prompts,
                        "sampling_params": {
                            "max_new_tokens": 32,
                            "temperature": 0,
                            # so the two decode together to their last token
                            "ignore_eos": True,
                        },
                    }
                )
        finally:
            terminate_and_kill_process_tree(process)
            log = _text(logs)
            for f in logs:
                f.close()
        got = _checked(log, bounds)
        for name, values in sorted(got["values"].items()):
            print(f"{name}: worst {_worst(name, values):.6g} of {len(values)}")
        # every launched layer and the tail, in steps of one request and of two
        launched = [i for i in range(45) if i not in OWN_LAYERS]
        self.assertEqual(got["layers"], {rows: launched for rows in WIDTHS})
        self.assertEqual(got["tails"], set(WIDTHS))
        # the check made every comparison: its own lines say where it could not, and
        # every line of a layer and of the tail holds every value of its kind that
        # ``spec.NUMERICS`` bounds (each of the three kinds has such values)
        self.assertEqual(got["own"], [])
        self.assertEqual(
            {kind for kind, held in _judged(bounds).items() if held},
            {"kda", "dense", "head"},
        )
        self.assertEqual(got["lacking"], [], got["lacking"][:20])
        # and none is past its bound: by the server's own lines, and by the lines'
        # values against the same bounds
        self.assertEqual(got["violations"], [], "\n".join(got["violations"][:20]))
        self.assertEqual(got["outside"], [], got["outside"][:20])


# ---------------------------------------------------------------- bf16 KDA state
class TestMonokernelBf16State(_AgainstStock, CustomTestCase):
    """--mamba-ssm-dtype bfloat16: the KDA launches load a bf16 state and write the
    verify scratch in bf16."""

    SERVER_ARGS, THREADS, KL = [*ARGS, *BF16_STATE], COVERED, True


# ---------------------------------------------------------------- hidden states
def _local(name: str) -> str:
    """The checkpoint's file ``name`` on this host: in ``MODEL``'s directory or, where
    ``MODEL`` is a repository's name, in the local Hugging Face cache. Nothing is
    fetched (the MI355X tests' ``_lm_head`` downloads what the cache lacks): where
    the file is not here the test skips."""
    from huggingface_hub import try_to_load_from_cache
    from huggingface_hub.errors import HFValidationError

    if os.path.isdir(MODEL):
        found = os.path.join(MODEL, name)
        found = found if os.path.isfile(found) else None
    else:
        # the cache look-up alone: hf_hub_download(local_files_only=True) may still
        # ask huggingface.co what to put in its request headers
        try:
            found = try_to_load_from_cache(MODEL, name)
        except HFValidationError:  # neither a directory nor a repository's name
            found = None
    if not isinstance(found, str):
        raise unittest.SkipTest(
            "reads the LM head from the checkpoint on this host and fetches nothing: "
            f"{name} is neither in a directory {MODEL!r} nor in the local Hugging "
            "Face cache of that repository; set GLM_53_FLASH_FP8_MODEL_PATH to the "
            "checkpoint's directory"
        )
    return found


def _lm_head_file() -> str:
    """The local safetensors file that holds the checkpoint's LM head (``_local``)."""
    with open(_local("model.safetensors.index.json")) as f:
        index = json.load(f)
    return _local(index["weight_map"]["lm_head.weight"])


def _lm_head(path: str) -> torch.Tensor:
    """The LM head [vocab, hidden] in the safetensors file ``path``."""
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        return f.get_tensor("lm_head.weight")


class TestMonokernelHiddenStates(CustomTestCase):
    def test_returned_hidden_states_give_the_emitted_tokens(self):
        # a verify step returns one row a token it emits: the final norm's, of the
        # last launch's streams. Times the LM head, its argmax is the token the step
        # emitted from the tail launch's logits (greedy). Two requests together,
        # then one alone: both widths
        shard = _lm_head_file()  # a skip here starts no server
        prompts = [
            "The capital of France is",
            "Count from one to ten: one, two,",
            "Write a haiku about the sea.",
        ]
        logs = _logs()
        process = _started(logs, extra_args=["--enable-return-hidden-states"])
        try:
            outs = []
            for texts in (prompts[:COVERED], prompts[COVERED:]):
                outs += _post(
                    {
                        "text": texts,
                        "sampling_params": {
                            "max_new_tokens": 8,
                            "temperature": 0,
                            "ignore_eos": True,
                        },
                        "return_hidden_states": True,
                    },
                    timeout=600,
                )
        finally:
            terminate_and_kill_process_tree(process)
            log = _text(logs)
            for f in logs:
                f.close()
        head = _lm_head(shard).float()
        hits = rows = 0
        for out in outs:
            # hidden_states[0] is the prefill's block; row i the step emitting token i
            want = torch.tensor(out["output_ids"][1:])
            verify = out["meta_info"]["hidden_states"][1 : 1 + len(want)]
            got = (torch.tensor(verify) @ head.T).argmax(-1)
            hits += int((got == want[: len(got)]).sum())
            rows += len(got)
        print(f"verify rows giving the emitted token: {hits} / {rows}")
        # else the rows were SGLang's forward's
        self.assertEqual(_steps(log), [MIXED_STEPS] * RANKS, log[-3000:])
        self.assertGreaterEqual(rows, 15)
        # bf16 near ties may part one row's argmax
        self.assertGreaterEqual(hits, rows - 1)


# ---------------------------------------------------------------- fail-stop
# Rank 1 stalls at the first wait of a launch once that launch's width has run this
# many times. A start runs far fewer of any launch (its warm-up request is 8 tokens
# and a captured shape is called a few times, whatever a step launches), and the
# test does not rest on that count: it waits for the server's ready line with no
# fault yet, so the stall meets a step of the test's own request or fails the test
FAULT_AFTER = 400
# the request that meets the stall: a verify step gives a request ``VERIFY_ROWS``
# tokens at most, so this many are more than ``FAULT_AFTER`` steps of its width
FAULT_TOKENS = 4096
# a GPU fault's address, as ROCm prints it
FAULT = re.compile(r"(?:faulting addr: |on address )(0x[0-9a-fA-F]+|\(nil\))")
# the card of the server's a fault is on, in ROCm's line that names its address
FAULT_CARD = re.compile(r"GPU index: (\d+), faulting addr: (0x[0-9a-fA-F]+)")
# the kernel that line names, and how this model's launches are named
FAULT_KERNEL = re.compile(r"faulting addr: 0x[0-9a-fA-F]+, kernel: ([^\]\s]+)")
LAUNCH_KERNEL = re.compile(r"glm53_flash_(?:layer|tail)_")
# the time of a line the server stamps
STAMP = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
EARLY = (
    "the injected stall met a launch before the server was ready: a start runs "
    f"{FAULT_AFTER} launches of one width on this tree"
)


def _not_ready(process, logs, timeout=600) -> str:
    """Why the fault server cannot take the test's request yet, or "": it has logged
    ``READY`` and no fault."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        log = _text(logs)
        if FAULT.search(log):
            return EARLY
        if READY in log:
            return ""
        if process.poll() is not None:
            return "the server stopped before it was ready"
        time.sleep(1)
    return f"the server did not log its ready line in {timeout} s"


def _stalled(log: str) -> float:
    """How long a server's last steps stood before its first GPU fault: the seconds
    from the last decode step it logged before that fault to its first stamped line
    after it. Not a number where the log has no such step or no such line."""
    fault = FAULT.search(log)
    steps = list(DECODE.finditer(log, 0, fault.start())) if fault else []
    before = list(STAMP.finditer(log, 0, steps[-1].start())) if steps else []
    after = STAMP.search(log, fault.end()) if fault else None
    if not before or not after:
        return float("nan")
    form = "%Y-%m-%d %H:%M:%S"
    last, then = (datetime.strptime(m.group(1), form) for m in (before[-1], after))
    return (then - last).total_seconds()


def _fault_cards(log: str) -> set:
    """The cards of a server that ROCm names with a fault at the null page."""
    return {int(i) for i, addr in FAULT_CARD.findall(log) if addr == "0x0"}


class TestMonokernelFault(CustomTestCase):
    expect_server_exit = True

    def test_a_stalled_rank_stops_the_server_without_tokens(self):
        # once ``FAULT_AFTER`` steps of a width have run, rank 1 stalls at the first
        # wait of a launch; at the deadline (60 s, the recipe's for the launches
        # that follow an SGLang layer: half this watchdog) it stops, and its peers
        # stop on its flag
        self.assertGreater(FAULT_TOKENS, FAULT_AFTER * VERIFY_ROWS)
        logs = _logs()
        try:
            process = _launch(
                extra_env={
                    "SGLANG_AMD_MONO_FAULT_INJECT": f"1:1:{FAULT_AFTER}",
                    # the crash dumps (each rank's VRAM, py-spy of each scheduler
                    # with no timeout, a 60 s wait) can outlast the wait for the
                    # stop below
                    "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
                    "SGLANG_PYSPY_DUMP_BEFORE_CRASH": "0",
                    "SGLANG_CUDA_COREDUMP_BEFORE_CRASH": "0",
                },
                extra_args=["--watchdog-timeout", "120"],
                log=logs,
            )
        except Exception:
            stalled = FAULT.search(_text(logs))
            for f in logs:
                f.close()
            if stalled:
                self.fail(EARLY)
            raise
        try:
            # a stall inside the warm-up request would stop the server as well, with
            # no step of a client's request failed
            why = _not_ready(process, logs)
            self.assertFalse(why, why)
            texts = []
            try:
                r = requests.post(
                    DEFAULT_URL_FOR_TEST + "/generate",
                    json={
                        "text": ["Write a long essay about lighthouses."] * COVERED,
                        "sampling_params": {
                            "max_new_tokens": FAULT_TOKENS,
                            "temperature": 0,
                            "ignore_eos": True,
                        },
                    },
                    timeout=600,
                )
                if r.status_code == 200:
                    texts.extend(item.get("text") for item in r.json())
            except requests.RequestException:
                pass
            # (the request is not streamed: this sees only that it did not come back
            # with text, as it would have where no stall met it)
            self.assertFalse(any(texts), "the request was answered: no stall met it")
            deadline = time.time() + 300
            while process.poll() is None and time.time() < deadline:
                time.sleep(2)
            self.assertIsNotNone(process.poll(), "the server kept running")
            log = _settled(logs)
            # a launch never runs on after a failed wait: it stops with a store to
            # the null page, so the only faults are at address 0x0 (ROCm prints
            # "faulting addr: 0x0" or "on address (nil)")
            faults = FAULT.findall(log)
            self.assertTrue(faults, log[-2000:])
            self.assertEqual(set(faults) - {"0x0", "(nil)"}, set(), faults)
            # and they are the stalled launch's: the server's steps stood for the
            # wait's deadline (60 s) before the first of them, ROCm names them on
            # cards of the server's, and the kernel it names is a launch of this
            # model. Not every rank's card has one: SGLang kills its other
            # schedulers once the first has died, so a peer that has not reached
            # its own stop by then leaves no line. That every rank stops by itself
            # is the fail-stop case of the kernel tests, which run without that
            # parent
            self.assertGreaterEqual(_stalled(log), 50, log[-2000:])
            cards = _fault_cards(log)
            self.assertTrue(cards, faults)
            self.assertEqual(cards - set(range(RANKS)), set(), faults)
            kernels = FAULT_KERNEL.findall(log)
            self.assertTrue(kernels, faults)
            self.assertEqual(
                [k for k in kernels if not LAUNCH_KERNEL.search(k)], [], kernels
            )
        finally:
            terminate_and_kill_process_tree(process)
            for f in logs:
                f.close()


if __name__ == "__main__":
    unittest.main()
