# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1-Flash with --enable-amd-monokernel on four MI300X (gfx942), TP4: the
Quark MXFP4 export with DSpark at a block of 7, on InferenceX's recipe
(``minimax_m31_mi300x_server.py``).

The verify steps of 1 to 4 requests (8 rows each) run the plugin's forward
(``gfx942/forward.py``): SGLang's routing line names the four batches, every rank
says what it built (the forward and the launches it serves: one a layer, with the
step's two ends), and every rank runs each width eager and captured in a CUDA
graph on those launches. No rank has a reason against a launch at load: where one
has, every rank says so and runs SGLang's own forward for every routed step, under
the same routing line. The DSpark draft's steps (7 rows a request,
``gfx942/draft.py``) run on its launches at every width on every rank, and the
launch writes the draft's KV.

Check mode holds every eager verify step. Each launch is held a layer at a time to
SGLang's own modules on the same input (a whole-layer launch to the four segments'
launches, and the step's two ends to SGLang's embedding and final norm around
them): its outputs and the cache rows it wrote are SGLang's bit for bit, and an
FFN's experts are the ones SGLang's router picks. No launch declares a bound, so
the step's hidden states are SGLang's own forward's bit for bit on every rank at
every width, and the log has no ``monokernel check violation``. SGLang's routed
experts run on triton_kernels in those steps, the path the launches reproduce.
Where the server's SGLang runs them in ``moe.w4a16_experts_gfx942`` otherwise
(its log says so), every MoE layer's FFN launch is also held to that kernel, within
what the spec declares against SGLang's standard path.

A wait that stalls on one rank stops every rank of the server before a token of the
failed step is sent (``TestMonokernelFault``). The stop faults every GPU of the
server on purpose: run that class only on cards no other job shares.

A chat GSM8K run holds the answers (gross failures) twice. With four requests at a
time (InferenceX at two) every verify step runs on the launches, at the width the
batch has as requests end and begin. On a server of six requests at a time (at
three), five are sent at a time: a verify step of 5 requests is past the largest
width and runs SGLang's own forward on the caches the launches wrote; a step of 4 or
fewer, as a request ends, runs the launches on the caches that forward wrote. Which
steps a run takes follows its timing and is not held; the routing, that no rank
refused a launch at load, and the answers are.

Against stock (AGENTS.md, "The comparison protocol"): the same server without the
flag and then with it, one after the other on this host, each measured the same way.
GSM8K by sgl-eval, question by question, with the CI's test of a significant loss;
the same prompts continued greedily 1 to 4 at a time: one at a time the two
servers' tokens are the same where stock runs its routed experts on triton_kernels
(where it runs them in ``moe.w4a16_experts_gfx942`` the two arms differ in an order
of sums, and the count is printed), and the draft's accept length is stock's within
a bound, at every batch size there and over all the greedily continued requests
where stock runs them in that kernel; and the tokens verify steps emit, 1 to 4
requests at a time, scored again by the prefill path (KL consistency): with the
launches the KL stays under a bound and under a multiple of stock's on the same
prompts, and where stock runs its routed experts in ``moe.w4a16_experts_gfx942``
the launched arm's logprobs are not stock's at every token. The launched arm's log
shows the launches, and stock's none.

The CI's nodes are MI355X: the file skips anywhere but on four gfx942 GPUs. Run it by
hand on MI300X (``MINIMAX_M31_FLASH_QUARK_MODEL_PATH`` names the checkpoint) and
attach the results to the pull request."""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from math import comb, exp
from pathlib import Path
from types import SimpleNamespace

import requests
from minimax_m31_mi300x_server import (
    ARGS_C2,
    ARGS_C3,
    COVERED,
    ENV,
    MODEL,
    SERVED_MODEL,
    VERIFY_ROWS,
)
from sglang.test.few_shot_gsm8k import run_eval as run_eval_few_shot_gsm8k
from sglang.test.kl_test_utils import get_input_ids
from sglang.test.run_eval import run_eval
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

from sgl_amd_mono.minimax_m31.gfx942 import draft, forward

LAUNCH_TIMEOUT = 3600
RANKS = list(range(4))
# the rows of the steps the launches run, which are their widths
WIDTHS = [VERIFY_ROWS * n for n in range(1, COVERED + 1)]
NAME = re.escape(forward.NAME)
# SGLang's routing line, one a rank: with four requests at a time (``ARGS_C2``), and
# with six (``ARGS_C3``)
ROUTED = (
    "monokernel minimax_m31_hip on gfx942 runs target_verify steps of batch size "
    f"{list(range(1, COVERED + 1))} x {VERIFY_ROWS} tokens "
    f"({COVERED} of {COVERED} captured decode graphs)"
)
ROUTED_OF_6 = ROUTED.replace(f"({COVERED} of {COVERED} ", f"({COVERED} of 6 ")
# chat GSM8K, 200 questions, greedy, with four requests at a time and with five: the
# bound is the one of the model's MI35x servers
GSM8K_BOUND = 0.93
BUILT = re.compile(NAME + r": rank (\d+) built widths \[8, 16, 24, 32\]: ")
BUILT_LAUNCH = re.compile(NAME + r": rank (\d+) built the (\w+) launch in ")
# what a rank logs where one had a reason against a launch at load: no rank runs a
# launch then, and every routed step is SGLang's own forward
REFUSED = re.compile(
    NAME + r": rank \d+ (?:does not run the \w+ launch|runs no launch): .*"
)
RAN = re.compile(
    NAME
    + r": rank (\d+) ran a step of (\d+) rows \((eager|captured in a CUDA graph)\): "
    r"(.*)"
)
STEP = re.compile(r"monokernel check: rank (\d+), step \d+ of (\d+) rows: (.*)")
BITWISE = re.compile(
    r"the hidden states and \d+ captured are SGLang's bit for bit, and SGLang's own "
    r"forward repeats itself"
)
# a launch's line: its outputs against SGLang's own on the same input, a layer
LAYER = re.compile(r"monokernel check: rank (\d+), layer (\d+) (\w+), (\d+) rows: (.*)")
# the line every model's check mode logs for a result outside what its launches
# declare
VIOLATION = re.compile(r"monokernel check violation: .*")
# SGLang's own line, once a rank, where it prepared moe.w4a16_experts_gfx942 for the
# routed experts: its standard path for a batch of up to 64 rows is then that kernel,
# which adds the products the launches add in triton_kernels' order in another
EXPERTS_KERNEL_LINE = "rows run in moe.w4a16_experts_gfx942."
# ... and check mode's line for a MoE layer's FFN launch against that standard path,
# held to what the spec declares (``forward.STANDARD_PATH_BOUNDS``)
STANDARD = re.compile(
    r"monokernel check: rank (\d+), layer (\d+) ffn, (\d+) rows, against SGLang's "
    r"standard path: (.*)"
)
MOE_LAYERS = range(forward.weights.DENSE_LAYERS, forward.LAYERS)
# the outputs the spec declares a bound for against the standard path: the ones that
# line holds
STANDARD_NAMES = {"ffn.out.rel", "ffn.out.cosine"}
# The DSpark draft's lines (``draft.STEP_LINE``, ``draft.KV_LINE``) name no rank:
# SGLang's log prefix does. What a width's steps run on (once a rank: at the capture
# of the draft's CUDA graph, or at the width's first step without one), and what
# writes the draft's KV
RANK = r"\bTP(\d+) PID\d+\] "
DRAFT_STEPS = re.compile(
    RANK + re.escape(draft.STEP_LINE).replace("%d", r"(\d+)").replace("%s", "(.*)")
)
DRAFT_KV = re.compile(RANK + re.escape(draft.KV_LINE).replace("%s", "(.*)"))
# Against stock. GSM8K's significance level is the CI's server-accuracy check's
# (scripts/ci/models.py)
ALPHA = 0.05
# The same greedy prompts in both arms. One at a time, a verify step is one request's
# 8 rows whatever the timing, and every launch gives SGLang's bits for the same
# inputs where SGLang runs its routed experts on triton_kernels: there the two arms'
# tokens are the same. Two to four at a time, a step's batch forms as the requests
# arrive and SGLang's own numerics follow a step's rows, so there the draft's accept
# length (tokens a verify step) is held instead: at each batch size, with the
# launches it may not fall below stock's by more than this (the mean over that batch
# size's requests). The bound is room for batches that form otherwise from one
# server to the next: stock against stock was not measured.
# A stock arm that runs its routed experts in moe.w4a16_experts_gfx942
# (``EXPERTS_KERNEL_LINE`` in its log) adds the same products in another order, a
# rounding that may turn a close choice of token: there the arms' texts part at every
# batch size, the count of prompts with the same tokens is printed and not held, and
# one batch size's requests are too few for the bound (a prompt's two values differ
# by more than it). The bound then holds the mean over every greedily continued
# request of an arm, the KL's among them, as test_glm53_flash_mi300x_server.py
# holds its own; each batch size's mean is printed. Not the servers' lifetime
# averages: over GSM8K at temperature 1.0 one question that repeats itself to
# max_tokens is accepted nearly whole, so those are printed only.
ACCEPT_LOSS = 0.05
# the prompts, continued as plain text, and the tokens each is continued by
PROMPTS = (
    "The history of lighthouses begins",
    "A rainbow forms when sunlight",
    "The first step in baking bread is",
    "In a suspension bridge, the main cables",
    "The water cycle describes how",
    "A binary search works by",
    "The planets of the solar system",
    "To repair a punctured bicycle tire,",
)
ACCEPT_TOKENS = 256
# The logprobs of the verification ladder (AGENTS.md, "Real prompts"). A greedy
# continuation's tokens, which verify steps emitted, are scored again by the prefill
# path from an empty cache, and each token's two logprobs compared as SGLang's KL
# tests compare them (sglang.test.kl_test_utils): a prompt's KL. With the launches
# the mean over the prompts stays, at each batch size, under a multiple of stock's
# on the same prompts (two measurements of stock differ, and the multiple leaves
# room for that) and under a bound: the larger of 0.06, which the GLM-5.3-Flash
# servers' tests hold, and twice the highest mean stock's own verify steps have at a
# batch size in the same run. This model's stock is over 0.06 by itself: its verify
# steps and its prefill path differ at a few tokens in a hundred, and those tokens
# are a prompt's KL
KL_BOUND, KL_RATIO = 0.06, 3
# The prompts a KL is the mean over, the tokens each is continued by, and the
# likeliest tokens kept beside each token's logprob. The prompts are SGLang's KL
# tests' own: LongBench-v2 contexts cut to thousands of tokens (their cache file, or
# the dataset over the network)
KL_PROMPTS, KL_TOKENS, KL_TOP = 48, 512, 5
# what SGLang says of a request, kept beside its logprobs
KL_META = (
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "spec_verify_ct",
    "finish_reason",
)


def _served() -> list:
    """The launches check mode logs a line of: the whole-layer launch's (``whole``)
    and, with the step's two ends as launches, theirs (``entry``, ``tail``), and
    the four segments' own, which check mode builds to hold the whole-layer launch
    to."""
    launches = forward.launchables(check=True)
    names = [segment for segment in forward.SEGMENTS if segment in launches]
    whole = launches.get(forward.WHOLE)
    if whole is not None:
        names.append(forward.WHOLE)
        if whole is forward.WHOLE_ENDS_LAUNCH:
            names += list(forward.STEP_SEGMENTS)
    return names


def _outside(text: str) -> list:
    """What a checked launch's line names that is not SGLang's: every output and
    every cache row of a launch is SGLang's bit for bit, and an FFN's experts are
    SGLang's in every row (no launch declares a bound). Empty for a line that says
    so."""
    outside = []
    # ("... (against the four launches' of their own)": what the line is held to)
    for item in re.sub(r" \(against [^()]*\)$", "", text).split("; "):
        if item.endswith(" bitwise") or item == "experts identical":
            continue
        # an FFN's rows one by one, beside an output that is named already
        if item.startswith("rows rel ["):
            continue
        outside.append(item)
    return outside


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
    if run.returncode != 0:
        # a probe that failed says nothing of the host's cards: no skip on it
        raise RuntimeError(f"the device probe failed: {run.stderr[-2000:]}")
    last = (run.stdout.strip().splitlines() or ["- 0"])[-1].split()
    return last[0], int(last[1])


def setUpModule():
    arch, count = _devices()
    if arch != "gfx942" or count < len(RANKS):
        raise unittest.SkipTest(
            f"needs {len(RANKS)} gfx942 GPUs (MI300X), this host has {count} of "
            f"{arch}: the CI's nodes are MI355X, so this file is run by hand on MI300X"
        )


def _launch(
    extra_env=None,
    extra_args=(),
    log=None,
    args=ARGS_C2,
    mono=True,
    *,
    real_acceptance=True,
):
    # (an argument given again takes the later value: a test's own
    # --watchdog-timeout stands for the recipe's)
    env = {**os.environ, **ENV, **(extra_env or {})}
    # The benchmark's throughput runs export a simulated acceptance, and this
    # process's environment reaches the server. What is asserted on GSM8K and on the
    # accept length means nothing under it; the bit-for-bit check and the fail-stop
    # do not depend on which draft tokens are committed.
    if real_acceptance and env.get("SGLANG_SIMULATE_ACC_LEN"):
        raise RuntimeError("This test needs real DSpark acceptance")
    flag = ["--enable-amd-monokernel"] if mono else []
    return popen_launch_server(
        MODEL,
        DEFAULT_URL_FOR_TEST,
        timeout=LAUNCH_TIMEOUT,
        other_args=[*args, *flag, *extra_args],
        env=env,
        return_stdout_stderr=log,
    )


def _logs(files) -> str:
    return "".join(Path(f.name).read_text() for f in files)


def _every_width():
    """Verify steps of 1, 2, 3 and 4 requests: 8-shot GSM8K prompts, 128 tokens each
    (the answers do not matter)."""
    for parallel in (1, 2, 3, 4):
        args = SimpleNamespace(
            num_shots=8,
            data_path=None,
            num_questions=2 * parallel,
            parallel=parallel,
            max_new_tokens=128,
            host="127.0.0.1",
            port=int(DEFAULT_URL_FOR_TEST.split(":")[-1]),
        )
        run_eval_few_shot_gsm8k(args)


def _gsm8k(parallel):
    args = SimpleNamespace(
        base_url=DEFAULT_URL_FOR_TEST,
        model=SERVED_MODEL,
        eval_name="gsm8k",
        num_examples=200,
        num_threads=parallel,
        max_tokens=4096,
        temperature=0.0,
    )
    return run_eval(args)


class TestMonokernelVerify(CustomTestCase):
    """The served setup: every width's verify step in a CUDA graph."""

    @classmethod
    def setUpClass(cls):
        cls.logs = tuple(
            tempfile.NamedTemporaryFile("w+", suffix=s) for s in (".out", ".err")
        )
        cls.process = _launch(extra_args=["--watchdog-timeout", "600"], log=cls.logs)
        _every_width()
        cls.log = _logs(cls.logs)

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)
        for log in getattr(cls, "logs", ()):
            log.close()

    def test_the_tested_batches_run_the_monokernels(self):
        # routing is fixed at startup: every rank names the four batches
        self.assertEqual(self.log.count(ROUTED), len(RANKS))

    def test_every_rank_built_the_forward(self):
        self.assertEqual(sorted(int(r) for r in BUILT.findall(self.log)), RANKS)

    def test_every_rank_built_every_served_launch(self):
        built = {(int(r), name) for r, name in BUILT_LAUNCH.findall(self.log)}
        missing = [
            (r, name)
            for r in RANKS
            for name in forward.launchables()
            if (r, name) not in built
        ]
        self.assertEqual(missing, [], "no launch built on (rank, segment)")
        # ... and no rank had a reason against one
        self.assertEqual(REFUSED.findall(self.log), [], "launches refused at load")

    def test_every_rank_ran_every_width_eager_and_captured(self):
        ran = {(int(r), int(w), how) for r, w, how, _ in RAN.findall(self.log)}
        for how in ("eager", "captured in a CUDA graph"):
            missing = [(r, w) for r in RANKS for w in WIDTHS if (r, w, how) not in ran]
            self.assertEqual(missing, [], f"no {how} step on (rank, rows)")

    def test_the_steps_ran_on_the_served_launches(self):
        # every step's line says what it ran on: each served segment as a launch
        ran = RAN.findall(self.log)
        self.assertTrue(ran)
        for name in forward.launchables():
            without = [
                (r, w, how)
                for r, w, how, on in ran
                if f"{name}: a launch in " not in on
            ]
            self.assertEqual(without, [], f"steps without the {name} launch")

    def test_the_draft_steps_run_on_its_launches(self):
        # no width of the draft's steps fell back to SGLang's forward on any rank,
        # every rank ran every width (the requests of setUpClass make each), and
        # every rank writes the draft's KV by the launch
        steps = {}
        for rank, rows, how in DRAFT_STEPS.findall(self.log):
            steps.setdefault((int(rank), int(rows)), set()).add(how.strip())
        launched = {draft.STEP_LAUNCHES}
        fell_back = {at: how for at, how in steps.items() if how != launched}
        self.assertEqual(fell_back, {}, "draft steps not on the launches")
        every = [(r, w) for r in RANKS for w in draft.WIDTHS]
        missing = [at for at in every if at not in steps]
        self.assertEqual(missing, [], "no draft step on (rank, rows)")
        kv = {}
        for rank, how in DRAFT_KV.findall(self.log):
            kv.setdefault(int(rank), set()).add(how.strip())
        self.assertEqual(kv, {r: {draft.KV_LAUNCH} for r in RANKS})

    def test_gsm8k_on_the_served_widths(self):
        # four at a time: every verify step runs on the launches
        metrics = _gsm8k(4)
        print(f"{metrics=}")
        self.assertGreater(metrics["score"], GSM8K_BOUND)


class TestMonokernelPastTheWidths(CustomTestCase):
    """A server of six requests at a time, five sent at a time: a verify step of 5
    requests is past the largest width, and one of fewer, as a request ends, on the
    launches. The run's mix of the two follows its timing and is not held."""

    @classmethod
    def setUpClass(cls):
        cls.logs = tuple(
            tempfile.NamedTemporaryFile("w+", suffix=s) for s in (".out", ".err")
        )
        cls.process = _launch(
            extra_args=["--watchdog-timeout", "600"], log=cls.logs, args=ARGS_C3
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)
        for log in getattr(cls, "logs", ()):
            log.close()

    def test_the_covered_batches_run_the_monokernels(self):
        # four of the six captured graphs, on launches no rank refused at load: else
        # the run below could pass on SGLang's own forward alone
        log = _logs(self.logs)
        self.assertEqual(log.count(ROUTED_OF_6), len(RANKS))
        self.assertEqual(REFUSED.findall(log), [], "launches refused at load")

    def test_gsm8k_past_the_largest_width(self):
        metrics = _gsm8k(5)
        print(f"{metrics=}")
        self.assertGreater(metrics["score"], GSM8K_BOUND)


def _per_question(run_dir: Path) -> dict:
    """{question id: answered right}, from sgl-eval's per-sample dumps, as the CI's
    server-accuracy check reads them (scripts/ci/run_model.py)."""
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
    """(lost, gained, p): the questions right on stock and wrong with the launches,
    the reverse, and the exact one-sided p-value of losing at least ``lost`` of the
    discordant questions by chance: the CI's test (scripts/ci/report.py)."""
    common = off.keys() & on.keys()
    lost = sum(1 for q in common if off[q] and not on[q])
    gained = sum(1 for q in common if not off[q] and on[q])
    n = lost + gained
    p = sum(comb(n, k) for k in range(lost, n + 1)) / 2**n if n else 1.0
    return lost, gained, p


def _gsm8k_by_question(threads: int, out_dir: str):
    """GSM8K by sgl-eval, 200 questions ``threads`` at a time: (its metrics, each
    question's verdict)."""
    metrics = run_sgl_eval(
        SimpleNamespace(
            base_url=DEFAULT_URL_FOR_TEST,
            model=SERVED_MODEL,
            eval_name="gsm8k",
            num_examples=200,
            num_threads=threads,
            max_tokens=16384,
            temperature=1.0,
            top_p=0.95,
            seed=0,
            sgl_eval_out_dir=out_dir,
        )
    )
    return metrics, _per_question(Path(metrics["sgl_eval_metrics_path"]).parent)


def _greedy(parallel: int) -> list:
    """The prompts continued greedily, ``parallel`` at a time from an empty cache:
    each request's (tokens a verify step, its tokens)."""
    got = []
    for i in range(0, len(PROMPTS), parallel):
        requests.post(DEFAULT_URL_FOR_TEST + "/flush_cache").raise_for_status()
        r = requests.post(
            DEFAULT_URL_FOR_TEST + "/generate",
            json={
                "text": list(PROMPTS[i : i + parallel]),
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": ACCEPT_TOKENS,
                    "ignore_eos": True,
                },
            },
            timeout=1800,
        )
        r.raise_for_status()
        for one in r.json():
            meta = one["meta_info"]
            steps = meta["completion_tokens"] / meta["spec_verify_ct"]
            got.append((steps, one["output_ids"]))
    return got


def _flush() -> None:
    requests.post(DEFAULT_URL_FOR_TEST + "/flush_cache").raise_for_status()


def _accept_length() -> float:
    """The draft's accept length over the server's lifetime, as the server has it."""
    info = requests.get(DEFAULT_URL_FOR_TEST + "/server_info", timeout=60).json()
    return info["internal_states"][0]["avg_spec_accept_length"]


def _kl_prompts() -> list:
    """The prompts a KL is measured on, as token ids."""
    return get_input_ids(tokenizer_path=MODEL, trust_remote_code=True)[:KL_PROMPTS]


def _logprobs(input_ids: list, new_tokens: int, start: int) -> list:
    """One batch of ``input_ids`` continued greedily by ``new_tokens`` tokens: each
    request's answer, with the logprob of every token from ``start`` on (-1: of the
    new tokens only) and the ``KL_TOP`` likeliest tokens beside each."""
    r = requests.post(
        DEFAULT_URL_FOR_TEST + "/generate",
        json={
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": new_tokens,
                "ignore_eos": True,
            },
            "return_logprob": True,
            "return_text_in_logprobs": False,
            "logprob_start_len": start,
            "top_logprobs_num": KL_TOP,
        },
        timeout=1800,
    )
    r.raise_for_status()
    return r.json()


def _kl_pass(answer: dict, names: tuple, tokens: int) -> dict:
    """One pass's logprobs of a continuation of ``tokens`` tokens: the last
    ``tokens`` items of each of ``names`` in the answer's ``meta_info``, as SGLang
    returns them (an item is [logprob, token id, None]; None for a name it did not
    return), with ``KL_META``."""
    meta = answer["meta_info"]
    kept = {name: meta.get(name) for name in (*names, *KL_META)}
    for name in names:
        if kept[name] is not None:
            kept[name] = kept[name][max(len(kept[name]) - tokens, 0) :]
    return kept


def _kl_request(index: int, prompt: list, decoded: dict, scored: dict) -> dict:
    """A prompt's continuation with both passes' logprobs of its tokens, as ``_kl``
    keeps it: ``decoded`` is the answer that continues ``prompt``, ``scored`` the
    prefill path's for the prompt with the continuation."""
    out = decoded["output_ids"]
    return {
        "index": index,
        "prompt_ids": prompt,
        "output_ids": out,
        "decode": _kl_pass(
            decoded, ("output_token_logprobs", "output_top_logprobs"), len(out)
        ),
        "prefill": _kl_pass(
            scored, ("input_token_logprobs", "input_top_logprobs"), len(out)
        ),
    }


def _kl_of(request: dict) -> float:
    """A prompt's KL (``_kl_request``): the logprobs its continuation's tokens had
    when verify steps emitted them against the prefill path's of the same tokens, as
    sglang.test.kl_test_utils compares the two. Each pass has one logprob a token,
    and it is that token's: a pass short of one would have another token's compared."""
    out, index = request["output_ids"], request["index"]
    assert len(out) == KL_TOKENS, f"prompt {index}: {len(out)} of {KL_TOKENS} tokens"
    passes = (
        ("verify steps", request["decode"]["output_token_logprobs"]),
        ("the prefill path", request["prefill"]["input_token_logprobs"]),
    )
    for name, items in passes:
        ids = [item[1] for item in items or ()]
        assert ids == out, (
            f"prompt {index}: the logprobs of {name} are not its continuation's "
            f"tokens' ({len(ids)} logprobs, {len(out)} tokens)"
        )
    (_, decode), (_, prefill) = passes
    logr = [p[0] - d[0] for d, p in zip(decode, prefill, strict=True)]
    return sum(exp(r) - 1 - r for r in logr) / len(logr)


def _kl_steps(request: dict) -> float:
    """A KL request's tokens a verify step (``_kl_request``), as ``_greedy`` has a
    prompt's."""
    meta = request["decode"]
    return meta["completion_tokens"] / meta["spec_verify_ct"]


def _kl(n: int, arm: str, out_dir: str) -> list:
    """The KL prompts continued greedily ``n`` at a time from an empty cache (a
    verify step then has the rows of up to ``n`` requests), each continuation scored
    again by the prefill path from an empty cache: every request (``_kl_request``,
    with the ``seconds`` its batch's two passes took) and its ``kl``. Before any is
    compared the requests are kept in ``out_dir`` (``kl_<arm>_n<n>.json``, written
    as each batch returns): what a reading by generation depth, or of one arm
    against the other, starts from."""
    prompts = _kl_prompts()
    head = {"arm": arm, "n": n, "kl_tokens": KL_TOKENS, "top_logprobs_num": KL_TOP}
    path = Path(out_dir, f"kl_{arm}_n{n}.json")
    kept = []
    for i in range(0, len(prompts), n):
        batch = prompts[i : i + n]
        _flush()
        start = time.time()
        decoded = _logprobs(batch, KL_TOKENS, -1)
        seconds = {"decode": time.time() - start}
        _flush()
        start = time.time()
        scored = _logprobs(
            [p + d["output_ids"] for p, d in zip(batch, decoded, strict=True)], 0, 0
        )
        seconds["prefill"] = time.time() - start
        for p, d, s in zip(batch, decoded, scored, strict=True):
            kept.append({**_kl_request(len(kept), p, d, s), "seconds": seconds})
        path.write_text(json.dumps({**head, "requests": kept}))
    for request in kept:
        request["kl"] = _kl_of(request)
    return kept


class TestMonokernelAgainstStock(CustomTestCase):
    """The same server without and with --enable-amd-monokernel, stock first, each
    measured the same way: the prompts continued greedily 1 to 4 at a time, then
    GSM8K four at a time, where every verify step of the second arm runs on the
    launches, then the KL of verify steps against the prefill path, 1 to 4 requests
    at a time."""

    @classmethod
    def setUpClass(cls):
        cls.out = tempfile.TemporaryDirectory(prefix="minimax_m31_mi300x_")
        cls.arms = {mono: cls._arm(mono) for mono in (False, True)}

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "out", None) is not None:
            cls.out.cleanup()

    @classmethod
    def _arm(cls, mono: bool) -> dict:
        """One arm's measurements by name; one that failed holds its exception, so
        the others still have their test."""
        got, arm = {}, "the launches" if mono else "stock"
        side = "on" if mono else "off"

        def measure(name, run):
            start = time.time()
            try:
                got[name] = run()
            except Exception as e:  # noqa: BLE001 - its test reports it
                got[name] = e
            what = name if isinstance(name, str) else f"{name[0]}, {name[1]} at a time"
            print(f"{arm}: {what} took {time.time() - start:.0f} s", flush=True)

        logs = tuple(
            tempfile.NamedTemporaryFile("w+", suffix=s) for s in (".out", ".err")
        )
        start = time.time()
        process = _launch(extra_args=["--watchdog-timeout", "600"], log=logs, mono=mono)
        print(f"{arm}: the server was ready in {time.time() - start:.0f} s", flush=True)
        try:
            for n in range(1, COVERED + 1):
                measure(("greedy", n), lambda n=n: _greedy(n))
            out_dir = os.path.join(cls.out.name, side)
            measure("gsm8k", lambda: _gsm8k_by_question(COVERED, out_dir))
            for n in range(1, COVERED + 1):
                measure(("kl", n), lambda n=n: _kl(n, side, cls.out.name))
            measure("accept", _accept_length)
        finally:
            terminate_and_kill_process_tree(process)
            got["log"] = _logs(logs)
            for log in logs:
                log.close()
        return got

    def _both(self, name):
        """(stock's, the launched arm's) measurement ``name``."""
        both = [self.arms[mono][name] for mono in (False, True)]
        for arm, value in zip(("stock", "the launches"), both):
            if isinstance(value, Exception):
                raise AssertionError(f"{arm}: {name} did not run") from value
        return both

    def test_the_launched_arm_ran_the_launches_and_stock_did_not(self):
        off, on = (self.arms[mono]["log"] for mono in (False, True))
        self.assertEqual(on.count(ROUTED), len(RANKS))
        self.assertEqual(REFUSED.findall(on), [], "launches refused at load")
        ran = {(int(r), int(w)) for r, w, _, _ in RAN.findall(on)}
        missing = [(r, w) for r in RANKS for w in WIDTHS if (r, w) not in ran]
        self.assertEqual(missing, [], "no step on the launches on (rank, rows)")
        self.assertNotIn(forward.NAME, off)
        self.assertNotIn("monokernel minimax_m31_hip", off)

    def test_gsm8k_question_by_question(self):
        (m_off, off), (m_on, on) = self._both("gsm8k")
        self.assertEqual(len(off), 200)
        self.assertEqual(off.keys(), on.keys())
        lost, gained, p = _mcnemar(off, on)
        print(
            f"GSM8K: stock {m_off['score']:.4f}, the launches {m_on['score']:.4f}; "
            f"{lost} lost / {gained} gained, p={p:.3f}"
        )
        self.assertFalse(lost > gained and p < ALPHA, (lost, gained, p))

    def test_greedy_tokens_and_accept_length_are_stock_s(self):
        # the same requests in both arms: their tokens, and tokens a verify step
        same, low, pooled = {}, {}, ([], [])
        for n in range(1, COVERED + 1):
            arms = self._both(("greedy", n))
            # every prompt was answered in both arms: none drops out of the means
            answered = [len(arm) for arm in arms]
            self.assertEqual(answered, [len(PROMPTS)] * 2, f"requests, {n} at a time")
            for name, arm, steps_of in zip(("stock", "the launches"), arms, pooled):
                each = " ".join(f"{steps:.3g}" for steps, _ in arm)
                print(f"accept length, {n} at a time, a prompt: {name} {each}")
                steps_of += [steps for steps, _ in arm]
            off, on = (sum(steps for steps, _ in arm) / len(arm) for arm in arms)
            same[n] = sum(a[1] == b[1] for a, b in zip(*arms))
            print(
                f"accept length, {n} at a time: stock {off:.3f}, the launches "
                f"{on:.3f} ({on / off - 1:+.1%}); {same[n]} of {len(PROMPTS)} "
                "requests' tokens the same in both arms"
            )
            if not on > (1 - ACCEPT_LOSS) * off:
                low[n] = (off, on)
        lifetime = [self.arms[mono].get("accept") for mono in (False, True)]
        if all(isinstance(value, float) for value in lifetime):
            print(
                "accept length over each server's lifetime (not compared): stock "
                f"{lifetime[0]:.3f}, the launches {lifetime[1]:.3f} "
                f"({lifetime[1] / lifetime[0] - 1:+.1%})"
            )
        # one request at a time, a step is its 8 rows: the launches' tokens are stock's
        # where stock's routed experts run on triton_kernels, as the launches' do, and
        # at each batch size the accept length is held on its own
        if EXPERTS_KERNEL_LINE not in self.arms[False]["log"]:
            self.assertEqual(same[1], len(PROMPTS), "tokens of one request at a time")
            self.assertEqual(low, {}, "accept length (stock's, the launches') below it")
            return
        # A stock arm that ran them in its own kernel differs from the launches in an
        # order of sums: of that arm the counts are said, not held, and the accept
        # length is held over every greedily continued request, the KL's among them
        print(
            "stock ran its routed experts in moe.w4a16_experts_gfx942: "
            f"{sum(same.values())} of {COVERED * len(PROMPTS)} requests' tokens "
            "the same in both arms, not held (the arms differ in an order of sums)"
        )
        for n in range(1, COVERED + 1):
            for steps_of, arm in zip(pooled, self._both(("kl", n))):
                steps_of += [_kl_steps(request) for request in arm]
        off, on = (sum(steps) / len(steps) for steps in pooled)
        print(
            f"accept length over the greedy requests: stock {off:.3f}, the launches "
            f"{on:.3f} ({on / off - 1:+.1%}, {len(pooled[1])} requests)"
        )
        self.assertGreater(on, (1 - ACCEPT_LOSS) * off)

    def test_verify_steps_match_prefill_as_stock_s_do(self):
        means, alike = {}, {}
        for n in range(1, COVERED + 1):
            arms = self._both(("kl", n))
            # the same prompts in both arms, each answered: none drops out of a mean
            answered = [len(arm) for arm in arms]
            self.assertEqual(answered, [KL_PROMPTS] * 2, f"requests, {n} at a time")
            prompts = [[request["prompt_ids"] for request in arm] for arm in arms]
            self.assertTrue(prompts[0] == prompts[1], f"prompts, {n} at a time")
            kls = [[request["kl"] for request in arm] for arm in arms]
            off, on = means[n] = [sum(arm) / len(arm) for arm in kls]
            # the prompts whose every token had stock's logprob with the launches
            logprobs = [
                [request["decode"]["output_token_logprobs"] for request in arm]
                for arm in arms
            ]
            alike[n] = sum(a == b for a, b in zip(*logprobs))
            times = f" ({on / off:.2f} times)" if off else ""
            print(
                f"KL against prefill, {n} at a time: stock {off:.4g}, the launches "
                f"{on:.4g}{times}; {alike[n]} of {KL_PROMPTS} prompts' logprobs the "
                "same in both arms"
            )
            for name, arm in zip(("stock", "the launches"), kls):
                each = " ".join(f"{kl:.3g}" for kl in arm)
                print(f"KL against prefill, {n} at a time, a prompt: {name} {each}")
        # Where stock ran its routed experts in its own kernel the launches differ from
        # it in an order of sums. An arm whose logprobs are stock's at every token of
        # every prompt did not run these requests on the launches (or stock did not
        # run them in that kernel), and what is held below would be stock's against
        # itself. Where stock ran them on triton_kernels the arms may be the same
        if EXPERTS_KERNEL_LINE in self.arms[False]["log"]:
            same = [n for n, count in alike.items() if count == KL_PROMPTS]
            self.assertEqual(same, [], "requests at a time with stock's logprobs")
        bound = max(KL_BOUND, 2 * max(off for off, _ in means.values()))
        print(f"KL against prefill: the bound of this run is {bound:.4g}")
        for n, (off, on) in means.items():
            self.assertLess(on, bound, f"{n} at a time")
            self.assertLess(on, KL_RATIO * off, f"{n} at a time")


class TestMonokernelCheck(CustomTestCase):
    def test_every_eager_step_is_held_to_sglangs(self):
        # check mode: eager steps, each against SGLang's own forward on the same batch
        with (
            tempfile.NamedTemporaryFile("w+", suffix=".out") as out,
            tempfile.NamedTemporaryFile("w+", suffix=".err") as err,
        ):
            process = _launch(
                extra_env={"SGLANG_AMD_MONO_CHECK": "1"},
                extra_args=[
                    "--cuda-graph-backend-decode",
                    "disabled",
                    "--cuda-graph-backend-prefill",
                    "disabled",
                    "--watchdog-timeout",
                    "600",
                ],
                log=(out, err),
                real_acceptance=False,
            )
            try:
                _every_width()
            finally:
                terminate_and_kill_process_tree(process)
            log = _logs((out, err))
        # nothing is outside what the launches declare
        violations = VIOLATION.findall(log)
        self.assertEqual(violations, [], "\n".join(violations[:20]))
        # the launches are the bits of check mode's reference (SGLang's own modules,
        # its routed experts on triton_kernels): none declares a bound against it
        self.assertEqual(forward.bounds(), {}, "written for launches without a bound")
        every = [(r, w) for r in RANKS for w in WIDTHS]
        # every served launch's lines, a layer at a time: on every rank at every
        # width, and each SGLang's bit for bit
        lines = [
            (int(r), int(layer), segment, int(w), text)
            for r, layer, segment, w, text in LAYER.findall(log)
        ]
        print(f"{len(lines)} checked launches logged")
        outside = [
            (r, layer, segment, w, bad)
            for r, layer, segment, w, text in lines
            if (bad := _outside(text))
        ]
        self.assertEqual(outside, [], "launches that are not SGLang's bit for bit")
        for name in _served():
            logged = {(r, w) for r, _, segment, w, _ in lines if segment == name}
            missing = [at for at in every if at not in logged]
            self.assertEqual(missing, [], f"no {name} line on (rank, rows)")
        steps = [(int(r), int(w), text) for r, w, text in STEP.findall(log)]
        print(f"{len(steps)} checked steps logged")
        # every logged step is SGLang's, and every rank logs every width
        self.assertEqual([s for s in steps if not BITWISE.fullmatch(s[2])], [])
        logged = {(r, w) for r, w, _ in steps}
        self.assertEqual([at for at in every if at not in logged], [])
        # SGLang's standard path. Where this server's SGLang runs its routed experts
        # in its own kernel, every MoE layer's FFN launch is also held to that, on
        # every rank at every width, within what the spec declares (a line outside it
        # is a violation, none above). Where it runs them on triton_kernels the
        # standard path is the reference of the lines above: no such line
        standard = {
            (int(r), int(layer), int(w)) for r, layer, w, _ in STANDARD.findall(log)
        }
        if EXPERTS_KERNEL_LINE in log:
            print(f"{len(STANDARD.findall(log))} launches held to the standard path")
            self.assertEqual(set(forward.STANDARD_PATH_BOUNDS), STANDARD_NAMES)
            missing = [
                (r, layer, w)
                for r, w in every
                for layer in MOE_LAYERS
                if (r, layer, w) not in standard
            ]
            self.assertEqual(missing[:20], [], "no standard path line on these")
        else:
            print("SGLang's routed experts run on triton_kernels: its standard path")
            self.assertEqual(standard, set())


class TestMonokernelFault(CustomTestCase):
    """Only on cards no other job shares: the stop faults every GPU of the server."""

    expect_server_exit = True

    def test_a_stalled_rank_stops_the_server_without_tokens(self):
        # rank 1 stalls at the first wait of a launch once 5000 launches of its kind
        # have run. A step is 56 launches of the MoE layers' kind, and startup runs
        # about 900 of them (a width's two warm-up steps before its capture, then
        # the server's warm-up requests, one a tokenizer worker): the stall comes
        # some 70 verify steps into the request below, which takes about 500. At
        # the deadline (watchdog / 2) every rank stops. --watchdog-timeout 120 still
        # leaves startup's JIT builds room
        with (
            tempfile.NamedTemporaryFile("w+", suffix=".out") as out,
            tempfile.NamedTemporaryFile("w+", suffix=".err") as err,
        ):
            process = _launch(
                extra_env={
                    "SGLANG_AMD_MONO_FAULT_INJECT": "1:1:5000",
                    # the stop faults every GPU on purpose: no crash dumps (each
                    # rank's VRAM, py-spy of each scheduler with no timeout), which
                    # can outlast the wait for the stop below
                    "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
                    "SGLANG_PYSPY_DUMP_BEFORE_CRASH": "0",
                    "SGLANG_CUDA_COREDUMP_BEFORE_CRASH": "0",
                },
                extra_args=["--watchdog-timeout", "120"],
                log=(out, err),
                real_acceptance=False,
            )
            try:
                try:
                    r = requests.post(
                        DEFAULT_URL_FOR_TEST + "/generate",
                        json={
                            "text": "Write a long essay about lighthouses.",
                            "sampling_params": {
                                "max_new_tokens": 2048,
                                "temperature": 0,
                                "ignore_eos": True,
                            },
                        },
                        timeout=600,
                    )
                    ok = r.status_code == 200 and r.json().get("text")
                except requests.RequestException:
                    ok = False
                self.assertFalse(ok, "a failed step's tokens reached the client")
                deadline = time.time() + 300
                while process.poll() is None and time.time() < deadline:
                    time.sleep(2)
                self.assertIsNotNone(process.poll(), "the server kept running")
                log = _logs((out, err))
                # a failed wait stops the launch with a store to the null page: the
                # GPUs fault at 0x0 / (nil) and nowhere else
                faults = re.findall(
                    r"(?:faulting addr: |on address )(0x[0-9a-fA-F]+|\(nil\))", log
                )
                self.assertTrue(faults, log[-2000:])
                self.assertEqual(set(faults) - {"0x0", "(nil)"}, set(), faults)
            finally:
                terminate_and_kill_process_tree(process)


if __name__ == "__main__":
    unittest.main()
