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
every width, and the log has no ``monokernel check violation``; with no launch at
all so is the step through each launch hand-off around SGLang's own modules.

A wait that stalls on one rank stops every rank of the server before a token of the
failed step is sent (``TestMonokernelFault``). The stop faults every GPU of the
server on purpose: run that class only on cards no other job shares.

A chat GSM8K run holds the answers (gross failures) twice. With four requests at a
time (InferenceX at two) every verify step runs on the launches, at the width the
batch has as requests end and begin. On a server of six requests at a time (at
three), with five running the batch is past the largest width, and back on it each
time one ends: the verify steps of 5 requests run SGLang's own forward on the caches
the launches wrote, and the launches' steps follow on its.

Against stock (AGENTS.md, "The comparison protocol"): the same server without the
flag and then with it, one after the other on this host, each measured the same way.
GSM8K by sgl-eval, question by question, with the CI's test of a significant loss;
and the same prompts continued greedily 1 to 4 at a time: one at a time the two
servers' tokens are the same, and at every batch size the draft's accept length is
stock's within a bound. The launched arm's log shows the launches, and stock's none.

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
from math import comb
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
# chat GSM8K, 200 questions, greedy: 0.970 with four requests at a time (every step
# on the launches) and 0.965 with five (past the largest width and back). The bound
# is the one of the model's MI35x servers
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
HAND_OFF = re.compile(
    r"monokernel check: rank (\d+), step \d+ of (\d+) rows, hand-off (.+?) around "
    r"SGLang's own modules: (.*)"
)
BITWISE = re.compile(
    r"the hidden states and \d+ captured are SGLang's bit for bit, and SGLang's own "
    r"forward repeats itself"
)
# a launch's line: its outputs against SGLang's own on the same input, a layer
LAYER = re.compile(r"monokernel check: rank (\d+), layer (\d+) (\w+), (\d+) rows: (.*)")
# the line every model's check mode logs for a result outside what its launches
# declare
VIOLATION = re.compile(r"monokernel check violation: .*")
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
# inputs: the two arms' tokens are the same. Two to four at a time, a step's batch
# forms as the requests arrive and SGLang's own numerics follow a step's rows, so
# there the draft's accept length (tokens a verify step) is held instead: with the
# launches it may not fall below stock's by more than this. The bound is room for
# batches that form otherwise from one server to the next: stock against stock was
# not measured.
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
        if whole is getattr(forward, "WHOLE_ENDS_LAUNCH", None):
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
    last = (run.stdout.strip().splitlines() or ["- 0"])[-1].split()
    return (last[0], int(last[1])) if run.returncode == 0 else ("-", 0)


def setUpModule():
    arch, count = _devices()
    if not arch.startswith("gfx94") or count < len(RANKS):
        raise unittest.SkipTest(
            f"needs {len(RANKS)} gfx942 GPUs (MI300X), this host has {count} of "
            f"{arch}: the CI's nodes are MI355X, so this file is run by hand on MI300X"
        )


def _launch(extra_env=None, extra_args=(), log=None, args=ARGS_C2, mono=True):
    # (an argument given again takes the later value: a test's own
    # --watchdog-timeout stands for the recipe's)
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
    """A server of six requests at a time: with five running, the batch steps back
    on the largest width each time a request ends and past it as the next begins."""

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


class TestMonokernelAgainstStock(CustomTestCase):
    """The same server without and with --enable-amd-monokernel, stock first, each
    measured the same way: the prompts continued greedily 1 to 4 at a time, then
    GSM8K four at a time, where every verify step of the second arm runs on the
    launches."""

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
            out_dir = os.path.join(cls.out.name, "on" if mono else "off")
            measure("gsm8k", lambda: _gsm8k_by_question(COVERED, out_dir))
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
        pooled, same = ([], []), {}
        for n in range(1, COVERED + 1):
            arms = self._both(("greedy", n))
            for name, values, arm in zip(("stock", "the launches"), pooled, arms):
                values += [steps for steps, _ in arm]
                each = " ".join(f"{steps:.3g}" for steps, _ in arm)
                print(f"accept length, {n} at a time, a prompt: {name} {each}")
            same[n] = sum(a[1] == b[1] for a, b in zip(*arms))
        off, on = (sum(values) / len(values) for values in pooled)
        print(
            f"accept length on the greedy prompts: stock {off:.3f}, the launches "
            f"{on:.3f} ({on / off - 1:+.1%}; {len(pooled[1])} requests); of "
            f"{len(PROMPTS)} requests' tokens the same in both arms, by the requests "
            f"at a time: {same}"
        )
        # one request at a time, a step is its 8 rows: the launches' tokens are stock's
        self.assertEqual(same[1], len(PROMPTS), "tokens of one request at a time")
        self.assertGreater(on, (1 - ACCEPT_LOSS) * off)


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
            )
            try:
                _every_width()
            finally:
                terminate_and_kill_process_tree(process)
            log = _logs((out, err))
        # nothing is outside what the launches declare
        violations = VIOLATION.findall(log)
        self.assertEqual(violations, [], "\n".join(violations[:20]))
        # the launches are SGLang's bit for bit: none declares a bound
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
        if forward.launchables():
            return
        # with no launch, so is the step through each launch hand-off around
        # SGLang's own modules
        hand_offs = [
            (int(r), int(w), name, text) for r, w, name, text in HAND_OFF.findall(log)
        ]
        self.assertEqual([h for h in hand_offs if h[3] != "bit for bit SGLang's"], [])
        names = {" + ".join(run) for run in forward.HANDOFF_RUNS}
        for r, w in every:
            got = {name for rank, rows, name, _ in hand_offs if (rank, rows) == (r, w)}
            self.assertEqual(got, names, f"rank {r}, {w} rows")


class TestMonokernelFault(CustomTestCase):
    """Only on cards no other job shares: the stop faults every GPU of the server."""

    expect_server_exit = True

    def test_a_stalled_rank_stops_the_server_without_tokens(self):
        if not forward.launchables():
            self.skipTest("this build serves no launch: no wait to stall")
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
