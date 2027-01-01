# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 with --enable-amd-monokernel on MI300X (gfx942), TP8 on the FP8 checkpoint
(``glm53_mi300x_server.py``), across the switch points: decode steps of 1 to 16 rows
run the kernels, wider ones the normal path, and requests join and leave a running
batch that steps past 16 rows and back (a short GSM8K run, for gross failures); the
tokens of covered steps scored again by the normal prefill path (KL consistency);
with MTP, verify steps of 1 to 4 requests (4, 8, 12 and 16 rows) on the kernels and
the NextN draft on SGLang's path (GSM8K and the draft's accept length); each covered
layer against the normal one, in decode and verify steps, in verify steps of 6 rows a
request (one request between the kernel widths, run at width 8; two requests at width
12), and in verify steps on the bf16 MLA cache, the dense layers' MLPs and the tail's
logits included; the hidden states a covered step returns; and a fault on one rank
that stops the server before any token of the failed step is sent.

As ``test_glm53_server.py`` is for gfx950, with gfx942's rows. Needs 8 gfx942 GPUs and
the checkpoint ``GLM_53_MODEL_PATH`` names. The CI's nodes are gfx950, where every
test here is skipped; run it by hand on 8 x MI300X and attach the result to the PR:

    python3 -m pytest -v test/e2e/test_glm53_mi300x_server.py
"""

import json
import math
import os
import re
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
import torch
from glm53_mi300x_server import ARGS, ENV, MODEL, MTP
from sglang.test.kl_test_utils import (
    test_input_output_logprobs_match_helper as assert_logprobs_match,
)
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

from sgl_amd_mono.glm53.gfx942 import admission, layout


def _gfx942_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx942" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


pytestmark = pytest.mark.skipif(
    _gfx942_gpus() < 8, reason="needs 8 gfx942 GPUs (MI300X)"
)

LAUNCH_TIMEOUT = 3600
# the rows of a step the launches take on gfx942
MAX_ROWS = max(admission.ROWS)
# The normal path scores about 0.97 on GSM8K (thinking on); the bound is for gross
# failures
GSM8K_BOUND = 0.90
# Decode against prefill, one batch of prompts at a time (every decode step covered):
# gfx950's bound for this checkpoint
KL_BOUND = 0.06
# MTP (3 draft tokens): gfx950's bound, for gross failures
MTP_ACCEPT_BOUND = 2.5
# the startup lines of a build whose every layer is a launch, layer 0 from the
# step's tokens (``glm53/gfx942/forward.py``)
EVERY_LAYER = (
    "the 78 layers and the tail run as launches (1 embed, 2 dense, 18 index, 57 shared)"
)
FROM_TOKENS = "layer 0's launch starts from the step's tokens"


def _launch(extra_env=None, extra_args=(), log=None, args=ARGS):
    env = {**os.environ, **ENV, **(extra_env or {})}
    return popen_launch_server(
        MODEL,
        DEFAULT_URL_FOR_TEST,
        timeout=LAUNCH_TIMEOUT,
        other_args=args + ["--enable-amd-monokernel", *extra_args],
        env=env,
        return_stdout_stderr=log,
    )


def _gsm8k():
    """GSM8K, 200 questions 20 at a time, thinking on."""
    return run_sgl_eval(
        SimpleNamespace(
            base_url=DEFAULT_URL_FOR_TEST,
            model=MODEL,
            eval_name="gsm8k",
            num_examples=200,
            num_threads=20,
            max_tokens=32768,
            temperature=1.0,
            top_p=0.95,
            seed=42,
            sgl_eval_thinking=True,
        )
    )


class TestMonokernelDecode(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.process = _launch(extra_args=["--watchdog-timeout", "1200"])

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)

    def test_gsm8k_past_the_largest_width(self):
        # 20 requests at a time: the batch steps past 16 rows as it fills, and back
        # as it drains
        metrics = _gsm8k()
        print(f"{metrics=}")
        self.assertGreater(metrics["score"], GSM8K_BOUND)

    def test_covered_steps_match_prefill(self):
        # one graph per batch (ignore_eos keeps its rows): 2, 3, 7, 8, 9, 12, 13 and
        # 16 rows (widths 2, 4, 8, 8, 12, 12, 16 and 16, pad rows at 3, 7, 9 and 13).
        # Each graph reads its own page table; with the cache flushed, a graph
        # replayed first on another's reads none of this batch's pages
        for rows in (2, 3, 7, 8, 9, 12, 13, 16):
            requests.post(DEFAULT_URL_FOR_TEST + "/flush_cache").raise_for_status()
            assert_logprobs_match(
                DEFAULT_URL_FOR_TEST,
                {MODEL: {"kl_div": KL_BOUND}},
                MODEL,
                max_samples=rows,
                max_new_tokens=512,
                trust_remote_code=True,
            )


class TestMonokernelMtp(CustomTestCase):
    process = None

    @classmethod
    def setUpClass(cls):
        cls.out = tempfile.NamedTemporaryFile("w+", suffix=".out")
        cls.err = tempfile.NamedTemporaryFile("w+", suffix=".err")
        cls.process = _launch(
            extra_args=[*MTP, "--watchdog-timeout", "1200"], log=(cls.out, cls.err)
        )

    @classmethod
    def tearDownClass(cls):
        if cls.process is not None:
            terminate_and_kill_process_tree(cls.process)
        cls.out.close()
        cls.err.close()

    def test_gsm8k_and_accept_length_past_the_largest_width(self):
        # 20 requests at a time: verify steps of 1 to 4 requests run the kernels,
        # wider ones the normal path. A verify row that attends the wrong keys of
        # its draft chain lowers the accept length before the score
        metrics = _gsm8k()
        info = requests.get(DEFAULT_URL_FOR_TEST + "/server_info").json()
        accept = info["internal_states"][0]["avg_spec_accept_length"]
        print(f"{metrics=} {accept=}")
        self.assertGreater(metrics["score"], GSM8K_BOUND)
        self.assertGreater(accept, MTP_ACCEPT_BOUND)
        self.err.seek(0)
        self.out.seek(0)
        log = self.err.read() + self.out.read()
        # every layer is a launch: the layers that run their indexer too, and layer
        # 0 from the step's tokens
        self.assertIn(EVERY_LAYER, log)
        self.assertIn(FROM_TOKENS, log)
        # the NextN draft runs SGLang's path on gfx942: no draft step is a launch
        self.assertIn("the MTP draft runs SGLang's path", log)
        self.assertNotIn("runs the MTP draft step", log)


class TestMonokernelCheck(CustomTestCase):
    # the server recipe the checks launch
    recipe = ARGS

    def test_each_covered_layer_within_its_numerics(self):
        # 1, 3, 8, 9, 12, 13 and 16 rows run at widths 2, 4, 8, 12, 12, 16 and 16
        # (pad rows at 1, 3, 9 and 13), and the long prompts' positions pass 2048,
        # where the indexer selects keys: one request and decode steps of 8, 9, 12, 13
        # and 16 (at 9 and at 13 the rows that select sit beside three pad rows)
        short = tuple((n, 2) for n in (1, 3, 8, 9, 12, 13, 16))
        long = tuple((n, 200) for n in (1, 8, 9, 12, 13, 16))
        self._check_layers(
            [],
            (*short, *long),
            new_tokens=4,
            rows=(1, 3, 8, 9, 12, 13, 16),
            past_rows=(1, 8, 9, 12, 13, 16),
        )

    def test_each_covered_verify_layer_within_its_numerics(self):
        # MTP verify steps of 1 to 4 requests (4, 8, 12 and 16 rows) past 2048 keys,
        # on the recipe's FP8 MLA cache. The check poisons the cached scales of this
        # step's keys, so a launch that reads a row's earlier drafts from the cache
        # scores them at the poison's magnitude, selected or not (layer.topk_own)
        self._check_layers(
            MTP,
            ((1, 200), (2, 200), (3, 200), (4, 200)),
            new_tokens=16,
            rows=(4, 8, 12, 16),
        )

    def test_each_covered_verify_layer_within_its_numerics_with_bf16_kv(self):
        # the same on a bf16 MLA cache, which must be asked for
        self._check_layers(
            [*MTP, "--kv-cache-dtype", "bf16"],
            ((1, 200), (2, 200), (3, 200), (4, 200)),
            new_tokens=16,
            rows=(4, 8, 12, 16),
            kv="bfloat16",
        )

    def test_each_covered_layer_past_the_parallel_top_k(self):
        # rows of about 108k keys at widths 2 and 4, of about 36k keys at width 8, of
        # about 24k keys at width 12 and of about 18k keys at width 16: past 98304
        # keys a row's top-k runs on every slice of a round of the grid (a row past
        # 64 x 8,192 keys, which takes more slices, is the kernel tests':
        # test_glm53_gfx942_kernels.py)
        past = 98304
        self.assertGreaterEqual(
            past, layout.INDEX_ROUND_SLICES * layout.INDEX_SEL_SLICE_KEYS
        )
        self._check_layers(
            [],
            ((1, 9000), (3, 9000), (8, 3000), (12, 2000), (16, 1500)),
            new_tokens=4,
            rows=(1, 3, 8, 12, 16),
            past=past,
        )

    def test_each_covered_verify_layer_between_kernel_widths(self):
        # 5 draft tokens: a verify step has 6 rows a request. One request runs at
        # width 8 with 2 pad rows, two at width 12 with none
        mtp = [*MTP]
        mtp[mtp.index("--speculative-num-steps") + 1] = "5"
        mtp[mtp.index("--speculative-num-draft-tokens") + 1] = "6"
        self._check_layers(mtp, ((1, 200), (2, 200)), new_tokens=16, rows=(6, 12))

    def _check_layers(
        self,
        extra_args,
        batches,
        new_tokens,
        rows,
        past=2048,
        past_rows=(),
        kv=None,
    ):
        """SGLANG_AMD_MONO_CHECK (eager) on one server, each (requests, repeats)
        batch of a record prompt in turn: both kinds of layer checked at every
        count in ``rows`` the launches take, an indexer layer past ``past`` keys (at
        each count in ``past_rows`` the launches take), and no violation. ``kv``:
        the KV-cache dtype the server must report (SGLang can replace the one asked
        for)."""
        from transformers import AutoTokenizer

        rows = tuple(r for r in rows if r <= MAX_ROWS)
        past_rows = tuple(r for r in past_rows if r <= MAX_ROWS)
        para = "The river valley archive lists the flood height of every year. "
        tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
        with (
            tempfile.NamedTemporaryFile("w+", suffix=".out") as out,
            tempfile.NamedTemporaryFile("w+", suffix=".err") as err,
        ):
            process = _launch(
                extra_env={"SGLANG_AMD_MONO_CHECK": "1"},
                extra_args=[
                    # eager: the recipe names its graph backends, and SGLang takes
                    # a named backend over --disable-decode-cuda-graph and its like
                    "--cuda-graph-backend-decode",
                    "disabled",
                    "--cuda-graph-backend-prefill",
                    "disabled",
                    "--watchdog-timeout",
                    "1200",
                    *extra_args,
                ],
                log=(out, err),
                args=self.recipe,
            )
            try:
                for n, repeats in batches:
                    # The batch's rows must decode together, but the server tokenizes
                    # long texts one at a time, seconds apart, and prefills long
                    # prompts a few at a time: a request in first would decode its
                    # few tokens alone. So the prompts go as token ids, and one token
                    # each first puts every prompt in the radix cache.
                    ids = [
                        tokenizer(f"Record {i}. " + para * repeats)["input_ids"]
                        for i in range(n)
                    ]
                    for tokens in (1, new_tokens):
                        r = requests.post(
                            DEFAULT_URL_FOR_TEST + "/generate",
                            json={
                                "input_ids": ids,
                                "sampling_params": {
                                    "max_new_tokens": tokens,
                                    "temperature": 0,
                                },
                            },
                            timeout=600,
                        )
                        r.raise_for_status()
            finally:
                terminate_and_kill_process_tree(process)
            err.seek(0)
            out.seek(0)
            log = err.read() + out.read()
        if kv is not None:
            self.assertIn(f"'kv_cache_dtype': '{kv}'", log)
        checks = re.findall(
            r"monokernel check layer \d+ \((indexer|shared|dense), (\d+) rows, "
            r"positions \d+\.\.(\d+)\): (.*)",
            log,
        )
        # each dense layer's MLP and each tail: (rows, fields)
        mlps = re.findall(
            r"monokernel check dense MLP layer \d+ \((\d+) rows\): (.*)", log
        )
        tails = re.findall(r"monokernel check tail \((\d+) rows\): (.*)", log)
        values = {}
        for fields in [c[3] for c in checks] + [m[1] for m in mlps + tails]:
            for name, v in re.findall(r"(\S+)=(\S+)", fields):
                values.setdefault(name, []).append(float(v))
        for name, vs in sorted(values.items()):
            print(f"{name}: min {min(vs):.6g} max {max(vs):.6g} ({len(vs)} checks)")
        seen = {(kind, int(n)) for kind, n, _, _ in checks}
        want = {(kind, n) for kind in ("indexer", "shared", "dense") for n in rows}
        self.assertTrue(want <= seen, seen)
        for found in (mlps, tails):
            self.assertEqual({int(n) for n, _ in found} & set(rows), set(rows))
        self.assertIn("layer.topk_exact.max_abs", values)
        self.assertTrue(
            any(k == "indexer" and int(hi) >= past for k, _, hi, _ in checks)
        )
        for r in past_rows:
            self.assertTrue(
                any(
                    k == "indexer" and int(n) == r and int(hi) >= past
                    for k, n, hi, _ in checks
                ),
                f"no indexer check of {r} rows past {past} keys",
            )
        if "--speculative-algorithm" in extra_args:
            # the NextN draft runs SGLang's path on gfx942: no draft step is checked
            self.assertIn("the MTP draft runs SGLang's path", log)
            self.assertNotIn("monokernel check draft", log)
        violations = re.findall(r"monokernel check violation: .*", log)
        self.assertEqual(violations, [], "\n".join(violations[:20]))


def _lm_head() -> torch.Tensor:
    """The checkpoint's LM head [vocab, hidden]."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    def path(name):
        if os.path.isdir(MODEL):
            return os.path.join(MODEL, name)
        return hf_hub_download(MODEL, name)

    index = json.load(open(path("model.safetensors.index.json")))
    with safe_open(path(index["weight_map"]["lm_head.weight"]), "pt") as f:
        return f.get_tensor("lm_head.weight")


# a bf16 value's significant bits
BF16_BITS = 8
# What a logit recomputed here may be off by, as a share of its bf16 step: the tail
# adds a logit's products in another order than the f32 matrix product below. A bf16
# step is 2**16 f32 units in the last place, so this is 655 of them
RESUM_SHARE = 0.01


def _bf16(value: float) -> float:
    """``value`` rounded to bf16 (to nearest, ties to even), as the tail leaves a
    logit."""
    return float(torch.tensor(value, dtype=torch.float32).to(torch.bfloat16))


def _bf16_step(value: float) -> float:
    """The gap between neighbouring bf16 values at ``value``'s size."""
    if value == 0.0:
        return 0.0
    return 2.0 ** (math.floor(math.log2(abs(value))) - (BF16_BITS - 1))


def _sampled_rows(outputs, head: torch.Tensor) -> list:
    """Each decode row a /generate response returns, times the LM head in f32:
    (prompt, step, sampled token, its logit, the largest logit's token, that
    logit). A response with fewer sampled tokens than rows raises."""
    rows = []
    for prompt, out in enumerate(outputs):
        # hidden_states[0] is the prefill's block; row i the step sampling token i
        decode = torch.tensor(out["meta_info"]["hidden_states"][1:])
        logits = decode @ head.T
        sampled = out["output_ids"][1 : 1 + len(decode)]
        for step, (row, token) in enumerate(zip(logits, sampled, strict=True)):
            top = int(row.argmax())
            logit, largest = float(row[token]), float(row[top])
            rows.append((prompt, step, token, logit, top, largest))
    return rows


def _untied_rows(rows, show: bool = True) -> list:
    """The ``_sampled_rows`` whose sampled token does not tie the row's largest logit
    in bf16: its logit rounds to less than the largest does, each moved toward the
    other first by ``RESUM_SHARE`` of the larger of their bf16 steps. As (prompt,
    step, sampled token, the largest logit's token). ``show`` prints every row whose
    largest logit is another token's: both logits and what they round to."""
    untied = []
    for prompt, step, token, logit, top, largest in rows:
        if token == top:
            continue
        delta = RESUM_SHARE * max(_bf16_step(logit), _bf16_step(largest))
        tied = _bf16(logit + delta) >= _bf16(largest - delta)
        if show:
            print(
                f"prompt {prompt} step {step}: sampled {token} ({logit:.6f}, bf16 "
                f"{_bf16(logit):.6f}), the largest is {top} ({largest:.6f}, bf16 "
                f"{_bf16(largest):.6f}): {'a tie' if tied else 'no tie'} in bf16"
            )
        if not tied:
            untied.append((prompt, step, token, top))
    return untied


class TestMonokernelHiddenStates(CustomTestCase):
    def test_returned_hidden_states_give_the_sampled_tokens(self):
        # Each covered decode step's returned row is the final norm's, and the server
        # samples (greedy) from that row's logits as the tail leaves them: bf16. Two
        # logits that round to one bf16 value tie, and either may be the token it
        # takes. So the sampled token's logit, times the LM head in f32 here, rounds
        # to no less than the row's largest does. The control pairs each row with the
        # token the step after it sampled, which must not pass
        process = _launch(
            extra_args=["--enable-return-hidden-states", "--watchdog-timeout", "1200"]
        )
        try:
            r = requests.post(
                DEFAULT_URL_FOR_TEST + "/generate",
                json={
                    "text": [
                        "The capital of France is",
                        "Count from one to ten: one, two,",
                        "Write a haiku about the sea.",
                    ],
                    "sampling_params": {"max_new_tokens": 8, "temperature": 0},
                    "return_hidden_states": True,
                },
                timeout=600,
            )
            r.raise_for_status()
        finally:
            terminate_and_kill_process_tree(process)
        outputs, head = r.json(), _lm_head().float()
        rows = _sampled_rows(outputs, head)
        hits = sum(token == top for _, _, token, _, top, _ in rows)
        print(f"decode rows giving the sampled token: {hits} / {len(rows)}")
        self.assertGreaterEqual(len(rows), 15)
        self.assertEqual(
            _untied_rows(rows), [], "sampled tokens below the row's largest in bf16"
        )
        late = [
            dict(out, output_ids=ids[:1] + ids[2:] + ids[1:2])
            for out in outputs
            for ids in [out["output_ids"]]
        ]
        self.assertNotEqual(
            _untied_rows(_sampled_rows(late, head), show=False),
            [],
            "rows paired with the next step's tokens pass",
        )


# The fault test reads the server's log as test_glm53_flash_mi300x_server.py does (its
# _logs, _text, _settled, _not_ready, _stalled and _fault_cards, and the kernel its
# FAULT_KERNEL reads), with this server's numbers and names.

# the server's line once its warm-up request is answered
READY = "The server is fired up and ready to roll!"
# its line of a step: every prefill, and one decode step in 40 unless told otherwise
STEP = re.compile(r"(?:Prefill|Decode) batch, #")
# ROCm's lines of a memory fault: "<its clock> us:  Memory Fault Error [host: ..., GPU
# index: 2, faulting addr: 0x0, kernel: glm5_monokernel_0]", or "... on address (nil)"
FAULT = re.compile(r"(?:faulting addr: |on address )(0x[0-9a-fA-F]+|\(nil\))")
# the card of the server's a fault is on, in the line that names its address
FAULT_CARD = re.compile(r"GPU index: (\d+), faulting addr: (0x[0-9a-fA-F]+)")
# the kernel that line names, and how this model's launches are named: every layer's
# and the tail's are builds of gfx942/kernel.py's one kernel function, whose name a
# number follows
FAULT_KERNEL = re.compile(r"faulting addr: 0x[0-9a-fA-F]+, kernel: ([^\]\s]+)")
LAUNCH_KERNEL = re.compile(r"^glm5_monokernel_")
# that line's clock, in microseconds, with the card of a fault at the null page
FAULT_CLOCK = re.compile(r"(\d+) us:[^\n]*?GPU index: (\d+), faulting addr: 0x0\b")
STAMP = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
# the server's ranks, a card each
RANKS = int(ARGS[ARGS.index("--tp-size") + 1])
# the rank whose wait stalls
FAULT_RANK = 1
# The stall is armed once this many steps of the request's width (2) have run. A start
# runs about ten of them (SGLang warms each decode graph of 1 and 2 requests twice,
# and its warm-up request decodes 8 tokens), and the server logs one decode step in
# 40: the request has logged decode steps before its stall.
FAULT_AFTER = 200
# of each of the request's two prompts: a decode step is one token of each (no MTP),
# so the request alone runs more steps than FAULT_AFTER
FAULT_TOKENS = 1024
# the stalled wait's deadline is half of it (``spec._first_deadline``)
FAULT_WATCHDOG = 20
EARLY = (
    "the injected stall met a step before the server was ready: its start ran "
    f"{FAULT_AFTER} steps of one width"
)


def _logs():
    return tuple(tempfile.NamedTemporaryFile("w+", suffix=s) for s in (".out", ".err"))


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


def _not_ready(process, logs, timeout=600) -> str:
    """Why the server cannot take the test's request, or "" once it has logged its
    ready line with no memory fault before it."""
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
    """Seconds from the server's last logged step before its first memory fault to
    its first stamped line after that fault; nan without them."""
    fault = FAULT.search(log)
    steps = list(STEP.finditer(log, 0, fault.start())) if fault else []
    before = list(STAMP.finditer(log, 0, steps[-1].start())) if steps else []
    after = STAMP.search(log, fault.end()) if fault else None
    if not before or not after:
        return float("nan")
    form = "%Y-%m-%d %H:%M:%S"
    last, then = (datetime.strptime(m.group(1), form) for m in (before[-1], after))
    return (then - last).total_seconds()


def _fault_cards(log: str) -> set:
    """The cards with a memory fault at the null page."""
    return {int(i) for i, addr in FAULT_CARD.findall(log) if addr == "0x0"}


def _card_times(log: str) -> str:
    """Those cards in the order they faulted in, each with its delay after the first
    one, for the test's log."""
    clocks = {}
    for us, card in FAULT_CLOCK.findall(log):
        clocks.setdefault(int(card), int(us))
    first = min(clocks.values(), default=0)
    return ", ".join(
        f"card {card} +{(us - first) / 1000:.1f} ms"
        for card, us in sorted(clocks.items(), key=lambda item: item[1])
    )


class TestMonokernelFault(CustomTestCase):
    expect_server_exit = True

    def test_a_stalled_rank_stops_the_server_without_tokens(self):
        # once FAULT_AFTER steps of the request's width have run, rank 1 stalls at its
        # first wait; at the deadline (half the watchdog) it stops, and its peers stop
        # on its flag
        self.assertGreater(FAULT_TOKENS - 1, FAULT_AFTER)
        logs = _logs()
        process = None
        try:
            try:
                process = _launch(
                    extra_env={
                        "SGLANG_AMD_MONO_FAULT_INJECT": f"{FAULT_RANK}:1:{FAULT_AFTER}",
                        # the crash dumps (each rank's VRAM, py-spy of each scheduler
                        # with no timeout, a 60 s wait) can outlast the wait for the
                        # stop below
                        "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",
                        "SGLANG_PYSPY_DUMP_BEFORE_CRASH": "0",
                        "SGLANG_CUDA_COREDUMP_BEFORE_CRASH": "0",
                    },
                    extra_args=["--watchdog-timeout", str(FAULT_WATCHDOG)],
                    log=logs,
                )
            except Exception:
                # a server that stalls in its start never answers the launcher
                if FAULT.search(_text(logs)):
                    self.fail(EARLY)
                raise
            # the stall is to meet this test's request: the server is ready, and no
            # launch has stopped yet
            why = _not_ready(process, logs)
            self.assertFalse(why, why)
            texts = []
            try:
                r = requests.post(
                    DEFAULT_URL_FOR_TEST + "/generate",
                    json={
                        "text": ["Write a long essay about lighthouses."] * 2,
                        "sampling_params": {
                            "max_new_tokens": FAULT_TOKENS,
                            "temperature": 0,
                            "ignore_eos": True,
                        },
                    },
                    timeout=300,
                )
                if r.status_code == 200:
                    texts.extend(item.get("text") for item in r.json())
            except requests.RequestException:
                pass
            self.assertFalse(any(texts), "the request was answered: no stall met it")
            deadline = time.time() + 300
            while process.poll() is None and time.time() < deadline:
                time.sleep(2)
            self.assertIsNotNone(process.poll(), "the server kept running")
            log = _settled(logs)
            # a launch never runs on after a failed wait: it stops with a store to
            # the null page, so the only faults are at address 0x0
            faults = FAULT.findall(log)
            self.assertTrue(faults, log[-2000:])
            self.assertEqual(set(faults) - {"0x0", "(nil)"}, set(), faults)
            # and they are the stalled launch's: the server's steps stood for the
            # wait's deadline before the first of them (less 2 s for the log's
            # whole-second stamps), ROCm names them on cards of the server's, and
            # the kernel it names is a launch of this model. Not every rank's card
            # has one: SGLang kills its other schedulers once the first has died, so
            # a rank that has not reached its own stop by then leaves no line (the
            # stalled rank's may be one of those). Whether every rank stops by
            # itself is for ranks run without that parent to show, not this test
            stalled = _stalled(log)
            self.assertGreaterEqual(
                stalled,
                0.5 * FAULT_WATCHDOG - 2,
                f"the steps stood {stalled:g} s before the first fault",
            )
            cards = _fault_cards(log)
            print(
                f"null-page faults named on {len(cards)} of {RANKS} cards: "
                f"{_card_times(log)} (the stalled rank's is card {FAULT_RANK})",
                flush=True,
            )
            self.assertTrue(cards, faults)
            self.assertEqual(cards - set(range(RANKS)), set(), faults)
            kernels = FAULT_KERNEL.findall(log)
            self.assertTrue(kernels, faults)
            self.assertEqual(
                [k for k in kernels if not LAUNCH_KERNEL.search(k)], [], kernels
            )
        finally:
            if process is not None:
                terminate_and_kill_process_tree(process)
            for f in logs:
                f.close()


if __name__ == "__main__":
    unittest.main()
