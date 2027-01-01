# SPDX-License-Identifier: Apache-2.0
"""The check of the MiniMax-M3.1-Flash gfx942 (MI300X) launches at one rank and at
four (``minimax_m31/gfx942_four.py``), on itself: with SGLang's own ops in a
candidate's place every record passes, and a candidate with one defect is rejected by
the record that names the defect. The segments are the ones a launch replaces: a
layer's FFN half, a whole layer, a layer from its sparse attention to the next
layer's block selection (MoE and dense), the last layer with the model's norm, and
the step's entry.

The graph check captures a CUDA graph a width and replays it over four steps: the
captured one, other requests, the captured requests again at a longer prefix (they
attend to the rows an earlier replay wrote), and both mixed at other places. Every
replay is held to SGLang's own ops run eagerly on the step's inputs, the caches
whole, and to the candidate's own eager step. Two of the defects are of the kind
only that shows: one that a graph and the eager step share, and one that appears at
a later replay alone."""

import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch
from sglang.srt.utils import kill_process_tree
from sglang.test.test_utils import CustomTestCase

CHECK = Path(__file__).with_name("minimax_m31") / "gfx942_four.py"
QUICK = os.environ.get("MONO_CI_QUICK_KERNELS") == "1"
TP = 4
TIMEOUT_S = 1800  # one run of the check program
BYTES = ("--logits", "bytes", "--criterion", "bytes")
# segment -> its arguments; the routed experts and the router's scores by SGLang's bytes
SEGMENTS = {
    "the FFN half": (*BYTES, "--shared", "computed"),
    # ... with the program's own defaults: its shared expert's output an input
    "the FFN half, as it is given": (),
    "a whole layer": ("--segment", "layer", *BYTES, "--attn", "bytes"),
    "a span": ("--segment", "span", *BYTES),
    "a dense span": ("--segment", "span", "--dense", *BYTES),
    "the last layer": ("--segment", "last", *BYTES),
    "the entry": ("--segment", "entry"),
}
# what one rank runs of them
ONE_RANK = tuple(name for name in SEGMENTS if name != "the FFN half, as it is given")
# the segments whose step has a context (the FFN half has none)
CONTEXTS = ("--contexts", "edge")


def _gfx942_gpus() -> int:
    if not (torch.cuda.is_available() and torch.version.hip):
        return 0
    if "gfx942" not in torch.cuda.get_device_properties(0).gcnArchName:
        return 0
    return torch.cuda.device_count()


def _widths(rows: bool = False) -> str:
    """Every width, or with MONO_CI_QUICK_KERNELS=1 one of each group of widths
    (SGLang splits a row's attention one way at 8 and 16 rows, another at 24 and
    32); ``rows``: and a second one of the first group, for the check that holds a
    request's rows in a wider step to the same request alone."""
    if not QUICK:
        return "8,16,24,32"
    return "8,16,24" if rows else "8,24"


class _Four(CustomTestCase):
    """One run of the check program a call; ``rejects``: the run must end with a
    record of that name failed on content, and none on a shape or an exception. A
    run past TIMEOUT_S, or one the test is interrupted in, is killed with the
    processes it started: the ranks are its children, and left behind they keep
    their cards."""

    RANKS = ()

    def _check(self, name: str, *args, rejects: str = "") -> None:
        cmd = [sys.executable, str(CHECK), *self.RANKS, *SEGMENTS[name], *args]
        if not name.startswith("the FFN half"):
            cmd += CONTEXTS
        if rejects:
            cmd += ["--expect-reject", rejects]
        process = subprocess.Popen(cmd)
        try:
            code = process.wait(timeout=TIMEOUT_S)
        except BaseException:
            kill_process_tree(process.pid)
            process.wait()
            raise
        self.assertEqual(code, 0, " ".join(cmd[2:]))


@unittest.skipIf(_gfx942_gpus() < 1, "needs a gfx942 GPU")
class TestMonoMinimaxM31Gfx942FourOneRank(_Four):
    RANKS = ("--tp", "1")

    def test_sglangs_own_ops_pass_every_segment(self):
        for name in ONE_RANK:
            self._check(
                name, "--candidate", "ref", "--checks", "compare,twice",
                "--widths", _widths(),
            )  # fmt: skip

    def test_a_graph_replays_sglangs_own_ops_over_four_steps(self):
        for name in ONE_RANK:
            self._check(
                name, "--candidate", "ref", "--checks", "graph",
                "--widths", _widths(),
            )  # fmt: skip

    def test_blocks_wrong_in_the_graph_and_eager_alike_are_rejected(self):
        # a replay equals the eager step: only SGLang's own selection shows it
        self._check(
            "a span", "--candidate", "neg:blocks", "--checks", "graph",
            "--widths", "8", rejects="|sglang|topk_idx",
        )  # fmt: skip

    def test_a_routed_product_one_step_off_is_rejected(self):
        # where a row's four products still add and round to SGLang's bf16: the
        # sum and the layer's output are SGLang's bytes, only the products show it
        self._check(
            "the FFN half", "--candidate", "neg:pick", "--checks", "compare",
            "--widths", "8", rejects="|y",
        )  # fmt: skip

    def test_a_router_score_one_step_off_is_rejected(self):
        # the scores are held to SGLang's bytes on the candidate's own rows: one
        # score one f32 step off fails that record, whether or not a row's experts
        # change. SGLang's own ops at the same step pass
        self._check(
            "the FFN half", "--candidate", "ref", "--checks", "compare",
            "--widths", "8",
        )  # fmt: skip
        self._check(
            "the FFN half", "--candidate", "neg:logit", "--checks", "compare",
            "--widths", "8", rejects="|logits",
        )  # fmt: skip

    def test_a_row_that_picks_another_expert_is_rejected(self):
        # on SGLang's own scores: SGLang's gate, run on the candidate's scores,
        # names the experts a row must pick
        self._check(
            "the FFN half", "--candidate", "neg:expert", "--checks", "compare",
            "--widths", "8", rejects="|ids@own_logits",
        )  # fmt: skip

    def test_a_tie_given_to_the_higher_expert_is_rejected(self):
        # router scores made to tie inside a row's top 4 and across their end:
        # SGLang's own router gives every tie to the lower expert, and SGLang's
        # own ops pass. A row's tied pair the other way round fails the record of
        # SGLang's gate on the candidate's own scores
        self._check(
            "the FFN half", "--candidate", "ref", "--ties", "--checks", "compare",
            "--widths", "8",
        )  # fmt: skip
        self._check(
            "the FFN half", "--candidate", "neg:higher", "--ties",
            "--checks", "compare", "--widths", "8", rejects="|ids@own_logits",
        )  # fmt: skip

    def test_a_cache_row_the_front_did_not_write_is_rejected(self):
        self._check(
            "a whole layer", "--candidate", "neg:stalekv", "--checks", "graph",
            "--widths", "8", rejects="|sglang|state:k",
        )  # fmt: skip

    def test_a_graph_that_reads_copies_of_its_inputs_is_rejected(self):
        self._check(
            "a span", "--candidate", "neg:frozen", "--checks", "graph",
            "--widths", "8", rejects="|step1|",
        )  # fmt: skip

    def test_state_carried_from_one_replay_to_the_next_is_rejected(self):
        # every third replay of a graph is one bf16 step off: the fourth step shows
        # it, and one replay after the captured step does not
        self._check(
            "a span", "--candidate", "neg:carried", "--checks", "graph",
            "--widths", "8", rejects="|step2|sglang|",
        )  # fmt: skip
        self._check(
            "a span", "--candidate", "neg:carried", "--checks", "graph",
            "--widths", "8", "--replays", "1",
        )  # fmt: skip


@unittest.skipIf(_gfx942_gpus() < TP, "needs 4 gfx942 GPUs")
class TestMonoMinimaxM31Gfx942FourRanks(_Four):
    """Four processes, one a rank and a card; one run of the check program a test."""

    def _passes(self, name: str) -> None:
        self._check(
            name, "--candidate", "ref", "--checks", "compare,twice,rows",
            "--widths", _widths(rows=True),
        )  # fmt: skip

    def _replays(self, name: str) -> None:
        # AITER's all-reduce is in the graph: its registered path
        self._check(
            name, "--candidate", "ref", "--checks", "graph", "--widths", _widths()
        )

    def test_sglangs_own_ops_pass_a_span(self):
        self._passes("a span")

    def test_sglangs_own_ops_pass_a_dense_span(self):
        self._passes("a dense span")

    def test_sglangs_own_ops_pass_the_last_layer(self):
        self._passes("the last layer")

    def test_sglangs_own_ops_pass_the_entry(self):
        self._passes("the entry")

    def test_a_graph_replays_sglangs_own_span_over_four_steps(self):
        self._replays("a span")

    def test_a_graph_replays_sglangs_own_last_layer_over_four_steps(self):
        self._replays("the last layer")

    def test_a_graph_replays_sglangs_own_entry_over_four_steps(self):
        self._replays("the entry")

    def test_one_rank_one_step_off_is_rejected(self):
        self._check(
            "a span", "--candidate", "neg:skew", "--checks", "graph",
            "--widths", "8", rejects="|sglang|out|ranks",
        )  # fmt: skip

    def test_the_last_sum_in_another_order_is_rejected(self):
        # inputs whose partials cancel: the order of the cross-card sum shows
        self._check(
            "the FFN half, as it is given", "--candidate", "neg:order",
            "--checks", "compare", "--widths", "8,16", "--kinds", "wide",
            rejects="|out",
        )  # fmt: skip

    def test_state_carried_from_one_replay_to_the_next_is_rejected(self):
        self._check(
            "a span", "--candidate", "neg:carried", "--checks", "graph",
            "--widths", "8", rejects="|step2|sglang|",
        )  # fmt: skip


if __name__ == "__main__":
    unittest.main()
