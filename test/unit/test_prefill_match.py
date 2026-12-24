# SPDX-License-Identifier: Apache-2.0
"""test/e2e/prefill_match.py: the noisy prompts are judged apart from the others."""

import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e2e"))
try:
    import prefill_match
except Exception as e:  # what sglang.test.test_utils imports, or its look for GPUs
    pytest.skip(f"sglang.test does not import: {e!r}", allow_module_level=True)

utils = prefill_match.kl_test_utils
NAN = float("nan")


def judge(kls, noisy=(1, 3), compared=None):
    """Judge a batch whose prompts have about these KLs, bound 0.06, noisy bound 0.3."""

    def helper(url, thresholds, model, max_samples):
        # a prompt's KL is the mean of e^r - 1 - r over its log-ratios r: r^2 / 2, about
        scored = [[(2 * kl) ** 0.5, -((2 * kl) ** 0.5)] for kl in kls][:compared]
        if scored:
            utils.compare_kl_divergence(scored, [[0, 0]] * len(scored), {}, model, "t")

    with mock.patch.object(utils, "test_input_output_logprobs_match_helper", helper):
        prefill_match.assert_matches_prefill("m", 0.06, len(kls), noisy, 0.3)


def test_a_healthy_batch_passes():
    judge([0.02, 0.2, 0.02, 0.2] + [0.02] * 12)
    judge([0.05] * 4, noisy=())


@pytest.mark.parametrize(
    "kls, noisy",
    [
        ([0.08, 0.02, 0.08, 0.02], (1, 3)),  # the noisy prompts do not hide the others
        ([0.02, 0.4, 0.02, 0.4], (1, 3)),
        ([0.055, 0.28, 0.055, 0.28], (1, 3)),  # each under its bound, the batch not
        ([0.01, 0.02, 0.01, 0.02, *[0.01] * 40, 1.2], (1, 3, 44)),  # one broken row
        ([0.02, NAN, 0.02, 0.02], (1, 3)),
        ([0.02, NAN, 0.02, 0.02], ()),
        ([0.07] * 4, ()),
    ],
)
def test_a_break_fails(kls, noisy):
    with pytest.raises(AssertionError, match="avg_kl_div"):
        judge(kls, noisy)


@pytest.mark.parametrize("compared", [0, 3])
def test_prompts_that_were_not_compared_fail(compared):
    with pytest.raises(AssertionError, match=f"{compared} of 4 prompts"):
        judge([0.02] * 4, compared=compared)
