# SPDX-License-Identifier: Apache-2.0
"""Decode against prefill, on the server at DEFAULT_URL_FOR_TEST."""

from unittest import mock

import numpy as np
from sglang.test import kl_test_utils
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

# Of the first 16 LongBench-v2 prompts, those on which GLM's decode and prefill differ
# most: 4 to 11 times the others' KL in any batch, with the monokernels off too
GLM_NOISY = (7, 9, 12, 14, 15)


def assert_matches_prefill(model, bound, rows, noisy=(), noisy_bound=0.0, **kwargs):
    """Decode one batch of the first ``rows`` prompts and score its tokens again by
    prefill: the mean KL is under ``bound``. With ``noisy`` prompts, that is the others'
    mean; theirs is under ``noisy_bound``, the whole batch's under 1.5 ``bound``, and no
    prompt's reaches 1 (the highest in 533 healthy batches was 0.68)."""
    kls = []

    def keep(scored, decoded, *_):
        for s, d in zip(scored, decoded, strict=True):
            assert len(s) == len(d) > 0
            r = np.subtract(s, d)
            kls.append(np.mean(np.exp(r) - 1 - r))

    with mock.patch.object(kl_test_utils, "compare_kl_divergence", keep):
        kl_test_utils.test_input_output_logprobs_match_helper(
            DEFAULT_URL_FOR_TEST, {}, model, max_samples=rows, **kwargs
        )
    print(f"kl_divs={kls}")
    assert len(kls) == rows, f"{len(kls)} of {rows} prompts compared"
    checks = [([i for i in range(rows) if i not in noisy], bound)]
    if len(checks[0][0]) < rows:
        checks += [([i for i in range(rows) if i in noisy], noisy_bound)]
        checks += [(range(rows), 1.5 * bound), *(([i], 1.0) for i in range(rows))]
    for ids, limit in checks:
        kl = np.mean([kls[i] for i in ids])
        assert kl < limit, f"avg_kl_div={kl} > {limit} on prompts {[*ids]} of {rows}"
