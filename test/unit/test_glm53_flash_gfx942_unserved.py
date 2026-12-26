# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash on gfx942 (MI300X): the steps its launches do not serve, as the
tests that pass once they do. A served verify step is mixed: SGLang's own layer
runs the 11 sparse-attention layers between the launches. A step of three requests
runs SGLang's forward (``gfx942/admission.py``). Each test is an expected failure
until its launches are built; ``strict`` fails a commit that builds them and
leaves the mark on."""

import pytest

from sgl_amd_mono.glm53_flash.gfx942 import admission as A


@pytest.mark.xfail(
    strict=True, reason="the sparse-attention layers have no gfx942 launch"
)
def test_the_sparse_attention_layers_run_as_launches():
    # ``spec._Layer.kind`` of a sparse-attention layer; "dense" and "kda" launch
    assert "dsa" in A.LAUNCHED


@pytest.mark.xfail(
    strict=True, reason="a verify step of three requests has no gfx942 launch"
)
def test_a_verify_step_of_three_requests_runs_the_launches():
    # three requests of VERIFY_ROWS rows each; steps of one and of two launch
    assert 3 * A.VERIFY_ROWS in A.ROWS
