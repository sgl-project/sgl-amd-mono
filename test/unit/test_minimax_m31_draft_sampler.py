# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1 draft sampler's installed entry against the SGLang functions that
read it. The entry stands in for SGLang's ``_InstalledMegakernel``: a field it lacks
stops graph capture with an AttributeError instead of leaving SGLang's graphs."""

import pytest
import torch

from sgl_amd_mono.minimax_m31 import draft_sampler

binding = pytest.importorskip("sglang.srt.kernel_plugins.nvidia.binding")


@pytest.fixture
def model(monkeypatch):
    monkeypatch.delenv(draft_sampler.ENV, raising=False)
    model = torch.nn.Module()
    draft_sampler.install(model, 1.0)
    return model


def test_graph_capture_keeps_sglangs_variants(model):
    assert binding.built_megakernel(model).draft_sampler is not None
    assert binding.megakernel_tensor_graph_variants(model, None) is None
    existing = object()
    assert binding.megakernel_tensor_graph_variants(model, existing) is existing
    assert binding.megakernel_can_run_graph(model, None)
