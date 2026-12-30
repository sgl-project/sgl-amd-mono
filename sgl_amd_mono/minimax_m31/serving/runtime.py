# SPDX-License-Identifier: Apache-2.0
"""DSpark graph runners for MiniMax M3.1. SGLang runs the round itself."""

from __future__ import annotations

from contextlib import nullcontext

from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

SGLANG_READS = {
    "srt/model_executor/runner/decode_cuda_graph_runner.py": ("DecodeCudaGraphRunner",),
    "srt/speculative/spec_tp_sync.py": (
        "SpecTpSyncSite",
        "DSPARK_ACCEPT_SAMPLE",
        "DSPARK_TARGET",
        "require",
    ),
}


class GraphRunner(DecodeCudaGraphRunner):
    """Capture the regular graphs with the provider's synchronized peer buffers."""

    def _capture_one_stream(self):
        capture = getattr(
            self.model_runner.model, "_m31_post_norm_capture", nullcontext
        )
        with capture():
            super()._capture_one_stream()


class DraftRunner(GraphRunner):
    def __init__(self, model_runner, *args, **kwargs):
        super().__init__(model_runner, *args, **kwargs)
        walk = getattr(model_runner.model, "_m31_draft_walk", None)
        if walk is not None:
            # Collective: every rank restarts its exchange count together.
            walk.reset_after_capture()


class DSparkRuntime:
    bindings = frozenset({"tp_sync"})
    target_graph_runner = GraphRunner
    draft_graph_runner = DraftRunner

    def __init__(self, binding, built):
        # Both decisions draw from the RNG. Every rank takes rank 0's.
        binding.pull("tp_sync").require(
            SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE, SpecTpSyncSite.DSPARK_TARGET
        )

    def reset_cache(self):
        pass

    def decode_round(self, batch, *, on_publish):
        return None
