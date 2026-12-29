# SPDX-License-Identifier: Apache-2.0
"""DSpark graph capture and verification for MiniMax M3.1."""

from __future__ import annotations

import logging
from contextlib import nullcontext

from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.runtime_context import get_parallel

from .owner_logits import maybe_create_owner

SGLANG_REQUIRES = ("kernels/plugin_kernels/megakernel/spec.py", "DSparkVerification")
SGLANG_READS = {
    "srt/kernel_plugins/nvidia/dspark_runtime_binding.py": (
        '"decode_graph_allowed"',
        '"simulate_acc_greedy"',
        '"simulated_bonus_seed"',
        '"simulated_correct_len"',
        '"verify_epilogue"',
    ),
    "srt/model_executor/runner/decode_cuda_graph_runner.py": ("DecodeCudaGraphRunner",),
    "srt/runtime_context.py": ("get_parallel",),
}


logger = logging.getLogger(__name__)


class VerifyRunner(DecodeCudaGraphRunner):
    """Run the regular SRT graphs with the provider's synchronized peer buffers."""

    def _capture_one_stream(self):
        capture = getattr(
            self.model_runner.model, "_m31_post_norm_capture", nullcontext
        )
        with capture():
            super()._capture_one_stream()

    def _process_output_after_replay(self, output, forward_batch):
        runner = self.model_runner
        owner = getattr(runner.model, "_m31_verification", None)
        if owner is not None and not self.ragged_verify_mode:
            owner.note_replay(self._replay_graph_key.size, draft=runner.is_draft_worker)
        return super()._process_output_after_replay(output, forward_batch)


class DraftRunner(VerifyRunner):
    """The draft captures last, so its runner also captures the verification graphs."""

    def __init__(self, model_runner, *args, **kwargs):
        owner = getattr(model_runner.model, "_m31_verification", None)
        if owner is not None:
            owner.begin_draft_capture()
        super().__init__(model_runner, *args, **kwargs)
        if owner is not None:
            owner.finish_capture()


class DSparkRuntime:
    """Bind before either graph captures. Keep SRT's proposal and commit order."""

    bindings = frozenset(
        {
            "target_model_runner",
            "draft_model",
            "verify_epilogue",
            "sharded_accept",
            "decode_graph_allowed",
            "gamma",
            "verify_num_draft_tokens",
            "verify_planner",
            "simulate_acc_greedy",
            "simulated_correct_len",
            "simulated_bonus_seed",
        }
    )
    target_graph_runner = VerifyRunner
    draft_graph_runner = DraftRunner

    def __init__(self, binding, built):
        parallel = get_parallel()
        self.verification = maybe_create_owner(binding, parallel)
        if parallel.tp_rank == 0:
            logger.info(
                "MiniMax DSpark verification layout: %s",
                "request-local" if self.verification is not None else "standard",
            )

    def reset_cache(self):
        if self.verification is not None:
            self.verification.begin_step()

    def decode_round(self, batch, *, on_publish):
        self.reset_cache()
        # The worker calls this binding's verification phase around logits
        # edits, then publishes the completed round using its usual fences.
        return None
