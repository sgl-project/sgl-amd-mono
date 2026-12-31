# SPDX-License-Identifier: Apache-2.0
"""DSpark in Mono: small-batch draft sampling and the graph runners. SGLang runs the round and verifies."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from sglang.srt.distributed.device_communicators.vocab_gather import NcclVocabGather
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.models.dspark import VanillaMarkov
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

from ..ops import draft_walk
from .prepare import prepare

SGLANG_READS = {
    "srt/distributed/device_communicators/vocab_gather.py": ("NcclVocabGather",),
    "srt/models/dspark.py": ("VanillaMarkov",),
    "srt/runtime_context.py": ("get_spec",),
    "srt/model_executor/runner/decode_cuda_graph_runner.py": (
        "DecodeCudaGraphRunner._capture_one_stream",
    ),
    "srt/speculative/spec_tp_sync.py": (
        "SpecTpSyncSite",
        "DSPARK_ACCEPT_SAMPLE",
        "DSPARK_TARGET",
        "require",
    ),
}


GAMMA = draft_walk.GAMMA
VOCAB, WIDTH = 200064, 50016


def supports(model) -> bool:
    head = model.markov_head
    if type(head) is not VanillaMarkov:
        return False
    shard = head.vocab_shard
    return (
        shard is not None
        and shard.width == WIDTH
        and isinstance(shard.gather, NcclVocabGather)
        and shard.gather.group.world_size == draft_walk.WORLD
        and head.step_logits_activation is None
        and head.step_softcap is None
        and head.step_vocab_limit is None
        and head.bias_quant_dtype is None
        and all(
            w.shape == (VOCAB, 256) and w.dtype == torch.bfloat16 and w.is_contiguous()
            for w in (head.markov_w1.weight, head.markov_w2.weight)
        )
        and getattr(model.lm_head, "_m31_head", None) is not None
        and get_spec().speculative_dspark_lm_head_dtype in (None, "mxfp8")
        and getattr(model, "logits_mup_width_multiplier", None) is None
    )


def bind(
    model,
    *,
    gamma,
    max_bs,
    greedy_draft,
    noise,
    draft_tokens,
    step_logits,
    step_temperatures,
):
    """Write into SGLang's graph buffers. A batch size returns None to decline."""
    if (
        greedy_draft
        or gamma != GAMMA
        or step_logits.shape[1:] != (GAMMA, WIDTH)
        or step_logits.dtype != torch.bfloat16
    ):
        return lambda bs: None
    head = model.markov_head
    group = head.vocab_shard.gather.group
    walk = prepare(
        draft_walk.prepare,
        group.cpu_group,
        noise.key,
        head.markov_w1.weight,
        head.markov_w2.weight,
    )
    walk.warm_up()
    model._m31_draft_walk = walk

    def propose(hidden, anchor):
        bs = anchor.shape[0]
        base_logits, _ = model.compute_base_logits(hidden)
        out = walk(
            base_logits.view(bs, GAMMA, WIDTH),
            anchor,
            step_temperatures[:bs],
            noise.offset,
            draft_tokens[: bs * GAMMA].view(bs, GAMMA),
            step_logits[:bs],
        )
        return out, None

    return lambda bs: propose if walk.blocker(bs) is None else None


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
