# SPDX-License-Identifier: Apache-2.0
"""Sample small DSpark batches in Mono. SGLang samples the rest and verifies all."""

from __future__ import annotations

import torch
from sglang.srt.distributed.device_communicators.vocab_gather import NcclVocabGather
from sglang.srt.models.dspark import VanillaMarkov
from sglang.srt.runtime_context import get_spec

from ..ops import comm
from ..ops.comm import draft_walk
from . import prepare

SGLANG_READS = {
    "srt/distributed/device_communicators/vocab_gather.py": ("NcclVocabGather",),
    "srt/models/dspark.py": ("VanillaMarkov",),
    "srt/runtime_context.py": ("get_spec",),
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
        comm.prepare_draft_walk,
        group.cpu_group,
        noise.key,
        head.markov_w1.weight,
        head.markov_w2.weight,
    )
    group.on_destroy(walk.close)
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
