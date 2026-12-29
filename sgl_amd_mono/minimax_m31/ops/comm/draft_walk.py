# SPDX-License-Identifier: Apache-2.0
"""Markov sampling of seven draft tokens over four vocabulary shards."""

import torch.distributed as dist

from .sampler_walk import MarkovTP4Walker
from .sampler_walk_constants import V_SHARD, V_TOTAL, R

GAMMA = 7
WORLD = 4


def prepare(group, key, w1, w2):
    """Sample seven draft tokens per request. Each rank scores its own shard.

    comm/draft_walk_ranks4 checks the tokens and corrected logits exactly
    on integer products, through graph capture and replay."""
    if dist.get_world_size(group) != WORLD:
        return "the draft walk needs four peers"
    if w1.shape != (V_TOTAL, R) or w2.shape != (V_TOTAL, R):
        return "expected full Markov embedding and projection weights"
    return DraftWalk(group, int(key), w1, w2)


class DraftWalk:
    def __init__(self, group, key, w1, w2):
        rank = dist.get_rank(group)
        self.key, self.w1 = key, w1
        self.w2_shard = w2[rank * V_SHARD : (rank + 1) * V_SHARD].contiguous()
        self.walker = MarkovTP4Walker(rank, group, w1.device)

    def warm_up(self):
        self.walker.warmup(self.w1, self.w2_shard, gamma=GAMMA)

    def close(self):
        self.walker.close()

    def reset_after_capture(self):
        self.walker.reset_after_capture()

    def blocker(self, requests):
        if self.walker.supports(requests, GAMMA, V_SHARD, R):
            return None
        return f"the draft walk does not serve {requests} requests"

    def __call__(self, base_logits, anchor, temperatures, offset, out, corrected):
        self.walker.walk(
            w1=self.w1,
            w2_shard=self.w2_shard,
            base_logits=base_logits,
            anchor=anchor,
            out=out,
            corrected_out=corrected,
            temperatures=temperatures,
            key=self.key,
            offset=offset,
        )
        return out
