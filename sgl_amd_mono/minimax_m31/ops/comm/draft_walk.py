# SPDX-License-Identifier: Apache-2.0
"""Markov sampling with distributed vocabulary shards or cyclic request owners."""

import torch
import torch.distributed as dist

from ..gemm import vocab_project
from ..sampling.combine import (
    gumbel_combine_markov_embed_packed,
    warmup_gumbel_combine_markov_embed,
)
from ..sampling.partials import NB, gumbel_partials_bias, warmup_gumbel_partials_bias
from .sampler_walk import MarkovTP4Walker
from .sampler_walk_constants import V_SHARD as WIDTH
from .sampler_walk_constants import V_TOTAL as VOCAB
from .tokens import I64C7AllGather
from .verify_exchange import RowAllToAll

GAMMA = 7
WORLD = 4


def prepare(group, cache, key, w1, w2):
    """Sample seven draft tokens per row using four vocabulary shards.

    gemm/n200064_k256 checks the packed BF16 Markov projection with
    exact FP32 sums. comm/all_to_all_n50016_ranks4 checks token IDs
    and logit transfers bit for bit."""
    if dist.get_world_size(group) != WORLD or cache.shape[1:] != (GAMMA, VOCAB):
        return "the draft walk needs four peers and seven full-vocabulary logit rows"
    if not 1 <= cache.shape[0] <= vocab_project.MAX_ROWS:
        return "the Markov projection supports up to 32 requests per rank"
    if w1.shape != (VOCAB, 256) or w2.shape != (VOCAB, 256):
        return "expected full Markov embedding and projection weights"
    return DraftWalk(group, cache, int(key), w1, w2)


class DraftWalk:
    def __init__(self, group, cache, key, w1, w2):
        rank, device = dist.get_rank(group), cache.device
        self.cache, self.w1, self.w2 = cache, w1, w2
        self.w2_shard = w2[rank * WIDTH : (rank + 1) * WIDTH].contiguous()
        capacity = cache.shape[0]
        self.exchange = RowAllToAll(
            rank, group, device, max_rows=capacity * WORLD * GAMMA
        )
        self.gather = I64C7AllGather(rank, group, device)
        self.small = MarkovTP4Walker(rank, group, device)
        blocks = NB
        self.base = torch.empty_like(cache)
        self.bias = cache.new_empty((capacity, VOCAB))
        self.maxima = torch.empty(
            (capacity, blocks), dtype=torch.float32, device=device
        )
        self.indices = torch.empty((capacity, blocks), dtype=torch.int64, device=device)
        self.tokens = torch.empty((capacity, GAMMA), dtype=torch.int64, device=device)
        self.last = torch.empty(capacity, dtype=torch.int64, device=device)
        self.latent = cache.new_empty((vocab_project.padded_rows(capacity), 256))
        self.slots = torch.arange(capacity, dtype=torch.int32, device=device)
        self.rows = torch.arange(capacity, dtype=torch.int64, device=device)

        # Use global request positions, independent of graph padding and rank.
        seeds = [
            (key ^ ((i + 1) * 0x9E3779B97F4A7C15)) & 0x7FFFFFFFFFFFFFFF
            for i in range(rank, capacity * WORLD, WORLD)
        ]
        self.seeds = torch.tensor(seeds, dtype=torch.int64, device=device)

    def warm_up(self):
        self.exchange.warmup()
        self.gather.warmup()
        vocab_project.warmup_bf16_gemm_packed_rows(self.cache.device)
        warmup_gumbel_partials_bias(self.cache.device)
        warmup_gumbel_combine_markov_embed(self.cache.device)
        self.small.warmup(self.w1, self.w2_shard, gamma=GAMMA)

    def close(self):
        self.small.close()
        self.gather.close()
        self.exchange.close()

    def reset_after_capture(self):
        self.exchange.reset_after_capture()
        self.gather.reset_after_capture()
        self.small.reset_after_capture()

    def blocker(self, anchor, layout):
        if self.small.supports(anchor.shape[0], GAMMA, WIDTH, 256):
            return None
        if layout is None or layout.size > self.cache.shape[0]:
            return "the draft walk needs a compatible cyclic layout"
        return None

    def __call__(
        self,
        hidden,
        anchor,
        temps,
        key,
        offset,
        out,
        ids,
        *,
        layout,
        head,
        base_logits,
        corrected,
    ):
        bs = anchor.shape[0]
        if self.small.supports(bs, GAMMA, WIDTH, 256):
            logits, _ = base_logits(hidden)
            self.small.walk(
                w1=self.w1,
                w2_shard=self.w2_shard,
                base_logits=logits.view(bs, GAMMA, WIDTH),
                anchor=anchor,
                out=out,
                corrected_out=corrected[:bs],
                temperatures=temps,
                key=key,
                offset=offset,
                verify_ids=ids,
            )
            return True
        if layout is None:
            return False
        rows = layout.draft.indices
        head.project_draft(hidden, row_indices=rows, publish=self.exchange.slot())
        self.exchange.pull(
            rows.numel(), layout.draft.counts, self.base[: layout.size].flatten(0, 1)
        )
        self._walk(layout, anchor, temps, offset)
        offset.add_(1)
        self.gather(self.tokens[: layout.size], layout.decisions, layout.capacity, out)
        if ids is not None:
            torch.cat([anchor[:, None], out], dim=1, out=ids)
        return True

    def _walk(self, layout, anchor, temps, offset):
        n = layout.size
        prev = anchor[layout.local].long().contiguous()
        temperatures = temps[layout.local].contiguous()
        positions = offset.expand(n).contiguous()
        packed = self.latent[: vocab_project.padded_rows(n)]
        vocab_project.pack_bf16_rows(self.w1, prev, packed)
        for step in range(GAMMA):
            vocab_project.bf16_gemm_packed_rows(packed, self.w2, n, self.bias[:n])
            gumbel_partials_bias(
                self.base[:n, step],
                self.slots[:n],
                temperatures,
                self.seeds[:n],
                positions,
                self.cache[:n],
                step,
                self.bias[:n],
                self.rows[:n],
                self.maxima[:n],
                self.indices[:n],
                pos_offset=0,
            )
            gumbel_combine_markov_embed_packed(
                self.maxima[:n],
                self.indices[:n],
                self.rows[:n],
                self.w1,
                self.tokens[:n],
                step,
                self.last[:n],
                packed,
            )
