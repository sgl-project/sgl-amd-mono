# SPDX-License-Identifier: Apache-2.0
"""Rank-local top-p block verification after the TP4 vocabulary exchange."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import torch
from sglang.kernels.ops.sampling.softmax_triton import temperature_softmax
from sglang.kernels.ops.speculative.dspark.dspark_accept import (
    accept_sampling_triton,
    softmax_temp_split_count,
    softmax_temp_triton,
)

from ..ops import top_p
from . import prepare
from .batch_sharded_verify import (
    GAMMA,
    MAX_BATCH,
    STRIDE,
    VOCAB,
    WORLD,
)

SGLANG_REQUIRES = ("kernels/plugin_kernels/megakernel/spec.py", "DSparkVerification")
SGLANG_READS = {
    "kernels/ops/sampling/softmax_triton.py": ("temperature_softmax",),
    "kernels/ops/speculative/dspark/dspark_accept.py": (
        "accept_sampling_triton",
        "softmax_temp_split_count",
        "softmax_temp_triton",
        "softmax_temp_triton(reduction_rows)",
    ),
}


_LOCAL_BATCHES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 28, 32)


def verify_graph_key(bs: int) -> tuple[int, int]:
    """Share a graph only when its padded size and draft reduction order agree."""
    bucket = next(n for n in _LOCAL_BATCHES if n * WORLD >= bs)
    return bucket, softmax_temp_split_count(bs * GAMMA)


class SimulatedBonus(NamedTuple):
    """SGLANG_SIMULATE_ACC_LEN for benchmarks. The production kernels all still run;
    only the published length and its bonus token are replaced."""

    correct_len: torch.Tensor
    sampler: Any
    step_seed: Callable[[], int]

    def rank_seed(self, rank: int) -> int:
        return (self.step_seed() * 1_000_003 + rank * 97 + 1) & 0x7FFFFFFF


class LocalVerifyGraphs:
    """The exchange and Markov walk write directly into the captured inputs."""

    def __init__(self, device, simulated: SimulatedBonus | None = None):
        self.top_p = prepare(top_p.prepare, device, temperature_softmax)
        self.top_p.warm_up()
        self.simulated = simulated
        if simulated is not None:
            simulated.sampler.warm_up()
            self.seed = torch.zeros(1, device=device, dtype=torch.int32)
        self.device = device
        capacity = MAX_BATCH // WORLD
        self.ids = torch.zeros((capacity, STRIDE), device=device, dtype=torch.int64)
        self.draft = torch.zeros(
            (capacity, GAMMA, VOCAB), device=device, dtype=torch.bfloat16
        )
        self.target = torch.zeros(
            (capacity * STRIDE, VOCAB), device=device, dtype=torch.bfloat16
        )
        self.temps = torch.ones(capacity, device=device, dtype=torch.float32)
        self.draft_temps = torch.ones_like(self.temps)
        self.top_ps = torch.full_like(self.temps, 0.95)
        self.accept = torch.full(
            (capacity, GAMMA), 0.5, device=device, dtype=torch.float32
        )
        self.final = torch.full_like(self.temps, 0.5)
        self.lens = torch.zeros(capacity, device=device, dtype=torch.int32)
        self.bonus = torch.zeros(capacity, device=device, dtype=torch.int64)
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}

    def _target_probs(self, n: int):
        logits = self.target[: n * STRIDE]
        temps, top_ps = self.temps[:n], self.top_ps[:n]
        probs = self.top_p(logits, temps, top_ps, STRIDE)
        return probs.view(n, STRIDE, VOCAB)

    def _verify(self, bs: int, n: int):
        draft_probs = softmax_temp_triton(
            logits=self.draft[:n].flatten(0, 1),
            temperatures=self.draft_temps[:n],
            rows_per_request=GAMMA,
            reduction_rows=bs * GAMMA,
        )
        target_probs = self._target_probs(n)
        lengths, bonus, _ = accept_sampling_triton(
            target_logits=self.target[: n * STRIDE],
            sampling_info=None,
            draft_input=None,
            gamma=GAMMA,
            candidates=self.ids[:n],
            target_probs=target_probs,
            draft_probs=draft_probs.view(n, GAMMA, VOCAB),
            verify_num_draft_tokens=STRIDE,
            block_verification=True,
            uniform_samples=self.accept[:n],
            uniform_samples_final=self.final[:n],
        )
        if self.simulated is not None:
            # A forced length changes the bonus row, not the verification.
            # Reuse its distribution here while the graph still owns it.
            lengths = self.simulated.correct_len.expand(n)
            bonus = self.simulated.sampler(target_probs, lengths, self.seed)
        self.lens[:n].copy_(lengths)
        self.bonus[:n].copy_(bonus)

    def capture(self):
        bounds = {verify_graph_key(bs): bs for bs in range(1, MAX_BATCH + 1)}
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        # All graphs share the same input, output and scratch buffers and run
        # sequentially. Capture larger buckets first so the pool grows once.
        for key, bs in sorted(bounds.items(), reverse=True):
            n, _ = key
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._verify(bs, n)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                self._verify(bs, n)
            current.wait_stream(stream)
            self.graphs[key] = graph

    def replay(self, bs, ids, temps, draft_temps, top_ps, accept, final):
        n = ids.shape[0]
        if n:
            self.ids[:n].copy_(ids)
            torch._foreach_copy_(
                [
                    self.temps[:n],
                    self.draft_temps[:n],
                    self.top_ps[:n],
                    self.accept[:n],
                    self.final[:n],
                ],
                [temps.reshape(-1), draft_temps.reshape(-1), top_ps, accept, final],
            )
            self.graphs[verify_graph_key(bs)].replay()
        return self.lens[:n], self.bonus[:n]
