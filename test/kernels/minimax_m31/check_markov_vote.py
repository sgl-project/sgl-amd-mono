"""The startup check of the M3.1 DSpark draft's Markov block across ranks (torchrun, 2 or
more GPUs): the ranks compare their own vocab shards, so one rank alone can see a
mismatch. Every rank must then keep SGLang's block, and none may wait in the launches of
the next batch size for a peer that left the check.

    torchrun --nproc-per-node 2 test/kernels/minimax_m31/check_markov_vote.py
"""

import os
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist

VOCAB, DIM, GAMMA, DEADLINE_S = 200064, 256, 7, 20.0


class _Group:
    """What the sampler and SGLang's vocab gather use of SGLang's TP group."""

    def __init__(self, rank, tp):
        self.rank_in_group, self.world_size = rank, tp
        self.cpu_group = dist.new_group(backend="gloo")

    def all_gather(self, x, dim):
        every = [torch.empty_like(x) for _ in range(self.world_size)]
        dist.all_gather(every, x.contiguous())
        return torch.cat(every, dim)


def _model(group, dev):
    """What the sampler reads of the draft: SGLang's Markov head on this rank's shard."""
    from sglang.srt.distributed.device_communicators.vocab_gather import (
        make_vocab_gather,
    )
    from sglang.srt.models.dspark import VanillaMarkov, VocabShard

    g = torch.Generator(device=dev).manual_seed(7)
    head = VanillaMarkov(vocab_size=VOCAB, markov_rank=DIM).to(dev, torch.bfloat16)
    with torch.no_grad():
        head.markov_w1.weight.normal_(0, 0.05, generator=g)
        head.markov_w2.weight.normal_(0, 0.5, generator=g)
    head.requires_grad_(False)
    width = VOCAB // group.world_size
    start = group.rank_in_group * width
    head._w2_rows = slice(start, start + width)
    gather = make_vocab_gather(
        group, local_width=width, dtype=torch.bfloat16, prefer_nvlink=False
    )
    head.vocab_shard = VocabShard(start=start, width=width, gather=gather)
    lm_head = SimpleNamespace(
        num_embeddings_per_partition=width, use_attn_tp_group=False
    )
    return SimpleNamespace(markov_head=head, lm_head=lm_head)


def _picks(group, dev, off_rank):
    """SGLang's call of the sampler factory: per batch size, whether the kernels run.
    ``off_rank``'s step logits are wrong at batch size 1."""
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.dspark_components.dspark_draft import DraftNoise

    from sgl_amd_mono.minimax_m31 import draft_sampler, markov

    block = draft_sampler._Sampler.block

    def shifted(self, base, anchor, temps, noise, out, step_logits):
        block(self, base, anchor, temps, noise, out, step_logits)
        if group.rank_in_group == off_rank and base.shape[0] == 1:
            step_logits.add_(8)

    draft_sampler._Sampler.block = shifted
    top, model = markov.MAX_SEQUENCES, _model(group, dev)
    width = model.lm_head.num_embeddings_per_partition
    try:
        with get_parallel().override(tp_group=group):
            pick = draft_sampler._factory(
                model,
                DEADLINE_S,
                gamma=GAMMA,
                max_bs=top,
                greedy_draft=False,
                noise=DraftNoise(
                    key=0x1234, offset=torch.zeros(1, dtype=torch.int64, device=dev)
                ),
                draft_tokens=torch.empty(top * GAMMA, dtype=torch.int64, device=dev),
                step_logits=torch.empty(
                    top, GAMMA, width, dtype=torch.bfloat16, device=dev
                ),
                step_temperatures=torch.ones(top, device=dev),
            )
    finally:
        draft_sampler._Sampler.block = block
    torch.cuda.synchronize()
    return [pick(bs) is not None for bs in range(1, top + 1)]


def main():
    rank, tp = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    group = _Group(rank, tp)
    fails = 0
    for off_rank in (None, tp - 1):
        every = [None] * tp
        dist.all_gather_object(
            every, _picks(group, dev, off_rank), group=group.cpu_group
        )
        ok = all(all(p) if off_rank is None else not any(p) for p in every)
        fails += not ok
        if rank == 0:
            print(
                f"{'PASS' if ok else 'FAIL'} | rank with wrong logits {off_rank} | "
                f"kernels run, by rank and batch size {every}",
                flush=True,
            )
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
