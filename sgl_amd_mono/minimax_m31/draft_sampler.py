# SPDX-License-Identifier: Apache-2.0
"""A sampled DSpark draft's Markov block in two launches a step (``markov/``, DeepSeek-V4.1's
kernels with bf16 step logits), offered through SGLang's draft sampler entry for
MiniMax-M3.1's VanillaMarkov head; checked against SGLang's ``draft_markov_block`` before
capture on every rank. ``SGLANG_AMD_MONO_M31_MARKOV=0`` keeps SGLang's steps."""

from __future__ import annotations

import functools
import logging
import os

import torch

_LOGGER = logging.getLogger(__name__)

ENV = "SGLANG_AMD_MONO_M31_MARKOV"

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "kernels/plugin_kernels/megakernel/spec.py|kernels/plugin_kernels/nvidia/spec.py": (
        "draft_sampler",
        "graph_variants",
    ),
    "srt/kernel_plugins/nvidia/binding.py": (
        "built_megakernel",
        '"_megakernel"',
        # _InstalledMegakernel's fields, which _Entries stands in for
        "tensor_entry",
        "binding",
    ),
    "srt/models/dspark.py": (
        "VanillaMarkov",
        "markov_w1",
        "markov_w2",
        "_w2_rows",
        "vocab_shard",
        "step_logits_dtype",
        "compute_base_logits",
        "markov_head",
    ),
    "srt/layers/vocab_parallel_embedding.py": (
        "num_embeddings_per_partition",
        "use_attn_tp_group",
    ),
    "srt/speculative/dspark_components/dspark_draft.py": (
        "draft_markov_block",
        "draft_markov_block(markov_head)",
        "draft_markov_block(base_logits)",
        "draft_markov_block(anchor_tokens)",
        "draft_markov_block(draft_hidden)",
        "draft_markov_block(step_temperatures)",
        "draft_markov_block(noise)",
        "draft_markov_block(tp_sync)",
        "draft_markov_block(logits_out)",
        "draft_markov_block(greedy_draft)",
        "draft_markov_block(sharded_accept)",
        "DraftNoise",
        "key",
        "offset",
    ),
    "srt/runtime_context.py": ("get_parallel", '"tp_group"', '"attn_tp_group"'),
}


class _Entries:
    """What SGLang reads of a built draft through ``built_megakernel``: the draft
    sampler only (no covered step, no graph variants, no EAGLE entries)."""

    widths: tuple = ()
    draft_loop = draft_extend = begin_draft_round = graph_variants = None
    # current SGLang reads .built and .prepare of the entry, older SGLang the entry itself
    prepare = None
    # SGLang's decode graph capture reads .tensor_entry (None: no tensor entry) and
    # prepare_megakernel .binding, as of _InstalledMegakernel's fields
    tensor_entry = binding = None

    def __init__(self, draft_sampler):
        self.draft_sampler = draft_sampler

    @property
    def built(self):
        return self

    def summary(self) -> str:
        return "the sampled DSpark draft's Markov block"


def install(model, deadline_s: float) -> None:
    """Offer the kernels' Markov block to the DSpark draft ``model``'s sampler."""
    if os.environ.get(ENV, "1") == "0" or "_megakernel" in model.__dict__:
        return
    model.__dict__["_megakernel"] = _Entries(
        functools.partial(_factory, model, deadline_s)
    )


def _group(model):
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    return (
        p.attn_tp_group
        if getattr(model.lm_head, "use_attn_tp_group", False)
        else p.tp_group
    )


def _why_not(model, step_logits) -> str | None:
    from sgl_amd_mono.minimax_m31 import markov

    head = getattr(model, "markov_head", None)
    if type(head).__name__ != "VanillaMarkov":
        return f"a {type(head).__name__}"
    rows = getattr(head, "_w2_rows", None)
    if rows is None or head.vocab_shard is None:
        return "markov_w2 not TP-sharded"
    if not 1 < _group(model).world_size <= 8:
        return f"TP {_group(model).world_size}"
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return f"markov weights {w1.dtype} / {w2.dtype}, not bf16"
    if w1.shape[1] != markov.DIM or w2.shape[1] != markov.DIM:
        return f"markov rank {w1.shape[1]}, the kernels' is {markov.DIM}"
    if head.step_logits_dtype(torch.bfloat16) != torch.bfloat16:
        return "step logits not bf16"
    part = int(model.lm_head.num_embeddings_per_partition)
    if step_logits is None or step_logits.dtype != torch.bfloat16:
        return "no bf16 step logits"
    if step_logits.shape[-1] != part:
        return "step logits gathered whole, not on the shards"
    if rows.stop - rows.start > part:
        return "a vocab shard wider than the partition"
    return None


class _Sampler:
    def __init__(
        self, model, deadline_s, gamma, noise, draft_tokens, step_logits, temps
    ):
        from sgl_amd_mono.minimax_m31 import markov

        head = model.markov_head
        rows, group = head._w2_rows, _group(model)
        self.model, self.gamma, self.noise = model, gamma, noise
        self.out, self.step_logits, self.temps = draft_tokens, step_logits, temps
        self.deadline_s = float(deadline_s)
        self.vocab_start = int(rows.start)
        self.embed = head.markov_w1.weight.contiguous()
        self.head = head.markov_w2.weight[rows]
        assert self.head.is_contiguous()
        device = self.head.device
        part = int(model.lm_head.num_embeddings_per_partition)
        self.part = torch.empty(
            markov.MAX_SEQUENCES,
            markov.blocks(part),
            2,
            dtype=torch.float32,
            device=device,
        )
        self.exchange = markov.Exchange(
            group.cpu_group, group.rank_in_group, group.world_size, device
        )
        self.ops = markov.ops()

    def block(self, base_logits, anchor, temps, noise, out, step_logits):
        """Every step of a [bs, gamma, padded] base logits block: tokens to ``out``
        ([bs * gamma]), the bf16 step logits to ``step_logits`` ([bs, gamma, padded])."""
        x = self.exchange
        for s in range(self.gamma):
            self.ops.markov_sample_step(
                base_logits[:, s], self.embed, self.head, anchor,
                None if step_logits is None else step_logits[:, s], temps, noise.offset,
                int(noise.key), self.vocab_start, s, self.part, out, self.gamma, x.tok,
                x.calls, x.peers, x.rank, s == self.gamma - 1, self.deadline_s, True,
            )  # fmt: skip

    def step(self, hidden_states, anchor_tokens):
        """SGLang's base logits and Markov block of a bs-row draft block."""
        base_logits, confidence_features = self.model.compute_base_logits(hidden_states)
        bs = anchor_tokens.shape[0]
        base = base_logits.view(bs, self.gamma, -1)
        out = self.out[: bs * self.gamma]
        self.block(
            base,
            anchor_tokens.long(),
            self.temps[:bs],
            self.noise,
            out,
            self.step_logits[:bs],
        )
        return out.view(bs, self.gamma), confidence_features

    def disagrees(self, max_bs: int, agree) -> str | None:
        """Why the kernels' block is not SGLang's on random inputs on some rank, or None.

        A rank compares its own shard's logits, so the ranks vote (``agree``) after each
        batch size: the next one's launches wait for every peer."""
        g = torch.Generator(device=self.head.device).manual_seed(1234)
        for bs in range(1, max_bs + 1):
            why = self._mismatch(bs, g)
            if not agree(why is None):
                return why or "the kernels disagree with SGLang on another rank"
        return None

    def _mismatch(self, bs: int, g: torch.Generator) -> str | None:
        """What differs on this rank between the two blocks of ``bs`` random rows."""
        from sglang.srt.speculative.dspark_components.dspark_draft import (
            DraftNoise,
            draft_markov_block,
        )

        class _NoSync:
            def sync(self, site, value):
                return value

        head, gamma = self.model.markov_head, self.gamma
        device = self.head.device
        width = int(self.model.lm_head.num_embeddings_per_partition)
        base = (
            torch.randn(bs, gamma, width, generator=g, device=device) * 3
        ).bfloat16()
        anchor = torch.randint(
            0, head.vocab_size, (bs,), generator=g, device=device
        ).long()
        temps = torch.tensor([1.0, 0.0, 0.7, 1.3][:bs], device=device)
        offset = torch.randint(0, 1 << 30, (1,), generator=g, device=device)
        want_logits = torch.empty(bs, gamma, width, dtype=torch.bfloat16, device=device)
        want, _ = draft_markov_block(
            markov_head=head, base_logits=base, anchor_tokens=anchor,
            draft_hidden=None, step_temperatures=temps,
            noise=DraftNoise(key=int(self.noise.key), offset=offset.clone()),
            tp_sync=_NoSync(), logits_out=want_logits, greedy_draft=False,
            sharded_accept=True,
        )  # fmt: skip
        got_logits = torch.empty_like(want_logits)
        got = torch.empty(bs * gamma, dtype=torch.int64, device=device)
        noise = DraftNoise(key=int(self.noise.key), offset=offset.clone())
        self.block(base, anchor, temps, noise, got, got_logits)
        if not torch.equal(got.view(bs, gamma), want.long()):
            return f"{bs} rows: tokens {got.tolist()} vs SGLang's {want.tolist()}"
        # the bias GEMV sums in another order: a bf16 flip of the bias, then of the sum
        w, gl = want_logits.float(), got_logits.float()
        bias = (w - base.float()).abs()
        if not ((gl - w).abs() <= (w.abs() + bias) * 2**-7 + 1e-6).all():
            return f"{bs} rows: step logits apart by {(gl - w).abs().max().item():.3g}"
        if int(noise.offset.item()) != int(offset.item()) + 1:
            return "the noise counter did not advance once"
        return None


def _factory(model, deadline_s, *, gamma, max_bs, greedy_draft, noise, draft_tokens, step_logits, step_temperatures):  # fmt: skip
    """SGLang's draft sampler factory: bs -> the kernels' step, or None (SGLang's)."""
    import torch.distributed as dist

    from sgl_amd_mono.minimax_m31 import markov

    def keep(why):
        _LOGGER.info("M3.1 DSpark draft: SGLang's Markov block runs (%s)", why)
        return lambda bs: None

    if greedy_draft:
        return keep("a greedy draft")
    why = _why_not(model, step_logits)
    group = _group(model) if getattr(model, "markov_head", None) is not None else None

    def agree(ok: bool) -> bool:
        if group is None:
            return ok
        flag = torch.tensor([int(ok)], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group.cpu_group)
        return bool(flag.item())

    if not agree(why is None):
        return keep(why or "another rank's Markov head")
    sampler = None
    try:
        sampler = _Sampler(
            model,
            deadline_s,
            gamma,
            noise,
            draft_tokens,
            step_logits,
            step_temperatures,
        )
    except Exception as e:  # noqa: BLE001 (every rank must still reach the agreement)
        why = f"the kernels do not build: {type(e).__name__}: {e}"
    if not agree(sampler is not None):
        return keep(why or "the kernels did not build on another rank")
    top = min(max_bs, markov.MAX_SEQUENCES)
    why = sampler.disagrees(top, agree)
    if why is not None:
        sampler.exchange.close()
        return keep(why)
    if group.rank_in_group == 0:
        _LOGGER.info(
            "M3.1 DSpark draft: the sampled Markov block in the gfx950 kernels at batch sizes 1 to %d",
            top,
        )
    return lambda bs: sampler.step if 1 <= bs <= top else None
