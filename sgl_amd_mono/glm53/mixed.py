# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3's routed step on gfx942: the layers as launches from the step's tokens
or from SGLang's embedding rows, or only the layers that reuse a top-k.

On gfx942 every layer's launch fits a workgroup's LDS at 2, 4, 8, 12 and 16 rows. Where
a launch can share SGLang's index key cache (``gfx942/admission.indexer_reasons``)
every layer is a launch: a step is one run of 78 launches (the dense layers 0 to 2
and every fourth layer from 6 run their own indexer) and the tail. Layer 0 starts
from the step's tokens, as on gfx950, where its launch can read this rank's rows of
SGLang's embedding in place (``gfx942/admission.embed_reasons``): the rank that
holds a token's row pushes it to every rank, and SGLang's embedding and its
all-reduce are not run. That launch gives the bits of the dense launch on the
embedding's rows (``check_layer.py --check-embed``). Where it cannot, layer 0 is
that dense launch, on the rows SGLang's embedding and its all-reduce give, and the
startup log says why.

Else the launches are the 57 MoE layers that reuse the previous layer's top-k and
the tail, and the layers that run their own indexer run SGLang's own layer forward,
called as ``DeepseekV2Model.forward`` calls it: 19 runs of three launches, each
between two of SGLang's layers, and the tail after layer 77.

At a run's start SGLang has left its embedding rows, or a layer's MoE output owed
(the TP sum and the residual add, which SGLang folds into its next layer's opening):
``fold`` completes it, and the launches take the settled rows; a run that layer 0
starts from the step's tokens takes their ids, and nothing of SGLang's. A run that starts
with a layer that reuses a top-k takes SGLang's ([rows, 2048] KV slots, -1 unused),
packed into the step's rows by ``tables.step_rows``; a layer that runs its indexer
writes the step's top-k itself. At a run's end before one of SGLang's layers the
last launch's rows are a complete stream: ``set_written`` hands them to that layer,
which opens with a plain norm. Between the launches of a run nothing of SGLang
runs. A launch still sums its own TP partials, so the collectives a step issues are
SGLang's own, in SGLang's order.
"""

from __future__ import annotations

import logging

import msgspec
import torch

from sgl_amd_mono.glm53 import isa, spec

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/layers/attention/index_topk_share.py": (
        "IndexTopKShareState",
        "topk_indices",
        "update",
    ),
    "srt/layers/layer_boundary/residual/batch.py": (
        "start",
        "clear",
        "fold",
        "set_written",
    ),
    "srt/models/deepseek_v2.py": (
        "embed_tokens",
        "layers",
        "next_full_attention_layer_id",
        "gemm_output_zero_allocator_size",
        "forward(prev_topk_indices)",
        "forward(captured_last_layer_outputs)",
        "forward(next_full_attention_layer_id)",
    ),
    "srt/model_executor/forward_batch_info.py": ("out_cache_loc",),
    "srt/runtime_context.py": ("get_parallel", '"tp_rank"', '"tp_size"'),
    "srt/utils/common.py": ("BumpAllocator",),
}


class MixedBuilt(spec._Built):
    """``spec._Built`` whose ``layers`` are the layers that run as launches (every
    layer, or those that reuse a top-k); every other layer of the model runs SGLang's
    layer forward."""

    def __init__(self, lm, layers, runtimes, heads, cos, sin, device, **kw):
        super().__init__(lm, layers, runtimes, heads, cos, sin, device, **kw)
        # SGLang's layers reuse SGLang's top-k: a launch selects one only where no
        # layer of SGLang's follows it
        if len(layers) != len(self.model.layers) and any(
            L.w.index is not None for L in layers.values()
        ):
            raise ValueError(
                "GLM-5.3 monokernel: a layer that runs its indexer is a launch only "
                "where every layer is one"
            )
        # layer 0 is a launch from the step's tokens (its kind has a runtime of its
        # own): SGLang's embedding is not run, so no layer of SGLang's may follow
        self.from_tokens = any(kind == "embed" for _, kind in runtimes)
        if self.from_tokens and len(layers) != len(self.model.layers):
            raise ValueError(
                "GLM-5.3 monokernel: layer 0 starts from the step's tokens only "
                "where every layer is a launch"
            )
        HIDDEN = isa("config").HIDDEN
        # a run's first launch input when the step has fewer rows than the width:
        # the settled rows, then pad rows, written at every run (zero: a pad row
        # writes and attends nothing, and holds nothing of an earlier step). A step
        # that fills the width hands the launch its own settled rows
        self.xin = {
            w: torch.zeros(w, HIDDEN, dtype=torch.bfloat16, device=device)
            for w in self.widths
        }

    @torch.no_grad()
    def forward(self, plan, *args, **kwargs):
        """``DeepseekV2ForCausalLM.forward`` for a routed step, without gradients as
        that forward is: SGLang's layers run inside this one."""
        return super().forward(plan, *args, **kwargs)

    def _backbone(self, plan, input_ids, positions, forward_batch):
        """``DeepseekV2Model.forward``'s layer loop with the launch layers as
        launches, then the tail: the final norm's rows and the gathered logits. Where
        layer 0 is a launch from the step's tokens, SGLang's embedding is not run."""
        from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
        from sglang.srt.layers.layer_boundary.residual.batch import (
            clear,
            fold,
            set_written,
            start,
        )
        from sglang.srt.utils.common import BumpAllocator

        from sgl_amd_mono.glm53 import tables

        model = self.model
        S = plan.key.rows
        W = spec._width(S, self.widths)
        step = self._step(plan, input_ids, positions, forward_batch, S, W)
        hidden = None if self.from_tokens else model.embed_tokens(input_ids)
        start(forward_batch)
        share = IndexTopKShareState(forward_batch, None)
        device = positions.device
        # SGLang's layers' allocators, made at the first of them
        zeros = None
        # h: the launches' rows [W, HIDDEN]; in_run: the previous layer was a launch
        h, in_run = None, False
        for i, layer in enumerate(model.layers):
            L = self._layers.get(i)
            if L is None:
                if zeros is None:
                    gemm_size = getattr(model, "gemm_output_zero_allocator_size", 0)
                    zeros = (
                        BumpAllocator(
                            buffer_size=2 * len(model.layers),
                            dtype=torch.float32,
                            device=device,
                        ),
                        BumpAllocator(
                            buffer_size=gemm_size, dtype=torch.float32, device=device
                        )
                        if gemm_size > 0
                        else None,
                    )
                zero, gemm_zero = zeros
                if in_run:
                    hidden = set_written(h[:S], forward_batch)
                hidden, topk = layer(
                    positions,
                    hidden,
                    forward_batch,
                    zero,
                    gemm_zero,
                    None,
                    prev_topk_indices=share.topk_indices,
                    captured_last_layer_outputs=None,
                    next_full_attention_layer_id=model.next_full_attention_layer_id.get(
                        i
                    ),
                )
                share.update(topk)
                in_run = False
                continue
            if i == 0 and self.from_tokens:
                # layer 0 from the step's tokens: the width's ids (``_step``; -1 for
                # a pad row), and no rows of SGLang's to settle
                h = self.ids[W]
            elif not in_run:
                settled = fold(hidden, forward_batch)
                if S == W:
                    h = settled
                else:
                    h = self.xin[W]
                    h[:S].copy_(settled)
                    h[S:].zero_()
                if L.w.index is None:
                    topk = share.topk_indices
                    if topk is None:
                        raise RuntimeError(
                            f"GLM-5.3 monokernel: layer {i} reuses a top-k, and "
                            "SGLang's layer before it handed none on"
                        )
                    # the run's keys: SGLang's top-k rows, packed (one launch)
                    tables.step_rows(
                        self.steps[W],
                        forward_batch.out_cache_loc,
                        positions,
                        S,
                        self.max_position,
                        seed=topk,
                    )
                    # the layer check's reference of a launch layer reuses this top-k
                    plan.state["ref_topk"] = topk
                # else the run's first launch selects its keys among every row's own,
                # which the step's rows hold (``_step``)
            h = self._layer(L, plan, input_ids, positions, h, forward_batch, step)
            in_run = True
        if not in_run:
            raise RuntimeError("GLM-5.3 monokernel: the tail follows a launch layer")
        logits, normed = self.heads[W].launch(h)
        if self.check_layers and not torch.cuda.is_current_stream_capturing():
            from sgl_amd_mono.glm53 import check

            check.tail(self.lm, h[:S], logits[:S], normed[:S])
        self.epochs[W].advance()
        clear(forward_batch)
        return normed[:S], logits


def build(model, hf_config, ctx) -> MixedBuilt:
    """gfx942's build: a width's runtimes for the layers that run as launches, by
    kind, and the tail's. Every layer is one where the layers that run their own
    indexer can be (``admission.indexer_reasons``, logged when they cannot), and
    layer 0 then starts from the step's tokens where its launch can read the
    embedding (``admission.embed_reasons``, logged when it cannot); else the layers
    that reuse a top-k are, and no layer starts from the step's tokens. A step's
    first launch is the first of the launch layers', after SGLang's layers before
    it (and SGLang's embedding, where layer 0 does not start from the tokens), so
    that layer's kind's runtime takes the first launch's deadline."""
    from sglang.srt.runtime_context import get_parallel

    admission, weights = isa("admission"), isa("weights")
    p = get_parallel()
    modules = model.model.layers
    why = admission.indexer_reasons(model, p.tp_size)
    if why:
        covered = admission.kernel_layers(modules)
    else:
        covered = list(range(len(modules)))
    layers = {
        i: spec._Layer(
            i, modules[i], weights.layer_weights(modules[i], i, p.tp_size, ctx.copies)
        )
        for i in covered
    }
    # layer 0 from the step's tokens, where every layer is a launch and it can be
    embed_why = [] if why else admission.embed_reasons(model, p.tp_size, p.tp_rank)
    from_tokens = not why and not embed_why
    if from_tokens:
        # it reads its embedding rows where a layer reads its router
        layers[0].w = msgspec.structs.replace(
            layers[0].w, w_r=weights.embedding(model, p.tp_size, p.tp_rank)
        )
    kinds = admission.launch_kinds(modules, covered, from_tokens=from_tokens)
    head = weights.head_weights(model, p.tp_size, p.tp_rank)
    cos, sin = weights.rope_tables([modules[i] for i in covered], ctx.copies)
    if why:
        logger.warning(
            "monokernel %s: on gfx942 the %d layers that run their own indexer run "
            "SGLang's layer forward: %s",
            spec.SPEC.name,
            len(modules) - len(covered),
            "; ".join(why),
        )
        logger.info(
            "monokernel %s: on gfx942 the %d layers that reuse the previous layer's "
            "top-k and the tail run as launches; the other %d layers run SGLang's "
            "layer forward",
            spec.SPEC.name,
            len(covered),
            len(modules) - len(covered),
        )
    else:
        if embed_why:
            logger.warning(
                "monokernel %s: on gfx942 layer 0 is a dense launch on the rows of "
                "SGLang's embedding and its all-reduce, not a launch from the step's "
                "tokens: %s",
                spec.SPEC.name,
                "; ".join(embed_why),
            )
        said = (
            "monokernel %s: on gfx942 the %d layers and the tail run as launches (%s)"
        )
        if not from_tokens:
            said += ", from SGLang's embedding rows"
        logger.info(
            said,
            spec.SPEC.name,
            len(covered),
            ", ".join(f"{len(ids)} {kind}" for kind, ids in kinds.items()),
        )
        if from_tokens:
            logger.info(
                "monokernel %s: on gfx942 layer 0's launch starts from the step's "
                "tokens: it reads SGLang's embedding rows in place, and a step runs "
                "neither SGLang's embedding nor its all-reduce",
                spec.SPEC.name,
            )
    return spec._launches(
        MixedBuilt,
        model,
        layers,
        kinds,
        head,
        cos,
        sin,
        ctx,
        admission.WIDTHS,
        fp8_shuffled=spec._fp8_layout(layers),
        vocab_rows=head.w_head.shape[0],
        first=next(kind for kind, ids in kinds.items() if covered[0] in ids),
    )
