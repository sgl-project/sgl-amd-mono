# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3's routed step on gfx942: every layer a launch, from the step's tokens or
from SGLang's embedding rows.

On gfx942 every layer's launch fits a workgroup's LDS at 2, 4, 8, 12 and 16 rows, and
a step is one run of 78 launches (the dense layers 0 to 2 and every fourth layer from
6 run their own indexer, on SGLang's index key cache) and the tail. Layer 0 starts from
the step's tokens, as on gfx950, where its launch can read this rank's rows of
SGLang's embedding in place (``admission.embed_reasons``): the rank that holds a
token's row pushes it to every rank, and SGLang's embedding and its all-reduce are
not run. That launch gives the bits of the dense launch on the embedding's rows
(``check_layer.py --check-embed``). Where it cannot, layer 0 is that dense launch,
on the rows SGLang's embedding and its all-reduce give, and the startup log says
why.

A step that layer 0 starts from the step's tokens takes their ids, and nothing of
SGLang's. Where layer 0 is a dense launch, the step starts as
``DeepseekV2Model.forward`` does, with SGLang's embedding: ``fold`` settles its
rows, and the launch takes the settled rows. A layer that runs its indexer writes
the step's top-k itself, and between the launches nothing of SGLang runs. A launch
still sums its own TP partials, so the collectives a step issues are SGLang's own,
in SGLang's order.
"""

from __future__ import annotations

import logging

import msgspec
import torch

from sgl_amd_mono.glm53 import spec

from . import admission
from .config import HIDDEN

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/layers/layer_boundary/residual/batch.py": ("start", "clear", "fold"),
    "srt/models/deepseek_v2.py": ("embed_tokens", "layers"),
    "srt/runtime_context.py": ("get_parallel", '"tp_rank"', '"tp_size"'),
    # the step's plan and the build's context, as the framework hands them over
    "kernels/plugin_kernels/amd/spec.py|srt/monokernels/spec.py": (
        "key",
        "rows",
        "copies",
    ),
}


class Built(spec._Built):
    """``spec._Built`` whose layer 0 is a launch from the step's tokens or, where it
    cannot be, a dense launch on the rows of SGLang's embedding."""

    def __init__(self, lm, layers, runtimes, heads, cos, sin, device, **kw):
        super().__init__(lm, layers, runtimes, heads, cos, sin, device, **kw)
        # layer 0 is a launch from the step's tokens (its kind has a runtime of its
        # own): SGLang's embedding is not run
        self.from_tokens = any(kind == "embed" for _, kind in runtimes)
        # layer 0's input as a dense launch when the step has fewer rows than the
        # width: the settled rows, then pad rows, written at every step (zero: a pad
        # row writes and attends nothing, and holds nothing of an earlier step). A
        # step that fills the width hands the launch its own settled rows
        self.xin = {
            w: torch.zeros(w, HIDDEN, dtype=torch.bfloat16, device=device)
            for w in self.widths
        }

    @torch.no_grad()
    def forward(self, plan, *args, **kwargs):
        """``DeepseekV2ForCausalLM.forward`` for a routed step, without gradients as
        that forward is: where layer 0 is a dense launch, SGLang's embedding runs
        inside this one."""
        return super().forward(plan, *args, **kwargs)

    def _backbone(self, plan, input_ids, positions, forward_batch):
        """``DeepseekV2Model.forward`` with every layer a launch, then the tail: the
        final norm's rows and the gathered logits. Where layer 0 is a launch from the
        step's tokens, SGLang's embedding is not run; else the launches start from
        its rows, settled."""
        from sglang.srt.layers.layer_boundary.residual.batch import clear, fold, start

        S = plan.key.rows
        W = spec._width(S, self.widths)
        step = self._step(plan, input_ids, positions, forward_batch, S, W)
        hidden = None if self.from_tokens else self.model.embed_tokens(input_ids)
        start(forward_batch)
        if self.from_tokens:
            # layer 0 from the step's tokens: the width's ids (``_step``; -1 for a
            # pad row), and no rows of SGLang's to settle
            h = self.ids[W]
        else:
            settled = fold(hidden, forward_batch)
            if S == W:
                h = settled
            else:
                h = self.xin[W]
                h[:S].copy_(settled)
                h[S:].zero_()
        # a layer that runs its indexer selects its keys among every row's own, which
        # the step's rows hold (``_step``)
        for i in sorted(self._layers):
            h = self._layer(
                self._layers[i], plan, input_ids, positions, h, forward_batch, step
            )
        logits, normed = self.heads[W].launch(h)
        if self.check_layers and not torch.cuda.is_current_stream_capturing():
            from sgl_amd_mono.glm53 import check

            check.tail(self.lm, h[:S], logits[:S], normed[:S])
        self.epochs[W].advance()
        clear(forward_batch)
        return normed[:S], logits


def build(model, hf_config, ctx) -> Built:
    """gfx942's build: a width's runtimes for the layers, by kind, and the tail's.
    Layer 0 starts from the step's tokens where its launch can read the embedding
    (``admission.embed_reasons``, logged when it cannot); else it is a dense launch
    after SGLang's embedding. A step's first launch is layer 0's, so its kind's
    runtime takes the first launch's deadline."""
    from sglang.srt.runtime_context import get_parallel

    from . import weights

    p = get_parallel()
    modules = model.model.layers
    layers = {
        i: spec._Layer(
            i, module, weights.layer_weights(module, i, p.tp_size, ctx.copies)
        )
        for i, module in enumerate(modules)
    }
    # layer 0 from the step's tokens, where its launch can read the embedding
    embed_why = admission.embed_reasons(model, p.tp_size, p.tp_rank)
    from_tokens = not embed_why
    if from_tokens:
        # it reads its embedding rows where a layer reads its router
        layers[0].w = msgspec.structs.replace(
            layers[0].w, w_r=weights.embedding(model, p.tp_size, p.tp_rank)
        )
    kinds = admission.launch_kinds(modules, from_tokens=from_tokens)
    head = weights.head_weights(model, p.tp_size, p.tp_rank)
    cos, sin = weights.rope_tables(list(modules), ctx.copies)
    if embed_why:
        logger.warning(
            "monokernel %s: on gfx942 layer 0 is a dense launch on the rows of "
            "SGLang's embedding and its all-reduce, not a launch from the step's "
            "tokens: %s",
            spec.SPEC.name,
            "; ".join(embed_why),
        )
    said = "monokernel %s: on gfx942 the %d layers and the tail run as launches (%s)"
    if not from_tokens:
        said += ", from SGLang's embedding rows"
    logger.info(
        said,
        spec.SPEC.name,
        len(layers),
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
        Built,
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
        first=next(kind for kind, ids in kinds.items() if 0 in ids),
    )
