# SPDX-License-Identifier: Apache-2.0
"""DSpark projections, fused prefix writes and the shared model head."""

from __future__ import annotations

from functools import wraps

import torch
from sglang.srt.models.dspark import DSparkDraftMixin
from sglang.srt.models.dspark_minimax import DSparkMiniMaxDraftModel
from sglang.srt.runtime_context import get_spec

from ..gfx950 import concat_gather
from . import draft_kv, draft_layers, post_norm
from .prepare import prepare

SGLANG_READS = {
    "srt/models/dspark.py": ("DSparkDraftMixin",),
    "srt/models/dspark_minimax.py": ("DSparkMiniMaxDraftModel",),
    "srt/runtime_context.py": ("get_parallel", "get_spec"),
    "srt/distributed/communication_op.py": ("tensor_model_parallel_all_gather",),
}


class DraftModel(DSparkMiniMaxDraftModel):
    """Keep SRT checkpoint mapping and KV slot ownership."""

    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        self._m31_prefix_write = None
        draft_layers.prepare(self)
        if not getattr(self, "_m31_draft_ready", False):
            raise ValueError("expected the five-layer MiniMax MXFP8 draft")
        return loaded

    def attach_shared_modules(self, *, embed_tokens, lm_head):
        super().attach_shared_modules(embed_tokens=embed_tokens, lm_head=lm_head)
        draft_layers.warmup_vocab_gather_norm(self)

    @wraps(DSparkDraftMixin.write_target_hidden_kv)
    def write_target_hidden_kv(self, **kwargs):
        return draft_kv.commit(self, super().write_target_hidden_kv, kwargs)

    def compute_base_logits(self, hidden):
        # Match the shared, unscaled, vocabulary-parallel draft head only.
        head = getattr(self.lm_head, "_m31_head", None)
        if (
            head is not None
            and not self.logits_mup_width_multiplier
            and self.markov_head.vocab_shard is not None
            and get_spec().speculative_dspark_lm_head_dtype in (None, "mxfp8")
            and hidden.ndim == 2
            and hidden.shape[0]
            and hidden.shape[1] == 6144
        ):
            return head.project_draft(hidden.to(torch.bfloat16).contiguous()), hidden
        return super().compute_base_logits(hidden)

    def project_sp_local_taps(self, taps):
        """Project sequence-parallel taps before gathering the narrower result."""
        weight = getattr(self, "_m31_fc_full_w", None)
        if weight is None or len(taps) != self.num_context_features:
            return None
        blocks = weight.t().chunk(self.num_context_features)
        projected = torch.mm(taps[0], blocks[0])
        for tap, block in zip(taps[1:], blocks[1:], strict=True):
            projected.addmm_(tap, block)
        return self.hidden_norm(projected)

    def project_target_hidden(self, target_hidden):
        linear = getattr(self, "_m31_fc_linear", None)
        separated = isinstance(target_hidden, (list, tuple))
        if linear is not None:
            taps = (
                target_hidden
                if separated
                else target_hidden.split(
                    self.target_hidden_width // self.num_context_features, dim=-1
                )
            )
            if linear.blocker(taps) is None:
                gather = getattr(self, "_m31_fc_comm", None)
                if gather is not None and not torch.cuda.is_current_stream_capturing():
                    return self.hidden_norm(gather(taps))
                return self.hidden_norm(self._fc_gatherer(linear(taps)))
        if separated:
            target_hidden = torch.cat(target_hidden, dim=-1)
        return super().project_target_hidden(target_hidden)

    def precompile_kernels_after_loading(self) -> None:
        from sglang.srt.distributed.communication_op import (
            tensor_model_parallel_all_gather,
        )
        from sglang.srt.runtime_context import get_parallel

        draft_layers.install_fused_runtime(self)
        weight = getattr(self.fc, "weight", None)
        if (
            weight is None
            or not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or weight.shape != (1536, 30720)
        ):
            return
        weight = weight.detach().contiguous()
        full = tensor_model_parallel_all_gather(weight, dim=0).contiguous()
        if hasattr(self, "_m31_fc_linear"):
            # Captured calls and the eager communicator keep these pointers.
            self._m31_fc_linear.reload(weight)
            self._m31_fc_full_w.copy_(full)
            return
        # The CPU tests import this module, and concat_linear needs AITER.
        from ..gfx950 import concat_linear

        self._m31_fc_linear = prepare(concat_linear.prepare, weight)
        self._m31_fc_linear.warm_up()
        self._m31_fc_full_w = full
        parallel = get_parallel()
        if post_norm._supported(parallel):
            tp = parallel.tp_group
            self._m31_fc_comm = prepare(
                concat_gather.prepare,
                self._m31_fc_linear,
                tp.rank_in_group,
                tp.cpu_group,
            )
            tp.on_destroy(self._m31_fc_comm.close)
            self._m31_fc_comm.warm_up()
