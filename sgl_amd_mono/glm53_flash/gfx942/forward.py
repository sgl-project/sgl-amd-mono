# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash's forward on gfx942: the spec's (``spec._Built``), as a mixed
step. A layer that has a launch runs it; a layer that has none runs SGLang's own
decoder layer, between the launches of its neighbours.

The streams cross between the two twice around every such layer, and each crossing
is a point of the step's arithmetic:

- **Out of the launches.** A launch hands on ``spec._Owed`` at its width W: x
  [W, HIDDEN] bf16 (its FFN's output, already summed over the cards inside the
  launch, the same bits on every card), the four mHC streams after its attention
  [W, 4, HIDDEN] bf16, and post [W, 4, 1] and comb [W, 4, 4] in f32: its FFN's mHC
  post is still owed. SGLang's own ``hc_post`` pays it on the step's S rows
  (``spec._written``): stream j = post[j] x + sum_i comb[i][j] R[i], rounded to
  bf16. That is the four streams as SGLang's layers hand them on, bf16
  [S, 4 * HIDDEN], complete on every card: no inter-card sum is owed.
- **SGLang's layer** takes them as its model's loop passes them (the batch's
  residual stream written with them) and returns its own four streams, bf16
  [S, 4 * HIDDEN]: both of its inter-card sums (after the attention, after the
  experts) and its mHC post are done at its exit. It reads and writes SGLang's
  caches itself. It may reuse the tensor it is handed as storage, so it is handed
  ``hc_post``'s own output, never a launch's buffer.
- **Into the launches.** The next launch takes those streams as its four streams
  with nothing owed: x = 0, R = the streams, post = 1, comb = the identity. Its
  entry computes sum_i comb[i][j] R[i] + post[j] x in f32 and rounds to bf16,
  which is R[j]: the same value for every finite stream value, and the same bits
  but for a negative zero, which may come back positive. No card owes a sum here
  either. Where a width is wider than the step, its rows past S are pad rows: zero
  streams, as the first launch gives them.

Before a step's first launch every launched layer's state is bound, with the
forward's own checks (it runs them again at each launch, where they then find
nothing to do): a state the launches were not built for stops the step on every
rank before any of them launches, not in the middle of it. So does a verify
scratch that SGLang addresses by other rows than the launches write (``_bind``)."""

from __future__ import annotations

import logging

import torch

from sgl_amd_mono.glm53_flash.spec import _Built, _Owed, _width, _written

from .config import HC_MULT, HIDDEN

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    # the KDA backend, its step's metadata and the pool of its states (``_bind``)
    "srt/layers/attention/hybrid_linear_attn_backend.py": (
        "linear_attn_backend",
        "forward_metadata",
        "state_pool",
    ),
    # how SGLang addresses the verify scratch: by request unit on a pool that says
    # so, and then with the rows the step carries
    "srt/mem_cache/memory_pool.py": ("verify_scratch_by_request_unit",),
    "srt/layers/attention/mamba/mamba2_metadata.py": ("verify_scratch_rows",),
    "srt/layers/layer_boundary/residual/batch.py": ("set_written", "take_output"),
    # what Glm5NextModel.forward hands each layer (test_glm53_flash_forward_drift.py)
    "srt/models/glm5_next.py": (
        "gemm_output_zero_allocator_size",
        "forward(prev_topk_indices)",
    ),
    "srt/utils/common.py": ("BumpAllocator",),
}


class Built(_Built):
    """One rank's monokernels on gfx942 (``spec._build`` makes it there)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        device = self.zero_x.device
        # SGLang's streams as a launch takes them, per width (``_enter``): R, and the
        # identity for comb; x and post are layer 0's zeros and ones
        self.streams = {
            w: torch.zeros(w, HC_MULT, HIDDEN, dtype=torch.bfloat16, device=device)
            for w in self.rows
        }
        n = self.zero_x.shape[0]
        eye = torch.eye(HC_MULT, dtype=torch.float32, device=device)
        self.eye_comb = eye.expand(n, HC_MULT, HC_MULT).contiguous()
        self._own = sorted(
            i for i, L in self._layers.items() if not getattr(L, "ops", None)
        )
        logger.info(
            "monokernel glm53_flash on gfx942: %d layers and the tail run as "
            "launches, layers %s run SGLang's own layer",
            len(self._layers) - len(self._own),
            self._own,
        )
        # the (width, captured) whose first step this rank has logged (``_report``)
        self._reported: set = set()

    def _backbone(self, plan, input_ids, positions, forward_batch):
        self._bind()
        out = super()._backbone(plan, input_ids, positions, forward_batch)
        self._report(plan.key.rows)
        return out

    def _report(self, S: int) -> None:
        """Log that a step ran the mixed walk on this rank: the first one of each
        width, and the first one of each width a CUDA graph captures."""
        how = (_width(S), torch.cuda.is_current_stream_capturing())
        if how in self._reported:
            return
        self._reported.add(how)
        logger.info(
            "monokernel glm53_flash on gfx942: a step of %d rows ran at width %d "
            "(%s): %d launches and the tail, SGLang's own layer for layers %s",
            S,
            how[0],
            "captured in a CUDA graph" if how[1] else "eager",
            len(self._layers) - len(self._own),
            self._own,
        )

    def _bind(self) -> None:
        """Every launched layer's KDA state (a layer SGLang runs binds its own
        caches; the launches read none), after the step's verify scratch is seen
        to be addressed as the launches write it."""
        from sglang.srt.model_executor.forward_context import get_attn_backend

        kda = get_attn_backend().linear_attn_backend
        # a verify launch writes request r's scratch at row r, its position in the
        # step, and SGLang's commit after the step reads the rows its own writers
        # address (``select_verify_intermediate_state_indices``). They are the same
        # rows only on a pool that keeps the scratch by batch position, in a step
        # that carries no scratch rows of its own. The spec refuses the servers
        # where they are not (unified memory, PP spec); this holds every step the
        # host runs to it, and here that is every step the launches serve
        if self.verify > 1 and (
            kda.state_pool.verify_scratch_by_request_unit
            or kda.forward_metadata.verify_scratch_rows is not None
        ):
            raise RuntimeError(
                "GLM-5.3-Flash monokernel: SGLang addresses the KDA verify scratch by "
                "request unit; a verify launch writes a request's at its position in "
                "the step"
            )
        for i in sorted(self._layers):
            L = self._layers[i]
            if L.ops and L.kda:
                self._bind_kda(L, kda, self.verify)

    def _layer(self, L, plan, input_ids, positions, owed, forward_batch):
        if L.ops:
            # SGLang's KDA and dense layers hand the next layer no top-k
            plan.state["topk_indices"] = None
            return super()._layer(L, plan, input_ids, positions, owed, forward_batch)
        return self._own_layer(L, plan, positions, owed, forward_batch)

    def _own_layer(self, L, plan, positions, owed, forward_batch) -> _Owed:
        """SGLang's own layer ``L`` on the previous launch's ``_Owed``, called as
        ``Glm5NextModel.forward`` calls its layers; returns its streams as the next
        launch takes them."""
        from sglang.srt.layers.layer_boundary.residual.batch import (
            set_written,
            take_output,
        )
        from sglang.srt.utils.common import BumpAllocator

        S = plan.key.rows
        state = plan.state
        if "zero_allocator" not in state:
            # the model's two allocators, made once a step as its forward makes them
            device = owed.x.device
            state["zero_allocator"] = BumpAllocator(
                buffer_size=2 * len(self._layers), dtype=torch.float32, device=device
            )
            size = getattr(self.model, "gemm_output_zero_allocator_size", 0)
            state["gemm_output_zero_allocator"] = (
                BumpAllocator(buffer_size=size, dtype=torch.float32, device=device)
                if size > 0
                else None
            )
        # (a tensor of its own: the layer may write its MoE's output into it)
        streams = self._leave(L, owed, S)
        hidden = set_written(streams, forward_batch)
        out, state["topk_indices"] = L.module(
            positions,
            hidden,
            forward_batch,
            state["zero_allocator"],
            state["gemm_output_zero_allocator"],
            prev_topk_indices=state.get("topk_indices"),
        )
        return self._enter(L, take_output(out, forward_batch), S)

    @staticmethod
    def _leave(L, owed: _Owed, S: int) -> torch.Tensor:
        """Out of the launches: the step's rows of a launch's ``_Owed`` with its
        owed mHC post applied, SGLang's four streams bf16 [S, 4 * HIDDEN]."""
        return _written(
            L.module, owed.x[:S], owed.residual[:S], owed.post[:S], owed.comb[:S]
        )

    def _enter(self, L, streams: torch.Tensor, S: int) -> _Owed:
        """Into the launches: SGLang's four streams bf16 [S, 4 * HIDDEN] as an
        ``_Owed`` with nothing owed (x 0, post 1, comb the identity), at the width
        of the step's launches."""
        if streams.dtype != torch.bfloat16 or tuple(streams.shape) != (
            S,
            HC_MULT * HIDDEN,
        ):
            raise RuntimeError(
                f"GLM-5.3-Flash monokernel: layer {L.i}: SGLang's layer returned "
                f"{streams.dtype} {tuple(streams.shape)}; the launches take its four "
                f"streams as bf16 {(S, HC_MULT * HIDDEN)}"
            )
        W = _width(S)
        R = self.streams[W]
        R[:S].copy_(streams.reshape(S, HC_MULT, HIDDEN))
        return _Owed(self.zero_x[:W], R, self.one_post[:W], self.eye_comb[:W])
