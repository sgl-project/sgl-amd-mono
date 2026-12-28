# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Prepare both MiniMax TP4 decode reductions for graph replay."""

import functools

import torch
import torch.distributed as dist

from ..common.launch import available


def _expandable_segments() -> bool:
    """PyTorch's allocator hands out expandable segments (no ``hipIpcGetMemHandle`` on them, and the graph inputs are
    shared by IPC handle)."""
    import os

    conf = ",".join(
        os.environ.get(v, "")
        for v in (
            "PYTORCH_ALLOC_CONF",
            "PYTORCH_CUDA_ALLOC_CONF",
            "PYTORCH_HIP_ALLOC_CONF",
        )
    )
    return "expandable_segments:true" in conf.replace(" ", "").lower()


@functools.cache
def unsupported_reason(world_size: int, hidden_size: int = 6144) -> str | None:
    """None when this process can run the communicators, else why not: 4 ranks, hidden 6144, gfx950 with FlyDSL,
    IPC-shareable graph inputs."""
    if world_size != 4:
        return f"needs 4 ranks (got {world_size})"
    if hidden_size != 6144:
        return f"needs hidden size 6144 (got {hidden_size})"
    if not available():
        return "needs gfx950 with FlyDSL"
    if _expandable_segments():
        return "not with PyTorch expandable segments (graph inputs are shared by IPC handle)"
    return None


class DecoderArNorm:
    """Both TP4 norm tails of a decoder layer: the staged communicator (one bf16 partial per rank) and the slots4 one
    (four weighted MoE slots + the shared expert), built and warmed up on every rank (a collective on the CPU group);
    with ``moe`` (one layer's ``MoeWeights``) also the MoE partial-output path."""

    def __init__(
        self,
        rank: int,
        cpu_group,
        device: torch.device,
        weight: torch.Tensor,
        eps: float,
        *,
        moe=None,
    ):
        from .reduce_residual_host import SlotsArNormComm
        from .reduce_residual_staged_host import StagedArNormComm

        self.staged = StagedArNormComm(rank, cpu_group, device)
        self.slots = SlotsArNormComm(rank, cpu_group, device)
        self._warm_inputs = weight, eps, moe

    def warm_up(self):
        weight, eps, moe = self._warm_inputs
        self.staged.warm_up(weight, eps)
        self.slots.warm_up(weight, eps)
        if moe is not None:
            from ..mxfp4_moe import warm_up_mxfp4_moe

            warm_up_mxfp4_moe(moe, partials=True)
        torch.accelerator.synchronize(weight.device)

    def capture(self):
        """Enter around every graph capture of the group (registers the staged inputs)."""
        return self.staged.capture()

    def supports(self, rows: int) -> bool:
        return self.staged.supports(rows) and self.slots.supports(rows)

    def accepts(self, x: torch.Tensor, residual: torch.Tensor) -> bool:
        return self.staged.accepts(x, residual)

    def blocker(
        self, residual, weight, eps, *, partial=None, slots=None, shared=None, **kwargs
    ):
        if not self.supports(residual.shape[0]):
            return "unsupported residual row count"
        if partial is not None:
            if slots is not None or not self.accepts(partial, residual):
                return "expected one local BF16 partial matching the residual"
        elif (
            slots is None
            or shared is None
            or slots.shape != (residual.shape[0], 4, 6144)
        ):
            return "expected four routed slots and the shared expert"
        return None

    def __call__(
        self,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        partial: torch.Tensor | None = None,
        slots: torch.Tensor | None = None,
        shared: torch.Tensor | None = None,
        gemm_weight: torch.Tensor | None = None,
        owned_residual: bool = False,
    ):
        """all-reduce(``partial``, or ``slots`` summed + ``shared``) + residual -> Gemma RMSNorm: (out, residual).

        ``out`` is bf16 without ``gemm_weight``, else (codes, scales) in the layout that K 6144 GEMM reads at this row
        count."""
        if slots is not None:
            assert gemm_weight is not None, "the slots4 tail writes MXFP8 only"
            q, s, residual = self.slots.slots4_ar_add_rmsnorm_mxfp8(
                slots,
                shared,
                residual,
                weight,
                eps,
                gemm_weight=gemm_weight,
                owned_residual=owned_residual,
            )
            return (q, s), residual
        if gemm_weight is None:
            return self.staged.ar_add_rmsnorm(
                partial, residual, weight, eps, owned_residual=owned_residual
            )
        q, s, residual = self.staged.ar_add_rmsnorm_mxfp8(
            partial,
            residual,
            weight,
            eps,
            gemm_weight=gemm_weight,
            owned_residual=owned_residual,
        )
        return (q, s), residual

    def close(self):
        """Collectively release the peer mappings after the last graph replay."""
        self.slots.close()
        self.staged.close()


def peer_blocker(group, device, local_error=None):
    """Reach the same decision on every peer before opening any mappings."""
    from ..common.peers import exchange
    from .reduce_residual_host import check_ipc

    if dist.get_world_size(group) != 4:
        return "the residual reduction requires four ranks"
    local_error = local_error or unsupported_reason(4)
    rank = dist.get_rank(group)
    peers = exchange(device.index, rank, group)
    try:
        if len(set(peers)) != 4 or not all(
            torch.cuda.can_device_access_peer(device.index, other)
            for other in peers
            if other != device.index
        ):
            return_reason = "expected four peer-accessible devices"
        else:
            check_ipc(device)
            return_reason = local_error
    except (RuntimeError, OSError, ValueError) as exc:
        return_reason = str(exc)
    return next((r for r in exchange(return_reason, rank, group) if r), None)


def prepare(group, weight, eps, moe, *, local_error=None):
    """Reduce the four partials, add the residual and apply Gemma RMSNorm.

    norm/allreduce_gemma_bf16_h6144 checks exact BF16 values.
    comm/slots4_reduce_scatter_ranks4 checks E4M3 codes and E8M0
    block scales for constant-magnitude rows."""
    if reason := peer_blocker(group, weight.device, local_error):
        return reason
    return DecoderArNorm(
        dist.get_rank(group), group, weight.device, weight, eps, moe=moe.weights
    )
