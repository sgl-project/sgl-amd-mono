# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The TP4 all-reduce fused in front of the residual add + Gemma RMSNorm (bf16 or MXFP8 out), FlyDSL (gfx950):
``staged_comm`` (the attention tail), ``slots4_comm`` (the MoE combine tail) and ``DecoderArNorm`` (the two residual paths together)."""

import dataclasses
import functools

import torch


def slots4_comm(rank: int, cpu_group, device: torch.device):
    """The MoE combine tail's communicator (``host.SlotsArNormComm``; a collective on the CPU group, once per rank):
    eager and graph calls alike; call its ``warm_up`` on every rank before serving."""
    from .host import SlotsArNormComm

    return SlotsArNormComm(rank, cpu_group, device)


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
    from .. import add_rmsnorm

    if world_size != 4:
        return f"needs 4 ranks (got {world_size})"
    if hidden_size != 6144:
        return f"needs hidden size 6144 (got {hidden_size})"
    if not add_rmsnorm.available():
        return "needs gfx950 with FlyDSL"
    if _expandable_segments():
        return "not with PyTorch expandable segments (graph inputs are shared by IPC handle)"
    return None


def staged_comm(rank: int, cpu_group, device: torch.device):
    """The attention tail's communicator (``staged_host.StagedArNormComm``: one bf16 partial per rank, bf16 or MXFP8
    out; a collective on the CPU group, once per rank): 1-4095 rows eager or captured; the optional ``capture()``
    context registers inputs for faster graph tiers. Call ``warm_up`` on every rank before serving."""
    from .staged_host import StagedArNormComm

    return StagedArNormComm(rank, cpu_group, device)


@dataclasses.dataclass
class FfnPartial:
    """A decoder layer's FFN output before its TP all-reduce, which the next ``pre_attention`` runs: the MoE's four
    weighted slots [M, 4, 6144] + shared expert [M, 6144], or one bf16 partial [M, 6144]."""

    slots: torch.Tensor | None = None
    shared: torch.Tensor | None = None
    partial: torch.Tensor | None = None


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
        self.staged = staged_comm(rank, cpu_group, device)
        self.slots = slots4_comm(rank, cpu_group, device)
        self.staged.warm_up(weight, eps)
        self.slots.warm_up(weight, eps)
        if moe is not None:
            from sgl_amd_mono.minimax_m31.ops.moe.h6144_i768_e128_top4 import (
                warm_up_mxfp4_moe,
            )

            warm_up_mxfp4_moe(moe, partials=True)
        torch.accelerator.synchronize(device)

    def capture(self):
        """Enter around every graph capture of the group (registers the staged inputs)."""
        return self.staged.capture()

    def supports(self, rows: int) -> bool:
        return self.staged.supports(rows) and self.slots.supports(rows)

    def accepts(self, x: torch.Tensor, residual: torch.Tensor) -> bool:
        return self.staged.accepts(x, residual)

    def add_rmsnorm(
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
        self.staged.close()
        self.slots.close()

    def pre_attention(
        self,
        ffn: FfnPartial,
        residual,
        weight,
        eps,
        gemm_weight=None,
        owned_residual: bool = False,
    ):
        """all-reduce(``ffn``) + residual -> Gemma RMSNorm: ``add_rmsnorm``'s (out, residual)."""
        return self.add_rmsnorm(
            residual,
            weight,
            eps,
            partial=ffn.partial,
            slots=ffn.slots,
            shared=ffn.shared,
            gemm_weight=gemm_weight,
            owned_residual=owned_residual,
        )
