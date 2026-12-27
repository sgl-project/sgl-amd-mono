# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 peer operations for a validated communication group."""

import torch

from ..common import hip_runtime
from ..moe.prepared_input import MoeInput, MoeInputCompact
from . import concat as concat_comm
from . import pull_host as ipc
from . import (
    reduce_norm,
    reduce_residual,
    reduce_residual_host,
)
from . import sampler as gather_sampler
from . import sdma_hsa_runtime as sdma
from . import sequence as handoffs
from . import tokens as gather_tokens
from . import (
    vocab_exchange,
    vocab_gather,
    vocab_norm,
)
from .index import IndexSplit4RankOwned as IndexSplit
from .kernels import qkv as qkv_peer
from .sampler_walk import MarkovTP4Walker as SamplerWalk

__all__ = [
    "ipc",
    "concat_comm",
    "gather_sampler",
    "gather_mxfp4_moe",
    "gather_tokens",
    "handoffs",
    "hip_runtime",
    "IndexSplit",
    "qkv_peer",
    "reduce_norm",
    "reduce_residual",
    "reduce_residual_host",
    "SamplerWalk",
    "sdma",
    "vocab_exchange",
    "vocab_gather",
    "vocab_norm",
]


def gather_mxfp4_moe(local, comm):
    """A prepared shard gathered losslessly (compact) for the same public MoE entry.

    Args:
        local: ``prepare_mxfp4_moe``'s explicit result with shared operands; every rank supplies the same positive row
            count, zero padding included.
        comm: a warmed ``AllGatherComm`` on the four-rank TP group (it owns the IPC staging; this helper owns its
            result buffers).
    """
    if not isinstance(local, MoeInput):
        raise ValueError("expected an explicit prepared MoeInput")
    if local.shared_codes is None or local.shared_scales is None:
        raise ValueError("lossless mixed-format gather requires shared MXFP8 operands")
    rows = local.routed_codes.shape[0]
    if rows > 8192:
        raise ValueError("prepared TP4 gather supports at most 8192 rows per rank")
    compact = local.compact()
    outs = [
        torch.empty((ipc.WORLD * rows, *t.shape[1:]), dtype=t.dtype, device=t.device)
        for t in compact.tensors()
    ]
    comm.all_gather(outs, compact.tensors())
    return MoeInputCompact(*outs)
