# SPDX-License-Identifier: Apache-2.0
"""Operations between the four ranks. Only this package takes a process group.

The draft sampler lives here because every rank scores its own vocabulary shard.
"""

import torch
import torch.distributed as dist

__all__ = [
    "prepare_concat_gather",
    "prepare_draft_block",
    "prepare_draft_walk",
    "prepare_prefill_exchange",
    "prepare_residual",
    "prepare_verify_index",
    "prepare_vocab_gather",
]


def prepare_concat_gather(linear, rank, group):
    """Gather four BF16 projection shards in rank order, eager only.

    Use the same FP32 partial sums and final rounding as concat_linear.
    The gather preserves the BF16 bits checked in gemm/concat_bf16."""
    from .concat_gather import ConcatLinearComm

    if dist.get_world_size(group) != 4 or dist.get_rank(group) != rank:
        return "concat gather requires four ranks and the group-local rank"
    return ConcatLinearComm(linear, rank, group)


def prepare_draft_block(group, weight, eps, gate, *, eligible):
    """Reduce draft partials before adding the BF16 residual and applying RMSNorm.

    The next projection can consume E4M3 codes and one E8M0 byte per
    32 channels. See norm/allreduce_gemma_bf16_h6144 and gemm/mxfp8
    for exact cases with representable inputs."""
    from .draft_block import DraftBlock
    from .residual import peer_blocker

    error = None if eligible else "incompatible draft norms or reductions"
    if reason := peer_blocker(group, weight.device, error):
        return reason
    return DraftBlock(group, weight, eps, gate)


def prepare_draft_walk(group, key, w1, w2):
    """Sample seven draft tokens per request. Each rank scores its own shard.

    comm/draft_walk_ranks4 checks the tokens and corrected logits exactly
    on integer products, through graph capture and replay."""
    from ...gfx950.tables import V_TOTAL, R
    from .draft_walk import WORLD as WALK_WORLD
    from .draft_walk import DraftWalk

    if dist.get_world_size(group) != WALK_WORLD:
        return "the draft walk needs four peers"
    if w1.shape != (V_TOTAL, R) or w2.shape != (V_TOTAL, R):
        return "expected full Markov embedding and projection weights"
    return DraftWalk(group, int(key), w1, w2)


def prepare_prefill_exchange(group, projection, experts, max_rows, *, paired, overlap):
    """Bind a four-rank prefill lane and optionally two staggered lanes.

    Payloads are transferred without conversion. comm/sdma_push_ranks4
    checks exact rank and generation values after slot reuse."""
    from ..moe.shared_expert import set_dbo_query
    from .prefill_exchange import PrefillExchange, _runtime_error
    from .sequence_handoffs import WORLD

    device = projection.weight.device
    if dist.get_world_size(group) != WORLD:
        return f"sequence-parallel handoffs require {WORLD} peers"
    if error := _runtime_error(group, device, paired):
        return error
    set_dbo_query(overlap)
    return PrefillExchange(group, projection, experts, max_rows, paired)


def prepare_residual(group, weight, eps, moe, *, local_error=None):
    """Reduce the four partials, add the residual and apply Gemma RMSNorm.

    norm/allreduce_gemma_bf16_h6144 checks exact BF16 values.
    comm/slots4_reduce_scatter_ranks4 checks E4M3 codes and E8M0
    block scales for constant-magnitude rows."""
    from .residual import DecoderArNorm, peer_blocker

    if reason := peer_blocker(group, weight.device, local_error):
        return reason
    return DecoderArNorm(
        dist.get_rank(group), group, weight.device, weight, eps, moe=moe.weights
    )


def prepare_verify_index(group, device, bound, draft_rows, attention):
    """Score replicated NVFP4 pages and exchange top-16 candidates.

    indexer/d128_p128_local checks exact scores for signed unit keys.
    attention/sparse_decode_gqa16_d128_p128_top16 checks ties inside decode."""
    from .verify_index import _PAGE, _WINDOW, IndexPool, _check_hip_runtime

    if dist.get_world_size(group) != 4 or draft_rows not in (4, 8):
        return "index scoring requires 4 ranks and 4 or 8 draft rows"
    if not 0 < bound <= 2 * _WINDOW * _PAGE:
        return f"index bound must be 1..{2 * _WINDOW * _PAGE} tokens"
    _check_hip_runtime()
    return IndexPool(group, device, bound, draft_rows, attention)


def prepare_vocab_gather(group, weight):
    """Map four BF16 embedding shards without duplicating the weights.

    Gather rows in token order without arithmetic or rounding.
    comm/vocab_gather checks exact values across shard boundaries."""
    from ...gfx950.launch import exchange
    from .kernels.vocab_gather import H
    from .vocab_gather import VocabGather

    if dist.get_world_size(group) != 4:
        return "vocabulary gather requires four peers"
    rank = dist.get_rank(group)
    descriptor = None
    if (
        weight is not None
        and weight.ndim == 2
        and weight.shape[1] == H
        and weight.is_contiguous()
        and weight.dtype == torch.bfloat16
        and weight.device.index == torch.cuda.current_device()
    ):
        descriptor = tuple(weight.shape)
    shapes = exchange(descriptor, rank, group)
    if None in shapes or len(set(shapes)) != 1:
        return "expected identical local BF16 embedding shards on all peers"
    return VocabGather(weight, rank, group)
