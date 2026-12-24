# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 peer operations for a validated communication group."""

from ..common import hip_runtime as hip_runtime
from ..embedding import vocab_gather_gemma_h6144 as vocab_norm
from ..embedding import vocab_gather_h6144 as vocab_gather
from ..gemm.concat_n1536_k30720 import comm as concat_comm
from ..gemm.qkv_peer_slab_n10240_k6144 import gfx950 as qkv_peer
from ..indexer.d128_p128_top16.split4.host import IndexSplit4RankOwned as IndexSplit
from ..norm import allreduce_gemma_bf16_h6144 as reduce_norm
from ..norm.gemma_add_rmsnorm_h6144 import allreduce_add_rmsnorm as reduce_residual
from ..norm.gemma_add_rmsnorm_h6144.allreduce_add_rmsnorm import (
    host as reduce_residual_host,
)
from ..sampling.markov_w2_gumbel_argmax import MarkovTP4Walker as SamplerWalk
from . import all_gather_c7_ranks4 as gather_tokens
from . import all_gather_sampler_c8_ranks4 as gather_sampler
from . import all_to_all_n50016_ranks4 as vocab_exchange
from . import seq_parallel_handoffs_h6144_q2048_ranks4 as handoffs
from .pull_collectives_ranks4 import host as ipc
from .sdma_push_ranks4 import hsa_runtime as sdma

__all__ = [
    "ipc",
    "concat_comm",
    "gather_sampler",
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
