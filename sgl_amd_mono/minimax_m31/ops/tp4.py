# SPDX-License-Identifier: Apache-2.0
"""Public M3.1 TP4 execution API for gfx950.

Import the coupled operations together before transforming checkpoint weights.
Only the two writers below have interchangeable, same-layout fallbacks.
"""

from .activation import swiglu_oai_i3072 as swiglu
from .attention import mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128 as qkv
from .attention.mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128 import (
    m31_wr3_kernel as qkv_writer,
)
from .attention.norm_rope_insert_d128_rot64.qkv_norm_rope_insert import (
    host as draft_qkv,
)
from .attention.sparse_decode_gqa16_d128_p128_top16.plan import (
    SparseDecodePlan as SparseDecodePlan,
)
from .attention.sparse_prefill_gqa16_d128_p128_top16 import host as sparse_prefill
from .comm import all_gather_c7_ranks4 as gather_tokens
from .comm import all_gather_sampler_c8_ranks4 as gather_sampler
from .comm import all_to_all_n50016_ranks4 as vocab_exchange
from .comm import seq_parallel_handoffs_h6144_q2048_ranks4 as handoffs
from .comm.pull_collectives_ranks4 import host as collectives
from .comm.sdma_push_ranks4 import hsa_runtime as sdma
from .common import hip_runtime as hip_runtime
from .embedding import vocab_gather_gemma_h6144 as vocab_norm
from .embedding import vocab_gather_h6144 as vocab_gather
from .gemm import bf16_n50016_k6144 as lm_head
from .gemm import gateup_swiglu_n6144_k6144_i3072 as gate_up
from .gemm import mxfp8_n50016_k6144 as draft_head
from .gemm.bf16_n50016_k6144 import host as lm_head_host
from .gemm.common import gemm as gemm
from .gemm.concat_n1536_k30720 import comm as concat_comm
from .gemm.concat_n1536_k30720 import host as concat
from .gemm.n200064_k256 import host as vocab_project
from .gemm.qkv_peer_slab_n10240_k6144 import gfx950 as qkv_peer
from .indexer.d128_p128_top16 import prefill_top16 as prefill_index
from .indexer.d128_p128_top16 import score_decode as decode_index
from .indexer.d128_p128_top16.split4 import host as index_split
from .indexer.d128_p128_top16.topk import m31_wide_top16 as index_topk
from .moe import h6144_i768_e128_top4 as moe
from .norm import allreduce_gemma_bf16_h6144 as reduce_norm
from .norm import gemma_add_rmsnorm_h6144 as residual_norm
from .norm import gemma_rmsnorm_bf16_h6144 as rmsnorm
from .norm.gemma_add_rmsnorm_h6144 import allreduce_add_rmsnorm as reduce_residual
from .norm.gemma_add_rmsnorm_h6144.allreduce_add_rmsnorm import (
    host as reduce_residual_host,
)
from .sampling import markov_w2_gumbel_argmax as sample_walk
from .sampling import top_p_mask_v200064 as top_p
from .sampling.gumbel_combine_markov_embed_v200064_r256 import host as sample_combine
from .sampling.gumbel_partials_bias_v200064 import host as sample_partials

try:
    from .attention import draft_prefix_commit_d128 as draft_commit
except ImportError:
    draft_commit = None

try:
    from .attention.pack_nvfp4_prefill import pack_nvfp4_prefill as pack_prefill
except ImportError:
    pack_prefill = None

__all__ = [
    "SparseDecodePlan",
    "collectives",
    "concat",
    "concat_comm",
    "decode_index",
    "draft_commit",
    "draft_head",
    "draft_qkv",
    "gate_up",
    "gather_sampler",
    "gather_tokens",
    "gemm",
    "handoffs",
    "hip_runtime",
    "index_split",
    "index_topk",
    "lm_head",
    "lm_head_host",
    "moe",
    "pack_prefill",
    "prefill_index",
    "qkv",
    "qkv_peer",
    "qkv_writer",
    "reduce_norm",
    "reduce_residual",
    "reduce_residual_host",
    "residual_norm",
    "rmsnorm",
    "sample_combine",
    "sample_partials",
    "sample_walk",
    "sdma",
    "sparse_prefill",
    "swiglu",
    "top_p",
    "vocab_exchange",
    "vocab_gather",
    "vocab_norm",
    "vocab_project",
]
