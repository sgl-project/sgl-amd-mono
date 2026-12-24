# SPDX-License-Identifier: Apache-2.0
"""Lazy gfx950 operator targets used by the MiniMax TP4 integration.

The keys belong to the serving interface. Module paths are relative to this
package. A colon selects one callable instead of exposing a whole module.
"""

API_VERSION = 1
DEVICES = frozenset({"gfx950"})

OPS = {
    "activation.minimax_m31.mxfp8.swiglu_oai_i3072": "activation.swiglu_oai_i3072",
    "attention.minimax_m31.fp8.draft_prefix_commit_d128": "attention.draft_prefix_commit_d128",
    "attention.minimax_m31.fp8.draft_prefix_gqa16_d128": "attention.draft_prefix_gqa16_d128",
    "attention.minimax_m31.fp8.norm_rope_insert_d128_rot64.qkv_host": "attention.norm_rope_insert_d128_rot64.qkv_norm_rope_insert.host",
    "attention.minimax_m31.nvfp4.mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128": "attention.mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128",
    "attention.minimax_m31.nvfp4.pack_nvfp4_prefill": "attention.pack_nvfp4_prefill:pack_nvfp4_prefill",
    "attention.minimax_m31.nvfp4.sparse_decode_fp8": "attention.sparse_decode_gqa16_d128_p128_top16.m31_sparse_fp8",
    "attention.minimax_m31.nvfp4.sparse_decode_frozen": "attention.sparse_decode_gqa16_d128_p128_top16.m31_sparse_frozen",
    "attention.minimax_m31.nvfp4.sparse_decode_fused": "attention.sparse_decode_gqa16_d128_p128_top16.m31_sparse_fused",
    "attention.minimax_m31.nvfp4.sparse_prefill_gqa16_d128_p128_top16": "attention.sparse_prefill_gqa16_d128_p128_top16.host",
    "attention.minimax_m31.nvfp4.wr3_qkv_insert": "attention.mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128.m31_wr3_kernel",
    "comm.minimax_m31.bf16.all_to_all_n50016_ranks4": "comm.all_to_all_n50016_ranks4",
    "comm.minimax_m31.bf16.sdma_push_ranks4_hsa": "comm.sdma_push_ranks4.hsa_runtime",
    "comm.minimax_m31.i64.all_gather_c7_ranks4": "comm.all_gather_c7_ranks4",
    "comm.minimax_m31.i64.all_gather_sampler_c8_ranks4": "comm.all_gather_sampler_c8_ranks4",
    "comm.minimax_m31.int8.pull_collectives_ranks4_host": "comm.pull_collectives_ranks4.host",
    "comm.minimax_m31.int8.seq_parallel_handoffs_h6144_q2048_ranks4": "comm.seq_parallel_handoffs_h6144_q2048_ranks4",
    "common.minimax_m31.hip_runtime": "common.hip_runtime",
    "embedding.minimax_m31.bf16.vocab_gather_h6144": "embedding.vocab_gather_h6144",
    "embedding.minimax_m31.mxfp8.vocab_gather_gemma_h6144": "embedding.vocab_gather_gemma_h6144",
    "gemm.minimax_m31.bf16.concat_n1536_k30720.comm": "gemm.concat_n1536_k30720.comm",
    "gemm.minimax_m31.bf16.concat_n1536_k30720.host": "gemm.concat_n1536_k30720.host",
    "gemm.minimax_m31.bf16.n200064_k256.host": "gemm.n200064_k256.host",
    "gemm.minimax_m31.bf16.n50016_k6144": "gemm.bf16_n50016_k6144",
    "gemm.minimax_m31.bf16.n50016_k6144.host": "gemm.bf16_n50016_k6144.host",
    "gemm.minimax_m31.mxfp8": "gemm.common.gemm",
    "gemm.minimax_m31.mxfp8.gateup_swiglu_n6144_k6144_i3072": "gemm.gateup_swiglu_n6144_k6144_i3072",
    "gemm.minimax_m31.mxfp8.n50016_k6144": "gemm.mxfp8_n50016_k6144",
    "gemm.minimax_m31.mxfp8.qkv_peer_slab_n10240_k6144": "gemm.qkv_peer_slab_n10240_k6144.gfx950",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.prefill_top16": "indexer.d128_p128_top16.prefill_top16",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.reference": "indexer.d128_p128_top16.reference",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.score_decode": "indexer.d128_p128_top16.score_decode",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.split4_host": "indexer.d128_p128_top16.split4.host",
    "indexer.minimax_m31.nvfp4.d128_p128_top16.wide_top16": "indexer.d128_p128_top16.topk.m31_wide_top16",
    "moe.minimax_m31.mxfp4.h6144_i768_e128_top4": "moe.h6144_i768_e128_top4",
    "norm.minimax_m31.mxfp8.allreduce_gemma_bf16_h6144": "norm.allreduce_gemma_bf16_h6144",
    "norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144": "norm.gemma_add_rmsnorm_h6144",
    "norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce": "norm.gemma_add_rmsnorm_h6144.allreduce_add_rmsnorm",
    "norm.minimax_m31.mxfp8.gemma_add_rmsnorm_h6144.allreduce_host": "norm.gemma_add_rmsnorm_h6144.allreduce_add_rmsnorm.host",
    "norm.minimax_m31.mxfp8.gemma_rmsnorm_bf16_h6144": "norm.gemma_rmsnorm_bf16_h6144",
    "sampling.minimax_m31.bf16.gumbel_combine_markov_embed_v200064_r256_host": "sampling.gumbel_combine_markov_embed_v200064_r256.host",
    "sampling.minimax_m31.bf16.gumbel_partials_bias_v200064_host": "sampling.gumbel_partials_bias_v200064.host",
    "sampling.minimax_m31.bf16.markov_w2_gumbel_argmax": "sampling.markov_w2_gumbel_argmax",
    "sampling.minimax_m31.f32.top_p_mask_v200064": "sampling.top_p_mask_v200064",
}
