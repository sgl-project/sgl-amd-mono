# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 local attention operations."""

from ..indexer.d128_p128_top16 import prefill_top16 as prefill_index
from ..indexer.d128_p128_top16 import score_decode as decode_index
from ..indexer.d128_p128_top16.topk import m31_wide_top16 as index_topk
from . import mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128 as qkv
from .mxfp8_qkv_norm_rope_insert_n2560_k6144_rot64_p128 import (
    m31_wr3_kernel as qkv_writer,
)
from .norm_rope_insert_d128_rot64.qkv_norm_rope_insert import host as draft_qkv
from .sparse_decode_gqa16_d128_p128_top16.plan import (
    SparseDecodePlan as SparseDecodePlan,
)
from .sparse_prefill_gqa16_d128_p128_top16 import host as sparse_prefill

try:
    from . import draft_prefix_commit_d128 as draft_commit
except ImportError:
    draft_commit = None

try:
    from .pack_nvfp4_prefill import pack_nvfp4_prefill as pack_prefill
except ImportError:
    pack_prefill = None

__all__ = [
    "SparseDecodePlan",
    "decode_index",
    "draft_commit",
    "draft_qkv",
    "index_topk",
    "pack_prefill",
    "prefill_index",
    "qkv",
    "qkv_writer",
    "sparse_prefill",
]
