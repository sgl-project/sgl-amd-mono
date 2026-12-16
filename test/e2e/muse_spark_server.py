# SPDX-License-Identifier: Apache-2.0
"""Muse Spark Quark MXFP4 and DFlash2 on MI355X, TP8/EP8.

The default plugin covers all 16 verify batches through 64 requests (512 rows).
The test captures those graphs plus one batch past the last one (65).
"""

import os

MODEL = os.environ.get(
    "MUSE_SPARK_MODEL_PATH", "amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4"
)
DRAFT = os.environ.get("MUSE_SPARK_DRAFT_PATH", "RadixArk/Muse-Spark-Open-DFlash2")
BATCHES = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 40, 48, 56, 64)
WIDTHS = ",".join(str(n * 8) for n in BATCHES)
ENV = {
    "SGLANG_USE_AITER": "1",
    "SGLANG_USE_AITER_UNIFIED_ATTN": "1",
    "SGLANG_USE_AITER_AG": "1",
    "MUSE_MOE_BACKEND": "flydsl",
    "SGLANG_ROCM_ENABLE_DFLASH_SWA_DRAFT_KV": "0",
    "HSA_ENABLE_SCRATCH_ASYNC_RECLAIM": "0",
}
ARGS = [
    "--tp-size",
    "8",
    "--ep-size",
    "8",
    "--attention-backend",
    "aiter",
    "--page-size",
    "16",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--mem-fraction-static",
    "0.70",
    "--max-running-requests",
    "128",
    "--swa-full-tokens-ratio",
    "0.2",
    "--cuda-graph-bs-decode",
    *map(str, BATCHES),
    "65",
    "--speculative-algorithm",
    "DFLASH",
    "--speculative-draft-model-path",
    DRAFT,
    "--speculative-draft-attention-backend",
    "triton",
    "--speculative-num-draft-tokens",
    "8",
    "--speculative-draft-window-size",
    "2048",
    "--reasoning-parser",
    "muse",
    "--tool-call-parser",
    "muse",
    "--sampling-defaults",
    "model",
    "--watchdog-timeout",
    "1800",
    "--chunked-prefill-size",
    "32512",
    "--max-prefill-tokens",
    "32512",
]
