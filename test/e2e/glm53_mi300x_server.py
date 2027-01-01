# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.3 servers that the monokernel serving test launches on MI300X (gfx942):
TP8 on the FP8 checkpoint, decode steps, and with ``MTP`` the NextN draft's verify
steps. The launches take steps of up to 16 rows there.

The command is SemiAnalysis InferenceX's FP8 MTP recipe of the model at TP8 with
expert parallel off (its MI355X recipe: InferenceX has none of the model for MI300X),
less what serves a benchmark run and not the model: ``--served-model-name``, the
metrics flags, its watchdog (each test sets its own) and ``PYTHONNOUSERSITE``."""

import os

MODEL = os.environ.get("GLM_53_MODEL_PATH", "zai-org/GLM-5.3")
# SGLANG_DSA_FUSE_TOPK: the spec requires the fused top-k (a layer reads the previous
# layer's selection as KV slots)
ENV = {
    "SGLANG_TIMEOUT_KEEP_ALIVE": "900",
    "SGLANG_OPT_USE_TOPK_V2": "false",
    "SGLANG_DSA_FUSE_TOPK": "true",
    "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "python",
    "SGLANG_USE_AITER": "1",
    "HSA_ENABLE_SDMA": "0",
    "SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D": "1",
}
# The FP8 MLA cache, the Triton DSA backends and a 1M-token context (the longest the
# launches that run an indexer take), decode graphs of up to 80 requests, without MTP.
# Without --enable-amd-monokernel, so a test can launch the normal path too.
ARGS = [
    "--trust-remote-code",
    "--tp-size",
    "8",
    "--mem-fraction-static",
    "0.85",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--expert-parallel-size",
    "1",
    "--dcp-size",
    "1",
    "--attention-backend",
    "dsa",
    "--dsa-prefill-backend",
    "triton",
    "--dsa-decode-backend",
    "triton",
    "--fp8-gemm-backend",
    "auto",
    "--context-length",
    "1048576",
    "--cuda-graph-backend-prefill",
    "breakable",
    "--cuda-graph-backend-decode",
    "full",
    "--max-running-requests",
    "80",
    "--cuda-graph-max-bs-decode",
    "80",
    "--random-seed",
    "42",
    "--tool-call-parser",
    "glm47",
    "--reasoning-parser",
    "glm45",
    "--chunked-prefill-size",
    "32768",
]


def mtp(draft_tokens):
    return [
        "--speculative-algorithm",
        "EAGLE",
        "--speculative-num-steps",
        str(draft_tokens - 1),
        "--speculative-eagle-topk",
        "1",
        "--speculative-num-draft-tokens",
        str(draft_tokens),
    ]


# SGLang's default is 3 proposal steps and 4 verify rows per request: verify steps of
# 1 to 4 requests run the launches (4, 8, 12 and 16 rows)
MTP = mtp(4)
