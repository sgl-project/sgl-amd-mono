# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.4 (MXFP4) server the monokernel serving test launches: MI350X or MI355X,
TP4, MTP verify steps."""

import os

MODEL = os.environ.get("GLM_54_MODEL_PATH", "OneNexus/GLM-5.4-MXFP4")
ENV = {"SGLANG_USE_AITER": "1", "SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST": "1"}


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


# The cookbook's MXFP4 recipe (sgl-project/sglang#61236) without its draft, capped at 8
# running requests: verify steps of up to three requests run on the launches.
# Without --enable-amd-monokernel, so a test can launch the normal path too.
BASE = [
    "--tp-size",
    "4",
    "--dsa-prefill-backend",
    "triton",
    "--dsa-decode-backend",
    "triton",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--mem-fraction-static",
    "0.85",
    "--context-length",
    "131072",
    "--max-running-requests",
    "8",
    "--cuda-graph-max-bs-decode",
    "8",
    "--reasoning-parser",
    "glm45",
    "--tool-call-parser",
    "glm47",
]
ARGS = [*BASE, *mtp(4)]
