# SPDX-License-Identifier: Apache-2.0
"""The GLM-5.4 server the monokernel serving test launches on MI350X or MI355X, with MTP
verify steps: the MXFP4 checkpoint at TP4 (``GLM_54_MODEL_PATH``), or, where
``GLM_54_MXFP8_MODEL_PATH`` is set, the MXFP8 one it names at TP8."""

import os

MXFP8 = "GLM_54_MXFP8_MODEL_PATH" in os.environ
MODEL = (
    os.environ["GLM_54_MXFP8_MODEL_PATH"]
    if MXFP8
    else os.environ.get("GLM_54_MODEL_PATH", "OneNexus/GLM-5.4-MXFP4")
)
ENV = {"SGLANG_USE_AITER": "1", "SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST": "1"}
if MXFP8:
    ENV["SGLANG_FORCE_MXFP8_BLOCK_CONVERT_DENSE"] = "1"
# the requests whose verify steps of four tokens run on the launches, at most
REQUESTS = 4 if MXFP8 else 3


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


# The cookbook's recipe of the checkpoint (MXFP4: sgl-project/sglang#61236) without its
# draft, capped at 8 running requests.
# Without --enable-amd-monokernel, so a test can launch the normal path too.
BASE = [
    "--tp-size",
    "8" if MXFP8 else "4",
    "--dsa-prefill-backend",
    "triton",
    "--dsa-decode-backend",
    "triton",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--mem-fraction-static",
    "0.75" if MXFP8 else "0.85",
    "--context-length",
    "65536" if MXFP8 else "131072",
    "--max-running-requests",
    "8",
    "--cuda-graph-max-bs-decode",
    "8",
    "--reasoning-parser",
    "glm45",
    "--tool-call-parser",
    "glm47",
]
if MXFP8:
    BASE += [
        "--disable-prefill-cuda-graph",
        "--chunked-prefill-size",
        "16384",
        "--enable-aiter-allreduce-fusion",
        "--disable-hybrid-swa-memory",
    ]
ARGS = [*BASE, *mtp(4)]
